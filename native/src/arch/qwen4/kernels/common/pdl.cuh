#pragma once
// Programmatic Dependent Launch (PDL) for the qwen4 decode chains.
// Attribution: adapted from oblinfer inkling's arch/inkling/kernels/common/pdl.cuh and the fenced
// wait + launch_ex in arch/inkling/kernels/dense/cluster.cuh (fngine-derived, Apache-2.0; see
// knowledge/lean-agent-flow/reviews/20261127_fngine-scout.md and
// plans/20261204_inkling-ludicrous3.md). Port rationale + funding:
// knowledge/lean-agent-flow/decisions/20261208_pdl-port-funded.md.
//
// Chain semantics:
//   - trigger() releases the next PSS-launched kernel early: it becomes resident and runs its
//     prologue while OUR grid is still executing.
//   - wait() in the dependent kernel returns only once every predecessor grid has completed and its
//     writes are visible. So a kernel triggers FIRST (the only consumer of its outputs waits),
//     prefetches what is safe (weights/constants, invariant within a step), waits, and only then
//     touches activations/state/scratch written earlier in the stream.
//   - Data written by a predecessor kernel must be read through coherent_load() AFTER the wait:
//     a const __restrict__ pointer compiles to ld.global.nc and ptxas schedules those loads above
//     griddepcontrol.wait. Weights may stay plain/nc — hoisting them above the wait is the win.
//   - wait_fenced() keeps already-issued prefetch loads above the wait: ptxas sinks independent
//     loads below a plain griddepcontrol.wait (legal: the wait only orders later accesses), which
//     silently cancels the pre-wait prefetch. `zero` must be 0 at run time and opaque to the
//     compiler — pass it as a kernel argument.
//
// Both device helpers are no-ops in kernels launched WITHOUT the PSS attribute, so kernels carry
// them unconditionally and the gate lives in the launcher: QWEN4_PDL=1 sets the attribute; unset
// = plain launches = the pre-PDL call graph, byte-identical scheduling.
//
// A PSS launch inside stream capture is recorded as a programmatic graph edge (CUDA >= 12.3), so
// the decode graph keeps the overlap.

#include <cstdint>
#include <cstdlib>
#include <utility>

#include <cuda_runtime.h>

namespace oblinfer::arch::qwen4::kernels::pdl {

__device__ __forceinline__ void trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void wait_fenced(uint32_t zero) {
#pragma unroll 1
  for (uint32_t i = 0; i <= zero; ++i) asm volatile("griddepcontrol.wait;" ::: "memory");
}

// A global load that ptxas cannot hoist above the wait (plain ld.global, not the .nc form a
// const __restrict__ pointer earns). 1/2/4/8/16-byte types only.
template <class T>
__device__ __forceinline__ T coherent_load(const T* p) {
  static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16,
                "coherent_load: need 1/2/4/8/16 bytes");
  T v;
  if constexpr (sizeof(T) == 1) {
    uint32_t u;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(u) : "l"(p) : "memory");
    v = static_cast<T>(u);
  } else if constexpr (sizeof(T) == 2) {
    uint16_t u;
    asm volatile("ld.global.b16 %0, [%1];" : "=h"(u) : "l"(p) : "memory");
    __builtin_memcpy(&v, &u, sizeof(v));
  } else if constexpr (sizeof(T) == 4) {
    uint32_t u;
    asm volatile("ld.global.b32 %0, [%1];" : "=r"(u) : "l"(p) : "memory");
    __builtin_memcpy(&v, &u, sizeof(v));
  } else if constexpr (sizeof(T) == 8) {
    uint64_t u;
    asm volatile("ld.global.b64 %0, [%1];" : "=l"(u) : "l"(p) : "memory");
    __builtin_memcpy(&v, &u, sizeof(v));
  } else {
    uint4 u;
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w)
                 : "l"(p) : "memory");
    __builtin_memcpy(&v, &u, sizeof(v));
  }
  return v;
}

// Env gate, read once per process. Default OFF: plain launches, byte-identical pre-PDL call graph.
inline bool enabled() {
  static const bool on = [] {
    const char* e = std::getenv("QWEN4_PDL");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

// cudaLaunchKernelEx with the programmatic-stream-serialization attribute when `pdl`; with
// pdl=false this is scheduling-identical to a plain <<<>>> launch. Expected and actual argument
// types deduce independently (like cudaLaunchKernelEx itself), so const-stripped struct fields
// convert to the kernel's parameter types exactly as they do through <<<>>>.
template <class... Exp, class... Act>
inline cudaError_t launch(void (*kernel)(Exp...), dim3 grid, dim3 block, bool pdl, cudaStream_t stream,
                          Act&&... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  if (pdl) {
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  }
  return cudaLaunchKernelEx(&cfg, kernel, std::forward<Act>(args)...);
}

}  // namespace oblinfer::arch::qwen4::kernels::pdl
