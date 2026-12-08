// Gated residual (hyper-connection) decode kernels: gr_read (build_hc_mix) and gr_write (build_hc_combine), one token. Semantics and the rival-reading catalogue: gr.h. FP32 activations,
// BF16 weights as stored, fp32 accumulation with the kernels' own reduction orders - the oracle in
// gr_ref.cpp is FP64, so agreement is a tolerance.
//
// Decode-first and unfused on purpose: five small launches per gr_read (norm, lo, gate, mix, inject)
// mirror the reference decomposition and keep each stage oraclable. basalt's fused_gr (single kernel,
// LDS-resident) is the graph-replay perf path and lands with the decode graph, not here.
//
// PDL (kernels/common/pdl.cuh): the five launches form a serial chain per sub-layer and gr_write
// continues it, so each kernel triggers its dependent early, prefetches its own weights (invariant
// within a step) before the wait, and reads predecessor-written activations only after it. With
// QWEN4_PDL unset the launches are plain and the device helpers are no-ops: the pre-PDL behaviour.
#include "arch/qwen4/kernels/gr/gr.h"

#include "arch/qwen4/kernels/common/pdl.h"

#include <cuda_bf16.h>

namespace oblinfer::arch::qwen4::kernels {
namespace {

constexpr int kNormThreads = 256;
constexpr int kProjThreads = 128;  // 4 warps per block, one output per warp
constexpr int kMixThreads = 256;
constexpr int kPrefetch = 8;  // per-thread weight elements held in registers across the wait

// Block-wide fp32 sum of threadIdx-strided values: warp shfl then one shared round.
__device__ float block_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  __shared__ float part[kNormThreads / 32];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) part[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < kNormThreads / 32) ? part[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0) part[0] = v;
  }
  __syncthreads();
  return part[0];
}

// Per-stream RMSNorm: one block per stream. The checkpoint stores hc_norm as the RAW delta w; the
// reference applies (1 + w) in fp32 (modeling_qwen4_exp.py:1333), so the kernel adds the one — folding
// it into bf16 at load would quantize w to 0.78% steps near 1.0.
__global__ void gr_norm_kernel(const float* __restrict__ R, const __nv_bfloat16* __restrict__ w_norm,
                               float eps, long long n, float* __restrict__ xn, uint32_t zero) {
  pdl::trigger();
  const long long c = blockIdx.x;
  const float* r = R + c * n;
  // Weight prefetch before the wait: n/kNormThreads per thread at the serving shape (2048/256 = 8).
  float wv[kPrefetch];
  int np = 0;
  for (long long i = threadIdx.x; i < n && np < kPrefetch; i += kNormThreads)
    wv[np++] = __bfloat162float(w_norm[c * n + i]);
  pdl::wait_fenced(zero);
  float ss = 0.0f;
  for (long long i = threadIdx.x; i < n; i += kNormThreads) {
    const float v = pdl::coherent_load(r + i);
    ss += v * v;
  }
  const float inv = 1.0f / sqrtf(block_sum(ss) / float(n) + eps);
  int k = 0;
  for (long long i = threadIdx.x; i < n; i += kNormThreads, ++k)
    xn[c * n + i] = pdl::coherent_load(r + i) * inv * (1.0f + (k < np ? wv[k] : __bfloat162float(w_norm[c * n + i])));
}

// One warp per output row: out[o] = act(dot(x[o-row], w row)). mode 0: silu(dot/hc) (lo),
// 1: sigmoid(dot) (gate), 2: linear dot (inject). Weights upcast BF16 -> fp32, lossless.
__global__ void gr_proj_kernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, int mode,
                               long long n_out, long long n_in, float hc, float* __restrict__ out,
                               uint32_t zero) {
  pdl::trigger();
  const long long warp = (static_cast<long long>(blockIdx.x) * kProjThreads + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (warp >= n_out) return;
  const __nv_bfloat16* row = w + warp * n_in;
  // The row is the DRAM stream this kernel exists to read; put the first kPrefetch elements per
  // lane in flight before the wait, consume them in the original order after it - bit-identical.
  float wv[kPrefetch];
  int np = 0;
  for (long long t = lane; t < n_in && np < kPrefetch; t += 32) wv[np++] = __bfloat162float(row[t]);
  pdl::wait_fenced(zero);
  float acc = 0.0f;
  int k = 0;
  for (long long t = lane; t < n_in; t += 32, ++k)
    acc += (k < np ? wv[k] : __bfloat162float(row[t])) * pdl::coherent_load(x + t);
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if (lane != 0) return;
  float v;
  if (mode == 0) {
    const float z = acc / hc;
    v = z / (1.0f + expf(-z));
  } else if (mode == 1) {
    v = 1.0f / (1.0f + expf(-acc));
  } else {
    v = acc;
  }
  out[warp] = v;
}

// mixed[j] = (1/hc) sum_c xn[c,j] * gated[c,j].
__global__ void gr_mix_kernel(const float* __restrict__ xn, const float* __restrict__ gated, long long n,
                              long long hc, float* __restrict__ mixed, uint32_t zero) {
  pdl::trigger();
  const long long j = static_cast<long long>(blockIdx.x) * kMixThreads + threadIdx.x;
  if (j >= n) return;
  pdl::wait_fenced(zero);
  float acc = 0.0f;
  for (long long c = 0; c < hc; ++c)
    acc += pdl::coherent_load(xn + c * n + j) * pdl::coherent_load(gated + c * n + j);
  mixed[j] = acc / float(hc);
}

// R_out[c,j] = R[c,j] + block_out[j] * 2*sigmoid(inject[c]/hc). The 2*sigmoid centres the gate on 1.
__global__ void gr_write_kernel(const float* __restrict__ R, const float* __restrict__ block_out,
                                const float* __restrict__ inject, long long n, long long hc,
                                float* __restrict__ R_out, uint32_t zero) {
  pdl::trigger();
  const long long idx = static_cast<long long>(blockIdx.x) * kMixThreads + threadIdx.x;
  if (idx >= hc * n) return;
  pdl::wait_fenced(zero);
  const long long c = idx / n, j = idx % n;
  const float w = 2.0f / (1.0f + expf(-pdl::coherent_load(inject + c) / float(hc)));
  R_out[idx] = pdl::coherent_load(R + idx) + pdl::coherent_load(block_out + j) * w;
}

long long ceil_div(long long a, long long b) { return (a + b - 1) / b; }

}  // namespace

size_t gr_workspace_bytes(const GrShapes& s) {
  GrWorkspace w;
  gr_workspace_init(s, nullptr, w);
  return w.bytes;
}

void gr_workspace_init(const GrShapes& s, void* base, GrWorkspace& out) {
  const long long hn = s.hc * s.n_embd;
  auto align16 = [](size_t b) { return (b + 15u) & ~size_t(15); };
  const size_t bx = align16(size_t(hn) * sizeof(float));
  const size_t bg = align16(size_t(hn) * sizeof(float));
  const size_t bl = align16(size_t(s.hc_lr) * sizeof(float));
  out.bytes = bx + bg + bl;
  if (base == nullptr) return;
  auto* p = reinterpret_cast<char*>(base);
  out.xn = reinterpret_cast<float*>(p);
  out.gated = reinterpret_cast<float*>(p + bx);
  out.lo = reinterpret_cast<float*>(p + bx + bg);
}

cudaError_t gr_read(GrReadArgs args, cudaStream_t stream) {
  const GrShapes& s = args.shapes;
  const long long n = s.n_embd, hc = s.hc, lr = s.hc_lr, hn = hc * n;
  if (args.ws == nullptr || args.ws->xn == nullptr || args.ws->lo == nullptr ||
      args.ws->gated == nullptr)
    return cudaErrorInvalidValue;
  if (args.ws->bytes < gr_workspace_bytes(s)) return cudaErrorInvalidValue;

  const bool pdl = pdl::enabled("QWEN4_PDL");
  cudaError_t err = pdl::launch(gr_norm_kernel, dim3(int(hc)), dim3(kNormThreads), pdl, stream, args.R,
                                args.w_norm, args.eps, n, args.ws->xn, 0u);
  if (err != cudaSuccess) return err;
  err = pdl::launch(gr_proj_kernel, dim3(int(ceil_div(lr, 4))), dim3(kProjThreads), pdl, stream,
                    args.ws->xn, args.w_down, 0, lr, hn, float(hc), args.ws->lo, 0u);
  if (err != cudaSuccess) return err;
  err = pdl::launch(gr_proj_kernel, dim3(int(ceil_div(hn, 4))), dim3(kProjThreads), pdl, stream,
                    args.ws->lo, args.w_up, 1, hn, lr, float(hc), args.ws->gated, 0u);
  if (err != cudaSuccess) return err;
  err = pdl::launch(gr_mix_kernel, dim3(int(ceil_div(n, kMixThreads))), dim3(kMixThreads), pdl, stream,
                    args.ws->xn, args.ws->gated, n, hc, args.mixed, 0u);
  if (err != cudaSuccess) return err;
  if (args.w_inject != nullptr)
    return pdl::launch(gr_proj_kernel, dim3(int(ceil_div(hc, 4))), dim3(kProjThreads), pdl, stream,
                       args.ws->xn, args.w_inject, 2, hc, hn, float(hc), args.inject, 0u);
  return cudaSuccess;
}

cudaError_t gr_write(GrWriteArgs args, cudaStream_t stream) {
  const long long hn = args.shapes.hc * args.shapes.n_embd;
  return pdl::launch(gr_write_kernel, dim3(int(ceil_div(hn, kMixThreads))), dim3(kMixThreads),
                     pdl::enabled("QWEN4_PDL"), stream, args.R, args.block_out, args.inject, args.shapes.n_embd,
                     args.shapes.hc, args.R_out, 0u);
}

}  // namespace oblinfer::arch::qwen4::kernels
