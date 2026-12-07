// Gated residual (hyper-connection) decode kernels of the Qwen4-35B-A3B, and their FP64 host oracles.
//
// Numerical semantics: the transformers 5.20.2 qwen4_exp modeling code, Qwen4ExpTextGatedResidual
// (modeling_qwen4_exp.py:994-1022, the ground truth the checkpoint ships with), transcribed and confirmed
// against basalt's gr.hpp (build_hc_mix / build_hc_combine). The residual is a STACK of `hc` streams, each
// `n_embd` wide - not one vector with a gate. `gr_read` collapses the stack to the one vector the mixer
// consumes and produces a per-stream injection; `gr_write` puts the block's output back into every stream,
// weighted per stream.
//
// The real model: n_embd = 2560, hc = 4, hc_lr = 320 (config defaults hc_count 4 / hc_lowrank 320; the
// kernels are shape-agnostic, the test pins the real geometry as one case).
//
//   gr_read  (build_hc_mix, one token):
//     xn[c]   = per-stream RMSNorm of R[c] (gamma stored as the RAW delta w; (1 + w) applied in fp32,
//               matching modeling_qwen4_exp.py:1333 - the checkpoint is the ground truth here)
//     lo[k]   = silu((xn . w_down[k]) / hc)          - the /hc is INSIDE the silu
//     gate[i] = sigmoid(lo . w_up[i])                - silu on lo, sigmoid on the gate, not swapped
//     mixed   = mean over streams of xn[c] * gate[c]  - mean, not sum (a factor of hc apart)
//     inject  = xn . w_inject                        - null for the FINAL mixer, which has no write-back
//   gr_write (build_hc_combine):
//     R_out[c] = R[c] + block_out * 2*sigmoid(inject[c] / hc)
//     The 2*sigmoid centres the gate on 1, so a zero injection is a plain residual add (asserted as a
//     property in the test, not as a value).
//
// Activations stay FP32 through the projections (the single-token MMVF contract); weights are BF16 as
// stored. The oracle keeps FP32 activations by default and can round them to BF16, so a BF16-activation
// reading is distinguishable from the contract (the rival-reading switches in GrOracleReading).
//
// Every kernel has a host oracle in gr_ref.cpp: the same chain in FP64. The kernels are fp32 with their
// own reduction orders, so oracle agreement is a tolerance, not a bit-match - the repo's twin pattern
// (qsa.h). The bit-identical contract inside the pack is between kernel entry points, never kernel-oracle.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace oblinfer::arch::qwen4::kernels {

// Geometry of the hyper-connection.
struct GrShapes {
  long long n_embd = 0;  // width of one residual stream
  long long hc = 0;      // number of streams in the stack
  long long hc_lr = 0;   // rank of the down/up bottleneck
};

// Scratch for gr_read. EXPLICIT and caller-owned, because the token path must make ZERO allocations: a
// hidden cudaMalloc on first use would satisfy every functional test and break graph capture. The base
// MUST be device memory - gr_workspace_init takes a raw pointer and does no checking.
//
//   xn    hc*n_embd floats   the activated streams
//   gated hc*n_embd floats   sigmoid gates, before the mean over streams
//   lo    hc_lr     floats   the SiLU bottleneck
struct GrWorkspace {
  float* xn = nullptr;
  float* gated = nullptr;
  float* lo = nullptr;
  size_t bytes = 0;  // set by gr_workspace_init; gr_read CHECKS it, so an under-sized buffer is loud
};

// Carves `base` (device memory, or null to size only) into `out`; returns the bytes needed. 16-byte
// aligned between regions.
size_t gr_workspace_bytes(const GrShapes& s);
void gr_workspace_init(const GrShapes& s, void* base, GrWorkspace& out);

// One token's mix + injection. R is (hc, n_embd) with n_embd fastest (stream c starts at c*n_embd).
// w_down (hc_lr, hc*n_embd) and w_up (hc*n_embd, hc_lr) are the MANIFEST layout: row-contiguous, taken
// exactly as stored. w_inject is (hc, hc*n_embd), or null for the final mixer (inject then untouched).
struct GrReadArgs {
  const float* R = nullptr;                     // [hc*n_embd] fp32
  const __nv_bfloat16* w_norm = nullptr;        // [hc*n_embd] gamma, the raw delta w; kernel applies 1+w
  const __nv_bfloat16* w_down = nullptr;        // [hc_lr, hc*n_embd]
  const __nv_bfloat16* w_up = nullptr;          // [hc*n_embd, hc_lr]
  const __nv_bfloat16* w_inject = nullptr;      // [hc, hc*n_embd] or null
  float eps = 0.0f;                             // rms_norm_eps
  GrShapes shapes;
  const GrWorkspace* ws = nullptr;              // carved from device memory
  float* mixed = nullptr;                       // [n_embd] out
  float* inject = nullptr;                      // [hc] out (null when w_inject is null)
};

cudaError_t gr_read(GrReadArgs args, cudaStream_t stream);
void gr_read_cpu(GrReadArgs args);

// The block output goes back into EVERY stream identically; only the weight is per-stream.
struct GrWriteArgs {
  const float* R = nullptr;          // [hc*n_embd]
  const float* block_out = nullptr;  // [n_embd] the sublayer's output
  const float* inject = nullptr;     // [hc] from gr_read
  GrShapes shapes;
  float* R_out = nullptr;            // [hc*n_embd] out (may alias R)
};

cudaError_t gr_write(GrWriteArgs args, cudaStream_t stream);
void gr_write_cpu(GrWriteArgs args);

// Which reading the oracle computes. All-default = the model's reading. The test flips each switch on a
// fixture and requires the rival to differ materially from the correct one, so a future refactor cannot
// silently slide onto a rival reading that still passes the equivalence gates (basalt gr_parity's six
// "details a prose reading gets wrong", minus the two the kernel-side property asserts cover).
struct GrOracleReading {
  bool per_stream_norm = true;    // false: one RMS over the whole hc*n_embd stack
  bool div_inside_silu = true;    // false: lo = silu(dot) / hc
  bool swap_silu_sigmoid = false; // true: sigmoid on lo, silu on the gate
  bool sum_over_streams = false;  // true: sum instead of mean (factor hc)
  bool bf16_activations = false;  // true: round xn and lo to BF16 before the projections
};

// The oracle itself: FP64 chain, writes float mixed/inject (the kernels' output type). `reading` defaults
// to the model's reading; gr_read_cpu is gr_read_oracle with it.
void gr_read_oracle(const GrReadArgs& args, const GrOracleReading& reading, float* mixed, float* inject);

}  // namespace oblinfer::arch::qwen4::kernels