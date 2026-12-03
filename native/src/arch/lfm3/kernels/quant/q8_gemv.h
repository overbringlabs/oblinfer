// Q8_0 decode GEMV over loader planes, EXACTLY reproducing llama.cpp's CUDA mmvq numerics
// (quantize.cu quantize_q8_1 + vecdotq.cuh vec_dot_q8_0_q8_1, read 2026-12-02):
//   per 32-elem block: amax = max|x| (f32), d32 = amax/127.0f, q = amax==0 ? 0 : roundf(x/d32),
//                      ds stores d as f16 -> the product scale is dx = f32(f16(d32))
//   block result: (dw * dx) * (float)sum_i(wq_i * xq_i)   [int32-exact dot; f16 dw from the block]
//   row = sum of block results (this lane's strided subset, then warp fold).
// Activations therefore take the same W8A8 rounding as llama's decode/prefill (mmq quantizes to
// q8_1 with identical d/q rules) — greedy-id parity with the serving reference requires it;
// the previous W8A16 exact-dequant variant measured 0.17-0.45 logit drift vs llama GPU.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace oblinfer::arch::lfm3 {

struct Q8GemvArgs {
  const std::int8_t* w = nullptr;     // [rows, cols]
  const std::uint16_t* sc = nullptr;  // f16 [rows, cols / 32]
  const float* x = nullptr;           // [cols]
  float* y = nullptr;                 // [rows]
  int rows = 0;
  int cols = 0;  // multiple of 32
  const float* rms_w = nullptr;       // if set, RMSNorm(x, rms_w, eps) then GEMV (fused)
  float rms_eps = 1e-5f;
};

// LFM3_Q8_GEMV_MODE: unset/"qonce" (default, quantize x once into smem) | "baseline" | "w4".
// qonce won 2026-12-03 A/B (plan 20261203 step 4): 353 vs 262 GB/s cold, e2e 121 vs 93 tok/s, ids 64/64.
cudaError_t q8_gemv(const Q8GemvArgs& args, cudaStream_t stream);
void q8_gemv_cpu(const Q8GemvArgs& args);  // same semantics, fp64 sum-of-exact-int-partials

// Prefill GEMM: y[m, row] = W[row] · x[m], m < M. x is [M, cols], y is [M, rows], both row-major.
// M=4/8: full-x smem (e2e default 8). M=1..128 otherwise: s8 m16n8k32 MMA tiles of 16x64.
// Same q8_1 numerics as q8_gemv.
// qx/qdx: optional pre-quantized activation buffers ([M, cols] int8 + [M, cols/32] f32; the
// GEMM quantizes x into them once, then every row tile reads them). Without them each tile
// redoes the same M x cols quantization, which is what made the prefill MMA latency bound.
struct Q8GemmArgs {
  const std::int8_t* w = nullptr;
  const std::uint16_t* sc = nullptr;
  const float* x = nullptr;  // [M, cols]
  float* y = nullptr;        // [M, rows]
  std::int8_t* qx = nullptr;   // [M, cols]   working buffer (written then read)
  float* qdx = nullptr;        // [M, cols/32]
  int rows = 0;
  int cols = 0;
  int M = 0;
};


cudaError_t q8_gemm(const Q8GemmArgs& args, cudaStream_t stream);
void q8_gemm_cpu(const Q8GemmArgs& args);

} // namespace oblinfer::arch::lfm3
