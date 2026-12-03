// Prefill GEMM bench: what one 512-token chunk costs on ONE card through the shipped decode GEMV, versus a
// batched pass that reads the same weight bytes once. Two batched forms are measured: a CUDA-core tiled GEMM
// (dequantize a weight tile into shared memory, FFMA every token against it) and an FP16 tensor-core form
// built on mma.sync.m16n8k16 over the same dequantized tile. A pure-read kernel gives the DRAM floor of the
// same bytes.
//
// Shapes are the checkpoint's own: the FP8 dense projections, the NVFP4 lm_head, and the NVFP4 routed experts
// as the grouped case a 512-token chunk produces (512 tokens x top-8 = 4096 token-expert pairs over 256
// experts, ~16 rows per expert — the shape an mmid-style kernel sees). Weights are synthetic; the shapes and
// byte counts are real. One card at a time. BENCH_M / BENCH_REPS / BENCH_SHAPE / BENCH_DEVICE narrow it down.
//
// The second half of the file measures the committed module (kernels/prefill) on the same bytes: the dense
// 128-row x 64-token tile in its fp32-FFMA and mma-f16 forms and the grouped expert path over a chunk's
// compaction, each at M = 8/64/128/512 with the DRAM floor of the bytes it reads beside it. BENCH_PROD picks a
// shape (in_proj_qkv / o_proj / router / lm_head / moe / narrow); BENCH_FP4_PROBE adds the native block-scaled
// FP4 mma reachability probe and its opcode rate.
//
//     /tmp/gpu-run.sh ./bench_prefill_gemm
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_fp8.h>

#include "arch/qwen35moe/kernels/batch/batch_moe.h"
#include "arch/qwen35moe/kernels/prefill/prefill_gemm.h"
#include "arch/qwen35moe/kernels/prefill/prefill_moe.h"
#include "arch/qwen35moe/kernels/prefill/prefill_tile.cuh"
#include "kernels/dense/dense_ops.h"
#include "kernels/quant/gemv.h"

namespace quant = oblinfer::kernels::quant;
namespace dense = oblinfer::kernels::dense;
namespace pk = oblinfer::arch::qwen35moe::kernels;

namespace {

#define CHECK(x)                                                                             \
  do {                                                                                       \
    const cudaError_t err__ = (x);                                                           \
    if (err__ != cudaSuccess) {                                                              \
      std::printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(err__)); \
      std::exit(1);                                                                          \
    }                                                                                        \
  } while (0)

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kKT = 64;                          // K columns of the weight tile held in shared memory
constexpr int kWPitchF = kKT + 4;                // float pitch: a warp's 8 rows must not share a bank column
constexpr int kXPitchF = 33;                     // token pitch of the staged activations
constexpr int kPitchH = kKT + 8;                 // half pitch (36 words): fragment lanes hit 32 distinct banks
constexpr int kRowsPerWarp = 8;                  // output rows one warp owns in the FFMA form
constexpr int kBlockRows = kWarps * kRowsPerWarp;  // 64 rows per block, both forms
constexpr int kTokensPerStep = 32;               // FFMA form: one token per lane at the widest setting

enum WeightType { kFp8 = 0, kNvfp4 = 1 };

// The decoders are the shipped GEMVs' own PTX: one instruction per two codes.
__device__ __forceinline__ uint32_t f16x2_e4m3x2(std::uint16_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}

__device__ __forceinline__ uint32_t f16x2_e2m1x2(std::uint8_t b) {
  uint32_t r;
  const uint32_t w = b;
  asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %1;\ncvt.rn.f16x2.e2m1x2 %0, b0;\n}"
      : "=r"(r)
      : "r"(w));
  return r;
}

__device__ __forceinline__ float e4m3_f(std::uint8_t c) {
  const int s = (c >> 7) & 1, e = (c >> 3) & 0xF, m = c & 7;
  if (e == 0xF && m == 7) return 0.0f;
  const float v = e == 0 ? float(m) * exp2f(-9.0f) : (1.0f + float(m) / 8.0f) * exp2f(float(e - 7));
  return s ? -v : v;
}

__device__ __forceinline__ float2 h2f(uint32_t h) {
  const __half2 v = *reinterpret_cast<const __half2*>(&h);
  return make_float2(__low2float(v), __high2float(v));
}

// ---- tile loaders ------------------------------------------------------------------------------------------

// ws[row][k] as FP32. One thread decodes eight consecutive columns of one row, so consecutive threads walk
// consecutive bytes of the weight tensor.
template <int WT>
__device__ __forceinline__ void load_w_f32(const std::uint8_t* w, const std::uint8_t* s, float* ws, int rows,
                                           int k0, int k) {
  constexpr int kGrp = kKT / 8;
  for (int i = threadIdx.x; i < rows * kGrp; i += kThreads) {
    const int r = i / kGrp;
    const int c = (i % kGrp) * 8;
    float* dst = ws + std::size_t(r) * kWPitchF + c;
    if constexpr (WT == kFp8) {
      const std::uint64_t raw = *reinterpret_cast<const std::uint64_t*>(w + std::size_t(r) * k + k0 + c);
      const std::uint16_t* p = reinterpret_cast<const std::uint16_t*>(&raw);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 v = h2f(f16x2_e4m3x2(p[q]));
        dst[2 * q] = v.x;
        dst[2 * q + 1] = v.y;
      }
    } else {
      const std::uint32_t raw = *reinterpret_cast<const std::uint32_t*>(w + std::size_t(r) * (k / 2) +
                                                                        (k0 + c) / 2);
      const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(&raw);
      const __half2 sb = __float2half2_rn(e4m3_f(s[std::size_t(r) * (k / 16) + (k0 + c) / 16]));
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t h = f16x2_e2m1x2(p[q]);
        const __half2 m = __hmul2(*reinterpret_cast<const __half2*>(&h), sb);
        dst[2 * q] = __low2float(m);
        dst[2 * q + 1] = __high2float(m);
      }
    }
  }
}

// ws[row][k/2] as FP16 pairs for the mma form: one half2 per thread.
template <int WT>
__device__ __forceinline__ void load_w_f16(const std::uint8_t* w, const std::uint8_t* s, uint32_t* ws, int rows,
                                           int k0, int k) {
  constexpr int kGrp = kKT / 2;
  for (int i = threadIdx.x; i < rows * kGrp; i += kThreads) {
    const int r = i / kGrp;
    const int c = (i % kGrp) * 2;
    uint32_t out;
    if constexpr (WT == kFp8) {
      const std::uint16_t pair = std::uint16_t(w[std::size_t(r) * k + k0 + c]) |
                                 (std::uint16_t(w[std::size_t(r) * k + k0 + c + 1]) << 8);
      out = f16x2_e4m3x2(pair);
    } else {
      const std::uint8_t byte = w[std::size_t(r) * (k / 2) + (k0 + c) / 2];
      const __half2 sb = __float2half2_rn(e4m3_f(s[std::size_t(r) * (k / 16) + (k0 + c) / 16]));
      const uint32_t h = f16x2_e2m1x2(byte);
      const __half2 m = __hmul2(*reinterpret_cast<const __half2*>(&h), sb);
      out = *reinterpret_cast<const uint32_t*>(&m);
    }
    ws[std::size_t(r) * (kPitchH / 2) + c / 2] = out;
  }
}

// xs[k][token] as FP32: transposed on the way in, so the inner loop's activation read is one LDS per column
// with the 32 lanes on consecutive banks.
__device__ __forceinline__ void load_x_f32(const float* x, float* xs, int m_count, int k0, int k) {
  for (int i = threadIdx.x; i < kTokensPerStep * (kKT / 4); i += kThreads) {
    const int mt = i / (kKT / 4);
    const int c = (i % (kKT / 4)) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (mt < m_count) v = *reinterpret_cast<const float4*>(x + std::size_t(mt) * k + k0 + c);
    float* col = xs + std::size_t(c) * kXPitchF + mt;
    col[0] = v.x;
    col[kXPitchF] = v.y;
    col[2 * kXPitchF] = v.z;
    col[3 * kXPitchF] = v.w;
  }
}

// ---- variant B: tiled FFMA, one read of the weights for the whole token range ------------------------------
//
// The block owns kBlockRows rows, TPS tokens per pass and the full K range across k-tiles; grid.y walks the
// tokens and grid.z the experts of a grouped block. With TPS = 32 a lane holds kRowsPerWarp accumulators for
// one token and per K column issues 8 broadcast weight LDS.128, one activation LDS and 32 FFMA. With TPS = 16
// two lanes split the rows of a token so no lane idles, which is the grouped expert case.
template <int WT, int TPS>
__global__ __launch_bounds__(kThreads) void gemm_ffma(const std::uint8_t* __restrict__ w,
                                                      const std::uint8_t* __restrict__ sc,
                                                      const float* __restrict__ x, float* __restrict__ y,
                                                      float scale, int n_total, int k, int mpe,
                                                      int rows_per_expert) {
  constexpr int kRowsPerLane = kRowsPerWarp / (kTokensPerStep / TPS);
  __shared__ float ws[kBlockRows][kWPitchF];
  __shared__ float xs[kKT][kXPitchF];
  const int e = blockIdx.z;
  const int n0 = blockIdx.x * kBlockRows;
  const int rows = min(kBlockRows, rows_per_expert - n0);
  const int m0 = blockIdx.y * TPS;
  const int m_count = min(TPS, mpe - m0);
  const std::uint8_t* we = w + (std::size_t(e) * rows_per_expert + n0) * (WT == kFp8 ? k : k / 2);
  const std::uint8_t* se = sc ? sc + (std::size_t(e) * rows_per_expert + n0) * (k / 16) : nullptr;
  const float* xe = x + std::size_t(e * mpe + m0) * k;
  float* ye = y + std::size_t(e * mpe + m0) * n_total;

  const int token = threadIdx.x % TPS;      // lanes repeat over the row split
  const int roff = (threadIdx.x / TPS) % (kRowsPerWarp / kRowsPerLane);
  const int rbase = (threadIdx.x >> 5) * kRowsPerWarp + roff * kRowsPerLane;
  float acc[kRowsPerLane] = {};

  for (int k0 = 0; k0 < k; k0 += kKT) {
    load_w_f32<WT>(we, se, &ws[0][0], rows, k0, k);
    load_x_f32(xe, &xs[0][0], m_count, k0, k);
    __syncthreads();
    if (token < m_count) {
#pragma unroll
      for (int c = 0; c < kKT; c += 4) {
#pragma unroll
        for (int r = 0; r < kRowsPerLane; ++r) {
          const float4 wv = *reinterpret_cast<const float4*>(&ws[rbase + r][c]);
          const float* xp = &xs[c][token];
          acc[r] += wv.x * xp[0] + wv.y * xp[kXPitchF] + wv.z * xp[2 * kXPitchF] + wv.w * xp[3 * kXPitchF];
        }
      }
    }
    __syncthreads();
  }
  if (token < m_count) {
#pragma unroll
    for (int r = 0; r < kRowsPerLane; ++r) {
      ye[std::size_t(token) * n_total + n0 + rbase + r] = acc[r] * scale;
    }
  }
}

// ---- variant C: the same weight tile through mma.sync.m16n8k16 ---------------------------------------------
//
// Warp w takes output rows [8w, 8w+8) and a 16-token slice. Both operands are K-contiguous — the checkpoint
// stores weights row-major and activations are [token][column] — so every fragment register is one aligned
// half2 load: A from the staged token tile, B from the dequantized weight tile.
template <int WT, int MMA_TOKENS>
__global__ __launch_bounds__(kThreads) void gemm_mma(const std::uint8_t* __restrict__ w,
                                                     const std::uint8_t* __restrict__ sc,
                                                     const __half* __restrict__ x, float* __restrict__ y,
                                                     float scale, int n_total, int k, int mpe,
                                                     int rows_per_expert) {
  __shared__ uint32_t ws[kBlockRows][kPitchH / 2];
  __shared__ __half xs[MMA_TOKENS][kPitchH];
  const int e = blockIdx.z;
  const int n0 = blockIdx.x * kBlockRows;
  const int rows = min(kBlockRows, rows_per_expert - n0);
  const int m0 = blockIdx.y * MMA_TOKENS;
  const int m_count = min(MMA_TOKENS, mpe - m0);
  const std::uint8_t* we = w + (std::size_t(e) * rows_per_expert + n0) * (WT == kFp8 ? k : k / 2);
  const std::uint8_t* se = sc ? sc + (std::size_t(e) * rows_per_expert + n0) * (k / 16) : nullptr;
  const __half* xe = x + std::size_t(e * mpe + m0) * k;
  float* ye = y + std::size_t(e * mpe + m0) * n_total;

  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int row_base = (threadIdx.x >> 5) * 8;
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

  for (int k0 = 0; k0 < k; k0 += kKT) {
    load_w_f16<WT>(we, se, &ws[0][0], rows, k0, k);
    // A 16x64 slice of the activations: one uint4 per thread over the first 128 threads.
    for (int i = threadIdx.x; i < MMA_TOKENS * (kKT / 8); i += kThreads) {
      const int mt = i / (kKT / 8);
      const int c = (i % (kKT / 8)) * 8;
      if (mt < m_count) {
        *reinterpret_cast<uint4*>(&xs[mt][c]) = *reinterpret_cast<const uint4*>(xe + std::size_t(mt) * k + k0 + c);
      } else {
        *reinterpret_cast<uint4*>(&xs[mt][c]) = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kKT; kk += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&xs[g][kk + 2 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&xs[g + 8][kk + 2 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&xs[g][kk + 8 + 2 * t]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&xs[g + 8][kk + 8 + 2 * t]);
      const uint32_t b0 = ws[row_base + g][(kk + 2 * t) / 2];
      const uint32_t b1 = ws[row_base + g][(kk + 8 + 2 * t) / 2];
      asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
          "{%0, %1, %2, %3};"
          : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __syncthreads();
  }
  // C is 16(m=tokens) x 8(n=output rows): the lane holds rows {g, g+8} of the token range at columns
  // {2t, 2t+1} of this warp's eight rows.
  {
    const int r0 = n0 + row_base + 2 * t;
    if (g < m_count) ye[std::size_t(g) * n_total + r0] = d0 * scale;
    if (g < m_count) ye[std::size_t(g) * n_total + r0 + 1] = d1 * scale;
    if (g + 8 < m_count) ye[std::size_t(g + 8) * n_total + r0] = d2 * scale;
    if (g + 8 < m_count) ye[std::size_t(g + 8) * n_total + r0 + 1] = d3 * scale;
  }
}

// ---- variant E: raw e4m3 mma.sync.m16n8k32 RATE PROBE --------------------------------------------------------
//
// Ceiling for the fp8-native staging the qkv/o_proj planes would use: same tile shape as C but weights
// stage as RAW bytes (no dequant ALU, half the shared traffic) and feed m16n8k32.e4m3 directly. Values are
// garbage (the activation operand reinterprets fp16 tile bytes as e4m3 codes) — this measures pipe+smem
// throughput only; integration requires the fragment selftest treatment variant C got. kKT=64 halves =>
// two mma steps per staged tile.
__global__ __launch_bounds__(kThreads) void gemm_mma_fp8(const std::uint8_t* __restrict__ w,
                                                         const __half* __restrict__ x, float* __restrict__ y,
                                                         int n_total, int k, int mpe, int rows_per_expert) {
  __shared__ std::uint8_t ws8[kBlockRows][kKT];
  __shared__ __half xs[16][kPitchH];
  const int e = blockIdx.z;
  const int n0 = blockIdx.x * kBlockRows;
  const int rows = min(kBlockRows, rows_per_expert - n0);
  const int m0 = blockIdx.y * 16;
  const int m_count = min(16, mpe - m0);
  const std::uint8_t* we = w + (std::size_t(e) * rows_per_expert + n0) * k;
  const __half* xe = x + std::size_t(e * mpe + m0) * k;
  float* ye = y + std::size_t(e * mpe + m0) * n_total;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int row_base = (threadIdx.x >> 5) * 8;
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  for (int k0 = 0; k0 < k; k0 += kKT) {
    for (int i = threadIdx.x; i < rows * (kKT / 4); i += kThreads) {
      const int r = i / (kKT / 4);
      const int c = (i % (kKT / 4)) * 4;
      if (r < rows) *reinterpret_cast<uint32_t*>(&ws8[r][c]) = *reinterpret_cast<const uint32_t*>(we + std::size_t(r) * k + k0 + c);
    }
    for (int i = threadIdx.x; i < 16 * (kKT / 16); i += kThreads) {  // fp16 tile bytes double-cover the fp8 window
      const int mt = i / (kKT / 16);
      const int c = (i % (kKT / 16)) * 8;
      if (mt < m_count) *reinterpret_cast<uint4*>(&xs[mt][c]) = *reinterpret_cast<const uint4*>(xe + std::size_t(mt) * k + k0 + c);
      else *reinterpret_cast<uint4*>(&xs[mt][c]) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    auto* xs8 = reinterpret_cast<std::uint8_t*>(&xs[0][0]);
#pragma unroll
    for (int kk = 0; kk < kKT; kk += 32) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&xs8[g * kPitchH * 2 + kk + 4 * t]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&xs8[(g + 8) * kPitchH * 2 + kk + 4 * t]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&xs8[g * kPitchH * 2 + kk + 16 + 4 * t]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&xs8[(g + 8) * kPitchH * 2 + kk + 16 + 4 * t]);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&ws8[row_base + g][kk + 4 * t]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&ws8[row_base + g][kk + 16 + 4 * t]);
      asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
          "{%0, %1, %2, %3};"
          : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __syncthreads();
  }
  {
    const int r0 = n0 + row_base + 2 * t;
    if (g < m_count) ye[std::size_t(g) * n_total + r0] = d0;
    if (g < m_count) ye[std::size_t(g) * n_total + r0 + 1] = d1;
    if (g + 8 < m_count) ye[std::size_t(g + 8) * n_total + r0] = d2;
    if (g + 8 < m_count) ye[std::size_t(g + 8) * n_total + r0 + 1] = d3;
  }
}

// ---- fp8 m16n8k32 fragment self-test (Fp8Mma integration gate, 2026-12-02) -----------------------------------
//
// A[16][32] and B[32][8] hold values from the four-bit exact alphabet {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}
// (bench_exchange's trick), so every product and every 32-term sum is EXACT in fp32: the mma result must
// match a CPU fp32 reference bitwise. Any lane/k-group mixup in the fragment map shows as a wrong number,
// not a rounding difference.
__device__ __forceinline__ std::uint8_t e4m3_encode(float v) {
  return (std::uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

__global__ void fp8_mma_selftest(const std::uint8_t* a8, const std::uint8_t* b8n, float* out) {
  // a8: [m][k] row-major 16x32. b8n: [n][k] ROW-major (the .col operand transposed into storage order) —
  // four consecutive k-bytes per fragment register, 4-aligned. (First draft indexed [k][n] and took
  // misaligned uint32 loads at stride-8 offsets: illegal address — the selftest earned its keep.)
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&a8[g * 32 + 4 * t]);
  const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&a8[(g + 8) * 32 + 4 * t]);
  const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&a8[g * 32 + 16 + 4 * t]);
  const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&a8[(g + 8) * 32 + 16 + 4 * t]);
  const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&b8n[g * 32 + 4 * t]);
  const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&b8n[g * 32 + 16 + 4 * t]);
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  out[g * 8 + 2 * t] = d0;
  out[g * 8 + 2 * t + 1] = d1;
  out[(g + 8) * 8 + 2 * t] = d2;
  out[(g + 8) * 8 + 2 * t + 1] = d3;
}

// Stage-through variant: floats in, quantized by the PRODUCTION x16_e4m3 word packing, then the same mma.
// Reference = CPU fp32 over the DECODED bytes (exact), so a pack-order slip fails bitwise (the parity test
// measured ~0.4 rel through the walk while this selftest passed — the quantizer was untested).
__device__ __forceinline__ void x16_e4m3_walkpack(const float* src, std::uint32_t* dst4) {
  std::uint16_t c[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(c[q]) : "f"(src[2 * q + 1]), "f"(src[2 * q]));
  }
  for (int q = 0; q < 4; ++q) dst4[q] = std::uint32_t(c[2 * q]) | (std::uint32_t(c[2 * q + 1]) << 16);
}

__global__ void fp8_stage_selftest(const float* fa, const float* fbt, const float* ref, int* bad) {
  __shared__ std::uint8_t a8[16 * 32];
  __shared__ std::uint8_t b8[8 * 32];
  // 16-column groups through the PRODUCTION pack order (2 groups per row of 32, 24 rows).
  for (int task = int(threadIdx.x); task < 24 * 2; task += int(blockDim.x)) {
    const int r = task >> 1, h = task & 1;
    std::uint32_t w4[4];
    if (r < 16) {
      x16_e4m3_walkpack(fa + r * 32 + h * 16, w4);
      memcpy(&a8[r * 32 + h * 16], w4, 16);
    } else {
      x16_e4m3_walkpack(fbt + (r - 16) * 32 + h * 16, w4);
      memcpy(&b8[(r - 16) * 32 + h * 16], w4, 16);
    }
  }
  __syncthreads();
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&a8[g * 32 + 4 * t]);
  const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&a8[(g + 8) * 32 + 4 * t]);
  const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&a8[g * 32 + 16 + 4 * t]);
  const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&a8[(g + 8) * 32 + 16 + 4 * t]);
  const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&b8[g * 32 + 4 * t]);
  const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&b8[g * 32 + 16 + 4 * t]);
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  if (d0 != ref[g * 8 + 2 * t]) atomicAdd(bad, 1);
  if (d1 != ref[g * 8 + 2 * t + 1]) atomicAdd(bad, 1);
  if (d2 != ref[(g + 8) * 8 + 2 * t]) atomicAdd(bad, 1);
  if (d3 != ref[(g + 8) * 8 + 2 * t + 1]) atomicAdd(bad, 1);
}

// ---- fragment-layout self-test for variant C ----------------------------------------------------------------
//
// A one-warp mma with A[m][k] = (k == m) and W[n][k] = 100n + k, so a correct C[m][n] must read 100n + m and
// any mixup of the lane-to-element mapping shows up as a wrong (m, n). The four combinations of the two
// plausible B loads and the two plausible D stores are run one after the other; only the right one decodes.
template <int BMAP, int DMAP>
__global__ void mma_selftest(float* out) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  auto A = [&](int m, int k) { return __float2half(k == m ? 1.f : 0.f); };
  auto W = [&](int n, int k) { return __float2half(float(100 * n + k)); };
  uint32_t a0, a1, a2, a3, b0, b1;
  {
    __half2 h0 = make_half2(A(g, 2 * t), A(g, 2 * t + 1));
    __half2 h1 = make_half2(A(g + 8, 2 * t), A(g + 8, 2 * t + 1));
    __half2 h2 = make_half2(A(g, 2 * t + 8), A(g, 2 * t + 8 + 1));
    __half2 h3 = make_half2(A(g + 8, 2 * t + 8), A(g + 8, 2 * t + 8 + 1));
    a0 = *reinterpret_cast<uint32_t*>(&h0);
    a1 = *reinterpret_cast<uint32_t*>(&h1);
    a2 = *reinterpret_cast<uint32_t*>(&h2);
    a3 = *reinterpret_cast<uint32_t*>(&h3);
  }
  if constexpr (BMAP == 0) {  // the pair runs along K at row n = g
    __half2 h0 = make_half2(W(g, 2 * t), W(g, 2 * t + 1));
    __half2 h1 = make_half2(W(g, 2 * t + 8), W(g, 2 * t + 8 + 1));
    b0 = *reinterpret_cast<uint32_t*>(&h0);
    b1 = *reinterpret_cast<uint32_t*>(&h1);
  } else {  // the pair runs along K at row n = 2t
    __half2 h0 = make_half2(W(2 * t, g), W(2 * t, g + 1));
    __half2 h1 = make_half2(W(2 * t, g + 8), W(2 * t, g + 8 + 1));
    b0 = *reinterpret_cast<uint32_t*>(&h0);
    b1 = *reinterpret_cast<uint32_t*>(&h1);
  }
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  if constexpr (DMAP == 0) {
    out[g * 8 + 2 * t] = d0;
    out[g * 8 + 2 * t + 1] = d1;
    out[(g + 8) * 8 + 2 * t] = d2;
    out[(g + 8) * 8 + 2 * t + 1] = d3;
  } else {
    out[2 * t * 16 + g] = d0;
    out[(2 * t + 1) * 16 + g] = d1;
    out[2 * t * 16 + g + 8] = d2;
    out[(2 * t + 1) * 16 + g + 8] = d3;
  }
}

void mma_layout_probe() {
  float* d = nullptr;
  CHECK(cudaMalloc(&d, 16 * 8 * 4));
  std::vector<float> h(16 * 8);
  std::printf("mma layout probe (a correct mapping gives y[m][n] = 100n + m):\n");
  const char* bnames[2] = {"B pair along K at row n=g", "B pair along K at row n=2t"};
  const char* dnames[2] = {"D store (m=g, n=2t)", "D store (m=2t, n=g)"};
  for (int bm = 0; bm < 2; ++bm) {
    for (int dm = 0; dm < 2; ++dm) {
      CHECK(cudaMemset(d, 0, 16 * 8 * 4));
      if (bm == 0 && dm == 0) mma_selftest<0, 0><<<1, 32>>>(d);
      if (bm == 0 && dm == 1) mma_selftest<0, 1><<<1, 32>>>(d);
      if (bm == 1 && dm == 0) mma_selftest<1, 0><<<1, 32>>>(d);
      if (bm == 1 && dm == 1) mma_selftest<1, 1><<<1, 32>>>(d);
      CHECK(cudaDeviceSynchronize());
      CHECK(cudaMemcpy(h.data(), d, 16 * 8 * 4, cudaMemcpyDeviceToHost));
      int hits = 0;
      double worst = 0;
      for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 8; ++n) {
          const float want = float(100 * n + m);
          if (h[m * 8 + n] == want) ++hits;
          worst = std::max(worst, std::fabs(double(h[m * 8 + n] - want)));
        }
      }
      std::printf("  %-28s + %-20s : %2d/128 exact, max err %.0f\n", bnames[bm], dnames[dm], hits, worst);
    }
  }
  CHECK(cudaFree(d));

  // fp8 m16n8k32 map: alphabet values keep every product and 32-term sum exact in fp32, so the kernel
  // result must equal the host fp32 reference BITWISE (2026-12-02, Fp8Mma gate).
  {
    static const float alpha[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                    -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f, 0.5f};
    std::vector<std::uint8_t> ha(16 * 32), hb(8 * 32);
    std::vector<float> fa(16 * 32), fbt(8 * 32), ref(16 * 8);
    std::uint32_t s = 0x9e3779b9u;
    for (auto& v : fa) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; v = alpha[s & 15]; }
    for (auto& v : fbt) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; v = alpha[s & 15]; }
    for (std::size_t i = 0; i < fa.size(); ++i) ha[i] = (std::uint8_t)__nv_cvt_float_to_fp8(fa[i], __NV_SATFINITE, __NV_E4M3);
    for (std::size_t i = 0; i < fbt.size(); ++i) hb[i] = (std::uint8_t)__nv_cvt_float_to_fp8(fbt[i], __NV_SATFINITE, __NV_E4M3);
    for (int m = 0; m < 16; ++m)
      for (int n = 0; n < 8; ++n) {
        float acc = 0.f;
        for (int kk = 0; kk < 32; ++kk) acc += fa[m * 32 + kk] * fbt[n * 32 + kk];
        ref[m * 8 + n] = acc;
      }
    std::uint8_t *da = nullptr, *db = nullptr;
    float* dd = nullptr;
    CHECK(cudaMalloc(&da, ha.size()));
    CHECK(cudaMalloc(&db, hb.size()));
    CHECK(cudaMalloc(&dd, ref.size() * 4));
    CHECK(cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice));
    fp8_mma_selftest<<<1, 32>>>(da, db, dd);
    CHECK(cudaDeviceSynchronize());
    std::vector<float> got(ref.size());
    CHECK(cudaMemcpy(got.data(), dd, got.size() * 4, cudaMemcpyDeviceToHost));
    int exact = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) exact += got[i] == ref[i];
    std::printf("  fp8 m16n8k32 fragment map: %d/128 BITWISE exact%s\n", exact,
                exact == 128 ? "" : "  <-- layout WRONG, do not integrate Fp8Mma");
    // Stage-through: same inputs via the PRODUCTION quantizer word packing.
    float *dfa = nullptr, *dfb = nullptr, *dref = nullptr;
    int* dbad = nullptr;
    CHECK(cudaMalloc(&dfa, fa.size() * 4));
    CHECK(cudaMalloc(&dfb, fbt.size() * 4));
    CHECK(cudaMalloc(&dref, ref.size() * 4));
    CHECK(cudaMalloc(&dbad, 4));
    CHECK(cudaMemcpy(dfa, fa.data(), fa.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dfb, fbt.data(), fbt.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dref, ref.data(), ref.size() * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(dbad, 0, 4));
    fp8_stage_selftest<<<1, 64>>>(dfa, dfb, dref, dbad);
    CHECK(cudaDeviceSynchronize());
    int nbad = -1;
    CHECK(cudaMemcpy(&nbad, dbad, 4, cudaMemcpyDeviceToHost));
    std::printf("  fp8 stage-through (production pack): %d/128 mismatches%s\n", nbad,
                nbad == 0 ? "" : "  <-- quantizer word order WRONG");
    CHECK(cudaFree(dfa));
    CHECK(cudaFree(dfb));
    CHECK(cudaFree(dref));
    CHECK(cudaFree(dbad));
    CHECK(cudaFree(da));
    CHECK(cudaFree(db));
    CHECK(cudaFree(dd));
  }
}

// ---- variant D: the DRAM floor for the same bytes ------------------------------------------------------------
__global__ void read_only(const uint4* p, std::size_t n4, float* out) {
  const std::size_t i0 = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  uint32_t acc = 0;
  for (std::size_t i = i0; i < n4; i += stride) {
    const uint4 v = p[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xdeadbeefu) *out = 1.0f;
}

struct Shape {
  const char* name;
  int type;
  int n;       // output rows (per expert for a grouped block)
  int k;       // input width
  int experts;
  int mpe;     // token rows per expert in the grouped form
};

struct Buffers {
  std::uint8_t* w = nullptr;
  std::uint8_t* s = nullptr;
  float* x = nullptr;
  __half* xh = nullptr;
  float* y = nullptr;
  float* ref = nullptr;
  std::size_t wbytes = 0;
  std::size_t sbytes = 0;
};

Buffers alloc(const Shape& sh, int m_rows) {
  Buffers b;
  const int rows = sh.n * sh.experts;
  b.wbytes = std::size_t(rows) * (sh.type == kFp8 ? sh.k : sh.k / 2);
  b.sbytes = sh.type == kNvfp4 ? std::size_t(rows) * (sh.k / 16) : 0;
  CHECK(cudaMalloc(&b.w, b.wbytes + 256));
  if (b.sbytes) CHECK(cudaMalloc(&b.s, b.sbytes + 256));
  CHECK(cudaMalloc(&b.x, std::size_t(m_rows) * sh.k * 4));
  CHECK(cudaMalloc(&b.xh, std::size_t(m_rows) * sh.k * 2));
  CHECK(cudaMalloc(&b.y, std::size_t(m_rows) * sh.n * 4));
  CHECK(cudaMalloc(&b.ref, std::size_t(m_rows) * sh.n * 4));
  std::vector<std::uint8_t> host(std::max(b.wbytes, b.sbytes));
  for (std::size_t i = 0; i < host.size(); ++i) host[i] = std::uint8_t((i * 1103515245u + 12345u) >> 13);
  if (sh.type == kFp8) {
    for (auto& v : host) v = std::uint8_t(0x30 + (v & 0x0F));  // e4m3 magnitudes 1.00-1.875
  } else {
    for (auto& v : host) v = std::uint8_t(v & 0x77);  // e2m1 pairs, positive magnitudes only
  }
  CHECK(cudaMemcpy(b.w, host.data(), b.wbytes, cudaMemcpyHostToDevice));
  if (b.sbytes) {
    std::vector<std::uint8_t> hs(b.sbytes);
    for (std::size_t i = 0; i < hs.size(); ++i) hs[i] = std::uint8_t(0x38 + (i & 3));  // 1.00-1.375
    CHECK(cudaMemcpy(b.s, hs.data(), b.sbytes, cudaMemcpyHostToDevice));
  }
  std::vector<float> hx(std::size_t(m_rows) * sh.k);
  for (std::size_t i = 0; i < hx.size(); ++i) hx[i] = float(((i * 2654435761u) >> 24) % 253) / 126.f - 1.f;
  CHECK(cudaMemcpy(b.x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
  std::vector<__half> hxh(hx.size());
  for (std::size_t i = 0; i < hx.size(); ++i) hxh[i] = __float2half(hx[i]);
  CHECK(cudaMemcpy(b.xh, hxh.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  return b;
}

void free_bufs(Buffers& b) {
  cudaFree(b.w);
  cudaFree(b.s);
  cudaFree(b.x);
  cudaFree(b.xh);
  cudaFree(b.y);
  cudaFree(b.ref);
  b = Buffers{};
}

double time_ms(const std::function<void()>& run, int reps) {
  run();
  cudaEvent_t a, b;
  CHECK(cudaEventCreate(&a));
  CHECK(cudaEventCreate(&b));
  CHECK(cudaEventRecord(a));
  for (int i = 0; i < reps; ++i) run();
  CHECK(cudaEventRecord(b));
  CHECK(cudaEventSynchronize(b));
  float ms = 0;
  CHECK(cudaEventElapsedTime(&ms, a, b));
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return double(ms) / reps;
}

// Max relative difference over a strided sample: a wrong fragment layout must show up as a number.
double rel_diff(const float* a, const float* b, std::size_t n) {
  std::vector<float> ha(4096), hb(4096);
  const std::size_t step = std::max<std::size_t>(1, n / 4096);
  double worst = 0;
  for (std::size_t off = 0; off < n; off += step) {
    const std::size_t cnt = std::min<std::size_t>(4096, n - off);
    CHECK(cudaMemcpy(ha.data(), a + off, cnt * 4, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hb.data(), b + off, cnt * 4, cudaMemcpyDeviceToHost));
    double denom = 0;
    for (std::size_t i = 0; i < cnt; ++i) denom = std::max(denom, std::fabs(double(hb[i])));
    if (denom == 0) denom = 1;
    for (std::size_t i = 0; i < cnt; ++i)
      worst = std::max(worst, std::fabs(double(ha[i]) - double(hb[i])) / denom);
  }
  return worst;
}

void run_shape(const Shape& sh, int m_chunk, int reps) {
  // A grouped shape carries mpe tokens per expert; a dense one carries the whole chunk in expert 0.
  const int mpe = sh.experts > 1 ? sh.mpe : m_chunk;
  const int m_rows = mpe * sh.experts;
  Buffers b = alloc(sh, m_rows);
  const double wbytes = double(b.wbytes) + double(b.sbytes);
  const double pair_bytes = double(sh.n) * (sh.type == kFp8 ? sh.k + 0.0 : sh.k / 2.0 + sh.k / 16.0);
  const int tiles = (sh.n + kBlockRows - 1) / kBlockRows;
  const int tps = mpe >= 32 ? 32 : 16;
  const int yb = (mpe + tps - 1) / tps;
  const int yc = (mpe + 15) / 16;

  // One launch of each batched form over `mrows` tokens per expert, into `out`.
  auto launch_b = [&](int mrows, float* out) {
    const dim3 g(tiles, (mrows + tps - 1) / tps, sh.experts);
    if (sh.type == kFp8) {
      if (tps == 32) {
        gemm_ffma<kFp8, 32><<<g, kThreads>>>(b.w, nullptr, b.x, out, 1.0f, sh.n, sh.k, mrows, sh.n);
      } else {
        gemm_ffma<kFp8, 16><<<g, kThreads>>>(b.w, nullptr, b.x, out, 1.0f, sh.n, sh.k, mrows, sh.n);
      }
    } else if (tps == 32) {
      gemm_ffma<kNvfp4, 32><<<g, kThreads>>>(b.w, b.s, b.x, out, 1.0f, sh.n, sh.k, mrows, sh.n);
    } else {
      gemm_ffma<kNvfp4, 16><<<g, kThreads>>>(b.w, b.s, b.x, out, 1.0f, sh.n, sh.k, mrows, sh.n);
    }
  };
  auto launch_c = [&](int mrows, float* out) {
    const dim3 g(tiles, (mrows + 15) / 16, sh.experts);
    if (sh.type == kFp8) {
      gemm_mma<kFp8, 16><<<g, kThreads>>>(b.w, nullptr, b.xh, out, 1.0f, sh.n, sh.k, mrows, sh.n);
    } else {
      gemm_mma<kNvfp4, 16><<<g, kThreads>>>(b.w, b.s, b.xh, out, 1.0f, sh.n, sh.k, mrows, sh.n);
    }
  };
  auto gemv_once = [&](float* out) {
    if (sh.type == kFp8) {
      const quant::Fp8GemvArgs a{b.w, 1.0f, b.x, out, sh.n, sh.k};
      CHECK(quant::fp8_gemv(a, 0));
    } else {
      const quant::Nvfp4GemvArgs a{b.w, b.s, 1.0f, b.x, out, sh.n, sh.k};
      CHECK(quant::nvfp4_gemv(a, 0));
    }
  };

  std::printf("\n%s  %s [%d, %d]  experts %d  tokens/expert %d  chunk %d tokens  weights %.1f MB\n", sh.name,
              sh.type == kFp8 ? "FP8 " : "FP4 ", sh.n, sh.k, sh.experts, mpe, m_chunk, wbytes / 1e6);

  double ms_d = 0;
  {
    float* sink = nullptr;
    CHECK(cudaMalloc(&sink, 4));
    const std::size_t n4 = b.wbytes / 16;
    ms_d = time_ms([&] { read_only<<<2048, kThreads>>>(reinterpret_cast<const uint4*>(b.w), n4, sink); }, reps);
    CHECK(cudaFree(sink));
  }
  const double gbs_d = wbytes / (ms_d / 1e3) / 1e9;

  // A: the shipped decode GEMV, once per token-expert pair of the chunk.
  const double ms_call = time_ms([&] { gemv_once(b.y); }, reps);
  const double pairs = sh.experts > 1 ? double(m_chunk) * 8 : double(m_chunk);
  const double ms_a = ms_call * pairs;
  const double floor_a = ms_d * (pair_bytes * pairs) / wbytes;
  std::printf("  A gemv-per-token %6.3f ms/call  chunk %8.2f ms  %7.1f tok/s  %.0f GB/s traffic (%.0fx its floor)\n",
              ms_call, ms_a, m_chunk / (ms_a / 1e3), pair_bytes * pairs / (ms_a / 1e3) / 1e9, ms_a / floor_a);

  const double ms_b = time_ms([&] { launch_b(mpe, b.y); }, reps);
  std::printf("  B tiled-ffma     %8.3f ms  %7.1f tok/s  %6.0f GFLOP/s  %4.0f GB/s  %3.0f%% of the read floor\n",
              ms_b, m_chunk / (ms_b / 1e3), 2.0 * pairs * sh.n * sh.k / (ms_b / 1e3) / 1e9,
              wbytes / (ms_b / 1e3) / 1e9, 100.0 * ms_d / ms_b);

  const double ms_c = time_ms([&] { launch_c(mpe, b.y); }, reps);
  std::printf("  C mma-f16        %8.3f ms  %7.1f tok/s  %6.0f GFLOP/s  %4.0f GB/s\n", ms_c,
              m_chunk / (ms_c / 1e3), 2.0 * pairs * sh.n * sh.k / (ms_c / 1e3) / 1e9, wbytes / (ms_c / 1e3) / 1e9);
  if (sh.type == kFp8) {  // E: fp8-native tile ceiling (rate probe only, see kernel comment)
    const dim3 ge(tiles, (mpe + 15) / 16, sh.experts);
    const double ms_e = time_ms(
        [&] { gemm_mma_fp8<<<ge, kThreads>>>(b.w, b.xh, b.y, sh.n, sh.k, mpe, sh.n); }, reps);
    std::printf("  E mma-fp8 PROBE  %8.3f ms  %7.1f tok/s  %6.0f GFLOP/s  %4.0f GB/s  (%.2fx C)\n", ms_e,
                m_chunk / (ms_e / 1e3), 2.0 * pairs * sh.n * sh.k / (ms_e / 1e3) / 1e9,
                wbytes / (ms_e / 1e3) / 1e9, ms_c / ms_e);
  }
  std::printf("  D read-only      %8.3f ms for %.1f MB = %.0f GB/s\n", ms_d, wbytes / 1e6, gbs_d);
  (void)yb;
  (void)yc;

  // Correctness against the shipped GEMV on the same bytes: one token through expert 0 / the dense tensor.
  CHECK(cudaMemset(b.ref, 0, std::size_t(sh.experts) * sh.n * 4));
  gemv_once(b.ref);
  CHECK(cudaMemset(b.y, 0, std::size_t(sh.experts) * sh.n * 4));
  launch_b(1, b.y);
  CHECK(cudaDeviceSynchronize());
  const double db = rel_diff(b.y, b.ref, std::size_t(sh.n));
  CHECK(cudaMemset(b.y, 0, std::size_t(sh.experts) * sh.n * 4));
  launch_c(1, b.y);
  CHECK(cudaDeviceSynchronize());
  std::printf("  check vs shipped GEMV (token 0): B %.2e   C %.2e\n", db, rel_diff(b.y, b.ref, std::size_t(sh.n)));

  if (sh.experts == 1) {
    std::printf("  M sweep      B:");
    for (int mm : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512}) {
      if (mm > m_chunk) continue;
      std::printf(" %d:%.2f", mm, time_ms([&] { launch_b(mm, b.y); }, 1));
    }
    std::printf(" ms\n           C:");
    for (int mm : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512}) {
      if (mm > m_chunk) continue;
      std::printf(" %d:%.2f", mm, time_ms([&] { launch_c(mm, b.y); }, 1));
    }
    std::printf(" ms\n");
  }

  free_bufs(b);
}


// ---- production kernels: the shipped module (kernels/prefill) at M = 8 .. 512 ---------------------------------
//
// The table above measures first-pass kernels on the same bytes; the tables below measure the committed
// module: the dense 128-row x 64-token tile in its fp32-FFMA and mma-f16 forms, and the grouped expert path over
// a chunk's compaction. Read floor = the DRAM time of the weight bytes one pass has to touch, from the same
// read-only kernel.

void fill_weight_bytes(pk::PrefillWeight type, std::uint8_t* host, std::size_t bytes) {
  for (std::size_t i = 0; i < bytes; ++i) host[i] = std::uint8_t((i * 1103515245u + 12345u) >> 13);
  if (type == pk::PrefillWeight::Fp8) {
    for (std::size_t i = 0; i < bytes; ++i) host[i] = std::uint8_t(0x30 + (host[i] & 0x0F));
  } else if (type == pk::PrefillWeight::Nvfp4) {
    for (std::size_t i = 0; i < bytes; ++i) host[i] = std::uint8_t(host[i] & 0x77);
  } else {
    // bf16 magnitudes 1.0 .. 1.75
    auto* h = reinterpret_cast<__nv_bfloat16*>(host);
    for (std::size_t i = 0; i < bytes / 2; ++i) h[i] = __float2bfloat16(1.0f + 0.25f * float(i & 3));
  }
}

void fill_scale_bytes(std::uint8_t* host, std::size_t bytes) {
  for (std::size_t i = 0; i < bytes; ++i) host[i] = std::uint8_t(0x38 + (i & 3));  // 1.00-1.375
}

void fill_x(float* host, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) host[i] = float(((i * 2654435761u) >> 24) % 253) / 126.f - 1.f;
}

const char* type_name(pk::PrefillWeight t) {
  return t == pk::PrefillWeight::Fp8 ? "FP8 " : (t == pk::PrefillWeight::Nvfp4 ? "FP4 " : "BF16");
}

// BENCH_SANITIZE=1 runs one launch of every production kernel at M = 64 and M = 512 and nothing else, so
// `compute-sanitizer --tool memcheck` covers the real shapes in seconds.
bool g_sanitize = false;

void prod_dense(const char* name, pk::PrefillWeight type, int n, int k, int reps) {
  const int kM = pk::PREFILL_MAX_M;
  const std::size_t rowb = type == pk::PrefillWeight::Fp8 ? std::size_t(k)
                           : type == pk::PrefillWeight::Nvfp4 ? std::size_t(k / 2)
                                                              : std::size_t(2 * k);
  const std::size_t wbytes = std::size_t(n) * rowb;
  const std::size_t sbytes = type == pk::PrefillWeight::Nvfp4 ? std::size_t(n) * (k / 16) : 0;
  std::uint8_t* w = nullptr;
  std::uint8_t* s = nullptr;
  float *x = nullptr, *y = nullptr, *ref = nullptr;
  CHECK(cudaMalloc(&w, wbytes + 256));
  if (sbytes) CHECK(cudaMalloc(&s, sbytes + 256));
  CHECK(cudaMalloc(&x, std::size_t(kM) * k * 4));
  CHECK(cudaMalloc(&y, std::size_t(kM) * n * 4));
  CHECK(cudaMalloc(&ref, std::size_t(8) * n * 4));
  {
    std::vector<std::uint8_t> h(wbytes);
    fill_weight_bytes(type, h.data(), wbytes);
    CHECK(cudaMemcpy(w, h.data(), wbytes, cudaMemcpyHostToDevice));
  }
  if (sbytes) {
    std::vector<std::uint8_t> h(sbytes);
    fill_scale_bytes(h.data(), sbytes);
    CHECK(cudaMemcpy(s, h.data(), sbytes, cudaMemcpyHostToDevice));
  }
  {
    std::vector<float> h(std::size_t(kM) * k);
    fill_x(h.data(), h.size());
    CHECK(cudaMemcpy(x, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
  }

  float* sink = nullptr;
  CHECK(cudaMalloc(&sink, 4));
  const double ms_d = time_ms([&] { read_only<<<2048, kThreads>>>(reinterpret_cast<const uint4*>(w), wbytes / 16, sink); }, reps);
  const double gbs_d = double(wbytes + sbytes) / (ms_d / 1e3) / 1e9;
  CHECK(cudaFree(sink));

  auto gemv_rows = [&](int m, float* out) {
    for (int t = 0; t < m; ++t) {
      if (type == pk::PrefillWeight::Fp8) {
        const quant::Fp8GemvArgs a{w, 1.0f, x + std::size_t(t) * k, out + std::size_t(t) * n, n, k};
        CHECK(quant::fp8_gemv(a, 0));
      } else if (type == pk::PrefillWeight::Nvfp4) {
        const quant::Nvfp4GemvArgs a{w, s, 1.0f, x + std::size_t(t) * k, out + std::size_t(t) * n, n, k};
        CHECK(quant::nvfp4_gemv(a, 0));
      } else {
        CHECK(dense::gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(w), x + std::size_t(t) * k,
                               out + std::size_t(t) * n, n, k, nullptr));
      }
    }
  };

  std::printf("\nprod dense  %s %s [%d, %d]  weights %.1f MB  read floor %.3f ms (%.0f GB/s)\n", name,
              type_name(type), n, k, wbytes / 1e6, ms_d, gbs_d);
  std::printf("     M |  gemv/tok ms |  ffma ms   tok/s  TFLOP/s   GB/s  flr |   mma ms   tok/s  TFLOP/s  flr\n");
  for (int m : {8, 64, 96, 128, 512}) {
    // 96 is the ragged tail: a 64-token tile followed by 32, which is where a masked store goes wrong.
    if (g_sanitize && m != 64 && m != 96 && m != 512) continue;
    pk::PrefillGemmArgs a;
    a.w = w;
    a.scales = s;
    a.scale = 1.0f;
    a.x = x;
    a.y = y;
    a.rows = n;
    a.cols = k;
    a.m = m;
    a.type = type;
    const double flops = 2.0 * double(m) * n * k;
    if (g_sanitize) {
      a.mode = pk::PrefillGemm::Ffma;
      CHECK(pk::prefill_gemm(a, 0));
      a.mode = pk::PrefillGemm::MmaF16;
      CHECK(pk::prefill_gemm(a, 0));
      CHECK(cudaDeviceSynchronize());
      std::printf("%6d | launched ffma and mma over [%d, %d]\n", m, n, k);
      continue;
    }
    const double ms_g = time_ms([&] { gemv_rows(m, y); }, reps);
    a.mode = pk::PrefillGemm::Ffma;
    const double ms_f = time_ms([&] { CHECK(pk::prefill_gemm(a, 0)); }, reps);
    a.mode = pk::PrefillGemm::MmaF16;
    const double ms_m = time_ms([&] { CHECK(pk::prefill_gemm(a, 0)); }, reps);
    // P5a: the native e4m3 column over the FP8 planes (`mma.sync.m16n8k32.e4m3.e4m3`, QMMA), same bytes, same
    // tile, no expansion of the weight row to half. `w` comes from cudaMalloc, so this is the 16-byte ring form.
    double ms_8 = -1.0, d8 = -1.0;
    if (type == pk::PrefillWeight::Fp8 && !g_sanitize) {
      a.mode = pk::PrefillGemm::Fp8Mma;
      ms_8 = time_ms([&] { CHECK(pk::prefill_gemm(a, 0)); }, reps);
      const int cm8 = m < 8 ? m : 8;
      gemv_rows(cm8, ref);
      a.m = cm8;
      CHECK(cudaMemset(y, 0, std::size_t(cm8) * n * 4));
      CHECK(pk::prefill_gemm(a, 0));
      CHECK(cudaDeviceSynchronize());
      d8 = rel_diff(y, ref, std::size_t(cm8) * n);
      a.m = m;
      a.mode = pk::PrefillGemm::MmaF16;
    }
    // M2 (round-2 review L1): the dense Fp4Mma column — the shape the grouped-table label never covered.
    double ms_4 = -1.0, d4 = -1.0;
    if (type == pk::PrefillWeight::Nvfp4 && !g_sanitize) {
      a.mode = pk::PrefillGemm::Fp4Mma;
      a.input_scale = 1.0f;
      ms_4 = time_ms([&] { CHECK(pk::prefill_gemm(a, 0)); }, reps);
      const int cm4 = m < 8 ? m : 8;
      gemv_rows(cm4, ref);
      a.m = cm4;
      CHECK(cudaMemset(y, 0, std::size_t(cm4) * n * 4));
      CHECK(pk::prefill_gemm(a, 0));
      CHECK(cudaDeviceSynchronize());
      d4 = rel_diff(y, ref, std::size_t(cm4) * n);
      a.m = m;
      a.mode = pk::PrefillGemm::MmaF16;
    }
    // The reference pass is still resident: compare one tile's worth of rows for exactness.
    const int cmp_m = m < 8 ? m : 8;
    gemv_rows(cmp_m, ref);
    a.m = cmp_m;
    a.mode = pk::PrefillGemm::Ffma;
    CHECK(cudaMemset(y, 0, std::size_t(cmp_m) * n * 4));
    CHECK(pk::prefill_gemm(a, 0));
    CHECK(cudaDeviceSynchronize());
    const double db = rel_diff(y, ref, std::size_t(cmp_m) * n);
    CHECK(cudaMemset(y, 0, std::size_t(cmp_m) * n * 4));
    a.mode = pk::PrefillGemm::MmaF16;
    CHECK(pk::prefill_gemm(a, 0));
    CHECK(cudaDeviceSynchronize());
    const double dm = rel_diff(y, ref, std::size_t(cmp_m) * n);
    std::printf("%6d | %11.3f | %8.3f %7.0f %6.1f %6.0f %4.0f%% | %7.3f %7.0f %6.1f %3.0f%%   (chk M=%d: %.1e %.1e)\n",
                m, ms_g / m, ms_f, m / (ms_f / 1e3), flops / (ms_f / 1e3) / 1e12,
                (wbytes + sbytes) / (ms_f / 1e3) / 1e9, 100.0 * ms_d / ms_f, ms_m, m / (ms_m / 1e3),
                flops / (ms_m / 1e3) / 1e12, 100.0 * ms_d / ms_m, cmp_m, db, dm);
    if (ms_4 >= 0)
      std::printf("       |   fp4 %7.3f %7.0f tok/s %6.1f TFLOP/s  %3.0f%% flr  (chk %.1e)\n", ms_4,
                  m / (ms_4 / 1e3), flops / (ms_4 / 1e3) / 1e12, 100.0 * ms_d / ms_4, d4);
    if (ms_8 >= 0)
      std::printf("       |  e4m3 %6.3f %7.0f tok/s %6.1f TFLOP/s  %3.0f%% flr  (chk %.1e)\n", ms_8,
                  m / (ms_8 / 1e3), flops / (ms_8 / 1e3) / 1e12, 100.0 * ms_d / ms_8, d8);
  }
  CHECK(cudaFree(w));
  if (s) CHECK(cudaFree(s));
  CHECK(cudaFree(x));
  CHECK(cudaFree(y));
  CHECK(cudaFree(ref));
}

// ---- the narrow projections --------------------------------------------------------------------------------
//
// in_proj_a and in_proj_b are [32, 2048] BF16, so a 256-row chunk launches ceil(256/64) = 4 blocks of the
// 128-row tile and leaves most of the card idle. The launcher splits the reduction range until the grid is a
// wave and a fixup pass adds the partials; this prices the split against the unsplit launch at the chunk width.

void prod_narrow(int reps) {
  constexpr int kN = 32, kK = 2048;
  const int kM = pk::PREFILL_MAX_M;
  const std::size_t wbytes = std::size_t(kN) * 2 * kK;
  std::uint8_t* w = nullptr;
  float *x = nullptr, *y = nullptr;
  CHECK(cudaMalloc(&w, wbytes));
  CHECK(cudaMalloc(&x, std::size_t(kM) * kK * 4));
  CHECK(cudaMalloc(&y, std::size_t(kM) * kN * 4));
  {
    std::vector<std::uint8_t> h(wbytes);
    fill_weight_bytes(pk::PrefillWeight::Bf16, h.data(), wbytes);
    CHECK(cudaMemcpy(w, h.data(), wbytes, cudaMemcpyHostToDevice));
    std::vector<float> hx(std::size_t(kM) * kK);
    fill_x(hx.data(), hx.size());
    CHECK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
  }
  std::printf("\nprod narrow BF16 [%d, %d]  weights %.0f KB\n", kN, kK, wbytes / 1e3);
  std::printf("     M | gemv/tok ms | split |  tile ms  TFLOP/s  GB/s\n");
  for (int m : {64, 256}) {
    pk::PrefillGemmArgs a;
    a.w = w;
    a.scale = 1.0f;
    a.x = x;
    a.y = y;
    a.rows = kN;
    a.cols = kK;
    a.m = m;
    a.type = pk::PrefillWeight::Bf16;
    a.mode = pk::PrefillGemm::MmaF16;
    const double flops = 2.0 * double(m) * kN * kK;
    const double ms_g = time_ms(
        [&] {
          for (int t = 0; t < m; ++t)
            CHECK(dense::gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(w), x + std::size_t(t) * kK,
                                   y + std::size_t(t) * kN, kN, kK, nullptr));
        },
        reps);
    for (int split : {-1, 0, 2, 4, 8, 16}) {
      a.split_k = split;
      const double ms = time_ms([&] { CHECK(pk::prefill_gemm(a, 0)); }, reps);
      char label[8];
      if (split < 0) {
        std::snprintf(label, sizeof(label), "off");
      } else if (split == 0) {
        std::snprintf(label, sizeof(label), "auto");
      } else {
        std::snprintf(label, sizeof(label), "%d", split);
      }
      std::printf("%6d | %11.3f | %5s | %8.3f %6.1f %5.0f\n", m, ms_g / m, label, ms, flops / (ms / 1e3) / 1e12,
                  wbytes / (ms / 1e3) / 1e9);
    }
  }
  CHECK(cudaFree(w));
  CHECK(cudaFree(x));
  CHECK(cudaFree(y));
}

// ---- ablation of the grouped tile -------------------------------------------------------------------------
//
// The same block body the grouped expert kernel runs, instantiated with the ablation switches of
// prefill_tile.cuh. It is launched over one projection's worst-case tile grid, with the plan the production
// path built, so a variant differs from production only in the term under test. The default NT is the 64-row
// tile the ablation matrix was built around: the wide K tiles and deep cp.async rings only fit at 64 rows, and
// the rows that measure the shipped 128-row tile pass it explicitly.

template <int MT, int KT, int ABL, int PFD, bool MMA, int NT = 64, bool WIDE = false, int CP = 0,
          bool FP4 = false>
__global__ __launch_bounds__(pk::prefill::kThreads) void ablate_gate_kernel(
    const pk::BatchExpertBlock* __restrict__ layers, const int4* __restrict__ tiles,
    const int* __restrict__ tile_count, const int* __restrict__ slot_pair, const float* __restrict__ x,
    float* __restrict__ y) {
  namespace pf = pk::prefill;
  OBLINFER_BATCH_E2M1_TABLE(s_lut, pf::kThreads);
  if (blockIdx.x >= *tile_count) return;
  const int4 td = tiles[blockIdx.x];
  const int n0 = blockIdx.y * NT;
  constexpr int kRows = pk::MOE_INTER, kCols = pk::MOE_HIDDEN;
  const int nrows_tile = min(NT, kRows - n0);
  const pk::BatchExpertBlock& L = layers[td.x];
  if (L.stride_bytes == 0) {
    for (int i = threadIdx.x; i < td.z * nrows_tile; i += pf::kThreads) {
      const int j = i / nrows_tile;
      const int r = i - j * nrows_tile;
      y[std::size_t(slot_pair[td.y + j]) * kRows + n0 + r] = 0.0f;
    }
    return;
  }
  const std::uint8_t* we = L.w_base + std::size_t(td.x) * std::size_t(L.stride_bytes) + L.gate_w;
  const std::uint8_t* se = L.s_base + std::size_t(td.x) * std::size_t(L.scale_stride_bytes) + L.gate_s;
  const pf::MoeRows rows{x, y, slot_pair, nullptr, kCols, kRows, td.y, td.z, pk::MOE_TOP_K};
  __shared__ __align__(16) char smem[pf::smem_bytes<pf::kTypeNvfp4, MT, MMA, KT, NT, FP4, CP>()];
  pf::tile_gemm<pf::kTypeNvfp4, MT, MMA, pf::MoeRows, KT, ABL, PFD, NT, WIDE, FP4, CP>(smem, we, se, L.gate_scale2, kRows,
                                                                               kCols, n0, rows, lut);
}

template <int MT, int KT, int ABL, int PFD, bool MMA, int NT = 64, bool WIDE = false, int CP = 0,
          bool FP4 = false>
void ablate_run(const pk::PrefillMoeArgs& a, int m, int reps, const char* tag) {
  namespace pf = pk::prefill;
  // The plan's tile list was built at the production row tile; size the grid for the narrowest one so no tile
  // is skipped whatever MT the variant uses.
  const int max_tiles = (m * 8) / 8 + pk::PREFILL_EXPERTS;
  const dim3 grid(max_tiles, pk::MOE_INTER / NT);
  const double ms = time_ms(
      [&] {
        ablate_gate_kernel<MT, KT, ABL, PFD, MMA, NT, WIDE, CP, FP4><<<grid, pf::kThreads, 0, 0>>>(
            a.layers, a.plan.tiles, a.plan.tile_count, a.plan.slot_pair, a.x, a.scratch_gate);
      },
      reps);
  // The gate projection reads 256 experts x 512 x 2048 fp4 = 134 MB (the same at every token width).
  std::printf("  %-34s %8.3f ms   %5.0f GB/s\n", tag, ms, 134.2e6 / (ms / 1e3) / 1e9);
}

// The routed block of one layer, exactly the checkpoint's shape: gate [512,2048] + up [512,2048] + down
// [2048,512] per expert, 256 experts, NVFP4, 1.77 MB of weights per expert.
void prod_moe(int reps) {
  constexpr int kE = 256, kInter = 512, kHidden = 2048;
  constexpr std::int64_t kGateW = 0, kUpW = std::int64_t(kInter) * kHidden / 2,
                          kDownW = kUpW + std::int64_t(kInter) * kHidden / 2;
  constexpr std::int64_t kRowW = kDownW + std::int64_t(kHidden) * kInter / 2;
  constexpr std::int64_t kGateS = 0, kUpS = std::int64_t(kInter) * kHidden / 16,
                          kDownS = kUpS + std::int64_t(kInter) * kHidden / 16;
  constexpr std::int64_t kRowS = kDownS + std::int64_t(kHidden) * kInter / 16;
  const int kM = pk::PREFILL_MAX_M;
  const int kPairs = kM * 8;

  std::uint8_t* w = nullptr;
  std::uint8_t* s = nullptr;
  float *x = nullptr, *y = nullptr, *sg = nullptr, *su = nullptr, *sd = nullptr;
  int *ids = nullptr, *ids_host = nullptr;
  float* wts = nullptr;
  pk::BatchExpertBlock* table = nullptr;
  void* plan_mem = nullptr;
  CHECK(cudaMalloc(&w, std::size_t(kE) * kRowW));
  CHECK(cudaMalloc(&s, std::size_t(kE) * kRowS));
  CHECK(cudaMalloc(&x, std::size_t(kM) * kHidden * 4));
  CHECK(cudaMalloc(&y, std::size_t(kM) * kHidden * 4));
  CHECK(cudaMalloc(&sg, std::size_t(kPairs) * kInter * 4));
  CHECK(cudaMalloc(&su, std::size_t(kPairs) * kInter * 4));
  CHECK(cudaMalloc(&sd, std::size_t(kPairs) * kHidden * 4));
  CHECK(cudaMalloc(reinterpret_cast<void**>(&ids), std::size_t(kPairs) * 4));
  CHECK(cudaMalloc(reinterpret_cast<void**>(&wts), std::size_t(kPairs) * 4));
  CHECK(cudaMallocHost(reinterpret_cast<void**>(&ids_host), std::size_t(kPairs) * 4));
  CHECK(cudaMalloc(reinterpret_cast<void**>(&table), std::size_t(kE) * sizeof(pk::BatchExpertBlock)));
  CHECK(cudaMalloc(&plan_mem, pk::prefill_moe_plan_bytes()));
  {
    std::vector<std::uint8_t> hw(std::size_t(kE) * kRowW);
    fill_weight_bytes(pk::PrefillWeight::Nvfp4, hw.data(), hw.size());
    CHECK(cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    std::vector<std::uint8_t> hs(std::size_t(kE) * kRowS);
    fill_scale_bytes(hs.data(), hs.size());
    CHECK(cudaMemcpy(s, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    std::vector<float> hx(std::size_t(kM) * kHidden);
    fill_x(hx.data(), hx.size());
    CHECK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    std::vector<pk::BatchExpertBlock> t(kE);
    for (int e = 0; e < kE; ++e) {
      pk::BatchExpertBlock& b = t[std::size_t(e)];
      b.w_base = w;
      b.s_base = s;
      b.stride_bytes = kRowW;
      b.scale_stride_bytes = kRowS;
      b.gate_w = kGateW;
      b.up_w = kUpW;
      b.down_w = kDownW;
      b.gate_s = kGateS;
      b.up_s = kUpS;
      b.down_s = kDownS;
      b.gate_scale2 = b.up_scale2 = b.down_scale2 = 1.0f;
    }
    CHECK(cudaMemcpy(table, t.data(), t.size() * sizeof(pk::BatchExpertBlock), cudaMemcpyHostToDevice));
    for (int p = 0; p < kPairs; ++p) ids_host[p] = p % kE;
    std::vector<float> hwt(std::size_t(kPairs), 1.0f / 8.0f);
    CHECK(cudaMemcpy(ids, ids_host, std::size_t(kPairs) * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(wts, hwt.data(), std::size_t(kPairs) * 4, cudaMemcpyHostToDevice));
  }
  pk::PrefillMoePlan plan;
  CHECK(pk::prefill_moe_plan_attach(plan_mem, &plan) ? cudaSuccess : cudaErrorInvalidValue);

  float* sink = nullptr;
  CHECK(cudaMalloc(&sink, 4));
  const double ms_d = time_ms([&] { read_only<<<2048, kThreads>>>(reinterpret_cast<const uint4*>(w), std::size_t(kE) * kRowW / 16, sink); }, reps);
  CHECK(cudaFree(sink));
  const double block_bytes = double(kRowW + kRowS);  // one expert's gate+up+down
  const double mma_flops = 2.0 * double(kPairs) * (2.0 * kInter * kHidden + double(kHidden) * kInter);

  std::printf("\nprod moe    expert block FP4 [512,2048]+[512,2048]+[2048,512] x 256  %.2f MB/block  read floor"
              " %.3f ms for all 256 (%.0f GB/s)\n",
              block_bytes / 1e6, ms_d, double(kE) * block_bytes / (ms_d / 1e3) / 1e9);
  std::printf("     M  pairs uniq |  moe ms   tok/s  TFLOP/s  GB/s  flr | gemv/pair ms  chunk ms\n");
  for (int m : {8, 64, 96, 128, 256, 512}) {
    if (g_sanitize && m != 64 && m != 96 && m != 256 && m != 512) continue;
    const int pairs = m * 8;
    pk::PrefillMoeArgs a;
    a.layers = table;
    a.x = x;
    a.ids = ids;
    a.weights = wts;
    a.y = y;
    a.scratch_gate = sg;
    a.scratch_up = su;
    a.scratch_down = sd;
    a.plan = plan;
    a.m = m;
    if (g_sanitize) {
      a.gemm = pk::PrefillGemm::Ffma;
      CHECK(pk::prefill_moe_apply(a, 0));
      a.gemm = pk::PrefillGemm::MmaF16;
      CHECK(pk::prefill_moe_apply(a, 0));
      CHECK(cudaDeviceSynchronize());
      std::printf("%6d %6d | launched plan + gate + up + silu + down + reduce, ffma and mma\n", m, pairs);
      continue;
    }
    const double ms_moe = time_ms([&] { CHECK(pk::prefill_moe_apply(a, 0)); }, reps);
    // unique experts of this chunk, for the bytes one pass really has to read
    std::vector<int> counts(kE, 0);
    CHECK(cudaMemcpy(counts.data(), plan.counts, kE * 4, cudaMemcpyDeviceToHost));
    int uniq = 0;
    for (int e = 0; e < kE; ++e) uniq += counts[std::size_t(e)] ? 1 : 0;
    const double bytes = double(uniq) * block_bytes;
    const double ms_floor = ms_d * bytes / (double(kE) * block_bytes);
    // what the decode path costs for the same chunk: three shipped GEMVs per pair
    const double ms_gemv = time_ms(
        [&] {
          for (int p = 0; p < pairs; ++p) {
            const int e = ids_host[p];
            const std::uint8_t* we = w + std::size_t(e) * kRowW;
            const std::uint8_t* se = s + std::size_t(e) * kRowS;
            const float* xp = x + std::size_t(p / 8) * kHidden;
            {
              const quant::Nvfp4GemvArgs g{we + kGateW, se + kGateS, 1.0f, xp, sg + std::size_t(p) * kInter, kInter, kHidden};
              CHECK(quant::nvfp4_gemv(g, 0));
            }
            {
              const quant::Nvfp4GemvArgs u{we + kUpW, se + kUpS, 1.0f, xp, su + std::size_t(p) * kInter, kInter, kHidden};
              CHECK(quant::nvfp4_gemv(u, 0));
            }
            const quant::Nvfp4GemvArgs d{we + kDownW, se + kDownS, 1.0f, sg + std::size_t(p) * kInter,
                                         sd + std::size_t(p) * kHidden, kHidden, kInter};
            CHECK(quant::nvfp4_gemv(d, 0));
          }
        },
        reps);
    std::printf("%6d %6d %4d | %8.3f %7.1f %6.1f %5.0f %4.0f%% | %12.4f %9.2f\n", m, pairs, uniq,
                ms_moe, m / (ms_moe / 1e3), mma_flops / (ms_moe / 1e3) / 1e12,
                bytes / (ms_moe / 1e3) / 1e9, 100.0 * ms_floor / ms_moe, ms_gemv / pairs, ms_gemv);
  }

  // The two arithmetic forms of the grouped tile side by side. Ffma is the shipped default; MmaF16 runs a
  // 16-slot token tile (the mma fragment is 16 rows) and stages fp16, which is what buys the staging.
  {
    std::printf("\n  grouped arithmetic: ffma (fp32, 1e-5) versus mma-f16 (fp16 staging, 2e-3) versus native fp4\n");
    std::printf("     M |  ffma ms | mma ms |  fp4 ms | ratio\n");
    for (int m : {8, 64, 128, 256, 512}) {
      pk::PrefillMoeArgs a;
      a.layers = table;
      a.x = x;
      a.ids = ids;
      a.weights = wts;
      a.y = y;
      a.scratch_gate = sg;
      a.scratch_up = su;
      a.scratch_down = sd;
      a.plan = plan;
      a.m = m;
      a.gemm = pk::PrefillGemm::Ffma;
      const double f = time_ms([&] { CHECK(pk::prefill_moe_apply(a, 0)); }, reps);
      a.gemm = pk::PrefillGemm::MmaF16;
      const double mm = time_ms([&] { CHECK(pk::prefill_moe_apply(a, 0)); }, reps);
      a.gemm = pk::PrefillGemm::Fp4Mma;
      const double p4 = time_ms([&] { CHECK(pk::prefill_moe_apply(a, 0)); }, reps);
      std::printf("%6d | %8.3f | %6.3f | %6.3f | %.2fx\n", m, f, mm, p4, f / mm);
    }
  }

  if (std::getenv("BENCH_ABLATE")) {
    for (int m : {128, 256, 512}) {
      pk::PrefillMoeArgs a;
      a.layers = table;
      a.x = x;
      a.ids = ids;
      a.weights = wts;
      a.y = y;
      a.scratch_gate = sg;
      a.scratch_up = su;
      a.scratch_down = sd;
      a.plan = plan;
      a.m = m;
      CHECK(pk::prefill_moe_apply(a, 0));  // rebuilds the plan's tile list for this width
      CHECK(cudaDeviceSynchronize());
      int tiles = 0;
      CHECK(cudaMemcpy(&tiles, plan.tile_count, 4, cudaMemcpyDeviceToHost));
      std::printf("\nablate gate  M=%d  tile_rows %d  tiles %d  rows/expert %.1f\n", m,
                  pk::prefill_moe_tile_rows(m), tiles, double(m) * 8.0 / pk::PREFILL_EXPERTS);
      ablate_run<8, 64, 0, false, false>(a, m, reps, "V0 FFMA mt8 kt64 nt64");
      ablate_run<8, 64, 0, 0, false, pk::prefill::kNT, false, 2>(a, m, reps, "N0 FFMA mt8 kt64 nt128 cp2");
      if (m >= 64) ablate_run<16, 64, 0, 0, true, pk::prefill::kNT, false, 2>(a, m, reps, "N1 mma-f16 mt16 kt64 nt128 cp2");
      ablate_run<16, 256, 0, 0, true, pk::prefill::kNT, false, 2, true>(a, m, reps, "N2 fp4 mt16 kt256 nt128 cp2");
      if (m >= 64) ablate_run<16, 64, 0, false, false>(a, m, reps, "V1 FFMA mt16 kt64");
      if (m >= 128) ablate_run<32, 64, 0, false, false>(a, m, reps, "V2 FFMA mt32 kt64");
      ablate_run<8, 128, 0, false, false>(a, m, reps, "V3 FFMA mt8 kt128");
      ablate_run<8, 256, 0, false, false>(a, m, reps, "V4 FFMA mt8 kt256");
      ablate_run<8, 64, 0, 1, false>(a, m, reps, "V5 FFMA mt8 kt64 pf1");
      ablate_run<8, 128, 0, 1, false>(a, m, reps, "V6 FFMA mt8 kt128 pf1");
      if (m >= 512) ablate_run<16, 64, 0, 1, false>(a, m, reps, "V7 FFMA mt16 kt64 pf1");
      ablate_run<8, 64, pk::prefill::kAblNoWeight, false, false>(a, m, reps, "A1 no weight stage");
      ablate_run<8, 64, pk::prefill::kAblNoAct, false, false>(a, m, reps, "A2 no activation stage");
      ablate_run<8, 64, pk::prefill::kAblNoCompute, false, false>(a, m, reps, "A3 no compute");
      ablate_run<8, 64, pk::prefill::kAblNoWeight | pk::prefill::kAblNoAct, false, false>(a, m, reps,
                                                                                          "A4 compute only");
      ablate_run<8, 64, pk::prefill::kAblNoCompute | pk::prefill::kAblRawWeight, false, false>(
          a, m, reps, "A5 stage words, no dequant, no compute");
      if (m == 128) ablate_run<8, 32, 0, false, false, 256, true>(a, m, reps, "W1 wide mt8 kt32 nt256");
      if (m == 512) ablate_run<16, 32, 0, false, false, 256, true>(a, m, reps, "W1 wide mt16 kt32 nt256");
      if (m == 128) ablate_run<8, 32, 0, false, false, 128, true>(a, m, reps, "W2 wide mt8 kt32 nt128");
      if (m == 512) ablate_run<16, 32, 0, false, false, 128, true>(a, m, reps, "W2 wide mt16 kt32 nt128");
      if (m == 128) ablate_run<8, 32, 0, 1, false, 256, true>(a, m, reps, "W3 wide mt8 kt32 nt256 pipe");
      if (m == 512) ablate_run<16, 32, 0, 1, false, 256, true>(a, m, reps, "W3 wide mt16 kt32 nt256 pipe");
      if (m >= 64) ablate_run<16, 64, 0, false, true>(a, m, reps, "M1 mma-f16 mt16 kt64");
      if (m >= 64) ablate_run<16, 128, 0, false, true>(a, m, reps, "M2 mma-f16 mt16 kt128");
      if (m >= 64) ablate_run<16, 256, 0, false, true>(a, m, reps, "M3 mma-f16 mt16 kt256");
      if (m >= 64) ablate_run<16, 128, 0, 0, true, 64, false, 2>(a, m, reps, "M4 mma-f16 mt16 kt128 cp2");
      ablate_run<16, 128, 0, 0, true, 64, false, 0, true>(a, m, reps, "F1 fp4 mt16 kt128");
      ablate_run<16, 256, 0, 0, true, 64, false, 0, true>(a, m, reps, "F2 fp4 mt16 kt256");
      ablate_run<32, 256, 0, 0, true, 64, false, 0, true>(a, m, reps, "F3 fp4 mt32 kt256");
      ablate_run<16, 256, 0, 0, true, 64, false, 2, true>(a, m, reps, "F4 fp4 mt16 kt256 cp2");
      ablate_run<16, 256, 0, 0, true, 64, false, 4, true>(a, m, reps, "F5 fp4 mt16 kt256 cp4");
      ablate_run<16, 256, 0, 0, true, 64, false, 3, true>(a, m, reps, "F6 fp4 mt16 kt256 cp3");
      ablate_run<16, 512, 0, 0, true, 64, false, 2, true>(a, m, reps, "F7 fp4 mt16 kt512 cp2");
      ablate_run<16, 512, 0, 0, true, 64, false, 3, true>(a, m, reps, "F8 fp4 mt16 kt512 cp3");
      if (m >= 64) ablate_run<16, 128, 0, 0, true, 64, false, 3>(a, m, reps, "M5 mma-f16 mt16 kt128 cp3");
      if (m >= 64) ablate_run<16, 128, 0, 0, true, 64, false, 5>(a, m, reps, "M6 mma-f16 mt16 kt128 cp5");
      ablate_run<8, 64, 0, 0, false>(a, m, reps, "V8 FFMA mt8 kt64 f16 tile (sync)");
      ablate_run<8, 128, 0, 0, false>(a, m, reps, "V9 FFMA mt8 kt128 f16 tile (sync)");
      ablate_run<8, 128, 0, 0, false, 64, false, 2>(a, m, reps, "V10 FFMA mt8 kt128 cp2");
      ablate_run<8, 128, 0, 0, false, 64, false, 3>(a, m, reps, "V11 FFMA mt8 kt128 cp3");
      ablate_run<8, 128, 0, 0, false, 64, false, 4>(a, m, reps, "V12 FFMA mt8 kt128 cp4");
      if (m >= 64) ablate_run<16, 128, 0, 0, false, 64, false, 4>(a, m, reps, "V13 FFMA mt16 kt128 cp4");
      if (m >= 128) ablate_run<32, 128, 0, 0, false, 64, false, 2>(a, m, reps, "V14 FFMA mt32 kt128 cp2");
      if (m >= 128) ablate_run<16, 64, 0, 0, false, 64, false, 2>(a, m, reps, "V16 FFMA mt16 kt64 cp2");
      if (m >= 128) ablate_run<16, 128, 0, 0, false, 64, false, 2>(a, m, reps, "V17 FFMA mt16 kt128 cp2");
      if (m >= 128) ablate_run<16, 64, 0, 0, false, 64, false, 4>(a, m, reps, "V18 FFMA mt16 kt64 cp4");
      ablate_run<8, 64, 0, 0, false, 64, false, 4>(a, m, reps, "V15 FFMA mt8 kt64 cp4");
      ablate_run<8, 128, pk::prefill::kAblNoCompute, 0, false, 64, false, 4>(
          a, m, reps, "A6 mt8 kt128 cp4 stage+decode only");
      ablate_run<8, 128, pk::prefill::kAblRawWeight | pk::prefill::kAblNoCompute, 0, false, 64, false,
                 4>(a, m, reps, "A7 mt8 kt128 cp4 stage only");
    }
  }
  CHECK(cudaFree(w));
  CHECK(cudaFree(s));
  CHECK(cudaFree(x));
  CHECK(cudaFree(y));
  CHECK(cudaFree(sg));
  CHECK(cudaFree(su));
  CHECK(cudaFree(sd));
  CHECK(cudaFree(ids));
  CHECK(cudaFree(wts));
  CHECK(cudaFree(table));
  CHECK(cudaFree(plan_mem));
  cudaFreeHost(ids_host);
}

// Native block-scaled FP4 mma (the instruction llama.cpp's MMQ uses on Blackwell): reachability and opcode
// rate. Every code byte is 0x22 = 1.0 and every scale 1.0, so a correct m16n8k64 leaves 64.0 in each
// accumulator whatever the fragment mapping is.
#define FP4_MMA                                                                    \
  "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 " \
  "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"

__global__ void fp4_mma_probe_kernel(float* out) {
  const std::uint32_t a = 0x22222222u, sc = 0x38383838u;
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  asm volatile(FP4_MMA : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a), "r"(a), "r"(a), "r"(a), "r"(a), "r"(a), "r"(sc), "r"(sc));
  out[threadIdx.x] = d0 + d1 + d2 + d3;
}

__global__ void fp4_mma_rate_kernel(int iters, float* out) {
  const std::uint32_t a = 0x22222222u, sc = 0x38383838u;
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  for (int i = 0; i < iters; ++i) {
    asm volatile(FP4_MMA : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a), "r"(a), "r"(a), "r"(a), "r"(a), "r"(a), "r"(sc), "r"(sc));
  }
  if (d0 == 1234.5f) out[0] = d0 + d1 + d2 + d3;
}

void fp4_mma_probe() {
  float* d = nullptr;
  CHECK(cudaMalloc(&d, 64 * 4));
  float host[32] = {0};
  fp4_mma_probe_kernel<<<1, 32>>>(d);
  const cudaError_t err = cudaDeviceSynchronize();
  std::printf("fp4 mma probe: %s\n", cudaGetErrorString(err));
  if (err == cudaSuccess) {
    // Every code is 1.0 and every scale 1.0, so the four accumulators of the m16n8k64 dot hold 64 each and
    // the lane's sum is 256; a wrong K depth or a dropped scale operand moves that number.
    CHECK(cudaMemcpy(host, d, 32 * 4, cudaMemcpyDeviceToHost));
    double worst = 0.0;
    for (int i = 0; i < 32; ++i) worst = std::max(worst, std::fabs(double(host[i]) - 256.0));
    std::printf("fp4 mma probe: lane sum %.6g (want 4 x 64 = 256), max deviation over the warp %.3g\n",
                double(host[0]), worst);
  }
  // opcode rate: one warp per 32 lanes, iters chained mma, 16*8*64*2 FLOP each
  const int iters = 20000, blocks = 70 * 8;
  cudaEvent_t a, b;
  CHECK(cudaEventCreate(&a));
  CHECK(cudaEventCreate(&b));
  fp4_mma_rate_kernel<<<blocks, 256>>>(100, d);
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaEventRecord(a));
  fp4_mma_rate_kernel<<<blocks, 256>>>(iters, d);
  CHECK(cudaEventRecord(b));
  CHECK(cudaEventSynchronize(b));
  float ms = 0.f;
  CHECK(cudaEventElapsedTime(&ms, a, b));
  const double flops = double(blocks) * 8.0 * double(iters) * 16.0 * 8.0 * 64.0 * 2.0;
  std::printf("fp4 mma rate: %.1f TFLOP/s from %.0f ms of chained m16n8k64 on %d warps\n",
              flops / (double(ms) / 1e3) / 1e12, double(ms), blocks * 8);
  CHECK(cudaFree(d));
}

}  // namespace

int main() {
  const int dev = std::getenv("BENCH_DEVICE") ? std::atoi(std::getenv("BENCH_DEVICE")) : 0;
  CHECK(cudaSetDevice(dev));
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, dev));
  if (prop.major != 12) {
    std::printf("sm_%d%d, not sm_120: skipping\n", prop.major, prop.minor);
    return 77;
  }
  const int m_chunk = std::getenv("BENCH_M") ? std::atoi(std::getenv("BENCH_M")) : 512;
  const int reps = std::getenv("BENCH_REPS") ? std::atoi(std::getenv("BENCH_REPS")) : 3;
  int mem_clock_khz = 0, bus_width = 0;
  CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
  CHECK(cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, dev));
  const double nominal = double(mem_clock_khz) * 1e3 * 2.0 * bus_width / 8.0 / 1e9;
  std::printf("bench_prefill_gemm: %s, %d SMs, %.0f GB/s nominal, chunk M = %d, reps %d\n", prop.name,
              prop.multiProcessorCount, nominal, m_chunk, reps);
  if (std::getenv("BENCH_MMA_PROBE")) {
    mma_layout_probe();
    return 0;
  }

  const Shape shapes[] = {
      {"gdn in_proj_qkv", kFp8, 8192, 2048, 1, 0},
      {"attn o_proj", kFp8, 2048, 4096, 1, 0},
      // qwen38 Shape27 per-card planes (e4m3): route B strike 1 — the fp8-native mma ceiling target.
      {"q38 in_proj_qkvz", kFp8, 8192, 5120, 1, 0},
      {"q38 in_proj_qgate", kFp8, 3584, 5120, 1, 0},
      {"q38 o_proj", kFp8, 5120, 3072, 1, 0},
      {"lm_head", kNvfp4, 248320, 2048, 1, 0},
      {"expert gate_up", kNvfp4, 1024, 2048, 256, 16},
      {"expert down", kNvfp4, 2048, 512, 256, 16},
  };
  const std::string only = std::getenv("BENCH_SHAPE") ? std::getenv("BENCH_SHAPE") : "";
  for (const auto& sh : shapes) {
    if (only == "none" || (!only.empty() && only != sh.name)) continue;
    run_shape(sh, m_chunk, reps);
  }

  // The committed module (kernels/prefill), same bytes, M = 8 .. 512.
  g_sanitize = std::getenv("BENCH_SANITIZE") != nullptr;
  const std::string prod = std::getenv("BENCH_PROD") ? std::getenv("BENCH_PROD") : "";
  auto want = [&](const char* name) { return prod.empty() || prod == name; };
  if (want("in_proj_qkv")) prod_dense("gdn in_proj_qkv", pk::PrefillWeight::Fp8, 8192, 2048, reps);
  if (want("o_proj")) prod_dense("attn o_proj", pk::PrefillWeight::Fp8, 2048, 4096, reps);
  if (want("router")) prod_dense("mlp gate (router)", pk::PrefillWeight::Bf16, 256, 2048, reps);
  if (want("mlp_up")) prod_dense("mlp up", pk::PrefillWeight::Nvfp4, 17408, 5120, reps);
  if (want("mlp_down")) prod_dense("mlp down", pk::PrefillWeight::Nvfp4, 5120, 17408, reps);
  if (want("lm_head")) prod_dense("lm_head", pk::PrefillWeight::Nvfp4, 248320, 2048, reps);
  if (want("narrow")) prod_narrow(reps);
  if (want("moe")) prod_moe(reps);
  if (std::getenv("BENCH_FP4_PROBE")) fp4_mma_probe();
  return 0;
}
