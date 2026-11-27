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

#include "kernels/quant/gemv.h"

namespace quant = ingine::kernels::quant;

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
      {"lm_head", kNvfp4, 248320, 2048, 1, 0},
      {"expert gate_up", kNvfp4, 1024, 2048, 256, 16},
      {"expert down", kNvfp4, 2048, 512, 256, 16},
  };
  const std::string only = std::getenv("BENCH_SHAPE") ? std::getenv("BENCH_SHAPE") : "";
  for (const auto& sh : shapes) {
    if (!only.empty() && only != sh.name) continue;
    run_shape(sh, m_chunk, reps);
  }
  return 0;
}
