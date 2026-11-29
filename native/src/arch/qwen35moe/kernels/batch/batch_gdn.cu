#include "arch/qwen35moe/kernels/batch/batch_gdn.h"

#include <cmath>
#include <cstddef>
#include <cstdlib>

#include <cuda_bf16.h>

#include "arch/qwen35moe/kernels/batch/batch_gemv.h"
#include "kernels/gdn/conv.h"

namespace ingine::arch::qwen35moe::kernels {
namespace {

namespace gdn = ingine::kernels::gdn;

constexpr int kK = gdn::GDN_K_DIM;      // 128 key dims
constexpr int kV = gdn::GDN_V_DIM;      // 128 value dims
constexpr int kKHeadDim = gdn::GDN_K_HEADS;
constexpr int kThreads = 128;
// A block owns 32 value dims of one head and splits the 128 key dims over its four warps, so a thread keeps
// 32 state elements in registers: the n positions then run back to back without touching the state in DRAM.
constexpr int kColGroup = 32;
constexpr int kColGroups = kV / kColGroup;             // 4 blocks per head
constexpr int kRowChunks = kThreads / kColGroup;       // 4 (one per warp)
constexpr int kRowsPerThread = kK / kRowChunks;        // 32
// q = l2norm(q) * k_head_dim**-0.5, the same constant the single-token step uses.
constexpr float kQScale = 0.08838834764831845f;

static_assert(kRowChunks * kRowsPerThread == kK, "the row split must cover the key dimension");
static_assert(kColGroups * kColGroup == kV, "the column split must cover the value dimension");

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

template <int V_HEADS>
__global__ __launch_bounds__(kThreads) void gdn_steps_kernel(const GdnStepsArgs args) {
  static_assert(V_HEADS % kKHeadDim == 0, "key heads must divide value heads");
  constexpr int GROUP = V_HEADS / kKHeadDim;

  const int h = blockIdx.x;
  const int kh = h / GROUP;
  const int lane = threadIdx.x & 31;
  const int rc = threadIdx.x >> 5;      // row chunk, and the warp index
  const int cg = threadIdx.x & (kColGroup - 1);
  const int d = blockIdx.y * kColGroup + cg;
  const int i0 = rc * kRowsPerThread;

  __shared__ float q_hat[BATCH_MAX][kK], k_hat[BATCH_MAX][kK];
  __shared__ float s_dec[BATCH_MAX], s_beta[BATCH_MAX], s_qsc[BATCH_MAX], s_ksc[BATCH_MAX];
  __shared__ float w_sum[2][kRowChunks];
  __shared__ float sh_kv[kRowChunks][kColGroup], sh_o[kRowChunks][kColGroup], sh_delta[kColGroup];

  float* s_head = args.state + std::size_t(h) * kK * kV + d;
  float sreg[kRowsPerThread];
#pragma unroll
  for (int j = 0; j < kRowsPerThread; ++j) sreg[j] = s_head[std::size_t(i0 + j) * kV];

  // Normalise q and k for every position first: the four warps each cover 32 key dims, so the l2 norm is a
  // warp reduction plus a four-way merge, and the results stay in shared memory for the recurrence.
  for (int p = 0; p < args.n; ++p) {
    const float* qp = args.q + std::size_t(p) * kKHeadDim * kK + kh * kK;
    const float* kp = args.k + std::size_t(p) * kKHeadDim * kK + kh * kK;
    float sq = 0.0f, sk = 0.0f;
#pragma unroll
    for (int j = 0; j < kRowsPerThread; ++j) {
      const float qv = qp[i0 + j], kv = kp[i0 + j];
      sq += qv * qv;
      sk += kv * kv;
    }
    // All 32 lanes of the warp walked the same rows, so the partial is already complete: no shuffle.
    if (lane == 0) {
      w_sum[0][rc] = sq;
      w_sum[1][rc] = sk;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float aq = 0.0f, ak = 0.0f;
#pragma unroll
      for (int w = 0; w < kRowChunks; ++w) {
        aq += w_sum[0][w];
        ak += w_sum[1][w];
      }
      s_dec[p] = expf(args.g[std::size_t(p) * args.v_heads + h]);
      s_beta[p] = args.beta[std::size_t(p) * args.v_heads + h];
      s_qsc[p] = rsqrtf(aq + 1e-6f) * kQScale;
      s_ksc[p] = rsqrtf(ak + 1e-6f);
    }
    __syncthreads();
    if (lane == 0) {
      const float qsc = s_qsc[p], ksc = s_ksc[p];
#pragma unroll
      for (int j = 0; j < kRowsPerThread; ++j) {
        q_hat[p][i0 + j] = qp[i0 + j] * qsc;
        k_hat[p][i0 + j] = kp[i0 + j] * ksc;
      }
    }
    __syncthreads();
  }

  for (int p = 0; p < args.n; ++p) {
    const float dec = s_dec[p];
    const float* khp = k_hat[p];
    float kv = 0.0f;
#pragma unroll
    for (int j = 0; j < kRowsPerThread; ++j) {
      const float s = sreg[j] * dec;
      sreg[j] = s;
      kv += s * khp[i0 + j];
    }
    sh_kv[rc][cg] = kv;
    __syncthreads();
    if (rc == 0) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < kRowChunks; ++w) total += sh_kv[w][cg];
      const float v = args.v[(std::size_t(p) * args.v_heads + h) * kV + d];
      sh_delta[cg] = (v - total) * s_beta[p];
    }
    __syncthreads();
    const float delta = sh_delta[cg];
    const float* qhp = q_hat[p];
    float o = 0.0f;
#pragma unroll
    for (int j = 0; j < kRowsPerThread; ++j) {
      const float s = sreg[j] + khp[i0 + j] * delta;
      sreg[j] = s;
      o += s * qhp[i0 + j];
    }
    sh_o[rc][cg] = o;
    __syncthreads();
    if (rc == 0) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < kRowChunks; ++w) total += sh_o[w][cg];
      args.out[(std::size_t(p) * args.v_heads + h) * kV + d] = total;
    }
    // The next position rewrites sh_kv, and warp 0 is still reading sh_o here.
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < kRowsPerThread; ++j) s_head[std::size_t(i0 + j) * kV] = sreg[j];
}

// loads and stores of one thread's DV adjacent value dims, one instruction for the whole group
template <int DV>
__device__ __forceinline__ void load_dv(const float* p, float (&dst)[DV]) {
  if constexpr (DV == 4) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  } else if constexpr (DV == 2) {
    const float2 v = *reinterpret_cast<const float2*>(p);
    dst[0] = v.x;
    dst[1] = v.y;
  } else {
    dst[0] = *p;
  }
}

template <int DV>
__device__ __forceinline__ void store_dv(float* p, const float (&src)[DV]) {
  if constexpr (DV == 4) {
    *reinterpret_cast<float4*>(p) = make_float4(src[0], src[1], src[2], src[3]);
  } else if constexpr (DV == 2) {
    *reinterpret_cast<float2*>(p) = make_float2(src[0], src[1]);
  } else {
    *p = src[0];
  }
}

// The chunk form of the same block: the mapping is transposed so a four-lane segment of a warp owns DV adjacent
// value dims, its lanes holding the 128 key dims between them. Both reductions of a position are then three
// shuffles inside the segment, and the block has no barrier at all — 7 __syncthreads a position became none,
// which is what a serial position costs when every barrier is a full-block rendezvous.
//
// The sums are the BATCH_MAX kernel's, in its order (each lane sums 32 consecutive dims; the four partials are
// added 0, 1, 2, 3), and the normalised q/k products are rounded the same way, so the state and the output stay
// bitwise what the BATCH_MAX launches produce. DV only decides how many value dims one lane advances at once:
// each of the DV accumulators walks its own 32-step chain, so no sum is reassociated, and the 32-deep chain is
// what a serial position costs — DV independent chains are what lets the FMA pipe fill. Because the block's
// segments are now DV value dims each, a block of `CG` columns costs CG/DV segments, and the q/k normalisation
// (the only part of the position that is shared between value dims) is amortised over DV dims instead of one.
template <int V_HEADS, int CG, int DV>
__global__ __launch_bounds__(4 * (CG / DV)) void gdn_chunk_vec_kernel(const GdnStepsArgs args) {
  static_assert(V_HEADS % kKHeadDim == 0, "key heads must divide value heads");
  static_assert(CG % DV == 0 && DV <= 4, "the column group must split into whole segments");
  constexpr int GROUP = V_HEADS / kKHeadDim;
  constexpr int kThreadsUsed = 4 * (CG / DV);
  constexpr unsigned kMask = kThreadsUsed >= 32 ? 0xffffffffu : ((1u << kThreadsUsed) - 1u);
  const int h = blockIdx.x;
  const int kh = h / GROUP;
  const int seg = threadIdx.x >> 2;  // which DV-wide group of value dims this segment owns
  const int rc = threadIdx.x & 3;    // the 32 key dims this lane holds: a quarter of the segment's 128
  const int d0 = blockIdx.y * CG + seg * DV;
  const int i0 = rc * kRowsPerThread;

  float* s_head = args.state + std::size_t(h) * kK * kV + d0;
  float sreg[kRowsPerThread][DV];
#pragma unroll
  for (int j = 0; j < kRowsPerThread; ++j) {
    float row[DV];
    load_dv<DV>(s_head + std::size_t(i0 + j) * kV, row);
#pragma unroll
    for (int c = 0; c < DV; ++c) sreg[j][c] = row[c];
  }

  for (int p = 0; p < args.n; ++p) {
    const float* qp = args.q + std::size_t(p) * kKHeadDim * kK + kh * kK + i0;
    const float* kp = args.k + std::size_t(p) * kKHeadDim * kK + kh * kK + i0;
    // The norm pass walks the 32 dims in increasing order, four per vector load, so sq and sk accumulate in the
    // same sequence the BATCH_MAX kernel's `for j` loop did. k is kept in registers for the update pass.
    float sq = 0.0f, sk = 0.0f;
    float khat[kRowsPerThread];
#pragma unroll
    for (int j4 = 0; j4 < kRowsPerThread / 4; ++j4) {
      float q4[4], k4[4];
      load_dv<4>(qp + 4 * j4, q4);
      load_dv<4>(kp + 4 * j4, k4);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        sq += q4[c] * q4[c];
        sk += k4[c] * k4[c];
        khat[4 * j4 + c] = k4[c];
      }
    }
    // The four 32-dim partials, added in row-chunk order: the BATCH_MAX kernel's thread 0 walk of w_sum.
    float aq = __shfl_sync(kMask, sq, 0, 4);
    aq += __shfl_sync(kMask, sq, 1, 4);
    aq += __shfl_sync(kMask, sq, 2, 4);
    aq += __shfl_sync(kMask, sq, 3, 4);
    float ak = __shfl_sync(kMask, sk, 0, 4);
    ak += __shfl_sync(kMask, sk, 1, 4);
    ak += __shfl_sync(kMask, sk, 2, 4);
    ak += __shfl_sync(kMask, sk, 3, 4);
    const float qsc = rsqrtf(aq + 1e-6f) * kQScale;
    const float ksc = rsqrtf(ak + 1e-6f);
    const float dec = expf(args.g[std::size_t(p) * args.v_heads + h]);
    const float beta = args.beta[std::size_t(p) * args.v_heads + h];
#pragma unroll
    for (int j = 0; j < kRowsPerThread; ++j) khat[j] *= ksc;

    float kv[DV];
#pragma unroll
    for (int c = 0; c < DV; ++c) kv[c] = 0.0f;
#pragma unroll
    for (int j = 0; j < kRowsPerThread; ++j) {
#pragma unroll
      for (int c = 0; c < DV; ++c) {
        const float s = sreg[j][c] * dec;
        sreg[j][c] = s;
        kv[c] += s * khat[j];
      }
    }
    float vin[DV], delta[DV];
    load_dv<DV>(args.v + (std::size_t(p) * args.v_heads + h) * kV + d0, vin);
#pragma unroll
    for (int c = 0; c < DV; ++c) {
      float total = __shfl_sync(kMask, kv[c], 0, 4);
      total += __shfl_sync(kMask, kv[c], 1, 4);
      total += __shfl_sync(kMask, kv[c], 2, 4);
      total += __shfl_sync(kMask, kv[c], 3, 4);
      delta[c] = (vin[c] - total) * beta;
    }

    float o[DV];
#pragma unroll
    for (int c = 0; c < DV; ++c) o[c] = 0.0f;
#pragma unroll
    for (int j4 = 0; j4 < kRowsPerThread / 4; ++j4) {
      float q4[4];
      load_dv<4>(qp + 4 * j4, q4);
#pragma unroll
      for (int c4 = 0; c4 < 4; ++c4) {
        const float qh = q4[c4] * qsc;
#pragma unroll
        for (int c = 0; c < DV; ++c) {
          const float s = sreg[4 * j4 + c4][c] + khat[4 * j4 + c4] * delta[c];
          sreg[4 * j4 + c4][c] = s;
          o[c] = fmaf(s, qh, o[c]);
        }
      }
    }
    float sum[DV];
#pragma unroll
    for (int c = 0; c < DV; ++c) {
      sum[c] = __shfl_sync(kMask, o[c], 0, 4);
      sum[c] += __shfl_sync(kMask, o[c], 1, 4);
      sum[c] += __shfl_sync(kMask, o[c], 2, 4);
      sum[c] += __shfl_sync(kMask, o[c], 3, 4);
    }
    // One write per value dim: the segment's low lane, exactly where the BATCH_MAX kernel's rc == 0 wrote it.
    if (rc == 0) store_dv<DV>(args.out + (std::size_t(p) * args.v_heads + h) * kV + d0, sum);
  }

#pragma unroll
  for (int j = 0; j < kRowsPerThread; ++j) {
    float row[DV];
#pragma unroll
    for (int c = 0; c < DV; ++c) row[c] = sreg[j][c];
    store_dv<DV>(s_head + std::size_t(i0 + j) * kV, row);
  }
}

// ---- the WY form: 16 tokens a block, tensor cores, and the delta rule as one triangular solve ----
//
// The scan above is exact but its position loop is 2 x 128 serial multiply-adds a token; a chunk of 64 or more
// tokens instead solves the recurrence in closed form over blocks of C = 16:
//
//   A[t][s] = beta[t] * (k_t . k_s) * exp(prefix[t] - prefix[s])              s < t   (strictly lower)
//   P[t][s] =          (q_t . k_s) * exp(prefix[t] - prefix[s])              s <= t
//   delta[t] = beta[t] * (v_t - exp(prefix[t]) * (S^T k_t))
//   delta  <- (I + A)^-1 delta                                              (forward substitution)
//   out_t    = exp(prefix[t]) * (S^T q_t) + (P delta)_t
//   S       <- exp(prefix[C-1]) S + sum_t k_t (delta_t exp(prefix[C-1] - prefix[t]))^T
//
// and every one of those products is mma.sync.m16n8k16 over bf16 operands. The operands carry two bf16 terms
// (hi = round(x), lo = round(x - hi)) and the product is al*bh + ah*bl + ah*bh, which holds ~2^-16 relative per
// element while the accumulator stays fp32. One term alone (2^-8) does not survive 30 layers of compounding
// state; the test's bound is stated against the FP64 reference and the bench measures the drift over the real
// prompt.
//
// This is llama.cpp's `gdn_single` schedule (ggml-cuda/gated-delta-net-mma.cu), with our fp32 inputs and the
// in-kernel q/k normalisation: one block per (value head, 32-value slice), state in registers across the whole
// call, C=16 tokens a step, 8 warps.

constexpr int kWyC = 16;   // tokens one WY block solves together
constexpr int kWyV = 32;   // value columns one block owns
constexpr int kWyD = 128;  // key dims
constexpr int kWyWarps = 8;
constexpr int kWyThreads = kWyWarps * 32;

using bf16 = __nv_bfloat16;

__device__ __forceinline__ void mma_bf16(float (&d)[4], const std::uint32_t (&a)[4], const std::uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Two adjacent bf16 at (r, c), c even: one 32-bit shared read, the fragment word the mma wants.
__device__ __forceinline__ std::uint32_t bf2_at(const bf16* base, int stride, int r, int c) {
  return *reinterpret_cast<const std::uint32_t*>(base + r * stride + c);
}

// Two bf16 a row apart at the same column, packed low = row r: the transposed operand's k pair.
__device__ __forceinline__ std::uint32_t bf2_rows(const bf16* base, int stride, int r, int c) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(__bfloat162float(base[r * stride + c]),
                                                 __bfloat162float(base[(r + 1) * stride + c]));
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

// x as hi = bf16(x), lo = bf16(x - hi): the two-term operand the products above consume.
__device__ __forceinline__ void store2_bf16(bf16* hi, bf16* lo, float x, float y) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(x, y);
  const float2 rounded = __bfloat1622float2(h);
  *reinterpret_cast<__nv_bfloat162*>(hi) = h;
  *reinterpret_cast<__nv_bfloat162*>(lo) = __floats2bfloat162_rn(x - rounded.x, y - rounded.y);
}

__device__ __forceinline__ void store1_bf16(bf16* hi, bf16* lo, float x) {
  const bf16 h = bf16(x);
  *hi = h;
  *lo = bf16(x - __bfloat162float(h));
}

// d += A * B over K steps of 16. AT selects A stored as [k][m] (A's transpose), BT selects B stored as [k][n]
// (B's transpose); otherwise the stored matrix is [m][k] / [n][k] row-major. Every product carries both bf16
// residual terms.
template <bool AT, bool BT, int K>
__device__ __forceinline__ void wy_product(float (&d)[4], const bf16* ah, const bf16* al, int astride,
                                           const bf16* bh, const bf16* bl, int bstride, int row, int col) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  for (int k = 0; k < K; k += 16) {
    std::uint32_t a_hi[4], a_lo[4], b_hi[2], b_lo[2];
    if constexpr (AT) {
      const int c0 = row + g, c1 = row + g + 8, r0 = k + 2 * t, r1 = k + 8 + 2 * t;
      a_hi[0] = bf2_rows(ah, astride, r0, c0);
      a_hi[1] = bf2_rows(ah, astride, r0, c1);
      a_hi[2] = bf2_rows(ah, astride, r1, c0);
      a_hi[3] = bf2_rows(ah, astride, r1, c1);
      a_lo[0] = bf2_rows(al, astride, r0, c0);
      a_lo[1] = bf2_rows(al, astride, r0, c1);
      a_lo[2] = bf2_rows(al, astride, r1, c0);
      a_lo[3] = bf2_rows(al, astride, r1, c1);
    } else {
      const int r0 = row + g, r1 = row + g + 8, c0 = k + 2 * t, c1 = k + 8 + 2 * t;
      a_hi[0] = bf2_at(ah, astride, r0, c0);
      a_hi[1] = bf2_at(ah, astride, r1, c0);
      a_hi[2] = bf2_at(ah, astride, r0, c1);
      a_hi[3] = bf2_at(ah, astride, r1, c1);
      a_lo[0] = bf2_at(al, astride, r0, c0);
      a_lo[1] = bf2_at(al, astride, r1, c0);
      a_lo[2] = bf2_at(al, astride, r0, c1);
      a_lo[3] = bf2_at(al, astride, r1, c1);
    }
    if constexpr (BT) {
      const int c0 = col + g, r0 = k + 2 * t, r1 = k + 8 + 2 * t;
      b_hi[0] = bf2_rows(bh, bstride, r0, c0);
      b_hi[1] = bf2_rows(bh, bstride, r1, c0);
      b_lo[0] = bf2_rows(bl, bstride, r0, c0);
      b_lo[1] = bf2_rows(bl, bstride, r1, c0);
    } else {
      const int r0 = col + g, c0 = k + 2 * t, c1 = k + 8 + 2 * t;
      b_hi[0] = bf2_at(bh, bstride, r0, c0);
      b_hi[1] = bf2_at(bh, bstride, r0, c1);
      b_lo[0] = bf2_at(bl, bstride, r0, c0);
      b_lo[1] = bf2_at(bl, bstride, r0, c1);
    }
    mma_bf16(d, a_lo, b_hi);
    mma_bf16(d, a_hi, b_lo);
    mma_bf16(d, a_hi, b_hi);
  }
}

// Where one lane's four accumulator values sit in a 16x8 tile (PTX m16n8k16 D fragment).
__device__ __host__ constexpr int acc_row(int i) { return (i & 2) ? 8 : 0; }
__device__ __host__ constexpr int acc_col(int i) { return i & 1; }

__global__ __launch_bounds__(kWyThreads) void gdn_wy_kernel(const GdnStepsArgs args) {
  constexpr int C = kWyC, V = kWyV, D = kWyD, N = 8;
  constexpr int SLICES = D / V;                          // 4 blocks a head
  constexpr int STATE_TILES = (D / 16) * (V / N);        // 16x8 tiles of the state
  constexpr int PER_WARP = STATE_TILES / kWyWarps;       // 4
  static_assert(STATE_TILES % kWyWarps == 0, "the state must divide across the warps");

  // 16-byte aligned so the fragment loads' 32-bit reads of adjacent bf16 are naturally aligned.
  __shared__ __align__(16) bf16 sq_hi[C][D], sq_lo[C][D];
  __shared__ __align__(16) bf16 sk_hi[C][D], sk_lo[C][D];
  __shared__ __align__(16) bf16 sst_hi[D][V], sst_lo[D][V];
  __shared__ __align__(16) bf16 sd_hi[C][V], sd_lo[C][V];  // delta, then the decayed solution
  __shared__ __align__(16) bf16 sp_hi[C][C], sp_lo[C][C];
  __shared__ __align__(16) bf16 sinv_hi[C][C], sinv_lo[C][C];
  __shared__ __align__(16) bf16 ssol_hi[C][V], ssol_lo[C][V];
  __shared__ float slower[C][C];
  __shared__ float sprefix[C], sbeta[C];

  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int h = blockIdx.x / SLICES;
  const int slice = blockIdx.x % SLICES;
  const int v0 = slice * V;
  const int kh = h / (args.v_heads / kKHeadDim);
  const int g = lane >> 2, t = lane & 3;

  float* s_head = args.state + std::size_t(h) * kK * kV;
  float acc[PER_WARP][4];
#pragma unroll
  for (int j = 0; j < PER_WARP; ++j) {
    const int ti = warp + j * kWyWarps;
    const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[j][i] = s_head[std::size_t(r + g + acc_row(i)) * kV + v0 + c + 2 * t + acc_col(i)];
    }
  }

  for (int t0 = 0; t0 < args.n; t0 += C) {
    const int valid = min(C, args.n - t0);
    // Rows past `valid` are not the inverse's business; zeroing keeps a tail block from reading stale lower rows.
    for (int i = threadIdx.y * 32 + lane; i < C * C; i += kWyThreads) (&slower[0][0])[i] = 0.0f;

    // q and k for the block, normalised and staged: a warp owns one token (two tokens per warp for C = 16), so
    // the l2 norm is a warp reduction over the 128 dims and each lane stores four of them.
    for (int j = 0; j < C / kWyWarps; ++j) {
      const int tt = warp + kWyWarps * j;
      const bool ok = tt < valid;
      const float* qrow = args.q + (std::size_t(t0 + tt) * kKHeadDim + kh) * kK;
      const float* krow = args.k + (std::size_t(t0 + tt) * kKHeadDim + kh) * kK;
      const int d0 = lane * 4;
      float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), k4 = q4;
      if (ok) {
        q4 = *reinterpret_cast<const float4*>(qrow + d0);
        k4 = *reinterpret_cast<const float4*>(krow + d0);
      }
      float sq = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
      float sk = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xffffffffu, sq, off);
        sk += __shfl_down_sync(0xffffffffu, sk, off);
      }
      sq = __shfl_sync(0xffffffffu, sq, 0);
      sk = __shfl_sync(0xffffffffu, sk, 0);
      const float qsc = rsqrtf(sq + 1e-6f) * kQScale;
      const float ksc = rsqrtf(sk + 1e-6f);
      store2_bf16(&sq_hi[tt][d0], &sq_lo[tt][d0], q4.x * qsc, q4.y * qsc);
      store2_bf16(&sq_hi[tt][d0 + 2], &sq_lo[tt][d0 + 2], q4.z * qsc, q4.w * qsc);
      store2_bf16(&sk_hi[tt][d0], &sk_lo[tt][d0], k4.x * ksc, k4.y * ksc);
      store2_bf16(&sk_hi[tt][d0 + 2], &sk_lo[tt][d0 + 2], k4.z * ksc, k4.w * ksc);
    }

    // The state into shared, two bf16 terms, so the projections read it as an operand.
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
      const int ti = warp + j * kWyWarps;
      const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
      store2_bf16(&sst_hi[r + g][c + 2 * t], &sst_lo[r + g][c + 2 * t], acc[j][0], acc[j][1]);
      store2_bf16(&sst_hi[r + g + 8][c + 2 * t], &sst_lo[r + g + 8][c + 2 * t], acc[j][2], acc[j][3]);
    }

    // The gates: prefix[t] = sum of g up to t, and beta, all valid rows.
    if (warp == 0) {
      const int tt = lane;
      float gt = tt < valid ? args.g[std::size_t(t0 + tt) * args.v_heads + h] : 0.0f;
      const float bt = tt < valid ? args.beta[std::size_t(t0 + tt) * args.v_heads + h] : 0.0f;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float prev = __shfl_up_sync(0xffffffffu, gt, off);
        if (lane >= off) gt += prev;
      }
      if (tt < C) {
        sprefix[tt] = gt;
        sbeta[tt] = bt;
      }
    }
    __syncthreads();

    // Projection (warps 0-3, one 16x8 value tile each) and the Gram matrix (warps 4-7) run together:
    // delta = beta * (v - decay * K S) with the base output decay * Q S kept in registers for the output pass.
    float base[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (warp < 4) {
      const int c = warp * N;
      float qs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float ks[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      wy_product<false, true, D>(qs, &sq_hi[0][0], &sq_lo[0][0], D, &sst_hi[0][0], &sst_lo[0][0], V, 0, c);
      wy_product<false, true, D>(ks, &sk_hi[0][0], &sk_lo[0][0], D, &sst_hi[0][0], &sst_lo[0][0], V, 0, c);
#pragma unroll
      for (int i = 0; i < 4; i += 2) {  // i, i+1 are one row's adjacent columns: one two-term store
        const int tt = g + acc_row(i), vv = c + 2 * t;
        float d0 = 0.0f, d1 = 0.0f;
        if (tt < valid) {
          const float decay = expf(sprefix[tt]);
          const float* vrow = args.v + (std::size_t(t0 + tt) * args.v_heads + h) * kV + v0 + vv;
          d0 = sbeta[tt] * (vrow[0] - decay * ks[i]);
          d1 = sbeta[tt] * (vrow[1] - decay * ks[i + 1]);
          base[i] = decay * qs[i];
          base[i + 1] = decay * qs[i + 1];
        }
        store2_bf16(&sd_hi[tt][vv], &sd_lo[tt][vv], d0, d1);
      }
    } else {
      const int w = warp - 4;
      const bool gram = w < 2;
      const int c = (w % 2) * N;
      float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (gram) {
        wy_product<false, false, D>(x, &sk_hi[0][0], &sk_lo[0][0], D, &sk_hi[0][0], &sk_lo[0][0], D, 0, c);
      } else {
        wy_product<false, false, D>(x, &sq_hi[0][0], &sq_lo[0][0], D, &sk_hi[0][0], &sk_lo[0][0], D, 0, c);
      }
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        const int rr = g + acc_row(i), cc = c + 2 * t;
        float v0 = 0.0f, v1 = 0.0f;
        if (rr < valid) {
          if (cc <= rr) v0 = x[i] * expf(sprefix[rr] - sprefix[cc]);
          if (cc + 1 <= rr) v1 = x[i + 1] * expf(sprefix[rr] - sprefix[cc + 1]);
        }
        if (gram) {
          if (cc < rr) slower[rr][cc] = v0 * sbeta[rr];
          if (cc + 1 < rr) slower[rr][cc + 1] = v1 * sbeta[rr];
        } else {
          store2_bf16(&sp_hi[rr][cc], &sp_lo[rr][cc], v0, v1);
        }
      }
    }
    __syncthreads();

    // (I + A)^-1 by forward substitution, one row a warp, the row's 16 columns across the lanes.
    for (int row = warp; row < C; row += kWyWarps) {
      float x = lane == row ? 1.0f : (lane < row ? -slower[row][lane] : 0.0f);
      for (int pivot = row - 1; pivot > 0; --pivot) {
        const float xp = __shfl_sync(0xffffffffu, x, pivot);
        if (lane < pivot) x -= xp * slower[pivot][lane];
      }
      if (lane < C) store1_bf16(&sinv_hi[row][lane], &sinv_lo[row][lane], x);
    }
    __syncthreads();

    // solved = (I + A)^-1 delta
    if (warp < 4) {
      const int c = warp * N;
      float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      wy_product<false, true, C>(x, &sinv_hi[0][0], &sinv_lo[0][0], C, &sd_hi[0][0], &sd_lo[0][0], V, 0, c);
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        const int tt = g + acc_row(i), vv = c + 2 * t;
        store2_bf16(&ssol_hi[tt][vv], &ssol_lo[tt][vv], x[i], x[i + 1]);
      }
    }
    __syncthreads();

    // out = base + P solved
    if (warp < 4) {
      const int c = warp * N;
      float o[4] = {base[0], base[1], base[2], base[3]};
      wy_product<false, true, C>(o, &sp_hi[0][0], &sp_lo[0][0], C, &ssol_hi[0][0], &ssol_lo[0][0], V, 0, c);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int tt = g + acc_row(i), vv = c + 2 * t + acc_col(i);
        if (tt < valid) {
          args.out[(std::size_t(t0 + tt) * args.v_heads + h) * kV + v0 + vv] = o[i];
        }
      }
    }

    // The state's share of this block: each solved row scaled to the end of the block, then S = decay S + K^T d.
    for (int i = threadIdx.y * 32 + lane; i < C * V; i += kWyThreads) {
      const int tt = i / V, vv = i % V;
      const float x = __bfloat162float(ssol_hi[tt][vv]) + __bfloat162float(ssol_lo[tt][vv]);
      store1_bf16(&sd_hi[tt][vv], &sd_lo[tt][vv], x * expf(sprefix[valid - 1] - sprefix[tt]));
    }
    __syncthreads();

    const float decay_end = expf(sprefix[valid - 1]);
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
      const int ti = warp + j * kWyWarps;
      const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[j][i] *= decay_end;
      wy_product<true, true, C>(acc[j], &sk_hi[0][0], &sk_lo[0][0], D, &sd_hi[0][0], &sd_lo[0][0], V, r, c);
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < PER_WARP; ++j) {
    const int ti = warp + j * kWyWarps;
    const int r = (ti / (V / N)) * 16, c = (ti % (V / N)) * N;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s_head[std::size_t(r + g + acc_row(i)) * kV + v0 + c + 2 * t + acc_col(i)] = acc[j][i];
    }
  }
}

// ---- the per-position passes around the recurrence ---- verbatim from kernels/gdn/{conv,gates}.cu, one
// position at a time inside the block, so row t of the batched call is the single-token kernel's output.

constexpr int kConvThreads = 256;
constexpr int kNormThreads = 128;

__device__ __forceinline__ float silu(float v) { return v / (1.0f + __expf(-v)); }

__global__ __launch_bounds__(kConvThreads) void conv_silu_steps_kernel(const ConvStepsArgs args) {
  const int c = blockIdx.x * kConvThreads + threadIdx.x;
  if (c >= args.conv_dim) return;
  const int d = args.conv_dim;
  float* h0 = args.history;
  float* h1 = args.history + d;
  float* h2 = args.history + 2 * d;
  float x0 = h0[c], x1 = h1[c], x2 = h2[c];
  const float* w = args.weight + std::size_t(c) * gdn::CONV_K;
  for (int p = 0; p < args.n; ++p) {
    const float xn = args.x[std::size_t(p) * d + c];
    const float acc = w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * xn;
    args.y[std::size_t(p) * d + c] = silu(acc);
    x0 = x1;
    x1 = x2;
    x2 = xn;
  }
  h0[c] = x0;
  h1[c] = x1;
  h2[c] = x2;
}

// Contiguous q/k/v per row: the output layout is the single-token gather's, applied to every row of the block.
__global__ __launch_bounds__(256) void gather_qkv_rows_kernel(const GatherQkvRowsArgs args) {
  const int kt = args.key_heads * args.key_dim;
  const int vt = args.value_heads * args.value_dim;
  const int per_row = 2 * kt + vt;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= args.rows * per_row) return;
  const int t = i / per_row;
  const int j = i - t * per_row;
  const float* src = args.qkv + std::size_t(t) * per_row;
  if (j < kt) {
    const int kh = j / args.key_dim, d = j - kh * args.key_dim;
    args.q[std::size_t(t) * kt + j] = src[args.grouped ? kh * (2 * args.key_dim + vt / args.key_heads) + d : j];
  } else if (j < 2 * kt) {
    const int jj = j - kt;
    const int kh = jj / args.key_dim, d = jj - kh * args.key_dim;
    args.k[std::size_t(t) * kt + jj] =
        src[args.grouped ? kh * (2 * args.key_dim + vt / args.key_heads) + args.key_dim + d : j];
  } else {
    const int jj = j - 2 * kt;
    const int kh = jj / (vt / args.key_heads);
    const int d = jj - kh * (vt / args.key_heads);
    args.v[std::size_t(t) * vt + jj] =
        src[args.grouped ? kh * (2 * args.key_dim + vt / args.key_heads) + 2 * args.key_dim + d : j];
  }
}

__global__ void gdn_gates_rows_kernel(const GdnGatesRowsArgs args) {  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= args.rows * args.heads) return;
  const int h = i % args.heads;
  const float b = args.b[i];
  args.beta[i] = 1.0f / (1.0f + __expf(-b));
  const float x = args.a[i] + args.dt_bias[h];
  const float softplus = x > 20.0f ? x : __logf(1.0f + __expf(x));
  args.g[i] = -__expf(args.a_log[h]) * softplus;
}

__global__ __launch_bounds__(kNormThreads) void gated_norm_rows_kernel(const GatedNormRowsArgs args) {
  const int row = blockIdx.x;
  const int d = threadIdx.x;
  const int base = row * args.v_dim;
  __shared__ float warp_sums[kNormThreads / 32];
  __shared__ float inv;

  const float x = args.x[base + d];
  float sum = warp_sum(x * x);
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kNormThreads / 32; ++w) total += warp_sums[w];
    inv = rsqrtf(total / float(args.v_dim) + args.eps);
  }
  __syncthreads();

  const float z = args.z[base + d];
  args.x[base + d] = x * inv * args.weight[d] * silu(z);
}

// The column group and value dims per lane of the chunk scan. All four carry the same arithmetic per (head,
// value dim) — only how many of them a block and a lane hold changes — so the choice is a scheduling one and
// every tile is bitwise equal to the others. QWEN35MOE_GDN_TILE pins one; the default is measured at the bottom
// of this file's history (bench: tests/kernels/test_qwen35moe_batch.cpp, QWEN35MOE_BATCH_GDN_BENCH=1).
struct GdnTile {
  int cg;
  int dv;
  const char* name;
};
constexpr GdnTile kGdnTiles[] = {
    {16, 2, "16x2"},  // 256 blocks of 32 threads: two independent chains a lane
    {32, 4, "32x4"},  // 128 blocks of 32 threads: four chains, q/k norm amortised 4x
    {8, 1, "8x1"},    // 512 blocks of 32 threads: the shipped thread mapping, more blocks
    {16, 4, "16x4"},  // 256 blocks of 16 threads: four chains, half a warp a block
    {32, 2, "32x2"},  // 128 blocks of 64 threads: two blocks a warp-pair, two chains
    {64, 4, "64x4"},  // 64 blocks of 64 threads: four chains, one block a SM
    {128, 4, "128x4"},// 32 blocks of 128 threads: four chains, a head a block
};
constexpr int kGdnTileCount = int(sizeof(kGdnTiles) / sizeof(kGdnTiles[0]));

int gdn_tile_choice() {
  const char* env = std::getenv("QWEN35MOE_GDN_TILE");
  if (!env) return 3;  // 16x4: the tile measured fastest on supra (bench, 256 rows: 0.171 ms a layer)
  const int v = std::atoi(env);
  return v >= 0 && v < kGdnTileCount ? v : 3;
}

// The WY form is selected at the width llama.cpp selects theirs: 64 tokens, where a 16-token triangular solve
// has enough rows to pay for the extra Gram work. QWEN35MOE_GDN_WY=0 pins the fp32 scan (the A/B and the
// bitwise gate's form).
// Neutral by measurement: 7.33 against 7.30 ms a chunk, because the WY form does 3.2x the MACs (two-term bf16 is
// three mmas plus a 16x16 Gram and a triangular solve) and is instruction-bound on fragment assembly rather than
// arithmetic. It stays compiled and testable; QWEN35MOE_GDN_WY=1 selects it.
constexpr int kGdnWyMinRows = 1 << 30;

bool gdn_wy_enabled() {
  const char* env = std::getenv("QWEN35MOE_GDN_WY");
  return !(env && std::atoi(env) == 0);
}

}  // namespace

cudaError_t gdn_recurrent_steps(const GdnStepsArgs& args, cudaStream_t stream) {
  if (!args.q || !args.k || !args.v || !args.beta || !args.g || !args.state || !args.out) {
    return cudaErrorInvalidValue;
  }
  if (args.n < 1 || args.n > BATCH_MAX) return cudaErrorInvalidValue;
  if (args.v_heads != 32) return cudaErrorInvalidValue;  // this pack's linear_value_num_heads
  const dim3 grid(args.v_heads, kColGroups);
  gdn_steps_kernel<32><<<grid, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t gdn_recurrent_chunk(const GdnStepsArgs& args, cudaStream_t stream) {
  if (!args.q || !args.k || !args.v || !args.beta || !args.g || !args.state || !args.out) {
    return cudaErrorInvalidValue;
  }
  if (args.n < 1 || args.n > GDN_CHUNK_MAX) return cudaErrorInvalidValue;
  if (args.v_heads != 32) return cudaErrorInvalidValue;  // this pack's linear_value_num_heads
  // At 64 rows and up the chunk pays for a tensor-core triangular solve; below it the scan is cheaper, and it
  // is the form the bitwise gate pins.
  if (args.n >= kGdnWyMinRows && gdn_wy_enabled()) {
    const dim3 grid(args.v_heads * (kV / kWyV));
    gdn_wy_kernel<<<grid, dim3(32, kWyWarps), 0, stream>>>(args);
    return cudaGetLastError();
  }
  switch (gdn_tile_choice()) {
    case 0: {
      const dim3 grid(args.v_heads, kV / 16);
      gdn_chunk_vec_kernel<32, 16, 2><<<grid, 4 * (16 / 2), 0, stream>>>(args);
      break;
    }
    case 1: {
      const dim3 grid(args.v_heads, kV / 32);
      gdn_chunk_vec_kernel<32, 32, 4><<<grid, 4 * (32 / 4), 0, stream>>>(args);
      break;
    }
    case 2: {
      const dim3 grid(args.v_heads, kV / 8);
      gdn_chunk_vec_kernel<32, 8, 1><<<grid, 4 * (8 / 1), 0, stream>>>(args);
      break;
    }
    case 3: {
      const dim3 grid(args.v_heads, kV / 16);
      gdn_chunk_vec_kernel<32, 16, 4><<<grid, 4 * (16 / 4), 0, stream>>>(args);
      break;
    }
    case 4: {
      const dim3 grid(args.v_heads, kV / 32);
      gdn_chunk_vec_kernel<32, 32, 2><<<grid, 4 * (32 / 2), 0, stream>>>(args);
      break;
    }
    case 5: {
      const dim3 grid(args.v_heads, kV / 64);
      gdn_chunk_vec_kernel<32, 64, 4><<<grid, 4 * (64 / 4), 0, stream>>>(args);
      break;
    }
    default: {
      const dim3 grid(args.v_heads, 1);
      gdn_chunk_vec_kernel<32, 128, 4><<<grid, 4 * (128 / 4), 0, stream>>>(args);
      break;
    }
  }
  return cudaGetLastError();
}

cudaError_t conv_silu_steps(const ConvStepsArgs& args, cudaStream_t stream) {
  if (!args.x || !args.weight || !args.history || !args.y) return cudaErrorInvalidValue;
  if (args.conv_dim <= 0 || args.n < 1 || args.n > BATCH_MAX) return cudaErrorInvalidValue;
  const int blocks = (args.conv_dim + kConvThreads - 1) / kConvThreads;
  conv_silu_steps_kernel<<<blocks, kConvThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t gather_qkv_rows(const GatherQkvRowsArgs& args, cudaStream_t stream) {
  if (!args.qkv || !args.q || !args.k || !args.v) return cudaErrorInvalidValue;
  if (args.key_heads <= 0 || args.key_dim <= 0 || args.value_heads <= 0 || args.value_dim <= 0) {
    return cudaErrorInvalidValue;
  }
  if (args.rows < 1 || args.rows > BATCH_MAX) return cudaErrorInvalidValue;
  if (args.value_heads % args.key_heads) return cudaErrorInvalidValue;
  const int total = args.rows * (2 * args.key_heads * args.key_dim + args.value_heads * args.value_dim);
  gather_qkv_rows_kernel<<<(total + 255) / 256, 256, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t gdn_gates_rows(const GdnGatesRowsArgs& args, cudaStream_t stream) {  if (!args.a || !args.b || !args.dt_bias || !args.a_log || !args.beta || !args.g) return cudaErrorInvalidValue;
  if (args.heads <= 0 || args.rows < 1 || args.rows > BATCH_MAX) return cudaErrorInvalidValue;
  const int total = args.heads * args.rows;
  gdn_gates_rows_kernel<<<(total + 127) / 128, 128, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t gated_norm_rows(const GatedNormRowsArgs& args, cudaStream_t stream) {
  if (!args.x || !args.z || !args.weight) return cudaErrorInvalidValue;
  if (args.heads <= 0 || args.v_dim != kNormThreads || args.rows < 1 || args.rows > BATCH_MAX) {
    return cudaErrorInvalidValue;
  }
  gated_norm_rows_kernel<<<args.rows * args.heads, kNormThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

void gdn_recurrent_steps_cpu(const GdnStepsArgs& args, double* state, double* out) {
  const int group = args.v_heads / gdn::GDN_K_HEADS;
  for (int p = 0; p < args.n; ++p) {
    for (int h = 0; h < args.v_heads; ++h) {
      const int kh = h / group;
      double q_hat[gdn::GDN_K_DIM], k_hat[gdn::GDN_K_DIM];
      double q_norm = 0.0, k_norm = 0.0;
      for (int i = 0; i < gdn::GDN_K_DIM; ++i) {
        const double q = double(args.q[std::size_t(p) * gdn::GDN_K_HEADS * gdn::GDN_K_DIM + kh * gdn::GDN_K_DIM + i]);
        const double k = double(args.k[std::size_t(p) * gdn::GDN_K_HEADS * gdn::GDN_K_DIM + kh * gdn::GDN_K_DIM + i]);
        q_norm += q * q;
        k_norm += k * k;
      }
      const double q_scale = 1.0 / std::sqrt(q_norm + 1e-6) / std::sqrt(double(gdn::GDN_K_DIM));
      const double k_scale = 1.0 / std::sqrt(k_norm + 1e-6);
      for (int i = 0; i < gdn::GDN_K_DIM; ++i) {
        q_hat[i] = double(args.q[std::size_t(p) * gdn::GDN_K_HEADS * gdn::GDN_K_DIM + kh * gdn::GDN_K_DIM + i]) * q_scale;
        k_hat[i] = double(args.k[std::size_t(p) * gdn::GDN_K_HEADS * gdn::GDN_K_DIM + kh * gdn::GDN_K_DIM + i]) * k_scale;
      }
      const double decay = std::exp(double(args.g[std::size_t(p) * args.v_heads + h]));
      const double beta = double(args.beta[std::size_t(p) * args.v_heads + h]);
      double* s_head = state + std::size_t(h) * gdn::GDN_K_DIM * gdn::GDN_V_DIM;
      double* out_head = out + (std::size_t(p) * args.v_heads + h) * gdn::GDN_V_DIM;
      for (int d = 0; d < gdn::GDN_V_DIM; ++d) {
        double kv = 0.0;
        for (int i = 0; i < gdn::GDN_K_DIM; ++i) {
          double& s = s_head[std::size_t(i) * gdn::GDN_V_DIM + d];
          s *= decay;
          kv += s * k_hat[i];
        }
        const double delta = (double(args.v[(std::size_t(p) * args.v_heads + h) * gdn::GDN_V_DIM + d]) - kv) * beta;
        double o = 0.0;
        for (int i = 0; i < gdn::GDN_K_DIM; ++i) {
          double& s = s_head[std::size_t(i) * gdn::GDN_V_DIM + d];
          s += k_hat[i] * delta;
          o += s * q_hat[i];
        }
        out_head[d] = o;
      }
    }
  }
}

}  // namespace ingine::arch::qwen35moe::kernels
