#include "arch/qwen38/kernels/batch/batch_gdn.h"

#include <cmath>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstddef>
#include "arch/qwen38/kernels/batch/batch_gemv.h"
#include "kernels/gdn/conv.h"

namespace oblinfer::arch::qwen38::kernels {
namespace {

namespace gdn = oblinfer::kernels::gdn;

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

// K_HEADS defaults to the whole model's 16; the GDN head split (plans/20261202_gdn-head-split.md)
// runs a card's <24, 8> — the q/k row pitch is K_HEADS * kK, so a card slice (8 key heads per row)
// must not be indexed with the full 16-head pitch.
template <int V_HEADS, int K_HEADS = kKHeadDim>
__global__ __launch_bounds__(kThreads) void gdn_steps_kernel(const GdnStepsArgs args) {
  static_assert(V_HEADS % K_HEADS == 0, "key heads must divide value heads");
  constexpr int GROUP = V_HEADS / K_HEADS;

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
    const float* qp = args.q + std::size_t(p) * K_HEADS * kK + kh * kK;
    const float* kp = args.k + std::size_t(p) * K_HEADS * kK + kh * kK;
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
    if (args.snaps && p + 1 < args.n && p < args.snap_end) {  // 4-D: snapshot after position p
      float* sn = args.snaps + std::size_t(p) * args.v_heads * kK * kV + std::size_t(h) * kK * kV + d;
#pragma unroll
      for (int j = 0; j < kRowsPerThread; ++j) sn[std::size_t(i0 + j) * kV] = sreg[j];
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

// The chunk form of the same block: the mapping is transposed so a four-lane segment of a warp owns one value
// dim, its lanes holding the 128 key dims between them. Both reductions of a position are then three shuffles
// inside the segment, and the block has no barrier at all — 7 __syncthreads a position became none, which is
// what a serial position costs when every barrier is a full-block rendezvous. The sums are the BATCH_MAX
// kernel's, in its order (each lane sums 32 consecutive dims; the four partials are added 0, 1, 2, 3), and the
// normalised q/k products are rounded the same way, so the state and the output stay bitwise what the BATCH_MAX
// launches produce.
template <int V_HEADS, int K_HEADS = kKHeadDim>
__global__ __launch_bounds__(kThreads) void gdn_chunk_kernel(const GdnStepsArgs args) {
  static_assert(V_HEADS % K_HEADS == 0, "key heads must divide value heads");
  constexpr int GROUP = V_HEADS / K_HEADS;
  const int h = blockIdx.x;
  const int kh = h / GROUP;
  const int cg = threadIdx.x >> 2;  // value dim of this segment; eight segments per warp
  const int rc = threadIdx.x & 3;   // the 32 key dims this lane holds: a quarter of the segment's 128
  const int d = blockIdx.y * kColGroup + cg;
  const int i0 = rc * kRowsPerThread;

  float* s_head = args.state + std::size_t(h) * kK * kV + d;
  float sreg[kRowsPerThread];
#pragma unroll
  for (int j = 0; j < kRowsPerThread; ++j) sreg[j] = s_head[std::size_t(i0 + j) * kV];

  for (int p = 0; p < args.n; ++p) {
    const float* qp = args.q + std::size_t(p) * K_HEADS * kK + kh * kK;
    const float* kp = args.k + std::size_t(p) * K_HEADS * kK + kh * kK;
    float sq = 0.0f, sk = 0.0f;
#pragma unroll
    for (int j = 0; j < kRowsPerThread; ++j) {
      const float qv = qp[i0 + j], kv = kp[i0 + j];
      sq += qv * qv;
      sk += kv * kv;
    }
    // The four 32-dim partials, added in row-chunk order: the BATCH_MAX kernel's thread 0 walk of w_sum.
    float aq = __shfl_sync(0xffffffffu, sq, 0, 4);
    aq += __shfl_sync(0xffffffffu, sq, 1, 4);
    aq += __shfl_sync(0xffffffffu, sq, 2, 4);
    aq += __shfl_sync(0xffffffffu, sq, 3, 4);
    float ak = __shfl_sync(0xffffffffu, sk, 0, 4);
    ak += __shfl_sync(0xffffffffu, sk, 1, 4);
    ak += __shfl_sync(0xffffffffu, sk, 2, 4);
    ak += __shfl_sync(0xffffffffu, sk, 3, 4);
    const float qsc = rsqrtf(aq + 1e-6f) * kQScale;
    const float ksc = rsqrtf(ak + 1e-6f);
    const float dec = expf(args.g[std::size_t(p) * args.v_heads + h]);
    const float beta = args.beta[std::size_t(p) * args.v_heads + h];

    float khat[kRowsPerThread];
#pragma unroll
    for (int j = 0; j < kRowsPerThread; ++j) khat[j] = kp[i0 + j] * ksc;

    float kv = 0.0f;
#pragma unroll
    for (int j = 0; j < kRowsPerThread; ++j) {
      const float s = sreg[j] * dec;
      sreg[j] = s;
      kv += s * khat[j];
    }
    float total = __shfl_sync(0xffffffffu, kv, 0, 4);
    total += __shfl_sync(0xffffffffu, kv, 1, 4);
    total += __shfl_sync(0xffffffffu, kv, 2, 4);
    total += __shfl_sync(0xffffffffu, kv, 3, 4);
    const float v = args.v[(std::size_t(p) * args.v_heads + h) * kV + d];
    const float delta = (v - total) * beta;

    float o = 0.0f;
#pragma unroll
    for (int j = 0; j < kRowsPerThread; ++j) {
      const float s = sreg[j] + khat[j] * delta;
      sreg[j] = s;
      const float qh = qp[i0 + j] * qsc;
      o = fmaf(s, qh, o);
    }
    float sum = __shfl_sync(0xffffffffu, o, 0, 4);
    sum += __shfl_sync(0xffffffffu, o, 1, 4);
    sum += __shfl_sync(0xffffffffu, o, 2, 4);
    sum += __shfl_sync(0xffffffffu, o, 3, 4);
    // One write per value dim: the segment's low lane, exactly where the BATCH_MAX kernel's rc == 0 wrote it.
    if (rc == 0) args.out[(std::size_t(p) * args.v_heads + h) * kV + d] = sum;
  }

#pragma unroll
  for (int j = 0; j < kRowsPerThread; ++j) s_head[std::size_t(i0 + j) * kV] = sreg[j];
}

__device__ __forceinline__ void gdn_mma_f16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                            std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t gdn_pack_h2(__half lo, __half hi) {
  const __half2 h2 = __halves2half2(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h2);
}

// Tensor-Core Chunkwise Parallel WY GDN (C = 32, mma.m16n8k16.f32.f16.f16.f32):
// Keeps S[128][32] permanently in mma.m16n8k16 FP32 accumulator registers `s_acc[2][4][4]` across the
// whole 512-token chunk. Runs K*K^T, Q*K^T, K*S, Q*S, and S += K^T*U_dec on Tensor Cores with only
// 5 __syncthreads() per 32 tokens (vs 128 in scalar WY and 32 serial dependent steps in gdn_chunk_kernel).
template <int V_HEADS, int K_HEADS = kKHeadDim>
__global__ __launch_bounds__(kThreads, 2) void gdn_chunk_wy_kernel(const GdnStepsArgs args) {
  static_assert(V_HEADS % K_HEADS == 0, "key heads must divide value heads");
  constexpr int GROUP = V_HEADS / K_HEADS;
  constexpr int C = 32;
  constexpr int KP = kK + 8;   // 136 halfs (bank-conflict-free)
  constexpr int CP = C + 8;    // 40 halfs

  const int h = int(blockIdx.x);
  const int kh = h / GROUP;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;     // 0..7
  const int t = lane & 3;      // 0..3
  const int v_base = int(blockIdx.y) * kColGroup;
  const int k_warp = warp * 32;

  // Load S[128][32] directly into mma.m16n8k16 FP32 accumulator layout s_acc[mi=0..1][ni=0..3][0..3].
  float* const s_head = args.state + std::size_t(h) * kK * kV + v_base;
  float s_acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = k_warp + mi * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c0 = ni * 8 + 2 * t;
      const float2 f0 = *reinterpret_cast<const float2*>(s_head + std::size_t(r0) * kV + c0);
      const float2 f1 = *reinterpret_cast<const float2*>(s_head + std::size_t(r1) * kV + c0);
      s_acc[mi][ni][0] = f0.x;
      s_acc[mi][ni][1] = f0.y;
      s_acc[mi][ni][2] = f1.x;
      s_acc[mi][ni][3] = f1.y;
    }
  }

  __shared__ __align__(16) union {
    __half q[C][KP];                                // 8704 B
    struct {
      __half t_h[C][CP];                            // 2560 B (T = A^-1, [M=32, K=32] row-major)
      __half rhs_t[C][CP];                          // 2560 B (rhs^T, [N=32, K=32] row-major)
      __half u_t[C][CP];                            // 2560 B (U_tilde^T, [N=32, K=32] row-major)
    } mat;                                          // 7680 B <= 8704 B (reused after Barrier 2)
  } s_q_or_mat;
  __shared__ __align__(16) __half s_k[C][KP];       // 8704 B
  __shared__ __align__(16) __half s_st[C][KP];      // 8704 B (S^T[v_col][k_row])
  __shared__ float s_A[C][C];                       // 4096 B (A -> T = A^-1)
  __shared__ __align__(16) __half s_P[C][CP];       // 2560 B (P, [M=32, K=32] row-major)
  __shared__ float s_qs[C][kColGroup];              // 4096 B
  __shared__ union {
    float ks[C][kColGroup];                         // 4096 B
    __half ut[C][CP];                               // 2560 B (reused for U_dec^T[v_col][tok])
  } s_buf;
  __shared__ float s_beta[C];
  __shared__ float s_G[C];
  __shared__ float s_expG[C];

  const int w_mi = warp >> 1;          // 0 or 1 (16-row tile of [32, 32])
  const int w_ni0 = (warp & 1) << 1;   // 0 or 2 (pair of 8-col tiles)

  for (int p0 = 0; p0 < args.n; p0 += C) {
    const int len = min(C, args.n - p0);

    // 1) Stage & L2-normalize Q_f16[C][128], K_f16[C][128], G/beta, and write S^T_f16[32][128] from s_acc.
    for (int row = warp; row < C; row += 4) {
      if (row < len) {
        const float* qp = args.q + std::size_t(p0 + row) * K_HEADS * kK + kh * kK;
        const float* kp = args.k + std::size_t(p0 + row) * K_HEADS * kK + kh * kK;
        const float4 qv = reinterpret_cast<const float4*>(qp)[lane];
        const float4 kv = reinterpret_cast<const float4*>(kp)[lane];
        float qn = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        float kn = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          qn += __shfl_xor_sync(0xffffffffu, qn, off);
          kn += __shfl_xor_sync(0xffffffffu, kn, off);
        }
        const float qsc = rsqrtf(qn + 1e-6f) * kQScale;
        const float ksc = rsqrtf(kn + 1e-6f);
        const __half2 q0 = __floats2half2_rn(qv.x * qsc, qv.y * qsc);
        const __half2 q1 = __floats2half2_rn(qv.z * qsc, qv.w * qsc);
        const __half2 k0 = __floats2half2_rn(kv.x * ksc, kv.y * ksc);
        const __half2 k1 = __floats2half2_rn(kv.z * ksc, kv.w * ksc);
        reinterpret_cast<uint2*>(s_q_or_mat.q[row])[lane] =
            make_uint2(*reinterpret_cast<const unsigned*>(&q0), *reinterpret_cast<const unsigned*>(&q1));
        reinterpret_cast<uint2*>(s_k[row])[lane] =
            make_uint2(*reinterpret_cast<const unsigned*>(&k0), *reinterpret_cast<const unsigned*>(&k1));
      } else {
        reinterpret_cast<uint2*>(s_q_or_mat.q[row])[lane] = make_uint2(0, 0);
        reinterpret_cast<uint2*>(s_k[row])[lane] = make_uint2(0, 0);
      }
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = k_warp + mi * 16 + g;
      const int r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int c0 = ni * 8 + 2 * t;
        s_st[c0][r0] = __float2half_rn(s_acc[mi][ni][0]);
        s_st[c0 + 1][r0] = __float2half_rn(s_acc[mi][ni][1]);
        s_st[c0][r1] = __float2half_rn(s_acc[mi][ni][2]);
        s_st[c0 + 1][r1] = __float2half_rn(s_acc[mi][ni][3]);
      }
    }
    if (tid == 0) {
      float acc_g = 0.0f;
      for (int row = 0; row < len; ++row) {
        acc_g += args.g[std::size_t(p0 + row) * args.v_heads + h];
        s_G[row] = acc_g;
        s_expG[row] = expf(acc_g);
        s_beta[row] = args.beta[std::size_t(p0 + row) * args.v_heads + h];
      }
      for (int row = len; row < C; ++row) {
        s_G[row] = acc_g;
        s_expG[row] = 0.0f;
        s_beta[row] = 0.0f;
      }
    }
    __syncthreads();  // Barrier 1

    // 2) Tensor-Core GEMMs: A_raw = K*K^T, P_raw = Q*K^T, KS = K*S, QS = Q*S (each warp computes 2 of 8 16x8 tiles).
    float dA[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    float dP[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    float dKS[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    float dQS[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    const int row_lo = w_mi * 16 + g;
    const int row_hi = row_lo + 8;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const int kc = kk * 16;
      const std::uint32_t ak[4] = {
          *reinterpret_cast<const std::uint32_t*>(&s_k[row_lo][kc + 2 * t]),
          *reinterpret_cast<const std::uint32_t*>(&s_k[row_hi][kc + 2 * t]),
          *reinterpret_cast<const std::uint32_t*>(&s_k[row_lo][kc + 8 + 2 * t]),
          *reinterpret_cast<const std::uint32_t*>(&s_k[row_hi][kc + 8 + 2 * t])};
      const std::uint32_t aq[4] = {
          *reinterpret_cast<const std::uint32_t*>(&s_q_or_mat.q[row_lo][kc + 2 * t]),
          *reinterpret_cast<const std::uint32_t*>(&s_q_or_mat.q[row_hi][kc + 2 * t]),
          *reinterpret_cast<const std::uint32_t*>(&s_q_or_mat.q[row_lo][kc + 8 + 2 * t]),
          *reinterpret_cast<const std::uint32_t*>(&s_q_or_mat.q[row_hi][kc + 8 + 2 * t])};
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int col_g = (w_ni0 + u) * 8 + g;
        const std::uint32_t bk0 = *reinterpret_cast<const std::uint32_t*>(&s_k[col_g][kc + 2 * t]);
        const std::uint32_t bk1 = *reinterpret_cast<const std::uint32_t*>(&s_k[col_g][kc + 8 + 2 * t]);
        const std::uint32_t bs0 = *reinterpret_cast<const std::uint32_t*>(&s_st[col_g][kc + 2 * t]);
        const std::uint32_t bs1 = *reinterpret_cast<const std::uint32_t*>(&s_st[col_g][kc + 8 + 2 * t]);
        gdn_mma_f16(dA[u], ak, bk0, bk1);
        gdn_mma_f16(dP[u], aq, bk0, bk1);
        gdn_mma_f16(dKS[u], ak, bs0, bs1);
        gdn_mma_f16(dQS[u], aq, bs0, bs1);
      }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c0 = (w_ni0 + u) * 8 + 2 * t;
      const int c1 = c0 + 1;
      auto store_ap = [&](int r, int c, float val_a, float val_p) {
        if (c == r) {
          s_A[r][c] = 1.0f;
          s_P[r][c] = (r < len) ? __float2half_rn(val_p) : __float2half(0.0f);
        } else if (c < r && r < len) {
          const float dec = expf(s_G[r] - s_G[c]);
          s_A[r][c] = s_beta[r] * dec * val_a;
          s_P[r][c] = __float2half_rn(dec * val_p);
        } else {
          s_A[r][c] = 0.0f;
          s_P[r][c] = __float2half(0.0f);
        }
      };
      store_ap(row_lo, c0, dA[u][0], dP[u][0]);
      store_ap(row_lo, c1, dA[u][1], dP[u][1]);
      store_ap(row_hi, c0, dA[u][2], dP[u][2]);
      store_ap(row_hi, c1, dA[u][3], dP[u][3]);
      s_buf.ks[row_lo][c0] = dKS[u][0];
      s_buf.ks[row_lo][c1] = dKS[u][1];
      s_buf.ks[row_hi][c0] = dKS[u][2];
      s_buf.ks[row_hi][c1] = dKS[u][3];
      s_qs[row_lo][c0] = dQS[u][0];
      s_qs[row_lo][c1] = dQS[u][1];
      s_qs[row_hi][c0] = dQS[u][2];
      s_qs[row_hi][c1] = dQS[u][3];
    }
    __syncthreads();  // Barrier 2

    // 3) Invert unit lower-triangular A -> T (warp 0) + stage T_f16, in parallel with staging rhs^T_f16.
    if (warp == 0) {
      const int j = lane;
      for (int r = 1; r < len; ++r) {
        float sum = 0.0f;
        if (j < r) {
          for (int m = j; m < r; ++m) sum = fmaf(s_A[r][m], (m == j ? 1.0f : s_A[m][j]), sum);
        }
        __syncwarp();
        if (j < r) s_A[r][j] = -sum;
        __syncwarp();
      }
#pragma unroll
      for (int r = 0; r < C; ++r) s_q_or_mat.mat.t_h[r][j] = __float2half_rn(s_A[r][j]);
    } else {
      for (int r = warp - 1; r < C; r += 3) {
        if (r < len) {
          const float v = args.v[(std::size_t(p0 + r) * args.v_heads + h) * kV + v_base + lane];
          s_q_or_mat.mat.rhs_t[lane][r] = __float2half_rn(s_beta[r] * (v - s_expG[r] * s_buf.ks[r][lane]));
        } else {
          s_q_or_mat.mat.rhs_t[lane][r] = __float2half(0.0f);
        }
      }
    }
    __syncthreads();  // Barrier 3

    // 4) Tensor-Core GEMM: U_tilde = T * rhs ([32, 32] * [32, 32]), store U_tilde^T and U_dec^T in f16.
    float dU[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int kc = kk * 16;
      const std::uint32_t at[4] = {
          *reinterpret_cast<const std::uint32_t*>(&s_q_or_mat.mat.t_h[row_lo][kc + 2 * t]),
          *reinterpret_cast<const std::uint32_t*>(&s_q_or_mat.mat.t_h[row_hi][kc + 2 * t]),
          *reinterpret_cast<const std::uint32_t*>(&s_q_or_mat.mat.t_h[row_lo][kc + 8 + 2 * t]),
          *reinterpret_cast<const std::uint32_t*>(&s_q_or_mat.mat.t_h[row_hi][kc + 8 + 2 * t])};
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int col_g = (w_ni0 + u) * 8 + g;
        const std::uint32_t br0 = *reinterpret_cast<const std::uint32_t*>(&s_q_or_mat.mat.rhs_t[col_g][kc + 2 * t]);
        const std::uint32_t br1 = *reinterpret_cast<const std::uint32_t*>(&s_q_or_mat.mat.rhs_t[col_g][kc + 8 + 2 * t]);
        gdn_mma_f16(dU[u], at, br0, br1);
      }
    }
    const float G_last = s_G[len - 1];
    const float dec_lo = (row_lo < len) ? expf(G_last - s_G[row_lo]) : 0.0f;
    const float dec_hi = (row_hi < len) ? expf(G_last - s_G[row_hi]) : 0.0f;
    const __half zero_h = __float2half(0.0f);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c0 = (w_ni0 + u) * 8 + 2 * t;
      const int c1 = c0 + 1;
      if (row_lo < len) {
        s_q_or_mat.mat.u_t[c0][row_lo] = __float2half_rn(dU[u][0]);
        s_q_or_mat.mat.u_t[c1][row_lo] = __float2half_rn(dU[u][1]);
        s_buf.ut[c0][row_lo] = __float2half_rn(dU[u][0] * dec_lo);
        s_buf.ut[c1][row_lo] = __float2half_rn(dU[u][1] * dec_lo);
      } else {
        s_q_or_mat.mat.u_t[c0][row_lo] = zero_h;
        s_q_or_mat.mat.u_t[c1][row_lo] = zero_h;
        s_buf.ut[c0][row_lo] = zero_h;
        s_buf.ut[c1][row_lo] = zero_h;
      }
      if (row_hi < len) {
        s_q_or_mat.mat.u_t[c0][row_hi] = __float2half_rn(dU[u][2]);
        s_q_or_mat.mat.u_t[c1][row_hi] = __float2half_rn(dU[u][3]);
        s_buf.ut[c0][row_hi] = __float2half_rn(dU[u][2] * dec_hi);
        s_buf.ut[c1][row_hi] = __float2half_rn(dU[u][3] * dec_hi);
      } else {
        s_q_or_mat.mat.u_t[c0][row_hi] = zero_h;
        s_q_or_mat.mat.u_t[c1][row_hi] = zero_h;
        s_buf.ut[c0][row_hi] = zero_h;
        s_buf.ut[c1][row_hi] = zero_h;
      }
    }
    __syncthreads();  // Barrier 4

    // 5) Tensor-Core GEMMs: O = exp(G)*QS + P*U_tilde AND S_acc = dec_last*S_acc + K^T*U_dec!
    float dO[2][4];
    const float eg_lo = s_expG[row_lo];
    const float eg_hi = s_expG[row_hi];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c0 = (w_ni0 + u) * 8 + 2 * t;
      const int c1 = c0 + 1;
      dO[u][0] = eg_lo * s_qs[row_lo][c0];
      dO[u][1] = eg_lo * s_qs[row_lo][c1];
      dO[u][2] = eg_hi * s_qs[row_hi][c0];
      dO[u][3] = eg_hi * s_qs[row_hi][c1];
    }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int kc = kk * 16;
      const std::uint32_t ap[4] = {
          *reinterpret_cast<const std::uint32_t*>(&s_P[row_lo][kc + 2 * t]),
          *reinterpret_cast<const std::uint32_t*>(&s_P[row_hi][kc + 2 * t]),
          *reinterpret_cast<const std::uint32_t*>(&s_P[row_lo][kc + 8 + 2 * t]),
          *reinterpret_cast<const std::uint32_t*>(&s_P[row_hi][kc + 8 + 2 * t])};
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int col_g = (w_ni0 + u) * 8 + g;
        const std::uint32_t bu0 = *reinterpret_cast<const std::uint32_t*>(&s_q_or_mat.mat.u_t[col_g][kc + 2 * t]);
        const std::uint32_t bu1 = *reinterpret_cast<const std::uint32_t*>(&s_q_or_mat.mat.u_t[col_g][kc + 8 + 2 * t]);
        gdn_mma_f16(dO[u], ap, bu0, bu1);
      }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c0 = (w_ni0 + u) * 8 + 2 * t;
      if (row_lo < len) {
        *reinterpret_cast<float2*>(
            args.out + (std::size_t(p0 + row_lo) * args.v_heads + h) * kV + v_base + c0) =
            make_float2(dO[u][0], dO[u][1]);
      }
      if (row_hi < len) {
        *reinterpret_cast<float2*>(
            args.out + (std::size_t(p0 + row_hi) * args.v_heads + h) * kV + v_base + c0) =
            make_float2(dO[u][2], dO[u][3]);
      }
    }
    const float dec_last = s_expG[len - 1];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int q = 0; q < 4; ++q) s_acc[mi][ni][q] *= dec_last;

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int k0 = kk * 16;
      std::uint32_t bu[4][2];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        bu[ni][0] = *reinterpret_cast<const std::uint32_t*>(&s_buf.ut[ni * 8 + g][k0 + 2 * t]);
        bu[ni][1] = *reinterpret_cast<const std::uint32_t*>(&s_buf.ut[ni * 8 + g][k0 + 8 + 2 * t]);
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int kr0 = k_warp + mi * 16 + g;
        const int kr1 = kr0 + 8;
        const std::uint32_t akt[4] = {
            gdn_pack_h2(s_k[k0 + 2 * t][kr0], s_k[k0 + 2 * t + 1][kr0]),
            gdn_pack_h2(s_k[k0 + 2 * t][kr1], s_k[k0 + 2 * t + 1][kr1]),
            gdn_pack_h2(s_k[k0 + 8 + 2 * t][kr0], s_k[k0 + 8 + 2 * t + 1][kr0]),
            gdn_pack_h2(s_k[k0 + 8 + 2 * t][kr1], s_k[k0 + 8 + 2 * t + 1][kr1])};
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) gdn_mma_f16(s_acc[mi][ni], akt, bu[ni][0], bu[ni][1]);
      }
    }
    __syncthreads();  // Barrier 6 (end of 32-token sub-chunk)
  }

  // Store updated S[128][32] from s_acc back to DRAM.
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = k_warp + mi * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c0 = ni * 8 + 2 * t;
      *reinterpret_cast<float2*>(s_head + std::size_t(r0) * kV + c0) =
          make_float2(s_acc[mi][ni][0], s_acc[mi][ni][1]);
      *reinterpret_cast<float2*>(s_head + std::size_t(r1) * kV + c0) =
          make_float2(s_acc[mi][ni][2], s_acc[mi][ni][3]);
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
  const int xs = args.x_stride ? args.x_stride : d;  // qwen38: conv rows may ride a wider block
  for (int p = 0; p < args.n; ++p) {
    const float xn = args.x[std::size_t(p) * xs + c];
    const float acc = w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * xn;
    args.y[std::size_t(p) * d + c] = silu(acc);
    x0 = x1;
    x1 = x2;
    x2 = xn;
    if (args.snaps && p + 1 < args.n && p < args.snap_end) {  // 4-D: history snapshot after position p
      float* sn = args.snaps + std::size_t(p) * 3 * d;
      sn[c] = x0;
      sn[d + c] = x1;
      sn[2 * d + c] = x2;
    }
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
  const float* src = args.qkv + std::size_t(t) * (args.qkv_stride ? args.qkv_stride : per_row);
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
  const int d = threadIdx.x;
  // qwen38: x/z rows may ride wider blocks (the z part sits behind the conv part of the qkvz row),
  // so position and head offsets are computed separately; natural pitch reproduces the source shape.
  const int t = blockIdx.x / args.heads;
  const int hb = (blockIdx.x - t * args.heads) * args.v_dim;
  const int nat = args.heads * args.v_dim;
  const int xoff = t * (args.x_stride ? args.x_stride : nat) + hb;
  const int zoff = t * (args.z_stride ? args.z_stride : nat) + hb;
  const int base = xoff;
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

  const float z = args.z[zoff + d];
  args.x[base + d] = x * inv * args.weight[d] * silu(z);
}


// Fused bf16 in_proj_a + in_proj_b + gdn_gates: one 256-thread block per (head, row).
__global__ __launch_bounds__(256) void gdn_ab_gates_rows_kernel(const GdnAbGatesRowsArgs args) {
  const int head = int(blockIdx.x);
  const int t = int(blockIdx.y);
  const int tid = threadIdx.x;
  const auto* wa = static_cast<const __nv_bfloat16*>(args.w_a) + std::size_t(head) * args.hidden;
  const auto* wb = static_cast<const __nv_bfloat16*>(args.w_b) + std::size_t(head) * args.hidden;
  const float* ht = args.h + std::size_t(t) * args.hidden;
  float sa = 0.0f, sb = 0.0f;
  for (int base = tid * 8; base < args.hidden; base += 256 * 8) {
    const float4 x0 = *reinterpret_cast<const float4*>(ht + base);
    const float4 x1 = *reinterpret_cast<const float4*>(ht + base + 4);
    const uint4 a4 = *reinterpret_cast<const uint4*>(wa + base);
    const uint4 b4 = *reinterpret_cast<const uint4*>(wb + base);
    auto dot8 = [&](uint4 w) {
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
      return f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z +
             f3.y * x1.w;
    };
    sa += dot8(a4);
    sb += dot8(b4);
  }
  sa = warp_sum(sa);
  sb = warp_sum(sb);
  __shared__ float wsa[8], wsb[8];
  if ((tid & 31) == 0) {
    wsa[tid >> 5] = sa;
    wsb[tid >> 5] = sb;
  }
  __syncthreads();
  if (tid == 0) {
    float ta = 0.0f, tb = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      ta += wsa[w];
      tb += wsb[w];
    }
    const std::size_t at = std::size_t(t) * args.heads + head;
    args.beta[at] = 1.0f / (1.0f + __expf(-tb));
    const float xv = ta + args.dt_bias[head];
    const float sp = xv > 20.0f ? xv : __logf(1.0f + __expf(xv));
    args.g[at] = -__expf(args.a_log[head]) * sp;
  }
}
}  // namespace

cudaError_t gdn_recurrent_steps(const GdnStepsArgs& args, cudaStream_t stream) {
  if (!args.q || !args.k || !args.v || !args.beta || !args.g || !args.state || !args.out) {
    return cudaErrorInvalidValue;
  }
  if (args.n < 1 || args.n > BATCH_MAX) return cudaErrorInvalidValue;
  // qwen38 port extension: Shape27 runs 48 value heads per card (group 3 over 16 key heads) next to
  // the MoE shape's 32 (group 2); the plan's §4 note about the fixed template is exactly this.
  GdnStepsArgs a2 = args;  // snap_end 0 = "all writable rows", normalized for the kernel
  if (!a2.snap_end) a2.snap_end = a2.snaps ? a2.n - 1 : 0;
  const dim3 grid(a2.v_heads, kColGroups);
  if (a2.v_heads == 48) {
    gdn_steps_kernel<48><<<grid, kThreads, 0, stream>>>(a2);
  } else if (a2.v_heads == 32) {
    gdn_steps_kernel<32><<<grid, kThreads, 0, stream>>>(a2);
  } else if (a2.v_heads == 24) {
    // GDN head split: a card owns 24 v-heads + their 8 k-heads (group 3), mirroring gdn.cu's <24,8>.
    gdn_steps_kernel<24, 8><<<grid, kThreads, 0, stream>>>(a2);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t gdn_recurrent_chunk(const GdnStepsArgs& args, cudaStream_t stream) {
  if (!args.q || !args.k || !args.v || !args.beta || !args.g || !args.state || !args.out) {
    return cudaErrorInvalidValue;
  }
  if (args.n < 1 || args.n > GDN_CHUNK_MAX) return cudaErrorInvalidValue;
  if (args.v_heads != 32 && args.v_heads != 48 && args.v_heads != 24) return cudaErrorInvalidValue;
  static const int wy_min_n = [] {
    const char* e = std::getenv("QWEN38_GDN_WY");
    if (e && e[0] == '0') return GDN_CHUNK_MAX + 1;  // explicit opt-out
    if (e && e[0] == '1') return 32;                 // force on for >=32
    return 128;                                      // default ON for wide-chunk prefill (n >= 128)
  }();
  const dim3 grid(args.v_heads, kColGroups);
  if (args.n >= wy_min_n) {
    if (args.v_heads == 48) gdn_chunk_wy_kernel<48><<<grid, kThreads, 0, stream>>>(args);
    else if (args.v_heads == 24) gdn_chunk_wy_kernel<24, 8><<<grid, kThreads, 0, stream>>>(args);
    else gdn_chunk_wy_kernel<32><<<grid, kThreads, 0, stream>>>(args);
    return cudaGetLastError();
  }
  if (args.v_heads == 48) gdn_chunk_kernel<48><<<grid, kThreads, 0, stream>>>(args);
  else if (args.v_heads == 24) gdn_chunk_kernel<24, 8><<<grid, kThreads, 0, stream>>>(args);
  else gdn_chunk_kernel<32><<<grid, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t conv_silu_steps(const ConvStepsArgs& args, cudaStream_t stream) {
  if (!args.x || !args.weight || !args.history || !args.y) return cudaErrorInvalidValue;
  const int max_n = args.snaps ? BATCH_MAX : GDN_CHUNK_MAX;
  if (args.conv_dim <= 0 || args.n < 1 || args.n > max_n) return cudaErrorInvalidValue;
  const int blocks = (args.conv_dim + kConvThreads - 1) / kConvThreads;
  ConvStepsArgs a2 = args;
  if (!a2.snap_end) a2.snap_end = a2.snaps ? a2.n - 1 : 0;
  conv_silu_steps_kernel<<<blocks, kConvThreads, 0, stream>>>(a2);
  return cudaGetLastError();
}

cudaError_t gather_qkv_rows(const GatherQkvRowsArgs& args, cudaStream_t stream) {
  if (!args.qkv || !args.q || !args.k || !args.v) return cudaErrorInvalidValue;
  if (args.key_heads <= 0 || args.key_dim <= 0 || args.value_heads <= 0 || args.value_dim <= 0) {
    return cudaErrorInvalidValue;
  }
  if (args.rows < 1 || args.rows > GDN_CHUNK_MAX) return cudaErrorInvalidValue;
  if (args.value_heads % args.key_heads) return cudaErrorInvalidValue;
  const int total = args.rows * (2 * args.key_heads * args.key_dim + args.value_heads * args.value_dim);
  gather_qkv_rows_kernel<<<(total + 255) / 256, 256, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t gdn_gates_rows(const GdnGatesRowsArgs& args, cudaStream_t stream) {  if (!args.a || !args.b || !args.dt_bias || !args.a_log || !args.beta || !args.g) return cudaErrorInvalidValue;
  if (args.heads <= 0 || args.rows < 1 || args.rows > GDN_CHUNK_MAX) return cudaErrorInvalidValue;
  const int total = args.heads * args.rows;
  gdn_gates_rows_kernel<<<(total + 127) / 128, 128, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t gated_norm_rows(const GatedNormRowsArgs& args, cudaStream_t stream) {
  if (!args.x || !args.z || !args.weight) return cudaErrorInvalidValue;
  if (args.heads <= 0 || args.v_dim != kNormThreads || args.rows < 1 || args.rows > GDN_CHUNK_MAX) {
    return cudaErrorInvalidValue;
  }
  gated_norm_rows_kernel<<<args.rows * args.heads, kNormThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t gdn_ab_gates_rows(const GdnAbGatesRowsArgs& args, cudaStream_t stream) {
  if (!args.w_a || !args.w_b || !args.h || !args.dt_bias || !args.a_log || !args.beta || !args.g) {
    return cudaErrorInvalidValue;
  }
  if (args.heads <= 0 || args.hidden <= 0 || (args.hidden & 7) != 0 || args.rows < 1 || args.rows > GDN_CHUNK_MAX) {
    return cudaErrorInvalidValue;
  }
  gdn_ab_gates_rows_kernel<<<dim3(args.heads, args.rows), 256, 0, stream>>>(args);
  return cudaGetLastError();
}

void gdn_recurrent_steps_cpu(const GdnStepsArgs& args, double* state, double* out) {
  // 24 heads only arise from the per-card split (8 key heads, group 3) — same guard as gdn.cu's
  // oracle: GDN_K_HEADS (16) would truncate the group AND mis-pitch the q/k rows for a card slice.
  const int kheads = args.v_heads == 24 ? 8 : gdn::GDN_K_HEADS;
  const int group = args.v_heads / kheads;
  for (int p = 0; p < args.n; ++p) {
    for (int h = 0; h < args.v_heads; ++h) {
      const int kh = h / group;
      double q_hat[gdn::GDN_K_DIM], k_hat[gdn::GDN_K_DIM];
      double q_norm = 0.0, k_norm = 0.0;
      for (int i = 0; i < gdn::GDN_K_DIM; ++i) {
        const double q = double(args.q[std::size_t(p) * kheads * gdn::GDN_K_DIM + kh * gdn::GDN_K_DIM + i]);
        const double k = double(args.k[std::size_t(p) * kheads * gdn::GDN_K_DIM + kh * gdn::GDN_K_DIM + i]);
        q_norm += q * q;
        k_norm += k * k;
      }
      const double q_scale = 1.0 / std::sqrt(q_norm + 1e-6) / std::sqrt(double(gdn::GDN_K_DIM));
      const double k_scale = 1.0 / std::sqrt(k_norm + 1e-6);
      for (int i = 0; i < gdn::GDN_K_DIM; ++i) {
        q_hat[i] = double(args.q[std::size_t(p) * kheads * gdn::GDN_K_DIM + kh * gdn::GDN_K_DIM + i]) * q_scale;
        k_hat[i] = double(args.k[std::size_t(p) * kheads * gdn::GDN_K_DIM + kh * gdn::GDN_K_DIM + i]) * k_scale;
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

}  // namespace oblinfer::arch::qwen38::kernels
