#include "arch/qwen38/kernels/batch/batch_gdn.h"

#include <cmath>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cstddef>
#include "arch/qwen38/kernels/batch/batch_gemv.h"
#include "kernels/gdn/conv.h"

namespace ingine::arch::qwen38::kernels {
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

// Chunkwise Parallel WY GDN (C = 32, pure FP32): eliminates per-token serial dependency on S[128][32]
// and redundant per-segment L2 norms.
template <int V_HEADS, int K_HEADS = kKHeadDim>
__global__ __launch_bounds__(kThreads, 2) void gdn_chunk_wy_kernel(const GdnStepsArgs args) {
  static_assert(V_HEADS % K_HEADS == 0, "key heads must divide value heads");
  constexpr int GROUP = V_HEADS / K_HEADS;
  constexpr int C = 32;

  const int h = int(blockIdx.x);
  const int kh = h / GROUP;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = int(blockIdx.y) * kColGroup + lane;
  const int i0 = warp * kRowsPerThread;

  float* const s_head = args.state + std::size_t(h) * kK * kV + d;
  float sreg[kRowsPerThread];
#pragma unroll
  for (int j = 0; j < kRowsPerThread; ++j) sreg[j] = s_head[std::size_t(i0 + j) * kV];

  __shared__ float s_q[C][kK];
  __shared__ float s_k[C][kK];
  __shared__ float s_mat[C][C];
  __shared__ float s_u[C][kColGroup];
  __shared__ float s_ks[C][kColGroup];
  __shared__ float s_beta[C];
  __shared__ float s_G[C];
  __shared__ float s_expG[C];
  __shared__ float s_part[kRowChunks][kColGroup];

  for (int p0 = 0; p0 < args.n; p0 += C) {
    const int len = min(C, args.n - p0);

    for (int t = warp; t < len; t += 4) {
      const float* qp = args.q + std::size_t(p0 + t) * K_HEADS * kK + kh * kK;
      const float* kp = args.k + std::size_t(p0 + t) * K_HEADS * kK + kh * kK;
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
      reinterpret_cast<float4*>(s_q[t])[lane] = make_float4(qv.x * qsc, qv.y * qsc, qv.z * qsc, qv.w * qsc);
      reinterpret_cast<float4*>(s_k[t])[lane] = make_float4(kv.x * ksc, kv.y * ksc, kv.z * ksc, kv.w * ksc);
    }
    if (tid == 0) {
      float acc_g = 0.0f;
      for (int t = 0; t < len; ++t) {
        acc_g += args.g[std::size_t(p0 + t) * args.v_heads + h];
        s_G[t] = acc_g;
        s_expG[t] = expf(acc_g);
        s_beta[t] = args.beta[std::size_t(p0 + t) * args.v_heads + h];
      }
    }
    __syncthreads();

    for (int idx = tid; idx < len * C; idx += kThreads) {
      const int t = idx >> 5;
      const int j = idx & 31;
      float val = 0.0f;
      if (j == t) {
        val = 1.0f;
      } else if (j < t) {
        float dot = 0.0f;
#pragma unroll 4
        for (int m = 0; m < kK; ++m) dot = fmaf(s_k[t][m], s_k[j][m], dot);
        val = s_beta[t] * expf(s_G[t] - s_G[j]) * dot;
      }
      s_mat[t][j] = val;
    }
    __syncthreads();

    if (warp == 0) {
      const int j = lane;
      for (int t = j + 1; t < len; ++t) {
        float sum = 0.0f;
        for (int m = j; m < t; ++m) sum = fmaf(s_mat[t][m], (m == j ? 1.0f : s_mat[m][j]), sum);
        s_mat[t][j] = -sum;
      }
    }
    __syncthreads();

    for (int t = 0; t < len; ++t) {
      float kv = 0.0f;
#pragma unroll 4
      for (int j = 0; j < kRowsPerThread; ++j) kv = fmaf(sreg[j], s_k[t][i0 + j], kv);
      s_part[warp][lane] = kv;
      __syncthreads();
      if (warp == 0) {
        s_ks[t][lane] = (s_part[0][lane] + s_part[1][lane]) + (s_part[2][lane] + s_part[3][lane]);
      }
      __syncthreads();
    }

    for (int t = warp; t < len; t += 4) {
      const float v = args.v[(std::size_t(p0 + t) * args.v_heads + h) * kV + d];
      s_u[t][lane] = s_beta[t] * (v - s_expG[t] * s_ks[t][lane]);
    }
    __syncthreads();
    for (int t = warp; t < len; t += 4) {
      float ut = s_u[t][lane];
      for (int j = 0; j < t; ++j) ut = fmaf(s_mat[t][j], s_u[j][lane], ut);
      s_ks[t][lane] = ut;
    }
    __syncthreads();
    for (int t = warp; t < len; t += 4) s_u[t][lane] = s_ks[t][lane];
    __syncthreads();

    for (int t = 0; t < len; ++t) {
      float qv = 0.0f;
#pragma unroll 4
      for (int j = 0; j < kRowsPerThread; ++j) qv = fmaf(sreg[j], s_q[t][i0 + j], qv);
      s_part[warp][lane] = qv;
      __syncthreads();
      if (warp == 0) {
        s_ks[t][lane] = (s_part[0][lane] + s_part[1][lane]) + (s_part[2][lane] + s_part[3][lane]);
      }
      __syncthreads();
    }
    for (int idx = tid; idx < len * C; idx += kThreads) {
      const int t = idx >> 5;
      const int j = idx & 31;
      float val = 0.0f;
      if (j <= t) {
        float dot = 0.0f;
#pragma unroll 4
        for (int m = 0; m < kK; ++m) dot = fmaf(s_q[t][m], s_k[j][m], dot);
        val = expf(s_G[t] - s_G[j]) * dot;
      }
      s_mat[t][j] = val;
    }
    __syncthreads();

    for (int t = warp; t < len; t += 4) {
      float o = s_expG[t] * s_ks[t][lane];
      for (int j = 0; j <= t; ++j) o = fmaf(s_mat[t][j], s_u[j][lane], o);
      args.out[(std::size_t(p0 + t) * args.v_heads + h) * kV + d] = o;
    }

    const float G_last = s_G[len - 1];
    const float dec_last = s_expG[len - 1];
#pragma unroll
    for (int j = 0; j < kRowsPerThread; ++j) sreg[j] *= dec_last;
    for (int t = 0; t < len; ++t) {
      const float u_dec = s_u[t][lane] * expf(G_last - s_G[t]);
#pragma unroll 4
      for (int j = 0; j < kRowsPerThread; ++j) sreg[j] = fmaf(s_k[t][i0 + j], u_dec, sreg[j]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < kRowsPerThread; ++j) s_head[std::size_t(i0 + j) * kV] = sreg[j];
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
  static const bool use_wy = [] {
    const char* e = std::getenv("QWEN38_GDN_WY");
    return e && e[0] == '1';
  }();
  const dim3 grid(args.v_heads, kColGroups);
  if (use_wy && args.n >= 32) {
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

}  // namespace ingine::arch::qwen38::kernels
