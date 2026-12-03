#include "kernels/attn/attn.h"

#include "arch/lfm3/model/model_data.h"

#include <cuda_fp16.h>

#include <cstdlib>

namespace oblinfer::arch::lfm3 {
namespace {

// LFM3_ATTN_F16=1 (diagnostic): round stored Q/K to the fp16 grid, i.e. the operands a
// tensor-core QK would consume. Declared early so both the decode and prefill rope use it.
__device__ bool g_probe_f16 = false;

// ---------------- norm_rope_store: blocks 0..15 q heads, 16..19 k rows, 20..23 v rows --------------

// llama.cpp rope_neox math (ggml-cuda/rope.cu:294): theta_scale = powf(base, -2/n_dims) on the host;
// angle = (pos * powf(theta_scale, d)) / (factors ? factors[d] : 1). The GGUF rope_freqs tensor holds
// FACTORS (1.0 for the rotated pairs, 1e30 to pass-through the rest — that IS the partial rotary).
// pos is a DEVICE cell; the cache row derives from it in-kernel (graph-replayable, step 8).
__global__ void norm_rope_store_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                       const float* __restrict__ v, const float* __restrict__ qn,
                                       const float* __restrict__ kn, const float* __restrict__ factors,
                                       float theta_scale, float eps, const int* pos, int ring_size,
                                       float* __restrict__ qo, float* __restrict__ k_base,
                                       float* __restrict__ v_base) {
  const int b = blockIdx.x;
  const int d = threadIdx.x;  // 128 lanes, one head dim each
  const int p = *pos;

  const bool is_q = b < HEADS;
  const bool is_k = !is_q && b < HEADS + KV_HEADS;
  const bool is_v = !is_q && !is_k;

  if (is_v && !v_base) return;

  const int row = ring_size ? (p % ring_size) : p;

  __shared__ float sm[HEAD_DIM];
  __shared__ float red[4];

  if (is_v) {  // plain store to cache row
    v_base[(std::size_t(row) * KV_HEADS + (b - HEADS - KV_HEADS)) * HEAD_DIM + d] =
        v[(b - HEADS - KV_HEADS) * HEAD_DIM + d];
    return;
  }

  const float* src = (is_q ? q + b * HEAD_DIM : k + (b - HEADS) * HEAD_DIM);
  const float* w = is_q ? qn : kn;

  const float x = src[d];

  // per-head RMS (mean over 128 dims), 4 warps
  float ss = x * x;
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  const float ms = (red[0] + red[1] + red[2] + red[3]) / float(HEAD_DIM);
  const float xn = x * rsqrtf(ms + eps) * w[d];
  sm[d] = xn;
  __syncthreads();

  float* dst = is_q ? (qo + b * HEAD_DIM) : (k_base + std::size_t(row) * (KV_HEADS * HEAD_DIM) + (b - HEADS) * HEAD_DIM);
  if (d < HEAD_DIM / 2) {  // NeoX pair (d, d+64); only the low lane writes both sides
    const float a = sm[d];
    const float c = sm[d + HEAD_DIM / 2];
    float ang = float(p) * powf(theta_scale, float(d));
    if (factors) ang /= factors[d];  // 1e30 factors => angle ~ 0 => pass-through (llama's exact math)
    const float co = cosf(ang);  // precise: llama.cpp rope uses sinf/cosf, not the fast intrinsics
    const float si = sinf(ang);
    float q0 = a * co - c * si;
    float q1 = c * co + a * si;
    if (g_probe_f16) {  // LFM3_ATTN_F16: same fp16-grid probe on the decode path
      q0 = __half2float(__float2half_rn(q0));
      q1 = __half2float(__float2half_rn(q1));
    }
    dst[d] = q0;
    dst[d + HEAD_DIM / 2] = q1;
  }
}

// ---------------- attn_decode: split-K flash-decode (k1 chunks, k2 merge + gate) -------------------

constexpr float SCALE = 0.08838834764831845f;  // 1/sqrt(128), matches llama.cpp build_attn scale

// One block = one KV head x one chunk, 4 warps = the 4 Q heads of that GQA group. They read the
// same K/V rows, so this is 4x fewer K/V reads than one block per head, and 4x more warps resident.
constexpr int kQH = HEADS / KV_HEADS;  // 4

__global__ void attn_split_kernel(const float* __restrict__ q, const float* __restrict__ kc,
                                  const float* __restrict__ vc, const int* pos, int ring_size,
                                  float* __restrict__ sm, float* __restrict__ sl,
                                  float* __restrict__ so, int max_chunks) {
  const int kvb = blockIdx.x;
  const int c = blockIdx.y;
  const int h = kvb * kQH + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int p = *pos;

  const int t_begin = ring_size ? (p - ring_size + 1 > 0 ? p - ring_size + 1 : 0) : 0;
  const int n = p - t_begin + 1;
  if (c * ATTN_CHUNK >= n) return;
  const int t0 = t_begin + c * ATTN_CHUNK;
  const int t1 = min(t0 + ATTN_CHUNK, p + 1);

  float ql[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) ql[j] = q[h * HEAD_DIM + lane + j * 32];

  float m = -INFINITY;
  float l = 0.f;
  float o[4] = {0.f, 0.f, 0.f, 0.f};

  for (int t = t0; t < t1; ++t) {
    const int row = ring_size ? (t % ring_size) : t;
    const float* kr = kc + (std::size_t(row) * KV_HEADS + kvb) * HEAD_DIM;
    float part = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) part += ql[j] * kr[lane + j * 32];
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
    const float sc = __shfl_sync(0xffffffffu, part, 0) * SCALE;

    const float m_new = sc > m ? sc : m;
    const float corr = expf(m - m_new);
    const float w = expf(sc - m_new);
    l = l * corr + w;
    m = m_new;
    const float* vr = vc + (std::size_t(row) * KV_HEADS + kvb) * HEAD_DIM;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = o[j] * corr + w * vr[lane + j * 32];
  }

  const std::size_t cell = std::size_t(h) * max_chunks + c;
  if (lane == 0) {
    sm[cell] = m;
    sl[cell] = l;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) so[cell * HEAD_DIM + lane + j * 32] = o[j];
}

__global__ void attn_merge_kernel(const float* __restrict__ sm, const float* __restrict__ sl,
                                  const float* __restrict__ so, const float* __restrict__ gate,
                                  const int* pos, int ring_size, int max_chunks,
                                  float* __restrict__ y) {
  const int h = blockIdx.x;
  const int d = threadIdx.x;  // 128 dims
  const int p = *pos;
  const int t_begin = ring_size ? (p - ring_size + 1 > 0 ? p - ring_size + 1 : 0) : 0;
  const int n = p - t_begin + 1;
  const int nch = (n + ATTN_CHUNK - 1) / ATTN_CHUNK;

  float mstar = -INFINITY;
  for (int c = 0; c < nch; ++c) mstar = fmaxf(mstar, sm[std::size_t(h) * max_chunks + c]);
  float l = 0.f;
  for (int c = 0; c < nch; ++c) l += sl[std::size_t(h) * max_chunks + c] * expf(sm[std::size_t(h) * max_chunks + c] - mstar);

  float acc = 0.f;
  for (int c = 0; c < nch; ++c) {
    const std::size_t cell = std::size_t(h) * max_chunks + c;
    acc += so[cell * HEAD_DIM + d] * expf(sm[cell] - mstar);
  }
  const float g = 1.0f / (1.0f + expf(-gate[h]));
  y[h * HEAD_DIM + d] = (acc / l) * g;
}

} // namespace

cudaError_t norm_rope_store(const float* q_in, const float* k_in, const float* v_in, const float* qn,
                            const float* kn, const float* factors, float theta_scale, float eps, const int* pos,
                            int ring_size, float* q_out, float* k_base, float* v_base, cudaStream_t stream) {
  static const bool probe = [] {
    const char* e = std::getenv("LFM3_ATTN_F16");
    return e && e[0] == '1';
  }();
  static bool pushed = false;
  if (probe && !pushed) {
    cudaMemcpyToSymbol(g_probe_f16, &probe, sizeof(bool));
    pushed = true;
  }
  norm_rope_store_kernel<<<HEADS + 2 * KV_HEADS, HEAD_DIM, 0, stream>>>(
      q_in, k_in, v_in, qn, kn, factors, theta_scale, eps, pos, ring_size, q_out, k_base, v_base);
  return cudaGetLastError();
}

cudaError_t attn_decode(const float* q_rot, const float* kc, const float* vc, const float* gate_logits,
                        const int* pos, int ring_size, float* scratch_m, float* scratch_l,
                        float* scratch_o, int max_chunks, float* y, cudaStream_t stream) {
  if (max_chunks < 1) return cudaErrorInvalidValue;
  attn_split_kernel<<<dim3(KV_HEADS, max_chunks), kQH * 32, 0, stream>>>(
      q_rot, kc, vc, pos, ring_size, scratch_m, scratch_l, scratch_o, max_chunks);
  attn_merge_kernel<<<HEADS, HEAD_DIM, 0, stream>>>(scratch_m, scratch_l, scratch_o, gate_logits, pos,
                                                    ring_size, max_chunks, y);
  return cudaGetLastError();
}

constexpr int K_OFF = HEADS * HEAD_DIM;
constexpr int V_OFF = K_OFF + KV_HEADS * HEAD_DIM;
constexpr int G_OFF = V_OFF + KV_HEADS * HEAD_DIM;


__global__ void norm_rope_store_m_kernel(float* __restrict__ qkv, int q_stride, const float* __restrict__ qn,
                                         const float* __restrict__ kn, const float* __restrict__ factors,
                                         float theta_scale, float eps, const int* __restrict__ pos_m, int ring_size,
                                         float* __restrict__ k_base, float* __restrict__ v_base) {
  const int m = blockIdx.y;
  const int b = blockIdx.x;
  const int d = threadIdx.x;
  const int p = pos_m[m];
  const float* q = qkv + std::size_t(m) * q_stride;
  const float* k = q + K_OFF;
  const float* v = q + V_OFF;
  float* qo = qkv + std::size_t(m) * q_stride;  // rotate q in place

  const bool is_q = b < HEADS;
  const bool is_k = !is_q && b < HEADS + KV_HEADS;
  const int row = ring_size ? (p % ring_size) : p;

  __shared__ float sm[HEAD_DIM];
  __shared__ float red[4];

  if (!is_q && !is_k) {
    v_base[(std::size_t(row) * KV_HEADS + (b - HEADS - KV_HEADS)) * HEAD_DIM + d] =
        v[(b - HEADS - KV_HEADS) * HEAD_DIM + d];
    return;
  }

  const float* src = (is_q ? q + b * HEAD_DIM : k + (b - HEADS) * HEAD_DIM);
  const float* w = is_q ? qn : kn;
  const float x = src[d];
  float ss = x * x;
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  const float ms = (red[0] + red[1] + red[2] + red[3]) / float(HEAD_DIM);
  const float xn = x * rsqrtf(ms + eps) * w[d];
  sm[d] = xn;
  __syncthreads();
  float* dst =
      is_q ? (qo + b * HEAD_DIM)
           : (k_base + std::size_t(row) * (KV_HEADS * HEAD_DIM) + (b - HEADS) * HEAD_DIM);
  if (d < HEAD_DIM / 2) {
    const float a = sm[d];
    const float c = sm[d + HEAD_DIM / 2];
    float ang = float(p) * powf(theta_scale, float(d));
    if (factors) ang /= factors[d];
    const float co = cosf(ang);
    const float si = sinf(ang);
    float q0 = a * co - c * si;
    float q1 = c * co + a * si;
    // LFM3_ATTN_F16=1 rounds the stored Q/K to the fp16 grid: a numerics probe for the
    // tensor-core flash path (the mma would consume exactly these values). No speed effect.
    if (g_probe_f16) {
      q0 = __half2float(__float2half_rn(q0));
      q1 = __half2float(__float2half_rn(q1));
    }
    dst[d] = q0;
    dst[d + HEAD_DIM / 2] = q1;
  }
}

__global__ void attn_split_m_kernel(const float* __restrict__ qkv, int q_stride, const float* __restrict__ kc,
                                    const float* __restrict__ vc, const int* __restrict__ pos_m, int ring_size,
                                    float* __restrict__ sm, float* __restrict__ sl, float* __restrict__ so,
                                    int max_chunks) {
  const int m = blockIdx.y;
  const int h = blockIdx.x % HEADS;
  const int c = blockIdx.x / HEADS;
  const int lane = threadIdx.x;
  const int p = pos_m[m];
  const float* q = qkv + std::size_t(m) * q_stride;

  const int t_begin = ring_size ? (p - ring_size + 1 > 0 ? p - ring_size + 1 : 0) : 0;
  const int n = p - t_begin + 1;
  if (c * ATTN_CHUNK >= n) return;
  const int t0 = t_begin + c * ATTN_CHUNK;
  const int t1 = min(t0 + ATTN_CHUNK, p + 1);

  float ql[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) ql[j] = q[h * HEAD_DIM + lane + j * 32];

  float mv = -INFINITY;
  float l = 0.f;
  float o[4] = {0.f, 0.f, 0.f, 0.f};
  const int kvb = h / (HEADS / KV_HEADS);

  for (int t = t0; t < t1; ++t) {
    const int row = ring_size ? (t % ring_size) : t;
    const float* kr = kc + (std::size_t(row) * KV_HEADS + kvb) * HEAD_DIM;
    float part = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) part += ql[j] * kr[lane + j * 32];
    for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
    const float sc = __shfl_sync(0xffffffffu, part, 0) * 0.08838834764831845f;

    const float m_new = sc > mv ? sc : mv;
    const float corr = expf(mv - m_new);
    const float w = expf(sc - m_new);
    l = l * corr + w;
    mv = m_new;
    const float* vr = vc + (std::size_t(row) * KV_HEADS + kvb) * HEAD_DIM;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = o[j] * corr + w * vr[lane + j * 32];
  }

  const std::size_t cell = (std::size_t(m) * HEADS + h) * max_chunks + c;
  if (lane == 0) {
    sm[cell] = mv;
    sl[cell] = l;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) so[cell * HEAD_DIM + lane + j * 32] = o[j];
}

__global__ void attn_merge_m_kernel(const float* __restrict__ sm, const float* __restrict__ sl,
                                    const float* __restrict__ so, const float* __restrict__ qkv, int q_stride,
                                    const int* __restrict__ pos_m, int ring_size, int max_chunks, float* __restrict__ y,
                                    int y_stride) {
  const int m = blockIdx.y;
  const int h = blockIdx.x;
  const int d = threadIdx.x;
  const int p = pos_m[m];
  const float* gate = qkv + std::size_t(m) * q_stride + G_OFF;
  const int t_begin = ring_size ? (p - ring_size + 1 > 0 ? p - ring_size + 1 : 0) : 0;
  const int n = p - t_begin + 1;
  const int nch = (n + ATTN_CHUNK - 1) / ATTN_CHUNK;
  const std::size_t base = (std::size_t(m) * HEADS + h) * max_chunks;

  float mstar = -INFINITY;
  for (int c = 0; c < nch; ++c) mstar = fmaxf(mstar, sm[base + c]);
  float l = 0.f;
  for (int c = 0; c < nch; ++c) l += sl[base + c] * expf(sm[base + c] - mstar);
  float acc = 0.f;
  for (int c = 0; c < nch; ++c) {
    acc += so[(base + c) * HEAD_DIM + d] * expf(sm[base + c] - mstar);
  }
  const float g = 1.0f / (1.0f + expf(-gate[h]));
  y[std::size_t(m) * y_stride + h * HEAD_DIM + d] = (acc / l) * g;
}

cudaError_t norm_rope_store_m(float* qkv, int q_stride, const float* qn, const float* kn,
                              const float* factors, float theta_scale, float eps, const int* pos_m, int M,
                              int ring_size, float* k_base, float* v_base, cudaStream_t stream) {
  if (M < 1) return cudaErrorInvalidValue;
  static const bool probe = [] {
    const char* e = std::getenv("LFM3_ATTN_F16");
    return e && e[0] == '1';
  }();
  static bool pushed = false;
  if (probe && !pushed) {
    cudaMemcpyToSymbol(g_probe_f16, &probe, sizeof(bool));
    pushed = true;
  }
  dim3 grid(HEADS + 2 * KV_HEADS, M);
  norm_rope_store_m_kernel<<<grid, HEAD_DIM, 0, stream>>>(qkv, q_stride, qn, kn, factors, theta_scale, eps, pos_m,
                                                          ring_size, k_base, v_base);
  return cudaGetLastError();
}

cudaError_t attn_decode_m(const float* qkv, int q_stride, const float* kc, const float* vc, const int* pos_m,
                          int M, int ring_size, float* scratch_m, float* scratch_l, float* scratch_o,
                          int max_chunks, float* y, int y_stride, cudaStream_t stream) {
  if (M < 1 || max_chunks < 1) return cudaErrorInvalidValue;
  dim3 split(HEADS * max_chunks, M);
  attn_split_m_kernel<<<split, 32, 0, stream>>>(qkv, q_stride, kc, vc, pos_m, ring_size, scratch_m, scratch_l,
                                                scratch_o, max_chunks);
  dim3 merge(HEADS, M);
  attn_merge_m_kernel<<<merge, HEAD_DIM, 0, stream>>>(scratch_m, scratch_l, scratch_o, qkv, q_stride, pos_m,
                                                      ring_size, max_chunks, y, y_stride);
  return cudaGetLastError();
}

// 8 queries × 4 Q-heads of one GQA group. One KV tile serves all 32 (query, head) pairs.
__global__ void attn_prefill_mq_kernel(const float* __restrict__ qkv, int q_stride, const float* __restrict__ kc,
                                       const float* __restrict__ vc, const int* __restrict__ pos_m, int M,
                                       int ring_size, float* __restrict__ y, int y_stride) {
  constexpr int kQ = 8;
  constexpr int kQH = HEADS / KV_HEADS;  // 4
  constexpr int kTile = 32;
  constexpr float kScale = 0.08838834764831845f;
  const int kvb = blockIdx.x;
  const int q0 = blockIdx.y * kQ;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qi = q0 + warp;

  __shared__ float ksm[kTile * HEAD_DIM];
  __shared__ float vsm[kTile * HEAD_DIM];
  __shared__ int tlo_s[kQ];
  __shared__ int thi_s[kQ];

  float ql[kQH][4];
  int p = -1;
  int t_begin = 0;
  if (qi < M) {
    p = pos_m[qi];
    t_begin = ring_size ? (p - ring_size + 1 > 0 ? p - ring_size + 1 : 0) : 0;
    const float* q = qkv + std::size_t(qi) * q_stride;
#pragma unroll
    for (int qh = 0; qh < kQH; ++qh) {
      const int h = kvb * kQH + qh;
#pragma unroll
      for (int j = 0; j < 4; ++j) ql[qh][j] = q[h * HEAD_DIM + lane + j * 32];
    }
  }
  if (lane == 0) {
    tlo_s[warp] = qi < M ? t_begin : 0x7fffffff;
    thi_s[warp] = qi < M ? p : -1;
  }
  __syncthreads();
  int t0 = tlo_s[0];
  int t1 = thi_s[0];
#pragma unroll
  for (int i = 1; i < kQ; ++i) {
    t0 = t0 < tlo_s[i] ? t0 : tlo_s[i];
    t1 = t1 > thi_s[i] ? t1 : thi_s[i];
  }

  float mv[kQH], ln[kQH], o[kQH][4];
#pragma unroll
  for (int qh = 0; qh < kQH; ++qh) {
    mv[qh] = -INFINITY;
    ln[qh] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[qh][j] = 0.f;
  }

  for (int tb = t0; tb <= t1; tb += kTile) {
    const int n = (t1 + 1 - tb < kTile) ? (t1 + 1 - tb) : kTile;
    for (int i = threadIdx.x; i < n * HEAD_DIM; i += blockDim.x) {
      const int tt = i / HEAD_DIM;
      const int d = i - tt * HEAD_DIM;
      const int row = ring_size ? ((tb + tt) % ring_size) : (tb + tt);
      const std::size_t base = (std::size_t(row) * KV_HEADS + kvb) * HEAD_DIM + d;
      ksm[tt * HEAD_DIM + d] = kc[base];
      vsm[tt * HEAD_DIM + d] = vc[base];
    }
    __syncthreads();
    if (qi < M) {
#pragma unroll
      for (int qh = 0; qh < kQH; ++qh) {
        for (int tt = 0; tt < n; ++tt) {
          const int t = tb + tt;
          if (t < t_begin || t > p) continue;
          float part = 0.f;
#pragma unroll
          for (int j = 0; j < 4; ++j) part += ql[qh][j] * ksm[tt * HEAD_DIM + lane + j * 32];
          for (int off = 16; off > 0; off >>= 1) part += __shfl_down_sync(0xffffffffu, part, off);
          const float sc = __shfl_sync(0xffffffffu, part, 0) * kScale;
          const float m_new = sc > mv[qh] ? sc : mv[qh];
          const float corr = expf(mv[qh] - m_new);
          const float w = expf(sc - m_new);
          ln[qh] = ln[qh] * corr + w;
          mv[qh] = m_new;
#pragma unroll
          for (int j = 0; j < 4; ++j) o[qh][j] = o[qh][j] * corr + w * vsm[tt * HEAD_DIM + lane + j * 32];
        }
      }
    }
    __syncthreads();
  }

  if (qi < M) {
    const float* gate = qkv + std::size_t(qi) * q_stride + G_OFF;
#pragma unroll
    for (int qh = 0; qh < kQH; ++qh) {
      const int h = kvb * kQH + qh;
      const float g = 1.0f / (1.0f + expf(-gate[h]));
#pragma unroll
      for (int j = 0; j < 4; ++j)
        y[std::size_t(qi) * y_stride + h * HEAD_DIM + lane + j * 32] = (o[qh][j] / ln[qh]) * g;
    }
  }
}

cudaError_t attn_prefill_m(const float* qkv, int q_stride, const float* kc, const float* vc, const int* pos_m,
                           int M, int ring_size, float* y, int y_stride, cudaStream_t stream) {
  if (M < 1) return cudaErrorInvalidValue;
  dim3 grid(KV_HEADS, (M + 7) / 8);
  attn_prefill_mq_kernel<<<grid, 256, 0, stream>>>(qkv, q_stride, kc, vc, pos_m, M, ring_size, y, y_stride);
  return cudaGetLastError();
}

} // namespace oblinfer::arch::lfm3
