#include "kernels/attn/attn.h"

#include "arch/lfm3/model/model_data.h"

namespace ingine::arch::lfm3 {
namespace {

// ---------------- norm_rope_store: blocks 0..15 q heads, 16..19 k heads, 20..23 v copies -------------

__global__ void norm_rope_store_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                       const float* __restrict__ v, const float* __restrict__ qn,
                                       const float* __restrict__ kn, const float* __restrict__ freqs,
                                       float theta, float eps, int pos, int swa_ring, float* __restrict__ qo,
                                       float* __restrict__ kc, float* __restrict__ vc) {
  const int b = blockIdx.x;
  const int d = threadIdx.x;  // 128 lanes, one head dim each
  const int hd = HEAD_DIM;

  __shared__ float sm[HEAD_DIM];
  __shared__ float red[4];

  const bool is_q = b < HEADS;
  const bool is_k = b >= HEADS && b < HEADS + KV_HEADS;

  const bool is_v = b >= HEADS + KV_HEADS;
  if (is_v && !v) return;  // before any deref: v blocks may be absent

  const float* src = is_q ? (q + b * hd) : (is_k ? (k + (b - HEADS) * hd) : (v + (b - HEADS - KV_HEADS) * hd));
  const float* w = is_q ? qn : (is_k ? kn : nullptr);

  float x = src[d];

  if (is_v) {  // v: plain store to cache row
    const int slot = swa_ring ? (pos % SWA_WINDOW) : pos;
    vc[(std::size_t(slot) * KV_HEADS + (b - HEADS - KV_HEADS)) * hd + d] = x;
    return;
  }

  // per-head RMS (mean over 128 dims), 4 warps
  float ss = x * x;
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  const float ms = (red[0] + red[1] + red[2] + red[3]) / float(HEAD_DIM);
  const float xn = x * rsqrtf(ms + eps) * w[d];
  sm[d] = xn;
  __syncthreads();

  float* dst = is_q ? (qo + b * hd)
                    : (kc + (std::size_t)(swa_ring ? (pos % SWA_WINDOW) : pos) * (KV_HEADS * hd) +
                       (b - HEADS) * hd);
  if (d < hd / 2) {  // NeoX pair (d, d+64); only the low lane writes both sides
    const float a = sm[d];
    const float c = sm[d + hd / 2];
    const float f = freqs ? freqs[d] : powf(theta, -float(d) / float(hd / 2));
    const float ang = float(pos) * f;
    const float co = cosf(ang);  // precise: llama.cpp rope uses sinf/cosf, not the fast intrinsics
    const float si = sinf(ang);
    dst[d] = a * co - c * si;
    dst[d + hd / 2] = c * co + a * si;
  }
}

// ---------------- attn_decode: one warp per query head, online softmax, gated epilogue ----------------

constexpr float SCALE = 0.08838834764831845f;  // 1/sqrt(128), matches llama.cpp build_attn scale

__global__ void attn_decode_kernel(const float* __restrict__ q, const float* __restrict__ kc,
                                   const float* __restrict__ vc, const float* __restrict__ gate, int n_valid,
                                   int pos, int swa_ring, float* __restrict__ y) {
  const int h = blockIdx.x;
  const int lane = threadIdx.x;

  float ql[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) ql[j] = q[h * HEAD_DIM + lane + j * 32];

  const int t_begin = pos - n_valid + 1;

  float m = -INFINITY;
  float l = 0.f;
  float o[4] = {0.f, 0.f, 0.f, 0.f};

  const int kvb = h / (HEADS / KV_HEADS);  // GQA 4:1 group share

  for (int t = t_begin; t <= pos; ++t) {
    const int slot = swa_ring ? (t % SWA_WINDOW) : t;
    const float* kr = kc + (std::size_t(slot) * KV_HEADS + kvb) * HEAD_DIM;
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
    const float* vr = vc + (std::size_t(slot) * KV_HEADS + kvb) * HEAD_DIM;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = o[j] * corr + w * vr[lane + j * 32];
  }

  const float g = 1.0f / (1.0f + expf(-gate[h]));
#pragma unroll
  for (int j = 0; j < 4; ++j) y[h * HEAD_DIM + lane + j * 32] = (o[j] / l) * g;
}

} // namespace

cudaError_t norm_rope_store(const float* q_in, const float* k_in, const float* v_in, const float* qn,
                            const float* kn, const float* freqs, float theta, float eps, int pos, bool swa_ring,
                            float* q_out, float* k_cache, float* v_cache, cudaStream_t stream) {
  norm_rope_store_kernel<<<HEADS + 2 * KV_HEADS, HEAD_DIM, 0, stream>>>(q_in, k_in, v_in, qn, kn, freqs, theta,
                                                                        eps, pos, swa_ring ? 1 : 0, q_out,
                                                                        k_cache, v_cache);
  return cudaGetLastError();
}

cudaError_t attn_decode(const float* q_rot, const float* kc, const float* vc, const float* gate_logits,
                        int n_valid, bool swa_ring, int pos, float* y, cudaStream_t stream) {
  if (n_valid <= 0) return cudaErrorInvalidValue;
  attn_decode_kernel<<<HEADS, 32, 0, stream>>>(q_rot, kc, vc, gate_logits, n_valid, pos, swa_ring ? 1 : 0, y);
  return cudaGetLastError();
}

} // namespace ingine::arch::lfm3
