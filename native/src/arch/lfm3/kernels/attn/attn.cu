#include "kernels/attn/attn.h"

#include "arch/lfm3/model/model_data.h"

namespace ingine::arch::lfm3 {
namespace {

// ---------------- norm_rope_store: blocks 0..15 q heads, 16..19 k rows, 20..23 v rows --------------

// llama.cpp rope_neox math (ggml-cuda/rope.cu:294): theta_scale = powf(base, -2/n_dims) on the host;
// angle = (pos * powf(theta_scale, d)) / (factors ? factors[d] : 1). The GGUF rope_freqs tensor holds
// FACTORS (1.0 for the rotated pairs, 1e30 to pass-through the rest — that IS the partial rotary).
__global__ void norm_rope_store_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                       const float* __restrict__ v, const float* __restrict__ qn,
                                       const float* __restrict__ kn, const float* __restrict__ factors,
                                       float theta_scale, float eps, int pos, float* __restrict__ qo,
                                       float* __restrict__ k_row, float* __restrict__ v_row) {
  const int b = blockIdx.x;
  const int d = threadIdx.x;  // 128 lanes, one head dim each

  const bool is_q = b < HEADS;
  const bool is_k = !is_q && b < HEADS + KV_HEADS;
  const bool is_v = !is_q && !is_k;

  if (is_v && !v_row) return;

  __shared__ float sm[HEAD_DIM];
  __shared__ float red[4];

  if (is_v) {  // plain store to cache row
    v_row[(b - HEADS - KV_HEADS) * HEAD_DIM + d] = v[(b - HEADS - KV_HEADS) * HEAD_DIM + d];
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

  float* dst = is_q ? (qo + b * HEAD_DIM) : (k_row + (b - HEADS) * HEAD_DIM);
  if (d < HEAD_DIM / 2) {  // NeoX pair (d, d+64); only the low lane writes both sides
    const float a = sm[d];
    const float c = sm[d + HEAD_DIM / 2];
    float ang = float(pos) * powf(theta_scale, float(d));
    if (factors) ang /= factors[d];  // 1e30 factors => angle ~ 0 => pass-through (llama's exact math)
    const float co = cosf(ang);  // precise: llama.cpp rope uses sinf/cosf, not the fast intrinsics
    const float si = sinf(ang);
    dst[d] = a * co - c * si;
    dst[d + HEAD_DIM / 2] = c * co + a * si;
  }
}

// ---------------- attn_decode: one warp per query head, online softmax, gated epilogue --------------

constexpr float SCALE = 0.08838834764831845f;  // 1/sqrt(128), matches llama.cpp build_attn scale

__global__ void attn_decode_kernel(const float* __restrict__ q, const float* __restrict__ kc,
                                   const float* __restrict__ vc, const float* __restrict__ gate,
                                   int n_valid, int pos, int ring_mod, float* __restrict__ y) {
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
    const int row = ring_mod ? (t % ring_mod) : (t - t_begin);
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

  const float g = 1.0f / (1.0f + expf(-gate[h]));
#pragma unroll
  for (int j = 0; j < 4; ++j) y[h * HEAD_DIM + lane + j * 32] = (o[j] / l) * g;
}

} // namespace

cudaError_t norm_rope_store(const float* q_in, const float* k_in, const float* v_in, const float* qn,
                            const float* kn, const float* factors, float theta_scale, float eps, int pos,
                            float* q_out, float* k_row, float* v_row, cudaStream_t stream) {
  norm_rope_store_kernel<<<HEADS + 2 * KV_HEADS, HEAD_DIM, 0, stream>>>(
      q_in, k_in, v_in, qn, kn, factors, theta_scale, eps, pos, q_out, k_row, v_row);
  return cudaGetLastError();
}

cudaError_t attn_decode(const float* q_rot, const float* kc, const float* vc, const float* gate_logits,
                        int n_valid, int pos, int ring_mod, float* y, cudaStream_t stream) {
  if (n_valid <= 0) return cudaErrorInvalidValue;
  attn_decode_kernel<<<HEADS, 32, 0, stream>>>(q_rot, kc, vc, gate_logits, n_valid, pos, ring_mod, y);
  return cudaGetLastError();
}

} // namespace ingine::arch::lfm3
