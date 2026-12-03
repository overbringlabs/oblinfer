#include "arch/nemotron_h/kernels/attn/decode_attn.h"

#include "arch/nemotron_h/kernels/attn/kv_fp8.cuh"

#include <cmath>

namespace oblinfer::arch::nemotron_h::kernels {
namespace {

using detail::decode_fp8;
using detail::encode_fp8;

__global__ void rope_kernel(float* q, float* k, const float* qw, const float* kw, int heads, int kv_heads, int dim,
                            std::int64_t pos) {
  const int head = blockIdx.x;
  const bool is_q = head < heads;
  const int idx = is_q ? head : head - heads;
  float* x = (is_q ? q : k) + size_t(idx) * dim;
  const float* w = is_q ? qw : kw;
  __shared__ float sumsq[128];
  const int tid = threadIdx.x;
  sumsq[tid] = tid < dim ? x[tid] * x[tid] : 0.0f;
  __syncthreads();
  for (int off = 64; off > 0; off >>= 1) {
    if (tid < off) sumsq[tid] += sumsq[tid + off];
    __syncthreads();
  }
  const float scale = rsqrtf(sumsq[0] / float(dim) + 1e-5f);
  __syncthreads();
  const int pair = tid;
  x[pair] *= scale * w[pair];
  __syncthreads();
  __shared__ float left[64], right[64];
  if (tid < dim / 2) {
    left[tid] = x[tid];
    right[tid] = x[tid + dim / 2];
  }
  __syncthreads();
  if (tid < dim / 2) {
    // The normalisation above is per element; fold the shared weight in before rotating.
    const float l = left[tid], r = right[tid];
    const float angle = float(pos) * powf(1.0f / NH_ROPE_THETA, float(2 * tid) / float(dim));
    const float c = cosf(angle), s = sinf(angle);
    x[tid] = l * c - r * s;
    x[tid + dim / 2] = l * s + r * c;
  }
}

__global__ void store_kernel(const float* kn, const float* vn, void* kc, void* vc, float ks, float vs,
                             int kv_heads, int dim, std::int64_t slot, bool fp8) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kv_heads * dim) return;
  const std::size_t at = size_t(slot) * kv_heads * dim + i;
  if (fp8) {
    static_cast<std::uint8_t*>(kc)[at] = encode_fp8(kn[i] / ks);
    static_cast<std::uint8_t*>(vc)[at] = encode_fp8(vn[i] / vs);
  } else {
    static_cast<float*>(kc)[at] = kn[i];
    static_cast<float*>(vc)[at] = vn[i];
  }
}

__global__ void decode_kernel(const float* q, const void* kc, const void* vc, float ks, float vs, float* out,
                              int heads, int kv_heads, int dim, std::int64_t count, bool fp8) {
  const int h = blockIdx.x;
  const int kvh = h / (heads / kv_heads);
  const int tid = threadIdx.x;
  __shared__ float red[128], alpha_s, exp_s, m_s, l_s;
  const float* qr = q + size_t(h) * dim;
  float acc = 0.0f;
  if (tid == 0) { m_s = -1e30f; l_s = 0.0f; }
  __syncthreads();
  for (std::int64_t p = 0; p < count; ++p) {
    const std::size_t base = size_t(p) * kv_heads * dim + size_t(kvh) * dim + tid;
    float kd;
    if (fp8) kd = decode_fp8(static_cast<const std::uint8_t*>(kc)[base]) * ks;
    else kd = static_cast<const float*>(kc)[base];
    red[tid] = qr[tid] * kd * rsqrtf(float(dim));
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
      if (tid < off) red[tid] += red[tid + off];
      __syncthreads();
    }
    if (tid == 0) {
      const float nm = fmaxf(m_s, red[0]);
      const float alpha = expf(m_s - nm);
      const float e = expf(red[0] - nm);
      alpha_s = alpha;
      exp_s = e;
      m_s = nm;
      l_s = l_s * alpha + e;
    }
    __syncthreads();
    float vd;
    if (fp8) vd = decode_fp8(static_cast<const std::uint8_t*>(vc)[base]) * vs;
    else vd = static_cast<const float*>(vc)[base];
    acc = acc * alpha_s + exp_s * vd;
  }
  if (tid == 0) red[0] = l_s;
  __syncthreads();
  out[size_t(h) * dim + tid] = acc / red[0];
}

std::int64_t rows_of(const AttnArgs& a) {
  return a.cache_rows >= 0 ? a.cache_rows : a.max_pos - a.pos_begin;
}

}  // namespace

void rope_norm(const RopeNormArgs& args, cudaStream_t stream) {
  rope_kernel<<<args.heads + args.kv_heads, 128, 0, stream>>>(args.q, args.k, args.q_weight, args.k_weight, args.heads,
                                                              args.kv_heads, args.head_dim, args.pos);
}

bool decode_attn(const AttnArgs& args, cudaStream_t stream) {
  if (args.heads <= 0 || args.kv_heads <= 0 || args.head_dim != 128 || args.heads % args.kv_heads != 0 ||
      args.position >= args.max_pos || args.position < args.pos_begin) {
    return false;
  }
  const std::int64_t rows = rows_of(args);
  const std::int64_t slot = args.position - args.pos_begin;
  if (slot >= rows || args.pos_count <= 0 || args.pos_count > slot + 1) return false;
  store_kernel<<<(args.kv_heads * args.head_dim + 255) / 256, 256, 0, stream>>>(
      args.k_new, args.v_new, args.k_cache, args.v_cache, args.k_scale, args.v_scale, args.kv_heads, args.head_dim,
      slot, args.kv_fp8);
  decode_kernel<<<args.heads, 128, 0, stream>>>(args.q, args.k_cache, args.v_cache, args.k_scale, args.v_scale,
                                                args.out, args.heads, args.kv_heads, args.head_dim,
                                                args.pos_count, args.kv_fp8);
  return true;
}

}  // namespace oblinfer::arch::nemotron_h::kernels
