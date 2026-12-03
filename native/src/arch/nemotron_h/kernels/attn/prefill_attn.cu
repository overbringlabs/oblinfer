#include "arch/nemotron_h/kernels/attn/prefill_attn.h"

#include "arch/nemotron_h/kernels/attn/kv_fp8.cuh"

namespace oblinfer::arch::nemotron_h::kernels {
namespace {

using detail::decode_fp8;
using detail::encode_fp8;

__global__ void store_kernel(const float* kn, const float* vn, void* kc, void* vc, float ks, float vs,
                             int kv_heads, int dim, std::int64_t pos0, int n, bool fp8) {
  const int row = blockIdx.y;
  if (row >= n) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kv_heads * dim) return;
  const std::size_t src = std::size_t(row) * kv_heads * dim + i;
  const std::size_t dst = std::size_t(pos0 + row) * kv_heads * dim + i;
  if (fp8) {
    static_cast<std::uint8_t*>(kc)[dst] = encode_fp8(kn[src] / ks);
    static_cast<std::uint8_t*>(vc)[dst] = encode_fp8(vn[src] / vs);
  } else {
    static_cast<float*>(kc)[dst] = kn[src];
    static_cast<float*>(vc)[dst] = vn[src];
  }
}

// One block per (query row, query head). The chunk's new K/V rows are already in the cache, so every row reads the
// same band once and stops at its own causal boundary.
__global__ void prefill_kernel(const float* q, const void* kc, const void* vc, float ks, float vs, float* out,
                               int heads, int kv_heads, int dim, std::int64_t prior, int n, bool fp8) {
  const int row = blockIdx.y;
  const int h = blockIdx.x;
  const int kvh = h / (heads / kv_heads);
  const int tid = threadIdx.x;
  __shared__ float red[128], alpha_s, exp_s, m_s, l_s;
  const float* qr = q + (std::size_t(row) * heads + h) * dim;
  float acc = 0.0f;
  if (tid == 0) { m_s = -1e30f; l_s = 0.0f; }
  __syncthreads();
  const std::int64_t count = prior + row + 1;
  for (std::int64_t p = 0; p < count; ++p) {
    const std::size_t base = std::size_t(p) * kv_heads * dim + std::size_t(kvh) * dim + tid;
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
  out[(std::size_t(row) * heads + h) * dim + tid] = acc / red[0];
}

std::int64_t rows_of(const AttnPrefillArgs& a) {
  return a.cache_rows >= 0 ? a.cache_rows : a.max_pos - a.pos_begin;
}

}  // namespace

bool prefill_attn(const AttnPrefillArgs& args, cudaStream_t stream) {
  if (args.n <= 0 || args.heads <= 0 || args.kv_heads <= 0 || args.head_dim != 128 ||
      args.heads % args.kv_heads != 0) {
    return false;
  }
  if (args.pos0 < args.pos_begin || args.pos0 + args.n - 1 >= args.max_pos) return false;
  const std::int64_t prior = args.pos0 - args.pos_begin;
  if (prior + args.n > rows_of(args)) return false;

  store_kernel<<<dim3((args.kv_heads * args.head_dim + 255) / 256, args.n), 256, 0, stream>>>(
      args.k_new, args.v_new, args.k_cache, args.v_cache, args.k_scale, args.v_scale, args.kv_heads, args.head_dim,
      args.pos0, args.n, args.kv_fp8);
  prefill_kernel<<<dim3(args.heads, args.n), 128, 0, stream>>>(
      args.q, args.k_cache, args.v_cache, args.k_scale, args.v_scale, args.out, args.heads, args.kv_heads,
      args.head_dim, prior, args.n, args.kv_fp8);
  return true;
}

}  // namespace oblinfer::arch::nemotron_h::kernels
