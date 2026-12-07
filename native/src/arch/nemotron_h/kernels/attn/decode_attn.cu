#include "arch/nemotron_h/kernels/attn/decode_attn.h"

#include "arch/nemotron_h/kernels/attn/kv_fp8.cuh"

#include <cmath>

namespace oblinfer::arch::nemotron_h::kernels {
namespace {

using detail::decode_fp8;
using detail::encode_fp8;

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

constexpr int kDecodeWarps = 4;
constexpr int kDecodeThreads = kDecodeWarps * 32;

// One block per head, one warp per position stripe. A lane owns head_dim/32 contiguous dims, so the q.k dot is a
// warp shuffle and there is no block barrier in the position loop; the four warps merge their online-softmax
// partials once at the end. The previous version ran the whole loop from 128 threads with a __syncthreads per
// position plus seven for the reduction - 8k barriers per head per layer, 957 us at 1k context.
__global__ __launch_bounds__(kDecodeThreads) void decode_kernel(const float* q, const void* kc, const void* vc,
                                                               float ks, float vs, float* out, int heads,
                                                               int kv_heads, int dim, std::int64_t count,
                                                               bool fp8) {
  const int h = blockIdx.x;
  const int kvh = h / (heads / kv_heads);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int per = dim / 32;
  __shared__ float sm[kDecodeWarps], sl[kDecodeWarps], sacc[kDecodeWarps][32][4];
  const float* qr = q + size_t(h) * dim + lane * per;
  const std::size_t lane_off = std::size_t(kvh) * dim + lane * per;
  float m = -1e30f, l = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (std::int64_t p = warp; p < count; p += kDecodeWarps) {
    const std::size_t base = std::size_t(p) * kv_heads * dim + lane_off;
    float dot = 0.0f;
    for (int i = 0; i < per; ++i) {
      const float kd = fp8 ? decode_fp8(static_cast<const std::uint8_t*>(kc)[base + i]) * ks
                           : static_cast<const float*>(kc)[base + i];
      dot += qr[i] * kd;
    }
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    dot = __shfl_sync(0xffffffffu, dot, 0) * rsqrtf(float(dim));
    const float nm = fmaxf(m, dot);
    const float alpha = expf(m - nm);
    const float e = expf(dot - nm);
    l = l * alpha + e;
    for (int i = 0; i < per; ++i) {
      const float vd = fp8 ? decode_fp8(static_cast<const std::uint8_t*>(vc)[base + i]) * vs
                           : static_cast<const float*>(vc)[base + i];
      acc[i] = acc[i] * alpha + e * vd;
    }
    m = nm;
  }
  if (lane == 0) {
    sm[warp] = m;
    sl[warp] = l;
  }
  for (int i = 0; i < per; ++i) sacc[warp][lane][i] = acc[i];
  __syncthreads();
  if (warp != 0) return;
  float top = -1e30f;
  for (int w = 0; w < kDecodeWarps; ++w) top = fmaxf(top, sm[w]);
  float denom = 0.0f;
  float merged[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int w = 0; w < kDecodeWarps; ++w) {
    const float c = expf(sm[w] - top);
    denom += c * sl[w];
    for (int i = 0; i < per; ++i) merged[i] += c * sacc[w][lane][i];
  }
  for (int i = 0; i < per; ++i) out[size_t(h) * dim + lane * per + i] = merged[i] / denom;
}

std::int64_t rows_of(const AttnArgs& a) {
  return a.cache_rows >= 0 ? a.cache_rows : a.max_pos - a.pos_begin;
}

}  // namespace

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
  if (args.splits > 1 && args.partial != nullptr) {
    if (!decode_attn_split(args, args.partial, args.splits, stream)) return false;
    return decode_attn_combine(args, args.partial, args.splits, stream);
  }
  decode_kernel<<<args.heads, kDecodeThreads, 0, stream>>>(args.q, args.k_cache, args.v_cache, args.k_scale, args.v_scale,
                                                args.out, args.heads, args.kv_heads, args.head_dim,
                                                args.pos_count, args.kv_fp8);
  return true;
}

}  // namespace oblinfer::arch::nemotron_h::kernels
