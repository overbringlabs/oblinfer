#include "arch/nemotron_h/kernels/attn/decode_attn.h"

#include "arch/nemotron_h/kernels/attn/kv_fp8.cuh"

#include <cmath>

// Split-K flash decode: the same warp-striped body as decode_attn.cu, one block per (head, split), writing an
// online-softmax triple instead of the answer; then one combine per head. The single-pass kernel is still the
// `splits == 1` path, so depth (where one block walks every position serially) stops being a cliff while
// shallow context keeps the one-launch form.
namespace oblinfer::arch::nemotron_h::kernels {
namespace {

using detail::decode_fp8;

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;

// The split pieces are called directly by the oracle test, so they validate too. Deliberately duplicated
// from decode_attn.cu rather than shared: the checks are four lines and a shared header would pull the
// single-pass kernel's internals out for no other reason.
bool valid(const AttnArgs& a) {
  if (a.heads <= 0 || a.kv_heads <= 0 || a.head_dim != NH_HEAD_DIM || a.heads % a.kv_heads != 0) return false;
  if (a.position >= a.max_pos || a.position < a.pos_begin) return false;
  if (a.pos_count <= 0 || a.pos_count > a.position - a.pos_begin + 1) return false;
  return true;
}

__global__ __launch_bounds__(kThreads) void split_kernel(const float* q, const void* kc, const void* vc, float ks,
                                                        float vs, DecodeSplitState* partial, int heads, int kv_heads,
                                                        int dim, std::int64_t count, int splits, bool fp8) {
  const int h = blockIdx.x;
  const int s = blockIdx.y;
  const int kvh = h / (heads / kv_heads);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int per = dim / 32;
  const std::int64_t span = (count + splits - 1) / splits;
  const std::int64_t begin = std::int64_t(s) * span;
  const std::int64_t end = min(count, begin + span);
  __shared__ float sm[kWarps], sl[kWarps], sacc[kWarps][32][4];
  const float* qr = q + size_t(h) * dim + lane * per;
  const std::size_t lane_off = std::size_t(kvh) * dim + lane * per;
  float m = -1e30f, l = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (std::int64_t p = begin + warp; p < end; p += kWarps) {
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
  for (int w = 0; w < kWarps; ++w) top = fmaxf(top, sm[w]);
  float denom = 0.0f;
  float merged[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int w = 0; w < kWarps; ++w) {
    const float c = expf(sm[w] - top);
    denom += c * sl[w];
    for (int i = 0; i < per; ++i) merged[i] += c * sacc[w][lane][i];
  }
  DecodeSplitState& st = partial[size_t(h) * splits + s];
  if (lane == 0) {
    st.m = top;
    st.l = denom;
  }
  for (int i = 0; i < per; ++i) st.acc[lane * per + i] = merged[i];
}

__global__ void combine_kernel(const DecodeSplitState* partial, float* out, int heads, int dim, int splits) {
  const int h = blockIdx.x;
  const int lane = threadIdx.x;  // one warp covers head_dim exactly
  const int per = dim / 32;
  float top = -1e30f;
  for (int s = 0; s < splits; ++s) top = fmaxf(top, partial[size_t(h) * splits + s].m);
  float denom = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int s = 0; s < splits; ++s) {
    const DecodeSplitState& st = partial[size_t(h) * splits + s];
    const float c = expf(st.m - top);
    denom += c * st.l;
    for (int i = 0; i < per; ++i) acc[i] += c * st.acc[lane * per + i];
  }
  for (int i = 0; i < per; ++i) out[size_t(h) * dim + lane * per + i] = acc[i] / denom;
}

}  // namespace

// Measured on the pair (2026-12-07): the decode rate rises with the split count and plateaus at 16 splits from a
// 256-position cache upward - 96.3 tok/s at 1k, 88.0 at 8k, 97.3 at 256, all +17..+125% over one split; 32 and 64
// splits add nothing. So one split per 128 positions, capped at 16.
int decode_attn_auto_splits(std::int64_t pos_count) {
  if (pos_count <= 0) return 1;
  const std::int64_t s = (pos_count + 127) / 128;
  return static_cast<int>(s < 1 ? 1 : (s > kAttnMaxSplits ? kAttnMaxSplits : s));
}

bool decode_attn_split(const AttnArgs& args, DecodeSplitState* partial, int splits, cudaStream_t stream) {
  if (!valid(args) || partial == nullptr || splits < 1) return false;
  split_kernel<<<dim3(args.heads, splits), kThreads, 0, stream>>>(args.q, args.k_cache, args.v_cache, args.k_scale,
                                                                args.v_scale, partial, args.heads, args.kv_heads,
                                                                args.head_dim, args.pos_count, splits, args.kv_fp8);
  return true;
}

bool decode_attn_combine(const AttnArgs& args, const DecodeSplitState* partial, int splits, cudaStream_t stream) {
  if (!valid(args) || partial == nullptr || splits < 1) return false;
  combine_kernel<<<args.heads, 32, 0, stream>>>(partial, args.out, args.heads, args.head_dim, splits);
  return true;
}

}  // namespace oblinfer::arch::nemotron_h::kernels
