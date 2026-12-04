// Prefill MoE routing (model._moe / _moe_grouped for T tokens): router selection, expert-sorted pair lists and
// tiles, and the deterministic combine. The grouped expert GEMMs are in wgemm.cu.
#include "kernels/prefill/common.cuh"
#include "kernels/prefill/prefill.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace oblinfer::kernels::prefill {
namespace {

// Warp per token: sigmoid scores, 8 rounds of arg-max over s + bias (lowest expert on ties).
__global__ void topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int T,
                            int* __restrict__ idx, float* __restrict__ wts, int* __restrict__ counts) {
  const int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= T) return;
  float sc[4], key[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = lane + 32 * i;
    sc[i] = 1.f / (1.f + expf(-logits[size_t(t) * kExperts + e]));
    key[i] = sc[i] + bias[e];
  }
  int sel_e[kTopK];
  float sel_s[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float best = -INFINITY;
    int be = kExperts;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (key[i] > best) best = key[i], be = lane + 32 * i;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ob = __shfl_xor_sync(0xffffffffu, best, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (ob > best || (ob == best && oe < be)) best = ob, be = oe;
    }
    sel_e[k] = be;
    float s_be = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (lane + 32 * i == be) s_be = sc[i], key[i] = -INFINITY;
    sel_s[k] = __shfl_sync(0xffffffffu, s_be, be & 31);
  }
  if (lane == 0) {
    float sum = sel_s[0];
#pragma unroll
    for (int k = 1; k < kTopK; ++k) sum += sel_s[k];
    const float den = sum + 1e-20f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      idx[size_t(t) * kTopK + k] = sel_e[k];
      wts[size_t(t) * kTopK + k] = sel_s[k] / den * 8.f;
      atomicAdd(counts + sel_e[k], 1);
    }
  }
}

// One CTA: expert offsets, tiles, scatter of the pairs into expert order (order within an expert does not
// affect any result: every pair row is computed independently).
__global__ void __launch_bounds__(1024) route_kernel(const int* __restrict__ idx, int T, int TR, int split,
                                                     MoeWork w) {
  __shared__ int offs[kExperts], tile0[kExperts + 1], cursor[kExperts];
  const int tid = threadIdx.x;
  if (tid == 0) {
    int o = 0, tl = 0;
    for (int e = 0; e < kExperts; ++e) {
      const int c = w.counts[e];
      offs[e] = o;
      tile0[e] = tl;
      o += c;
      tl += (c + TR - 1) / TR;
    }
    tile0[kExperts] = tl;
    *w.tiles_n = tl;
    if (w.offs_split) *w.offs_split = split > 0 && split < kExperts ? offs[split] : 0;
  }
  if (tid < kExperts) cursor[tid] = 0;
  __syncthreads();
  if (tid < kExperts) {
    const int c = w.counts[tid];
    for (int i = 0; i * TR < c; ++i) w.tiles[tile0[tid] + i] = make_int4(tid, offs[tid] + i * TR, min(TR, c - i * TR), 0);
  }
  for (int p = tid; p < T * kTopK; p += blockDim.x) {
    const int e = idx[p];
    const int pos = offs[e] + atomicAdd(&cursor[e], 1);
    w.pair_token[pos] = p / kTopK;
    w.pair_dst[pos] = p;
  }
}

// out[t] = bf16(sum_slot down[t, slot] * wts[t, slot]), 4 channels per thread.
__global__ void __launch_bounds__(kHidden / 4) combine_kernel(const uint2* __restrict__ down, const float* __restrict__ wts,
                                                            uint2* __restrict__ out) {
  const int t = blockIdx.x, c = threadIdx.x;
  float acc[4];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const uint2 d = down[(size_t(t) * kTopK + k) * (kHidden / 4) + c];
    const float wk = wts[size_t(t) * kTopK + k];
    const float p[4] = {__fmul_rn(bf_lo(d.x), wk), __fmul_rn(bf_hi(d.x), wk), __fmul_rn(bf_lo(d.y), wk),
                        __fmul_rn(bf_hi(d.y), wk)};
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = k == 0 ? p[i] : __fadd_rn(acc[i], p[i]);
  }
  out[size_t(t) * (kHidden / 4) + c] = make_uint2(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]));
}

// 4 bf16 per thread: the pair rows of the slots the second device's shard owns come back over it.
__global__ void __launch_bounds__(256) rows_merge_kernel(__nv_bfloat16* __restrict__ down,
                                                         const __nv_bfloat16* __restrict__ down_hi,
                                                         const int* __restrict__ idx, int words, int ebase) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= words) return;
  const int slot = i / (kHidden / 4);
  if (__ldg(idx + slot) < ebase) return;
  reinterpret_cast<uint2*>(down)[i] = reinterpret_cast<const uint2*>(down_hi)[i];
}

}  // namespace

int moe_tile_rows(int T) {
  static const int forced = [] {
    const char* e = std::getenv("OBLINFER_MOE_TILE_ROWS");
    const int v = e ? std::atoi(e) : 0;
    return v == 32 || v == 64 || v == 128 ? v : 0;
  }();
  return forced ? forced : T <= 512 ? 32 : 64;
}

int moe_tiles_capacity(int max_T) { return std::max(moe_max_tiles(std::min(max_T, 512)), moe_max_tiles(max_T)); }

void moe_topk(const float* logits, const float* bias, int T, int* idx, float* wts, int* counts, cudaStream_t stream) {
  topk_kernel<<<(T + 7) / 8, 256, 0, stream>>>(logits, bias, T, idx, wts, counts);
}

void moe_route(const int* idx, int T, const MoeWork& w, int split, cudaStream_t stream) {
  route_kernel<<<1, 1024, 0, stream>>>(idx, T, moe_tile_rows(T), split, w);
}

void moe_combine(const __nv_bfloat16* down, const float* wts, int T, __nv_bfloat16* out, cudaStream_t stream) {
  combine_kernel<<<T, kHidden / 4, 0, stream>>>(reinterpret_cast<const uint2*>(down), wts,
                                                reinterpret_cast<uint2*>(out));
}

void moe_rows_merge(__nv_bfloat16* down, const __nv_bfloat16* down_hi, const int* idx, int T, int ebase,
                    cudaStream_t stream) {
  const int words = T * kTopK * (kHidden / 4);
  rows_merge_kernel<<<(words + 255) / 256, 256, 0, stream>>>(down, down_hi, idx, words, ebase);
}

// Compact return of the second shard's owned pairs: destination slot from the pair list, source contiguous.
__global__ void __launch_bounds__(256) rows_scatter_kernel(__nv_bfloat16* __restrict__ down,
                                                           const __nv_bfloat16* __restrict__ compact,
                                                           const int* __restrict__ pair_dst, int pairs,
                                                           int rank_base) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pairs * (kHidden / 4)) return;
  const int q = i / (kHidden / 4);             // compact pair index
  const int dst = __ldg(pair_dst + rank_base + q);
  reinterpret_cast<uint2*>(down)[size_t(dst) * (kHidden / 4) + (i % (kHidden / 4))] =
      reinterpret_cast<const uint2*>(compact)[i];
}

void moe_rows_scatter(__nv_bfloat16* down, const __nv_bfloat16* compact, const int* pair_dst, int T,
                      int rank_base, cudaStream_t stream) {
  const int pairs = T * kTopK - rank_base;
  if (pairs <= 0) return;
  const int words = pairs * (kHidden / 4);
  rows_scatter_kernel<<<(words + 255) / 256, 256, 0, stream>>>(down, compact, pair_dst, pairs, rank_base);
}

// OUT_FP8: the FP8 E4M3 hop-return rung. After the FP32 shard fold the block holds the whole row (576
// threads = 18 warps), so the per-row amax is a block-wide cross-warp reduce — the quant_fp8_rows_kernel
// pattern (rows.cu: shuffle -> sm[warp] -> barrier -> warp-0 reduce -> broadcast scale/inv -> barrier ->
// pack) adapted from 8 to 18 warps. Output: codes [T, H] u8 + scale [T] f32 (amax/448, or 1 for zero rows).
template <bool OUT_F16, bool OUT_FP8 = false>
__global__ void __launch_bounds__(kHidden / 4) combine_shard_kernel(const uint2* __restrict__ down,
                                                                    const float* __restrict__ wts,
                                                                    const int* __restrict__ idx, int ebase, int eend,
                                                                    void* __restrict__ out,
                                                                    float* __restrict__ scale) {
  const int t = blockIdx.x, c = threadIdx.x;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const int e = __ldg(idx + size_t(t) * kTopK + k);
    if (e < ebase || e >= eend) continue;
    const uint2 d = down[(size_t(t) * kTopK + k) * (kHidden / 4) + c];
    const float wk = wts[size_t(t) * kTopK + k];
    acc[0] = __fadd_rn(acc[0], __fmul_rn(bf_lo(d.x), wk));
    acc[1] = __fadd_rn(acc[1], __fmul_rn(bf_hi(d.x), wk));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(bf_lo(d.y), wk));
    acc[3] = __fadd_rn(acc[3], __fmul_rn(bf_hi(d.y), wk));
  }
  if constexpr (OUT_FP8) {
    float amax = fmaxf(fmaxf(fabsf(acc[0]), fabsf(acc[1])), fmaxf(fabsf(acc[2]), fabsf(acc[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    constexpr int kWarps = kHidden / 128;  // 576 threads / 32
    __shared__ float sm[kWarps];
    const int lane = c & 31, warp = c >> 5;
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
      amax = lane < kWarps ? sm[lane] : 0.f;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
      if (lane == 0) {
        sm[0] = amax > 0.f ? amax * (1.f / 448.f) : 1.f;
        sm[1] = amax > 0.f ? 448.f / amax : 0.f;
        scale[t] = sm[0];
      }
    }
    __syncthreads();
    const float inv = sm[1];
    reinterpret_cast<uint32_t*>(out)[size_t(t) * (kHidden / 4) + c] =
        uint32_t(f2e4m3(acc[0] * inv)) | (uint32_t(f2e4m3(acc[1] * inv)) << 8) |
        (uint32_t(f2e4m3(acc[2] * inv)) << 16) | (uint32_t(f2e4m3(acc[3] * inv)) << 24);
  } else if constexpr (OUT_F16) {
    reinterpret_cast<uint2*>(out)[size_t(t) * (kHidden / 4) + c] =
        make_uint2(pack_half2(acc[0], acc[1]), pack_half2(acc[2], acc[3]));
  } else {
    reinterpret_cast<float4*>(out)[size_t(t) * (kHidden / 4) + c] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  }
}

// IN_FP8: inverse of the shard rung — dequantize 4 E4M3 codes per thread by the row scale (exact, FP16
// intermediate), then the same sum0 + sum1 add and BF16 rounding as the f16/f32 arms.
template <bool IN_F16, bool IN_FP8 = false>
__global__ void __launch_bounds__(256) combine_add_kernel(const float4* __restrict__ sum0, const void* __restrict__ sum1,
                                                          int words, uint2* __restrict__ out,
                                                          const float* __restrict__ scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= words) return;
  const float4 a = sum0[i];
  float4 b;
  if constexpr (IN_FP8) {
    const float s = scale[i / (kHidden / 4)];  // i is a float4-word index; H/4 words per row
    const uint32_t q = reinterpret_cast<const uint32_t*>(sum1)[i];
    const float2 lo = e4m3x2_to_float2(uint16_t(q & 0xffffu));
    const float2 hi = e4m3x2_to_float2(uint16_t(q >> 16));
    b = make_float4(lo.x * s, lo.y * s, hi.x * s, hi.y * s);
  } else if constexpr (IN_F16) {
    const uint2 h = reinterpret_cast<const uint2*>(sum1)[i];
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
    b = make_float4(lo.x, lo.y, hi.x, hi.y);
  } else {
    b = reinterpret_cast<const float4*>(sum1)[i];
  }
  out[i] = make_uint2(pack_bf16x2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y)),
                      pack_bf16x2(__fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w)));
}

void moe_combine_shard_f32(const __nv_bfloat16* down, const float* wts, const int* idx, int T, int ebase, int eend,
                           float* out, cudaStream_t stream) {
  combine_shard_kernel<false><<<T, kHidden / 4, 0, stream>>>(reinterpret_cast<const uint2*>(down), wts, idx, ebase,
                                                             eend, out, nullptr);
}

void moe_combine_shard_f16(const __nv_bfloat16* down, const float* wts, const int* idx, int T, int ebase, int eend,
                           __half* out, cudaStream_t stream) {
  combine_shard_kernel<true><<<T, kHidden / 4, 0, stream>>>(reinterpret_cast<const uint2*>(down), wts, idx, ebase, eend,
                                                            out, nullptr);
}

void moe_combine_shard_fp8(const __nv_bfloat16* down, const float* wts, const int* idx, int T, int ebase, int eend,
                           uint8_t* codes, float* scale, cudaStream_t stream) {
  combine_shard_kernel<false, true><<<T, kHidden / 4, 0, stream>>>(reinterpret_cast<const uint2*>(down), wts, idx,
                                                                   ebase, eend, codes, scale);
}

void moe_combine_add_f16(const float* sum0, const __half* sum1, int T, __nv_bfloat16* out, cudaStream_t stream) {
  const int words = T * (kHidden / 4);
  combine_add_kernel<true><<<(words + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const float4*>(sum0), sum1, words,
                                                                    reinterpret_cast<uint2*>(out), nullptr);
}

void moe_combine_add_f32(const float* sum0, const float* sum1, int T, __nv_bfloat16* out, cudaStream_t stream) {
  const int words = T * (kHidden / 4);
  combine_add_kernel<false><<<(words + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const float4*>(sum0), sum1, words,
                                                                     reinterpret_cast<uint2*>(out), nullptr);
}

void moe_combine_add_fp8(const float* sum0, const uint8_t* codes, const float* scale, int T, __nv_bfloat16* out,
                         cudaStream_t stream) {
  const int words = T * (kHidden / 4);
  combine_add_kernel<false, true><<<(words + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const float4*>(sum0),
                                                                           codes, words,
                                                                           reinterpret_cast<uint2*>(out), scale);
}

}  // namespace oblinfer::kernels::prefill
