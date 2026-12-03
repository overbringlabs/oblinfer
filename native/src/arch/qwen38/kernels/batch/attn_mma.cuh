// Tensor-core attention primitives for the qwen38 pack, ported from the qwen35moe pack's
// `kernels/attn/attn_mma.cuh` (same head dim 256, same KvType cache layout, same block-scale formats).
// Kept as a local copy on purpose: the two packs have different softmax state shapes (one query per head
// there, n queries per head here), so the shared extraction would be a third abstraction nobody has paid
// for yet. If a second qwen38 user appears (the mma n=1 decode), that is the trigger to lift it.
//
// Why f16 in shared memory and not floats: at depth the attention arithmetic, not the cache traffic, is
// what the loops spend. 128 f16 multiply-adds fit one m16n8k16 instruction (16 rows x 8 columns x 16
// depth), where the FFMA form needs 128 instructions plus the int8/nibble-to-float conversions on the
// half-rate conversion pipe. The staged tile is also half the bytes of fp32.
//
// Accuracy: the cache already carries its own quantisation (5.8e-3 relative for q8_0). Staging to f16 adds
// a 2.4e-4 relative rounding per element — an order below the cache error, above the FFMA paths' 1e-5.
// So the mma path gates against the FP64 oracle at a bound that reflects f16 operands; the FFMA paths keep
// their tight bound (see the tests).
#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "arch/qwen38/kernels/attn/decode_attn.h"

namespace oblinfer::arch::qwen38::kernels::attn_mma {

constexpr int kDim = ATTN_HEAD_DIM;
// Staged row pitch in halfs: 256 + 8 keeps a 16-byte row store aligned and puts consecutive rows 16 banks apart.
constexpr int kPitch = kDim + 8;
// Positions one staged tile holds. 16 is the value pass's K and the score pass's M, so one tile is exactly
// one mma in each direction.
constexpr int kTileK = 16;

__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], const std::uint32_t (&a)[4],
                                             const std::uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ float s8(std::uint32_t w, int sh) { return float(std::int8_t(w >> sh)); }

// Two values as one f16x2 word, scaled. The scale is applied on the float before the round, so the staged
// half is the cache value times its block scale rounded once.
__device__ __forceinline__ std::uint32_t pack2(float a, float b, float s) {
  const __half2 h = __floats2half2_rn(a * s, b * s);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

// The eight dims one lane owns of one cache row, dequantised with the block scale and rounded to f16.
// `at` is the index of the first dim in the side's value array, `values` its value count (where scales start).
template <KvType T>
__device__ __forceinline__ void row8_f16(const void* base, std::uint64_t values, std::size_t at,
                                         std::uint32_t (&dst)[4]) {
  if constexpr (T == KvType::Q8_0) {
    const int2 w = *reinterpret_cast<const int2*>(kv_q8_values(const_cast<void*>(base)) + at);
    const float s = __half2float(kv_q8_scales(base, values)[at / KV_BLOCK]);
    const std::uint32_t lo = unsigned(w.x), hi = unsigned(w.y);
    dst[0] = pack2(s8(lo, 0), s8(lo, 8), s);
    dst[1] = pack2(s8(lo, 16), s8(lo, 24), s);
    dst[2] = pack2(s8(hi, 0), s8(hi, 8), s);
    dst[3] = pack2(s8(hi, 16), s8(hi, 24), s);
  } else if constexpr (T == KvType::Q4_0) {
    const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(kv_q4_values(base) + at / 2);
    const float s = __half2float(kv_q4_scales(base, values)[at / KV_BLOCK]);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float v0 = float(int((w >> (8 * b)) & 0xFu)) - 8.0f;
      const float v1 = float(int((w >> (8 * b + 4)) & 0xFu)) - 8.0f;
      dst[b] = pack2(v0, v1, s);
    }
  } else {
    const uint4 w = *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(base) + at);
    const std::uint32_t word[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&word[b]);
      const __half2 h = __floats2half2_rn(__bfloat162float(__low2bfloat16(v)),
                                          __bfloat162float(__high2bfloat16(v)));
      dst[b] = *reinterpret_cast<const std::uint32_t*>(&h);
    }
  }
}

// One position of both sides: the lane's eight dims of K and V, one 16-byte store per side into the staged
// rows. `sk` / `sv` point at the start of the tile's row for this position; the lane's slice is added here.
template <KvType TK, KvType TV>
__device__ __forceinline__ void stage_position(const void* k, const void* v, std::uint64_t values, int kv_heads,
                                               int kh, int row, int lane, __half* sk, __half* sv) {
  const std::size_t at = (std::size_t(row) * kv_heads + kh) * kDim + lane * 8;
  std::uint32_t k4[4], v4[4];
  row8_f16<TK>(k, values, at, k4);
  row8_f16<TV>(v, values, at, v4);
  *reinterpret_cast<uint4*>(sk + lane * 8) = make_uint4(k4[0], k4[1], k4[2], k4[3]);
  *reinterpret_cast<uint4*>(sv + lane * 8) = make_uint4(v4[0], v4[1], v4[2], v4[3]);
}

// Two f16 elements that are `stride` halfs apart (a staged row's two positions), packed as one fragment word:
// the lower half is the first element, which is the k = 2t half of an mma operand.
__device__ __forceinline__ std::uint32_t half2_at(const __half* p, int stride) {
  const std::uint32_t lo = __half_as_ushort(p[0]);
  const std::uint32_t hi = __half_as_ushort(p[stride]);
  return lo | (hi << 16);
}

// exp on softmax weights only, as the FFMA paths use it: MUFU.EX2 with its range guard, 2^-21 relative, three
// orders below the cache quantisation the weight multiplies anyway.
__device__ __forceinline__ float exp_weight(float x) { return __expf(x); }

}  // namespace oblinfer::arch::qwen38::kernels::attn_mma
