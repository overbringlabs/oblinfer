// The pieces both tensor-core attention paths share: dequantising a KV row into f16 once per position, and the
// m16n8k16 fragment loads and instruction that consume it.
//
// Why f16 in shared memory and not floats: at depth the attention arithmetic, not the cache traffic, is what
// the loops spend. 128 f16 multiply-adds fit one m16n8k16 instruction (16 rows x 8 columns x 16 depth), where
// the FFMA form needs 128 instructions plus ~64 int8/nibble-to-float conversions for the same work on the HMMA
// path's half-rate conversion pipe. The staged tile is also half the bytes, so a tile of 16 positions costs
// 8 KB per side instead of 16 KB of shared traffic.
//
// Accuracy: the cache already carries its own quantisation (5.8e-3 relative for q8_0). Staging to f16 adds a
// 2.4e-4 relative rounding per element, an order below the cache's own error and far below what the queries
// carry out of an FP8 GEMV plus norm plus rotary. So the mma path is gated against the FP64 oracle at a bound
// that reflects the f16 operands (see the tests), while the FFMA paths keep their 1e-5 gate.
//
// Fragment layouts (PTX 9.7.14, m16n8k16 f16, lane = 4*g + t):
//   A: a0 = row g, cols 2t..2t+1; a1 = row g+8, cols 2t..2t+1; a2 = row g, cols 8+2t..; a3 = row g+8, cols 8+2t..
//   B: b0 = row g, cols 2t..2t+1; b1 = row g, cols 8+2t..  (B is N x K row-major, i.e. "col" in row.col)
//   D: d0 = row g, col 2t; d1 = row g, col 2t+1; d2 = row g+8, col 2t; d3 = row g+8, col 2t+1
// so a staged KV row [position][dim] serves the score pass's B directly (two 32-bit reads), and serves the value
// pass's V^T A fragment and B fragment through half2_at, which gathers the two positions of a k pair out of the
// staged row. Every fragment is built from plain shared-memory reads: no ldmatrix, so no address mapping that a
// transposed tile can silently disagree with.
#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "arch/qwen35moe/kernels/attn/decode_attn.h"

namespace oblinfer::arch::qwen35moe::kernels::attn_mma {

constexpr int kDim = ATTN_HEAD_DIM;
// Staged row pitch in halfs: 256 + 8 keeps a 16-byte row store aligned and puts consecutive rows 16 banks apart.
constexpr int kPitch = kDim + 8;
// Positions one staged tile holds. 16 is the value pass's K, so a tile is one score tile and one value k-step.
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

// Two values as one f16x2 word, scaled. The scale is applied on the float before the round, so the staged half is
// the cache value times its block scale rounded once.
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

// One position of both sides: the lane's eight dims of K and V, one 16-byte store per side into the staged rows.
// `sk` / `sv` point at the start of the tile's row for this position; the lane's slice is added here.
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

}  // namespace oblinfer::arch::qwen35moe::kernels::attn_mma
