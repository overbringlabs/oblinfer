// The block body shared by the dense and the grouped prefill GEMMs: one launch block owns a 128-row output
// tile (kNT), a K tile of KT columns and MT token rows, stages the weight tile once per K tile into shared
// memory and runs every token of the tile against it. The FFMA form stages the weights as two bytes per
// column (an exact narrowing for e4m3 and e2m1) and runs an eight-value fp32 dot; the MmaF16 form stages both
// sides as half fragments; the Fp4Mma form keeps an NVFP4 weight tile in the checkpoint's packed bytes and
// runs the native block-scaled FP4 tensor-core instruction.
//
// Weight staging. A K tile of packed weights is small (KT/2 bytes per e2m1 row), so every form copies it with
// cp.async into a ring of CP compressed stages and expands or feeds it from there, and the next tile's bytes
// are in flight while the current tile is expanded and multiplied. At the eight bytes a single 64-column tile
// gives one thread the staging was memory-level-parallelism bound at about a third of the DRAM floor; the ring
// plus a two-byte weight tile is what lifts it. The fp32-accumulate form expands the compressed bytes to
// two-byte values and keeps its fp32 arithmetic (the same left-to-right reduction order as before); the native
// FP4 form reads the packed nibbles as they are, so its ring stage is its weight tile and it has no expansion
// pass at all.
//
// Tile geometry, why it is 128 rows:
//   * 128 output rows per block with eight warps gives a warp 16 rows, i.e. two 8-row C fragments, so a warp
//     keeps 2 x MT/16 c-tiles in flight per k16 step (8 at the 64-token tile the launcher runs, 16 at 128)
//     against the 4 of a 64-row block. A pair of warps owns the 32 rows llama.cpp's Blackwell MMQ calls
//     `rows_per_warp`, and one block covers the 128 output rows of its `I`.
//   * The token count per block (MT) amortises the staged weight bytes; the grouped path picks 8..32 from the
//     chunk width, and a 64-token tile halves the weight bytes staged per token against a 32-token tile.
//   * A block that owns a whole 128-row weight tile lets the launcher put the token blocks of one row tile
//     next to each other in blockIdx.x, so the weight tile is read from DRAM once and every other token block
//     hits L2.
//   * Shared memory, not registers, sets the ceiling: 128 rows x (KT + 8) halfs is 18 KB of weight tile and a
//     128-token activation tile is the same again, 36 KB a stage. That is one block per SM at the static
//     budget, which is the occupancy the config targets; a tile that also carried the cp.async ring at
//     128 rows would not fit, so the ring stays on the grouped shapes whose token tile is 8..32.
//
// Shared pits: the fp32 activation tile is KT + 4 floats per row, the two-byte weight tile KT/2 + 4 u32 words,
// the half tile KT + 8 halves. The pad keeps consecutive rows off the same bank column, and every row start is
// 16-byte aligned so the tile loads stay LDS.128. The compressed ring stages are 16-byte aligned too, which is
// what cp.async needs.
//
// The row mapping is a parameter (Rows below) so the same body serves a dense block (rows m0 + t of the
// activation matrix) and a grouped block (row `slot_pair[slot0 + t]`, the pair's token or its own scratch
// row). Both are pointer arithmetic on the device: no host sync, no allocation.
#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "arch/qwen35moe/kernels/batch/batch_dequant.cuh"

namespace oblinfer::arch::qwen35moe::kernels::prefill {

namespace bd = batch::detail;

// Weight codes, in the order of PrefillWeight.
enum : int { kTypeFp8 = 0, kTypeNvfp4 = 1, kTypeBf16 = 2 };

constexpr int kThreads = 256;   // eight warps, one warp owns kNT / 8 = 16 output rows
constexpr int kNT = 128;        // output rows per block (llama.cpp's I; a warp pair owns 32 of them)
constexpr int kMTFfma = 64;     // tokens per block the fp32 form can stage beside a 128-row weight tile
constexpr int kKT = 64;        // K columns staged per pass
constexpr int kCpStages = 2;   // compressed stages of the cp.async ring (one tile in flight)
constexpr int kPitch = kKT + 4;
constexpr int kPitchH = kKT + 8;

// Bytes of one weight row of width k.
__host__ __device__ __forceinline__ constexpr int weight_row_bytes(int type, int k) {
  return type == kTypeFp8 ? k : (type == kTypeNvfp4 ? k / 2 : 2 * k);
}

// Lane geometry of a token tile: a warp owns RPW output rows and MT tokens, and its 32 lanes split into row
// groups and token groups so a lane holds kRowsPerLane rows by kTokensPerLane tokens. The row hold is as deep as
// the tile allows (8, then 4, then 2 rows), because one broadcast weight load then serves every token of the
// lane; the token count is the only other lever at a narrow grouped tile.
constexpr bool geom_fits(int mt, int rpw, int rpl) {
  return rpw % rpl == 0 && (rpw / rpl) <= 32 && 32 % (rpw / rpl) == 0 && mt >= 32 / (rpw / rpl) &&
         mt % (32 / (rpw / rpl)) == 0;
}

template <int MT, int RPW> struct Geom {
  static constexpr int kRowsPerLane = geom_fits(MT, RPW, 8) ? 8 : (geom_fits(MT, RPW, 4) ? 4 : 2);
  static constexpr int kRowGroups = RPW / kRowsPerLane;
  static constexpr int kTokenGroups = 32 / kRowGroups;
  static constexpr int kTokensPerLane = MT / kTokenGroups;
  static_assert(geom_fits(MT, RPW, kRowsPerLane), "token tile");
  static_assert(kRowGroups * kTokenGroups == 32, "lane geometry");
  static_assert(kRowGroups * kRowsPerLane == RPW, "row tile");
  static_assert(kTokenGroups * kTokensPerLane == MT, "token tile");
};

// Wide mapping of the grouped tiles: a lane holds two rows whatever the tile, so a warp owns RPW rows and
// MT / (32 / (RPW / 2)) tokens. At MT = 8 and RPW = 32 that is eight accumulators per lane and one shared load
// per four multiples, against two accumulators and one per 2.7 for the eight-row warp; the token count of a
// narrow expert tile cannot be raised, so the row count is the only lever the FFMA inner loop has.
template <int MT, int RPW> struct GeomWide {
  static constexpr int kRowsPerLane = 2;
  static constexpr int kRowGroups = RPW / kRowsPerLane;
  static constexpr int kTokenGroups = 32 / kRowGroups;
  static constexpr int kTokensPerLane = MT / kTokenGroups;
  static_assert(kRowGroups * kTokenGroups == 32, "lane geometry");
  static_assert(kTokenGroups * kTokensPerLane == MT, "token tile");
};

// Bytes of the shared tile of one arithmetic form. FP4 keeps both operands in the checkpoint's packed form:
// a weight row is KT/2 nibble bytes plus one ue4m3 byte per 16 columns, an activation row is the same, and each
// row carries eight bytes of pad so the staging stores are 8-aligned and consecutive rows do not share banks.
// FP8 (the native e4m3 tensor core) keeps the weight row verbatim as KT bytes and quantizes the activation row
// to e4m3 the same size, so one stage is half the fp16 form's and there is no expansion pass.
template <int WT, int MT, bool MMA, int KT = kKT, int NT = kNT, bool FP4 = false, int CP = 0, bool FP8 = false>
constexpr int smem_bytes() {
  if constexpr (FP8) {
    constexpr int stages = CP > 0 ? CP : 1;
    constexpr int pitch = KT + 16;
    return stages * NT * pitch + MT * pitch;
  }
  if constexpr (FP4) {
    // The native FP4 path already stores the checkpoint's packed nibbles, so the ring stage is the weight tile
    // itself: CP stages of it, then the quantized activation tile.
    constexpr int stages = CP > 0 ? CP : 1;
    constexpr int wq = KT / 2 + 8, ws = KT / 16;
    return stages * NT * (wq + ws) + MT * (KT / 2 + 8) + MT * (KT / 16);
  }
  constexpr int pitch = KT + 4, pitch_h = KT + 8, pitch_w = KT / 2 + 4;
  constexpr int tile_wb = weight_row_bytes(WT, KT);
  constexpr int raw_pitch = ((tile_wb + 15) / 16) * 16 + 16;
  if constexpr (MMA) return NT * (pitch_h / 2) * 4 + MT * pitch_h * 2 + CP * NT * raw_pitch;
  // The fp32-accumulate tile stages the activations as fp32, the weights as two bytes per column (one u32 word per
  // two columns; an exact narrowing for e4m3 and e2m1 weights), and CP compressed stages of the cp.async ring.
  return NT * pitch_w * 4 + MT * pitch * 4 + CP * NT * raw_pitch;
}

// Ablation switches, all off in production. They make one stage of the block body cheap so the bench can
// attribute the launch time to a term; a wrong result is expected when one is set.
enum : int {
  kAblNoWeight = 1,    // skip the weight staging (the compute then reads stale shared memory)
  kAblNoAct = 2,       // skip the activation staging
  kAblNoCompute = 4,   // stage both tiles, run no inner product
  kAblRawWeight = 8,   // stage the weight words as floats without decoding them (same loads and stores)
};

// ---- row maps ---------------------------------------------------------------------------------------------

// A dense block: rows m0 + t of `x`/`y`, invalid past the launch's m.
struct DenseRows {
  const float* x = nullptr;
  float* y = nullptr;
  int x_stride = 0;
  int y_stride = 0;
  int m = 0;
  int m0 = 0;

  __device__ __forceinline__ const float* in(int t) const {
    return m0 + t < m ? x + std::size_t(m0 + t) * x_stride : nullptr;
  }
  __device__ __forceinline__ float* out(int t) const {
    return m0 + t < m ? y + std::size_t(m0 + t) * y_stride : nullptr;
  }
  __device__ __forceinline__ float weight(int) const { return 1.0f; }
  // The FP8 expert form (PR-1') multiplies a per-output-row BF16 scale into the store; the dense FP8 arm
  // keeps its scales in the post-GEMM row-scale pass and reads 1 here.
  __device__ __forceinline__ float row_scale(int) const { return 1.0f; }
};

// One compaction tile of a grouped expert projection: slots [slot0, slot0 + rows) of `slot_pair`.
// `pair_div` is the number of slots per activation row (MOE_TOP_K for gate/up: the activation row is the
// pair's token; 1 for down: the activation row is the pair's own scratch row). `pair_weight` is the router
// weight of the down projection and is null for gate/up, whose outputs are stored unweighted.
struct MoeRows {
  const float* x = nullptr;
  float* y = nullptr;
  const int* slot_pair = nullptr;
  const float* pair_weight = nullptr;
  int x_stride = 0;
  int y_stride = 0;
  int slot0 = 0;
  int count = 0;  // slots this tile owns
  int pair_div = 1;
  const __nv_bfloat16* scales = nullptr;  // FP8 expert form: one BF16 factor per output row (PR-1')

  __device__ __forceinline__ const float* in(int t) const {
    if (t >= count) return nullptr;
    return x + std::size_t(slot_pair[slot0 + t] / pair_div) * x_stride;
  }
  __device__ __forceinline__ float* out(int t) const {
    if (t >= count) return nullptr;
    return y + std::size_t(slot_pair[slot0 + t]) * y_stride;
  }
  __device__ __forceinline__ float weight(int t) const {
    return pair_weight ? pair_weight[slot_pair[slot0 + t]] : 1.0f;
  }
  __device__ __forceinline__ float row_scale(int n) const {
    return scales ? __bfloat162float(scales[n]) : 1.0f;
  }
};

// ---- staging primitives -----------------------------------------------------------------------------------

__device__ __forceinline__ std::uint32_t ld32(const std::uint8_t* p) {
  if ((reinterpret_cast<std::uintptr_t>(p) & 3u) == 0) return *reinterpret_cast<const std::uint32_t*>(p);
  return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) |
         (std::uint32_t(p[3]) << 24);
}

__device__ __forceinline__ std::uint32_t e4m3x2_f16(std::uint16_t pair) {
  std::uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(pair));
  return r;
}

// Byte offset of column `col` inside a weight row (e4m3: one byte, e2m1: half a byte, bf16: two).
__host__ __device__ __forceinline__ constexpr int weight_col_byte(int type, int col) {
  return type == kTypeFp8 ? col : (type == kTypeNvfp4 ? col / 2 : 2 * col);
}

// ---- asynchronous compressed staging ----------------------------------------------------------------------
//
// cp.async moves the packed weight row from global to shared without passing through registers, so one thread
// can keep several K tiles of the row in flight and the next tile's bytes arrive while the current tile
// computes. Eight-byte copies are used because the checkpoint's per-expert stride is only 8-byte aligned (the
// artifacts between expert blocks leave a 24-byte tail), and cp.async.ca accepts 4, 8 and 16 bytes.
__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(src));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// 16 compressed bytes of one weight row, decoded into eight u32 words (16 two-byte values) of the staged tile.
// e4m3 and e2m1 are exactly representable as f16 (four and three significant bits against f16's eleven), and the
// e2m1 level times its ue4m3 block scale is exact in f16, so the fp32 arithmetic downstream is bit-for-bit the
// arithmetic of the fp32-staged tile. bf16 is copied verbatim and widened to fp32 in the inner loop, which is
// also exact. `gidx` is the absolute 16-column group index, used for the e2m1 block scale.
template <int WT>
__device__ __forceinline__ void raw_decode16(const std::uint8_t* tile_row, const std::uint8_t* srow, int gidx,
                                             std::uint32_t* dst, const std::uint32_t* lut) {
  const std::uint32_t* p = reinterpret_cast<const std::uint32_t*>(tile_row);
  if constexpr (WT == kTypeFp8) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      dst[2 * q] = e4m3x2_f16(std::uint16_t(p[q] & 0xffffu));
      dst[2 * q + 1] = e4m3x2_f16(std::uint16_t(p[q] >> 16));
    }
  } else if constexpr (WT == kTypeNvfp4) {
    const __half2 sb = __float2half2_rn(bd::e4m3_decode(srow[gidx]));
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      std::uint32_t dec[4];
      bd::deq4w(p[q], lut, dec);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&dec[b]), sb);
        dst[4 * q + b] = *reinterpret_cast<const std::uint32_t*>(&v);
      }
    }
  } else {
#pragma unroll
    for (int q = 0; q < 8; ++q) dst[q] = p[q];
  }
}

// The same 16 columns as eight packed f16x2 words, for the mma tile.
template <int WT>
__device__ __forceinline__ void w16_f16(const std::uint8_t* wr, const std::uint8_t* sr, int col,
                                        std::uint32_t* dst, const std::uint32_t* lut) {
  if constexpr (WT == kTypeFp8) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const std::uint32_t word = ld32(wr + col + 4 * q);
      dst[2 * q] = e4m3x2_f16(std::uint16_t(word & 0xffffu));
      dst[2 * q + 1] = e4m3x2_f16(std::uint16_t(word >> 16));
    }
  } else if constexpr (WT == kTypeNvfp4) {
    const __half2 sb = __float2half2_rn(bd::e4m3_decode(sr[col / 16]));
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      std::uint32_t dec[4];
      bd::deq4w(ld32(wr + col / 2 + 4 * q), lut, dec);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&dec[b]), sb);
        dst[4 * q + b] = *reinterpret_cast<const std::uint32_t*>(&v);
      }
    }
  } else {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float2 v = bd::bfloats(ld32(wr + 2 * col + 4 * q));
      const __half2 h = __floats2half2_rn(v.x, v.y);
      dst[q] = *reinterpret_cast<const std::uint32_t*>(&h);
    }
  }
}

// The compressed bytes of one 16-column weight group, held in registers so the loads of the next K tile can be
// in flight while the current one computes. One word per four columns (FP8), per eight columns (NVFP4) or per
// two columns (BF16); the block scale of the group rides beside them.
template <int WT> struct Raw16 {
  static constexpr int kWords = WT == kTypeFp8 ? 4 : (WT == kTypeNvfp4 ? 2 : 8);
  std::uint32_t w[kWords];
  std::uint8_t s;
};

template <int WT>
__device__ __forceinline__ void raw16_load(const std::uint8_t* wr, const std::uint8_t* sr, int col, Raw16<WT>* r) {
  if constexpr (WT == kTypeBf16) {
#pragma unroll
    for (int q = 0; q < 8; ++q) r->w[q] = ld32(wr + 2 * col + 4 * q);
  } else {
#pragma unroll
    for (int q = 0; q < Raw16<WT>::kWords; ++q) r->w[q] = ld32(wr + (WT == kTypeFp8 ? col : col / 2) + 4 * q);
  }
  r->s = sr ? sr[col / 16] : 0;
}

// The same 16 columns into the two-byte shared tile, from the register-held compressed words of the synchronous
// (non-cp.async) path.
template <int WT>
__device__ __forceinline__ void raw16_store16(const Raw16<WT>& r, std::uint32_t* dst, const std::uint32_t* lut) {
  if constexpr (WT == kTypeFp8) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      dst[2 * q] = e4m3x2_f16(std::uint16_t(r.w[q] & 0xffffu));
      dst[2 * q + 1] = e4m3x2_f16(std::uint16_t(r.w[q] >> 16));
    }
  } else if constexpr (WT == kTypeNvfp4) {
    const __half2 sb = __float2half2_rn(bd::e4m3_decode(r.s));
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      std::uint32_t dec[4];
      bd::deq4w(r.w[q], lut, dec);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&dec[b]), sb);
        dst[4 * q + b] = *reinterpret_cast<const std::uint32_t*>(&v);
      }
    }
  } else {
#pragma unroll
    for (int q = 0; q < 8; ++q) dst[q] = r.w[q];
  }
}

// The same 16 compressed bytes into eight fp16x2 words for the mma tile. bf16 weights are rounded to fp16 here,
// which is the mma form's own 2e-3 contract (the fp32-accumulate form keeps bf16 verbatim instead).
template <int WT>
__device__ __forceinline__ void raw_decode16_f16(const std::uint8_t* tile_row, const std::uint8_t* srow, int gidx,
                                                 std::uint32_t* dst, const std::uint32_t* lut) {
  const std::uint32_t* p = reinterpret_cast<const std::uint32_t*>(tile_row);
  if constexpr (WT == kTypeFp8) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      dst[2 * q] = e4m3x2_f16(std::uint16_t(p[q] & 0xffffu));
      dst[2 * q + 1] = e4m3x2_f16(std::uint16_t(p[q] >> 16));
    }
  } else if constexpr (WT == kTypeNvfp4) {
    const __half2 sb = __float2half2_rn(bd::e4m3_decode(srow[gidx]));
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      std::uint32_t dec[4];
      bd::deq4w(p[q], lut, dec);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&dec[b]), sb);
        dst[4 * q + b] = *reinterpret_cast<const std::uint32_t*>(&v);
      }
    }
  } else {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float2 v = bd::bfloats(p[q]);
      const __half2 h = __floats2half2_rn(v.x, v.y);
      dst[q] = *reinterpret_cast<const std::uint32_t*>(&h);
    }
  }
}

// 16 floats of an activation row, or zeros for a row the tile does not have.
__device__ __forceinline__ void x16_f32(const float* src, float* dst) {
  if (src) {
    if ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0) {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        *reinterpret_cast<float4*>(dst + 4 * q) = *reinterpret_cast<const float4*>(src + 4 * q);
      return;
    }
#pragma unroll
    for (int q = 0; q < 16; ++q) dst[q] = src[q];
    return;
  }
#pragma unroll
  for (int q = 0; q < 16; ++q) dst[q] = 0.0f;
}

__device__ __forceinline__ void x16_f16(const float* src, std::uint32_t* dst) {
  float v[16];
  x16_f32(src, v);
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const __half2 h = __floats2half2_rn(v[2 * q], v[2 * q + 1]);
    dst[q] = *reinterpret_cast<const std::uint32_t*>(&h);
  }
}

// ---- native NVFP4 tensor-core path -------------------------------------------------------------------------
//
// mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 multiplies e2m1 operands with one ue4m3
// scale per 16 K columns, so neither side needs a decode or an expansion: the checkpoint's weight row is
// already [K/2] bytes (byte i = columns 2i, 2i+1) with a [K/16] ue4m3 scale row beside it, and the activation
// side is quantized into the same two arrays. The instruction reads eight consecutive K values of one row as
// one 32-bit register, which is four consecutive bytes of that packing, and it reads the four bytes of a scale
// register as the four consecutive 16-column groups. So a row of the staged tile is a verbatim copy of a
// weight row and its scale row.
//
// Fragments (PTX 9.7.16.5.11, M = token, N = output row, g = lane >> 2, t = lane & 3):
//   A a0 = row g cols t*8+0..7, a1 = row g+8, a2 = row g cols t*8+32.., a3 = row g+8 cols t*8+32..
//   B b0 = row g cols t*8+0..7, b1 = cols t*8+32..  (the weight row is the N row, K contiguous)
//   scale-A: of a quad, lane t=0 carries row g and lane t=1 row g+8; scale-B: lane t=0 carries row g.
//   D is the same 16-token x 8-row fragment as m16n8k16, so the epilogue is shared with the fp16 form.
//
// The instruction is sm_100a/sm_120a only (PTX block_scale). Off those targets the kernel still compiles but
// accumulates nothing; `prefill_gemm` rejects the mode off sm_120 before any launch.
#if defined(__CUDA_ARCH__) &&                                                                            \
    (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM101_ALL) ||                        \
     defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL) ||                        \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) ||                        \
     (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000))
#define OBLINFER_PREFILL_FP4 1
#else
#define OBLINFER_PREFILL_FP4 0
#endif

// One packed e2m1 byte: column 2i in the low nibble, column 2i+1 in the high nibble.
__device__ __forceinline__ std::uint32_t e2m1x2_byte(float lo, float hi) {
#if OBLINFER_PREFILL_FP4
  std::uint16_t r;
  asm("{ .reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\nmov.b16 %0, {t, 0}; }"
      : "=h"(r)
      : "f"(hi), "f"(lo));
  return r & 0xffu;
#else
  // Scalar round to the eight e2m1 magnitudes for targets without the instruction.
  auto code = [](float v) -> std::uint32_t {
    const float a = fabsf(v);
    const std::uint32_t m = a < 0.25f ? 0u : a < 0.75f ? 1u : a < 1.25f ? 2u : a < 1.75f ? 3u
                            : a < 2.5f  ? 4u : a < 3.5f ? 5u : a < 5.0f ? 6u : 7u;
    return (v < 0.0f ? 8u : 0u) | m;
  };
  return code(lo) | (code(hi) << 4);
#endif
}

// One ue4m3 code for a positive value, round to nearest, saturating at 448.
__device__ __forceinline__ std::uint8_t e4m3_byte(float v) {
  std::uint16_t r;
  asm("{ .reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, %1, %2;\nmov.b16 %0, t; }"
      : "=h"(r)
      : "f"(0.0f), "f"(v));
  return std::uint8_t(r & 0xffu);
}

// ue4m3 code of a 16-column group's block scale. e2m1 tops out at 6, so the scale is amax/6; when the nearest
// code rounds below that, the next code is taken so the group's largest value does not saturate.
__device__ __forceinline__ std::uint8_t fp4_block_scale(float amax) {
  if (!(amax > 0.0f)) return 0;  // also catches NaN
  amax = fminf(amax, 2688.0f);   // 448 * 6, the largest scale that keeps every level representable
  std::uint8_t code = e4m3_byte(amax * (1.0f / 6.0f));
  if (code > 0x7eu) code = 0x7eu;
  if (code < 0x7eu && bd::e4m3_decode(code) * 6.0f < amax) ++code;
  return code;
}

// 16 activation columns of one token as eight packed e2m1 bytes plus the group's ue4m3 scale, in the checkpoint
// packing. `inv_input` is 1/input_scale: the group scale is chosen on the normalized value and the caller
// multiplies the per-tensor scale back into the output, which is the W4A4 contract of this checkpoint.
__device__ __forceinline__ void x16_fp4(const float* src, float inv_input, std::uint32_t* dst,
                                        std::uint8_t* scale_out) {
  float v[16];
  if (src) {
#pragma unroll
    for (int q = 0; q < 16; ++q) v[q] = src[q] * inv_input;
  } else {
#pragma unroll
    for (int q = 0; q < 16; ++q) v[q] = 0.0f;
  }
  float amax = 0.0f;
#pragma unroll
  for (int q = 0; q < 16; ++q) amax = fmaxf(amax, fabsf(v[q]));
  const std::uint8_t code = fp4_block_scale(amax);
  const float s = bd::e4m3_decode(code);
  const float inv_s = s > 0.0f ? 1.0f / s : 0.0f;
#pragma unroll
  for (int q = 0; q < 16; ++q) v[q] *= inv_s;
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    std::uint32_t word = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b)
      word |= e2m1x2_byte(v[8 * w + 2 * b], v[8 * w + 2 * b + 1]) << (8 * b);
    dst[w] = word;
  }
  *scale_out = code;
}

// D += A * B for one k64 step; `a` and `b` are the four A and two B data registers, `sa`/`sb` the packed scale
// words. The selector pair is {0, 0} for both operands: scale_vec::4X fixes byte-id at 0 and thread-id at 0.
__device__ __forceinline__ void mma_fp4(float* d, const std::uint32_t* a, const std::uint32_t* b, std::uint32_t sa,
                                        std::uint32_t sb) {
#if OBLINFER_PREFILL_FP4
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
#else
  (void)d;
  (void)a;
  (void)b;
  (void)sa;
  (void)sb;
#endif
}

// ---- native e4m3 tensor-core path --------------------------------------------------------------------------
//
// mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (SASS QMMA.16832.F32.E4M3.E4M3) is the FP8 sibling of the
// fp16 m16n8k16 instruction: same four fp32 accumulators, same D fragment, twice the K depth per instruction,
// and on sm_120a it measures exactly 2.0x the fp16 rate at the opcode (102 -> 204 TFLOP/s, /tmp/fp8mma_probe,
// 2026-12-03). It needs e4m3 on BOTH sides, so the weight row is staged verbatim (no expansion to half, half the
// shared traffic of the fp16 form) and the activation row is quantized to e4m3, which is the class's own loss.
//
// Fragments (PTX kind::f8f6f4, M = token, N = output row, g = lane >> 2, t = lane & 3):
//   A a0 = row g cols 4t..4t+3, a1 = row g+8 same, a2 = row g cols 16+4t.., a3 = row g+8 cols 16+4t..
//   B b0 = col g (the output row) rows 4t..4t+3, b1 = col g rows 16+4t..   (K contiguous, as in the fp16 form)
//   D is the m16n8k16 fragment, so the epilogue is shared with the fp16 form.
//
// e4m3 is a floating format: multiplying the operand by a power of two costs no precision and buys range. The
// tensor scale below lifts a typical activation into the middle of the code space while keeping the largest one
// measured on the real pack inside the 448 the format saturates at; the epilogue divides it back out exactly.
// Measured (parity test, layer 0 over 512 real positions, 2026-12-03): max|x| = 20.3 on the `in_proj_qkv`
// rows, none over 448, so 4.0 leaves 5.6x of range headroom and a 1.2e-4 underflow floor. The `fp8 plane`
// line of `kernels_qwen35moe_prefill_gemm` is that readout, along with the plane's 16-byte alignment.
constexpr float kFp8ActScale = 4.0f;

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}

// 16 floats of one activation row, scaled and quantized into 16 e4m3 bytes (column order ascending).
__device__ __forceinline__ void x16_e4m3(const float* src, std::uint8_t* dst) {
  float v[16];
  x16_f32(src, v);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    std::uint16_t lo, hi;
    asm("{ .reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, %1, %2;\nmov.b16 %0, t; }"
        : "=h"(lo)
        : "f"(v[4 * q + 1] * kFp8ActScale), "f"(v[4 * q] * kFp8ActScale));
    asm("{ .reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, %1, %2;\nmov.b16 %0, t; }"
        : "=h"(hi)
        : "f"(v[4 * q + 3] * kFp8ActScale), "f"(v[4 * q + 2] * kFp8ActScale));
    *reinterpret_cast<std::uint32_t*>(dst + 4 * q) = std::uint32_t(lo) | (std::uint32_t(hi) << 16);
  }
}

// D += A * B for one k32 step; `a` and `b` are the four A and two B data registers.
__device__ __forceinline__ void mma_e4m3(float* d, const std::uint32_t* a, const std::uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
               "{%8, %9}, {%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---- the block --------------------------------------------------------------------------------------------

// One NT-row x MT-token block over `k` columns starting at the caller's column offset within a row of `k_total`
// columns. `w`/`s` point at the tile's first weight row (the caller has already applied the expert base, the
// projection offset and the split's column offset), `n0` is the tile's first output row within the projection,
// and `k_total` is the full row width whose stride the weight and scale rows keep (0 means `k`, the unsplit
// case).
//
// KT is the K columns staged per pass. CP > 0 runs the cp.async ring: CP compressed stages of the weight tile
// are in flight and the stage the tile is expanded from is awaited one tile behind, so the global latency of
// the weights sits behind the expansion and the inner product. CP = 0 keeps the synchronous staging, which
// copies the packed words to registers and expands them before the tile runs (the dense path's default). PFD =
// 1 is the register prefetch of the synchronous path. ABL disables one stage for the ablation bench. WIDE
// selects the wide warp mapping (GeomWide) instead of the row-depth one (Geom). FP4 replaces the fp16
// tensor-core inner loop with the native NVFP4 block-scaled one (MMA must be set and the weight type NVFP4);
// `act_scale` is the checkpoint's per-tensor activation scale, applied by the quantizer and multiplied back
// into the output, and is 1 for every other form. FP8 runs the native e4m3 m16n8k32 form (MMA set, weight type
// FP8): the staged weight row is the checkpoint's bytes verbatim and the activation row is quantized to e4m3 at
// the fixed tensor scale kFp8ActScale, which the epilogue divides back out.
template <int WT, int MT, bool MMA, typename Rows, int KT = kKT, int ABL = 0, int PFD = 0, int NT = kNT,
          bool WIDE = false, bool FP4 = false, int CP = 0, bool FP8 = false>
__device__ __forceinline__ void tile_gemm(char* smem, const std::uint8_t* w, const std::uint8_t* s, float scale,
                                          int n_rows, int k, int n0, const Rows& rows,
                                          const std::uint32_t* lut, float act_scale = 1.0f, int k_total = 0) {
  static_assert(!FP4 || (MMA && WT == kTypeNvfp4), "the fp4 form needs an mma block over NVFP4 weights");
  static_assert(!FP8 || (MMA && WT == kTypeFp8 && !FP4), "the e4m3 form needs an mma block over FP8 weights");
  constexpr int kPitchT = KT + 4;
  constexpr int kPitchHT = KT + 8;
  constexpr int kGroups = KT / 16;
  constexpr int kWPerThread = (NT * kGroups + kThreads - 1) / kThreads;
  constexpr int kXPerThread = (MT * kGroups + kThreads - 1) / kThreads;
  constexpr int kRowsPerWarp = NT / (kThreads / 32);
  const int nrows_tile = min(NT, n_rows - n0);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int wrow_bytes = weight_row_bytes(WT, k_total > 0 ? k_total : k);
  const int srow_bytes = (k_total > 0 ? k_total : k) / 16;

  if constexpr (!MMA) {
    constexpr int kRPL = WIDE ? GeomWide<MT, kRowsPerWarp>::kRowsPerLane : Geom<MT, kRowsPerWarp>::kRowsPerLane;
    constexpr int kTPL = WIDE ? GeomWide<MT, kRowsPerWarp>::kTokensPerLane : Geom<MT, kRowsPerWarp>::kTokensPerLane;
    constexpr int kPitchW = KT / 2 + 4;  // two columns per u32 word of the two-byte weight tile
    constexpr int kTileWB = weight_row_bytes(WT, KT);
    constexpr int kRawPitch = ((kTileWB + 15) / 16) * 16 + 16;
    constexpr int kChunksPerRow = kTileWB / 8;
    constexpr int kChunks = NT * kChunksPerRow;
    static_assert(CP >= 0 && CP <= 8, "cp.async ring depth");
    static_assert(KT % 16 == 0, "the staging unit is a 16-column group");
    std::uint32_t* const ws = reinterpret_cast<std::uint32_t*>(smem);
    float* const xs = reinterpret_cast<float*>(smem + NT * kPitchW * 4);
    // Compressed stages of the cp.async ring, behind the two tiles. Each stage holds the K tile's packed weight
    // bytes verbatim, so a stage is KT/2 bytes per e2m1 row (KT for e4m3, 2KT for bf16).
    std::uint8_t* const raw = reinterpret_cast<std::uint8_t*>(smem) + NT * kPitchW * 4 + MT * kPitchT * 4;
    // Legacy: lanes split tokens, the warp owns RPW rows and a lane kRPL of them. Wide: lanes split into row
    // groups and token groups, so the warp owns kRowsPerWarp rows and a lane kRPL rows by kTPL tokens.
    constexpr int kRowGroups = WIDE ? GeomWide<MT, kRowsPerWarp>::kRowGroups : Geom<MT, kRowsPerWarp>::kRowGroups;
    const int row_group = lane % kRowGroups;
    const int tok_group = lane / kRowGroups;
    const int r0 = warp * kRowsPerWarp + row_group * kRPL;
    // A lane's j-th token is t0 + j; token groups are contiguous either mapping, so the tile's stores stay in
    // row order.
    const int t0 = tok_group * kTPL;
    float acc[kRPL][kTPL];
#pragma unroll
    for (int r = 0; r < kRPL; ++r)
#pragma unroll
      for (int j = 0; j < kTPL; ++j) acc[r][j] = 0.0f;

    // Compression state of this thread's staging tasks, held between the load and the store. PFD slots form
    // the prefetch ring; slot 0 is the only one when the pipeline is off.
    Raw16<WT> wraw[PFD > 0 ? PFD : 1][kWPerThread];
    float xraw[kXPerThread][16];

    auto wload = [&](int k0, int slot) {
      if constexpr (!(ABL & kAblNoWeight)) {
#pragma unroll
        for (int i = 0; i < kWPerThread; ++i) {
          const int task = int(threadIdx.x) + i * kThreads;
          const int gr = task / kGroups, gc = (task % kGroups) * 16;
          if (gr < nrows_tile) {
            const std::uint8_t* srow = s ? s + std::size_t(n0 + gr) * srow_bytes : nullptr;
            raw16_load<WT>(w + std::size_t(n0 + gr) * wrow_bytes, srow, k0 + gc, &wraw[slot][i]);
          }
        }
      }
    };
    auto wstore = [&](int slot) {
      if constexpr (!(ABL & kAblNoWeight)) {
#pragma unroll
        for (int i = 0; i < kWPerThread; ++i) {
          const int task = int(threadIdx.x) + i * kThreads;
          const int gr = task / kGroups, gc = (task % kGroups) * 16;
          std::uint32_t* const dst = ws + gr * kPitchW + gc / 2;
          if (gr < nrows_tile) {
            if constexpr (ABL & kAblRawWeight) {
#pragma unroll
              for (int q = 0; q < 8; ++q) dst[q] = wraw[slot][i].w[q % Raw16<WT>::kWords];
            } else {
              raw16_store16<WT>(wraw[slot][i], dst, lut);
            }
          } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) dst[q] = 0u;
          }
        }
      }
    };
    // cp.async staging: the tile's packed bytes go straight to shared with no register copy, one 16-byte chunk
    // per thread per step. `stage` picks the ring slot; the decode pass below is a shared-only pass.
    auto cp_issue = [&](int k0, int stage) {
      if constexpr (!(ABL & kAblNoWeight)) {
        const std::uint8_t* const base = w + std::size_t(n0) * wrow_bytes + weight_col_byte(WT, k0);
        std::uint8_t* const dstbase = raw + std::size_t(stage) * NT * kRawPitch;
        for (int i = int(threadIdx.x); i < kChunks; i += kThreads) {
          const int gr = i / kChunksPerRow, off = (i % kChunksPerRow) * 8;
          if (gr < nrows_tile)
            cp_async8(dstbase + gr * kRawPitch + off, base + std::size_t(gr) * wrow_bytes + off);
        }
      }
      cp_async_commit();
    };
    auto wdecode = [&](int k0, int stage) {
      if constexpr (!(ABL & (kAblNoWeight | kAblRawWeight))) {
#pragma unroll
        for (int i = 0; i < kWPerThread; ++i) {
          const int task = int(threadIdx.x) + i * kThreads;
          const int gr = task / kGroups, gc = (task % kGroups) * 16;
          std::uint32_t* const dst = ws + gr * kPitchW + gc / 2;
          if (gr < nrows_tile) {
            const std::uint8_t* const rr =
                raw + std::size_t(stage) * NT * kRawPitch + gr * kRawPitch + weight_col_byte(WT, gc);
            const std::uint8_t* const sr = s ? s + std::size_t(n0 + gr) * srow_bytes : nullptr;
            raw_decode16<WT>(rr, sr, (k0 + gc) / 16, dst, lut);
          } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) dst[q] = 0u;
          }
        }
      }
    };
    auto xload = [&](int k0) {
      if constexpr (!(ABL & kAblNoAct)) {
#pragma unroll
        for (int i = 0; i < kXPerThread; ++i) {
          const int task = int(threadIdx.x) + i * kThreads;
          if (task < MT * kGroups) {
            const int gr = task / kGroups, gc = (task % kGroups) * 16;
            const float* src = rows.in(gr);
            x16_f32(src ? src + k0 + gc : nullptr, xraw[i]);
          }
        }
      }
    };
    auto xstore = [&]() {
      if constexpr (!(ABL & kAblNoAct)) {
#pragma unroll
        for (int i = 0; i < kXPerThread; ++i) {
          const int task = int(threadIdx.x) + i * kThreads;
          if (task < MT * kGroups) {
            const int gr = task / kGroups, gc = (task % kGroups) * 16;
#pragma unroll
            for (int q = 0; q < 16; ++q) xs[gr * kPitchT + gc + q] = xraw[i][q];
          }
        }
      }
    };
    // A lane's j-th token is t0 + j: token groups are contiguous under both mappings.
    constexpr int kTokStep = 1;
    auto compute = [&]() {
      if constexpr (!(ABL & kAblNoCompute)) {
        for (int c = 0; c < KT; c += 8) {
          float av[kTPL][8];
#pragma unroll
          for (int j = 0; j < kTPL; ++j) {
            const float* const xp = xs + (t0 + kTokStep * j) * kPitchT + c;
            const float4 a0 = *reinterpret_cast<const float4*>(xp);
            const float4 a1 = *reinterpret_cast<const float4*>(xp + 4);
            av[j][0] = a0.x;
            av[j][1] = a0.y;
            av[j][2] = a0.z;
            av[j][3] = a0.w;
            av[j][4] = a1.x;
            av[j][5] = a1.y;
            av[j][6] = a1.z;
            av[j][7] = a1.w;
          }
#pragma unroll
          for (int r = 0; r < kRPL; ++r) {
            const uint4 wv = *reinterpret_cast<const uint4*>(ws + (r0 + r) * kPitchW + c / 2);
            float w[8];
            if constexpr (WT == kTypeBf16) {
              const float2 f0 = bd::bfloats(wv.x), f1 = bd::bfloats(wv.y);
              const float2 f2 = bd::bfloats(wv.z), f3 = bd::bfloats(wv.w);
              w[0] = f0.x; w[1] = f0.y; w[2] = f1.x; w[3] = f1.y;
              w[4] = f2.x; w[5] = f2.y; w[6] = f3.x; w[7] = f3.y;
            } else {
              const float2 f0 = bd::halves(wv.x), f1 = bd::halves(wv.y);
              const float2 f2 = bd::halves(wv.z), f3 = bd::halves(wv.w);
              w[0] = f0.x; w[1] = f0.y; w[2] = f1.x; w[3] = f1.y;
              w[4] = f2.x; w[5] = f2.y; w[6] = f3.x; w[7] = f3.y;
            }
#pragma unroll
            for (int j = 0; j < kTPL; ++j) {
              // Two four-column chains per step, which is the same left-to-right fp32 reduction order the
              // four-column tile produced: the two-byte staging changes the representation, not the arithmetic.
              acc[r][j] += w[0] * av[j][0] + w[1] * av[j][1] + w[2] * av[j][2] + w[3] * av[j][3];
              acc[r][j] += w[4] * av[j][4] + w[5] * av[j][5] + w[6] * av[j][6] + w[7] * av[j][7];
            }
          }
        }
      } else {
        // Keep both staged tiles live so the ablation measures the staging it asked for.
        acc[0][0] += reinterpret_cast<float*>(ws)[int(threadIdx.x)] + xs[int(threadIdx.x)];
      }
    };

    if constexpr (CP > 0) {
      // CP-deep ring: CP-1 tiles of packed weight bytes are in flight while the current tile decodes and computes.
      // The tile's cp.async group is awaited just before its decode; the activation loads issue ahead of the wait
      // so their latency overlaps the weight copy. At the tail fewer groups are outstanding, so the wait falls
      // back to wait-all for those iterations.
      static_assert(CP >= 2, "the ring needs a stage being filled and one being decoded");
      const int ntiles = (k + KT - 1) / KT;
      for (int t = 0; t < CP - 1 && t < ntiles; ++t) cp_issue(t * KT, t % CP);
      for (int i = 0; i < ntiles; ++i) {
        const int stage = i % CP;
        xload(i * KT);
        if (ntiles - 1 - i >= CP - 2) {
          cp_async_wait<CP - 2>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();
        wdecode(i * KT, stage);
        xstore();
        __syncthreads();
        const int nxt = i + CP - 1;
        if (nxt < ntiles) cp_issue(nxt * KT, nxt % CP);
        compute();
        __syncthreads();
      }
    } else if constexpr (PFD == 0) {
      for (int k0 = 0; k0 < k; k0 += KT) {
        wload(k0, 0);
        xload(k0);
        wstore(0);
        xstore();
        __syncthreads();
        compute();
        __syncthreads();
      }
    } else {
      // One tile of words in flight: the next tile's global loads issue before the inner product and are
      // decoded after it, so their latency sits behind arithmetic. A deeper ring needs a compile-time slot per
      // stage and measured slower than this single slot (the runtime index spills the words to local memory).
      static_assert(PFD == 1, "one-tile prefetch");
      const int ntiles = (k + KT - 1) / KT;
      wload(0, 0);
      xload(0);
      wstore(0);
      xstore();
      __syncthreads();
      for (int i = 0; i < ntiles; ++i) {
        const bool more = i + 1 < ntiles;
        if (more) {
          wload((i + 1) * KT, 0);
          xload((i + 1) * KT);
        }
        compute();
        __syncthreads();
        if (more) {
          wstore(0);
          xstore();
          __syncthreads();
        }
      }
    }

#pragma unroll
    for (int j = 0; j < kTPL; ++j) {
      const int token = t0 + kTokStep * j;
      float* const yo = rows.out(token);
      if (!yo) continue;
      const float wgt = rows.weight(token) * scale;
      const int nend = min(kRPL, nrows_tile - r0);
      for (int r = 0; r < nend; ++r) yo[n0 + r0 + r] = acc[r][j] * wgt;
    }
  } else if constexpr (FP8) {
    // Native e4m3 tensor cores over the FP8 weight tile: the staged row is a verbatim copy of the checkpoint's
    // bytes (no decode, no expansion to half), the activation row is quantized to e4m3, and one m16n8k32 step
    // covers 32 K columns at twice the fp16 instruction rate. D is the m16n8k16 fragment, so the epilogue is
    // the fp16 form's with the activation scale divided back out.
    //
    // CP > 0 is the ring: it copies 16 bytes at a time, so the plane base must be 16-byte aligned, which the
    // expert-parallel placement now gives its dense slots (placement.cpp, kDenseSlotAlign). The launcher passes
    // CP = 0 for a base it cannot prove aligned, and that form stages the same tile with 4-byte loads.
    constexpr int kSlices = MT / 16;
    constexpr int kRowSlices = kRowsPerWarp / 8;
    static_assert(MT % 16 == 0 && kRowsPerWarp % 8 == 0, "the e4m3 path tiles whole 16x8 fragments");
    static_assert(KT % 32 == 0, "one mma consumes 32 K columns");
    constexpr int kQP = KT + 16;  // bytes per staged row: 16-byte staging stores, and a row's four fragment
                                  // words of eight consecutive rows land on thirty-two distinct banks
    constexpr int kStages = CP > 0 ? CP : 1;
    constexpr int kChunksPerRow = KT / 16;
    constexpr int kChunks = NT * kChunksPerRow;
    std::uint8_t* const wq = reinterpret_cast<std::uint8_t*>(smem);
    std::uint8_t* const xq = wq + kStages * NT * kQP;
    const int g = lane >> 2, t = lane & 3;
    const int row_base = warp * kRowsPerWarp;
    const float out_scale = scale / kFp8ActScale;
    (void)lut;
    (void)act_scale;
    (void)s;
    (void)srow_bytes;
    float d[kRowSlices][kSlices][4];
#pragma unroll
    for (int rs = 0; rs < kRowSlices; ++rs)
#pragma unroll
      for (int sl = 0; sl < kSlices; ++sl)
#pragma unroll
        for (int q = 0; q < 4; ++q) d[rs][sl][q] = 0.0f;

    auto xstage = [&](int k0) {
      if constexpr (ABL & kAblNoAct) return;
      for (int task = threadIdx.x; task < MT * kGroups; task += kThreads) {
        const int gr = task / kGroups, gc = (task % kGroups) * 16;
        const float* src = rows.in(gr);
        x16_e4m3(src ? src + k0 + gc : nullptr, xq + gr * kQP + gc);
      }
    };
    auto cp_issue = [&](int k0, int stage) {
      const std::uint8_t* const base = w + std::size_t(n0) * wrow_bytes + weight_col_byte(WT, k0);
      std::uint8_t* const dstbase = wq + std::size_t(stage) * NT * kQP;
      for (int i = int(threadIdx.x); i < kChunks; i += kThreads) {
        const int gr = i / kChunksPerRow, off = (i % kChunksPerRow) * 16;
        if (gr < nrows_tile) cp_async16(dstbase + gr * kQP + off, base + std::size_t(gr) * wrow_bytes + off);
      }
      cp_async_commit();
    };
    // The unaligned form: the same tile copied through registers 4 bytes at a time (`ld32` needs no alignment),
    // with no stage in flight.
    auto wstage = [&](int k0) {
      if constexpr (ABL & (kAblNoWeight | kAblRawWeight)) return;
      for (int task = threadIdx.x; task < NT * kGroups; task += kThreads) {
        const int gr = task / kGroups, gc = (task % kGroups) * 16;
        std::uint8_t* const dst = wq + gr * kQP + gc;
        if (gr < nrows_tile) {
          const std::uint8_t* const src = w + std::size_t(n0 + gr) * wrow_bytes + k0 + gc;
          uint4 v;
          std::uint32_t* const raw = reinterpret_cast<std::uint32_t*>(&v);
#pragma unroll
          for (int q = 0; q < 4; ++q) raw[q] = ld32(src + 4 * q);
          *reinterpret_cast<uint4*>(dst) = v;
        } else {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };
    auto mma_step = [&](int stage) {
      const std::uint8_t* const wt = wq + std::size_t(stage) * NT * kQP;
      for (int kk = 0; kk < KT; kk += 32) {
        std::uint32_t b[kRowSlices][2];
#pragma unroll
        for (int rs = 0; rs < kRowSlices; ++rs) {
          const std::uint8_t* const brow = wt + (row_base + rs * 8 + g) * kQP + kk + 4 * t;
          b[rs][0] = *reinterpret_cast<const std::uint32_t*>(brow);
          b[rs][1] = *reinterpret_cast<const std::uint32_t*>(brow + 16);
        }
#pragma unroll
        for (int sl = 0; sl < kSlices; ++sl) {
          const int m0s = sl * 16;
          const std::uint8_t* const lo = xq + (m0s + g) * kQP + kk + 4 * t;
          const std::uint8_t* const hi = xq + (m0s + g + 8) * kQP + kk + 4 * t;
          const std::uint32_t a[4] = {*reinterpret_cast<const std::uint32_t*>(lo),
                                      *reinterpret_cast<const std::uint32_t*>(hi),
                                      *reinterpret_cast<const std::uint32_t*>(lo + 16),
                                      *reinterpret_cast<const std::uint32_t*>(hi + 16)};
#pragma unroll
          for (int rs = 0; rs < kRowSlices; ++rs) mma_e4m3(d[rs][sl], a, b[rs]);
        }
      }
    };

    if constexpr (CP > 0) {
      static_assert(CP >= 2, "the ring needs a stage being filled and one being consumed");
      (void)wstage;  // the ring copies, so nothing stages through registers
      const int ntiles = (k + KT - 1) / KT;
      for (int tt = 0; tt < CP - 1 && tt < ntiles; ++tt) cp_issue(tt * KT, tt % CP);
      for (int i = 0; i < ntiles; ++i) {
        const int stage = i % CP;
        xstage(i * KT);
        if (ntiles - 1 - i >= CP - 2) {
          cp_async_wait<CP - 2>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();
        const int nxt = i + CP - 1;
        if (nxt < ntiles) cp_issue(nxt * KT, nxt % CP);
        mma_step(stage);
        __syncthreads();
      }
    } else {
      (void)cp_issue;  // no stage is 16-byte safe to copy asynchronously
      for (int k0 = 0; k0 < k; k0 += KT) {
        wstage(k0);
        xstage(k0);
        __syncthreads();
        mma_step(0);
        __syncthreads();
      }
    }

#pragma unroll
    for (int rs = 0; rs < kRowSlices; ++rs) {
      const int r_out = n0 + row_base + rs * 8 + 2 * t;
#pragma unroll
      for (int sl = 0; sl < kSlices; ++sl) {
        const int token = sl * 16 + g;
        if (float* const yo = token < MT ? rows.out(token) : nullptr) {
          const float wgt = rows.weight(token) * out_scale;
          // The FP8 expert dialect's per-row scale; 1.0f for every other user of this branch, and the
          // multiply by an exact 1.0f leaves the dense arm's bits untouched.
          if (r_out < n_rows) yo[r_out] = d[rs][sl][0] * wgt * rows.row_scale(r_out);
          if (r_out + 1 < n_rows) yo[r_out + 1] = d[rs][sl][1] * wgt * rows.row_scale(r_out + 1);
        }
        const int token_hi = sl * 16 + g + 8;
        if (float* const yh = token_hi < MT ? rows.out(token_hi) : nullptr) {
          const float wgt = rows.weight(token_hi) * out_scale;
          if (r_out < n_rows) yh[r_out] = d[rs][sl][2] * wgt * rows.row_scale(r_out);
          if (r_out + 1 < n_rows) yh[r_out + 1] = d[rs][sl][3] * wgt * rows.row_scale(r_out + 1);
        }
      }
    }
  } else if constexpr (!FP4) {
    // mma.sync.m16n8k16: m is the token, n the output row. A warp keeps its kRowsPerWarp rows as 8-row C
    // fragments and walks the tile's tokens in 16-row fragments; the fragments of one k step share the A
    // registers, so a warp issues kRowSlices x MT/16 independent mma per k16 step.
    constexpr int kSlices = MT / 16;
    constexpr int kRowSlices = kRowsPerWarp / 8;
    static_assert(NT % (kThreads / 32) == 0 && kRowsPerWarp % 8 == 0, "the mma path tiles whole 8-row fragments");
    constexpr int kTileWB = weight_row_bytes(WT, KT);
    constexpr int kRawPitch = ((kTileWB + 15) / 16) * 16 + 16;
    constexpr int kChunksPerRow = kTileWB / 8;
    constexpr int kChunks = NT * kChunksPerRow;
    std::uint32_t* const wsh = reinterpret_cast<std::uint32_t*>(smem);
    __half* const xsh = reinterpret_cast<__half*>(smem + NT * (kPitchHT / 2) * 4);
    std::uint8_t* const raw = reinterpret_cast<std::uint8_t*>(xsh) + MT * kPitchHT * 2;
    const int g = lane >> 2, t = lane & 3;
    const int row_base = warp * kRowsPerWarp;
    float d[kRowSlices][kSlices][4];
#pragma unroll
    for (int rs = 0; rs < kRowSlices; ++rs)
#pragma unroll
      for (int sl = 0; sl < kSlices; ++sl)
#pragma unroll
        for (int q = 0; q < 4; ++q) d[rs][sl][q] = 0.0f;

    auto xstage = [&](int k0) {
      for (int task = threadIdx.x; task < MT * kGroups; task += kThreads) {
        const int gr = task / kGroups, gc = (task % kGroups) * 16;
        const float* src = rows.in(gr);
        x16_f16(src ? src + k0 + gc : nullptr, reinterpret_cast<std::uint32_t*>(xsh + gr * kPitchHT + gc));
      }
    };
    auto wstage = [&](int k0) {
      for (int task = threadIdx.x; task < NT * kGroups; task += kThreads) {
        const int gr = task / kGroups, gc = (task % kGroups) * 16;
        if (gr < nrows_tile) {
          const std::uint8_t* srow = s ? s + std::size_t(n0 + gr) * srow_bytes : nullptr;
          w16_f16<WT>(w + std::size_t(n0 + gr) * wrow_bytes, srow, k0 + gc,
                      wsh + gr * (kPitchHT / 2) + gc / 2, lut);
        } else {
#pragma unroll
          for (int q = 0; q < 8; ++q) wsh[gr * (kPitchHT / 2) + gc / 2 + q] = 0u;
        }
      }
    };
    auto cp_issue = [&](int k0, int stage) {
      const std::uint8_t* const base = w + std::size_t(n0) * wrow_bytes + weight_col_byte(WT, k0);
      std::uint8_t* const dstbase = raw + std::size_t(stage) * NT * kRawPitch;
      for (int i = int(threadIdx.x); i < kChunks; i += kThreads) {
        const int gr = i / kChunksPerRow, off = (i % kChunksPerRow) * 8;
        if (gr < nrows_tile)
          cp_async8(dstbase + gr * kRawPitch + off, base + std::size_t(gr) * wrow_bytes + off);
      }
      cp_async_commit();
    };
    auto wdecode = [&](int k0, int stage) {
      for (int task = threadIdx.x; task < NT * kGroups; task += kThreads) {
        const int gr = task / kGroups, gc = (task % kGroups) * 16;
        std::uint32_t* const dst = wsh + gr * (kPitchHT / 2) + gc / 2;
        if (gr < nrows_tile) {
          const std::uint8_t* const rr =
              raw + std::size_t(stage) * NT * kRawPitch + gr * kRawPitch + weight_col_byte(WT, gc);
          const std::uint8_t* const sr = s ? s + std::size_t(n0 + gr) * srow_bytes : nullptr;
          raw_decode16_f16<WT>(rr, sr, (k0 + gc) / 16, dst, lut);
        } else {
#pragma unroll
          for (int q = 0; q < 8; ++q) dst[q] = 0u;
        }
      }
    };
    auto mma_step = [&]() {
      for (int kk = 0; kk < KT; kk += 16) {
        std::uint32_t b[kRowSlices][2];
#pragma unroll
        for (int rs = 0; rs < kRowSlices; ++rs) {
          b[rs][0] = wsh[(row_base + rs * 8 + g) * (kPitchHT / 2) + (kk + 2 * t) / 2];
          b[rs][1] = wsh[(row_base + rs * 8 + g) * (kPitchHT / 2) + (kk + 8 + 2 * t) / 2];
        }
#pragma unroll
        for (int sl = 0; sl < kSlices; ++sl) {
          const int m0s = sl * 16;
          const std::uint32_t a0 =
              *reinterpret_cast<const std::uint32_t*>(xsh + (m0s + g) * kPitchHT + kk + 2 * t);
          const std::uint32_t a1 =
              *reinterpret_cast<const std::uint32_t*>(xsh + (m0s + g + 8) * kPitchHT + kk + 2 * t);
          const std::uint32_t a2 =
              *reinterpret_cast<const std::uint32_t*>(xsh + (m0s + g) * kPitchHT + kk + 8 + 2 * t);
          const std::uint32_t a3 =
              *reinterpret_cast<const std::uint32_t*>(xsh + (m0s + g + 8) * kPitchHT + kk + 8 + 2 * t);
#pragma unroll
          for (int rs = 0; rs < kRowSlices; ++rs) {
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
                "{%8, %9}, {%0, %1, %2, %3};"
                : "+f"(d[rs][sl][0]), "+f"(d[rs][sl][1]), "+f"(d[rs][sl][2]), "+f"(d[rs][sl][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[rs][0]), "r"(b[rs][1]));
          }
        }
      }
    };

    if constexpr (CP > 0) {
      // The ring stages the next tile's compressed bytes while the current tile is decoded and multiplied: the
      // copy is issued right after the wait, so its latency sits behind the decode pass, not behind the mma.
      static_assert(CP >= 2, "the ring needs a stage being filled and one being decoded");
      const int ntiles = (k + KT - 1) / KT;
      for (int tt = 0; tt < CP - 1 && tt < ntiles; ++tt) cp_issue(tt * KT, tt % CP);
      for (int i = 0; i < ntiles; ++i) {
        const int stage = i % CP;
        xstage(i * KT);
        if (ntiles - 1 - i >= CP - 2) {
          cp_async_wait<CP - 2>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();
        wdecode(i * KT, stage);
        __syncthreads();
        const int nxt = i + CP - 1;
        if (nxt < ntiles) cp_issue(nxt * KT, nxt % CP);
        mma_step();
        __syncthreads();
      }
    } else {
      for (int k0 = 0; k0 < k; k0 += KT) {
        wstage(k0);
        xstage(k0);
        __syncthreads();
        mma_step();
        __syncthreads();
      }
    }

    // D is 16 tokens x 8 rows: a lane holds tokens {g, g+8} at rows {2t, 2t+1} of each 8-row fragment. Every row
    // is still stored once, by the same lane and in the same token order as the 64-row tile.
#pragma unroll
    for (int rs = 0; rs < kRowSlices; ++rs) {
      const int r_out = n0 + row_base + rs * 8 + 2 * t;
#pragma unroll
      for (int sl = 0; sl < kSlices; ++sl) {
        const int token = sl * 16 + g;
        if (float* const yo = token < MT ? rows.out(token) : nullptr) {
          const float wgt = rows.weight(token) * scale;
          if (r_out < n_rows) yo[r_out] = d[rs][sl][0] * wgt;
          if (r_out + 1 < n_rows) yo[r_out + 1] = d[rs][sl][1] * wgt;
        }
        const int token_hi = sl * 16 + g + 8;
        if (float* const yh = token_hi < MT ? rows.out(token_hi) : nullptr) {
          const float wgt = rows.weight(token_hi) * scale;
          if (r_out < n_rows) yh[r_out] = d[rs][sl][2] * wgt;
          if (r_out + 1 < n_rows) yh[r_out + 1] = d[rs][sl][3] * wgt;
        }
      }
    }
  } else {
    // Native NVFP4 block-scaled tensor cores: the weight side is a verbatim copy of the checkpoint's packed
    // row and scale row, the activation side is quantized into the same shape, and one m16n8k64 step covers
    // 64 K columns. D is the m16n8k16 fragment, so the epilogue is the same.
    constexpr int kSlices = MT / 16;
    constexpr int kRowSlices = kRowsPerWarp / 8;
    static_assert(NT % (kThreads / 32) == 0 && kRowsPerWarp % 8 == 0, "the fp4 path tiles whole 8-row fragments");
    static_assert(MT % 16 == 0, "the fp4 path walks tokens in 16-row fragments");
    static_assert(KT % 64 == 0, "one mma consumes 64 K columns");
    constexpr int kWQ = KT / 2 + 8;   // nibble bytes per staged weight row (8-aligned staging stores)
    constexpr int kXQ = KT / 2 + 8;   // nibble bytes per staged activation row
    constexpr int kWS = KT / 16;      // ue4m3 bytes per staged weight row
    constexpr int kXS = KT / 16;      // ue4m3 bytes per staged activation row
    constexpr int kStages = CP > 0 ? CP : 1;
    constexpr int kStageBytes = NT * kWQ + NT * kWS;
    constexpr int kWChunksPerRow = (KT / 2) / 8;
    constexpr int kWChunks = NT * kWChunksPerRow;
    constexpr int kSChunksPerRow = kWS / 8;
    constexpr int kSChunks = kSChunksPerRow > 0 ? NT * kSChunksPerRow : 0;
    std::uint8_t* const ring = reinterpret_cast<std::uint8_t*>(smem);
    std::uint8_t* const xq = ring + kStages * kStageBytes;
    std::uint8_t* const xs = xq + MT * kXQ;
    const int g = lane >> 2, t = lane & 3;
    const int row_base = warp * kRowsPerWarp;
    const bool scale_ok = act_scale > 0.0f && act_scale < 1e30f;
    const float inv_input = scale_ok ? 1.0f / act_scale : 1.0f;
    const float out_scale = scale * (scale_ok ? act_scale : 1.0f);
    (void)lut;
    float d[kRowSlices][kSlices][4];
#pragma unroll
    for (int rs = 0; rs < kRowSlices; ++rs)
#pragma unroll
      for (int sl = 0; sl < kSlices; ++sl)
#pragma unroll
        for (int q = 0; q < 4; ++q) d[rs][sl][q] = 0.0f;

    auto xstage = [&](int k0) {
      for (int task = threadIdx.x; task < MT * kGroups; task += kThreads) {
        const int gr = task / kGroups, gc = (task % kGroups) * 16;
        const float* src = rows.in(gr);
        x16_fp4(src ? src + k0 + gc : nullptr, inv_input,
                reinterpret_cast<std::uint32_t*>(xq + gr * kXQ + gc / 2), &xs[gr * kXS + gc / 16]);
      }
    };
    // The packed nibbles and their ue4m3 block scales are the weight tile, so cp.async copies them straight into
    // the stage the mma reads; there is no decode pass at all on this path.
    auto cp_issue = [&](int k0, int stage) {
      std::uint8_t* const wq = ring + std::size_t(stage) * kStageBytes;
      std::uint8_t* const ws = wq + NT * kWQ;
      const std::uint8_t* const wbase = w + std::size_t(n0) * wrow_bytes + weight_col_byte(kTypeNvfp4, k0);
      const std::uint8_t* const sbase = s + std::size_t(n0) * srow_bytes + k0 / 16;
      for (int i = int(threadIdx.x); i < kWChunks; i += kThreads) {
        const int gr = i / kWChunksPerRow, off = (i % kWChunksPerRow) * 8;
        if (gr < nrows_tile) cp_async8(wq + gr * kWQ + off, wbase + std::size_t(gr) * wrow_bytes + off);
      }
      if constexpr (kSChunksPerRow > 0) {
        for (int i = int(threadIdx.x); i < kSChunks; i += kThreads) {
          const int gr = i / kSChunksPerRow, off = (i % kSChunksPerRow) * 8;
          if (gr < nrows_tile) cp_async8(ws + gr * kWS + off, sbase + std::size_t(gr) * srow_bytes + off);
        }
      } else {
        for (int i = int(threadIdx.x); i < NT * kWS; i += kThreads) {
          const int gr = i / kWS, off = i % kWS;
          ws[gr * kWS + off] = gr < nrows_tile ? sbase[std::size_t(gr) * srow_bytes + off] : 0;
        }
      }
      cp_async_commit();
    };
    auto mma_step = [&](int stage) {
      const std::uint8_t* const wq = ring + std::size_t(stage) * kStageBytes;
      const std::uint8_t* const ws = wq + NT * kWQ;
      for (int kk = 0; kk < KT; kk += 64) {
        const int kb = kk / 2;   // first nibble byte of the k64 step inside a staged row
        const int sb = kk / 16;  // first of its four scale bytes
        std::uint32_t b[kRowSlices][2];
        std::uint32_t bscale[kRowSlices];
#pragma unroll
        for (int rs = 0; rs < kRowSlices; ++rs) {
          const std::uint8_t* const brow = wq + (row_base + rs * 8 + g) * kWQ + kb + t * 4;
          b[rs][0] = *reinterpret_cast<const std::uint32_t*>(brow);
          b[rs][1] = *reinterpret_cast<const std::uint32_t*>(brow + 16);
          bscale[rs] = *reinterpret_cast<const std::uint32_t*>(ws + (row_base + rs * 8 + g) * kWS + sb);
        }
#pragma unroll
        for (int sl = 0; sl < kSlices; ++sl) {
          const int m0s = sl * 16;
          const std::uint8_t* const lo = xq + (m0s + g) * kXQ + kb + t * 4;
          const std::uint8_t* const hi = xq + (m0s + g + 8) * kXQ + kb + t * 4;
          const std::uint32_t a[4] = {*reinterpret_cast<const std::uint32_t*>(lo),
                                      *reinterpret_cast<const std::uint32_t*>(hi),
                                      *reinterpret_cast<const std::uint32_t*>(lo + 16),
                                      *reinterpret_cast<const std::uint32_t*>(hi + 16)};
          const std::uint32_t ascale = *reinterpret_cast<const std::uint32_t*>(
              xs + ((t & 1) ? (m0s + g + 8) : (m0s + g)) * kXS + sb);
#pragma unroll
          for (int rs = 0; rs < kRowSlices; ++rs) mma_fp4(d[rs][sl], a, b[rs], ascale, bscale[rs]);
        }
      }
    };

    if constexpr (CP > 0) {
      static_assert(CP >= 2, "the ring needs a stage being filled and one being consumed");
      const int ntiles = (k + KT - 1) / KT;
      for (int tt = 0; tt < CP - 1 && tt < ntiles; ++tt) cp_issue(tt * KT, tt % CP);
      for (int i = 0; i < ntiles; ++i) {
        const int stage = i % CP;
        xstage(i * KT);
        if (ntiles - 1 - i >= CP - 2) {
          cp_async_wait<CP - 2>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();
        const int nxt = i + CP - 1;
        if (nxt < ntiles) cp_issue(nxt * KT, nxt % CP);
        mma_step(stage);
        __syncthreads();
      }
    } else {
      for (int k0 = 0; k0 < k; k0 += KT) {
        std::uint8_t* const wq = ring;
        std::uint8_t* const ws = wq + NT * kWQ;
        for (int task = threadIdx.x; task < NT * kGroups; task += kThreads) {
          const int gr = task / kGroups, gc = (task % kGroups) * 16;
          std::uint8_t* const dq = wq + gr * kWQ + gc / 2;
          if (gr < nrows_tile) {
            Raw16<kTypeNvfp4> r;
            const std::uint8_t* srow = s ? s + std::size_t(n0 + gr) * srow_bytes : nullptr;
            raw16_load<kTypeNvfp4>(w + std::size_t(n0 + gr) * wrow_bytes, srow, k0 + gc, &r);
            *reinterpret_cast<std::uint32_t*>(dq) = r.w[0];
            *reinterpret_cast<std::uint32_t*>(dq + 4) = r.w[1];
            ws[gr * kWS + gc / 16] = r.s;
          } else {
            *reinterpret_cast<std::uint32_t*>(dq) = 0u;
            *reinterpret_cast<std::uint32_t*>(dq + 4) = 0u;
            ws[gr * kWS + gc / 16] = 0u;
          }
        }
        xstage(k0);
        __syncthreads();
        mma_step(0);
        __syncthreads();
      }
    }

#pragma unroll
    for (int rs = 0; rs < kRowSlices; ++rs) {
      const int r_out = n0 + row_base + rs * 8 + 2 * t;
#pragma unroll
      for (int sl = 0; sl < kSlices; ++sl) {
        const int token = sl * 16 + g;
        if (float* const yo = token < MT ? rows.out(token) : nullptr) {
          const float wgt = rows.weight(token) * out_scale;
          if (r_out < n_rows) yo[r_out] = d[rs][sl][0] * wgt;
          if (r_out + 1 < n_rows) yo[r_out + 1] = d[rs][sl][1] * wgt;
        }
        const int token_hi = sl * 16 + g + 8;
        if (float* const yh = token_hi < MT ? rows.out(token_hi) : nullptr) {
          const float wgt = rows.weight(token_hi) * out_scale;
          if (r_out < n_rows) yh[r_out] = d[rs][sl][2] * wgt;
          if (r_out + 1 < n_rows) yh[r_out + 1] = d[rs][sl][3] * wgt;
        }
      }
    }
  }
}

}  // namespace oblinfer::arch::qwen35moe::kernels::prefill
