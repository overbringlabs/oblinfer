// The block body shared by the dense and the grouped prefill GEMMs: one launch block owns a 64-row output
// tile (kNT), a 64-column K tile (kKT) and MT token rows, stages the weight tile once per K tile into shared
// memory and runs every token of the tile against it. Both weight formats are dequantized on the way in, so
// the inner loop is a plain float4 dot for the FFMA form and a pair of half fragments for the mma form.
//
// Tile geometry, why it is 64 x 64:
//   * 64 output rows per block and 8 rows per warp means a warp reads a weight row once and every lane of it
//     keeps 8 accumulators per token, so a K column costs one broadcast LDS.128 per lane group and four FFMA
//     per row.
//   * 64 tokens per block is two tokens per lane. That halves the weight bytes staged per token against a
//     32-token tile and lifts the inner loop to 64 FFMA per 10 shared loads.
//   * A block that owns a whole 64 x 64 weight tile lets the launcher put the token blocks of one row tile
//     next to each other in blockIdx.x, so the weight tile is read from DRAM once and every other token block
//     hits L2.
//
// Shared pitch: kPitch = kKT + 4 floats. An LDS.128 of one tile row covers four banks per lane, and a lane's
// row offset is 68 floats, so eight lanes of one phase cover all 32 banks. kPitchH = kKT + 8 halves keeps the
// mma fragments on 32 distinct banks for the same reason.
//
// The row mapping is a parameter (Rows below) so the same body serves a dense block (rows m0 + t of the
// activation matrix) and a grouped block (row `slot_pair[slot0 + t]`, the pair's token or its own scratch
// row). Both are pointer arithmetic on the device: no host sync, no allocation.
#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "arch/qwen35moe/kernels/batch/batch_dequant.cuh"

namespace ingine::arch::qwen35moe::kernels::prefill {

namespace bd = batch::detail;

// Weight codes, in the order of PrefillWeight.
enum : int { kTypeFp8 = 0, kTypeNvfp4 = 1, kTypeBf16 = 2 };

constexpr int kThreads = 256;  // eight warps, one warp owns eight output rows
constexpr int kNT = 64;        // output rows per block
constexpr int kKT = 64;        // K columns staged per pass
constexpr int kPitch = kKT + 4;
constexpr int kPitchH = kKT + 8;

// Bytes of one weight row of width k.
__host__ __device__ __forceinline__ constexpr int weight_row_bytes(int type, int k) {
  return type == kTypeFp8 ? k : (type == kTypeNvfp4 ? k / 2 : 2 * k);
}

// Lane geometry of a token tile. With MT = 64 a lane keeps two tokens at eight rows each; below 32 the lanes
// of a warp split the eight rows of a token instead, so no lane idles at the narrow grouped tiles.
template <int MT> struct Geom {
  static_assert(MT == 8 || MT == 16 || MT == 32 || MT == 64, "token tile");
  static constexpr int kLanesPerToken = MT >= 32 ? 1 : 32 / MT;
  static constexpr int kTokensPerLane = MT > 32 ? MT / 32 : 1;
  static constexpr int kRowsPerLane = 8 / kLanesPerToken;
};

// Wide mapping of the grouped tiles: a warp owns RPW output rows instead of eight, so a lane holds two rows and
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

template <int MT, bool MMA, int KT = kKT, int NT = kNT> constexpr int smem_bytes() {
  constexpr int pitch = KT + 4, pitch_h = KT + 8;
  return MMA ? NT * (pitch_h / 2) * 4 + MT * pitch_h * 2 : NT * pitch * 4 + MT * pitch * 4;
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

// 16 consecutive columns of one weight row as fp32. `wr` is the row's first byte, `sr` its block-scale row
// (NVFP4 only, null otherwise), `col` the column of the tile's first of the 16.
template <int WT>
__device__ __forceinline__ void w16_f32(const std::uint8_t* wr, const std::uint8_t* sr, int col, float* dst,
                                        const std::uint32_t* lut) {
  if constexpr (WT == kTypeFp8) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const std::uint32_t word = ld32(wr + col + 4 * q);
      const float2 lo = bd::e4m3x2_decode(std::uint16_t(word & 0xffffu));
      const float2 hi = bd::e4m3x2_decode(std::uint16_t(word >> 16));
      dst[4 * q] = lo.x;
      dst[4 * q + 1] = lo.y;
      dst[4 * q + 2] = hi.x;
      dst[4 * q + 3] = hi.y;
    }
  } else if constexpr (WT == kTypeNvfp4) {
    const float block = bd::e4m3_decode(sr[col / 16]);  // 16 columns never straddle a block
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      std::uint32_t dec[4];
      bd::deq4w(ld32(wr + col / 2 + 4 * q), lut, dec);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float2 v = bd::halves(dec[b]);
        dst[8 * q + 2 * b] = v.x * block;
        dst[8 * q + 2 * b + 1] = v.y * block;
      }
    }
  } else {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float2 v = bd::bfloats(ld32(wr + 2 * col + 4 * q));
      dst[2 * q] = v.x;
      dst[2 * q + 1] = v.y;
    }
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

template <int WT>
__device__ __forceinline__ void raw16_store(const Raw16<WT>& r, float* dst, const std::uint32_t* lut) {
  if constexpr (WT == kTypeFp8) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 lo = bd::e4m3x2_decode(std::uint16_t(r.w[q] & 0xffffu));
      const float2 hi = bd::e4m3x2_decode(std::uint16_t(r.w[q] >> 16));
      dst[4 * q] = lo.x;
      dst[4 * q + 1] = lo.y;
      dst[4 * q + 2] = hi.x;
      dst[4 * q + 3] = hi.y;
    }
  } else if constexpr (WT == kTypeNvfp4) {
    const float block = bd::e4m3_decode(r.s);  // 16 columns never straddle a block
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      std::uint32_t dec[4];
      bd::deq4w(r.w[q], lut, dec);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float2 v = bd::halves(dec[b]);
        dst[8 * q + 2 * b] = v.x * block;
        dst[8 * q + 2 * b + 1] = v.y * block;
      }
    }
  } else {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float2 v = bd::bfloats(r.w[q]);
      dst[2 * q] = v.x;
      dst[2 * q + 1] = v.y;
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

// ---- the block --------------------------------------------------------------------------------------------

// One NT-row x MT-token block over the full K range. `w`/`s` point at the tile's first weight row (the caller
// has already applied the expert base and the projection offset), `n0` is the tile's first output row within
// the projection.
//
// KT is the K columns staged per pass (64 in production; the ablation bench varies it). PFD = 1 prefetches the
// next K tile's compressed weight words into registers before the current inner product and decodes them after
// it, so their global latency sits behind arithmetic; the staging is memory-level-parallelism bound, not
// bandwidth or decode bound, at the eight bytes per thread one tile gives. ABL disables one stage for the
// ablation bench. WIDE selects the wide warp mapping (GeomWide) instead of the eight-row warp (Geom).
template <int WT, int MT, bool MMA, typename Rows, int KT = kKT, int ABL = 0, int PFD = 0, int NT = kNT,
          bool WIDE = false>
__device__ __forceinline__ void tile_gemm(char* smem, const std::uint8_t* w, const std::uint8_t* s, float scale,
                                          int n_rows, int k, int n0, const Rows& rows,
                                          const std::uint32_t* lut) {
  constexpr int kPitchT = KT + 4;
  constexpr int kPitchHT = KT + 8;
  constexpr int kGroups = KT / 16;
  constexpr int kWPerThread = (NT * kGroups + kThreads - 1) / kThreads;
  constexpr int kXPerThread = (MT * kGroups + kThreads - 1) / kThreads;
  constexpr int kRowsPerWarp = NT / (kThreads / 32);
  const int nrows_tile = min(NT, n_rows - n0);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int wrow_bytes = weight_row_bytes(WT, k);
  const int srow_bytes = k / 16;

  if constexpr (!MMA) {
    constexpr int kRPL = WIDE ? GeomWide<MT, kRowsPerWarp>::kRowsPerLane : Geom<MT>::kRowsPerLane;
    constexpr int kTPL = WIDE ? GeomWide<MT, kRowsPerWarp>::kTokensPerLane : Geom<MT>::kTokensPerLane;
    float* const ws = reinterpret_cast<float*>(smem);
    float* const xs = ws + NT * kPitchT;
    // Legacy: lanes split tokens, the warp owns eight rows and a lane kRPL of them. Wide: lanes split into row
    // groups and token groups, so the warp owns kRowsPerWarp rows and a lane kRPL rows by kTPL tokens.
    constexpr int kRowGroups = WIDE ? GeomWide<MT, kRowsPerWarp>::kRowGroups : Geom<MT>::kLanesPerToken;
    const int row_group = WIDE ? (lane % kRowGroups) : (lane % Geom<MT>::kLanesPerToken);
    const int tok_group = WIDE ? (lane / kRowGroups) : (lane / Geom<MT>::kLanesPerToken);
    const int r0 = warp * kRowsPerWarp + row_group * kRPL;
    // Wide: adjacent tokens from t0. Legacy: t0 is the lane's token and the warp's other token is 32 above
    // it, which is why kTokStep is 32 below.
    const int t0 = WIDE ? (tok_group * kTPL) : tok_group;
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
          if (gr < nrows_tile) {
            if constexpr (ABL & kAblRawWeight) {
#pragma unroll
              for (int q = 0; q < 16; ++q)
                ws[gr * kPitchT + gc + q] = __uint_as_float(wraw[slot][i].w[q % Raw16<WT>::kWords]);
            } else {
              raw16_store<WT>(wraw[slot][i], ws + gr * kPitchT + gc, lut);
            }
          } else {
#pragma unroll
            for (int q = 0; q < 16; ++q) ws[gr * kPitchT + gc + q] = 0.0f;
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
    // A lane's j-th token is t0 + tokstep*j: adjacent for the wide mapping, 32 apart for the legacy one.
    constexpr int kTokStep = WIDE ? 1 : 32;
    auto compute = [&]() {
      if constexpr (!(ABL & kAblNoCompute)) {
        for (int c = 0; c < KT; c += 4) {
          float4 av[kTPL];
#pragma unroll
          for (int j = 0; j < kTPL; ++j)
            av[j] = *reinterpret_cast<const float4*>(xs + (t0 + kTokStep * j) * kPitchT + c);
#pragma unroll
          for (int r = 0; r < kRPL; ++r) {
            const float4 wv = *reinterpret_cast<const float4*>(ws + (r0 + r) * kPitchT + c);
#pragma unroll
            for (int j = 0; j < kTPL; ++j)
              acc[r][j] += wv.x * av[j].x + wv.y * av[j].y + wv.z * av[j].z + wv.w * av[j].w;
          }
        }
      } else {
        // Keep both staged tiles live so the ablation measures the staging it asked for.
        acc[0][0] += ws[int(threadIdx.x)] + xs[int(threadIdx.x)];
      }
    };

    if constexpr (PFD == 0) {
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
  } else {
    // mma.sync.m16n8k16: m is the token, n the output row. A warp keeps the eight rows of its slice and walks
    // the tile's tokens in 16-row fragments; B is shared by every fragment of a k step.
    constexpr int kSlices = MT / 16;
    static_assert(NT == kNT, "the mma path is the 64-row tile");
    std::uint32_t* const wsh = reinterpret_cast<std::uint32_t*>(smem);
    __half* const xsh = reinterpret_cast<__half*>(smem + NT * (kPitchHT / 2) * 4);
    const int g = lane >> 2, t = lane & 3;
    const int row_base = warp * (NT / (kThreads / 32));
    float d[kSlices][4];
#pragma unroll
    for (int sl = 0; sl < kSlices; ++sl)
#pragma unroll
      for (int q = 0; q < 4; ++q) d[sl][q] = 0.0f;

    for (int k0 = 0; k0 < k; k0 += KT) {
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
      for (int task = threadIdx.x; task < MT * kGroups; task += kThreads) {
        const int gr = task / kGroups, gc = (task % kGroups) * 16;
        const float* src = rows.in(gr);
        x16_f16(src ? src + k0 + gc : nullptr, reinterpret_cast<std::uint32_t*>(xsh + gr * kPitchHT + gc));
      }
      __syncthreads();

      for (int kk = 0; kk < KT; kk += 16) {
        const std::uint32_t b0 = wsh[(row_base + g) * (kPitchHT / 2) + (kk + 2 * t) / 2];
        const std::uint32_t b1 = wsh[(row_base + g) * (kPitchHT / 2) + (kk + 8 + 2 * t) / 2];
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
          asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
              "{%8, %9}, {%0, %1, %2, %3};"
              : "+f"(d[sl][0]), "+f"(d[sl][1]), "+f"(d[sl][2]), "+f"(d[sl][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
      }
      __syncthreads();
    }

    // D is 16 tokens x 8 rows: a lane holds tokens {g, g+8} at rows {2t, 2t+1} of the warp's slice.
    const int r_out = n0 + row_base + 2 * t;
#pragma unroll
    for (int sl = 0; sl < kSlices; ++sl) {
      const int token = sl * 16 + g;
      if (float* const yo = token < MT ? rows.out(token) : nullptr) {
        const float wgt = rows.weight(token) * scale;
        if (r_out < n_rows) yo[r_out] = d[sl][0] * wgt;
        if (r_out + 1 < n_rows) yo[r_out + 1] = d[sl][1] * wgt;
      }
      const int token_hi = sl * 16 + g + 8;
      if (float* const yh = token_hi < MT ? rows.out(token_hi) : nullptr) {
        const float wgt = rows.weight(token_hi) * scale;
        if (r_out < n_rows) yh[r_out] = d[sl][2] * wgt;
        if (r_out + 1 < n_rows) yh[r_out + 1] = d[sl][3] * wgt;
      }
    }
  }
}

}  // namespace ingine::arch::qwen35moe::kernels::prefill
