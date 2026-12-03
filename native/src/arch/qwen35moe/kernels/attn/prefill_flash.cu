#include "arch/qwen35moe/kernels/attn/prefill_flash.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "arch/qwen35moe/kernels/attn/attn_mma.cuh"

namespace oblinfer::arch::qwen35moe::kernels {
namespace {

constexpr int kDim = ATTN_HEAD_DIM;
constexpr int kGroup = ATTN_HEADS / ATTN_KV_HEADS;
static_assert(ATTN_HEADS % ATTN_KV_HEADS == 0, "query heads must divide evenly over KV heads");

// How the lanes cover a query, and what that costs. One warp carries kQPW query rows of the block's single query
// head. A lane holds eight dims of every query it carries, as two 4-dim chunks at a 128-dim stride: thirty-two
// lanes then cover the 256 dims of a query exactly once, so a staged key row is read once per warp and reused by
// all kQPW queries.
//
// The first shape here was sixteen dims per lane with two queries per sixteen-lane group, which reads a row
// twice per warp (both halves cover the same 256 dims) and measured 3.4 TFMA/s: shared-memory bandwidth, not the
// FMAs, was the ceiling, since the LSU serves 128 B/cycle and eight dims per lane balances the row read against
// the arithmetic. The narrower mapping pays one more shuffle level in the score butterfly and that is the
// cheaper of the two costs. Four queries per warp then fits 128 registers with an eight-byte spill; six does
// not, and the wider block (sixteen warps, sixty-four rows) measured half the rate because its single barrier
// has no second block on the SM to cover it.
constexpr int kLaneDims = 8;                     // dims one lane owns of every query it carries
constexpr int kChunk = 4;                        // floats per shared read, a float4
constexpr int kChunks = kLaneDims / kChunk;      // 2
constexpr int kChunkStride = kDim / kChunks;     // 128 dims between a lane's chunks
constexpr int kGroupLanes = kDim / kLaneDims;    // 32 lanes cover one query: a whole warp
constexpr int kQPW = 4;                          // query rows one warp carries
constexpr int kTileK = 4;                        // key rows staged per tile, one warp each (the first four)
constexpr int kRowStride = kDim + 8;             // staged row in floats: a multiple of 4, off the next row's banks
constexpr int kDecodeDims = kDim / 32;           // 8 consecutive dims per lane when a row is decoded into shared
static_assert(kGroupLanes * kLaneDims == kDim, "the lanes of a warp must cover the head exactly");
static_assert(kChunkStride * kChunks == kDim, "the chunks of a lane must cover the head exactly");
static_assert(kGroupLanes == 32, "a query is covered by one whole warp, so no lane reads a row twice");
static_assert(kDecodeDims * 32 == kDim, "a warp must cover a staged row exactly");
static_assert(kTileK * kRowStride * 4 * 2 /*K and V*/ * 2 /*buffers*/ <= 48 * 1024,
              "the staged tile and its double buffer must fit the static shared budget");
static_assert(kDecodeDims / 2 <= 4 && kDecodeDims / 4 <= 4, "the row staging holds the wider bf16 case");

// exp() as one MUFU.EX2 with the base change in two terms, as the verify path's kernels use it: the scores are
// the reference's rsqrt(256) * dot exactly, only the final base change is approximate, and the reference test
// compares at 1e-5 of the output rms.
constexpr double kLog2eD = 1.4426950408889634074;
constexpr float kLog2e = float(kLog2eD);
constexpr float kLog2eLo = float(kLog2eD - double(kLog2e));
__device__ __forceinline__ float exp_fast(float x) { return exp2f(fmaf(x, kLog2eLo, x * kLog2e)); }

__device__ __forceinline__ float q8_byte(std::uint32_t w, int shift) { return float(std::int8_t(w >> shift)); }
__device__ __forceinline__ float q4_nibble(std::uint32_t w, int shift) {
  return float(int((w >> shift) & 0xFu)) - 8.0f;
}
__device__ __forceinline__ float bf16_lo(std::uint32_t w) {
  return __bfloat162float(__ushort_as_bfloat16(std::uint16_t(w & 0xFFFFu)));
}
__device__ __forceinline__ float bf16_hi(std::uint32_t w) {
  return __bfloat162float(__ushort_as_bfloat16(std::uint16_t(w >> 16)));
}

// Sum over the whole warp, which is the group that owns one query. The two widest levels carry their rounding in
// a second term (Knuth's two-sum, added back once): a q8_0 score is a few hundred fp32 units by then and a
// peaked softmax turns a score error into a proportional error on a weight, which is what put the verify block
// at 1.2e-5 against its oracle before this compensation took it to 4e-6.
__device__ __forceinline__ float lane_sum32(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  float c = 0.0f;
#pragma unroll
  for (int off = 2; off > 0; off >>= 1) {
    const float o = __shfl_xor_sync(0xffffffffu, v, off);
    const float s = v + o;
    const float bp = s - v;
    c += (v - (s - bp)) + (o - bp);
    v = s;
  }
  return v + c;
}

// The cache a launch reads, as the stepping code needs it: two value arrays, the KV head slot inside a row, the
// heads per row and the value count the block scales start after. Keeping it out of PrefillAttnArgs is what lets
// the 20-field argument struct die in the prologue instead of staying live across the whole key loop.
struct CacheView {
  const void* k = nullptr;
  const void* v = nullptr;
  std::uint64_t values = 0;
  int kv_heads = 0;
  int kh = 0;
};

// The lane's eight dims of one cache row on both sides, as the cache stores them. Eight consecutive dims sit
// inside one 32-value block in every format, so one scale per side covers them; q8_0 reads an 8-byte window of
// values, q4_0 a 4-byte window of nibbles and bf16 a 16-byte window.
struct RawRow {
  std::uint32_t kw[4];
  std::uint32_t vw[4];
  float ks = 1.0f;  // bf16 stores no block scale, and the multiplies by it are folded away
  float vs = 1.0f;
};

template <KvType TK, KvType TV>
__device__ __forceinline__ RawRow load_row(const CacheView& cv, int row, int lane) {
  const int d0 = lane * kDecodeDims;
  const std::size_t at = (std::size_t(row) * cv.kv_heads + cv.kh) * kDim + d0;
  RawRow r;
  if constexpr (TK == KvType::Q8_0) {
    const int2 w = *reinterpret_cast<const int2*>(kv_q8_values(const_cast<void*>(cv.k)) + at);
    r.kw[0] = unsigned(w.x);
    r.kw[1] = unsigned(w.y);
    r.ks = __half2float(kv_q8_scales(cv.k, cv.values)[at / KV_BLOCK]);
  } else if constexpr (TK == KvType::Q4_0) {
    r.kw[0] = *reinterpret_cast<const std::uint32_t*>(kv_q4_values(cv.k) + at / 2);
    r.ks = __half2float(kv_q4_scales(cv.k, cv.values)[at / KV_BLOCK]);
  } else {
    const uint4 w = *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(cv.k) + at);
    r.kw[0] = w.x;
    r.kw[1] = w.y;
    r.kw[2] = w.z;
    r.kw[3] = w.w;
  }
  if constexpr (TV == KvType::Q8_0) {
    const int2 w = *reinterpret_cast<const int2*>(kv_q8_values(const_cast<void*>(cv.v)) + at);
    r.vw[0] = unsigned(w.x);
    r.vw[1] = unsigned(w.y);
    r.vs = __half2float(kv_q8_scales(cv.v, cv.values)[at / KV_BLOCK]);
  } else if constexpr (TV == KvType::Q4_0) {
    r.vw[0] = *reinterpret_cast<const std::uint32_t*>(kv_q4_values(cv.v) + at / 2);
    r.vs = __half2float(kv_q4_scales(cv.v, cv.values)[at / KV_BLOCK]);
  } else {
    const uint4 w = *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(cv.v) + at);
    r.vw[0] = w.x;
    r.vw[1] = w.y;
    r.vw[2] = w.z;
    r.vw[3] = w.w;
  }
  return r;
}

// The eight staged dims of one side, decoded and scaled, so the tile's consumers read plain floats.
template <KvType T>
__device__ __forceinline__ void unpack_side(const std::uint32_t (&w)[4], float scale, float (&f)[kDecodeDims]) {
  if constexpr (T == KvType::Q8_0) {
#pragma unroll
    for (int u = 0; u < kDecodeDims / 4; ++u) {
#pragma unroll
      for (int b = 0; b < 4; ++b) f[u * 4 + b] = q8_byte(w[u], 8 * b) * scale;
    }
  } else if constexpr (T == KvType::Q4_0) {
#pragma unroll
    for (int b = 0; b < kDecodeDims; ++b) f[b] = q4_nibble(w[0], 4 * b) * scale;
  } else {
#pragma unroll
    for (int u = 0; u < kDecodeDims / 2; ++u) {
      f[u * 2 + 0] = bf16_lo(w[u]);
      f[u * 2 + 1] = bf16_hi(w[u]);
    }
  }
}

// One staged key row against every query a lane carries. The lane's sixteen K dims and sixteen V dims are read
// from the staged row a 4-dim chunk at a time, so the only live load registers are the one chunk being consumed
// by every query of the group: staging the whole row costs 32 more registers per lane, which is what pushed two
// queries per lane into spills and cost the wide tile two thirds of its throughput. `p` is the row's global
// position and `limit[qq]` the last position its query may see, so the causal test is one compare per (query,
// row) and a masked row leaves the state exactly as it found it.
template <int QPW>
__device__ __forceinline__ void tile_row(const float* __restrict__ sk, const float* __restrict__ sv, int g,
                                         int lim0, int p, const float (&q)[QPW][kLaneDims],
                                         float (&acc)[QPW][kLaneDims], float (&mx)[QPW], float (&sm)[QPW]) {
  const float* kp = sk + kChunk * g;
  const float* vp = sv + kChunk * g;
  // Two independent accumulator chains per query, so a lane's eight dims are four dependent multiplies deep
  // rather than eight.
  float d[QPW][2];
#pragma unroll
  for (int qq = 0; qq < QPW; ++qq) {
    d[qq][0] = 0.0f;
    d[qq][1] = 0.0f;
  }
#pragma unroll
  for (int i = 0; i < kChunks; ++i) {
    const float4 a = *reinterpret_cast<const float4*>(kp + i * kChunkStride);
#pragma unroll
    for (int qq = 0; qq < QPW; ++qq) {
      d[qq][0] = fmaf(q[qq][i * 4 + 0], a.x, d[qq][0]);
      d[qq][1] = fmaf(q[qq][i * 4 + 1], a.y, d[qq][1]);
      d[qq][0] = fmaf(q[qq][i * 4 + 2], a.z, d[qq][0]);
      d[qq][1] = fmaf(q[qq][i * 4 + 3], a.w, d[qq][1]);
    }
  }

  // The steady state: the running max stops moving after the first rows, so the correction is exactly 1 and the
  // rescale is a multiply per accumulator for a step that does nothing. One warp vote covers both halves of that
  // for the whole row — the correction's exponential and the rescale — which is half the exponentials of the row.
  float px[QPW], corr[QPW], m_new[QPW];
  bool moved = false;
#pragma unroll
  for (int qq = 0; qq < QPW; ++qq) {
    const float score = lane_sum32(d[qq][0] + d[qq][1]);
    const bool live = p <= lim0 + qq;
    m_new[qq] = live ? fmaxf(mx[qq], score) : mx[qq];
    moved |= (m_new[qq] != mx[qq]);
    px[qq] = score;
  }
  if (__any_sync(0xffffffffu, moved)) {
#pragma unroll
    for (int qq = 0; qq < QPW; ++qq) {
      corr[qq] = m_new[qq] == mx[qq] ? 1.0f : exp_fast(mx[qq] - m_new[qq]);
#pragma unroll
      for (int j = 0; j < kLaneDims; ++j) acc[qq][j] *= corr[qq];
    }
  } else {
#pragma unroll
    for (int qq = 0; qq < QPW; ++qq) corr[qq] = 1.0f;
  }
#pragma unroll
  for (int qq = 0; qq < QPW; ++qq) {
    px[qq] = p <= lim0 + qq ? exp_fast(px[qq] - m_new[qq]) : 0.0f;
    sm[qq] = fmaf(sm[qq], corr[qq], px[qq]);
    mx[qq] = m_new[qq];
  }
#pragma unroll
  for (int i = 0; i < kChunks; ++i) {
    const float4 b = *reinterpret_cast<const float4*>(vp + i * kChunkStride);
#pragma unroll
    for (int qq = 0; qq < QPW; ++qq) {
      acc[qq][i * 4 + 0] = fmaf(px[qq], b.x, acc[qq][i * 4 + 0]);
      acc[qq][i * 4 + 1] = fmaf(px[qq], b.y, acc[qq][i * 4 + 1]);
      acc[qq][i * 4 + 2] = fmaf(px[qq], b.z, acc[qq][i * 4 + 2]);
      acc[qq][i * 4 + 3] = fmaf(px[qq], b.w, acc[qq][i * 4 + 3]);
    }
  }
}

// Where a block's rows go: `out` for an unsplit launch, otherwise this block's column of the split states. Both
// bases are precomputed per block, so the epilogue needs neither the head index nor the argument struct.
struct RowSink {
  float* out = nullptr;              // out + h0 * kDim, row-major over [n, ATTN_HEADS, ATTN_HEAD_DIM]
  PrefillSplitState* partial = nullptr;  // partial + (h_local * n + 0) * splits + split, strided by splits
  int split_stride = 0;              // args.splits
};
template <int QPW>
__device__ __forceinline__ void write_rows(const RowSink& sink, int g, int q0, int n,
                                           const float (&acc)[QPW][kLaneDims], const float (&mx)[QPW],
                                           const float (&sm)[QPW]) {
#pragma unroll
  for (int qq = 0; qq < QPW; ++qq) {
    if (q0 + qq >= n) continue;
    if (sink.partial == nullptr) {
      float* dst = sink.out + std::size_t(q0 + qq) * ATTN_HEADS * kDim;
      const float inv = 1.0f / sm[qq];
#pragma unroll
      for (int i = 0; i < kChunks; ++i) {
        float* at = dst + i * kChunkStride + kChunk * g;
#pragma unroll
        for (int b = 0; b < kChunk; ++b) at[b] = acc[qq][i * 4 + b] * inv;
      }
    } else {
      PrefillSplitState& st = sink.partial[std::size_t(q0 + qq) * sink.split_stride];
#pragma unroll
      for (int i = 0; i < kChunks; ++i) {
        float* at = st.acc + i * kChunkStride + kChunk * g;
#pragma unroll
        for (int b = 0; b < kChunk; ++b) at[b] = acc[qq][i * 4 + b];
      }
      if (g == 0) {
        st.m = mx[qq];
        st.l = sm[qq];
      }
    }
  }
}

// One block per (query head, key split, query tile). The block streams its column of the cache once: each tile
// of eight rows is decoded into shared by eight warps (one row each, both sides, scaled), the next tile's raw
// words are prefetched into registers while the current one is consumed, and the tile's single barrier is what
// hands the floats to the consumers. Splitting the queries across lanes instead of across blocks is what makes
// the row read serve 16 or 32 of them: there is no cross-warp reduction at the end, each lane normalises its
// own accumulator and writes it.
template <KvType TK, KvType TV, int WARPS>
__global__ __launch_bounds__(32 * WARPS, WARPS == 8 ? 2 : 1) void prefill_flash_kernel(PrefillAttnArgs args) {
  constexpr int QPW = kQPW;
  constexpr int kTileQ = WARPS * kQPW;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane;  // the warp covers all 256 dims of a query, so a lane's chunks are its own
  const int h0 = args.head_begin + int(blockIdx.x);
  const int kh = h0 / kGroup - args.kv_head_base;
  const int split = int(blockIdx.y);
  const int t_base = int(blockIdx.z) * kTileQ;
  CacheView cv{args.k_cache, args.v_cache, std::uint64_t(args.cache_rows) * args.kv_heads * kDim,
               args.kv_heads, kh};
  RowSink sink;
  if (args.splits > 1) {
    sink.partial = args.partial + (std::size_t(h0 - args.head_begin) * args.n) * args.splits + split;
    sink.split_stride = args.splits;
  } else {
    sink.out = args.out + std::size_t(h0) * kDim;
  }

  // The column grid is cut from (pos0, n, splits) alone, so a band and the whole cache agree on where every
  // split begins; a band clips the column to the rows it holds and the combine merges whatever is left.
  const int count = args.pos0 + args.n;
  const int per_split = (count + args.splits - 1) / args.splits;
  const int begin = split * per_split;
  const int end = min(count, begin + per_split);
  const int lo = max(begin, args.pos_begin);
  const int hi = min(end, args.pos_begin + args.cache_rows);

  __shared__ __align__(16) float s_k[2][kTileK][kRowStride];
  __shared__ __align__(16) float s_v[2][kTileK][kRowStride];

  // The tile's query rows are affine in the slot: row `q0 + qq` for slot qq of this warp, so neither the row
  // index nor its causal limit costs a register per query.
  const int q0 = t_base + warp * kQPW;
  const int lim0 = args.pos0 + q0;
  float q[QPW][kLaneDims], acc[QPW][kLaneDims], mx[QPW], sm[QPW];
#pragma unroll
  for (int qq = 0; qq < QPW; ++qq) {
    // A dead slot reads a live query so no load leaves the tensor; its state is never written.
    const int tq = q0 + qq < args.n ? q0 + qq : args.n - 1;
    const float* qp = args.q + (std::size_t(tq) * ATTN_HEADS + h0) * kDim;
    // The 1/sqrt(256) score scale rides in the query registers: it is a power of two, so scaling q once is
    // exact and commutes with every rounding the dot and the butterfly do.
    constexpr float kScoreScale = 0.0625f;
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
#pragma unroll
      for (int b = 0; b < kChunk; ++b) q[qq][i * 4 + b] = qp[i * kChunkStride + kChunk * g + b] * kScoreScale;
    }
    mx[qq] = -INFINITY;
    sm[qq] = 0.0f;
#pragma unroll
    for (int j = 0; j < kLaneDims; ++j) acc[qq][j] = 0.0f;
  }

  // A block that owns no row of the cache writes the inert state the combine skips, so a band that holds none
  // of a column contributes nothing to it. An unsplit launch has nowhere to put that state.
  if (lo >= hi) {
    if (sink.partial != nullptr) write_rows<QPW>(sink, g, q0, args.n, acc, mx, sm);
    return;
  }

  const int d0 = lane * kDecodeDims;
  RawRow row;
  if (warp < kTileK) row = load_row<TK, TV>(cv, min(lo + warp, hi - 1), lane);
  int buf = 0;
  for (int base = lo; base < hi; base += kTileK) {
    const int rows = min(kTileK, hi - base);
    if (warp < rows) {
      float kf[kDecodeDims], vf[kDecodeDims];
      unpack_side<TK>(row.kw, row.ks, kf);
      unpack_side<TV>(row.vw, row.vs, vf);
      float* dk = &s_k[buf][warp][d0];
      float* dv = &s_v[buf][warp][d0];
      *reinterpret_cast<float4*>(dk) = make_float4(kf[0], kf[1], kf[2], kf[3]);
      *reinterpret_cast<float4*>(dk + 4) = make_float4(kf[4], kf[5], kf[6], kf[7]);
      *reinterpret_cast<float4*>(dv) = make_float4(vf[0], vf[1], vf[2], vf[3]);
      *reinterpret_cast<float4*>(dv + 4) = make_float4(vf[4], vf[5], vf[6], vf[7]);
    }
    // The next tile's rows are staged into registers here, before the barrier, so their waits overlap the
    // arithmetic of the tile that is about to be consumed. A row past the column reads the last real row: it
    // is staged into a slot the consumers never reach.
    if (warp < kTileK && base + kTileK < hi) {
      row = load_row<TK, TV>(cv, min(base + kTileK + warp, hi - 1), lane);
    }
    __syncthreads();
    if (rows == kTileK) {
#pragma unroll
      for (int j = 0; j < kTileK; ++j) {
        tile_row<QPW>(s_k[buf][j], s_v[buf][j], g, lim0, base + j, q, acc, mx, sm);
      }
    } else {
      for (int j = 0; j < rows; ++j) {
        tile_row<QPW>(s_k[buf][j], s_v[buf][j], g, lim0, base + j, q, acc, mx, sm);
      }
    }
    // No barrier here: the next iteration writes the other buffer, and the barrier it reaches before its own
    // consume is what orders this consume against the reuse of this buffer two tiles later.
    buf ^= 1;
  }

  write_rows<QPW>(sink, g, q0, args.n, acc, mx, sm);
}

// ---- tensor-core tile --------------------------------------------------------------------------------------
//
// One block per (KV head, key split, query tile), and the block owns the whole GQA group: the eight query heads
// that share one KV head, over a tile of sixteen query rows. A 16-position key tile is dequantised once into
// shared f16 (attn_mma.cuh) and read by every head of the group, so one staged position feeds 8 x 16 query
// vectors instead of 32, and the dequantisation per (row, head) pair is four times lower than the one-head,
// 32-row block this replaces. The arithmetic is unchanged: the score pass runs m16n8k16 (M = query rows, N =
// positions, K = dims), the value pass runs it again (M = query rows, N = output dims, K = positions), and every
// mma is fully populated.
//
// Block shape: 512 threads, sixteen warps, two per head. A warp owns its head's 128 dims of the 16-row m16
// fragment: the score pass is 8 k-steps x 2 position fragments, the value pass 16 dim fragments, and both rows
// of a fragment live in the same warp, so the fused probabilities stay in registers as the value pass's A
// fragment and need no shared copy. The two warps of a head are the only exchange: they write their score
// partials to shared (8 heads x 2 halves x 16 rows x 16 positions) and each fuses them for itself.
//
// Registers: 32 query words, 64 value accumulators, 16 score/probability floats and the staging temporaries,
// ~120 per lane, which is one block an SM at 512 threads. Shared: the double-buffered K/V tile (33 KB, static)
// and the score partials (16 KB, dynamic — together they are past the 48 KB static budget, so the launcher opts
// the block in).
constexpr int kMmaRows = 16;              // query rows one block carries: one m16 fragment
constexpr int kMmaHeads = kGroup;         // query heads behind one KV head: the block's GQA group
constexpr int kMmaWarps = 2 * kMmaHeads;  // two warps per head: each owns half the head's dims
constexpr int kMmaDimsW = kDim / 2;       // dims one warp covers
constexpr int kMmaKStep = kMmaDimsW / 16;
constexpr int kMmaNFrag = kMmaDimsW / 8;
constexpr int kMmaThreads = 32 * kMmaWarps;
constexpr int kMmaPos = attn_mma::kTileK;  // positions a tile stages, and the value pass's K
constexpr std::size_t kMmaPartFloats = std::size_t(kMmaHeads) * 2 * kMmaRows * kMmaPos;
constexpr std::size_t kMmaPartBytes = kMmaPartFloats * sizeof(float);

template <KvType TK, KvType TV>
__global__ __launch_bounds__(kMmaThreads, 1) void prefill_flash_mma_kernel(PrefillAttnArgs args) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int hh = warp >> 1;  // the head inside the group
  const int dq = warp & 1;   // this warp's half of the head's dims
  // blockIdx.x walks the KV slots the launch's head window covers: the heads of one group are one block.
  const int kv_slot = (args.head_begin / kGroup - args.kv_head_base) + int(blockIdx.x);
  const int h0 = (args.kv_head_base + kv_slot) * kGroup + hh;
  const int split = int(blockIdx.y);
  const int q0 = int(blockIdx.z) * kMmaRows;
  CacheView cv{args.k_cache, args.v_cache, std::uint64_t(args.cache_rows) * args.kv_heads * kDim,
               args.kv_heads, kv_slot};
  RowSink sink;
  if (args.splits > 1) {
    sink.partial = args.partial + (std::size_t(h0 - args.head_begin) * args.n) * args.splits + split;
    sink.split_stride = args.splits;
  } else {
    sink.out = args.out + std::size_t(h0) * kDim;
  }

  const int count = args.pos0 + args.n;
  const int per_split = (count + args.splits - 1) / args.splits;
  const int begin = split * per_split;
  const int end = min(count, begin + per_split);
  const int lo = max(begin, args.pos_begin);
  const int hi = min(end, args.pos_begin + args.cache_rows);

  extern __shared__ __align__(16) float s_part[];  // [head][half][row][position]
  __shared__ __align__(16) __half s_k[2][kMmaPos][attn_mma::kPitch];
  __shared__ __align__(16) __half s_v[2][kMmaPos][attn_mma::kPitch];

  // Query registers: rows g and g+8 of the fragment, this warp's 128 dims, as the four A fragments of the score
  // pass. The 1/sqrt(256) score scale rides here: a power of two, so exact.
  constexpr float kScoreScale = 0.0625f;
  const int dbase = dq * kMmaDimsW;
  const int row_lo = q0 + g, row_hi = q0 + g + 8;
  const float* const qlo = row_lo < args.n ? args.q + (std::size_t(row_lo) * ATTN_HEADS + h0) * kDim : nullptr;
  const float* const qhi = row_hi < args.n ? args.q + (std::size_t(row_hi) * ATTN_HEADS + h0) * kDim : nullptr;
  std::uint32_t qa[kMmaKStep][4];
#pragma unroll
  for (int kk = 0; kk < kMmaKStep; ++kk) {
    const int d = dbase + kk * 16;
    qa[kk][0] = qlo ? attn_mma::pack2(qlo[d + 2 * t], qlo[d + 2 * t + 1], kScoreScale) : 0u;
    qa[kk][1] = qhi ? attn_mma::pack2(qhi[d + 2 * t], qhi[d + 2 * t + 1], kScoreScale) : 0u;
    qa[kk][2] = qlo ? attn_mma::pack2(qlo[d + 8 + 2 * t], qlo[d + 9 + 2 * t], kScoreScale) : 0u;
    qa[kk][3] = qhi ? attn_mma::pack2(qhi[d + 8 + 2 * t], qhi[d + 9 + 2 * t], kScoreScale) : 0u;
  }

  float mx[2] = {-INFINITY, -INFINITY}, sm[2] = {0.0f, 0.0f};
  float acc[kMmaNFrag][4];
#pragma unroll
  for (int j = 0; j < kMmaNFrag; ++j)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[j][c] = 0.0f;
  const int lim[2] = {args.pos0 + row_lo, args.pos0 + row_hi};

  if (lo < hi) {
    // One warp stages one position of the tile, both sides, a lane's eight dims as one 16-byte store per side.
    auto stage = [&](int base, int buf) {
      const int p = base + warp;
      const int row = min(p, hi - 1);  // a position past the column reads the last real row and is masked
      attn_mma::stage_position<TK, TV>(cv.k, cv.v, cv.values, cv.kv_heads, cv.kh, row, lane,
                                       &s_k[buf][warp][0], &s_v[buf][warp][0]);
    };

    stage(lo, 0);
    __syncthreads();
    int buf = 0;
    for (int base = lo; base < hi; base += kMmaPos) {
      // ---- score: this warp's half of its head's key dims
      float d[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
      for (int kk = 0; kk < kMmaKStep; ++kk) {
        const int dd = dbase + kk * 16;
#pragma unroll
        for (int nf = 0; nf < 2; ++nf) {
          std::uint32_t b[2];
          b[0] = *reinterpret_cast<const std::uint32_t*>(&s_k[buf][8 * nf + g][dd + 2 * t]);
          b[1] = *reinterpret_cast<const std::uint32_t*>(&s_k[buf][8 * nf + g][dd + 8 + 2 * t]);
          attn_mma::mma_m16n8k16(d[nf], qa[kk], b);
        }
      }
      float* const part = s_part + (std::size_t(hh) * 2 + dq) * kMmaRows * kMmaPos;
#pragma unroll
      for (int nf = 0; nf < 2; ++nf) {
        part[g * kMmaPos + 8 * nf + 2 * t] = d[nf][0];
        part[g * kMmaPos + 8 * nf + 2 * t + 1] = d[nf][1];
        part[(g + 8) * kMmaPos + 8 * nf + 2 * t] = d[nf][2];
        part[(g + 8) * kMmaPos + 8 * nf + 2 * t + 1] = d[nf][3];
      }
      __syncthreads();

      // ---- mask, online softmax over the tile's 16 positions, probabilities to the value pass's A fragment
      const float* const halves = s_part + std::size_t(hh) * 2 * kMmaRows * kMmaPos;
      float px[2][4];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int rl = r ? g + 8 : g;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int pos = (j & 1) + 8 * (j >> 1) + 2 * t;
          const float sum = halves[rl * kMmaPos + pos] + halves[kMmaRows * kMmaPos + rl * kMmaPos + pos];
          const int p = base + pos;
          v[j] = (p <= lim[r] && p < hi) ? sum : -INFINITY;
        }
        float local = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
        local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, 1));
        local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, 2));
        const float m_new = fmaxf(mx[r], local);
        const float corr = (m_new == mx[r]) ? 1.0f : attn_mma::exp_weight(mx[r] - m_new);
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          px[r][j] = v[j] == -INFINITY ? 0.0f : attn_mma::exp_weight(v[j] - m_new);
          sum += px[r][j];
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sm[r] = fmaf(sm[r], corr, sum);
        mx[r] = m_new;
        if (corr != 1.0f) {
#pragma unroll
          for (int j = 0; j < kMmaNFrag; ++j) {
            acc[j][2 * r + 0] *= corr;
            acc[j][2 * r + 1] *= corr;
          }
        }
      }
      // Position order of px: 2t, 2t+1, then 8+2t, 8+2t+1; the pairs are adjacent columns of the P tile.
      const std::uint32_t a[4] = {attn_mma::pack2(px[0][0], px[0][1], 1.0f),
                                  attn_mma::pack2(px[1][0], px[1][1], 1.0f),
                                  attn_mma::pack2(px[0][2], px[0][3], 1.0f),
                                  attn_mma::pack2(px[1][2], px[1][3], 1.0f)};

      // ---- value: P (rows x positions) against the staged V, transposed on the load
#pragma unroll
      for (int j = 0; j < kMmaNFrag; ++j) {
        // B is V^T: this lane's n row is dim dbase+8j+g, and the two k columns of b0/b1 are positions 2t and
        // 8+2t, which sit one staged row apart.
        const int dim = dbase + 8 * j + g;
        const __half* const vcol = &s_v[buf][0][dim];
        const std::uint32_t b[2] = {attn_mma::half2_at(vcol + 2 * t * attn_mma::kPitch, attn_mma::kPitch),
                                    attn_mma::half2_at(vcol + (8 + 2 * t) * attn_mma::kPitch,
                                                       attn_mma::kPitch)};
        attn_mma::mma_m16n8k16(acc[j], a, b);
      }

      // The next tile is staged into the other buffer while this one computes; the barrier is what hands both
      // the staged rows and the finished probability reads to the next iteration.
      if (base + kMmaPos < hi) stage(base + kMmaPos, buf ^ 1);
      __syncthreads();
      buf ^= 1;
    }
  }

  // ---- epilogue: rows this fragment owns, this warp's 128 dims
  const float inv[2] = {sm[0] > 0.0f ? 1.0f / sm[0] : 0.0f, sm[1] > 0.0f ? 1.0f / sm[1] : 0.0f};
#pragma unroll
  for (int j = 0; j < kMmaNFrag; ++j) {
    const int dim = dbase + 8 * j + 2 * t;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = q0 + (r ? g + 8 : g);
      if (row >= args.n) continue;
      if (sink.partial == nullptr) {
        float* const dst = sink.out + std::size_t(row) * ATTN_HEADS * kDim + dim;
        dst[0] = acc[j][2 * r + 0] * inv[r];
        dst[1] = acc[j][2 * r + 1] * inv[r];
      } else {
        PrefillSplitState& st = sink.partial[std::size_t(row) * sink.split_stride];
        st.acc[dim] = acc[j][2 * r + 0];
        st.acc[dim + 1] = acc[j][2 * r + 1];
      }
    }
  }
  if (sink.partial != nullptr && dq == 0 && t == 0) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = q0 + (r ? g + 8 : g);
      if (row >= args.n) continue;
      PrefillSplitState& st = sink.partial[std::size_t(row) * sink.split_stride];
      st.m = mx[r];
      st.l = sm[r];
    }
  }
}

// ---- v2 tensor-core tile (pre-dequantized f16 scratch + Q-in-reg + cp.async nstages=2 + ldmatrix) -----------
//
// One block per (KV head, key split, 8-token query tile): 8 tokens x 8 GQA heads = 64 query vectors across
// 4 warps (128 threads), 2 blocks/SM occupancy. Each warp owns 16 query vectors (2 adjacent token positions
// across all 8 heads of the GQA group) and all 256 dims permanently in registers: zero cross-warp score
// reduction, zero inner-loop dequantization, XOR-swizzled 32-row K/V tiles loaded via 16-byte cp.async
// overlapped with Q*K^T and P*V, and bank-conflict-free ldmatrix.x4 / ldmatrix.x4.trans fragment loads.
//
// Template `FP16_ACC`: false runs HMMA.16816.F32 on P*V (FP32 accumulators); true runs HMMA.16816.F16 on P*V
// (2x GeForce tensor-core rate, half the accumulator registers, with FATTN_KQ_MAX_OFFSET = 3*ln(2) to keep
// unnormalized sums inside FP16 range).
constexpr int kV2TileQ = PREFILL_TILE_Q_V2;  // 8 query token rows per block
constexpr int kV2TileK = 32;                 // 32 KV positions per tile
constexpr int kV2Warps = 4;                  // 4 warps = 128 threads, 16 query vectors per warp
constexpr int kV2Threads = 32 * kV2Warps;
constexpr int kV2KSteps = kDim / 16;         // 16
constexpr int kV2NFrags = kDim / 8;          // 32

__device__ __forceinline__ std::uint32_t v2_swz_byte(int r, int c) {
  // Row stride = 256 halfs = 512 bytes; 32 chunks of 16 bytes per row; XOR chunk with (row & 7).
  return std::uint32_t(r * 512 + ((c ^ (r & 7)) << 4));
}

__device__ __forceinline__ std::uint32_t v2_smem_u32(const void* ptr) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void v2_cp_async_16(std::uint32_t dst_smem, const void* src_glob) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst_smem), "l"(src_glob));
}

__device__ __forceinline__ void v2_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

__device__ __forceinline__ void v2_cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }

__device__ __forceinline__ void v2_mma_f16_acc(std::uint32_t (&d)[2], const std::uint32_t (&a)[4],
                                               const std::uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Pre-dequantize one cache side `[cache_rows, kv_heads, 256]` (positions `0..used_rows-1`) into head-major
// f16 scratch `[kv_heads, used_rows, 256]`. 1 warp per row (32 lanes x 8 dims), 8 warps per block.
template <KvType T>
__global__ __launch_bounds__(256) void prefill_kv_dequant_f16_kernel(const void* __restrict__ src,
                                                                     __half* __restrict__ dst,
                                                                     std::uint64_t values, int kv_heads,
                                                                     int used_rows) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = int(blockIdx.x) * 8 + warp;
  const int kh = int(blockIdx.y);
  if (row >= used_rows) return;
  const std::size_t at = (std::size_t(row) * kv_heads + kh) * kDim + lane * 8;
  std::uint32_t out4[4];
  attn_mma::row8_f16<T>(src, values, at, out4);
  __half* const drow = dst + (std::size_t(kh) * used_rows + row) * kDim + lane * 8;
  *reinterpret_cast<uint4*>(drow) = make_uint4(out4[0], out4[1], out4[2], out4[3]);
}

template <bool FP16_ACC>
__global__ __launch_bounds__(kV2Threads, 2) void prefill_flash_v2_kernel(PrefillAttnArgs args, int used_rows) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int kv_slot = (args.head_begin / kGroup - args.kv_head_base) + int(blockIdx.x);
  const int h_base = (args.kv_head_base + kv_slot) * kGroup;
  const int split = int(blockIdx.y);
  const int q0 = int(blockIdx.z) * kV2TileQ;

  // This warp owns token rows `tok0 = q0 + 2*warp` and `tok1 = q0 + 2*warp + 1`, across all 8 heads of the group.
  // Lane `4*g + t` owns head `h = h_base + g` for both token rows (m16 rows g and g+8).
  const int h0 = h_base + g;
  const int tok0 = q0 + 2 * warp;
  const int tok1 = tok0 + 1;
  const int lim0 = args.pos0 + tok0;
  const int lim1 = args.pos0 + tok1;

  const int count = args.pos0 + args.n;
  const int per_split = (count + args.splits - 1) / args.splits;
  const int begin = split * per_split;
  const int end = min(count, begin + per_split);
  const int lo = max(begin, args.pos_begin);
  const int hi_raw = min(end, args.pos_begin + args.cache_rows);
  // Clamp the split's upper bound to the highest position any query in this block can attend to.
  const int blk_max_pos = args.pos0 + min(q0 + kV2TileQ, args.n) - 1;
  const int hi = min(hi_raw, blk_max_pos + 1);

  // Fold 1/sqrt(256) * log2(e) into Q so every softmax step is a single MUFU.EX2 (`exp2f`).
  constexpr float kScaleLog2e = 0.0625f * 1.4426950408889634074f;
  constexpr float kLn2 = 0.69314718055994530942f;
  constexpr float kMaxOffsetLog2 = FP16_ACC ? 3.0f : 0.0f;

  const float* const qp0 = tok0 < args.n ? args.q + (std::size_t(tok0) * ATTN_HEADS + h0) * kDim : nullptr;
  const float* const qp1 = tok1 < args.n ? args.q + (std::size_t(tok1) * ATTN_HEADS + h0) * kDim : nullptr;
  std::uint32_t qa[kV2KSteps][4];
#pragma unroll
  for (int kk = 0; kk < kV2KSteps; ++kk) {
    const int d = kk * 16;
    qa[kk][0] = qp0 ? attn_mma::pack2(qp0[d + 2 * t], qp0[d + 2 * t + 1], kScaleLog2e) : 0u;
    qa[kk][1] = qp1 ? attn_mma::pack2(qp1[d + 2 * t], qp1[d + 2 * t + 1], kScaleLog2e) : 0u;
    qa[kk][2] = qp0 ? attn_mma::pack2(qp0[d + 8 + 2 * t], qp0[d + 9 + 2 * t], kScaleLog2e) : 0u;
    qa[kk][3] = qp1 ? attn_mma::pack2(qp1[d + 8 + 2 * t], qp1[d + 9 + 2 * t], kScaleLog2e) : 0u;
  }

  float mx[2] = {-INFINITY, -INFINITY};
  float sm[2] = {0.0f, 0.0f};
  float acc_f32[FP16_ACC ? 1 : kV2NFrags][4];
  std::uint32_t acc_f16[FP16_ACC ? kV2NFrags : 1][2];
  if constexpr (FP16_ACC) {
#pragma unroll
    for (int j = 0; j < kV2NFrags; ++j) {
      acc_f16[j][0] = 0u;
      acc_f16[j][1] = 0u;
    }
  } else {
#pragma unroll
    for (int j = 0; j < kV2NFrags; ++j) {
      acc_f32[j][0] = 0.0f;
      acc_f32[j][1] = 0.0f;
      acc_f32[j][2] = 0.0f;
      acc_f32[j][3] = 0.0f;
    }
  }

  __shared__ __align__(128) __half s_k[kV2TileK * kDim];
  __shared__ __align__(128) __half s_v[kV2TileK * kDim];
  const std::uint32_t sk_u32 = v2_smem_u32(s_k);
  const std::uint32_t sv_u32 = v2_smem_u32(s_v);

  if (lo < hi) {
    const __half* const k_head =
        static_cast<const __half*>(args.k_f16) + std::size_t(kv_slot) * used_rows * kDim;
    const __half* const v_head =
        static_cast<const __half*>(args.v_f16) + std::size_t(kv_slot) * used_rows * kDim;
    const int row_base = args.pos_begin;
    const int row_last = hi - 1 - row_base;

    auto load_tile = [&](std::uint32_t dst_u32, const __half* src_head, int base_pos) {
      const int r_off = base_pos - row_base;
#pragma unroll
      for (int it = 0; it < kV2TileK / kV2Warps; ++it) {
        const int r = warp * (kV2TileK / kV2Warps) + it;
        const int gr = min(r_off + r, row_last);
        v2_cp_async_16(dst_u32 + v2_swz_byte(r, lane), src_head + std::size_t(gr) * kDim + lane * 8);
      }
      v2_cp_async_commit();
    };

    // Prologue: prefetch K for the first tile.
    load_tile(sk_u32, k_head, lo);

    for (int base = lo; base < hi; base += kV2TileK) {
      // Wait for K[base], then immediately start prefetching V[base] overlapped with Q*K^T + softmax.
      v2_cp_async_wait0();
      __syncthreads();
      load_tile(sv_u32, v_head, base);

      // ---- Q * K^T (16 query rows x 32 KV positions) via ldmatrix.x4
      float s[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                       {0.0f, 0.0f, 0.0f, 0.0f},
                       {0.0f, 0.0f, 0.0f, 0.0f},
                       {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
      for (int kk = 0; kk < kV2KSteps; ++kk) {
        const int mc = 2 * kk + (lane >> 4);
        {
          const std::uint32_t addr = sk_u32 + v2_swz_byte(lane & 15, mc);
          std::uint32_t kb0, kb1, kb2, kb3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(kb0), "=r"(kb1), "=r"(kb2), "=r"(kb3)
                       : "r"(addr));
          const std::uint32_t b0[2] = {kb0, kb2};
          const std::uint32_t b1[2] = {kb1, kb3};
          attn_mma::mma_m16n8k16(s[0], qa[kk], b0);
          attn_mma::mma_m16n8k16(s[1], qa[kk], b1);
        }
        {
          const std::uint32_t addr = sk_u32 + v2_swz_byte(16 + (lane & 15), mc);
          std::uint32_t kb0, kb1, kb2, kb3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(kb0), "=r"(kb1), "=r"(kb2), "=r"(kb3)
                       : "r"(addr));
          const std::uint32_t b2[2] = {kb0, kb2};
          const std::uint32_t b3[2] = {kb1, kb3};
          attn_mma::mma_m16n8k16(s[2], qa[kk], b2);
          attn_mma::mma_m16n8k16(s[3], qa[kk], b3);
        }
      }

      // ---- causal mask + base-2 online softmax in registers (zero shared memory, zero sync)
      const bool need_mask = (base + kV2TileK > hi) || (base + kV2TileK - 1 > lim0);
      const int lim[2] = {lim0, lim1};
      float px[2][8];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float v[8];
        if (need_mask) {
#pragma unroll
          for (int nf = 0; nf < 4; ++nf) {
            const int p0 = base + 8 * nf + 2 * t;
            const int p1 = p0 + 1;
            v[2 * nf + 0] = (p0 <= lim[r] && p0 < hi) ? s[nf][2 * r + 0] : -INFINITY;
            v[2 * nf + 1] = (p1 <= lim[r] && p1 < hi) ? s[nf][2 * r + 1] : -INFINITY;
          }
        } else {
#pragma unroll
          for (int nf = 0; nf < 4; ++nf) {
            v[2 * nf + 0] = s[nf][2 * r + 0];
            v[2 * nf + 1] = s[nf][2 * r + 1];
          }
        }
        float local = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                            fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
        local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, 1));
        local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, 2));
        const float m_cand = local == -INFINITY ? -INFINITY : local + kMaxOffsetLog2;
        const float m_new = fmaxf(mx[r], m_cand);
        const float corr = (m_new == mx[r]) ? 1.0f : exp2f(mx[r] - m_new);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          px[r][i] = v[i] == -INFINITY ? 0.0f : exp2f(v[i] - m_new);
          sum += px[r][i];
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sm[r] = fmaf(sm[r], corr, sum);
        mx[r] = m_new;
        if (corr != 1.0f) {
          if constexpr (FP16_ACC) {
            const __half2 ch2 = __float2half2_rn(corr);
#pragma unroll
            for (int j = 0; j < kV2NFrags; ++j) {
              __half2 h = *reinterpret_cast<const __half2*>(&acc_f16[j][r]);
              h = __hmul2(h, ch2);
              acc_f16[j][r] = *reinterpret_cast<const std::uint32_t*>(&h);
            }
          } else {
#pragma unroll
            for (int j = 0; j < kV2NFrags; ++j) {
              acc_f32[j][2 * r + 0] *= corr;
              acc_f32[j][2 * r + 1] *= corr;
            }
          }
        }
      }

      // Pack probabilities into two m16n8k16 A-fragments (pk=0 for pos 0..15, pk=1 for pos 16..31).
      const std::uint32_t pa[2][4] = {
          {attn_mma::pack2(px[0][0], px[0][1], 1.0f), attn_mma::pack2(px[1][0], px[1][1], 1.0f),
           attn_mma::pack2(px[0][2], px[0][3], 1.0f), attn_mma::pack2(px[1][2], px[1][3], 1.0f)},
          {attn_mma::pack2(px[0][4], px[0][5], 1.0f), attn_mma::pack2(px[1][4], px[1][5], 1.0f),
           attn_mma::pack2(px[0][6], px[0][7], 1.0f), attn_mma::pack2(px[1][6], px[1][7], 1.0f)}};

      // Wait for V[base] (and ensure all warps finished reading s_k), then immediately prefetch K[base+32].
      v2_cp_async_wait0();
      __syncthreads();
      if (base + kV2TileK < hi) load_tile(sk_u32, k_head, base + kV2TileK);

      // ---- O += P * V via ldmatrix.x4.trans (16 jj pairs = 32 output-dim N-tiles)
#pragma unroll
      for (int pk = 0; pk < 2; ++pk) {
        const int mr = 16 * pk + (lane & 15);
#pragma unroll
        for (int jj = 0; jj < kV2NFrags / 2; ++jj) {
          const int mc = 2 * jj + (lane >> 4);
          const std::uint32_t addr = sv_u32 + v2_swz_byte(mr, mc);
          std::uint32_t vb0, vb1, vb2, vb3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3)
                       : "r"(addr));
          const std::uint32_t b0[2] = {vb0, vb1};
          const std::uint32_t b1[2] = {vb2, vb3};
          if constexpr (FP16_ACC) {
            v2_mma_f16_acc(acc_f16[2 * jj + 0], pa[pk], b0);
            v2_mma_f16_acc(acc_f16[2 * jj + 1], pa[pk], b1);
          } else {
            attn_mma::mma_m16n8k16(acc_f32[2 * jj + 0], pa[pk], b0);
            attn_mma::mma_m16n8k16(acc_f32[2 * jj + 1], pa[pk], b1);
          }
        }
      }
    }
  }

  // ---- epilogue: write normalized output or split state
  const float inv[2] = {sm[0] > 0.0f ? 1.0f / sm[0] : 0.0f, sm[1] > 0.0f ? 1.0f / sm[1] : 0.0f};
  const int toks[2] = {tok0, tok1};
  PrefillSplitState* const part_base =
      args.splits > 1 ? args.partial + (std::size_t(h0 - args.head_begin) * args.n) * args.splits + split : nullptr;
#pragma unroll
  for (int j = 0; j < kV2NFrags; ++j) {
    const int dim = 8 * j + 2 * t;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = toks[r];
      if (row >= args.n) continue;
      float v0, v1;
      if constexpr (FP16_ACC) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[j][r]));
        v0 = f.x;
        v1 = f.y;
      } else {
        v0 = acc_f32[j][2 * r + 0];
        v1 = acc_f32[j][2 * r + 1];
      }
      if (part_base == nullptr) {
        float* const dst = args.out + (std::size_t(row) * ATTN_HEADS + h0) * kDim + dim;
        dst[0] = v0 * inv[r];
        dst[1] = v1 * inv[r];
      } else {
        PrefillSplitState& st = part_base[std::size_t(row) * args.splits];
        st.acc[dim] = v0;
        st.acc[dim + 1] = v1;
      }
    }
  }
  if (part_base != nullptr && t == 0) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = toks[r];
      if (row >= args.n) continue;
      PrefillSplitState& st = part_base[std::size_t(row) * args.splits];
      st.m = mx[r] == -INFINITY ? -INFINITY : mx[r] * kLn2;
      st.l = sm[r];
    }
  }
}

// Merge the splits per (head, query): log-sum-exp over the split maxima, then normalise.
__global__ __launch_bounds__(kDim) void prefill_combine_kernel(PrefillAttnArgs args) {
  const int h_local = int(blockIdx.x);
  const int t = int(blockIdx.y);
  const int d = threadIdx.x;
  const int h = args.head_begin + h_local;
  const PrefillSplitState* base =
      args.partial + (std::size_t(h_local) * args.n + std::size_t(t)) * args.splits;

  __shared__ float s_max, s_total;
  if (threadIdx.x == 0) {
    float m = -INFINITY;
    for (int s = 0; s < args.splits; ++s) m = fmaxf(m, base[s].m);
    float l = 0.0f;
    if (m != -INFINITY) {
      for (int s = 0; s < args.splits; ++s) {
        if (base[s].m == -INFINITY) continue;
        l += base[s].l * exp_fast(base[s].m - m);
      }
    }
    s_max = m;
    s_total = l;
  }
  __syncthreads();

  double acc = 0.0;
  if (s_max != -INFINITY) {
    for (int s = 0; s < args.splits; ++s) {
      if (base[s].m == -INFINITY) continue;
      acc += double(base[s].acc[d]) * double(exp_fast(base[s].m - s_max));
    }
  }
  args.out[(std::size_t(t) * ATTN_HEADS + h) * kDim + d] = float(acc / double(s_total));
}

// Store one new row into the cache's own window: grid (n * kv_heads), one block per (position, KV head slot of
// the cache), 256 threads over the 256 dims. One warp per 32-value block for the block formats, one thread per
// dim for bf16, so the block scale and the values it covers never leave the warp. A row outside the cache is
// skipped, and the source is the absolute KV head while the destination is the cache's slot for it.
template <KvType TYPE>
__global__ __launch_bounds__(kDim) void prefill_kv_store_kernel(PrefillAttnArgs args, int side) {
  const int t = int(blockIdx.x) / args.kv_heads;
  const int slot = int(blockIdx.x) % args.kv_heads;
  const int h = args.kv_head_base + slot;
  const int pos = args.pos0 + t;
  if (pos < args.pos_begin || pos >= args.pos_begin + args.cache_rows) return;
  const float* in = (side == 0 ? args.k_new : args.v_new) + std::size_t(t) * ATTN_KV_HEADS * kDim + h * kDim;
  void* dst = side == 0 ? args.k_cache : args.v_cache;
  const int row = pos - args.pos_begin;
  const std::uint64_t values = std::uint64_t(args.cache_rows) * args.kv_heads * kDim;

  if constexpr (TYPE == KvType::Bf16) {
    const std::size_t at = (std::size_t(row) * args.kv_heads + slot) * kDim + threadIdx.x;
    static_cast<__nv_bfloat16*>(dst)[at] = __float2bfloat16(in[threadIdx.x]);
    return;
  }

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int base_d = warp * KV_BLOCK;
  const std::size_t at = (std::size_t(row) * args.kv_heads + slot) * kDim + base_d;
  if constexpr (TYPE == KvType::Q8_0) {
    const float v = in[base_d + lane];
    float vmax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) vmax = fmaxf(vmax, __shfl_down_sync(0xffffffffu, vmax, off));
    vmax = __shfl_sync(0xffffffffu, vmax, 0);
    const float d = vmax > 0.0f ? vmax / 127.0f : 1.0f;
    if (lane == 0) const_cast<__half*>(kv_q8_scales(dst, values))[at / KV_BLOCK] = __float2half(d);
    kv_q8_values(dst)[at + lane] = std::int8_t(__float2int_rn(v / d));
  } else {
    // q4_0: the low half-warp packs one byte per lane (values 2j and 2j + 1), a coalesced sixteen-byte store.
    const bool packs = lane < KV_BLOCK / 2;
    float v0 = 0.0f, v1 = 0.0f;
    if (packs) {
      v0 = in[base_d + 2 * lane];
      v1 = in[base_d + 2 * lane + 1];
    }
    float vmax = fmaxf(fabsf(v0), fabsf(v1));
    for (int off = 16; off > 0; off >>= 1) vmax = fmaxf(vmax, __shfl_down_sync(0xffffffffu, vmax, off));
    vmax = __shfl_sync(0xffffffffu, vmax, 0);
    const float d = vmax > 0.0f ? vmax / 8.0f : 1.0f;
    if (lane == 0) const_cast<__half*>(kv_q4_scales(dst, values))[at / KV_BLOCK] = __float2half(d);
    if (packs) {
      kv_q4_values(dst)[at / 2 + lane] = std::uint8_t(kv_q4_nibble(v0, d) | (kv_q4_nibble(v1, d) << 4));
    }
  }
}

// cache_rows < 0 means "the cache covers the whole capacity", the plain single-cache case.
PrefillAttnArgs normalised(const PrefillAttnArgs& args) {
  if (args.cache_rows >= 0) return args;
  PrefillAttnArgs a = args;
  a.cache_rows = args.max_pos;
  return a;
}

int tile_for(const PrefillAttnArgs& args) { return args.tile_q == 0 ? PREFILL_TILE_Q : args.tile_q; }

bool valid_core(const PrefillAttnArgs& args) {
  if (!args.q || !args.k_new || !args.v_new || !args.k_cache || !args.v_cache || !args.out) return false;
  if (args.n < 1 || args.n > PREFILL_MAX_N) return false;
  if (args.pos0 < 0 || args.pos0 + args.n > args.max_pos) return false;
  if (args.cache_rows <= 0) return false;
  if (args.pos_begin < 0 || args.pos_begin + args.cache_rows > args.max_pos) return false;
  // The cache holds `kv_heads` heads from `kv_head_base` up, and every query head of the range groups onto one
  // of them; a range whose heads group onto a head the cache does not hold would index outside the row.
  if (args.kv_heads < 1 || args.kv_heads > ATTN_KV_HEADS) return false;
  if (args.kv_head_base < 0 || args.kv_head_base + args.kv_heads > ATTN_KV_HEADS) return false;
  if (!(args.head_begin >= 0 && args.head_count > 0 && args.head_count <= ATTN_HEADS - args.head_begin)) {
    return false;
  }
  // The mma block runs whole GQA groups, so a head window has to start and end on a group boundary; the FFMA
  // blocks are per head and take any window.
  const bool is_group_mma = args.impl == kAttnMma || args.impl == kAttnMmaV2 || args.impl == kAttnMmaV2F16;
  if (is_group_mma && (args.head_begin % kGroup != 0 || args.head_count % kGroup != 0)) return false;
  const int first = args.head_begin / kGroup - args.kv_head_base;
  const int last = (args.head_begin + args.head_count - 1) / kGroup - args.kv_head_base;
  if (first < 0 || last >= args.kv_heads) return false;
  const int tile = tile_for(args);
  if (tile != PREFILL_TILE_Q && tile != PREFILL_TILE_Q_WIDE) return false;
  if (args.splits < 1 || args.splits > kMaxSplits) return false;
  return true;
}

// The split path writes one state per (head, query, split), so above one split it needs somewhere to put them.
bool valid_split(const PrefillAttnArgs& args) {
  if (!valid_core(args)) return false;
  if ((args.impl == kAttnMmaV2 || args.impl == kAttnMmaV2F16) && (!args.k_f16 || !args.v_f16)) return false;
  return args.splits == 1 || args.partial != nullptr;
}

// Thirty-two query rows to a 256-thread block (two blocks an SM) or sixty-four to a 512-thread one (one, the
// register file holds no second). Both are eight dims per lane and four queries per warp.
constexpr int kThreadsDefault = 32 * 8;
constexpr int kThreadsWide = 32 * 16;

template <KvType TK, KvType TV>
cudaError_t launch_flash(const PrefillAttnArgs& args, dim3 grid, int tile, cudaStream_t stream) {
  if (args.impl == kAttnMma) {
    // The score partials are dynamic shared memory: with the staged tile they are past the 48 KB static budget,
    // so the block opts in. The attribute is per function *and per device context*, and a launch under a card
    // that has not opted in fails with invalid-argument, so it is set once for whichever device is current.
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return cudaGetLastError();
    static bool configured[16] = {};
    if (device < 16 && !configured[device]) {
      const cudaError_t err = cudaFuncSetAttribute(prefill_flash_mma_kernel<TK, TV>,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   int(kMmaPartBytes));
      if (err != cudaSuccess) return err;
      configured[device] = true;
    }
    prefill_flash_mma_kernel<TK, TV><<<grid, kMmaThreads, kMmaPartBytes, stream>>>(args);
  } else if (tile == PREFILL_TILE_Q_WIDE) {
    prefill_flash_kernel<TK, TV, 16><<<grid, kThreadsWide, 0, stream>>>(args);
  } else {
    prefill_flash_kernel<TK, TV, 8><<<grid, kThreadsDefault, 0, stream>>>(args);
  }
  return cudaGetLastError();
}

}  // namespace

cudaError_t prefill_attention_store(const PrefillAttnArgs& in, cudaStream_t stream) {
  const PrefillAttnArgs args = normalised(in);
  if (!valid_core(args)) return cudaErrorInvalidValue;
  const dim3 grid(args.n * args.kv_heads);
  const int nblocks = int(grid.x);
  if (nblocks <= 0) return cudaErrorInvalidValue;
  switch (args.kv_type_k) {
    case KvType::Bf16: prefill_kv_store_kernel<KvType::Bf16><<<grid, kDim, 0, stream>>>(args, 0); break;
    case KvType::Q8_0: prefill_kv_store_kernel<KvType::Q8_0><<<grid, kDim, 0, stream>>>(args, 0); break;
    default: prefill_kv_store_kernel<KvType::Q4_0><<<grid, kDim, 0, stream>>>(args, 0); break;
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  switch (args.kv_type_v) {
    case KvType::Bf16: prefill_kv_store_kernel<KvType::Bf16><<<grid, kDim, 0, stream>>>(args, 1); break;
    case KvType::Q8_0: prefill_kv_store_kernel<KvType::Q8_0><<<grid, kDim, 0, stream>>>(args, 1); break;
    default: prefill_kv_store_kernel<KvType::Q4_0><<<grid, kDim, 0, stream>>>(args, 1); break;
  }
  return cudaGetLastError();
}

cudaError_t prefill_attention_dequant(const PrefillAttnArgs& in, cudaStream_t stream) {
  const PrefillAttnArgs args = normalised(in);
  if (!valid_core(args)) return cudaErrorInvalidValue;
  if (!args.k_f16 || !args.v_f16) return cudaErrorInvalidValue;
  const int hi_all = std::min(args.pos0 + args.n, args.pos_begin + args.cache_rows);
  const int used_rows = hi_all - args.pos_begin;
  if (used_rows <= 0) return cudaSuccess;
  const std::uint64_t values = std::uint64_t(args.cache_rows) * args.kv_heads * kDim;
  const dim3 grid((used_rows + 7) / 8, args.kv_heads);
  switch (args.kv_type_k) {
    case KvType::Bf16:
      prefill_kv_dequant_f16_kernel<KvType::Bf16>
          <<<grid, 256, 0, stream>>>(args.k_cache, static_cast<__half*>(args.k_f16), values, args.kv_heads, used_rows);
      break;
    case KvType::Q8_0:
      prefill_kv_dequant_f16_kernel<KvType::Q8_0>
          <<<grid, 256, 0, stream>>>(args.k_cache, static_cast<__half*>(args.k_f16), values, args.kv_heads, used_rows);
      break;
    default:
      prefill_kv_dequant_f16_kernel<KvType::Q4_0>
          <<<grid, 256, 0, stream>>>(args.k_cache, static_cast<__half*>(args.k_f16), values, args.kv_heads, used_rows);
      break;
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  switch (args.kv_type_v) {
    case KvType::Bf16:
      prefill_kv_dequant_f16_kernel<KvType::Bf16>
          <<<grid, 256, 0, stream>>>(args.v_cache, static_cast<__half*>(args.v_f16), values, args.kv_heads, used_rows);
      break;
    case KvType::Q8_0:
      prefill_kv_dequant_f16_kernel<KvType::Q8_0>
          <<<grid, 256, 0, stream>>>(args.v_cache, static_cast<__half*>(args.v_f16), values, args.kv_heads, used_rows);
      break;
    default:
      prefill_kv_dequant_f16_kernel<KvType::Q4_0>
          <<<grid, 256, 0, stream>>>(args.v_cache, static_cast<__half*>(args.v_f16), values, args.kv_heads, used_rows);
      break;
  }
  return cudaGetLastError();
}

cudaError_t prefill_attention_split(const PrefillAttnArgs& in, cudaStream_t stream) {
  const PrefillAttnArgs args = normalised(in);
  if (!valid_split(args)) return cudaErrorInvalidValue;
  if (args.impl == kAttnMmaV2 || args.impl == kAttnMmaV2F16) {
    const int tiles = (args.n + PREFILL_TILE_Q_V2 - 1) / PREFILL_TILE_Q_V2;
    const int groups = args.head_count / (ATTN_HEADS / ATTN_KV_HEADS);
    const dim3 grid(groups, args.splits, tiles);
    const int hi_all = std::min(args.pos0 + args.n, args.pos_begin + args.cache_rows);
    const int used_rows = std::max(1, hi_all - args.pos_begin);
    if (args.impl == kAttnMmaV2F16) {
      prefill_flash_v2_kernel<true><<<grid, kV2Threads, 0, stream>>>(args, used_rows);
    } else {
      prefill_flash_v2_kernel<false><<<grid, kV2Threads, 0, stream>>>(args, used_rows);
    }
    return cudaGetLastError();
  }
  // The mma block is one KV head's whole GQA group over PREFILL_TILE_Q_MMA query rows, so its grid walks the KV
  // slots the head window covers; the wide 64-row FFMA tile has no mma form, so it takes the narrow tile's grid.
  const int tile = args.impl == kAttnMma ? PREFILL_TILE_Q_MMA : tile_for(args);
  const int tiles = (args.n + tile - 1) / tile;
  const int groups = args.impl == kAttnMma ? args.head_count / (ATTN_HEADS / ATTN_KV_HEADS) : args.head_count;
  const dim3 grid(groups, args.splits, tiles);
  const KvType tk = args.kv_type_k;
  const KvType tv = args.kv_type_v;
  // One instantiation per (K, V) pair, so the measured loop carries only its own decode.
  if (tk == KvType::Bf16) {
    if (tv == KvType::Bf16) return launch_flash<KvType::Bf16, KvType::Bf16>(args, grid, tile, stream);
    if (tv == KvType::Q8_0) return launch_flash<KvType::Bf16, KvType::Q8_0>(args, grid, tile, stream);
    return launch_flash<KvType::Bf16, KvType::Q4_0>(args, grid, tile, stream);
  }
  if (tk == KvType::Q8_0) {
    if (tv == KvType::Bf16) return launch_flash<KvType::Q8_0, KvType::Bf16>(args, grid, tile, stream);
    if (tv == KvType::Q8_0) return launch_flash<KvType::Q8_0, KvType::Q8_0>(args, grid, tile, stream);
    return launch_flash<KvType::Q8_0, KvType::Q4_0>(args, grid, tile, stream);
  }
  if (tv == KvType::Bf16) return launch_flash<KvType::Q4_0, KvType::Bf16>(args, grid, tile, stream);
  if (tv == KvType::Q8_0) return launch_flash<KvType::Q4_0, KvType::Q8_0>(args, grid, tile, stream);
  return launch_flash<KvType::Q4_0, KvType::Q4_0>(args, grid, tile, stream);
}

cudaError_t prefill_attention_combine(const PrefillAttnArgs& in, cudaStream_t stream) {
  const PrefillAttnArgs args = normalised(in);
  if (!valid_split(args)) return cudaErrorInvalidValue;
  if (args.splits == 1) return cudaSuccess;  // the split kernel wrote `out` itself
  const dim3 grid(args.head_count, args.n);
  prefill_combine_kernel<<<grid, kDim, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t prefill_attention(const PrefillAttnArgs& in, cudaStream_t stream) {
  const PrefillAttnArgs args = normalised(in);
  if (!valid_split(args)) return cudaErrorInvalidValue;
  cudaError_t err = prefill_attention_store(args, stream);
  if (err != cudaSuccess) return err;
  if (args.impl == kAttnMmaV2 || args.impl == kAttnMmaV2F16) {
    err = prefill_attention_dequant(args, stream);
    if (err != cudaSuccess) return err;
  }
  err = prefill_attention_split(args, stream);
  if (err != cudaSuccess) return err;
  return prefill_attention_combine(args, stream);
}

namespace {

// Host mirror of the store kernel, per side, so the reference reads exactly the bytes the device wrote. `h` is
// the absolute KV head in src, `slot` its index inside the cache row.
void store_side_cpu(const float* src, void* dst, KvType type, int row, int h, int slot, int kv_heads,
                    int cache_rows) {
  if (type == KvType::Bf16) {
    for (int d = 0; d < kDim; ++d) {
      const std::size_t at = (std::size_t(row) * kv_heads + slot) * kDim + d;
      static_cast<__nv_bfloat16*>(dst)[at] = __float2bfloat16(src[h * kDim + d]);
    }
    return;
  }
  const std::uint64_t values = std::uint64_t(cache_rows) * kv_heads * kDim;
  for (int block = 0; block < kDim / KV_BLOCK; ++block) {
    float vmax = 0.0f;
    for (int i = 0; i < KV_BLOCK; ++i) vmax = std::max(vmax, std::fabs(src[h * kDim + block * KV_BLOCK + i]));
    const float d = vmax > 0.0f ? (type == KvType::Q4_0 ? vmax / 8.0f : vmax / 127.0f) : 1.0f;
    const std::size_t at = (std::size_t(row) * kv_heads + slot) * kDim + block * KV_BLOCK;
    if (type == KvType::Q8_0) {
      const_cast<__half*>(kv_q8_scales(dst, values))[at / KV_BLOCK] = __float2half(d);
      // rintf is round-to-nearest-even, which is what the device store's __float2int_rn does; lround would
      // round a half away from zero and write a byte the device does not.
      for (int i = 0; i < KV_BLOCK; ++i) {
        kv_q8_values(dst)[at + i] = std::int8_t(::rintf(src[h * kDim + block * KV_BLOCK + i] / d));
      }
    } else {
      const_cast<__half*>(kv_q4_scales(dst, values))[at / KV_BLOCK] = __float2half(d);
      // kv_q4_nibble is the kernel's own clamp and its round-to-nearest-even, so the mirror writes the bytes the
      // device writes: a block's extreme value quantises to 15, not to a wrapped 0.
      for (int i = 0; i < KV_BLOCK; i += 2) {
        kv_q4_values(dst)[(at + i) / 2] = std::uint8_t(kv_q4_nibble(src[h * kDim + block * KV_BLOCK + i], d) |
                                                       kv_q4_nibble(src[h * kDim + block * KV_BLOCK + i + 1], d)
                                                           << 4);
      }
    }
  }
}

double read_cpu(const void* base, KvType type, std::size_t index, std::uint64_t values) {
  if (type == KvType::Bf16) return double(__bfloat162float(static_cast<const __nv_bfloat16*>(base)[index]));
  if (type == KvType::Q4_0) {
    const std::uint8_t packed = kv_q4_values(base)[index / 2];
    const double q = double(int((packed >> (4 * (index & 1))) & 0xFu)) - 8.0;
    return q * double(__half2float(kv_q4_scales(base, values)[index / KV_BLOCK]));
  }
  return double(kv_q8_values(const_cast<void*>(base))[index]) *
         double(__half2float(kv_q8_scales(base, values)[index / KV_BLOCK]));
}

}  // namespace

void prefill_attention_cpu(const PrefillAttnArgs& in) {
  const PrefillAttnArgs args = normalised(in);
  if (!valid_core(args)) return;
  const std::uint64_t values = std::uint64_t(args.cache_rows) * args.kv_heads * kDim;
  for (int t = 0; t < args.n; ++t) {
    const int pos = args.pos0 + t;
    if (pos < args.pos_begin || pos >= args.pos_begin + args.cache_rows) continue;
    const float* kn = args.k_new + std::size_t(t) * ATTN_KV_HEADS * kDim;
    const float* vn = args.v_new + std::size_t(t) * ATTN_KV_HEADS * kDim;
    for (int slot = 0; slot < args.kv_heads; ++slot) {
      const int h = args.kv_head_base + slot;
      store_side_cpu(kn, args.k_cache, args.kv_type_k, pos - args.pos_begin, h, slot, args.kv_heads,
                     args.cache_rows);
      store_side_cpu(vn, args.v_cache, args.kv_type_v, pos - args.pos_begin, h, slot, args.kv_heads,
                     args.cache_rows);
    }
  }

  const double scale = 1.0 / std::sqrt(double(kDim));
  std::vector<double> score;
  for (int t = 0; t < args.n; ++t) {
    // The causal limit: query row t sees the cache up to and including its own position.
    const int limit = args.pos0 + t;
    score.assign(std::size_t(limit - args.pos_begin) + 1, 0.0);
    for (int hh = 0; hh < args.head_count; ++hh) {
      const int h = args.head_begin + hh;
      const int kh = h / kGroup - args.kv_head_base;
      const float* q = args.q + (std::size_t(t) * ATTN_HEADS + h) * kDim;
      double m = -INFINITY;
      for (int p = args.pos_begin; p <= limit; ++p) {
        const std::size_t row = (std::size_t(p - args.pos_begin) * args.kv_heads + kh) * kDim;
        double dot = 0.0;
        for (int d = 0; d < kDim; ++d) dot += double(q[d]) * read_cpu(args.k_cache, args.kv_type_k, row + d, values);
        score[std::size_t(p - args.pos_begin)] = dot * scale;
        m = std::max(m, score[std::size_t(p - args.pos_begin)]);
      }
      double sum = 0.0;
      for (int p = args.pos_begin; p <= limit; ++p) {
        double& s = score[std::size_t(p - args.pos_begin)];
        s = std::exp(s - m);
        sum += s;
      }
      for (int d = 0; d < kDim; ++d) {
        double acc = 0.0;
        for (int p = args.pos_begin; p <= limit; ++p) {
          const std::size_t row = (std::size_t(p - args.pos_begin) * args.kv_heads + kh) * kDim;
          acc += score[std::size_t(p - args.pos_begin)] * read_cpu(args.v_cache, args.kv_type_v, row + d, values);
        }
        args.out[(std::size_t(t) * ATTN_HEADS + h) * kDim + d] = float(acc / sum);
      }
    }
  }
}

}  // namespace oblinfer::arch::qwen35moe::kernels
