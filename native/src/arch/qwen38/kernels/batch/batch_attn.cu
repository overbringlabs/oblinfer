#include "arch/qwen38/kernels/batch/batch_attn.h"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <vector>

#include "arch/qwen38/kernels/batch/attn_mma.cuh"
#include "vision/qwen3vl/mrope.h"

namespace oblinfer::arch::qwen38::kernels {
namespace {

constexpr int kDim = ATTN_HEAD_DIM;  // 256 threads, one per output dim
constexpr int kWarps = kDim / 32;    // 8 warps
constexpr int kGroup = ATTN_HEADS / ATTN_KV_HEADS;
constexpr int kNewRow = ATTN_KV_HEADS * ATTN_HEAD_DIM;  // one position of k_new / v_new

// The lane mapping is the shipped single-token kernel's (kernels/attn/decode_attn.cu): sixteen dims per lane,
// sixteen lanes per stream, so a warp carries two independent streams and every cache load is a full
// sixteen-byte access, which is what measured 135 GB/s on this layout.
//
// What the two streams carry is what makes a verify block cheap. At n = 1 they are two cache positions. At
// n > 1 they are two *queries* over the same cache row: both halves read the row at the same address, the
// coalescer merges the duplicate request, and one load plus one int8 decode then serves two dots and two value
// updates. That is the whole reason a verify step costs about one cache pass per pair of queries instead of one
// pass per query, and it is why the queries are carried two at a time rather than all at once: four queries in
// one lane stream needs four accumulator sets of sixteen registers each (measured: 181 registers, one block per
// SM, and the pass went to four queries' worth of time), while a pair costs 64 and holds two blocks per SM.
constexpr int kLaneDims = 16;
constexpr int kPosLanes = kDim / kLaneDims;  // 16 lanes cover one position or one query
constexpr int kStreams = 32 / kPosLanes;     // 2 streams per warp
constexpr int kStepPos = kWarps * kStreams;  // 16 cache rows per block step, two per warp (n = 1)
constexpr int kQ8Words = kLaneDims / 4;      // int32 words of q8 values per lane
constexpr int kQ4Words = kLaneDims / 8;      // uint32 words of q4 nibbles per lane
constexpr int kBfWords = kLaneDims / 2;      // uint32 words of bf16 values per lane
static_assert(kLaneDims * kPosLanes == kDim, "the lanes of a warp must cover the head exactly");
static_assert(kStreams == 2 && (kStreams & (kStreams - 1)) == 0, "the score butterfly assumes two streams");
static_assert(kBfWords <= 8 && kQ8Words <= 8 && kQ4Words <= 8, "the load staging holds the wider bf16 case");

// exp() as one MUFU.EX2 rather than the nine-instruction range reduction of expf, which is what the loop spends
// its half-rate pipe on: two exponentials per (query, head, row). log2(e) is carried in two terms, as expf's
// own reduction does, so the exponent keeps fp32 accuracy — the scores stay rsqrt(256) * dot, exactly the
// reference's, and only the final base change is approximate.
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

// Four independent accumulator chains: a single chain of sixteen dependent multiplies serialises the score at
// one latency per value, and a block runs only two (HPAIR 2) or four (HPAIR 1) warps per scheduler.
template <int USED>
__device__ __forceinline__ float dot_q8(const std::uint32_t (&w)[8], const float (&q)[kLaneDims]) {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
  for (int u = 0; u < USED; ++u) {
    d0 = fmaf(q[u * 4 + 0], q8_byte(w[u], 0), d0);
    d1 = fmaf(q[u * 4 + 1], q8_byte(w[u], 8), d1);
    d2 = fmaf(q[u * 4 + 2], q8_byte(w[u], 16), d2);
    d3 = fmaf(q[u * 4 + 3], q8_byte(w[u], 24), d3);
  }
  return (d0 + d1) + (d2 + d3);
}
template <int USED>
__device__ __forceinline__ float dot_bf16(const std::uint32_t (&w)[8], const float (&q)[kLaneDims]) {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
  for (int u = 0; u < USED; u += 2) {
    d0 = fmaf(q[u * 2], bf16_lo(w[u]), d0);
    d1 = fmaf(q[u * 2 + 1], bf16_hi(w[u]), d1);
    d2 = fmaf(q[u * 2 + 2], bf16_lo(w[u + 1]), d2);
    d3 = fmaf(q[u * 2 + 3], bf16_hi(w[u + 1]), d3);
  }
  return (d0 + d1) + (d2 + d3);
}
template <int USED>
__device__ __forceinline__ float dot_q4(const std::uint32_t (&w)[8], const float (&q)[kLaneDims]) {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
  for (int u = 0; u < USED; ++u) {
#pragma unroll
    for (int b = 0; b < 8; b += 4) {
      d0 = fmaf(q[u * 8 + b + 0], q4_nibble(w[u], 4 * (b + 0)), d0);
      d1 = fmaf(q[u * 8 + b + 1], q4_nibble(w[u], 4 * (b + 1)), d1);
      d2 = fmaf(q[u * 8 + b + 2], q4_nibble(w[u], 4 * (b + 2)), d2);
      d3 = fmaf(q[u * 8 + b + 3], q4_nibble(w[u], 4 * (b + 3)), d3);
    }
  }
  return (d0 + d1) + (d2 + d3);
}
// acc = acc * corr + p * v in its two halves, so the rescale and the term the new row adds stay separate
// multiplies and the row scale of the V side folds into p.
__device__ __forceinline__ void acc_scale(float (&acc)[kLaneDims], float corr) {
#pragma unroll
  for (int j = 0; j < kLaneDims; ++j) acc[j] *= corr;
}
__device__ __forceinline__ void acc_add_q8(float (&acc)[kLaneDims], const std::uint32_t (&w)[8], float p) {
#pragma unroll
  for (int u = 0; u < kQ8Words; ++u) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int j = u * 4 + b;
      acc[j] = fmaf(p, q8_byte(w[u], 8 * b), acc[j]);
    }
  }
}
__device__ __forceinline__ void acc_add_q4(float (&acc)[kLaneDims], const std::uint32_t (&w)[8], float p) {
#pragma unroll
  for (int u = 0; u < kQ4Words; ++u) {
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int j = u * 8 + b;
      acc[j] = fmaf(p, q4_nibble(w[u], 4 * b), acc[j]);
    }
  }
}
__device__ __forceinline__ void acc_add_bf16(float (&acc)[kLaneDims], const std::uint32_t (&w)[8], float p) {
#pragma unroll
  for (int u = 0; u < kBfWords; ++u) {
    acc[u * 2] = fmaf(p, bf16_lo(w[u]), acc[u * 2]);
    acc[u * 2 + 1] = fmaf(p, bf16_hi(w[u]), acc[u * 2 + 1]);
  }
}
// Sum inside the sixteen-lane stream. The xor distances never cross the half-warp, so the full mask is the
// correct mask and needs no convergence bookkeeping.
//
// The two widest levels carry their rounding in a second term (Knuth's two-sum, added back once at the end).
// A q8_0 score is a few hundred fp32 units by then, so the plain butterfly alone rounded ~4e-5 of it — and a
// peaked softmax turns a score error into a proportional error on a weight, which is what put the verify block
// at 1.2e-5 against its FP64 oracle at width eight. Compensating the last two levels, where the partials are
// largest, took that to 4e-6 for 32 extra instructions per row.
__device__ __forceinline__ float lane_sum16(float v) {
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

// One lane's sixteen dims of one cache row as loaded: its K and V words plus the two block scales. Kept apart
// from the arithmetic so the step reads its operands from here.
struct KvStage {
  std::uint32_t kw[8];
  std::uint32_t vw[8];
  float ks = 1.0f;  // bf16 stores no block scale, and the multiplies by it are folded away
  float vs = 1.0f;
};

// The lane's sixteen dims of the row at global position `pos`, for every cache format: one aligned sixteen-,
// eight- or four-byte read per side, the width the q8_0 / q4_0 / bf16 layouts allow for sixteen dims. `band` is
// the global position of the cache's own row 0, so a banded cache indexes its rows from there; `kh` is the
// head's slot inside that cache, already offset by the cache's `kv_head_base`.
template <KvType TK, KvType TV>
__device__ __forceinline__ void load_kv(const std::uint64_t cache_values, int band, int kh, int kv_heads, int d0,
                                        int pos, const void* k_cache, const void* v_cache, KvStage& s) {
  const std::size_t at = (std::size_t(pos - band) * kv_heads + kh) * kDim + d0;

  if constexpr (TK == KvType::Q8_0) {
    const int4 r = *reinterpret_cast<const int4*>(kv_q8_values(const_cast<void*>(k_cache)) + at);
    s.kw[0] = unsigned(r.x);
    s.kw[1] = unsigned(r.y);
    s.kw[2] = unsigned(r.z);
    s.kw[3] = unsigned(r.w);
    s.ks = __half2float(kv_q8_scales(k_cache, cache_values)[at / KV_BLOCK]);
  } else if constexpr (TK == KvType::Q4_0) {
    const uint2 r = *reinterpret_cast<const uint2*>(kv_q4_values(k_cache) + at / 2);
    s.kw[0] = r.x;
    s.kw[1] = r.y;
    s.ks = __half2float(kv_q4_scales(k_cache, cache_values)[at / KV_BLOCK]);
  } else {
    const uint4* k4 = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(k_cache) + at);
    const uint4 a = k4[0], b = k4[1];
    s.kw[0] = a.x;
    s.kw[1] = a.y;
    s.kw[2] = a.z;
    s.kw[3] = a.w;
    s.kw[4] = b.x;
    s.kw[5] = b.y;
    s.kw[6] = b.z;
    s.kw[7] = b.w;
  }
  if constexpr (TV == KvType::Q8_0) {
    const int4 r = *reinterpret_cast<const int4*>(kv_q8_values(const_cast<void*>(v_cache)) + at);
    s.vw[0] = unsigned(r.x);
    s.vw[1] = unsigned(r.y);
    s.vw[2] = unsigned(r.z);
    s.vw[3] = unsigned(r.w);
    s.vs = __half2float(kv_q8_scales(v_cache, cache_values)[at / KV_BLOCK]);
  } else if constexpr (TV == KvType::Q4_0) {
    const uint2 r = *reinterpret_cast<const uint2*>(kv_q4_values(v_cache) + at / 2);
    s.vw[0] = r.x;
    s.vw[1] = r.y;
    s.vs = __half2float(kv_q4_scales(v_cache, cache_values)[at / KV_BLOCK]);
  } else {
    const uint4* v4 = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(v_cache) + at);
    const uint4 a = v4[0], b = v4[1];
    s.vw[0] = a.x;
    s.vw[1] = a.y;
    s.vw[2] = a.z;
    s.vw[3] = a.w;
    s.vw[4] = b.x;
    s.vw[5] = b.y;
    s.vw[6] = b.z;
    s.vw[7] = b.w;
  }
}

// The running state of the streams a lane serves: one (m, l, acc[16]) per query head of the block.
template <int PAIR>
struct StreamState {
  float q[PAIR][kLaneDims];
  float acc[PAIR][kLaneDims];
  float m[PAIR];
  float l[PAIR];
};

// One cache row against the state: one dot and one value update per head of the block, from a single decode of
// the row. `live` is false for a query that may not see this row (the causal tail of a verify block) or for the
// padding stream of an odd n; an absent row leaves the state exactly as it found it, which is what keeps the
// block-wide merge uniform.
template <KvType TK, KvType TV, int PAIR>
__device__ __forceinline__ void stream_step(const KvStage& in, bool live, float scale, StreamState<PAIR>& st) {
  float score[PAIR], corr[PAIR], px[PAIR];
#pragma unroll
  for (int hh = 0; hh < PAIR; ++hh) {
    float dot;
    if constexpr (TK == KvType::Q8_0) dot = dot_q8<kQ8Words>(in.kw, st.q[hh]) * in.ks;
    else if constexpr (TK == KvType::Q4_0) dot = dot_q4<kQ4Words>(in.kw, st.q[hh]) * in.ks;
    else dot = dot_bf16<kBfWords>(in.kw, st.q[hh]);
    score[hh] = lane_sum16(dot) * scale;
  }
#pragma unroll
  for (int hh = 0; hh < PAIR; ++hh) {
    const float m_new = live ? fmaxf(st.m[hh], score[hh]) : st.m[hh];
    corr[hh] = live ? exp_fast(st.m[hh] - m_new) : 1.0f;
    px[hh] = live ? exp_fast(score[hh] - m_new) : 0.0f;
    st.l[hh] = st.l[hh] * corr[hh] + px[hh];
    st.m[hh] = m_new;
  }
#pragma unroll
  for (int hh = 0; hh < PAIR; ++hh) acc_scale(st.acc[hh], corr[hh]);
#pragma unroll
  for (int hh = 0; hh < PAIR; ++hh) {
    const float pv = px[hh] * in.vs;
    if constexpr (TV == KvType::Q8_0) acc_add_q8(st.acc[hh], in.vw, pv);
    else if constexpr (TV == KvType::Q4_0) acc_add_q4(st.acc[hh], in.vw, pv);
    else acc_add_bf16(st.acc[hh], in.vw, pv);
  }
}

// Store one new row into the cache's own window: grid (n * kv_heads), one block per (position, KV head slot of
// the cache), 256 threads over the 256 dims. One warp per 32-value block for the block formats, one thread per
// dim for bf16, so the block scale and the values it covers never leave the warp. A band that does not hold the
// row has nothing to write, and the band that holds it stores it. The cache row holds the head's slot, the
// source row holds the absolute head: a one-head cache stores `kv_head_base`'s row of k_new / v_new.
template <KvType TYPE, int SIDE>
__global__ __launch_bounds__(kDim) void batch_kv_store_kernel(const BatchAttnArgs args) {
  const int t = blockIdx.x / args.kv_heads;
  const int h_slot = blockIdx.x % args.kv_heads;
  const int h = args.kv_stride_heads == args.kv_heads ? h_slot : (args.kv_head_base + h_slot);
  const float* in = (SIDE == 0 ? args.k_new : args.v_new) + (std::size_t(t) * args.kv_stride_heads + h) * kDim;
  void* dst = SIDE == 0 ? args.k_cache : args.v_cache;
  const int pos = args.pos0 + t;
  if (pos < args.pos_begin || pos >= args.pos_begin + args.cache_rows) return;
  const int row = pos - args.pos_begin;
  const std::uint64_t values = std::uint64_t(args.cache_rows) * args.kv_heads * kDim;

  if constexpr (TYPE == KvType::Bf16) {
    const std::size_t at = (std::size_t(row) * args.kv_heads + h_slot) * kDim + threadIdx.x;
    static_cast<__nv_bfloat16*>(dst)[at] = __float2bfloat16(in[threadIdx.x]);
    return;
  }

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int base_d = warp * KV_BLOCK;
  if constexpr (TYPE == KvType::Q8_0) {
    const float v = in[base_d + lane];
    float vmax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) vmax = fmaxf(vmax, __shfl_down_sync(0xffffffffu, vmax, off));
    vmax = __shfl_sync(0xffffffffu, vmax, 0);
    const float d = vmax > 0.0f ? vmax / 127.0f : 1.0f;
    const std::size_t at = (std::size_t(row) * args.kv_heads + h_slot) * kDim + base_d;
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
    const std::size_t at = (std::size_t(row) * args.kv_heads + h_slot) * kDim + base_d;
    if (lane == 0) const_cast<__half*>(kv_q4_scales(dst, values))[at / KV_BLOCK] = __float2half(d);
    if (packs) {
      kv_q4_values(dst)[at / 2 + lane] = std::uint8_t(kv_q4_nibble(v0, d) | (kv_q4_nibble(v1, d) << 4));
    }
  }
}

// One block per (head, column) and one per pair of queries: the block's two streams verify two queries over the
// same rows, and blockIdx.z picks the pair. Each stream walks its own share of the column, so the whole block
// reads the column once per pair of queries.
template <KvType TK, KvType TV, int PAIR>
__global__ __launch_bounds__(kDim, 2) void batch_verify_kernel(const BatchAttnArgs args) {
  const int h_local = int(blockIdx.x) * PAIR;
  const int h0 = args.head_begin + h_local;
  const int kh = h0 / kGroup - args.kv_head_base;  // slot of the head this block groups onto, inside this cache
  const int split = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub = lane / kPosLanes;             // which of the warp's two streams this lane is on
  const int d0 = (lane % kPosLanes) * kLaneDims;  // this lane's sixteen dims, the same in both streams
  const std::uint64_t cache_values = std::uint64_t(args.cache_rows) * args.kv_heads * kDim;

  // Slice-2 (reviews/20261201, T-20261130-02): bands are ABSOLUTE — per_split derives from max_pos,
  // never from the window end. count=pos0+n used to move every boundary when n changed, which made
  // row answers width-dependent (unify4's 11/600, the E(3)/E(4) incomparability). The row clip below
  // keeps causality; the band grid is a property of the cache, shared by decode, verify and flash.
  const int count = args.pos0 + args.n;  // cache positions 0..pos0+n-1 are in scope
  const int per_split = (args.max_pos + args.splits - 1) / args.splits;
  const int begin = split * per_split;
  const int end = min(count, begin + per_split);
  const int lo = max(begin, args.pos_begin);
  const int hi = min(end, args.pos_begin + args.cache_rows);
  const int col_end = args.col_end < 0 ? args.splits : args.col_end;

  // Slice-2: ONE shape for all widths. n = 1 used to run the decode two-halves-of-one-query interleaving
  // (different column walk + a tail shuffle merge: the last width-dependent residue, ~1e-6 recombination,
  // unit-proved non-bitwise vs n>1). Now n = 1 is the n>1 walk with stream 1 dead: row t's accumulation is
  // a property of (block, split) alone, bitwise for any n — this is what makes plain (n=1) and committed
  // verify rows share bits, the contract D-20261130-01 needs.
  const int pair = int(blockIdx.z) * kStreams;
  const int t = pair + sub;
  const bool dead = t >= args.n;

  // The states this block writes: one per (head of the block, split), all n queries inside each.
  BatchSplitState* st[PAIR];
#pragma unroll
  for (int hh = 0; hh < PAIR; ++hh) st[hh] = args.partial + std::size_t(h_local + hh) * args.splits + split;

  // A block outside this launch's column window, or outside the cache this launch reads, writes the empty
  // state the combine skips: the other band's launch owns that column. Only the queries this block owns are
  // written, and both halves write the same values at n = 1, where they are the two streams of one query.
  if (split < args.col_begin || split >= col_end || begin >= end || lo >= hi) {
    if (!dead) {
      if (lane % kPosLanes == 0) {
#pragma unroll
        for (int hh = 0; hh < PAIR; ++hh) {
          st[hh]->m[t] = -INFINITY;
          st[hh]->l[t] = 0.0f;
        }
      }
#pragma unroll
      for (int hh = 0; hh < PAIR; ++hh) st[hh]->acc[t * kDim + threadIdx.x] = 0.0f;
    }
    return;
  }

  const float scale = rsqrtf(float(kDim));  // the reference's score scale, an exact power of two

  StreamState<PAIR> s;
  const int tq = dead ? args.n - 1 : t;  // a dead stream reads a live query so no load leaves the block
#pragma unroll
  for (int hh = 0; hh < PAIR; ++hh) {
    const int qh = args.q_stride_heads == args.head_count ? (h_local + hh) : (h0 + hh);
    const float* qp = args.q + (std::size_t(tq) * args.q_stride_heads + qh) * kDim + d0;
#pragma unroll
    for (int j = 0; j < kLaneDims; ++j) s.q[hh][j] = qp[j];
    s.m[hh] = -INFINITY;
    s.l[hh] = 0.0f;
#pragma unroll
    for (int j = 0; j < kLaneDims; ++j) s.acc[hh][j] = 0.0f;
  }

  // The rows below the first query's own position are visible to every query of the block, so the steady loop
  // carries no position test at all; at most n rows at the end of the last column need the causal predicate.
  // The step index is warp-uniform in both shapes and the stream's row is its own offset from it, so a stream
  // that runs out of column stays inside the warp: the score butterfly is a full-warp shuffle, and a stream
  // that left the loop early would hang it.
  const int rows = hi - lo;
  const int visible = max(0, min(rows, args.pos0 - lo));
  KvStage stage;
  {
    // Slice-2: the single shape for every n (was `if (args.n > 1)`, with a decode-shape else for n=1).
    // A lane here carries one query, so a warp step advances one row; two rows are staged before either is used
    // so a step's waits overlap the arithmetic of the row already loaded, the way the decode shape's two
    // position streams do. The rows are applied in the same order as one at a time, so the sums are unchanged.
    KvStage stage2;
    int i = warp;
    for (; i + kWarps < visible; i += 2 * kWarps) {
      load_kv<TK, TV>(cache_values, args.pos_begin, kh, args.kv_heads, d0, lo + i, args.k_cache, args.v_cache,
                      stage);
      load_kv<TK, TV>(cache_values, args.pos_begin, kh, args.kv_heads, d0, lo + i + kWarps, args.k_cache,
                      args.v_cache, stage2);
      stream_step<TK, TV, PAIR>(stage, !dead, scale, s);
      stream_step<TK, TV, PAIR>(stage2, !dead, scale, s);
    }
    for (; i < visible; i += kWarps) {
      load_kv<TK, TV>(cache_values, args.pos_begin, kh, args.kv_heads, d0, lo + i, args.k_cache, args.v_cache,
                      stage);
      stream_step<TK, TV, PAIR>(stage, !dead, scale, s);
    }
    for (; i < rows; i += kWarps) {
      const int p = lo + i;
      load_kv<TK, TV>(cache_values, args.pos_begin, kh, args.kv_heads, d0, p, args.k_cache, args.v_cache, stage);
      stream_step<TK, TV, PAIR>(stage, !dead && p <= args.pos0 + t, scale, s);
    }
  }

  __shared__ float s_m[PAIR][kWarps];
  __shared__ float s_l[PAIR][kWarps];
  __shared__ float s_max[PAIR], s_total[PAIR];
  __shared__ float s_acc[PAIR][kWarps][kDim];

  // Slice-2: every width merges the same way. Each stream is one query (or dead), so the block merges one
  // stream at a time through the shared stage. The old n = 1 half-query shuffle merge is gone — it was the
  // last width-dependent recombination in this kernel.
  for (int rr = 0; rr < kStreams; ++rr) {
    const int tt = pair + rr;
    const bool writer = (sub == rr);
#pragma unroll
    for (int hh = 0; hh < PAIR; ++hh) {
      if (writer && lane == rr * kPosLanes) {
        s_m[hh][warp] = s.m[hh];
        s_l[hh][warp] = s.l[hh];
      }
      if (writer) {  // one half-warp writes the merged head: 16 lanes x 16 dims = 256
#pragma unroll
        for (int j = 0; j < kLaneDims; ++j) s_acc[hh][warp][d0 + j] = s.acc[hh][j];
      }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
#pragma unroll
      for (int hh = 0; hh < PAIR; ++hh) {
        float M = -INFINITY;
        for (int w = 0; w < kWarps; ++w) M = fmaxf(M, s_m[hh][w]);
        float L = 0.0f;
        for (int w = 0; w < kWarps; ++w) L += s_l[hh][w] * exp_fast(s_m[hh][w] - M);
        s_max[hh] = M;
        s_total[hh] = L;
      }
    }
    __syncthreads();

    if (tt < BATCH_MAX) {
#pragma unroll
      for (int hh = 0; hh < PAIR; ++hh) {
        double total = 0.0;
        for (int w = 0; w < kWarps; ++w) {
          total += double(s_acc[hh][w][threadIdx.x]) * double(exp_fast(s_m[hh][w] - s_max[hh]));
        }
        st[hh]->acc[tt * kDim + threadIdx.x] = float(total);
        if (threadIdx.x == 0) {
          st[hh]->m[tt] = s_max[hh];
          st[hh]->l[tt] = s_total[hh];
        }
      }
    }
    __syncthreads();  // the stage is reused by the other query of the pair
  }
}

// ---------------------------------------------------------------------------------------------------------
// The four-query shape: n <= 4 in one z block, so a cache row is fetched once for the whole verify block instead
// of once per query pair.
//
// Why the pair shape above is not enough at n = 4: its two streams are two queries, so one block serves two of
// them and the grid needs a second z block for the other two. Both blocks walk the whole column, so the row is
// fetched and its q8 bytes decoded twice, which is the depth term of the step at long context.
//
// The mapping: eight lanes per query instead of sixteen, so four query streams fit in one warp and all four read
// the same row at the same address. The coalescer merges the four duplicate requests into one set of transactions.
// The byte decode is not shared: each lane still extracts its own 32 values, so the decoded work per
// (query, head, row) is 256 / PAIR = 128 values in both shapes, and both heads of a pair stay on every stream
// (PAIR 2). What the shape removes is the second column pass the pair shape's second z block makes, not any
// arithmetic.
//
// DISCLOSURE — the reduction order changes. A lane now owns 32 dims, so a per-query dot reduces over eight lanes
// of 32 values, where the single-token kernel and the pair shape reduce over sixteen lanes of 16. The sums are
// grouped differently (8 x 32 against 16 x 16, with the two widest shuffle levels compensated as before), so
// this path is NOT bit-identical to either one and a token stream can flip where it sits on a near-tie. ids
// equivalence is a flip-rate question here, not a bitwise one: the unit test measures max |new - pair| at depth
// beside the fp64 error, and the model-level ids gate is what decides it.
//
// What the wider stream set costs, measured: 128 registers for two q vectors and two accumulator sets, against
// 64 in the pair shape. ptxas lands at 238-255, so the block runs one per SM — eight resident warps, against the
// pair shape's two blocks and sixteen. The pass is latency-limited at long context, so half the rows in flight
// costs about what the halved traffic saves: 0.91x at n = 4 on a 5060 Ti, 0.34 ms of the 4.1 ms launch. Where a
// card has the latency headroom to keep the rows in flight anyway, the halved traffic is free; where it does not,
// it is not. The rate table in test_qwen38_batch_attn4 is the evidence, and the dispatch below is a width test
// because at n <= 2 the pair shape has one z block already and there is nothing to remove.
constexpr int kLaneDims4 = kDim / 8;           // 32 dims per lane
constexpr int kPosLanes4 = kDim / kLaneDims4;  // 8 lanes cover one query
constexpr int kStreams4 = 32 / kPosLanes4;     // 4 query streams per warp
constexpr int kQ8Words4 = kLaneDims4 / 4;      // 8 int32 words of q8 values per lane
constexpr int kQ4Words4 = kLaneDims4 / 8;      // 4 uint32 words of q4 nibbles per lane
constexpr int kBfWords4 = kLaneDims4 / 2;      // 16 uint32 words of bf16 values per lane
static_assert(kLaneDims4 * kPosLanes4 == kDim, "eight lanes must cover the head exactly");
static_assert(kStreams4 == 4, "the four-query shape carries four streams");

template <int USED>
__device__ __forceinline__ float dot_q8_w(const std::uint32_t (&w)[16], const float (&q)[kLaneDims4]) {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
  for (int u = 0; u < USED; ++u) {
    d0 = fmaf(q[u * 4 + 0], q8_byte(w[u], 0), d0);
    d1 = fmaf(q[u * 4 + 1], q8_byte(w[u], 8), d1);
    d2 = fmaf(q[u * 4 + 2], q8_byte(w[u], 16), d2);
    d3 = fmaf(q[u * 4 + 3], q8_byte(w[u], 24), d3);
  }
  return (d0 + d1) + (d2 + d3);
}
template <int USED>
__device__ __forceinline__ float dot_bf16_w(const std::uint32_t (&w)[16], const float (&q)[kLaneDims4]) {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
  for (int u = 0; u < USED; u += 2) {
    d0 = fmaf(q[u * 2], bf16_lo(w[u]), d0);
    d1 = fmaf(q[u * 2 + 1], bf16_hi(w[u]), d1);
    d2 = fmaf(q[u * 2 + 2], bf16_lo(w[u + 1]), d2);
    d3 = fmaf(q[u * 2 + 3], bf16_hi(w[u + 1]), d3);
  }
  return (d0 + d1) + (d2 + d3);
}
template <int USED>
__device__ __forceinline__ float dot_q4_w(const std::uint32_t (&w)[16], const float (&q)[kLaneDims4]) {
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
  for (int u = 0; u < USED; ++u) {
#pragma unroll
    for (int b = 0; b < 8; b += 4) {
      d0 = fmaf(q[u * 8 + b + 0], q4_nibble(w[u], 4 * (b + 0)), d0);
      d1 = fmaf(q[u * 8 + b + 1], q4_nibble(w[u], 4 * (b + 1)), d1);
      d2 = fmaf(q[u * 8 + b + 2], q4_nibble(w[u], 4 * (b + 2)), d2);
      d3 = fmaf(q[u * 8 + b + 3], q4_nibble(w[u], 4 * (b + 3)), d3);
    }
  }
  return (d0 + d1) + (d2 + d3);
}
__device__ __forceinline__ void acc_scale4(float (&acc)[kLaneDims4], float corr) {
#pragma unroll
  for (int j = 0; j < kLaneDims4; ++j) acc[j] *= corr;
}
__device__ __forceinline__ void acc_add_q8_w(float (&acc)[kLaneDims4], const std::uint32_t (&w)[16], float p) {
#pragma unroll
  for (int u = 0; u < kQ8Words4; ++u) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int j = u * 4 + b;
      acc[j] = fmaf(p, q8_byte(w[u], 8 * b), acc[j]);
    }
  }
}
__device__ __forceinline__ void acc_add_q4_w(float (&acc)[kLaneDims4], const std::uint32_t (&w)[16], float p) {
#pragma unroll
  for (int u = 0; u < kQ4Words4; ++u) {
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int j = u * 8 + b;
      acc[j] = fmaf(p, q4_nibble(w[u], 4 * b), acc[j]);
    }
  }
}
__device__ __forceinline__ void acc_add_bf16_w(float (&acc)[kLaneDims4], const std::uint32_t (&w)[16], float p) {
#pragma unroll
  for (int u = 0; u < kBfWords4; ++u) {
    acc[u * 2] = fmaf(p, bf16_lo(w[u]), acc[u * 2]);
    acc[u * 2 + 1] = fmaf(p, bf16_hi(w[u]), acc[u * 2 + 1]);
  }
}
// Sum inside the eight-lane group that owns one query. Every xor distance stays inside the group, so the full
// mask is the correct mask; the two widest levels carry their rounding in a second term, as lane_sum16 does,
// because a peaked softmax turns a score error into a proportional weight error.
__device__ __forceinline__ float lane_sum8(float v) {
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

struct KvStage4 {
  std::uint32_t kw[16];
  std::uint32_t vw[16];
  float ks = 1.0f;  // bf16 stores no block scale, and the multiplies by it are folded away
  float vs = 1.0f;
};

// The lane's 32 dims of one cache row, for every cache format: two sixteen-byte reads for q8_0, one for q4_0,
// four for bf16. at is a multiple of 32 values, so all 32 dims sit inside one 32-value block and one scale.
template <KvType TK, KvType TV>
__device__ __forceinline__ void load_kv4(const std::uint64_t cache_values, int band, int kh, int kv_heads, int d0,
                                         int pos, const void* k_cache, const void* v_cache, KvStage4& s) {
  const std::size_t at = (std::size_t(pos - band) * kv_heads + kh) * kDim + d0;

  if constexpr (TK == KvType::Q8_0) {
    const std::int8_t* base = kv_q8_values(const_cast<void*>(k_cache)) + at;
    const int4 a = *reinterpret_cast<const int4*>(base);
    const int4 b = *reinterpret_cast<const int4*>(base + 16);
    s.kw[0] = unsigned(a.x);
    s.kw[1] = unsigned(a.y);
    s.kw[2] = unsigned(a.z);
    s.kw[3] = unsigned(a.w);
    s.kw[4] = unsigned(b.x);
    s.kw[5] = unsigned(b.y);
    s.kw[6] = unsigned(b.z);
    s.kw[7] = unsigned(b.w);
    s.ks = __half2float(kv_q8_scales(k_cache, cache_values)[at / KV_BLOCK]);
  } else if constexpr (TK == KvType::Q4_0) {
    const uint4 r = *reinterpret_cast<const uint4*>(kv_q4_values(const_cast<void*>(k_cache)) + at / 2);
    s.kw[0] = r.x;
    s.kw[1] = r.y;
    s.kw[2] = r.z;
    s.kw[3] = r.w;
    s.ks = __half2float(kv_q4_scales(k_cache, cache_values)[at / KV_BLOCK]);
  } else {
    const uint4* k4 = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(k_cache) + at);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 a = k4[q];
      s.kw[q * 4 + 0] = a.x;
      s.kw[q * 4 + 1] = a.y;
      s.kw[q * 4 + 2] = a.z;
      s.kw[q * 4 + 3] = a.w;
    }
  }
  if constexpr (TV == KvType::Q8_0) {
    const std::int8_t* base = kv_q8_values(const_cast<void*>(v_cache)) + at;
    const int4 a = *reinterpret_cast<const int4*>(base);
    const int4 b = *reinterpret_cast<const int4*>(base + 16);
    s.vw[0] = unsigned(a.x);
    s.vw[1] = unsigned(a.y);
    s.vw[2] = unsigned(a.z);
    s.vw[3] = unsigned(a.w);
    s.vw[4] = unsigned(b.x);
    s.vw[5] = unsigned(b.y);
    s.vw[6] = unsigned(b.z);
    s.vw[7] = unsigned(b.w);
    s.vs = __half2float(kv_q8_scales(v_cache, cache_values)[at / KV_BLOCK]);
  } else if constexpr (TV == KvType::Q4_0) {
    const uint4 r = *reinterpret_cast<const uint4*>(kv_q4_values(const_cast<void*>(v_cache)) + at / 2);
    s.vw[0] = r.x;
    s.vw[1] = r.y;
    s.vw[2] = r.z;
    s.vw[3] = r.w;
    s.vs = __half2float(kv_q4_scales(v_cache, cache_values)[at / KV_BLOCK]);
  } else {
    const uint4* v4 = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(v_cache) + at);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 a = v4[q];
      s.vw[q * 4 + 0] = a.x;
      s.vw[q * 4 + 1] = a.y;
      s.vw[q * 4 + 2] = a.z;
      s.vw[q * 4 + 3] = a.w;
    }
  }
}

// One lane's stream: one query, both heads of the pair, its own 32-dim slice of every accumulator.
struct StreamState4 {
  float q[2][kLaneDims4];
  float acc[2][kLaneDims4];
  float m[2];
  float l[2];
};

template <KvType TK, KvType TV>
__device__ __forceinline__ void stream_step4(const KvStage4& in, bool live, float scale, StreamState4& st) {
  float score[2], corr[2], px[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    float dot;
    if constexpr (TK == KvType::Q8_0) dot = dot_q8_w<kQ8Words4>(in.kw, st.q[hh]) * in.ks;
    else if constexpr (TK == KvType::Q4_0) dot = dot_q4_w<kQ4Words4>(in.kw, st.q[hh]) * in.ks;
    else dot = dot_bf16_w<kBfWords4>(in.kw, st.q[hh]);
    score[hh] = lane_sum8(dot) * scale;
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const float m_new = live ? fmaxf(st.m[hh], score[hh]) : st.m[hh];
    corr[hh] = live ? exp_fast(st.m[hh] - m_new) : 1.0f;
    px[hh] = live ? exp_fast(score[hh] - m_new) : 0.0f;
    st.l[hh] = st.l[hh] * corr[hh] + px[hh];
    st.m[hh] = m_new;
  }
  // The running max stops moving after the first rows of a column, and then the correction is exactly 1: rescaling
  // by it is 32 multiplies per (head, lane) for a step that does nothing. The shipped decode kernel votes on it
  // and the vote is what keeps that block out of the steady state; the value is unchanged either way, since a
  // multiply by exactly 1.0 is exact.
  bool rescale = false;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) rescale |= (corr[hh] != 1.0f);
  if (__any_sync(0xffffffffu, rescale)) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) acc_scale4(st.acc[hh], corr[hh]);
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const float pv = px[hh] * in.vs;
    if constexpr (TV == KvType::Q8_0) acc_add_q8_w(st.acc[hh], in.vw, pv);
    else if constexpr (TV == KvType::Q4_0) acc_add_q4_w(st.acc[hh], in.vw, pv);
    else acc_add_bf16_w(st.acc[hh], in.vw, pv);
  }
}

// One block per (head pair, split): four query streams, one cache row per warp step. A stream that carries a
// query past n is dead — it keeps the warp uniform (the score butterfly is a warp shuffle) and its contribution
// is selected away, so the merge below sees only live states.
template <KvType TK, KvType TV>
__global__ __launch_bounds__(kDim, 1) void batch_verify4_kernel(const BatchAttnArgs args) {
  constexpr int PAIR = 2;
  const int h_local = int(blockIdx.x) * PAIR;
  const int h0 = args.head_begin + h_local;
  const int kh = h0 / kGroup - args.kv_head_base;  // slot of the head this block groups onto, inside this cache
  const int split = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub = lane / kPosLanes4;              // the query this lane serves
  const int d0 = (lane % kPosLanes4) * kLaneDims4;  // this lane's 32 dims, the same in every stream
  const std::uint64_t cache_values = std::uint64_t(args.cache_rows) * args.kv_heads * kDim;

  const int count = args.pos0 + args.n;
  const int per_split = (args.max_pos + args.splits - 1) / args.splits;  // slice-2 absolute bands
  const int begin = split * per_split;
  const int end = min(count, begin + per_split);
  const int lo = max(begin, args.pos_begin);
  const int hi = min(end, args.pos_begin + args.cache_rows);
  const int col_end = args.col_end < 0 ? args.splits : args.col_end;

  const int t = sub;
  const bool dead = t >= args.n;

  BatchSplitState* st[PAIR];
#pragma unroll
  for (int hh = 0; hh < PAIR; ++hh) st[hh] = args.partial + std::size_t(h_local + hh) * args.splits + split;

  if (split < args.col_begin || split >= col_end || begin >= end || lo >= hi) {
    if (!dead) {
      if (lane % kPosLanes4 == 0) {
#pragma unroll
        for (int hh = 0; hh < PAIR; ++hh) {
          st[hh]->m[t] = -INFINITY;
          st[hh]->l[t] = 0.0f;
        }
      }
#pragma unroll
      for (int hh = 0; hh < PAIR; ++hh) st[hh]->acc[t * kDim + threadIdx.x] = 0.0f;
    }
    return;
  }

  const float scale = rsqrtf(float(kDim));  // the reference's score scale, an exact power of two

  StreamState4 s;
  const int tq = dead ? args.n - 1 : t;  // a dead stream reads a live query so no load leaves the block
#pragma unroll
  for (int hh = 0; hh < PAIR; ++hh) {
    const int qh = args.q_stride_heads == args.head_count ? (h_local + hh) : (h0 + hh);
    const float* qp = args.q + (std::size_t(tq) * args.q_stride_heads + qh) * kDim + d0;
#pragma unroll
    for (int j = 0; j < kLaneDims4; ++j) s.q[hh][j] = qp[j];
    s.m[hh] = -INFINITY;
    s.l[hh] = 0.0f;
#pragma unroll
    for (int j = 0; j < kLaneDims4; ++j) s.acc[hh][j] = 0.0f;
  }

  // Rows below the first query's own position are visible to every query of the block, so the steady loop carries
  // no position test; at most n rows at the end of the last column need the causal predicate. One row per warp
  // step, two staged before either is used so the load's wait overlaps the row already in the arithmetic.
  const int rows = hi - lo;
  const int visible = max(0, min(rows, args.pos0 - lo));
  KvStage4 stage, stage2;
  int i = warp;
  for (; i + kWarps < visible; i += 2 * kWarps) {
    load_kv4<TK, TV>(cache_values, args.pos_begin, kh, args.kv_heads, d0, lo + i, args.k_cache, args.v_cache,
                     stage);
    load_kv4<TK, TV>(cache_values, args.pos_begin, kh, args.kv_heads, d0, lo + i + kWarps, args.k_cache,
                     args.v_cache, stage2);
    stream_step4<TK, TV>(stage, !dead, scale, s);
    stream_step4<TK, TV>(stage2, !dead, scale, s);
  }
  for (; i < visible; i += kWarps) {
    load_kv4<TK, TV>(cache_values, args.pos_begin, kh, args.kv_heads, d0, lo + i, args.k_cache, args.v_cache,
                     stage);
    stream_step4<TK, TV>(stage, !dead, scale, s);
  }
  for (; i < rows; i += kWarps) {
    const int p = lo + i;
    load_kv4<TK, TV>(cache_values, args.pos_begin, kh, args.kv_heads, d0, p, args.k_cache, args.v_cache, stage);
    stream_step4<TK, TV>(stage, !dead && p <= args.pos0 + t, scale, s);
  }

  __shared__ float s_m[PAIR][kWarps];
  __shared__ float s_l[PAIR][kWarps];
  __shared__ float s_max[PAIR], s_total[PAIR];
  __shared__ float s_acc[PAIR][kWarps][kDim];

  // One round per query row: the stream that carries it stages its state, the block merges the eight warps into
  // the query's slot. The shared stage is 2 x 8 x 256 floats, so the rows take it in turn.
  const int rounds = args.n;
  for (int rr = 0; rr < rounds; ++rr) {
    const bool writer = (sub == rr);
#pragma unroll
    for (int hh = 0; hh < PAIR; ++hh) {
      if (writer && lane == rr * kPosLanes4) {
        s_m[hh][warp] = s.m[hh];
        s_l[hh][warp] = s.l[hh];
      }
      if (writer) {
#pragma unroll
        for (int j = 0; j < kLaneDims4; ++j) s_acc[hh][warp][d0 + j] = s.acc[hh][j];
      }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
#pragma unroll
      for (int hh = 0; hh < PAIR; ++hh) {
        float M = -INFINITY;
        for (int w = 0; w < kWarps; ++w) M = fmaxf(M, s_m[hh][w]);
        float L = 0.0f;
        for (int w = 0; w < kWarps; ++w) L += s_l[hh][w] * exp_fast(s_m[hh][w] - M);
        s_max[hh] = M;
        s_total[hh] = L;
      }
    }
    __syncthreads();

#pragma unroll
    for (int hh = 0; hh < PAIR; ++hh) {
      double total = 0.0;
      for (int w = 0; w < kWarps; ++w) {
        total += double(s_acc[hh][w][threadIdx.x]) * double(exp_fast(s_m[hh][w] - s_max[hh]));
      }
      st[hh]->acc[rr * kDim + threadIdx.x] = float(total);
      if (threadIdx.x == 0) {
        st[hh]->m[rr] = s_max[hh];
        st[hh]->l[rr] = s_total[hh];
      }
    }
    __syncthreads();  // the stage is reused by the next query row
  }
}

// ---------------------------------------------------------------------------------------------------------
// The mma verify shape: one KV group's 6 heads x n queries = up to 24 (head, query) rows per block, the 16
// positions of a staged KV tile as the score pass's M and the value pass's K. Ported from the qwen35moe
// pack's decode_split_mma_kernel (kernels/attn/decode_attn.cu), with the rows carrying query pairs instead
// of an eighth head.
//
//     score^T (positions x rows) = K (M = positions, K = dims) x Q^T (N = rows)      3 n-fragments x 2 k-steps
//     out^T   (dims x rows)      = V^T (M = dims, K = positions) x P^T (N = rows)    2 m-steps x 3 n-fragments
//
// Why this and not the four-query FFMA shape: the per-(query, head, row) work is 512 FMA (a dot and a value
// update over 256 dims) and no lane mapping amortizes it — D's four-query block removed the duplicate loads
// (0.926x at 262144 on the 5070 Ti) and kept the arithmetic. One m16n8k16 carries 2048 MACs; a staged KV row
// now serves all 24 rows of the group, so the arithmetic term that dominated at n = 4 goes tensor-core and
// the load pass stays once-per-block. Shared is ~60 KB (two 16-position KV tiles, 24 staged q rows, the
// per-warp score partials), so one block per SM: the warp count is the four-query shape's, but each warp step
// keeps 32 cache positions x 16-byte rows in flight instead of 2, which is where the latency headroom comes
// from. The shape needs its splits bumped (grid.x = head_count / 6 = 2 per card, not 6) — see the test.
//
// DISCLOSURE — operands are f16: the staged tile rounds every cache value (2.4e-4 relative per element,
// one order below the q8_0 cache's own 5.8e-3, and the same bound the qwen35moe mma paths use) and the score
// sums land in a different order than both FFMA shapes. Not bit-identical to anything; the gates are the
// fp64 oracle at the f16-class bound and the model-level ids stream, exactly as the four-query shape's.
constexpr int kMmaRows = kGroup * 4;  // 6 heads x up to 4 queries = 24 rows (the verify4 width cap)
constexpr int kMmaNfrag = kMmaRows / 8;         // 3 fragments of 8 rows
constexpr int kMmaWarpDims = kDim / kWarps;     // 32 dims per warp
constexpr int kMmaKStep = kMmaWarpDims / 16;    // 2 score k-steps per warp
constexpr int kMmaMStep = kMmaWarpDims / 16;    // 2 value m-steps per warp
constexpr int kMmaPitchP = attn_mma::kTileK + 8;  // staged probabilities row pitch, in halfs
static_assert(kMmaRows % 8 == 0 && kMmaRows == kGroup * 4, "the row fragments must cover the group exactly");

template <KvType TK, KvType TV>
__global__ __launch_bounds__(kDim) void batch_verify_mma_kernel(const BatchAttnArgs args) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int grp = int(blockIdx.x);                      // this block's KV group inside the launch's range
  const int h0 = args.head_begin + grp * kGroup;        // global head id of the group's first head
  const int hbase = grp * kGroup;                       // the same, as an index into partial's rows
  const int kh = h0 / kGroup - args.kv_head_base;       // the group's KV slot inside this cache
  const int split = blockIdx.y;
  const std::uint64_t cache_values = std::uint64_t(args.cache_rows) * args.kv_heads * kDim;

  // The column grid is cut exactly as the FFMA verify shapes cut it, so a switch of shape never moves a
  // split boundary: same count, same per_split, same band clip.
  const int count = args.pos0 + args.n;
  const int per_split = (args.max_pos + args.splits - 1) / args.splits;  // slice-2 absolute bands
  const int begin = split * per_split;
  const int end = min(count, begin + per_split);
  const int lo = max(begin, args.pos_begin);
  const int hi = min(end, args.pos_begin + args.cache_rows);
  const int col_end = args.col_end < 0 ? args.splits : args.col_end;

  BatchSplitState* st[kGroup];
#pragma unroll
  for (int hh = 0; hh < kGroup; ++hh) st[hh] = args.partial + std::size_t(hbase + hh) * args.splits + split;

  // Out-of-window blocks write the inert state the combine skips, for every head and every live query row.
  if (split < args.col_begin || split >= col_end || begin >= end || lo >= hi) {
    for (int q = 0; q < args.n; ++q) {
#pragma unroll
      for (int hh = 0; hh < kGroup; ++hh) {
        if (threadIdx.x == 0) {
          st[hh]->m[q] = -INFINITY;
          st[hh]->l[q] = 0.0f;
        }
        st[hh]->acc[q * kDim + threadIdx.x] = 0.0f;
      }
    }
    return;
  }

  __shared__ __align__(16) __half s_q[kMmaRows][attn_mma::kPitch];
  __shared__ __align__(16) __half s_k[2][attn_mma::kTileK][attn_mma::kPitch];
  __shared__ __align__(16) __half s_v[2][attn_mma::kTileK][attn_mma::kPitch];
  __shared__ __align__(16) __half s_pb[kMmaRows][kMmaPitchP];
  __shared__ float s_part[kWarps][attn_mma::kTileK][kMmaRows];

  // The 24 (head, query) query vectors, three rows per warp, f16 with the rsqrtf(256) = 0.0625 score scale
  // folded in (an exact power of two). Padding rows (q >= n) stage a live query's vector and are dropped by
  // the causal predicate and the store guards, so no load ever leaves the block's query array.
  const int qpad = args.n - 1;
#pragma unroll
  for (int u = 0; u < kMmaRows / kWarps; ++u) {
    const int r = warp * (kMmaRows / kWarps) + u;
    const int h = r >> 2, q = r & 3;
    const int qh = args.q_stride_heads == args.head_count ? (hbase + h) : (h0 + h);
    const float* qp = args.q + (std::size_t(q <= qpad ? q : qpad) * args.q_stride_heads + qh) * kDim + lane * 8;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = qp[i] * 0.0625f;
    std::uint32_t w4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w4[i] = attn_mma::pack2(v[2 * i], v[2 * i + 1], 1.0f);
    *reinterpret_cast<uint4*>(&s_q[r][lane * 8]) = make_uint4(w4[0], w4[1], w4[2], w4[3]);
  }

  // Online softmax state per (row fragment, column of the fragment) — the two columns a lane owns of each of
  // the three fragments — and the output accumulators, [value m-step][row fragment][d0..d3].
  float m[kMmaNfrag][2], l[kMmaNfrag][2];
  float acc[kMmaMStep][kMmaNfrag][4];
#pragma unroll
  for (int f = 0; f < kMmaNfrag; ++f) {
    m[f][0] = m[f][1] = -INFINITY;
    l[f][0] = l[f][1] = 0.0f;
#pragma unroll
    for (int j = 0; j < kMmaMStep; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][f][c] = 0.0f;
  }
  __syncthreads();

  // 16 positions per tile, two per warp: the same row a position pair's stage_position call reads for both
  // sides. A slot past the column re-reads the last real row; its score is masked out.
  auto stage = [&](int base, int buf) {
#pragma unroll
    for (int u = 0; u < attn_mma::kTileK / kWarps; ++u) {
      const int slot = warp * (attn_mma::kTileK / kWarps) + u;
      const int p = base + slot;
      const int row = min(p, hi - 1) - args.pos_begin;
      attn_mma::stage_position<TK, TV>(args.k_cache, args.v_cache, cache_values, args.kv_heads, kh, row, lane,
                                       &s_k[buf][slot][0], &s_v[buf][slot][0]);
    }
  };

  stage(lo, 0);
  __syncthreads();
  int buf = 0;
  for (int base = lo; base < hi; base += attn_mma::kTileK) {
    // ---- score: this warp's two 16-dim k-steps against all 16 positions and all 24 rows, as 3 fragments.
    float d[kMmaNfrag][4];
#pragma unroll
    for (int f = 0; f < kMmaNfrag; ++f)
#pragma unroll
      for (int c = 0; c < 4; ++c) d[f][c] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < kMmaKStep; ++kk) {
      const int k0 = warp * kMmaWarpDims + kk * 16;
      std::uint32_t a[4], b[2];
      a[0] = *reinterpret_cast<const std::uint32_t*>(&s_k[buf][g][k0 + 2 * t]);
      a[1] = *reinterpret_cast<const std::uint32_t*>(&s_k[buf][g + 8][k0 + 2 * t]);
      a[2] = *reinterpret_cast<const std::uint32_t*>(&s_k[buf][g][k0 + 8 + 2 * t]);
      a[3] = *reinterpret_cast<const std::uint32_t*>(&s_k[buf][g + 8][k0 + 8 + 2 * t]);
#pragma unroll
      for (int f = 0; f < kMmaNfrag; ++f) {
        b[0] = *reinterpret_cast<const std::uint32_t*>(&s_q[8 * f + g][k0 + 2 * t]);
        b[1] = *reinterpret_cast<const std::uint32_t*>(&s_q[8 * f + g][k0 + 8 + 2 * t]);
        attn_mma::mma_m16n8k16(d[f], a, b);
      }
    }
#pragma unroll
    for (int f = 0; f < kMmaNfrag; ++f) {
      s_part[warp][g][8 * f + 2 * t] = d[f][0];
      s_part[warp][g][8 * f + 2 * t + 1] = d[f][1];
      s_part[warp][g + 8][8 * f + 2 * t] = d[f][2];
      s_part[warp][g + 8][8 * f + 2 * t + 1] = d[f][3];
    }
    __syncthreads();

    // ---- mask and online softmax down the tile's positions, per (fragment, column) row state. A row's
    // query is r & 3, so the causal cut p <= pos0 + q and the pad cut q < n are per-column, and the fixed
    // 8-warp add order is what the combine reproduces across splits.
    float px[kMmaNfrag][2][2];  // [fragment][column][position g / g+8]
#pragma unroll
    for (int f = 0; f < kMmaNfrag; ++f) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int row = 8 * f + 2 * t + c;
        const int q = row & 3;
        float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          v0 += s_part[w][g][row];
          v1 += s_part[w][g + 8][row];
        }
        const bool ok0 = base + g < hi && q < args.n && base + g <= args.pos0 + q;
        const bool ok1 = base + g + 8 < hi && q < args.n && base + g + 8 <= args.pos0 + q;
        v0 = ok0 ? v0 : -INFINITY;
        v1 = ok1 ? v1 : -INFINITY;
        float local = fmaxf(v0, v1);
        for (int off = 4; off <= 16; off <<= 1) local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, off));
        const float mn = fmaxf(m[f][c], local);
        const float corr = (mn == m[f][c]) ? 1.0f : exp_fast(m[f][c] - mn);
        const float x0 = ok0 ? exp_fast(v0 - mn) : 0.0f;
        const float x1 = ok1 ? exp_fast(v1 - mn) : 0.0f;
        float sum = x0 + x1;
        for (int off = 4; off <= 16; off <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        l[f][c] = fmaf(l[f][c], corr, sum);
        m[f][c] = mn;
        px[f][c][0] = x0;
        px[f][c][1] = x1;
        if (corr != 1.0f) {
#pragma unroll
          for (int j = 0; j < kMmaMStep; ++j) {
            acc[j][f][c] *= corr;
            acc[j][f][2 + c] *= corr;
          }
        }
      }
    }
    // P to shared row-major (the value pass's B operand is N x K = rows x positions), as the FFMA value
    // update consumes p * v: f16 probabilities, since they enter the same mma as the staged V.
#pragma unroll
    for (int f = 0; f < kMmaNfrag; ++f) {
      s_pb[8 * f + 2 * t][g] = __float2half(px[f][0][0]);
      s_pb[8 * f + 2 * t + 1][g] = __float2half(px[f][1][0]);
      s_pb[8 * f + 2 * t][g + 8] = __float2half(px[f][0][1]);
      s_pb[8 * f + 2 * t + 1][g + 8] = __float2half(px[f][1][1]);
    }
    __syncthreads();

    // ---- value: out^T (dims x rows) = V^T (16 dims x 16 positions) x P (positions x 8 rows), per fragment.
    std::uint32_t bp[kMmaNfrag][2];
#pragma unroll
    for (int f = 0; f < kMmaNfrag; ++f) {
      const int pb0 = *reinterpret_cast<const std::uint32_t*>(&s_pb[8 * f + g][2 * t]);
      const int pb1 = *reinterpret_cast<const std::uint32_t*>(&s_pb[8 * f + g][8 + 2 * t]);
      bp[f][0] = unsigned(pb0);
      bp[f][1] = unsigned(pb1);
    }
#pragma unroll
    for (int j = 0; j < kMmaMStep; ++j) {
      const int d0 = warp * kMmaWarpDims + 16 * j + g;
      const __half* const v = &s_v[buf][0][d0];
      const std::uint32_t a[4] = {
          attn_mma::half2_at(v + 2 * t * attn_mma::kPitch, attn_mma::kPitch),
          attn_mma::half2_at(v + 2 * t * attn_mma::kPitch + 8, attn_mma::kPitch),
          attn_mma::half2_at(v + (8 + 2 * t) * attn_mma::kPitch, attn_mma::kPitch),
          attn_mma::half2_at(v + (8 + 2 * t) * attn_mma::kPitch + 8, attn_mma::kPitch)};
#pragma unroll
      for (int f = 0; f < kMmaNfrag; ++f) attn_mma::mma_m16n8k16(acc[j][f], a, bp[f]);
    }

    if (base + attn_mma::kTileK < hi) stage(base + attn_mma::kTileK, buf ^ 1);
    __syncthreads();
    buf ^= 1;
  }

  // ---- epilogue: this warp's 32 dims of all 24 rows, and the rows' softmax states (uniform across the
  // fragment's eight position-lanes after the butterflies, so warp 0 alone writes them).
#pragma unroll
  for (int f = 0; f < kMmaNfrag; ++f) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int row = 8 * f + 2 * t + c;
      const int q = row & 3;
      if (q >= args.n) continue;
      const int hl = hbase + (row >> 2);
      BatchSplitState* p = args.partial + std::size_t(hl) * args.splits + split;
#pragma unroll
      for (int j = 0; j < kMmaMStep; ++j) {
#pragma unroll
        for (int r = 0; r < 2; ++r) p->acc[q * kDim + warp * kMmaWarpDims + 16 * j + g + 8 * r] = acc[j][f][2 * r + c];
      }
    }
  }
  if (warp == 0) {
#pragma unroll
    for (int f = 0; f < kMmaNfrag; ++f)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int row = 8 * f + 2 * t + c;
        const int q = row & 3;
        if (q >= args.n) continue;
        const int hl = hbase + (row >> 2);
        BatchSplitState* p = args.partial + std::size_t(hl) * args.splits + split;
        p->m[q] = m[f][c];
        p->l[q] = l[f][c];
      }
  }
}

// Merge the splits per (head, query): log-sum-exp over the split maxima, then normalise.
__global__ __launch_bounds__(kDim) void batch_combine_kernel(const BatchAttnArgs args) {
  const int h_local = blockIdx.x;
  const int h = args.head_begin + h_local;
  const int t = blockIdx.y;
  const int d = threadIdx.x;
  const BatchSplitState* base = args.partial + std::size_t(h_local) * args.splits;

  const int col_end = args.col_end < 0 ? args.splits : args.col_end;
  __shared__ float s_max, s_total;
  if (threadIdx.x == 0) {
    float m = -INFINITY;
    for (int s = args.col_begin; s < col_end; ++s) m = fmaxf(m, base[s].m[t]);
    float l = 0.0f;
    if (m != -INFINITY) {
      for (int s = args.col_begin; s < col_end; ++s) {
        if (base[s].m[t] == -INFINITY) continue;
        l += base[s].l[t] * exp_fast(base[s].m[t] - m);
      }
    }
    s_max = m;
    s_total = l;
  }
  __syncthreads();

  double acc = 0.0;
  if (s_max != -INFINITY) {
    for (int s = args.col_begin; s < col_end; ++s) {
      if (base[s].m[t] == -INFINITY) continue;
      acc += double(base[s].acc[t * kDim + d]) * double(exp_fast(base[s].m[t] - s_max));
    }
  }
  const int oh = args.q_stride_heads == args.head_count ? h_local : h;
  args.out[(std::size_t(t) * args.q_stride_heads + oh) * kDim + d] = float(acc / double(s_total));
}

// One band's merge of its own columns, written as a state instead of a normalised output, so the host can join
// two bands with one more combine over the two states they left per head.
__global__ __launch_bounds__(kDim) void batch_band_states_kernel(const BatchAttnArgs args) {
  const int h_local = blockIdx.x;
  const int t = blockIdx.y;
  const int d = threadIdx.x;
  const BatchSplitState* base = args.partial + std::size_t(h_local) * args.splits;
  const int col_end = args.col_end < 0 ? args.splits : args.col_end;
  BatchSplitState& dst = args.band_states[std::size_t(h_local) * args.band_stride + args.band_slot];

  __shared__ float s_max, s_total;
  if (threadIdx.x == 0) {
    float m = -INFINITY;
    for (int s = args.col_begin; s < col_end; ++s) m = fmaxf(m, base[s].m[t]);
    float l = 0.0f;
    if (m != -INFINITY) {
      for (int s = args.col_begin; s < col_end; ++s) {
        if (base[s].m[t] == -INFINITY) continue;
        l += base[s].l[t] * exp_fast(base[s].m[t] - m);
      }
    }
    s_max = m;
    s_total = l;
  }
  __syncthreads();

  double acc = 0.0;
  if (s_max != -INFINITY) {
    for (int s = args.col_begin; s < col_end; ++s) {
      if (base[s].m[t] == -INFINITY) continue;
      acc += double(base[s].acc[t * kDim + d]) * double(exp_fast(base[s].m[t] - s_max));
    }
  }
  dst.acc[t * kDim + d] = float(acc);
  if (d == 0) {
    dst.m[t] = s_max;
    dst.l[t] = s_total;
  }
}

// One block per (head, position): the single-token norm_rope kernel, with the position of the row it handles.
__global__ __launch_bounds__(ATTN_HEAD_DIM) void qk_norm_rope_rows_kernel(const QkNormRopeRowsArgs args) {
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const bool is_q = h < args.q_heads;
  float* x = is_q ? args.q + (std::size_t(t) * args.q_heads + h) * ATTN_HEAD_DIM
                  : args.k + (std::size_t(t) * args.kv_heads + (h - args.q_heads)) * ATTN_HEAD_DIM;
  const float* weight = is_q ? args.q_weight : args.k_weight;
  const int d = threadIdx.x;

  __shared__ float warp_sums[ATTN_HEAD_DIM / 32];
  __shared__ float inv;

  const float v = x[d];
  float sum = v * v;
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < ATTN_HEAD_DIM / 32; ++w) total += warp_sums[w];
    inv = rsqrtf(total / float(ATTN_HEAD_DIM) + args.eps);
  }
  __syncthreads();
  x[d] = v * inv * weight[d];
  __syncthreads();

  constexpr int kPairs = ROTARY_DIM / 2;
  if (d < kPairs) {
    const int pos_i =
        args.pos_t ? vision::qwen3vl::imrope_pos(d, args.pos_t[t], args.pos_h[t], args.pos_w[t]) : args.pos0 + t;
    const float angle = float(pos_i) * powf(ROTARY_THETA, -2.0f * float(d) / float(ROTARY_DIM));
    const float c = cosf(angle), s = sinf(angle);
    const float x0 = x[d];
    const float x1 = x[d + kPairs];
    x[d] = x0 * c - x1 * s;
    x[d + kPairs] = x0 * s + x1 * c;
  }
}

// cache_rows < 0 means "the cache covers the whole capacity", the plain single-cache case.
BatchAttnArgs normalised(const BatchAttnArgs& args) {
  if (args.cache_rows >= 0) return args;
  BatchAttnArgs a = args;
  a.cache_rows = args.max_pos;
  return a;
}

bool valid_core(const BatchAttnArgs& args) {
  if (!args.q || !args.k_new || !args.v_new || !args.k_cache || !args.v_cache || !args.out) return false;
  if (args.n < 1 || args.n > BATCH_MAX) return false;
  if (args.pos0 < 0 || args.pos0 + args.n > args.max_pos) return false;
  if (args.cache_rows < 0) return false;
  if (args.pos_begin < 0 || args.pos_begin + args.cache_rows > args.max_pos) return false;
  // A query block may sit outside this cache entirely — that is a band whose positions are all above the query,
  // and it contributes the empty state. What it may not do is read or write outside the cache, which the row
  // clip in the store and verify kernels enforces.
  // The cache holds `kv_heads` heads from `kv_head_base` up, and every query head of the range groups onto one
  // of them; a range whose heads group onto a head the cache does not hold would index below slot 0 or past the
  // last one.
  if (args.kv_heads < 1 || args.kv_heads > ATTN_KV_HEADS) return false;
  if (args.kv_head_base < 0 || args.kv_head_base + args.kv_heads > ATTN_KV_HEADS) return false;
  if (!(args.head_begin >= 0 && args.head_count > 0 && args.head_count <= ATTN_HEADS - args.head_begin)) {
    return false;
  }
  const int first = args.head_begin / kGroup - args.kv_head_base;
  const int last = (args.head_begin + args.head_count - 1) / kGroup - args.kv_head_base;
  return first >= 0 && last < args.kv_heads;
}

// The split path additionally needs somewhere to put one state per (head, split).
bool valid(const BatchAttnArgs& args) {
  return valid_core(args) && args.partial != nullptr && args.splits >= 1;
}

// Query heads one block serves: the pair path needs both heads inside one KV group, so the range must start and
// end on an even boundary. ATTN_HEADS / ATTN_KV_HEADS is 8, so any even pair qualifies.
int head_pairing(const BatchAttnArgs& args) {
  return (args.head_begin % 2 == 0 && args.head_count % 2 == 0) ? 2 : 1;
}

#define OBLINFER_BATCH_VERIFY(PAIR, TK, TV) \
  batch_verify_kernel<TK, TV, PAIR><<<grid, kDim, 0, stream>>>(args)

#define OBLINFER_BATCH_VERIFY_PAIR(TK, TV)                                     \
  do {                                                                       \
    if (pairing == 2) OBLINFER_BATCH_VERIFY(2, TK, TV);                        \
    else OBLINFER_BATCH_VERIFY(1, TK, TV);                                     \
  } while (0)

#define OBLINFER_BATCH_STORE(TYPE, SIDE)                                                                   \
  do {                                                                                                   \
    batch_kv_store_kernel<TYPE, SIDE><<<args.n * args.kv_heads, kDim, 0, stream>>>(args);                \
  } while (0)

#define OBLINFER_BATCH_VERIFY4(TK, TV) \
  batch_verify4_kernel<TK, TV><<<grid4, kDim, 0, stream>>>(args)

#define OBLINFER_BATCH_VERIFY_MMA(TK, TV) \
  batch_verify_mma_kernel<TK, TV><<<gridM, kDim, 0, stream>>>(args)

// The widest verify block the four-query shape covers: four query streams, one z block. Above it the pair shape
// keeps its two-query blocks; below it the pair shape's two streams are two queries in one block already, so
// there is no duplicate decode to remove and its 16-dims-per-lane mapping stays the cheaper one. The shape also
// needs depth: at L2-resident prefixes it loses (measured 1.10-1.15x at 16384 rows on the 5070 Ti, because the
// four-stream block keeps half the resident warps), and it wins streamed from DRAM (0.93-0.94x at 262144). The
// constant sits between the measured crossover rows from test_qwen38_batch_attn4's sweep.
constexpr int kVerify4Min = 3;
constexpr int kVerify4Max = 4;
// Measured on the serving card (5070 Ti, test_qwen38_batch_attn4, four-shape arm active): ratio 1.148 at
// 16384 rows, 1.024 at 65536, 0.967 at 131072, 0.926 at 262144; 32768 was never measured with the shape on.
// The win lives above the 48 MB L2, so the shape turns on at 131072, the lowest row that measured faster.
constexpr int kVerify4Depth = 131072;

bool four_query_shape(const BatchAttnArgs& args) {
  // Slice-2 (reviews/20261201): shape switches are OFF by default. Under the absolute band grid a
  // row's answer must be BITWISE-identical across verify widths (that is the whole point — E(k)
  // comparability and the structural ids contract), and the four/mma shapes reduce in their own
  // lane patterns: same bands, different sums. QWEN38_VERIFY_SHAPES=1 restores them as a pure
  // performance opt (the +13% mma row measured at depth) with an explicit stream re-anchor.
  static const bool enabled = std::getenv("QWEN38_VERIFY_SHAPES") != nullptr;
  return enabled && args.n >= kVerify4Min && args.n <= kVerify4Max && head_pairing(args) == 2 &&
         args.pos0 + args.n >= kVerify4Depth;
}

// The mma shape wants whole KV groups in its head range (its rows are a group's heads x the queries) and
// starts where its rate advantage begins. Measured on the serving card (test_qwen38_batch_attn4, n=4
// mma/pair, 23 splits): 0.652 @16384, 0.675 @32768, 0.774 @65536, 0.762 @131072, 0.762 @262144 — the win
// holds at every depth, L2-resident included, unlike the four-query shape's. The constant therefore sits
// at the lowest measured row; below it the pair/four shapes stay on their measured ground. The splits
// sweep (0.912 ms at 70 vs 1.336 at 23) says the model-side wave rule should follow the SM count once
// the ids-at-depth gate can run again (A/B via QWEN38_SPLITS, then bake into attn_splits_).
constexpr int kVerifyMmaDepth = 16384;

bool mma_shape(const BatchAttnArgs& args) {
  // 2026-12-01 re-anchor verdict: mma ON by DEFAULT (opt-out QWEN38_MMA_OFF). The mma rows pass the
  // spec-vs-plain identity gate in both banked windows, both chains, and under the absolute bands
  // (e-k3ses-shapes 76.39 ALL PASS; e-k4mid-shapes 74.39 ALL PASS = banked 73.81 restored), while the
  // pair-walk rows flip a tie at mid-idx35. Width-bitwise was never what that gate needed.
  static const bool off = std::getenv("QWEN38_MMA_OFF") != nullptr;
  return !off && args.n >= kVerify4Min && args.n <= kVerify4Max && args.head_begin % kGroup == 0 &&
         args.head_count % kGroup == 0 && args.pos0 + args.n >= kVerifyMmaDepth;
}

}  // namespace

bool batch_verify_wants_mma(const BatchAttnArgs& args) { return mma_shape(args); }

namespace {

// The n rows of the block, one block per (position, KV head slot of the cache).
cudaError_t store_rows(const BatchAttnArgs& args, cudaStream_t stream) {
  switch (args.kv_type_k) {
    case KvType::Bf16: OBLINFER_BATCH_STORE(KvType::Bf16, 0); break;
    case KvType::Q8_0: OBLINFER_BATCH_STORE(KvType::Q8_0, 0); break;
    default: OBLINFER_BATCH_STORE(KvType::Q4_0, 0); break;
  }
  switch (args.kv_type_v) {
    case KvType::Bf16: OBLINFER_BATCH_STORE(KvType::Bf16, 1); break;
    case KvType::Q8_0: OBLINFER_BATCH_STORE(KvType::Q8_0, 1); break;
    default: OBLINFER_BATCH_STORE(KvType::Q4_0, 1); break;
  }
  return cudaGetLastError();
}

// The pair shape's verify: one z block per two queries. n = 1 pads to one pair with stream 1 dead.
cudaError_t verify_pair(const BatchAttnArgs& args, cudaStream_t stream) {
  const int pairing = head_pairing(args);
  const int pairs = (args.n + kStreams - 1) / kStreams;  // query pairs per verify step (slice-2: all n)
  const dim3 grid(args.head_count / pairing, args.splits, pairs);
  const KvType tk = args.kv_type_k;
  const KvType tv = args.kv_type_v;
  if (tk == KvType::Bf16) {
    if (tv == KvType::Bf16) OBLINFER_BATCH_VERIFY_PAIR(KvType::Bf16, KvType::Bf16);
    else if (tv == KvType::Q8_0) OBLINFER_BATCH_VERIFY_PAIR(KvType::Bf16, KvType::Q8_0);
    else OBLINFER_BATCH_VERIFY_PAIR(KvType::Bf16, KvType::Q4_0);
  } else if (tk == KvType::Q8_0) {
    if (tv == KvType::Bf16) OBLINFER_BATCH_VERIFY_PAIR(KvType::Q8_0, KvType::Bf16);
    else if (tv == KvType::Q8_0) OBLINFER_BATCH_VERIFY_PAIR(KvType::Q8_0, KvType::Q8_0);
    else OBLINFER_BATCH_VERIFY_PAIR(KvType::Q8_0, KvType::Q4_0);
  } else {
    if (tv == KvType::Bf16) OBLINFER_BATCH_VERIFY_PAIR(KvType::Q4_0, KvType::Bf16);
    else if (tv == KvType::Q8_0) OBLINFER_BATCH_VERIFY_PAIR(KvType::Q4_0, KvType::Q8_0);
    else OBLINFER_BATCH_VERIFY_PAIR(KvType::Q4_0, KvType::Q4_0);
  }
  return cudaGetLastError();
}

// The four-query shape's verify: one z block for the whole block, two heads per block.
cudaError_t verify_four(const BatchAttnArgs& args, cudaStream_t stream) {
  const dim3 grid4(args.head_count / 2, args.splits, 1);
  const KvType tk = args.kv_type_k;
  const KvType tv = args.kv_type_v;
  if (tk == KvType::Bf16) {
    if (tv == KvType::Bf16) OBLINFER_BATCH_VERIFY4(KvType::Bf16, KvType::Bf16);
    else if (tv == KvType::Q8_0) OBLINFER_BATCH_VERIFY4(KvType::Bf16, KvType::Q8_0);
    else OBLINFER_BATCH_VERIFY4(KvType::Bf16, KvType::Q4_0);
  } else if (tk == KvType::Q8_0) {
    if (tv == KvType::Bf16) OBLINFER_BATCH_VERIFY4(KvType::Q8_0, KvType::Bf16);
    else if (tv == KvType::Q8_0) OBLINFER_BATCH_VERIFY4(KvType::Q8_0, KvType::Q8_0);
    else OBLINFER_BATCH_VERIFY4(KvType::Q8_0, KvType::Q4_0);
  } else {
    if (tv == KvType::Bf16) OBLINFER_BATCH_VERIFY4(KvType::Q4_0, KvType::Bf16);
    else if (tv == KvType::Q8_0) OBLINFER_BATCH_VERIFY4(KvType::Q4_0, KvType::Q8_0);
    else OBLINFER_BATCH_VERIFY4(KvType::Q4_0, KvType::Q4_0);
  }
  return cudaGetLastError();
}

// The mma shape's verify: one block per (KV group, split), 24 rows carried through the staged tiles.
cudaError_t verify_mma(const BatchAttnArgs& args, cudaStream_t stream) {
  const dim3 gridM(args.head_count / kGroup, args.splits, 1);
  const KvType tk = args.kv_type_k;
  const KvType tv = args.kv_type_v;
  if (tk == KvType::Bf16) {
    if (tv == KvType::Bf16) OBLINFER_BATCH_VERIFY_MMA(KvType::Bf16, KvType::Bf16);
    else if (tv == KvType::Q8_0) OBLINFER_BATCH_VERIFY_MMA(KvType::Bf16, KvType::Q8_0);
    else OBLINFER_BATCH_VERIFY_MMA(KvType::Bf16, KvType::Q4_0);
  } else if (tk == KvType::Q8_0) {
    if (tv == KvType::Bf16) OBLINFER_BATCH_VERIFY_MMA(KvType::Q8_0, KvType::Bf16);
    else if (tv == KvType::Q8_0) OBLINFER_BATCH_VERIFY_MMA(KvType::Q8_0, KvType::Q8_0);
    else OBLINFER_BATCH_VERIFY_MMA(KvType::Q8_0, KvType::Q4_0);
  } else {
    if (tv == KvType::Bf16) OBLINFER_BATCH_VERIFY_MMA(KvType::Q4_0, KvType::Bf16);
    else if (tv == KvType::Q8_0) OBLINFER_BATCH_VERIFY_MMA(KvType::Q4_0, KvType::Q8_0);
    else OBLINFER_BATCH_VERIFY_MMA(KvType::Q4_0, KvType::Q4_0);
  }
  return cudaGetLastError();
}

// The store plus the verify kernel: what one card does for the columns it owns.
cudaError_t split_and_store(const BatchAttnArgs& args, cudaStream_t stream) {
  cudaError_t err = store_rows(args, stream);
  if (err != cudaSuccess) return err;
  if (mma_shape(args)) return verify_mma(args, stream);
  return four_query_shape(args) ? verify_four(args, stream) : verify_pair(args, stream);
}

}  // namespace

cudaError_t batch_attention_split(const BatchAttnArgs& in, cudaStream_t stream) {
  const BatchAttnArgs args = normalised(in);
  if (!valid(args)) return cudaErrorInvalidValue;
  return split_and_store(args, stream);
}

cudaError_t batch_attention_store_k(const BatchAttnArgs& in, cudaStream_t stream) {
  const BatchAttnArgs args = normalised(in);
  if (!valid_core(args)) return cudaErrorInvalidValue;
  switch (args.kv_type_k) {
    case KvType::Bf16: OBLINFER_BATCH_STORE(KvType::Bf16, 0); break;
    case KvType::Q8_0: OBLINFER_BATCH_STORE(KvType::Q8_0, 0); break;
    default: OBLINFER_BATCH_STORE(KvType::Q4_0, 0); break;
  }
  return cudaGetLastError();
}

cudaError_t batch_attention_store_v(const BatchAttnArgs& in, cudaStream_t stream) {
  const BatchAttnArgs args = normalised(in);
  if (!valid_core(args)) return cudaErrorInvalidValue;
  switch (args.kv_type_v) {
    case KvType::Bf16: OBLINFER_BATCH_STORE(KvType::Bf16, 1); break;
    case KvType::Q8_0: OBLINFER_BATCH_STORE(KvType::Q8_0, 1); break;
    default: OBLINFER_BATCH_STORE(KvType::Q4_0, 1); break;
  }
  return cudaGetLastError();
}

cudaError_t batch_attention_verify_only(const BatchAttnArgs& in, cudaStream_t stream) {
  const BatchAttnArgs args = normalised(in);
  if (!valid(args)) return cudaErrorInvalidValue;
  if (mma_shape(args)) return verify_mma(args, stream);
  return four_query_shape(args) ? verify_four(args, stream) : verify_pair(args, stream);
}

cudaError_t batch_attention_pair(const BatchAttnArgs& in, cudaStream_t stream) {
  const BatchAttnArgs args = normalised(in);
  if (!valid(args)) return cudaErrorInvalidValue;
  cudaError_t err = store_rows(args, stream);
  if (err != cudaSuccess) return err;
  err = verify_pair(args, stream);
  if (err != cudaSuccess) return err;
  return batch_attention_combine(args, stream);
}

cudaError_t batch_attention_mma(const BatchAttnArgs& in, cudaStream_t stream) {
  const BatchAttnArgs args = normalised(in);
  if (!valid(args)) return cudaErrorInvalidValue;
  cudaError_t err = store_rows(args, stream);
  if (err != cudaSuccess) return err;
  err = verify_mma(args, stream);
  if (err != cudaSuccess) return err;
  return batch_attention_combine(args, stream);
}

cudaError_t batch_attention_combine(const BatchAttnArgs& in, cudaStream_t stream) {
  const BatchAttnArgs args = normalised(in);
  if (!valid(args)) return cudaErrorInvalidValue;
  const dim3 cgrid(args.head_count, args.n);
  batch_combine_kernel<<<cgrid, kDim, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t batch_attention_band_states(const BatchAttnArgs& in, cudaStream_t stream) {
  const BatchAttnArgs args = normalised(in);
  if (!valid(args) || !args.band_states) return cudaErrorInvalidValue;
  const dim3 cgrid(args.head_count, args.n);
  batch_band_states_kernel<<<cgrid, kDim, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t batch_attention(const BatchAttnArgs& in, cudaStream_t stream) {
  const BatchAttnArgs args = normalised(in);
  if (!valid(args)) return cudaErrorInvalidValue;
  cudaError_t err = split_and_store(args, stream);
  if (err != cudaSuccess) return err;
  return batch_attention_combine(args, stream);
}

cudaError_t qk_norm_rope_rows(const QkNormRopeRowsArgs& args, cudaStream_t stream) {
  if (!args.q || !args.k || !args.q_weight || !args.k_weight) return cudaErrorInvalidValue;
  if (args.n < 1 || args.n > 512) return cudaErrorInvalidValue;
  if (args.q_heads < 0 || args.kv_heads < 0 || (args.q_heads + args.kv_heads) <= 0) return cudaErrorInvalidValue;
  const dim3 grid(args.q_heads + args.kv_heads, args.n);
  qk_norm_rope_rows_kernel<<<grid, ATTN_HEAD_DIM, 0, stream>>>(args);
  return cudaGetLastError();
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
    const float d = vmax > 0.0f ? vmax / 127.0f : 1.0f;
    const std::size_t at = (std::size_t(row) * kv_heads + slot) * kDim + block * KV_BLOCK;
    if (type == KvType::Q8_0) {
      const_cast<__half*>(kv_q8_scales(dst, values))[at / KV_BLOCK] = __float2half(d);
      for (int i = 0; i < KV_BLOCK; ++i) {
        kv_q8_values(dst)[at + i] = std::int8_t(std::lround(src[h * kDim + block * KV_BLOCK + i] / d));
      }
    } else {
      const_cast<__half*>(kv_q4_scales(dst, values))[at / KV_BLOCK] = __float2half(d);
      for (int i = 0; i < KV_BLOCK; i += 2) {
        const int lo = int(std::lround(src[h * kDim + block * KV_BLOCK + i] / d)) + 8;
        const int hi = int(std::lround(src[h * kDim + block * KV_BLOCK + i + 1] / d)) + 8;
        kv_q4_values(dst)[(at + i) / 2] = std::uint8_t((lo & 0xF) | ((hi & 0xF) << 4));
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

void batch_attention_cpu(const BatchAttnArgs& in) {
  const BatchAttnArgs args = normalised(in);
  if (!valid_core(args)) return;
  const std::uint64_t values = std::uint64_t(args.cache_rows) * args.kv_heads * kDim;
  for (int t = 0; t < args.n; ++t) {
    const int pos = args.pos0 + t;
    if (pos < args.pos_begin || pos >= args.pos_begin + args.cache_rows) continue;
    const float* kn = args.k_new + std::size_t(t) * kNewRow;
    const float* vn = args.v_new + std::size_t(t) * kNewRow;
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
    const int limit = args.pos0 + t;
    score.assign(std::size_t(limit) + 1, 0.0);
    for (int hh = 0; hh < args.head_count; ++hh) {
      const int h = args.head_begin + hh;
      const int kh = h / kGroup - args.kv_head_base;
      const float* q = args.q + (std::size_t(t) * ATTN_HEADS + h) * kDim;
      double m = -INFINITY;
      for (int p = args.pos_begin; p <= limit; ++p) {
        double dot = 0.0;
        const std::size_t row = (std::size_t(p - args.pos_begin) * args.kv_heads + kh) * kDim;
        for (int d = 0; d < kDim; ++d) {
          dot += double(q[d]) * read_cpu(args.k_cache, args.kv_type_k, row + d, values);
        }
        score[std::size_t(p)] = dot * scale;
        m = std::max(m, score[std::size_t(p)]);
      }
      double sum = 0.0;
      for (int p = args.pos_begin; p <= limit; ++p) {
        score[std::size_t(p)] = std::exp(score[std::size_t(p)] - m);
        sum += score[std::size_t(p)];
      }
      for (int d = 0; d < kDim; ++d) {
        double acc = 0.0;
        for (int p = args.pos_begin; p <= limit; ++p) {
          const std::size_t row = (std::size_t(p - args.pos_begin) * args.kv_heads + kh) * kDim;
          acc += score[std::size_t(p)] * read_cpu(args.v_cache, args.kv_type_v, row + d, values);
        }
        args.out[(std::size_t(t) * ATTN_HEADS + h) * kDim + d] = float(acc / sum);
      }
    }
  }
}

}  // namespace oblinfer::arch::qwen38::kernels
