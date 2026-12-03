#include "arch/qwen35moe/kernels/batch/batch_attn.h"

#include <cmath>
#include <cstddef>
#include <vector>
#include <cstdlib>

#include "arch/qwen35moe/kernels/attn/attn_mma.cuh"

namespace oblinfer::arch::qwen35moe::kernels {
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
template <KvType TYPE>
__global__ __launch_bounds__(kDim) void batch_kv_store_kernel(const BatchAttnArgs args, int side) {
  const int t = blockIdx.x / args.kv_heads;
  const int h_slot = blockIdx.x % args.kv_heads;
  const int h = args.kv_stride_heads == args.kv_heads ? h_slot : (args.kv_head_base + h_slot);
  const float* in =
      (side == 0 ? args.k_new : args.v_new) + (std::size_t(t) * args.kv_stride_heads + h) * kDim;
  void* dst = side == 0 ? args.k_cache : args.v_cache;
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
// same rows, and the pair rides the innermost x so pair-blocks of one head-column are co-scheduled (lever map
// T1a: z-spread pairs re-streamed the column L2-cold). Each stream walks its own share of the column, so the
// whole block reads the column once per pair of queries.
template <KvType TK, KvType TV, int PAIR>
__global__ __launch_bounds__(kDim, 2) void batch_verify_kernel(const BatchAttnArgs args) {
  const int npr = args.n > 1 ? (args.n + kStreams - 1) / kStreams : 1;  // mirrors the host grid's pair count
  const int h_local = (int(blockIdx.x) / npr) * PAIR;
  const int h0 = args.head_begin + h_local;
  const int kh = h0 / kGroup - args.kv_head_base;  // slot of the head this block groups onto, inside this cache
  const int split = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub = lane / kPosLanes;             // which of the warp's two streams this lane is on
  const int d0 = (lane % kPosLanes) * kLaneDims;  // this lane's sixteen dims, the same in both streams
  const std::uint64_t cache_values = std::uint64_t(args.cache_rows) * args.kv_heads * kDim;

  // The column grid is cut from pos and splits alone, as the single-token kernel cuts it, so the splits a
  // caller asks for mean the same thing here as there. A band runs only the part of its column it holds, and
  // its states merge with the other band's through the combine kernel's log-sum-exp, exactly as two splits do.
  const int count = args.pos0 + args.n;  // cache positions 0..pos0+n-1 are in scope
  const int per_split = (count + args.splits - 1) / args.splits;
  const int begin = split * per_split;
  const int end = min(count, begin + per_split);
  const int lo = max(begin, args.pos_begin);
  const int hi = min(end, args.pos_begin + args.cache_rows);
  const int col_end = args.col_end < 0 ? args.splits : args.col_end;

  // Two queries per block above n = 1, one query over two positions at n = 1 (the decode shape). `t` is the
  // query this stream verifies; an odd n pads the last pair with a stream that verifies nothing and writes the
  // empty state the combine skips.
  const int pair = args.n > 1 ? int(blockIdx.x % npr) * kStreams : 0;
  const int t = args.n > 1 ? pair + sub : 0;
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
  if (args.n > 1) {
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
  } else {
    // Two cache positions per warp, the decode shape: the second stream can run past the column on the last
    // step, so it reads the last real row and its contribution is selected away.
    int i = warp * kStreams;
    for (; i < visible; i += kStepPos) {
      const int row = i + sub;
      const bool in = row < rows;
      load_kv<TK, TV>(cache_values, args.pos_begin, kh, args.kv_heads, d0, lo + (in ? row : rows - 1),
                      args.k_cache, args.v_cache, stage);
      stream_step<TK, TV, PAIR>(stage, in, scale, s);
    }
    for (; i < rows; i += kStepPos) {
      const int row = i + sub;
      const bool in = row < rows;
      load_kv<TK, TV>(cache_values, args.pos_begin, kh, args.kv_heads, d0, lo + (in ? row : rows - 1),
                      args.k_cache, args.v_cache, stage);
      stream_step<TK, TV, PAIR>(stage, in && lo + row <= args.pos0, scale, s);
    }
  }

  __shared__ float s_m[PAIR][kWarps];
  __shared__ float s_l[PAIR][kWarps];
  __shared__ float s_max[PAIR], s_total[PAIR];
  __shared__ float s_acc[PAIR][kWarps][kDim];

  // At n = 1 the two streams are two halves of the same query and merge through a lane-width shuffle, as they
  // do in the single-token kernel. Above n = 1 they are two queries and each keeps its own state, so the block
  // merges one stream at a time through the same shared stage.
  if (args.n == 1) {
    StreamState<PAIR>& own = s;
#pragma unroll
    for (int hh = 0; hh < PAIR; ++hh) {
      const float m_p = __shfl_xor_sync(0xffffffffu, own.m[hh], kPosLanes);
      const float l_p = __shfl_xor_sync(0xffffffffu, own.l[hh], kPosLanes);
      const float m_warp = fmaxf(own.m[hh], m_p);
      const float w_own = m_warp == -INFINITY ? 0.0f : exp_fast(own.m[hh] - m_warp);
      const float w_partner = m_warp == -INFINITY ? 0.0f : exp_fast(m_p - m_warp);
      own.m[hh] = m_warp;
      own.l[hh] = own.l[hh] * w_own + l_p * w_partner;
#pragma unroll
      for (int j = 0; j < kLaneDims; ++j) {
        own.acc[hh][j] = own.acc[hh][j] * w_own +
                         __shfl_xor_sync(0xffffffffu, own.acc[hh][j], kPosLanes) * w_partner;
      }
    }
  }

  const int rounds = args.n > 1 ? kStreams : 1;
  for (int rr = 0; rr < rounds; ++rr) {
    const int tt = args.n > 1 ? pair + rr : 0;
    const bool writer = args.n > 1 ? (sub == rr) : (sub == 0);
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
    const float angle = float(args.pos0 + t) * powf(ROTARY_THETA, -2.0f * float(d) / float(ROTARY_DIM));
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
    batch_kv_store_kernel<TYPE><<<args.n * args.kv_heads, kDim, 0, stream>>>(args, SIDE);                 \
  } while (0)

}  // namespace

// ---- tensor-core verify attention (8 Q heads x NT queries per block, single KV stream) ----
//
// The FFMA verify kernel streams the KV cache once per (head-pair, query-pair): at n=4 on 8 heads that is
// 4 * 2 = 8 full cache passes (12 ms at 258k). Packing the entire 8-head KV group into m16n8k16's N=8 and
// looping NT=2..4 verify queries over the same staged K/V tile in shared memory cuts 258k KV bandwidth by 8x
// (one cache pass for n<=4, two for n=5..8). Q lives in registers (4 uint32/query/lane), so smem stays 38 KB.
constexpr int kMmaHeads = ATTN_HEADS / ATTN_KV_HEADS;  // 8
constexpr int kMmaWarpDims = kDim / kWarps;            // 32
constexpr int kMmaKStep = kMmaWarpDims / 16;           // 2
constexpr int kMmaNFrag = kMmaWarpDims / 16;           // 2
constexpr int kMmaPitchP = kMmaHeads + 8;              // 16

template <KvType TK, KvType TV, int NT>
__global__ __launch_bounds__(kDim, 2) void batch_verify_mma_kernel(const BatchAttnArgs args) {
  const int q_tiles = (args.n + NT - 1) / NT;
  const int grp_idx = int(blockIdx.x) / q_tiles;
  const int qt = int(blockIdx.x) % q_tiles;
  const int q_base = qt * NT;
  const int h_local_base = grp_idx * kMmaHeads;
  const int h0 = args.head_begin + h_local_base;
  const int kh = h0 / kMmaHeads - args.kv_head_base;
  const int split = int(blockIdx.y);

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int count = args.pos0 + args.n;
  const int per_split = (count + args.splits - 1) / args.splits;
  const int begin = split * per_split;
  const int end = min(count, begin + per_split);
  const int lo = max(begin, args.pos_begin);
  const int hi = min(end, args.pos_begin + args.cache_rows);
  const int col_end = args.col_end < 0 ? args.splits : args.col_end;

  if (split < args.col_begin || split >= col_end || begin >= end || lo >= hi) {
#pragma unroll
    for (int j = 0; j < kMmaHeads; ++j) {
      BatchSplitState& st = args.partial[std::size_t(h_local_base + j) * args.splits + split];
#pragma unroll
      for (int qi = 0; qi < NT; ++qi) {
        const int tq = q_base + qi;
        if (tq >= args.n) continue;
        st.acc[tq * kDim + threadIdx.x] = 0.0f;
        if (threadIdx.x == 0) {
          st.m[tq] = -INFINITY;
          st.l[tq] = 0.0f;
        }
      }
    }
    return;
  }

  const std::uint64_t cache_values = std::uint64_t(args.cache_rows) * args.kv_heads * kDim;
  constexpr float kScoreScale = 0.0625f;  // 1 / sqrt(256), exact power of two

  // Stage this warp's 32 Q dims for all NT queries directly into MMA B-fragment registers (zero s_q smem).
  std::uint32_t q_b[NT][kMmaKStep][2];
  const int qh = args.q_stride_heads == args.head_count ? (h_local_base + g) : (h0 + g);
#pragma unroll
  for (int qi = 0; qi < NT; ++qi) {
    const int tq = q_base + qi;
    if (tq < args.n) {
      const float* qp = args.q + (std::size_t(tq) * args.q_stride_heads + qh) * kDim + warp * kMmaWarpDims;
#pragma unroll
      for (int kk = 0; kk < kMmaKStep; ++kk) {
        const int off = kk * 16;
        q_b[qi][kk][0] = attn_mma::pack2(qp[off + 2 * t], qp[off + 2 * t + 1], kScoreScale);
        q_b[qi][kk][1] = attn_mma::pack2(qp[off + 8 + 2 * t], qp[off + 8 + 2 * t + 1], kScoreScale);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < kMmaKStep; ++kk) {
        q_b[qi][kk][0] = 0u;
        q_b[qi][kk][1] = 0u;
      }
    }
  }

  // Single-buffered K/V + batched s_part/s_pb keeps smem at 33.8 KB for NT=4 (2 blocks/SM) while hoisting
  // K and V fragment loads outside the query loop and collapsing 3*NT barriers down to 3 per 16-pos tile.
  __shared__ __align__(16) __half s_k[attn_mma::kTileK][attn_mma::kPitch];
  __shared__ __align__(16) __half s_v[attn_mma::kTileK][attn_mma::kPitch];
  __shared__ __align__(16) __half s_pb[NT][kMmaHeads][kMmaPitchP];
  __shared__ float s_part[NT][kWarps][attn_mma::kTileK][kMmaHeads];

  float m[NT][2], l[NT][2];
  float acc[NT][kMmaNFrag][4];
#pragma unroll
  for (int qi = 0; qi < NT; ++qi) {
    m[qi][0] = m[qi][1] = -INFINITY;
    l[qi][0] = l[qi][1] = 0.0f;
#pragma unroll
    for (int j = 0; j < kMmaNFrag; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[qi][j][c] = 0.0f;
  }

  for (int base = lo; base < hi; base += attn_mma::kTileK) {
#pragma unroll
    for (int u = 0; u < attn_mma::kTileK / kWarps; ++u) {
      const int slot = warp * (attn_mma::kTileK / kWarps) + u;
      const int p = base + slot;
      const int row = min(p, hi - 1) - args.pos_begin;
      attn_mma::stage_position<TK, TV>(args.k_cache, args.v_cache, cache_values, args.kv_heads, kh, row, lane,
                                       &s_k[slot][0], &s_v[slot][0]);
    }
    __syncthreads();

    // Score MMAs: load K fragment ONCE per k-step and reuse across all NT queries.
    float d[NT][4];
#pragma unroll
    for (int qi = 0; qi < NT; ++qi) d[qi][0] = d[qi][1] = d[qi][2] = d[qi][3] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < kMmaKStep; ++kk) {
      const int k0 = warp * kMmaWarpDims + kk * 16;
      std::uint32_t ak[4];
      ak[0] = *reinterpret_cast<const std::uint32_t*>(&s_k[g][k0 + 2 * t]);
      ak[1] = *reinterpret_cast<const std::uint32_t*>(&s_k[g + 8][k0 + 2 * t]);
      ak[2] = *reinterpret_cast<const std::uint32_t*>(&s_k[g][k0 + 8 + 2 * t]);
      ak[3] = *reinterpret_cast<const std::uint32_t*>(&s_k[g + 8][k0 + 8 + 2 * t]);
#pragma unroll
      for (int qi = 0; qi < NT; ++qi) attn_mma::mma_m16n8k16(d[qi], ak, q_b[qi][kk]);
    }
#pragma unroll
    for (int qi = 0; qi < NT; ++qi) {
      s_part[qi][warp][g][2 * t] = d[qi][0];
      s_part[qi][warp][g][2 * t + 1] = d[qi][1];
      s_part[qi][warp][g + 8][2 * t] = d[qi][2];
      s_part[qi][warp][g + 8][2 * t + 1] = d[qi][3];
    }
    __syncthreads();

    // Online softmax for all NT queries in one pass.
#pragma unroll
    for (int qi = 0; qi < NT; ++qi) {
      const int tq = q_base + qi;
      const bool live_q = tq < args.n;
      const int max_pos_q = args.pos0 + tq;
      float px[2][2];
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          v0 += s_part[qi][w][g][2 * t + c];
          v1 += s_part[qi][w][g + 8][2 * t + c];
        }
        const bool ok0 = live_q && (base + g < hi) && (base + g <= max_pos_q);
        const bool ok1 = live_q && (base + g + 8 < hi) && (base + g + 8 <= max_pos_q);
        v0 = ok0 ? v0 : -INFINITY;
        v1 = ok1 ? v1 : -INFINITY;
        float local = fmaxf(v0, v1);
        for (int off = 4; off <= 16; off <<= 1) local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, off));
        const float mn = fmaxf(m[qi][c], local);
        const float corr = (mn == m[qi][c]) ? 1.0f : attn_mma::exp_weight(m[qi][c] - mn);
        const float x0 = ok0 ? attn_mma::exp_weight(v0 - mn) : 0.0f;
        const float x1 = ok1 ? attn_mma::exp_weight(v1 - mn) : 0.0f;
        float sum = x0 + x1;
        for (int off = 4; off <= 16; off <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        l[qi][c] = fmaf(l[qi][c], corr, sum);
        m[qi][c] = mn;
        px[c][0] = x0;
        px[c][1] = x1;
        if (corr != 1.0f) {
#pragma unroll
          for (int j = 0; j < kMmaNFrag; ++j) {
            acc[qi][j][c] *= corr;
            acc[qi][j][2 + c] *= corr;
          }
        }
      }
      s_pb[qi][2 * t][g] = __float2half(px[0][0]);
      s_pb[qi][2 * t + 1][g] = __float2half(px[1][0]);
      s_pb[qi][2 * t][g + 8] = __float2half(px[0][1]);
      s_pb[qi][2 * t + 1][g + 8] = __float2half(px[1][1]);
    }
    __syncthreads();

    // Value MMAs: load transposed V fragment ONCE per output tile and reuse across all NT queries.
    std::uint32_t bp[NT][2];
#pragma unroll
    for (int qi = 0; qi < NT; ++qi) {
      bp[qi][0] = *reinterpret_cast<const std::uint32_t*>(&s_pb[qi][g][2 * t]);
      bp[qi][1] = *reinterpret_cast<const std::uint32_t*>(&s_pb[qi][g][8 + 2 * t]);
    }
#pragma unroll
    for (int j = 0; j < kMmaNFrag; ++j) {
      const int d0 = warp * kMmaWarpDims + 16 * j + g;
      const __half* const v = &s_v[0][d0];
      const std::uint32_t av[4] = {
          attn_mma::half2_at(v + 2 * t * attn_mma::kPitch, attn_mma::kPitch),
          attn_mma::half2_at(v + 2 * t * attn_mma::kPitch + 8, attn_mma::kPitch),
          attn_mma::half2_at(v + (8 + 2 * t) * attn_mma::kPitch, attn_mma::kPitch),
          attn_mma::half2_at(v + (8 + 2 * t) * attn_mma::kPitch + 8, attn_mma::kPitch)};
#pragma unroll
      for (int qi = 0; qi < NT; ++qi) attn_mma::mma_m16n8k16(acc[qi][j], av, bp[qi]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int qi = 0; qi < NT; ++qi) {
    const int tq = q_base + qi;
    if (tq >= args.n) continue;
#pragma unroll
    for (int j = 0; j < kMmaNFrag; ++j) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int dim = warp * kMmaWarpDims + 16 * j + g + 8 * r;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int hl = h_local_base + 2 * t + c;
          args.partial[std::size_t(hl) * args.splits + split].acc[tq * kDim + dim] = acc[qi][j][2 * r + c];
        }
      }
    }
    if (warp == 0) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int hl = h_local_base + 2 * t + c;
        BatchSplitState& st = args.partial[std::size_t(hl) * args.splits + split];
        st.m[tq] = m[qi][c];
        st.l[tq] = l[qi][c];
      }
    }
  }
}

template <KvType TK, KvType TV>
cudaError_t launch_verify_mma(const BatchAttnArgs& args, cudaStream_t stream) {
  const int groups = args.head_count / kMmaHeads;
  if (args.n == 2) {
    batch_verify_mma_kernel<TK, TV, 2><<<dim3(groups, args.splits, 1), kDim, 0, stream>>>(args);
  } else if (args.n == 3 || args.n == 5 || args.n == 6) {
    const int q_tiles = (args.n + 2) / 3;
    batch_verify_mma_kernel<TK, TV, 3><<<dim3(groups * q_tiles, args.splits, 1), kDim, 0, stream>>>(args);
  } else {
    const int q_tiles = (args.n + 3) / 4;
    batch_verify_mma_kernel<TK, TV, 4><<<dim3(groups * q_tiles, args.splits, 1), kDim, 0, stream>>>(args);
  }
  return cudaGetLastError();
}

namespace {

// The store plus the verify kernel: what one card does for the columns it owns.
cudaError_t split_and_store(const BatchAttnArgs& args, cudaStream_t stream) {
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
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  const KvType tk = args.kv_type_k;
  const KvType tv = args.kv_type_v;
  const bool use_mma = args.n >= 2 && (args.head_begin % kMmaHeads == 0) && (args.head_count % kMmaHeads == 0) &&
                       std::getenv("QWEN35MOE_BATCH_ATTN_FFMA") == nullptr;
  if (use_mma) {
    if (tk == KvType::Bf16) {
      if (tv == KvType::Bf16) return launch_verify_mma<KvType::Bf16, KvType::Bf16>(args, stream);
      if (tv == KvType::Q8_0) return launch_verify_mma<KvType::Bf16, KvType::Q8_0>(args, stream);
      return launch_verify_mma<KvType::Bf16, KvType::Q4_0>(args, stream);
    }
    if (tk == KvType::Q8_0) {
      if (tv == KvType::Bf16) return launch_verify_mma<KvType::Q8_0, KvType::Bf16>(args, stream);
      if (tv == KvType::Q8_0) return launch_verify_mma<KvType::Q8_0, KvType::Q8_0>(args, stream);
      return launch_verify_mma<KvType::Q8_0, KvType::Q4_0>(args, stream);
    }
    if (tv == KvType::Bf16) return launch_verify_mma<KvType::Q4_0, KvType::Bf16>(args, stream);
    if (tv == KvType::Q8_0) return launch_verify_mma<KvType::Q4_0, KvType::Q8_0>(args, stream);
    return launch_verify_mma<KvType::Q4_0, KvType::Q4_0>(args, stream);
  }
  const int pairing = head_pairing(args);
  const int pairs = args.n > 1 ? (args.n + kStreams - 1) / kStreams : 1;  // query pairs per verify step
  // Pairs innermost on x (the kernel divides by the same count): co-residency, not L2 distance, decides
  // whether a column is streamed once per pair or once per block group.
  const dim3 grid((args.head_count / pairing) * pairs, args.splits, 1);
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

}  // namespace

cudaError_t batch_attention_split(const BatchAttnArgs& in, cudaStream_t stream) {
  const BatchAttnArgs args = normalised(in);
  if (!valid(args)) return cudaErrorInvalidValue;
  return split_and_store(args, stream);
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
  if (args.n < 1 || args.n > BATCH_MAX) return cudaErrorInvalidValue;
  if (args.q_heads < 1 || args.kv_heads < 1) return cudaErrorInvalidValue;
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

}  // namespace oblinfer::arch::qwen35moe::kernels
