// Prefill-width full attention of the Qwen3.x full-attention layers: a chunk of `n` query rows against the
// layer's whole KV cache in one pass, causal inside the chunk.
//
// The verify path (kernels/batch/batch_attn.*) carries two queries per block, so a 512-row chunk would stream
// the cache 256 times — its cost is the cache read, and the read repeats per pair of queries. Here one block
// owns a *tile* of query rows of one query head and streams the cache once for the whole tile, so the chunk's
// cache traffic falls by the tile width and the kernel stops being memory bound at serving depths.
//
// Shape: one block owns one (query head, query tile, key split). Its warps split the tile's queries between
// them, four per warp; a lane holds eight dims of every query it carries as two 4-dim chunks at a 128-dim
// stride, so thirty-two lanes cover a query's 256 dims exactly once and every shared float4 read is
// conflict-free. The key tile is four rows: one warp decodes a row into shared as floats with its block scale
// applied, all the warps then run their queries against it, and the next tile's raw words are prefetched into
// registers across the tile's single barrier. Every staged cache row therefore feeds the whole query tile —
// thirty-two rows in a 256-thread block — which is where the traffic goes.
//
// Measured on supra (one 5070 Ti, one layer, q8_0, the bench in tests/kernels/test_qwen35moe_prefill_attn.cpp)
// against the shipped per-8-row verify path at the decoder's column count:
//      depth    n     chunk      shipped    cache read
//      32768   64    4376 us     4738 us    0.56 vs 4.5 GB
//      32768  512   34981 us    38302 us    4.6 vs 36 GB
//      98304  128   26397 us    29853 us    3.4 vs 27 GB
//      98304  512  105910 us   122639 us    13.7 vs 109 GB
//     258048  512  281454 us   320803 us    36 vs 287 GB
// so a chunk costs 1.08-1.17x less than the same rows through the verify path while reading 8x less cache, and
// the 512-row chunk across the two cards (one KV head each) takes 52.7 ms at 98304 against 122.6 ms for the
// shipped path on one. The kernel is instruction bound, not memory bound: it runs at 3.9 TFMA/s against the
// 24.5 TFMA/s of pure FFMA this card measures, which is what the traffic advantage does not buy back. At eight
// rows the verify path is still 3.7x cheaper, so the caller should keep chunks below a tile on it.
//
// Split-K is kept for the widths that cannot fill the card on query tiles alone: n = 8 or 64 with sixteen
// heads is a handful of blocks, so the caller cuts the key range into `splits` columns, each block writes one
// PrefillSplitState per (head, query), and prefill_attention_combine merges them with the same log-sum-exp the
// decode path's combine kernel uses. The mma block carries one KV head's whole GQA group over
// PREFILL_TILE_Q_MMA rows, so its block count is kv_heads x ceil(n / PREFILL_TILE_Q_MMA) and a 256-row chunk
// needs two splits to fill the SMs. The chunk's own rows are written to the cache by prefill_attention_store
// first; query row t then sees positions up to and including pos0 + t, which is the causal staircase.
//
// Same contract as the pack's other attention entry points: FP32 q / k_new / v_new in, cache bytes in `KvType`
// (BF16, q8_0 or q4_0, position-major [cache_rows, kv_heads, ATTN_HEAD_DIM], block scales after that many
// rows' values), no allocation, no synchronisation, and a head range so the two cards can each attend the KV
// heads they host. `kv_heads` / `kv_head_base` and `pos_begin` / `cache_rows` carry the same meaning as in the
// single-token and verify kernels: a cache that holds one KV head (one band of a head split, kv_bands.h) sets
// kv_heads = 1 and kv_head_base to the head it owns, and a position band addresses its rows band-local.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "arch/qwen38/kernels/attn/decode_attn.h"

namespace oblinfer::arch::qwen38::kernels {

// Widest chunk the tile grid serves; the tile's query rows are a runtime choice between the two instantiations.
// The FFMA vs tensor-core selector; the sibling pack keeps it in its decode header, qwen38 defines it here.
enum AttnImpl : int { kAttnFfma = 0, kAttnMma = 1, kAttnMmaV2 = 2, kAttnMmaV2F16 = 3 };

inline constexpr int PREFILL_MAX_N = 512;
// Query rows one block carries: four per warp, eight or sixteen warps to the block. The eight-warp block is the
// default and the measured choice — two of them fit an SM, so one tile's barrier is covered by the other tile's
// arithmetic, while the sixteen-warp block is alone on the SM and its barrier stalls the whole SM (measured on
// supra: 111 GB/s demanded against 52 at every depth).
inline constexpr int PREFILL_TILE_Q = 32;
inline constexpr int PREFILL_TILE_Q_WIDE = 64;
// Query rows one tensor-core block carries. Its block owns the whole GQA group (ATTN_HEADS / ATTN_KV_HEADS query
// heads) so one staged KV tile is decoded once for all of them, which is what the 16 rows buy: at 16 rows x 8
// heads a block holds 128 query vectors in 64 accumulator floats a lane, the largest group the register file
// takes at 512 threads.
inline constexpr int PREFILL_TILE_Q_MMA = 16;
// Query rows one v2 tensor-core block carries (16 query tokens x kGroup heads; 1 warp = 1 head x 16 tokens,
// 100% m16n8k16 lane utilization, Q permanently in registers, cp.async nstages=2 from pre-dequantized f16 scratch).
inline constexpr int PREFILL_TILE_Q_V2 = 16;

// Bytes required per side (K or V) for the pre-dequantized f16 scratch buffer `[kv_heads, rows, ATTN_HEAD_DIM]`.
inline std::uint64_t prefill_kv_f16_bytes(int rows, int kv_heads = ATTN_KV_HEADS) {
  return std::uint64_t(rows) * std::uint64_t(kv_heads) * ATTN_HEAD_DIM * sizeof(__half);
}

// One split's state for one (query head, query row): the running max, the denominator and the unnormalised
// numerator, exactly as SplitState carries them for one position.
struct PrefillSplitState {
  float m;
  float l;
  float acc[ATTN_HEAD_DIM];
};

struct PrefillAttnArgs {
  const float* q = nullptr;        // [n, ATTN_HEADS, ATTN_HEAD_DIM], post q_norm and rotary
  const float* k_new = nullptr;    // [n, ATTN_KV_HEADS, ATTN_HEAD_DIM], post k_norm and rotary
  const float* v_new = nullptr;    // [n, ATTN_KV_HEADS, ATTN_HEAD_DIM]
  void* k_cache = nullptr;         // [cache_rows, kv_heads, ATTN_HEAD_DIM] in kv_type_k
  void* v_cache = nullptr;         // same, in kv_type_v
  KvType kv_type_k = KvType::Q8_0;
  KvType kv_type_v = KvType::Q8_0;
  float* out = nullptr;            // [n, ATTN_HEADS, ATTN_HEAD_DIM]
  int pos0 = 0;                    // absolute position of query row 0
  int n = 0;                       // 1..PREFILL_MAX_N
  int max_pos = 0;                 // capacity the chunk may reach (pos0 + n <= max_pos)
  int pos_begin = 0;               // global position of the cache's own row 0 (a band offset; 0 for a full cache)
  int cache_rows = -1;             // rows the cache holds; -1 means max_pos
  // KV heads per cache row and the absolute index of the head a row holds: a cache with one KV head (one band
  // of a head split) sets kv_heads = 1 and kv_head_base to the head it owns. k_new / v_new stay
  // [n, ATTN_KV_HEADS, ATTN_HEAD_DIM]; the store picks the head it owns.
  int kv_heads = ATTN_KV_HEADS;
  int kv_head_base = 0;
  int head_begin = 0;
  int head_count = ATTN_HEADS;
  // Query rows per block: PREFILL_TILE_Q (32, the default) or PREFILL_TILE_Q_WIDE (64). The narrow tile keeps two
  // blocks per SM and is faster everywhere measured; the wide one halves the cache traffic per block and pays
  // for it with a barrier no second block can cover. 0 takes the default.
  int tile_q = 0;
  // Flash splits over the key range: block (head, tile, split) writes one state per (head, query) into
  // partial[((h_local * n) + t) * splits + split], and the combine kernel merges them. Required when
  // splits > 1; unused (and can stay null) otherwise, where the split kernel writes `out` directly.
  PrefillSplitState* partial = nullptr;
  int splits = 1;
  // kAttnMma runs the tensor-core tiles (attn_mma.cuh): one block per (KV head, split, 16-row query tile), the
  // block owning all the query heads of that KV head's GQA group, so a KV row is decoded once for the group. The
  // head window must then start and end on a group boundary; the FFMA tiles take any window. tile_q is not used
  // by the mma path.
  int impl = kAttnFfma;
  // Optional pre-dequantized f16 KV scratch `[kv_heads, used_rows, ATTN_HEAD_DIM]` per side (head-major).
  // Required when `impl` is kAttnMmaV2 or kAttnMmaV2F16; unused otherwise.
  void* k_f16 = nullptr;
  void* v_f16 = nullptr;
  // Optional compact head strides for head-split callers (defaults preserve full-width [n, HEADS, D] layout).
  int q_stride_heads = ATTN_HEADS;
  int kv_stride_heads = ATTN_KV_HEADS;
};

// Stores the chunk's n rows into the cache, then attends them. With splits == 1 this is store + split; above
// that it is store + split + combine. Returns cudaErrorInvalidValue for an out-of-range head window, an empty
// query block or a chunk past the cache, before launching anything.
cudaError_t prefill_attention(const PrefillAttnArgs& args, cudaStream_t stream);

// The three passes on their own, for a caller that pipelines layers or runs one band per card. `split` never
// touches `out` when `partial` is set, so a peer band needs no pointer into another device's memory.
cudaError_t prefill_attention_store(const PrefillAttnArgs& args, cudaStream_t stream);
cudaError_t prefill_attention_dequant(const PrefillAttnArgs& args, cudaStream_t stream);
cudaError_t prefill_attention_split(const PrefillAttnArgs& args, cudaStream_t stream);
cudaError_t prefill_attention_combine(const PrefillAttnArgs& args, cudaStream_t stream);

// FP64 reference over the same cache bytes: stores the n rows the way the store kernel does, then attends
// every (query row, head) pair over positions up to and including its own. Writes `out` for the head window.
void prefill_attention_cpu(const PrefillAttnArgs& args);

}  // namespace oblinfer::arch::qwen38::kernels
