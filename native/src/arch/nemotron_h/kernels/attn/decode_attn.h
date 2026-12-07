// Nemotron-H full attention: 32 query heads, 2 KV heads, head_dim 128. No rotary embedding and no q/k norm
// (llama.cpp calls build_qkv then build_attn with no rope node). FP8 E4M3 KV cache with one F32 scale per K
// and V tensor. Positions are int64_t end to end; no int arithmetic wraps.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace oblinfer::arch::nemotron_h::kernels {

inline constexpr int NH_ATTN_HEADS = 32;
inline constexpr int NH_KV_HEADS = 2;
inline constexpr int NH_HEAD_DIM = 128;
inline constexpr int kAttnMaxSplits = 16;  // split-K ceiling; more blocks than this stop helping at depth

// One (head, split) partial of the online softmax over a position range: max score, weight sum, and the
// unnormalised weighted value sum. The combine merges `splits` of these with max-shifted weights.
struct DecodeSplitState {
  float m = -1e30f;
  float l = 0.0f;
  float acc[NH_HEAD_DIM] = {};
};


struct AttnArgs {
  const float* q = nullptr;    // [heads, head_dim]
  const float* k_new = nullptr;// [kv_heads, head_dim]
  const float* v_new = nullptr;// [kv_heads, head_dim]
  void* k_cache = nullptr;     // [cache_rows, kv_heads, head_dim] FP8 E4M3 (or FP32 when kv_fp8 is false)
  void* v_cache = nullptr;
  float k_scale = 1.0f;
  float v_scale = 1.0f;
  float* out = nullptr;        // [heads, head_dim]
  std::int64_t position = 0;
  std::int64_t pos_begin = 0;  // global position of cache row 0
  std::int64_t pos_count = 0;  // positions 0..position inclusive that are valid
  std::int64_t cache_rows = -1;// -1 means max_pos - pos_begin
  std::int64_t max_pos = 0;
  int heads = NH_ATTN_HEADS;
  int kv_heads = NH_KV_HEADS;
  int head_dim = NH_HEAD_DIM;
  bool kv_fp8 = true;
  // Split-K decode: when `splits > 1` and `partial` is set, two launches replace the single-pass kernel -
  // `splits` position ranges written as online-softmax triples, then one combine per head. Caller owns the
  // buffer ([heads, splits] states) so the step never allocates.
  DecodeSplitState* partial = nullptr;
  int splits = 1;
};

// Returns false without touching the cache when position >= max_pos or the cache band cannot hold the new row.
// With `partial` set and `splits > 1` it writes the new row once and runs the split-K path; otherwise the
// single-pass kernel. Both paths write `out` and the same cache row, so the split test can compare them.
bool decode_attn(const AttnArgs& args, cudaStream_t stream);

// Split count for a given position count: about one split per 8k positions, 1..16. Callers set
// `args.splits` from this so the threshold lives in one place.
int decode_attn_auto_splits(std::int64_t pos_count);

// The two halves, exposed for the oracle test. Both skip the cache write; `decode_attn_split` does not store
// the new row either, so a caller using them directly must store it first (that is what decode_attn does).
bool decode_attn_split(const AttnArgs& args, DecodeSplitState* partial, int splits, cudaStream_t stream);
bool decode_attn_combine(const AttnArgs& args, const DecodeSplitState* partial, int splits, cudaStream_t stream);


}  // namespace oblinfer::arch::nemotron_h::kernels
