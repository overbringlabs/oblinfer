// Block attention of the DFlash drafter: the one piece of this model that has no sibling in the trunk.
//
// A draft block is `block` (16) positions starting at `block_start`. Every query of the block sees two kinds of
// key:
//   * the context rows that precede the block, `ctx_rows` of them at positions block_start - ctx_rows .. - 1, held
//     in the layer's cache and masked by position: all of them for the full-attention layer, the last `window`
//     for a sliding one (window = 0 means "no window");
//   * the block's own rows, which are all visible to all block queries -- the masked parallel prediction of the
//     block diffusion works because the mask tokens attend to each other bidirectionally. That 16 x 16 sub-block
//     is why one pass produces the whole block instead of block sequential steps.
// So the key sequence is [ctx rows in position order][block rows in block order], and the mask is the predicate
// below: block keys always, context keys by distance.
//
// The cache is BF16, position-major [rows, kv_heads * head_dim], indexed by absolute position modulo `rows`, so a
// sliding layer's cache is a ring of exactly `window` rows and the full layer's is `max_pos` rows.
#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace oblinfer::arch::qwen35moe::kernels {

// Largest block a draft pass proposes, and the largest head this attention kernel takes (4 dims per lane).
inline constexpr int kDFlashMaxBlock = 16;
inline constexpr int kDFlashMaxHeadDim = 128;

// True when block query `query` (0 .. block - 1) may attend key `key` of the [ctx_rows + block] key sequence:
// keys < ctx_rows are context rows ending at block_start - 1, keys >= ctx_rows are the block's own rows.
// Distance from a query at block_start + query to the context row at block_start - ctx_rows + key is
// query + ctx_rows - key; a sliding layer keeps the keys strictly inside `window` of that distance.
__host__ __device__ inline bool dflash_key_visible(int query, int key, int ctx_rows, int window) {
  if (key >= ctx_rows) return true;
  if (window <= 0) return true;
  return query + ctx_rows - key < window;
}

// Stores ctx_rows FP32 rows of k/v at positions pos .. pos + ctx_rows - 1 of a BF16 cache, rounding to BF16 and
// wrapping through the ring (position % cache_rows). A batch longer than the ring only keeps its last cache_rows
// rows, which is exactly what the attention reads; the overwritten rows are never written.
struct DFlashKvStoreArgs {
  void* k_cache = nullptr;      // [cache_rows, kv_heads * head_dim] BF16
  void* v_cache = nullptr;
  const float* k = nullptr;     // [ctx_rows, kv_heads * head_dim], post k_norm and rotary
  const float* v = nullptr;     // [ctx_rows, kv_heads * head_dim]
  int rows = 0;                 // ctx_rows
  int width = 0;                // kv_heads * head_dim
  int pos = 0;                  // position of row 0
  int cache_rows = 0;           // ring size; the full layer passes max_pos
};

cudaError_t dflash_kv_store_rows(const DFlashKvStoreArgs& args, cudaStream_t stream);

// The block attention itself, one warp per (block row, query head). `k_block` / `v_block` are this pass's own
// rows in FP32 and are not part of the cache; the cache holds the context rows below `block_start`.
struct DFlashAttnArgs {
  const float* q = nullptr;       // [block, heads * head_dim], post q_norm and rotary
  const float* k_block = nullptr; // [block, kv_heads * head_dim], post k_norm and rotary
  const float* v_block = nullptr; // [block, kv_heads * head_dim]
  const void* k_cache = nullptr;  // [cache_rows, kv_heads * head_dim] BF16
  const void* v_cache = nullptr;
  float* out = nullptr;           // [block, heads * head_dim], overwritten
  int block = 0;
  int heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int ctx_rows = 0;
  int block_start = 0;            // absolute position of block row 0
  int cache_rows = 0;
  int window = 0;                 // 0: every cached context row is visible
};

cudaError_t dflash_block_attention(const DFlashAttnArgs& args, cudaStream_t stream);

}  // namespace oblinfer::arch::qwen35moe::kernels
