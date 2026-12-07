// QSA (block-sparse attention) decode kernels of the Qwen4-35B-A3B full-attention layers, and their FP64
// host oracles.
//
// Numerical semantics: the transformers 5.20.2 qwen4_exp modeling code (Qwen4ExpTextQSAIndexer +
// Qwen4ExpTextAttention, the ground truth the checkpoint ships with). Selection semantics match llama.cpp's
// qwen4exp k-pool indexer (build_qsa_sel: block-level top-k over pooled keys plus the structural tail) and
// basalt's qwen4exp decomposition (pool -> norm -> rope -> score -> radix top-k -> gather/attend), including
// its tie-break rule (score descending, block index ascending). One deviation from basalt, deliberate:
// basalt scores per CELL with a +1e9 tail bias and a fixed width of top_k + r - 1 cells, which can pad the
// selection with a partial block at score ties; transformers and llama.cpp select whole blocks only
// (min(budget/r, n_complete) of them) plus the incomplete tail, so this pack does the same.
//
// The decode chain of one QSA layer, per token (the prefill indexer is sub-slice 2b and lands with it):
//
//   qsa_q_norm_rope  indexer query: per-head RMSNorm over 128 (weight bf16 stores the raw delta w;
//                    (1 + w) applied in fp32 like the reference), then partial rotary on the leading
//                    64 dims (theta 1e7) at the token's position.
//   qsa_score        one warp per complete block b (cells 4b..4b+3): pool the four raw indexer keys
//                    (fp32 mean, rounded to bf16 like the model's .float().mean().to(bf16)), k_layernorm
//                    (fp32, rounded to bf16), rotary at the block's FIRST member position 4b (rounded to
//                    bf16), then the four indexer-head dots against q_idx in fp32, relu per head, summed
//                    over heads, divided by sqrt(128). Incomplete tail cells are never scored: they are
//                    selected structurally, like the mask says.
//   qsa_select       top min(512, n_complete) block ids by score (radix select on the order key, 8 bits
//                    per pass, ties by ascending block index), ascending, plus the count in a device int.
//   qsa_attend       gather the selected cells (4 per block, ascending) plus the tail, GQA attention
//                    (q head h reads kv head h / (HEADS/KV_HEADS)), fp32 scores and softmax, probabilities
//                    rounded to bf16 like the model's .to(query.dtype), P@V accumulated in fp32 and
//                    rounded to bf16, then the output gate: sigmoid (fp32, rounded to bf16) times the
//                    attention result, rounded to bf16 once, stored fp32.
//
// The indexer key cache is bf16 (256 B per token per QSA layer, one KV head), the main K/V cache is the
// caller's buffer at [n_kv, KV_HEADS, HEAD_DIM] bf16. Paging, bands and the host-resident pool are the
// cache manager's business (slice 3); this slice takes contiguous cell-major buffers.
//
// Every kernel has a host oracle in qsa_ref.cpp: the same chain in FP64 with bf16 rounding at the same
// stage boundaries. The kernels are fp32 with their own reduction orders, so oracle agreement is a
// tolerance, not a bit-match - the repo's twin pattern (qwen35moe/kernels/attn/rope_norm.cu). The
// bit-identical contract inside the pack is between kernel entry points, never between kernel and oracle.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "arch/qwen4/model/model_data.h"

namespace oblinfer::arch::qwen4::kernels {

// Indexer geometry, re-exported at kernel scope.
constexpr int IDX_HEADS = INDEXER_N_HEADS;              // 4 query heads
constexpr int IDX_DIM = INDEXER_HEAD_DIM;               // 128
constexpr int IDX_R = INDEXER_COMPRESS_RATIO;           // 4 cells per block
constexpr int IDX_TOPK_BLOCKS = INDEXER_BUDGET / IDX_R;  // 512 blocks
constexpr int IDX_ROT = ROTARY_DIM;                     // 64 rotated of the 128 indexer dims
// transformers divides the summed relu scores by sqrt(index_head_dim); the kernel divides by the fp32
// rounding of that value, which is what torch's fp32 scalar division computes.
constexpr float IDX_SQRT_DIM = 11.313708498984761f;
// eager_attention_forward's scaling: head_dim ** -0.5 = 1/16, exact.
constexpr float ATTN_SCALE = 0.0625f;

static_assert(HEADS % KV_HEADS == 0, "GQA groups must be whole");
static_assert(INDEXER_BUDGET % IDX_R == 0, "the selection budget must be whole blocks");
static_assert(IDX_ROT % 2 == 0, "rotate_half needs even pairs");

// One QSA layer's indexer query: raw projection split, then RMSNorm + partial rotary in place.
struct QsaQNormRopeArgs {
  float* q = nullptr;                   // [IDX_HEADS, IDX_DIM], normed + rotated in place
  const __nv_bfloat16* q_weight = nullptr;  // [IDX_DIM] k_layernorm-style weight, bf16 as stored
  int pos = 0;                          // the token's position
};

cudaError_t qsa_q_norm_rope(QsaQNormRopeArgs args, cudaStream_t stream);
void qsa_q_norm_rope_cpu(QsaQNormRopeArgs args);

// Per-complete-block indexer scores. q_idx must already be normed + rotated (qsa_q_norm_rope).
struct QsaScoreArgs {
  const float* q_idx = nullptr;             // [IDX_HEADS, IDX_DIM] fp32
  const __nv_bfloat16* raw_keys = nullptr;  // [n_kv, IDX_DIM] bf16, the indexer key cache (1 KV head)
  const __nv_bfloat16* k_weight = nullptr;  // [IDX_DIM] bf16, k_layernorm weight
  int n_kv = 0;                             // cells in the cache (pos + 1 after this token's append)
  float* scores = nullptr;                  // [n_kv / IDX_R] out, fp32
};

cudaError_t qsa_score(QsaScoreArgs args, cudaStream_t stream);
void qsa_score_cpu(QsaScoreArgs args);

// Top min(IDX_TOPK_BLOCKS, n_complete) block ids, ascending. n_sel is a device int the attend kernel
// reads, so no host sync sits between select and attend (the decode graph will capture both).
struct QsaSelectArgs {
  const float* scores = nullptr;  // [n_complete]
  int n_complete = 0;
  int* sel_blocks = nullptr;  // [<= IDX_TOPK_BLOCKS] out
  int* n_sel = nullptr;       // [1] out, device int
};

cudaError_t qsa_select(QsaSelectArgs args, cudaStream_t stream);
void qsa_select_cpu(QsaSelectArgs args);

// Block-sparse gated attention over the selected cells plus the tail.
struct QsaAttendArgs {
  const float* q = nullptr;             // [HEADS, HEAD_DIM] fp32, normed + rotated
  const float* gate = nullptr;          // [HEADS, HEAD_DIM] fp32, the raw gate half of q_proj
  const __nv_bfloat16* k_cache = nullptr;  // [n_kv, KV_HEADS, HEAD_DIM] bf16
  const __nv_bfloat16* v_cache = nullptr;  // same shape
  const int* sel_blocks = nullptr;         // [n_sel] from qsa_select
  const int* n_sel = nullptr;              // [1] device int
  int tail_start = 0;                      // n_complete * IDX_R: the cells no block covers
  int n_kv = 0;
  float* out = nullptr;  // [HEADS, HEAD_DIM] fp32 out, gated
};

cudaError_t qsa_attend(QsaAttendArgs args, cudaStream_t stream);
void qsa_attend_cpu(QsaAttendArgs args);

}  // namespace oblinfer::arch::qwen4::kernels