// Constants of the Qwen4-35B-A3B pack: architectures ["Qwen4MoeForConditionalGeneration"], text model_type
// qwen4_moe_text. Every value below is copied from the checkpoint config
// (RadixArk/Qwen4-35B-A3B-NVFP4, config.json fetched 2026-12-06) unless its comment marks it derived.
//
// Header-only on purpose: no CUDA and no core/ headers, so the pack's model and kernel translation units can both
// include it. Constants only; README.md lists what the pack does and does not implement yet.
#pragma once

#include <array>
#include <cstdint>

namespace oblinfer::arch::qwen4 {

// ----------------------------------------------------------------------------------------------- text_config

inline constexpr int HIDDEN = 2048;
inline constexpr int LAYERS = 40;
inline constexpr int VOCAB = 248320;
// config publishes 1048576; the pack's serving ceiling is 262144 (D-20261205-01 acceptance), the same
// convention as qwen35moe.
inline constexpr int MAX_POS = 262144;
inline constexpr float EPS = 1e-6f;  // rms_norm_eps

inline constexpr std::int32_t EOS_TOKEN_ID = 248044;  // also bos_token_id
inline constexpr std::int32_t VISION_START_TOKEN_ID = 248053, VISION_END_TOKEN_ID = 248054;
inline constexpr std::int32_t IMAGE_TOKEN_ID = 248056, VIDEO_TOKEN_ID = 248057;

// ---------------------------------------------------------------------------------------- full attention

// full_attention_interval: layer_types is a fixed 3 linear / 1 full cycle, so layers 3, 7, ..., 39 are full.
inline constexpr int FULL_ATTENTION_INTERVAL = 4;

inline constexpr int HEADS = 16, KV_HEADS = 2, HEAD_DIM = 256;
inline constexpr int Q_DIM = HEADS * HEAD_DIM;      // 4096
inline constexpr int KV_DIM = KV_HEADS * HEAD_DIM;  // 512
// output_gate_type: sigmoid. The checkpoint publishes no standalone gate tensor, so the gate rides the second
// Q_DIM half of q_proj (the qwen35moe layout); not a config field, confirmed against the checkpoint's
// q_proj rows when the attention weights are loaded.
inline constexpr int Q_PROJ_ROWS = 2 * Q_DIM;  // 8192, derived

// rope_parameters: partial_rotary_factor 0.25 on a 256-dim head, theta 1e7, interleaved mrope with
// mrope_section [11, 11, 10].
inline constexpr int ROTARY_DIM = HEAD_DIM / 4;  // 64 rotated of the 256 head dims
inline constexpr float ROPE_THETA = 1e7f;
inline constexpr std::array<int, 3> MROPE_SECTION = {11, 11, 10};
inline constexpr bool MROPE_INTERLEAVED = true;

// ------------------------------------------------------- QSA indexer of the full-attention layers (new vs 3.5)

// The full-attention layers run block-sparse attention: an indexer scores compressed keys and the 512-row
// block selection keeps indexer_budget of them. No analog in qwen35moe.
inline constexpr int INDEXER_BUDGET = 2048;       // indexer_budget
inline constexpr int INDEXER_COMPRESS_RATIO = 4;  // indexer_compress_ratio
inline constexpr int INDEXER_HEAD_DIM = 128;      // indexer_head_dim
inline constexpr int INDEXER_KV_HEADS = 1;        // indexer_kv_heads
inline constexpr int INDEXER_N_HEADS = 4;         // indexer_n_heads

// ---------------------------------------------------------- hyper-connection (GR, new vs 3.5, all layers)

// Gated residual around every attention and MoE sublayer: hc_count streams, input_mix lowrank 256. Replaces
// the per-layer input/post_attention norms of the 3.5 pack - the checkpoint carries neither.
inline constexpr int HC_COUNT = 4;      // hc_count
inline constexpr int HC_LOWRANK = 256;  // hc_lowrank

// ----------------------------------------------------------------------------------- MoE (every layer)

inline constexpr int EXPERTS = 256, TOP_K = 8;
inline constexpr int MOE_INTER = 512;     // moe_intermediate_size, per routed expert
inline constexpr int SHARED_INTER = 512;  // shared_expert_intermediate_size, one shared expert per layer

// ------------------------------------------------------------ linear attention (GDN-style, 30 layers)

inline constexpr int CONV_K = 4;  // linear_conv_kernel_dim
inline constexpr int LIN_KEY_HEADS = 16, LIN_KEY_DIM = 128;
inline constexpr int LIN_VALUE_HEADS = 32, LIN_VALUE_DIM = 128;
inline constexpr int LIN_KEY_DIM_TOT = LIN_KEY_HEADS * LIN_KEY_DIM;        // 2048
inline constexpr int LIN_VALUE_DIM_TOT = LIN_VALUE_HEADS * LIN_VALUE_DIM;  // 4096
// Conv width derived from the Qwen3-Next in_proj layout (q and k channels, then v); not a config field, so it is
// confirmed against the checkpoint's in_proj rows when the GDN weights are loaded.
inline constexpr int LIN_CONV_DIM = 2 * LIN_KEY_DIM_TOT + LIN_VALUE_DIM_TOT;  // 8192
// mamba_ssm_dtype: float32 - the recurrence state and its gates stay FP32.

// ------------------------------------------------- PLE: hashed n-gram table (new vs 3.5, feeds layer 2)

inline constexpr int NGRAM_SIZE = 3;                  // ngram_size
inline constexpr int NGRAM_VOCAB_BASE = 10000000;    // ngram_vocab_size_base
inline constexpr int NGRAM_VOCAB_DIVISIBLE_BY = 512;  // make_ngram_vocab_size_divisible_by
inline constexpr std::array<int, 1> PLE_LAYER_IDS = {2};  // ple_layer_ids: the table feeds layer 2
inline constexpr int PLE_EMBED_DIM = 2048;            // ple_embed_dim
inline constexpr int PLE_CONV_KERNEL = 4;             // ple_conv_kernel_size
inline constexpr int SPLIT_NGRAM_PARTS = 128;         // split_ngram_parts: the FP8 table ships as 128 shards
inline constexpr int HEADS_PER_NGRAM = 8;             // heads_per_ngram
// The checkpoint publishes the PLE block under layers.1 while ple_layer_ids is [2]; the name classifier pins
// the tensors to the published layer.
inline constexpr int PLE_TENSOR_LAYER = 1;

// ----------------------------------------------------------------------------------- MTP head

// mtp_num_hidden_layers: one extra decoder layer after LAYERS that takes the embedding of the next token
// (mtp_use_dedicated_embeddings false). mtp.layer_types is full_attention, so the MTP layer runs QSA too.
inline constexpr int MTP_LAYERS = 1;
inline constexpr int MTP_LAYER_BEGIN = LAYERS;

// ----------------------------------------------------------------------------------- layer type table

enum class LayerKind : std::uint8_t { Linear, Full };

inline constexpr bool is_full_layer(int l) {
  return l % FULL_ATTENTION_INTERVAL == FULL_ATTENTION_INTERVAL - 1;
}
inline constexpr LayerKind layer_kind(int l) { return is_full_layer(l) ? LayerKind::Full : LayerKind::Linear; }

inline constexpr int NUM_FULL_LAYERS = LAYERS / FULL_ATTENTION_INTERVAL;  // 10
inline constexpr int NUM_LINEAR_LAYERS = LAYERS - NUM_FULL_LAYERS;        // 30
static_assert(LAYERS % FULL_ATTENTION_INTERVAL == 0, "layer_types must be a whole number of cycles");

inline constexpr std::array<LayerKind, LAYERS> LAYER_KIND = [] {
  std::array<LayerKind, LAYERS> k{};
  for (int l = 0; l < LAYERS; ++l) k[l] = layer_kind(l);
  return k;
}();

// Per-layer slot in the full-attention KV cache (-1 on linear layers) and in the linear-attention state (-1 on full
// layers), the way the Inkling pack's RING_INDEX / FULL_INDEX map visits.
inline constexpr std::array<int, LAYERS> FULL_INDEX = [] {
  std::array<int, LAYERS> r{};
  int n = 0;
  for (int l = 0; l < LAYERS; ++l) r[l] = is_full_layer(l) ? n++ : -1;
  return r;
}();
inline constexpr std::array<int, LAYERS> LINEAR_INDEX = [] {
  std::array<int, LAYERS> r{};
  int n = 0;
  for (int l = 0; l < LAYERS; ++l) r[l] = is_full_layer(l) ? -1 : n++;
  return r;
}();

static_assert(LAYER_KIND[0] == LayerKind::Linear && LAYER_KIND[1] == LayerKind::Linear &&
                  LAYER_KIND[2] == LayerKind::Linear && LAYER_KIND[3] == LayerKind::Full,
              "text_config.layer_types starts linear, linear, linear, full");
static_assert(LAYER_KIND[LAYERS - 1] == LayerKind::Full, "text_config.layer_types ends on a full-attention layer");
static_assert(FULL_INDEX[LAYERS - 1] == NUM_FULL_LAYERS - 1 && LINEAR_INDEX[LAYERS - 1] == -1);

}  // namespace oblinfer::arch::qwen4