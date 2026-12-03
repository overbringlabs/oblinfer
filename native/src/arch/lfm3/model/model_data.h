// Constants of the LFM3 pack: architecture "Lfm3ForCausalLM" / GGUF "lfm3", one shape (1.7B).
// Values copied from LiquidAI/LFM3-1.7B config.json (fetched 2026-12-02) and cross-read from
// /home/tisaak/models/LFM3-1.7B-Q8_0.gguf metadata (lfm3.* keys), not inferred.
//
// The architecture: 24 layers in a fixed pattern — 13 shortconv-only, 6 full attention, 5 sliding
// (256) attention; every layer carries a dense SwiGLU FFN and sandwich (post-)norms. Attention is
// 16Q/4KV at head_dim 128 with a per-head sigmoid output gate and q/k per-head RMS; full layers
// rotate only half the head (partial_rotary_factor 0.5, theta 1e6), sliding layers rotate fully
// (theta 1e4) — the GGUF ships one rope_freqs tensor of 64 pairs, duplicated across full layers.
// Embeddings are tied (vocab 128k x hidden 2048), stored once as token_embd.weight.
//
// Header-only on purpose: no CUDA and no core/ headers, so pack TUs and the host tests can both
// include it. Constants only; README.md states what the pack does and does not implement yet.
#pragma once

#include <array>
#include <cstdint>

namespace oblinfer::arch::lfm3 {

inline constexpr int LAYERS = 24;      // lfm3.block_count
inline constexpr int HIDDEN = 2048;    // lfm3.embedding_length
inline constexpr int FFN = 7680;       // lfm3.feed_forward_length (also the llama.cpp LLM_TYPE_1_7B marker)
inline constexpr int VOCAB = 128000;   // lfm3.vocab_size
inline constexpr int MAX_POS = 262144; // lfm3.context_length
inline constexpr float EPS = 1e-5f;    // lfm3.attention.layer_norm_rms_epsilon (config norm_eps)

// ------------------------------------------------------------------ attention (full + sliding layers)

inline constexpr int HEADS = 16;       // lfm3.attention.head_count
inline constexpr int KV_HEADS = 4;     // lfm3.attention.head_count_kv (attention layers only)
inline constexpr int HEAD_DIM = 128;   // lfm3.attention.key_length
inline constexpr int GATE_HEADS = HEADS; // attn_gate: one sigmoid per head, {HIDDEN, HEADS}
inline constexpr int SWA_WINDOW = 256; // lfm3.attention.sliding_window

// rope_parameters: full_attention partial_rotary_factor 0.5 theta 1e6; sliding_attention full rotary
// theta 1e4 (no partial factor in the config).
inline constexpr float ROPE_THETA_FULL = 1e6f;
inline constexpr float ROPE_THETA_SWA = 1e4f;
inline constexpr int ROTARY_DIM_FULL = HEAD_DIM / 2; // 64
inline constexpr int ROTARY_DIM_SWA = HEAD_DIM;      // 128

// -------------------------------------------------------------------------------------------- conv layers

// conv_L_cache 7: kernel window of d_conv = conv_L_cache - 1 = 6 taps; llama.cpp's is_recr test is
// n_head_kv(layer) == 0. The GGUF stores the depthwise kernel as shortconv.conv.weight {6+1, HIDDEN}
// (ne0 = window, per ssm-conv's nc = src1->ne[0]) with in/out projections {HIDDEN, 3*HIDDEN} and
// {HIDDEN, HIDDEN}; in_proj splits b | c | x, y = out_proj(c * conv(b*x)).
inline constexpr int CONVK = 7;        // lfm3.conv_l_cache; taps = CONVK - 1 = 6
inline constexpr int CONV_INNER = 3 * HIDDEN;

// ------------------------------------------------------------------------------- sampling / specials

inline constexpr std::int32_t BOS_TOKEN_ID = 124894, EOS_TOKEN_ID = 124900, PAD_TOKEN_ID = 124893;

// --------------------------------------------------------------------------- layer kind table (24)

// From config layer_types, verified against the GGUF's lfm3.attention.sliding_window_pattern and
// per-layer head_count_kv (2026-12-02): indices 2,6,10,14,18,22 full; 4,8,12,16,20 sliding; rest conv.
enum class LayerKind : std::uint8_t { Conv, Full, Swa };

inline constexpr std::array<LayerKind, LAYERS> LAYER_KIND = {
  LayerKind::Conv, LayerKind::Conv, LayerKind::Full, LayerKind::Conv, LayerKind::Swa,  LayerKind::Conv,
  LayerKind::Full, LayerKind::Conv, LayerKind::Swa,  LayerKind::Conv, LayerKind::Full, LayerKind::Conv,
  LayerKind::Swa,  LayerKind::Conv, LayerKind::Full, LayerKind::Conv, LayerKind::Swa,  LayerKind::Conv,
  LayerKind::Full, LayerKind::Conv, LayerKind::Swa,  LayerKind::Conv, LayerKind::Full, LayerKind::Conv,
};

inline constexpr int NUM_CONV = 13, NUM_FULL = 6, NUM_SWA = 5;
inline constexpr int NUM_KV_SLOTS = NUM_FULL; // only full layers accumulate KV past the window

inline constexpr bool is_conv_layer(int l) { return LAYER_KIND[l] == LayerKind::Conv; }
inline constexpr bool is_attn_layer(int l) { return LAYER_KIND[l] != LayerKind::Conv; }
inline constexpr bool is_swa_layer(int l) { return LAYER_KIND[l] == LayerKind::Swa; }
inline constexpr bool is_full_layer(int l) { return LAYER_KIND[l] == LayerKind::Full; }

} // namespace oblinfer::arch::lfm3
