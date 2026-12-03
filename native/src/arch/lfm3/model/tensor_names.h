// GGUF tensor names of the LFM3 pack, parsed into typed keys, plus a whole-file inventory check.
//
// Grammar verified 2026-12-02 against the two production files on turbo (llama.cpp 51ab45e3c):
//   global    token_embd.weight, output_norm.weight, rope_freqs.weight (no output.weight: tied)
//   norms     blk.N.attn_norm / ffn_norm / post_attention_norm / post_ffw_norm .weight   (all 24)
//   conv      blk.N.shortconv.conv / in_proj / out_proj .weight                          (13 layers)
//   attn      blk.N.attn_q / attn_k / attn_v / attn_output / attn_gate .weight,
//             blk.N.attn_q_norm / attn_k_norm .weight                                    (11 layers)
//   ffn       blk.N.ffn_gate / ffn_up / ffn_down .weight                                 (all 24)
//   nvfp4 add blk.N.ffn_X.scale + blk.N.ffn_X.input_scale (rank-1 f32) beside every NVFP4 tensor;
//             in the shipped repack ONLY the FFN is NVFP4, attention and conv stay Q8_0.
//
// Host-only: no CUDA and no core/ headers, so the name and inventory tests run everywhere.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace oblinfer::arch::lfm3 {

enum class Role : std::uint8_t {
  TokEmb, OutNorm, RopeFreqs,
  AttnNorm, FfnNorm, PostAttnNorm, PostFfnNorm,
  AttnQ, AttnK, AttnV, AttnO, AttnGate, QNorm, KNorm,
  ConvKernel, ConvIn, ConvOut,
  FfnGate, FfnUp, FfnDown,
  Scale,        // "<ffn projection>.scale" (rank-1 f32 tensor scale)
  InputScale,   // "<ffn projection>.input_scale" (rank-1 f32; W4A4 only — the engine ignores it)
};

struct TensorKey {
  Role role;
  Role base = role;  // for Scale/InputScale: the projection the triple hangs off (FfnGate/Up/Down)
  int layer = -1;    // -1 for globals
};

// Parses one GGUF tensor name; nullopt for anything outside the grammar above.
std::optional<TensorKey> classify(std::string_view name);
// The GGUF name a (role, layer) occupies in a valid file; "" for Scale/InputScale (ambiguous base).
std::string name_of(Role role, int layer);
std::string_view role_name(Role r);

// One file entry as the checker sees it (decoupled from the core reader's types on purpose).
struct RawTensor {
  std::string_view name;
  std::uint32_t ggml_type;                              // ggml.h wire id
  std::array<std::int64_t, 4> ne{};                     // innermost first, unused slots 1
  int rank = 0;
};

// ggml wire ids the expected inventory speaks (kept numeric so this header stays core-free).
inline constexpr std::uint32_t GGML_F32 = 0, GGML_Q8_0 = 8, GGML_NVFP4 = 40;

struct InventoryIssue {
  std::string what;  // self-contained message; empty result vector means a clean file
};

// Full-file verification: every name classifies, no duplicates, every role appears with the
// constant-derived shape and a type legal for the file's quantization (mixed NVFP4-repacked files
// carry ffn NVFP4 + scale/input_scale triples and q8_0/f32 elsewhere; pure files have no NVFP4).
std::vector<InventoryIssue> check_inventory(std::span<const RawTensor> tensors);

} // namespace oblinfer::arch::lfm3
