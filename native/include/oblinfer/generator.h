// The token generator interface the server drives (mirror of engine.Engine.generate). CUDA-free so the
// scheduler, the HTTP layer and their tests build without the model; oblinfer_model implements make_generator.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace oblinfer::model {

// Expert residency across two devices (EP, load-time placement): split[l] is the number of layer l's
// LAYER_EXPERTS experts kept on the primary device, the rest live on the second one. 0 (the whole layer's
// experts there), LAYER_EXPERTS (all here) and LAYER_EXPERTS / 2 (contiguous halves: [0, 64) here, [64, 128)
// there, `--expert-split 64`) are loadable; each device holds its shard's rows only and indexes them locally
// (e - base). Default: every expert on the primary.
inline constexpr int EXPERT_RESIDENCY_LAYERS = 24;  // = model.LAYERS
inline constexpr int LAYER_EXPERTS = 128;           // = model.EXPERTS

struct ExpertResidency {
  std::array<std::int16_t, EXPERT_RESIDENCY_LAYERS> split;
  // Not `= {}`: zero-initialising the array would put every layer's experts on the second device.
  ExpertResidency() { split.fill(LAYER_EXPERTS); }
  bool all_primary() const {
    for (std::int16_t s : split)
      if (s != LAYER_EXPERTS) return false;
    return true;
  }
  int device_of(int layer, int expert) const { return expert < split[layer] ? 0 : 1; }
};

struct Sampling {
  float temperature = 1.0f;  // 0 => greedy
  float top_p = 1.0f;
  int top_k = 0;  // 0 => disabled
  std::optional<uint64_t> seed;
  // Teacher-forced replay (test/benchmark only; empty = off): generate() emits exactly these tokens
  // (max_new_tokens is capped at their count), running its real loop along them: plain decoding samples as
  // usual and then takes the forced token; speculative decoding accepts a draft iff it equals the forced token
  // and continues with the forced token after the accepted run. Fills GenerateStats::spec_trace.
  std::span<const int32_t> forced;
};

// The token whose embedding an image token replaces (Inkling `<|unused_200054|>`, Qwen3.5/3.8 `
// 248056`): the chat template's image placeholder.
inline constexpr std::int32_t IMAGE_PLACEHOLDER_ID = 200054;

// How the serving layer prepares pixels for the tower.
enum class ImageResizeMode {
  InklingTileArea,    // area-average downscale only, TILE=40, right/bottom pad inside the ViT
  Qwen3SmartBicubic,  // HF Qwen3 smart_resize (factor = tile, bicubic, exact multiples of tile, no pad)
};

// The vision front end a generator expects: placeholder identity, tile geometry and pixel budgets.
// Defaults describe Inkling-2; generators for other models override `Generator::image_spec()`.
struct ImageSpec {
  std::int32_t placeholder_token_id = IMAGE_PLACEHOLDER_ID;
  std::string placeholder_token_name = "<|unused_200054|>";
  int tile_size = 40;            // pixels per side of one image token (patch * spatial merge)
  int max_tokens_cap = 10609;    // the model's largest image (103 x 103 tiles)
  std::int64_t min_pixels = 0;   // 0: no lower bound; Qwen3: 65536
  std::int64_t max_pixels = 0;   // 0: only the token cap binds; Qwen3: 16777216
  ImageResizeMode resize_mode = ImageResizeMode::InklingTileArea;
};

// One image of a prompt. The chat template marks an image with one placeholder token; the prompt holds
// tokens() ids in its place, one per tile in raster order, whose embeddings the vision tower
// computes from the pixels. These ids are negative (never a vocabulary id) and a function of the image
// content and the tile index (image::token_id), so prompts compare equal exactly when their images do.
struct PromptImage {
  int pos = 0;                                           // prompt position of the image's first token
  int height = 0, width = 0;                             // pixels
  std::shared_ptr<const std::vector<std::uint8_t>> rgb;  // [height, width, 3]
  int grid_rows = 0, grid_cols = 0;  // the tower's tile grid; 0 = legacy ceil(h / 40) x ceil(w / 40)
  [[nodiscard]] int rows() const { return grid_rows > 0 ? grid_rows : (height + 39) / 40; }
  [[nodiscard]] int cols() const { return grid_cols > 0 ? grid_cols : (width + 39) / 40; }
  [[nodiscard]] int tokens() const { return rows() * cols(); }
};

// A prompt: token ids and its images, in the order of their positions (without overlap).
struct Prompt {
  std::span<const std::int32_t> ids;
  std::span<const PromptImage> images;
};

// How the prompt reused the state of earlier requests (reused_tokens were not prefilled again).
enum class Reuse {
  None,        // empty state, the whole prompt prefilled
  Extend,      // the prompt extends the tokens in the state (previous prompt + processed generated tokens)
  Checkpoint,  // restored the checkpoint taken after the previous prompt's prefill (a prefix of this prompt)
  Parked,      // restored a parked conversation's checkpoint (a prefix of this prompt; RuntimeOptions::park_mb)
};
inline const char* to_string(Reuse reuse) {
  switch (reuse) {
    case Reuse::Extend: return "extend";
    case Reuse::Checkpoint: return "checkpoint";
    case Reuse::Parked: return "parked";
    default: return "none";
  }
}

// One speculative round of a forced replay: verify width, accepted drafts, the drafts that would have been
// accepted had all 7 been verified, and GPU time of the round's verify (+ acceptance) and of its draft.
struct SpecRoundRecord {
  int width = 0, accepted = 0, accepted_all = 0;
  float verify_ms = 0, draft_ms = 0;
};

struct GenerateStats {
  int prompt_tokens = 0, reused_tokens = 0, generated_tokens = 0;
  Reuse reuse = Reuse::None;
  double prefill_seconds = 0, decode_seconds = 0;
  int spec_rounds = 0, spec_accepted = 0;
  int spec_drafted = 0;  // draft tokens proposed by the drafter, the honest acceptance denominator
  std::vector<SpecRoundRecord> spec_trace;  // forced replay only
  // Images: tokens of the prompt's images, how many images the vision tower encoded for this request (those
  // not inside the reused prefix) and its time (part of prefill_seconds).
  int image_tokens = 0, images_encoded = 0;
  double vision_seconds = 0;
};
enum class LoopCdMode : int { Off = 0, Hidden = 1, Logits = 2 };

// LoopCD (training-free contrastive decoding between an earlier loop pass and the final pass,
// matching caveman-so/caveling-2-mini modeling_caveling_loopcd.py).
struct LoopCdOptions {
  LoopCdMode mode = LoopCdMode::Off;
  float omega = 0.5f;          // fixed guidance strength (hidden or non-adaptive logits)
  float omega_max = 0.5f;      // adaptive ceiling: omega_max * (1 - (p_top1 - p_top2))
  bool adaptive = false;       // logits mode only
  bool answer_only = false;    // logits mode only: guide only inside answer/tool blocks, never control tokens
  int reference_pass = 1;      // 1-based reference pass in [1, PASSES - 1]
  float plausibility = 0.f;    // logits mode only: >0 in (0, 1) masks tokens with p < plausibility * p_max
  bool active() const { return mode != LoopCdMode::Off && (omega > 0.f || (adaptive && omega_max > 0.f)); }
  static LoopCdOptions recommended() {
    LoopCdOptions o;
    o.mode = LoopCdMode::Logits;
    o.omega = 0.5f;
    o.omega_max = 0.5f;
    o.adaptive = true;
    o.answer_only = true;
    o.reference_pass = 1;
    return o;
  }
};

struct RuntimeOptions {
  std::filesystem::path model_dir, ablation;  // empty ablation: original model
  int max_ctx = 65536;
  // Tokens per prefill chunk. 3072 (the largest the sliding attention takes) reads a long prompt 6-10% faster
  // than 2048 for 0.38 GB more scratch; results differ between chunk sizes only by rounding.
  int prefill_chunk = 3072;
  bool dense_fp8 = true, kv_fp8 = false, spec = false;
  float spec_threshold = 0.8f;
  // SealKV (arXiv 2612.02036, D-20261207-09): payload bits per value for the inkling full-attention
  // caches - 4 = seal4 (the shipped rung), 2/3 reserved, 0 = off (the linear fp8/bf16 cache).
  // With it set, the full visits keep a BF16 sink + rotated BF16 ring + sealed CPTC blocks instead
  // of linear rows. Non-inkling architectures ignore this option.
  int kv_seal_b = 0;
  // Conversation parking: device memory (MiB) for the checkpoints of conversations displaced by another
  // one, least recently used evicted, all released when a device allocation fails; 0 disables; negative:
  // min(3072, free memory after start-up - 4096), at least 0.
  int park_mb = -1;
  // Image input: load the vision tower and accept prompts with images. By default the tower's weights
  // live in PINNED HOST RAM (operator ruling 2026-12-04: never at the language model's KV capacity);
  // a vision request borrows a device arena and hands it back. vision_vram opts into device residency
  // (faster per image, permanent VRAM cost; the capacity ladder then prices the tower in).
  bool vision = false;
  bool vision_vram = false;
  // Primary CUDA device (default 0; set it to the card in the clean PCIe x8 slot on x8+x4 pairs).
  int device = 0;
  // Expert parallelism: the CUDA device opened as the second device; expert weights can be loaded onto it
  // (expert_residency) and their visits run there. Decode's other kernels stay on the primary device. Negative:
  // one device.
  int second_gpu = -1;
  // LAYER_EXPERTS and LAYER_EXPERTS / 2 (64/64 contiguous halves, --expert-split 64) load. With any layer
  // moved, a decode step spans two devices: it runs eagerly (no CUDA graph) and DSpark verifies eagerly at one
  // extra host synchronisation per round. A prompt is prefilled in chunks, hopping each remote layer's grouped
  // expert GEMM.
  ExpertResidency expert_residency;
  // KV-head split: KV_SPLIT_SECOND_HEADS of the 8 full-attention KV heads are cached and attended on the
  // second device (the rest stay here), so the full-visit KV bytes stream over both DRAM buses. Write both shards:
  // the chunked prefill and the decode step. Needs second_gpu and a table that puts some experts on the second
  // device (a split visit hops, so it cannot be a captured step); not with every layer's experts there (VRAM:
  bool kv_split = false;
  LoopCdOptions loopcd;
};

class Generator {
 public:
  virtual ~Generator() = default;
  virtual std::string model_id() const = 0;  // "inkling-2-mini-abliterated" with an ablation, else "inkling-2-mini"
  virtual int max_model_len() const = 0;     // = max_ctx
  // One request at a time. Emits sampled tokens in order through on_tokens (a speculative round emits several);
  // stops after a token in stop_ids, after max_new_tokens, or when on_tokens returns false (cancel).
  // Throws std::invalid_argument when the prompt does not fit max_ctx (reserve as engine.py does).
  virtual GenerateStats generate(std::span<const int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                                 std::span<const int32_t> stop_ids,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens) = 0;
  // The same for a prompt with images. Generators without image input take prompts without images only.
  virtual GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                                 std::span<const int32_t> stop_ids,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens) {
    if (!prompt.images.empty()) throw std::invalid_argument("this generator does not take images");
    return generate(prompt.ids, max_new_tokens, sampling, stop_ids, on_tokens);
  }
  virtual bool supports_images() const { return false; }
  // The placeholder identity, tile geometry and pixel budgets `generate(const Prompt& ...)` expects.
  virtual ImageSpec image_spec() const { return {}; }
};

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options);  // the model (oblinfer_model)

}  // namespace oblinfer::model
