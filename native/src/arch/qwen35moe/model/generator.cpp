// qwen35moe serving generator for oblinfer (OpenAI-compatible / llama-swap).
//
// Default topology: True Megatron TP (`tp-megatron`, 80x 2048-float allreduces, chunk-512, prefill_flash_v2,
// FP4 + FP8MMA prefill, dual-card CUDA graphs for decode and verify, tensor-core batch_verify_mma_kernel,
// 2-card vocab-split Q4_0 MTP drafter with tensor-core kAttnMma attention).
//
// Multi-GPU selection:
//   - Explicit `--device A --second-gpu B` pins primary=A (hosts MTP drafter), secondary=B.
//   - Otherwise `QWEN35MOE_DEVICES=A,B` or automatic selection (picks GPU 1 as primary if it has >512 MiB
//     more free VRAM than GPU 0 — e.g. turbo's clean GPU 1 + desktop GPU 0 topology; equal cards keep 0,1).
//
// Decoding modes:
//   - Greedy (temperature <= 0) with `--spec`: streaming adaptive MTP speculative decoding via MtpDrafter +
//     graphed Megatron verify + GDN prefix replay.
//   - Greedy without `--spec`: dual-card graphed plain decode (`Decoder::step`).
//   - Sampling (temperature > 0): top_k / top_p / temperature sampling over `Decoder::logits()` on graphed
//     plain decode so OpenAI/llama-swap requests with arbitrary sampling params always succeed.
//
// Cross-turn KV/GDN prefix reuse: Extend (prompt extends live state), Checkpoint (prompt shares prefix past
// last prefill boundary via save_anchor_gdn/restore_anchor_gdn), or None (reset_linear_state + cold prefill).
#include "oblinfer/generator.h"

#include "arch/qwen35moe/model/decoder.h"
#include "arch/qwen35moe/model/model_data.h"
#include "arch/qwen35moe/model/mtp.h"
#include "arch/qwen35moe/model/prefill.h"
#include "arch/qwen35moe/model/uploader.h"
#include "core/safetensors.h"
#include "vision/qwen3vl/encoder.h"
#include "vision/qwen3vl/mrope.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace oblinfer::model {
namespace qwen = oblinfer::arch::qwen35moe;

namespace {

const void* arena_tensor_on(const qwen::TextArena& arena, const char* name, int span) {
  for (const qwen::PlacedTensor& t : arena.placed) {
    if (t.span == span && t.name == name) {
      return static_cast<const std::byte*>(arena.spans[std::size_t(t.span)].device) + t.offset;
    }
  }
  return nullptr;
}

float arena_scalar_on(const qwen::TextArena& arena, const char* name, int span) {
  const void* at = arena_tensor_on(arena, name, span);
  float v = 1.0f;
  if (at) {
    cudaSetDevice(arena.spans[std::size_t(span)].cuda_device);
    cudaMemcpy(&v, at, sizeof(float), cudaMemcpyDeviceToHost);
  }
  return v;
}

qwen::MtpTrunkHead build_trunk_head(const qwen::TextArena& arena) {
  qwen::MtpTrunkHead head;
  head.embed_tokens =
      static_cast<const __nv_bfloat16*>(arena_tensor_on(arena, "model.language_model.embed_tokens.weight", 0));
  head.head_w = static_cast<const std::uint8_t*>(arena_tensor_on(arena, "lm_head.weight", 0));
  head.head_scales = static_cast<const std::uint8_t*>(arena_tensor_on(arena, "lm_head.weight_scale", 0));
  head.head_scale = arena_scalar_on(arena, "lm_head.weight_scale_2", 0);
  // The unsloth export ships lm_head as FP8 E4M3 [VOCAB, HIDDEN] with per-output-row BF16 scales: same
  // tensor names, and the weight's byte count summed over spans separates the forms exactly
  // (VOCAB * HIDDEN for FP8, half for packed — the megatron layout vocab-splits the rows).
  // head_scales then reads as the row vector, not block scales.
  std::uint64_t head_bytes = 0;
  for (const qwen::PlacedTensor& t : arena.placed)
    if (t.name == "lm_head.weight") head_bytes += t.bytes;
  head.head_fp8 = head_bytes == std::uint64_t(qwen::VOCAB) * qwen::HIDDEN;
  if (arena.mode == qwen::PlacementMode::TensorParallelMegatron && arena.spans.size() >= 2) {
    for (const qwen::PlacedTensor& t : arena.placed) {
      if (t.name == "lm_head.weight") {
        const int rows = int(head.head_fp8 ? t.bytes / qwen::HIDDEN : t.bytes / (qwen::HIDDEN / 2));
        if (t.span == 0) {
          head.head_rows = rows;
        } else if (t.span == 1) {
          head.peer_device = arena.spans[1].cuda_device;
          head.peer_head_w = static_cast<const std::uint8_t*>(arena.spans[1].device) + t.offset;
          head.peer_head_rows = rows;
        }
      } else if (t.name == "lm_head.weight_scale" && t.span == 1) {
        head.peer_head_scales = static_cast<const std::uint8_t*>(arena.spans[1].device) + t.offset;
      }
    }
  }
  return head;
}

int argmax_host(const float* logits, int n) {
  int best = 0;
  float best_v = logits[0];
  for (int i = 1; i < n; ++i) {
    if (logits[i] > best_v) {
      best_v = logits[i];
      best = i;
    }
  }
  return best;
}

int sample_logits(const float* logits, int vocab, const Sampling& s, std::mt19937_64& rng) {
  if (s.temperature <= 1e-5f) return argmax_host(logits, vocab);
  const float inv_t = 1.0f / s.temperature;
  const int k = (s.top_k > 0 && s.top_k < vocab) ? s.top_k : vocab;
  // Partial sort indices when top_k is small (typical k=20..100) to avoid sorting all 248,320 logits.
  std::vector<std::pair<float, int>> cand;
  if (k < vocab) {
    // Fast threshold pre-filter: find max first, keep top-k via nth_element on a small pass or min-heap.
    cand.reserve(std::size_t(k));
    auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; };
    for (int i = 0; i < vocab; ++i) {
      const float v = logits[i];
      if (int(cand.size()) < k) {
        cand.emplace_back(v, i);
        if (int(cand.size()) == k) std::make_heap(cand.begin(), cand.end(), cmp);
      } else if (v > cand.front().first) {
        std::pop_heap(cand.begin(), cand.end(), cmp);
        cand.back() = {v, i};
        std::push_heap(cand.begin(), cand.end(), cmp);
      }
    }
    std::sort(cand.begin(), cand.end(),
              [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
  } else {
    float max_v = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab; ++i) max_v = std::max(max_v, logits[i]);
    const float cutoff = max_v - 18.0f * s.temperature;  // exp(-18) < 2e-8
    for (int i = 0; i < vocab; ++i) {
      if (logits[i] >= cutoff) cand.emplace_back(logits[i], i);
    }
    std::sort(cand.begin(), cand.end(),
              [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
  }
  if (cand.empty()) return argmax_host(logits, vocab);

  const float max_l = cand.front().first;
  std::vector<double> probs(cand.size());
  double sum = 0.0;
  for (std::size_t i = 0; i < cand.size(); ++i) {
    probs[i] = std::exp(double((cand[i].first - max_l) * inv_t));
    sum += probs[i];
  }
  if (sum <= 0.0) return cand.front().second;
  for (double& p : probs) p /= sum;

  std::size_t keep = probs.size();
  if (s.top_p > 0.0f && s.top_p < 1.0f) {
    double cum = 0.0;
    keep = 0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
      cum += probs[i];
      ++keep;
      if (cum >= double(s.top_p)) break;
    }
  }
  double keep_sum = 0.0;
  for (std::size_t i = 0; i < keep; ++i) keep_sum += probs[i];
  std::uniform_real_distribution<double> uni(0.0, keep_sum);
  double r = uni(rng);
  for (std::size_t i = 0; i < keep; ++i) {
    r -= probs[i];
    if (r <= 0.0) return cand[i].second;
  }
  return cand[keep - 1].second;
}

bool is_stop_token(int tok, std::span<const int32_t> stop_ids) {
  return std::find(stop_ids.begin(), stop_ids.end(), int32_t(tok)) != stop_ids.end();
}

}  // namespace

class Qwen35MoeGenerator final : public Generator {
 public:
  explicit Qwen35MoeGenerator(const RuntimeOptions& options) {
    // Spin-ring TP kernels wait on a peer flag; eager module loading prevents lazy CUDA loader deadlocks.
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    model_dir_ = options.model_dir;
    vision_vram_ = options.vision_vram;

    max_ctx_ = options.max_ctx > 0 ? options.max_ctx : qwen::MAX_POS;
    if (!std::getenv("QWEN35MOE_MAXPOS")) {
      setenv("QWEN35MOE_MAXPOS", std::to_string(max_ctx_).c_str(), 1);
    }
    if (options.prefill_chunk > 0 && !std::getenv("QWEN35MOE_PREFILL_CHUNK")) {
      const int clamped = std::clamp(options.prefill_chunk, qwen::kernels::BATCH_MAX, qwen::Decoder::kPrefillRows);
      setenv("QWEN35MOE_PREFILL_CHUNK", std::to_string(clamped).c_str(), 1);
    }
    if (options.kv_fp8 && !std::getenv("QWEN35MOE_CTK") && !std::getenv("QWEN35MOE_CT_V")) {
      setenv("QWEN35MOE_CTK", "q8_0", 1);
      setenv("QWEN35MOE_CT_V", "q8_0", 1);
    }

    const int primary_dev = options.second_gpu >= 0 ? options.device : -1;
    const int secondary_dev = options.second_gpu;
    const bool want_spec = options.spec || (std::getenv("QWEN35MOE_SPEC") && std::string(std::getenv("QWEN35MOE_SPEC")) != "0");

    std::string error;
    // Residency ruling (operator, 2026-12-04): the vision tower NEVER costs the language model's KV
    // capacity — by default its weights sit in pinned host RAM and a vision request borrows a device
    // arena (upload ~40-60 ms) and hands it back. The capacity ladder therefore prices NO vision reserve:
    // 262k keeps Q8_0 KV. Only --vision-vram (resident weights) needs the reserve to stay deterministic.
    const std::uint64_t vision_reserve =
        options.vision && options.vision_vram ? (std::uint64_t(2048) << 20) : 0;
    if (!qwen::upload_text_model(options.model_dir, /*include_mtp=*/false, -1, &arena_, &error, primary_dev,
                                 secondary_dev, vision_reserve, want_spec)) {
      throw std::runtime_error("qwen35moe upload: " + error);
    }

    dec_ = std::make_unique<qwen::Decoder>();
    if (!dec_->init(arena_, max_ctx_, &error)) {
      qwen::free_text_arena(&arena_);
      throw std::runtime_error("qwen35moe decoder init: " + error);
    }

    // The shared Qwen3.5 tower is NOT built at boot (operator ruling D-20261204-04 + the supra
    // measurement that ANY device footprint at boot — even the cuBLASLt handle — can tip the 262k
    // graph-pool reservation over): the checkpoint probe only decides the capability, and the first
    // request that carries images constructs the encoder (pinned host weights; the device arena is
    // borrowed per encode). Text-only servers therefore cost exactly a --no-vision boot.
    if (options.vision && arena_.spans.size() >= 2) {
      try {
        const SafetensorsModel probe(options.model_dir);
        vision_available_ = probe.contains("model.visual.patch_embed.proj.weight");
      } catch (...) {
        vision_available_ = false;
      }
    }

    if (want_spec) {
      const qwen::MtpTrunkHead head = build_trunk_head(arena_);
      if (head.embed_tokens && head.head_w && head.head_scales) {
        dr_ = std::make_unique<qwen::MtpDrafter>();
        const int dev0 = arena_.spans[0].cuda_device;
        if (!dr_->init(options.model_dir, head, max_ctx_, qwen::kMtpKvDefault, dev0, &error)) {
          std::fprintf(stderr, "oblinfer: qwen35moe MTP drafter init failed (%s) — serving plain\n", error.c_str());
          std::fflush(stderr);
          dr_.reset();
        } else {
          std::fprintf(stderr,
                       "[qwen35moe] MTP drafter ready on GPU %d (%s cache, %.2f GB weights, %.3f GB cache at %d)\n",
                       dev0, qwen::kernels::mtp_kv_type_name(dr_->kv_type()), double(dr_->weight_bytes()) / 1e9,
                       double(dr_->cache_bytes()) / 1e9, max_ctx_);
          std::fflush(stderr);
        }
      }
    }

    // Reserve a device row on dev0 for holding the trunk hidden state across prefill -> draft handoff.
    cudaSetDevice(dec_->primary_device());
    if (cudaMalloc(reinterpret_cast<void**>(&last_hidden_dev_), std::size_t(qwen::HIDDEN) * sizeof(float)) !=
        cudaSuccess) {
      dr_.reset();
      dec_.reset();
      qwen::free_text_arena(&arena_);
      throw std::runtime_error("qwen35moe generator: hidden stash alloc failed");
    }
    model_id_ = options.model_dir.filename().string();
    if (model_id_.empty()) model_id_ = "qwen3.6-35b-a3b-nvfp4";

    // Boot warmup on a vision-enabled boot (D-20261204-04 follow-up): every lazy device allocation and
    // kernel load a text or vision request would take — chunk scratch, verify-graph capture, the MTP
    // fill, the MRoPE/inject path — happens HERE, once, single-threaded, with the memory state clean.
    // That makes request order irrelevant (the 262k crunch was lazy Lt + chunk + pool racing each
    // other), kills the 2.2 s first-request cliff, and lets 262k carry vision: the tower's per-request
    // borrow (893 MiB arena + ~300 MiB workspace, host-RAM weights, no cuBLASLt anywhere) fits the
    // card1 slack measured after this warmup. The dummy rows live at positions a real prompt
    // overwrites; the GDN/conv state is zeroed back; the graphs patch positions per request.
    if (vision_available_) warmup_paths();
  }

 private:
  void warmup_paths() {
    if (std::getenv("QWEN35MOE_NO_WARMUP")) return;  // A/B switch for the gates
    std::string werr;
    ensure_vision();
    if (!vision_) return;  // build failure already logged; stay text
    const int W = std::min(600, max_ctx_ - 128);
    std::vector<std::int32_t> ids(std::size_t(W), 100);
    std::vector<float> lg;
    if (!qwen::prefill_last(*dec_, ids.data(), W, 0, &lg, &werr, dr_.get())) {
      std::fprintf(stderr, "[qwen35moe] warmup prefill failed (%s) — first request pays the lazy allocs\n",
                   werr.c_str());
      return;
    }
    // The vision chunk path: MRoPE-positioned rope kernels, the tower-side staging, the embedding-row
    // inject, and the fill's 3-D form. One dummy 32x32 image (1 tile) through the same entry points.
    int rows = 0;
    std::vector<std::uint8_t> dummy(std::size_t(32) * 32 * 3, 128);
    const __nv_bfloat16* feats = vision_->encode_to_pinned(dummy.data(), 32, 32, &rows);
    if (feats && rows == 1) {
      const int W2 = 64;
      std::vector<std::int32_t> ids2(std::size_t(W2), 100), pt(W2), ph(W2), pw(W2);
      for (int i = 0; i < W2; ++i) {
        pt[std::size_t(i)] = ph[std::size_t(i)] = pw[std::size_t(i)] = i;
      }
      vision::qwen3vl::VisionChunkSlice sl;
      sl.row_in_chunk = 0;
      sl.count = 1;
      sl.src_host = feats;
      std::vector<vision::qwen3vl::VisionChunkSlice> slices{sl};
      if (!qwen::prefill_last(*dec_, ids2.data(), W2, 0, &lg, &werr, dr_.get(), pt.data(), ph.data(), pw.data(),
                              slices)) {
        std::fprintf(stderr, "[qwen35moe] warmup vision prefill failed (%s)\n", werr.c_str());
      }
      vision_->release_arena();  // the dummy borrow ends here; the real request re-borrows
    }
    // Decode graph + verify graphs (n=2/4/8) with a non-zero rope_delta so the patched capture path
    // loads too, then back to text.
    dec_->set_rope_delta(4);
    if (dr_) dr_->set_rope_delta(4);
    int next = 0;
    if (!dec_->step(100, W, &next, &werr)) std::fprintf(stderr, "[qwen35moe] warmup step: %s\n", werr.c_str());
    for (int n : {2, 4, 8}) {
      std::vector<std::int32_t> b(std::size_t(n), 100);
      int nx[8] = {};
      if (!dec_->step_batch(b.data(), n, W + 1, nx, &werr))
        std::fprintf(stderr, "[qwen35moe] warmup verify n=%d: %s\n", n, werr.c_str());
    }
    dec_->set_rope_delta(0);
    if (dr_) dr_->set_rope_delta(0);
    if (!dec_->reset_linear_state(&werr)) std::fprintf(stderr, "[qwen35moe] warmup reset: %s\n", werr.c_str());
    std::fprintf(stderr, "[qwen35moe] vision warmup done (chunk scratch, graphs, MRoPE path resident)\n");
    std::fflush(stderr);
  }

 public:
  ~Qwen35MoeGenerator() override {
    vision_.reset();  // frees on its own device; before the arena goes away
    if (vision_pin_) {
      cudaFreeHost(vision_pin_);
      vision_pin_ = nullptr;
    }
    if (last_hidden_dev_) {
      if (dec_) cudaSetDevice(dec_->primary_device());
      cudaFree(last_hidden_dev_);
      last_hidden_dev_ = nullptr;
    }
    dr_.reset();
    dec_.reset();
    qwen::free_text_arena(&arena_);
  }

  std::string model_id() const override { return model_id_; }
  int max_model_len() const override { return max_ctx_; }

  GenerateStats generate(std::span<const int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const int32_t> stop_ids,
                         const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    return run(prompt, {}, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  // The multimodal entry: the same run with the prompt's images. Pixels of images whose tokens start after
  // the reused prefix are encoded lazily; the prefix cache already compares images by their negative ids.
  GenerateStats generate(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const int32_t> stop_ids,
                         const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    if (full_prompt.images.empty()) return run(full_prompt.ids, {}, max_new_tokens, sampling, stop_ids, on_tokens);
    return run(full_prompt.ids, full_prompt.images, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  // Vision capacity contract (D-20261204-04): with the cuBLASLt-free tower and the boot warmup, the
  // per-request borrow (arena + workspace on the freer card) fits the 262k/Q8_0 slack measured on
  // supra — image input is supported at every context this pack serves. KV is never the currency.
  bool supports_images() const override { return vision_available_; }
  ImageSpec image_spec() const override {
    ImageSpec spec;
    spec.placeholder_token_id = qwen::IMAGE_TOKEN_ID;
    spec.placeholder_token_name = "<" "|vision_start" "|><" "|vision_end" "|>";
    spec.tile_size = vision::qwen3vl::TILE;  // 16-patch x 2-merge
    spec.max_tokens_cap = 16384;
    spec.min_pixels = 65536;       // preprocessor_config.json shortest_edge
    spec.max_pixels = 16777216;    // longest_edge
    spec.resize_mode = ImageResizeMode::Qwen3SmartBicubic;
    return spec;
  }

 private:
  // Sorted, non-overlapping, inside the prompt, and their negative ids exactly cover the prompt's negatives.
  // Returns the image token count. (Mirror of arch/inkling's check_images.)
  int check_images(const std::span<const int32_t>& prompt, const std::span<const PromptImage>& images) const {
    if (!images.empty()) ensure_vision();  // lazy tower build: the first request with images pays it
    if (!images.empty() && !vision_)
      throw std::invalid_argument("the prompt has images but the vision tower is not loaded (RuntimeOptions::vision)");
    const std::int64_t n = std::int64_t(prompt.size());
    std::int64_t end = 0, tokens = 0;
    for (const PromptImage& image : images) {
      if (!image.rgb || image.height < 1 || image.width < 1 ||
          image.rgb->size() != std::size_t(image.height) * std::size_t(image.width) * 3) {
        throw std::invalid_argument("a prompt image has no pixels or pixels of another size");
      }
      if (image.pos < end || std::int64_t(image.pos) + image.tokens() > n) {
        throw std::invalid_argument("the prompt's images overlap, are out of order or lie outside the prompt");
      }
      end = std::int64_t(image.pos) + image.tokens();
      tokens += image.tokens();
    }
    const std::int64_t negative =
        std::count_if(prompt.begin(), prompt.end(), [](std::int32_t id) { return id < 0; });
    bool covered = negative == tokens;
    for (const PromptImage& image : images) {
      for (int k = 0; covered && k < image.tokens(); ++k) covered = prompt[std::size_t(image.pos + k)] < 0;
    }
    if (!covered) throw std::invalid_argument("negative token ids of the prompt are not exactly its image tokens");
    return int(tokens);
  }

 public:
  GenerateStats run(std::span<const int32_t> prompt, std::span<const PromptImage> images, int max_new_tokens,
                    const Sampling& sampling, std::span<const int32_t> stop_ids,
                    const std::function<bool(std::span<const int32_t>)>& on_tokens) {
    GenerateStats st;
    std::string error;
    if (prompt.empty()) throw std::invalid_argument("qwen35moe generator: empty prompt");
    if (int(prompt.size()) + 2 >= max_ctx_) {
      throw std::invalid_argument("qwen35moe generator: prompt length " + std::to_string(prompt.size()) +
                                  " exceeds context " + std::to_string(max_ctx_));
    }
    if (max_new_tokens <= 0) max_new_tokens = 1;
    // Negative ids are image placeholders: they need their PromptImage to embed. A text-only call
    // carrying them would index the embedding table outside the vocabulary (illegal access).
    if (images.empty()) {
      for (std::size_t i = 0; i < prompt.size(); ++i) {
        if (prompt[i] < 0) {
          throw std::invalid_argument("qwen35moe generator: the prompt carries image token ids without its images");
        }
      }
    }
    int budget = std::min(max_new_tokens, max_ctx_ - int(prompt.size()) - 2);
    if (!sampling.forced.empty() && int(sampling.forced.size()) < budget) budget = int(sampling.forced.size());

    // ---- cross-turn prefix reuse ----
    const std::size_t cp = common_prefix(prompt);
    int prefill_from = 0;
    if (!live_ || cp == 0) {
      cold_reset();
      st.reuse = Reuse::None;
    } else if (cp == live_len_ && prompt.size() > live_len_) {
      st.reuse = Reuse::Extend;
      prefill_from = int(cp);
    } else if (checkpoint_valid_ && cp >= boundary_len_ && prompt.size() > boundary_len_) {
      if (dec_->restore_anchor_gdn(&error)) {
        st.reuse = Reuse::Checkpoint;
        prefill_from = int(boundary_len_);
      } else {
        cold_reset();
        st.reuse = Reuse::None;
      }
    } else {
      cold_reset();
      st.reuse = Reuse::None;
    }
    st.reused_tokens = prefill_from;

    // ---- multimodal: MRoPE plan over the full prompt, lazy encode of what the reuse did not cover ----
    vision::qwen3vl::MRoPEPlan mrope;
    std::vector<vision::qwen3vl::VisionChunkSlice> slices;
    if (!images.empty()) {
      st.image_tokens = check_images(prompt, images);
      std::vector<vision::qwen3vl::MRoPEImage> plan_imgs;
      plan_imgs.reserve(images.size());
      std::size_t need = 0;
      for (const PromptImage& image : images) {
        plan_imgs.push_back({image.pos, image.rows(), image.cols()});
        if (image.pos + image.tokens() > int(prefill_from))
          need += std::size_t(image.tokens()) * qwen::HIDDEN * 2;
      }
      mrope = vision::qwen3vl::compute_mrope_positions(int(prompt.size()), plan_imgs);
      if (need > vision_pin_bytes_) {
        if (vision_pin_) cudaFreeHost(vision_pin_);
        if (cudaMallocHost(&vision_pin_, need) != cudaSuccess) {
          vision_pin_ = nullptr;
          vision_pin_bytes_ = 0;
          throw std::runtime_error("qwen35moe vision: pinned staging alloc failed");
        }
        vision_pin_bytes_ = need;
      }
      const auto tv = std::chrono::steady_clock::now();
      std::size_t off = 0;
      auto* pin = static_cast<__nv_bfloat16*>(vision_pin_);
      // kHostRam: the encode borrows a device arena; hand it back the moment the rows are in pinned
      // staging (also on the throw path), so the prefill and decode never run beside tower weights.
      struct ArenaRelease {
        vision::qwen3vl::Encoder* e;
        ~ArenaRelease() { e->release_arena(); }
      } arena_release{vision_.get()};
      for (const PromptImage& image : images) {
        if (image.pos + image.tokens() <= int(prefill_from)) continue;  // encoded before; the ids prove it matches
        int rows = 0;
        const __nv_bfloat16* feats = vision_->encode_to_pinned(image.rgb->data(), image.height, image.width, &rows);
        if (rows != image.tokens()) throw std::runtime_error("qwen35moe vision: tower returned " + std::to_string(rows) +
                                                             " rows for " + std::to_string(image.tokens()) + " tokens");
        std::memcpy(pin + off, feats, std::size_t(rows) * qwen::HIDDEN * 2);
        vision::qwen3vl::VisionChunkSlice sl;
        sl.row_in_chunk = image.pos - int(prefill_from);
        sl.count = rows;
        sl.src_host = pin + off;
        slices.push_back(sl);
        off += std::size_t(rows) * qwen::HIDDEN;  // off counts bf16 elements, not bytes
        ++st.images_encoded;
      }
      st.vision_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv).count();
    }
    const bool vision_run = !images.empty();
    const std::int32_t* mrope_t = vision_run ? mrope.pos_t.data() + prefill_from : nullptr;
    const std::int32_t* mrope_h = vision_run ? mrope.pos_h.data() + prefill_from : nullptr;
    const std::int32_t* mrope_w = vision_run ? mrope.pos_w.data() + prefill_from : nullptr;

    // ---- prefill ----
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> suffix(prompt.size() - std::size_t(prefill_from));
    for (std::size_t i = 0; i < suffix.size(); ++i) suffix[i] = int(prompt[std::size_t(prefill_from) + i]);
    std::vector<float> last_logits;
    if (!qwen::prefill_last(*dec_, suffix.data(), int(suffix.size()), prefill_from, &last_logits, &error,
                            dr_.get(), mrope_t, mrope_h, mrope_w, slices)) {
      live_ = false;
      throw std::runtime_error("qwen35moe prefill: " + error);
    }
    // Decode positions take the shifted rope angle; KV slots stay at kv_pos (Decoder::rope_delta_).
    dec_->set_rope_delta(vision_run ? mrope.rope_delta : 0);
    if (dr_) dr_->set_rope_delta(vision_run ? mrope.rope_delta : 0);
    // Save the last prefilled row's residual on the primary card for the first MTP draft. Under the layer
    // split the chunk's rows sit on the last layer's owner card, so the bridge stages the row over.
    const float* last_res =
        int(suffix.size()) <= qwen::kernels::BATCH_MAX && prefill_from == 0 && !vision_run
            ? dec_->residual_for_drafter(&error)
            : dec_->chunk_residual_dev((int(suffix.size()) - 1) % qwen::kPrefillChunk);
    if (dec_->chunk_residual_dev(0) != nullptr && int(suffix.size()) > qwen::kernels::BATCH_MAX) {
      // prefill_last's final chunk size:
      const int chunk_w =
          std::getenv("QWEN35MOE_PREFILL_CHUNK")
              ? std::clamp(std::atoi(std::getenv("QWEN35MOE_PREFILL_CHUNK")), qwen::kernels::BATCH_MAX,
                           qwen::Decoder::kPrefillRows)
              : qwen::kPrefillChunk;
      const int rem_after_head = (prefill_from == 0 && !vision_run && int(suffix.size()) > qwen::kernels::BATCH_MAX)
                                     ? int(suffix.size()) - qwen::kernels::BATCH_MAX
                                     : int(suffix.size());
      const int last_rows = rem_after_head % chunk_w == 0 ? chunk_w : (rem_after_head % chunk_w);
      last_res = dec_->chunk_residual_dev(last_rows - 1);
    }
    if (last_res) {
      cudaSetDevice(dec_->primary_device());
      // Cross-device D2D is runtime-staged and legal without P2P; only a kernel on the drafter's card
      // reading a remote pointer would fault (that is what fill_cache_batch does, so prefill.cu stages).
      cudaMemcpy(last_hidden_dev_, last_res, std::size_t(qwen::HIDDEN) * sizeof(float), cudaMemcpyDeviceToDevice);
    }
    st.prefill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    stream_.assign(prompt.begin(), prompt.end());
    live_len_ = prompt.size();
    boundary_len_ = prompt.size();
    live_ = true;
    checkpoint_valid_ = dec_->save_anchor_gdn(&error);
    if (!checkpoint_valid_) error.clear();

    // ---- first token from prefill logits ----
    std::mt19937_64 rng(sampling.seed ? *sampling.seed : std::random_device{}());
    const bool greedy = sampling.temperature <= 1e-5f;
    int first_tok = !sampling.forced.empty()
                        ? int(sampling.forced[0])
                        : (greedy ? argmax_host(last_logits.data(), qwen::VOCAB)
                                  : sample_logits(last_logits.data(), qwen::VOCAB, sampling, rng));

    // ---- decode ----
    const auto t1 = std::chrono::steady_clock::now();
    int emitted = 0;
    bool stopped = false;
    if (dr_ && greedy && sampling.forced.empty() && last_res != nullptr) {
      stopped = run_spec(first_tok, int(prompt.size()), budget, stop_ids, on_tokens, &st, &emitted, &error);
    } else {
      stopped = run_plain(first_tok, int(prompt.size()), budget, sampling, rng, stop_ids, on_tokens, &st, &emitted,
                          &error);
    }
    st.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    st.prompt_tokens = int(prompt.size());
    st.generated_tokens = emitted;
    if (!error.empty()) {
      live_ = false;
      throw std::runtime_error("qwen35moe generate: " + error);
    }
    if (stopped) {
      // Mid-stream cancel or stop-token emitted before stepping it: keep boundary checkpoint valid for next turn.
      live_ = checkpoint_valid_;
    }
    return st;
  }

 private:
  std::size_t common_prefix(std::span<const int32_t> prompt) const {
    const std::size_t n = std::min(live_len_, prompt.size());
    std::size_t i = 0;
    while (i < n && stream_[i] == prompt[i]) ++i;
    return i;
  }

  void cold_reset() {
    std::string error;
    if (!dec_->reset_linear_state(&error)) throw std::runtime_error("qwen35moe reset: " + error);
    live_len_ = 0;
    boundary_len_ = 0;
    checkpoint_valid_ = false;
    stream_.clear();
    live_ = false;
  }

  bool emit_tokens(std::span<const int32_t> toks, std::span<const int32_t> stop_ids,
                   const std::function<bool(std::span<const int32_t>)>& on, int* emitted) {
    if (toks.empty()) return false;
    std::vector<int32_t> batch;
    batch.reserve(toks.size());
    bool hit_stop = false;
    for (int32_t tok : toks) {
      batch.push_back(tok);
      stream_.push_back(tok);
      ++*emitted;
      if (is_stop_token(int(tok), stop_ids)) {
        hit_stop = true;
        break;
      }
    }
    const bool keep_going = on(std::span<const int32_t>(batch));
    return hit_stop || !keep_going;
  }

  bool run_plain(int first_tok, int pos, int budget, const Sampling& sampling, std::mt19937_64& rng,
                 std::span<const int32_t> stop_ids, const std::function<bool(std::span<const int32_t>)>& on,
                 GenerateStats* /*st*/, int* emitted, std::string* error) {
    const bool greedy = sampling.temperature <= 1e-5f;
    int32_t one = int32_t(first_tok);
    if (emit_tokens(std::span<const int32_t>(&one, 1), stop_ids, on, emitted)) return true;

    int tok = first_tok;
    int p = pos;
    while (*emitted < budget && p < max_ctx_ - 1) {
      if (dr_ && greedy) {
        // Keep drafter cache warm on plain steps if drafter is alive.
        const float* h = (p == pos) ? last_hidden_dev_ : dec_->residual_for_drafter(error);
        if (h) dr_->fill_cache(&tok, h, 1, p, error, dec_->embed_row_dev());
      }
      int next_greedy = -1;
      if (!dec_->step(tok, p, &next_greedy, error)) return true;
      live_len_ = std::size_t(p + 1);
      ++p;
      if (!sampling.forced.empty() && *emitted < int(sampling.forced.size())) {
        tok = int(sampling.forced[std::size_t(*emitted)]);
      } else if (greedy) {
        tok = next_greedy;
      } else {
        tok = sample_logits(dec_->logits().data(), qwen::VOCAB, sampling, rng);
      }
      one = int32_t(tok);
      if (emit_tokens(std::span<const int32_t>(&one, 1), stop_ids, on, emitted)) return true;
    }
    return false;
  }

  bool run_spec(int first_tok, int pos, int budget, std::span<const int32_t> stop_ids,
                const std::function<bool(std::span<const int32_t>)>& on, GenerateStats* st, int* emitted,
                std::string* error) {
    using clock = std::chrono::steady_clock;
    auto ms = [](clock::time_point t0) {
      return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    };

    int32_t one = int32_t(first_tok);
    if (emit_tokens(std::span<const int32_t>(&one, 1), stop_ids, on, emitted)) return true;

    dec_->record_linear_inputs(true);
    qwen::SpecOptions opts;
    opts.adaptive = true;
    opts.default_drafts = 3;
    opts.max_drafts = 5;  // caps graph capture fanout while hitting peak E/T at both 32k and 258k
    opts.rerun_rollback = std::getenv("QWEN35MOE_SPEC_RERUN") != nullptr;  // diagnostic: replay off
    qwen::SpecStats s = spec_history_;
    int pending = first_tok;
    const float* hidden = last_hidden_dev_;
    int p = pos;
    bool first_round = (s.plain_ema <= 0.0);

    std::vector<int32_t> out_batch;
    while (*emitted < budget && p < max_ctx_ - 2) {
      const int remain = budget - *emitted;
      const int room = max_ctx_ - 1 - p;
      const int kmax = std::min({opts.max_drafts, qwen::kernels::BATCH_MAX - 1, room, remain});
      const int k = first_round ? 0 : (hidden ? qwen::spec_detail::choose_drafts(s, opts, kmax) : 0);

      if (k <= 0) {
        if (hidden) {
          if (!dr_->fill_cache(&pending, hidden, 1, p, error, dec_->embed_row_dev())) break;
        }
        const auto t0 = clock::now();
        int next = -1;
        if (!dec_->step(pending, p, &next, error)) break;
        const double dt = ms(t0);
        ++s.plain_steps;
        ++s.consecutive_plain;
        qwen::spec_detail::ema(&s.plain_ema, dt, 0.5);
        live_len_ = std::size_t(p + 1);
        ++p;
        pending = next;
        hidden = dec_->residual_for_drafter(error);
        first_round = false;
        one = int32_t(next);
        if (emit_tokens(std::span<const int32_t>(&one, 1), stop_ids, on, emitted)) {
          dec_->record_linear_inputs(false);
          spec_history_ = s;
          return true;
        }
        continue;
      }

      std::vector<int> cand(std::size_t(k), -1);
      const auto t_draft = clock::now();
      if (!dr_->draft_auto(pending, hidden, k, p, cand.data(), error)) break;
      const double draft_ms = ms(t_draft);
      qwen::spec_detail::ema(&s.draft_ema, draft_ms / k, 0.4);

      const auto t_ckpt = clock::now();
      if (!dec_->checkpoint_gdn(error)) break;
      const double ckpt_ms = ms(t_ckpt);

      std::vector<int> ids(std::size_t(k + 1));
      ids[0] = pending;
      for (int i = 0; i < k; ++i) ids[std::size_t(i + 1)] = cand[std::size_t(i)];
      std::vector<int> next(std::size_t(k + 1), -1);
      const auto t_verify = clock::now();
      if (!dec_->step_batch(ids.data(), k + 1, p, next.data(), error)) break;
      const double verify_ms = ms(t_verify);

      const double seen = verify_ms + ckpt_ms;
      const int cnt = int(s.verify_seen[std::size_t(k + 1)]);
      s.verify_ema[std::size_t(k + 1)] = cnt < 2 ? seen : (0.5 * s.verify_ema[std::size_t(k + 1)] + 0.5 * seen);
      if (cnt < 2) s.verify_seen[std::size_t(k + 1)] = char(cnt + 1);

      int accepted = 0;
      while (accepted < k && cand[std::size_t(accepted)] == next[std::size_t(accepted)]) ++accepted;
      st->spec_rounds += 1;
      st->spec_drafted += k;
      st->spec_accepted += accepted;
      ++s.rounds;
      s.consecutive_plain = 0;
      for (int i = 0; i < k; ++i) {
        if (i > accepted) break;
        ++s.candidate_samples[std::size_t(i)];
        if (i < accepted) ++s.candidate_hits[std::size_t(i)];
        const double hit = i < accepted ? 1.0 : 0.0;
        s.alpha_ema[std::size_t(i)] =
            s.candidate_samples[std::size_t(i)] == 1 ? hit : (0.85 * s.alpha_ema[std::size_t(i)] + 0.15 * hit);
      }

      const float* row = dec_->batch_residual_for_drafter(accepted, error);
      if (accepted == k && row) {
        const float* before = dec_->batch_residual_for_drafter(k - 1, error);
        if (before) {
          int row_tok = cand[std::size_t(k - 1)];
          if (!dr_->fill_cache(&row_tok, before, 1, p + k, error, dec_->batch_embed_dev(k - 1))) break;
        }
      }
      if (accepted < k) {
        const auto t_roll = clock::now();
        if (!dec_->replay_linear_prefix(accepted + 1, error)) break;
        qwen::spec_detail::ema(&s.rollback_ema, ms(t_roll), 0.4);
      }

      out_batch.clear();
      for (int i = 0; i < accepted && *emitted + int(out_batch.size()) < budget; ++i) {
        out_batch.push_back(int32_t(cand[std::size_t(i)]));
      }
      if (*emitted + int(out_batch.size()) < budget) {
        out_batch.push_back(int32_t(next[std::size_t(accepted)]));
      }
      p += accepted + 1;
      live_len_ = std::size_t(p);
      pending = next[std::size_t(accepted)];
      hidden = row;
      first_round = false;

      if (emit_tokens(std::span<const int32_t>(out_batch), stop_ids, on, emitted)) {
        dec_->record_linear_inputs(false);
        spec_history_ = s;
        return true;
      }
    }

    dec_->record_linear_inputs(false);
    spec_history_ = s;
    return !error->empty();
  }

  // The tower is built on the first request that carries images (see the boot comment): until then the
  // server's device footprint is exactly a text-only boot. Failure to build degrades to text-only.
  void ensure_vision() const {
    if (vision_ || !vision_available_) return;
    try {
      int vdev = arena_.spans[1].cuda_device;
      std::size_t free0 = 0, free1 = 0, tot = 0;
      if (cudaSetDevice(arena_.spans[0].cuda_device) == cudaSuccess) cudaMemGetInfo(&free0, &tot);
      if (cudaSetDevice(arena_.spans[1].cuda_device) == cudaSuccess) cudaMemGetInfo(&free1, &tot);
      if (free0 > free1) vdev = arena_.spans[0].cuda_device;
      vision_ = std::make_unique<vision::qwen3vl::Encoder>(
          model_dir_, vdev, nullptr,
          vision_vram_ ? vision::qwen3vl::Residency::kDeviceVram : vision::qwen3vl::Residency::kHostRam);
      if (vision_->out_hidden_size() != qwen::HIDDEN)
        throw std::runtime_error("vision tower out_hidden " + std::to_string(vision_->out_hidden_size()) +
                                 " != text hidden " + std::to_string(qwen::HIDDEN));
      std::fprintf(stderr, "[qwen35moe] vision tower on GPU %d (%.0f MiB weights, out %d, %s)\n",
                   vision_->device(), double(vision_->weight_bytes()) / (1024.0 * 1024.0),
                   vision_->out_hidden_size(),
                   vision_->residency() == vision::qwen3vl::Residency::kHostRam ? "host RAM" : "VRAM resident");
      std::fflush(stderr);
    } catch (const std::exception& e) {
      vision_.reset();
      vision_available_ = false;
      std::fprintf(stderr, "oblinfer: qwen35moe vision tower unavailable (%s) — serving text only\n", e.what());
      std::fflush(stderr);
    }
  }

  qwen::TextArena arena_;
  std::unique_ptr<qwen::Decoder> dec_;
  std::unique_ptr<qwen::MtpDrafter> dr_;
  mutable std::unique_ptr<vision::qwen3vl::Encoder> vision_;  // built on the first image request
  std::filesystem::path model_dir_;                           // for the lazy tower build
  bool vision_vram_ = false;                                  // residency knob from RuntimeOptions
  mutable bool vision_available_ = false;                     // checkpoint has a tower, knob allows it
  void* vision_pin_ = nullptr;                        // growable pinned staging for the tower's rows
  std::size_t vision_pin_bytes_ = 0;
  float* last_hidden_dev_ = nullptr;
  int max_ctx_ = qwen::MAX_POS;
  std::string model_id_;
  std::vector<int32_t> stream_;
  std::size_t live_len_ = 0;
  std::size_t boundary_len_ = 0;
  bool live_ = false;
  bool checkpoint_valid_ = false;
  qwen::SpecStats spec_history_;
};

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options) {
  return std::make_unique<Qwen35MoeGenerator>(options);
}

}  // namespace oblinfer::model
