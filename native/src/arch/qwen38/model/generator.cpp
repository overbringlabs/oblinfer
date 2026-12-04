// qwen38 serving generator (Isaak GO 2026-12-03: "make_generator port first"). The
// oblinfer::model::Generator the HTTP layer drives, over the two-span qwen38 engine. v1 scope, stated
// honestly:
//  - GREEDY only (temperature/top_k/top_p beyond greedy -> std::invalid_argument: every ids-exact
//    row this family ships was measured greedy; a sampler is a separate, ruled ticket);
//  - spec ON = the MTP DSpark loop transcribed from test_qwen38_spec_depth.cpp (chain 4): draft ->
//    step_batch verify -> accept run -> snapshot rewind (restore_gdn_row) with checkpoint+replay
//    fallback -> hidden commit through the per-position stash ring;
//  - cross-turn reuse: Extend (prompt continues the live state: prefill only the suffix),
//    Checkpoint (prompt diverges after the last prefill boundary: restore_gdn to it, prefill from
//    there); everything else cold (reset_states + full prefill, Reuse::None). A mid-request cancel
//    invalidates the live session: committed verify rows are ahead of the emitted stream, and
//    re-ingesting beats bookkeeping tricks.
// Dual-card-mandatory: weights exceed one card (C-20261128-01); a single-device boot fails at the
// upload, which this file surfaces as a clear error.
#include "oblinfer/generator.h"

#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/mtp.h"
#include "arch/qwen38/model/uploader.h"
#include "core/safetensors.h"
#include "vision/qwen3vl/encoder.h"
#include "vision/qwen3vl/mrope.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <utility>
#include <vector>

namespace oblinfer::model {
namespace qwen = oblinfer::arch::qwen38;
using S = qwen::Qwen38Shape;

namespace {
constexpr int kSpecChain = 4;  // serving profile: mid k4 > k3 (reviews/20261201)
constexpr int kStash = 16;     // hidden stash ring slots; commit distance <= kSpecChain + margin
inline int span_device(const qwen::TextArena& arena, int d) { return arena.spans[d].cuda_device; }
}  // namespace

class Qwen38Generator final : public Generator {
 public:
  explicit Qwen38Generator(const RuntimeOptions& options) {
    max_ctx_ = options.max_ctx > 0 ? options.max_ctx : 262144;  // serving profile
    std::string error;
    if (!qwen::upload_text_model(options.model_dir, &arena_, &error))
      throw std::runtime_error("qwen38 upload: " + error);
    dec_ = std::make_unique<qwen::Decoder>();
    if (!dec_->init(arena_, max_ctx_, &error)) {
      qwen::free_text_arena(&arena_);
      throw std::runtime_error("qwen38 decoder init: " + error);
    }
    if (options.spec) {
      dr_ = std::make_unique<qwen::MtpDrafter>();
      if (!dr_->init(*dec_, max_ctx_, &error)) {
        std::fprintf(stderr, "oblinfer: qwen38 drafter init failed (%s) - serving plain\n", error.c_str());
        dr_.reset();
      }
    }
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(span_device(arena_, d));
      if (cudaMalloc(&stash_[d], std::size_t(kStash) * S::HIDDEN * 4) != cudaSuccess) {
        qwen::free_text_arena(&arena_);
        throw std::runtime_error("qwen38 generator: stash alloc failed");
      }
    }
    // The shared Qwen3.5 tower (out_hidden 5120) is NOT built at boot (ruling D-20261204-04 + the
    // supra measurement that a boot-time device footprint tips the tight-profile graph-pool
    // reservation): the probe only decides the capability, and the first request with images builds
    // the encoder (pinned host weights; device arena borrowed per encode). Text-only boots cost
    // exactly what they did before vision existed.
    if (options.vision && arena_.spans.size() >= 2) {
      try {
        const SafetensorsModel probe(options.model_dir);
        vision_available_ = probe.contains("model.visual.patch_embed.proj.weight");
      } catch (...) {
        vision_available_ = false;
      }
    }
    model_dir_ = options.model_dir;
    vision_vram_ = options.vision_vram;
    cudaSetDevice(span_device(arena_, 0));
    cudaGetLastError();
  }

  ~Qwen38Generator() override {
    vision_.reset();  // frees on its own device; before the arena goes away
    if (vision_pin_) {
      cudaFreeHost(vision_pin_);
      vision_pin_ = nullptr;
    }
    dr_.reset();
    dec_.reset();  // device views die before the arena they point into
    for (int d = 0; d < 2; ++d)
      if (stash_[d]) cudaFree(stash_[d]);
    qwen::free_text_arena(&arena_);
  }

  std::string model_id() const override { return "qwen38-27b-nvfp4"; }
  int max_model_len() const override { return max_ctx_; }

  GenerateStats generate(std::span<const int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const int32_t> stop_ids,
                         const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    return run(prompt, {}, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  // The multimodal entry: MRoPE positions across the full prompt, lazy encode of the images the reused
  // prefix does not cover, feature rows injected at the embedding step of every chunk that holds them.
  GenerateStats generate(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const int32_t> stop_ids,
                         const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    if (full_prompt.images.empty())
      return run(full_prompt.ids, {}, max_new_tokens, sampling, stop_ids, on_tokens);
    return run(full_prompt.ids, full_prompt.images, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  bool supports_images() const override { return vision_available_; }
  ImageSpec image_spec() const override {
    ImageSpec spec;
    spec.placeholder_token_id = qwen::IMAGE_TOKEN_ID;
    spec.placeholder_token_name = "<" "|vision_start" "|><" "|vision_end" "|>";
    spec.tile_size = vision::qwen3vl::TILE;  // 16-patch x 2-merge
    spec.max_tokens_cap = 16384;
    spec.min_pixels = 65536;      // preprocessor_config.json shortest_edge
    spec.max_pixels = 16777216;   // longest_edge
    spec.resize_mode = ImageResizeMode::Qwen3SmartBicubic;
    return spec;
  }

 private:
  // Sorted, non-overlapping, inside the prompt, negatives exactly the image tokens (inkling's contract).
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
    if (sampling.temperature > 0.0f)
      throw std::invalid_argument("qwen38 generator v1 is greedy-only (set temperature=0)");
    GenerateStats st;
    std::string error;
    if (int(prompt.size()) + 2 >= max_ctx_)
      throw std::invalid_argument("qwen38 generator: prompt does not fit the context");
    if (max_new_tokens <= 0) max_new_tokens = 1;
    int budget = std::min(max_new_tokens, max_ctx_ - int(prompt.size()) - 2);
    if (!sampling.forced.empty() && int(sampling.forced.size()) < budget) budget = int(sampling.forced.size());

    // --- reuse decision (states of the contract live in oblinfer/generator.h) ---
    const size_t cp = common_prefix(prompt);
    int prefill_from = 0;
    if (!live_) {
      cold_reset();
      st.reuse = Reuse::None;
    } else if (cp == live_len_ && prompt.size() >= cp) {
      st.reuse = Reuse::Extend;
      prefill_from = int(cp);
    } else if (cp >= boundary_len_ && prompt.size() > boundary_len_) {
      st.reuse = Reuse::Checkpoint;
      dec_->restore_gdn();
      cudaDeviceSynchronize();  // restore completes before the ingest reads (decoder.cu:494 lesson)
      prefill_from = int(boundary_len_);
    } else {
      cold_reset();
      st.reuse = Reuse::None;
    }
    st.reused_tokens = prefill_from;

    // Negative ids without their images would index the embedding table outside the vocabulary.
    if (images.empty()) {
      for (std::size_t i = 0; i < prompt.size(); ++i) {
        if (prompt[i] < 0)
          throw std::invalid_argument("qwen38 generator: the prompt carries image token ids without its images");
      }
    }

    // ---- multimodal: MRoPE plan over the full prompt, lazy encode past the reused prefix ----
    vision::qwen3vl::MRoPEPlan mrope;
    std::vector<vision::qwen3vl::VisionChunkSlice> slices;
    if (!images.empty()) {
      st.image_tokens = check_images(prompt, images);
      std::vector<vision::qwen3vl::MRoPEImage> plan_imgs;
      plan_imgs.reserve(images.size());
      std::size_t need = 0;
      for (const PromptImage& image : images) {
        plan_imgs.push_back({image.pos, image.rows(), image.cols()});
        if (image.pos + image.tokens() > int(prefill_from)) need += std::size_t(image.tokens()) * S::HIDDEN * 2;
      }
      mrope = vision::qwen3vl::compute_mrope_positions(int(prompt.size()), plan_imgs);
      if (need > vision_pin_bytes_) {
        if (vision_pin_) cudaFreeHost(vision_pin_);
        if (cudaMallocHost(&vision_pin_, need) != cudaSuccess) {
          vision_pin_ = nullptr;
          vision_pin_bytes_ = 0;
          throw std::runtime_error("qwen38 vision: pinned staging alloc failed");
        }
        vision_pin_bytes_ = need;
      }
      const auto tv = std::chrono::steady_clock::now();
      std::size_t off = 0;
      auto* pin = static_cast<__nv_bfloat16*>(vision_pin_);
      // kHostRam: hand the borrowed device arena back once the rows are in pinned staging (also on the
      // throw path) — prefill and decode never run beside tower weights.
      struct ArenaRelease {
        vision::qwen3vl::Encoder* e;
        ~ArenaRelease() { e->release_arena(); }
      } arena_release{vision_.get()};
      for (const PromptImage& image : images) {
        if (image.pos + image.tokens() <= int(prefill_from)) continue;  // encoded before; the ids prove it matches
        int rows = 0;
        const __nv_bfloat16* feats = vision_->encode_to_pinned(image.rgb->data(), image.height, image.width, &rows);
        if (rows != image.tokens())
          throw std::runtime_error("qwen38 vision: tower returned " + std::to_string(rows) + " rows for " +
                                   std::to_string(image.tokens()) + " tokens");
        std::memcpy(pin + off, feats, std::size_t(rows) * S::HIDDEN * 2);
        vision::qwen3vl::VisionChunkSlice sl;
        sl.row_in_chunk = image.pos - int(prefill_from);
        sl.count = rows;
        sl.src_host = pin + off;
        slices.push_back(sl);
        off += std::size_t(rows) * S::HIDDEN;  // off counts bf16 elements, not bytes
        ++st.images_encoded;
      }
      st.vision_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv).count();
    }
    const bool vision_run = !images.empty();
    const std::int32_t* mrope_t = vision_run ? mrope.pos_t.data() + prefill_from : nullptr;
    const std::int32_t* mrope_h = vision_run ? mrope.pos_h.data() + prefill_from : nullptr;
    const std::int32_t* mrope_w = vision_run ? mrope.pos_w.data() + prefill_from : nullptr;

    // --- ingest (wide-chunk prefill; fills the drafter cache rows for the prompt) ---
    const auto t0 = std::chrono::steady_clock::now();
    int seed = -1;
    if (!dec_->prefill(prompt.data() + prefill_from, int(prompt.size()) - prefill_from, prefill_from,
                       &seed, dr_.get(), &error, mrope_t, mrope_h, mrope_w, slices))
      throw std::runtime_error("qwen38 prefill: " + error);
    // Decode positions take the shifted rope angle; KV slots stay at kv_pos.
    dec_->set_rope_delta(vision_run ? mrope.rope_delta : 0);
    if (dr_) dr_->set_rope_delta(vision_run ? mrope.rope_delta : 0);
    cudaDeviceSynchronize();
    if (std::getenv("QWEN38_SERVE_TRACE")) {
      std::fprintf(stderr, "[qwen38-srv] prompt_len=%zu prefill_from=%d seed=%d tail=",
                   prompt.size(), prefill_from, seed);
      for (size_t i = prompt.size() > 8 ? prompt.size() - 8 : 0; i < prompt.size(); ++i)
        std::fprintf(stderr, "%d ", int(prompt[i]));
      std::fprintf(stderr, "\n");
      std::fflush(stderr);
    }
    st.prefill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    stream_.assign(prompt.begin(), prompt.end());
    live_len_ = prompt.size();
    boundary_len_ = prompt.size();
    live_ = true;
    // Boundary checkpoint for next-turn Checkpoint reuse; failure only degrades reuse, never
    // correctness (a miss falls to cold).
    checkpoint_valid_ = false;
    if (dr_ && dec_->ensure_checkpoint(&error)) {
      dec_->checkpoint_gdn();
      cudaDeviceSynchronize();
      checkpoint_valid_ = true;
    } else {
      error.clear();
    }

    // --- generate ---
    const auto t1 = std::chrono::steady_clock::now();
    int emitted = 0;
    bool stopped = false;
    if (dr_)
      stopped = run_spec(prompt, seed, budget, stop_ids, sampling.forced, on_tokens, &st, &emitted, &error);
    else
      stopped = run_plain(prompt, seed, budget, stop_ids, sampling.forced, on_tokens, &st, &emitted, &error);
    cudaDeviceSynchronize();
    st.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    st.prompt_tokens = int(prompt.size());
    st.generated_tokens = emitted;
    if (stopped || !error.empty()) live_ = false;  // committed-vs-emitted divergence (see header)
    if (!error.empty()) throw std::runtime_error("qwen38 generate: " + error);
    return st;
  }

 private:
  size_t common_prefix(std::span<const int32_t> prompt) const {
    const size_t n = std::min(live_len_, prompt.size());
    size_t i = 0;
    while (i < n && stream_[i] == prompt[i]) ++i;
    return i;
  }

  void cold_reset() {
    std::string error;
    if (!dec_->reset_states(&error)) throw std::runtime_error("qwen38 reset: " + error);
    live_len_ = 0;
    boundary_len_ = 0;
    checkpoint_valid_ = false;
    stream_.clear();
    live_ = false;
  }

  // The emitted token at position p continues from p+1; seed sits at prompt.size().
  bool run_plain(std::span<const int32_t> prompt, int seed, int budget, std::span<const int32_t> stop_ids,
                 std::span<const int32_t> forced,
                 const std::function<bool(std::span<const int32_t>)>& on, GenerateStats* st,
                 int* emitted, std::string* error) {
    int pos = int(prompt.size());  // position the seed occupies; step() produces for pos+1
    int tok = seed;
    std::vector<std::int32_t> one_tok;
    one_tok.push_back(std::int32_t(tok));
    stream_.push_back(std::int32_t(tok));
    ++*emitted;
    if (std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end()) return true;
    if (!on(std::span<const std::int32_t>(one_tok))) return true;
    while (*emitted < budget) {
      int next = -1;
      if (!dec_->step(tok, pos + 1, &next, error)) return true;
      ++pos;
      tok = !forced.empty() && *emitted < int(forced.size()) ? int(forced[size_t(*emitted)]) : next;
      st->spec_accepted += 0;  // plain path has no spec stats
      one_tok[0] = std::int32_t(tok);
      stream_.push_back(std::int32_t(tok));
      ++*emitted;
      if (std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end()) return true;
      if (!on(std::span<const std::int32_t>(one_tok))) return true;
    }
    return false;
  }

  // DSpark verify loop, chain kSpecChain - transcribed from test_qwen38_spec_depth (positions:
  // W[j] occupies p+j; the stream grows by the accepted run W[0..a] per round).
  bool run_spec(std::span<const int32_t> prompt, int seed, int budget, std::span<const int32_t> stop_ids,
                std::span<const int32_t> forced,
                const std::function<bool(std::span<const int32_t>)>& on, GenerateStats* st,
                int* emitted, std::string* error) {
    qwen::MtpDrafter& dr = *dr_;
    qwen::Decoder& dec = *dec_;
    int p = int(prompt.size());  // the seed's position
    int t = seed;
    std::array<const float*, 2> h = {dec.ingest_hidden(0, p - 1), dec.ingest_hidden(1, p - 1)};
    constexpr int k = kSpecChain;
    std::vector<std::int32_t> out;
    while (*emitted < budget && p < dec.max_pos() - k) {
      dr.snapshot_rows(p, k);
      std::vector<int> W = {t};
      std::array<const float*, 2> hid = h;
      for (int j = 1; j < k && *emitted + j - 1 < budget; ++j) {
        int one = -1;
        const int tok_in = W.back();
        if (!dr.draft_chain(&tok_in, hid.data(), 1, p + j - 1, &one, error)) return true;
        W.push_back(one);
        hid = {dr.chain_hidden(0), dr.chain_hidden(1)};
      }
      const int w = int(W.size());
      if (w > 5) {  // beyond the snapshot ring: force checkpoint+replay (test's norestore tier)
        if (!dec.ensure_checkpoint(error)) return true;
        dec.checkpoint_gdn();
        cudaDeviceSynchronize();
      }
      std::vector<int> m(std::size_t(w), -1);
      if (!dec.step_batch(W.data(), w, p, m.data(), error)) return true;
      int a = 0;
      while (a + 1 < w && W[size_t(a + 1)] == m[size_t(a)]) ++a;
      st->spec_rounds += 1;
      st->spec_drafted += w - 1;
      st->spec_accepted += a;
      out.clear();
      for (int j = 0; j <= a && *emitted < budget; ++j) {
        const int tok = !forced.empty() && *emitted < int(forced.size()) ? int(forced[size_t(*emitted)])
                                                                        : W[size_t(j)];
        out.push_back(std::int32_t(tok));
        stream_.push_back(std::int32_t(tok));
        ++*emitted;
      }
      if (a + 1 < w) {  // rejected tail: rewind state to the accepted point
        dr.restore_rows(p, w);
        if (!dec.restore_gdn_row(a)) {
          dec.restore_gdn();
          cudaDeviceSynchronize();  // drain the verify window before the replay (slot pairing)
          std::vector<int> sub(W.begin(), W.begin() + a + 1);
          std::vector<int> msub(std::size_t(a + 1), -1);
          if (!dec.step_batch(sub.data(), a + 1, p, msub.data(), error)) return true;
          m[a] = msub[size_t(a)];
        }
      }
      t = m[size_t(a)];
      const int newp = p + a + 1;
      for (int d = 0; d < 2; ++d) {
        cudaSetDevice(span_device(arena_, d));
        cudaMemcpyAsync(stash_[d] + std::size_t(newp % kStash) * S::HIDDEN,
                        dec.batch_hidden(d) + std::size_t(a) * S::HIDDEN, std::size_t(S::HIDDEN) * 4,
                        cudaMemcpyDeviceToDevice, dec.graph_stream(d));
      }
      cudaDeviceSynchronize();
      h = {stash_[0] + std::size_t(newp % kStash) * S::HIDDEN,
           stash_[1] + std::size_t(newp % kStash) * S::HIDDEN};
      p = newp;
      if (!out.empty()) {
        if (!on(std::span<const std::int32_t>(out))) return true;
        for (std::int32_t tok : out)
          if (std::find(stop_ids.begin(), stop_ids.end(), int(tok)) != stop_ids.end()) return true;
      }
    }
    return false;
  }

  qwen::TextArena arena_;
  std::unique_ptr<qwen::Decoder> dec_;
  std::unique_ptr<qwen::MtpDrafter> dr_;
  // The tower is built on the first request that carries images (see the boot comment); until then
  // the server's device footprint is exactly a text-only boot. Failure degrades to text-only.
  void ensure_vision() const {
    if (vision_ || !vision_available_) return;
    try {
      int vdev = span_device(arena_, 1);
      std::size_t f0 = 0, f1 = 0, tot = 0;
      if (cudaSetDevice(span_device(arena_, 0)) == cudaSuccess) cudaMemGetInfo(&f0, &tot);
      if (cudaSetDevice(span_device(arena_, 1)) == cudaSuccess) cudaMemGetInfo(&f1, &tot);
      if (f0 > f1) vdev = span_device(arena_, 0);
      vision_ = std::make_unique<vision::qwen3vl::Encoder>(
          model_dir_, vdev, nullptr,
          vision_vram_ ? vision::qwen3vl::Residency::kDeviceVram : vision::qwen3vl::Residency::kHostRam);
      if (vision_->out_hidden_size() != S::HIDDEN)
        throw std::runtime_error("vision tower out_hidden " + std::to_string(vision_->out_hidden_size()) +
                                 " != text hidden " + std::to_string(S::HIDDEN));
      std::fprintf(stderr, "[qwen38] vision tower on GPU %d (%.0f MiB weights, out %d, %s)\n",
                   vision_->device(), double(vision_->weight_bytes()) / (1024.0 * 1024.0),
                   vision_->out_hidden_size(),
                   vision_->residency() == vision::qwen3vl::Residency::kHostRam ? "host RAM" : "VRAM resident");
      std::fflush(stderr);
    } catch (const std::exception& e) {
      vision_.reset();
      vision_available_ = false;
      std::fprintf(stderr, "oblinfer: qwen38 vision tower unavailable (%s) - serving text only\n", e.what());
      std::fflush(stderr);
    }
  }

  mutable std::unique_ptr<vision::qwen3vl::Encoder> vision_;  // built on the first image request
  std::filesystem::path model_dir_;                            // for the lazy tower build
  bool vision_vram_ = false;                                   // residency knob from RuntimeOptions
  mutable bool vision_available_ = false;                      // checkpoint has a tower, knob allows it
  void* vision_pin_ = nullptr;                        // growable pinned staging for the tower's rows
  std::size_t vision_pin_bytes_ = 0;
  int max_ctx_ = 262144;
  std::vector<std::int32_t> stream_;  // every token the caches reflect (prompt + emitted)
  size_t live_len_ = 0;               // prefix of stream_ present in KV/GDN
  size_t boundary_len_ = 0;           // last prefill boundary (checkpoint position)
  bool live_ = false;
  bool checkpoint_valid_ = false;
  float* stash_[2] = {nullptr, nullptr};
};

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options) {
  return std::make_unique<Qwen38Generator>(options);
}

}  // namespace oblinfer::model
