// One-request generator for the Nemotron-H pack. The prompt is prefilled in chunks, then the last token is
// stepped for logits; spec rounds draft a DFlash block (or one MTP token) and verify greedily against the
// trunk before emitting. No conversation reuse, image input or expert parallelism in this pack yet.
#include "oblinfer/generator.h"

#include "arch/nemotron_h/model/config.h"
#include "arch/nemotron_h/model/decoder.h"
#include "arch/nemotron_h/model/dflash.h"
#include "arch/nemotron_h/model/mtp.h"
#include "arch/nemotron_h/model/prefill.h"
#include "arch/nemotron_h/model/spec_round.h"
#include "arch/nemotron_h/model/uploader.h"
#include "kernels/dense/dense_ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oblinfer::model {
namespace {

using namespace oblinfer::arch::nemotron_h;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point from) {
  return std::chrono::duration<double>(Clock::now() - from).count();
}

bool stopped(int32_t token, std::span<const int32_t> stop_ids) {
  return std::find(stop_ids.begin(), stop_ids.end(), token) != stop_ids.end();
}

// Host sampling over the trunk's FP32 logits. Greedy at temperature <= 0; otherwise top-k/top-p filtering
// and one categorical draw. The seed is per request.
class Sampler {
 public:
  explicit Sampler(const Sampling& sampling)
      : greedy_(sampling.temperature <= 0.0f || sampling.top_k == 1),
        temperature_(sampling.temperature > 0.0f ? sampling.temperature : 1.0f),
        top_k_(sampling.top_k),
        top_p_(sampling.top_p),
        rng_(sampling.seed ? *sampling.seed : std::random_device{}()) {}

  int32_t draw(const std::vector<float>& logits) {
    if (greedy_) return ::oblinfer::kernels::dense::argmax_cpu(logits.data(), static_cast<int>(logits.size()));
    std::vector<int> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    if (top_k_ > 0 && top_k_ < static_cast<int>(ids.size())) {
      std::nth_element(ids.begin(), ids.begin() + top_k_, ids.end(), [&](int a, int b) {
        return logits[static_cast<std::size_t>(a)] > logits[static_cast<std::size_t>(b)];
      });
      ids.resize(static_cast<std::size_t>(top_k_));
    }
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
      return logits[static_cast<std::size_t>(a)] > logits[static_cast<std::size_t>(b)];
    });
    const float top = logits[static_cast<std::size_t>(ids.front())];
    std::vector<float> weights;
    weights.reserve(ids.size());
    for (int id : ids) weights.push_back(std::exp((logits[static_cast<std::size_t>(id)] - top) / temperature_));
    float sum = 0.0f;
    for (float w : weights) sum += w;
    std::size_t keep = weights.size();
    if (top_p_ < 1.0f) {
      float running = 0.0f;
      for (std::size_t i = 0; i < weights.size(); ++i) {
        running += weights[i];
        if (running >= top_p_ * sum) {
          keep = i + 1;
          break;
        }
      }
    }
    std::uniform_real_distribution<float> pick(0.0f, 1.0f);
    float target = pick(rng_) * std::accumulate(weights.begin(), weights.begin() + static_cast<std::ptrdiff_t>(keep),
                                                0.0f);
    for (std::size_t i = 0; i < keep; ++i) {
      target -= weights[i];
      if (target <= 0.0f) return ids[static_cast<std::size_t>(i)];
    }
    return ids[keep - 1];
  }

 private:
  bool greedy_;
  float temperature_, top_p_;
  int top_k_;
  std::mt19937_64 rng_;
};

class NemotronGenerator final : public Generator {
 public:
  explicit NemotronGenerator(const RuntimeOptions& options) : options_(options) {
    if (options.model_dir.empty()) throw std::invalid_argument("nemotron_h: model_dir is empty");
    if (!options.expert_residency.all_primary() || options.kv_split)
      throw std::invalid_argument("nemotron_h: expert_residency and kv_split are not supported");
    if (options.prefill_chunk < 1) throw std::invalid_argument("prefill_chunk must be positive");
    cfg_ = resolve_config(options.model_dir);
    // The published DFlash checkpoint lives in a separate HF repo, not as a sibling of the target snapshot.
    if (cfg_.draft_dir.empty()) {
      if (const char* draft = std::getenv("NEMOTRON_H_DFLASH_SNAPSHOT")) cfg_.draft_dir = draft;
    }
    limit_ = std::min(options.max_ctx, cfg_.max_pos);

    std::string error;
    // Drafters use the legacy CUDA allocator; the trunk uploader uses a stream-ordered pool. Load a drafter
    // first so the pool cannot take the memory the legacy allocator needs. A drafter that still does not fit
    // is optional: spec falls back to plain decoding on that device.
    // shortcut: on 16 GB cards a resident trunk and either drafter do not fit; opt in with NEMOTRON_H_LOAD_DRAFTER=1
    if (options.spec && std::getenv("NEMOTRON_H_LOAD_DRAFTER") != nullptr) {
      try {
        if (!cfg_.draft_dir.empty()) {
          dflash_ = std::make_unique<NemotronDflash>();
          // shortcut: the draft context ring is capped at 65536 positions (384 MB of BF16 K/V); a longer
          // request keeps the newest rows only. Raise the cap if long-context acceptance ever needs the tail.
          const int ctx_cap = std::min(limit_, 65536);
          if (!dflash_->load(options.model_dir, cfg_, ctx_cap, &error))
            throw std::runtime_error("nemotron_h DFlash: " + error);
        } else if (cfg_.has_mtp) {
          mtp_ = std::make_unique<NemotronMtp>();
          if (!mtp_->load(options.model_dir, &error)) throw std::runtime_error("nemotron_h MTP: " + error);
        }
      } catch (const std::exception& e) {
        dflash_.reset();
        mtp_.reset();
        cudaGetLastError();
        std::fprintf(stderr, "nemotron_h: spec unavailable (%s); plain decoding\n", e.what());
      }
    }
    WeightBlock block;
    if (!upload_nemotron_model(options.model_dir, cfg_, options.second_gpu, &block, &error))
      throw std::runtime_error("nemotron_h upload: " + error);
    decoder_ = std::make_unique<NemotronDecoder>(std::move(block), cfg_, options.second_gpu);
  }

  std::string model_id() const override {
    return cfg_.shape == ShapeId::Lightning30 ? "nemotron-h-lightning-30b" : "nemotron-h-bolt-74b";
  }
  int max_model_len() const override { return cfg_.max_pos; }

  GenerateStats generate(std::span<const int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const int32_t> stop_ids,
                         const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    return generate(Prompt{prompt, {}}, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  GenerateStats generate(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const int32_t> stop_ids,
                         const std::function<bool(std::span<const int32_t>)>& on_tokens) override {
    if (!full_prompt.images.empty()) throw std::invalid_argument("nemotron_h: prompts with images are not supported");
    const auto ids = full_prompt.ids;
    if (ids.empty()) throw std::invalid_argument("prompt is empty");
    if (max_new_tokens < 0) throw std::invalid_argument("max_new_tokens must be non-negative");
    if (!sampling.forced.empty()) max_new_tokens = std::min(max_new_tokens, static_cast<int>(sampling.forced.size()));
    if (static_cast<std::int64_t>(ids.size()) + max_new_tokens > limit_)
      throw std::invalid_argument("prompt of " + std::to_string(ids.size()) + " tokens does not fit max_ctx " +
                                  std::to_string(limit_));

    std::lock_guard<std::mutex> lock(mutex_);
    Sampler sampler(sampling);
    GenerateStats stats;
    std::ofstream trace_out;
    if (const char* path = std::getenv("NEMOTRON_H_SPEC_TRACE"); path != nullptr && *path != '\0')
      trace_out.open(path, std::ios::app);
    stats.prompt_tokens = static_cast<int>(ids.size());
    // Every trunk position the draft attends to must be injected once, in order.
    const auto inject_rows = [&](std::int64_t p0, int rows) {
      if (!dflash_) return;
      const float* taps[6];
      decoder_->aux_rows(taps);
      dflash_->inject(taps, rows, p0, nullptr);
    };
    auto begin = Clock::now();
    if (ids.size() > 1)
      prefill_chunked(decoder_.get(), ids.first(ids.size() - 1), 0, options_.prefill_chunk, nullptr, inject_rows);
    std::vector<float> logits;
    decoder_->step(ids.back(), static_cast<std::int64_t>(ids.size()) - 1, &logits);
    inject_rows(static_cast<std::int64_t>(ids.size()) - 1, 1);
    int32_t token = forced(sampling, 0, sampler.draw(logits));
    stats.prefill_seconds = elapsed(begin);
    begin = Clock::now();

    std::int64_t pos = static_cast<std::int64_t>(ids.size());  // next position the trunk must process
    int produced = 0;
    std::vector<int32_t> batch;
    auto emit = [&](const std::vector<int32_t>& tokens) {
      for (std::size_t i = 0; i < tokens.size() && produced < max_new_tokens; ++i) {
        batch.push_back(tokens[i]);
        ++produced;
      }
      const bool go_on = on_tokens(batch);
      batch.clear();
      return go_on;
    };

    while (produced < max_new_tokens && !stopped(token, stop_ids)) {
      if (!emit({token})) break;
      if (produced >= max_new_tokens || stopped(token, stop_ids)) break;
      decoder_->step(token, pos, &logits);
      inject_rows(pos, 1);
      ++pos;
      if (stopped(token, stop_ids)) break;

      int32_t next = forced(sampling, produced, sampler.draw(logits));
      if (options_.spec && (dflash_ || mtp_) && max_new_tokens - produced > 1) {
        std::array<void*, 12> raw{};
        std::array<const void*, 12> aux{};
        decoder_->capture_aux(&raw);
        for (int i = 0; i < 12; ++i) aux[static_cast<std::size_t>(i)] = raw[static_cast<std::size_t>(i)];
        if (dflash_) {
          const int room = max_new_tokens - produced;
          const int width = std::min(7, room - 1);
          std::vector<int32_t> drafts(static_cast<std::size_t>(width));
          dflash_->draft_block(next, pos, drafts.data(), width, nullptr);
          ++stats.spec_rounds;
          bool client_stop = false;
          const DraftRound round = verify_draft_round(
              drafts, next, pos, room,
              [&](int32_t tok, std::int64_t at, int output_index) {
                std::vector<float> verified;
                decoder_->step(tok, at, &verified);
                inject_rows(at, 1);
                return forced(sampling, output_index, sampler.draw(verified));
              },
              [&](int32_t tok) { return stopped(tok, stop_ids); },
              [&](int32_t tok) {
                client_stop = !emit({tok});
                return !client_stop;
              });
          stats.spec_accepted += round.accepted;
          stats.spec_drafted += width;
          if (trace_out) trace_out << spec_round_json(drafts, next, pos, round) << std::endl;
          next = round.next;
          pos += static_cast<std::int64_t>(round.stepped.size());
          if (client_stop) break;
        } else {
          int32_t draft = 0;
          mtp_->draft(nullptr, aux.data(), token, pos, &draft, nullptr);
          ++stats.spec_rounds;
          ++stats.spec_drafted;
          if (draft == next) {
            next = forced(sampling, produced, sampler.draw(logits));
            ++stats.spec_accepted;
          }
        }
      }
      token = next;
    }
    stats.generated_tokens = produced;
    stats.decode_seconds = elapsed(begin);
    return stats;
  }

 private:
  static int32_t forced(const Sampling& sampling, int index, int32_t fallback) {
    return static_cast<std::size_t>(index) < sampling.forced.size() ? sampling.forced[static_cast<std::size_t>(index)]
                                                                    : fallback;
  }

  RuntimeOptions options_;
  ResolvedConfig cfg_{};
  int limit_ = 0;
  std::unique_ptr<NemotronDecoder> decoder_;
  std::unique_ptr<NemotronMtp> mtp_;
  std::unique_ptr<NemotronDflash> dflash_;
  std::mutex mutex_;
};

}  // namespace

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options) {
  return std::make_unique<NemotronGenerator>(options);
}

}  // namespace oblinfer::model
