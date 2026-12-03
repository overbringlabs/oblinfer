// Nemotron-H two-device decode over Mamba / MoE / attention. Needs NEMOTRON_H_SNAPSHOT and two GPUs; skips otherwise.
// Asserts span ownership, deterministic greedy continuations from a fixed prompt, the context guard and DFlash
// auxiliary hidden-state capture.
#include "arch/nemotron_h/model/config.h"
#include "arch/nemotron_h/model/decoder.h"
#include "arch/nemotron_h/model/uploader.h"
#include "oblinfer/generator.h"
#include "kernels/dense/dense_ops.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::arch::nemotron_h;

namespace {

bool ok = true;

void expect(bool c, const std::string& what) {
  if (!c) {
    std::printf("FAIL %s\n", what.c_str());
    ok = false;
  }
}

void check_expert_layout(const std::filesystem::path& dir, const ResolvedConfig& cfg) {
  WeightBlock block;
  std::string error;
  if (!upload_nemotron_model(dir, cfg, 1, &block, &error)) throw std::runtime_error(error);
  auto find = [&](const std::string& name) -> const PlacedTensor& {
    for (const PlacedTensor& t : block.placed)
      if (t.name == name) return t;
    throw std::runtime_error("missing " + name);
  };
  const int experts = cfg.moe[1].experts;
  const PlacedTensor& up0 = find("backbone.layers.1.mixer.experts.0.up_proj.weight");
  const PlacedTensor& down0 = find("backbone.layers.1.mixer.experts.0.down_proj.weight");
  for (int e = 1; e < experts; ++e) {
    const std::string id = std::to_string(e);
    expect(find("backbone.layers.1.mixer.experts." + id + ".up_proj.weight").offset == up0.offset + std::uint64_t(e) * up0.bytes,
           "expert up weights are numeric-contiguous");
    expect(find("backbone.layers.1.mixer.experts." + id + ".down_proj.weight").offset == down0.offset + std::uint64_t(e) * down0.bytes,
           "expert down weights are numeric-contiguous");
  }
  free_weight_block(&block);
}

std::vector<int> continuation(const std::filesystem::path& dir, const ResolvedConfig& cfg,
                              const std::vector<int>& prompt, int count, std::array<void*, 12>* aux) {
  WeightBlock block;
  std::string error;
  if (!upload_nemotron_model(dir, cfg, 1, &block, &error)) throw std::runtime_error(error);
  for (const PlacedTensor& t : block.placed) {
    if (t.info.layer >= 0) expect(t.span == (t.info.layer >= block.plan.cut_layer ? 1 : 0), "span of " + t.name);
  }
  const int cut = block.plan.cut_layer;
  NemotronDecoder decoder(std::move(block), cfg, 1);
  for (int l = 0; l < cfg.layers; ++l) {
    expect(decoder.layer_device(l) == (l >= cut ? 1 : 0), "layer device " + std::to_string(l));
  }
  if (aux != nullptr) decoder.capture_aux(aux);

  std::vector<float> logits;
  for (std::size_t i = 0; i < prompt.size(); ++i) decoder.step(prompt[i], static_cast<std::int64_t>(i), &logits);
  std::vector<int> out;
  int token = oblinfer::kernels::dense::argmax_cpu(logits.data(), static_cast<int>(logits.size()));
  for (int i = 0; i < count; ++i) {
    out.push_back(token);
    decoder.step(token, static_cast<std::int64_t>(prompt.size() + i), &logits);
    token = oblinfer::kernels::dense::argmax_cpu(logits.data(), static_cast<int>(logits.size()));
  }
  return out;
}

void check_generator(const char* dir) {
  model::RuntimeOptions o;
  o.model_dir = dir;
  o.second_gpu = 1;
  o.spec = true;
  std::unique_ptr<model::Generator> g;
  try {
    g = model::make_generator(o);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("make_generator: ") + e.what());
  }
  expect(g->model_id() == "nemotron-h-lightning-30b", "generator model_id");
  expect(g->max_model_len() > 0, "generator max_model_len");

  std::vector<int32_t> prompt(32);
  for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>(1 + i * 7);
  int emitted = 0;
  const auto stats = g->generate(prompt, 1, model::Sampling{}, {}, [&](std::span<const int32_t> tokens) {
    emitted += static_cast<int>(tokens.size());
    return true;
  });
  expect(emitted >= 1, "generator emitted a token");
  expect(stats.prefill_seconds > 0, "generator prefill_seconds > 0");
  expect(stats.decode_seconds > 0, "generator decode_seconds > 0");

  model::RuntimeOptions bad;
  bad.model_dir = dir;
  bad.second_gpu = 1;
  bad.kv_split = true;
  bool rejected = false;
  try {
    auto unsupported = model::make_generator(bad);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "generator rejects kv_split in this pack");
}

}  // namespace

int main() {
  const char* dir = std::getenv("NEMOTRON_H_SNAPSHOT");
  if (dir == nullptr) {
    std::printf("skip: NEMOTRON_H_SNAPSHOT not set\n");
    return 77;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
    std::printf("skip: need two GPUs\n");
    return 77;
  }
  try {
    check_generator(dir);
    const ResolvedConfig cfg = resolve_config(dir);
    check_expert_layout(dir, cfg);
    const std::vector<int> prompt{1,  42, 7,   19, 256, 3, 88, 1024,
                                  15, 67, 301, 9,  777, 5, 23, 101};
    std::array<void*, 12> aux{};
    const auto first = continuation(dir, cfg, prompt, 16, &aux);
    const auto second = continuation(dir, cfg, prompt, 16, nullptr);
    expect(first == second, "greedy continuation is deterministic across two runs");

    bool all_aux = true;
    for (void* p : aux) all_aux = all_aux && p != nullptr;
    expect(all_aux, "capture_aux fills 12 non-null pointers");

    bool rejected = false;
    {
      WeightBlock block;
      std::string error;
      if (!upload_nemotron_model(dir, cfg, 1, &block, &error)) throw std::runtime_error(error);
      NemotronDecoder decoder(std::move(block), cfg, 1);
      try {
        std::vector<float> logits;
        decoder.step(1, cfg.max_pos, &logits);
      } catch (const std::runtime_error&) {
        rejected = true;
      }
    }
    expect(rejected, "step rejects pos >= cfg.max_pos");
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    ok = false;
  }
  std::printf("%s nemotron_h decode\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
