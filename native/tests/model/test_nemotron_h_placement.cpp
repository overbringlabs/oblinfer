// Two-device layer placement: synthetic 88-layer checkpoint for the invariants, real index sweep when env set.
#include "arch/nemotron_h/model/config.h"
#include "arch/nemotron_h/model/placement.h"
#include "core/fixture.h"
#include "core/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;
using oblinfer::test::FixtureTensor;
using oblinfer::test::TempDir;
using oblinfer::test::pattern_bytes;
using oblinfer::test::write_safetensors;
using namespace oblinfer::arch::nemotron_h;

bool ok = true;

void expect(bool c, const std::string& what) {
  if (!c) {
    std::printf("FAIL %s\n", what.c_str());
    ok = false;
  }
}

void invariants(const PlacementPlan& p, std::uint64_t budget, int layers) {
  expect(p.cut_layer >= 1 && p.cut_layer <= layers, "cut_layer in [1, layers]");
  for (int span = 0; span < 2; ++span) {
    std::vector<std::tuple<std::uint64_t, std::uint64_t>> ranges;
    std::uint64_t sum = 0;
    for (const PlacedTensor& t : p.tensors) {
      if (t.span != span) continue;
      ranges.emplace_back(t.offset, t.offset + t.bytes);
      sum += t.bytes;
      const bool layer_tensor = t.info.layer >= 0;
      const int expected = layer_tensor ? (t.info.layer >= p.cut_layer ? 1 : 0) : 0;
      expect(t.span == expected, "span of " + t.name);
    }
    expect(sum == p.span_bytes[span], "summed bytes equal span_bytes");
    expect(p.span_bytes[span] <= budget, "span_bytes within budget");
    std::sort(ranges.begin(), ranges.end());
    for (std::size_t i = 1; i < ranges.size(); ++i)
      expect(std::get<1>(ranges[i - 1]) <= std::get<0>(ranges[i]), "no overlapping offsets");
  }
}

void synthetic() {
  TempDir dir;
  json blocks = json::array();
  json layer_types = json::array();
  for (int l = 0; l < Shape74::LAYERS; ++l) {
    const LayerKind kind = Shape74::LAYER_KIND[l];
    const char* name = kind == LayerKind::Attention ? "attention" : kind == LayerKind::Moe ? "moe" : "mamba";
    layer_types.push_back(name);
    json b = json{{"block_type", name}};
    if (kind == LayerKind::Moe)
      b.update({{"n_routed_experts", 240}, {"num_experts_per_tok", 9}, {"moe_intermediate_size", 1536}});
    blocks.push_back(b);
  }
  const json llm = {
      {"architectures", json::array({"NemotronHPuzzleForCausalLM"})},
      {"max_position_embeddings", 128},
      {"hidden_size", 4096},
      {"layers_block_type", layer_types},
      {"block_configs", blocks},
      {"moe_shared_expert_intermediate_size", 5376},
      {"routed_scaling_factor", 5.0},
  };
  std::ofstream(dir.path / "config.json")
      << json{{"architectures", json::array({"NemotronH_Omni_Reasoning_V3"})},
              {"model_type", "nemotron_h_omni"},
              {"llm_config", llm}}
             .dump(2);

  std::vector<FixtureTensor> tensors;
  for (int l = 0; l < 88; ++l)
    tensors.push_back({"language_model.backbone.layers." + std::to_string(l) + ".mixer.in_proj.weight", "F8_E4M3",
                       {8192}, pattern_bytes(8192, static_cast<std::uint64_t>(l) + 1)});
  for (const char* name : {"language_model.backbone.embeddings.weight", "language_model.lm_head.weight",
                           "language_model.backbone.norm_f.weight"})
    tensors.push_back({name, "F8_E4M3", {256}, pattern_bytes(256, 99)});
  write_safetensors(dir.path / "model.safetensors", tensors);

  const ResolvedConfig cfg = resolve_config(dir.path);
  const oblinfer::SafetensorsModel model(dir.path);
  expect(cfg.layers == 88 && cfg.shape == ShapeId::Bolt74, "synthetic config resolved");

  const PlacementPlan small = plan_placement(model, cfg, 1ull << 20);
  const PlacementPlan big = plan_placement(model, cfg, 1ull << 30);
  invariants(small, 1ull << 20, 88);
  invariants(big, 1ull << 30, 88);
  expect(small.cut_layer < 88, "small budget actually splits the layers");
  expect(big.cut_layer >= small.cut_layer, "cut_layer monotonic in budget");
  std::printf("synthetic: cut=%d/%d (1 MiB) → %d (1 GiB), spans=%llu/%llu\n", small.cut_layer, 88, big.cut_layer,
              static_cast<unsigned long long>(small.span_bytes[0]),
              static_cast<unsigned long long>(small.span_bytes[1]));
}

void real_index() {
  const char* env = std::getenv("NEMOTRON_H_INDEX");
  if (env == nullptr || *env == '\0') return;
  fs::path dir(env);
  if (dir.filename() == "model.safetensors.index.json") dir = dir.parent_path();
  if (!fs::exists(dir / "model.safetensors.index.json")) {
    expect(false, "NEMOTRON_H_INDEX directory readable");
    return;
  }

  const ResolvedConfig cfg = resolve_config(dir);
  const oblinfer::SafetensorsModel model(dir);
  constexpr std::uint64_t budget = 15ull << 30;
  const PlacementPlan plan = plan_placement(model, cfg, budget);
  invariants(plan, budget, cfg.layers);
  std::printf("real index: cut=%d/%d, spans=%.2f/%.2f GiB\n", plan.cut_layer, cfg.layers,
              double(plan.span_bytes[0]) / double(1ull << 30), double(plan.span_bytes[1]) / double(1ull << 30));
}

}  // namespace

int main() {
  synthetic();
  real_index();
  std::printf("%s nemotron_h placement\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
