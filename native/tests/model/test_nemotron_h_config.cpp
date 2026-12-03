// Config resolver against the two checkpoint dialects: flat Lightning config and nested Bolt llm_config,
// including the per-block MoE geometry and the shape-specific context ceiling.
#include "arch/nemotron_h/model/config.h"

#include <nlohmann/json.hpp>

#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <functional>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace oblinfer::arch::nemotron_h;

void write_config(const fs::path& dir, const json& j) {
  fs::create_directories(dir);
  std::ofstream out(dir / "config.json");
  out << j.dump(2);
}

bool threw_runtime(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  bool ok = true;
  auto expect = [&](bool c, const char* what) {
    if (!c) std::printf("FAIL %s\n", what);
    ok &= c;
  };

  const fs::path root = fs::temp_directory_path() / ("nemotron_h_config_test_" + std::to_string(::getpid()));
  fs::remove_all(root);
  const fs::path light = root / "light";
  const fs::path bolt = root / "bolt";
  const fs::path bad = root / "bad";

  json l = {
      {"architectures", {"NemotronHForCausalLM"}},
      {"model_type", "nemotron_h"},
      {"max_position_embeddings", 1048576},
      {"hidden_size", 2688},
      {"layers_block_type", {"mamba", "moe"}},
      {"n_routed_experts", 128},
      {"num_experts_per_tok", 6},
      {"moe_intermediate_size", 1856},
      {"moe_shared_expert_intermediate_size", 3712},
      {"routed_scaling_factor", 2.5},
      {"num_nextn_predict_layers", 1},
      {"mtp_layers_block_type", {"attention", "moe"}},
  };
  write_config(light, l);
  fs::create_directories(fs::path(std::string(light.string() + "-DFlash")));

  json b_llm = {
      {"architectures", {"NemotronHPuzzleForCausalLM"}},
      {"max_position_embeddings", 262144},
      {"hidden_size", 4096},
      {"layers_block_type", {"mamba", "moe"}},
      {"moe_shared_expert_intermediate_size", 5376},
      {"routed_scaling_factor", 5.0},
      {"block_configs", {{{"block_type", "mamba"}},
                         {{"block_type", "moe"}, {"n_routed_experts", 304}, {"num_experts_per_tok", 9},
                          {"moe_intermediate_size", 2304}}}},
  };
  write_config(bolt, json{{"architectures", {"NemotronH_Omni_Reasoning_V3"}},
                          {"model_type", "nemotron_h_omni"},
                          {"llm_config", b_llm}});
  write_config(bad, json{{"architectures", {"Qwen3ForCausalLM"}}, {"model_type", "qwen3_5"}});

  auto lc = resolve_config(light);
  expect(lc.shape == ShapeId::Lightning30 && lc.max_pos == 1048576 && lc.layers == 2, "Lightning shape resolved");
  expect(lc.has_mtp && lc.mtp_steps == 1, "Lightning MTP step resolved");
  expect(lc.moe[0].experts == 128 && lc.moe[0].top_k == 6 && lc.moe[0].intermediate == 1856 &&
             lc.moe[0].shared_intermediate == 3712 && lc.moe[0].routed_scaling == 2.5f,
         "Lightning MoE geometry resolved");
  expect(lc.draft_dir == fs::path(light.string() + "-DFlash"), "sibling DFlash repo resolved");

  auto bc = resolve_config(bolt);
  expect(bc.shape == ShapeId::Bolt74 && bc.max_pos == 262144 && bc.layers == 2, "Bolt shape resolved");
  expect(!bc.has_mtp && bc.mtp_steps == 0, "Bolt has no MTP");
  expect(bc.moe[0].experts == 240 && bc.moe[0].top_k == 9 && bc.moe[0].routed_scaling == 5.0f,
         "Bolt default MoE geometry resolved");
  expect(bc.moe[1].experts == 304 && bc.moe[1].top_k == 9 && bc.moe[1].intermediate == 2304,
         "Bolt per-block MoE geometry resolved");

  expect(threw_runtime([&] { resolve_config(bad); }), "unknown model_type rejected");
  json too_big = l;
  too_big["max_position_embeddings"] = 1048577;
  write_config(light, too_big);
  expect(threw_runtime([&] { resolve_config(light); }), "above-ceiling context rejected");

  fs::remove_all(root);
  std::printf("%s nemotron_h config resolver\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
