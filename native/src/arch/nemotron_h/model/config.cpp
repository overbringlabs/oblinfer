#include "arch/nemotron_h/model/config.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace oblinfer::arch::nemotron_h {
namespace {

using json = nlohmann::json;

json read_config(const std::filesystem::path& dir) {
  std::ifstream in(dir / "config.json");
  if (!in) throw std::runtime_error("nemotron_h: cannot open " + (dir / "config.json").string());
  json j;
  in >> j;
  return j;
}

std::string arch_of(const json& j) {
  if (!j.contains("architectures") || j["architectures"].empty()) return {};
  return j["architectures"][0].get<std::string>();
}

}  // namespace

ResolvedConfig resolve_config(const std::filesystem::path& model_dir, const std::filesystem::path& draft_dir) {
  const json j = read_config(model_dir);
  const std::string model_type = j.value("model_type", "");
  const ShapeId shape = model_type == "nemotron_h"     ? ShapeId::Lightning30
                        : model_type == "nemotron_h_omni" ? ShapeId::Bolt74
                                                          : throw std::runtime_error("nemotron_h: unknown model_type " + model_type);
  const char* expected_arch = shape == ShapeId::Lightning30 ? "NemotronHForCausalLM" : "NemotronH_Omni_Reasoning_V3";
  if (arch_of(j) != expected_arch)
    throw std::runtime_error("nemotron_h: unexpected architecture " + arch_of(j));

  // Bolt publishes its text config under llm_config; Lightning keeps it flat.
  const json& t = shape == ShapeId::Bolt74 ? j.at("llm_config") : j;
  if (!t.contains("layers_block_type") || !t["layers_block_type"].is_array())
    throw std::runtime_error("nemotron_h: missing layers_block_type");
  const int layers = static_cast<int>(t["layers_block_type"].size());
  if (layers == 0) throw std::runtime_error("nemotron_h: empty layers_block_type");

  const int ceiling = shape == ShapeId::Lightning30 ? Shape30::MAX_POS : Shape74::MAX_POS;
  const int max_pos = t.value("max_position_embeddings", ceiling);
  if (max_pos > ceiling)
    throw std::runtime_error("nemotron_h: max_position_embeddings " + std::to_string(max_pos) + " exceeds " +
                             std::to_string(ceiling));

  // Bolt's MoE fields live in per-block entries; non-MoE layers carry the shape's default geometry.
  MoeBlockConfig fallback = shape == ShapeId::Bolt74
                                ? MoeBlockConfig{240, 9, 1536, t.value("moe_shared_expert_intermediate_size", 5376),
                                                 t.value("routed_scaling_factor", 5.0f)}
                                : MoeBlockConfig{};
  if (t.contains("n_routed_experts") && t.contains("num_experts_per_tok") && t.contains("moe_intermediate_size")) {
    fallback = {t["n_routed_experts"].get<int>(), t["num_experts_per_tok"].get<int>(),
                t["moe_intermediate_size"].get<int>(), t.value("moe_shared_expert_intermediate_size", 0),
                t.value("routed_scaling_factor", 1.0f)};
  } else if (shape == ShapeId::Lightning30) {
    throw std::runtime_error("nemotron_h: missing MoE block config");
  }

  std::vector<MoeBlockConfig> moe(static_cast<std::size_t>(layers), fallback);
  if (shape == ShapeId::Bolt74) {
    if (!t.contains("block_configs") || t["block_configs"].size() != static_cast<std::size_t>(layers))
      throw std::runtime_error("nemotron_h: bolt block_configs do not cover every layer");
    for (int l = 0; l < layers; ++l) {
      const json& b = t["block_configs"][static_cast<std::size_t>(l)];
      if (b.value("block_type", "") != t["layers_block_type"][static_cast<std::size_t>(l)].get<std::string>())
        throw std::runtime_error("nemotron_h: block_configs disagree with layers_block_type at layer " +
                                 std::to_string(l));
      if (b.contains("n_routed_experts") || b.contains("moe_intermediate_size")) {
        if (!b.contains("n_routed_experts") || !b.contains("num_experts_per_tok") ||
            !b.contains("moe_intermediate_size"))
          throw std::runtime_error("nemotron_h: incomplete MoE block config at layer " + std::to_string(l));
        moe[static_cast<std::size_t>(l)] = {
            b["n_routed_experts"].get<int>(), b["num_experts_per_tok"].get<int>(),
            b["moe_intermediate_size"].get<int>(), t.value("moe_shared_expert_intermediate_size", 5376),
            t.value("routed_scaling_factor", 5.0f)};
      }
    }
  }

  ResolvedConfig cfg{shape,           max_pos,         layers, shape == ShapeId::Lightning30,
                     shape == ShapeId::Lightning30 ? t.value("num_nextn_predict_layers", 0) : 0,
                     std::move(moe),  {}};
  if (!draft_dir.empty()) {
    cfg.draft_dir = draft_dir;
  } else {
    const std::filesystem::path sibling = std::filesystem::path(model_dir.string() + "-DFlash");
    if (std::filesystem::is_directory(sibling)) cfg.draft_dir = sibling;
  }
  return cfg;
}

}  // namespace oblinfer::arch::nemotron_h
