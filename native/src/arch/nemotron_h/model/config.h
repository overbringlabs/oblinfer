// Resolve a Nemotron-H checkpoint's config.json into the shape and per-block MoE geometry the loader needs.
#pragma once

#include "arch/nemotron_h/model/model_data.h"

#include <filesystem>
#include <vector>

namespace oblinfer::arch::nemotron_h {

enum class ShapeId { Lightning30, Bolt74 };

struct ResolvedConfig {
  ShapeId shape;
  int max_pos;
  int layers;
  bool has_mtp;
  int mtp_steps;
  std::vector<MoeBlockConfig> moe;  // one per decoder layer; non-MoE layers carry the default geometry
  std::filesystem::path draft_dir;  // empty when no sibling -DFlash checkpoint exists
};

ResolvedConfig resolve_config(const std::filesystem::path& model_dir,
                              const std::filesystem::path& draft_dir = {});

}  // namespace oblinfer::arch::nemotron_h
