// Two-device layer placement. Shared tensors and layers below `cut_layer` live on span 0; the rest on span 1.
#pragma once

#include "arch/nemotron_h/model/config.h"
#include "arch/nemotron_h/model/tensor_names.h"
#include "core/safetensors.h"

#include <cstdint>
#include <string>
#include <vector>

namespace oblinfer::arch::nemotron_h {

struct PlacedTensor {
  std::string name;
  TensorInfo info;
  int span = 0;
  std::uint64_t offset = 0;  // absolute within that span's weight arena
  std::uint64_t bytes = 0;
};

struct PlacementPlan {
  std::vector<PlacedTensor> tensors;
  int cut_layer = 0;                 // first decoder layer placed on device 1
  std::uint64_t span_bytes[2] = {0, 0};  // weight bytes only; KV/state reserve is added for the fit check
};

// Throws std::runtime_error when no cut fits both budgets. Unknown tensor names throw from the classifier.
PlacementPlan plan_placement(const oblinfer::SafetensorsModel& model, const ResolvedConfig& cfg,
                             std::uint64_t budget_bytes);

}  // namespace oblinfer::arch::nemotron_h
