// Device-side weight arena: one contiguous block per placement span.
#pragma once

#include "arch/nemotron_h/model/placement.h"

#include <cstdint>
#include <vector>

namespace oblinfer::arch::nemotron_h {

struct DeviceSpan {
  int cuda_device = 0;
  void* device = nullptr;  // filled by the loader
  std::uint64_t bytes = 0;
};

struct WeightBlock {
  std::vector<DeviceSpan> spans;
  std::vector<PlacedTensor> placed;
  PlacementPlan plan;
};

}  // namespace oblinfer::arch::nemotron_h
