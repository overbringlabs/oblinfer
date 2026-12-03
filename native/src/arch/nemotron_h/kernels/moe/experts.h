// Routed NVFP4 experts with squared-ReLU activation and a shared expert scaled by `routed_scaling`.
#pragma once

#include "arch/nemotron_h/model/model_data.h"

#include <cuda_runtime.h>

namespace oblinfer::arch::nemotron_h::kernels {

using nemotron_h::MoeBlockConfig;

struct PackedWeights {
  const void* w = nullptr;       // e2m1 nibbles [rows, cols / 2], two per byte, even column low
  const void* scales = nullptr;  // e4m3 [rows, cols / 16]
  float scale = 1.0f;            // F32 tensor scale (host-side metadata)
};

struct MoeStepArgs {
  const void* x = nullptr;  // F32 [tokens, hidden]
  PackedWeights up;         // [experts, intermediate, hidden]
  PackedWeights down;       // [experts, hidden, intermediate]
  PackedWeights shared_up;  // [shared_intermediate, hidden]
  PackedWeights shared_down;// [hidden, shared_intermediate]
  const int* ids = nullptr;     // [tokens, top_k], from route_moe
  const float* weights = nullptr;  // [tokens, top_k], from route_moe
  int tokens = 0;
  int hidden = 0;
  MoeBlockConfig cfg{};
  void* out = nullptr;  // F32 [tokens, hidden]
};

void moe_step(const MoeStepArgs& args, cudaStream_t stream);

}  // namespace oblinfer::arch::nemotron_h::kernels
