// Routed NVFP4 experts with squared-ReLU activation plus one non-gated shared expert; `routed_scaling` multiplies
// the routed sum only.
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
  // Experts carry their own F32 weight_scale_2; `up.scale`/`down.scale` hold expert 0's and are unused.
  const float* expert_up_scale = nullptr;    // host [experts]
  const float* expert_down_scale = nullptr;  // host [experts]
  const int* ids = nullptr;     // [tokens, top_k], from route_moe
  const float* weights = nullptr;  // [tokens, top_k], from route_moe
  int tokens = 0;
  int hidden = 0;
  MoeBlockConfig cfg{};
  void* out = nullptr;  // F32 [tokens, hidden]
  // Caller scratch, so the hot path does not allocate per layer. `up`/`act` are [tokens, max(I, S)] and `down`
  // is [tokens, hidden]; a null entry allocates and frees around the call.
  float* scratch_up = nullptr;
  float* scratch_act = nullptr;
  float* scratch_down = nullptr;
};

void moe_step(const MoeStepArgs& args, cudaStream_t stream);

}  // namespace oblinfer::arch::nemotron_h::kernels
