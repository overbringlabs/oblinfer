// Nemotron-HMoE router: sigmoid logits, DeepSeek-style score-correction bias, descending top-k with a
// lowest-id tie break, then normalisation over the selected probabilities.
#pragma once

#include "arch/nemotron_h/model/model_data.h"

#include <cuda_runtime.h>

namespace oblinfer::arch::nemotron_h::kernels {

using nemotron_h::MoeBlockConfig;

// gate is F32 [experts, hidden], bias F32 [experts], x F32 [tokens, hidden]. ids and weights are
// [tokens, top_k] and come out ordered by descending biased score. `scores` is caller scratch of
// [tokens, experts] floats; a null scratch allocates, which syncs the device - pass one from the hot path.
void route_moe(const void* gate, const void* bias, const void* x, int tokens, int hidden,
               const MoeBlockConfig& cfg, int* ids, float* weights, cudaStream_t stream, float* scores = nullptr);

}  // namespace oblinfer::arch::nemotron_h::kernels
