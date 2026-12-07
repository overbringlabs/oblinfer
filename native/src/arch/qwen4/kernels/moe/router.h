// The Qwen4-35B-A3B router: softmax over all 256 experts, top-8 selection, and RAW softmax
// probabilities as the routing weights, rounded to bf16. Unlike qwen35moe's router this pack does NOT
// renormalize the eight weights: the checkpoint's config leaves norm_topk_prob unset, and the
// reference (modeling_qwen4_exp.py:961-968) takes topk(softmax(logits)) straight through a bf16 cast.
// Renormalizing (qwen35moe's contract, correct for Qwen3.6) scales every layer's MoE contribution by
// the selected-probability sum - the PR-5c anchor bug, caught by the basalt ids anchor on 2026-12-07.
//
// Selection order and tie rules are the qwen35moe kernel's (higher logit first, equal logits to the
// lower expert id, NaN mapped to -inf) - the same total order the FP64 oracle reproduces.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace oblinfer::arch::qwen4::kernels {

inline constexpr int ROUTER_EXPERTS = 256;
inline constexpr int ROUTER_TOP_K = 8;
inline constexpr int ROUTER_HIDDEN = 2048;

struct RouterArgs {
  const __nv_bfloat16* weight = nullptr;  // [ROUTER_EXPERTS, ROUTER_HIDDEN] BF16
  const float* x = nullptr;               // [ROUTER_HIDDEN] FP32
  int* ids = nullptr;                     // [ROUTER_TOP_K] out, descending key order
  float* weights = nullptr;               // [ROUTER_TOP_K] out, bf16-rounded full-softmax probabilities
  float* logits = nullptr;                // [ROUTER_EXPERTS] scratch, FP32
};

cudaError_t route(const RouterArgs& args, cudaStream_t stream);
void route_cpu(const RouterArgs& args);  // FP64 oracle, same contract (weights rounded to bf16 on write)

}  // namespace oblinfer::arch::qwen4::kernels
