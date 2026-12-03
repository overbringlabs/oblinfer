// Per-head RMSNorm and partial rotary for the Qwen3.x full-attention layers, at decode width.
//
// q and k arrive from their projections, are normalised per head over head_dim with their own learned
// weight, then rotated on the leading 64 of 256 dims (partial_rotary_factor 0.25, theta 1e7). Everything
// after the rotary window passes through untouched. Interleaved mrope uses three position streams; for text
// all three are the same position, which makes it the 1-D rotary implemented here.
//
// The output gate (sigmoid of the second half of q_proj, multiplied into the attention output) is a separate
// one-line kernel because o_proj consumes its result.
#pragma once

#include <cuda_runtime.h>

#include "arch/qwen38/model/model_data.h"

namespace oblinfer::arch::qwen38::kernels {

inline constexpr int NORM_HEADS = Qwen38Shape::HEADS;      // q heads
inline constexpr int NORM_KV_HEADS = Qwen38Shape::KV_HEADS;  // k heads
inline constexpr int NORM_HEAD_DIM = HEAD_DIM;
inline constexpr int ROTARY_DIM = 64;      // head_dim * partial_rotary_factor
inline constexpr float ROTARY_THETA = 1e7f;

struct NormRopeArgs {
  float* q = nullptr;                 // [NORM_HEADS, NORM_HEAD_DIM], updated in place
  float* k = nullptr;                 // [NORM_KV_HEADS, NORM_HEAD_DIM], updated in place
  const float* q_weight = nullptr;    // [NORM_HEAD_DIM]
  const float* k_weight = nullptr;    // [NORM_HEAD_DIM]
  int pos = 0;
  float eps = 1e-6f;
  int q_heads = NORM_HEADS;
  int kv_heads = NORM_KV_HEADS;
};

cudaError_t qk_norm_rope(NormRopeArgs args, cudaStream_t stream);
void qk_norm_rope_cpu(NormRopeArgs args);

// q_proj emits, per head, [query(head_dim), gate(head_dim)]; the head loop of the reference chunks the last
// dimension. This splits the flat projection into a contiguous query buffer and a contiguous gate buffer.
struct SplitQGateArgs {
  const float* qgate = nullptr;  // [heads * 2 * head_dim]
  float* q = nullptr;            // [heads * head_dim]
  float* gate = nullptr;         // [heads * head_dim]
  int heads = 0;
  int head_dim = 0;
};

cudaError_t split_q_gate(const SplitQGateArgs& args, cudaStream_t stream);
void split_q_gate_cpu(const SplitQGateArgs& args);

struct OutputGateArgs {
  float* x = nullptr;            // [heads * head_dim], updated in place
  const float* gate = nullptr;   // same length, sigmoid applied here
  int count = 0;
};

cudaError_t output_gate(OutputGateArgs args, cudaStream_t stream);
void output_gate_cpu(OutputGateArgs args);

// Elementwise pieces of the step: the dense SwiGLU product and the residual add. The qwen35moe pack
// keeps these in its MoE unit; this pack's MLP is dense, so they live here.
// out[i] = silu(g[i]) * u[i] (torch.sigmoid semantics: v / (1 + exp(-v))).
cudaError_t silu_mul(float* out, const float* g, const float* u, int n, cudaStream_t stream);
// y[i] += a * x[i].
cudaError_t axpy(float* y, const float* x, float a, int n, cudaStream_t stream);

// Wide-chunk batched helpers (1 launch for n = 1..512 rows instead of n per-row launches).
cudaError_t split_q_gate_rows(const float* qgate, float* q, float* gate, int n, int heads, int head_dim,
                              int qgate_stride, cudaStream_t stream);
cudaError_t output_gate_rows(float* x, const float* gate, int n, int count, int x_stride, int gate_stride,
                             cudaStream_t stream);
cudaError_t silu_mul_rows(float* out, const float* gateup, int n, int half_inter, int out_stride, int out_col_off,
                          int gu_stride, cudaStream_t stream);

}  // namespace oblinfer::arch::qwen38::kernels
