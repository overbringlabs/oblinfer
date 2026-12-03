// Per-row passes of the DFlash block-diffusion drafter. The drafter works on a *block* of positions at once
// (block_size = 16), so every kernel here takes `rows` rows of `width` floats laid out row-major: one row per
// position of the block, or one row per context position the block is conditioned on.
//
// The row arithmetic is the trunk's, with one deliberate difference: the drafter's norms are Qwen3RMSNorm
// (weight starts at one, out = x/rms * w), not the trunk's Qwen3NextRMSNorm (out = x/rms * (1 + w)). The
// drafter's own model code imports transformers' Qwen3RMSNorm, so no (1 + w) offset is applied anywhere here.
//
// Nothing allocates or synchronises; every launch is stream-capturable.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace oblinfer::arch::qwen35moe::kernels {

// y[t, r] = W[r, :] . x[t, :], W BF16 [rows, cols], x and y FP32 [rows are t], t < n. One warp per (output row,
// block position), so the weight row is read once per position: n context rows cost n passes over W (measured on
// the real drafter's 67 MB fc: 0.054 ms per extra row). A batched BF16 GEMV in kernels/batch shares that read.
cudaError_t gemv_bf16_rows(const __nv_bfloat16* w, const float* x, float* y, int rows, int cols, int n,
                           cudaStream_t stream);

// y[t, i] = x[t, i] * rsqrt(mean(x[t, :]^2) + eps) * weight[i]. One block per row, the same 256-thread walk as
// kernels/dense's rms_norm.
cudaError_t dflash_rms_norm_rows(const float* x, const float* weight, float* y, int rows, int width, float eps,
                          cudaStream_t stream);

// x[t, i] = float(table[ids[t], i]); `ids` is a device array of `rows` token ids.
cudaError_t dflash_embedding_rows(const __nv_bfloat16* table, const int* ids, float* x, int rows, int width,
                           cudaStream_t stream);

// dst[i] = float(src[i]) over `count` elements, for the BF16 target-hidden taps a row-projection consumes.
cudaError_t bf16_rows_to_f32(const __nv_bfloat16* src, float* dst, int count, cudaStream_t stream);

// Per-head Qwen3RMSNorm over `head_dim`, then full rotary (all head_dim dims) at position pos + t.
// x is [rows, heads * head_dim] FP32 in place; the rotary pairs dim i with dim i + head_dim / 2
// (transformers' rotate_half), angle = pos * theta^(-2i / head_dim).
struct QkNormRopeRowsArgs {
  float* x = nullptr;             // [rows, heads * head_dim], normalised and rotated in place
  const float* weight = nullptr;  // [head_dim]
  int rows = 0;
  int heads = 0;
  int head_dim = 0;
  int pos = 0;                    // first row's position; row t sits at pos + t
  float theta = 1.0e7f;
  float eps = 1.0e-6f;
};

cudaError_t dflash_qk_norm_rope_rows(const QkNormRopeRowsArgs& args, cudaStream_t stream);

// a[i] += b[i] over `count` elements.
cudaError_t add_in_place(float* a, const float* b, int count, cudaStream_t stream);

// g[i] = silu(g[i]) * u[i] over `count` elements.
cudaError_t silu_mul(float* g, const float* u, int count, cudaStream_t stream);

// index[t] = argmax(x[t, :]), ties to the lower index, as kernels/dense's argmax.
cudaError_t dflash_argmax_rows(const float* x, int rows, int width, int* index, cudaStream_t stream);

}  // namespace oblinfer::arch::qwen35moe::kernels
