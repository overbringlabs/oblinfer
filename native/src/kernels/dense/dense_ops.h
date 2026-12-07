// Unquantized dense operations at decode width: the bf16 GEMV used by the GDN scalars and the router-adjacent
// projections, the RMSNorm that surrounds every layer, and the embedding row lookup.
//
// Activations are FP32 throughout, matching the other pack kernels; the weights stay in their stored BF16.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace oblinfer::kernels::dense {

// y[rows] = W[rows, cols] @ x[cols], W in BF16, x and y in FP32.
cudaError_t gemv_bf16(const __nv_bfloat16* w, const float* x, float* y, int rows, int cols, cudaStream_t stream);
void gemv_bf16_cpu(const __nv_bfloat16* w, const float* x, float* y, int rows, int cols);

// MTP batched verify: y[t*rows + r] = W[rows, cols] @ x[t*cols .. (t+1)*cols] for t in [0, n). W is read once
// and shared across the n tokens, so a memory-bound GEMV (the lm_head and every projection run at ~peak
// bandwidth) costs roughly the same for n tokens as for one - the whole point of speculative verify. Each
// output uses the identical per-lane accumulation order and warp reduction as gemv_bf16, so y[t*rows+r] is
// bit-identical to a single-vector gemv_bf16 on x_t. x is [n, cols] token-major, y is [n, rows]. n in {1,2,4,8}.
cudaError_t gemv_bf16_batch(const __nv_bfloat16* w, const float* x, float* y, int rows, int cols, int n,
                            cudaStream_t stream);

// y[n] = x[n] * rsqrt(mean(x^2) + eps) * weight[n]. `y` may alias `x`.
cudaError_t rms_norm(const float* x, const float* weight, float* y, int n, float eps, cudaStream_t stream);
void rms_norm_cpu(const float* x, const float* weight, float* y, int n, float eps);

// out[n] = float(table[row, 0..n))
cudaError_t embedding_row(const __nv_bfloat16* table, int row, float* out, int n, cudaStream_t stream);
void embedding_row_cpu(const __nv_bfloat16* table, int row, float* out, int n);

// index = argmax(x); ties resolve to the lower index. `value` may be null.
cudaError_t argmax(const float* x, int n, int* index, float* value, cudaStream_t stream);
int argmax_cpu(const float* x, int n);

}  // namespace oblinfer::kernels::dense
