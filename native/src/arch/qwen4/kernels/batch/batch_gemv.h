// Verify-width (n-row) GEMVs over the checkpoint's own weight formats: one read of a weight row serves all
// n positions of a speculative verify or a prefill chunk. This is the term that makes multi-token steps pay
// for the dense part of the network — GDN `in_proj_qkv` / `in_proj_z` / `out_proj`, the attention
// projections, the bf16 routers, the shared expert and `lm_head` are streamed once per n tokens instead of
// once per token.
//
// A weight base that is not vector aligned (the dense tensors are placed by size, so alignment is not
// guaranteed anywhere except in the packed expert blocks) is read through byte loads instead: the launcher
// tests the pointer and picks the instantiation. Activations and outputs must be normally aligned.
//
// Contract, shared by every launcher here:
//   x is [n, cols] row-major, y is [n, rows] row-major, y is overwritten;
//   n is 1..BATCH_MAX and is a runtime value that selects a templated instantiation, so the n-fold
//   accumulation is fully unrolled and stays in registers;
//   nothing is allocated, nothing is synchronised, so a launch is stream-capturable.
//
// Arithmetic matches `kernels/quant/gemv.cu` per row: a lane owns eight columns, the products are summed in
// fp32 inside the warp and multiplied by the per-tensor scale at the end. With n = 1 the results agree with
// the single-token kernels to the last bit of the reduction order they use (fp32 warp butterfly), which is
// what the n = 1 test asserts against.
#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace oblinfer::arch::qwen4::kernels {

// Upper bound of the verify width these kernels are instantiated for (1..BATCH_MAX). Eight, so a drafter chain
// of up to eight drafts pays one pass over the weights instead of two: the draft count that pays for itself
// runs to n = 8 on code (see the acceptance table in the spec-decode plan).
inline constexpr int BATCH_MAX = 8;

struct Fp8GemvBatchArgs {
  const std::uint8_t* w = nullptr;  // [rows, cols] e4m3
  float scale = 1.0f;               // per-tensor weight_scale
  const float* x = nullptr;         // [n, cols] at stride `x_stride`
  float* y = nullptr;               // [n, rows] at stride `y_stride`
  int rows = 0;
  int cols = 0;
  int n = 0;
  // Row strides in floats; 0 means the natural one (cols for x, rows for y). A tensor-parallel plane reads a
  // column slice out of a wider row, and a fused group writes its projection into a wider per-row block.
  int x_stride = 0;
  int y_stride = 0;
};

// FP8 e4m3 weights: the GDN and attention projections.
cudaError_t fp8_gemv_batch(const Fp8GemvBatchArgs& args, cudaStream_t stream);
void fp8_gemv_batch_cpu(const Fp8GemvBatchArgs& args);  // FP64 over the same bytes

struct Nvfp4GemvBatchArgs {
  const std::uint8_t* w = nullptr;       // [rows, cols/2] two e2m1 codes per byte, even column low
  const std::uint8_t* scales = nullptr;  // [rows, cols/16] e4m3 block scales
  float scale = 1.0f;                    // per-tensor weight_scale_2
  const float* x = nullptr;              // [n, cols] at stride `x_stride`
  float* y = nullptr;                    // [n, rows] at stride `y_stride`
  int rows = 0;
  int cols = 0;
  int n = 0;
  int x_stride = 0;                      // 0 means cols
  int y_stride = 0;                      // 0 means rows
};

// NVFP4 weights: the shared expert and lm_head at verify width.
cudaError_t nvfp4_gemv_batch(const Nvfp4GemvBatchArgs& args, cudaStream_t stream);
void nvfp4_gemv_batch_cpu(const Nvfp4GemvBatchArgs& args);

// Fused NVFP4 MLP gate + up + SiLU(gate)*up over n = 1..BATCH_MAX rows: reads x once, writes directly
// to out[t * y_stride + row] without touching a gateup intermediate buffer.
struct Nvfp4GateUpSiluBatchArgs {
  const std::uint8_t* gw = nullptr;
  const std::uint8_t* gs = nullptr;
  float gscale = 1.0f;
  const std::uint8_t* uw = nullptr;
  const std::uint8_t* us = nullptr;
  float uscale = 1.0f;
  const float* x = nullptr;
  float* y = nullptr;
  int rows = 0;
  int cols = 0;
  int n = 0;
  int x_stride = 0;
  int y_stride = 0;
};
cudaError_t nvfp4_gate_up_silu_batch(const Nvfp4GateUpSiluBatchArgs& args, cudaStream_t stream);

struct Bf16GemvBatchArgs {
  const __nv_bfloat16* w = nullptr;  // [rows, cols]
  const float* x = nullptr;          // [n, cols] at stride `x_stride`
  float* y = nullptr;                // [n, rows] at stride `y_stride`
  int rows = 0;
  int cols = 0;
  int n = 0;
  int x_stride = 0;                  // 0 means cols
  int y_stride = 0;                  // 0 means rows
};

// Unquantized bf16 weights: the router (rows = 256) and the small in_proj_a/b.
cudaError_t bf16_gemv_batch(const Bf16GemvBatchArgs& args, cudaStream_t stream);
void bf16_gemv_batch_cpu(const Bf16GemvBatchArgs& args);

// h[i] = silu(g[i]) * u[i] over `count` flat elements, g in place.
cudaError_t silu_mul_batch(float* g, const float* u, int count, cudaStream_t stream);

// ---- row-wise passes ----
//
// What surrounds the GEMVs at verify width: every one of them is per position, so a launch per position would
// put back the per-token overhead the batch step exists to remove. Each takes `rows` = n rows of `width` floats,
// laid out row-major and contiguous, and runs one block per row. The arithmetic per row is the single-token
// kernel's, in the same order, so a row of the batched call is bit-identical to the single-row kernel.

// y[t] = x[t] / rms(x[t]) * weight, the pack's RMSNorm over one row. Same 256-thread walk as dense::rms_norm.
cudaError_t rms_norm_rows(const float* x, const float* weight, float* y, int rows, int width, float eps,
                          cudaStream_t stream);

// x[t] = float(table[row_ids[t], 0..width)); `row_ids` is a device array of n token ids.
cudaError_t embedding_rows(const __nv_bfloat16* table, const int* row_ids, float* x, int rows, int width,
                           cudaStream_t stream);

// FP8-storage variant (QWEN38_EMBED_FP8=1): packed e4m3 table + per-tensor scale.
cudaError_t embedding_rows_fp8(const std::uint8_t* table, float scale, const int* row_ids, float* x, int rows,
                               int width, cudaStream_t stream);

// Vocab-parallel table (T-20261204-10 step 1): span d owns rows [base, base+rows); an id outside
// that range yields exact zeros, so one all-reduce reproduces the replicated row bitwise.
cudaError_t embedding_rows_vocab(const __nv_bfloat16* table, int base, int rows, const int* row_ids, float* x,
                                 int n, int width, cudaStream_t stream);
cudaError_t embedding_rows_vocab_fp8(const std::uint8_t* table, float scale, int base, int rows, const int* row_ids,
                                     float* x, int n, int width, cudaStream_t stream);

// index[t] = argmax(x[t, 0..width)), ties to the lower index, as dense::argmax.
// `val` is a qwen4 addition (the pack copy): the tensor-parallel chain head argmaxes each card's vocab
// half and merges the pair on the host, so it needs the max VALUE per row beside the index. Null = skip.
cudaError_t argmax_rows(const float* x, int rows, int width, int* index, float* val, cudaStream_t stream);

}  // namespace oblinfer::arch::qwen4::kernels
