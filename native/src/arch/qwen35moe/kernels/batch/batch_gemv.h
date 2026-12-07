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

namespace oblinfer::arch::qwen35moe::kernels {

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
  // Per-output-row BF16 weight scales (the unsloth NVFP4 export); when set they replace `scale`. LAST so
  // the positional brace inits keep their meaning.
  const __nv_bfloat16* row_scales = nullptr;
};

// FP8 e4m3 weights: the GDN and attention projections.
cudaError_t fp8_gemv_batch(const Fp8GemvBatchArgs& args, cudaStream_t stream);
void fp8_gemv_batch_cpu(const Fp8GemvBatchArgs& args);  // FP64 over the same bytes

// ---- grouped FP8 GEMV ----
//
// A tensor-parallel decode step runs several tiny FP8 GEMVs back to back that all read the same activation
// row: the attention round takes `a.h` for q_proj, k_proj and v_proj, the GDN round takes it for
// in_proj_qkv and in_proj_z. Individually they are launch-bound rather than DRAM-bound — 256 weight rows is
// 32 blocks on a 70-SM card, so the grid never fills and the kernel runs at a fraction of the rate its byte
// count would allow. A group is one launch whose grid is the union of the entries' block ranges: the entries'
// weight streams run concurrently instead of in sequence, the grid is wide enough to matter, and four node
// dispatches become one.
//
// The invariant the fusion rests on: every entry obeys the constraints a standalone `fp8_gemv_batch` call is
// checked against — `cols` a multiple of `kWarpCols` (shared) and `rows` a multiple of `kGemvRowsPerBlock`.
// Because each entry's row range starts and ends on a block boundary, no block can straddle two entries, so a
// block computes its rows with exactly one entry's `w`, `scale` and `y` and nothing is summed across entries.
// The per-block arithmetic is shared with the standalone kernel, not restated, which is what makes a grouped
// output element bit-for-bit the value the standalone call would have written for that entry — including the
// choice of vector-load versus byte-load instantiation, which the kernel selects per block from that block's
// own entry pointer rather than from a group-wide test (an "unaligned if any entry is unaligned" rule would
// move the aligned entries onto the byte path and is not needed for correctness).
//
// `x` is read at the shared `x_stride`, so a group can consume a column slice of a wider activation row; the
// entries' `y` are independent and may be separate buffers or column blocks of one wider per-row block via
// per-entry `y_stride`, the way a fused q/k/v output block is laid out.
//
// The args struct is handed to the kernel by value (160 bytes, far inside the parameter-space limit) so a
// grouped launch allocates nothing, reads nothing back and is stream-capturable like every other launcher here.
inline constexpr int kGemvGroupMax = 4;

// Weight rows per block of the batch GEMV kernels (kWarps * kRowsPerWarp); mirrored in batch_gemv.cu, where a
// static_assert binds it to the kernel constant. `rows` must be a multiple of it for the reason above.
inline constexpr int kGemvRowsPerBlock = 8;

struct Fp8GemvGroupEntry {
  const std::uint8_t* w = nullptr;  // [rows, cols] e4m3
  float scale = 1.0f;               // per-tensor weight_scale
  int rows = 0;                     // MUST be a multiple of kGemvRowsPerBlock
  float* y = nullptr;               // [n, rows] at y_stride
  int y_stride = 0;                 // 0 means rows
  const __nv_bfloat16* row_scales = nullptr;  // per-output-row scales; when set they replace `scale`
};

struct Fp8GemvGroupArgs {
  Fp8GemvGroupEntry e[kGemvGroupMax];
  int count = 0;                    // 1..kGemvGroupMax; entries at index >= count are ignored, not validated
  const float* x = nullptr;         // [n, cols], shared by every entry
  int cols = 0;                     // shared
  int n = 0;                        // 1..BATCH_MAX, shared
  int x_stride = 0;                 // shared; 0 means cols
};

// One launch over `count` independent FP8 GEMVs that share their input activation.
cudaError_t fp8_gemv_group(const Fp8GemvGroupArgs& args, cudaStream_t stream);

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

// The vocab-split form: this span's table holds rows [lo, hi), so a row outside that range is
// written as exact zeros. One exchange round after the lookup then gives both spans the whole row
// (x + 0.0f == x bitwise), which is what makes the split ids-identical to the replicated table.
cudaError_t embedding_rows_vocab(const __nv_bfloat16* table, const int* row_ids, float* x, int rows, int width,
                                 int lo, int hi, cudaStream_t stream);

// The same rule for one row held in device memory (the captured decode graph's token id).
cudaError_t embedding_row_vocab_dev(const __nv_bfloat16* table, const int* row_dev, float* x, int width, int lo,
                                    int hi, cudaStream_t stream);

// The same rule for one row given by value (the eager path's host token id).
cudaError_t embedding_row_vocab(const __nv_bfloat16* table, int row, float* x, int width, int lo, int hi,
                                cudaStream_t stream);

// index[t] = argmax(x[t, 0..width)), ties to the lower index, as dense::argmax.
cudaError_t argmax_rows(const float* x, int rows, int width, int* index, cudaStream_t stream);

}  // namespace oblinfer::arch::qwen35moe::kernels
