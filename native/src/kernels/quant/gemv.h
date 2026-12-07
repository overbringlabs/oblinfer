// Decode-width GEMV over the checkpoint's quantized weights, unquantized activations:
//   FP8 layers:   W e4m3 [rows, cols], one F32 tensor scale;      y = scale * W @ x
//   NVFP4 layers: W e2m1 [rows, cols] packed two per byte, e4m3 block scales every 16 columns, one F32
//                 tensor scale;                                    y = scale * (W * block) @ x
// `input_scale` in the checkpoint is a calibration artifact for quantized-activation eval (W4A16 / W8A16 run
// activations at full precision), so it is not applied here.
//
// Layout facts read from the checkpoint headers on 2026-11-25:
//   in_proj_qkv.weight    F8_E4M3 [8192, 2048]   weight_scale F32 []            input_scale F32 []
//   experts.0.gate_proj   U8      [ 512, 1024]   weight_scale F8_E4M3 [512,128] weight_scale_2 F32 []
//   lm_head.weight        U8      [248320, 1024] weight_scale F8_E4M3 [248320,128]
// One warp per row; lanes take two columns each so every wave reads 64 contiguous weight bytes.
#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace oblinfer::kernels::quant {

struct Fp8GemvArgs {
  const std::uint8_t* w = nullptr;  // [rows, cols], e4m3, low byte first
  float scale = 1.0f;               // per-tensor weight scale
  const float* x = nullptr;         // [cols]
  float* y = nullptr;               // [rows]
  int rows = 0;
  int cols = 0;
  // The unsloth NVFP4 export carries a per-output-row weight scale (BF16 [rows]) instead of the per-tensor
  // F32 scalar. When set it replaces `scale`; the tensor-parallel exchange stays exact because the same
  // row factor distributes over the partial sums (s*p0 + s*p1 == s*(p0+p1) is what the per-tensor path
  // already does). LAST so the positional brace inits all over the tests keep their meaning.
  const __nv_bfloat16* row_scales = nullptr;
};

struct Nvfp4GemvArgs {
  const std::uint8_t* w = nullptr;      // [rows, cols / 2], two e2m1 codes per byte, even column low
  const std::uint8_t* scales = nullptr;  // [rows, cols / 16], e4m3 block scales
  float scale = 1.0f;                   // per-tensor scale (weight_scale_2)
  const float* x = nullptr;             // [cols]
  float* y = nullptr;                   // [rows]
  int rows = 0;
  int cols = 0;
};

cudaError_t fp8_gemv(const Fp8GemvArgs& args, cudaStream_t stream);
cudaError_t nvfp4_gemv(const Nvfp4GemvArgs& args, cudaStream_t stream);
void fp8_gemv_cpu(const Fp8GemvArgs& args);
void nvfp4_gemv_cpu(const Nvfp4GemvArgs& args);

// The vocabulary GEMV when only the greedy token is wanted: each block owns a run of `chunk_rows` output rows,
// folds them into one (value, index) candidate as it computes them, and a second pass over the `chunks`
// candidates picks the winner. The logits array of a 248320-row head is 1 MB a row, so writing it and scanning
// it again costs a cache pass over the one tensor that is already bandwidth-bound; the fused form writes the
// same weights once and nothing else when `logits` is null.
//
// A row is the batch kernel's arithmetic (an eight-column lane, the fp32 products summed inside the warp, the
// block scale and then the per-tensor scale): the value written to `logits` is the value the fused index was
// chosen from, and ties go to the lower row, so the token equals argmax() over that row. `n` rows (1..8) share
// one read of the weights.
struct Nvfp4ArgmaxArgs {
  const std::uint8_t* w = nullptr;       // [rows, cols / 2]
  const std::uint8_t* scales = nullptr;  // [rows, cols / 16]
  float scale = 1.0f;
  const float* x = nullptr;              // [n, cols] at stride `x_stride`
  int rows = 0;
  int cols = 0;
  int n = 0;
  int x_stride = 0;                      // 0 means cols
  int chunk_rows = 0;                    // output rows one block owns; a multiple of 8, 0 means the default
  int chunks = 0;                        // rows / chunk_rows: the grid width, and part_*'s first extent
  float* logits = nullptr;               // optional [n, rows]; null keeps the logits on the blocks
  float* part_val = nullptr;             // [chunks, n] scratch
  int* part_idx = nullptr;               // [chunks, n] scratch
  int* tokens = nullptr;                 // [n] device ids
  float* token_vals = nullptr;           // optional [n] winning logit values alongside tokens (for vocab-split argmax)
};

// The block width one call will use, so a caller can size part_val / part_idx before it launches.
int nvfp4_argmax_chunks(int rows, int chunk_rows = 0);
cudaError_t nvfp4_gemv_argmax(const Nvfp4ArgmaxArgs& args, cudaStream_t stream);

// Scalar decoders shared by the CPU references and tests. e4m3 is the fn variant (max 448, 0x7F NaN -> 0).
float fp8_e4m3_to_float(std::uint8_t code);
float e2m1_to_float(std::uint8_t code);

// BF16 [rows, cols] -> FP8 e4m3 codes [rows, cols] + per-row scales [rows] (BF16), scale = amax_row / 448
// (1.0 for an all-zero row). Pair with fp8_gemv's row_scales: fp8_gemv(quantize_bf16_to_fp8_rows(W)) @ x
// approximates W @ x at e4m3's ~2-3 decimal digits - the dense-FP8 quality rung that halves the weight read
// on the memory-bound decode GEMVs. Round-to-nearest-saturate on encode; the row scale is stored BF16 to match
// Fp8GemvArgs::row_scales.
cudaError_t quantize_bf16_to_fp8_rows(const __nv_bfloat16* w, std::uint8_t* codes, __nv_bfloat16* row_scales,
                                      int rows, int cols, cudaStream_t stream);

// ---- MXFP6 (OCP e2m3 + block-32 UE8M0 shared scale) ---------------------------------------------
// The C1-measured zero-loss tier for the GDN / QSA projections: e2m3 (sign:1, exp:2 bias 1, mant:3, range
// +-7.5) with a power-of-two UE8M0 scale per 32-element block. Finer than the per-row FP8 scale, which is
// why it holds accuracy on planes where per-row FP8 loses a little. Codes are stored one-per-byte (low 6
// bits) for now - a 2x weight-read cut over BF16; true 6-bit packing (2.67x) is a follow-up.
struct Mxfp6GemvArgs {
  const std::uint8_t* w = nullptr;       // [rows, cols], e2m3 in the low 6 bits
  const std::uint8_t* scales = nullptr;  // [rows, cols / 32], UE8M0: value = 2^(code - 127)
  const float* x = nullptr;              // [cols]
  float* y = nullptr;                    // [rows]
  int rows = 0;
  int cols = 0;  // must be a multiple of 32
};

// y[r] = sum_c e2m3(W[r,c]) * 2^(scale[r,c/32]-127) * x[c].
cudaError_t mxfp6_gemv(const Mxfp6GemvArgs& args, cudaStream_t stream);
void mxfp6_gemv_cpu(const Mxfp6GemvArgs& args);

// BF16 [rows, cols] -> e2m3 codes + block-32 UE8M0 scales. Per block: amax -> exponent e = ceil(log2(amax/7.5))
// (0 for an all-zero block), scale = 2^e, each element encoded to e2m3 as x / 2^e (round-to-nearest). cols % 32.
cudaError_t quantize_bf16_to_mxfp6_rows(const __nv_bfloat16* w, std::uint8_t* codes, std::uint8_t* scales,
                                        int rows, int cols, cudaStream_t stream);

// Scalar e2m3 codec, the exact OCP MXFP6 format (shared with the PR-5f lm_head table).
float e2m3_to_float(std::uint8_t code);
std::uint8_t float_to_e2m3(float x);

// ---- MXFP8 (OCP e4m3 + block-32 UE8M0 shared scale) -------------------------------------------
// C1's shared-expert tier: per-row FP8 e4m3 costs -1.50% GSM8K on the always-active shared expert, but the
// finer block-32 power-of-two scale restores it (and lifts HE). Same e4m3 elements as fp8_gemv, just block-32
// UE8M0 scales instead of a per-row BF16 scale. Codes one-per-byte (2x over BF16).
struct Mxfp8GemvArgs {
  const std::uint8_t* w = nullptr;       // [rows, cols], e4m3
  const std::uint8_t* scales = nullptr;  // [rows, cols / 32], UE8M0: value = 2^(code - 127)
  const float* x = nullptr;              // [cols]
  float* y = nullptr;                    // [rows]
  int rows = 0;
  int cols = 0;  // must be a multiple of 32
};

cudaError_t mxfp8_gemv(const Mxfp8GemvArgs& args, cudaStream_t stream);
void mxfp8_gemv_cpu(const Mxfp8GemvArgs& args);

// BF16 [rows, cols] -> e4m3 codes + block-32 UE8M0 scales. Per block: e = ceil(log2(amax/448)) (0 for a zero
// block), scale = 2^e, each element encoded to e4m3 as v/2^e. cols % 32.
cudaError_t quantize_bf16_to_mxfp8_rows(const __nv_bfloat16* w, std::uint8_t* codes, std::uint8_t* scales,
                                         int rows, int cols, cudaStream_t stream);

}  // namespace oblinfer::kernels::quant
