// Prefill-width GEMM over the checkpoint's weight formats: the dense shapes of a prompt chunk (GDN
// `in_proj_qkv` / `in_proj_z` / `out_proj`, the attention projections, the bf16 routers, `lm_head`) in one
// pass per weight instead of one per token.
//
// This is the arithmetic twin of `kernels/quant/gemv.*` at width: the same bytes, the same dequantisers, the
// same per-tensor scale applied once at the end, fp32 accumulation — but a 128-row x 64-token tile per block,
// so the weight tile is read from DRAM once and reused by 64 tokens instead of being streamed once per
// token. At the shapes this pack has, a 512-token chunk costs the weight read plus the arithmetic; the
// committed `bench_prefill_gemm` table measured the tile at 8.9-21.4 TFLOP/s against 157 GB/s for the
// per-token GEMV.
//
// Contract, as the rest of the pack: nothing is allocated by the caller and nothing is synchronised, so a
// launch is stream-capturable; `y` is overwritten; x is [m, cols] and y is [m, rows] row-major at the given
// strides. A shape narrower than one row tile may split its reduction range across blocks; the partials live
// in a module-owned device block indexed by the launch, since every call on a device is ordered on one stream.
//
// Widths: `cols` must be a multiple of 64 (every tensor of this pack is), `m` is 1..PREFILL_MAX_M. `rows`
// may be any positive width; the last row tile is masked.
//
// Two arithmetic forms:
//   Ffma   — CUDA cores over the dequantized weight tile held as two-byte values (an exact narrowing for e4m3
//            and e2m1; bf16 kept verbatim and widened in the loop), fp32 accumulation. On real weights it
//            agrees with the shipped single-token GEMV to fp32 reduction order (the test holds it to 1e-5 of
//            the output scale, and measures ~1e-6).
//   MmaF16 — the same tile staged as fp16 and fed to `mma.sync.m16n8k16` with fp32 accumulators. 2.3x to
//            2.6x the FFMA form on the dense shapes at M = 512, and lossy: activations and weights are
//            rounded to fp16, so the test bounds it separately (2e-3 of the output scale, measured 1e-4 to
//            7e-4).
//   Fp4Mma — the native block-scaled FP4 tensor core,
//            `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`: the NVFP4 weight tile is
//            staged as the checkpoint's own packed nibbles and ue4m3 block scales (no decode, no expansion)
//            and the activations are quantized to e2m1 with one ue4m3 scale per 16 columns before the tile is
//            run. The accumulator is fp32, but both operands are 4-bit; the test bounds it against the shipped
//            fp32 GEMV from the measured error (see the header of the parity test). Requires NVFP4 weights and
//            an sm_120a device; Fp4Mma with any other weight type is rejected.
//   Fp8Mma — the native e4m3 tensor core, `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`: the FP8
//            weight tile is staged as the checkpoint's raw bytes (no decode to fp16), activations stage to
//            e4m3 (cvt.rn.satfinite, divided by `input_scale` like Fp4Mma), fp32 accumulators, per-tensor
//            scale at the D-store. Fragment map BITWISE-verified by the bench selftest; the ceiling measured
//            2.2-2.7x MmaF16 on the fp8 planes (2026-12-02). Requires Fp8 weights; act rounding is bounded
//            by the margin audit before it ships.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace oblinfer::arch::qwen38::kernels {

// Largest chunk the batched GEMM is instantiated for. Eight token tiles of 64 at this width.
inline constexpr int PREFILL_MAX_M = 512;

enum class PrefillWeight : int {
  Fp8 = 0,    // e4m3 [rows, cols], one F32 tensor scale
  Nvfp4 = 1,  // e2m1 [rows, cols/2] with e4m3 block scales [rows, cols/16], one F32 tensor scale
  Bf16 = 2,   // [rows, cols] unquantized
};

enum class PrefillGemm : int { Ffma = 0, MmaF16 = 1, Fp4Mma = 2, Fp8Mma = 3 };

struct PrefillGemmArgs {
  const void* w = nullptr;               // see PrefillWeight
  const std::uint8_t* scales = nullptr;  // Nvfp4 only, [rows, cols/16]
  float scale = 1.0f;                    // per-tensor weight scale (weight_scale / weight_scale_2)
  const float* x = nullptr;              // [m, cols] at stride `x_stride`
  float* y = nullptr;                    // [m, rows] at stride `y_stride`
  int rows = 0;
  int cols = 0;
  int m = 0;
  int x_stride = 0;  // floats; 0 means cols
  int y_stride = 0;  // floats; 0 means rows
  PrefillWeight type = PrefillWeight::Fp8;
  PrefillGemm mode = PrefillGemm::Ffma;
  // Split-K of the reduction range for a shape narrower than one output-row tile (the 32-row in_proj_a /
  // in_proj_b). 0 picks it from how few blocks the shape would launch, a positive value pins the number of
  // splits, a negative value switches it off. Ignored when `rows` or `y_stride` is wider than PREFILL_N_TILE.
  int split_k = 0;
  // Optional pre-converted activation buffer for the fast occ-2 tensor-core paths:
  //   MmaF16 -> __half[m, cols] (from prefill_stage_f16)
  //   Fp8Mma -> uint8_t e4m3[m, cols] (from prefill_stage_fp8; a_scale = 1/quant_scale)
  //   Fp4Mma -> uint8_t packed e2m1[m, cols/2] + a_scales uint8_t ue4m3[m, cols/16] (from prefill_stage_fp4)
  // When null, prefill_gemm converts activations on the fly inside the kernel.
  const void* a_staged = nullptr;
  const std::uint8_t* a_scales = nullptr;
  // The checkpoint's per-tensor `input_scale`, used by Fp4Mma/Fp8Mma when a_staged is null (or as the
  // dequant scale multiplier `a_scale` when a_staged is set: output *= scale * input_scale).
  float input_scale = 1.0f;
};

cudaError_t prefill_gemm(const PrefillGemmArgs& args, cudaStream_t stream);

// Pre-stage [m, cols] FP32 activations once so multiple projections sharing x (gate+up, qkv+z, q+k+v)
// avoid redundant FP32 reads and conversions across every output-row CTA.
cudaError_t prefill_stage_f16(const float* x, void* dst_f16, int m, int cols, int x_stride, cudaStream_t stream);
cudaError_t prefill_stage_fp8(const float* x, std::uint8_t* dst_fp8, int m, int cols, int x_stride, float inv_scale,
                              cudaStream_t stream);
cudaError_t prefill_stage_fp4(const float* x, std::uint8_t* dst_fp4, std::uint8_t* dst_scales, int m, int cols,
                              int x_stride, float inv_scale, cudaStream_t stream);

// Tile shape, for the cost model and the benchmark: output rows x K columns staged per block, tokens per
// block, and the cells that blocks walk.
inline constexpr int PREFILL_N_TILE = 128;
inline constexpr int PREFILL_K_TILE = 64;
inline constexpr int PREFILL_M_TILE = 64;  // 32 for a chunk of at most 32 rows

}  // namespace oblinfer::arch::qwen38::kernels
