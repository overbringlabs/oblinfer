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
//   Fp8Mma — the native FP8 tensor core, `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (SASS
//            QMMA.16832.F32.E4M3.E4M3): the FP8 weight row is staged verbatim instead of expanded to half, and
//            the activations are quantized to e4m3 at the tile's own tensor scale. The instruction is 2.0x the
//            fp16 one at the opcode on this silicon and the tile is 1.2-1.3x the fp16 form at the checkpoint's
//            dense shapes, but the accumulator now carries the 4-bit-mantissa quantization of the activation
//            side, so it is a lossy class of its own (bounded separately in the parity test) and it is off
//            unless QWEN35MOE_PREFILL_FP8MMA asks for it. Requires FP8 weights; rejected on any other type.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace oblinfer::arch::qwen35moe::kernels {

// Largest chunk the batched GEMM is instantiated for. Sixteen token tiles of 64 at this width (the lever-#1
// ceiling bump: 8 -> 16 tiles; the grid, smem and the plan arrays all scale with m, none cap below it).
inline constexpr int PREFILL_MAX_M = 1024;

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
  // The checkpoint's per-tensor `input_scale`, used by Fp4Mma only: the activation quantizer divides by it and
  // the epilogue multiplies it back together with the weight tensor scale. The fp32 and fp16 forms take
  // activations at full precision and ignore it.
  float input_scale = 1.0f;
};

cudaError_t prefill_gemm(const PrefillGemmArgs& args, cudaStream_t stream);

// Tile shape, for the cost model and the benchmark: output rows x K columns staged per block, tokens per
// block, and the cells that blocks walk.
inline constexpr int PREFILL_N_TILE = 128;
inline constexpr int PREFILL_K_TILE = 64;
inline constexpr int PREFILL_M_TILE = 64;  // 32 for a chunk of at most 32 rows

}  // namespace oblinfer::arch::qwen35moe::kernels
