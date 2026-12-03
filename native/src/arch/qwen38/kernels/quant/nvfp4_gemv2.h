// NVFP4 e2m1 decode GEMV variants for the qwen38 decode step, owned by this pack rather than bolted onto
// the shared unit: kernels/quant/gemv.cu stays the reference the bitwise test compares against.
//   V2           — the shared kernel's loop and accumulation order with the decode ALU replaced by exact
//                  constant-memory tables. Bitwise-equal to quant::nvfp4_gemv: every e2m1 magnitude and
//                  every e4m3 code value is exact in fp32, and the expression tree is unchanged.
//   V4 (default) — V2's loop with the same tables read through the read-only cache (a __constant__ table
//                  replays once per distinct index in a warp and loses to the ALU it replaces).
//   V3           — one 16-column scale block per lane per iteration (one u64 weight load, one scale byte,
//                  sixteen x reads), read-only tables. Algebraically equal, NOT bit-exact.
// Measured on a 5060 Ti (sm_120, 36 SM) at 17408 x 5120 synthetic bytes, interleaved rounds: V4 1.05-1.13x
// the shared kernel, V2 0.25x, V3 0.46x. V4 drops to 0.71-0.79x once the whole stream fits in L2, and the
// shared kernel is already at the shared fp8 kernel's element rate, so the decode is not the GEMV's limit.
// All three carry the same decoded values; only the table storage and the loop shape differ.
// The argument struct repeats the shared Nvfp4GemvArgs field list on purpose, so including this header
// does not pull the shared type into every includer.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace oblinfer::arch::qwen38::kernels {

struct Nvfp4GemvArgs2 {
  const std::uint8_t* w = nullptr;      // [rows, cols / 2], two e2m1 codes per byte, even column low
  const std::uint8_t* scales = nullptr;  // [rows, cols / 16], e4m3 block scales
  float scale = 1.0f;                   // per-tensor scale (weight_scale_2)
  const float* x = nullptr;             // [cols]
  float* y = nullptr;                   // [rows]
  int rows = 0;
  int cols = 0;
};

cudaError_t nvfp4_gemv_v2(const Nvfp4GemvArgs2& args, cudaStream_t stream);
// Same decode as V2 with the tables read through the read-only cache: the control for how much of the
// constant-bank gather, rather than the LUT idea, costs. Bitwise-equal to V2 too.
cudaError_t nvfp4_gemv_v4(const Nvfp4GemvArgs2& args, cudaStream_t stream);
cudaError_t nvfp4_gemv_v3(const Nvfp4GemvArgs2& args, cudaStream_t stream);

// The selector the decode step calls: V4. Compile-time and env-free, so a graph capture sees one kernel.
cudaError_t nvfp4_gemv_default(const Nvfp4GemvArgs2& args, cudaStream_t stream);

// Test hook: copies the constant tables out as the device sees them (16 e2m1 codes, 256 e4m3 bytes), so a
// test can pin them against the shared scalar decoders.
cudaError_t nvfp4_gemv2_copy_luts(float* e2m1_out, float* e4m3_out);

}  // namespace oblinfer::arch::qwen38::kernels
