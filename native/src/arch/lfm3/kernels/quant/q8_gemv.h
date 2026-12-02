// Q8_0 decode GEMV over the loader-normalized planes (see weights.h for the conversion):
//   W int8 [rows, cols] + block scales f16 [rows, cols / 32];  y = sum_j sc[b(j)] * W[i,j] * x[j]
// One warp per row; each lane owns one 32-element block per step (four 16-byte loads, aligned because
// rows, cols and the block stride are all multiples of 32 for every lfm3 shape). Activations are full
// precision (W8A16-style fp32 math); no input scales exist for q8_0.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ingine::arch::lfm3 {

struct Q8GemvArgs {
  const std::int8_t* w = nullptr;   // [rows, cols]
  const std::uint16_t* sc = nullptr;  // f16 [rows, cols / 32]
  const float* x = nullptr;         // [cols]
  float* y = nullptr;               // [rows]
  int rows = 0;
  int cols = 0;  // multiple of 32
};

cudaError_t q8_gemv(const Q8GemvArgs& args, cudaStream_t stream);
void q8_gemv_cpu(const Q8GemvArgs& args);  // same planes, fp32 order-free reference

} // namespace ingine::arch::lfm3
