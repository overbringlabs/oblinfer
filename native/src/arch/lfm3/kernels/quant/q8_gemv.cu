#include "kernels/quant/q8_gemv.h"

#include <cuda_fp16.h>

namespace ingine::arch::lfm3 {
namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerBlock = kThreads / 32;

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

__global__ void q8_gemv_kernel(const std::int8_t* __restrict__ w, const std::uint16_t* __restrict__ sc,
                               const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= rows) return;

  const std::int8_t* wr = w + std::size_t(row) * cols;
  const std::uint16_t* sr = sc + std::size_t(row) * (cols / 32);

  float acc = 0.f;
  for (int b = lane; b < cols / 32; b += 32) {
    const float s = __half2float(*reinterpret_cast<const __half*>(&sr[b]));
    const int4 q0 = *reinterpret_cast<const int4*>(wr + b * 32);
    const int4 q1 = *reinterpret_cast<const int4*>(wr + b * 32 + 16);
    const std::int8_t* qb = reinterpret_cast<const std::int8_t*>(&q0);  // 16 live bytes
    const std::int8_t* qa = reinterpret_cast<const std::int8_t*>(&q1);
    const float* xv = x + b * 32;
    float p = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) p += float(qb[j]) * xv[j];
#pragma unroll
    for (int j = 0; j < 16; ++j) p += float(qa[j]) * xv[16 + j];
    acc += s * p;
  }
  acc = warp_sum(acc);
  if (lane == 0) y[row] = acc;
}

} // namespace

cudaError_t q8_gemv(const Q8GemvArgs& args, cudaStream_t stream) {
  if (!args.w || !args.sc || !args.x || !args.y || args.rows <= 0 || args.cols <= 0 || args.cols % 32) {
    return cudaErrorInvalidValue;
  }
  const int blocks = (args.rows + kRowsPerBlock - 1) / kRowsPerBlock;
  q8_gemv_kernel<<<blocks, kThreads, 0, stream>>>(args.w, args.sc, args.x, args.y, args.rows, args.cols);
  return cudaGetLastError();
}

void q8_gemv_cpu(const Q8GemvArgs& args) {
  for (int r = 0; r < args.rows; ++r) {
    double acc = 0.0;
    for (int b = 0; b < args.cols / 32; ++b) {
      const float s = __half2float(*reinterpret_cast<const __half*>(&args.sc[std::size_t(r) * (args.cols / 32) + b]));
      double p = 0.0;
      for (int j = 0; j < 32; ++j)
        p += double(args.w[std::size_t(r) * args.cols + b * 32 + j]) * double(args.x[b * 32 + j]);
      acc += double(s) * p;
    }
    args.y[r] = float(acc);
  }
}

} // namespace ingine::arch::lfm3
