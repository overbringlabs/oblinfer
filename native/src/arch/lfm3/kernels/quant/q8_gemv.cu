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
    const float* xb = x + b * 32;
    float xv[32];
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      xv[j] = xb[j];
      amax = fmaxf(amax, fabsf(xv[j]));
    }
    const float d32 = amax / 127.0f;  // quantizer uses f32 d...
    int q[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) q[j] = amax == 0.f ? 0 : (int)roundf(xv[j] / d32);
    // ...while the dot reads it back as f16 (make_half2 packing in quantize_q8_1):
    const float dx = __half2float(__float2half_rn(d32));
    const float dw = __half2float(*reinterpret_cast<const __half*>(&sr[b]));

    const std::int8_t* wb = wr + b * 32;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) sumi += (int)wb[j] * q[j];  // exact in int32 (|sumi| <= 32*127*127)

    acc += (dw * dx) * (float)sumi;  // llama order: (d8_0*d8_1)*(float)sumi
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
      const std::size_t base = std::size_t(r) * args.cols + b * 32;
      float amax = 0.f;
      for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(args.x[b * 32 + j]));
      const float d32 = amax / 127.0f;
      int sumi = 0;
      for (int j = 0; j < 32; ++j) {
        const int q = amax == 0.f ? 0 : (int)roundf(args.x[b * 32 + j] / d32);
        sumi += (int)args.w[base + j] * q;
      }
      const float dx = __half2float(__float2half_rn(d32));
      const float dw = __half2float(*reinterpret_cast<const __half*>(&args.sc[std::size_t(r) * (args.cols / 32) + b]));
      acc += double((dw * dx)) * double(sumi);
    }
    args.y[r] = float(acc);
  }
}

} // namespace ingine::arch::lfm3
