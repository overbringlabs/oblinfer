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

  // Vectorized single-pass form: x as 8 float4 into registers (amax + q in place), weights as
  // 8 int32 words via dp4a. Measured (gemv-perf probe, 2026-12-02): 238-271 GB/s; a two-pass
  // reload variant with __ldcs dropped to 173-218 GB/s and was reverted (probe decides).
  float acc = 0.f;
  for (int b = lane; b < cols / 32; b += 32) {
    const float4* x4 = reinterpret_cast<const float4*>(x + b * 32);
    float xv[32];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 v = x4[i];
      xv[4 * i + 0] = v.x; xv[4 * i + 1] = v.y; xv[4 * i + 2] = v.z; xv[4 * i + 3] = v.w;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    const float d32 = amax / 127.0f;  // quantizer uses f32 d (divide for roundf-bit-parity
    int q[8];                         // with llama's quantize_q8_1)...
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q0 = amax == 0.f ? 0 : (int)roundf(xv[4 * i + 0] / d32);
      const int q1 = amax == 0.f ? 0 : (int)roundf(xv[4 * i + 1] / d32);
      const int q2 = amax == 0.f ? 0 : (int)roundf(xv[4 * i + 2] / d32);
      const int q3 = amax == 0.f ? 0 : (int)roundf(xv[4 * i + 3] / d32);
      q[i] = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
    }
    const float dx = __half2float(__float2half_rn(d32));  // ...the dot reads d back as f16
    const float dw = __half2float(*reinterpret_cast<const __half*>(&sr[b]));

    const int* wb = reinterpret_cast<const int*>(wr + b * 32);  // word j = elements 4j..4j+3
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sumi = __dp4a(wb[i], q[i], sumi);  // exact: |sumi| <= 32*127*127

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
