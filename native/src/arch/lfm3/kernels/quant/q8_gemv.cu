#include "kernels/quant/q8_gemv.h"

#include <cuda_fp16.h>

#include <cstdlib>
#include <cstring>

namespace ingine::arch::lfm3 {
namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerBlock = kThreads / 32;
constexpr int kW4Warps = 4;

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// One q8_1 block of 32 activations: q packed as 8 int32 words, dx = f32(f16(amax/127)).
__device__ __forceinline__ void quant_x_block(const float* __restrict__ x32, int q[8], float& dx) {
  const float4* x4 = reinterpret_cast<const float4*>(x32);
  float xv[32];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float4 v = x4[i];
    xv[4 * i + 0] = v.x;
    xv[4 * i + 1] = v.y;
    xv[4 * i + 2] = v.z;
    xv[4 * i + 3] = v.w;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
  const float d32 = amax / 127.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int q0 = amax == 0.f ? 0 : (int)roundf(xv[4 * i + 0] / d32);
    const int q1 = amax == 0.f ? 0 : (int)roundf(xv[4 * i + 1] / d32);
    const int q2 = amax == 0.f ? 0 : (int)roundf(xv[4 * i + 2] / d32);
    const int q3 = amax == 0.f ? 0 : (int)roundf(xv[4 * i + 3] / d32);
    q[i] = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
  }
  dx = __half2float(__float2half_rn(d32));
}

__device__ __forceinline__ float dot_q8_block(const int* __restrict__ wb, const int q[8], float dw,
                                              float dx) {
  int sumi = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) sumi = __dp4a(wb[i], q[i], sumi);
  return (dw * dx) * (float)sumi;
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
    int q[8];
    float dx;
    quant_x_block(x + b * 32, q, dx);
    const float dw = __half2float(*reinterpret_cast<const __half*>(&sr[b]));
    acc += dot_q8_block(reinterpret_cast<const int*>(wr + b * 32), q, dw, dx);
  }
  acc = warp_sum(acc);
  if (lane == 0) y[row] = acc;
}

// 4 warps cooperate on one row (llama GENERIC mmvq occupancy). K-loop strided by 128 blocks.
__global__ void q8_gemv_kernel_w4(const std::int8_t* __restrict__ w, const std::uint16_t* __restrict__ sc,
                                  const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int row = blockIdx.x;
  if (row >= rows) return;

  const std::int8_t* wr = w + std::size_t(row) * cols;
  const std::uint16_t* sr = sc + std::size_t(row) * (cols / 32);

  float acc = 0.f;
  for (int b = warp * 32 + lane; b < cols / 32; b += 32 * kW4Warps) {
    int q[8];
    float dx;
    quant_x_block(x + b * 32, q, dx);
    const float dw = __half2float(*reinterpret_cast<const __half*>(&sr[b]));
    acc += dot_q8_block(reinterpret_cast<const int*>(wr + b * 32), q, dw, dx);
  }
  acc = warp_sum(acc);
  __shared__ float wsum[kW4Warps];
  if (lane == 0) wsum[warp] = acc;
  __syncthreads();
  if (warp == 0 && lane == 0) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < kW4Warps; ++i) s += wsum[i];
    y[row] = s;
  }
}

// Quantize x once into smem; 8 rows/block then dp4a against that. Same 256-thread occupancy as baseline.
__global__ void q8_gemv_kernel_qonce(const std::int8_t* __restrict__ w, const std::uint16_t* __restrict__ sc,
                                     const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
  extern __shared__ char sm[];
  int* qwords = reinterpret_cast<int*>(sm);                    // [cols/4]
  float* dxs = reinterpret_cast<float*>(qwords + cols / 4);    // [cols/32]

  const int tid = threadIdx.x;
  const int nblk = cols / 32;
  for (int b = tid; b < nblk; b += blockDim.x) {
    int q[8];
    float dx;
    quant_x_block(x + b * 32, q, dx);
#pragma unroll
    for (int i = 0; i < 8; ++i) qwords[b * 8 + i] = q[i];
    dxs[b] = dx;
  }
  __syncthreads();

  const int lane = tid & 31;
  const int row = blockIdx.x * kRowsPerBlock + (tid >> 5);
  if (row >= rows) return;

  const std::int8_t* wr = w + std::size_t(row) * cols;
  const std::uint16_t* sr = sc + std::size_t(row) * nblk;

  float acc = 0.f;
  for (int b = lane; b < nblk; b += 32) {
    int q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = qwords[b * 8 + i];
    const float dw = __half2float(*reinterpret_cast<const __half*>(&sr[b]));
    acc += dot_q8_block(reinterpret_cast<const int*>(wr + b * 32), q, dw, dxs[b]);
  }
  acc = warp_sum(acc);
  if (lane == 0) y[row] = acc;
}

int gemv_mode() {
  const char* e = std::getenv("LFM3_Q8_GEMV_MODE");
  // qonce won the 2026-12-03 cold-stream A/B (353 vs 262 GB/s on 250 MB; e2e 121 vs 93 tok/s).
  if (!e || !e[0] || std::strcmp(e, "qonce") == 0) return 2;
  if (std::strcmp(e, "baseline") == 0) return 0;
  if (std::strcmp(e, "w4") == 0) return 1;
  return 2;
}

}  // namespace

cudaError_t q8_gemv(const Q8GemvArgs& args, cudaStream_t stream) {
  if (!args.w || !args.sc || !args.x || !args.y || args.rows <= 0 || args.cols <= 0 || args.cols % 32) {
    return cudaErrorInvalidValue;
  }
  const int mode = gemv_mode();
  if (mode == 1) {
    dim3 block(32, kW4Warps);
    q8_gemv_kernel_w4<<<args.rows, block, 0, stream>>>(args.w, args.sc, args.x, args.y, args.rows,
                                                       args.cols);
  } else if (mode == 2) {
    const int nblk = args.cols / 32;
    const std::size_t smem = std::size_t(args.cols) + std::size_t(nblk) * sizeof(float);
    const int blocks = (args.rows + kRowsPerBlock - 1) / kRowsPerBlock;
    q8_gemv_kernel_qonce<<<blocks, kThreads, smem, stream>>>(args.w, args.sc, args.x, args.y, args.rows,
                                                             args.cols);
  } else {
    const int blocks = (args.rows + kRowsPerBlock - 1) / kRowsPerBlock;
    q8_gemv_kernel<<<blocks, kThreads, 0, stream>>>(args.w, args.sc, args.x, args.y, args.rows, args.cols);
  }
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

}  // namespace ingine::arch::lfm3
