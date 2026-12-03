#include "kernels/shortconv.h"

#include "arch/lfm3/model/model_data.h"

namespace oblinfer::arch::lfm3 {
namespace {

constexpr int kThreads = 256;
constexpr int kGrid = HIDDEN / kThreads;  // 8 blocks, one channel per thread

// window taps 0..5 from state (old->new), tap 6 from this token's v
__global__ void shortconv_decode_kernel(const float* __restrict__ z, const float* __restrict__ w,
                                        float* __restrict__ state, float* __restrict__ y) {
  const int e = blockIdx.x * kThreads + threadIdx.x;
  const float b = z[e];
  const float c = z[HIDDEN + e];
  const float v = b * z[2 * HIDDEN + e];

  float* st = state + std::size_t(e) * 6;
  const float* we = w + std::size_t(e) * 7;
  float sum = we[6] * v;
#pragma unroll
  for (int j = 0; j < 6; ++j) sum += we[j] * st[j];

  // shift-left append: st[0..4] = st[1..5], st[5] = v  (6 floats, overlapping copy)
  float s[6];
#pragma unroll
  for (int j = 0; j < 6; ++j) s[j] = st[j];
#pragma unroll
  for (int j = 0; j < 5; ++j) st[j] = s[j + 1];
  st[5] = v;

  y[e] = c * sum;
}

__global__ void shortconv_chunk_kernel(const float* __restrict__ z, const float* __restrict__ w,
                                       float* __restrict__ state, float* __restrict__ y, int tokens) {
  const int e = blockIdx.x * kThreads + threadIdx.x;
  float s[6];
#pragma unroll
  for (int j = 0; j < 6; ++j) s[j] = state[std::size_t(e) * 6 + j];

  const float* we = w + std::size_t(e) * 7;
  for (int t = 0; t < tokens; ++t) {
    const float* zt = z + std::size_t(t) * 3 * HIDDEN;
    const float v = zt[e] * zt[2 * HIDDEN + e];
    float sum = we[6] * v;
#pragma unroll
    for (int j = 0; j < 6; ++j) sum += we[j] * s[j];
    y[std::size_t(t) * HIDDEN + e] = zt[HIDDEN + e] * sum;
#pragma unroll
    for (int j = 0; j < 5; ++j) s[j] = s[j + 1];
    s[5] = v;
  }
#pragma unroll
  for (int j = 0; j < 6; ++j) state[std::size_t(e) * 6 + j] = s[j];
}

} // namespace

cudaError_t shortconv_decode(const float* z, const float* conv_w, float* state, float* y,
                             cudaStream_t stream) {
  shortconv_decode_kernel<<<kGrid, kThreads, 0, stream>>>(z, conv_w, state, y);
  return cudaGetLastError();
}

cudaError_t shortconv_chunk(const float* z, const float* conv_w, float* state, float* y, int tokens,
                            cudaStream_t stream) {
  if (tokens <= 0) return cudaErrorInvalidValue;
  shortconv_chunk_kernel<<<kGrid, kThreads, 0, stream>>>(z, conv_w, state, y, tokens);
  return cudaGetLastError();
}

} // namespace oblinfer::arch::lfm3
