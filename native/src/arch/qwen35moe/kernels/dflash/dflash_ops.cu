#include "arch/qwen35moe/kernels/dflash/dflash_ops.h"

#include <cmath>
#include <cstddef>

namespace oblinfer::arch::qwen35moe::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerBlock = kThreads / 32;

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// One warp per (output row, block position). Each position is its own grid slice, so every position streams the
// weight row again; the batched BF16 GEMV in kernels/batch is what shares that read across positions.
__global__ __launch_bounds__(kThreads) void gemv_bf16_rows_kernel(const __nv_bfloat16* w, const float* x, float* y,
                                                                int rows, int cols, int n) {
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int t = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const __nv_bfloat16* wrow = w + std::size_t(row) * cols;
  const float* xrow = x + std::size_t(t) * cols;

  float acc = 0.0f;
  for (int c = lane; c < cols; c += 32) acc += __bfloat162float(wrow[c]) * xrow[c];
  acc = warp_sum(acc);
  if (lane == 0) y[std::size_t(t) * rows + row] = acc;
}

__global__ __launch_bounds__(kThreads) void rms_norm_rows_kernel(const float* x, const float* weight, float* y,
                                                                int width, float eps) {
  __shared__ float warp_sums[kThreads / 32];
  __shared__ float inv;
  const int row = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const float* src = x + std::size_t(row) * width;
  float* dst = y + std::size_t(row) * width;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < width; i += kThreads) sum += src[i] * src[i];
  sum = warp_sum(sum);
  if (lane == 0) warp_sums[warp] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < kThreads / 32; ++w) total += warp_sums[w];
    inv = rsqrtf(total / float(width) + eps);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < width; i += kThreads) dst[i] = src[i] * inv * weight[i];
}

__global__ void embedding_rows_kernel(const __nv_bfloat16* table, const int* ids, float* x, int width) {
  const int row = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width) return;
  x[std::size_t(row) * width + i] = __bfloat162float(table[std::size_t(ids[row]) * width + i]);
}

__global__ void bf16_rows_to_f32_kernel(const __nv_bfloat16* src, float* dst, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = __bfloat162float(src[i]);
}

// One block per (row, head): thread d owns dim d of the head. The norm is a block-width reduction; the rotary
// then reads its partner dim out of shared memory, so the two dims of a pair never need to sit in one lane.
__global__ void qk_norm_rope_rows_kernel(QkNormRopeRowsArgs args) {
  const int head = blockIdx.x % args.heads;
  const int row = blockIdx.x / args.heads;
  const int d = threadIdx.x;
  const int dim = args.head_dim;
  float* base = args.x + (std::size_t(row) * args.heads + head) * dim;

  __shared__ float warp_sums[4];
  __shared__ float inv;
  __shared__ float normed[128];

  float sum = 0.0f;
  if (d < dim) sum = base[d] * base[d];
  sum = warp_sum(sum);
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < 4; ++w) total += warp_sums[w];
    inv = rsqrtf(total / float(dim) + args.eps);
  }
  __syncthreads();
  if (d < dim) normed[d] = base[d] * inv * args.weight[d];
  __syncthreads();

  if (d < dim) {
    const int half = dim / 2;
    const int pair = d < half ? d : d - half;
    const float angle = float(args.pos + row) * powf(args.theta, -2.0f * float(pair) / float(dim));
    const float c = cosf(angle), s = sinf(angle);
    const float x0 = normed[pair], x1 = normed[pair + half];
    base[d] = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
  }
}

__global__ void add_in_place_kernel(float* a, const float* b, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) a[i] += b[i];
}

__global__ void silu_mul_kernel(float* g, const float* u, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) g[i] = (g[i] / (1.0f + __expf(-g[i]))) * u[i];
}

__global__ __launch_bounds__(kThreads) void argmax_rows_kernel(const float* x, int width, int* index) {
  __shared__ float warp_values[kThreads / 32];
  __shared__ int warp_indices[kThreads / 32];
  const int row = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const float* src = x + std::size_t(row) * width;

  float best = -INFINITY;
  int best_i = 0;
  for (int i = threadIdx.x; i < width; i += kThreads) {
    if (src[i] > best) {
      best = src[i];
      best_i = i;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float other = __shfl_down_sync(0xffffffffu, best, off);
    const int other_i = __shfl_down_sync(0xffffffffu, best_i, off);
    if (other > best || (other == best && other_i < best_i)) {
      best = other;
      best_i = other_i;
    }
  }
  if (lane == 0) {
    warp_values[warp] = best;
    warp_indices[warp] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float top = warp_values[0];
    int top_i = warp_indices[0];
    for (int w = 1; w < kThreads / 32; ++w) {
      if (warp_values[w] > top || (warp_values[w] == top && warp_indices[w] < top_i)) {
        top = warp_values[w];
        top_i = warp_indices[w];
      }
    }
    index[row] = top_i;
  }
}

}  // namespace

cudaError_t gemv_bf16_rows(const __nv_bfloat16* w, const float* x, float* y, int rows, int cols, int n,
                           cudaStream_t stream) {
  if (!w || !x || !y || rows <= 0 || cols <= 0 || n <= 0) return cudaErrorInvalidValue;
  const dim3 grid((rows + kRowsPerBlock - 1) / kRowsPerBlock, n);
  gemv_bf16_rows_kernel<<<grid, kThreads, 0, stream>>>(w, x, y, rows, cols, n);
  return cudaGetLastError();
}

cudaError_t dflash_rms_norm_rows(const float* x, const float* weight, float* y, int rows, int width, float eps,
                          cudaStream_t stream) {
  if (!x || !weight || !y || rows <= 0 || width <= 0) return cudaErrorInvalidValue;
  rms_norm_rows_kernel<<<rows, kThreads, 0, stream>>>(x, weight, y, width, eps);
  return cudaGetLastError();
}

cudaError_t dflash_embedding_rows(const __nv_bfloat16* table, const int* ids, float* x, int rows, int width,
                           cudaStream_t stream) {
  if (!table || !ids || !x || rows <= 0 || width <= 0) return cudaErrorInvalidValue;
  const dim3 grid((width + kThreads - 1) / kThreads, rows);
  embedding_rows_kernel<<<grid, kThreads, 0, stream>>>(table, ids, x, width);
  return cudaGetLastError();
}

cudaError_t bf16_rows_to_f32(const __nv_bfloat16* src, float* dst, int count, cudaStream_t stream) {
  if (!src || !dst || count <= 0) return cudaErrorInvalidValue;
  bf16_rows_to_f32_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(src, dst, count);
  return cudaGetLastError();
}

cudaError_t dflash_qk_norm_rope_rows(const QkNormRopeRowsArgs& args, cudaStream_t stream) {
  if (!args.x || !args.weight || args.rows <= 0 || args.heads <= 0) return cudaErrorInvalidValue;
  if (args.head_dim <= 0 || args.head_dim > 128 || (args.head_dim % 2) != 0) return cudaErrorInvalidValue;
  qk_norm_rope_rows_kernel<<<args.rows * args.heads, 128, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t add_in_place(float* a, const float* b, int count, cudaStream_t stream) {
  if (!a || !b || count <= 0) return cudaErrorInvalidValue;
  add_in_place_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(a, b, count);
  return cudaGetLastError();
}

cudaError_t silu_mul(float* g, const float* u, int count, cudaStream_t stream) {
  if (!g || !u || count <= 0) return cudaErrorInvalidValue;
  silu_mul_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(g, u, count);
  return cudaGetLastError();
}

cudaError_t dflash_argmax_rows(const float* x, int rows, int width, int* index, cudaStream_t stream) {
  if (!x || !index || rows <= 0 || width <= 0) return cudaErrorInvalidValue;
  argmax_rows_kernel<<<rows, kThreads, 0, stream>>>(x, width, index);
  return cudaGetLastError();
}

}  // namespace oblinfer::arch::qwen35moe::kernels
