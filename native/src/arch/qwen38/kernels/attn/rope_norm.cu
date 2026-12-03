#include "arch/qwen38/kernels/attn/rope_norm.h"

#include <cmath>
#include <cstddef>

namespace oblinfer::arch::qwen38::kernels {
namespace {

constexpr int kThreads = NORM_HEAD_DIM;
constexpr int kWarps = kThreads / 32;
constexpr int kPairs = ROTARY_DIM / 2;  // rotate_half pairs (i, i + ROTARY_DIM / 2)

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// One block per head; blocks 0..NORM_HEADS-1 are q, the rest are k.
__global__ __launch_bounds__(kThreads) void norm_rope_kernel(NormRopeArgs args) {
  const int h = blockIdx.x;
  const bool is_q = h < args.q_heads;
  float* x = is_q ? args.q + std::size_t(h) * NORM_HEAD_DIM : args.k + std::size_t(h - args.q_heads) * NORM_HEAD_DIM;
  const float* weight = is_q ? args.q_weight : args.k_weight;
  const int d = threadIdx.x;

  __shared__ float warp_sums[kWarps];
  __shared__ float inv;

  const float v = x[d];
  float sum = warp_sum(v * v);
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) total += warp_sums[w];
    inv = rsqrtf(total / float(NORM_HEAD_DIM) + args.eps);
  }
  __syncthreads();
  x[d] = v * inv * weight[d];
  __syncthreads();

  // rotate_half on the leading ROTARY_DIM: pair (i, i + ROTARY_DIM / 2).
  if (d < kPairs) {
    const float angle = float(args.pos) * powf(ROTARY_THETA, -2.0f * float(d) / float(ROTARY_DIM));
    const float c = cosf(angle), s = sinf(angle);
    const float x0 = x[d];
    const float x1 = x[d + kPairs];
    x[d] = x0 * c - x1 * s;
    x[d + kPairs] = x0 * s + x1 * c;
  }
}

__global__ void split_q_gate_kernel(SplitQGateArgs args) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = args.heads * args.head_dim;
  if (i >= n) return;
  const int h = i / args.head_dim;
  const int d = i % args.head_dim;
  const int stride = 2 * args.head_dim;
  args.q[i] = args.qgate[h * stride + d];
  args.gate[i] = args.qgate[h * stride + args.head_dim + d];
}

__global__ void output_gate_kernel(OutputGateArgs args) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= args.count) return;
  args.x[i] *= 1.0f / (1.0f + __expf(-args.gate[i]));
}


}  // namespace

cudaError_t qk_norm_rope(NormRopeArgs args, cudaStream_t stream) {
  if (!args.q || !args.k || !args.q_weight || !args.k_weight) return cudaErrorInvalidValue;
  if (args.q_heads < 0 || args.kv_heads < 0 || (args.q_heads + args.kv_heads) <= 0) return cudaErrorInvalidValue;
  norm_rope_kernel<<<args.q_heads + args.kv_heads, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

void qk_norm_rope_cpu(NormRopeArgs args) {
  auto norm = [](float* x, const float* weight, float eps) {
    double sum = 0.0;
    for (int d = 0; d < NORM_HEAD_DIM; ++d) sum += double(x[d]) * double(x[d]);
    const double inv = 1.0 / std::sqrt(sum / double(NORM_HEAD_DIM) + double(eps));
    for (int d = 0; d < NORM_HEAD_DIM; ++d) x[d] = float(double(x[d]) * inv * double(weight[d]));
  };
  auto rope = [](float* x, int pos) {
    for (int i = 0; i < kPairs; ++i) {
      const double angle = double(pos) * std::pow(double(ROTARY_THETA), -2.0 * double(i) / double(ROTARY_DIM));
      const double c = std::cos(angle), s = std::sin(angle);
      const double x0 = x[i], x1 = x[i + kPairs];
      x[i] = float(x0 * c - x1 * s);
      x[i + kPairs] = float(x0 * s + x1 * c);
    }
  };

  for (int h = 0; h < NORM_HEADS; ++h) {
    float* x = args.q + std::size_t(h) * NORM_HEAD_DIM;
    norm(x, args.q_weight, args.eps);
    rope(x, args.pos);
  }
  for (int h = 0; h < NORM_KV_HEADS; ++h) {
    float* x = args.k + std::size_t(h) * NORM_HEAD_DIM;
    norm(x, args.k_weight, args.eps);
    rope(x, args.pos);
  }
}

cudaError_t split_q_gate(const SplitQGateArgs& args, cudaStream_t stream) {
  if (!args.qgate || !args.q || !args.gate || args.heads <= 0 || args.head_dim <= 0) {
    return cudaErrorInvalidValue;
  }
  const int n = args.heads * args.head_dim;
  split_q_gate_kernel<<<(n + 255) / 256, 256, 0, stream>>>(args);
  return cudaGetLastError();
}

void split_q_gate_cpu(const SplitQGateArgs& args) {
  for (int h = 0; h < args.heads; ++h) {
    for (int d = 0; d < args.head_dim; ++d) {
      const int stride = 2 * args.head_dim;
      args.q[h * args.head_dim + d] = args.qgate[h * stride + d];
      args.gate[h * args.head_dim + d] = args.qgate[h * stride + args.head_dim + d];
    }
  }
}

cudaError_t output_gate(OutputGateArgs args, cudaStream_t stream) {
  if (!args.x || !args.gate || args.count <= 0) return cudaErrorInvalidValue;
  const int blocks = (args.count + 255) / 256;
  output_gate_kernel<<<blocks, 256, 0, stream>>>(args);
  return cudaGetLastError();
}

void output_gate_cpu(OutputGateArgs args) {
  for (int i = 0; i < args.count; ++i) {
    args.x[i] = float(double(args.x[i]) / (1.0 + std::exp(-double(args.gate[i]))));
  }
}

namespace {

__global__ void silu_mul_kernel(float* out, const float* g, const float* u, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = g[i];
  out[i] = (v / (1.0f + __expf(-v))) * u[i];
}

__global__ void axpy_kernel(float* y, const float* x, float a, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  y[i] += a * x[i];
}

}  // namespace

cudaError_t silu_mul(float* out, const float* g, const float* u, int n, cudaStream_t stream) {
  if (!out || !g || !u || n <= 0) return cudaErrorInvalidValue;
  silu_mul_kernel<<<(n + 255) / 256, 256, 0, stream>>>(out, g, u, n);
  return cudaGetLastError();
}

cudaError_t axpy(float* y, const float* x, float a, int n, cudaStream_t stream) {
  if (!y || !x || n <= 0) return cudaErrorInvalidValue;
  axpy_kernel<<<(n + 255) / 256, 256, 0, stream>>>(y, x, a, n);
  return cudaGetLastError();
}

namespace {

__global__ __launch_bounds__(256) void split_q_gate_rows_kernel(const float* __restrict__ qgate,
                                                                float* __restrict__ q, float* __restrict__ gate,
                                                                int n, int heads, int head_dim, int qgate_stride) {
  const int per_row = heads * head_dim;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n * per_row) return;
  const int t = i / per_row;
  const int j = i - t * per_row;
  const int h = j / head_dim;
  const int d = j - h * head_dim;
  const float* src = qgate + std::size_t(t) * qgate_stride + std::size_t(h) * (2 * head_dim);
  q[std::size_t(t) * per_row + j] = src[d];
  gate[std::size_t(t) * per_row + j] = src[head_dim + d];
}

__global__ __launch_bounds__(256) void output_gate_rows_kernel(float* __restrict__ x, const float* __restrict__ gate,
                                                               int n, int count, int x_stride, int gate_stride) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n * count) return;
  const int t = i / count;
  const int j = i - t * count;
  const float g = gate[std::size_t(t) * gate_stride + j];
  x[std::size_t(t) * x_stride + j] *= 1.0f / (1.0f + __expf(-g));
}

__global__ __launch_bounds__(256) void silu_mul_rows_kernel(float* __restrict__ out, const float* __restrict__ gateup,
                                                            int n, int half_inter, int out_stride, int out_col_off,
                                                            int gu_stride) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n * half_inter) return;
  const int t = i / half_inter;
  const int j = i - t * half_inter;
  const float* gu = gateup + std::size_t(t) * gu_stride;
  const float v = gu[j];
  out[std::size_t(t) * out_stride + out_col_off + j] = (v / (1.0f + __expf(-v))) * gu[half_inter + j];
}

}  // namespace

cudaError_t split_q_gate_rows(const float* qgate, float* q, float* gate, int n, int heads, int head_dim,
                              int qgate_stride, cudaStream_t stream) {
  if (!qgate || !q || !gate || n <= 0 || heads <= 0 || head_dim <= 0) return cudaErrorInvalidValue;
  const int total = n * heads * head_dim;
  split_q_gate_rows_kernel<<<(total + 255) / 256, 256, 0, stream>>>(qgate, q, gate, n, heads, head_dim, qgate_stride);
  return cudaGetLastError();
}

cudaError_t output_gate_rows(float* x, const float* gate, int n, int count, int x_stride, int gate_stride,
                             cudaStream_t stream) {
  if (!x || !gate || n <= 0 || count <= 0) return cudaErrorInvalidValue;
  const int total = n * count;
  output_gate_rows_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x, gate, n, count, x_stride, gate_stride);
  return cudaGetLastError();
}

cudaError_t silu_mul_rows(float* out, const float* gateup, int n, int half_inter, int out_stride, int out_col_off,
                          int gu_stride, cudaStream_t stream) {
  if (!out || !gateup || n <= 0 || half_inter <= 0) return cudaErrorInvalidValue;
  const int total = n * half_inter;
  silu_mul_rows_kernel<<<(total + 255) / 256, 256, 0, stream>>>(out, gateup, n, half_inter, out_stride, out_col_off,
                                                                gu_stride);
  return cudaGetLastError();
}

}  // namespace oblinfer::arch::qwen38::kernels
