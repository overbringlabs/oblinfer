#include "kernels/mamba/mamba.h"

#include <cuda_bf16.h>

namespace oblinfer::arch::nemotron_h::kernels {
namespace {

__device__ __forceinline__ float decode_fp8(std::uint8_t code) {
  const int exp = (code >> 3) & 0xF;
  const int mant = code & 0x7;
  if (exp == 0xF && mant == 0x7) return 0.0f;
  float value;
  if (exp == 0) value = std::ldexp(float(mant), -9);
  else value = std::ldexp(1.0f + float(mant) / 8.0f, exp - 7);
  return (code & 0x80) ? -value : value;
}

__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// One warp per output row, lanes stride over the input columns. Weights are e4m3 at the checkpoint's tensor scale.
__global__ void fp8_gemv_kernel(const std::uint8_t* __restrict__ w, const float* __restrict__ scale,
                                const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y * 4 + (threadIdx.x >> 5);
  if (row >= rows) return;
  const std::uint8_t* wr = w + size_t(row) * cols;
  float sum = 0.0f;
  for (int c = lane; c < cols; c += 32) sum += decode_fp8(wr[c]) * x[c];
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
  if (lane == 0) y[row] = sum * *scale;
}

// Causal conv1d over the conv projection, with the history row 0 oldest. Writes the fresh conv output and rolls
// the history forward by one token. One thread per channel; reads and writes of a channel are ordered in the thread.
__global__ void conv_kernel(const float* __restrict__ proj, const __nv_bfloat16* __restrict__ weight,
                            const __nv_bfloat16* __restrict__ bias, float* __restrict__ history,
                            float* __restrict__ out, int conv_dim, int inner, int conv_k) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= conv_dim) return;
  const float input = proj[inner + i];
  float sum = __bfloat162float(bias[i]);
  for (int k = 0; k < conv_k; ++k)
    sum += __bfloat162float(weight[size_t(i) * conv_k + k]) *
           (k == conv_k - 1 ? input : history[size_t(k) * conv_dim + i]);
  // The reference applies mamba_hidden_act (silu) to the whole conv output, so x, B and C are all activated.
  out[i] = sum / (1.0f + expf(-sum));
  for (int k = 0; k < conv_k - 2; ++k) history[size_t(k) * conv_dim + i] = history[size_t(k + 1) * conv_dim + i];
  history[size_t(conv_k - 2) * conv_dim + i] = input;
}

// Selective SSM recurrence. One block per head, one thread per value dim; the state rows are walked serially so
// no cross-thread reduction is needed. B/C are group-shared and come from the tail of the conv output.
__global__ void scan_kernel(const float* __restrict__ proj, const __nv_bfloat16* __restrict__ a_log,
                            const __nv_bfloat16* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ d,
                            const float* __restrict__ conv_out, float* __restrict__ ssm, float* __restrict__ y,
                            int proj_rows, MambaShape s) {
  const int h = blockIdx.y * s.heads + blockIdx.x;
  const int ddim = threadIdx.x;
  if (ddim >= s.head_dim) return;
  const int heads_per_group = s.heads / s.groups;
  const int g = h / heads_per_group;
  const float a = expf(__bfloat162float(a_log[h]));
  const float dt = fmaxf(softplus(proj[proj_rows - s.heads + h] + __bfloat162float(dt_bias[h])), 1e-3f);
  const float decay = expf(-dt * a);
  const float x = conv_out[h * s.head_dim + ddim];
  const float* b = conv_out + s.inner + g * s.state;
  const float* c = b + s.groups * s.state;
  float acc = __bfloat162float(d[h]) * x;
  for (int i = 0; i < s.state; ++i) {
    const std::size_t idx = (size_t(h) * s.state + i) * s.head_dim + ddim;
    const float val = ssm[idx] * decay + dt * b[i] * x;
    ssm[idx] = val;
    acc += val * c[i];
  }
  const float z = proj[h * s.head_dim + ddim];
  y[h * s.head_dim + ddim] = acc * (z / (1.0f + expf(-z)));
}

// SiLU gate already applied by scan_kernel: this pass is RMSNorm over the shape's 512-wide groups.
__global__ void norm_kernel(const float* __restrict__ y, const __nv_bfloat16* __restrict__ weight,
                            float* __restrict__ out, int inner) {
  const int base = blockIdx.y * 512;
  const int tid = threadIdx.x;
  __shared__ float sumsq[512];
  const int i = base + tid;
  sumsq[tid] = i < inner ? y[i] * y[i] : 0.0f;
  __syncthreads();
  for (int off = 256; off > 0; off >>= 1) {
    if (tid < off) sumsq[tid] += sumsq[tid + off];
    __syncthreads();
  }
  const float scale = rsqrtf(sumsq[0] / 512.0f + 1e-5f);
  if (i < inner) out[i] = y[i] * scale * __bfloat162float(weight[i]);
}

void run_token(const MambaCommon& a, const float* input, float* out, float* proj, float* conv_out, float* y,
               float* normed, cudaStream_t stream) {
  const MambaShape s = a.shape;
  const int rows = s.proj_rows();
  fp8_gemv_kernel<<<dim3(1, (rows + 3) / 4), 128, 0, stream>>>(
      static_cast<const std::uint8_t*>(a.in_proj), static_cast<const float*>(a.in_scale), input, proj, rows,
      s.hidden);
  conv_kernel<<<(s.conv_dim + 255) / 256, 256, 0, stream>>>(
      proj, static_cast<const __nv_bfloat16*>(a.conv_w), static_cast<const __nv_bfloat16*>(a.conv_b),
      static_cast<float*>(a.state.conv), conv_out, s.conv_dim, s.inner, s.conv_k);
  scan_kernel<<<dim3(s.heads, a.batch), 64, 0, stream>>>(
      proj, static_cast<const __nv_bfloat16*>(a.a_log), static_cast<const __nv_bfloat16*>(a.dt_bias),
      static_cast<const __nv_bfloat16*>(a.d), conv_out, static_cast<float*>(a.state.ssm), y, rows, s);
  norm_kernel<<<dim3(1, s.inner / 512), 512, 0, stream>>>(y, static_cast<const __nv_bfloat16*>(a.norm_w), normed,
                                                          s.inner);
  fp8_gemv_kernel<<<dim3(1, (s.hidden + 3) / 4), 128, 0, stream>>>(
      static_cast<const std::uint8_t*>(a.out_proj), static_cast<const float*>(a.out_scale), normed, out, s.hidden,
      s.inner);
}

}  // namespace

void mamba_step(const MambaStepArgs& args, cudaStream_t stream) {
  const MambaShape s = args.shape;
  const int rows = s.proj_rows();
  float *proj = nullptr, *conv_out = nullptr, *y = nullptr, *normed = nullptr;
  cudaMallocAsync(&proj, size_t(rows) * sizeof(float), stream);
  cudaMallocAsync(&conv_out, size_t(s.conv_dim) * sizeof(float), stream);
  cudaMallocAsync(&y, size_t(s.inner) * sizeof(float), stream);
  cudaMallocAsync(&normed, size_t(s.inner) * sizeof(float), stream);
  for (int b = 0; b < args.batch; ++b) {
    // The scan and conv kernels take one batch row at a time; the state buffers are per batch.
    MambaCommon one = args;
    one.batch = 1;
    one.input = static_cast<const float*>(args.input) + size_t(b) * s.hidden;
    one.state.conv = static_cast<float*>(args.state.conv) + size_t(b) * (s.conv_k - 1) * s.conv_dim;
    one.state.ssm = static_cast<float*>(args.state.ssm) + size_t(b) * s.heads * s.state * s.head_dim;
    run_token(one, static_cast<const float*>(one.input), static_cast<float*>(args.out) + size_t(b) * s.hidden, proj,
              conv_out, y, normed, stream);
  }
  cudaFreeAsync(proj, stream);
  cudaFreeAsync(conv_out, stream);
  cudaFreeAsync(y, stream);
  cudaFreeAsync(normed, stream);
}

void mamba_prefill(const MambaPrefillArgs& args, cudaStream_t stream) {
  if (args.tokens <= 0) return;
  const MambaShape s = args.shape;
  const int rows = s.proj_rows();
  const int n = args.tokens;
  float *proj = nullptr, *conv_out = nullptr, *y = nullptr, *normed = nullptr;
  cudaMallocAsync(&proj, size_t(n) * rows * sizeof(float), stream);
  cudaMallocAsync(&conv_out, size_t(n) * s.conv_dim * sizeof(float), stream);
  cudaMallocAsync(&y, size_t(n) * s.inner * sizeof(float), stream);
  cudaMallocAsync(&normed, size_t(n) * s.inner * sizeof(float), stream);
  // shortcut: tokens are advanced one at a time even inside a chunk, so the recurrence is correct but a 128-token
  // chunk pays 128 launches; upgrade to a fused chunked scan when prefill speed is measured against llama.cpp.
  MambaCommon one = args;
  one.batch = 1;
  for (int t = 0; t < n; ++t) {
    one.input = static_cast<const float*>(args.tokens_in) + size_t(t) * s.hidden;
    run_token(one, static_cast<const float*>(one.input), static_cast<float*>(args.out) + size_t(t) * s.hidden,
              proj + size_t(t) * rows, conv_out + size_t(t) * s.conv_dim, y + size_t(t) * s.inner,
              normed + size_t(t) * s.inner, stream);
  }
  cudaFreeAsync(proj, stream);
  cudaFreeAsync(conv_out, stream);
  cudaFreeAsync(y, stream);
  cudaFreeAsync(normed, stream);
}

}  // namespace oblinfer::arch::nemotron_h::kernels
