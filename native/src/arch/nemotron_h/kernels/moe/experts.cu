#include "kernels/moe/experts.h"

#include "kernels/quant/gemv.h"

#include <cuda_runtime.h>

#include <vector>

namespace oblinfer::arch::nemotron_h::kernels {
namespace {

__global__ void relu2_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = fmaxf(x[i], 0.0f);
    y[i] = v * v;
  }
}

__global__ void axpy_kernel(float* __restrict__ out, const float* __restrict__ part, float w, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] += w * part[i];
}

void gemv(const PackedWeights& p, int rows, int cols, const float* x, float* y, cudaStream_t stream) {
  oblinfer::kernels::quant::Nvfp4GemvArgs a;
  a.w = static_cast<const std::uint8_t*>(p.w);
  a.scales = static_cast<const std::uint8_t*>(p.scales);
  a.scale = p.scale;
  a.x = x;
  a.y = y;
  a.rows = rows;
  a.cols = cols;
  oblinfer::kernels::quant::nvfp4_gemv(a, stream);
}

void relu2(const float* x, float* y, int n, cudaStream_t stream) {
  relu2_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, y, n);
}

void axpy(float* out, const float* part, float w, int n, cudaStream_t stream) {
  axpy_kernel<<<(n + 255) / 256, 256, 0, stream>>>(out, part, w, n);
}

}  // namespace

void moe_step(const MoeStepArgs& args, cudaStream_t stream) {
  // shortcut: selected ids/weights are copied to the host once per step; fuse the dispatch into a device kernel
  // before measuring MoE decode speed against llama.cpp.
  std::vector<int> host_ids(size_t(args.tokens) * args.cfg.top_k);
  std::vector<float> host_w(size_t(args.tokens) * args.cfg.top_k);
  // route_moe ran on `stream`; a plain cudaMemcpy uses the default stream and can read stale ids.
  cudaMemcpyAsync(host_ids.data(), args.ids, host_ids.size() * sizeof(int), cudaMemcpyDeviceToHost, stream);
  cudaMemcpyAsync(host_w.data(), args.weights, host_w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);

  const int hidden = args.hidden;
  const int I = args.cfg.intermediate;
  const int S = args.cfg.shared_intermediate;
  float* up = args.scratch_up;
  float* act = args.scratch_act;
  float* down = args.scratch_down;
  const bool owned = up == nullptr;
  if (owned) {
    cudaMallocAsync(&up, size_t(S > I ? S : I) * sizeof(float), stream);
    cudaMallocAsync(&act, size_t(S > I ? S : I) * sizeof(float), stream);
    cudaMallocAsync(&down, size_t(hidden) * sizeof(float), stream);
  }
  cudaMemsetAsync(args.out, 0, size_t(args.tokens) * hidden * sizeof(float), stream);

  const auto nibble = [](const std::uint8_t* base, std::size_t bytes) { return base + bytes; };
  const auto scale_ptr = [](const std::uint8_t* base, std::size_t blocks) { return base + blocks; };
  const std::uint8_t* up_w = static_cast<const std::uint8_t*>(args.up.w);
  const std::uint8_t* up_s = static_cast<const std::uint8_t*>(args.up.scales);
  const std::uint8_t* down_w = static_cast<const std::uint8_t*>(args.down.w);
  const std::uint8_t* down_s = static_cast<const std::uint8_t*>(args.down.scales);

  for (int t = 0; t < args.tokens; ++t) {
    const float* x = static_cast<const float*>(args.x) + size_t(t) * hidden;
    float* out = static_cast<float*>(args.out) + size_t(t) * hidden;
    for (int k = 0; k < args.cfg.top_k; ++k) {
      const int e = host_ids[size_t(t) * args.cfg.top_k + k];
      const float w = host_w[size_t(t) * args.cfg.top_k + k];
      const auto eup = PackedWeights{nibble(up_w, size_t(e) * I * hidden / 2),
                                     scale_ptr(up_s, size_t(e) * I * hidden / 16), args.expert_up_scale[e]};
      const auto edown = PackedWeights{nibble(down_w, size_t(e) * hidden * I / 2),
                                       scale_ptr(down_s, size_t(e) * hidden * I / 16), args.expert_down_scale[e]};
      gemv(eup, I, hidden, x, up, stream);
      relu2(up, act, I, stream);
      gemv(edown, hidden, I, act, down, stream);
      // routed_scaling_factor multiplies the routed sum (llama: expert_weights_scale); the shared expert adds raw.
      axpy(out, down, w * args.cfg.routed_scaling, hidden, stream);
    }
    gemv(args.shared_up, S, hidden, x, up, stream);
    relu2(up, act, S, stream);
    gemv(args.shared_down, hidden, S, act, down, stream);
    axpy(out, down, 1.0f, hidden, stream);
  }
  if (owned) {
    cudaFreeAsync(up, stream);
    cudaFreeAsync(act, stream);
    cudaFreeAsync(down, stream);
  }
}

}  // namespace oblinfer::arch::nemotron_h::kernels
