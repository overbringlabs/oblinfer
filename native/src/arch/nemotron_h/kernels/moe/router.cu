#include "kernels/moe/router.h"

#include <cuda_runtime.h>

namespace oblinfer::arch::nemotron_h::kernels {
namespace {

constexpr int kMaxExperts = 512;
constexpr float kMinNorm = 6.103515625e-5f;

__global__ void route_kernel(const float* __restrict__ gate, const float* __restrict__ bias,
                             const float* __restrict__ x, int experts, int hidden, int top_k, int* __restrict__ ids,
                             float* __restrict__ weights) {
  __shared__ float scores[kMaxExperts];
  __shared__ float biased[kMaxExperts];
  __shared__ bool chosen[kMaxExperts];
  for (int e = threadIdx.x; e < kMaxExperts; e += blockDim.x) {
    chosen[e] = false;
    if (e < experts) {
      float sum = 0.0f;
      for (int i = 0; i < hidden; ++i) sum += gate[size_t(e) * hidden + i] * x[i];
      scores[e] = 1.0f / (1.0f + expf(-sum));
      biased[e] = scores[e] + bias[e];
    }
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  float sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    int best = -1;
    for (int i = 0; i < experts; ++i) {
      if (chosen[i]) continue;
      if (best < 0 || biased[i] > biased[best]) best = i;
    }
    chosen[best] = true;
    ids[k] = best;
    weights[k] = scores[best];
    sum += scores[best];
  }
  const float norm = sum > kMinNorm ? sum : kMinNorm;
  for (int k = 0; k < top_k; ++k) weights[k] /= norm;
}

}  // namespace

void route_moe(const void* gate, const void* bias, const void* x, int tokens, int hidden,
               const MoeBlockConfig& cfg, int* ids, float* weights, cudaStream_t stream) {
  for (int t = 0; t < tokens; ++t)
    route_kernel<<<1, 256, 0, stream>>>(static_cast<const float*>(gate), static_cast<const float*>(bias),
                                        static_cast<const float*>(x) + size_t(t) * hidden, cfg.experts, hidden,
                                        cfg.top_k, ids + size_t(t) * cfg.top_k,
                                        weights + size_t(t) * cfg.top_k);
}

}  // namespace oblinfer::arch::nemotron_h::kernels
