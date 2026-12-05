#include "kernels/moe/router.h"

#include <cuda_runtime.h>

namespace oblinfer::arch::nemotron_h::kernels {
namespace {

constexpr int kMaxExperts = 512;
constexpr float kMinNorm = 6.103515625e-5f;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// One warp per expert row, x staged once per block: the gate is [experts, hidden] F32, so a warp-per-row dot
// with the token row in shared memory is the same shape the quant GEMV uses. The previous version ran the whole
// 128 x 2688 dot product from one block (a single SM, one thread per expert) per token - 168 us on the pair.
__global__ void gate_scores_kernel(const float* __restrict__ gate, const float* __restrict__ x, int experts,
                                   int hidden, int tokens, float* __restrict__ scores) {
  extern __shared__ float xs[];
  const int t = blockIdx.y;
  const float* xt = x + size_t(t) * hidden;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) xs[i] = xt[i];
  __syncthreads();
  const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (row >= experts) return;
  const int lane = threadIdx.x & 31;
  const float* g = gate + size_t(row) * hidden;
  float acc = 0.0f;
  for (int i = lane; i < hidden; i += 32) acc += g[i] * xs[i];
  acc = warp_sum(acc);
  if (lane == 0) scores[size_t(t) * experts + row] = 1.0f / (1.0f + expf(-acc));
}

// One warp per token. Lane 0 walks the scores in ascending expert order, so a tie still resolves to the lower
// index exactly as the previous router did.
__global__ void topk_kernel(const float* __restrict__ scores, const float* __restrict__ bias, int experts,
                            int top_k, int tokens, int* __restrict__ ids, float* __restrict__ weights) {
  __shared__ float biased[kWarps][kMaxExperts];
  const int t = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (t >= tokens) return;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float* s = biased[warp];
  const float* in = scores + size_t(t) * experts;
  for (int e = lane; e < experts; e += 32) s[e] = in[e] + bias[e];
  __syncwarp();
  if (lane != 0) return;
  int* id = ids + size_t(t) * top_k;
  float* w = weights + size_t(t) * top_k;
  float sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    int best = -1;
    for (int e = 0; e < experts; ++e) {
      bool taken = false;
      for (int j = 0; j < k && !taken; ++j) taken = id[j] == e;
      if (taken) continue;
      if (best < 0 || s[e] > s[best]) best = e;
    }
    id[k] = best;
    w[k] = s[best] - bias[best];  // s holds score + bias; the routing weight is the raw sigmoid
    sum += w[k];
  }
  const float norm = sum > kMinNorm ? sum : kMinNorm;
  for (int k = 0; k < top_k; ++k) w[k] /= norm;
}

}  // namespace

void route_moe(const void* gate, const void* bias, const void* x, int tokens, int hidden,
               const MoeBlockConfig& cfg, int* ids, float* weights, cudaStream_t stream, float* scores) {
  if (cfg.experts > kMaxExperts) return;  // the call sites never exceed this; keep the buffer fixed
  // A caller that passes no scratch gets a plain cudaMalloc: the kernel tests call this on the legacy default
  // stream, where cudaMallocAsync is unsupported and failed silently into an unwritten ids/weights pair.
  const bool owned = scores == nullptr;
  if (owned && cudaMalloc(&scores, size_t(tokens) * cfg.experts * sizeof(float)) != cudaSuccess) return;
  gate_scores_kernel<<<dim3((cfg.experts + kWarps - 1) / kWarps, tokens), kThreads, size_t(hidden) * sizeof(float),
                       stream>>>(static_cast<const float*>(gate), static_cast<const float*>(x), cfg.experts,
                                 hidden, tokens, scores);
  topk_kernel<<<(tokens + kWarps - 1) / kWarps, kThreads, 0, stream>>>(
      scores, static_cast<const float*>(bias), cfg.experts, cfg.top_k, tokens, ids, weights);
  if (owned) cudaFree(scores);
}

}  // namespace oblinfer::arch::nemotron_h::kernels
