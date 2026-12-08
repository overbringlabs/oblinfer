#include "arch/qwen4/kernels/moe/router.h"

#include "arch/qwen4/kernels/common/pdl.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace oblinfer::arch::qwen4::kernels {
namespace {

// Phase 1: one warp per expert, each lane covering 64 of the 2048 columns, warp-reduced. The lane-stride
// 32 column order is the FP64-oracle contract, inherited from the qwen35moe router unchanged.
constexpr int kRouterThreads = 256;
constexpr int kExpertsPerBlock = kRouterThreads / 32;

__global__ __launch_bounds__(kRouterThreads) void router_logits_kernel(const __nv_bfloat16* w, const float* x,
                                                                      float* logits, uint32_t zero) {
  pdl::trigger();
  const int expert = blockIdx.x * kExpertsPerBlock + (threadIdx.x >> 5);
  if (expert >= ROUTER_EXPERTS) return;
  const int lane = threadIdx.x & 31;
  const __nv_bfloat16* row = w + std::size_t(expert) * ROUTER_HIDDEN;
  // The router table is the DRAM stream; put the first 8 elements per lane in flight before the
  // wait, consume them in the original order after it - bit-identical accumulation.
  float wv[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) wv[k] = __bfloat162float(row[lane + k * 32]);
  pdl::wait_fenced(zero);
  float acc = 0.0f;
  int k = 0;
  for (int i = lane; i < ROUTER_HIDDEN; i += 32, ++k)
    acc += (k < 8 ? wv[k] : __bfloat162float(row[i])) * x[i];
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) logits[expert] = acc;
}

// `a` is chosen before `b`: higher logit, then lower expert id, NaN losing to everything.
__device__ __forceinline__ bool beats(float a, int ia, float b, int ib) {
  return a > b || (a == b && ia < ib);
}

// Phase 2: rank-every-thread top-8 (the qwen35moe structure), then the WEIGHTS differ: the softmax
// denominator runs over ALL 256 logits (ascending index order, thread 0 serial - deterministic), and the
// selected probabilities are rounded to bf16 like the reference's `.to(router_logits.dtype)`. No
// renormalization over the eight: norm_topk_prob is unset in this export's config.
__global__ __launch_bounds__(ROUTER_EXPERTS) void router_select_kernel(const float* logits, int* ids,
                                                                      float* weights, uint32_t zero) {
  pdl::trigger();
  pdl::wait_fenced(zero);
  __shared__ __align__(16) float s_key[ROUTER_EXPERTS];
  __shared__ float s_pick[ROUTER_TOP_K];
  const int e = threadIdx.x;
  const float v = logits[e];
  s_key[e] = v != v ? -INFINITY : v;
  __syncthreads();

  const float k = s_key[e];
  int rank = 0;
#pragma unroll 4
  for (int b = 0; b < ROUTER_EXPERTS; b += 4) {
    const float4 q = reinterpret_cast<const float4*>(s_key)[b >> 2];
    rank += beats(q.x, b + 0, k, e) + beats(q.y, b + 1, k, e) + beats(q.z, b + 2, k, e) +
            beats(q.w, b + 3, k, e);
  }
  if (rank < ROUTER_TOP_K) {
    ids[rank] = e;
    s_pick[rank] = v;
  }
  __syncthreads();

  if (e != 0) return;
  float m = -INFINITY;
  for (int i = 0; i < ROUTER_EXPERTS; ++i) m = fmaxf(m, s_key[i]);
  float sum = 0.0f;
  for (int i = 0; i < ROUTER_EXPERTS; ++i) sum += expf(s_key[i] - m);
  // norm_topk_prob is ABSENT from the export's config, so HF's default (True) applies: the selected
  // probabilities are renormalized over the eight before rounding. (Bug #1 read "unset" as False and
  // dropped the renorm - that was the pos>0 divergence.)
  float praw[ROUTER_TOP_K];
  float psum = 0.0f;
  for (int r = 0; r < ROUTER_TOP_K; ++r) { praw[r] = expf(s_pick[r] - m) / sum; psum += praw[r]; }
  for (int r = 0; r < ROUTER_TOP_K; ++r)
    weights[r] = __bfloat162float(__float2bfloat16_rn(praw[r] / psum));
}

}  // namespace

cudaError_t route(const RouterArgs& args, cudaStream_t stream) {
  if (!args.weight || !args.x || !args.ids || !args.weights) return cudaErrorInvalidValue;
  if (!args.logits) return cudaErrorInvalidValue;
  const auto grid = (ROUTER_EXPERTS + kExpertsPerBlock - 1) / kExpertsPerBlock;
  const bool pdl = pdl::enabled("QWEN4_PDL");
  cudaError_t err = pdl::launch(router_logits_kernel, dim3(grid), dim3(kRouterThreads), pdl, stream,
                                args.weight, args.x, args.logits, 0u);
  if (err != cudaSuccess) return err;
  return pdl::launch(router_select_kernel, dim3(1), dim3(ROUTER_EXPERTS), pdl, stream, args.logits,
                     args.ids, args.weights, 0u);
}

void route_cpu(const RouterArgs& args) {
  double logits[ROUTER_EXPERTS];
  for (int e = 0; e < ROUTER_EXPERTS; ++e) {
    const __nv_bfloat16* w = args.weight + std::size_t(e) * ROUTER_HIDDEN;
    double acc = 0.0;
    for (int i = 0; i < ROUTER_HIDDEN; ++i) acc += double(__bfloat162float(w[i])) * double(args.x[i]);
    logits[e] = acc;
  }
  bool used[ROUTER_EXPERTS] = {};
  int best[ROUTER_TOP_K];
  for (int k = 0; k < ROUTER_TOP_K; ++k) {
    int pick = -1;
    double best_value = -INFINITY;
    for (int i = 0; i < ROUTER_EXPERTS; ++i) {
      if (!used[i] && logits[i] > best_value) {
        best_value = logits[i];
        pick = i;
      }
    }
    if (pick < 0) {
      for (int i = 0; i < ROUTER_EXPERTS; ++i) {
        if (!used[i]) {
          pick = i;
          break;
        }
      }
    }
    used[pick] = true;
    best[k] = pick;
  }
  double m = -INFINITY;
  for (int i = 0; i < ROUTER_EXPERTS; ++i) m = std::max(m, logits[i]);
  double sum = 0.0;
  for (int i = 0; i < ROUTER_EXPERTS; ++i) sum += std::exp(logits[i] - m);
  double praw[ROUTER_TOP_K], psum = 0.0;
  for (int k = 0; k < ROUTER_TOP_K; ++k) { praw[k] = std::exp(logits[best[k]] - m) / sum; psum += praw[k]; }
  for (int k = 0; k < ROUTER_TOP_K; ++k) {
    const double p = praw[k] / psum;   // norm_topk_prob=True (HF default): renormalize over the eight
    // bf16-round the way the float kernel does, so oracle and device agree bitwise on the weights.
    const float pf = float(p);
    const std::uint32_t bits = *reinterpret_cast<const std::uint32_t*>(&pf);
    const std::uint32_t rounded = ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16) << 16;
    float out;
    std::memcpy(&out, &rounded, 4);
    args.ids[k] = best[k];
    args.weights[k] = out;
  }
}

}  // namespace oblinfer::arch::qwen4::kernels
