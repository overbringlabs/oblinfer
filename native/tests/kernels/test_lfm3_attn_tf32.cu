// LFM3 prefill-attention maths on tensor cores: fragment map and 3xTF32 accuracy.
//
// The prefill attention is scalar fp32 today because fp16 Q/K fails the 32k anchor (divergence at
// 19/64 with a 0.026 top-2 margin, while the accepted near-tie class is ~1.29). fp16 has a 10-bit
// mantissa, so it rounds the operands; 3xTF32 (Ozaki) splits each fp32 value into a tf32 high part
// and its residual and issues three mma passes, which keeps fp32-class accuracy while staying on
// the tensor cores.
//
// This test pins both facts so the attention kernel can be built on them:
//   1. the m16n8k8 tf32 fragment map below is what the hardware expects (else the error is O(1));
//   2. single-pass tf32 is far too coarse (~1e-2) and 3xTF32 recovers ~1e-5.
//
// Q.K^T for one 16x8 tile, contraction over `dim` (the model's head_dim = 128).
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

__device__ __forceinline__ float tf32_hi(float x) {
  float r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// d = A(16x8) * B(8x8) + d, tf32 operands, fp32 accumulate.
// A row-major : a0=A[g][t], a1=A[g+8][t], a2=A[g][t+4], a3=A[g+8][t+4]
// B as B[k][n]: b0=B[t][g], b1=B[t+4][g]
// D          : d0=D[g][2t], d1=D[g][2t+1], d2=D[g+8][2t], d3=D[g+8][2t+1]
__device__ __forceinline__ void mma_tf32(float& d0, float& d1, float& d2, float& d3, float a0, float a1,
                                         float a2, float a3, float b0, float b1) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "f"(a0), "f"(a1), "f"(a2), "f"(a3), "f"(b0), "f"(b1));
}

// passes = 1 (plain tf32) or 3 (hi*hi + hi*lo + lo*hi)
__global__ void qk_tile(const float* q, const float* k, float* s, int dim, int passes) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  for (int kk = 0; kk < dim; kk += 8) {
    const float qa0 = q[std::size_t(g) * dim + kk + t];
    const float qa1 = q[std::size_t(g + 8) * dim + kk + t];
    const float qa2 = q[std::size_t(g) * dim + kk + t + 4];
    const float qa3 = q[std::size_t(g + 8) * dim + kk + t + 4];
    const float kb0 = k[std::size_t(g) * dim + kk + t];      // B[k=t][n=g] = K[g][kk+t]
    const float kb1 = k[std::size_t(g) * dim + kk + t + 4];  // B[k=t+4][n=g]
    if (passes == 1) {
      mma_tf32(d0, d1, d2, d3, qa0, qa1, qa2, qa3, kb0, kb1);
    } else {
      const float qh0 = tf32_hi(qa0), qh1 = tf32_hi(qa1), qh2 = tf32_hi(qa2), qh3 = tf32_hi(qa3);
      const float kh0 = tf32_hi(kb0), kh1 = tf32_hi(kb1);
      mma_tf32(d0, d1, d2, d3, qh0, qh1, qh2, qh3, kh0, kh1);
      mma_tf32(d0, d1, d2, d3, qh0, qh1, qh2, qh3, kb0 - kh0, kb1 - kh1);
      mma_tf32(d0, d1, d2, d3, qa0 - qh0, qa1 - qh1, qa2 - qh2, qa3 - qh3, kh0, kh1);
    }
  }
  s[g * 8 + 2 * t] = d0;
  s[g * 8 + 2 * t + 1] = d1;
  s[(g + 8) * 8 + 2 * t] = d2;
  s[(g + 8) * 8 + 2 * t + 1] = d3;
}

double worst_rel(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& s, int dim) {
  double worst = 0;
  for (int m = 0; m < 16; ++m)
    for (int n = 0; n < 8; ++n) {
      double ref = 0;
      for (int kk = 0; kk < dim; ++kk) ref += double(q[m * dim + kk]) * double(k[n * dim + kk]);
      worst = std::max(worst, std::fabs(double(s[m * 8 + n]) - ref) / std::max(1e-6, std::fabs(ref)));
    }
  return worst;
}

}  // namespace

int main() {
  const int dim = 128;
  std::vector<float> hq(16 * dim), hk(8 * dim);
  std::srand(7);
  auto rnd = [] { return (float(std::rand()) / RAND_MAX - 0.5f) * 2.f; };
  for (auto& v : hq) v = rnd();
  for (auto& v : hk) v = rnd();

  float *dq = nullptr, *dk = nullptr, *ds = nullptr;
  if (cudaMalloc(&dq, hq.size() * 4) != cudaSuccess || cudaMalloc(&dk, hk.size() * 4) != cudaSuccess ||
      cudaMalloc(&ds, 16 * 8 * 4) != cudaSuccess) {
    std::printf("SKIP lfm3-attn-tf32: no CUDA device\n");
    return 0;
  }
  cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice);

  double tf32 = 0, tf32x3 = 0;
  for (int passes : {1, 3}) {
    cudaMemset(ds, 0, 16 * 8 * 4);
    qk_tile<<<1, 32>>>(dq, dk, ds, dim, passes);
    if (cudaDeviceSynchronize() != cudaSuccess) {
      std::printf("FAIL qk_tile passes=%d: %s\n", passes, cudaGetErrorString(cudaGetLastError()));
      return 1;
    }
    std::vector<float> hs(16 * 8);
    cudaMemcpy(hs.data(), ds, hs.size() * 4, cudaMemcpyDeviceToHost);
    (passes == 1 ? tf32 : tf32x3) = worst_rel(hq, hk, hs, dim);
  }
  std::printf("qk tf32   worst rel %.3e\n", tf32);
  std::printf("qk 3xTF32 worst rel %.3e\n", tf32x3);

  int bad = 0;
  // The fragment map is right iff the single-pass error is the tf32 rounding scale, not O(1).
  if (!(tf32 < 5e-2)) {
    std::printf("FAIL tf32 error %.3e: fragment map looks wrong\n", tf32);
    ++bad;
  }
  if (!(tf32x3 < 1e-4)) {
    std::printf("FAIL 3xTF32 error %.3e: need fp32-class accuracy for the anchor gates\n", tf32x3);
    ++bad;
  }
  if (!(tf32x3 < tf32 * 1e-2)) {
    std::printf("FAIL 3xTF32 %.3e is not >=100x better than tf32 %.3e\n", tf32x3, tf32);
    ++bad;
  }
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(ds);
  std::printf(bad ? "FAILED\n" : "PASS\n");
  return bad ? 1 : 0;
}
