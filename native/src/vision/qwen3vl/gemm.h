// Self-contained cuBLASLt BF16 GEMM for the shared Qwen3.5 vision tower: FP32 compute, split-K partial
// sums reduced in FP32 only (torch's allow_bf16_reduced_precision_reduction = False), one heuristic
// algorithm cached per shape. Same contract as arch/inkling's kernels::prefill::Gemm, but pack-free.
//
// The handle belongs to the CUDA device current at construction: construct (and destroy) the object
// only while the tower's device is bound.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace oblinfer::vision::qwen3vl {

class Bf16Gemm {
 public:
  Bf16Gemm();
  ~Bf16Gemm();
  Bf16Gemm(const Bf16Gemm&) = delete;
  Bf16Gemm& operator=(const Bf16Gemm&) = delete;

  // Row-major C[M, N] (ldc) = A[M, K] (bf16, lda) . B[N, K]^T (bf16, ldb); C bf16 or fp32 (c_fp32).
  void run(const __nv_bfloat16* A, int lda, const __nv_bfloat16* B, int ldb, void* C, int ldc, bool c_fp32, int M,
           int N, int K, cudaStream_t stream);

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace oblinfer::vision::qwen3vl
