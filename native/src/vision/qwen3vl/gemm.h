// Self-contained hand-written BF16 tile GEMM for the shared Qwen3.5 vision tower: FP32 accumulation,
// one K chain (torch's allow_bf16_reduced_precision_reduction=False means the reference is a single
// fp32 chain too), no cuBLASLt anywhere — the library's per-process context init (~146 MiB on the
// language model's card, measured on supra at 262k/Q8_0) buys this tower nothing. Same contract as
// before and as arch/inkling's kernels::prefill::Gemm: row-major C[M,N] = A[M,K] . B[N,K]^T, bf16
// operands, fp32 or bf16 output.
//
// Construction is device-free; launches follow the caller's current device and stream.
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
