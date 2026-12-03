// Adapted from fngine (github.com/satellitedown/fngine, Apache-2.0) for oblinfer.
// cuBLASLt BF16 GEMM for the prefill projections (from fngine src/kernels/linear/linear_bf16.cu): FP32
// compute, split-K partial sums reduced in FP32 only (torch's allow_bf16_reduced_precision_reduction = False),
// one heuristic algorithm cached per shape.
#include "kernels/prefill/prefill.h"

#include <cublasLt.h>

#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace oblinfer::kernels::prefill {

namespace {

void cublas_check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("cuBLASLt ") + what + " failed: status " +
                             std::to_string(static_cast<int>(status)));
}

constexpr std::size_t kWorkspaceBytes = 32u << 20;

}  // namespace

struct Gemm::Impl {
  cublasLtHandle_t handle = nullptr;
  void* workspace = nullptr;
  // (M, N, K, lda, ldb, ldc, fp32 output) -> algorithm
  std::map<std::tuple<int, int, int, int, int, int, bool>, cublasLtMatmulAlgo_t> algos;
  // (M, N, K, lda, ldb, ldc) -> best timed FP8 algorithm
  std::map<std::tuple<int, int, int, int, int, int>, cublasLtMatmulAlgo_t> fp8_algos;
};
Gemm::Gemm() : impl_(new Impl) {
  try {
    cublas_check(cublasLtCreate(&impl_->handle), "create");
    if (cudaMalloc(&impl_->workspace, kWorkspaceBytes) != cudaSuccess)
      throw std::runtime_error("prefill Gemm: workspace allocation failed");
  } catch (...) {
    if (impl_->handle) cublasLtDestroy(impl_->handle);
    delete impl_;
    throw;
  }
}

Gemm::~Gemm() {
  if (impl_->workspace) cudaFree(impl_->workspace);
  if (impl_->handle) cublasLtDestroy(impl_->handle);
  delete impl_;
}

// Row-major C[M, N] = A[M, K] . B[N, K]^T is column-major C^T[N, M] = B^T(op T on the K x N matrix B) . A
// (the K x M matrix A).
void Gemm::run(const __nv_bfloat16* A, int lda, const __nv_bfloat16* B, int ldb, void* C, int ldc, bool c_fp32,
               int M, int N, int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) throw std::invalid_argument("prefill Gemm: empty shape");
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  auto cleanup = [&] {
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (op) cublasLtMatmulDescDestroy(op);
  };
  try {
    cublas_check(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc create");
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
    cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
    cublas_check(cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, N, ldb), "layout a");
    cublas_check(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, lda), "layout b");
    cublas_check(cublasLtMatrixLayoutCreate(&lc, c_fp32 ? CUDA_R_32F : CUDA_R_16BF, N, M, ldc), "layout c");

    const auto key = std::make_tuple(M, N, K, lda, ldb, ldc, c_fp32);
    auto it = impl_->algos.find(key);
    if (it == impl_->algos.end()) {
      cublasLtMatmulPreference_t pref = nullptr;
      cublas_check(cublasLtMatmulPreferenceCreate(&pref), "preference create");
      const std::size_t ws = kWorkspaceBytes;
      const std::uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
      cublasLtMatmulHeuristicResult_t result{};
      int found = 0;
      cublasStatus_t st =
          cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
      if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction,
                                                  sizeof(reduction));
      if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulAlgoGetHeuristic(impl_->handle, op, la, lb, lc, lc, pref, 1, &result, &found);
      cublasLtMatmulPreferenceDestroy(pref);
      cublas_check(st, "heuristic");
      if (found == 0) throw std::runtime_error("prefill Gemm: no cuBLASLt algorithm");
      it = impl_->algos.emplace(key, result.algo).first;
    }
    const float alpha = 1.f, beta = 0.f;
    cublas_check(cublasLtMatmul(impl_->handle, op, &alpha, B, la, A, lb, &beta, C, lc, C, lc, &it->second,
                                impl_->workspace, kWorkspaceBytes, stream),
                 "matmul");
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void Gemm::run_fp8(const void* Aq, int lda, const void* Bq, int ldb, __nv_bfloat16* C, int ldc, int M, int N, int K,
                   cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) throw std::invalid_argument("prefill Gemm::run_fp8: empty shape");
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  auto cleanup = [&] {
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (op) cublasLtMatmulDescDestroy(op);
  };
  try {
    cublas_check(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "fp8 desc create");
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    const std::int8_t fast_acc = 0;  // full FP32 accumulation (same speed as fast_acc=1 on sm_120a)
    cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "fp8 transa");
    cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "fp8 transb");
    cublas_check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc, sizeof(fast_acc)),
                 "fp8 fast_accum");
    cublas_check(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, K, N, ldb), "fp8 layout a");
    cublas_check(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, K, M, lda), "fp8 layout b");
    cublas_check(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, N, M, ldc), "fp8 layout c");

    const float alpha = 1.f, beta = 0.f;
    const auto key = std::make_tuple(M, N, K, lda, ldb, ldc);
    auto it = impl_->fp8_algos.find(key);
    if (it == impl_->fp8_algos.end()) {
      cublasLtMatmulPreference_t pref = nullptr;
      cublas_check(cublasLtMatmulPreferenceCreate(&pref), "fp8 preference create");
      const std::size_t ws = kWorkspaceBytes;
      cublasLtMatmulHeuristicResult_t results[16]{};
      int found = 0;
      cublasStatus_t st =
          cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
      if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulAlgoGetHeuristic(impl_->handle, op, la, lb, lc, lc, pref, 16, results, &found);
      cublasLtMatmulPreferenceDestroy(pref);
      cublas_check(st, "fp8 heuristic");
      if (found == 0) throw std::runtime_error("prefill Gemm::run_fp8: no cuBLASLt FP8 algorithm");
      // Pick fastest valid heuristic once per shape (algo[0] is often 2x slower than best on sm_120a).
      int best = -1;
      float best_ms = 1e30f;
      cudaEvent_t e0 = nullptr, e1 = nullptr;
      cudaEventCreate(&e0);
      cudaEventCreate(&e1);
      for (int i = 0; i < found; ++i) {
        if (cublasLtMatmul(impl_->handle, op, &alpha, Bq, la, Aq, lb, &beta, C, lc, C, lc, &results[i].algo,
                           impl_->workspace, kWorkspaceBytes, stream) != CUBLAS_STATUS_SUCCESS)
          continue;
        cudaStreamSynchronize(stream);
        cudaEventRecord(e0, stream);
        for (int r = 0; r < 3; ++r)
          cublasLtMatmul(impl_->handle, op, &alpha, Bq, la, Aq, lb, &beta, C, lc, C, lc, &results[i].algo,
                         impl_->workspace, kWorkspaceBytes, stream);
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        if (ms < best_ms) {
          best_ms = ms;
          best = i;
        }
      }
      cudaEventDestroy(e0);
      cudaEventDestroy(e1);
      if (best < 0) throw std::runtime_error("prefill Gemm::run_fp8: all FP8 heuristics failed");
      it = impl_->fp8_algos.emplace(key, results[best].algo).first;
    }
    cublas_check(cublasLtMatmul(impl_->handle, op, &alpha, Bq, la, Aq, lb, &beta, C, lc, C, lc, &it->second,
                                impl_->workspace, kWorkspaceBytes, stream),
                 "fp8 matmul");
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

}  // namespace oblinfer::kernels::prefill
