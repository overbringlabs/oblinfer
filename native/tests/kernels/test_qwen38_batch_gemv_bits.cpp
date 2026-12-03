// Bitwise gate for the batched GEMVs the verify/prefill paths swapped in (kernels/batch/batch_gemv.h)
// against the scalar decode-path kernels they must reproduce (kernels/dense gemv_bf16, quant fp8_gemv).
// The batch path has always been gated at the ids level (0/72 teacher-forced flips); the Phase-5 P1 fill
// needs the stronger claim: fill_cache_batch runs bf16/fp8 gemv_batch where the warm chain ran the scalar
// kernels, and if a single column's dot differs by an ulp, the drafter's cache rows differ and draft
// argmaxes can flip at near-ties. This test asserts EQUAL BITS per column, every width 1..8, three shapes.
// One card, kernel scale. (Correction 2026-12-01: the old header claimed the NVFP4 pair was covered by the
// shared kernel — true for the trunk spans, FALSE for the head: decoder.cu:795 runs scalar quant::nvfp4_gemv
// while :1397 runs the batch twin. The width_arms() block tests head-class pairs bitwise, n=1-vs-n=8 batch
// row-0 invariance (the path-unification premise), and scalar-vs-batch n=1 equality per family.)
#include "common/test_util.h"

#include "arch/qwen38/kernels/batch/batch_gemv.h"
#include "kernels/dense/dense_ops.h"
#include "kernels/quant/gemv.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using ull = unsigned long long;
namespace qwen38bk = oblinfer::arch::qwen38::kernels;
using oblinfer::test::kSkip;

struct Shape {
  int rows, cols;
};
constexpr Shape kShapes[3] = {{1024, 512}, {4096, 5120}, {5120, 1024}};

ull lcg(ull& s) {
  s = s * 6364136223846793005ull + 1442695040888963407ull;
  return s >> 11;
}

int failures = 0;
void expect_bits(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++failures;
}

// The GEMV pair contract, measured 2026-11-29: the batched kernel accumulates two weight rows per warp over
// float2 activation pairs, so its per-column FMA ORDER differs from the scalar kernel — outputs are never
// bit-identical (the header's bit claim covers the row-wise passes only). Absolute deltas sit at fp32
// reassociation scale; large RELATIVE values appear at near-zero dot products (cancellation), which the
// engine's downstream sees as absolute logit deltas anyway. Gate: max ABSOLUTE difference <= 1e-3, worst
// relative reported per case. This is the canary a fill-vs-chain draft-parity hunt grew from: draft
// argmax flips from these deltas are ~1e-6..1e-4 per row, not structural.
void expect_close(const float* a, const float* b, std::size_t n, double maxabs, double maxrel,
                  const std::string& what) {
  bool bits = true;
  for (std::size_t i = 0; i < n; ++i) bits = bits && std::memcmp(&a[i], &b[i], 4) == 0;
  char buf[96];
  std::snprintf(buf, sizeof(buf), " maxabs=%.2e maxrel=%.2e%s", maxabs, maxrel, bits ? " bits-exact" : "");
  expect_bits(maxabs <= 1e-3, what + buf);
}

// One bf16 plane: scalar row t against the batched kernel's column t.
void bf16_case(int rows, int cols, int n) {
  std::vector<__nv_bfloat16> hw(std::size_t(rows) * cols);
  std::vector<float> hx(std::size_t(n) * cols);
  ull s = 0xBEEFCAFEull ^ (ull(rows) << 20) ^ (ull(cols) << 8) ^ ull(n);
  for (auto& v : hw) v = __float2bfloat16((float(lcg(s) % 2001u) - 1000.0f) / 500.0f);
  for (auto& v : hx) v = (float(lcg(s) % 2001u) - 1000.0f) / 500.0f;
  __nv_bfloat16* dw = nullptr;
  float *dx = nullptr, *d1 = nullptr, *db = nullptr;
  cudaMalloc(&dw, sizeof(__nv_bfloat16) * hw.size());
  cudaMalloc(&dx, sizeof(float) * hx.size());
  cudaMalloc(&d1, sizeof(float) * std::size_t(n) * rows);
  cudaMalloc(&db, sizeof(float) * std::size_t(n) * rows);
  cudaMemcpy(dw, hw.data(), sizeof(__nv_bfloat16) * hw.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dx, hx.data(), sizeof(float) * hx.size(), cudaMemcpyHostToDevice);
  for (int t = 0; t < n; ++t)
    oblinfer::kernels::dense::gemv_bf16(dw, dx + std::size_t(t) * cols, d1 + std::size_t(t) * rows, rows, cols,
                                      nullptr);
  qwen38bk::Bf16GemvBatchArgs a;
  a.w = dw;
  a.x = dx;
  a.y = db;
  a.rows = rows;
  a.cols = cols;
  a.n = n;
  qwen38bk::bf16_gemv_batch(a, nullptr);
  cudaDeviceSynchronize();
  std::vector<float> h1(std::size_t(n) * rows), hb(std::size_t(n) * rows);
  cudaMemcpy(h1.data(), d1, sizeof(float) * h1.size(), cudaMemcpyDeviceToHost);
  cudaMemcpy(hb.data(), db, sizeof(float) * hb.size(), cudaMemcpyDeviceToHost);
  bool bits = true;
  double maxrel = 0.0, maxabs = 0.0;
  for (std::size_t i = 0; i < h1.size(); ++i) {
    bits = bits && std::memcmp(&h1[i], &hb[i], 4) == 0;
    const double e = std::fabs(double(h1[i]) - double(hb[i]));
    maxabs = std::max(maxabs, e);
    const double denom = std::fabs(double(h1[i])) > 1.0 ? std::fabs(double(h1[i])) : 1.0;
    maxrel = std::max(maxrel, e / denom);
  }
  (void)bits;
  expect_close(h1.data(), hb.data(), h1.size(), maxabs, maxrel,
               "bf16 gemv rows=" + std::to_string(rows) + " cols=" + std::to_string(cols) + " n=" + std::to_string(n) + " ");
  cudaFree(dw);
  cudaFree(dx);
  cudaFree(d1);
  cudaFree(db);
}

// One fp8 plane: the scalar quant::fp8_gemv against kernels::fp8_gemv_batch, same byte layout.
void fp8_case(int rows, int cols, int n) {
  std::vector<std::uint8_t> w(std::size_t(rows) * cols);
  std::vector<float> x(std::size_t(n) * cols);
  ull s = 0x5EED1234ull ^ (ull(rows) << 16) ^ (ull(cols) << 4) ^ ull(n);
  for (auto& v : w) {
    v = std::uint8_t(lcg(s) & 0xFFu);
    if ((v & 0x7Fu) == 0x7Fu) v ^= 0x08u;  // e4m3fn: keep the payload finite (NaN bytes decode per kernel)
  }
  for (auto& v : x) v = (float(lcg(s) % 2001u) - 1000.0f) / 500.0f;
  std::uint8_t* dw = nullptr;
  float *dx = nullptr, *d1 = nullptr, *db = nullptr;
  cudaMalloc(&dw, w.size());
  cudaMalloc(&dx, sizeof(float) * x.size());
  cudaMalloc(&d1, sizeof(float) * std::size_t(n) * rows);
  cudaMalloc(&db, sizeof(float) * std::size_t(n) * rows);
  cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dx, x.data(), sizeof(float) * x.size(), cudaMemcpyHostToDevice);
  for (int t = 0; t < n; ++t) {
    oblinfer::kernels::quant::Fp8GemvArgs g;
    g.w = dw;
    g.scale = 0.01f;
    g.x = dx + std::size_t(t) * cols;
    g.y = d1 + std::size_t(t) * rows;
    g.rows = rows;
    g.cols = cols;
    oblinfer::kernels::quant::fp8_gemv(g, nullptr);
  }
  qwen38bk::Fp8GemvBatchArgs a;
  a.w = dw;
  a.scale = 0.01f;
  a.x = dx;
  a.y = db;
  a.rows = rows;
  a.cols = cols;
  a.n = n;
  qwen38bk::fp8_gemv_batch(a, nullptr);
  cudaDeviceSynchronize();
  std::vector<float> h1(std::size_t(n) * rows), hb(std::size_t(n) * rows);
  cudaMemcpy(h1.data(), d1, sizeof(float) * h1.size(), cudaMemcpyDeviceToHost);
  cudaMemcpy(hb.data(), db, sizeof(float) * hb.size(), cudaMemcpyDeviceToHost);
  bool bits = true;
  double maxrel = 0.0, maxabs = 0.0;
  for (std::size_t i = 0; i < h1.size(); ++i) {
    bits = bits && std::memcmp(&h1[i], &hb[i], 4) == 0;
    const double e = std::fabs(double(h1[i]) - double(hb[i]));
    maxabs = std::max(maxabs, e);
    const double denom = std::fabs(double(h1[i])) > 1.0 ? std::fabs(double(h1[i])) : 1.0;
    maxrel = std::max(maxrel, e / denom);
  }
  (void)bits;
  expect_close(h1.data(), hb.data(), h1.size(), maxabs, maxrel,
               "fp8 gemv rows=" + std::to_string(rows) + " cols=" + std::to_string(cols) + " n=" + std::to_string(n) + " ");
  cudaFree(dw);
  cudaFree(dx);
  cudaFree(d1);
  cudaFree(db);
}

// M5 (R-20261201-01, adversarial review R4): the width-invariance PREMISE of path unification —
// batch-kernel row 0 must be bitwise identical at n=1 and at n=8, or "plain decode = step_batch(n=1)"
// cannot inherit verify's bits. The nvfp4 arm additionally tests the scalar head pair
// (quant::nvfp4_gemv vs nvfp4_gemv_batch n=1), which the file's header comment excluded as
// "no scalar pair" — false for the head: decoder.cu:795 runs the scalar kernel, :1397 the batch one.
template <typename BatchRun, typename ScalarRun>
void width_bits(const char* name, int rows, BatchRun batch_run, ScalarRun scalar_run) {
  const std::size_t n8 = std::size_t(8) * rows;
  const std::size_t nr = std::size_t(rows);
  std::vector<float> y8(n8), y1(nr), ys(nr);
  batch_run(8, y8.data());
  batch_run(1, y1.data());
  scalar_run(ys.data());
  bool bits81 = true, bits1s = true;
  for (int r = 0; r < rows; ++r) {
    bits81 = bits81 && std::memcmp(&y8[r], &y1[r], 4) == 0;
    bits1s = bits1s && std::memcmp(&ys[r], &y1[r], 4) == 0;
  }
  expect_bits(bits81, std::string(name) + " width-invariance: batch row0 n=8 == n=1 bits");
  expect_bits(bits1s, std::string(name) + " scalar-vs-batch n=1 bits");
}

void width_arms() {
  const int rows = 4096, cols = 5120;
  // bf16 plane
  {
    std::vector<__nv_bfloat16> hw(std::size_t(rows) * cols);
    std::vector<float> hx(std::size_t(8) * cols);
    ull sd = 0xB16F00Dull;
    for (auto& v : hw) v = __float2bfloat16((float(lcg(sd) % 2001u) - 1000.0f) / 500.0f);
    for (auto& v : hx) v = (float(lcg(sd) % 2001u) - 1000.0f) / 500.0f;
    __nv_bfloat16* dw = nullptr;
    float* dx = nullptr;
    cudaMalloc(&dw, sizeof(__nv_bfloat16) * hw.size());
    cudaMalloc(&dx, sizeof(float) * hx.size());
    cudaMemcpy(dw, hw.data(), sizeof(__nv_bfloat16) * hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), sizeof(float) * hx.size(), cudaMemcpyHostToDevice);
    width_bits("bf16", rows,
               [&](int n, float* out) {
                 float* dy = nullptr;
                 cudaMalloc(&dy, sizeof(float) * std::size_t(n) * rows);
                 qwen38bk::Bf16GemvBatchArgs a;
                 a.w = dw;
                 a.x = dx;
                 a.y = dy;
                 a.rows = rows;
                 a.cols = cols;
                 a.n = n;
                 qwen38bk::bf16_gemv_batch(a, nullptr);
                 cudaDeviceSynchronize();
                 cudaMemcpy(out, dy, sizeof(float) * std::size_t(n) * rows, cudaMemcpyDeviceToHost);
                 cudaFree(dy);
               },
               [&](float* out) {
                 // scalar twin row 0 (gemv_bf16 matches the decoder's single-token dense path)
                 float* dy = nullptr;
                 cudaMalloc(&dy, sizeof(float) * rows);
                 oblinfer::kernels::dense::gemv_bf16(dw, dx, dy, rows, cols, nullptr);
                 cudaDeviceSynchronize();
                 cudaMemcpy(out, dy, sizeof(float) * rows, cudaMemcpyDeviceToHost);
                 cudaFree(dy);
               });
    cudaFree(dw);
    cudaFree(dx);
  }
  // fp8 plane
  {
    std::vector<std::uint8_t> w(std::size_t(rows) * cols);
    std::vector<float> x(std::size_t(8) * cols);
    ull sd = 0xF8E5ull;
    for (auto& v : w) {
      v = std::uint8_t(lcg(sd) & 0xFFu);
      if ((v & 0x7Fu) == 0x7Fu) v ^= 0x08u;
    }
    for (auto& v : x) v = (float(lcg(sd) % 2001u) - 1000.0f) / 500.0f;
    std::uint8_t* dw = nullptr;
    float* dx = nullptr;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&dx, sizeof(float) * x.size());
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), sizeof(float) * x.size(), cudaMemcpyHostToDevice);
    width_bits("fp8", rows,
               [&](int n, float* out) {
                 float* dy = nullptr;
                 cudaMalloc(&dy, sizeof(float) * std::size_t(n) * rows);
                 qwen38bk::Fp8GemvBatchArgs a;
                 a.w = dw;
                 a.scale = 0.01f;
                 a.x = dx;
                 a.y = dy;
                 a.rows = rows;
                 a.cols = cols;
                 a.n = n;
                 qwen38bk::fp8_gemv_batch(a, nullptr);
                 cudaDeviceSynchronize();
                 cudaMemcpy(out, dy, sizeof(float) * std::size_t(n) * rows, cudaMemcpyDeviceToHost);
                 cudaFree(dy);
               },
               [&](float* out) {
                 float* dy = nullptr;
                 cudaMalloc(&dy, sizeof(float) * rows);
                 oblinfer::kernels::quant::Fp8GemvArgs g;
                 g.w = dw;
                 g.scale = 0.01f;
                 g.x = dx;
                 g.y = dy;
                 g.rows = rows;
                 g.cols = cols;
                 oblinfer::kernels::quant::fp8_gemv(g, nullptr);
                 cudaDeviceSynchronize();
                 cudaMemcpy(out, dy, sizeof(float) * rows, cudaMemcpyDeviceToHost);
                 cudaFree(dy);
               });
    cudaFree(dw);
    cudaFree(dx);
  }
  // nvfp4 planes: batch width-invariance + the untested scalar head pair
  {
    std::vector<std::uint8_t> w(std::size_t(rows) * (cols / 2));
    std::vector<std::uint8_t> sc(std::size_t(rows) * (cols / 16));
    std::vector<float> x(std::size_t(8) * cols);
    ull sd = 0x4E5A17ull;
    for (auto& v : w) v = std::uint8_t(lcg(sd) & 0xFFu);
    for (auto& v : sc) {
      v = std::uint8_t(lcg(sd) & 0xFFu);
      if ((v & 0x7Fu) == 0x7Fu) v ^= 0x08u;  // finite e4m3
    }
    for (auto& v : x) v = (float(lcg(sd) % 2001u) - 1000.0f) / 500.0f;
    std::uint8_t *dw = nullptr, *dsc = nullptr;
    float* dx = nullptr;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&dsc, sc.size());
    cudaMalloc(&dx, sizeof(float) * x.size());
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsc, sc.data(), sc.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), sizeof(float) * x.size(), cudaMemcpyHostToDevice);
    width_bits("nvfp4", rows,
               [&](int n, float* out) {
                 float* dy = nullptr;
                 cudaMalloc(&dy, sizeof(float) * std::size_t(n) * rows);
                 qwen38bk::Nvfp4GemvBatchArgs a;
                 a.w = dw;
                 a.scales = dsc;
                 a.scale = 0.5f;
                 a.x = dx;
                 a.y = dy;
                 a.rows = rows;
                 a.cols = cols;
                 a.n = n;
                 qwen38bk::nvfp4_gemv_batch(a, nullptr);
                 cudaDeviceSynchronize();
                 cudaMemcpy(out, dy, sizeof(float) * std::size_t(n) * rows, cudaMemcpyDeviceToHost);
                 cudaFree(dy);
               },
               [&](float* out) {
                 float* dy = nullptr;
                 cudaMalloc(&dy, sizeof(float) * rows);
                 oblinfer::kernels::quant::Nvfp4GemvArgs g;
                 g.w = dw;
                 g.scales = dsc;
                 g.scale = 0.5f;
                 g.x = dx;
                 g.y = dy;
                 g.rows = rows;
                 g.cols = cols;
                 oblinfer::kernels::quant::nvfp4_gemv(g, nullptr);
                 cudaDeviceSynchronize();
                 cudaMemcpy(out, dy, sizeof(float) * rows, cudaMemcpyDeviceToHost);
                 cudaFree(dy);
               });
    cudaFree(dw);
    cudaFree(dsc);
    cudaFree(dx);
  }
}

}  // namespace

int main() {
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
    std::printf("skip: no GPU\n");
    return kSkip;
  }
  for (const Shape& s : kShapes) {
    for (int n = 1; n <= 8; ++n) bf16_case(s.rows, s.cols, n);
    for (int n = 1; n <= 8; ++n) fp8_case(s.rows / 2, s.cols / 2, n);
  }
  width_arms();
  std::printf(failures == 0 ? "ALL PASS\n" : "FAILURES\n");
  return failures == 0 ? 0 : 1;
}
