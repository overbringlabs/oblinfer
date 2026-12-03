// Cold-stream q8_gemv microbench. Working set is sized past the 32 MB L2 so a repeat
// does not sit in cache. Shapes are the live LFM3 GEMVs. GPU via CUDA_VISIBLE_DEVICES.
// LFM3_Q8_GEMV_MODE selects the kernel (baseline|w4|qonce).

#include "arch/lfm3/kernels/quant/q8_gemv.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using oblinfer::arch::lfm3::Q8GemmArgs;
using oblinfer::arch::lfm3::Q8GemvArgs;
using oblinfer::arch::lfm3::q8_gemm;
using oblinfer::arch::lfm3::q8_gemm_cpu;
using oblinfer::arch::lfm3::q8_gemv;
using oblinfer::arch::lfm3::q8_gemv_cpu;

int failures = 0;
#define CHECK(cond)                                                                       \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);       \
      ++failures;                                                                         \
    }                                                                                     \
  } while (0)

void fill_planes(int rows, int cols, std::vector<std::int8_t>& w, std::vector<std::uint16_t>& sc,
                 std::vector<float>& x) {
  std::mt19937 rng(1);
  std::uniform_int_distribution<int> qi(-127, 127);
  w.resize(std::size_t(rows) * cols);
  sc.resize(std::size_t(rows) * (cols / 32));
  x.resize(cols);
  for (auto& v : w) v = std::int8_t(qi(rng));
  for (auto& s : sc) {
    const float d = 0.01f + (rng() % 100) * 0.001f;
    __half h = __float2half_rn(d);
    std::memcpy(&s, &h, 2);
  }
  std::uniform_real_distribution<float> xf(-2.f, 2.f);
  for (auto& v : x) v = xf(rng);
}

void bench_shape(int rows, int cols, int iters) {
  std::vector<std::int8_t> w;
  std::vector<std::uint16_t> sc;
  std::vector<float> x, y(rows), y_cpu(std::min(rows, 32));
  fill_planes(rows, cols, w, sc, x);

  std::int8_t* dw = nullptr;
  std::uint16_t* dsc = nullptr;
  float *dx = nullptr, *dy = nullptr;
  const std::size_t wb = w.size(), sb = sc.size() * 2;
  CHECK(cudaMalloc(&dw, wb) == cudaSuccess);
  CHECK(cudaMalloc(&dsc, sb) == cudaSuccess);
  CHECK(cudaMalloc(&dx, cols * 4) == cudaSuccess);
  CHECK(cudaMalloc(&dy, std::size_t(rows) * 4) == cudaSuccess);
  cudaMemcpy(dw, w.data(), wb, cudaMemcpyHostToDevice);
  cudaMemcpy(dsc, sc.data(), sb, cudaMemcpyHostToDevice);
  cudaMemcpy(dx, x.data(), cols * 4, cudaMemcpyHostToDevice);

  Q8GemvArgs a;
  a.w = dw;
  a.sc = dsc;
  a.x = dx;
  a.y = dy;
  a.rows = rows;
  a.cols = cols;

  // numeric vs cpu on the first 32 rows (same kernel, cropped view)
  {
    Q8GemvArgs c = a;
    c.rows = std::min(rows, 32);
    std::vector<float> hc(c.rows), hg(c.rows);
    Q8GemvArgs host = c;
    host.w = w.data();
    host.sc = sc.data();
    host.x = x.data();
    host.y = hc.data();
    q8_gemv_cpu(host);
    CHECK(q8_gemv(c, 0) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    cudaMemcpy(hg.data(), dy, std::size_t(c.rows) * 4, cudaMemcpyDeviceToHost);
    double worst = 0;
    for (int r = 0; r < c.rows; ++r) {
      const double den = std::max(1e-6, std::fabs(double(hc[r])));
      worst = std::max(worst, std::fabs(double(hg[r]) - double(hc[r])) / den);
    }
    CHECK(worst < 5e-5);  // 128k-row first-32 sits at ~2.4e-5 on baseline; unit test stays 2e-5
    std::printf("  numeric %dx%d first-%d maxrel %.2e\n", rows, cols, c.rows, worst);
  }

  CHECK(q8_gemv(a, 0) == cudaSuccess);
  CHECK(cudaDeviceSynchronize() == cudaSuccess);

  cudaEvent_t s, e;
  cudaEventCreate(&s);
  cudaEventCreate(&e);
  cudaEventRecord(s);
  for (int i = 0; i < iters; ++i) CHECK(q8_gemv(a, 0) == cudaSuccess);
  cudaEventRecord(e);
  CHECK(cudaEventSynchronize(e) == cudaSuccess);
  float ms = 0;
  cudaEventElapsedTime(&ms, s, e);
  const double bytes = double(wb) * iters;
  const double gbs = (bytes / 1e9) / (ms / 1e3);
  const char* mode = std::getenv("LFM3_Q8_GEMV_MODE");
  std::printf("  %s %dx%d  %.2f ms / %d  %.1f GB/s  (W=%.1f MB)\n", mode && mode[0] ? mode : "baseline",
              rows, cols, ms, iters, gbs, double(wb) / (1024.0 * 1024.0));
  cudaEventDestroy(s);
  cudaEventDestroy(e);
  cudaFree(dw);
  cudaFree(dsc);
  cudaFree(dx);
  cudaFree(dy);
}

}  // namespace

int main() {
  if (cudaFree(0) != cudaSuccess) {
    std::fprintf(stderr, "SKIP model_lfm3_gemv_perf: no CUDA device\n");
    return 0;
  }
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceProp p{};
  cudaGetDeviceProperties(&p, dev);
  const char* mode = std::getenv("LFM3_Q8_GEMV_MODE");
  std::printf("gemv-perf dev %d %s sm %d.%d SMs %d L2 %d MB mode=%s\n", dev, p.name, p.major, p.minor,
              p.multiProcessorCount, int(p.l2CacheSize / (1024 * 1024)),
              mode && mode[0] ? mode : "baseline");

  // Live LFM3 shapes. 128k x 2048 is 250 MB — cold vs 32 MB L2.
  struct Shape {
    int rows, cols, iters;
  };
  const Shape shapes[] = {
      {15360, 2048, 80},   // fused gate|up
      {2048, 7680, 80},    // down
      {2048, 2048, 80},    // conv out / attn o
      {3088, 2048, 80},    // qkv|gate group
      {128000, 2048, 20},  // tied lm_head, definitely cold
  };
  for (const auto& s : shapes) bench_shape(s.rows, s.cols, s.iters);

  // Prefill GEMM vs M sequential GEMVs: same W bytes, M times fewer streams.
  {
    const int rows = 15360, cols = 2048, iters = 20;
    for (const int M : {4, 8, 16, 32, 64}) {
    std::vector<std::int8_t> w;
    std::vector<std::uint16_t> sc;
    std::vector<float> x1;
    fill_planes(rows, cols, w, sc, x1);
    std::vector<float> x(std::size_t(M) * cols), y(std::size_t(M) * rows), yc(std::size_t(M) * rows);
    for (int m = 0; m < M; ++m)
      std::memcpy(x.data() + std::size_t(m) * cols, x1.data(), cols * 4);

    std::int8_t* dw = nullptr;
    std::uint16_t* dsc = nullptr;
    float *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&dsc, sc.size() * 2);
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&dy, y.size() * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsc, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);

    Q8GemmArgs g;
    g.w = dw;
    g.sc = dsc;
    g.x = dx;
    g.y = dy;
    g.rows = rows;
    g.cols = cols;
    g.M = M;
    Q8GemmArgs hc = g;
    hc.w = w.data();
    hc.sc = sc.data();
    hc.x = x.data();
    hc.y = yc.data();
    q8_gemm_cpu(hc);
    CHECK(q8_gemm(g, 0) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
      const double den = std::max(1e-6, std::fabs(double(yc[i])));
      worst = std::max(worst, std::fabs(double(y[i]) - double(yc[i])) / den);
    }
    std::printf("  gemm numeric M=%d %dx%d maxrel %.2e  y0 %.5f cpu %.5f\n", M, rows, cols, worst, y[0], yc[0]);
    CHECK(worst < 2e-3);

    // Pre-quantized activation path (llama quantize_q8_1 shape): same math, x quantized once.
    std::int8_t* qx = nullptr;
    float* qdx = nullptr;
    cudaMalloc(&qx, std::size_t(M) * cols);
    cudaMalloc(&qdx, std::size_t(M) * (cols / 32) * 4);

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    for (int pre = 0; pre < 2; ++pre) {
      Q8GemmArgs gg = g;
      if (pre) {
        gg.qx = qx;
        gg.qdx = qdx;
      }
      cudaEventRecord(s);
      for (int i = 0; i < iters; ++i) CHECK(q8_gemm(gg, 0) == cudaSuccess);
      cudaEventRecord(e);
      CHECK(cudaEventSynchronize(e) == cudaSuccess);
      float ms = 0;
      cudaEventElapsedTime(&ms, s, e);
      const double gbs = (double(w.size()) * iters / 1e9) / (ms / 1e3);
      const double tok_s = double(M) * iters / (ms / 1e3);
      std::printf("  gemm M=%d %dx%d %s %.2f ms / %d  %.1f GB/s  %.0f tok/s-equiv\n", M, rows, cols,
                  pre ? "preq" : "inkern", ms, iters, gbs, tok_s);
      if (pre) {
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        double w2 = 0;
        for (std::size_t i = 0; i < y.size(); ++i) {
          const double den = std::max(1e-6, std::fabs(double(yc[i])));
          w2 = std::max(w2, std::fabs(double(y[i]) - double(yc[i])) / den);
        }
        std::printf("  gemm preq numeric M=%d maxrel %.2e\n", M, w2);
        CHECK(w2 < 2e-3);
      }
    }
    cudaFree(qx);
    cudaFree(qdx);

    Q8GemvArgs v;
    v.w = dw;
    v.sc = dsc;
    v.x = dx;
    v.y = dy;
    v.rows = rows;
    v.cols = cols;
    cudaEventRecord(s);
    for (int i = 0; i < iters; ++i)
      for (int m = 0; m < M; ++m) {
        v.x = dx + std::size_t(m) * cols;
        v.y = dy + std::size_t(m) * rows;
        CHECK(q8_gemv(v, 0) == cudaSuccess);
      }
    cudaEventRecord(e);
    CHECK(cudaEventSynchronize(e) == cudaSuccess);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, s, e);
    const double gbs_v = (double(w.size()) * M * iters / 1e9) / (ms / 1e3);
    std::printf("  gemv x%d %dx%d  %.2f ms / %d  %.1f GB/s (W reread M times)\n", M, rows, cols, ms, iters, gbs_v);
    cudaEventDestroy(s);
    cudaEventDestroy(e);
    cudaFree(dw);
    cudaFree(dsc);
    cudaFree(dx);
    cudaFree(dy);
    }
  }
  return failures ? 1 : 0;
}
