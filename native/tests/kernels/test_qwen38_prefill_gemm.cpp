// Parity unit for the ported prefill-width GEMM (kernels/prefill/prefill_gemm.*) against the shipped
// per-token decode kernels, on synthetic planes — the same data policy as kernels_qwen38_batch_gemv_bits:
// random bytes with e4m3 NaN patterns (0x7F/0xFF low-octet) excluded from scale arrays, so both paths
// decode identical finite numbers. Bounds: Ffma must match the scalar GEMV to 1e-5 of the output scale
// (fp32 reassociation); MmaF16 is the fp16-rounded operand path, bounded at 2e-3 (the sibling pack's
// measured class); Fp4Mma is launch-sane + finite here, its real bound belongs to the checkpoint run
// where per-tensor input_scale is honest. Three weight formats x two reference kernels. GPU, one card.
#include "common/test_util.h"

#include "arch/qwen38/kernels/prefill/prefill_gemm.h"
#include "kernels/dense/dense_ops.h"
#include "kernels/quant/gemv.h"


#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace oblinfer::test;
using namespace oblinfer::kernels;

namespace q38 = oblinfer::arch::qwen38::kernels;
using ull = unsigned long long;

namespace {

ull lcg(ull& s) {
  s = s * 6364136223846793005ull + 1442695040888963407ull;
  return s >> 11;
}

bool gpu_ok() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return false;
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  return p.major == 12;
}

std::uint8_t safe_scale_byte(ull& s) {
  std::uint8_t b = std::uint8_t(lcg(s) & 0xFFu);
  if ((b & 0x7Fu) == 0x7Fu) b ^= 0x08u;  // no e4m3 NaN in scale arrays
  return b;
}

struct Plane {
  std::vector<std::uint8_t> w;       // fp8 bytes | nvfp4 nibble pairs | bf16 pairs
  std::vector<std::uint8_t> scales;  // nvfp4: [rows, cols/16] e4m3 bytes
  std::vector<float> act;            // m x cols
};

Plane make_plane(int rows, int cols, int m, q38::PrefillWeight type, ull seed) {
  Plane p;
  ull s = seed;
  if (type == q38::PrefillWeight::Nvfp4) {
    p.w.assign(std::size_t(rows) * cols / 2, 0);
    p.scales.assign(std::size_t(rows) * (cols / 16), 0);
    for (auto& v : p.w) v = std::uint8_t(lcg(s) & 0xFFu);
    for (auto& v : p.scales) v = std::uint8_t(safe_scale_byte(s) & 0x7Fu);  // ue4m3 block scales are non-negative
  } else if (type == q38::PrefillWeight::Fp8) {
    p.w.assign(std::size_t(rows) * cols, 0);
    for (auto& v : p.w) v = safe_scale_byte(s);
  } else {
    p.w.assign(std::size_t(rows) * cols * 2, 0);
    for (std::size_t i = 0; i < p.w.size(); i += 2) {
      const float f = (float(lcg(s) % 2001u) - 1000.0f) / 500.0f;
      const std::uint16_t h = (std::uint16_t)((float)0);  // placeholder, filled via bf16 below
      (void)h;
      auto* dst = reinterpret_cast<__nv_bfloat16*>(&p.w[i]);
      *dst = __float2bfloat16(f);
    }
  }
  p.act.assign(std::size_t(m) * cols, 0.0f);
  for (auto& v : p.act) v = (float(lcg(s) % 2001u) - 1000.0f) / 500.0f;
  return p;
}

double rel_out_scale(const std::vector<float>& a, const std::vector<float>& b) {
  double maxab = 0.0, maxdiff = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    maxab = std::max(maxab, std::fabs(double(b[i])));
    maxdiff = std::max(maxdiff, std::fabs(double(a[i]) - double(b[i])));
  }
  return maxab > 0.0 ? maxdiff / maxab : maxdiff;
}

int failures = 0;
void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++failures;
}

// One comparison: tile-GEMM (mode) vs the scalar reference chain at m rows.
void run_case(int rows, int cols, int m, q38::PrefillWeight wt, q38::PrefillGemm mode, ull seed,
              bool use_staged = false) {
  Plane p = make_plane(rows, cols, m, wt, seed);
  const double wscale = wt == q38::PrefillWeight::Bf16 ? 1.0 : 0.01;  // gemv_bf16 carries no tensor scale
  void *dw = nullptr, *ds = nullptr, *dx = nullptr, *dy = nullptr, *dref = nullptr;
  cudaMalloc(&dw, p.w.size());
  cudaMemcpy(dw, p.w.data(), p.w.size(), cudaMemcpyHostToDevice);
  if (!p.scales.empty()) {
    cudaMalloc(&ds, p.scales.size());
    cudaMemcpy(ds, p.scales.data(), p.scales.size(), cudaMemcpyHostToDevice);
  }
  cudaMalloc(&dx, sizeof(float) * p.act.size());
  cudaMemcpy(dx, p.act.data(), sizeof(float) * p.act.size(), cudaMemcpyHostToDevice);
  cudaMalloc(&dy, sizeof(float) * std::size_t(m) * rows);
  cudaMalloc(&dref, sizeof(float) * std::size_t(m) * rows);
  q38::PrefillGemmArgs a;
  a.w = dw;
  a.scales = static_cast<std::uint8_t*>(ds);
  a.scale = float(wscale);
  a.x = static_cast<float*>(dx);
  a.y = static_cast<float*>(dy);
  a.rows = rows;
  a.cols = cols;
  a.m = m;
  a.type = wt;
  a.mode = mode;
  a.input_scale = 1.0f;
  if (mode == q38::PrefillGemm::Fp8Mma)
    a.input_scale = 0.005f;  // e4m3 saturates at 448: x in [-2,2] needs |x|/scale <= ~400.
  void* dstaged = nullptr;
  void* dscales = nullptr;
  if (use_staged) {
    if (mode == q38::PrefillGemm::MmaF16) {
      cudaMalloc(&dstaged, std::size_t(m) * cols * 2);
      q38::prefill_stage_f16(a.x, dstaged, m, cols, cols, nullptr);
      a.a_staged = dstaged;
    } else if (mode == q38::PrefillGemm::Fp8Mma) {
      cudaMalloc(&dstaged, std::size_t(m) * cols);
      q38::prefill_stage_fp8(a.x, static_cast<std::uint8_t*>(dstaged), m, cols, cols, 1.0f / a.input_scale, nullptr);
      a.a_staged = dstaged;
    } else if (mode == q38::PrefillGemm::Fp4Mma) {
      cudaMalloc(&dstaged, std::size_t(m) * cols / 2);
      cudaMalloc(&dscales, std::size_t(m) * (cols / 16));
      q38::prefill_stage_fp4(a.x, static_cast<std::uint8_t*>(dstaged), static_cast<std::uint8_t*>(dscales), m, cols,
                             cols, 1.0f / a.input_scale, nullptr);
      a.a_staged = dstaged;
      a.a_scales = static_cast<const std::uint8_t*>(dscales);
    }
  }
  const cudaError_t le = q38::prefill_gemm(a, nullptr);
  cudaDeviceSynchronize();
  const std::string tag = std::to_string(rows) + "x" + std::to_string(cols) + " m" + std::to_string(m) +
                          " wt" + std::to_string(int(wt)) + " mode" + std::to_string(int(mode)) +
                          (use_staged ? " staged" : "");
  if (le != cudaSuccess) {
    expect(false, "launch " + tag + ": " + cudaGetErrorString(le));
    goto done;
  }
  {
    // reference chain: the shipped scalar GEMV per row
    for (int r = 0; r < m; ++r) {
      if (wt == q38::PrefillWeight::Fp8) {
        quant::Fp8GemvArgs g;
        g.w = static_cast<const std::uint8_t*>(dw);
        g.scale = float(wscale);
        g.x = static_cast<const float*>(dx) + std::size_t(r) * cols;
        g.y = static_cast<float*>(dref) + std::size_t(r) * rows;
        g.rows = rows;
        g.cols = cols;
        if (quant::fp8_gemv(g, nullptr) != cudaSuccess) {
          expect(false, "ref launch " + tag);
          goto done;
        }
      } else if (wt == q38::PrefillWeight::Bf16) {
        if (dense::gemv_bf16(static_cast<const __nv_bfloat16*>(dw), static_cast<const float*>(dx) +
                                                                            std::size_t(r) * cols,
                             static_cast<float*>(dref) + std::size_t(r) * rows, rows, cols,
                             nullptr) != cudaSuccess) {
          expect(false, "ref launch " + tag);
          goto done;
        }
      } else {
        quant::Nvfp4GemvArgs g;
        g.w = static_cast<const std::uint8_t*>(dw);
        g.scales = static_cast<const std::uint8_t*>(ds);
        g.scale = float(wscale);
        g.x = static_cast<const float*>(dx) + std::size_t(r) * cols;
        g.y = static_cast<float*>(dref) + std::size_t(r) * rows;
        g.rows = rows;
        g.cols = cols;
        if (quant::nvfp4_gemv(g, nullptr) != cudaSuccess) {
          expect(false, "ref launch " + tag);
          goto done;
        }
      }
    }
    cudaDeviceSynchronize();
    {
      std::vector<float> got(std::size_t(m) * rows), want(std::size_t(m) * rows);
      cudaMemcpy(got.data(), dy, sizeof(float) * got.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(want.data(), dref, sizeof(float) * want.size(), cudaMemcpyDeviceToHost);
      bool finite = true;
      for (float v : got) finite = finite && std::isfinite(v);
      const double rel = rel_out_scale(got, want);
      if (mode == q38::PrefillGemm::Fp4Mma) {
        expect(finite && rel <= 0.25, "fp4 <=0.25 " + tag + " rel=" + std::to_string(rel));
      } else if (mode == q38::PrefillGemm::Fp8Mma) {
        // by the measured value; the margin audit in the model run is the real gate.
        expect(finite && rel <= 5e-2, "mma-fp8 <=5e-2 " + tag + " rel=" + std::to_string(rel));
      } else if (mode == q38::PrefillGemm::MmaF16) {
        expect(finite && rel <= 2e-3, "mma-f16 <=2e-3 " + tag + " rel=" + std::to_string(rel));
      } else {
        expect(finite && rel <= 1e-5, "ffma <=1e-5 " + tag + " rel=" + std::to_string(rel));
      }
    }
  }
done:
  if (dstaged) cudaFree(dstaged);
  if (dscales) cudaFree(dscales);
  cudaFree(dw);
  cudaFree(ds);
  cudaFree(dx);
  cudaFree(dy);
  cudaFree(dref);
}

int run_bench() {
  cudaDeviceProp p{};
  cudaGetDeviceProperties(&p, 0);
  std::printf("prefill_gemm bench on %s (%d SMs)\n", p.name, p.multiProcessorCount);
  struct BShape { const char* name; int rows, cols; q38::PrefillWeight wt; };
  const BShape shapes[] = {
      {"mlp_gate_up", 8704, 5120, q38::PrefillWeight::Nvfp4},
      {"mlp_down", 5120, 8704, q38::PrefillWeight::Nvfp4},
      {"gdn_qkv", 5120, 5120, q38::PrefillWeight::Fp8},
      {"gdn_out", 5120, 3072, q38::PrefillWeight::Fp8},
      {"attn_q", 6144, 5120, q38::PrefillWeight::Fp8},
  };
  for (int m : {128, 256, 512}) {
    std::printf("\n--- M = %d ---\n", m);
    for (const auto& sh : shapes) {
      Plane pl = make_plane(sh.rows, sh.cols, m, sh.wt, 0x1234567ull);
      void *dw = nullptr, *ds = nullptr, *dx = nullptr, *dy = nullptr;
      void *daf16 = nullptr, *dafp8 = nullptr, *dafp4 = nullptr, *das4 = nullptr;
      cudaMalloc(&dw, pl.w.size());
      cudaMemcpy(dw, pl.w.data(), pl.w.size(), cudaMemcpyHostToDevice);
      if (!pl.scales.empty()) {
        cudaMalloc(&ds, pl.scales.size());
        cudaMemcpy(ds, pl.scales.data(), pl.scales.size(), cudaMemcpyHostToDevice);
      }
      cudaMalloc(&dx, sizeof(float) * pl.act.size());
      cudaMemcpy(dx, pl.act.data(), sizeof(float) * pl.act.size(), cudaMemcpyHostToDevice);
      cudaMalloc(&dy, sizeof(float) * std::size_t(m) * sh.rows);
      cudaMalloc(&daf16, std::size_t(m) * sh.cols * 2);
      cudaMalloc(&dafp8, std::size_t(m) * sh.cols);
      cudaMalloc(&dafp4, std::size_t(m) * sh.cols / 2);
      cudaMalloc(&das4, std::size_t(m) * (sh.cols / 16));
      q38::prefill_stage_f16(static_cast<const float*>(dx), daf16, m, sh.cols, sh.cols, nullptr);
      q38::prefill_stage_fp8(static_cast<const float*>(dx), static_cast<std::uint8_t*>(dafp8), m, sh.cols, sh.cols,
                             200.0f, nullptr);
      q38::prefill_stage_fp4(static_cast<const float*>(dx), static_cast<std::uint8_t*>(dafp4),
                             static_cast<std::uint8_t*>(das4), m, sh.cols, sh.cols, 1.0f, nullptr);

      auto time_one = [&](const char* label, q38::PrefillGemm mode, const void* ast, const std::uint8_t* asc) {
        q38::PrefillGemmArgs a;
        a.w = dw; a.scales = static_cast<std::uint8_t*>(ds); a.scale = 0.01f;
        a.x = static_cast<const float*>(dx); a.y = static_cast<float*>(dy);
        a.rows = sh.rows; a.cols = sh.cols; a.m = m; a.type = sh.wt; a.mode = mode;
        a.a_staged = ast; a.a_scales = asc;
        a.input_scale = (mode == q38::PrefillGemm::Fp8Mma) ? 0.005f : 1.0f;
        for (int i = 0; i < 3; ++i) q38::prefill_gemm(a, nullptr);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        constexpr int kIters = 20;
        cudaEventRecord(e0);
        for (int i = 0; i < kIters; ++i) q38::prefill_gemm(a, nullptr);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        const double us = (ms * 1000.0) / kIters;
        const double tflops = (2.0 * double(m) * sh.rows * sh.cols) / (us * 1e6);
        std::printf("  %-12s %-12s %7.1f us  %6.1f TF/s\n", sh.name, label, us, tflops);
      };
      if (sh.wt == q38::PrefillWeight::Nvfp4) {
        time_one("W4A16-unst", q38::PrefillGemm::MmaF16, nullptr, nullptr);
        time_one("W4A16-stg",  q38::PrefillGemm::MmaF16, daf16, nullptr);
        time_one("W4A4-unst",  q38::PrefillGemm::Fp4Mma, nullptr, nullptr);
        time_one("W4A4-stg",   q38::PrefillGemm::Fp4Mma, dafp4, static_cast<const std::uint8_t*>(das4));
      } else {
        time_one("W8A16-unst", q38::PrefillGemm::MmaF16, nullptr, nullptr);
        time_one("W8A16-stg",  q38::PrefillGemm::MmaF16, daf16, nullptr);
        time_one("W8A8-unst",  q38::PrefillGemm::Fp8Mma, nullptr, nullptr);
        time_one("W8A8-stg",   q38::PrefillGemm::Fp8Mma, dafp8, nullptr);
      }
      cudaFree(dw); if (ds) cudaFree(ds); cudaFree(dx); cudaFree(dy);
      cudaFree(daf16); cudaFree(dafp8); cudaFree(dafp4); cudaFree(das4);
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (!gpu_ok()) {
    std::printf("skip: needs an sm_120 card\n");
    return kSkip;
  }
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) return run_bench();
  }
  const struct {
    int rows, cols, m;
  } shapes[] = {{1024, 512, 64}, {5120, 5120, 8}, {5120, 5120, 64}, {10240, 5120, 128}, {512, 512, 512}};
  for (const auto& sh : shapes) {
    for (q38::PrefillWeight wt : {q38::PrefillWeight::Fp8, q38::PrefillWeight::Bf16, q38::PrefillWeight::Nvfp4}) {
      for (q38::PrefillGemm mode : {q38::PrefillGemm::Ffma, q38::PrefillGemm::MmaF16, q38::PrefillGemm::Fp8Mma,
                                    q38::PrefillGemm::Fp4Mma}) {
        if (wt == q38::PrefillWeight::Bf16 && mode != q38::PrefillGemm::Ffma) continue;
        if (mode == q38::PrefillGemm::Fp8Mma && wt != q38::PrefillWeight::Fp8) continue;
        if (mode == q38::PrefillGemm::Fp4Mma && wt != q38::PrefillWeight::Nvfp4) continue;
        run_case(sh.rows, sh.cols, sh.m, wt, mode, 0xBADD5EEDull + ull(sh.rows) * 131 + ull(sh.m), false);
        if (mode != q38::PrefillGemm::Ffma) {
          run_case(sh.rows, sh.cols, sh.m, wt, mode, 0xBADD5EEDull + ull(sh.rows) * 131 + ull(sh.m), true);
        }
      }
    }
  }
  std::printf(failures == 0 ? "ALL PASS\n" : "FAILURES\n");
  return failures == 0 ? 0 : 1;
}
