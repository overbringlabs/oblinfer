// Decode GEMV over the checkpoint's quantized weights: FP8 e4m3 with a per-tensor scale, and NVFP4 e2m1 with
// e4m3 block scales every 16 columns. The CPU references decode the same bytes, so the comparison pins both
// the byte order and the maths. Host halves run everywhere; the CUDA comparison runs on sm_120.
#include "common/test_util.h"

#include "kernels/quant/gemv.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

using namespace oblinfer::test;

namespace {

namespace quant = oblinfer::kernels::quant;

bool close(const char* tag, const std::vector<float>& got, const std::vector<float>& ref, double tol) {
  double worst = 0.0, rms = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    worst = std::max(worst, std::fabs(double(got[i]) - double(ref[i])));
    rms += double(ref[i]) * double(ref[i]);
  }
  rms = std::sqrt(rms / double(ref.size()));
  const double ratio = worst / (rms > 1e-12 ? rms : 1.0);
  const bool ok = ratio <= tol;
  std::printf("%s %s: max_abs=%.3e rms(ref)=%.3e ratio=%.3e (tol %.1e)\n", ok ? "PASS" : "FAIL", tag, worst, rms,
              ratio, tol);
  return ok;
}

bool have_matching_gpu() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return false;
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  if (p.major != 12 || p.minor != 0) {
    std::printf("skip CUDA comparison: %s is sm_%d%d, the kernel builds for sm_120a\n", p.name, p.major, p.minor);
    return false;
  }
  return true;
}

// Closed-form checks of the two CPU decoders against values of the formats.
bool decoder_checks() {
  bool ok = true;
  // e4m3: 1.0 (0x38), 2.0 (0x40), 0.5 (0x30), 448 (0x7E), -1.0 (0xB8), smallest subnormal (0x01 = 2^-9).
  const std::pair<std::uint8_t, float> cases[] = {
      {0x38, 1.0f}, {0x40, 2.0f}, {0x30, 0.5f}, {0x7E, 448.0f}, {0xB8, -1.0f}, {0x01, 1.0f / 512.0f}};
  for (const auto& [code, want] : cases) {
    if (std::fabs(quant::fp8_e4m3_to_float(code) - want) > 1e-7f) {
      std::printf("FAIL e4m3 0x%02X: got %f want %f\n", code, quant::fp8_e4m3_to_float(code), want);
      ok = false;
    }
  }
  // e2m1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives.
  const float mags[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  for (int c = 0; c < 8; ++c) {
    if (quant::e2m1_to_float(std::uint8_t(c)) != mags[c]) ok = false;
    if (quant::e2m1_to_float(std::uint8_t(c | 0x8)) != -mags[c]) ok = false;
  }
  std::printf("%s decoder tables\n", ok ? "PASS" : "FAIL");
  return ok;
}

bool fp8_case(bool cuda) {
  const int rows = 64, cols = 2048;  // in_proj_qkv rows scaled down; the column count is the real one
  Rng rng(21);
  std::vector<std::uint8_t> w(std::size_t(rows) * cols);
  for (auto& b : w) b = std::uint8_t(rng.uniform() * 255.0);
  std::vector<float> x(cols), ref(rows), got(rows);
  for (auto& v : x) v = float(rng.normal());
  const float scale = 0.0123f;

  quant::Fp8GemvArgs a;
  a.w = w.data();
  a.scale = scale;
  a.x = x.data();
  a.y = ref.data();
  a.rows = rows;
  a.cols = cols;
  quant::fp8_gemv_cpu(a);
  if (!cuda) return true;

  DeviceArray<std::uint8_t> dw(w);
  DeviceArray<float> dx(x), dy(rows);
  quant::Fp8GemvArgs d;
  d.w = dw.get();
  d.scale = scale;
  d.x = dx.get();
  d.y = dy.get();
  d.rows = rows;
  d.cols = cols;
  if (quant::fp8_gemv(d, nullptr) != cudaSuccess) {
    std::printf("FAIL fp8 launch\n");
    return false;
  }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  got = dy.download();
  return close("cuda fp8 gemv", got, ref, 1e-3);
}

// The unsloth NVFP4 export's FP8 form: a BF16 scale per output row instead of the per-tensor scalar.
// The same bytes through both paths must agree row by row, each row scaled by its own factor.
bool fp8_row_scales_case(bool cuda) {
  const int rows = 64, cols = 2048;
  Rng rng(23);
  std::vector<std::uint8_t> w(std::size_t(rows) * cols);
  for (auto& b : w) b = std::uint8_t(rng.uniform() * 255.0);
  std::vector<float> x(cols), ref(rows), got(rows);
  for (auto& v : x) v = float(rng.normal());
  std::vector<__nv_bfloat16> rs(rows);
  for (auto& v : rs) v = __float2bfloat16(0.002f + 0.02f * rng.uniform());

  quant::Fp8GemvArgs a;
  a.w = w.data();
  a.scale = 1.0f;  // ignored when row_scales is set
  a.row_scales = rs.data();
  a.x = x.data();
  a.y = ref.data();
  a.rows = rows;
  a.cols = cols;
  quant::fp8_gemv_cpu(a);
  if (!cuda) return true;

  DeviceArray<std::uint8_t> dw(w);
  DeviceArray<__nv_bfloat16> drs(rs);
  DeviceArray<float> dx(x), dy(rows);
  quant::Fp8GemvArgs d;
  d.w = dw.get();
  d.scale = 1.0f;
  d.row_scales = drs.get();
  d.x = dx.get();
  d.y = dy.get();
  d.rows = rows;
  d.cols = cols;
  if (quant::fp8_gemv(d, nullptr) != cudaSuccess) {
    std::printf("FAIL fp8 row-scales launch\n");
    return false;
  }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  std::vector<__nv_bfloat16> back = drs.download();
  for (int r = 0; r < rows; ++r)
    if (__bfloat162float(back[r]) != __bfloat162float(rs[r])) {
      std::printf("FAIL fp8 row-scales upload row %d\n", r);
      return false;
    }
  got = dy.download();
  return close("cuda fp8 gemv row scales", got, ref, 1e-3);
}

bool nvfp4_case(bool cuda) {
  const int rows = 512, cols = 2048;  // one expert's gate_proj
  Rng rng(22);
  std::vector<std::uint8_t> w(std::size_t(rows) * cols / 2);
  for (auto& b : w) b = std::uint8_t(rng.uniform() * 255.0);
  std::vector<std::uint8_t> s(std::size_t(rows) * cols / 16);
  for (auto& b : s) b = std::uint8_t(0x30 + rng.uniform() * 0x0F);  // e4m3 codes near 0.5..~1.9
  std::vector<float> x(cols), ref(rows), got(rows);
  for (auto& v : x) v = float(rng.normal());
  const float scale2 = 0.0034f;

  quant::Nvfp4GemvArgs a;
  a.w = w.data();
  a.scales = s.data();
  a.scale = scale2;
  a.x = x.data();
  a.y = ref.data();
  a.rows = rows;
  a.cols = cols;
  quant::nvfp4_gemv_cpu(a);
  if (!cuda) return true;

  DeviceArray<std::uint8_t> dw(w), ds(s);
  DeviceArray<float> dx(x), dy(rows);
  quant::Nvfp4GemvArgs d;
  d.w = dw.get();
  d.scales = ds.get();
  d.scale = scale2;
  d.x = dx.get();
  d.y = dy.get();
  d.rows = rows;
  d.cols = cols;
  if (quant::nvfp4_gemv(d, nullptr) != cudaSuccess) {
    std::printf("FAIL nvfp4 launch\n");
    return false;
  }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  got = dy.download();
  return close("cuda nvfp4 gemv", got, ref, 1e-3);
}

// FP8 dense quality at the lm_head shape: quantize a BF16 weight to e4m3 per-row, run fp8_gemv, compare to the
// BF16 golden (the exact dot over the stored BF16). Reports the relative RMS error, the max relative error, the
// softmax KL, and top-1/top-5 agreement. On synthetic Gaussian weights the logits are near-uniform so top-1 is
// a luck floor and KL is small by construction; the meaningful bar here is the arithmetic error (relrms), which
// e4m3 should hold to ~1-2% per row-scaled dot. The real argmax-quality gate is the full model (increment 2).
bool fp8_quality_case(bool cuda) {
  if (!cuda) { std::printf("skip fp8_quality_case: needs sm_120\n"); return true; }
  Rng rng(21);
  const int rows = 32768, cols = 2048;
  std::vector<__nv_bfloat16> w(std::size_t(rows) * cols);
  for (auto& v : w) v = __float2bfloat16(float(rng.normal()));
  std::vector<float> x(cols);
  for (auto& v : x) v = float(rng.normal());
  std::vector<float> y_ref(rows);
  for (int r = 0; r < rows; ++r) {
    double acc = 0.0;
    const __nv_bfloat16* wr = w.data() + std::size_t(r) * cols;
    for (int c = 0; c < cols; ++c) acc += double(__bfloat162float(wr[c])) * double(x[c]);
    y_ref[r] = float(acc);
  }
  DeviceArray<__nv_bfloat16> dw(w);
  DeviceArray<float> dx(x);
  DeviceArray<std::uint8_t> codes(std::size_t(rows) * cols);
  DeviceArray<__nv_bfloat16> scales(rows);
  DeviceArray<float> dy(rows);
  if (quant::quantize_bf16_to_fp8_rows(dw.get(), codes.get(), scales.get(), rows, cols, nullptr) != cudaSuccess) {
    std::printf("FAIL quantize launch\n");
    return false;
  }
  quant::Fp8GemvArgs a;
  a.w = codes.get();
  a.row_scales = scales.get();
  a.x = dx.get();
  a.y = dy.get();
  a.rows = rows;
  a.cols = cols;
  if (quant::fp8_gemv(a, nullptr) != cudaSuccess) { std::printf("FAIL fp8 gemv launch\n"); return false; }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  const std::vector<float> y_fp8 = dy.download();

  double maxrel = 0.0, sumsq_err = 0.0, sumsq_ref = 0.0;
  for (int r = 0; r < rows; ++r) {
    const double e = double(y_fp8[r]) - y_ref[r];
    sumsq_err += e * e;
    sumsq_ref += double(y_ref[r]) * y_ref[r];
    if (std::fabs(y_ref[r]) > 1e-3) maxrel = std::max(maxrel, std::fabs(e) / std::fabs(double(y_ref[r])));
  }
  const double relrms = std::sqrt(sumsq_err / sumsq_ref);
  auto softmax = [](const std::vector<float>& v) {
    std::vector<float> p(v.size());
    double m = -1e30;
    for (float z : v) m = std::max(m, double(z));
    double s = 0;
    for (size_t i = 0; i < v.size(); ++i) { p[i] = float(std::exp(double(v[i]) - m)); s += p[i]; }
    for (auto& z : p) z = float(z / s);
    return p;
  };
  const std::vector<float> pr = softmax(y_ref), pf = softmax(y_fp8);
  double kl = 0.0;
  for (int r = 0; r < rows; ++r)
    if (pr[r] > 1e-12) kl += double(pr[r]) * std::log(double(pr[r]) / std::max(double(pf[r]), 1e-30));
  auto argmax = [](const std::vector<float>& v) {
    int b = 0;
    for (int i = 1; i < int(v.size()); ++i) if (v[i] > v[b]) b = i;
    return b;
  };
  const bool top1 = argmax(y_ref) == argmax(y_fp8);
  std::printf("fp8 dense quality (lm_head-like %dx%d): relrms=%.3e maxrel=%.3e KL(ref||fp8)=%.3e top1=%s\n", rows,
              cols, relrms, maxrel, kl, top1 ? "match" : "differ(synthetic floor)");
  const bool ok = relrms < 0.05 && kl < 0.05;
  std::printf("%s fp8 dense quality bar (relrms<0.05, KL<0.05)\n", ok ? "PASS" : "FAIL");
  return ok;
}

// MXFP6 (e2m3 + block-32 UE8M0) at a GDN/QSA-projection shape: quantize a BF16 matrix, run mxfp6_gemv, and
// compare to the exact BF16 dot. The block-32 scale is finer than the per-row FP8 scale, so the per-GEMV
// relative error should be at or below FP8's; C1 measures this tier as model-level zero-loss (HE 155/164 >
// ref 152/164). Also cross-checks the device GEMV against the CPU reference on the same codes.
bool mxfp6_quality_case(bool cuda) {
  if (!cuda) { std::printf("skip mxfp6_quality_case: needs sm_120\n"); return true; }
  Rng rng(22);
  const int rows = 32768, cols = 2048;  // cols % 32 == 0
  std::vector<__nv_bfloat16> w(std::size_t(rows) * cols);
  for (auto& v : w) v = __float2bfloat16(float(rng.normal()));
  std::vector<float> x(cols);
  for (auto& v : x) v = float(rng.normal());
  std::vector<float> y_ref(rows);
  for (int r = 0; r < rows; ++r) {
    double acc = 0.0;
    const __nv_bfloat16* wr = w.data() + std::size_t(r) * cols;
    for (int c = 0; c < cols; ++c) acc += double(__bfloat162float(wr[c])) * double(x[c]);
    y_ref[r] = float(acc);
  }
  DeviceArray<__nv_bfloat16> dw(w);
  DeviceArray<float> dx(x);
  DeviceArray<std::uint8_t> codes(std::size_t(rows) * cols);
  DeviceArray<std::uint8_t> scales(std::size_t(rows) * (cols / 32));
  if (quant::quantize_bf16_to_mxfp6_rows(dw.get(), codes.get(), scales.get(), rows, cols, nullptr) != cudaSuccess) {
    std::printf("FAIL mxfp6 quantize launch\n");
    return false;
  }
  DeviceArray<float> dy(rows);
  quant::Mxfp6GemvArgs a;
  a.w = codes.get();
  a.scales = scales.get();
  a.x = dx.get();
  a.y = dy.get();
  a.rows = rows;
  a.cols = cols;
  if (quant::mxfp6_gemv(a, nullptr) != cudaSuccess) { std::printf("FAIL mxfp6 gemv launch\n"); return false; }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  const std::vector<float> y_m = dy.download();

  double sumsq_err = 0.0, sumsq_ref = 0.0;
  for (int r = 0; r < rows; ++r) {
    const double e = double(y_m[r]) - y_ref[r];
    sumsq_err += e * e;
    sumsq_ref += double(y_ref[r]) * y_ref[r];
  }
  const double relrms = std::sqrt(sumsq_err / sumsq_ref);
  auto softmax = [](const std::vector<float>& v) {
    std::vector<float> p(v.size());
    double m = -1e30;
    for (float z : v) m = std::max(m, double(z));
    double s = 0;
    for (size_t i = 0; i < v.size(); ++i) { p[i] = float(std::exp(double(v[i]) - m)); s += p[i]; }
    for (auto& z : p) z = float(z / s);
    return p;
  };
  const std::vector<float> pr = softmax(y_ref), pm = softmax(y_m);
  double kl = 0.0;
  for (int r = 0; r < rows; ++r)
    if (pr[r] > 1e-12) kl += double(pr[r]) * std::log(double(pr[r]) / std::max(double(pm[r]), 1e-30));

  // Device-vs-CPU on the same codes: fp32 warp-reduce vs fp64 sequential differ only by float rounding.
  const std::vector<std::uint8_t> hc = codes.download(), hs = scales.download();
  std::vector<float> yc(rows);
  quant::Mxfp6GemvArgs ca;
  ca.w = hc.data();
  ca.scales = hs.data();
  ca.x = x.data();
  ca.y = yc.data();
  ca.rows = rows;
  ca.cols = cols;
  quant::mxfp6_gemv_cpu(ca);
  double max_dev = 0.0, ref_scale = 0.0;
  for (int r = 0; r < rows; ++r) {
    max_dev = std::max(max_dev, std::fabs(double(yc[r]) - double(y_m[r])));
    ref_scale = std::max(ref_scale, std::fabs(double(y_ref[r])));
  }
  std::printf("mxfp6 dense quality (%dx%d): relrms=%.3e KL=%.3e device-vs-cpu max_abs=%.3e (ref scale %.1f)\n", rows,
              cols, relrms, kl, max_dev, ref_scale);
  const bool ok = relrms < 0.03 && kl < 0.03 && max_dev < 1e-2 * ref_scale;
  std::printf("%s mxfp6 quality bar (relrms<0.03, KL<0.03, dev==cpu)\n", ok ? "PASS" : "FAIL");
  return ok;
}

// MXFP8 (e4m3 + block-32 UE8M0) at a shared-expert shape. C1: per-row FP8 is -1.50% GSM8K on the shared
// expert; the block-32 scale restores it. Same e4m3 elements as fp8_gemv, finer scale. Cross-checks device vs
// CPU and reports the error profile.
bool mxfp8_quality_case(bool cuda) {
  if (!cuda) { std::printf("skip mxfp8_quality_case: needs sm_120\n"); return true; }
  Rng rng(23);
  const int rows = 14336, cols = 2048;  // a shared-expert MLP shape
  std::vector<__nv_bfloat16> w(std::size_t(rows) * cols);
  for (auto& v : w) v = __float2bfloat16(float(rng.normal()));
  std::vector<float> x(cols);
  for (auto& v : x) v = float(rng.normal());
  std::vector<float> y_ref(rows);
  for (int r = 0; r < rows; ++r) {
    double acc = 0.0;
    const __nv_bfloat16* wr = w.data() + std::size_t(r) * cols;
    for (int c = 0; c < cols; ++c) acc += double(__bfloat162float(wr[c])) * double(x[c]);
    y_ref[r] = float(acc);
  }
  DeviceArray<__nv_bfloat16> dw(w);
  DeviceArray<float> dx(x);
  DeviceArray<std::uint8_t> codes(std::size_t(rows) * cols);
  DeviceArray<std::uint8_t> scales(std::size_t(rows) * (cols / 32));
  if (quant::quantize_bf16_to_mxfp8_rows(dw.get(), codes.get(), scales.get(), rows, cols, nullptr) != cudaSuccess) {
    std::printf("FAIL mxfp8 quantize launch\n");
    return false;
  }
  DeviceArray<float> dy(rows);
  quant::Mxfp8GemvArgs a;
  a.w = codes.get();
  a.scales = scales.get();
  a.x = dx.get();
  a.y = dy.get();
  a.rows = rows;
  a.cols = cols;
  if (quant::mxfp8_gemv(a, nullptr) != cudaSuccess) { std::printf("FAIL mxfp8 gemv launch\n"); return false; }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  const std::vector<float> y_m = dy.download();
  double sumsq_err = 0.0, sumsq_ref = 0.0;
  for (int r = 0; r < rows; ++r) {
    const double e = double(y_m[r]) - y_ref[r];
    sumsq_err += e * e;
    sumsq_ref += double(y_ref[r]) * y_ref[r];
  }
  const double relrms = std::sqrt(sumsq_err / sumsq_ref);
  const std::vector<std::uint8_t> hc = codes.download(), hs = scales.download();
  std::vector<float> yc(rows);
  quant::Mxfp8GemvArgs ca;
  ca.w = hc.data();
  ca.scales = hs.data();
  ca.x = x.data();
  ca.y = yc.data();
  ca.rows = rows;
  ca.cols = cols;
  quant::mxfp8_gemv_cpu(ca);
  double max_dev = 0.0, ref_scale = 0.0;
  for (int r = 0; r < rows; ++r) {
    max_dev = std::max(max_dev, std::fabs(double(yc[r]) - double(y_m[r])));
    ref_scale = std::max(ref_scale, std::fabs(double(y_ref[r])));
  }
  std::printf("mxfp8 dense quality (%dx%d): relrms=%.3e device-vs-cpu max_abs=%.3e (ref scale %.1f)\n", rows, cols,
              relrms, max_dev, ref_scale);
  const bool ok = relrms < 0.03 && max_dev < 1e-2 * ref_scale;
  std::printf("%s mxfp8 quality bar (relrms<0.03, dev==cpu)\n", ok ? "PASS" : "FAIL");
  return ok;
}

}  // namespace

int main() {
  bool ok = decoder_checks();
  const bool cuda = have_matching_gpu();
  if (!cuda) std::printf("skip CUDA comparison: needs sm_120\n");
  ok &= fp8_case(cuda);
  ok &= fp8_row_scales_case(cuda);
  ok &= nvfp4_case(cuda);
  ok &= fp8_quality_case(cuda);
  ok &= mxfp6_quality_case(cuda);
  ok &= mxfp8_quality_case(cuda);
  if (ok) std::printf("ALL PASS\n");
  return ok ? 0 : 1;
}
