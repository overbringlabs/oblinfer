// Conversion quality of the optional FP8 storage of the MTP block (QWEN38_MTP_FP8=1): uploader.cpp
// re-encodes the block's eight big BF16 matrices to e4m3 with one per-tensor scale, decoder.cu runs
// fp8_gemv on them. Host only — no CUDA, no model files. The codec lives in model/mtp_fp8.h, which is
// the exact code the uploader calls, so this test exercises the shipping conversion path.
//
// Two checks and one report:
//   1. the header encoder against an independently written nearest-code reference on 100k values
//      (uniform, wide-range, log-uniform subnormals, and every exact halfway case);
//   2. the nearest-code error bound on the same values;
//   3. the per-tensor relmaxdev and a |delta| histogram for the block's eight matrices at
//      init-like Gaussian weights (std 0.02..0.3). The checkpoint's own amax is a GPU-side pass the
//      owner runs on supra; the amax here comes from the sample.
#include "arch/qwen38/model/model_data.h"
#include "arch/qwen38/model/mtp_fp8.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace qwen = oblinfer::arch::qwen38;
using S = qwen::Qwen38Shape;

#define CHECK(cond)                                                                          \
  do {                                                                                       \
    if (!(cond)) {                                                                           \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);          \
      std::exit(1);                                                                          \
    }                                                                                        \
  } while (0)

namespace {

// Independent reference: the nearest E4M3FN magnitude by exhaustive search over the 127 finite
// positive codes, an exact tie going to the even mantissa (round-to-nearest-even). Deliberately not
// the frexp/nearbyint construction the header uses, so a defect in that construction cannot hide.
std::uint8_t reference_e4m3(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint8_t sign = std::uint8_t((bits >> 24) & 0x80);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return std::uint8_t(sign | 0x7F);  // NaN
  const double a = std::fabs(double(value));
  int best = 0;
  double best_err = a;  // code 0 is the magnitude 0
  for (int code = 1; code <= 0x7E; ++code) {
    const double d =
        std::fabs(std::fabs(double(qwen::e4m3_code_to_float(std::uint8_t(code)))) - a);
    if (d < best_err || (d == best_err && (code & 1) == 0)) {
      best = code;
      best_err = d;
    }
  }
  return std::uint8_t(sign | std::uint8_t(best));
}

// Half a step at the value's own binade (three mantissa bits), half of 2^-9 below the smallest normal.
double delta_bound(double w, double scale) {
  const double q = std::fabs(w) / scale;
  if (q < 0x1p-6) return scale * 0x1p-10;
  int e = 0;
  std::frexp(q, &e);
  return scale * std::ldexp(1.0, e - 4);
}

// The 50/50 midpoints a round-to-nearest encoder is decided by: every adjacent pair of finite positive
// codes, sign applied both ways.
std::vector<float> halfway_cases() {
  std::vector<float> out;
  for (int code = 0; code < 0x7E; ++code) {
    const float lo = qwen::e4m3_code_to_float(std::uint8_t(code));
    const float hi = qwen::e4m3_code_to_float(std::uint8_t(code + 1));
    const float mid = (lo + hi) * 0.5f;
    out.push_back(mid);
    out.push_back(-mid);
  }
  return out;
}

struct Matrix {
  const char* name;
  std::uint64_t rows;
  std::uint64_t cols;
};

std::vector<Matrix> mtp_matrices() {
  const std::uint64_t h = S::HIDDEN, inter = S::INTERMEDIATE, q = S::Q_DIM, kv = S::KV_DIM;
  return {
      {"mtp.fc", h, 2 * h},
      {"mtp.layers.0.self_attn.q_proj", S::Q_PROJ_ROWS, h},
      {"mtp.layers.0.self_attn.k_proj", kv, h},
      {"mtp.layers.0.self_attn.v_proj", kv, h},
      {"mtp.layers.0.self_attn.o_proj", h, q},
      {"mtp.layers.0.mlp.gate_proj", inter, h},
      {"mtp.layers.0.mlp.up_proj", inter, h},
      {"mtp.layers.0.mlp.down_proj", h, inter},
  };
}

// One matrix's quality row at one init scale: sample, convert with the uploader's amax rule, report
// relmaxdev and the |delta| histogram in amax units.
void report_matrix(const Matrix& m, double std_dev, std::mt19937_64* rng, double* worst_dev) {
  constexpr std::uint64_t kSamples = 100000;
  std::normal_distribution<double> dist(0.0, std_dev);
  std::vector<float> w(kSamples);
  for (float& v : w) v = float(dist(*rng));

  float amax = 0.0f;
  for (const float v : w) amax = std::max(amax, std::fabs(v));
  const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;

  constexpr int kBins = 6;
  const double edges[kBins - 1] = {0x1p-9, 0x1p-8, 0x1p-7, 0x1p-6, 0x1p-5};
  std::uint64_t hist[kBins] = {};
  double max_dev = 0.0, sum_dev = 0.0;
  for (const float v : w) {
    const std::uint8_t code = qwen::float_to_e4m3_code(v / scale);
    const double deq = double(qwen::e4m3_code_to_float(code)) * double(scale);
    const double delta = std::fabs(deq - double(v));
    CHECK(delta <= delta_bound(double(v), double(scale)) * (1.0 + 1e-9));
    CHECK(code == reference_e4m3(v / scale));
    max_dev = std::max(max_dev, delta);
    sum_dev += delta;
    int bin = 0;
    while (bin < kBins - 1 && delta / double(amax) >= edges[bin]) ++bin;
    ++hist[bin];
  }
  const double relmax = double(amax) > 0.0 ? max_dev / double(amax) : 0.0;
  *worst_dev = std::max(*worst_dev, relmax);
  std::printf("  %-31s std=%.2f amax=%.5f relmaxdev=%.6f mean=%.6f | ", m.name, std_dev, double(amax),
              relmax, sum_dev / double(kSamples) / double(amax));
  for (int b = 0; b < kBins; ++b) {
    std::printf("%s%.1f%%", b == 0 ? "" : " ", 100.0 * double(hist[b]) / double(kSamples));
  }
  std::printf("  [bins <2^-9 .. <2^-5, then >=2^-5 of amax]\n");
}

}  // namespace

int main() {
  // ---- 1+2: the shipping encoder against the nearest-code reference, and its error bound.
  std::mt19937_64 rng(0x38'f8'5e'edULL);
  std::vector<float> probes;
  probes.reserve(100000 + 300);
  {
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    std::uniform_real_distribution<double> wide(-1000.0, 1000.0);
    std::uniform_real_distribution<double> log_exp(-20.0, 9.0);
    for (int i = 0; i < 60000; ++i) probes.push_back(float(unit(rng)));
    for (int i = 0; i < 20000; ++i) probes.push_back(float(wide(rng)));
    for (int i = 0; i < 20000; ++i) {
      const double v = std::ldexp(1.0, int(log_exp(rng)));
      probes.push_back(float((rng() & 1) ? v : -v));
    }
    const std::vector<float> mid = halfway_cases();
    probes.insert(probes.end(), mid.begin(), mid.end());
    // The format's edges: both zeros, the maximum and just past it, the overflow and subnormal tails.
    const float edges[] = {0.0f, -0.0f, 448.0f, -448.0f, 449.0f, 1e30f, -1e30f, 0x1p-20f, -0x1p-20f};
    probes.insert(probes.end(), std::begin(edges), std::end(edges));
  }
  CHECK(probes.size() >= 100000);
  for (const float v : probes) {
    const std::uint8_t code = qwen::float_to_e4m3_code(v);
    const std::uint8_t ref = reference_e4m3(v);
    if (code != ref) {
      std::fprintf(stderr, "reference mismatch at %.9g: header 0x%02X reference 0x%02X\n", double(v), code, ref);
      std::exit(1);
    }
    // The decode of the chosen code is the nearest magnitude, so the error is inside the half step —
    // except past the format maximum, where the encode saturates to 448 instead.
    if (std::fabs(v) <= 448.0f) {
      const double delta = std::fabs(double(qwen::e4m3_code_to_float(code)) - double(v));
      CHECK(delta <= delta_bound(double(v), 1.0) * (1.0 + 1e-9));
    }
  }
  // A tie is decided by parity: on every exact midpoint the chosen code's mantissa is even.
  std::uint64_t ties = 0;
  for (const float v : halfway_cases()) {
    const std::uint8_t code = qwen::float_to_e4m3_code(v);
    CHECK((code & 0x1) == 0 || std::fabs(v) >= 448.0f);
    ++ties;
  }
  // BF16 widening is the top half of the FP32 word: 1.0, 0.5, -2.5 round-trip their bit patterns.
  CHECK(qwen::bf16_bits_to_float(0x3F80) == 1.0f);
  CHECK(qwen::bf16_bits_to_float(0x3F00) == 0.5f);
  CHECK(qwen::bf16_bits_to_float(0xC020) == -2.5f);
  std::printf("codec: %zu probes match the nearest-code reference (%llu exact midpoints round to even)\n",
              probes.size(), static_cast<unsigned long long>(ties));

  // ---- 3: conversion quality of the block's eight matrices. Byte math first: the whole BF16 block
  // per span against the packed e4m3 half the uploader writes into the same slot offset.
  std::uint64_t values = 0;
  const std::vector<Matrix> matrices = mtp_matrices();
  for (const Matrix& m : matrices) values += m.rows * m.cols;
  // A span holds half the values: BF16 = one value's two bytes per element, e4m3 = one byte.
  std::printf("  %.1f M values: BF16 %.1f MB/span -> e4m3 %.1f MB/span (saves %.1f MB/span, %.1f MB both)\n",
              double(values) / 1e6, double(values) / 1e6, double(values) / 2e6, double(values) / 2e6,
              double(values) / 1e6);

  std::printf("\n|delta| distribution in amax units, 100k Gaussian samples per row:\n");
  double worst = 0.0;
  for (const double std_dev : {0.02, 0.05, 0.1, 0.2, 0.3}) {
    for (const Matrix& m : matrices) report_matrix(m, std_dev, &rng, &worst);
  }
  // The E4M3 spacing at the top binade is 2^-4 of a power of two; relative to an amax below 2^9 that
  // caps the observed worst case at 16/448 = 0.0357.
  CHECK(worst <= 16.0 / 448.0 * (1.0 + 1e-9));
  std::printf("\nworst relmaxdev over all rows: %.6f (format bound 16/448 = %.6f)\n", worst, 16.0 / 448.0);
  std::printf("OK\n");
  return 0;
}
