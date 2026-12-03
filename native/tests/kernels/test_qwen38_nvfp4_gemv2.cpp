// qwen38 NVFP4 decode GEMV variants against the shared quant unit: the constant-LUT decode (V2) must be
// bitwise-equal to quant::nvfp4_gemv for every row of a 4096 x 5120 stream, and the block-per-lane
// restructure (V3) may differ by rounding only. Both are then timed against the shared nvfp4 kernel and
// the shared fp8 kernel, once over matched weight bytes and once over matched column count. Synthetic
// bytes, no checkpoint, one sm_120 card.
#include "common/test_util.h"

#include "kernels/quant/gemv.h"
#include "kernels/quant/nvfp4_gemv2.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

using namespace oblinfer::test;

namespace {

namespace quant = oblinfer::kernels::quant;
namespace q38 = oblinfer::arch::qwen38::kernels;

using Launch = std::function<cudaError_t()>;

struct Bench {
  const char* name = "";
  Launch launch;
  double bytes = 0.0;  // weight bytes streamed by one launch
  double elems = 0.0;  // weight elements consumed by one launch
};

// Rounds interleave every kernel, so all of them meet the same clock state; each keeps its best round.
std::vector<double> time_kernels(std::vector<Bench>& benches, int reps, int rounds = 5) {
  for (int i = 0; i < 10; ++i) {
    for (const Bench& b : benches) OBLINFER_TEST_CUDA(b.launch());
  }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  std::vector<double> best(benches.size(), 1e30);
  cudaEvent_t begin, end;
  OBLINFER_TEST_CUDA(cudaEventCreate(&begin));
  OBLINFER_TEST_CUDA(cudaEventCreate(&end));
  for (int r = 0; r < rounds; ++r) {
    for (std::size_t k = 0; k < benches.size(); ++k) {
      OBLINFER_TEST_CUDA(cudaEventRecord(begin));
      for (int i = 0; i < reps; ++i) OBLINFER_TEST_CUDA(benches[k].launch());
      OBLINFER_TEST_CUDA(cudaEventRecord(end));
      OBLINFER_TEST_CUDA(cudaEventSynchronize(end));
      float ms = 0.0f;
      OBLINFER_TEST_CUDA(cudaEventElapsedTime(&ms, begin, end));
      best[k] = std::min(best[k], double(ms) / double(reps));
    }
  }
  OBLINFER_TEST_CUDA(cudaEventDestroy(begin));
  OBLINFER_TEST_CUDA(cudaEventDestroy(end));
  return best;
}

// The device tables against the shared scalar decoders, over every code (0x7F/0xFF included: the
// reference maps the two NaN codes to 0 and the table must come out the same).
bool lut_checks() {
  std::vector<float> e2m1(16), e4m3(256);
  if (q38::nvfp4_gemv2_copy_luts(e2m1.data(), e4m3.data()) != cudaSuccess) {
    std::printf("FAIL copy luts\n");
    return false;
  }
  bool ok = true;
  for (int c = 0; c < 16; ++c) {
    if (e2m1[c] != quant::e2m1_to_float(std::uint8_t(c))) {
      std::printf("FAIL e2m1 lut[%d]=%g want %g\n", c, e2m1[c],
                  quant::e2m1_to_float(std::uint8_t(c)));
      ok = false;
    }
  }
  for (int c = 0; c < 256; ++c) {
    const float want = quant::fp8_e4m3_to_float(std::uint8_t(c));
    if (e4m3[c] != want) {
      std::printf("FAIL e4m3 lut[0x%02X]=%g want %g\n", c, e4m3[c], want);
      ok = false;
    }
  }
  std::printf("%s constant tables match the shared decoders (16 e2m1, 256 e4m3)\n",
              ok ? "PASS" : "FAIL");
  return ok;
}

struct Case {
  int rows = 0;
  int cols = 0;
  std::vector<std::uint8_t> w;
  std::vector<std::uint8_t> scales;
  std::vector<float> x;
};

// Random e2m1 bytes (every code is a valid e2m1 value) and random e4m3 scale bytes with the two NaN
// codes skipped, so a scale never reads back as the reference's 0.
Case make_case(int rows, int cols, std::uint64_t seed) {
  Rng rng(seed);
  Case c;
  c.rows = rows;
  c.cols = cols;
  c.w.resize(std::size_t(rows) * cols / 2);
  for (auto& b : c.w) b = std::uint8_t(rng.uniform() * 256.0);
  c.scales.resize(std::size_t(rows) * cols / 16);
  for (auto& b : c.scales) {
    std::uint8_t v = std::uint8_t(rng.uniform() * 256.0);
    while (v == 0x7F || v == 0xFF) v = std::uint8_t(rng.uniform() * 256.0);
    b = v;
  }
  c.x.resize(cols);
  for (auto& v : c.x) v = float(rng.normal());
  return c;
}

void compare_bitwise(const char* tag, const std::vector<float>& got, const std::vector<float>& ref,
                     bool* ok) {
  std::size_t bad = 0, first = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
      if (!bad) first = i;
      ++bad;
    }
  }
  const bool pass = bad == 0;
  std::printf("%s %s: %zu of %zu rows differ", pass ? "PASS" : "FAIL", tag, bad, ref.size());
  if (!pass) std::printf(" (first row %zu: got %.9g ref %.9g)", first, got[first], ref[first]);
  std::printf("\n");
  *ok &= pass;
}

double max_rel(const std::vector<float>& got, const std::vector<float>& ref) {
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double denom = std::max(std::fabs(double(ref[i])), 1e-6);
    worst = std::max(worst, std::fabs(double(got[i]) - double(ref[i])) / denom);
  }
  return worst;
}

// One synthetic stream through every kernel: bitwise checks first, then the interleaved timing table.
void run_case(int rows, int cols, bool* bitwise_ok) {
  const Case c = make_case(rows, cols, std::uint64_t(rows) * 1000 + std::uint64_t(cols));
  const int bytes_per_row = cols / 2 + cols / 16;  // the nvfp4 weight traffic of one row
  const float scale = 0.0123f;

  DeviceArray<std::uint8_t> dw(c.w), ds(c.scales);
  DeviceArray<float> dx(c.x);
  DeviceArray<float> dy_shared(rows), dy_default(rows), dy_v2(rows), dy_v3(rows), dy_v4(rows);

  quant::Nvfp4GemvArgs shared;
  shared.w = dw.get();
  shared.scales = ds.get();
  shared.scale = scale;
  shared.x = dx.get();
  shared.y = dy_shared.get();
  shared.rows = rows;
  shared.cols = cols;

  q38::Nvfp4GemvArgs2 v2;
  v2.w = dw.get();
  v2.scales = ds.get();
  v2.scale = scale;
  v2.x = dx.get();
  v2.y = dy_v2.get();
  v2.rows = rows;
  v2.cols = cols;

  q38::Nvfp4GemvArgs2 v3 = v2;
  v3.y = dy_v3.get();

  q38::Nvfp4GemvArgs2 v4 = v2;
  v4.y = dy_v4.get();

  q38::Nvfp4GemvArgs2 sel = v2;
  sel.y = dy_default.get();

  // Two fp8 references: one over the same weight bytes per row as nvfp4, one over the same column count.
  auto make_fp8 = [&](int fp8_cols) {
    const std::size_t n = std::size_t(fp8_cols);
    std::vector<float> xh(n);
    for (std::size_t i = 0; i < n; ++i) xh[i] = c.x[i % std::size_t(cols)];
    Rng rng(std::uint64_t(rows) * 7 + std::uint64_t(fp8_cols));
    std::vector<std::uint8_t> wh(std::size_t(rows) * n);
    for (auto& b : wh) b = std::uint8_t(rng.uniform() * 256.0);
    return std::make_pair(DeviceArray<float>(xh), DeviceArray<std::uint8_t>(wh));
  };
  auto [dx_fp8_bytes, dw_fp8_bytes] = make_fp8(bytes_per_row);
  auto [dx_fp8_cols, dw_fp8_cols] = make_fp8(cols);
  DeviceArray<float> dy_fp8_bytes(rows), dy_fp8_cols(rows);

  quant::Fp8GemvArgs fp8_bytes;
  fp8_bytes.w = dw_fp8_bytes.get();
  fp8_bytes.scale = scale;
  fp8_bytes.x = dx_fp8_bytes.get();
  fp8_bytes.y = dy_fp8_bytes.get();
  fp8_bytes.rows = rows;
  fp8_bytes.cols = bytes_per_row;

  quant::Fp8GemvArgs fp8_cols_args = fp8_bytes;
  fp8_cols_args.w = dw_fp8_cols.get();
  fp8_cols_args.x = dx_fp8_cols.get();
  fp8_cols_args.y = dy_fp8_cols.get();
  fp8_cols_args.cols = cols;

  OBLINFER_TEST_CUDA(quant::nvfp4_gemv(shared, nullptr));
  OBLINFER_TEST_CUDA(q38::nvfp4_gemv_v2(v2, nullptr));
  OBLINFER_TEST_CUDA(q38::nvfp4_gemv_default(sel, nullptr));
  OBLINFER_TEST_CUDA(q38::nvfp4_gemv_v3(v3, nullptr));
  OBLINFER_TEST_CUDA(q38::nvfp4_gemv_v4(v4, nullptr));
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));

  const std::vector<float> y_shared = dy_shared.download();
  const std::vector<float> y_default = dy_default.download();
  const std::vector<float> y_v2 = dy_v2.download();
  const std::vector<float> y_v3 = dy_v3.download();
  const std::vector<float> y_v4 = dy_v4.download();
  compare_bitwise("V2 vs shared nvfp4", y_v2, y_shared, bitwise_ok);
  compare_bitwise("default selector vs shared nvfp4", y_default, y_shared, bitwise_ok);
  compare_bitwise("V4 (read-only tables) vs shared nvfp4", y_v4, y_shared, bitwise_ok);
  std::printf("     V3 max |rel| vs shared nvfp4 = %.3e\n", max_rel(y_v3, y_shared));

  const double bytes_nvfp4 = double(rows) * bytes_per_row;
  const double elems_nvfp4 = double(rows) * cols;
  std::vector<Bench> benches = {
      {"shared nvfp4 (quant::nvfp4_gemv)", [&] { return quant::nvfp4_gemv(shared, nullptr); },
       bytes_nvfp4, elems_nvfp4},
      {"qwen38 v2 (constant LUT, bitwise)", [&] { return q38::nvfp4_gemv_v2(v2, nullptr); },
       bytes_nvfp4, elems_nvfp4},
      {"qwen38 v3 (block per lane)", [&] { return q38::nvfp4_gemv_v3(v3, nullptr); }, bytes_nvfp4,
       elems_nvfp4},
      {"qwen38 v4 (read-only LUT, bitwise)", [&] { return q38::nvfp4_gemv_v4(v4, nullptr); },
       bytes_nvfp4, elems_nvfp4},
      {"shared fp8, matched bytes/row", [&] { return quant::fp8_gemv(fp8_bytes, nullptr); },
       double(rows) * bytes_per_row, double(rows) * bytes_per_row},
      {"shared fp8, matched cols", [&] { return quant::fp8_gemv(fp8_cols_args, nullptr); },
       double(rows) * cols, elems_nvfp4},
  };
  const int reps = rows >= 16384 ? 60 : 200;
  const std::vector<double> ms = time_kernels(benches, reps);

  std::printf("\nnvfp4 gemv rows=%d cols=%d: %.0f MB of weights, %d weight bytes and %d elements/row\n",
              rows, cols, bytes_nvfp4 / 1e6, bytes_per_row, cols);
  std::printf("  %-36s %8s %9s %10s\n", "kernel", "ms", "GB/s", "Gelem/s");
  for (std::size_t k = 0; k < benches.size(); ++k) {
    std::printf("  %-36s %8.4f %9.1f %10.1f\n", benches[k].name, ms[k],
                benches[k].bytes / (ms[k] * 1e6), benches[k].elems / (ms[k] * 1e6));
  }
  std::printf("  v2/shared %.3fx, v3/shared %.3fx, v4/shared %.3fx (ring time)\n\n", ms[0] / ms[1],
              ms[0] / ms[2], ms[0] / ms[3]);
}

}  // namespace

int main() {
  if (skip_without_gpu()) return kSkip;
  cudaDeviceProp prop{};
  OBLINFER_TEST_CUDA(cudaGetDeviceProperties(&prop, 0));
  if (prop.major != 12 || prop.minor != 0) {
    std::printf("skip: %s is sm_%d%d, the kernels build for sm_120a\n", prop.name, prop.major,
                prop.minor);
    return kSkip;
  }
  std::printf("%s (sm_%d%d, %d SM, %.1f GB)\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount, double(prop.totalGlobalMem) / 1e9);

  bool ok = lut_checks();
  run_case(4096, 5120, &ok);   // bitwise pass; the weight stream fits in L2, so the rates are issue-bound
  run_case(17408, 5120, &ok);  // production span row count; the weights exceed L2, so bytes dominate

  std::printf("%s\n", ok ? "ALL PASS" : "FAIL");
  return ok ? 0 : 1;
}
