// Nemotron-H MoE router and squared-ReLU experts against an FP64 oracle: Lightning, and two Bolt per-block
// configurations (including the largest expert count). CUDA half skips off sm_120.
#include "kernels/moe/experts.h"
#include "kernels/moe/router.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/quant/gemv.h"

using namespace oblinfer::arch::nemotron_h::kernels;
using oblinfer::arch::nemotron_h::MoeBlockConfig;

namespace {

constexpr int kHidden = 2688;
bool ok = true;

void expect(bool c, const std::string& what) {
  if (!c) {
    std::printf("FAIL %s\n", what.c_str());
    ok = false;
  }
}

struct Rng {
  std::uint64_t x = 0x9e3779b97f4a7c15ULL;
  std::uint32_t next() {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return static_cast<std::uint32_t>(x >> 32);
  }
  float normal() { return float(int(next() % 20001) - 10000) / 10000.0f; }
};

std::uint8_t e4m3_code() {
  static constexpr std::uint8_t codes[] = {0x34, 0x38, 0x3c, 0x40};
  static int i = 0;
  return codes[(i++ * 7) % 4];
}

std::uint8_t nibble(Rng& r) { return std::uint8_t(r.next() % 16); }

struct Case {
  MoeBlockConfig cfg{};
  std::vector<float> gate, bias, x;
  std::vector<std::uint8_t> up_w, up_s, down_w, down_s, su_w, su_s, sd_w, sd_s;
  std::vector<float> expert_scale;  // per-routed-expert F32 weight_scale_2
  float tensor_scale = 0.01f;
};

std::size_t packed(std::size_t rows, std::size_t cols) { return rows * cols / 2; }
std::size_t blocks(std::size_t rows, std::size_t cols) { return rows * cols / 16; }

Case make_case(const MoeBlockConfig& cfg, bool tie) {
  Rng r;
  Case c;
  c.cfg = cfg;
  c.gate.resize(size_t(cfg.experts) * kHidden);
  c.bias.resize(cfg.experts);
  c.x.resize(kHidden);
  c.expert_scale.resize(size_t(cfg.experts));
  for (int e = 0; e < cfg.experts; ++e) c.expert_scale[size_t(e)] = c.tensor_scale * (1.0f + 0.25f * float(e % 3));
  for (auto& v : c.gate) v = tie ? 0.0f : r.normal() * 0.1f;
  for (auto& v : c.bias) v = tie ? 0.0f : r.normal() * 0.2f;
  for (auto& v : c.x) v = r.normal() * 0.2f;

  const std::size_t I = cfg.intermediate, S = cfg.shared_intermediate;
  c.up_w.resize(size_t(cfg.experts) * packed(I, kHidden));
  c.up_s.resize(size_t(cfg.experts) * blocks(I, kHidden));
  c.down_w.resize(size_t(cfg.experts) * packed(kHidden, I));
  c.down_s.resize(size_t(cfg.experts) * blocks(kHidden, I));
  c.su_w.resize(packed(S, kHidden));
  c.su_s.resize(blocks(S, kHidden));
  c.sd_w.resize(packed(kHidden, S));
  c.sd_s.resize(blocks(kHidden, S));
  for (auto& b : c.up_w) b = std::uint8_t(nibble(r) | (nibble(r) << 4));
  for (auto& b : c.down_w) b = std::uint8_t(nibble(r) | (nibble(r) << 4));
  for (auto& b : c.su_w) b = std::uint8_t(nibble(r) | (nibble(r) << 4));
  for (auto& b : c.sd_w) b = std::uint8_t(nibble(r) | (nibble(r) << 4));
  for (auto& b : c.up_s) b = e4m3_code();
  for (auto& b : c.down_s) b = e4m3_code();
  for (auto& b : c.su_s) b = e4m3_code();
  for (auto& b : c.sd_s) b = e4m3_code();
  return c;
}

// Dequantised NVFP4 matvec, byte layout identical to kernels/quant/gemv.cu.
std::vector<double> gemv_ref(const std::uint8_t* w, const std::uint8_t* s, int rows, int cols,
                             const std::vector<double>& x, float scale) {
  std::vector<double> y(rows, 0.0);
  for (int row = 0; row < rows; ++row) {
    const std::uint8_t* wr = w + size_t(row) * (cols / 2);
    const std::uint8_t* sr = s + size_t(row) * (cols / 16);
    double acc = 0.0;
    for (int col = 0; col < cols; ++col) {
      const std::uint8_t byte = wr[col / 2];
      const std::uint8_t code = (col & 1) ? byte >> 4 : byte & 0xF;
      acc += double(oblinfer::kernels::quant::e2m1_to_float(code)) *
             double(oblinfer::kernels::quant::fp8_e4m3_to_float(sr[col / 16])) * x[col];
    }
    y[row] = acc * scale;
  }
  return y;
}

struct Ref {
  std::vector<int> ids;
  std::vector<double> weights, out;
};

Ref reference(const Case& c) {
  Ref r;
  const int E = c.cfg.experts;
  std::vector<double> scores(E), biased(E);
  for (int e = 0; e < E; ++e) {
    double sum = 0.0;
    for (int i = 0; i < kHidden; ++i) sum += c.gate[size_t(e) * kHidden + i] * c.x[i];
    scores[e] = 1.0 / (1.0 + std::exp(-sum));
    biased[e] = scores[e] + c.bias[e];
  }
  std::vector<bool> used(E, false);
  for (int k = 0; k < c.cfg.top_k; ++k) {
    int best = -1;
    for (int e = 0; e < E; ++e) {
      if (used[e]) continue;
      if (best < 0 || biased[e] > biased[best]) best = e;
    }
    used[best] = true;
    r.ids.push_back(best);
    r.weights.push_back(scores[best]);
  }
  double sum = 0.0;
  for (double w : r.weights) sum += w;
  const double norm = sum > 6.103515625e-5 ? sum : 6.103515625e-5;
  for (double& w : r.weights) w /= norm;

  std::vector<double> x(c.x.begin(), c.x.end());
  r.out.assign(kHidden, 0.0);
  for (int k = 0; k < c.cfg.top_k; ++k) {
    const int e = r.ids[k];
    const auto up = gemv_ref(c.up_w.data() + size_t(e) * packed(c.cfg.intermediate, kHidden),
                             c.up_s.data() + size_t(e) * blocks(c.cfg.intermediate, kHidden), c.cfg.intermediate,
                             kHidden, x, c.expert_scale[size_t(e)]);
    std::vector<double> act(up.size());
    for (std::size_t i = 0; i < up.size(); ++i) act[i] = up[i] > 0.0 ? up[i] * up[i] : 0.0;
    const auto down = gemv_ref(c.down_w.data() + size_t(e) * packed(kHidden, c.cfg.intermediate),
                               c.down_s.data() + size_t(e) * blocks(kHidden, c.cfg.intermediate), kHidden,
                               c.cfg.intermediate, act, c.expert_scale[size_t(e)]);
    for (int i = 0; i < kHidden; ++i) r.out[i] += c.cfg.routed_scaling * r.weights[k] * down[i];
  }
  const auto su = gemv_ref(c.su_w.data(), c.su_s.data(), c.cfg.shared_intermediate, kHidden, x, c.tensor_scale);
  std::vector<double> sa(su.size());
  for (std::size_t i = 0; i < su.size(); ++i) sa[i] = su[i] > 0.0 ? su[i] * su[i] : 0.0;
  const auto sd = gemv_ref(c.sd_w.data(), c.sd_s.data(), kHidden, c.cfg.shared_intermediate, sa, c.tensor_scale);
  for (int i = 0; i < kHidden; ++i) r.out[i] += sd[i];  // shared expert adds raw
  return r;
}

template <typename T>
T* dev(const std::vector<T>& host) {
  T* p = nullptr;
  if (cudaMalloc(&p, host.size() * sizeof(T)) != cudaSuccess)
    throw std::runtime_error("cudaMalloc " + std::to_string(host.size() * sizeof(T)) + " bytes failed");
  cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
  return p;
}

void run_case(const MoeBlockConfig& cfg, bool tie) {
  const Case c = make_case(cfg, tie);
  const Ref ref = reference(c);

  float *gate = dev(c.gate), *bias = dev(c.bias), *x = dev(c.x);
  std::uint8_t *up_w = dev(c.up_w), *up_s = dev(c.up_s), *down_w = dev(c.down_w), *down_s = dev(c.down_s);
  std::uint8_t *su_w = dev(c.su_w), *su_s = dev(c.su_s), *sd_w = dev(c.sd_w), *sd_s = dev(c.sd_s);
  int* ids = nullptr;
  float* weights = nullptr;
  cudaMalloc(&ids, cfg.top_k * sizeof(int));
  cudaMalloc(&weights, cfg.top_k * sizeof(float));
  route_moe(gate, bias, x, 1, kHidden, cfg, ids, weights, nullptr);

  std::vector<int> got_ids(cfg.top_k);
  std::vector<float> got_weights(cfg.top_k);
  cudaMemcpy(got_ids.data(), ids, got_ids.size() * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(got_weights.data(), weights, got_weights.size() * sizeof(float), cudaMemcpyDeviceToHost);
  auto dump_ids = [](const std::vector<int>& v) {
    std::string s;
    for (int i : v) s += std::to_string(i) + " ";
    return s;
  };
  expect(got_ids == ref.ids,
         "ids E=" + std::to_string(cfg.experts) + " got=" + dump_ids(got_ids) + "ref=" + dump_ids(ref.ids));

  std::vector<float> out(kHidden, 0.0f);
  float* out_d = nullptr;
  cudaMalloc(&out_d, out.size() * sizeof(float));
  MoeStepArgs a;
  a.x = x;
  a.up = {up_w, up_s, c.tensor_scale};
  a.down = {down_w, down_s, c.tensor_scale};
  a.shared_up = {su_w, su_s, c.tensor_scale};
  a.shared_down = {sd_w, sd_s, c.tensor_scale};
  // Routed experts read their own F32 weight_scale_2 (make_case gives each expert a different one).
  a.expert_up_scale = c.expert_scale.data();
  a.expert_down_scale = c.expert_scale.data();
  a.ids = ids;
  a.weights = weights;
  a.tokens = 1;
  a.hidden = kHidden;
  a.cfg = cfg;
  a.out = out_d;
  moe_step(a, nullptr);
  cudaDeviceSynchronize();
  cudaMemcpy(out.data(), out_d, out.size() * sizeof(float), cudaMemcpyDeviceToHost);

  double sum_w = 0.0;
  for (float w : got_weights) sum_w += w;
  expect(std::fabs(sum_w - 1.0) < 1e-4, "weights sum to 1, got " + std::to_string(sum_w));

  double sq = 0.0, maxd = 0.0;
  for (int i = 0; i < kHidden; ++i) sq += ref.out[i] * ref.out[i];
  for (int i = 0; i < kHidden; ++i) maxd = std::max(maxd, std::fabs(double(out[i]) - ref.out[i]));
  const double rel = maxd / std::sqrt(sq / kHidden);
  expect(rel <= 3e-3, "expert output E=" + std::to_string(cfg.experts) + " rel=" + std::to_string(rel));

  cudaFree(gate); cudaFree(bias); cudaFree(x);
  cudaFree(up_w); cudaFree(up_s); cudaFree(down_w); cudaFree(down_s);
  cudaFree(su_w); cudaFree(su_s); cudaFree(sd_w); cudaFree(sd_s);
  cudaFree(ids); cudaFree(weights); cudaFree(out_d);
}

bool sm120() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return false;
  cudaDeviceProp p{};
  return cudaGetDeviceProperties(&p, 0) == cudaSuccess && p.major == 12 && p.minor == 0;
}

}  // namespace

int main() {
  if (!sm120()) {
    std::printf("skip: CUDA MoE needs sm_120\n");
    return 77;
  }
  run_case({128, 6, 1856, 3712, 2.5f}, false);
  run_case({304, 9, 2304, 5376, 5.0f}, false);
  run_case({496, 9, 2560, 5376, 5.0f}, false);
  run_case({128, 6, 1856, 3712, 2.5f}, true);
  std::printf("%s nemotron_h moe\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
