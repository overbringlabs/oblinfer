// Mamba-2 decode and chunked prefill against an FP64 host reference. Synthetic FP8/BF16 weights at the
// Lightning mixer shape; CUDA comparison skips off sm_120.
#include "kernels/mamba/mamba.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "kernels/quant/gemv.h"

using namespace oblinfer::arch::nemotron_h::kernels;

namespace {

constexpr MambaShape S = kLightningMamba;
bool ok = true;

void expect(bool c, const std::string& what) {
  if (!c) {
    std::printf("FAIL %s\n", what.c_str());
    ok = false;
  }
}

struct Rng {
  std::uint64_t x = 0x123456789abcdefULL;
  std::uint32_t next() {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return static_cast<std::uint32_t>(x >> 32);
  }
  float normal() { return float(int(next() % 20001) - 10000) / 10000.0f; }
};

std::uint8_t fp8_code(Rng& r) {
  static constexpr std::uint8_t codes[] = {0x30, 0x34, 0x38, 0x3c, 0xb0, 0xb4, 0xb8, 0xbc};
  return codes[r.next() % 8];
}

float bf16(uint16_t bits) {
  std::uint32_t f = std::uint32_t(bits) << 16;
  float v;
  std::memcpy(&v, &f, 4);
  return v;
}

struct Weights {
  std::vector<std::uint8_t> in_w, out_w;
  std::vector<std::uint16_t> a_log, dt_bias, d, conv_w, conv_b, norm_w;
  float in_scale = 0.02f;
  float out_scale = 0.02f;
};

Weights make_weights() {
  Rng r;
  Weights w;
  w.in_w.resize(size_t(S.proj_rows()) * S.hidden);
  w.out_w.resize(size_t(S.hidden) * S.inner);
  for (auto& b : w.in_w) b = (r.next() % 5 == 0) ? fp8_code(r) : 0;
  for (auto& b : w.out_w) b = (r.next() % 5 == 0) ? fp8_code(r) : 0;
  auto bf = [&](std::vector<std::uint16_t>& v, std::size_t n, float lo, float hi) {
    v.resize(n);
    for (auto& x : v) {
      const float f = lo + (hi - lo) * float(r.next() % 1001) / 1000.0f;
      std::uint32_t bits;
      std::memcpy(&bits, &f, 4);
      x = std::uint16_t(bits >> 16);
    }
  };
  bf(w.a_log, S.heads, -3.0f, -0.5f);
  bf(w.dt_bias, S.heads, -0.1f, 0.1f);
  bf(w.d, S.heads, -0.5f, 0.5f);
  bf(w.conv_w, size_t(S.conv_dim) * S.conv_k, -0.02f, 0.02f);
  bf(w.conv_b, S.conv_dim, -0.01f, 0.01f);
  bf(w.norm_w, S.inner, 0.8f, 1.2f);
  return w;
}

std::vector<float> make_input(int tokens) {
  Rng r;
  std::vector<float> x(size_t(tokens) * S.hidden);
  for (auto& v : x) v = r.normal() * 0.1f;
  return x;
}

// FP64 replay of one token. `conv` is [K-1, conv_dim], `ssm` is [heads, state, head_dim]; both are updated in
// place. All dequantisation matches the CUDA side (e4m3 scalar decode, BF16 upper bits, float32 weight scales).
void ref_token(const Weights& w, const float* input, std::vector<double>& conv, std::vector<double>& ssm,
               std::vector<double>& out) {
  const int R = S.proj_rows();
  std::vector<double> proj(R);
  for (int row = 0; row < R; ++row) {
    double sum = 0.0;
    for (int col = 0; col < S.hidden; ++col) {
      const std::uint8_t code = w.in_w[size_t(row) * S.hidden + col];
      if (code != 0) sum += double(oblinfer::kernels::quant::fp8_e4m3_to_float(code)) * input[col];
    }
    proj[row] = sum * w.in_scale;
  }

  std::vector<double> conv_out(S.conv_dim);
  for (int i = 0; i < S.conv_dim; ++i) {
    double sum = bf16(w.conv_b[i]);
    for (int k = 0; k < S.conv_k; ++k)
      sum += double(bf16(w.conv_w[size_t(i) * S.conv_k + k])) *
             (k == S.conv_k - 1 ? proj[S.inner + i] : conv[size_t(k) * S.conv_dim + i]);
    conv_out[i] = sum / (1.0 + std::exp(-sum));  // SiLU on the conv output, then split into x / B / C
    for (int k = 0; k < S.conv_k - 2; ++k) conv[size_t(k) * S.conv_dim + i] = conv[size_t(k + 1) * S.conv_dim + i];
    conv[size_t(S.conv_k - 2) * S.conv_dim + i] = proj[S.inner + i];
  }

  const int heads_per_group = S.heads / S.groups;
  std::vector<double> y(S.inner);
  for (int h = 0; h < S.heads; ++h) {
    const double a = std::exp(double(bf16(w.a_log[h])));
    double dt = std::log1p(std::exp(double(proj[R - S.heads + h]) + double(bf16(w.dt_bias[h]))));
    dt = std::max(dt, 1e-3);
    expect(a > 0.0, "A positive");
    expect(dt >= 1e-3, "dt clamped");
    const int g = h / heads_per_group;
    for (int d = 0; d < S.head_dim; ++d) {
      const double x = conv_out[h * S.head_dim + d];
      double acc = double(bf16(w.d[h])) * x;
      for (int i = 0; i < S.state; ++i) {
        const std::size_t idx = (size_t(h) * S.state + i) * S.head_dim + d;
        double val = ssm[idx] * std::exp(-dt * a) +
                     dt * conv_out[S.inner + g * S.state + i] * x;
        ssm[idx] = val;
        acc += val * conv_out[S.inner + S.groups * S.state + g * S.state + i];
      }
      const double z = proj[h * S.head_dim + d];
      y[h * S.head_dim + d] = acc * z / (1.0 + std::exp(-z));
    }
  }

  const int norm_group = 512;
  for (int base = 0; base < S.inner; base += norm_group) {
    double mean = 0.0;
    for (int d = 0; d < norm_group; ++d) mean += y[base + d] * y[base + d];
    mean /= norm_group;
    const double scale = 1.0 / std::sqrt(mean + 1e-5);
    for (int d = 0; d < norm_group; ++d) y[base + d] *= scale * double(bf16(w.norm_w[base + d]));
  }

  out.assign(S.hidden, 0.0);
  for (int row = 0; row < S.hidden; ++row) {
    double sum = 0.0;
    for (int col = 0; col < S.inner; ++col) {
      const std::uint8_t code = w.out_w[size_t(row) * S.inner + col];
      if (code != 0) sum += double(oblinfer::kernels::quant::fp8_e4m3_to_float(code)) * y[col];
    }
    out[row] = sum * w.out_scale;
  }
}

template <typename T>
T* dev(const std::vector<T>& host) {
  T* p = nullptr;
  cudaMalloc(&p, host.size() * sizeof(T));
  cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
  return p;
}

struct Dev {
  Weights w;
  std::vector<float> input;
  void* in_w = nullptr;
  void* out_w = nullptr;
  void* a_log = nullptr;
  void* dt_bias = nullptr;
  void* d = nullptr;
  void* conv_w = nullptr;
  void* conv_b = nullptr;
  void* norm_w = nullptr;
  float *in_scale = nullptr, *out_scale = nullptr;
  float* input_d = nullptr;

  explicit Dev(int tokens) : w(make_weights()), input(make_input(tokens)) {
    in_w = dev(w.in_w);
    out_w = dev(w.out_w);
    a_log = dev(w.a_log);
    dt_bias = dev(w.dt_bias);
    d = dev(w.d);
    conv_w = dev(w.conv_w);
    conv_b = dev(w.conv_b);
    norm_w = dev(w.norm_w);
    in_scale = dev(std::vector<float>{w.in_scale});
    out_scale = dev(std::vector<float>{w.out_scale});
    input_d = dev(input);
  }
  MambaCommon common(MambaState state) const {
    MambaCommon a;
    a.input = input_d;
    a.in_proj = in_w;
    a.in_scale = in_scale;
    a.a_log = a_log;
    a.dt_bias = dt_bias;
    a.d = d;
    a.conv_w = conv_w;
    a.conv_b = conv_b;
    a.norm_w = norm_w;
    a.out_proj = out_w;
    a.out_scale = out_scale;
    a.state = state;
    a.shape = S;
    a.batch = 1;
    return a;
  }
  ~Dev() {
    for (void* p : {in_w, out_w, a_log, dt_bias, d, conv_w, conv_b, norm_w, static_cast<void*>(in_scale),
                    static_cast<void*>(out_scale), static_cast<void*>(input_d)})
      cudaFree(p);
  }
};

struct State {
  float* conv = nullptr;
  float* ssm = nullptr;
  State() {
    cudaMalloc(&conv, size_t(S.conv_k - 1) * S.conv_dim * sizeof(float));
    cudaMalloc(&ssm, size_t(S.heads) * S.state * S.head_dim * sizeof(float));
    cudaMemset(conv, 0, size_t(S.conv_k - 1) * S.conv_dim * sizeof(float));
    cudaMemset(ssm, 0, size_t(S.heads) * S.state * S.head_dim * sizeof(float));
  }
  MambaState ptr() const { return {conv, ssm}; }
  ~State() {
    cudaFree(conv);
    cudaFree(ssm);
  }
};

double max_abs(const std::vector<float>& got, const std::vector<double>& want) {
  double m = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) m = std::max(m, std::fabs(double(got[i]) - want[i]));
  return m;
}

void cuda_case() {
  constexpr int tokens = 130;
  Dev d(tokens);
  State prefill_state, replay_state;
  std::vector<float> prefill_out(size_t(tokens) * S.hidden);
  float* prefill_d = dev(prefill_out);
  MambaPrefillArgs pa = prefill_args(d.common(prefill_state.ptr()));
  pa.tokens_in = d.input_d;
  pa.out = prefill_d;
  pa.tokens = tokens;
  pa.chunk = 128;
  mamba_prefill(pa, nullptr);

  std::vector<float> step_out(size_t(tokens) * S.hidden);
  float* step_d = dev(step_out);
  for (int t = 0; t < tokens; ++t) {
    MambaStepArgs sa = step_args(d.common(replay_state.ptr()));
    sa.input = d.input_d + size_t(t) * S.hidden;
    sa.out = step_d + size_t(t) * S.hidden;
    mamba_step(sa, nullptr);
  }
  cudaDeviceSynchronize();
  cudaMemcpy(prefill_out.data(), prefill_d, prefill_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(step_out.data(), step_d, step_out.size() * sizeof(float), cudaMemcpyDeviceToHost);

  for (int t : {0, 1, 127, 128, 129}) {
    const double m = max_abs(
        std::vector<float>(prefill_out.begin() + size_t(t) * S.hidden,
                           prefill_out.begin() + size_t(t + 1) * S.hidden),
        std::vector<double>(step_out.begin() + size_t(t) * S.hidden, step_out.begin() + size_t(t + 1) * S.hidden));
    expect(m <= 2e-3, "prefill vs step at t=" + std::to_string(t) + " max=" + std::to_string(m));
  }

  // Decode against the FP64 oracle, including the conv-history shift.
  std::vector<double> conv(size_t(S.conv_k - 1) * S.conv_dim, 0.0);
  std::vector<double> ssm(size_t(S.heads) * S.state * S.head_dim, 0.0);
  State decode_state;
  std::vector<float> decode_out(S.hidden);
  float* decode_d = dev(decode_out);
  MambaStepArgs sa = step_args(d.common(decode_state.ptr()));
  sa.input = d.input_d;
  sa.out = decode_d;
  mamba_step(sa, nullptr);
  std::vector<double> want;
  ref_token(d.w, d.input.data(), conv, ssm, want);
  cudaDeviceSynchronize();
  cudaMemcpy(decode_out.data(), decode_d, decode_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
  double sq = 0.0;
  for (double v : want) sq += v * v;
  const double rms = std::sqrt(sq / want.size());
  expect(max_abs(decode_out, want) / rms <= 2e-3, "decode vs FP64 oracle");

  std::vector<float> conv_host(size_t(S.conv_k - 1) * S.conv_dim);
  cudaMemcpy(conv_host.data(), decode_state.conv, conv_host.size() * sizeof(float), cudaMemcpyDeviceToHost);
  double conv_err = 0.0;
  for (std::size_t i = 0; i < conv_host.size(); ++i)
    conv_err = std::max(conv_err, std::fabs(double(conv_host[i]) - conv[i]));
  expect(conv_err <= 2e-5, "conv history shifts by one token");

  cudaFree(prefill_d);
  cudaFree(step_d);
  cudaFree(decode_d);
}

bool sm120() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return false;
  cudaDeviceProp p{};
  return cudaGetDeviceProperties(&p, 0) == cudaSuccess && p.major == 12 && p.minor == 0;
}

}  // namespace

int main() {
  std::printf("nemotron_h mamba: shape %d/%d/%d/%d\n", S.inner, S.conv_dim, S.heads, S.state);
  if (sm120()) cuda_case();
  else std::printf("skip: CUDA Mamba needs sm_120\n");
  std::printf("%s nemotron_h mamba\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
