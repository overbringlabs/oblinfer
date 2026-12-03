// Nemotron-H GQA attention against an FP64 oracle: FP8 KV cache, full 128-dim RoPE, head->KV mapping and
// 64-bit position arithmetic at the Lightning and Bolt ceilings. CUDA half skips off sm_120.
#include "arch/nemotron_h/kernels/attn/decode_attn.h"
#include "arch/nemotron_h/kernels/attn/prefill_attn.h"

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

constexpr int H = 4, KVH = 2, D = 128;
bool ok = true;

void expect(bool c, const std::string& what) {
  if (!c) {
    std::printf("FAIL %s\n", what.c_str());
    ok = false;
  }
}

struct Rng {
  std::uint64_t x = 0xd1b54a32d192ed03ULL;
  std::uint32_t next() {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return static_cast<std::uint32_t>(x >> 32);
  }
  float normal() { return float(int(next() % 20001) - 10000) / 10000.0f; }
};

std::uint8_t fp8() {
  static constexpr std::uint8_t codes[] = {0x30, 0x34, 0x38, 0x3c, 0xb0, 0xb4, 0xb8, 0xbc};
  static int i = 0;
  return codes[(i++ * 5) % 8];
}

double decode_fp8(std::uint8_t code) { return oblinfer::kernels::quant::fp8_e4m3_to_float(code); }

std::uint8_t nearest_code(float v) {
  static constexpr std::uint8_t codes[] = {0x30, 0x34, 0x38, 0x3c, 0xb0, 0xb4, 0xb8, 0xbc};
  double best = 1e30;
  std::uint8_t out = 0;
  for (std::uint8_t code : codes) {
    const double diff = std::fabs(double(v) - decode_fp8(code));
    if (diff < best) best = diff, out = code;
  }
  return out;
}

template <typename T>
T* dev(const std::vector<T>& v) {
  T* p = nullptr;
  cudaMalloc(&p, v.size() * sizeof(T));
  cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
  return p;
}


std::vector<double> oracle(const std::vector<std::uint8_t>& kc, const std::vector<std::uint8_t>& vc,
                           std::int64_t begin, std::int64_t count, const std::vector<float>& q) {
  std::vector<double> out(size_t(H) * D, 0.0);
  for (int h = 0; h < H; ++h) {
    const int kvh = h / (H / KVH);
    double m = -1e30, l = 0.0;
    std::vector<double> acc(D, 0.0);
    for (std::int64_t p = 0; p < count; ++p) {
      const std::size_t base = size_t(begin + p) * KVH * D + size_t(kvh) * D;
      double score = 0.0;
      for (int d = 0; d < D; ++d)
        score += q[size_t(h) * D + d] * decode_fp8(kc[base + d]) / std::sqrt(double(D));
      const double nm = std::max(m, score);
      const double alpha = std::exp(m - nm);
      const double w = std::exp(score - nm);
      for (int d = 0; d < D; ++d) acc[d] = acc[d] * alpha + w * decode_fp8(vc[base + d]);
      l = l * alpha + w;
      m = nm;
    }
    for (int d = 0; d < D; ++d) out[size_t(h) * D + d] = acc[d] / l;
  }
  return out;
}

void compare(const std::vector<float>& got, const std::vector<double>& want, const std::string& what) {
  double sq = 0.0, maxd = 0.0;
  for (double v : want) sq += v * v;
  for (std::size_t i = 0; i < want.size(); ++i) maxd = std::max(maxd, std::fabs(double(got[i]) - want[i]));
  const double rel = maxd / std::sqrt(sq / want.size());
  expect(rel <= 5e-3, what + " rel=" + std::to_string(rel));
}

void rope_case() {
  Rng r;
  std::vector<float> q(size_t(H) * D), k(size_t(KVH) * D), qw(D), kw(D);
  for (auto& v : q) v = r.normal();
  for (auto& v : k) v = r.normal();
  for (auto& v : qw) v = 1.0f;
  for (auto& v : kw) v = 1.0f;
  float* qd = dev(q);
  float* kd = dev(k);
  float* qwd = dev(qw);
  float* kwd = dev(kw);
  RopeNormArgs a;
  a.q = qd;
  a.k = kd;
  a.q_weight = qwd;
  a.k_weight = kwd;
  a.heads = H;
  a.kv_heads = KVH;
  a.head_dim = D;
  a.pos = 3;
  rope_norm(a, nullptr);
  std::vector<float> got_q(size_t(H) * D), got_k(size_t(KVH) * D);
  cudaMemcpy(got_q.data(), qd, got_q.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(got_k.data(), kd, got_k.size() * sizeof(float), cudaMemcpyDeviceToHost);

  const double freq = 1.0 / std::pow(10000.0, 2.0 / D);
  double worst = 0.0;
  for (int head = 0; head < H + KVH; ++head) {
    const bool is_q = head < H;
    const int idx = is_q ? head : head - H;
    const float* src = is_q ? q.data() + size_t(idx) * D : k.data() + size_t(idx) * D;
    const float* got = is_q ? got_q.data() + size_t(idx) * D : got_k.data() + size_t(idx) * D;
    double ss = 0.0;
    for (int d = 0; d < D; ++d) ss += double(src[d]) * src[d];
    const double inv = 1.0 / std::sqrt(ss / D + 1e-5);  // q/k weights are one in this case
    const double rms = std::sqrt(ss / D);
    std::vector<double> v(D);
    for (int d = 0; d < D; ++d) v[d] = double(src[d]) * inv;
    for (int pair = 0; pair < D / 2; ++pair) {
      const double angle = 3.0 * std::pow(freq, pair);
      const double c = std::cos(angle), s = std::sin(angle);
      const double x = v[pair], y = v[pair + D / 2];
      worst = std::max(worst, std::fabs(double(got[pair]) - (x * c - y * s)) / rms);
      worst = std::max(worst, std::fabs(double(got[pair + D / 2]) - (x * s + y * c)) / rms);
    }
  }
  expect(worst <= 2e-3, "RoPE rotates all 128 dims, theta 10000, worst=" + std::to_string(worst));
  cudaFree(qd); cudaFree(kd); cudaFree(qwd); cudaFree(kwd);
}

void decode_case(std::int64_t begin, std::int64_t position, std::int64_t max_pos, const std::string& what) {
  const std::int64_t rows = position - begin + 1;
  Rng r;
  std::vector<float> q(size_t(H) * D), kn(size_t(KVH) * D), vn(size_t(KVH) * D);
  for (auto& v : q) v = r.normal();
  for (auto& v : kn) v = r.normal() * 0.5f;
  for (auto& v : vn) v = r.normal() * 0.5f;
  for (auto& v : kn) v = float(decode_fp8(nearest_code(v)));
  for (auto& v : vn) v = float(decode_fp8(nearest_code(v)));
  std::vector<std::uint8_t> kc(size_t(rows) * KVH * D), vc(size_t(rows) * KVH * D);
  for (auto& b : kc) b = fp8();
  for (auto& b : vc) b = fp8();
  // The freshly written row is FP8-encoded from the FP32 k_new/v_new; the oracle reads the same bytes back.
  for (int h = 0; h < KVH; ++h)
    for (int d = 0; d < D; ++d) {
      kc[size_t(rows - 1) * KVH * D + size_t(h) * D + d] = nearest_code(kn[size_t(h) * D + d]);
      vc[size_t(rows - 1) * KVH * D + size_t(h) * D + d] = nearest_code(vn[size_t(h) * D + d]);
    }

  float* qd = dev(q);
  float* knd = dev(kn);
  float* vnd = dev(vn);
  std::uint8_t* kcd = dev(kc);
  std::uint8_t* vcd = dev(vc);
  float* out = nullptr;
  cudaMalloc(&out, q.size() * sizeof(float));
  AttnArgs a;
  a.q = qd;
  a.k_new = knd;
  a.v_new = vnd;
  a.k_cache = kcd;
  a.v_cache = vcd;
  a.out = out;
  a.position = position;
  a.pos_begin = begin;
  a.pos_count = rows;
  a.cache_rows = rows;
  a.max_pos = max_pos;
  a.heads = H;
  a.kv_heads = KVH;
  a.head_dim = D;
  a.kv_fp8 = true;
  expect(decode_attn(a, nullptr), what + " accepted");
  std::vector<float> got(q.size());
  cudaMemcpy(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
  compare(got, oracle(kc, vc, 0, rows, q), what);
  cudaFree(qd); cudaFree(knd); cudaFree(vnd); cudaFree(kcd); cudaFree(vcd); cudaFree(out);
}

void limit_case() {
  std::vector<float> q(size_t(H) * D, 0.0f), kn(size_t(KVH) * D, 0.0f), vn(size_t(KVH) * D, 0.0f);
  float* qd = dev(q); float* knd = dev(kn); float* vnd = dev(vn);
  std::uint8_t *kc = nullptr, *vc = nullptr;
  cudaMalloc(&kc, 2 * KVH * D);
  cudaMalloc(&vc, 2 * KVH * D);
  float* out = nullptr;
  cudaMalloc(&out, q.size() * sizeof(float));
  AttnArgs a;
  a.q = qd; a.k_new = knd; a.v_new = vnd; a.k_cache = kc; a.v_cache = vc; a.out = out;
  a.position = 262144; a.pos_begin = 262144; a.pos_count = 1; a.cache_rows = 1; a.max_pos = 262144;
  a.heads = H; a.kv_heads = KVH; a.head_dim = D;
  expect(!decode_attn(a, nullptr), "Bolt rejects position == max_pos");
  cudaFree(qd); cudaFree(knd); cudaFree(vnd); cudaFree(kc); cudaFree(vc); cudaFree(out);
}

void prefill_case() {
  const int n = 8;
  const std::int64_t prior = 4;
  Rng r;
  std::vector<float> q(size_t(n) * H * D), kn(size_t(n) * KVH * D), vn(size_t(n) * KVH * D);
  for (auto& v : q) v = r.normal();
  for (auto& v : kn) v = r.normal() * 0.5f;
  for (auto& v : vn) v = r.normal() * 0.5f;
  for (auto& v : kn) v = float(decode_fp8(nearest_code(v)));
  for (auto& v : vn) v = float(decode_fp8(nearest_code(v)));
  std::vector<std::uint8_t> kc(size_t(prior + n) * KVH * D), vc(size_t(prior + n) * KVH * D);
  for (auto& b : kc) b = fp8();
  for (auto& b : vc) b = fp8();
  for (int i = 0; i < n; ++i)
    for (int h = 0; h < KVH; ++h)
      for (int d = 0; d < D; ++d) {
        const std::size_t at = size_t(prior + i) * KVH * D + size_t(h) * D + d;
        const std::size_t src = size_t(i) * KVH * D + size_t(h) * D + d;
        kc[at] = nearest_code(kn[src]);
        vc[at] = nearest_code(vn[src]);
      }

  float* qd = dev(q);
  float* knd = dev(kn);
  float* vnd = dev(vn);
  std::uint8_t* kcd = dev(kc);
  std::uint8_t* vcd = dev(vc);
  float* out = nullptr;
  cudaMalloc(&out, q.size() * sizeof(float));
  AttnPrefillArgs a;
  a.q = qd;
  a.k_new = knd;
  a.v_new = vnd;
  a.k_cache = kcd;
  a.v_cache = vcd;
  a.out = out;
  a.pos0 = prior;
  a.n = n;
  a.pos_begin = 0;
  a.cache_rows = prior + n;
  a.max_pos = 1048576;
  a.heads = H;
  a.kv_heads = KVH;
  a.head_dim = D;
  a.kv_fp8 = true;
  expect(prefill_attn(a, nullptr), "prefill accepted");
  std::vector<float> got(q.size());
  cudaMemcpy(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i) {
    std::vector<float> qrow(q.begin() + size_t(i) * H * D, q.begin() + size_t(i + 1) * H * D);
    std::vector<float> grow(got.begin() + size_t(i) * H * D, got.begin() + size_t(i + 1) * H * D);
    compare(grow, oracle(kc, vc, 0, prior + i + 1, qrow), "prefill row " + std::to_string(i));
  }
  cudaFree(qd); cudaFree(knd); cudaFree(vnd); cudaFree(kcd); cudaFree(vcd); cudaFree(out);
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
    std::printf("skip: CUDA attention needs sm_120\n");
    return 77;
  }
  rope_case();
  decode_case(0, 95, 1048576, "decode at 96 cached positions");
  decode_case(1048000, 1048575, 1048576, "decode at Lightning ceiling slot");
  prefill_case();
  limit_case();
  std::printf("%s nemotron_h attn\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
