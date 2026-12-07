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
                           std::int64_t begin, std::int64_t count, const std::vector<float>& q,
                           int heads = H, int kv_heads = KVH) {
  std::vector<double> out(size_t(heads) * D, 0.0);
  for (int h = 0; h < heads; ++h) {
    const int kvh = h / (heads / kv_heads);
    double m = -1e30, l = 0.0;
    std::vector<double> acc(D, 0.0);
    for (std::int64_t p = 0; p < count; ++p) {
      const std::size_t base = size_t(begin + p) * kv_heads * D + size_t(kvh) * D;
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

// Split-K decode: the same cache/q construction as decode_case, `splits` position ranges plus one combine,
// against the same FP64 oracle. Rows straddle every split boundary class, and splits that do not divide the
// count leave empty partials (m = -1e30, l = 0) that the combine must send to zero, not NaN.
void split_case(std::int64_t rows, int splits, int heads, int kv_heads, const std::string& what) {
  Rng r;
  std::vector<float> q(size_t(heads) * D), kn(size_t(kv_heads) * D), vn(size_t(kv_heads) * D);
  for (auto& v : q) v = r.normal();
  for (auto& v : kn) v = r.normal() * 0.5f;
  for (auto& v : vn) v = r.normal() * 0.5f;
  for (auto& v : kn) v = float(decode_fp8(nearest_code(v)));
  for (auto& v : vn) v = float(decode_fp8(nearest_code(v)));
  std::vector<std::uint8_t> kc(size_t(rows) * kv_heads * D), vc(size_t(rows) * kv_heads * D);
  for (auto& b : kc) b = fp8();
  for (auto& b : vc) b = fp8();
  for (int h = 0; h < kv_heads; ++h)
    for (int d = 0; d < D; ++d) {
      kc[size_t(rows - 1) * kv_heads * D + size_t(h) * D + d] = nearest_code(kn[size_t(h) * D + d]);
      vc[size_t(rows - 1) * kv_heads * D + size_t(h) * D + d] = nearest_code(vn[size_t(h) * D + d]);
    }

  float* qd = dev(q);
  float* knd = dev(kn);
  float* vnd = dev(vn);
  std::uint8_t* kcd = dev(kc);
  std::uint8_t* vcd = dev(vc);
  float* out = nullptr;
  cudaMalloc(&out, q.size() * sizeof(float));
  float* single = nullptr;
  cudaMalloc(&single, q.size() * sizeof(float));
  DecodeSplitState* partial = nullptr;
  cudaMalloc(&partial, size_t(heads) * size_t(splits) * sizeof(DecodeSplitState));
  AttnArgs a;
  a.q = qd;
  a.k_new = knd;
  a.v_new = vnd;
  a.k_cache = kcd;
  a.v_cache = vcd;
  a.out = single;
  a.position = rows - 1;
  a.pos_begin = 0;
  a.pos_count = rows;
  a.cache_rows = rows;
  a.max_pos = rows;
  a.heads = heads;
  a.kv_heads = kv_heads;
  a.head_dim = D;
  a.kv_fp8 = true;
  expect(decode_attn(a, nullptr), what + " single accepted");
  a.out = out;
  a.partial = partial;
  a.splits = splits;
  expect(decode_attn(a, nullptr), what + " accepted");
  std::vector<float> got(q.size()), one(q.size());
  cudaMemcpy(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(one.data(), single, one.size() * sizeof(float), cudaMemcpyDeviceToHost);
  compare(got, oracle(kc, vc, 0, rows, q, heads, kv_heads), what);
  // The split path re-associates the same fp32 sums (16 partials instead of one running total), so it must equal
  // the fused kernel to fp32 reassociation error - a tighter and more meaningful bar than the FP64 oracle's.
  if (splits > 1) {
    double sq = 0.0, maxd = 0.0;
    for (float v : one) sq += double(v) * double(v);
    for (std::size_t i = 0; i < one.size(); ++i) maxd = std::max(maxd, std::fabs(double(got[i]) - one[i]));
    const double rel = maxd / std::sqrt(sq / one.size());
    expect(rel <= 1e-4, what + " vs fused rel=" + std::to_string(rel));
    std::printf("  %s: vs fused rel=%.2e\n", what.c_str(), rel);
  }
  cudaFree(qd); cudaFree(knd); cudaFree(vnd); cudaFree(kcd); cudaFree(vcd); cudaFree(out); cudaFree(single);
  cudaFree(partial);
}

// Same cache, same q, two kernels: prefill's last row versus a decode call at that position. This is the seed the
// whole-model chunked-vs-step comparison starts from, so it is measured at the real 32-head geometry and a bar
// that only allows fp32 reassociation - a defect here would show up as a much larger number and would explain the
// model-level delta, a match says the delta is amplification through the residual stream.
void prefill_matches_decode(int n, int heads, int kv_heads, const std::string& what) {
  Rng r;
  std::vector<float> q(size_t(n) * heads * D), kn(size_t(n) * kv_heads * D), vn(size_t(n) * kv_heads * D);
  for (auto& v : q) v = r.normal();
  for (auto& v : kn) v = r.normal() * 0.5f;
  for (auto& v : vn) v = r.normal() * 0.5f;
  for (auto& v : kn) v = float(decode_fp8(nearest_code(v)));
  for (auto& v : vn) v = float(decode_fp8(nearest_code(v)));
  std::vector<std::uint8_t> kc(size_t(n) * kv_heads * D), vc(size_t(n) * kv_heads * D);
  for (auto& b : kc) b = fp8();
  for (auto& b : vc) b = fp8();

  float* qd = dev(q);
  float* knd = dev(kn);
  float* vnd = dev(vn);
  std::uint8_t* kcd = dev(kc);
  std::uint8_t* vcd = dev(vc);
  float* pout = nullptr;
  float* dout = nullptr;
  cudaMalloc(&pout, q.size() * sizeof(float));
  cudaMalloc(&dout, q.size() * sizeof(float));
  AttnPrefillArgs p;
  p.q = qd;
  p.k_new = knd;
  p.v_new = vnd;
  p.k_cache = kcd;
  p.v_cache = vcd;
  p.out = pout;
  p.pos0 = 0;
  p.n = n;
  p.pos_begin = 0;
  p.cache_rows = n;
  p.max_pos = n;
  p.heads = heads;
  p.kv_heads = kv_heads;
  p.head_dim = D;
  p.kv_fp8 = true;
  expect(prefill_attn(p, nullptr), what + " prefill accepted");
  AttnArgs a;
  a.q = qd + size_t(n - 1) * heads * D;
  a.k_new = knd + size_t(n - 1) * kv_heads * D;
  a.v_new = vnd + size_t(n - 1) * kv_heads * D;
  a.k_cache = kcd;
  a.v_cache = vcd;
  a.out = dout + size_t(n - 1) * heads * D;
  a.position = n - 1;
  a.pos_count = n;
  a.cache_rows = n;
  a.max_pos = n;
  a.heads = heads;
  a.kv_heads = kv_heads;
  a.head_dim = D;
  a.kv_fp8 = true;
  expect(decode_attn(a, nullptr), what + " decode accepted");
  std::vector<float> got(size_t(heads) * D), want(size_t(heads) * D);
  cudaMemcpy(got.data(), dout + size_t(n - 1) * heads * D, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(want.data(), pout + size_t(n - 1) * heads * D, want.size() * sizeof(float), cudaMemcpyDeviceToHost);
  double sq = 0.0, maxd = 0.0;
  for (float v : want) sq += double(v) * v;
  for (std::size_t i = 0; i < want.size(); ++i) maxd = std::max(maxd, std::fabs(double(got[i]) - want[i]));
  const double rel = maxd / std::sqrt(sq / want.size());
  std::printf("  %s: prefill vs decode rel=%.2e\n", what.c_str(), rel);
  expect(rel <= 1e-5, what + " prefill==decode rel=" + std::to_string(rel));
  cudaFree(qd); cudaFree(knd); cudaFree(vnd); cudaFree(kcd); cudaFree(vcd); cudaFree(pout); cudaFree(dout);
}

void limit_case() {  std::vector<float> q(size_t(H) * D, 0.0f), kn(size_t(KVH) * D, 0.0f), vn(size_t(KVH) * D, 0.0f);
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
  decode_case(0, 95, 1048576, "decode at 96 cached positions");
  decode_case(1048000, 1048575, 1048576, "decode at Lightning ceiling slot");
  for (std::int64_t rows : {std::int64_t{1}, std::int64_t{2}, std::int64_t{3}, std::int64_t{63}, std::int64_t{64},
                            std::int64_t{65}, std::int64_t{127}, std::int64_t{1000}, std::int64_t{4096}}) {
    for (int splits : {1, 3, 7, 16}) {
      split_case(rows, splits, H, KVH,
                 "split rows=" + std::to_string(rows) + " splits=" + std::to_string(splits));
    }
  }
  split_case(1000, 8, NH_ATTN_HEADS, NH_KV_HEADS, "split rows=1000 splits=8 at 32 heads / 2 kv heads");
  for (std::int64_t rows : {std::int64_t{3}, std::int64_t{8193}}) {
    split_case(rows, decode_attn_auto_splits(rows), H, KVH,
               "auto splits rows=" + std::to_string(rows) + " -> " +
                   std::to_string(decode_attn_auto_splits(rows)));
  }
  prefill_case();
  for (int n : {1, 2, 8, 128, 1024}) {
    prefill_matches_decode(n, NH_ATTN_HEADS, NH_KV_HEADS,
                           "prefill==decode n=" + std::to_string(n) + " at 32 heads / 2 kv heads");
  }
  limit_case();
  std::printf("%s nemotron_h attn\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
