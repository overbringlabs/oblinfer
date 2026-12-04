// Bitwise gate for the decode-path fusion of split_q_gate + qk_norm_rope into one launch. The contract of
// qk_norm_rope_gated is that its q, gate, and in-place k outputs are bit-identical (memcmp, not a tolerance) to
// running split_q_gate followed by qk_norm_rope, because the split's query half is a pure float move and the
// fused kernel reuses norm_rope_kernel's reduction and rotary verbatim. The FP64 host reference is a secondary
// sanity check under a pos-scaled tolerance: the FP32 rotary angle pos * powf(1e7, -2i/64) carries up to
// ~pos * 1e-6 radians of quantisation versus FP64, so exactness is only demanded GPU-vs-GPU and for the
// gate's pass-through. Synthetic buffers only; no model snapshot, runs on any sm_120 GPU.
#include "common/test_util.h"

#include "arch/qwen35moe/kernels/attn/rope_norm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace oblinfer::test;

namespace {

namespace attn = oblinfer::arch::qwen35moe::kernels;
constexpr int D = attn::NORM_HEAD_DIM;

bool have_matching_gpu() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
    std::printf("skip CUDA comparison: no CUDA device\n");
    return false;
  }
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  if (p.major != 12 || p.minor != 0) {
    std::printf("skip CUDA comparison: %s is sm_%d%d, the kernel builds for sm_120a\n", p.name, p.major, p.minor);
    return false;
  }
  return true;
}

// Mixed magnitudes: a quarter of the lanes within 1e-7 of zero (the sum of squares collapses onto eps), a tenth
// pinned near +/-10 (the top of the range the q/k projections emit), the rest dense uniform over (-8, 8).
float sample(Rng& rng) {
  const double u = rng.uniform();
  if (u < 0.25) return float(rng.uniform(-1e-7, 1e-7));
  if (u < 0.35) return float((rng.uniform() < 0.5 ? -1.0 : 1.0) * rng.uniform(9.5, 10.0));
  return float(rng.uniform(-8.0, 8.0));
}

struct Inputs {
  std::vector<float> qgate, k, qw, kw;
};

Inputs make_inputs(int qh, int kvh, uint64_t seed) {
  Rng rng(seed);
  Inputs in;
  in.qgate.resize(std::size_t(qh) * 2 * D);
  in.k.resize(std::size_t(kvh) * D);
  in.qw.resize(D);
  in.kw.resize(D);
  for (auto& v : in.qgate) v = sample(rng);
  for (auto& v : in.k) v = sample(rng);
  for (auto& v : in.qw) v = float(0.5 + rng.normal() * 0.1);
  for (auto& v : in.kw) v = float(0.5 + rng.normal() * 0.1);
  return in;
}

// First mismatching word index, or n when the buffers are bit-identical.
size_t first_bit_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) return i;
  }
  return a.size();
}

double max_abs_diff(const std::vector<float>& got, const std::vector<float>& ref) {
  double m = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::fabs(double(got[i]) - double(ref[i])));
  return m;
}

// The launcher must reject null buffers and non-positive head counts without launching, mirroring the
// existing entry points. Host pointers are fine here: validation returns before any device touch.
bool validation_case() {
  bool ok = true;
  ok &= (attn::qk_norm_rope_gated(attn::NormRopeGatedArgs{}, nullptr) == cudaErrorInvalidValue);

  std::vector<float> qgate(std::size_t(2) * 2 * D, 1.0f), k(std::size_t(1) * D, 1.0f), qw(D, 0.5f), kw(D, 0.5f);
  std::vector<float> q(std::size_t(2) * D, 0.0f), gate(std::size_t(2) * D, 0.0f);
  attn::NormRopeGatedArgs a;
  a.qgate = qgate.data();
  a.k = k.data();
  a.q = q.data();
  a.gate = gate.data();
  a.q_weight = qw.data();
  a.k_weight = kw.data();
  a.q_heads = 2;
  a.kv_heads = 1;
  attn::NormRopeGatedArgs zero_q = a, zero_kv = a, no_gate = a;
  zero_q.q_heads = 0;
  zero_kv.kv_heads = 0;
  no_gate.gate = nullptr;
  ok &= (attn::qk_norm_rope_gated(zero_q, nullptr) == cudaErrorInvalidValue);
  ok &= (attn::qk_norm_rope_gated(zero_kv, nullptr) == cudaErrorInvalidValue);
  ok &= (attn::qk_norm_rope_gated(no_gate, nullptr) == cudaErrorInvalidValue);
  std::printf("%s launcher rejects null buffers and non-positive head counts\n", ok ? "PASS" : "FAIL");
  return ok;
}

bool gpu_case(int qh, int kvh, int pos, uint64_t seed) {
  Inputs in = make_inputs(qh, kvh, seed);
  const std::size_t nq = std::size_t(qh) * D;

  DeviceArray<float> d_qgate(in.qgate), d_k_ref(in.k), d_k_fused(in.k), d_qw(in.qw), d_kw(in.kw);
  DeviceArray<float> d_q_ref(nq), d_gate_ref(nq), d_q_fused(nq), d_gate_fused(nq);

  // Reference: the two launches the fused kernel replaces, in the same order and with the same argument values
  // the TP decode site builds (split.head_dim = D, then norm/rope over q_heads + kv_heads blocks).
  attn::SplitQGateArgs sp;
  sp.qgate = d_qgate.get();
  sp.q = d_q_ref.get();
  sp.gate = d_gate_ref.get();
  sp.heads = qh;
  sp.head_dim = D;
  if (attn::split_q_gate(sp, nullptr) != cudaSuccess) {
    std::printf("FAIL split_q_gate launch\n");
    return false;
  }
  attn::NormRopeArgs nr;
  nr.q = d_q_ref.get();
  nr.k = d_k_ref.get();
  nr.q_weight = d_qw.get();
  nr.k_weight = d_kw.get();
  nr.pos = pos;
  nr.eps = 1e-6f;
  nr.q_heads = qh;
  nr.kv_heads = kvh;
  if (attn::qk_norm_rope(nr, nullptr) != cudaSuccess) {
    std::printf("FAIL qk_norm_rope launch\n");
    return false;
  }

  // Fused: one launch over disjoint output buffers and its own copy of the in-place k.
  attn::NormRopeGatedArgs ga;
  ga.qgate = d_qgate.get();
  ga.k = d_k_fused.get();
  ga.q = d_q_fused.get();
  ga.gate = d_gate_fused.get();
  ga.q_weight = d_qw.get();
  ga.k_weight = d_kw.get();
  ga.pos = pos;
  ga.eps = 1e-6f;
  ga.q_heads = qh;
  ga.kv_heads = kvh;
  if (attn::qk_norm_rope_gated(ga, nullptr) != cudaSuccess) {
    std::printf("FAIL qk_norm_rope_gated launch\n");
    return false;
  }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));

  const std::vector<float> q_ref = d_q_ref.download(), q_f = d_q_fused.download();
  const std::vector<float> g_ref = d_gate_ref.download(), g_f = d_gate_fused.download();
  const std::vector<float> k_ref = d_k_ref.download(), k_f = d_k_fused.download();

  // FP64 host reference of the fused entry, for the tolerance check.
  std::vector<float> h_q(nq, 0.0f), h_gate(nq, 0.0f), h_k = in.k;
  attn::NormRopeGatedArgs ha;
  ha.qgate = in.qgate.data();
  ha.k = h_k.data();
  ha.q = h_q.data();
  ha.gate = h_gate.data();
  ha.q_weight = in.qw.data();
  ha.k_weight = in.kw.data();
  ha.pos = pos;
  ha.eps = 1e-6f;
  ha.q_heads = qh;
  ha.kv_heads = kvh;
  attn::qk_norm_rope_gated_cpu(ha);

  // The gate half is a raw pass-through in both paths: every gate word must equal the source qgate word
  // bitwise, independent of the two-path comparison below.
  bool passthrough = true;
  for (int h = 0; h < qh && passthrough; ++h) {
    const float* src = in.qgate.data() + std::size_t(h) * (2 * D) + D;
    passthrough = std::memcmp(g_f.data() + std::size_t(h) * D, src, D * sizeof(float)) == 0;
  }

  // Tolerance: 1e-5 covers the norm at pos = 0 (rsqrtf <= 2 ulp, plus one float rounding of the mul chain and
  // powf/cosf/sinf ulp paths against FP64); the rope angle pos * w is formed in FP32, so its storage (0.5 ulp)
  // and powf's <= 8-ulp bound (in practice <= 2) quantise it by ~pos * 1e-6 radians, which cos/sin pass through
  // with derivative 1 onto operands bounded by ~3 after normalisation. Linear-in-pos bound with margin.
  const double tol = 1e-5 + 1.5e-6 * double(pos);
  const double dq = max_abs_diff(q_f, h_q);
  const double dk = max_abs_diff(k_f, h_k);

  const size_t bad_q = first_bit_diff(q_ref, q_f);
  const size_t bad_g = first_bit_diff(g_ref, g_f);
  const size_t bad_k = first_bit_diff(k_ref, k_f);
  const bool bits = bad_q == q_ref.size() && bad_g == g_ref.size() && bad_k == k_ref.size();
  const bool ref_ok = dq <= tol && dk <= tol;
  const bool ok = bits && passthrough && ref_ok;

  std::printf("%s q=%d kv=%d pos=%d seed=%llu: bitwise q/gate/k vs two-kernel %s, gate pass-through %s, "
              "fp64-ref q=%.3e k=%.3e tol=%.3e\n",
              ok ? "PASS" : "FAIL", qh, kvh, pos, static_cast<unsigned long long>(seed),
              bits ? "ok"
                   : (bad_q != q_ref.size() ? "q DIFF" : (bad_g != g_ref.size() ? "gate DIFF" : "k DIFF")),
              passthrough ? "ok" : "DIFF", dq, dk, tol);
  return ok;
}

}  // namespace

int main() {
  bool ok = validation_case();
  if (have_matching_gpu()) {
    // {q_heads, kv_heads}: the full-model split (16/2), the per-card TP decode shape (8/1), and narrower
    // shapes that stress the block-uniform is_q branch at both ends of the grid.
    const int shapes[][2] = {{16, 2}, {8, 1}, {4, 1}, {1, 1}};
    const int positions[] = {0, 1, 63, 4096, 262143};
    const uint64_t seeds[] = {1, 2, 3, 5, 8};
    for (const auto& s : shapes) {
      for (int pos : positions) {
        for (uint64_t seed : seeds) {
          ok &= gpu_case(s[0], s[1], pos, seed);
        }
      }
    }
  } else {
    std::printf("skip CUDA comparison: needs sm_120\n");
  }
  if (ok) std::printf("ALL PASS\n");
  return ok ? 0 : 1;
}
