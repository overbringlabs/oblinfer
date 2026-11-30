// The chunk GDN scan (gdn_recurrent_chunk) vs the proven step chain (gdn_recurrent_steps x BATCH_MAX
// windows), BITWISE, at Shape27 width: v_heads=48 — the instantiation the prefill chunk path
// dispatched for the first time on 2026-11-30. The kernel comments claim the chunk form reproduces the
// step chain's sums in its order, so out AND final state must be byte-identical for identical inputs;
// the step_chunk audit's ids failures survive the engine-identical bisection, making this the last
// untested link in the linear-layer chain. Arms: 67 = 8x8+3 step chain vs 1x67 scan (the L=1003 tail
// shape); 32+32+3 chained scans vs 1x67 (models the step_chunk call boundary at width). Bitwise
// equality is the claim under test: any differing float is a FAIL, no tolerance.
#include "common/test_util.h"

#include "arch/qwen38/kernels/batch/batch_gdn.h"
#include "arch/qwen38/kernels/batch/batch_gemv.h"  // BATCH_MAX lives here
#include "arch/qwen38/model/model_data.h"
#include "kernels/gdn/gdn.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace ingine::test;

namespace {

namespace batch = ingine::arch::qwen38::kernels;
namespace gdnk = ingine::kernels::gdn;
using S = ingine::arch::qwen38::Qwen38Shape;

bool ok_all = true;
void check(bool cond, const char* what) {
  if (!cond) {
    std::printf("FAIL %s\n", what);
    ok_all = false;
  }
}

struct Lcg {
  std::uint64_t s = 0x243F19C100104AC7ull;
  std::uint32_t next() {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return std::uint32_t(s >> 32);
  }
  float unit() { return std::uint32_t(next() >> 8) * (1.0f / 16777216.0f); }
  float centered() { return 2.0f * unit() - 1.0f; }
};

float* dev(const std::vector<float>& h) {
  float* p = nullptr;
  cudaMalloc((void**)&p, h.size() * sizeof(float));
  cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
  return p;
}

// Runs the step chain: windows of BATCH_MAX (last may be ragged) over rows [0, n).
void chain_steps(float* q, float* k, float* v, float* beta, float* g, float* state, float* out, int vh,
                 int khk, int vtd, int n) {
  for (int tb = 0; tb < n; tb += batch::BATCH_MAX) {
    batch::GdnStepsArgs a;
    a.q = q + std::size_t(tb) * khk;
    a.k = k + std::size_t(tb) * khk;
    a.v = v + std::size_t(tb) * vh * vtd;
    a.beta = beta + std::size_t(tb) * vh;
    a.g = g + std::size_t(tb) * vh;
    a.state = state;
    a.out = out + std::size_t(tb) * vh * vtd;
    a.v_heads = vh;
    a.n = std::min(batch::BATCH_MAX, n - tb);
    check(batch::gdn_recurrent_steps(a, nullptr) == cudaSuccess, "steps launch");
  }
}

// One or more chained scan calls of `per` rows (last ragged) over rows [0, n).
void chain_scans(float* q, float* k, float* v, float* beta, float* g, float* state, float* out, int vh,
                 int khk, int vtd, int n, int per) {
  for (int tb = 0; tb < n; tb += per) {
    batch::GdnStepsArgs a;
    a.q = q + std::size_t(tb) * khk;
    a.k = k + std::size_t(tb) * khk;
    a.v = v + std::size_t(tb) * vh * vtd;
    a.beta = beta + std::size_t(tb) * vh;
    a.g = g + std::size_t(tb) * vh;
    a.state = state;
    a.out = out + std::size_t(tb) * vh * vtd;
    a.v_heads = vh;
    a.n = std::min(per, n - tb);
    check(batch::gdn_recurrent_chunk(a, nullptr) == cudaSuccess, "chunk launch");
  }
}

void cmp_bits(const char* what, const std::vector<float>& a, const std::vector<float>& b) {
  int first = -1, count = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], 4) != 0) {
      if (first < 0) first = int(i);
      ++count;
    }
  }
  if (count == 0) {
    std::printf("PASS %s: bitwise equal (%zu floats)\n", what, a.size());
  } else {
    std::printf("FAIL %s: %d/%zu differ, first idx %d (a=%e b=%e)\n", what, count, a.size(), first,
                a[first], b[first]);
    ok_all = false;
  }
}

}  // namespace

int main() {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  int n_dev = 0;
  if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
    std::printf("skip: no CUDA device\n");
    return kSkip;
  }
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  if (prop.major != 12) {
    std::printf("skip: needs an sm_120 card\n");
    return kSkip;
  }
  if (cudaSetDevice(0) != cudaSuccess) {
    std::printf("FAIL set device\n");
    return 1;
  }
  const int vh = S::LIN_VALUE_HEADS;  // 48
  constexpr int khk = gdnk::GDN_K_HEADS * gdnk::GDN_K_DIM;  // row pitch of q/k: 2048
  constexpr int vtd = gdnk::GDN_V_DIM;                      // 128
  constexpr int n = 67;  // 8x8+3 ragged: the L=1003 tail shape; 64 is the prefill chunk prefix
  const std::size_t state_n = std::size_t(vh) * gdnk::GDN_K_DIM * vtd;

  Lcg rng;
  std::vector<float> q(std::size_t(n) * khk), k(std::size_t(n) * khk), v(std::size_t(n) * vh * vtd),
      beta(std::size_t(n) * vh), g(std::size_t(n) * vh);
  for (auto& x : q) x = rng.centered();
  for (auto& x : k) x = rng.centered();
  for (auto& x : v) x = rng.centered();
  for (auto& x : beta) x = rng.unit();
  for (auto& x : g) x = -6.0f * rng.unit();
  std::vector<float> state0(state_n);
  for (auto& x : state0) x = 0.25f * rng.centered();  // warm state: the carry the boundary tests

  float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dbeta = dev(beta), *dg = dev(g);
  float *d_sA = dev(state0), *d_sB = dev(state0), *d_sC = dev(state0);
  float *d_oA = nullptr, *d_oB = nullptr, *d_oC = nullptr;
  const std::size_t out_n = std::size_t(n) * vh * vtd;
  cudaMalloc((void**)&d_oA, out_n * sizeof(float));
  cudaMalloc((void**)&d_oB, out_n * sizeof(float));
  cudaMalloc((void**)&d_oC, out_n * sizeof(float));

  chain_steps(dq, dk, dv, dbeta, dg, d_sA, d_oA, vh, khk, vtd, n);
  chain_scans(dq, dk, dv, dbeta, dg, d_sB, d_oB, vh, khk, vtd, n, n);   // one wide scan (67)
  chain_scans(dq, dk, dv, dbeta, dg, d_sC, d_oC, vh, khk, vtd, n, 32);  // 32+32+3 scans
  check(cudaDeviceSynchronize() == cudaSuccess, "sync");

  std::vector<float> oA(out_n), oB(out_n), oC(out_n), sA(state_n), sB(state_n), sC(state_n);
  cudaMemcpy(oA.data(), d_oA, out_n * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(oB.data(), d_oB, out_n * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(oC.data(), d_oC, out_n * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(sA.data(), d_sA, state_n * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(sB.data(), d_sB, state_n * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(sC.data(), d_sC, state_n * 4, cudaMemcpyDeviceToHost);

  cmp_bits("scan(67) out vs steps-chain out", oB, oA);
  cmp_bits("scan(67) final state vs steps-chain", sB, sA);
  const std::size_t split = std::size_t(64) * vh * vtd;
  cmp_bits("out rows 64..66 (ragged tail window)",
           std::vector<float>(oA.begin() + split, oA.end()),
           std::vector<float>(oB.begin() + split, oB.end()));
  cmp_bits("scans(32+32+3) out vs scan(67)", oC, oB);
  cmp_bits("scans(32+32+3) state vs scan(67)", sC, sB);

  std::printf("%s\n", ok_all ? "ALL PASS" : "FAILURES");
  std::fflush(stdout);
  return ok_all ? 0 : 1;
}
