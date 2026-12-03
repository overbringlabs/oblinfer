// Phase 4-B(i) gate: the qwen38 port of the batch GDN kernels (kernels/batch/batch_gdn.*, copied
// from the qwen35moe pack's committed shape) against the SINGLE-ROW kernels this pack's step already
// validated in Phase 2. The staged scan promises n positions per state round-trip with per-position
// math in the single-row kernel's order but a different reduction tree, so the contract is agreement
// within fp32 rounding, not bitwise — the tolerance below is the pass condition, and the elementwise
// pairs (gates) should match far tighter. No snapshot: this is a kernel unit, one sm_120 card is
// enough. Random inputs from a fixed LCG so runs are comparable.
#include "arch/qwen38/kernels/batch/batch_gdn.h"
#include "arch/qwen38/kernels/batch/batch_gemv.h"
#include "arch/qwen38/model/model_data.h"
#include "kernels/gdn/conv.h"
#include "kernels/gdn/gates.h"
#include "kernels/gdn/gdn.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace qwen = oblinfer::arch::qwen38;
namespace gdnk = oblinfer::kernels::gdn;
namespace batch = oblinfer::arch::qwen38::kernels;
using S = qwen::Qwen38Shape;

namespace {

bool g_fail = false;

void check(bool cond, const char* what) {
  if (!cond) {
    std::printf("FAIL %s\n", what);
    g_fail = true;
  }
}

struct Lcg {
  unsigned long long s = 20261128ULL;
  float unit() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return float((s >> 40) & 0xFFFFFF) / float(0xFFFFFF);  // [0,1]
  }
  float centered() { return 2.0f * unit() - 1.0f; }
};

// max |a-b| relative to the RMS of the reference, the pack's usual batch-oracle framing.
double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
  double worst = 0.0, scale = 1e-12;
  double sq = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, std::fabs(double(a[i]) - double(b[i])));
    sq += double(b[i]) * double(b[i]);
  }
  scale = std::sqrt(sq / double(b.size()));
  return worst / scale;
}

}  // namespace

int main() {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  int n_dev = 0;
  if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
    std::printf("skip: no CUDA device\n");
    return 0;
  }
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  if (prop.major != 12) {
    std::printf("skip: needs an sm_120 card for the batch kernels\n");
    return 0;
  }
  if (cudaSetDevice(0) != cudaSuccess) {
    std::printf("FAIL set device\n");
    return 1;
  }

  constexpr int kRows = 8;  // BATCH_MAX: exercise the widest chain
  const int vh = S::LIN_VALUE_HEADS;             // 48
  constexpr int kKH = gdnk::GDN_K_HEADS;         // 16
  constexpr int kKD = gdnk::GDN_K_DIM;           // 128
  constexpr int kVD = gdnk::GDN_V_DIM;           // 128
  const int conv_dim = S::LIN_CONV_DIM;          // 10240 on Shape27
  const std::size_t state_n = std::size_t(vh) * kKD * kVD;

  // ---- host data
  Lcg rng;
  std::vector<float> q(std::size_t(kRows) * kKH * kKD), k(std::size_t(kRows) * kKH * kKD),
      v(std::size_t(kRows) * vh * kVD), beta(std::size_t(kRows) * vh), g(std::size_t(kRows) * vh);
  for (auto& x : q) x = rng.centered();
  for (auto& x : k) x = rng.centered();
  for (auto& x : v) x = rng.centered();
  for (auto& x : beta) x = rng.unit();
  for (auto& x : g) x = -6.0f * rng.unit();  // log decays
  std::vector<float> state0(state_n);
  for (auto& x : state0) x = 0.25f * rng.centered();
  std::vector<float> cx(std::size_t(kRows) * conv_dim), cw(std::size_t(conv_dim) * gdnk::CONV_K);
  std::vector<float> ch(std::size_t(gdnk::CONV_K - 1) * conv_dim);
  for (auto& x : cx) x = rng.centered();
  for (auto& x : cw) x = 0.5f * rng.centered();
  for (auto& x : ch) x = 0.25f * rng.centered();
  std::vector<float> ga(std::size_t(kRows) * vh), gb(std::size_t(kRows) * vh), dtb(vh), alog(vh);
  for (auto& x : ga) x = 2.0f * rng.centered();
  for (auto& x : gb) x = 2.0f * rng.centered();
  for (auto& x : dtb) x = rng.centered();
  for (auto& x : alog) x = rng.centered();  // raw; the kernel exponentiates
  std::vector<float> gz(std::size_t(kRows) * vh * kVD), gnw(kVD);
  for (auto& x : gz) x = rng.centered();
  for (auto& x : gnw) x = 1.0f + 0.3f * rng.centered();

  auto dev = [](const std::vector<float>& h) {
    float* p = nullptr;
    cudaMalloc((void**)&p, h.size() * sizeof(float));
    cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    return p;
  };
  float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dbeta = dev(beta), *dg = dev(g);
  float *dstate = dev(state0), *dout = nullptr;
  cudaMalloc((void**)&dout, std::size_t(kRows) * vh * kVD * sizeof(float));
  float *dcx = dev(cx), *dcw = dev(cw), *dch = dev(ch), *dcy = nullptr;
  cudaMalloc((void**)&dcy, std::size_t(kRows) * conv_dim * sizeof(float));
  float *dga = dev(ga), *dgb = dev(gb), *ddtb = dev(dtb), *dalog = dev(alog);
  float *dbeta_r = nullptr, *dg_r = nullptr;
  cudaMalloc((void**)&dbeta_r, std::size_t(kRows) * vh * sizeof(float));
  cudaMalloc((void**)&dg_r, std::size_t(kRows) * vh * sizeof(float));
  std::vector<float> gnx(std::size_t(kRows) * vh * kVD);
  for (std::size_t i = 0; i < gnx.size(); ++i) gnx[i] = rng.centered();
  float *dgx = dev(gnx), *dgz = dev(gz), *dgnw = dev(gnw);
  float *dgx_ref = nullptr;
  cudaMalloc((void**)&dgx_ref, std::size_t(kRows) * vh * kVD * sizeof(float));
  float *d_state_ref = nullptr;
  cudaMalloc((void**)&d_state_ref, state_n * sizeof(float));
  float *d_out_ref = nullptr;
  cudaMalloc((void**)&d_out_ref, std::size_t(kRows) * vh * kVD * sizeof(float));
  float *d_ch_ref = nullptr, *d_cy_ref = nullptr;
  cudaMalloc((void**)&d_ch_ref, ch.size() * sizeof(float));
  cudaMalloc((void**)&d_cy_ref, std::size_t(kRows) * conv_dim * sizeof(float));
  float *d_beta_ref = nullptr, *d_g_ref = nullptr;
  cudaMalloc((void**)&d_beta_ref, std::size_t(kRows) * vh * sizeof(float));
  cudaMalloc((void**)&d_g_ref, std::size_t(kRows) * vh * sizeof(float));

  // ---- batch: staged scan, one call
  {
    batch::GdnStepsArgs a;
    a.q = dq; a.k = dk; a.v = dv; a.beta = dbeta; a.g = dg; a.state = dstate; a.out = dout;
    a.v_heads = vh; a.n = kRows;
    check(batch::gdn_recurrent_steps(a, nullptr) == cudaSuccess, "batch gdn launch");
  }
  // ---- reference: the single-row kernel, n sequential calls on the same starting state
  check(cudaMemcpy(d_state_ref, state0.data(), state_n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
        "state seed");
  for (int p = 0; p < kRows; ++p) {
    gdnk::GdnStepArgs a;
    a.q = dq + std::size_t(p) * kKH * kKD;
    a.k = dk + std::size_t(p) * kKH * kKD;
    a.v = dv + std::size_t(p) * vh * kVD;
    a.beta = dbeta + std::size_t(p) * vh;
    a.g = dg + std::size_t(p) * vh;
    a.state = d_state_ref;
    a.out = d_out_ref + std::size_t(p) * vh * kVD;
    a.v_heads = vh;
    check(gdnk::gdn_recurrent_step(a, nullptr) == cudaSuccess, "ref gdn launch");
  }
  check(cudaDeviceSynchronize() == cudaSuccess, "gdn sync");
  std::vector<float> mine(std::size_t(kRows) * vh * kVD), theirs(std::size_t(kRows) * vh * kVD);
  cudaMemcpy(mine.data(), dout, mine.size() * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(theirs.data(), d_out_ref, theirs.size() * 4, cudaMemcpyDeviceToHost);
  const double gerr = rel_err(mine, theirs);
  std::printf("%s batch gdn scan vs n sequential rows: rel=%.3e (tol 1e-3)\n", gerr <= 1e-3 ? "PASS" : "FAIL",
              gerr);
  g_fail |= gerr > 1e-3;
  std::vector<float> st_mine(state_n), st_theirs(state_n);
  cudaMemcpy(st_mine.data(), dstate, state_n * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(st_theirs.data(), d_state_ref, state_n * 4, cudaMemcpyDeviceToHost);
  const double serr = rel_err(st_mine, st_theirs);
  std::printf("%s batch gdn final state: rel=%.3e (tol 1e-3)\n", serr <= 1e-3 ? "PASS" : "FAIL", serr);
  g_fail |= serr > 1e-3;

  // ---- conv: batched roll vs sequential single steps
  {
    batch::ConvStepsArgs a;
    a.x = dcx; a.weight = dcw; a.history = dch; a.y = dcy; a.conv_dim = conv_dim; a.n = kRows;
    check(batch::conv_silu_steps(a, nullptr) == cudaSuccess, "batch conv launch");
    check(cudaMemcpy(d_ch_ref, ch.data(), ch.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "conv history seed");
    for (int p = 0; p < kRows; ++p) {
      gdnk::ConvStepArgs r;
      r.x = dcx + std::size_t(p) * conv_dim;
      r.weight = dcw;
      r.history = d_ch_ref;
      r.y = d_cy_ref + std::size_t(p) * conv_dim;
      r.conv_dim = conv_dim;
      check(gdnk::conv_silu_step(r, nullptr) == cudaSuccess, "ref conv launch");
    }
    check(cudaDeviceSynchronize() == cudaSuccess, "conv sync");
    std::vector<float> bcy(std::size_t(kRows) * conv_dim), rcy(bcy.size());
    cudaMemcpy(bcy.data(), dcy, bcy.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(rcy.data(), d_cy_ref, rcy.size() * 4, cudaMemcpyDeviceToHost);
    const double cerr = rel_err(bcy, rcy);
    std::printf("%s batch conv rows vs sequential: rel=%.3e (tol 1e-3)\n", cerr <= 1e-3 ? "PASS" : "FAIL",
                cerr);
    g_fail |= cerr > 1e-3;
    std::vector<float> bh(ch.size()), rh(ch.size());
    cudaMemcpy(bh.data(), dch, bh.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(rh.data(), d_ch_ref, rh.size() * 4, cudaMemcpyDeviceToHost);
    const double herr = rel_err(bh, rh);
    std::printf("%s batch conv final history: rel=%.3e (tol 1e-3)\n", herr <= 1e-3 ? "PASS" : "FAIL", herr);
    g_fail |= herr > 1e-3;
  }

  // ---- gates: pure elementwise per row — expect a tight match
  {
    batch::GdnGatesRowsArgs a;
    a.a = dga; a.b = dgb; a.dt_bias = ddtb; a.a_log = dalog; a.beta = dbeta_r; a.g = dg_r;
    a.heads = vh; a.rows = kRows;
    check(batch::gdn_gates_rows(a, nullptr) == cudaSuccess, "batch gates launch");
    for (int p = 0; p < kRows; ++p) {
      gdnk::GdnGateArgs r;
      r.a = dga + std::size_t(p) * vh;
      r.b = dgb + std::size_t(p) * vh;
      r.dt_bias = ddtb;
      r.a_log = dalog;
      r.beta = d_beta_ref + std::size_t(p) * vh;
      r.g = d_g_ref + std::size_t(p) * vh;
      r.heads = vh;
      check(gdnk::gdn_gates(r, nullptr) == cudaSuccess, "ref gates launch");
    }
    check(cudaDeviceSynchronize() == cudaSuccess, "gates sync");
    std::vector<float> bb(std::size_t(kRows) * vh), rb(bb.size()), bg(bb.size()), rg(bb.size());
    cudaMemcpy(bb.data(), dbeta_r, bb.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(rb.data(), d_beta_ref, rb.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(bg.data(), dg_r, bg.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(rg.data(), d_g_ref, rg.size() * 4, cudaMemcpyDeviceToHost);
    const double berr = std::max(rel_err(bb, rb), rel_err(bg, rg));
    std::printf("%s batch gates vs sequential: rel=%.3e (tol 1e-5)\n", berr <= 1e-5 ? "PASS" : "FAIL", berr);
    g_fail |= berr > 1e-5;
  }

  // ---- gated norm rows vs sequential (x updated in place on both sides from the same seed)
  {
    check(cudaMemcpy(dgx_ref, gnx.data(), std::size_t(kRows) * vh * kVD * sizeof(float),
                     cudaMemcpyHostToDevice) == cudaSuccess, "gnorm seed");  // same data as dgx
    batch::GatedNormRowsArgs a;
    a.x = dgx; a.z = dgz; a.weight = dgnw; a.heads = vh; a.v_dim = kVD; a.rows = kRows; a.eps = 1e-6f;
    check(batch::gated_norm_rows(a, nullptr) == cudaSuccess, "batch gnorm launch");
    for (int p = 0; p < kRows; ++p) {
      gdnk::GatedNormArgs r;
      r.x = dgx_ref + std::size_t(p) * vh * kVD;
      r.z = dgz + std::size_t(p) * vh * kVD;
      r.weight = dgnw;
      r.v_heads = vh;
      r.v_dim = kVD;
      r.eps = 1e-6f;
      check(gdnk::gated_norm(r, nullptr) == cudaSuccess, "ref gnorm launch");
    }
    check(cudaDeviceSynchronize() == cudaSuccess, "gnorm sync");
    std::vector<float> bx(std::size_t(kRows) * vh * kVD), rx(bx.size());
    cudaMemcpy(bx.data(), dgx, bx.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(rx.data(), dgx_ref, rx.size() * 4, cudaMemcpyDeviceToHost);
    const double nerr = rel_err(bx, rx);
    std::printf("%s batch gated norm vs sequential: rel=%.3e (tol 1e-5)\n", nerr <= 1e-5 ? "PASS" : "FAIL",
                nerr);
    g_fail |= nerr > 1e-5;
  }

  std::printf(g_fail ? "FAILURES\n" : "ALL PASS\n");
  return g_fail ? 1 : 0;
}
