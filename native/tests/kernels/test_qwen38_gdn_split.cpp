// GDN head-split parity gate (plans/20261202_gdn-head-split.md, half-3 item 6 — run BEFORE any model
// run). A card's 24-head block must produce BITWISE the same state and outputs as the full 48-head
// kernel computes for those same heads: conv is per-channel, the recurrence per (v-head, k-head group
// of 3), the norm per head. Any mismatch is a hidden cross-head coupling — stop and investigate; a
// tolerance is never the answer here. Covers every form the split runs: the eager step (gdn.cu
// <24,8>), the verify scan (gdn_recurrent_steps <24,8>, snapshots included — that is the gsnaps card
// stride), the prefill scan (gdn_recurrent_chunk), the card gather mapping, the plane-gathered conv
// (csnaps stride), the gated norm (single + rows), and both CPU oracle guards for v_heads==24
// (gdn.cu, batch_gdn.cu): oracle(24) must equal oracle(48) block-for-block BITWISE (same FP64
// arithmetic, relabelled heads) and each GPU card kernel must match its oracle within the pack's
// usual fp32 bound. One sm_120 card; synthetic inputs from a fixed LCG; no model, no snapshot.
#include "arch/qwen38/kernels/batch/batch_gdn.h"
#include "arch/qwen38/model/model_data.h"
#include "kernels/gdn/conv.h"
#include "kernels/gdn/gates.h"
#include "kernels/gdn/gdn.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <string>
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
  unsigned long long s = 20261202ULL;
  float unit() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return float((s >> 40) & 0xFFFFFF) / float(0xFFFFFF);  // [0,1]
  }
  float centered() { return 2.0f * unit() - 1.0f; }
};

// Shape27 geometry: 48 v-heads over 16 k-heads (group 3); a card owns 24 + 8.
constexpr int kKH = gdnk::GDN_K_HEADS;   // 16
constexpr int kCKH = kKH / 2;            // 8
constexpr int kKD = gdnk::GDN_K_DIM;     // 128
constexpr int kVD = gdnk::GDN_V_DIM;     // 128
constexpr int kVH = S::LIN_VALUE_HEADS;  // 48
constexpr int kCVH = kVH / 2;            // 24
constexpr int kConvD = S::LIN_CONV_DIM;          // 10240
constexpr int kCardConv = kConvD / 2;            // 5120
constexpr int kVTot = S::LIN_VALUE_DIM_TOT;      // 6144
constexpr int kCardVTot = kVTot / 2;             // 3072
constexpr std::size_t kStateN = std::size_t(kVH) * kKD * kVD;
constexpr std::size_t kCardStateN = std::size_t(kCVH) * kKD * kVD;

// Card channel index in the gathered block [q_h|k_h|v_h] -> full plane row [q16|k16|v48].
std::size_t chan_map(int card_c, int d) {
  if (card_c < kCKH * kKD) return std::size_t(d) * (kCKH * kKD) + card_c;
  if (card_c < 2 * kCKH * kKD)
    return std::size_t(kKH) * kKD + std::size_t(d) * (kCKH * kKD) + (card_c - kCKH * kKD);
  return 2 * std::size_t(kKH) * kKD + std::size_t(d) * kCardVTot + (card_c - 2 * kCKH * kKD);
}

// Bitwise: `card` (rows x card_pitch, row-major) against `full` rows at [col0, col0+card_pitch).
void bitwise_rows(const std::string& tag, const std::vector<float>& full, std::size_t full_pitch,
                  std::size_t col0, std::size_t rows, const std::vector<float>& card,
                  std::size_t card_pitch) {
  bool eq = col0 + card_pitch <= full_pitch && card.size() >= rows * card_pitch;
  for (std::size_t r = 0; eq && r < rows; ++r)
    eq = std::memcmp(full.data() + r * full_pitch + col0, card.data() + r * card_pitch,
                     card_pitch * sizeof(float)) == 0;
  std::printf("%s %s bitwise\n", eq ? "PASS" : "FAIL", tag.c_str());
  g_fail |= !eq;
}

void bitwise_rows_d(const std::string& tag, const std::vector<double>& full, std::size_t full_pitch,
                    std::size_t col0, std::size_t rows, const std::vector<double>& card,
                    std::size_t card_pitch) {
  bool eq = col0 + card_pitch <= full_pitch && card.size() >= rows * card_pitch;
  for (std::size_t r = 0; eq && r < rows; ++r)
    eq = std::memcmp(full.data() + r * full_pitch + col0, card.data() + r * card_pitch,
                     card_pitch * sizeof(double)) == 0;
  std::printf("%s %s bitwise\n", eq ? "PASS" : "FAIL", tag.c_str());
  g_fail |= !eq;
}

// Bitwise: card against a per-channel-gathered view of full. Card rows are [planes x card_w]
// (card_pitch = planes * card_w, planes = 1 for y rows, 3 for history/snapshots); full rows are
// [planes x full_w]; channel cc of plane rr maps to full row offset rr * full_w + chan_map(cc, d).
void bitwise_chan(const std::string& tag, const std::vector<float>& full, std::size_t full_pitch,
                  std::size_t rows, const std::vector<float>& card, std::size_t card_pitch,
                  std::size_t card_w, std::size_t full_w, int d) {
  bool eq = card.size() >= rows * card_pitch;
  for (std::size_t r = 0; eq && r < rows; ++r)
    for (std::size_t c = 0; c < card_pitch; ++c) {
      const std::size_t rr = c / card_w, cc = c % card_w;
      if (std::memcmp(&full[r * full_pitch + rr * full_w + chan_map(int(cc), d)],
                      &card[r * card_pitch + c], sizeof(float)) != 0) {
        eq = false;
        break;
      }
    }
  std::printf("%s %s bitwise\n", eq ? "PASS" : "FAIL", tag.c_str());
  g_fail |= !eq;
}

double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
  double worst = 0.0, sq = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, std::fabs(double(a[i]) - double(b[i])));
    sq += double(b[i]) * double(b[i]);
  }
  return worst / (std::sqrt(sq / double(b.size())) + 1e-12);
}

void numeric(const std::string& tag, const std::vector<float>& got, const std::vector<float>& ref,
             double tol = 1e-5) {
  const double e = rel_err(got, ref);
  std::printf("%s %s vs oracle rel=%.3e (tol %.0e)\n", e <= tol ? "PASS" : "FAIL", tag.c_str(), e, tol);
  g_fail |= e > tol;
}

auto dev = [](const std::vector<float>& h) {
  float* p = nullptr;
  cudaMalloc((void**)&p, h.size() * sizeof(float));
  cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
  return p;
};

std::vector<float> get(const float* dptr, std::size_t n) {
  std::vector<float> h(n);
  cudaMemcpy(h.data(), dptr, n * sizeof(float), cudaMemcpyDeviceToHost);
  return h;
}

// rows x card_pitch extraction of a contiguous column block from a rows x full_pitch plane.
std::vector<float> slice(const std::vector<float>& full, std::size_t full_pitch, std::size_t col0,
                         std::size_t rows, std::size_t card_pitch) {
  std::vector<float> out(rows * card_pitch);
  for (std::size_t r = 0; r < rows; ++r)
    std::memcpy(out.data() + r * card_pitch, full.data() + r * full_pitch + col0,
                card_pitch * sizeof(float));
  return out;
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
    std::printf("skip: needs an sm_120 card\n");
    return 0;
  }
  if (cudaSetDevice(0) != cudaSuccess) {
    std::printf("FAIL set device\n");
    return 1;
  }

  Lcg rng;
  constexpr int kN = 4;  // verify-scan rows; snapshots cover rows 0..kN-2

  // ============================================================== 1. eager single-token step
  {
    std::vector<float> q(std::size_t(kKH) * kKD), k(std::size_t(kKH) * kKD), v(std::size_t(kVH) * kVD);
    std::vector<float> beta(kVH), g(kVH), st(kStateN);
    for (auto& x : q) x = rng.centered();
    for (auto& x : k) x = rng.centered();
    for (auto& x : v) x = rng.centered();
    for (auto& x : beta) x = rng.unit();
    for (auto& x : g) x = -6.0f * rng.unit();
    for (auto& x : st) x = 0.25f * rng.centered();

    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dbeta = dev(beta), *dg = dev(g);
    float *dst = dev(st), *dout = nullptr;
    cudaMalloc((void**)&dout, std::size_t(kVH) * kVD * sizeof(float));
    gdnk::GdnStepArgs a;
    a.q = dq; a.k = dk; a.v = dv; a.beta = dbeta; a.g = dg; a.state = dst; a.out = dout;
    a.v_heads = kVH;
    check(gdnk::gdn_recurrent_step(a, nullptr) == cudaSuccess, "full step launch");
    check(cudaDeviceSynchronize() == cudaSuccess, "full step sync");
    const auto out_full = get(dout, std::size_t(kVH) * kVD);
    const auto st_full = get(dst, kStateN);

    std::vector<double> ref48_st(kStateN), ref48_out(std::size_t(kVH) * kVD);
    {
      gdnk::GdnStepArgs ha;
      ha.q = q.data(); ha.k = k.data(); ha.v = v.data(); ha.beta = beta.data(); ha.g = g.data();
      ha.v_heads = kVH;
      std::vector<double> s0(st.begin(), st.end());
      ref48_st = s0;
      gdnk::gdn_recurrent_step_cpu(ha, ref48_st.data(), ref48_out.data());
    }

    for (int d = 0; d < 2; ++d) {
      gdnk::GdnStepArgs c;
      c.q = dq + std::size_t(d) * kCKH * kKD;
      c.k = dk + std::size_t(d) * kCKH * kKD;
      c.v = dv + std::size_t(d) * kCVH * kVD;
      c.beta = dbeta + std::size_t(d) * kCVH;
      c.g = dg + std::size_t(d) * kCVH;
      float* st_card = nullptr;
      cudaMalloc((void**)&st_card, kCardStateN * sizeof(float));
      cudaMemcpy(st_card, st.data() + std::size_t(d) * kCardStateN, kCardStateN * sizeof(float),
                 cudaMemcpyHostToDevice);
      float* out_card = nullptr;
      cudaMalloc((void**)&out_card, std::size_t(kCVH) * kVD * sizeof(float));
      c.state = st_card; c.out = out_card; c.v_heads = kCVH;
      check(gdnk::gdn_recurrent_step(c, nullptr) == cudaSuccess, "card step launch");
      check(cudaDeviceSynchronize() == cudaSuccess, "card step sync");

      bitwise_rows("eager step out  card " + std::to_string(d), out_full, std::size_t(kVH) * kVD,
                   std::size_t(d) * kCVH * kVD, 1, get(out_card, std::size_t(kCVH) * kVD),
                   std::size_t(kCVH) * kVD);
      bitwise_rows("eager step state card " + std::to_string(d), st_full, kStateN,
                   std::size_t(d) * kCardStateN, 1, get(st_card, kCardStateN), kCardStateN);

      std::vector<double> refc_st(kCardStateN), refc_out(std::size_t(kCVH) * kVD);
      {
        gdnk::GdnStepArgs hc;
        hc.q = q.data() + std::size_t(d) * kCKH * kKD;
        hc.k = k.data() + std::size_t(d) * kCKH * kKD;
        hc.v = v.data() + std::size_t(d) * kCVH * kVD;
        hc.beta = beta.data() + std::size_t(d) * kCVH;
        hc.g = g.data() + std::size_t(d) * kCVH;
        hc.v_heads = kCVH;
        std::copy(st.begin() + d * kCardStateN, st.begin() + (d + 1) * kCardStateN, refc_st.begin());
        gdnk::gdn_recurrent_step_cpu(hc, refc_st.data(), refc_out.data());
      }
      bitwise_rows_d("oracle24 state card " + std::to_string(d), ref48_st, kStateN,
                     std::size_t(d) * kCardStateN, 1, refc_st, kCardStateN);
      bitwise_rows_d("oracle24 out    card " + std::to_string(d), ref48_out, std::size_t(kVH) * kVD,
                     std::size_t(d) * kCVH * kVD, 1, refc_out, std::size_t(kCVH) * kVD);
      std::vector<float> o64_out(refc_out.size()), o64_st(refc_st.size());
      for (std::size_t i = 0; i < refc_out.size(); ++i) o64_out[i] = float(refc_out[i]);
      for (std::size_t i = 0; i < refc_st.size(); ++i) o64_st[i] = float(refc_st[i]);
      numeric("step24 out   card " + std::to_string(d), get(out_card, refc_out.size()), o64_out);
      numeric("step24 state card " + std::to_string(d), get(st_card, refc_st.size()), o64_st);
      cudaFree(st_card); cudaFree(out_card);
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dbeta); cudaFree(dg);
    cudaFree(dst); cudaFree(dout);
  }

  // ============================================================== 2. verify batch scan (+ snaps)
  {
    std::vector<float> q(std::size_t(kN) * kKH * kKD), k(std::size_t(kN) * kKH * kKD);
    std::vector<float> v(std::size_t(kN) * kVH * kVD), beta(std::size_t(kN) * kVH), g(std::size_t(kN) * kVH);
    std::vector<float> st(kStateN);
    for (auto& x : q) x = rng.centered();
    for (auto& x : k) x = rng.centered();
    for (auto& x : v) x = rng.centered();
    for (auto& x : beta) x = rng.unit();
    for (auto& x : g) x = -6.0f * rng.unit();
    for (auto& x : st) x = 0.25f * rng.centered();

    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dbeta = dev(beta), *dg = dev(g);
    float *dst = dev(st), *dout = nullptr;
    cudaMalloc((void**)&dout, std::size_t(kN) * kVH * kVD * sizeof(float));
    float* dsnaps = nullptr;
    cudaMalloc((void**)&dsnaps, std::size_t(kN - 1) * kStateN * sizeof(float));
    batch::GdnStepsArgs a;
    a.q = dq; a.k = dk; a.v = dv; a.beta = dbeta; a.g = dg; a.state = dst; a.out = dout;
    a.v_heads = kVH; a.n = kN; a.snaps = dsnaps; a.snap_end = kN - 1;
    check(batch::gdn_recurrent_steps(a, nullptr) == cudaSuccess, "full steps launch");
    check(cudaDeviceSynchronize() == cudaSuccess, "full steps sync");
    const auto out_full = get(dout, std::size_t(kN) * kVH * kVD);
    const auto st_full = get(dst, kStateN);
    const auto snaps_full = get(dsnaps, std::size_t(kN - 1) * kStateN);

    for (int d = 0; d < 2; ++d) {
      const auto qc = slice(q, std::size_t(kKH) * kKD, std::size_t(d) * kCKH * kKD, kN, kCKH * kKD);
      const auto kc = slice(k, std::size_t(kKH) * kKD, std::size_t(d) * kCKH * kKD, kN, kCKH * kKD);
      const auto vc = slice(v, std::size_t(kVH) * kVD, std::size_t(d) * kCVH * kVD, kN, kCVH * kVD);
      const auto betac = slice(beta, kVH, std::size_t(d) * kCVH, kN, kCVH);
      const auto gc = slice(g, kVH, std::size_t(d) * kCVH, kN, kCVH);
      float *dqc = dev(qc), *dkc = dev(kc), *dvc = dev(vc), *dbc = dev(betac), *dgc = dev(gc);
      float* stc = nullptr;
      cudaMalloc((void**)&stc, kCardStateN * sizeof(float));
      cudaMemcpy(stc, st.data() + std::size_t(d) * kCardStateN, kCardStateN * sizeof(float),
                 cudaMemcpyHostToDevice);
      float* outc = nullptr;
      cudaMalloc((void**)&outc, std::size_t(kN) * kCVH * kVD * sizeof(float));
      float* snapc = nullptr;
      cudaMalloc((void**)&snapc, std::size_t(kN - 1) * kCardStateN * sizeof(float));
      batch::GdnStepsArgs c;
      c.q = dqc; c.k = dkc; c.v = dvc; c.beta = dbc; c.g = dgc; c.state = stc; c.out = outc;
      c.v_heads = kCVH; c.n = kN; c.snaps = snapc; c.snap_end = kN - 1;
      check(batch::gdn_recurrent_steps(c, nullptr) == cudaSuccess, "card steps launch");
      check(cudaDeviceSynchronize() == cudaSuccess, "card steps sync");

      bitwise_rows("steps out   card " + std::to_string(d), out_full, std::size_t(kVH) * kVD,
                   std::size_t(d) * kCVH * kVD, kN, get(outc, std::size_t(kN) * kCVH * kVD),
                   std::size_t(kCVH) * kVD);
      bitwise_rows("steps state card " + std::to_string(d), st_full, kStateN,
                   std::size_t(d) * kCardStateN, 1, get(stc, kCardStateN), kCardStateN);
      bitwise_rows("steps snaps card " + std::to_string(d), snaps_full, kStateN,
                   std::size_t(d) * kCardStateN, kN - 1, get(snapc, std::size_t(kN - 1) * kCardStateN),
                   kCardStateN);

      // batch oracle guard: fp64 chain from the card's seed state vs the card kernel.
      std::vector<double> oc_st(kCardStateN), oc_out(std::size_t(kN) * kCVH * kVD);
      std::copy(st.begin() + d * kCardStateN, st.begin() + (d + 1) * kCardStateN, oc_st.begin());
      batch::GdnStepsArgs ho;
      ho.q = qc.data(); ho.k = kc.data(); ho.v = vc.data(); ho.beta = betac.data(); ho.g = gc.data();
      ho.v_heads = kCVH; ho.n = kN;
      batch::gdn_recurrent_steps_cpu(ho, oc_st.data(), oc_out.data());
      std::vector<float> o64_out(oc_out.size()), o64_st(oc_st.size());
      for (std::size_t i = 0; i < oc_out.size(); ++i) o64_out[i] = float(oc_out[i]);
      for (std::size_t i = 0; i < oc_st.size(); ++i) o64_st[i] = float(oc_st[i]);
      numeric("steps24 out   card " + std::to_string(d), get(outc, oc_out.size()), o64_out);
      numeric("steps24 state card " + std::to_string(d), get(stc, oc_st.size()), o64_st);
      cudaFree(dqc); cudaFree(dkc); cudaFree(dvc); cudaFree(dbc); cudaFree(dgc);
      cudaFree(stc); cudaFree(outc); cudaFree(snapc);
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dbeta); cudaFree(dg);
    cudaFree(dst); cudaFree(dout); cudaFree(dsnaps);
  }

  // ============================================================== 3. prefill chunk scan
  {
    constexpr int kC = 9;  // crosses the 8-row boundary the chained path used
    std::vector<float> q(std::size_t(kC) * kKH * kKD), k(std::size_t(kC) * kKH * kKD);
    std::vector<float> v(std::size_t(kC) * kVH * kVD), beta(std::size_t(kC) * kVH), g(std::size_t(kC) * kVH);
    std::vector<float> st(kStateN);
    for (auto& x : q) x = rng.centered();
    for (auto& x : k) x = rng.centered();
    for (auto& x : v) x = rng.centered();
    for (auto& x : beta) x = rng.unit();
    for (auto& x : g) x = -6.0f * rng.unit();
    for (auto& x : st) x = 0.25f * rng.centered();
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dbeta = dev(beta), *dg = dev(g);
    float *dst = dev(st), *dout = nullptr;
    cudaMalloc((void**)&dout, std::size_t(kC) * kVH * kVD * sizeof(float));
    batch::GdnStepsArgs a;
    a.q = dq; a.k = dk; a.v = dv; a.beta = dbeta; a.g = dg; a.state = dst; a.out = dout;
    a.v_heads = kVH; a.n = kC;
    check(batch::gdn_recurrent_chunk(a, nullptr) == cudaSuccess, "full chunk launch");
    check(cudaDeviceSynchronize() == cudaSuccess, "full chunk sync");
    const auto out_full = get(dout, std::size_t(kC) * kVH * kVD);
    const auto st_full = get(dst, kStateN);
    for (int d = 0; d < 2; ++d) {
      const auto qc = slice(q, std::size_t(kKH) * kKD, std::size_t(d) * kCKH * kKD, kC, kCKH * kKD);
      const auto kc = slice(k, std::size_t(kKH) * kKD, std::size_t(d) * kCKH * kKD, kC, kCKH * kKD);
      const auto vc = slice(v, std::size_t(kVH) * kVD, std::size_t(d) * kCVH * kVD, kC, kCVH * kVD);
      const auto betac = slice(beta, kVH, std::size_t(d) * kCVH, kC, kCVH);
      const auto gc = slice(g, kVH, std::size_t(d) * kCVH, kC, kCVH);
      float *dqc = dev(qc), *dkc = dev(kc), *dvc = dev(vc), *dbc = dev(betac), *dgc = dev(gc);
      float* stc = nullptr;
      cudaMalloc((void**)&stc, kCardStateN * sizeof(float));
      cudaMemcpy(stc, st.data() + std::size_t(d) * kCardStateN, kCardStateN * sizeof(float),
                 cudaMemcpyHostToDevice);
      float* outc = nullptr;
      cudaMalloc((void**)&outc, std::size_t(kC) * kCVH * kVD * sizeof(float));
      batch::GdnStepsArgs c;
      c.q = dqc; c.k = dkc; c.v = dvc; c.beta = dbc; c.g = dgc; c.state = stc; c.out = outc;
      c.v_heads = kCVH; c.n = kC;
      check(batch::gdn_recurrent_chunk(c, nullptr) == cudaSuccess, "card chunk launch");
      check(cudaDeviceSynchronize() == cudaSuccess, "card chunk sync");
      bitwise_rows("chunk out   card " + std::to_string(d), out_full, std::size_t(kVH) * kVD,
                   std::size_t(d) * kCVH * kVD, kC, get(outc, std::size_t(kC) * kCVH * kVD),
                   std::size_t(kCVH) * kVD);
      bitwise_rows("chunk state card " + std::to_string(d), st_full, kStateN,
                   std::size_t(d) * kCardStateN, 1, get(stc, kCardStateN), kCardStateN);
      cudaFree(dqc); cudaFree(dkc); cudaFree(dvc); cudaFree(dbc); cudaFree(dgc);
      cudaFree(stc); cudaFree(outc);
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dbeta); cudaFree(dg);
    cudaFree(dst); cudaFree(dout);
  }

  // ============================================================== 4. card gather mapping
  {
    std::vector<float> qkv(std::size_t(kN) * kConvD);
    for (auto& x : qkv) x = rng.centered();
    float* dqkv = dev(qkv);
    float *dq = nullptr, *dk = nullptr, *dv = nullptr;
    cudaMalloc((void**)&dq, std::size_t(kN) * kKH * kKD * sizeof(float));
    cudaMalloc((void**)&dk, std::size_t(kN) * kKH * kKD * sizeof(float));
    cudaMalloc((void**)&dv, std::size_t(kN) * kVTot * sizeof(float));
    batch::GatherQkvRowsArgs a;
    a.qkv = dqkv; a.q = dq; a.k = dk; a.v = dv;
    a.key_heads = kKH; a.key_dim = kKD; a.value_heads = kVH; a.value_dim = kVD;
    a.rows = kN; a.qkv_stride = kConvD; a.grouped = false;
    check(batch::gather_qkv_rows(a, nullptr) == cudaSuccess, "full gather launch");
    check(cudaDeviceSynchronize() == cudaSuccess, "full gather sync");
    const auto qf = get(dq, std::size_t(kN) * kKH * kKD);
    const auto kf = get(dk, std::size_t(kN) * kKH * kKD);
    const auto vf = get(dv, std::size_t(kN) * kVTot);
    for (int d = 0; d < 2; ++d) {
      std::vector<float> qc(std::size_t(kN) * kCardConv);
      for (std::size_t p = 0; p < kN; ++p)
        for (int cc = 0; cc < kCardConv; ++cc)
          qc[p * kCardConv + cc] = qkv[p * kConvD + chan_map(cc, d)];
      float* dqc = dev(qc);
      float *gq = nullptr, *gk = nullptr, *gv = nullptr;
      cudaMalloc((void**)&gq, std::size_t(kN) * kCKH * kKD * sizeof(float));
      cudaMalloc((void**)&gk, std::size_t(kN) * kCKH * kKD * sizeof(float));
      cudaMalloc((void**)&gv, std::size_t(kN) * kCardVTot * sizeof(float));
      batch::GatherQkvRowsArgs c;
      c.qkv = dqc; c.q = gq; c.k = gk; c.v = gv;
      c.key_heads = kCKH; c.key_dim = kKD; c.value_heads = kCVH; c.value_dim = kVD;
      c.rows = kN; c.qkv_stride = kCardConv; c.grouped = false;
      check(batch::gather_qkv_rows(c, nullptr) == cudaSuccess, "card gather launch");
      check(cudaDeviceSynchronize() == cudaSuccess, "card gather sync");
      bitwise_rows("gather q card " + std::to_string(d), qf, std::size_t(kKH) * kKD,
                   std::size_t(d) * kCKH * kKD, kN, get(gq, std::size_t(kN) * kCKH * kKD),
                   std::size_t(kCKH * kKD));
      bitwise_rows("gather k card " + std::to_string(d), kf, std::size_t(kKH) * kKD,
                   std::size_t(d) * kCKH * kKD, kN, get(gk, std::size_t(kN) * kCKH * kKD),
                   std::size_t(kCKH * kKD));
      bitwise_rows("gather v card " + std::to_string(d), vf, std::size_t(kVTot),
                   std::size_t(d) * kCardVTot, kN, get(gv, std::size_t(kN) * kCardVTot),
                   std::size_t(kCardVTot));
      cudaFree(dqc); cudaFree(gq); cudaFree(gk); cudaFree(gv);
    }
    cudaFree(dqkv); cudaFree(dq); cudaFree(dk); cudaFree(dv);
  }

  // ============================================================== 5. conv (single + rows + snaps)
  {
    std::vector<float> x(std::size_t(kN) * kConvD), w(std::size_t(kConvD) * gdnk::CONV_K);
    std::vector<float> h(std::size_t(gdnk::CONV_K - 1) * kConvD);
    for (auto& v : x) v = rng.centered();
    for (auto& v : w) v = 0.5f * rng.centered();
    for (auto& v : h) v = 0.25f * rng.centered();
    float *dx = dev(x), *dw = dev(w);
    // full rows run (n = kN) with snapshots; the card rows run feeds off the SAME plane data.
    float *dh_f = dev(h), *dy_f = nullptr, *dsn_f = nullptr;
    cudaMalloc((void**)&dy_f, std::size_t(kN) * kConvD * sizeof(float));
    cudaMalloc((void**)&dsn_f, std::size_t(kN - 1) * (gdnk::CONV_K - 1) * kConvD * sizeof(float));
    batch::ConvStepsArgs fr;
    fr.x = dx; fr.x_stride = kConvD; fr.weight = dw; fr.history = dh_f; fr.y = dy_f;
    fr.conv_dim = kConvD; fr.n = kN; fr.snaps = dsn_f; fr.snap_end = kN - 1;
    check(batch::conv_silu_steps(fr, nullptr) == cudaSuccess, "full conv rows launch");
    check(cudaDeviceSynchronize() == cudaSuccess, "full conv rows sync");
    const auto y_f = get(dy_f, std::size_t(kN) * kConvD);
    const auto sn_f = get(dsn_f, std::size_t(kN - 1) * (gdnk::CONV_K - 1) * kConvD);
    // single-token full run for the plain conv_silu_step comparison
    float *dh1 = dev(h), *dy1 = nullptr;
    cudaMalloc((void**)&dy1, kConvD * sizeof(float));
    {
      gdnk::ConvStepArgs s;
      s.x = dx; s.weight = dw; s.history = dh1; s.y = dy1; s.conv_dim = kConvD;
      check(gdnk::conv_silu_step(s, nullptr) == cudaSuccess, "full conv single launch");
      check(cudaDeviceSynchronize() == cudaSuccess, "full conv single sync");
    }
    const auto y1 = get(dy1, kConvD);
    const auto h1 = get(dh1, (gdnk::CONV_K - 1) * kConvD);

    for (int d = 0; d < 2; ++d) {
      std::vector<float> xc(std::size_t(kN) * kCardConv), wc(std::size_t(kCardConv) * gdnk::CONV_K);
      std::vector<float> hc(std::size_t(gdnk::CONV_K - 1) * kCardConv);
      for (int cc = 0; cc < kCardConv; ++cc) {
        const std::size_t fc = chan_map(cc, d);
        for (int kk = 0; kk < gdnk::CONV_K; ++kk) wc[cc * gdnk::CONV_K + kk] = w[fc * gdnk::CONV_K + kk];
        for (int rr = 0; rr < gdnk::CONV_K - 1; ++rr)
          hc[rr * kCardConv + cc] = h[rr * kConvD + fc];
        for (int p = 0; p < kN; ++p) xc[p * kCardConv + cc] = x[p * kConvD + fc];
      }
      float *dxc = dev(xc), *dwc = dev(wc);
      // single-token card conv
      float *dhc1 = dev(hc), *dyc1 = nullptr;
      cudaMalloc((void**)&dyc1, kCardConv * sizeof(float));
      {
        gdnk::ConvStepArgs c;
        c.x = dxc; c.weight = dwc; c.history = dhc1; c.y = dyc1; c.conv_dim = kCardConv;
        check(gdnk::conv_silu_step(c, nullptr) == cudaSuccess, "card conv single launch");
        check(cudaDeviceSynchronize() == cudaSuccess, "card conv single sync");
      }
      bitwise_chan("conv single y  card " + std::to_string(d), y1, kConvD, 1, get(dyc1, kCardConv),
                   kCardConv, kCardConv, kConvD, d);
      bitwise_chan("conv single h  card " + std::to_string(d), h1, (gdnk::CONV_K - 1) * kConvD, 1,
                   get(dhc1, hc.size()), hc.size(), kCardConv, kConvD, d);
      // rows form with snaps (the csnaps card stride = (CONV_K-1) * kCardConv)
      float *dhc = dev(hc), *dyc = nullptr, *dsc = nullptr;
      cudaMalloc((void**)&dyc, std::size_t(kN) * kCardConv * sizeof(float));
      cudaMalloc((void**)&dsc, std::size_t(kN - 1) * (gdnk::CONV_K - 1) * kCardConv * sizeof(float));
      batch::ConvStepsArgs cr;
      cr.x = dxc; cr.x_stride = kCardConv; cr.weight = dwc; cr.history = dhc; cr.y = dyc;
      cr.conv_dim = kCardConv; cr.n = kN; cr.snaps = dsc; cr.snap_end = kN - 1;
      check(batch::conv_silu_steps(cr, nullptr) == cudaSuccess, "card conv rows launch");
      check(cudaDeviceSynchronize() == cudaSuccess, "card conv rows sync");
      bitwise_chan("conv rows y    card " + std::to_string(d), y_f, kConvD, kN,
                   get(dyc, std::size_t(kN) * kCardConv), kCardConv, kCardConv, kConvD, d);
      bitwise_chan("conv snaps     card " + std::to_string(d), sn_f, (gdnk::CONV_K - 1) * kConvD,
                   kN - 1, get(dsc, std::size_t(kN - 1) * (gdnk::CONV_K - 1) * kCardConv),
                   (gdnk::CONV_K - 1) * kCardConv, kCardConv, kConvD, d);
      cudaFree(dxc); cudaFree(dwc); cudaFree(dhc1); cudaFree(dyc1);
      cudaFree(dhc); cudaFree(dyc); cudaFree(dsc);
    }
    cudaFree(dx); cudaFree(dw); cudaFree(dh_f); cudaFree(dy_f); cudaFree(dsn_f);
    cudaFree(dh1); cudaFree(dy1);
  }

  // ============================================================== 6. gated norm (single + rows)
  {
    std::vector<float> w(kVD);  // shared [v_dim] vector — replicated by placement, never split
    for (auto& v : w) v = 1.0f + 0.3f * rng.centered();
    float* dw = dev(w);
    {  // single-token form
      std::vector<float> x(std::size_t(kVH) * kVD), z(std::size_t(kVH) * kVD);
      for (auto& v : x) v = rng.centered();
      for (auto& v : z) v = rng.centered();
      float *dx = dev(x), *dz = dev(z);
      gdnk::GatedNormArgs a;
      a.x = dx; a.z = dz; a.weight = dw; a.v_heads = kVH; a.v_dim = kVD; a.eps = 1e-6f;
      check(gdnk::gated_norm(a, nullptr) == cudaSuccess, "full gnorm launch");
      check(cudaDeviceSynchronize() == cudaSuccess, "full gnorm sync");
      const auto xn = get(dx, x.size());
      for (int d = 0; d < 2; ++d) {
        const auto xc = slice(x, std::size_t(kVH) * kVD, std::size_t(d) * kCardVTot, 1, kCardVTot);
        const auto zc = slice(z, std::size_t(kVH) * kVD, std::size_t(d) * kCardVTot, 1, kCardVTot);
        float *dxc = dev(xc), *dzc = dev(zc);
        gdnk::GatedNormArgs c;
        c.x = dxc; c.z = dzc; c.weight = dw; c.v_heads = kCVH; c.v_dim = kVD; c.eps = 1e-6f;
        check(gdnk::gated_norm(c, nullptr) == cudaSuccess, "card gnorm launch");
        check(cudaDeviceSynchronize() == cudaSuccess, "card gnorm sync");
        bitwise_rows("gnorm single card " + std::to_string(d), xn, std::size_t(kVH) * kVD,
                     std::size_t(d) * kCardVTot, 1, get(dxc, kCardVTot), kCardVTot);
        cudaFree(dxc); cudaFree(dzc);
      }
      cudaFree(dx); cudaFree(dz);
    }
    {  // rows form (x/z ride wider blocks: the qkvz pitch case)
      std::vector<float> x(std::size_t(kN) * kVH * kVD), z(std::size_t(kN) * kVH * kVD);
      for (auto& v : x) v = rng.centered();
      for (auto& v : z) v = rng.centered();
      float *dx = dev(x), *dz = dev(z);
      batch::GatedNormRowsArgs a;
      a.x = dx; a.z = dz; a.weight = dw; a.heads = kVH; a.v_dim = kVD; a.rows = kN; a.eps = 1e-6f;
      check(batch::gated_norm_rows(a, nullptr) == cudaSuccess, "full gnorm rows launch");
      check(cudaDeviceSynchronize() == cudaSuccess, "full gnorm rows sync");
      const auto xn = get(dx, x.size());
      for (int d = 0; d < 2; ++d) {
        const auto xc = slice(x, std::size_t(kVH) * kVD, std::size_t(d) * kCardVTot, kN, kCardVTot);
        const auto zc = slice(z, std::size_t(kVH) * kVD, std::size_t(d) * kCardVTot, kN, kCardVTot);
        float *dxc = dev(xc), *dzc = dev(zc);
        batch::GatedNormRowsArgs c;
        c.x = dxc; c.z = dzc; c.weight = dw; c.heads = kCVH; c.v_dim = kVD; c.rows = kN; c.eps = 1e-6f;
        check(batch::gated_norm_rows(c, nullptr) == cudaSuccess, "card gnorm rows launch");
        check(cudaDeviceSynchronize() == cudaSuccess, "card gnorm rows sync");
        bitwise_rows("gnorm rows card " + std::to_string(d), xn, std::size_t(kVH) * kVD,
                     std::size_t(d) * kCardVTot, kN, get(dxc, std::size_t(kN) * kCardVTot),
                     kCardVTot);
        cudaFree(dxc); cudaFree(dzc);
      }
      cudaFree(dx); cudaFree(dz);
    }
    cudaFree(dw);
  }

  std::printf(g_fail ? "FAILURES\n" : "ALL PASS\n");
  return g_fail ? 1 : 0;
}
