// Verify-width (n-token) batch kernels against FP64 oracles, plus the n = 1 agreement with the single-token
// paths they are meant to replace:
//
//   batch_gemv   fp8 / nvfp4 / bf16 GEMVs over n rows   vs their FP64 host mirror, n = 1 vs kernels/quant
//   batch_moe    dedup + per-unique-expert gate/up/down vs the FP64 host mirror, n = 1 vs fused_moe_apply
//   batch_attn   n queries over one KV cache            vs the FP64 host mirror, n = 1 vs decode_attention,
//                                                       in the whole-cache and the one-KV-head layout
//   batch_gdn    n staged delta-rule updates            vs the FP64 host mirror, n = 1 vs gdn_recurrent_step
//
// Everything here runs on synthetic bytes at the checkpoint's shapes, so the numerics are checked without a
// 23 GB load; test_qwen35moe_batch_chain.cpp repeats the MoE check on the real weights. The device runs need
// sm_120 (the pack builds for sm_120a); the binary skips elsewhere.
//
// QWEN35MOE_BATCH_ATTN_BENCH=<rows> replaces the checks with a timing of one card's verify attention over that
// many cache rows, beside the shipped single-token pass: the shape measurement the verify width is chosen on.
#include "common/test_util.h"

#include "arch/qwen35moe/kernels/attn/decode_attn.h"
#include "arch/qwen35moe/kernels/batch/batch_attn.h"
#include "arch/qwen35moe/kernels/batch/batch_gdn.h"
#include "arch/qwen35moe/kernels/batch/batch_gemv.h"
#include "arch/qwen35moe/kernels/batch/batch_moe.h"
#include "arch/qwen35moe/kernels/moe/fused_experts.h"
#include "kernels/gdn/gdn.h"
#include "kernels/quant/gemv.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::test;
namespace bk = oblinfer::arch::qwen35moe::kernels;
namespace quant = oblinfer::kernels::quant;
namespace gdn = oblinfer::kernels::gdn;

namespace {

bool ok_all = true;
long checks_run = 0;

void check(bool cond, const std::string& what) {
  ++checks_run;
  std::printf("%s %s\n", cond ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  ok_all = ok_all && cond;
}

bool have_sm120() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return false;
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  return p.major == 12 && p.minor == 0;
}

// Relative-to-rms comparison of two device/host float buffers over the first `count` elements.
double worst_ratio(const float* got, const float* want, std::size_t count, double* rms_out) {
  double worst = 0.0, sq = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    worst = std::max(worst, std::fabs(double(got[i]) - double(want[i])));
    sq += double(want[i]) * double(want[i]);
  }
  const double rms = std::sqrt(sq / double(count ? count : 1));
  if (rms_out) *rms_out = rms;
  return rms > 0.0 ? worst / rms : worst;
}

double worst_ratio(const std::vector<float>& got, const std::vector<float>& want, std::size_t count,
                   double* rms_out) {
  return worst_ratio(got.data(), want.data(), count, rms_out);
}

// ---------------------------------------------------------------------- gemvs

void test_gemvs() {
  Rng rng(2026);
  const int nmax = bk::BATCH_MAX;

  // fp8 e4m3 [512, 2048]: an in_proj_z-sized projection.
  {
    const int rows = 512, cols = bk::MOE_HIDDEN;
    std::vector<std::uint8_t> hw(std::size_t(rows) * cols);
    for (auto& b : hw) b = std::uint8_t(rng.next() & 0x7Eu);
    std::vector<float> hx(std::size_t(nmax) * cols);
    for (auto& v : hx) v = float(rng.normal());
    std::uint8_t* dw = nullptr;
    float *dx = nullptr, *dy = nullptr, *dy1 = nullptr;
    OBLINFER_TEST_CUDA(cudaMalloc(&dw, hw.size()));
    OBLINFER_TEST_CUDA(cudaMalloc(&dx, hx.size() * 4));
    OBLINFER_TEST_CUDA(cudaMalloc(&dy, std::size_t(nmax) * rows * 4));
    OBLINFER_TEST_CUDA(cudaMalloc(&dy1, std::size_t(rows) * 4));
    OBLINFER_TEST_CUDA(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));

    // n = 1 first, through the shipped single-token kernel, so the batch rows can be compared against it.
    quant::Fp8GemvArgs s;
    s.w = dw;
    s.scale = 0.037f;
    s.x = dx;
    s.y = dy1;
    s.rows = rows;
    s.cols = cols;
    check(quant::fp8_gemv(s, nullptr) == cudaSuccess, "single-token fp8_gemv launch");
    OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
    std::vector<float> single(rows);
    OBLINFER_TEST_CUDA(cudaMemcpy(single.data(), dy1, single.size() * 4, cudaMemcpyDeviceToHost));

    for (int nn = 1; nn <= nmax; ++nn) {
      bk::Fp8GemvBatchArgs a;
      a.w = dw;
      a.scale = 0.037f;
      a.x = dx;
      a.y = dy;
      a.rows = rows;
      a.cols = cols;
      a.n = nn;
      check(bk::fp8_gemv_batch(a, nullptr) == cudaSuccess, "fp8_gemv_batch launch n=" + std::to_string(nn));
      OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
      std::vector<float> got(std::size_t(nn) * rows);
      OBLINFER_TEST_CUDA(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost));
      std::vector<float> want(std::size_t(nn) * rows);
      bk::Fp8GemvBatchArgs r = a;
      r.w = hw.data();
      r.x = hx.data();
      r.y = want.data();
      bk::fp8_gemv_batch_cpu(r);
      double rms = 0.0;
      const double ratio = worst_ratio(got, want, want.size(), &rms);
      check(ratio <= 2e-5, "fp8_gemv_batch n=" + std::to_string(nn) + " vs FP64: ratio=" + std::to_string(ratio) +
                               " rms=" + std::to_string(rms));
      if (nn == 1) {
        const double one = worst_ratio(got, single, single.size(), nullptr);
        check(one <= 1e-6, "fp8_gemv_batch n=1 matches the single-token kernel: ratio=" + std::to_string(one));
      }
    }
    {
      bk::Fp8GemvBatchArgs bad;
      bad.w = dw;
      bad.x = dx;
      bad.y = dy;
      bad.rows = rows;
      bad.cols = cols;
      bad.n = 0;
      check(bk::fp8_gemv_batch(bad, nullptr) == cudaErrorInvalidValue, "fp8_gemv_batch rejects n=0");
    }
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dy1);
  }

  // nvfp4 [2048, 512]: a down_proj-sized projection.
  {
    const int rows = bk::MOE_HIDDEN, cols = bk::MOE_INTER;
    std::vector<std::uint8_t> hw(std::size_t(rows) * (cols / 2)), hs(std::size_t(rows) * (cols / 16));
    for (auto& b : hw) b = std::uint8_t(rng.next() & 0xFFu);
    for (auto& b : hs) b = std::uint8_t(rng.next() & 0x7Eu);
    std::vector<float> hx(std::size_t(nmax) * cols);
    for (auto& v : hx) v = float(rng.normal());
    std::uint8_t *dw = nullptr, *ds = nullptr;
    float *dx = nullptr, *dy = nullptr;
    OBLINFER_TEST_CUDA(cudaMalloc(&dw, hw.size()));
    OBLINFER_TEST_CUDA(cudaMalloc(&ds, hs.size()));
    OBLINFER_TEST_CUDA(cudaMalloc(&dx, hx.size() * 4));
    OBLINFER_TEST_CUDA(cudaMalloc(&dy, std::size_t(nmax) * rows * 4));
    OBLINFER_TEST_CUDA(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    for (int nn = 1; nn <= nmax; ++nn) {
      bk::Nvfp4GemvBatchArgs a;
      a.w = dw;
      a.scales = ds;
      a.scale = 0.11f;
      a.x = dx;
      a.y = dy;
      a.rows = rows;
      a.cols = cols;
      a.n = nn;
      check(bk::nvfp4_gemv_batch(a, nullptr) == cudaSuccess, "nvfp4_gemv_batch launch n=" + std::to_string(nn));
      OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
      std::vector<float> got(std::size_t(nn) * rows);
      OBLINFER_TEST_CUDA(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost));
      std::vector<float> want(std::size_t(nn) * rows);
      bk::Nvfp4GemvBatchArgs r = a;
      r.w = hw.data();
      r.scales = hs.data();
      r.x = hx.data();
      r.y = want.data();
      bk::nvfp4_gemv_batch_cpu(r);
      double rms = 0.0;
      const double ratio = worst_ratio(got, want, want.size(), &rms);
      check(ratio <= 2e-5, "nvfp4_gemv_batch n=" + std::to_string(nn) + " vs FP64: ratio=" +
                               std::to_string(ratio) + " rms=" + std::to_string(rms));
    }
    cudaFree(dw);
    cudaFree(ds);
    cudaFree(dx);
    cudaFree(dy);
  }

  // bf16 [256, 2048]: a router-sized projection.
  {
    const int rows = 256, cols = bk::MOE_HIDDEN;
    std::vector<__nv_bfloat16> hw(std::size_t(rows) * cols);
    for (auto& b : hw) b = float_to_bf16(float(rng.normal()) * 0.05f);
    std::vector<float> hx(std::size_t(nmax) * cols);
    for (auto& v : hx) v = float(rng.normal());
    __nv_bfloat16* dw = nullptr;
    float *dx = nullptr, *dy = nullptr;
    OBLINFER_TEST_CUDA(cudaMalloc(&dw, hw.size() * 2));
    OBLINFER_TEST_CUDA(cudaMalloc(&dx, hx.size() * 4));
    OBLINFER_TEST_CUDA(cudaMalloc(&dy, std::size_t(nmax) * rows * 4));
    OBLINFER_TEST_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    for (int nn = 1; nn <= nmax; ++nn) {
      bk::Bf16GemvBatchArgs a;
      a.w = dw;
      a.x = dx;
      a.y = dy;
      a.rows = rows;
      a.cols = cols;
      a.n = nn;
      check(bk::bf16_gemv_batch(a, nullptr) == cudaSuccess, "bf16_gemv_batch launch n=" + std::to_string(nn));
      OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
      std::vector<float> got(std::size_t(nn) * rows);
      OBLINFER_TEST_CUDA(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost));
      std::vector<float> want(std::size_t(nn) * rows);
      bk::Bf16GemvBatchArgs r = a;
      r.w = hw.data();
      r.x = hx.data();
      r.y = want.data();
      bk::bf16_gemv_batch_cpu(r);
      double rms = 0.0;
      const double ratio = worst_ratio(got, want, want.size(), &rms);
      check(ratio <= 2e-5, "bf16_gemv_batch n=" + std::to_string(nn) + " vs FP64: ratio=" +
                               std::to_string(ratio) + " rms=" + std::to_string(rms));
    }
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
  }
}

// ----------------------------------------------------------------------- moe

// One expert's packed block, laid out the way placement packs the checkpoint: gate, up and down weights
// followed by their e4m3 block scales.
struct ExpertBytes {
  static constexpr std::size_t kW = std::size_t(bk::MOE_INTER) * (bk::MOE_HIDDEN / 2);  // gate or up weight
  static constexpr std::size_t kS = std::size_t(bk::MOE_INTER) * (bk::MOE_HIDDEN / 16);  // its block scales
  static constexpr std::size_t kDw = std::size_t(bk::MOE_HIDDEN) * (bk::MOE_INTER / 2);
  static constexpr std::size_t kDs = std::size_t(bk::MOE_HIDDEN) * (bk::MOE_INTER / 16);
  static constexpr std::size_t kStride = kW + kS + kW + kS + kDw + kDs;

  std::vector<std::uint8_t> bytes;
  std::vector<float> scale2;  // gate, up, down per expert
};

struct Offsets {
  std::int64_t gate_w, up_w, down_w, gate_s, up_s, down_s;
};

Offsets expert_offsets() {
  Offsets o;
  o.gate_w = 0;
  o.up_w = std::int64_t(ExpertBytes::kW + ExpertBytes::kS);
  o.down_w = std::int64_t(2 * (ExpertBytes::kW + ExpertBytes::kS));
  o.gate_s = std::int64_t(ExpertBytes::kW);
  o.up_s = std::int64_t(ExpertBytes::kW + ExpertBytes::kS + ExpertBytes::kW);
  o.down_s = std::int64_t(2 * (ExpertBytes::kW + ExpertBytes::kS) + ExpertBytes::kDw);
  return o;
}

void fill_expert_bytes(ExpertBytes& eb, int experts, Rng& rng) {
  eb.bytes.assign(std::size_t(experts) * ExpertBytes::kStride, 0);
  eb.scale2.assign(std::size_t(experts) * 3, 0.0f);
  // Codes avoid the e4m3 NaN patterns so the hardware decode and the reference agree byte for byte.
  for (auto& b : eb.bytes) b = std::uint8_t(rng.next() & 0x7Eu);
  for (auto& v : eb.scale2) v = float(rng.uniform(0.02, 0.2));
}

void test_batch_moe() {
  Rng rng(7717);
  constexpr int kExperts = 8;
  ExpertBytes eb;
  fill_expert_bytes(eb, kExperts, rng);
  const Offsets off = expert_offsets();
  const int nmax = bk::BATCH_MAX;

  std::uint8_t* dbytes = nullptr;
  OBLINFER_TEST_CUDA(cudaMalloc(&dbytes, eb.bytes.size()));
  OBLINFER_TEST_CUDA(cudaMemcpy(dbytes, eb.bytes.data(), eb.bytes.size(), cudaMemcpyHostToDevice));

  auto make_table = [&](const std::uint8_t* base, int remote) {
    std::vector<bk::BatchExpertBlock> t(kExperts);
    for (int e = 0; e < kExperts; ++e) {
      bk::BatchExpertBlock& b = t[std::size_t(e)];
      if (e == remote) continue;  // stride 0: the kernel sees an expert hosted on the other card
      b.w_base = base;
      b.s_base = base;
      b.stride_bytes = std::int64_t(ExpertBytes::kStride);
      b.scale_stride_bytes = std::int64_t(ExpertBytes::kStride);
      b.gate_w = off.gate_w;
      b.up_w = off.up_w;
      b.down_w = off.down_w;
      b.gate_s = off.gate_s;
      b.up_s = off.up_s;
      b.down_s = off.down_s;
      b.gate_scale2 = eb.scale2[std::size_t(e) * 3 + 0];
      b.up_scale2 = eb.scale2[std::size_t(e) * 3 + 1];
      b.down_scale2 = eb.scale2[std::size_t(e) * 3 + 2];
    }
    return t;
  };

  float *dx = nullptr, *dy = nullptr;
  int* dids = nullptr;
  float *dwts = nullptr, *dg = nullptr, *du = nullptr, *dd = nullptr;
  int* dplan = nullptr;
  OBLINFER_TEST_CUDA(cudaMalloc(&dx, std::size_t(nmax) * bk::MOE_HIDDEN * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dy, std::size_t(nmax) * bk::MOE_HIDDEN * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dids, bk::BATCH_PAIRS * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dwts, bk::BATCH_PAIRS * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dplan, (3 * bk::BATCH_PAIRS + 1 + bk::BATCH_PAIRS * bk::BATCH_MAX) * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dg, std::size_t(bk::BATCH_PAIRS) * bk::MOE_INTER * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&du, std::size_t(bk::BATCH_PAIRS) * bk::MOE_INTER * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dd, std::size_t(bk::BATCH_PAIRS) * bk::MOE_HIDDEN * 4));

  bk::BatchMoePlan plan;
  plan.unique_ids = dplan;
  plan.unique_count = dplan + bk::BATCH_PAIRS;
  plan.pair_unique = dplan + bk::BATCH_PAIRS + 1;
  plan.rows = dplan + 2 * bk::BATCH_PAIRS + 1;
  plan.pair_of = dplan + 3 * bk::BATCH_PAIRS + 1;

  std::vector<float> host_x(std::size_t(nmax) * bk::MOE_HIDDEN);
  for (auto& v : host_x) v = float(rng.normal());
  OBLINFER_TEST_CUDA(cudaMemcpy(dx, host_x.data(), host_x.size() * 4, cudaMemcpyHostToDevice));

  // Three routing patterns over BATCH_MAX * MOE_TOP_K pairs: every token picks the same eight experts (maximum
  // sharing), a rotation of the eight over the whole width (sharing by BATCH_MAX), and the same rotation with
  // expert 3 marked remote, which is how a cross-device expert arrives. Every expert holds exactly BATCH_MAX
  // rows at every n, which is the widest plan the buffers carry.
  int patterns[3][bk::BATCH_PAIRS];
  for (int i = 0; i < bk::BATCH_PAIRS; ++i) {
    patterns[0][i] = i % kExperts;
    patterns[1][i] = (i / kExperts + i % kExperts) % kExperts;
    patterns[2][i] = patterns[1][i];
  }

  for (int pt = 0; pt < 3; ++pt) {
    const int remote = pt == 2 ? 3 : -1;
    auto host_table = make_table(eb.bytes.data(), remote);
    auto dev_table = make_table(dbytes, remote);
    bk::BatchExpertBlock* dtab = nullptr;
    OBLINFER_TEST_CUDA(cudaMalloc(&dtab, sizeof(bk::BatchExpertBlock) * kExperts));
    OBLINFER_TEST_CUDA(cudaMemcpy(dtab, dev_table.data(), sizeof(bk::BatchExpertBlock) * kExperts,
                                cudaMemcpyHostToDevice));

    std::vector<int> ids(bk::BATCH_PAIRS);
    std::vector<float> wts(bk::BATCH_PAIRS);
    Rng wr(4242 + pt);
    for (int i = 0; i < bk::BATCH_PAIRS; ++i) {
      ids[std::size_t(i)] = patterns[pt][std::size_t(i)];
      wts[std::size_t(i)] = float(wr.uniform(0.02, 0.3));
    }
    OBLINFER_TEST_CUDA(cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(dwts, wts.data(), wts.size() * 4, cudaMemcpyHostToDevice));

    for (int nn = 1; nn <= nmax; ++nn) {
      bk::BatchMoeArgs a;
      a.layers = dtab;
      a.x = dx;
      a.ids = dids;
      a.weights = dwts;
      a.y = dy;
      a.scratch_gate = dg;
      a.scratch_up = du;
      a.scratch_down = dd;
      a.plan = plan;
      a.n = nn;
      check(bk::batch_moe_apply(a, nullptr) == cudaSuccess,
            "batch_moe_apply launch n=" + std::to_string(nn) + " pattern=" + std::to_string(pt));
      OBLINFER_TEST_CUDA(cudaDeviceSynchronize());

      bk::BatchMoePlanHost hp;
      bk::batch_moe_plan_cpu(ids.data(), nn, &hp);
      int dev_count = -1;
      std::vector<int> got_u(bk::BATCH_PAIRS), got_pu(bk::BATCH_PAIRS), got_rows(bk::BATCH_PAIRS);
      OBLINFER_TEST_CUDA(cudaMemcpy(&dev_count, plan.unique_count, 4, cudaMemcpyDeviceToHost));
      OBLINFER_TEST_CUDA(cudaMemcpy(got_u.data(), plan.unique_ids, got_u.size() * 4, cudaMemcpyDeviceToHost));
      OBLINFER_TEST_CUDA(cudaMemcpy(got_pu.data(), plan.pair_unique, got_pu.size() * 4, cudaMemcpyDeviceToHost));
      OBLINFER_TEST_CUDA(cudaMemcpy(got_rows.data(), plan.rows, got_rows.size() * 4, cudaMemcpyDeviceToHost));
      bool plan_ok = dev_count == hp.unique_count;
      for (int u = 0; u < dev_count && u < hp.unique_count; ++u) {
        plan_ok = plan_ok && got_u[std::size_t(u)] == hp.unique_ids[std::size_t(u)];
        plan_ok = plan_ok && got_rows[std::size_t(u)] == hp.rows[std::size_t(u)];
      }
      for (int d = 0; d < nn * bk::MOE_TOP_K; ++d) plan_ok = plan_ok && got_pu[std::size_t(d)] == hp.pair_unique[std::size_t(d)];
      check(plan_ok, "dedup plan n=" + std::to_string(nn) + " pattern=" + std::to_string(pt) +
                         " unique device=" + std::to_string(dev_count) + " host=" + std::to_string(hp.unique_count));

      std::vector<float> got(std::size_t(nn) * bk::MOE_HIDDEN);
      OBLINFER_TEST_CUDA(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost));
      std::vector<float> want(std::size_t(nn) * bk::MOE_HIDDEN, 0.0f);
      bk::BatchMoeArgs r = a;
      r.layers = host_table.data();
      r.x = host_x.data();
      r.ids = ids.data();
      r.weights = wts.data();
      r.y = want.data();
      bk::batch_moe_apply_cpu(r, hp);
      double rms = 0.0;
      const double ratio = worst_ratio(got, want, want.size(), &rms);
      check(ratio <= 1e-5, "batch_moe n=" + std::to_string(nn) + " pattern=" + std::to_string(pt) +
                               " vs FP64: ratio=" + std::to_string(ratio) + " rms=" + std::to_string(rms));

      if (nn == 1) {  // the shipped single-token fused kernel over the same bytes
        std::vector<bk::FusedExpertLayer> ft(kExperts);
        for (int e = 0; e < kExperts; ++e) {
          bk::FusedExpertLayer& f = ft[std::size_t(e)];
          if (e == remote) continue;
          f.stride_bytes = int(ExpertBytes::kStride);
          f.scale_stride_bytes = int(ExpertBytes::kStride);
          f.gate_weight_off = int(off.gate_w);
          f.up_weight_off = int(off.up_w);
          f.down_weight_off = int(off.down_w);
          f.gate_scale_off = int(off.gate_s);
          f.up_scale_off = int(off.up_s);
          f.down_scale_off = int(off.down_s);
          f.gate_scale2 = eb.scale2[std::size_t(e) * 3 + 0];
          f.up_scale2 = eb.scale2[std::size_t(e) * 3 + 1];
          f.down_scale2 = eb.scale2[std::size_t(e) * 3 + 2];
          f.w_base = dbytes;
          f.s_base = dbytes;
        }
        bk::FusedExpertLayer* dft = nullptr;
        float *fy = nullptr, *fg = nullptr, *fu = nullptr, *fd = nullptr;
        OBLINFER_TEST_CUDA(cudaMalloc(&dft, sizeof(bk::FusedExpertLayer) * kExperts));
        OBLINFER_TEST_CUDA(cudaMemcpy(dft, ft.data(), sizeof(bk::FusedExpertLayer) * kExperts,
                                    cudaMemcpyHostToDevice));
        OBLINFER_TEST_CUDA(cudaMalloc(&fy, std::size_t(bk::MOE_HIDDEN) * 4));
        OBLINFER_TEST_CUDA(cudaMalloc(&fg, std::size_t(bk::MOE_TOP_K) * bk::MOE_INTER * 4));
        OBLINFER_TEST_CUDA(cudaMalloc(&fu, std::size_t(bk::MOE_TOP_K) * bk::MOE_INTER * 4));
        OBLINFER_TEST_CUDA(cudaMalloc(&fd, std::size_t(bk::MOE_TOP_K) * bk::MOE_HIDDEN * 4));
        bk::FusedMoeArgs fa;
        fa.layers = dft;
        fa.x = dx;
        fa.ids = dids;
        fa.weights = dwts;
        fa.y = fy;
        fa.scratch_gate = fg;
        fa.scratch_up = fu;
        fa.scratch_down = fd;
        check(bk::fused_moe_apply(fa, nullptr) == cudaSuccess, "fused_moe_apply launch (single-token ref)");
        OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
        std::vector<float> one(bk::MOE_HIDDEN);
        OBLINFER_TEST_CUDA(cudaMemcpy(one.data(), fy, one.size() * 4, cudaMemcpyDeviceToHost));
        const double ratio1 = worst_ratio(got, one, one.size(), nullptr);
        check(ratio1 <= 1e-5, "batch_moe n=1 equals fused single-token path: ratio=" + std::to_string(ratio1));
        cudaFree(dft);
        cudaFree(fy);
        cudaFree(fg);
        cudaFree(fu);
        cudaFree(fd);
      }
    }
    cudaFree(dtab);
  }
  cudaFree(dx);
  cudaFree(dy);
  cudaFree(dids);
  cudaFree(dwts);
  cudaFree(dplan);
  cudaFree(dg);
  cudaFree(du);
  cudaFree(dd);
  cudaFree(dbytes);
}

// ------------------------------------------------------------------- attention

void fill_cache(void* base, bk::KvType type, int max_pos, Rng& rng, int kv_heads = bk::ATTN_KV_HEADS) {
  const std::size_t values = std::size_t(max_pos) * kv_heads * bk::ATTN_HEAD_DIM;
  if (type == bk::KvType::Bf16) {
    std::vector<__nv_bfloat16> h(values);
    for (auto& v : h) v = float_to_bf16(float(rng.normal()) * 0.6f);
    OBLINFER_TEST_CUDA(cudaMemcpy(base, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    return;
  }
  std::vector<std::int8_t> v(values);
  for (auto& b : v) b = std::int8_t((rng.next() % 250) - 125);
  std::vector<__half> scales(values / bk::KV_BLOCK);
  for (auto& s : scales) s = __float2half(float(rng.uniform(0.01, 0.4)));
  OBLINFER_TEST_CUDA(cudaMemcpy(base, v.data(), v.size(), cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(static_cast<std::int8_t*>(base) + bk::kv_value_bytes(type, values), scales.data(),
                              scales.size() * 2, cudaMemcpyHostToDevice));
}

// QWEN35MOE_BATCH_ATTN_BENCH=<rows> times one card's verify attention over that many cache rows: the shipped
// single-token pass (decode_attention) beside batch_attention for every verify width, at the split count the
// decoder uses at the top of a 262144-token cache. This is the shape measurement the verify width is chosen on,
// so it runs against a cache of the right size instead of a 23 GB model.
void bench_batch_attn(int depth, int iters) {
  const int splits = 64;
  const std::size_t qn = std::size_t(bk::BATCH_MAX) * bk::ATTN_HEADS * bk::ATTN_HEAD_DIM;
  const std::size_t kn = std::size_t(bk::BATCH_MAX) * bk::ATTN_KV_HEADS * bk::ATTN_HEAD_DIM;
  const std::size_t cb = bk::kv_cache_bytes(bk::KvType::Q8_0, depth + bk::BATCH_MAX + 1);
  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
  void *kc = nullptr, *vc = nullptr;
  bk::BatchSplitState* partial = nullptr;
  OBLINFER_TEST_CUDA(cudaMalloc(&dq, qn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dk, kn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dv, kn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dout, qn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&kc, cb));
  OBLINFER_TEST_CUDA(cudaMalloc(&vc, cb));
  OBLINFER_TEST_CUDA(cudaMalloc(&partial, sizeof(bk::BatchSplitState) * bk::ATTN_HEADS * splits));
  OBLINFER_TEST_CUDA(cudaMemset(kc, 0, cb));
  OBLINFER_TEST_CUDA(cudaMemset(vc, 0, cb));
  Rng rng(4242);
  std::vector<float> hq(qn), hk(kn), hv(kn);
  for (auto& v : hq) v = float(rng.normal());
  for (auto& v : hk) v = float(rng.normal()) * 0.7f;
  for (auto& v : hv) v = float(rng.normal()) * 0.7f;
  OBLINFER_TEST_CUDA(cudaMemcpy(dq, hq.data(), qn * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dk, hk.data(), kn * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dv, hv.data(), kn * 4, cudaMemcpyHostToDevice));

  cudaEvent_t t0, t1;
  cudaEventCreate(&t0);
  cudaEventCreate(&t1);
  auto time_it = [&](const std::function<void()>& body) {
    body();  // warm
    cudaDeviceSynchronize();
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i) body();
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    return double(ms) / iters;
  };

  const int pos = depth - 1;
  double single = 0.0;
  {
    bk::DecodeAttnArgs d;
    d.q = dq;
    d.k_new = dk;
    d.v_new = dv;
    d.k_cache = kc;
    d.v_cache = vc;
    d.kv_type_k = bk::KvType::Q8_0;
    d.kv_type_v = bk::KvType::Q8_0;
    d.out = dout;
    d.pos = pos;
    d.max_pos = depth + bk::BATCH_MAX + 1;
    d.splits = splits;
    d.partial = reinterpret_cast<bk::SplitState*>(partial);
    single = time_it([&] { bk::decode_attention(d, nullptr); });
  }
  std::printf("\nattention bench, one card, q8_0 K/V, %d rows, %d splits, %d iterations\n", depth, splits, iters);
  std::printf("%-3s %-12s %-12s %-10s\n", "n", "batch ms", "per query", "vs 1 token");
  for (int nn = 1; nn <= bk::BATCH_MAX; ++nn) {
    bk::BatchAttnArgs a;
    a.q = dq;
    a.k_new = dk;
    a.v_new = dv;
    a.k_cache = kc;
    a.v_cache = vc;
    a.kv_type_k = bk::KvType::Q8_0;
    a.kv_type_v = bk::KvType::Q8_0;
    a.out = dout;
    a.pos0 = depth - nn;
    a.max_pos = depth + bk::BATCH_MAX + 1;
    a.partial = partial;
    a.splits = splits;
    a.n = nn;
    const double ms = time_it([&] { bk::batch_attention(a, nullptr); });
    std::printf("%-3d %-12.4f %-12.4f %-10.2f\n", nn, ms, ms / nn, ms / single);
    std::fflush(stdout);
  }
  std::printf("%-3s %-12.4f\n", "1*", single);
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(dout);
  cudaFree(kc);
  cudaFree(vc);
  cudaFree(partial);
}

void test_batch_attn() {
  Rng rng(31337);
  const int nmax = bk::BATCH_MAX;
  const std::size_t qn = std::size_t(nmax) * bk::ATTN_HEADS * bk::ATTN_HEAD_DIM;
  const std::size_t kn = std::size_t(nmax) * bk::ATTN_KV_HEADS * bk::ATTN_HEAD_DIM;
  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr, *dref = nullptr, *dother = nullptr;
  OBLINFER_TEST_CUDA(cudaMalloc(&dq, qn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dk, kn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dv, kn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dout, qn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dref, qn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dother, qn * 4));
  std::vector<float> hq(qn), hk(kn), hv(kn);
  for (auto& v : hq) v = float(rng.normal());
  for (auto& v : hk) v = float(rng.normal()) * 0.7f;
  for (auto& v : hv) v = float(rng.normal()) * 0.7f;
  OBLINFER_TEST_CUDA(cudaMemcpy(dq, hq.data(), qn * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dk, hk.data(), kn * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dv, hv.data(), kn * 4, cudaMemcpyHostToDevice));

  const int depths[] = {1, 9, 64, 133, 300};
  for (int dt = 0; dt < 5; ++dt) {
    const int pos0 = depths[dt] - 1;
    const int max_pos = 384;
    const int splits = pos0 + 1 < 64 ? 1 : 7;
    for (int ty = 0; ty < 2; ++ty) {
      const bk::KvType type = ty == 0 ? bk::KvType::Q8_0 : bk::KvType::Bf16;
      void *kc = nullptr, *vc = nullptr, *k2 = nullptr, *v2 = nullptr;
      const std::size_t cb = bk::kv_cache_bytes(type, max_pos);
      OBLINFER_TEST_CUDA(cudaMalloc(&kc, cb));
      OBLINFER_TEST_CUDA(cudaMalloc(&vc, cb));
      OBLINFER_TEST_CUDA(cudaMalloc(&k2, cb));
      OBLINFER_TEST_CUDA(cudaMalloc(&v2, cb));
      fill_cache(kc, type, max_pos, rng);
      fill_cache(vc, type, max_pos, rng);
      OBLINFER_TEST_CUDA(cudaMemcpy(k2, kc, cb, cudaMemcpyDeviceToDevice));
      OBLINFER_TEST_CUDA(cudaMemcpy(v2, vc, cb, cudaMemcpyDeviceToDevice));

      bk::BatchSplitState* partial = nullptr;
      OBLINFER_TEST_CUDA(cudaMalloc(&partial, sizeof(bk::BatchSplitState) * bk::ATTN_HEADS * splits));
      // Pristine host copies of the cache bytes: the FP64 reference runs entirely on host memory and writes
      // the same n rows the device store does, so both sides see identical bytes.
      std::vector<std::uint8_t> hc_host(cb), vc_host(cb);
      OBLINFER_TEST_CUDA(cudaMemcpy(hc_host.data(), kc, cb, cudaMemcpyDeviceToHost));
      OBLINFER_TEST_CUDA(cudaMemcpy(vc_host.data(), vc, cb, cudaMemcpyDeviceToHost));
      std::vector<float> ref_out(qn);
      std::vector<float> got(qn);
      std::vector<std::uint8_t> hkc, hvc;

      for (int nn = 1; nn <= nmax; ++nn) {
        bk::BatchAttnArgs a;
        a.q = dq;
        a.k_new = dk;
        a.v_new = dv;
        a.k_cache = kc;
        a.v_cache = vc;
        a.kv_type_k = type;
        a.kv_type_v = type;
        a.out = dout;
        a.pos0 = pos0;
        a.max_pos = max_pos;
        a.partial = partial;
        a.splits = splits;
        a.n = nn;
        check(bk::batch_attention(a, nullptr) == cudaSuccess,
              "batch_attention launch n=" + std::to_string(nn) + " depth=" + std::to_string(pos0 + 1));
        OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
        OBLINFER_TEST_CUDA(cudaMemcpy(got.data(), dout, qn * 4, cudaMemcpyDeviceToHost));

        hkc = hc_host;
        hvc = vc_host;
        std::fill(ref_out.begin(), ref_out.end(), 0.0f);
        bk::BatchAttnArgs r;
        r.q = hq.data();
        r.k_new = hk.data();
        r.v_new = hv.data();
        r.k_cache = hkc.data();
        r.v_cache = hvc.data();
        r.kv_type_k = type;
        r.kv_type_v = type;
        r.out = ref_out.data();
        r.pos0 = pos0;
        r.max_pos = max_pos;
        r.head_count = bk::ATTN_HEADS;
        r.n = nn;
        bk::batch_attention_cpu(r);
        double rms = 0.0;
        const double ratio = worst_ratio(got, ref_out, std::size_t(nn) * bk::ATTN_HEADS * bk::ATTN_HEAD_DIM, &rms);
        check(ratio <= 1e-5, "batch_attention n=" + std::to_string(nn) + " depth=" + std::to_string(pos0 + 1) +
                                 " kv=" + (ty == 0 ? "q8_0" : "bf16") + " vs FP64: ratio=" + std::to_string(ratio) +
                                 " rms=" + std::to_string(rms));
      }

      // n = 1 against the shipped single-token flash decode over the same cache bytes.
      {
        bk::BatchAttnArgs a;
        a.q = dq;
        a.k_new = dk;
        a.v_new = dv;
        a.k_cache = kc;
        a.v_cache = vc;
        a.kv_type_k = type;
        a.kv_type_v = type;
        a.out = dout;
        a.pos0 = pos0;
        a.max_pos = max_pos;
        a.partial = partial;
        a.splits = splits;
        a.n = 1;
        OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
        bk::batch_attention(a, nullptr);
        OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
        std::vector<float> mine(std::size_t(bk::ATTN_HEADS) * bk::ATTN_HEAD_DIM);
        OBLINFER_TEST_CUDA(cudaMemcpy(mine.data(), dout, mine.size() * 4, cudaMemcpyDeviceToHost));

        bk::DecodeAttnArgs d;
        d.q = dq;
        d.k_new = dk;
        d.v_new = dv;
        d.k_cache = k2;
        d.v_cache = v2;
        d.kv_type_k = type;
        d.kv_type_v = type;
        d.out = dother;
        d.pos = pos0;
        d.max_pos = max_pos;
        d.splits = splits;
        d.partial = reinterpret_cast<bk::SplitState*>(partial);
        check(bk::decode_attention(d, nullptr) == cudaSuccess, "decode_attention launch (single-token ref)");
        OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
        std::vector<float> theirs(std::size_t(bk::ATTN_HEADS) * bk::ATTN_HEAD_DIM);
        OBLINFER_TEST_CUDA(cudaMemcpy(theirs.data(), dother, theirs.size() * 4, cudaMemcpyDeviceToHost));
        double rms = 0.0;
        const double ratio = worst_ratio(mine, theirs, theirs.size(), &rms);
        check(ratio <= 1e-5, "batch_attention n=1 equals decode_attention: ratio=" + std::to_string(ratio) +
                                 " rms=" + std::to_string(rms));
      }
      cudaFree(partial);
      cudaFree(kc);
      cudaFree(vc);
      cudaFree(k2);
      cudaFree(v2);
    }
  }
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(dout);
  cudaFree(dref);
  cudaFree(dother);
}

// The one-KV-head layout of the head split (kv_bands.h): the cache addresses [rows, 1, HEAD_DIM] and stores
// only the head kv_head_base names, while k_new / v_new keep both heads. That is what the head-plan decoder
// hands the batch kernels, and the store's block count has to follow it: a grid of n * ATTN_KV_HEADS writes a
// second head's worth past a one-head row, which is out of bounds, not merely wrong.
void test_batch_attn_head_layout() {
  Rng rng(5150);
  const int nmax = bk::BATCH_MAX;
  const int half = bk::ATTN_HEADS / bk::ATTN_KV_HEADS;  // query heads behind one KV head
  const std::size_t qn = std::size_t(nmax) * bk::ATTN_HEADS * bk::ATTN_HEAD_DIM;
  const std::size_t kn = std::size_t(nmax) * bk::ATTN_KV_HEADS * bk::ATTN_HEAD_DIM;
  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr, *dother = nullptr;
  OBLINFER_TEST_CUDA(cudaMalloc(&dq, qn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dk, kn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dv, kn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dout, qn * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dother, qn * 4));
  std::vector<float> hq(qn), hk(kn), hv(kn);
  for (auto& v : hq) v = float(rng.normal());
  for (auto& v : hk) v = float(rng.normal()) * 0.7f;
  for (auto& v : hv) v = float(rng.normal()) * 0.7f;
  OBLINFER_TEST_CUDA(cudaMemcpy(dq, hq.data(), qn * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dk, hk.data(), kn * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dv, hv.data(), kn * 4, cudaMemcpyHostToDevice));

  const int depths[] = {1, 9, 64, 133, 300};
  const int max_pos = 384;
  for (int dt = 0; dt < 5; ++dt) {
    const int pos0 = depths[dt] - 1;
    const int splits = pos0 + 1 < 64 ? 1 : 7;
    for (int ty = 0; ty < 2; ++ty) {
      const bk::KvType type = ty == 0 ? bk::KvType::Q8_0 : bk::KvType::Bf16;
      // Both KV-head bases, so the cache's own head slot 0 is fed from k_new's head 1 as well.
      for (int base = 0; base < bk::ATTN_KV_HEADS; ++base) {
        void *kc = nullptr, *vc = nullptr, *k2 = nullptr, *v2 = nullptr;
        const std::size_t cb = bk::kv_cache_bytes(type, max_pos, 1);
        OBLINFER_TEST_CUDA(cudaMalloc(&kc, cb));
        OBLINFER_TEST_CUDA(cudaMalloc(&vc, cb));
        OBLINFER_TEST_CUDA(cudaMalloc(&k2, cb));
        OBLINFER_TEST_CUDA(cudaMalloc(&v2, cb));
        fill_cache(kc, type, max_pos, rng, 1);
        fill_cache(vc, type, max_pos, rng, 1);
        OBLINFER_TEST_CUDA(cudaMemcpy(k2, kc, cb, cudaMemcpyDeviceToDevice));
        OBLINFER_TEST_CUDA(cudaMemcpy(v2, vc, cb, cudaMemcpyDeviceToDevice));

        bk::BatchSplitState* partial = nullptr;
        OBLINFER_TEST_CUDA(cudaMalloc(&partial, sizeof(bk::BatchSplitState) * bk::ATTN_HEADS * splits));
        std::vector<std::uint8_t> hkc(cb), hvc(cb);
        OBLINFER_TEST_CUDA(cudaMemcpy(hkc.data(), kc, cb, cudaMemcpyDeviceToHost));
        OBLINFER_TEST_CUDA(cudaMemcpy(hvc.data(), vc, cb, cudaMemcpyDeviceToHost));
        std::vector<float> ref_out(qn), got(qn);
        std::vector<std::uint8_t> rkc, rvc;

        for (int nn = 1; nn <= nmax; ++nn) {
          bk::BatchAttnArgs a;
          a.q = dq;
          a.k_new = dk;
          a.v_new = dv;
          a.k_cache = kc;
          a.v_cache = vc;
          a.kv_type_k = type;
          a.kv_type_v = type;
          a.out = dout;
          a.pos0 = pos0;
          a.max_pos = max_pos;
          a.partial = partial;
          a.splits = splits;
          a.n = nn;
          a.kv_heads = 1;
          a.kv_head_base = base;
          a.head_begin = base * half;
          a.head_count = half;
          // Zeroed first, so a write outside the launch's head window shows up in the comparison below.
          std::fill(got.begin(), got.end(), 1.0f);
          OBLINFER_TEST_CUDA(cudaMemset(dout, 0, qn * 4));
          check(bk::batch_attention(a, nullptr) == cudaSuccess,
                "batch_attention one-head cache launch n=" + std::to_string(nn) + " depth=" +
                    std::to_string(pos0 + 1) + " base=" + std::to_string(base));
          OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
          OBLINFER_TEST_CUDA(cudaMemcpy(got.data(), dout, qn * 4, cudaMemcpyDeviceToHost));

          rkc = hkc;
          rvc = hvc;
          std::fill(ref_out.begin(), ref_out.end(), 0.0f);
          bk::BatchAttnArgs r = a;
          r.q = hq.data();
          r.k_new = hk.data();
          r.v_new = hv.data();
          r.k_cache = rkc.data();
          r.v_cache = rvc.data();
          r.out = ref_out.data();
          bk::batch_attention_cpu(r);
          // The launch's own head window, measured the way the whole-cache case measures its block. The other
          // heads of the block are untouched by this launch and must still read exactly zero, which is the
          // out-of-window check the zeroed buffer carries.
          std::vector<float> gw(std::size_t(nn) * half * bk::ATTN_HEAD_DIM), rw(gw.size());
          bool outside_untouched = true;
          for (int t = 0; t < nn; ++t) {
            for (int hh = 0; hh < bk::ATTN_HEADS; ++hh) {
              const std::size_t at = (std::size_t(t) * bk::ATTN_HEADS + hh) * bk::ATTN_HEAD_DIM;
              if (hh >= base * half && hh < (base + 1) * half) {
                const std::size_t dst = (std::size_t(t) * half + (hh - base * half)) * bk::ATTN_HEAD_DIM;
                std::copy_n(got.begin() + at, bk::ATTN_HEAD_DIM, gw.begin() + dst);
                std::copy_n(ref_out.begin() + at, bk::ATTN_HEAD_DIM, rw.begin() + dst);
              } else {
                for (int d = 0; d < bk::ATTN_HEAD_DIM; ++d) outside_untouched &= got[at + d] == 0.0f;
              }
            }
          }
          double rms = 0.0;
          const double ratio = worst_ratio(gw, rw, gw.size(), &rms);
          check(outside_untouched, "batch_attention one-head cache n=" + std::to_string(nn) +
                                       " base=" + std::to_string(base) + " writes only its own heads");
          check(ratio <= 1e-5, "batch_attention one-head cache n=" + std::to_string(nn) + " depth=" +
                                   std::to_string(pos0 + 1) + " kv=" + (ty == 0 ? "q8_0" : "bf16") +
                                   " base=" + std::to_string(base) + " vs FP64: ratio=" + std::to_string(ratio) +
                                   " rms=" + std::to_string(rms));
        }

        // n = 1 against the shipped single-token flash decode in the same one-head layout.
        {
          bk::BatchAttnArgs a;
          a.q = dq;
          a.k_new = dk;
          a.v_new = dv;
          a.k_cache = kc;
          a.v_cache = vc;
          a.kv_type_k = type;
          a.kv_type_v = type;
          a.out = dout;
          a.pos0 = pos0;
          a.max_pos = max_pos;
          a.partial = partial;
          a.splits = splits;
          a.n = 1;
          a.kv_heads = 1;
          a.kv_head_base = base;
          a.head_begin = base * half;
          a.head_count = half;
          OBLINFER_TEST_CUDA(cudaMemset(dout, 0, qn * 4));
          OBLINFER_TEST_CUDA(cudaMemset(dother, 0, qn * 4));
          OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
          check(bk::batch_attention(a, nullptr) == cudaSuccess,
                "batch_attention one-head cache launch n=1 base=" + std::to_string(base));
          OBLINFER_TEST_CUDA(cudaDeviceSynchronize());

          bk::DecodeAttnArgs d;
          d.q = dq;
          d.k_new = dk;
          d.v_new = dv;
          d.k_cache = k2;
          d.v_cache = v2;
          d.kv_type_k = type;
          d.kv_type_v = type;
          d.out = dother;
          d.pos = pos0;
          d.max_pos = max_pos;
          d.splits = splits;
          d.partial = reinterpret_cast<bk::SplitState*>(partial);
          d.kv_heads = 1;
          d.kv_head_base = base;
          d.head_begin = base * half;
          d.head_count = half;
          check(bk::decode_attention(d, nullptr) == cudaSuccess,
                "decode_attention one-head cache launch (single-token ref) base=" + std::to_string(base));
          OBLINFER_TEST_CUDA(cudaDeviceSynchronize());

          const std::size_t row = std::size_t(bk::ATTN_HEADS) * bk::ATTN_HEAD_DIM;
          std::vector<float> mine(row), theirs(row);
          OBLINFER_TEST_CUDA(cudaMemcpy(mine.data(), dout, row * 4, cudaMemcpyDeviceToHost));
          OBLINFER_TEST_CUDA(cudaMemcpy(theirs.data(), dother, row * 4, cudaMemcpyDeviceToHost));
          double rms = 0.0;
          const double ratio = worst_ratio(mine, theirs, row, &rms);
          check(ratio <= 1e-5, "batch_attention one-head cache n=1 equals decode_attention: base=" +
                                   std::to_string(base) + " depth=" + std::to_string(pos0 + 1) +
                                   " ratio=" + std::to_string(ratio) + " rms=" + std::to_string(rms));
        }
        cudaFree(partial);
        cudaFree(kc);
        cudaFree(vc);
        cudaFree(k2);
        cudaFree(v2);
      }
    }
  }

  // A head range the cache does not hold is refused before any launch: the cache holds slot 0 only, and heads
  // 8..15 group onto head 1.
  {
    bk::BatchAttnArgs bad;
    bad.q = dq;
    bad.k_new = dk;
    bad.v_new = dv;
    bad.k_cache = dout;
    bad.v_cache = dout;
    bad.out = dout;
    bad.pos0 = 0;
    bad.max_pos = 8;
    bad.n = 1;
    bad.splits = 1;
    bad.kv_heads = 1;
    bad.kv_head_base = 0;
    bad.head_begin = half;
    bad.head_count = half;
    bad.partial = reinterpret_cast<bk::BatchSplitState*>(dout);
    check(bk::batch_attention(bad, nullptr) == cudaErrorInvalidValue,
          "batch_attention rejects a head range outside the cache's KV heads");
  }

  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(dout);
  cudaFree(dother);
}

// ----------------------------------------------------------------- delta rule

void test_batch_gdn() {
  Rng rng(999);
  const int heads = 32;
  const int nmax = bk::BATCH_MAX;
  const std::size_t qk = std::size_t(nmax) * gdn::GDN_K_HEADS * gdn::GDN_K_DIM;
  const std::size_t vv = std::size_t(nmax) * heads * gdn::GDN_V_DIM;
  const std::size_t st = std::size_t(heads) * gdn::GDN_K_DIM * gdn::GDN_V_DIM;
  std::vector<float> hq(qk), hk(qk), hv(vv), hb(std::size_t(nmax) * heads), hg(std::size_t(nmax) * heads);
  for (auto& v : hq) v = float(rng.normal());
  for (auto& v : hk) v = float(rng.normal());
  for (auto& v : hv) v = float(rng.normal());
  for (auto& v : hb) v = float(rng.uniform(0.0, 1.0));
  for (auto& v : hg) v = float(rng.uniform(-4.0, -0.2));
  std::vector<float> hstate(st);
  for (auto& v : hstate) v = float(rng.normal());

  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *db = nullptr, *dg = nullptr, *dst = nullptr, *dout = nullptr;
  OBLINFER_TEST_CUDA(cudaMalloc(&dq, qk * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dk, qk * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dv, vv * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&db, hb.size() * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dg, hg.size() * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dst, st * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dout, vv * 4));
  OBLINFER_TEST_CUDA(cudaMemcpy(dq, hq.data(), qk * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dk, hk.data(), qk * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dv, hv.data(), vv * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));

  for (int nn = 1; nn <= nmax; ++nn) {
    OBLINFER_TEST_CUDA(cudaMemcpy(dst, hstate.data(), st * 4, cudaMemcpyHostToDevice));
    bk::GdnStepsArgs a;
    a.q = dq;
    a.k = dk;
    a.v = dv;
    a.beta = db;
    a.g = dg;
    a.state = dst;
    a.out = dout;
    a.v_heads = heads;
    a.n = nn;
    check(bk::gdn_recurrent_steps(a, nullptr) == cudaSuccess,
          "gdn_recurrent_steps launch n=" + std::to_string(nn));
    OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
    std::vector<float> got_state(st), got_out(std::size_t(nn) * heads * gdn::GDN_V_DIM);
    OBLINFER_TEST_CUDA(cudaMemcpy(got_state.data(), dst, st * 4, cudaMemcpyDeviceToHost));
    OBLINFER_TEST_CUDA(cudaMemcpy(got_out.data(), dout, got_out.size() * 4, cudaMemcpyDeviceToHost));

    std::vector<double> ref_state(st), ref_out(got_out.size());
    for (std::size_t i = 0; i < st; ++i) ref_state[i] = double(hstate[i]);
    bk::GdnStepsArgs r;
    r.q = hq.data();
    r.k = hk.data();
    r.v = hv.data();
    r.beta = hb.data();
    r.g = hg.data();
    r.v_heads = heads;
    r.n = nn;
    bk::gdn_recurrent_steps_cpu(r, ref_state.data(), ref_out.data());
    double worst = 0.0, sq = 0.0;
    for (std::size_t i = 0; i < got_out.size(); ++i) {
      worst = std::max(worst, std::fabs(double(got_out[i]) - ref_out[i]));
      sq += ref_out[i] * ref_out[i];
    }
    const double rms = std::sqrt(sq / double(got_out.size()));
    double sworst = 0.0, smax = 0.0;
    for (std::size_t i = 0; i < st; ++i) {
      sworst = std::max(sworst, std::fabs(double(got_state[i]) - ref_state[i]));
      smax = std::max(smax, std::fabs(ref_state[i]));
    }
    check(worst <= 1e-4 * rms && sworst <= 1e-4 * smax,
          "gdn_recurrent_steps n=" + std::to_string(nn) + " vs FP64: out ratio=" + std::to_string(worst / rms) +
              " state ratio=" + std::to_string(sworst / smax));
  }

  // n = 1 against the shipped single-step kernel, outputs and the updated state.
  {
    float* dst2 = nullptr;
    OBLINFER_TEST_CUDA(cudaMalloc(&dst2, st * 4));
    OBLINFER_TEST_CUDA(cudaMemcpy(dst, hstate.data(), st * 4, cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(dst2, hstate.data(), st * 4, cudaMemcpyHostToDevice));
    gdn::GdnStepArgs s;
    s.q = dq;
    s.k = dk;
    s.v = dv;
    s.beta = db;
    s.g = dg;
    s.state = dst;
    s.out = dout;
    s.v_heads = heads;
    check(gdn::gdn_recurrent_step(s, nullptr) == cudaSuccess, "gdn_recurrent_step launch (single-token ref)");
    OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
    std::vector<float> one(std::size_t(heads) * gdn::GDN_V_DIM), one_state(st);
    OBLINFER_TEST_CUDA(cudaMemcpy(one.data(), dout, one.size() * 4, cudaMemcpyDeviceToHost));
    OBLINFER_TEST_CUDA(cudaMemcpy(one_state.data(), dst, st * 4, cudaMemcpyDeviceToHost));

    bk::GdnStepsArgs a;
    a.q = dq;
    a.k = dk;
    a.v = dv;
    a.beta = db;
    a.g = dg;
    a.state = dst2;
    a.out = dout;
    a.v_heads = heads;
    a.n = 1;
    check(bk::gdn_recurrent_steps(a, nullptr) == cudaSuccess, "gdn_recurrent_steps launch n=1 (comparison)");
    OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
    std::vector<float> got(one.size()), got_state(st);
    OBLINFER_TEST_CUDA(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
    OBLINFER_TEST_CUDA(cudaMemcpy(got_state.data(), dst2, st * 4, cudaMemcpyDeviceToHost));
    double rms = 0.0;
    const double ratio = worst_ratio(got, one, one.size(), &rms);
    double srms = 0.0;
    const double sratio = worst_ratio(got_state, one_state, one_state.size(), &srms);
    check(ratio <= 1e-5 && sratio <= 1e-5, "gdn_recurrent_steps n=1 equals the single-step kernel: out ratio=" +
                                              std::to_string(ratio) + " state ratio=" + std::to_string(sratio));
    cudaFree(dst2);
  }
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(db);
  cudaFree(dg);
  cudaFree(dst);
  cudaFree(dout);
}

// The chunk scan's tiles are a scheduling choice, not an arithmetic one: every one of them must reproduce the
// BATCH_MAX sub-block launches' state and output to the bit, at every width the chunk form accepts.
void test_gdn_chunk_ab() {
  Rng rng(20261129);
  setenv("QWEN35MOE_GDN_WY", "0", 1);  // the scan is the form the bitwise gate pins
  const int heads = 32;
  const int nmax = bk::GDN_CHUNK_MAX;
  const std::size_t qk = std::size_t(nmax) * gdn::GDN_K_HEADS * gdn::GDN_K_DIM;
  const std::size_t vv = std::size_t(nmax) * heads * gdn::GDN_V_DIM;
  const std::size_t st = std::size_t(heads) * gdn::GDN_K_DIM * gdn::GDN_V_DIM;
  std::vector<float> hq(qk), hk(qk), hv(vv), hb(std::size_t(nmax) * heads), hg(std::size_t(nmax) * heads);
  for (auto& v : hq) v = float(rng.normal());
  for (auto& v : hk) v = float(rng.normal());
  for (auto& v : hv) v = float(rng.normal());
  for (auto& v : hb) v = float(rng.uniform(0.0, 1.0));
  for (auto& v : hg) v = float(rng.uniform(-4.0, -0.2));
  std::vector<float> hstate(st);
  for (auto& v : hstate) v = float(rng.normal());

  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *db = nullptr, *dg = nullptr, *dst = nullptr, *dout = nullptr;
  OBLINFER_TEST_CUDA(cudaMalloc(&dq, qk * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dk, qk * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dv, vv * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&db, hb.size() * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dg, hg.size() * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dst, st * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dout, vv * 4));
  OBLINFER_TEST_CUDA(cudaMemcpy(dq, hq.data(), qk * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dk, hk.data(), qk * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dv, hv.data(), vv * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));

  // The reference: BATCH_MAX rows a launch, in position order, exactly what the decoder does when pinned off.
  auto run_steps = [&](int nn, std::vector<float>* state, std::vector<float>* out) {
    OBLINFER_TEST_CUDA(cudaMemcpy(dst, hstate.data(), st * 4, cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemset(dout, 0, vv * 4));
    for (int t = 0; t < nn; t += bk::BATCH_MAX) {
      const int rows = std::min<int>(bk::BATCH_MAX, nn - t);
      bk::GdnStepsArgs a;
      a.q = dq + std::size_t(t) * gdn::GDN_K_HEADS * gdn::GDN_K_DIM;
      a.k = dk + std::size_t(t) * gdn::GDN_K_HEADS * gdn::GDN_K_DIM;
      a.v = dv + std::size_t(t) * heads * gdn::GDN_V_DIM;
      a.beta = db + std::size_t(t) * heads;
      a.g = dg + std::size_t(t) * heads;
      a.state = dst;
      a.out = dout + std::size_t(t) * heads * gdn::GDN_V_DIM;
      a.v_heads = heads;
      a.n = rows;
      OBLINFER_TEST_CUDA(bk::gdn_recurrent_steps(a, nullptr));
    }
    OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
    state->assign(st, 0.0f);
    out->assign(std::size_t(nn) * heads * gdn::GDN_V_DIM, 0.0f);
    OBLINFER_TEST_CUDA(cudaMemcpy(state->data(), dst, st * 4, cudaMemcpyDeviceToHost));
    OBLINFER_TEST_CUDA(cudaMemcpy(out->data(), dout, out->size() * 4, cudaMemcpyDeviceToHost));
  };

  for (int nn : {1, 7, 8, 9, 63, 64, 128, 256, 512}) {
    std::vector<float> ref_state, ref_out;
    run_steps(nn, &ref_state, &ref_out);
    for (int tile = 0; tile < 7; ++tile) {
      setenv("QWEN35MOE_GDN_TILE", std::to_string(tile).c_str(), 1);
      OBLINFER_TEST_CUDA(cudaMemcpy(dst, hstate.data(), st * 4, cudaMemcpyHostToDevice));
      OBLINFER_TEST_CUDA(cudaMemset(dout, 0, vv * 4));
      bk::GdnStepsArgs a;
      a.q = dq;
      a.k = dk;
      a.v = dv;
      a.beta = db;
      a.g = dg;
      a.state = dst;
      a.out = dout;
      a.v_heads = heads;
      a.n = nn;
      check(bk::gdn_recurrent_chunk(a, nullptr) == cudaSuccess,
            "gdn_recurrent_chunk launch n=" + std::to_string(nn) + " tile " + std::to_string(tile));
      OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
      std::vector<float> got_state(st);
      std::vector<float> got_out(std::size_t(nn) * heads * gdn::GDN_V_DIM);
      OBLINFER_TEST_CUDA(cudaMemcpy(got_state.data(), dst, st * 4, cudaMemcpyDeviceToHost));
      OBLINFER_TEST_CUDA(cudaMemcpy(got_out.data(), dout, got_out.size() * 4, cudaMemcpyDeviceToHost));
      const bool same_state = std::memcmp(got_state.data(), ref_state.data(), st * 4) == 0;
      const bool same_out = std::memcmp(got_out.data(), ref_out.data(), got_out.size() * 4) == 0;
      check(same_state && same_out, "gdn_recurrent_chunk bitwise vs gdn_recurrent_steps n=" + std::to_string(nn) +
                                        " tile " + std::to_string(tile) +
                                        (same_state ? "" : " (state differs)") + (same_out ? "" : " (out differs)"));
    }
  }
  unsetenv("QWEN35MOE_GDN_TILE");
  unsetenv("QWEN35MOE_GDN_WY");
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(db);
  cudaFree(dg);
  cudaFree(dst);
  cudaFree(dout);
}

// The WY form is a different arithmetic, so it carries a stated bound against the FP64 reference rather than
// the bitwise gate. Its operands are two-term bf16 (hi + residual), the accumulator fp32; the bound below is
// the one this kernel meets at the prefill width (measured worst: out 2.4e-4, state 1.4e-5 relative), orders
// under the 3e-1 the FP4 experts carry and under the 1e-4 the fp32 scan's own FP64 gate allows at 256 rows.
void test_gdn_wy() {
  Rng rng(64);
  const int heads = 32;
  const std::size_t st = std::size_t(heads) * gdn::GDN_K_DIM * gdn::GDN_V_DIM;
  for (int nn : {64, 128, 256, 512}) {
    const std::size_t qk = std::size_t(nn) * gdn::GDN_K_HEADS * gdn::GDN_K_DIM;
    const std::size_t vv = std::size_t(nn) * heads * gdn::GDN_V_DIM;
    std::vector<float> hq(qk), hk(qk), hv(vv), hb(std::size_t(nn) * heads), hg(std::size_t(nn) * heads);
    for (auto& v : hq) v = float(rng.normal());
    for (auto& v : hk) v = float(rng.normal());
    for (auto& v : hv) v = float(rng.normal());
    for (auto& v : hb) v = float(rng.uniform(0.0, 1.0));
    for (auto& v : hg) v = float(rng.uniform(-4.0, -0.2));
    std::vector<float> hstate(st);
    for (auto& v : hstate) v = float(rng.normal());

    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *db = nullptr, *dg = nullptr, *dst = nullptr, *dout = nullptr;
    OBLINFER_TEST_CUDA(cudaMalloc(&dq, qk * 4));
    OBLINFER_TEST_CUDA(cudaMalloc(&dk, qk * 4));
    OBLINFER_TEST_CUDA(cudaMalloc(&dv, vv * 4));
    OBLINFER_TEST_CUDA(cudaMalloc(&db, hb.size() * 4));
    OBLINFER_TEST_CUDA(cudaMalloc(&dg, hg.size() * 4));
    OBLINFER_TEST_CUDA(cudaMalloc(&dst, st * 4));
    OBLINFER_TEST_CUDA(cudaMalloc(&dout, vv * 4));
    OBLINFER_TEST_CUDA(cudaMemcpy(dq, hq.data(), qk * 4, cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(dk, hk.data(), qk * 4, cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(dv, hv.data(), vv * 4, cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(dst, hstate.data(), st * 4, cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemset(dout, 0, vv * 4));

    setenv("QWEN35MOE_GDN_WY", "1", 1);
    bk::GdnStepsArgs a;
    a.q = dq;
    a.k = dk;
    a.v = dv;
    a.beta = db;
    a.g = dg;
    a.state = dst;
    a.out = dout;
    a.v_heads = heads;
    a.n = nn;
    check(bk::gdn_recurrent_chunk(a, nullptr) == cudaSuccess, "gdn WY launch n=" + std::to_string(nn));
    OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
    unsetenv("QWEN35MOE_GDN_WY");

    std::vector<float> got_state(st), got_out(vv);
    OBLINFER_TEST_CUDA(cudaMemcpy(got_state.data(), dst, st * 4, cudaMemcpyDeviceToHost));
    OBLINFER_TEST_CUDA(cudaMemcpy(got_out.data(), dout, vv * 4, cudaMemcpyDeviceToHost));

    std::vector<double> ref_state(st), ref_out(vv);
    for (std::size_t i = 0; i < st; ++i) ref_state[i] = double(hstate[i]);
    bk::GdnStepsArgs r;
    r.q = hq.data();
    r.k = hk.data();
    r.v = hv.data();
    r.beta = hb.data();
    r.g = hg.data();
    r.v_heads = heads;
    r.n = nn;
    bk::gdn_recurrent_steps_cpu(r, ref_state.data(), ref_out.data());
    double worst = 0.0, sq = 0.0;
    for (std::size_t i = 0; i < vv; ++i) {
      worst = std::max(worst, std::fabs(double(got_out[i]) - ref_out[i]));
      sq += ref_out[i] * ref_out[i];
    }
    const double rms = std::sqrt(sq / double(vv));
    double sworst = 0.0, smax = 0.0;
    for (std::size_t i = 0; i < st; ++i) {
      sworst = std::max(sworst, std::fabs(double(got_state[i]) - ref_state[i]));
      smax = std::max(smax, std::fabs(ref_state[i]));
    }
    const double oratio = worst / rms, sratio = sworst / smax;
    check(oratio <= 1e-3 && sratio <= 1e-4,
          "gdn WY n=" + std::to_string(nn) + " vs FP64: out ratio=" + std::to_string(oratio) +
              " state ratio=" + std::to_string(sratio));

    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(db);
    cudaFree(dg);
    cudaFree(dst);
    cudaFree(dout);
  }
}

// One linear layer's scan on one card at the prefill width: the chunk form per tile beside the BATCH_MAX
// sub-block form, in ms and in TFLOP/s of the delta-rule arithmetic alone.
void bench_gdn_chunk(int rows, int iters) {
  Rng rng(777);
  const int heads = 32;
  const std::size_t qk = std::size_t(rows) * gdn::GDN_K_HEADS * gdn::GDN_K_DIM;
  const std::size_t vv = std::size_t(rows) * heads * gdn::GDN_V_DIM;
  const std::size_t st = std::size_t(heads) * gdn::GDN_K_DIM * gdn::GDN_V_DIM;
  std::vector<float> hq(qk, 0.5f), hk(qk, 0.5f), hv(vv, 0.5f), hb(std::size_t(rows) * heads, 0.5f),
      hg(std::size_t(rows) * heads, -0.1f), hstate(st, 0.1f);
  for (auto& v : hq) v = float(rng.normal());
  for (auto& v : hk) v = float(rng.normal());
  for (auto& v : hv) v = float(rng.normal());
  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *db = nullptr, *dg = nullptr, *dst = nullptr, *dout = nullptr;
  OBLINFER_TEST_CUDA(cudaMalloc(&dq, qk * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dk, qk * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dv, vv * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&db, hb.size() * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dg, hg.size() * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dst, st * 4));
  OBLINFER_TEST_CUDA(cudaMalloc(&dout, vv * 4));
  OBLINFER_TEST_CUDA(cudaMemcpy(dq, hq.data(), qk * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dk, hk.data(), qk * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dv, hv.data(), vv * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));

  cudaEvent_t t0, t1;
  cudaEventCreate(&t0);
  cudaEventCreate(&t1);
  auto time_it = [&](const std::function<void()>& body) {
    body();
    cudaDeviceSynchronize();
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i) body();
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    return double(ms) / iters;
  };
  const double flop = 2.0 * 2.0 * double(rows) * heads * gdn::GDN_K_DIM * gdn::GDN_V_DIM;
  const char* tile_name[7] = {"16x2", "32x4", "8x1", "16x4", "32x2", "64x4", "128x4"};

  OBLINFER_TEST_CUDA(cudaMemcpy(dst, hstate.data(), st * 4, cudaMemcpyHostToDevice));
  const double steps_ms = time_it([&] {
    for (int t = 0; t < rows; t += bk::BATCH_MAX) {
      const int n = std::min<int>(bk::BATCH_MAX, rows - t);
      bk::GdnStepsArgs a;
      a.q = dq + std::size_t(t) * gdn::GDN_K_HEADS * gdn::GDN_K_DIM;
      a.k = dk + std::size_t(t) * gdn::GDN_K_HEADS * gdn::GDN_K_DIM;
      a.v = dv + std::size_t(t) * heads * gdn::GDN_V_DIM;
      a.beta = db + std::size_t(t) * heads;
      a.g = dg + std::size_t(t) * heads;
      a.state = dst;
      a.out = dout + std::size_t(t) * heads * gdn::GDN_V_DIM;
      a.v_heads = heads;
      a.n = n;
      bk::gdn_recurrent_steps(a, nullptr);
    }
  });
  std::printf("\ngdn chunk bench, one layer, one card, %d rows, %d iterations\n", rows, iters);
  std::printf("%-8s %-10s %-12s\n", "form", "ms", "TFLOP/s");
  std::printf("%-8s %-10.4f %-12.2f\n", "steps", steps_ms, flop / (steps_ms * 1e9));
  // The tile rows are the scan's, so the pin is what keeps them the scan at every width (64 and up now default to
  // the WY solve).
  setenv("QWEN35MOE_GDN_WY", "0", 1);
  for (int tile = 0; tile < 7; ++tile) {
    setenv("QWEN35MOE_GDN_TILE", std::to_string(tile).c_str(), 1);
    const double ms = time_it([&] {
      bk::GdnStepsArgs a;
      a.q = dq;
      a.k = dk;
      a.v = dv;
      a.beta = db;
      a.g = dg;
      a.state = dst;
      a.out = dout;
      a.v_heads = heads;
      a.n = rows;
      bk::gdn_recurrent_chunk(a, nullptr);
    });
    std::printf("%-8s %-10.4f %-12.2f\n", tile_name[tile], ms, flop / (ms * 1e9));
    std::fflush(stdout);
  }
  unsetenv("QWEN35MOE_GDN_TILE");
  if (rows >= 64) {
    setenv("QWEN35MOE_GDN_WY", "1", 1);
    const double ms = time_it([&] {
      bk::GdnStepsArgs a;
      a.q = dq;
      a.k = dk;
      a.v = dv;
      a.beta = db;
      a.g = dg;
      a.state = dst;
      a.out = dout;
      a.v_heads = heads;
      a.n = rows;
      bk::gdn_recurrent_chunk(a, nullptr);
    });
    std::printf("%-8s %-10.4f %-12.2f\n", "wy", ms, flop / (ms * 1e9));
    unsetenv("QWEN35MOE_GDN_WY");
  }
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(db);
  cudaFree(dg);
  cudaFree(dst);
  cudaFree(dout);
}

}  // namespace

int main() {
  if (!have_sm120()) {
    std::printf("skip: needs sm_120 (the pack builds for sm_120a)\n");
    return 0;
  }
  if (const char* depth = std::getenv("QWEN35MOE_BATCH_ATTN_BENCH")) {
    const char* it = std::getenv("QWEN35MOE_BATCH_ATTN_ITERS");
    bench_batch_attn(std::atoi(depth), it ? std::atoi(it) : 5);
    return 0;
  }
  if (const char* rows = std::getenv("QWEN35MOE_BATCH_GDN_BENCH")) {
    const char* it = std::getenv("QWEN35MOE_BATCH_GDN_ITERS");
    bench_gdn_chunk(std::atoi(rows), it ? std::atoi(it) : 20);
    return 0;
  }
  test_gemvs();
  test_batch_moe();
  test_batch_attn();
  test_batch_attn_head_layout();
  test_batch_gdn();
  test_gdn_chunk_ab();
  test_gdn_wy();
  std::printf("%s (%ld checks)\n", ok_all ? "ALL PASS" : "FAILURES PRESENT", checks_run);
  return ok_all ? 0 : 1;
}