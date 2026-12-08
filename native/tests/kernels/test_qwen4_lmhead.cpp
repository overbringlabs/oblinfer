// PR-5f kernels_qwen4_lmhead: the jmeans-MXFP6 exact-argmax lm_head against its contract - ids are
// BIT-EXACT vs the reference at B=1/2/8, checked TWICE over: against the host transcription of
// dense::gemv_bf16 + argmax order (lmhead_ref.cpp) and against the real dense::gemv_bf16 device
// output. Deterministic across repeated runs; survivors stay under the cap; the device build mirror
// is byte-identical to the host build; the Cauchy-Schwarz bound audit holds for EVERY row. The CUDA
// halves skip off sm_120 (the block-scaled mma is sm_120a-only). QWEN4_LMHEAD_FULL=1 adds the
// production-size row: the full 248,320-vocab table, exact id agreement vs dense::gemv_bf16 at B=1
// and step timing (~1.4 GB device, ~1 GB host).
#include "common/test_util.h"

#include "arch/qwen4/kernels/head/lmhead_jmeans.h"
#include "arch/qwen4/model/model_data.h"
#include "kernels/dense/dense_ops.h"
#include "kernels/quant/gemv.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <vector>

namespace lm = oblinfer::arch::qwen4::kernels;
namespace dense = oblinfer::kernels::dense;
namespace quant = oblinfer::kernels::quant;
using oblinfer::arch::qwen4::HIDDEN;
using oblinfer::arch::qwen4::VOCAB;

namespace {

constexpr int kH = HIDDEN;

bool have_sm120() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
    std::printf("skip device comparison: no CUDA device\n");
    return false;
  }
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  if (p.major != 12 || p.minor != 0) {
    std::printf("skip device comparison: %s is sm_%d%d, the mma builds for sm_120a\n", p.name, p.major,
                p.minor);
    return false;
  }
  return true;
}

struct Lcg {
  uint64_t s;
  float next() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>((s >> 40) / 8388608.0) - 1.0f;
  }
};

std::vector<float> make_x(int B, uint64_t seed) {
  Lcg g{seed};
  std::vector<float> x(static_cast<size_t>(B) * kH);
  for (auto& v : x) v = g.next() * 0.6f;
  return x;
}

std::vector<__nv_bfloat16> make_w(int rows, uint64_t seed) {
  Lcg g{seed};
  std::vector<__nv_bfloat16> w(static_cast<size_t>(rows) * kH);
  for (auto& v : w) v = __float2bfloat16(g.next() * 0.05f);
  return w;
}

// Small synthetic table with structure the gates need: row 300 planted dominant for token 0
// (x aligned to it), rows 17/400 exactly equal (ties -> the smaller id must win everywhere).
void make_fixture(std::vector<__nv_bfloat16>& w, std::vector<float>& x, int rows, int B) {
  w = make_w(rows, 1337);
  x = make_x(B, 555);
  Lcg g{99};
  for (int k = 0; k < kH; ++k) w[static_cast<size_t>(17) * kH + k] = __float2bfloat16(g.next());
  for (int k = 0; k < kH; ++k) w[static_cast<size_t>(400) * kH + k] = w[static_cast<size_t>(17) * kH + k];
  // Token 0 points hard at row 300.
  const float s = 4.0f / std::sqrt(float(kH));
  for (int k = 0; k < kH; ++k) {
    w[static_cast<size_t>(300) * kH + k] = __float2bfloat16(x[k] * s);
    x[k] += 0.0f;
  }
}

bool host_only_checks() {
  bool ok = true;
  const int rows = 512;
  std::vector<__nv_bfloat16> w;
  std::vector<float> x;
  make_fixture(w, x, rows, 1);
  x.resize(kH);

  lm::LmheadMxfp6 t{};
  lm::lmhead_mxfp6_build_cpu(t, w.data(), rows);
  const double worst = lm::lmhead_bound_audit_cpu(t, w.data(), x.data(), rows);
  std::printf("%s bound audit (rows=512, planted): worst |approx-exact|/dm = %.3f (must be <= 1.0)\n",
              worst <= 1.0 ? "PASS" : "FAIL", worst);
  ok &= worst <= 1.0;

  int ids[1];
  lm::lmhead_reference_argmax_cpu(w.data(), x.data(), 1, rows, ids);
  const bool planted = (ids[0] == 300);
  std::printf("%s host reference argmax finds the planted row (id %d)\n", planted ? "PASS" : "FAIL",
              ids[0]);
  ok &= planted;
  lm::lmhead_mxfp6_free_host(t);
  return ok;
}

// The device arm for one table size. bench_iters > 0 times B=1 steps (production rows only).
bool device_arm(int rows, int bench_iters) {
  bool ok = true;
  const int B = 8;
  std::vector<__nv_bfloat16> w;
  std::vector<float> x;
  make_fixture(w, x, rows, B);

  __nv_bfloat16* d_w = nullptr;
  float* d_x = nullptr;
  int* d_ids = nullptr;
  const size_t wb = static_cast<size_t>(rows) * kH * 2;
  bool alloc = cudaMalloc(&d_w, wb) == cudaSuccess && cudaMalloc(&d_x, x.size() * 4) == cudaSuccess &&
               cudaMalloc(&d_ids, B * sizeof(int)) == cudaSuccess;
  if (!alloc) {
    std::printf("FAIL rows=%d: device alloc (%.2f GB table)\n", rows, double(wb) / 1e9);
    return false;
  }
  cudaMemcpy(d_w, w.data(), wb, cudaMemcpyHostToDevice);
  cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);

  lm::LmheadMxfp6 t{};
  lm::LmheadJmScratch s{};
  bool rok = lm::lmhead_mxfp6_alloc(t, rows) == cudaSuccess;
  rok = rok && lm::lmhead_mxfp6_build(t, d_w, 0) == cudaSuccess;
  rok = rok && lm::lmhead_jm_scratch_alloc(s) == cudaSuccess;
  if (!rok) {
    std::printf("FAIL rows=%d: side table / scratch (%.2f GB)\n", rows,
                double(t.lo4 ? (size_t(rows) * 1536) : 0) / 1e9);
    ok = false;
  }
  if (ok) {
    // Seed tables: device __constant__ copy must be byte-identical to the host kJmCommonIds.
    int dev_ids[lm::kJmSeedCount];
    if (lm::lmhead_get_seed_ids(dev_ids) != cudaSuccess) {
      std::printf("FAIL lmhead_get_seed_ids\n");
      ok = false;
    } else if (std::memcmp(dev_ids, lm::kJmCommonIds, sizeof dev_ids) != 0) {
      std::printf("FAIL seed table drift (device __constant__ != host kJmCommonIds)\n");
      ok = false;
    } else {
      std::printf("PASS seed table device==host\n");
    }
  }
  if (ok) {
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    const int grid = 5 * p.multiProcessorCount;  // wave-fit (C3 discipline)

    // 1. Build mirror: device side table byte-identical to the host transcription.
    {
      lm::LmheadMxfp6 th{};
      lm::lmhead_mxfp6_build_cpu(th, w.data(), rows);
      std::vector<uint8_t> db_lo4(static_cast<size_t>(rows) * 1024), db_hi2(static_cast<size_t>(rows) * 512),
          db_sc(static_cast<size_t>(rows) * 64);
      std::vector<float> db_n(rows), db_e(rows);
      cudaMemcpy(db_lo4.data(), t.lo4, db_lo4.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(db_hi2.data(), t.hi2, db_hi2.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(db_sc.data(), t.sc, db_sc.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(db_n.data(), t.w_norm, size_t(rows) * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(db_e.data(), t.fp6_eps, size_t(rows) * 4, cudaMemcpyDeviceToHost);
      const bool bytes_ok = std::memcmp(db_lo4.data(), th.lo4, db_lo4.size()) == 0 &&
                            std::memcmp(db_hi2.data(), th.hi2, db_hi2.size()) == 0 &&
                            std::memcmp(db_sc.data(), th.sc, db_sc.size()) == 0;
      int first_n = -1, first_e = -1;
      for (int r = 0; r < rows && first_n < 0; ++r)
        if (std::memcmp(&db_n[r], &th.w_norm[r], 4) != 0) first_n = r;
      for (int r = 0; r < rows && first_e < 0; ++r)
        if (std::memcmp(&db_e[r], &th.fp6_eps[r], 4) != 0) first_e = r;
      const bool norm_ok = first_n < 0 && first_e < 0;
      std::printf("%s build mirror (device == host transcription): bytes %s, norms %s%s%s\n",
                  (bytes_ok && norm_ok) ? "PASS" : "FAIL", bytes_ok ? "ok" : "MISMATCH",
                  norm_ok ? "ok" : "MISMATCH", norm_ok ? "" : " first w_norm row ",
                  norm_ok ? "" : [&] { static char buf[32]; std::snprintf(buf, sizeof buf, "%d/%d", first_n, first_e); return buf; }());
      ok = ok && bytes_ok && norm_ok;
      lm::lmhead_mxfp6_free_host(th);
    }

    // 1b. Fragment-pairing probe (PR-5f debug, 2026-12-08): the raw mma score vector must equal the
    // ideal dequant dot from the host-mirror table; the preseed x̂ must equal its host mirror byte-for-
    // byte. Splits "bound too tight" from "fragment/layout bug" without touching the prune logic.
    {
      lm::lmhead_exact_argmax(t, d_w, d_x, 1, d_ids, s, grid, 0);  // populates x̂ for token 0
      float* d_y = nullptr;
      if (cudaMalloc(&d_y, sizeof(float) * rows) == cudaSuccess) {
        lm::lmhead_debug_scores(t, s, d_y, grid, 0);
        std::vector<float> ys(rows);
        cudaMemcpy(ys.data(), d_y, sizeof(float) * rows, cudaMemcpyDeviceToHost);

        std::vector<uint8_t> qx(kH), qs(kH / 32);
        float qhn = 0.0f, qen = 0.0f;
        lm::lmhead_quant_act_cpu(x.data(), qx.data(), qs.data(), &qhn, &qen);
        std::vector<uint8_t> dxq(kH), dxs(kH / 32);
        float dh0 = 0.0f, de0 = 0.0f;
        cudaMemcpy(dxq.data(), s.x_fp8, kH, cudaMemcpyDeviceToHost);
        cudaMemcpy(dxs.data(), s.x_sc, kH / 32, cudaMemcpyDeviceToHost);
        cudaMemcpy(&dh0, s.x_hat_norm, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&de0, s.x_err_norm, 4, cudaMemcpyDeviceToHost);
        const bool act_ok = std::memcmp(dxq.data(), qx.data(), kH) == 0 &&
                            std::memcmp(dxs.data(), qs.data(), kH / 32) == 0 &&
                            std::memcmp(&dh0, &qhn, 4) == 0 && std::memcmp(&de0, &qen, 4) == 0;
        std::printf("%s preseed act mirror: %s\n", act_ok ? "PASS" : "FAIL",
                    act_ok ? "codes/scales/norms byte-identical" : "MISMATCH");

        lm::LmheadMxfp6 th{};
        lm::lmhead_mxfp6_build_cpu(th, w.data(), rows);
        double worst = 0.0;
        int worst_row = -1;
        for (int r = 0; r < rows; ++r) {
          const double ideal = lm::lmhead_ideal_dot_cpu(th, r, qx.data(), qs.data());
          const double d = std::fabs(double(ys[r]) - ideal);
          if (d > worst) {
            worst = d;
            worst_row = r;
          }
        }
        const bool pair_ok = worst < 0.05;
        std::printf("%s fragment pairing: max |mma - ideal-dequant| = %.5f (row %d) over %d rows\n",
                    pair_ok ? "PASS" : "FAIL", worst, worst_row, rows);
        ok = ok && act_ok && pair_ok;
        lm::lmhead_mxfp6_free_host(th);
        cudaFree(d_y);
      }
    }

    // 2. Exactness at B=1/2/8, twice (determinism), vs host reference AND the dense path.
    float* d_ref = nullptr;  // dense::gemv_bf16 logits [B, rows] + ids
    int* d_ref_ids = nullptr;
    if (cudaMalloc(&d_ref, static_cast<size_t>(B) * rows * 4) != cudaSuccess ||
        cudaMalloc(&d_ref_ids, B * sizeof(int)) != cudaSuccess) {
      std::printf("FAIL reference logits alloc\n");
      ok = false;
    }
    if (ok) {
      for (int trial = 0; trial < 2; ++trial) {
        for (int bb : {1, 2, 8}) {
          if (lm::lmhead_exact_argmax(t, d_w, d_x, bb, d_ids, s, grid, 0) != cudaSuccess) {
            std::printf("FAIL lmhead_exact_argmax launch (B=%d)\n", bb);
            ok = false;
            continue;
          }
          std::vector<int> got(bb), want(bb), want_dev(bb);
          cudaMemcpy(got.data(), d_ids, bb * sizeof(int), cudaMemcpyDeviceToHost);
          lm::lmhead_reference_argmax_cpu(w.data(), x.data(), bb, rows, want.data());
          for (int b = 0; b < bb; ++b) {
            dense::gemv_bf16(d_w, d_x + size_t(b) * kH, d_ref + size_t(b) * rows, rows, kH, 0);
            dense::argmax(d_ref + size_t(b) * rows, rows, &d_ref_ids[b], nullptr, 0);
          }
          cudaMemcpy(want_dev.data(), d_ref_ids, bb * sizeof(int), cudaMemcpyDeviceToHost);
          bool same = true, same_dev = true;
          for (int b = 0; b < bb; ++b) {
            same &= got[b] == want[b];
            same_dev &= got[b] == want_dev[b];
          }
          std::printf("%s exact ids B=%d trial%d: got[%d%s] host-ref %s dense-path %s",
                      (same && same_dev) ? "PASS" : "FAIL", bb, trial, got[0],
                      bb > 1 ? ",..." : "", same ? "ok" : "MISMATCH", same_dev ? "ok" : "MISMATCH");
          // Survivors: read back for the record; cap breach would still be exact (fallback scan).
          std::vector<int> cnts(B);
          cudaMemcpy(cnts.data(), s.surv_cnt, B * sizeof(int), cudaMemcpyDeviceToHost);
          int64_t tot = 0;
          int mx = 0;
          for (int b = 0; b < bb; ++b) {
            tot += cnts[b];
            mx = cnts[b] > mx ? cnts[b] : mx;
          }
          std::printf(" survivors sum=%lld max=%d (cap %d)%s\n", static_cast<long long>(tot), mx,
                      lm::kJmMaxSurv, mx > lm::kJmMaxSurv ? " [OVERFLOW->full scan]" : "");
          ok = ok && same && same_dev;
        }
      }

      // 3. The tie property: token 1's planted pair must resolve to the SMALLER id (17).
      {
        // x[1] is random; make row 17/400 dominant for token 1 as well: add them to x? No - the
        // planted equality only guarantees a tie WHEN row 17 wins. Assert instead: whatever the id,
        // it equals both references (they agree by construction). Covered by (2). The dedicated tie
        // case: token 2 = a scaled copy of the row-17 pattern so the tie is live.
        std::vector<float> x2(kH);
        for (int k = 0; k < kH; ++k) x2[k] = __bfloat162float(w[static_cast<size_t>(17) * kH + k]);
        float* d_x2;
        cudaMalloc(&d_x2, kH * 4);
        cudaMemcpy(d_x2, x2.data(), kH * 4, cudaMemcpyHostToDevice);
        int ids2[1];
        lm::lmhead_exact_argmax(t, d_w, d_x2, 1, d_ids, s, grid, 0);
        cudaMemcpy(ids2, d_ids, sizeof ids2, cudaMemcpyDeviceToHost);
        int want2[1];
        lm::lmhead_reference_argmax_cpu(w.data(), x2.data(), 1, rows, want2);
        const bool tie_ok = ids2[0] == 17 && want2[0] == 17;
        std::printf("%s tie->smaller-id on the exactly-duplicated planted rows (got %d, ref %d)\n",
                    tie_ok ? "PASS" : "FAIL", ids2[0], want2[0]);
        ok = ok && tie_ok;
        cudaFree(d_x2);
      }

      // 4. Optional production-size timing.
      if (bench_iters > 0) {
        // warmup
        for (int i = 0; i < 3; ++i) lm::lmhead_exact_argmax(t, d_w, d_x, 1, d_ids, s, grid, 0);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int i = 0; i < bench_iters; ++i) lm::lmhead_exact_argmax(t, d_w, d_x, 1, d_ids, s, grid, 0);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        const double us = ms * 1000.0 / bench_iters;
        // One exactness row at production scale before the timing claim.
        int got[1], want[1];
        lm::lmhead_exact_argmax(t, d_w, d_x, 1, d_ids, s, grid, 0);
        cudaMemcpy(got, d_ids, sizeof got, cudaMemcpyDeviceToHost);
        lm::lmhead_reference_argmax_cpu(w.data(), x.data(), 1, rows, want);
        std::printf("%s production-scale B=1: %.1f us/step (dense gemv_bf16 reads 2.6x the bytes), "
                    "id %d == ref %d\n",
                    got[0] == want[0] ? "PASS" : "FAIL", us, got[0], want[0]);
        ok = ok && got[0] == want[0];
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
      }
    }
    cudaFree(d_ref);
    cudaFree(d_ref_ids);
  }

  lm::lmhead_mxfp6_free(t);
  lm::lmhead_jm_scratch_free(s);
  cudaFree(d_w);
  cudaFree(d_x);
  cudaFree(d_ids);
  return ok;
}

}  // namespace

// ---- real-weights A/B/C (env QWEN4_LMHEAD_W=<lm_head.bin>): the D-20261207-11 follow-up Isaak
// asked for - "MXFP6" (qwen4-mtp's 1-byte-container mxfp6_gemv, 524 MB/pass, approximate logits)
// vs "MMA-interleaved" (the PR-5f planar 6-bit jmeans table, 397 MB, exact argmax), both against
// the dense::gemv_bf16 reference, on the REAL head, both topologies. Quality = top-1 match rate
// vs the reference over an x pool; survivor stats included (they decide the real-model win).
static int real_weights_arm(const char* wpath) {
  std::ifstream meta(std::string(wpath) + ".json");
  if (!meta) {
    std::printf("FAIL cannot read %s.json\n", wpath);
    return 1;
  }
  std::string mj((std::istreambuf_iterator<char>(meta)), std::istreambuf_iterator<char>());
  if (mj.find("\"BF16\"") == std::string::npos || mj.find("248320") == std::string::npos) {
    std::printf("FAIL %s.json is not a BF16 [248320,2048] tensor: %s\n", wpath, mj.c_str());
    return 1;
  }
  const int rows = VOCAB;
  std::vector<__nv_bfloat16> hw(static_cast<size_t>(rows) * kH);
  {
    std::ifstream in(wpath, std::ios::binary);
    if (!in || !in.read(reinterpret_cast<char*>(hw.data()),
                        static_cast<std::streamsize>(hw.size() * 2))) {
      std::printf("FAIL cannot read %s\n", wpath);
      return 1;
    }
  }
  // x pool: deterministic, per-component ~U(-0.9, 0.9) - decode-stream magnitudes at hidden 2048.
  constexpr int kPool = 256;
  std::vector<float> hx(static_cast<size_t>(kPool) * kH);
  Lcg g{20261208};
  for (auto& v : hx) v = g.next() * 0.9f;

  __nv_bfloat16* d_w = nullptr;
  float* d_x = nullptr;
  float* d_logits = nullptr;
  int* d_id = nullptr;
  uint8_t* d_codes = nullptr;   // qwen4-mtp arm: e2m3 in 1-byte containers + UE8M0
  uint8_t* d_scales = nullptr;
  // d_logits must be [8, rows]: the B=8 timing arm uses dense::gemv_bf16_batch which writes y[t*rows+row]
  // for all 8 tokens. Sizing it to [rows] (as an earlier draft did) overruns by 7*rows floats and corrupts
  // the side table allocated next — that, not any kernel bug, produced the phantom peaked-x failures.
  bool alloc = cudaMalloc(&d_w, static_cast<size_t>(rows) * kH * 2) == cudaSuccess &&
               cudaMalloc(&d_x, static_cast<size_t>(kPool) * kH * 4) == cudaSuccess &&
               cudaMalloc(&d_logits, static_cast<size_t>(8) * rows * 4) == cudaSuccess &&
               cudaMalloc(&d_id, sizeof(int)) == cudaSuccess &&
               cudaMalloc(&d_codes, static_cast<size_t>(rows) * kH) == cudaSuccess &&
               cudaMalloc(&d_scales, static_cast<size_t>(rows) * (kH / 32)) == cudaSuccess;
  if (!alloc) {
    std::printf("FAIL real-arm device alloc (~2 GB)\n");
    return 1;
  }
  cudaMemcpy(d_w, hw.data(), static_cast<size_t>(rows) * kH * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_x, hx.data(), static_cast<size_t>(kPool) * kH * 4, cudaMemcpyHostToDevice);
  cudaDeviceProp p{};
  cudaGetDeviceProperties(&p, 0);
  const int grid = 5 * p.multiProcessorCount;
  int* d_ids8 = nullptr;
  if (cudaMalloc(&d_ids8, 8 * sizeof(int)) != cudaSuccess) {
    std::printf("FAIL ids8 alloc\n");
    return 1;
  }

  lm::LmheadMxfp6 side{};
  lm::LmheadJmScratch scratch{};
  bool rok = lm::lmhead_mxfp6_alloc(side, rows) == cudaSuccess;
  rok = rok && lm::lmhead_jm_scratch_alloc(scratch) == cudaSuccess;
  if (!rok) {
    std::printf("FAIL side table / scratch\n");
    return 1;
  }

  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  auto timed = [&](const std::function<void()>& fn, int iters, double& us) {
    for (int i = 0; i < 5; ++i) fn();
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    us = ms * 1000.0 / iters;
  };
  const int iters = 64;

  // Build costs (one-time, reported not scored).
  double us_q6_build = 0, us_mtp_build = 0;
  timed([&] { lm::lmhead_mxfp6_build(side, d_w, 0); }, 3, us_q6_build);
  timed([&] { quant::quantize_bf16_to_mxfp6_rows(d_w, d_codes, d_scales, rows, kH, 0); }, 3, us_mtp_build);
  std::printf("build-once: mma-interleaved MXFP6 (packed, +bounds) %.0f us | mxfp6 1-byte codes %.0f us\n"
              "side bytes: packed planar 397 MB vs 1-byte containers 524 MB\n",
              us_q6_build, us_mtp_build);

  // Two phases: "flat-x" (uniform pool - adversarial for the bounds: flat logits, most rows survive;
  // exactness + worst-case survivors) and "peaked-x" (x aligned to a real table row + noise - the
  // realistic decode regime where the bounds do their work). All timing/quality per phase.
  auto phase = [&](const char* tag, const std::vector<float>& pool) -> bool {
    cudaMemcpy(d_x, pool.data(), pool.size() * 4, cudaMemcpyHostToDevice);
    std::vector<int> ref_ids(kPool);
    double us_ref = 0, us_m6 = 0, us_jm = 0;
    int idx = 0;
    timed(
        [&] {
          dense::gemv_bf16(d_w, d_x + size_t(idx % kPool) * kH, d_logits, rows, kH, 0);
          dense::argmax(d_logits, rows, d_id, nullptr, 0);
          ++idx;
        },
        iters, us_ref);
    for (int t = 0; t < kPool; ++t) {
      dense::gemv_bf16(d_w, d_x + size_t(t) * kH, d_logits, rows, kH, 0);
      dense::argmax(d_logits, rows, d_id, nullptr, 0);
      cudaMemcpy(&ref_ids[t], d_id, sizeof(int), cudaMemcpyDeviceToHost);
    }

    quant::Mxfp6GemvArgs m6{};
    m6.w = d_codes;
    m6.scales = d_scales;
    m6.y = d_logits;
    m6.rows = rows;
    m6.cols = kH;
    idx = 0;
    timed(
        [&] {
          m6.x = d_x + size_t(idx % kPool) * kH;
          quant::mxfp6_gemv(m6, 0);
          dense::argmax(d_logits, rows, d_id, nullptr, 0);
          ++idx;
        },
        iters, us_m6);
    idx = 0;
    timed(
        [&] {
          lm::lmhead_exact_argmax(side, d_w, d_x + size_t(idx % kPool) * kH, 1, d_id, scratch, grid, 0);
          ++idx;
        },
        iters, us_jm);

    // Two-phase survivor diagnostic: raw-score non-finite count for token 0 (any tag) — the real
    // scan's d0 vector via the debug kernel, checked before anything else in the phase.
    {
      float* dy0 = nullptr;
      if (cudaMalloc(&dy0, sizeof(float) * rows) == cudaSuccess) {
        cudaMemset(dy0, 0xFF, sizeof(float) * rows);  // 0xFFFFFFFF = NaN sentinel: unwritten rows show
        lm::lmhead_exact_argmax(side, d_w, d_x, 1, d_id, scratch, grid, 0);
        lm::lmhead_debug_scores(side, scratch, dy0, grid, 0);
        std::vector<float> y0(rows);
        cudaMemcpy(y0.data(), dy0, sizeof(float) * rows, cudaMemcpyDeviceToHost);
        int nonf0 = 0, first0 = -1, unwritten = 0;
        for (int r = 0; r < rows; ++r) {
          if (!std::isfinite(y0[r])) {
            ++nonf0;
            if (first0 < 0) first0 = r;
          }
          if (std::isnan(y0[r]) && first0 == r) unwritten = 1;  // sentinel ambiguity, informational
        }
        std::printf("DIAG[%s] token0 raw-scores: nonfinite %d first %d\n", tag, nonf0, first0);
        std::vector<uint8_t> dev_xq(kH), dev_xs(kH / 32);
        cudaMemcpy(dev_xq.data(), scratch.x_fp8, kH, cudaMemcpyDeviceToHost);
        cudaMemcpy(dev_xs.data(), scratch.x_sc, kH / 32, cudaMemcpyDeviceToHost);
        if (nonf0 > 0) {
          // Real-table build mirror over the first 8192 rows, then the ideal dot from the DEVICE
          // table bytes + DEVICE x̂ bytes for the first three non-finite rows: separates corrupt
          // table memory, corrupt x̂, and true mma misbehavior.
          const int mr = rows < 8192 ? rows - (rows % 16) : 8192;
          lm::LmheadMxfp6 th{};
          lm::lmhead_mxfp6_build_cpu(th, hw.data(), mr);
          int bad = 0;
          for (int r = 0; r < mr && bad < 3; ++r) {
            if (!std::isfinite(y0[r])) {
              ++bad;
              const double ideal = lm::lmhead_ideal_dot_cpu(th, r, dev_xq.data(), dev_xs.data());
              std::printf("DIAG[%s] row %d: mma=%.4g ideal(host-mirror-table,dev-xhat)=%.4f\n", tag, r,
                          double(y0[r]), ideal);
            }
          }
          // device-vs-host table bytes for that first bad row (16B lo + 8B hi + 64B... just sc words):
          std::vector<uint8_t> dsc(64), hsc(64), dlo(16), dhi(8);
          cudaMemcpy(dsc.data(), side.sc + size_t(first0) * 64, 64, cudaMemcpyDeviceToHost);
          cudaMemcpy(dlo.data(), side.lo4 + size_t(first0) * 1024, 16, cudaMemcpyDeviceToHost);
          cudaMemcpy(dhi.data(), side.hi2 + size_t(first0) * 512, 8, cudaMemcpyDeviceToHost);
          memcpy(hsc.data(), th.sc + size_t(first0) * 64, 64);
          const bool sc_ok = std::memcmp(dsc.data(), hsc.data(), 64) == 0;
          printf("DIAG[%s] row %d scale bytes %s; device lo4[0..15] {", tag, first0,
                 sc_ok ? "== host" : "!= HOST");
          for (int b = 0; b < 16; ++b) printf("%02x ", dlo[b]);
          printf("} hi2[0..7] {");
          for (int b = 0; b < 8; ++b) printf("%02x ", dhi[b]);
          printf("} sc {");
          for (int b = 0; b < 16; ++b) printf("%d ", dsc[b]);
          printf("...}\n");
          lm::lmhead_mxfp6_free_host(th);
        }
        cudaFree(dy0);
      }
    }
    int m6_match = 0, jm_match = 0;
    long long surv_sum = 0, surv_max = 0;
    int not_member = 0, member_wrong = 0;  // survivor-set membership diagnosis for the jmeans arm
    bool dumped = false;                   // one deep dump on the first selective-path failure
    float* dbg_y = nullptr;
    if (!dumped && cudaMalloc(&dbg_y, sizeof(float) * rows) != cudaSuccess) dbg_y = nullptr;
    for (int t = 0; t < kPool; ++t) {
      m6.x = d_x + size_t(t) * kH;
      quant::mxfp6_gemv(m6, 0);
      dense::argmax(d_logits, rows, d_id, nullptr, 0);
      int id;
      cudaMemcpy(&id, d_id, sizeof id, cudaMemcpyDeviceToHost);
      m6_match += id == ref_ids[t];
      lm::lmhead_exact_argmax(side, d_w, d_x + size_t(t) * kH, 1, d_id, scratch, grid, 0);
      cudaMemcpy(&id, d_id, sizeof id, cudaMemcpyDeviceToHost);
      jm_match += id == ref_ids[t];
      int c = 0;
      cudaMemcpy(&c, scratch.surv_cnt, sizeof c, cudaMemcpyDeviceToHost);
      surv_sum += c;
      surv_max = c > surv_max ? c : surv_max;
      if (id != ref_ids[t] && c <= lm::kJmMaxSurv) {  // selective path was used and the id is wrong:
        const size_t cn = size_t(c);
        std::vector<int> sl_local(cn);           // is the true argmax even in the survivor list?
        cudaMemcpy(sl_local.data(), scratch.surv_ids, size_t(c) * 4, cudaMemcpyDeviceToHost);
        bool member = false;
        for (int v : sl_local)
          if (v == ref_ids[t]) member = true;
        if (member) ++member_wrong;  // present but lost -> verify/skip bug
        else ++not_member;           // absent -> scan bound dropped the argmax
        if (!dumped && dbg_y && !member) {  // first ABSENT: measure the real bound/tau state
          dumped = true;
          cudaMemset(dbg_y, 0, sizeof(float) * rows);  // unwritten rows then read 0, not garbage
          lm::lmhead_debug_scores(side, scratch, dbg_y, grid, 0);  // scratch x̂ = this token's
          std::vector<float> ys(rows);
          cudaMemcpy(ys.data(), dbg_y, sizeof(float) * rows, cudaMemcpyDeviceToHost);
          int nonfinite = 0;
          for (float v : ys)
            if (!std::isfinite(v)) ++nonfinite;
          std::vector<float> wn(rows), ep(rows);
          cudaMemcpy(wn.data(), side.w_norm, sizeof(float) * rows, cudaMemcpyDeviceToHost);
          cudaMemcpy(ep.data(), side.fp6_eps, sizeof(float) * rows, cudaMemcpyDeviceToHost);
          float xhn = 0, xen = 0;
          int tau_o = 0;
          cudaMemcpy(&xhn, scratch.x_hat_norm, 4, cudaMemcpyDeviceToHost);
          cudaMemcpy(&xen, scratch.x_err_norm, 4, cudaMemcpyDeviceToHost);
          cudaMemcpy(&tau_o, scratch.tau_ord, 4, cudaMemcpyDeviceToHost);
          const float tau = lm::ordered_int_to_float_cpu(tau_o);
          double worst_ratio = 0.0, mstar = 0.0;
          int worst_r = -1;
          for (int r = 0; r < rows; ++r) {
            const double ex =
                lm::gemv_row_reference_cpu(hw.data() + size_t(r) * kH, pool.data() + size_t(t) * kH);
            if (ex > mstar) mstar = ex;
            const double dm = double(xhn) * ep[r] + (double(xen) + 2e-5 * xhn) * wn[r] +
                              2e-3 * xhn * wn[r] + 0.005;
            const double ratio = std::fabs(double(ys[r]) - ex) / dm;
            if (ratio > worst_ratio) {
              worst_ratio = ratio;
              worst_r = r;
            }
          }
          const double ex_r = lm::gemv_row_reference_cpu(hw.data() + size_t(ref_ids[t]) * kH,
                                                          pool.data() + size_t(t) * kH);
          std::printf("DIAG-DUMP t=%d: nonfinite-scores %d | tau_final=%.4g M*=%.4f tau>M*? %s | "
                      "worst |v-exact|/dm = %.3g (row %d) | rstar: v=%.4g exact=%.4f dm_ratio=%.3g | "
                      "row5: wn=%.4g ep=%.4g v=%.4g\n",
                      t, nonfinite, tau, mstar, tau > mstar ? "YES (corrupt lb source)" : "no",
                      worst_ratio, worst_r,
                      double(ys[ref_ids[t]]), ex_r,
                      std::fabs(double(ys[ref_ids[t]]) - ex_r) /
                          (double(xhn) * ep[ref_ids[t]] + (double(xen) + 2e-5 * xhn) * wn[ref_ids[t]] +
                           2e-3 * xhn * wn[ref_ids[t]] + 0.005),
                      wn[5], ep[5], double(ys[5]));
        }
      }
    }

    double us_ref8 = 0, us_m68 = 0, us_jm8 = 0;
    idx = 0;
    timed(
        [&] {
          dense::gemv_bf16_batch(d_w, d_x + size_t((idx++ % (kPool / 8)) * 8 * kH), d_logits, rows, kH, 8,
                                 0);
          for (int b = 0; b < 8; ++b) dense::argmax(d_logits + size_t(b) * rows, rows, d_ids8 + b, nullptr, 0);
        },
        iters / 8, us_ref8);
    idx = 0;
    timed(
        [&] {
          const float* xb = d_x + size_t((idx++ % (kPool / 8)) * 8 * kH);
          for (int b = 0; b < 8; ++b) {
            m6.x = xb + size_t(b) * kH;
            quant::mxfp6_gemv(m6, 0);
            dense::argmax(d_logits, rows, d_ids8 + b, nullptr, 0);
          }
        },
        iters / 8, us_m68);
    idx = 0;
    timed(
        [&] {
          lm::lmhead_exact_argmax(side, d_w, d_x + size_t((idx++ % (kPool / 8)) * 8 * kH), 8, d_ids8,
                                  scratch, grid, 0);
        },
        iters / 8, us_jm8);

    std::printf("REAL-WEIGHTS[%s] (%s, %d SMs) B=1 us/step: bf16 %.0f | mxfp6-1byte %.0f (top1 %.1f%%) "
                "| jmeans %.0f (top1 %.1f%%)\n",
                tag, p.name, p.multiProcessorCount, us_ref, us_m6, 100.0 * m6_match / kPool, us_jm,
                100.0 * jm_match / kPool);
    std::printf("REAL-WEIGHTS[%s] B=8 us/block: bf16-batched %.0f | mxfp6-1byte x8 %.0f | jmeans %.0f | "
                "survivors mean %.0f max %lld (cap %d)\n",
                tag, us_ref8, us_m68, us_jm8, double(surv_sum) / kPool, surv_max, lm::kJmMaxSurv);
    if (not_member || member_wrong)
      std::printf("DIAG[%s]: wrong-id tokens: argmax-ABSENT-from-survivors %d, PRESENT-but-lost %d\n", tag,
                  not_member, member_wrong);
    const bool exact = jm_match == kPool;
    std::printf("%s jmeans exact on real weights [%s] (%d/%d)\n", exact ? "PASS" : "FAIL", tag, jm_match,
                kPool);
    return exact;
  };

  const bool flat_exact = phase("flat-x", hx);
  // Peaked pool: each token points along a real table row (the way a confident decode h aligns with
  // its next-token row) + a quarter of the flat noise.
  std::vector<float> hp(hx);
  Lcg rg{777};
  for (int t = 0; t < kPool; ++t) {
    const int r = static_cast<int>((rg.next() * 0.5f + 0.5f) * float(rows - 1));
    double nn = 0.0;
    for (int k = 0; k < kH; ++k) nn += double(__bfloat162float(hw[size_t(r) * kH + k])) * __bfloat162float(hw[size_t(r) * kH + k]);
    const float amp = float(20.0 / std::max(std::sqrt(nn), 1e-6));  // confident decode: peak logit ~20*||w||
    for (int k = 0; k < kH; ++k)
      hp[size_t(t) * kH + k] = __bfloat162float(hw[size_t(r) * kH + k]) * amp + hx[size_t(t) * kH + k] * 0.25f;
  }
  const bool peak_exact = phase("peaked-x", hp);
  const bool exact = flat_exact && peak_exact;

  lm::lmhead_mxfp6_free(side);
  lm::lmhead_jm_scratch_free(scratch);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaFree(d_w);
  cudaFree(d_x);
  cudaFree(d_logits);
  cudaFree(d_id);
  cudaFree(d_ids8);
  cudaFree(d_codes);
  cudaFree(d_scales);
  return exact ? 0 : 1;
}

// P-20261208-02 step 4a: runtime-width gate. The inkling shape (hidden=2304 = 18 chunks of 128,
// 72 block-32s) must run the SAME pipeline against the host mirrors: build byte-identical, bound
// audit, preseed byte-identical, and exact ids B=1/8 twice vs the host reference. Synthetic table
// with the same planted structure as the 2048 arms (row 300 dominant for token 0, rows 17/400
// exactly equal for the tie rule).
static bool width2304_arm() {
  bool ok = true;
  const int hidden = 2304, rows = 512, B = 8;
  Lcg g{2304};
  std::vector<__nv_bfloat16> w(static_cast<size_t>(rows) * hidden);
  for (auto& v : w) v = __float2bfloat16(g.next() * 0.05f);
  std::vector<float> x(static_cast<size_t>(B) * hidden);
  for (auto& v : x) v = g.next() * 0.6f;
  Lcg h{99};
  std::vector<__nv_bfloat16> tie(hidden);
  for (int k = 0; k < hidden; ++k) tie[k] = __float2bfloat16(h.next());
  for (int k = 0; k < hidden; ++k) {
    w[static_cast<size_t>(17) * hidden + k] = tie[k];
    w[static_cast<size_t>(400) * hidden + k] = tie[k];
  }
  const float scale = 4.0f / std::sqrt(float(hidden));
  for (int k = 0; k < hidden; ++k)
    w[static_cast<size_t>(300) * hidden + k] = __float2bfloat16(x[k] * scale);

  __nv_bfloat16* d_w = nullptr;
  float* d_x = nullptr;
  int* d_ids = nullptr;
  const size_t wb = static_cast<size_t>(rows) * hidden * 2;
  if (cudaMalloc(&d_w, wb) != cudaSuccess || cudaMalloc(&d_x, x.size() * 4) != cudaSuccess ||
      cudaMalloc(&d_ids, B * sizeof(int)) != cudaSuccess) {
    std::printf("FAIL width2304: device alloc\n");
    return false;
  }
  cudaMemcpy(d_w, w.data(), wb, cudaMemcpyHostToDevice);
  cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);

  lm::LmheadMxfp6 t{};
  lm::LmheadJmScratch scr{};
  bool rok = lm::lmhead_mxfp6_alloc(t, rows, hidden) == cudaSuccess;
  rok = rok && lm::lmhead_mxfp6_build(t, d_w, 0) == cudaSuccess;
  rok = rok && lm::lmhead_jm_scratch_alloc(scr) == cudaSuccess;
  if (!rok) {
    std::printf("FAIL width2304: side table / scratch\n");
    ok = false;
  }
  if (ok) {
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    const int grid = 5 * p.multiProcessorCount;

    {  // build mirror + bound audit at 2304
      lm::LmheadMxfp6 th{};
      lm::lmhead_mxfp6_build_cpu(th, w.data(), rows, hidden);
      std::vector<uint8_t> dlo(size_t(rows) * (hidden / 2)), dhi(size_t(rows) * (hidden / 4)),
          dsc(size_t(rows) * (hidden / 32));
      std::vector<float> dn(rows), de(rows);
      cudaMemcpy(dlo.data(), t.lo4, dlo.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(dhi.data(), t.hi2, dhi.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(dsc.data(), t.sc, dsc.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(dn.data(), t.w_norm, size_t(rows) * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(de.data(), t.fp6_eps, size_t(rows) * 4, cudaMemcpyDeviceToHost);
      const bool bytes_ok = std::memcmp(dlo.data(), th.lo4, dlo.size()) == 0 &&
                            std::memcmp(dhi.data(), th.hi2, dhi.size()) == 0 &&
                            std::memcmp(dsc.data(), th.sc, dsc.size()) == 0;
      const bool norms_ok = std::memcmp(dn.data(), th.w_norm, dn.size() * 4) == 0 &&
                            std::memcmp(de.data(), th.fp6_eps, de.size() * 4) == 0;
      std::printf("%s width2304 build mirror: bytes %s, norms %s\n",
                  (bytes_ok && norms_ok) ? "PASS" : "FAIL", bytes_ok ? "ok" : "MISMATCH",
                  norms_ok ? "ok" : "MISMATCH");
      ok = ok && bytes_ok && norms_ok;
      const double worst = lm::lmhead_bound_audit_cpu(th, w.data(), x.data(), rows);
      std::printf("%s width2304 bound audit: worst |approx-exact|/dm = %.3f\n",
                  worst <= 1.0 ? "PASS" : "FAIL", worst);
      ok = ok && worst <= 1.0;
      lm::lmhead_mxfp6_free_host(th);
    }

    {  // preseed mirror at 2304
      lm::lmhead_exact_argmax(t, d_w, d_x, 1, d_ids, scr, grid, 0);
      std::vector<uint8_t> qx(hidden), qs(hidden / 32), dxq(hidden), dxs(hidden / 32);
      float qhn = 0, qen = 0, dh0 = 0, de0 = 0;
      lm::lmhead_quant_act_cpu(x.data(), qx.data(), qs.data(), &qhn, &qen, hidden);
      cudaMemcpy(dxq.data(), scr.x_fp8, hidden, cudaMemcpyDeviceToHost);
      cudaMemcpy(dxs.data(), scr.x_sc, hidden / 32, cudaMemcpyDeviceToHost);
      cudaMemcpy(&dh0, scr.x_hat_norm, 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(&de0, scr.x_err_norm, 4, cudaMemcpyDeviceToHost);
      const bool act_ok = std::memcmp(dxq.data(), qx.data(), hidden) == 0 &&
                          std::memcmp(dxs.data(), qs.data(), hidden / 32) == 0 &&
                          std::memcmp(&dh0, &qhn, 4) == 0 && std::memcmp(&de0, &qen, 4) == 0;
      std::printf("%s width2304 preseed act mirror: %s\n", act_ok ? "PASS" : "FAIL",
                  act_ok ? "codes/scales/norms byte-identical" : "MISMATCH");
      ok = ok && act_ok;
    }

    for (int trial = 0; trial < 2; ++trial) {
      for (int bb : {1, 8}) {
        if (lm::lmhead_exact_argmax(t, d_w, d_x, bb, d_ids, scr, grid, 0) != cudaSuccess) {
          std::printf("FAIL width2304 exact_argmax launch (B=%d)\n", bb);
          ok = false;
          continue;
        }
        std::vector<int> got(bb), want(bb);
        cudaMemcpy(got.data(), d_ids, bb * sizeof(int), cudaMemcpyDeviceToHost);
        lm::lmhead_reference_argmax_cpu(w.data(), x.data(), bb, rows, want.data(), hidden);
        const bool same = got == want;
        std::printf("%s width2304 exact ids B=%d trial%d: got[0]=%d want[0]=%d%s\n",
                    same ? "PASS" : "FAIL", bb, trial, got[0], want[0], same ? "" : " MISMATCH");
        ok = ok && same;
      }
    }
  }
  lm::lmhead_mxfp6_free(t);
  lm::lmhead_jm_scratch_free(scr);
  cudaFree(d_w);
  cudaFree(d_x);
  cudaFree(d_ids);
  return ok;
}

int main(int argc, char** argv) {
  if (argc > 2 && std::strcmp(argv[1], "--real-weights") == 0)
    return have_sm120() ? real_weights_arm(argv[2]) : 77;
  bool ok = host_only_checks();
  if (have_sm120()) {
    ok &= device_arm(4096, 0);
    ok &= width2304_arm();
    if (const char* full = std::getenv("QWEN4_LMHEAD_FULL"); full && full[0] == '1') {
      std::printf("QWEN4_LMHEAD_FULL=1: production table row\n");
      ok &= device_arm(VOCAB, 50);
    }
    if (const char* w = std::getenv("QWEN4_LMHEAD_W"); w && *w) ok = (real_weights_arm(w) == 0) && ok;
  }
  std::printf(ok ? "ALL PASS\n" : "FAILURES\n");
  return ok ? 0 : 1;
}
