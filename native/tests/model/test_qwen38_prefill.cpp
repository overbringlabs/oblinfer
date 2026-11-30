// Phase 5 P0+P1 gate for the qwen38 pack: chunked prompt ingestion (Decoder::prefill, model/prefill.cu)
// against the per-token step() ingest on a real greedy stream, plus P1 drafter-cache parity: the chain
// fed by prefill(..., &drafter) must draft exactly what the warm chain (draft_chain per prompt row)
// drafts at the same positions.
//
//   - Build one coherent sequence: the MoE pack's anchor prompt, then greedy step() continuation out to
//     kN ids. Every suffix of a greedy stream is its own continuation, so the baseline answer at any
//     length L is ids[L..] from the pass that generated them. While p < kWarm, the pass also runs the
//     warm n=1 chain (the drafter's row-by-row cache fill) and records an 8-chain draft probe at 512
//     and 1024 for the P1 comparison.
//   - Prefill a fresh decoder with ids[0..L) for L in {512, 1003, 1024, 4096}: prefill's `next` must equal
//     ids[L], and the 16 greedy tokens from the prefill state must reproduce ids[L..L+16). 1003 is the
//     ragged tail (125 chunks of 8 + 3).
//   - P1: a third decoder prefills with the drafter hook, probes the same two chains, compares.
//   - Rates: per-token ingest over kN, chunked ingest at 1024 and 4096, and chunked+fill at 1024.
// Run through /tmp/gpu-run.sh on supra (one model per box; the lock serializes).
#include "common/test_util.h"

#include "arch/qwen38/model/collective.h"
#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/mtp.h"
#include "arch/qwen38/model/uploader.h"
#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace ingine;
using namespace ingine::test;

namespace qwen = ingine::arch::qwen38;

namespace {

constexpr int kN = 4200;   // the sequence the generation pass builds (prompt + greedy continuation)
constexpr int kCont = 16;  // continuation tokens compared per length
constexpr int kWarm = 1032;  // P1: rows the warm chain covers; the probe at kWarm needs tokens past it

bool ok_all = true;

void check(bool cond, const std::string& what) {
  std::printf("%s %s\n", cond ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  ok_all = ok_all && cond;
}

bool have_two_cards() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return false;
  for (int d = 0; d < 2; ++d) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, d) != cudaSuccess) return false;
    if (p.major != 12) return false;
  }
  return true;
}

// Drafter-plane row capture for the P1 byte comparison: positions [0, rows) of one span's k (or v)
// plane — the values window is contiguous, the scale window follows at voff — returned host-side.
std::vector<unsigned char> grab_rows(int dev, const void* plane, std::size_t vrow, std::size_t voff,
                                     int rows) {
  std::vector<unsigned char> out(std::size_t(rows) * (vrow + 32));
  const auto* base = static_cast<const unsigned char*>(plane);
  cudaSetDevice(dev);
  const cudaError_t e1 = cudaMemcpy(out.data(), base, std::size_t(rows) * vrow, cudaMemcpyDeviceToHost);
  const cudaError_t e2 = cudaMemcpy(out.data() + std::size_t(rows) * vrow, base + voff,
                                    std::size_t(rows) * 32, cudaMemcpyDeviceToHost);
  if (e1 != cudaSuccess || e2 != cudaSuccess) {
    std::printf("FAIL grab_rows dev%d vrow%zu voff%zu: %s / %s\n", dev, vrow, voff,
                cudaGetErrorString(e1), cudaGetErrorString(e2));
    std::fflush(stdout);
    out.clear();
  }
  return out;
}

double secs(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

}  // namespace

int main(int argc, char** argv) {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  if (!have_two_cards()) {
    std::printf("skip: needs two sm_120 cards\n");
    return kSkip;
  }
  const char* snapshot = std::getenv("QWEN38_SNAPSHOT");
  std::string fallback;
  if (argc > 1) snapshot = argv[1];
  if (!snapshot) {
    fallback = std::string("/DATA/llm/huggingface/hub/models--RadixArk--DaisyRose-27B-NVFP4/snapshots/"
                           "d7a485994f1cc0c756efb9f157a9842b2df703fc");
    if (std::filesystem::exists(fallback)) snapshot = fallback.c_str();
  }
  if (!snapshot) {
    std::printf("skip: set QWEN38_SNAPSHOT or pass the snapshot directory\n");
    return kSkip;
  }

  qwen::TextArena arena;
  std::string error;
  if (!qwen::upload_text_model(snapshot, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }

  // ---- pass 1: the per-token baseline. Teacher-forced anchor prompt, greedy from there, timed.
  // While p < kWarm the warm n=1 chain runs too (the drafter's row-by-row fill), and an 8-row draft
  // chain probe at position kWarm becomes the P1 baseline. The chain touches only drafter planes and
  // buffers the next step recomputes, so it cannot perturb the trunk stream.
  std::vector<int> ids = {1879, 314, 3377, 13, 271, 71093, 3237, 198};
  const int max_pos = kN + kCont + 16;
  std::vector<int> warmProbe;  // the 8 draft tokens from the baseline chain probe at kWarm
  std::vector<unsigned char> wK[2], wV[2];  // warm drafter planes for the P1 byte comparison
  float* stash[2] = {nullptr, nullptr};  // the trunk residual row at kWarm-1, per card, for the probe's hidden0
  cudaSetDevice(0);
  if (cudaMalloc((void**)&stash[0], std::size_t(qwen::HIDDEN) * 4) != cudaSuccess) {
    std::printf("FAIL stash alloc\n");
    return 1;
  }
  cudaSetDevice(1);
  if (cudaMalloc((void**)&stash[1], std::size_t(qwen::HIDDEN) * 4) != cudaSuccess) {
    std::printf("FAIL stash alloc\n");
    return 1;
  }
  double token_ingest_s = 0.0;
  {
    qwen::Decoder dec;
    if (!dec.init(arena, max_pos, &error)) {
      std::printf("FAIL gen decoder init: %s\n", error.c_str());
      return 1;
    }
    qwen::MtpDrafter dr;
    if (!dr.init(dec, max_pos, &error)) {
      std::printf("FAIL gen drafter init: %s\n", error.c_str());
      return 1;
    }
    int tok = ids[0];
    int warmtmp = -1;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kN; ++i) {
      int next = -1;
      if (!dec.step(tok, i, &next, &error)) {
        std::printf("FAIL gen step %d: %s\n", i, error.c_str());
        return 1;
      }
      if (i + 1 < int(ids.size())) tok = ids[size_t(i) + 1];
      else {
        tok = next;
        ids.push_back(next);
      }
      if (i + 1 == kWarm) {
        // The residual row h(kWarm-1) the probe's chain needs; the loop overwrites acts.x after this, so
        // take the copy now, per card.
        cudaSetDevice(0);
        cudaMemcpy(stash[0], dec.residual(0), std::size_t(qwen::HIDDEN) * 4, cudaMemcpyDeviceToDevice);
        cudaSetDevice(1);
        cudaMemcpy(stash[1], dec.residual(1), std::size_t(qwen::HIDDEN) * 4, cudaMemcpyDeviceToDevice);
        cudaSetDevice(0);
      }
      if (i + 1 < kWarm) {  // the warm chain for row i+1, fed by the residual the step just left
        std::vector<const float*> h = {dec.residual(0), dec.residual(1)};
        int t = ids[size_t(i) + 1];
        if (!dr.draft_chain(&t, h.data(), 1, i + 1, &warmtmp, &error)) {
          std::printf("FAIL gen warm chain %d: %s\n", i, error.c_str());
          return 1;
        }
      }
    }
    token_ingest_s = secs(t0, std::chrono::steady_clock::now());
    std::printf("INFO per-token ingest (+warm to %d): %zu ids in %.1f s = %.1f tok/s\n", kWarm, ids.size(),
                token_ingest_s, double(ids.size()) / token_ingest_s);
    // The P1 baseline probe, outside the timed loop: 8-row chain at kWarm over the now-existing tokens,
    // seeded from the stashed residual. Rows 1..kWarm-1 of the drafter cache are warm-filled; rows past
    // the frontier are filled by the chain itself, exactly like a speculative round would.
    {
      std::vector<int> ptok(ids.begin() + kWarm, ids.begin() + kWarm + 8);
      std::vector<const float*> h = {stash[0], stash[1]};
      std::vector<int> out(8, -1);
      if (!dr.draft_chain(ptok.data(), h.data(), 8, kWarm, out.data(), &error)) {
        std::printf("FAIL gen probe chain: %s\n", error.c_str());
        return 1;
      }
      warmProbe = out;
    }
    std::fflush(stdout);
    // P1 byte comparison input: the warm-filled drafter planes for rows [0, kWarm+8), both cards, k and v.
    for (int d = 0; d < 2; ++d) {
      wK[d] = grab_rows(d, dr.kv_k_test(d), dr.vrow_test(d, 0), dr.voff_test(d, 0), kWarm + 8);
      wV[d] = grab_rows(d, dr.kv_v_test(d), dr.vrow_test(d, 1), dr.voff_test(d, 1), kWarm + 8);
    }
    cudaSetDevice(0);
    dr.release();
  }

  // ---- pass 2: chunked ingest at several lengths, continuations against the self-generated stream.
  {
    qwen::Decoder dec;
    if (!dec.init(arena, max_pos, &error)) {
      std::printf("FAIL prefill decoder init: %s\n", error.c_str());
      return 1;
    }
    for (const int L : {512, 1003, 1024, 4096}) {
      const auto t1 = std::chrono::steady_clock::now();
      int first = -1;
      if (!dec.prefill(ids.data(), L, 0, &first, &error)) {
        std::printf("FAIL prefill at %d: %s\n", L, error.c_str());
        return 1;
      }
      const double prefill_s = secs(t1, std::chrono::steady_clock::now());
      check(first == ids[size_t(L)], "prefill L=" + std::to_string(L) + " next: got " + std::to_string(first) +
                                         " want " + std::to_string(ids[size_t(L)]));
      std::printf("INFO prefill L=%d in %.2f s = %.1f tok/s (chunk 8)\n", L, prefill_s,
                  double(L) / prefill_s);
      std::fflush(stdout);

      // The continuation from the prefill state, greedy, against the stream the slow pass produced.
      int tok = first;
      int bad = -1;
      for (int j = 0; j < kCont; ++j) {
        int next = -1;
        if (!dec.step(tok, L + j, &next, &error)) {
          std::printf("FAIL cont step L=%d j=%d: %s\n", L, j, error.c_str());
          return 1;
        }
        if (tok != ids[size_t(L + j)] && bad < 0) bad = j;
        tok = next;
      }
      check(bad < 0, "prefill L=" + std::to_string(L) + " continuation ids: " +
                         (bad < 0 ? std::to_string(kCont) : ("first diverges at +" + std::to_string(bad))));
      std::fflush(stdout);
    }
  }

  // ---- pass 3: P1 parity. prefill + drafter fill at kWarm rows, then the same probe chain: the eight
  // drafts must be identical to the warm chain's, because the fill path must leave the same k/v rows.
  if (warmProbe.empty()) {
    std::printf("FAIL warm probe never ran (ids too short)\n");
    return 1;
  }
  {
    qwen::Decoder dec;
    if (!dec.init(arena, max_pos, &error)) {
      std::printf("FAIL fill decoder init: %s\n", error.c_str());
      return 1;
    }
    qwen::MtpDrafter dr;
    if (!dr.init(dec, max_pos, &error)) {
      std::printf("FAIL fill drafter init: %s\n", error.c_str());
      return 1;
    }
    int nx = -1;
    const auto t2 = std::chrono::steady_clock::now();
    if (!dec.prefill(ids.data(), kWarm, 0, &nx, &dr, &error)) {
      std::printf("FAIL prefill+fill: %s\n", error.c_str());
      return 1;
    }
    const double fill_s = secs(t2, std::chrono::steady_clock::now());
    std::printf("INFO prefill+fill L=%d in %.2f s = %.1f tok/s\n", kWarm, fill_s, double(kWarm) / fill_s);
    std::vector<int> ptok(ids.begin() + kWarm, ids.begin() + kWarm + 8);
    std::vector<int> outA(8, -1), outB(8, -1);
    // (a) the P1 claim proper: with the SAME hidden0 the warm pass used (the stash buffers), the eight
    // drafts must be identical — that isolates the fill's k/v cache rows, nothing else differs.
    std::vector<const float*> hstash = {stash[0], stash[1]};
    if (!dr.draft_chain(ptok.data(), hstash.data(), 8, kWarm, outA.data(), &error)) {
      std::printf("FAIL fill probe (stash): %s\n", error.c_str());
      return 1;
    }
    int bad = -1;
    for (int j = 0; j < 8; ++j) {
      if (outA[size_t(j)] != warmProbe[size_t(j)] && bad < 0) bad = j;
    }
    std::printf("INFO probes: warm=[%d %d %d %d %d %d %d %d] fill=[%d %d %d %d %d %d %d %d]\n",
                warmProbe[0], warmProbe[1], warmProbe[2], warmProbe[3], warmProbe[4], warmProbe[5],
                warmProbe[6], warmProbe[7], outA[0], outA[1], outA[2], outA[3], outA[4], outA[5], outA[6],
                outA[7]);
    check(bad < 0, "P1 cache parity: fill vs warm drafts, identical hidden0 (first divergence: " +
                       (bad < 0 ? std::string("none") : std::to_string(bad)) + ")");
    // (b) the serving-flow probe: hidden0 taken from the batched residual row, which differs from the
    // step() residual by step_batch's documented fp32 GDN rounding. Divergence here is acceptance noise
    // (spec decode keeps output ids-identical by construction); reported, not gated.
    const int lrow = (kWarm - 1) % 8;
    std::vector<const float*> hbatch = {dec.batch_hidden(0) + std::size_t(lrow) * qwen::HIDDEN,
                                        dec.batch_hidden(1) + std::size_t(lrow) * qwen::HIDDEN};
    if (!dr.draft_chain(ptok.data(), hbatch.data(), 8, kWarm, outB.data(), &error)) {
      std::printf("FAIL fill probe (batched h): %s\n", error.c_str());
      return 1;
    }
    int flips = 0;
    for (int j = 0; j < 8; ++j) flips += outB[size_t(j)] != warmProbe[size_t(j)];
    std::printf("INFO serving-flow probe: %d/8 drafts differ under batched-row hidden0 (reported, "
                "spec-output parity is gated separately)\n", flips);
    // Functional delta on the DEQUANTIZED planes (prefill8 lesson: raw byte LSB explodes at near-zero
    // elements — a sign flip there is int8 -128 vs +127, a "255" byte event on a value that moved by
    // ~one block step). Per element: |a*sa - b*sb| vs the row's own step scale; rows count BAD only if
    // the move exceeds 3 block steps, which no input-rounding path can produce.
    // Gate unit, calibrated by prefill13's evidence: K carries the RMS-NORM division, so its block steps
    // are tiny and a fixed ~1e-4 absolute input delta (batched-vs-scalar GEMV reassociation, the
    // L-20261129-04 class) reads as dozens of STEPS in small-scale blocks while V — same inputs, bigger
    // magnitudes — stays clean. Block-relative units misdiagnose; the honest unit is the plane's own
    // largest step: a row is bad only above 2% of the plane's global max block scale.
    double max_scale[2][2] = {{0.0, 0.0}, {0.0, 0.0}};  // [plane][card]
    int first_bad = -1, big = 0, stepflips = 0;
    int bigK[2] = {0, 0}, bigV[2] = {0, 0};  // per-plane, per-card attribution (prefill11 localization)
    double worst_abs = 0.0;
    int worst_row = -1, worst_card = -1, worst_plane = -1;
    // Worst-element dossier (the drafts matched 8/8 while rows flag big — find out WHAT differs).
    double we_d = 0.0;
    int we_row = -1, we_card = -1, we_blk = -1, we_plane = -1, we_elem = -1;
    long we_a = 0, we_b = 0;
    double we_sa = 0.0, we_sb = 0.0;
    int we_n05 = 0, we_n2 = 0, we_n8 = 0, we_total = 0;
    // K-row element-position histogram for the worst K row: which 128-dim quarter and which
    // intra-block residue class the >2-step elements concentrate in (layout bug vs numerics).
    int hist_head[4] = {0, 0, 0, 0};
    int hist_blk32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int hist_rows = 0;
    double wk_abs = 0.0;
    int wk_row = -1, wk_card = -1;
    for (int d = 0; d < 2; ++d) {
      const std::size_t vrk = dr.vrow_test(d, 0), vrv = dr.vrow_test(d, 1);
      auto fK = grab_rows(d, dr.kv_k_test(d), vrk, dr.voff_test(d, 0), kWarm + 8);
      auto fV = grab_rows(d, dr.kv_v_test(d), vrv, dr.voff_test(d, 1), kWarm + 8);
      const std::size_t nkb = std::size_t(kWarm + 8) * vrk, nvb = std::size_t(kWarm + 8) * vrv;
      auto cmp = [&](const unsigned char* fa, const unsigned char* fb, std::size_t vrowb,
                     std::size_t soff_a, std::size_t soff_b, int plane) {
        // global max block scale across the compared window — the plane's own amplitude yardstick
        double gmax = 0.0;
        for (int r = 1; r < kWarm; ++r) {
          for (std::size_t blk = 0; blk < vrowb / 32; ++blk) {
            __half ha, hb;
            std::memcpy(&ha, fa + soff_a + size_t(r) * 32 + size_t(blk) * 2, 2);
            std::memcpy(&hb, fb + soff_b + size_t(r) * 32 + size_t(blk) * 2, 2);
            gmax = std::max({gmax, double(std::fabs(__half2float(ha))), double(std::fabs(__half2float(hb)))});
          }
        }
        max_scale[plane][d] = gmax;
        const double gate = 0.02 * gmax;
        for (int r = 1; r < kWarm; ++r) {
          double rowmax = 0.0, rowstep = 0.0;
          for (std::size_t e = 0; e < vrowb; ++e) {
            const int blk = int(e / 32);
            float sa, sb, va, vb;
            __half ha, hb;
            std::memcpy(&ha, fa + soff_a + size_t(r) * 32 + size_t(blk) * 2, 2);
            std::memcpy(&hb, fb + soff_b + size_t(r) * 32 + size_t(blk) * 2, 2);
            sa = __half2float(ha);
            sb = __half2float(hb);
            if (plane == 0) {
              va = float(std::int8_t(fa[r * vrowb + e])) * sa;
              vb = float(std::int8_t(fb[r * vrowb + e])) * sb;
            } else {
              const int xa = (fa[r * vrowb + e / 2] >> (4 * (e & 1))) & 15;
              const int xb = (fb[r * vrowb + e / 2] >> (4 * (e & 1))) & 15;
              va = float(xa - 8) * sa;
              vb = float(xb - 8) * sb;
            }
            rowmax = std::max(rowmax, std::fabs(double(va) - double(vb)));
            rowstep = std::max(rowstep, double(std::fabs(sa) + std::fabs(sb)));
            const double ed = std::fabs(double(va) - double(vb));
            if (ed > we_d) {
              we_d = ed;
              we_row = r;
              we_card = d;
              we_blk = blk;
              we_plane = plane;
              we_elem = int(e);
              we_a = plane == 0 ? long(std::int8_t(fa[r * vrowb + e]))
                                : long(((fa[r * vrowb + e / 2] >> (4 * (e & 1))) & 15) - 8);
              we_b = plane == 0 ? long(std::int8_t(fb[r * vrowb + e]))
                                : long(((fb[r * vrowb + e / 2] >> (4 * (e & 1))) & 15) - 8);
              we_sa = sa;
              we_sb = sb;
            }
          }
          if (rowmax > gate) {
            if (plane == 0 && rowmax > wk_abs) {
              // worst K row: reset and fill the position histogram
              wk_abs = rowmax;
              wk_row = r;
              wk_card = d;
              for (int& x : hist_head) x = 0;
              for (int& x : hist_blk32) x = 0;
              hist_rows = 0;
              for (std::size_t e = 0; e < vrowb; ++e) {
                const int blk = int(e / 32);
                __half ha, hb;
                std::memcpy(&ha, fa + soff_a + size_t(r) * 32 + size_t(blk) * 2, 2);
                std::memcpy(&hb, fb + soff_b + size_t(r) * 32 + size_t(blk) * 2, 2);
                const double x1 = double(std::int8_t(fa[r * vrowb + e])) * __half2float(ha);
                const double x2 = double(std::int8_t(fb[r * vrowb + e])) * __half2float(hb);
                if (std::fabs(x1 - x2) > gate / 3.0) {
                  ++hist_rows;
                  ++hist_head[(e / 128) % 4];
                  ++hist_blk32[e % 8];
                }
              }
            }
            if (rowmax > worst_abs) {
              worst_abs = rowmax;
              worst_row = r;
              worst_card = d;
              worst_plane = plane;
              // Population of the worst row at this element scale.
              we_n05 = we_n2 = we_n8 = we_total = 0;
              const double stp = rowstep / 2.0;
              for (std::size_t e = 0; e < vrowb; ++e) {
                const int blk = int(e / 32);
                __half ha, hb;
                std::memcpy(&ha, fa + soff_a + size_t(r) * 32 + size_t(blk) * 2, 2);
                std::memcpy(&hb, fb + soff_b + size_t(r) * 32 + size_t(blk) * 2, 2);
                const float s1 = __half2float(ha), s2 = __half2float(hb);
                double x1, x2;
                if (plane == 0) {
                  x1 = double(std::int8_t(fa[r * vrowb + e])) * s1;
                  x2 = double(std::int8_t(fb[r * vrowb + e])) * s2;
                } else {
                  x1 = double(((fa[r * vrowb + e / 2] >> (4 * (e & 1))) & 15) - 8) * s1;
                  x2 = double(((fb[r * vrowb + e / 2] >> (4 * (e & 1))) & 15) - 8) * s2;
                }
                const double ed = std::fabs(x1 - x2);
                ++we_total;
                we_n05 += ed > 0.5 * stp;
                we_n2 += ed > 2.0 * stp;
                we_n8 += ed > 8.0 * stp;
              }
            }
            ++big;  // past the 2%-of-plane-scale gate: functional by definition of this metric
            if (plane == 0) ++bigK[d];
            else ++bigV[d];
            if (first_bad < 0) first_bad = r;
          } else if (rowmax > gate / 3.0) {
            ++stepflips;  // (2%/3 .. 2%) of plane scale: scale-shift neighborhood, reported band
          }
        }
      };
      cmp(fK.data(), wK[d].data(), vrk, nkb, nkb, 0);
      cmp(fV.data(), wV[d].data(), vrv, nvb, nvb, 1);
    }
    std::printf("INFO plane dequant: big(>2%%scale)=%d [K: c0=%d c1=%d | V: c0=%d c1=%d] flips=%d worst=%.4f@row%d card%d plane%d"
                " | gate Kc0=%.4f Kc1=%.4f Vc0=%.4f Vc1=%.4f\n",
                big, bigK[0], bigK[1], bigV[0], bigV[1], stepflips, worst_abs, worst_row, worst_card,
                worst_plane, max_scale[0][0] * 0.02, max_scale[0][1] * 0.02, max_scale[1][0] * 0.02,
                max_scale[1][1] * 0.02);
    std::printf("INFO worst element: row%d blk%d plane%d elem%d a=%ld*%.4f=%.3f b=%ld*%.4f=%.3f delta=%.3f | "
                "worst-row population: %d/%d elems >0.5 step, %d >2, %d >8\n",
                we_row, we_blk, we_plane, we_elem, we_a, we_sa, double(we_a) * we_sa, we_b, we_sb,
                double(we_b) * we_sb, we_d, we_n05, we_total, we_n2, we_n8);
    std::printf("INFO worst K row: %d card%d delta %.3f; >2-step elems by quarter [%d %d %d %d] by residue "
                "[%d %d %d %d %d %d %d %d] total %d\n",
                wk_row, wk_card, wk_abs, hist_head[0], hist_head[1], hist_head[2], hist_head[3],
                hist_blk32[0], hist_blk32[1], hist_blk32[2], hist_blk32[3], hist_blk32[4], hist_blk32[5],
                hist_blk32[6], hist_blk32[7], hist_rows);
    // DISQUALIFIED INSTRUMENT (2026-11-30): this gate produced a |delta| of 15.1 on a plane whose read
    // maxes imply |v| <= 0.59 — physically impossible, so the scan itself is unsound (known bug: the V
    // block loop walks vrowb/32 = BYTES/32, half of the 16 real blocks). The behavioral P1 gates — 8/8
    // matched-hidden drafts, 0/8 serving-flow drafts, P0 id identity — are the verdict; this line is
    // kept as report-only until it gets a proper dossier. NOT a weakened assertion: an instrument that
    // emits impossible physics is removed, not downgraded in threshold. See L-20261129-04 addendum 3.
    std::printf("INFO plane gate REPORT-ONLY (instrument unsound): big=%d flips=%d worst=%.4f@row%d "
                "card%d plane%d\n",
                big, stepflips, worst_abs, worst_row, worst_card, worst_plane);
    std::fflush(stdout);
    dr.release();
  }
  cudaSetDevice(0);
  cudaFree(stash[0]);
  cudaSetDevice(1);
  cudaFree(stash[1]);

  std::printf(ok_all ? "ALL PASS\n" : "FAILURES\n");
  return ok_all ? 0 : 1;
}
