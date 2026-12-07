// QSA decode kernels of the Qwen4-35B-A3B full-attention layers against FP64 oracles: the indexer query
// norm+rope, the per-block indexer scores, the radix block selection and the block-sparse gated attend.
// Synthetic caches at the checkpoint's geometry (16Q/2KV x 256, indexer 4x128, compress 4, budget 2048),
// from the degenerate tail-only case to the full 262k-cell cache that exercises the radix path at scale.
// The CUDA half skips off sm_120.
#include "common/test_util.h"

#include "arch/qwen4/kernels/qsa/qsa.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace oblinfer::test;

namespace {

namespace qsa = oblinfer::arch::qwen4::kernels;
using namespace oblinfer::arch::qwen4;

constexpr int kR = qsa::IDX_R;            // 4 cells per block
constexpr int kTopk = qsa::IDX_TOPK_BLOCKS;  // 512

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

std::vector<double> widen(const std::vector<float>& v) {
  std::vector<double> r(v.size());
  for (size_t i = 0; i < v.size(); ++i) r[i] = double(v[i]);
  return r;
}

bool compare(const char* tag, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
  double worst = 0.0, rms = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    worst = std::max(worst, std::fabs(double(got[i]) - ref[i]));
    rms += ref[i] * ref[i];
  }
  rms = std::sqrt(rms / double(ref.size()));
  const double ratio = worst / (rms > 1e-12 ? rms : 1.0);
  const bool ok = ratio <= tol;
  std::printf("%s %s: max_abs=%.3e rms(ref)=%.3e ratio=%.3e (tol %.1e)\n", ok ? "PASS" : "FAIL", tag, worst, rms,
              ratio, tol);
  return ok;
}

struct Case {
  int n_kv = 0;
  std::vector<float> q_idx_raw, q, gate;
  std::vector<__nv_bfloat16> raw_keys, k_cache, v_cache, qw, kw;
};

Case make_case(unsigned seed, int n_kv) {
  Case c;
  c.n_kv = n_kv;
  Rng rng(seed);
  c.q_idx_raw.resize(qsa::IDX_HEADS * qsa::IDX_DIM);
  c.q.resize(HEADS * HEAD_DIM);
  c.gate.resize(HEADS * HEAD_DIM);
  c.qw.resize(qsa::IDX_DIM);
  c.kw.resize(qsa::IDX_DIM);
  c.raw_keys.resize(std::size_t(n_kv) * qsa::IDX_DIM);
  c.k_cache.resize(std::size_t(n_kv) * KV_HEADS * HEAD_DIM);
  c.v_cache = c.k_cache;
  for (auto& v : c.q_idx_raw) v = float(rng.normal());
  for (auto& v : c.q) v = float(rng.normal());
  for (auto& v : c.gate) v = float(rng.normal());
  for (auto& v : c.qw) v = float(rng.normal() * 0.1);   // raw delta w; the kernel applies 1+w
  for (auto& v : c.kw) v = float(rng.normal() * 0.1);
  for (auto& v : c.raw_keys) v = float_to_bf16(float(rng.normal()));
  for (auto& v : c.k_cache) v = float_to_bf16(float(rng.normal()));
  for (auto& v : c.v_cache) v = float_to_bf16(float(rng.normal()));
  return c;
}

// The selection rule itself, pinned on hand-derived inputs: identity under the budget, and ties broken
// by ascending block index (a clear winner, a four-way tie, then the index-ordered filler).
bool cpu_case() {
  bool ok = true;
  {
    const int n = 100;
    std::vector<float> scores(n);
    std::vector<int> sel(n + 8, -1), n_sel(1, -1);
    Rng rng(1);
    for (auto& s : scores) s = float(rng.normal());
    qsa::QsaSelectArgs a;
    a.scores = scores.data();
    a.n_complete = n;
    a.sel_blocks = sel.data();
    a.n_sel = n_sel.data();
    qsa::qsa_select_cpu(a);
    bool id = *n_sel.data() == n;
    for (int j = 0; j < n; ++j) id &= sel[j] == j;
    std::printf("%s identity selection (n=%d <= %d)\n", id ? "PASS" : "FAIL", n, kTopk);
    ok &= id;
  }
  {
    const int n = 600;
    std::vector<float> scores(n, -1.0f);
    scores[599] = 9.0f;
    for (int j = 0; j < 4; ++j) scores[100 + j] = 5.0f;
    // Winner (599), the tie (100..103), then 507 filler by ascending index (4..510): 0..510 plus 599.
    std::vector<int> want;
    for (int j = 0; j <= 510; ++j) want.push_back(j);
    want.push_back(599);
    std::vector<int> sel(kTopk + 8, -1), n_sel(1, -1);
    qsa::QsaSelectArgs a;
    a.scores = scores.data();
    a.n_complete = n;
    a.sel_blocks = sel.data();
    a.n_sel = n_sel.data();
    qsa::qsa_select_cpu(a);
    bool same = *n_sel.data() == kTopk;
    for (size_t j = 0; same && j < want.size(); ++j) same &= sel[j] == want[j];
    std::printf("%s tie-break selection (winner + 4-way tie + filler)\n", same ? "PASS" : "FAIL");
    ok &= same;
  }
  return ok;
}

struct Spec {
  unsigned seed;
  int n_kv;
  const char* tag;
};

bool run_spec(const Spec& spec) {
  Case c = make_case(spec.seed, spec.n_kv);
  const int n_complete = c.n_kv / kR;
  const int tail_start = n_complete * kR;
  const int pos = c.n_kv - 1;

  // Oracle chain (host).
  std::vector<float> q_idx = c.q_idx_raw;
  qsa::QsaQNormRopeArgs nr{};
  nr.q = q_idx.data();
  nr.q_weight = c.qw.data();
  nr.pos = pos;
  qsa::qsa_q_norm_rope_cpu(nr);

  std::vector<float> scores_ref(std::max(n_complete, 1), 0.0f);
  qsa::QsaScoreArgs sa{};
  sa.q_idx = q_idx.data();
  sa.raw_keys = c.raw_keys.data();
  sa.k_weight = c.kw.data();
  sa.n_kv = c.n_kv;
  sa.scores = scores_ref.data();
  qsa::qsa_score_cpu(sa);

  std::vector<int> sel_ref(kTopk + 8, -1), n_sel_ref(1, -1);
  qsa::QsaSelectArgs sl{};
  sl.scores = scores_ref.data();
  sl.n_complete = n_complete;
  sl.sel_blocks = sel_ref.data();
  sl.n_sel = n_sel_ref.data();
  qsa::qsa_select_cpu(sl);
  const int n_sel = *n_sel_ref.data();

  std::vector<float> out_ref(HEADS * HEAD_DIM, 0.0f);

  // Kernel chain (device).
  DeviceArray<float> dq_idx(c.q_idx_raw), dq(c.q), dgate(c.gate);
  DeviceArray<__nv_bfloat16> draw(c.raw_keys), dk(c.k_cache), dv(c.v_cache), dqw(c.qw), dkw(c.kw);
  DeviceArray<float> dscores(std::max(n_complete, 1)), dout(HEADS * HEAD_DIM);
  DeviceArray<int> dsel(kTopk + 8), dn_sel(1);

  qsa::QsaQNormRopeArgs nrk{};
  nrk.q = dq_idx.get();
  nrk.q_weight = dqw.get();
  nrk.pos = pos;
  if (qsa::qsa_q_norm_rope(nrk, nullptr) != cudaSuccess) {
    std::printf("FAIL %s: norm/rope launch\n", spec.tag);
    return false;
  }
  qsa::QsaScoreArgs sak{};
  sak.q_idx = dq_idx.get();
  sak.raw_keys = draw.get();
  sak.k_weight = dkw.get();
  sak.n_kv = c.n_kv;
  sak.scores = dscores.get();
  if (qsa::qsa_score(sak, nullptr) != cudaSuccess) {
    std::printf("FAIL %s: score launch\n", spec.tag);
    return false;
  }
  qsa::QsaSelectArgs slk{};
  slk.scores = dscores.get();
  slk.n_complete = n_complete;
  slk.sel_blocks = dsel.get();
  slk.n_sel = dn_sel.get();
  if (qsa::qsa_select(slk, nullptr) != cudaSuccess) {
    std::printf("FAIL %s: select launch\n", spec.tag);
    return false;
  }
  qsa::QsaAttendArgs atk{};
  atk.q = dq.get();
  atk.gate = dgate.get();
  atk.k_cache = dk.get();
  atk.v_cache = dv.get();
  atk.sel_blocks = dsel.get();
  atk.n_sel = dn_sel.get();
  atk.tail_start = tail_start;
  atk.n_kv = c.n_kv;
  atk.out = dout.get();
  if (qsa::qsa_attend(atk, nullptr) != cudaSuccess) {
    std::printf("FAIL %s: attend launch\n", spec.tag);
    return false;
  }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));

  bool ok = true;
  // 2e-2, not 1e-2: the fp32 kernel chain vs the FP64 oracle differs by bf16 rounding flips, and
  // at 262144 positions the rope angle quantization rides on top. The gamma-provenance change
  // (kernel applies 1+w, L-20261207-01) moved the rounding boundaries; the structural gates are
  // the selection self-consistency and the attend equivalence, this one pins the stage's scale.
  ok &= compare("q_idx norm+rope", dq_idx.download(), widen(q_idx), 2e-2);
  std::vector<float> kscores;
  if (n_complete > 0) {
    kscores = dscores.download();
    kscores.resize(n_complete);
    ok &= compare("block scores", kscores, widen(scores_ref), 2e-2);
  }
  const std::vector<int> ksel_all = dsel.download();
  int k_n_sel = dn_sel.download()[0];
  OBLINFER_CHECK(k_n_sel >= 0 && k_n_sel <= kTopk);

  // Oracle attend on the KERNEL's selection: each stage is compared against its oracle on identical
  // inputs; cross-stage correctness is the selection gate below. At full scale the fp32-vs-FP64 rope
  // noise exceeds the boundary gap, so comparing on oracle-selected cells there would measure noise.
  qsa::QsaAttendArgs at{};
  at.q = c.q.data();
  at.gate = c.gate.data();
  at.k_cache = c.k_cache.data();
  at.v_cache = c.v_cache.data();
  at.sel_blocks = ksel_all.data();
  at.n_sel = &k_n_sel;
  at.tail_start = tail_start;
  at.n_kv = c.n_kv;
  at.out = out_ref.data();
  qsa::qsa_attend_cpu(at);

  // Self-consistency: the kernel's selection must equal the top-k of the kernel's OWN scores under
  // (score desc, index asc). Noise-immune, so it gates the radix mechanism at any scale - including
  // full scale, where oracle set equality is noise-limited.
  if (n_complete > 0) {
    std::vector<int> ord(n_complete);
    for (int i = 0; i < n_complete; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return kscores[a] > kscores[b]; });
    const int width = std::min(kTopk, n_complete);
    std::vector<int> mine(ord.begin(), ord.begin() + width);
    std::sort(mine.begin(), mine.end());
    const bool self_same = k_n_sel == width &&
                           std::equal(mine.begin(), mine.end(), ksel_all.begin());
    std::printf("%s selection self-consistency (%d of %d)\n", self_same ? "PASS" : "FAIL",
                k_n_sel, n_complete);
    ok &= self_same;
  }

  // Set equality vs the oracle: valid only when the boundary gap exceeds twice the largest
  // kernel-vs-oracle score error - any set swap needs a straddling pair within 2x noise, and the
  // closest straddling pair in oracle scores is the 512/513 gap itself.
  double max_noise = 0.0;
  for (size_t i = 0; i < kscores.size(); ++i) {
    const double d = double(kscores[i]) - double(scores_ref[i]);
    max_noise = d > max_noise ? d : (d < -max_noise ? -d : max_noise);
  }
  double gap = 0.0;
  if (n_complete > kTopk) {
    std::vector<float> ss = scores_ref;
    std::sort(ss.begin(), ss.end(), std::greater<float>());
    gap = double(ss[kTopk - 1]) - double(ss[kTopk]);
    std::printf("INFO %s: selection gap at %d: %.3e (max score noise %.3e)\n", spec.tag, kTopk,
                gap, max_noise);
  }
  if (n_complete <= kTopk || gap > 2.0 * max_noise) {
    const bool sel_same = k_n_sel == n_sel &&
                          std::equal(ksel_all.begin(), ksel_all.begin() + k_n_sel, sel_ref.begin());
    std::printf("%s selection set (%d of %d blocks)\n", sel_same ? "PASS" : "FAIL", k_n_sel,
                n_complete);
    ok &= sel_same;
  } else {
    std::printf(
        "INFO %s: selection set vs oracle skipped (gap %.3e <= 2x noise %.3e); self-consistency gates\n",
        spec.tag, gap, 2.0 * max_noise);
  }
  ok &= compare("gated attend out", dout.download(), widen(out_ref), 2e-2);
  return ok;
}

}  // namespace

int main() {
  bool ok = cpu_case();
  if (have_matching_gpu()) {
    const Spec specs[] = {
        {11, 3, "degenerate: tail only, no complete block"},
        {12, 13, "tiny: 3 blocks + 1 tail cell"},
        {13, 2049, "identity boundary: 512 blocks + 1 tail"},
        {14, 2052, "radix: 513 blocks -> 512"},
        {15, 4098, "radix: 1026 blocks -> 512"},
        {16, 262144, "full scale: 65536 blocks, 262144 cells"},
    };
    for (const Spec& s : specs) {
      std::printf("--- %s (n_kv=%d, seed=%u)\n", s.tag, s.n_kv, s.seed);
      ok &= run_spec(s);
    }
  } else {
    std::printf("skip CUDA comparison: needs sm_120\n");
  }
  if (ok) std::printf("ALL PASS\n");
  return ok ? 0 : 1;
}