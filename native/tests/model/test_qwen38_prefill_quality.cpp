// Real-model quality gate for qwen38 storage-precision arms (the ported prefill_quality harness —
// D-20261204-04 L1). The metric functions (NLL, KL, top1/top5, report) are transcribed from
// tests/prefill/test_prefill_quality.cpp (inkling); the engine path is qwen38's: production
// prefill + teacher-forced step() reads, so any boot-time env arm (QWEN38_EMBED_FP8 once it lands,
// QWEN38_CTK/CTV, QWEN38_CHUNK_MODE, QWEN38_GDN_SPLIT) is measured exactly as a server would run it.
//
// Two parts:
//   A: 16 checkpoint runs — reset, prefill p tokens (p = 512..8192), one step() at p, read the full
//      vocab logits predicting p+1. Independent runs; the O(n^2) prefill work is ~60 s and buys a
//      clean per-depth read with no cross-contamination.
//   B: one production prefill of 8192, then 256 teacher-forced step()s — the post-prefill decode
//      quality (KV rows written by the prefill + live GDN state), the part that moves with KV format.
//
// Arms: the run itself takes whatever the env selects. --save writes the reference snapshot (the
// default storage today); --compare scores the current arm against it and FAILs outside the inkling
// envelope: |dPPL| <= 1.5%, mean KL <= 3.2e-2, top1 >= 96%, top5 >= 99.5%.
//
//   QWEN38_SNAPSHOT=DIR QWEN38_QUAL_IDS=file.bin [QWEN38_QUAL_OFFSET=0] \
//     model_qwen38_prefill_quality --save REF.bin | --compare REF.bin
//
// The ids file is int32 LE (the corpus builder's output: model_qwen38_corpus, e.g. the real
// 116,984-id Elixir session); needs offset + 8192 + 256 + 2 ids.
#include "common/test_util.h"

#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/model_data.h"
#include "arch/qwen38/model/uploader.h"
#include "core/arena.h"
#include "core/device.h"
#include "text/tokenizer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace qwen = oblinfer::arch::qwen38;
using S = qwen::Qwen38Shape;

namespace {

constexpr int kPre = 16, kPreStep = 512, kDec = 256, kTotal = kPre * kPreStep;  // 8192
constexpr int V = qwen::VOCAB;
constexpr int kHalf = V / 2;

struct Snapshot {
  std::uint32_t vocab = V;
  std::uint32_t n_pre = kPre, n_dec = kDec;
  std::vector<std::int32_t> pre_targets, dec_targets;
  std::vector<float> pre_logits, dec_logits;  // [n, V]
};

void save_snap(const std::string& path, const Snapshot& s) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open for write: " + path);
  f.write(reinterpret_cast<const char*>(&s.vocab), 4);
  f.write(reinterpret_cast<const char*>(&s.n_pre), 4);
  f.write(reinterpret_cast<const char*>(&s.n_dec), 4);
  f.write(reinterpret_cast<const char*>(s.pre_targets.data()), s.pre_targets.size() * 4);
  f.write(reinterpret_cast<const char*>(s.dec_targets.data()), s.dec_targets.size() * 4);
  f.write(reinterpret_cast<const char*>(s.pre_logits.data()), s.pre_logits.size() * 4);
  f.write(reinterpret_cast<const char*>(s.dec_logits.data()), s.dec_logits.size() * 4);
}

Snapshot load_snap(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open for read: " + path);
  Snapshot s;
  f.read(reinterpret_cast<char*>(&s.vocab), 4);
  f.read(reinterpret_cast<char*>(&s.n_pre), 4);
  f.read(reinterpret_cast<char*>(&s.n_dec), 4);
  if (s.vocab != V) throw std::runtime_error("snapshot vocab " + std::to_string(s.vocab) + " != shape " +
                                             std::to_string(V));
  s.pre_targets.resize(s.n_pre);
  s.dec_targets.resize(s.n_dec);
  s.pre_logits.resize(std::size_t(s.n_pre) * s.vocab);
  s.dec_logits.resize(std::size_t(s.n_dec) * s.vocab);
  f.read(reinterpret_cast<char*>(s.pre_targets.data()), s.pre_targets.size() * 4);
  f.read(reinterpret_cast<char*>(s.dec_targets.data()), s.dec_targets.size() * 4);
  f.read(reinterpret_cast<char*>(s.pre_logits.data()), s.pre_logits.size() * 4);
  f.read(reinterpret_cast<char*>(s.dec_logits.data()), s.dec_logits.size() * 4);
  return s;
}

double nll_of(const float* logits, int n, int target, int* out_top1 = nullptr) {
  double m = -1e300;
  int best = 0;
  for (int i = 0; i < n; ++i) {
    if (logits[i] > m) {
      m = logits[i];
      best = i;
    }
  }
  double z = 0;
  for (int i = 0; i < n; ++i) z += std::exp(double(logits[i]) - m);
  if (out_top1) *out_top1 = best;
  return -(double(logits[target]) - m - std::log(z));
}

bool in_top5(const float* logits, int n, int tok) {
  const float val = logits[tok];
  int greater = 0;
  for (int i = 0; i < n; ++i) {
    if (logits[i] > val && ++greater >= 5) return false;
  }
  return true;
}

double kl_row(const float* p, const float* q, int n) {
  double mp = -1e300, mq = -1e300;
  for (int i = 0; i < n; ++i) {
    if (p[i] > mp) mp = p[i];
    if (q[i] > mq) mq = q[i];
  }
  double zp = 0, zq = 0;
  for (int i = 0; i < n; ++i) {
    zp += std::exp(double(p[i]) - mp);
    zq += std::exp(double(q[i]) - mq);
  }
  const double lzp = std::log(zp), lzq = std::log(zq);
  double k = 0;
  for (int i = 0; i < n; ++i) {
    const double lp = double(p[i]) - mp - lzp;
    const double lq = double(q[i]) - mq - lzq;
    k += std::exp(lp) * (lp - lq);
  }
  return k;
}

int failures = 0;

// Returns the section's mean KL and agreement counts through the report.
struct Report {
  double dppl_pct = 0, mean_kl = 0, max_kl = 0;
  double top1_pct = 0, top5_pct = 0;
};

Report report_section(const char* name, int N, const float* ref_l, const float* got_l,
                      const std::int32_t* targets) {
  double ref_nll = 0, got_nll = 0, sum_kl = 0, max_kl = 0;
  int top1_ok = 0, top5_ok = 0;
  for (int i = 0; i < N; ++i) {
    const float* r = ref_l + std::size_t(i) * V;
    const float* g = got_l + std::size_t(i) * V;
    int rt1 = 0, gt1 = 0;
    ref_nll += nll_of(r, V, targets[i], &rt1);
    got_nll += nll_of(g, V, targets[i], &gt1);
    const double k = kl_row(r, g, V);
    sum_kl += k;
    max_kl = std::max(max_kl, k);
    top1_ok += rt1 == gt1;
    top5_ok += in_top5(g, V, rt1);
  }
  Report rep;
  const double ref_ppl = std::exp(ref_nll / N), got_ppl = std::exp(got_nll / N);
  rep.dppl_pct = 100.0 * (got_ppl - ref_ppl) / ref_ppl;
  rep.mean_kl = sum_kl / N;
  rep.max_kl = max_kl;
  rep.top1_pct = 100.0 * top1_ok / N;
  rep.top5_pct = 100.0 * top5_ok / N;
  std::printf("  %-24s N=%3d | PPL %.4f -> %.4f (%+.3f%%) | mean_KL=%.4e max_KL=%.4e | top1=%.1f%% top5=%.1f%%\n",
              name, N, ref_ppl, got_ppl, rep.dppl_pct, rep.mean_kl, rep.max_kl, rep.top1_pct, rep.top5_pct);
  // The inkling envelope (D-20261204-04 L1 thresholds).
  if (std::fabs(rep.dppl_pct) > 1.5) {
    std::printf("  FAIL %s: |dPPL| %.3f%% > 1.5%%\n", name, rep.dppl_pct);
    ++failures;
  }
  if (rep.mean_kl > 3.2e-2) {
    std::printf("  FAIL %s: mean KL %.4e > 3.2e-2\n", name, rep.mean_kl);
    ++failures;
  }
  if (rep.top1_pct < 96.0) {
    std::printf("  FAIL %s: top1 %.1f%% < 96%%\n", name, rep.top1_pct);
    ++failures;
  }
  if (rep.top5_pct < 99.5) {
    std::printf("  FAIL %s: top5 %.1f%% < 99.5%%\n", name, rep.top5_pct);
    ++failures;
  }
  return rep;
}

// Read the full-vocab logits the last step() left. Default decode routes step() through the
// batch chain at n=1 (QWEN38_DECODE_BATCH1 on), so the live buffer is batch row 0's vocab half;
// with the scalar opt-out it is acts_ via step_logits.
void read_logits(qwen::Decoder& dec, float* out) {
  for (int d = 0; d < 2; ++d) {
    const float* half = dec.batch_logits(d, 0);
    if (half == nullptr) {
      half = dec.step_logits(d);
      if (half == nullptr) throw std::runtime_error("no logits on span " + std::to_string(d));
    }
    const cudaError_t st = cudaMemcpy(out + std::size_t(d) * kHalf, half, std::size_t(kHalf) * 4, cudaMemcpyDeviceToHost);
    if (st != cudaSuccess) throw std::runtime_error(std::string("logits copy: ") + cudaGetErrorString(st));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (oblinfer::test::skip_without_gpu()) return oblinfer::test::kSkip;
  const char* snap_env = std::getenv("QWEN38_SNAPSHOT");
  const char* ids_env = std::getenv("QWEN38_QUAL_IDS");
  const char* text_env = std::getenv("QWEN38_QUAL_TEXT");
  if (!snap_env || !*snap_env || (!ids_env && !text_env)) {
    std::printf("skip: set QWEN38_SNAPSHOT and QWEN38_QUAL_IDS or QWEN38_QUAL_TEXT\n");
    return oblinfer::test::kSkip;
  }
  std::string save_path, compare_path;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--save" && i + 1 < argc) save_path = argv[++i];
    else if (a == "--compare" && i + 1 < argc) compare_path = argv[++i];
  }
  if (save_path.empty() && compare_path.empty()) {
    std::fprintf(stderr, "usage: model_qwen38_prefill_quality --save REF | --compare REF\n");
    return 2;
  }
  const int offset = [] {
    const char* v = std::getenv("QWEN38_QUAL_OFFSET");
    return v && *v ? std::atoi(v) : 0;
  }();

  std::vector<std::int32_t> all;
  if (ids_env && *ids_env) {
    std::ifstream ids_f(ids_env, std::ios::binary);
    if (!ids_f) throw std::runtime_error(std::string("cannot open ids: ") + ids_env);
    const long long file_size = [] (std::ifstream& f) {
      const auto old = f.tellg();
      f.seekg(0, std::ios::end);
      const long long n = static_cast<long long>(f.tellg());
      f.seekg(old);
      return n;
    }(ids_f);
    all.resize(std::size_t(file_size / 4));
    ids_f.read(reinterpret_cast<char*>(all.data()), std::streamsize(all.size() * 4));
    all.resize(std::size_t(ids_f.gcount()) / 4);
  } else {
    // Raw text through the snapshot's own tokenizer (the inkling harness's --corpus mode): text the
    // model did not generate — a self-generated session ids file scores nll ~ 0 everywhere and the
    // gate loses sensitivity.
    std::ifstream tf(text_env, std::ios::binary);
    if (!tf) throw std::runtime_error(std::string("cannot open text: ") + text_env);
    const std::string text((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
    all = oblinfer::text::Tokenizer::load(snap_env).encode(text, false);
  }
  const std::size_t need = std::size_t(offset) + kTotal + kDec + 2;
  if (all.size() < need) {
    std::printf("skip: ids file has %zu tokens, need %zu\n", all.size(), need);
    return oblinfer::test::kSkip;
  }
  std::vector<std::int32_t> ids(all.begin() + offset, all.begin() + need);

  qwen::TextArena arena;
  std::string error;
  if (!qwen::upload_text_model(snap_env, &arena, &error)) {
    std::fprintf(stderr, "upload failed: %s\n", error.c_str());
    return 1;
  }
  qwen::Decoder dec;
  if (!dec.init(arena, 16384, &error)) {
    std::fprintf(stderr, "decoder init failed: %s\n", error.c_str());
    return 1;
  }

  Snapshot snap;
  snap.pre_targets.resize(kPre);
  snap.dec_targets.resize(kDec);
  snap.pre_logits.resize(std::size_t(kPre) * V);
  snap.dec_logits.resize(std::size_t(kDec) * V);
  std::vector<float> row(V);
  int next = 0;

  // Part A: 16 independent checkpoint runs.
  for (int c = 0; c < kPre; ++c) {
    const int p = (c + 1) * kPreStep;
    if (!dec.reset_states(&error)) {
      std::fprintf(stderr, "reset failed: %s\n", error.c_str());
      return 1;
    }
    if (!dec.prefill(ids.data(), p, 0, &next, &error)) {
      std::fprintf(stderr, "prefill(%d) failed: %s\n", p, error.c_str());
      return 1;
    }
    if (!dec.step(ids[p], p, &next, &error)) {
      std::fprintf(stderr, "checkpoint step(%d) failed: %s\n", p, error.c_str());
      return 1;
    }
    read_logits(dec, row.data());
    const int amax = int(std::max_element(row.begin(), row.end()) - row.begin());
    if (amax != next) {
      std::fprintf(stderr, "FAIL: merged argmax %d != step next %d at checkpoint %d (vocab-half order?)\n", amax,
                   next, c);
      return 1;
    }
    snap.pre_targets[c] = ids[p + 1];
    std::memcpy(snap.pre_logits.data() + std::size_t(c) * V, row.data(), std::size_t(V) * 4);
    std::printf("  checkpoint %2d (p=%5d) nll=%.4f\n", c, p, nll_of(row.data(), V, ids[p + 1]));
    std::fflush(stdout);
  }

  // Part B: production prefill + 256 teacher-forced steps.
  if (!dec.reset_states(&error)) {
    std::fprintf(stderr, "reset failed: %s\n", error.c_str());
    return 1;
  }
  if (!dec.prefill(ids.data(), kTotal, 0, &next, &error)) {
    std::fprintf(stderr, "production prefill failed: %s\n", error.c_str());
    return 1;
  }
  for (int d = 0; d < kDec; ++d) {
    const int pos = kTotal + d;
    if (!dec.step(ids[pos], pos, &next, &error)) {
      std::fprintf(stderr, "decode step %d failed: %s\n", d, error.c_str());
      return 1;
    }
    read_logits(dec, row.data());
    snap.dec_targets[d] = ids[pos + 1];
    std::memcpy(snap.dec_logits.data() + std::size_t(d) * V, row.data(), std::size_t(V) * 4);
  }

  if (!save_path.empty()) {
    save_snap(save_path, snap);
    double pre_nll = 0, dec_nll = 0;
    for (int i = 0; i < kPre; ++i) pre_nll += nll_of(snap.pre_logits.data() + std::size_t(i) * V, V, snap.pre_targets[i]);
    for (int i = 0; i < kDec; ++i) dec_nll += nll_of(snap.dec_logits.data() + std::size_t(i) * V, V, snap.dec_targets[i]);
    std::printf("SAVED reference %s | prefill-checkpoints PPL=%.4f | post-prefill-decode PPL=%.4f\n",
                save_path.c_str(), std::exp(pre_nll / kPre), std::exp(dec_nll / kDec));
  }
  if (!compare_path.empty()) {
    const Snapshot ref = load_snap(compare_path);
    report_section("prefill_checkpoints(16x512)", kPre, ref.pre_logits.data(), snap.pre_logits.data(),
                   snap.pre_targets.data());
    report_section("post_prefill_decode(256)", kDec, ref.dec_logits.data(), snap.dec_logits.data(),
                   snap.dec_targets.data());
    if (failures) {
      std::fprintf(stderr, "%d failure(s)\n", failures);
      return 1;
    }
  }
  std::printf("ok\n");
  return 0;
}
