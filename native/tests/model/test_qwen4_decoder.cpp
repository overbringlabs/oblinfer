// The eager decode step (PR-5c-i) against the real RadixArk checkpoint on two sm_120 cards: init
// resolves every tensor the step touches (a missing name throws through init's error), then a short
// greedy run must produce finite, non-degenerate logits and be deterministic across two identical
// passes from reset_state. Cross-engine ids anchors (basalt, tools/qwen4/anchor_basalt.sh) are the
// next gate
// item; this one proves the step runs end to end: PLE host gather, GR stack, QSA chain, GDN, the EP
// MoE hop and the final mixer. Runs only with QWEN4_SNAPSHOT set; skips loudly otherwise.
#include "common/test_util.h"

#include "arch/qwen4/model/decoder.h"
#include "arch/qwen4/model/uploader.h"

#include <cuda_runtime.h>

#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace oblinfer::test;

namespace q4 = oblinfer::arch::qwen4;

namespace {

#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                                 \
    }                                                                               \
  } while (0)

bool have_two_cards() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return false;
  for (int d = 0; d < 2; ++d) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, d) != cudaSuccess) return false;
    if (p.major != 12 || p.minor != 0) return false;
  }
  return true;
}

}  // namespace

int main() {
  if (!have_two_cards()) {
    std::printf("skip: two sm_120 devices required\n");
    return 0;
  }
  const char* snapshot = std::getenv("QWEN4_SNAPSHOT");
  if (!snapshot || !*snapshot) {
    std::printf("skip: QWEN4_SNAPSHOT not set (the step gate loads the real checkpoint)\n");
    return 0;
  }
  // The BF16 cache of this correctness path caps depth; 65536 keeps the whole profile comfortably
  // inside span 0's free memory on both hosts (q8_0 caches arrive with the banded path, PR-5e).
  constexpr int kMaxPos = 65536;

  q4::TextArena arena;
  std::string error;
  if (!q4::upload_text_model(snapshot, /*include_mtp=*/true, /*experts_on_first=*/-1, &arena, &error)) {
    std::fprintf(stderr, "upload failed: %s\n", error.c_str());
    return 1;
  }

  q4::Decoder dec;
  CHECK(dec.init(arena, kMaxPos, &error));

  // PR-5c-ii capture de-risk: populate s_ with a few steps, then capture+replay the head region and check
  // the replayed argmax matches eager. Answers "are qwen4 kernels graph-capturable at all" cheaply.
  if (std::getenv("QWEN4_GRAPH")) {
    int tok = 760;
    for (int i = 0; i < 3; ++i) { int nx = -1; CHECK(dec.step(tok, i, &nx, &error)); tok = nx; }
    std::string gerr;
    const bool ok = dec.graph_probe(2, &gerr);
    std::printf("graph_probe %s%s\n", ok ? "PASS" : "FAIL", ok ? "" : (": " + gerr).c_str());
    { int nx = -1; CHECK(dec.step(tok, 3, &nx, &error)); tok = nx; }  // repopulate h2_/moe_out_ cleanly
    std::string herr;
    const bool hop = dec.hop_probe(&herr);
    std::printf("hop_probe %s%s\n", hop ? "PASS" : "FAIL", hop ? "" : (": " + herr).c_str());
    q4::free_text_arena(&arena);
    return (ok && hop) ? 0 : 1;
  }

  // Full-step capture de-risk (PR-5c-ii): fill the caches with eager steps, then capture the WHOLE GPU body
  // (embed -> PLE gather at capture time -> all 40 layers incl. the inline cross-device hop -> mixer -> head
  // -> argmax) at the next position, instantiate, replay, and check the replayed argmax equals eager. This is
  // the fixed-position case; position patching (varying pos per replay) is the next slice. QWEN4_FULLGRAPH=1.
  if (std::getenv("QWEN4_FULLGRAPH")) {
    int tok = 760;
    for (int i = 0; i < 5; ++i) { int nx = -1; CHECK(dec.step(tok, i, &nx, &error)); tok = nx; }
    std::string ferr;
    const bool full = dec.full_capture_probe(5, tok, &ferr);
    std::printf("full_capture_probe %s%s\n", full ? "PASS" : "FAIL", full ? "" : (": " + ferr).c_str());
    q4::free_text_arena(&arena);
    return full ? 0 : 1;
  }

  // Position-patch de-risk (PR-5c-ii): capture the body at cap_pos and replay the SAME graph patched to
  // rep_pos, checking the argmax matches an eager body at rep_pos. cap 5 -> rep 6 stays in one qsa_score grid
  // bucket (n_complete 1), so the launch grids agree and only the position fields are rewritten. QWEN4_PATCH=1.
  if (std::getenv("QWEN4_PATCH")) {
    std::string perr;
    const bool patch = dec.full_patch_probe(5, 6, &perr);
    std::printf("full_patch_probe %s%s\n", patch ? "PASS" : "FAIL", patch ? "" : (": " + perr).c_str());
    q4::free_text_arena(&arena);
    return patch ? 0 : 1;
  }

  // Decode-graph integration (PR-5c-ii): greedy-decode N tokens through one captured graph (patching the
  // position each step) and check the seq-hash matches pure eager, plus report the graph decode tok/s. N must
  // stay inside one qsa_score grid bucket (N <= 32). QWEN4_GRAPHSEQ=<n>.
  if (const char* gs = std::getenv("QWEN4_GRAPHSEQ")) {
    const int n = std::atoi(gs);
    std::string serr;
    const bool seq = dec.graph_decode_probe(n, &serr);
    std::printf("graph_decode_probe %s%s\n", seq ? "PASS" : "FAIL", seq ? "" : (": " + serr).c_str());
    q4::free_text_arena(&arena);
    return seq ? 0 : 1;
  }

  // PR-5e dense-quantization quality gate. Needs QWEN4_DENSE_MXFP6 (so init built the MXFP6 planes). Runs a
  // greedy prefix under BF16, records the input tokens and per-position logits, then replays the IDENTICAL
  // input sequence under MXFP6 (teacher-forced) and scores the two logit streams: per-position top-1 agreement
  // and mean KL(BF16 || MXFP6). The lm_head and q/k/v/o stay BF16, so this isolates the GDN/QSA MXFP6 effect.
  // Band: top-1 >= 88% and mean KL < 0.05 (R-20261206-01 §3.9). QWEN4_DENSE_QUALITY=<n>.
  if (const char* qq = std::getenv("QWEN4_DENSE_QUALITY")) {
    const int n = std::atoi(qq);
    if (!dec.mxfp6_ready() && !dec.mxfp8_ready()) {
      std::printf("FAIL: QWEN4_DENSE_QUALITY needs QWEN4_DENSE_MXFP6 and/or QWEN4_DENSE_MXFP8 (no planes built)\n");
      q4::free_text_arena(&arena);
      return 1;
    }
    dec.set_use_mxfp6(false);
    dec.set_use_mxfp8(false);
    dec.reset_state();
    std::vector<int> inputs;
    std::vector<std::vector<float>> la;
    int tok = 760;
    for (int i = 0; i < n; ++i) {
      int nx = -1;
      CHECK(dec.step(tok, i, &nx, &error));
      inputs.push_back(tok);
      la.push_back(dec.logits());
      tok = nx;
    }
    dec.set_use_mxfp6(true);
    dec.set_use_mxfp8(true);
    dec.reset_state();
    std::vector<std::vector<float>> lb;
    for (int i = 0; i < n; ++i) {
      int nx = -1;
      CHECK(dec.step(inputs[i], i, &nx, &error));
      lb.push_back(dec.logits());
    }
    auto argmax = [](const std::vector<float>& v) {
      int b = 0;
      for (int i = 1; i < int(v.size()); ++i) if (v[i] > v[b]) b = i;
      return b;
    };
    int agree = 0;
    double klsum = 0.0;
    for (int i = 0; i < n; ++i) {
      agree += (argmax(la[i]) == argmax(lb[i]));
      double ma = -1e30, mb = -1e30;
      for (float z : la[i]) ma = std::max(ma, double(z));
      for (float z : lb[i]) mb = std::max(mb, double(z));
      double sa = 0, sb = 0;
      for (float z : la[i]) sa += std::exp(double(z) - ma);
      for (float z : lb[i]) sb += std::exp(double(z) - mb);
      double kl = 0.0;
      for (size_t v = 0; v < la[i].size(); ++v) {
        const double pa = std::exp(double(la[i][v]) - ma) / sa;
        const double pb = std::exp(double(lb[i][v]) - mb) / sb;
        if (pa > 1e-12) kl += pa * std::log(pa / std::max(pb, 1e-30));
      }
      klsum += kl;
    }
    const double top1 = double(agree) / n, klmean = klsum / n;
    std::printf("dense MXFP6 quality vs BF16 (%d positions): top-1 agreement %.1f%% (%d/%d), mean KL %.3e\n", n,
                100.0 * top1, agree, n, klmean);
    const bool ok = top1 >= 0.88 && klmean < 0.05;
    std::printf("%s dense MXFP6 quality gate (top-1>=88%%, mean KL<0.05)\n", ok ? "PASS" : "FAIL");
    q4::free_text_arena(&arena);
    return ok ? 0 : 1;
  }

  // PR-5c-ii step_batch gate: the batched verify forward must reproduce the serial greedy sequence exactly,
  // for every width 1..nmax. For each n: run n serial greedy steps from reset recording the full sequence
  // seq[0..n] (seq[i+1] is the token the step at position i emits); reset; run ONE step_batch over
  // seq[0..n-1] at pos 0; every batched id must equal seq[i+1]. The body is looped (same code path as the
  // serial step) and the head is the batched exact-argmax (bit-exact per row), so the ids must match to the
  // last bit - the oracle that will catch divergence when the per-layer GEMVs go batched next increment.
  // Also checks a second identical step_batch reproduces the same ids (determinism). QWEN4_STEPBATCH=<nmax>.
  if (const char* sb = std::getenv("QWEN4_STEPBATCH")) {
    const int nmax = std::atoi(sb);
    if (nmax < 1 || nmax > q4::Decoder::kVerifyMax) {
      std::printf("FAIL: QWEN4_STEPBATCH needs nmax in [1, %d]\n", q4::Decoder::kVerifyMax);
      q4::free_text_arena(&arena);
      return 1;
    }
    bool all_ok = true;
    for (int n = 1; n <= nmax; ++n) {
      dec.reset_state();
      std::vector<int> seq;
      seq.reserve(n + 1);
      int tok = 760;
      for (int i = 0; i < n; ++i) {
        seq.push_back(tok);
        int nx = -1;
        CHECK(dec.step(tok, i, &nx, &error));
        tok = nx;
      }
      seq.push_back(tok);  // the token predicted at position n-1
      dec.reset_state();
      std::vector<int> batch_next(n, -1);
      CHECK(dec.step_batch(seq.data(), n, 0, batch_next.data(), &error));
      int mism = 0;
      for (int i = 0; i < n; ++i) if (batch_next[i] != seq[i + 1]) ++mism;
      std::vector<int> again(n, -1);
      dec.reset_state();
      CHECK(dec.step_batch(seq.data(), n, 0, again.data(), &error));
      const bool det = (again == batch_next);
      const bool ok = (mism == 0) && det;
      all_ok = all_ok && ok;
      std::printf("%s step_batch n=%d: %d/%d ids match serial greedy; determinism %s\n",
                  ok ? "PASS" : "FAIL", n, n - mism, n, det ? "ok" : "FAIL");
    }
    std::printf("%s step_batch verify-width gate (batched == n serial greedy, n=1..%d)\n",
                all_ok ? "PASS" : "FAIL", nmax);
    q4::free_text_arena(&arena);
    return all_ok ? 0 : 1;
  }

  // PR-5c-ii SpecLoop gate: speculative decode must be LOSSLESS - the drafted+verified+accepted sequence
  // equals the pure greedy sequence token-for-token (the verify is exact, so every accepted draft IS a greedy
  // token and the emitted correction IS the greedy next). The tg ratio is informational (a context-lookup
  // drafter only pays on repetitive content; general speed comes with the MTP drafter). Needs
  // QWEN4_LM_JMEANS=1 (step_batch). QWEN4_SPEC=<n>.
  if (const char* sp = std::getenv("QWEN4_SPEC")) {
    const int n = std::atoi(sp);
    if (!dec.lm_jmeans_ready()) {
      std::printf("FAIL: QWEN4_SPEC needs QWEN4_LM_JMEANS=1 (step_batch requires the exact head)\n");
      q4::free_text_arena(&arena);
      return 1;
    }
    dec.reset_state();
    std::vector<int> greedy;
    int tok = 760;
    greedy.push_back(tok);
    const auto g0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) { int nx = -1; CHECK(dec.step(tok, i, &nx, &error)); greedy.push_back(nx); tok = nx; }
    const auto g1 = std::chrono::steady_clock::now();
    dec.reset_state();
    std::vector<int> spec;
    const auto s0 = std::chrono::steady_clock::now();
    CHECK(dec.spec_generate(760, n, &spec, &error));
    const auto s1 = std::chrono::steady_clock::now();
    const bool lossless = (spec == greedy);
    const double g_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
    const double s_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    std::printf("%s SpecLoop losslessness: spec == greedy over %d tokens\n", lossless ? "PASS" : "FAIL", n);
    if (!lossless) {
      for (int i = 0; i <= n; ++i) {
        const int a = i < static_cast<int>(spec.size()) ? spec[i] : -1;
        if (a != greedy[i]) { std::printf("  first diff at %d: spec %d greedy %d\n", i, a, greedy[i]); break; }
      }
    }
    std::printf("  greedy %.1f ms (%.2f tok/s); spec %.1f ms (%.2f tok/s), %.2fx\n",
                g_ms, n * 1000.0 / g_ms, s_ms, n * 1000.0 / s_ms, g_ms / s_ms);
    q4::free_text_arena(&arena);
    return lossless ? 0 : 1;
  }

  // tg bench (PR-5c-ii): time N eager decode steps on a fresh sequence. Warm up 16 steps first so the
  // pos-0 PLE host-gather page faults and the CUDA context are outside the measurement. QWEN4_TG=<n>.
  if (const char* tg = std::getenv("QWEN4_TG")) {
    const int n = std::atoi(tg);
    // QWEN4_DENSE_MXFP6/8=1 time the quantized decode path (the seq-hash then differs from BF16 by design - the
    // quality gate, not this hash, is the correctness check for the quantized path).
    if (std::getenv("QWEN4_DENSE_MXFP6")) dec.set_use_mxfp6(true);
    if (std::getenv("QWEN4_DENSE_MXFP8")) dec.set_use_mxfp8(true);
    int tok = 760;
    for (int i = 0; i < 16 && i < n; ++i) { int nx = -1; CHECK(dec.step(tok, i, &nx, &error)); tok = nx; }
    dec.reset_state();
    tok = 760;
    unsigned long long h = 1469598103934665603ull;  // FNV-1a over the greedy sequence
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) { int nx = -1; CHECK(dec.step(tok, i, &nx, &error)); tok = nx; h = (h ^ (unsigned)tok) * 1099511628211ull; }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("tg: %d steps, %.1f ms, %.2f tok/s, %.3f ms/token, seq-hash %016llx\n", n, ms, n * 1000.0 / ms, ms / n, h);
    q4::free_text_arena(&arena);
    return 0;
  }

  const bool skip_det = std::getenv("QWEN4_SKIP_DETERMINISM") != nullptr;

  // The cross-engine anchor from basalt (tools/qwen4/anchor_basalt.sh). Basalt rounds the dense
  // trunk to Q8_0 and re-rounds the PLE table, so exact 24/24 agreement is NOT the criterion -
  // this is the test_lfm3_ids convention: the first min(8, n) ids must agree (same numerical
  // basin), and the first divergence, if any, prints the anchor's rank and margin for triage.
  // It runs on the single fresh Decoder, before the determinism pass creates a second one.
  if (const char* anchor_path = std::getenv("QWEN4_ANCHOR"); anchor_path && *anchor_path) {
    std::FILE* f = std::fopen(anchor_path, "r");
    CHECK(f != nullptr);
    char line[65536];
    std::string text;
    while (std::fgets(line, sizeof line, f)) text += line;
    std::fclose(f);
    auto parse_array = [&text](const char* key) {
      std::vector<int> v;
      const auto p = text.find(key);
      if (p == std::string::npos) return v;
      const auto l = text.find('[', p);
      const auto r = text.find(']', l);
      for (std::size_t i = l + 1; i < r && i < text.size();) {
        while (i < r && (text[i] < '0' || text[i] > '9' && text[i] != '-')) ++i;
        if (i >= r) break;
        bool neg = text[i] == '-';
        if (neg) ++i;
        int n = 0;
        while (i < r && text[i] >= '0' && text[i] <= '9') n = n * 10 + (text[i++] - '0');
        v.push_back(neg ? -n : n);
      }
      return v;
    };
    const std::vector<int> prompt = parse_array("\"prompt_tokens\"");
    const std::vector<int> expect = parse_array("\"completion_tokens\"");
    CHECK(prompt.size() >= 2 && !expect.empty());
    const int agree_min = std::min<int>(8, static_cast<int>(expect.size()));
    dec.reset_state();
    int tok = prompt[0];
    for (std::size_t i = 1; i < prompt.size(); ++i) {
      int next = -1;
      if (!dec.step(tok, static_cast<int>(i - 1), &next, &error)) {
        std::fprintf(stderr, "anchor prompt step %zu failed: %s\n", i, error.c_str());
        return 1;
      }
      tok = prompt[i];
    }
    int first_diverge = -1;
    for (std::size_t n = 0; n < expect.size(); ++n) {
      int next = -1;
      if (!dec.step(tok, static_cast<int>(prompt.size()) - 1 + static_cast<int>(n), &next, &error)) {
        std::fprintf(stderr, "anchor gen step %zu failed: %s\n", n, error.c_str());
        return 1;
      }
      if (next != expect[n] && first_diverge < 0) {
        first_diverge = static_cast<int>(n);
        // Triage: where does the anchor's pick sit in our logits, and by what margin.
        const auto& lg = dec.logits();
        const double want = lg[expect[n]];
        double best = lg[0];
        int rank = 0;
        for (const float v : lg) {
          if (v > want) ++rank;
          best = std::max(best, static_cast<double>(v));
        }
        std::printf("divergence at gen[%zu]: engine %d vs anchor %d (our rank %d, top margin %.4f)\n",
                    n, next, expect[n], rank, best - want);
      }
      tok = next;
    }
    CHECK(first_diverge < 0 || first_diverge >= agree_min);
    std::printf("PASS ids anchor vs basalt: %d/%zu agree (threshold %d)\n",
                first_diverge < 0 ? static_cast<int>(expect.size()) : first_diverge, expect.size(),
                agree_min);
  } else {
    std::printf("note: QWEN4_ANCHOR unset - cross-engine ids anchor not exercised\n");
  }

  // Determinism: three passes over the same 24 greedy steps from reset - two on this Decoder, one
  // on a fresh second one over the same arena - must produce bit-identical ids.
  std::vector<int> pass_a, pass_b, pass_c;
  for (int pass = 0; skip_det ? false : pass < 3; ++pass) {
    std::unique_ptr<q4::Decoder> fresh;
    if (pass == 2) {
      fresh = std::make_unique<q4::Decoder>();
      CHECK(fresh->init(arena, kMaxPos, &error));
    }
    q4::Decoder& d = fresh ? *fresh : dec;
    d.reset_state();
    int tok = 248044;  // eos/bos token id starts the sequence
    std::vector<int> ids;
    for (int pos = 0; pos < 24; ++pos) {
      int next = -1;
      if (!d.step(tok, pos, &next, &error)) {
        std::fprintf(stderr, "step %d failed: %s\n", pos, error.c_str());
        return 1;
      }
      CHECK(next >= 0 && next < q4::VOCAB);
      const auto& logits = d.logits();
      double worst = 0.0;
      int distinct = 0;
      float prev = logits[0];
      for (std::size_t i = 0; i < logits.size(); ++i) {
        CHECK(std::isfinite(logits[i]));
        worst = std::max(worst, std::fabs(double(logits[i])));
        if (i && logits[i] != prev) ++distinct;
        prev = logits[i];
      }
      CHECK(worst < 1e6);                                    // no explosion
      CHECK(distinct > q4::VOCAB / 4);                       // not a constant vector
      ids.push_back(next);
      tok = next;
    }
    (pass == 0 ? pass_a : pass == 1 ? pass_b : pass_c) = ids;
    std::printf("PASS greedy pass %d: ids", pass);
    for (const int id : ids) std::printf(" %d", id);
    std::printf("\n");
  }
  if (!skip_det) {
    CHECK(pass_a == pass_c);  // fresh decoder, same arena: must reproduce pass 0
    std::printf("PASS fresh-decoder reproducibility\n");
    CHECK(pass_a == pass_b);
    std::printf("PASS determinism: three passes agree on all 24 ids\n");
  }
  std::printf("ALL PASS\n");
  q4::free_text_arena(&arena);
  return 0;
}
