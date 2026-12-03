// Phase 4-A gate for the qwen38 MTP drafter (plan 20261127_qwen38-27b-handoff.md §7): run the eager
// greedy anchor, chain-draft continuations of the REAL token sequence at every position, and measure
// per-depth acceptance alpha against the tokens greedy actually produced. This is the module gate —
// proposals valid, alpha sane (llama.cpp's serving entry reports 0.77 for this checkpoint), chain
// timing recorded. The ids-unchanged gate lives with the accept loop (Phase 4-C).
//
// Skip-clean without two sm_120 cards or without QWEN38_SNAPSHOT. Set CUDA_MODULE_LOADING=EAGER at
// entry like every binary whose streams carry spin exchange rounds (lesson L-20261128, the drafter's
// rounds included).
#include "common/test_util.h"

#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/mtp.h"
#include "arch/qwen38/model/uploader.h"
#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace qwen = oblinfer::arch::qwen38;
using S = oblinfer::arch::qwen38::Qwen38Shape;

namespace {

bool have_two_cards() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return false;
  for (int i = 0; i < 2; ++i) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, i) != cudaSuccess) return false;
    if (p.major != 12) return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  if (!have_two_cards()) {
    std::printf("skip: needs two sm_120 cards\n");
    return 0;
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
    return 0;
  }

  const int gen = [] {
    const char* e = std::getenv("QWEN38_MTP_GEN");
    return e ? std::atoi(e) : 64;
  }();
  const int chain = [] {
    const char* e = std::getenv("QWEN38_MTP_CHAIN");
    return e ? std::atoi(e) : 4;
  }();
  // Fake depth like the bench: all passes run at positions P0+i against the zero-filled planes
  // (a q8 zero row decodes to zeros: uniform softmax, honest depth cost, no real prefill).
  // depth = 0 keeps the real prompt path exactly as gated.
  const int depth = [] {
    const char* e = std::getenv("QWEN38_MTP_DEPTH");
    return e ? std::atoi(e) : 0;
  }();

  std::printf("INFO snapshot: %s (gen %d, chain %d)\n", snapshot, gen, chain);
  oblinfer::SafetensorsModel model{std::filesystem::path(snapshot)};
  qwen::TextArena arena;
  std::string error;
  if (!qwen::upload_text_model(snapshot, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }

  std::vector<int> prompt = {1879, 314, 3377, 13, 271, 71093, 3237, 198};
  if (depth) prompt = {198};  // seed token consumed at depth-1; every array index stays step-based
  const int P0 = depth ? depth - 1 : 0;  // position of step index 0
  const int max_pos = P0 + int(prompt.size()) + gen + 8;
  bool ok = true;
  std::vector<int> fed;                        // every token consumed, in position order
  std::vector<int> mnext;                      // the model's own next-id at each position
  std::vector<float*> stash(2, nullptr);       // per-span residual RING, 64 rows (live window only)
  auto srow = [](int pos) { return (pos < 0 ? pos + 64 : pos) % 64; };
  {
    qwen::Decoder dec;
    if (!dec.init(arena, max_pos, &error)) {
      std::printf("FAIL decoder init: %s\n", error.c_str());
      return 1;
    }
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(d == 0 ? arena.spans[0].cuda_device : arena.spans[1].cuda_device);
      if (cudaMalloc((void**)&stash[d], std::size_t(64) * S::HIDDEN * 4) != cudaSuccess) {
        std::printf("FAIL stash alloc\n");
        return 1;
      }
    }

    // Greedy anchor run; stash the trunk residual of every position for the chain inputs.
    // mnext[i] = the MODEL's own argmax after consuming position i — the only valid teacher-forcing
    // truth: inside the prompt fed[i+1] is a forced token the model never chose (measured: the
    // faithful batched verify disagrees with it on exactly those rows).
    fed.reserve(prompt.size() + std::size_t(gen));
    mnext.reserve(prompt.size() + std::size_t(gen));
    int tok = prompt[0];
    for (int i = 0; std::size_t(i) < prompt.size() + std::size_t(gen); ++i) {
      int next = -1;
      if (!dec.step(tok, P0 + i, &next, &error)) {
        std::printf("FAIL step %d: %s\n", i, error.c_str());
        return 1;
      }
      fed.push_back(tok);
      mnext.push_back(next);
      for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d == 0 ? arena.spans[0].cuda_device : arena.spans[1].cuda_device);
        cudaMemcpyAsync(stash[d] + std::size_t(srow(P0 + i)) * S::HIDDEN, dec.step_residual(d), std::size_t(S::HIDDEN) * 4,
                        cudaMemcpyDeviceToDevice, dec.graph_stream(d));
      }
      if (std::size_t(i) + 1 < prompt.size()) tok = prompt[std::size_t(i) + 1];
      else tok = next;
      if (next < 0 || next >= qwen::VOCAB) {
        std::printf("FAIL greedy id out of range at %d: %d\n", i, next);
        return 1;
      }
    }
    cudaDeviceSynchronize();
    std::printf("INFO greedy ids:");
    for (std::size_t i = prompt.size(); i < fed.size(); ++i) std::printf(" %d", fed[i]);
    std::printf("\n");

    qwen::MtpDrafter drafter;
    std::printf("INFO drafter init begin\n");
    std::fflush(stdout);
    if (!drafter.init(dec, max_pos, &error)) {
      std::printf("FAIL drafter init: %s\n", error.c_str());
      return 1;
    }
    std::printf("INFO drafter init ok\n");
    std::fflush(stdout);

    // Chain-draft the real continuation at every position with n >= chain where the future exists.
    std::vector<int> hits(std::size_t(chain), 0);
    int samples = 0;
    std::vector<int> out(std::size_t(chain), -1);
    const int first = int(prompt.size());
    const int last = int(fed.size()) - chain;
    if (last <= first) {
      std::printf("FAIL: not enough generated tokens to sample chains\n");
      return 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int q = first; q <= last; ++q) {
      if (q <= first + 1) {
        std::printf("INFO chain q=%d begin\n", q);
        std::fflush(stdout);
      }
      std::vector<int> tokens(fed.begin() + q, fed.begin() + q + chain);
      std::vector<const float*> hidden0 = {stash[0] + std::size_t(srow(P0 + q)) * S::HIDDEN,
                                           stash[1] + std::size_t(srow(P0 + q)) * S::HIDDEN};
      if (!drafter.draft_chain(tokens.data(), hidden0.data(), chain, P0 + q, out.data(), &error)) {
        std::printf("FAIL draft_chain at %d: %s\n", q, error.c_str());
        return 1;
      }
      for (int i = 0; i < chain; ++i) {
        const int truth = fed[std::size_t(q + i + 1)];
        if (out[i] < 0 || out[i] >= qwen::VOCAB) {
          std::printf("FAIL draft id out of range at %d+%d: %d\n", q, i, out[i]);
          return 1;
        }
        if (out[i] == truth) ++hits[std::size_t(i)];
      }
      ++samples;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double per_chain = samples ? ms / samples : 0.0;

    std::printf("INFO chains: %d samples of n=%d, %.2f ms per chain\n", samples, chain, per_chain);
    double e_spec = 1.0, prod = 1.0;
    for (int i = 0; i < chain; ++i) {
      const double a = double(hits[std::size_t(i)]) / samples;
      std::printf("  alpha[%d] = %.3f (%d/%d)\n", i + 1, a, hits[std::size_t(i)], samples);
      prod *= a;
      e_spec += prod;  // expected tokens per verify = 1 + a1 + a1a2 + ...
    }
    std::printf("INFO expected tokens per speculative step E(n=%d) = %.2f\n", chain, e_spec);
    // The half-acceptance gate is stated for coherent text; the fake-fill depth path feeds a uniform-softmax
    // context by design (test header), so its alpha measures the filler. Under QWEN38_MTP_DEPTH the ids gates
    // below are the load-bearing ones; the alpha bar keeps its full force on the real-prompt path.
    if (depth) {
      std::printf("INFO alpha gate not asserted: fake-fill regime, coherent-text precondition absent\n");
    } else {
      ok &= hits[0] * 2 >= samples;  // first-draft acceptance at least half on coherent text
    }
    cudaDeviceSynchronize();
  }

  // ---- Phase 4-B gate: the batched verify step, teacher-forced over the same sequence. A fresh
  // decoder on the same arena replays fed[0..] in windows of `chain` rows through step_batch; every
  // row's next id must equal what greedy produced at that position. This is the ids-unchanged gate
  // for the verify pass before any acceptance logic runs on top of it.
  {
    qwen::Decoder dec;
    if (!dec.init(arena, max_pos, &error)) {
      std::printf("FAIL verify decoder init: %s\n", error.c_str());
      return 1;
    }
    std::vector<int> next(std::size_t(chain), -1);
    int mismatches = 0, rows = 0;
    const auto t1 = std::chrono::steady_clock::now();
    int chunks = 0;
    for (int p = 0; std::size_t(p + chain) <= fed.size(); p += chain) {
      if (!dec.step_batch(fed.data() + p, chain, P0 + p, next.data(), &error)) {
        std::printf("FAIL step_batch at pos %d: %s\n", p, error.c_str());
        return 1;
      }
      for (int j = 0; j < chain; ++j) {
        const int truth = mnext[std::size_t(p + j)];
        ++rows;
        if (next[j] != truth) {
          ++mismatches;
          if (mismatches <= 4)
            std::printf("  flip pos %d row %d: batch %d vs greedy %d\n", p, j, next[j], truth);
        }
      }
      ++chunks;
      if (chunks == 1) std::printf("INFO verify chunk 1 ok (n=%d)\n", chain);
    }
    const double vms = chunks
                           ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1)
                                         .count() /
                                 chunks
                           : 0.0;
    std::printf("INFO verify: %d chunks of n=%d, %.2f ms per batched step, %d/%d row flips\n", chunks,
                chain, vms, mismatches, rows);
    if (mismatches == 0) {
      std::printf("PASS step_batch reproduces every greedy id (teacher-forced)\n");
    } else {
      std::printf("FAIL step_batch flipped %d of %d rows\n", mismatches, rows);
      ok = false;
    }
    cudaDeviceSynchronize();
  }

  // ---- Phase 4-C gate: the full speculative loop, end to end. Prompt via step(), then rounds of
  // [self-fed candidate drafts, checkpoint, batched verify, longest-prefix commit].
  // Gate: the committed token stream equals the greedy run's exactly, ids in order, until the same
  // count. Speed is reported, not gated — that's the optimization pass (staged ring, k tuning).
  {
    const int k = chain;
    qwen::Decoder dec;
    if (!dec.init(arena, max_pos, &error)) {
      std::printf("FAIL spec decoder init: %s\n", error.c_str());
      return 1;
    }
    qwen::MtpDrafter dr;
    if (!dr.init(dec, max_pos, &error)) {
      std::printf("FAIL spec drafter init: %s\n", error.c_str());
      return 1;
    }
    // Prompt prologue: single steps, staging the trunk residual at the last prompt position.
    int p = P0;
    int t = prompt[0];
    std::vector<int> spec;  // tokens the spec loop consumes at generation positions
    for (; p < P0 + int(prompt.size()) - 1; ++p) {
      int nx = -1;
      if (!dec.step(t, p, &nx, &error)) {
        std::printf("FAIL spec prompt step: %s\n", error.c_str());
        return 1;
      }
      t = prompt[std::size_t(p - P0) + 1];
    }
    {
      int nx = -1;
      if (!dec.step(t, p, &nx, &error)) {
        std::printf("FAIL spec prompt end: %s\n", error.c_str());
        return 1;
      }
      t = nx;  // first generated token, to consume at position p+1
      ++p;
    }
    cudaDeviceSynchronize();
    // h = trunk residual after the last consumed prompt token: stash row p-1 (the loop staged
    // residual-after-position-i into row i, and the prologue just consumed position p-1).
    std::vector<const float*> h = {stash[0] + std::size_t(srow(p - 1)) * S::HIDDEN,
                                   stash[1] + std::size_t(srow(p - 1)) * S::HIDDEN};
    // Bootstrap the h' chain: the live pairing that measured alpha[2]=0.869 is (token, MTP's own h'
    // from the predecessor's row) — trunk residuals do not substitute (R0 diagnostic: 318 vs truth
    // 1822). Run one throwaway draft at the last prompt pair so round 0 starts on an h' row.
    {
      int warm = -1;
      const int ptok = prompt[prompt.size() - 1];
      if (!dr.draft_chain(&ptok, h.data(), 1, p - 1, &warm, &error)) {
        std::printf("FAIL spec warm draft: %s\n", error.c_str());
        return 1;
      }
      h = {dr.chain_hidden(0), dr.chain_hidden(1)};
    }
    int rounds = 0;
    int d1n = 0, d1hit = 0, prev_a = 0;
    const auto t2 = std::chrono::steady_clock::now();
    while (std::size_t(spec.size()) < std::size_t(gen)) {
      // Drafter-plane rollback base: the self-fed drafts below write drafter rows p..p+w-2, so this
      // snapshot (k rows) must precede the first of them.
      dr.snapshot_rows(p, k);
      // Candidates: the committed token t at position p, then (k-1) self-fed drafts. Positions run
      // p, p+1, ... for the consumed tokens (t, c1, c2...): c_j is produced at row position p+j-1,
      // reading the pair (candidate, hidden-after-its-predecessor) that draft's own h' buffer feeds.
      std::vector<int> W = {t};
      std::vector<const float*> hid = h;
      for (int j = 1; j < k && std::size_t(spec.size()) + std::size_t(j) < std::size_t(gen) + 1; ++j) {
        int one = -1;
        const int tok_in = W.back();  // the chain continues from the LATEST candidate, not the head
        if (!dr.draft_chain(&tok_in, hid.data(), 1, p + j - 1, &one, &error)) {
          std::printf("FAIL spec draft at round %d: %s\n", rounds, error.c_str());
          return 1;
        }
        W.push_back(one);
        hid = {dr.chain_hidden(0), dr.chain_hidden(1)};
      }
      const int w = int(W.size());
      if (w > 1 && std::size_t(p - P0 + 1) < fed.size()) {  // first-candidate live hit vs truth
        ++d1n;
        d1hit += (W[1] == fed[std::size_t(p - P0 + 1)]);
      }
      // The window is complete: W[j>0] came from the self-fed draft at row p+j-1, and the accept
      // logic below reads only W and the trunk verify. A full-window draft over W would recompute
      // those rows for proposals nothing reads (one head pass + w MTP rows); it was also the only
      // writer of drafter KV row p+w-1, so that row now stays at the init zeros.
      // k=6 rounds can reject at depths past the snapshot window (a >= kSnapWin); only those need
      // the pre-verify checkpoint. k <= 5 never leaves the window.
      const bool ckpt_needed = w > 5;
      if (ckpt_needed) {
        if (!dec.ensure_checkpoint(&error)) {
          std::printf("FAIL checkpoint: %s\n", error.c_str());
          return 1;
        }
        dec.checkpoint_gdn();
      }
      std::vector<int> m(std::size_t(w), -1);
      if (!dec.step_batch(W.data(), w, p, m.data(), &error)) {
        std::printf("FAIL spec verify: %s\n", error.c_str());
        return 1;
      }
      // Longest accepted prefix: W[j+1] == m[j] while it holds.
      int a = 0;
      while (a + 1 < w && W[std::size_t(a + 1)] == m[std::size_t(a)]) ++a;
      if (rounds < 5) {  // one-run diagnostic for the E-collapse: candidate vs truth vs verify
        std::printf("  R%d p=%d W:", rounds, p);
        for (int j = 0; j < w; ++j) std::printf(" %d", W[std::size_t(j)]);
        std::printf(" | truth:");
        for (int j = 1; j < w + 1 && std::size_t(p + j) < fed.size(); ++j)
          std::printf(" %d", fed[std::size_t(p + j)]);
        std::printf(" | m:");
        for (int j = 0; j < w; ++j) std::printf(" %d", m[std::size_t(j)]);
        std::printf(" -> accept %d (seed a_prev=%d)\n", a, prev_a);
        std::fflush(stdout);
      }
      for (int j = 0; j <= a && std::size_t(spec.size()) < std::size_t(gen); ++j) {
        spec.push_back(W[std::size_t(j)]);
      }
      // Roll the state back to just after the last accepted row using the scan's per-row snapshots
      // (4-D): no checkpoint, no replay. Row a's verify output is already the correctly-conditioned
      // model next — rows 0..a ran on the accepted prefix.
      if (a + 1 < w) {
        dr.restore_rows(p, w);   // drop rejected drafter-cache rows from later causal windows
        if (!dec.restore_gdn_row(a)) {  // outside the window (k=6 deep reject): replay fallback
          dec.restore_gdn();
          std::vector<int> sub(W.begin(), W.begin() + a + 1);
          std::vector<int> msub(std::size_t(a + 1), -1);
          if (!dec.step_batch(sub.data(), a + 1, p, msub.data(), &error)) {
            std::printf("FAIL spec replay: %s\n", error.c_str());
            return 1;
          }
          m[a] = msub[std::size_t(a)];
        }
      }
      // Next round: token = model's own next at the last accepted row; seed = THAT row's TRUNK
      // residual (batch row a, staged to a stash slot): h'-from-h' seeding compounds drift across
      // rounds (spec5/6: only the first trunk-hopped round hits, live draft1 = 1/60), while the
      // harness that measured 0.836-0.869 roots every chain in trunk hidden. Replay above has
      // already re-written batch rows to the accepted prefix, so row a is valid in both paths.
      t = m[std::size_t(a)];
      prev_a = a;
      const int newp = p + a + 1;
      for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d == 0 ? arena.spans[0].cuda_device : arena.spans[1].cuda_device);
        cudaMemcpyAsync(stash[d] + std::size_t(srow(newp)) * S::HIDDEN,
                        dec.batch_hidden(d) + std::size_t(a) * S::HIDDEN, std::size_t(S::HIDDEN) * 4,
                        cudaMemcpyDeviceToDevice, dec.graph_stream(d));
      }
      cudaDeviceSynchronize();
      h = {stash[0] + std::size_t(srow(newp)) * S::HIDDEN, stash[1] + std::size_t(srow(newp)) * S::HIDDEN};
      p = newp;
      ++rounds;
      if (std::size_t(p) >= std::size_t(max_pos) - std::size_t(k)) break;
    }
    const double sms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
    // Ground truth: the greedy pass consumed fed[8 .. 8+gen-1] at the generation positions.
    int bad = 0;
    for (std::size_t i = 0; i < spec.size() && i < std::size_t(gen); ++i) {
      if (spec[i] != fed[prompt.size() + i]) {
        if (bad < 4) std::printf("  spec diverges at %zu: %d vs %d\n", i, spec[i], fed[prompt.size() + i]);
        ++bad;
      }
    }
    std::printf("INFO spec: %zu tokens in %d rounds, %.2f tok/s (%.1f ms/token)\n", spec.size(),
                rounds, spec.size() / (sms / 1000.0), rounds ? sms / spec.size() : 0.0);
    std::printf("INFO live draft1 hit rate: %d/%d\n", d1hit, d1n);
    if (bad == 0 && spec.size() == std::size_t(gen)) {
      std::printf("PASS speculative stream identical to greedy (%zu tokens)\n", spec.size());
    } else {
      std::printf("FAIL speculative stream: %d mismatches, %zu/%d tokens\n", bad, spec.size(), gen);
      ok = false;
    }
  }
  for (int d = 0; d < 2; ++d) cudaFree(stash[d]);
  qwen::free_text_arena(&arena);
  std::printf(ok ? "ALL PASS\n" : "FAILURES\n");
  return ok ? 0 : 1;
}
