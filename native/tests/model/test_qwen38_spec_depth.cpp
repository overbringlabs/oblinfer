// Phase 5 P2: honest speculative decode at real depth.
//
// The prompt is a saved session transcript (the corpus builder's ids file — real instructions and real
// model answers, e.g. the Elixir KV-store session), ingested through prefill() + the P1 drafter fill in
// one pass; then the 4-D spec loop runs for QWEN38_MTP_GEN tokens — the same loop the mtp test gates at
// 1k: self-fed draft chain, trunk-rooted seeds, step_batch verify (mma/four/pair ladder inside), row
// rollback via snapshot/restore. A second sequential decoder prefills the same ids and continues
// greedily: the streams must be IDENTICAL token for token — the ids-unchanged invariant at depth — and
// the spec tok/s is the number the parity claim carries against llama.cpp's 79-82 on the same ids file.
//
//   QWEN38_MTP_IDS   ids file (int32 LE, from model_qwen38_corpus)
//   QWEN38_MTP_GEN   generation length (default 64)
//   QWEN38_MTP_CHAIN draft window k (default 4)
//
// Memory: the two passes run sequentially — two live decoders at 131k ctx do not fit one 16 GB card.
#include "common/test_util.h"

#include "arch/qwen38/model/collective.h"
#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/mtp.h"
#include "arch/qwen38/model/uploader.h"
#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::test;

namespace qwen = oblinfer::arch::qwen38;
using S = qwen::Qwen38Shape;

namespace {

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

}  // namespace

int main(int argc, char** argv) {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  if (!have_two_cards()) {
    std::printf("skip: needs two sm_120 cards\n");
    return kSkip;
  }
  const char* ids_path = std::getenv("QWEN38_MTP_IDS");
  if (argc > 1) ids_path = argv[1];
  if (!ids_path) {
    std::printf("skip: set QWEN38_MTP_IDS (session ids file)\n");
    return kSkip;
  }
  std::vector<int> ids;
  {
    FILE* f = std::fopen(ids_path, "rb");
    if (!f) {
      std::printf("FAIL ids file unreadable: %s\n", ids_path);
      return 1;
    }
    std::fseek(f, 0, SEEK_END);
    const long bytes = std::ftell(f);
    std::rewind(f);
    ids.resize(std::size_t(bytes) / sizeof(int));
    if (ids.size() < 64 || std::fread(ids.data(), 4, ids.size(), f) != ids.size()) {
      std::printf("FAIL ids file too short or unreadable\n");
      return 1;
    }
    std::fclose(f);
  }
  int gen = 64, chain = 4;
  if (const char* e = std::getenv("QWEN38_MTP_GEN")) gen = std::atoi(e);
  if (const char* e = std::getenv("QWEN38_MTP_CHAIN")) chain = std::atoi(e);
  const int L = int(ids.size());
  const int max_pos = L + gen + 16;
  const char* snapshot = std::getenv("QWEN38_SNAPSHOT");
  std::string fallback;
  if (!snapshot) {
    fallback = std::string("/DATA/llm/huggingface/hub/models--RadixArk--DaisyRose-27B-NVFP4/snapshots/"
                           "d7a485994f1cc0c756efb9f157a9842b2df703fc");
    if (std::filesystem::exists(fallback)) snapshot = fallback.c_str();
  }
  if (!snapshot) {
    std::printf("skip: set QWEN38_SNAPSHOT\n");
    return kSkip;
  }
  std::printf("INFO spec-depth: ids=%d gen=%d chain=%d file=%s\n", L, gen, chain, ids_path);
  std::fflush(stdout);

  qwen::TextArena arena;
  std::string error;
  if (!qwen::upload_text_model(snapshot, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }

  std::vector<int> specStream;  // element i = token at position L+i
  double spec_s = 0.0;
  int spec_rounds = 0, e_hits = 0;
  int acc_att[8] = {0}, acc_hit[8] = {0};  // R8 per-depth acceptance tally
  std::vector<int> greedy;
  double greedy_s = 0.0;
  const bool samepass = std::getenv("QWEN38_MTP_SAMEPASS") != nullptr;
  // QWEN38_MTP_NORESTORE=1: the spec loop's forced per-round checkpoint_gdn() would clobber the
  // samepass boundary snapshot (the comment at the boundary checkpoint relies on k<=4 never calling
  // it — measured 2026-12-01: greedy resumed at the last round's state, corrupt idx1). In norestore
  // mode the greedy arm therefore runs FIRST, on the pristine post-prefill state, and the boundary
  // checkpoint — still intact — restores before the spec loop. Default path ordering is unchanged.
  const bool norestore = std::getenv("QWEN38_MTP_NORESTORE") != nullptr;
  // QWEN38_SPEC_BITS=1: memcmp the spec stash-row (verify window row a output) against the plain
  // step chain's residual at the SAME generation position, every step. The depth-regime unify probe
  // proved pair n=1 == pair n=4 rows bitwise on fed-forward file continuations (0/44); the flip runs
  // on model-GENERATED continuations — this closes that gap and localizes the first bit divergence.
  const bool spec_bits = std::getenv("QWEN38_SPEC_BITS") != nullptr;
  // QWEN38_SPEC_MARGINS=1: top-1 minus top-2 logit gap at every verify row and every plain step,
  // keyed by generated position. Turns "tie luck vs real error" into measured numbers: if the gap at
  // a diverge position is at the ~1e-4 family-delta class, the identity gate is luck-bounded there;
  // if it is order-1, the row answer is genuinely wrong and the hunt escalates.
  const bool margins_on = std::getenv("QWEN38_SPEC_MARGINS") != nullptr;
  std::vector<float> specM, plainM;  // indexed (pos - L)
  auto half_top2 = [](const float* p, int n, float& m1, float& m2) {
    m1 = -std::numeric_limits<float>::infinity();
    m2 = m1;
    for (int i = 0; i < n; ++i) {
      const float v = p[i];
      if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) { m2 = v; }
    }
  };
  std::vector<float> lg0, lg1;  // host scratch for the margin scan (2 x VOCAB/2 floats)
  auto merge_gap = [&](const float* c0, const float* c1) {
    // global top-2 of a split vocab always lies within each half's local top-2; the buffers are
    // DEVICE pointers (the earlier in-place scan segfaulted), copy first.
    const int half = qwen::VOCAB / 2;
    if (lg0.size() < std::size_t(half)) { lg0.resize(std::size_t(half)); lg1.resize(std::size_t(half)); }
    cudaMemcpy(lg0.data(), c0, std::size_t(half) * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(lg1.data(), c1, std::size_t(half) * 4, cudaMemcpyDeviceToHost);
    float a1, a2, b1, b2;
    half_top2(lg0.data(), half, a1, a2);
    half_top2(lg1.data(), half, b1, b2);
    const float cand[4] = {a1, a2, b1, b2};
    float m1 = -std::numeric_limits<float>::infinity(), m2 = m1;
    for (const float v : cand) {
      if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) { m2 = v; }
    }
    return m1 - m2;
  };
  std::vector<std::vector<float>> specH, plainH;  // indexed by (gen-pos - L): input state of that slot
  std::vector<char> specFilled;
  if (spec_bits) {
    specH.assign(std::size_t(gen + 3), std::vector<float>(std::size_t(S::HIDDEN), 0.0f));
    plainH.assign(std::size_t(gen + 3), std::vector<float>(std::size_t(S::HIDDEN), 0.0f));
    specFilled.assign(std::size_t(gen + 3), 0);
  }
  if (margins_on) {
    specM.assign(std::size_t(gen + 3), std::numeric_limits<float>::quiet_NaN());
    plainM.assign(std::size_t(gen + 3), std::numeric_limits<float>::quiet_NaN());
  }
  {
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
    int seed = -1;
    const auto tp = std::chrono::steady_clock::now();
    if (!dec.prefill(ids.data(), L, 0, &seed, &dr, &error)) {
      std::printf("FAIL spec prefill: %s\n", error.c_str());
      return 1;
    }
    std::printf("INFO spec prefill+fill: %d ids in %.1f s\n", L,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count());
    std::fflush(stdout);

    // SAMEPASS mode: one decoder, one prefill. Snapshot GDN at the state boundary, run the spec loop,
    // restore, then greedy the same tokens in-process. The loop's own row-snapshot fast path never
    // calls checkpoint_gdn() for k <= 4 (w > 5 only), so the boundary snapshot survives intact. If the
    // restore mechanism collided with the loop, the identity check fails — self-validating.
    if (samepass) {
      // checkpoint_gdn writes into the ring ensure_checkpoint lazily allocates — the loop's w>5 path
      // calls it; the boundary snapshot needs it too, and StepError must not escape the test.
      if (!dec.ensure_checkpoint(&error)) {
        std::printf("FAIL samepass ensure_checkpoint: %s\n", error.c_str());
        return 1;
      }
      dec.checkpoint_gdn();
    }
    // The samepass greedy arm, shared by both arm orderings (norestore runs it BEFORE the spec loop,
    // because the loop's forced checkpointing clobbers this boundary snapshot).
    auto run_greedy_arm = [&](int gseed) {
      greedy.push_back(gseed);
      int gtok = gseed;
      const auto t1 = std::chrono::steady_clock::now();
      for (int i = 0; i < gen; ++i) {
        int next = -1;
        if (!dec.step(gtok, L + i + 1, &next, &error)) {
          std::printf("FAIL samepass greedy step %d: %s\n", i, error.c_str());
          return false;
        }
        greedy.push_back(next);
        gtok = next;
        if (spec_bits && i + 1 < int(plainH.size())) {  // scalar-chain input state for slot i+1
          cudaDeviceSynchronize();
          cudaMemcpy(plainH[size_t(i + 1)].data(), dec.step_residual(0), std::size_t(S::HIDDEN) * 4,
                     cudaMemcpyDeviceToHost);
        }
        if (margins_on && i + 1 < int(plainM.size())) {  // plain-chain margin at the same slot
          cudaDeviceSynchronize();
          // Route by what step ACTUALLY ran (plain_via_batch_), not by the env: batch1 is the
          // engine default now and an unset env means batch, not scalar.
          plainM[size_t(i + 1)] =
              dec.plain_via_batch_
                  ? merge_gap(dec.batch_logits(0, 0), dec.batch_logits(1, 0))
                  : merge_gap(dec.step_logits(0), dec.step_logits(1));
        }
      }
      greedy_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
      std::printf("INFO greedy (samepass): %zu tokens in %.2f s = %.2f tok/s at depth %d\n", greedy.size(),
                  greedy_s, double(greedy.size()) / (greedy_s > 0 ? greedy_s : 1.0), L);
      std::fflush(stdout);
      return true;
    };
    if (samepass && norestore) {
      if (!run_greedy_arm(seed)) return 1;
      dec.restore_gdn();  // boundary snapshot still pristine; spec loop may clobber it from here on
    }

    float* stash[2] = {nullptr, nullptr};
    const auto srow = [](int pos) { return pos & 63; };
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(d == 0 ? arena.spans[0].cuda_device : arena.spans[1].cuda_device);
      if (cudaMalloc((void**)&stash[d], std::size_t(64) * S::HIDDEN * 4) != cudaSuccess) {
        std::printf("FAIL stash alloc\n");
        return 1;
      }
    }
    // Position L-1's trunk residual lives wherever the last ingest wrote it — the batch scratch only
    // when chunks stayed at width 8. ingest_hidden() resolves buffer + row (width-64 R1 0/3 read the
    // stale batch rows, 2026-11-30).
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(d == 0 ? arena.spans[0].cuda_device : arena.spans[1].cuda_device);
      cudaMemcpy(stash[d] + std::size_t(srow(L - 1)) * S::HIDDEN,
                 dec.ingest_hidden(d, L - 1), std::size_t(S::HIDDEN) * 4, cudaMemcpyDeviceToDevice);
    }
    int t = seed;
    int p = L;
    std::vector<const float*> h = {stash[0] + std::size_t(srow(L - 1)) * S::HIDDEN,
                                   stash[1] + std::size_t(srow(L - 1)) * S::HIDDEN};
    {  // bootstrap the h' chain exactly like the 1k gate: one throwaway draft at L-1
      int warm = -1;
      const int ptok = ids[size_t(L - 1)];
      if (!dr.draft_chain(&ptok, h.data(), 1, L - 1, &warm, &error)) {
        std::printf("FAIL spec warm draft: %s\n", error.c_str());
        return 1;
      }
      h = {dr.chain_hidden(0), dr.chain_hidden(1)};
    }
    const int k = chain;
    // The stream IS the sequence of accepted candidates: round r's W[0] is the running t (the previous
    // round's model-next), so pushing W[0..a] per round yields positions L, L+1, ... with NO separate
    // seed push (the pre-seed push duplicated position L and diverged the comparison at index 1).
    const auto t0 = std::chrono::steady_clock::now();
    while (int(specStream.size()) < gen + 1) {
      dr.snapshot_rows(p, k);
      std::vector<int> W = {t};
      std::vector<const float*> hid = h;
      for (int j = 1; j < k && int(specStream.size()) + j - 1 < gen + 1; ++j) {
        int one = -1;
        const int tok_in = W.back();
        if (!dr.draft_chain(&tok_in, hid.data(), 1, p + j - 1, &one, &error)) {
          std::printf("FAIL spec draft round %d: %s\n", spec_rounds, error.c_str());
          return 1;
        }
        W.push_back(one);
        hid = {dr.chain_hidden(0), dr.chain_hidden(1)};
      }
      const int w = int(W.size());
      // QWEN38_MTP_NORESTORE=1: skip the row-snapshot rewind and force checkpoint+replay instead —
      // isolates snapshot-extraction bits from live-sequential state (the mid-idx35 suspect after
      // the unify hidden-bits leg showed pair rows are width-bitwise 0/600). Flag declared above.
      const bool ckpt_needed = w > 5 || norestore;
      if (ckpt_needed) {
        if (!dec.ensure_checkpoint(&error)) {
          std::printf("FAIL checkpoint: %s\n", error.c_str());
          return 1;
        }
        dec.checkpoint_gdn();
        cudaDeviceSynchronize();  // probe ordering: ckpt copy must see every prior stream's writes
      }
      std::vector<int> m(std::size_t(w), -1);
      if (!dec.step_batch(W.data(), w, p, m.data(), &error)) {
        std::printf("FAIL spec verify: %s\n", error.c_str());
        return 1;
      }
      int a = 0;
      while (a + 1 < w && W[size_t(a + 1)] == m[size_t(a)]) ++a;
      e_hits += a + 1;
      if (std::getenv("QWEN38_MTP_DUMPW") && spec_rounds < 100) {
        std::printf("INFO round %d w=%d W:", spec_rounds, w);
        for (int j = 0; j < w; ++j) std::printf(" %d", W[size_t(j)]);
        std::printf(" | m:");
        for (int j = 0; j < w; ++j) std::printf(" %d", m[size_t(j)]);
        std::printf(" -> a=%d\n", a);
      }
      if (margins_on) {  // row j's argmax gap = margin of the token generated at position p+j+1
        cudaDeviceSynchronize();  // logits valid only after the multi-stream window drains
        for (int j = 0; j < w && p + j + 1 - L < int(specM.size()); ++j) {
          specM[size_t(p + j + 1 - L)] = merge_gap(dec.batch_logits(0, j), dec.batch_logits(1, j));
        }
      }
      // R8 tally: per-draft-position attempt/hit counts, so alpha_1..alpha_k are comparable across
      // runs and the E(3)>E(4) monotonicity flag can be localized to a position (or to the verify
      // width itself: step_batch attention cuts at count=pos0+n, so m[] differs 1e-4-class between
      // window widths — accept rates across k are only same-run comparable until item 5 lands).
      for (int i = 0; i + 1 < w && i < 7; ++i) {
        ++acc_att[i];
        if (a > i) ++acc_hit[i];
      }
      for (int j = 0; j <= a && int(specStream.size()) < gen + 1; ++j) specStream.push_back(W[size_t(j)]);
      if (a + 1 < w) {
        dr.restore_rows(p, w);
        if (norestore || !dec.restore_gdn_row(a)) {
          dec.restore_gdn();
          cudaDeviceSynchronize();  // probe ordering: restore before replay reads the state; also
                                    // drains the verify window so the replay cannot reuse an in-flight
                                    // exchange slot (decoder.cu:494 keys slots on the pair index)
          std::vector<int> sub(W.begin(), W.begin() + a + 1);
          std::vector<int> msub(std::size_t(a + 1), -1);
          if (!dec.step_batch(sub.data(), a + 1, p, msub.data(), &error)) {
            std::printf("FAIL spec replay: %s\n", error.c_str());
            return 1;
          }
          m[a] = msub[size_t(a)];
          if (margins_on && p + a + 1 - L < int(specM.size())) {
            cudaDeviceSynchronize();
            specM[size_t(p + a + 1 - L)] =
                merge_gap(dec.batch_logits(0, a), dec.batch_logits(1, a));
          }
        }
      }
      t = m[size_t(a)];
      const int newp = p + a + 1;
      for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d == 0 ? arena.spans[0].cuda_device : arena.spans[1].cuda_device);
        cudaMemcpyAsync(stash[d] + std::size_t(srow(newp)) * S::HIDDEN,
                        dec.batch_hidden(d) + std::size_t(a) * S::HIDDEN, std::size_t(S::HIDDEN) * 4,
                        cudaMemcpyDeviceToDevice, dec.graph_stream(d));
      }
      cudaDeviceSynchronize();
      h = {stash[0] + std::size_t(srow(newp)) * S::HIDDEN, stash[1] + std::size_t(srow(newp)) * S::HIDDEN};
      if (spec_bits && newp - L < int(specH.size())) {  // input state of the NEXT generated slot
        cudaDeviceSynchronize();
        cudaMemcpy(specH[size_t(newp - L)].data(),
                   dec.batch_hidden(0) + std::size_t(a) * S::HIDDEN, std::size_t(S::HIDDEN) * 4,
                   cudaMemcpyDeviceToHost);
        specFilled[size_t(newp - L)] = 1;
      }
      p = newp;
      ++spec_rounds;
      if (spec_rounds <= 3) {
        std::printf("  R%d accept %d of %d\n", spec_rounds, a, w - 1);
        std::fflush(stdout);
      }
      if (p >= max_pos - k) break;
    }
    spec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (samepass && !norestore) {
      dec.restore_gdn();  // back to the post-prefill boundary; KV rows >= L get overwritten before reads
      const int gseed = seed;
      greedy.push_back(gseed);
      int gtok = gseed;
      const auto t1 = std::chrono::steady_clock::now();
      for (int i = 0; i < gen; ++i) {
        int next = -1;
        if (!dec.step(gtok, L + i + 1, &next, &error)) {
          std::printf("FAIL samepass greedy step %d: %s\n", i, error.c_str());
          return 1;
        }
        greedy.push_back(next);
        gtok = next;
        if (spec_bits && i + 1 < int(plainH.size())) {  // scalar-chain input state for slot i+1
          cudaDeviceSynchronize();
          cudaMemcpy(plainH[size_t(i + 1)].data(), dec.step_residual(0), std::size_t(S::HIDDEN) * 4,
                     cudaMemcpyDeviceToHost);
        }
        if (margins_on && i + 1 < int(plainM.size())) {  // plain-chain margin at the same slot
          cudaDeviceSynchronize();
          // Route by what step ACTUALLY ran (plain_via_batch_), not by the env: batch1 is the
          // engine default now and an unset env means batch, not scalar.
          plainM[size_t(i + 1)] =
              dec.plain_via_batch_
                  ? merge_gap(dec.batch_logits(0, 0), dec.batch_logits(1, 0))
                  : merge_gap(dec.step_logits(0), dec.step_logits(1));
        }
      }
      greedy_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
      std::printf("INFO greedy (samepass): %zu tokens in %.2f s = %.2f tok/s at depth %d\n", greedy.size(),
                  greedy_s, double(greedy.size()) / (greedy_s > 0 ? greedy_s : 1.0), L);
      std::fflush(stdout);
    }
    for (int d = 0; d < 2; ++d) cudaFree(stash[d]);
    cudaDeviceSynchronize();
  }  // decoder A frees its caches here

  if (!samepass) {
    qwen::Decoder dec;
    if (!dec.init(arena, max_pos, &error)) {
      std::printf("FAIL greedy decoder init: %s\n", error.c_str());
      return 1;
    }
    int seed = -1;
    if (!dec.prefill(ids.data(), L, 0, &seed, &error)) {
      std::printf("FAIL greedy prefill: %s\n", error.c_str());
      return 1;
    }
    greedy.push_back(seed);
    const auto t1 = std::chrono::steady_clock::now();
    int tok = seed;
    for (int i = 0; i < gen; ++i) {
      int next = -1;
      if (!dec.step(tok, L + i + 1, &next, &error)) {
        std::printf("FAIL greedy step %d: %s\n", i, error.c_str());
        return 1;
      }
      greedy.push_back(next);
      tok = next;
    }
    greedy_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::printf("INFO greedy: %d tokens in %.2f s = %.2f tok/s at depth %d\n", gen + 1, greedy_s,
                double(gen + 1) / greedy_s, L);
    std::fflush(stdout);
    cudaDeviceSynchronize();
  }

  check(int(specStream.size()) == gen + 1,
        "spec produced " + std::to_string(specStream.size()) + " of " + std::to_string(gen + 1));
  if (spec_bits) {
    int npos = 0, first = -1, nchk = 0;
    std::size_t nel = 0;
    float worst = 0.0f;
    for (int kq = 1; kq <= gen + 1 && kq < int(specH.size()); ++kq) {
      if (!specFilled[size_t(kq)]) continue;
      ++nchk;
      if (std::memcmp(specH[size_t(kq)].data(), plainH[size_t(kq)].data(), std::size_t(S::HIDDEN) * 4) !=
          0) {
        ++npos;
        if (first < 0) first = kq;
        for (int j = 0; j < S::HIDDEN; ++j) {
          const float x = specH[size_t(kq)][size_t(j)], y = plainH[size_t(kq)][size_t(j)];
          if (x != y) ++nel;
          const float dd = std::fabs(x - y);
          if (dd > worst) worst = dd;
        }
      }
    }
    std::printf("INFO spec-bits round-boundary states: %d/%d checked differ, first=L+%d, %zu elems, "
                "maxabs %.3g\n",
                npos, nchk, first, nel, worst);
    std::fflush(stdout);
    if (const char* df = std::getenv("QWEN38_SPEC_BITS_DUMP")) {  // raw arrays for offline shift analysis
      std::FILE* fh = std::fopen(df, "wb");
      if (fh) {
        const int rows = gen + 3;
        std::fwrite(&rows, sizeof(int), 1, fh);
        std::fwrite(specFilled.data(), 1, std::size_t(rows), fh);  // capture mask per slot
        for (int kq = 0; kq < rows; ++kq) {
          std::fwrite(specH[size_t(kq)].data(), sizeof(float), std::size_t(S::HIDDEN), fh);
          std::fwrite(plainH[size_t(kq)].data(), sizeof(float), std::size_t(S::HIDDEN), fh);
        }
        std::fclose(fh);
        std::printf("INFO spec-bits dump: %s (%d rows, mask, interleaved spec/plain)\n", df, rows);
      }
    }
  }
  if (margins_on) {
    float smin = std::numeric_limits<float>::infinity(), pmin = smin;
    int sminp = -1, pminp = -1;
    for (int kq = 1; kq <= gen + 1 && kq < int(specM.size()); ++kq) {
      if (!std::isnan(specM[size_t(kq)]) && specM[size_t(kq)] < smin) { smin = specM[size_t(kq)]; sminp = kq; }
      if (!std::isnan(plainM[size_t(kq)]) && plainM[size_t(kq)] < pmin) { pmin = plainM[size_t(kq)]; pminp = kq; }
    }
    std::printf("INFO margins: spec min %.4g @L+%d | plain min %.4g @L+%d\n", smin, sminp, pmin, pminp);
    for (int kq = 1; kq <= gen + 1 && kq < int(specM.size()); ++kq) {
      if (std::isnan(specM[size_t(kq)]) && std::isnan(plainM[size_t(kq)])) continue;
      std::printf("  M%-3d spec %12.6g plain %12.6g\n", kq, specM[size_t(kq)], plainM[size_t(kq)]);
    }
    std::fflush(stdout);
  }
  int bad = -1;
  for (std::size_t i = 0; i < specStream.size() && i < greedy.size(); ++i) {
    if (specStream[i] != greedy[i]) {
      bad = int(i);
      break;
    }
  }
  if (bad >= 0) {  // first-differing-position dump, the house audit pattern
    for (std::size_t i = std::min<std::size_t>(size_t(bad), 6); i < std::min<std::size_t>(bad + 6, std::min(specStream.size(), greedy.size())); ++i)
      std::printf("  idx%zu spec=%d greedy=%d\n", i, specStream[i], greedy[i]);
    std::fflush(stdout);
  }
  // Stream hashes, printed on PASS too: cross-CONFIG equality of the greedy stream is the h-row
  // re-anchor instrument (a window's ids match a baseline run iff these match).
  auto djb2 = [](const std::vector<int>& v) {
    unsigned long long h = 5381;
    for (int x : v) h = (h << 5) + h + unsigned(x);
    return h;
  };
  std::printf("INFO streamhash: greedy=%llx spec=%llx\n",
              static_cast<unsigned long long>(djb2(greedy)), static_cast<unsigned long long>(djb2(specStream)));
  std::printf("INFO spec: %d tokens in %d rounds, %.2f tok/s at depth %d (E=%.2f)\n", gen, spec_rounds,
              double(gen + 1) / (spec_s > 0 ? spec_s : 1.0), L,
              spec_rounds ? double(e_hits) / spec_rounds : 0.0);
  std::printf("INFO accept tally (per draft position):");
  for (int i = 0; i < 7; ++i)
    if (acc_att[i]) std::printf(" a%d=%d/%d", i + 1, acc_hit[i], acc_att[i]);
  std::printf(" | e_hits=%d rounds=%d\n", e_hits, spec_rounds);
  check(bad < 0, "spec stream identical to greedy at depth (first diverge: " + std::to_string(bad) + ")");
  std::printf(ok_all ? "ALL PASS\n" : "FAILURES\n");
  qwen::free_text_arena(&arena);
  return ok_all ? 0 : 1;
}
