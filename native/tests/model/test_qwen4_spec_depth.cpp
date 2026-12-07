// The MTP drafter at depth (PR-5d, model_qwen4_spec_depth). This is the honest acceptance gate: prefill a
// prompt through the eager trunk, filling the drafter cache one teacher-forced row per position, then run a
// self-fed draft chain and score it against the trunk's own greedy continuation. If the drafter's forward is
// correct, its drafts reproduce the greedy tokens - the ids-unchanged invariant, measured as the longest
// accepted prefix and the per-position hit rate. A wrong drafter diverges at row 0.
//
//   QWEN4_SNAPSHOT   the RadixArk NVFP4 checkpoint dir (skip-loud else)
//   QWEN4_MTP_IDS    optional int32 LE token-id file to prefill; a short valid seed otherwise
//   QWEN4_MTP_GEN    draft-chain length (default 16)
//
// Runs only on two sm_120 cards (the arena needs the EP pair); skips loudly otherwise.
#include "common/test_util.h"

#include "arch/qwen4/model/decoder.h"
#include "arch/qwen4/model/mtp.h"
#include "arch/qwen4/model/uploader.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace oblinfer::test;

namespace q4 = oblinfer::arch::qwen4;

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
    if (p.major != 12 || p.minor != 0) return false;
  }
  return true;
}

// A short, valid seed when no ids file is given: distinct in-range ids so the trunk does not collapse onto a
// single repeated token, which would make acceptance trivially high and prove nothing.
std::vector<int> default_seed() {
  std::vector<int> ids;
  ids.push_back(int(q4::EOS_TOKEN_ID));
  for (int i = 1; i < 8; ++i) ids.push_back((i * 7919) % q4::VOCAB);
  return ids;
}

std::vector<int> read_ids_file(const char* path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  std::vector<std::int32_t> raw;
  std::int32_t v;
  while (f.read(reinterpret_cast<char*>(&v), 4)) raw.push_back(v);
  std::vector<int> ids;
  for (std::int32_t x : raw)
    if (x >= 0 && x < q4::VOCAB) ids.push_back(int(x));
  return ids;
}

}  // namespace

int main() {
  if (!have_two_cards()) {
    std::printf("skip: two sm_120 devices required\n");
    return 0;
  }
  const char* snapshot = std::getenv("QWEN4_SNAPSHOT");
  if (!snapshot || !*snapshot) {
    std::printf("skip: QWEN4_SNAPSHOT not set (the spec-depth gate loads the real checkpoint)\n");
    return 0;
  }
  constexpr int kMaxPos = 65536;
  int gen = 16;
  if (const char* g = std::getenv("QWEN4_MTP_GEN")) gen = std::atoi(g);
  gen = std::clamp(gen, 4, 64);

  std::vector<int> prompt = default_seed();
  if (const char* ids_path = std::getenv("QWEN4_MTP_IDS")) {
    auto from_file = read_ids_file(ids_path);
    if (from_file.size() >= 4) prompt = from_file;
  }
  const int P = int(prompt.size());

  q4::TextArena arena;
  std::string error;
  if (!q4::upload_text_model(snapshot, /*include_mtp=*/true, /*experts_on_first=*/-1, &arena, &error)) {
    std::fprintf(stderr, "upload failed: %s\n", error.c_str());
    return 1;
  }
  q4::Decoder dec;
  if (!dec.init(arena, kMaxPos, &error)) {
    std::fprintf(stderr, "decoder init failed: %s\n", error.c_str());
    return 1;
  }
  q4::MtpDrafter mtp;
  if (!mtp.init_from_arena(arena, kMaxPos, &error)) {
    std::fprintf(stderr, "mtp init failed: %s\n", error.c_str());
    return 1;
  }

  // ---- prefill: one trunk step per prompt token, and one teacher-forced draft per position to fill the
  // drafter cache row (the row is a function of (trunk stack at p, token at p+1) and nothing else).
  dec.reset_state();
  mtp.reset();
  int next = -1;
  for (int p = 0; p + 1 < P; ++p) {
    if (!dec.step(prompt[p], p, &next, &error)) {
      std::fprintf(stderr, "prefill trunk step %d failed: %s\n", p, error.c_str());
      return 1;
    }
    int d = -1;
    if (!mtp.draft(dec.stack(), prompt[p + 1], p, &d, &error)) {
      std::fprintf(stderr, "prefill drafter row %d failed: %s\n", p, error.c_str());
      return 1;
    }
  }
  // Process the last prompt token; the trunk's greedy output is the seed for the chain.
  if (!dec.step(prompt[P - 1], P - 1, &next, &error)) {
    std::fprintf(stderr, "prefill last trunk step failed: %s\n", error.c_str());
    return 1;
  }
  const int seed = next;  // t_P

  // ---- diagnostic: does the drafter's row-0 residual track the trunk's hidden one step later? A chained
  // draft feeds fc_hidden the drafter's OWN residual; if that residual is close to the trunk's h_P the chain
  // is well-posed and any depth loss is exposure bias, not a forward bug. A low cosine says the residual is
  // out of distribution for fc_hidden - which is exactly why real spec decode re-anchors to trunk hidden via
  // the verify step (PR-5c-ii), not the drafter's own state.
  {
    int d0 = -1;
    mtp.draft(dec.stack(), seed, P - 1, &d0, &error);
    std::vector<float> mres(std::size_t(q4::HC_COUNT) * q4::HIDDEN);
    cudaMemcpy(mres.data(), mtp.chain_stack(), mres.size() * 4, cudaMemcpyDeviceToHost);
    int t1 = -1;
    dec.step(seed, P, &t1, &error);  // s_ = trunk h_P
    std::vector<float> tres(std::size_t(q4::HC_COUNT) * q4::HIDDEN);
    cudaMemcpy(tres.data(), dec.stack(), tres.size() * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (std::size_t i = 0; i < mres.size(); ++i) {
      dot += double(mres[i]) * tres[i];
      na += double(mres[i]) * mres[i];
      nb += double(tres[i]) * tres[i];
    }
    std::printf("drafter-vs-trunk residual cosine %.4f, norms %.1f / %.1f\n",
                dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12), std::sqrt(na), std::sqrt(nb));
  }
  // reset for the checks below (the diagnostic advanced the trunk one step)
  dec.reset_state();
  mtp.reset();
  for (int p = 0; p + 1 < P; ++p) {
    dec.step(prompt[p], p, &next, &error);
    int d = -1;
    mtp.draft(dec.stack(), prompt[p + 1], p, &d, &error);
  }
  dec.step(prompt[P - 1], P - 1, &next, &error);

  // ---- teacher-forced one-step acceptance: the definitive forward check. At each position p the drafter
  // reads the TRUNK's own stack h_p and the TRUE next token t_{p+1}, and must reproduce the trunk's greedy
  // t_{p+2}. This removes chain accumulation entirely - if the forward is correct, every position matches
  // regardless of how low-entropy the prompt is. A wrong fc input, GR, QSA, MoE or head shows up here.
  {
    int t_next = seed;
    std::vector<int> tf, reftf;
    for (int p = P - 1; p < P - 1 + gen; ++p) {
      int d = -1;
      if (!mtp.draft(dec.stack(), t_next, p, &d, &error)) {
        std::fprintf(stderr, "teacher-forced draft at %d failed: %s\n", p, error.c_str());
        return 1;
      }
      tf.push_back(d);
      int t_after = -1;
      if (!dec.step(t_next, p + 1, &t_after, &error)) {
        std::fprintf(stderr, "teacher-forced trunk step at %d failed: %s\n", p + 1, error.c_str());
        return 1;
      }
      reftf.push_back(t_after);
      t_next = t_after;
    }
    int tf_hits = 0;
    for (int i = 0; i < gen; ++i) tf_hits += (tf[i] == reftf[i]);
    std::printf("teacher-forced one-step hits %d/%d\n", tf_hits, gen);
    std::printf("  tf[0..7]:   ");
    for (int i = 0; i < std::min(8, gen); ++i) std::printf(" %d", tf[i]);
    std::printf("\n  reftf[0..7]:");
    for (int i = 0; i < std::min(8, gen); ++i) std::printf(" %d", reftf[i]);
    std::printf("\n");
    // A correct forward reproduces the trunk's greedy one-step-ahead almost everywhere; 12/16 is a firm
    // floor that a systematic forward bug cannot clear while still matching row 0.
    check(tf_hits >= 12, "teacher-forced forward reproduces greedy one-step-ahead");
  }

  // ---- self-fed draft chain: fresh state. Reset and refill, then score the chain against a fresh greedy.
  dec.reset_state();
  mtp.reset();
  for (int p = 0; p + 1 < P; ++p) {
    dec.step(prompt[p], p, &next, &error);
    int d = -1;
    mtp.draft(dec.stack(), prompt[p + 1], p, &d, &error);
  }
  dec.step(prompt[P - 1], P - 1, &next, &error);
  const int seed2 = next;

  std::vector<int> drafts;
  const int drafted = mtp.draft_chain(dec.stack(), seed2, P - 1, gen, drafts, &error);
  check(drafted == gen, "draft chain completed " + std::to_string(drafted) + "/" + std::to_string(gen));

  // ---- greedy reference: continue the trunk from position P for the same length.
  std::vector<int> ref;
  int tok = seed2;
  for (int g = 0; g < gen; ++g) {
    int n2 = -1;
    if (!dec.step(tok, P + g, &n2, &error)) {
      std::fprintf(stderr, "reference trunk step %d failed: %s\n", g, error.c_str());
      return 1;
    }
    ref.push_back(n2);
    tok = n2;
  }

  // ---- acceptance: the longest accepted prefix and the per-position hit rate.
  int depth = 0;
  while (depth < gen && drafts[depth] == ref[depth]) ++depth;
  int hits = 0;
  for (int i = 0; i < gen; ++i) hits += (drafts[i] == ref[i]);

  std::printf("self-fed acceptance depth %d/%d, per-position hits %d/%d\n", depth, gen, hits, gen);
  std::printf("drafts[0..7]: ");
  for (int i = 0; i < std::min(8, gen); ++i) std::printf(" %d", drafts[i]);
  std::printf("\nref[0..7]:    ");
  for (int i = 0; i < std::min(8, gen); ++i) std::printf(" %d", ref[i]);
  std::printf("\n");

  // The drafter's first proposal must match the trunk's greedy continuation.
  check(depth >= 1, "first draft matches greedy (drafter forward is correct)");

  // Determinism: a second chain from the same state must produce identical drafts.
  dec.reset_state();
  mtp.reset();
  for (int p = 0; p + 1 < P; ++p) {
    dec.step(prompt[p], p, &next, &error);
    int d = -1;
    mtp.draft(dec.stack(), prompt[p + 1], p, &d, &error);
  }
  dec.step(prompt[P - 1], P - 1, &next, &error);
  std::vector<int> drafts2;
  mtp.draft_chain(dec.stack(), next, P - 1, gen, drafts2, &error);
  check(drafts2 == drafts, "draft chain is deterministic across a reset+refill");

  if (!ok_all) {
    std::printf("SPEC DEPTH GATE FAILED\n");
    q4::free_text_arena(&arena);
    return 1;
  }
  std::printf("ALL PASS\n");
  q4::free_text_arena(&arena);
  return 0;
}
