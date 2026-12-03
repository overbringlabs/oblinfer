// Phase 5 P2 infrastructure: the real-context corpus builder, session mode.
//
// With QWEN38_CORPUS_TURNS set to an encoded session, the run is a realistic Elixir coding conversation
// against the engine: each USER block is teacher-forced into the stream, then the model greedily generates
// the assistant reply until EOS (248044) or the per-turn budget. The output file is the whole transcript —
// real requirements text, real instructions, genuine model answers — the context shape the depth rows and
// the llama.cpp A/B need (self-generated filler drifts to loops; staged fake text is not evidence).
// Without turns it degrades to a plain greedy continuation of the anchor prompt.
//
//   QWEN38_CORPUS_N       cap on stream length (default 131072)
//   QWEN38_CORPUS_FILE    output path (default /home/tisaak/qwen38-par/ids-<N>.bin; int32 LE)
//   QWEN38_CORPUS_TURNS   turns file: repeated [uint32 len][int32 ids] blocks, first = the seed document
//   QWEN38_CORPUS_BUDGET  max generated ids per assistant turn (default 3584)
//
// Stream model: ids[k] is the token stepped at position k; step() yields the prediction for k+1. The loop
// primitive step_tail() consumes the one un-stepped placed token and hands its prediction to the placer.
// The cache at exit is deliberately not finalized (the last token may sit un-stepped) — the file IS the
// artifact, and every consumer (P2 rows, the llama.cpp side) re-enters it through prefill(), which steps
// the whole stream in order. Resume uses that same prefill: 120 tok/s, and its returned `next` is exactly
// the reply seed for the turn the run was interrupted before.
#include "common/test_util.h"

#include "arch/qwen38/model/collective.h"
#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/uploader.h"
#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::test;

namespace qwen = oblinfer::arch::qwen38;

namespace {

constexpr int kEOS = 248044;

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

void save_ids(const std::string& path, const std::vector<int>& ids) {
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) {
    std::printf("FAIL corpus open %s\n", tmp.c_str());
    return;
  }
  std::fwrite(ids.data(), sizeof(int), ids.size(), f);
  std::fclose(f);
  std::rename(tmp.c_str(), path.c_str());
}

std::vector<std::vector<int>> load_turns(const std::string& path) {
  std::vector<std::vector<int>> out;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return out;
  while (true) {
    std::uint32_t len = 0;
    if (std::fread(&len, 4, 1, f) != 1 || len == 0 || len > (1u << 20)) break;
    std::vector<int> b(len);
    if (std::fread(b.data(), 4, len, f) != len) break;
    out.push_back(std::move(b));
  }
  std::fclose(f);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  if (!have_two_cards()) {
    std::printf("skip: needs two sm_120 cards\n");
    return kSkip;
  }
  int target = 131072;
  if (const char* e = std::getenv("QWEN38_CORPUS_N")) target = std::atoi(e);
  if (argc > 1) target = std::atoi(argv[1]);
  std::string path = std::getenv("QWEN38_CORPUS_FILE")
                         ? std::getenv("QWEN38_CORPUS_FILE")
                         : "/home/tisaak/qwen38-par/ids-" + std::to_string(target) + ".bin";
  int budget = 3584;
  if (const char* e = std::getenv("QWEN38_CORPUS_BUDGET")) budget = std::atoi(e);
  const char* turns_path = std::getenv("QWEN38_CORPUS_TURNS");
  std::vector<std::vector<int>> turns =
      turns_path ? load_turns(turns_path) : std::vector<std::vector<int>>{};
  const bool session = !turns.empty();
  if (turns_path && !session) {
    std::printf("FAIL turns file unreadable: %s\n", turns_path);
    return 1;
  }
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
  std::printf("INFO corpus start: session=%d turns=%zu target=%d budget=%d\n", int(session), turns.size(),
              target, budget);
  std::fflush(stdout);

  std::vector<int> ids;
  std::size_t turn_next = 0;
  bool resume = false;
  {  // checkpoint + sidecar must agree; a stale checkpoint without a sidecar restarts clean
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f) {
      std::fseek(f, 0, SEEK_END);
      const long bytes = std::ftell(f);
      std::rewind(f);
      ids.resize(std::size_t(bytes) / sizeof(int));
      if (ids.size() >= 8 && std::fread(ids.data(), 4, ids.size(), f) != ids.size()) ids.clear();
      std::fclose(f);
    }
    if (session && !ids.empty()) {
      FILE* sf = std::fopen((path + ".turns").c_str(), "r");
      unsigned int tn = 0;
      if (sf && std::fscanf(sf, "%u", &tn) == 1 && tn <= turns.size()) {
        turn_next = tn;
        resume = true;
      } else {
        ids.clear();
      }
      if (sf) std::fclose(sf);
    } else if (!session && ids.size() < 8) {
      ids = {1879, 314, 3377, 13, 271, 71093, 3237, 198};  // anchor prompt for pure-greedy mode
    }
    std::printf("INFO corpus state: %zu ids, %zu turns done, resume=%d\n", ids.size(), turn_next,
                int(resume));
  }
  auto checkpoint = [&](void) {
    save_ids(path, ids);
    if (session) {
      FILE* sf = std::fopen((path + ".turns").c_str(), "w");
      if (sf) {
        std::fprintf(sf, "%zu\n", turn_next);
        std::fclose(sf);
      }
    }
    std::printf("INFO corpus checkpoint: %zu ids, %zu/%zu turns\n", ids.size(), turn_next, turns.size());
    std::fflush(stdout);
  };

  qwen::TextArena arena;
  std::string error;
  if (!qwen::upload_text_model(snapshot, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }
  {
    qwen::Decoder dec;
    if (!dec.init(arena, target + 16, &error)) {
      std::printf("FAIL init: %s\n", error.c_str());
      return 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::size_t st = 0;  // ids[0..st) stepped; ids.size()-st <= 1 always
    auto step_tail = [&](int* pred) -> bool {
      if (st < ids.size()) {
        if (!dec.step(int(ids[st]), int(st), pred, &error)) return false;
        ++st;
      }
      return true;
    };
    int seed = -1;
    if (resume) {
      int nx = -1;
      if (!dec.prefill(ids.data(), int(ids.size()), 0, &nx, &error)) {
        std::printf("FAIL resume prefill: %s\n", error.c_str());
        return 1;
      }
      st = ids.size();
      seed = nx;
      std::printf("INFO corpus resume: prefilled %zu ids\n", ids.size());
      std::fflush(stdout);
    } else if (session) {
      ids.clear();  // a fresh session begins with the seed document, not any leftover file
    } else {
      // cold pure-greedy: step the anchor except its tail, so exactly one token is pending
      int junk = -1;
      while (st + 1 < ids.size()) {
        if (!step_tail(&junk)) {
          std::printf("FAIL anchor step %zu: %s\n", st, error.c_str());
          return 1;
        }
      }
    }
    auto place = [&](int x) { ids.push_back(x); };

    while ((!session || turn_next < turns.size()) && int(ids.size()) < target) {
      if (session) {
        // user block: step the pending tail (prediction discarded), place each token
        for (int u : turns[turn_next]) {
          if (int(ids.size()) >= target) break;
          int junk = -1;
          if (!ids.empty() && !step_tail(&junk)) {
            std::printf("FAIL user step %zu: %s\n", st, error.c_str());
            checkpoint();
            return 1;
          }
          place(u);
        }
        ++turn_next;
        checkpoint();
        if (int(ids.size()) >= target) break;
        // step the final user token; its prediction seeds the reply
        int s = -1;
        if (!step_tail(&s)) {
          std::printf("FAIL reply seed %zu: %s\n", st, error.c_str());
          checkpoint();
          return 1;
        }
        if (s < 0 || s >= qwen::VOCAB || s == kEOS) s = 29;  // an empty reply is not a reply
        place(s);
      } else if (seed >= 0) {
        place(seed);
      }
      // (pure-greedy cold: ids already holds the stepped-to-tail anchor; the loop below runs from there)
      // assistant side: greedy until EOS, budget, or target
      std::size_t gen = 0;
      while (int(ids.size()) < target && (!session || int(gen) < budget)) {
        int next = -1;
        if (!step_tail(&next)) {
          std::printf("FAIL step %zu: %s\n", st, error.c_str());
          checkpoint();
          return 1;
        }
        if (next < 0 || next >= qwen::VOCAB) next = 29;
        ++gen;
        place(next);
        if (session && (ids.size() & 8191) == 0) checkpoint();
        if (!session && (ids.size() & 8191) == 0) checkpoint();
        if (next == kEOS) break;
      }
      if (!session) break;  // pure greedy ran to target (or a step failure ended it)
      seed = -1;
    }
    checkpoint();
    std::printf("INFO corpus done: %zu ids, %zu/%zu turns, %.1f min\n", ids.size(), turn_next, turns.size(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 60.0);
  }
  std::printf("ALL PASS\n");
  return 0;
}
