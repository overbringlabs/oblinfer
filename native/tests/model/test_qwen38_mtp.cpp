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

namespace qwen = ingine::arch::qwen38;
using S = ingine::arch::qwen38::Qwen38Shape;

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

  std::printf("INFO snapshot: %s (gen %d, chain %d)\n", snapshot, gen, chain);
  ingine::SafetensorsModel model{std::filesystem::path(snapshot)};
  qwen::TextArena arena;
  std::string error;
  if (!qwen::upload_text_model(snapshot, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }

  const std::vector<int> prompt = {1879, 314, 3377, 13, 271, 71093, 3237, 198};
  const int max_pos = int(prompt.size()) + gen + 8;
  bool ok = true;
  std::vector<int> fed;                        // every token consumed, in position order
  std::vector<int> mnext;                      // the model's own next-id at each position
  std::vector<float*> stash(2, nullptr);       // per-span residual rows, [max_pos, HIDDEN]
  {
    qwen::Decoder dec;
    if (!dec.init(arena, max_pos, &error)) {
      std::printf("FAIL decoder init: %s\n", error.c_str());
      return 1;
    }
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(d == 0 ? arena.spans[0].cuda_device : arena.spans[1].cuda_device);
      if (cudaMalloc((void**)&stash[d], std::size_t(max_pos) * S::HIDDEN * 4) != cudaSuccess) {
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
      if (!dec.step(tok, i, &next, &error)) {
        std::printf("FAIL step %d: %s\n", i, error.c_str());
        return 1;
      }
      fed.push_back(tok);
      mnext.push_back(next);
      for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d == 0 ? arena.spans[0].cuda_device : arena.spans[1].cuda_device);
        cudaMemcpyAsync(stash[d] + std::size_t(i) * S::HIDDEN, dec.residual(d), std::size_t(S::HIDDEN) * 4,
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
      std::vector<const float*> hidden0 = {stash[0] + std::size_t(q) * S::HIDDEN,
                                           stash[1] + std::size_t(q) * S::HIDDEN};
      if (!drafter.draft_chain(tokens.data(), hidden0.data(), chain, q, out.data(), &error)) {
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
    ok &= hits[0] * 2 >= samples;  // first-draft acceptance at least half on coherent text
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
      if (!dec.step_batch(fed.data() + p, chain, p, next.data(), &error)) {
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
  for (int d = 0; d < 2; ++d) cudaFree(stash[d]);
  qwen::free_text_arena(&arena);
  std::printf(ok ? "ALL PASS\n" : "FAILURES\n");
  return ok ? 0 : 1;
}
