// Depth benchmark for the qwen38 dense 27B TP decoder (plan 20261127_qwen38-27b-handoff.md Phase 3).
// Synthetic-depth mode mirrors the qwen35moe bench protocol so scoreboard2.py-style rigs can parse it:
// the cache bytes at rows 0..D-1 stay zero (a q8_0 zero row decodes to zeros: scores 0, uniform softmax)
// while every kernel reads and writes its full depth-D working set — the memory traffic IS the decode
// cost being measured. The gate rows print decode tok/s and the rounds-per-token audit Phase 3's fusion
// decisions price against.
//
//   QWEN38_SNAPSHOT=path  QWEN38_FAKE_DEPTH=D  QWEN38_GEN=n (default 16)  QWEN38_SPLITS=k (0 = wave rule)
//   env QWEN38_CTK/QWEN38_CTV override the serving defaults (q8_0/q4_0). Skips cleanly without two cards.
#include "common/test_util.h"

#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/uploader.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

using namespace oblinfer;
namespace qwen = oblinfer::arch::qwen38;

namespace {

double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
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

}  // namespace

int main() {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  if (!have_two_cards()) {
    std::printf("skip: needs two sm_120 cards\n");
    return 0;
  }
  const char* snap_env = std::getenv("QWEN38_SNAPSHOT");
  std::string fallback =
      "/DATA/llm/huggingface/hub/models--RadixArk--DaisyRose-27B-NVFP4/snapshots/"
      "d7a485994f1cc0c756efb9f157a9842b2df703fc";
  const std::string snapshot = snap_env ? snap_env : fallback;
  if (!std::filesystem::exists(snapshot)) {
    std::printf("skip: no snapshot at %s\n", snapshot.c_str());
    return 0;
  }
  const int depth = std::atoi(std::getenv("QWEN38_FAKE_DEPTH") ? std::getenv("QWEN38_FAKE_DEPTH") : "1000");
  const int gen = std::atoi(std::getenv("QWEN38_GEN") ? std::getenv("QWEN38_GEN") : "16");

  qwen::TextArena arena;
  std::string error;
  const auto t0 = std::chrono::steady_clock::now();
  if (!qwen::upload_text_model(snapshot, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  qwen::Decoder dec;
  if (!dec.init(arena, depth + gen + 8, &error)) {
    std::printf("FAIL init: %s\n", error.c_str());
    return 1;
  }
  int tok = 1879;
  // Warm the step once (module loads, ring first-touch), then measure gen tokens at positions
  // depth..depth+gen-1 against the zero-filled deep cache.
  if (!dec.step(tok, depth, &tok, &error)) {
    std::printf("FAIL warm: %s\n", error.c_str());
    return 1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  double first_ms = 0.0;
  for (int i = 0; i < gen; ++i) {
    const auto ts = std::chrono::steady_clock::now();
    if (!dec.step(tok, depth + 1 + i, &tok, &error)) {
      std::printf("FAIL step %d: %s\n", i, error.c_str());
      return 1;
    }
    if (i == 0) first_ms = ms_between(ts, std::chrono::steady_clock::now());
  }
  const double total_ms = ms_between(t1, std::chrono::steady_clock::now());
  std::printf("decode %.1f tok/s (depth %d, gen %d, first %.2f ms, avg %.2f ms, splits %d)\n",
              gen * 1000.0 / total_ms, depth, gen, first_ms, total_ms / gen, dec.attn_splits());
  std::printf("exchange %.0f rounds/token, load %.1f s\n", double(dec.rounds()) / (gen + 1), load_s);
  qwen::free_text_arena(&arena);
  return 0;
}
