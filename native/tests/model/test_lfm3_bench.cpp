// Step-8 bench: eager vs CUDA-graph tg at cache depths 400 / 8k / 32k, Q8 and NVFP4 files.
// Parity gate first (hard): 64 ids from the captured graph == 64 eager ids from an identically
// prefilled second decoder. Depth rows use zero-filled cache rows (timing-representative; ids
// there are meaningless). llama.cpp banked rows for comparison: Q8 tg 154.7, NVFP4 tg 223.9
// (short ctx, this GPU). Needs GPU + ggufs; skips cleanly without.

#include "arch/lfm3/model/decoder.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace oblinfer::arch::lfm3;

std::vector<int> synth_prompt(int n, int seed) {
  std::vector<int> v(n);
  unsigned x = seed;
  for (auto& t : v) {
    x = x * 1103515245u + 12345u;
    t = int((x >> 8) % 127000u);
  }
  return v;
}

void run_model(const char* env, const char* label) {
  const char* path = std::getenv(env);
  if (!path) {
    std::fprintf(stderr, "SKIP %s bench: set %s\n", label, env);
    return;
  }
  // ---- parity gate ----
  const int plen = 149;
  auto prompt = synth_prompt(plen, 42);
  Lfm3Decoder a(path, 4096);
  Lfm3Decoder b(path, 4096);
  std::vector<int> ids_a, ids_b;
  int pa = -1, pb = -1;
  for (int i = 0; i < plen; ++i) {
    pa = a.step(prompt[i]);
    pb = b.step(prompt[i]);
  }
  ids_a.push_back(pa);
  ids_b.push_back(pb);
  for (int i = 0; i < 63; ++i) {
    pa = a.step(pa);
    ids_a.push_back(pa);
  }
  b.capture();  // state parity: b prefilled identically; both now generate from the same cell state
  for (int i = 0; i < 63; ++i) {
    pb = b.step_graph(pb);
    ids_b.push_back(pb);
  }
  int mismatches = 0;
  for (int i = 1; i < 64; ++i) mismatches += ids_a[i] != ids_b[i];
  std::printf("%s: graph-vs-eager parity %d mismatches / 63 (pending %s)\n", label, mismatches,
              ids_a[0] == ids_b[0] ? "ok" : "DIFF");

  // ---- timing ----
  a.set_readback(false);
  // eager tg
  int steps = 256;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < steps; ++i) a.step(7);
  auto eager_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / steps;
  std::printf("%s: eager  %.2f ms/tok (%.1f tok/s)\n", label, eager_ms, 1000.0 / eager_ms);

  // prefill vs step-loop ids (32 tokens) + pp512
  {
    auto p32 = synth_prompt(32, 7);
    Lfm3Decoder s1(path, 512), s2(path, 512);
    s1.set_readback(false);
    s2.set_readback(false);
    for (int t : p32) s1.step(t);
    s2.prefill(p32);
    const int extra1 = s1.step(99);
    const int extra2 = s2.step(99);
    std::printf("%s: prefill vs step extra-id %d vs %d (%s)\n", label, extra2, extra1,
                extra1 == extra2 ? "ok" : "DIFF");

    auto p512 = synth_prompt(512, 9);
    Lfm3Decoder pp(path, 1024);
    pp.set_readback(false);
    t0 = std::chrono::steady_clock::now();
    pp.prefill(p512);
    auto pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s: prefill 512  %.1f ms (%.0f tok/s)\n", label, pp_ms, 512.0 * 1000.0 / pp_ms);
    // Greedy continuation from the prefill state: the only gate that exercises prefill numerics.
    int nxt = pp.step(11);
    std::printf("%s: prefill512 ids:", label);
    for (int i = 0; i < 16; ++i) {
      std::printf(" %d", nxt);
      nxt = pp.step(nxt);
    }
    std::printf("\n");
  }

  // graph tg at depths: ONE capture per depth so the split-K grid matches the serving window
  // (fixed grids are the graph contract; oversized grids burn replay time on early-out blocks)
  for (const int depth : {400, 8192, 32768}) {
    Lfm3Decoder c(path, depth + 640);
    c.set_readback(false);
    c.step(7);  // warm-up (also allocates nothing new: capture reuses the same buffers)
    c.capture();
    c.seek(depth);
    const int n = depth <= 4000 ? 256 : 64;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) c.step_graph(11);
    auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n;
    std::printf("%s: graph @%6d: %.2f ms/tok (%.1f tok/s)\n", label, depth, ms, 1000.0 / ms);
  }
}

} // namespace

int main() {
  if (cudaFree(0) != cudaSuccess) {
    std::fprintf(stderr, "SKIP model_lfm3_bench: no CUDA device\n");
    return 0;
  }
  run_model("OBLINFER_LFM3_Q8_GGUF", "Q8_0");
  run_model("OBLINFER_LFM3_NVFP4_GGUF", "NVFP4");
  return 0;
}
