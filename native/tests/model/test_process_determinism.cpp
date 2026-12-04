// The cross-process determinism canary (plans/20261204_decode-nondeterminism-fix.md FIX-C2): two fresh
// processes of this binary build the synthetic model (the model_runtime setup, synthetic_model.h), generate
// the same fixed 100-token-prompt greedy 32-token stream and print `IDS <sha256>`. The parent mode
// re-executes `<self> --child` twice and PASSes iff both children exit 0 and their hashes are equal. This
// is the exact shape of the reported defect (the prefill FP8 GEMM algo was picked by per-instance
// wall-time, so fresh processes took different greedy trajectories from the first decoded token).
// Single device, < 2 GB of GPU memory, no model files: runs in the default ctest set; exits 77 (skip)
// only when no GPU is usable. OBLINFER_PREFILL_FP8_AUTOTUNE is never honoured here - the canary asserts
// the default deterministic path.
#include "common/test_util.h"
#include "synthetic_model.h"
#include "model/runtime.h"
#include "oblinfer/generator.h"

#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::test;
namespace model = oblinfer::model;

namespace {

// SHA-256 (FIPS 180-4), compact - the child hashes its id stream for the parent's comparison.
struct Sha256 {
  // the FIPS 180-4 initial hash values; each slot holds one 32-bit state word in its high half
  std::uint64_t h[8] = {0x6a09e667ull << 32, 0xbb67ae85ull << 32, 0x3c6ef372ull << 32, 0xa54ff53aull << 32,
                        0x510e527full << 32, 0x9b05688cull << 32, 0x1f83d9abull << 32, 0x5be0cd19ull << 32};
  std::array<std::uint8_t, 64> buf{};
  std::uint64_t len = 0;
  std::size_t fill = 0;

  static std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

  void block(const std::uint8_t* p) {
    static constexpr std::uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (std::uint32_t(p[i * 4]) << 24) | (std::uint32_t(p[i * 4 + 1]) << 16) |
             (std::uint32_t(p[i * 4 + 2]) << 8) | std::uint32_t(p[i * 4 + 3]);
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = std::uint32_t(h[0] >> 32), b = std::uint32_t(h[1] >> 32), c = std::uint32_t(h[2] >> 32),
                   d = std::uint32_t(h[3] >> 32), e = std::uint32_t(h[4] >> 32), f = std::uint32_t(h[5] >> 32),
                   g = std::uint32_t(h[6] >> 32), hh = std::uint32_t(h[7] >> 32);
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ (~e & g);
      const std::uint32_t t1 = hh + S1 + ch + K[i] + w[i];
      const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    // 32-bit modular add into the high half of each slot
    const std::uint32_t add[8] = {a, b, c, d, e, f, g, hh};
    for (int i = 0; i < 8; ++i)
      h[i] = (std::uint64_t(std::uint32_t(std::uint32_t(h[i] >> 32) + add[i])) << 32) | (h[i] & 0xffffffffull);
  }
  void update(const void* data, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    len += n;
    while (n--) {
      buf[fill++] = *p++;
      if (fill == 64) block(buf.data()), fill = 0;
    }
  }
  std::string hex() {
    const std::uint64_t bits = len * 8;
    const std::uint8_t pad = 0x80;
    update(&pad, 1);
    const std::uint8_t zero = 0;
    while (fill != 56) update(&zero, 1);
    std::array<std::uint8_t, 8> tail{};
    for (int i = 0; i < 8; ++i) tail[i] = std::uint8_t(bits >> (56 - 8 * i));
    update(tail.data(), 8);
    char out[65];
    static constexpr char digits[] = "0123456789abcdef";
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 8; ++j) out[i * 8 + j] = digits[(h[i] >> (60 - 4 * j)) & 0xf];
    out[64] = '\0';
    return out;
  }
};

// The fixed greedy run: 100-token synthetic prompt, 32 tokens, the model_runtime options.
std::vector<std::int32_t> greedy_stream() {
  model::RuntimeOptions opt;
  opt.max_ctx = 2048;
  opt.kv_fp8 = true;
  opt.prefill_chunk = 64;
  cudaStream_t s0;
  OBLINFER_TEST_CUDA(cudaStreamCreate(&s0));
  model::Weights w = synth::synthetic_weights(s0);
  OBLINFER_TEST_CUDA(cudaStreamDestroy(s0));
  const auto gen = model::make_generator(opt, std::move(w), model::load_ablation({}));
  Rng r(5);  // the model_runtime prompt
  std::vector<std::int32_t> prompt(100);
  for (auto& t : prompt) t = std::int32_t(r.next() % synth::kVocab);
  model::Sampling greedy;
  greedy.temperature = 0.f;
  std::vector<std::int32_t> out;
  gen->generate(prompt, 32, greedy, {}, [&](std::span<const std::int32_t> t) {
    out.insert(out.end(), t.begin(), t.end());
    return true;
  });
  return out;
}

int child() {
  if (skip_without_gpu()) return kSkip;
  std::size_t free_b = 0, total = 0;
  OBLINFER_TEST_CUDA(cudaMemGetInfo(&free_b, &total));
  if (free_b < (std::size_t(7) << 28)) {  // the model_runtime floor, peak use ~1.6 GB
    std::printf("skip: %.2f GB of GPU memory free, need 1.75\n", double(free_b) / (1 << 30));
    return kSkip;
  }
  std::vector<std::int32_t> ids;
  try {
    ids = greedy_stream();
  } catch (const std::exception& e) {
    if (is_out_of_memory(e)) {
      std::printf("skip: no VRAM for the synthetic model: %s\n", e.what());
      return kSkip;
    }
    std::fprintf(stderr, "child: generation failed: %s\n", e.what());
    return 1;
  }
  if (ids.size() != 32) {
    std::fprintf(stderr, "child: expected 32 tokens, got %zu\n", ids.size());
    return 1;
  }
  Sha256 h;
  h.update(ids.data(), ids.size() * sizeof(std::int32_t));
  std::printf("IDS %s\n", h.hex().c_str());
  std::fflush(stdout);
  return 0;
}

// One fresh child process: returns its exit code and the IDS hash (empty when the child printed none).
int child_run(const std::string& exe, std::string& hash, std::string& output) {
  const std::string cmd = "\"" + exe + "\" --child 2>&1";
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) return -1;
  char line[4096];
  while (fgets(line, sizeof(line), p)) {
    output += line;
    if (std::string(line).rfind("IDS ", 0) == 0) {
      std::string rest = line + 4;  // the hash, trimmed
      while (!rest.empty() && (rest.back() == '\n' || rest.back() == '\r')) rest.pop_back();
      hash = rest;
    }
  }
  const int st = pclose(p);
  return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

}  // namespace

int main(int argc, char** argv) {
  // the canary runs the default deterministic selection; a bench autotune override never applies
  unsetenv("OBLINFER_PREFILL_FP8_AUTOTUNE");
  if (argc > 1 && std::string(argv[1]) == "--child") return child();
  if (skip_without_gpu()) return kSkip;

  std::string exe;
  if (std::array<char, 4096> link{}; readlink("/proc/self/exe", link.data(), link.size() - 1) > 0)
    exe = link.data();
  else
    exe = argv[0];

  bool ok = true;
  std::string h1, h2;
  for (int i = 0; i < 2; ++i) {
    std::string hash, output;
    const int code = child_run(exe, hash, output);
    std::printf("--- child %d: exit %d\n%s", i + 1, code, output.c_str());
    if (code == kSkip) {  // the canary cannot score itself without a usable GPU
      std::printf("skip: child found no usable GPU/VRAM\n");
      return kSkip;
    }
    ok &= code == 0 && !hash.empty();
    if (i == 0)
      h1 = hash;
    else
      h2 = hash;
  }
  ok &= h1 == h2;
  std::printf("%s two fresh processes emit the same greedy id stream (%s%s)\n", ok ? "PASS" : "FAIL",
              h1.empty() ? "-" : h1.c_str(), ok ? "" : (h2.empty() ? " vs <missing>" : (" vs " + h2).c_str()));
  std::fflush(stdout);
  return ok ? 0 : 1;
}
