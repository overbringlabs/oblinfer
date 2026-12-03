// Chunked prefill must hand off to step() exactly: same next-token logits for aligned and ragged chunks.
#include "arch/nemotron_h/model/config.h"
#include "arch/nemotron_h/model/decoder.h"
#include "arch/nemotron_h/model/prefill.h"
#include "arch/nemotron_h/model/uploader.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::arch::nemotron_h;

namespace {

bool ok = true;

void expect(bool c, const std::string& what) {
  if (!c) {
    std::printf("FAIL %s\n", what.c_str());
    ok = false;
  }
}

std::vector<int32_t> make_ids(int n) {
  std::vector<int32_t> ids(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) ids[static_cast<std::size_t>(i)] = 1 + ((i * 37 + 11) % (VOCAB - 1));
  return ids;
}

std::vector<float> step_logits(const std::filesystem::path& dir, const ResolvedConfig& cfg,
                               const std::vector<int32_t>& ids, int32_t next) {
  WeightBlock block;
  std::string error;
  if (!upload_nemotron_model(dir, cfg, 1, &block, &error)) throw std::runtime_error(error);
  NemotronDecoder decoder(std::move(block), cfg, 1);
  std::vector<float> logits;
  for (std::size_t i = 0; i < ids.size(); ++i) decoder.step(ids[i], static_cast<std::int64_t>(i), &logits);
  decoder.step(next, static_cast<std::int64_t>(ids.size()), &logits);
  return logits;
}

std::vector<float> prefill_logits(const std::filesystem::path& dir, const ResolvedConfig& cfg,
                                  const std::vector<int32_t>& ids, int32_t next, int chunk, int* chunks) {
  WeightBlock block;
  std::string error;
  if (!upload_nemotron_model(dir, cfg, 1, &block, &error)) throw std::runtime_error(error);
  NemotronDecoder decoder(std::move(block), cfg, 1);
  const PrefillStats stats = prefill_chunked(&decoder, ids, 0, chunk, nullptr);
  *chunks = stats.chunks;
  std::vector<float> logits;
  decoder.step(next, static_cast<std::int64_t>(ids.size()), &logits);
  return logits;
}

float max_abs(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return INFINITY;
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

void compare(const std::filesystem::path& dir, const ResolvedConfig& cfg, int n, int chunk) {
  const auto ids = make_ids(n);
  const auto want = step_logits(dir, cfg, ids, 42);
  int chunks = -1;
  const auto got = prefill_logits(dir, cfg, ids, 42, chunk, &chunks);
  expect(chunks == (n + chunk - 1) / chunk, "prefill chunk count at n=" + std::to_string(n));
  const float diff = max_abs(want, got);
  expect(diff <= 5e-2f, "prefill/step logits at n=" + std::to_string(n) + " max=" + std::to_string(diff));
}

}  // namespace

int main() {
  const char* dir = std::getenv("NEMOTRON_H_SNAPSHOT");
  if (dir == nullptr) {
    std::printf("skip: NEMOTRON_H_SNAPSHOT not set\n");
    return 77;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
    std::printf("skip: need two GPUs\n");
    return 77;
  }
  try {
    const ResolvedConfig cfg = resolve_config(dir);
    compare(dir, cfg, 512, 128);
    compare(dir, cfg, 1003, 128);
    compare(dir, cfg, 1024, 128);

    const std::int64_t edge = 1048576 - 1024;
    expect(prefill_bounds_ok(cfg, edge, 1024), "Lightning accepts the last 1024 positions");
    const char* bolt_dir = std::getenv("NEMOTRON_H_BOLT_CONFIG");
    const std::filesystem::path bolt = bolt_dir != nullptr
                                           ? std::filesystem::path(bolt_dir)
                                           : std::filesystem::path(
                                                 "/mnt/nvme/llm/huggingface/hub/"
                                                 "models--nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB/"
                                                 "snapshots/e0590ed2f3a564fd99725d9d891cb09deb7cc201");
    if (std::filesystem::exists(bolt / "config.json")) {
      const ResolvedConfig bolt_cfg = resolve_config(bolt);
      expect(!prefill_bounds_ok(bolt_cfg, edge, 1024), "Bolt rejects the Lightning edge position");
    } else {
      std::printf("skip: Bolt config not present\n");
    }
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    ok = false;
  }
  std::printf("%s nemotron_h prefill\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
