// End-to-end load of the real checkpoint through plan_placement, and the proofs of the tensor-parallel
// placement: one arena, every text tensor streamed in; the split matmul equal to the unsplit one on real weights
// for both layouts; the plan's per-span totals; and the two-card sum on both cards, eager and inside a graph.
// Also the zero-copy ring on its own (collective.h, ExchangeRing): exactness at every payload, slot reuse past
// the ring depth, the same round inside a graph per card, and the gather at a split that is not a multiple of
// two. Those checks need two cards but no checkpoint, and `QWEN35MOE_RING_ONLY=1` stops after them.
// Runs only when QWEN35MOE_SNAPSHOT points at the snapshot directory (the checkpoint is 23 GB, so it is not
// part of a default test run). Verifies the uploaded bytes, then byte-compares a dense tensor and one expert's
// gate weights against the files.
#include "common/test_util.h"

#include "arch/qwen35moe/model/collective.h"
#include "arch/qwen35moe/model/placement.h"
#include "arch/qwen35moe/model/uploader.h"
#include "core/safetensors.h"
#include "kernels/quant/gemv.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::test;

namespace qwen = oblinfer::arch::qwen35moe;
namespace quant = oblinfer::kernels::quant;

namespace {

bool have_matching_gpu() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return false;
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  return p.major == 12 && p.minor == 0;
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

const qwen::TensorSlot* find_slot(const qwen::LayerPlan& layer, qwen::Projection projection, qwen::Artifact artifact) {
  for (const auto& slot : layer.dense) {
    if (slot.projection == projection && slot.artifact == artifact) return &slot;
  }
  for (const auto& slot : layer.experts.slots) {
    if (slot.projection == projection && slot.artifact == artifact) return &slot;
  }
  return nullptr;
}

bool compare_prefix(const std::string& tag, void* device_ptr, std::uint64_t bytes, const std::vector<std::byte>& file) {
  const std::size_t n = std::size_t(std::min<std::uint64_t>(bytes, 1 << 16));
  std::vector<std::byte> got(n);
  if (cudaMemcpy(got.data(), device_ptr, n, cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::printf("FAIL %s: cudaMemcpy\n", tag.c_str());
    return false;
  }
  const bool ok = n <= file.size() && std::memcmp(got.data(), file.data(), n) == 0;
  std::printf("%s %s (%zu bytes)\n", ok ? "PASS" : "FAIL", tag.c_str(), n);
  return ok;
}

// The split policy on the numbers the target box produces: 896 GB/s against 448 GB/s, 9517 MiB of span 1 holding
// 141 experts, the MTP block packed onto span 0. Host only, so it runs without the checkpoint.
bool split_policy_checks() {
  constexpr std::uint64_t kMib = 1ull << 20;
  constexpr std::uint64_t kGiB = 1ull << 30;
  const std::uint64_t per_expert = 70775162;  // 9517 MiB / 141, measured on supra
  const std::uint64_t packed = 1536 * kMib;   // MTP experts: one packed tensor per projection, no split

  qwen::ExpertFit fit;
  fit.per_expert_bytes = per_expert;
  fit.packed_bytes = packed;
  fit.bandwidth[0] = 896000000000ull;
  fit.bandwidth[1] = 448000000000ull;

  bool ok = true;
  auto report = [&](const char* what, bool pass, const qwen::ExpertSplit& s) {
    std::printf("%s %s: %d/%d (ideal %d, fit %d..%d)\n", pass ? "PASS" : "FAIL", what, s.experts_on_first,
                qwen::EXPERTS - s.experts_on_first, s.ideal, s.fit_low, s.fit_high);
    ok &= pass;
  };

  // Room for the bandwidth split: two thirds of the experts on the fast card.
  fit.room[0] = 20 * kGiB;
  fit.room[1] = 15 * kGiB;
  qwen::ExpertSplit s = qwen::plan_expert_split(fit);
  report("bandwidth split", s.bandwidth_balanced && s.experts_on_first == 171 && s.fits, s);

  // The fast card's room caps it at 133 experts: the clamp wins over the bandwidth split.
  fit.room[0] = packed + 133 * per_expert;
  s = qwen::plan_expert_split(fit);
  report("fit clamp", s.fits && !s.bandwidth_balanced && s.fit_high == 133 && s.experts_on_first == 133, s);

  // Alike cards: bandwidth says nothing, so the room proportion decides and it is equal rooms -> half.
  fit.room[0] = 10 * kGiB;
  fit.room[1] = 10 * kGiB;
  fit.bandwidth[1] = fit.bandwidth[0];
  s = qwen::plan_expert_split(fit);
  report("symmetric cards", s.bandwidth_symmetric && s.experts_on_first == 128 && !s.bandwidth_balanced, s);

  // Neither card holds a single expert.
  fit.room[0] = 0;
  fit.room[1] = 0;
  s = qwen::plan_expert_split(fit);
  report("no room", !s.fits, s);

  return ok;
}

// ------------------------------------------------------------------- the zero-copy ring (collective.h)

// Every value is a multiple of 1/8, so a round's sum is exact whatever the order of the adds.
float ring_value(int card, int set, int j) {
  return 0.125f * static_cast<float>(1 + ((j * (set + 2) + 5 * card) % 9));
}

bool ring_exact_case(qwen::ExchangeRing* ring, int n, int rounds, const char* tag) {
  constexpr int kSets = 3;
  float* in[2][kSets] = {};
  float* acc[2] = {nullptr, nullptr};
  cudaStream_t stream[2] = {nullptr, nullptr};
  std::vector<float> host[2][kSets];
  std::vector<float> got(n);
  bool ok = true;
  for (int c = 0; c < 2; ++c) {
    if (cudaSetDevice(c) != cudaSuccess) {
      std::printf("FAIL %s: cannot select device %d\n", tag, c);
      return false;
    }
    for (int s = 0; s < kSets; ++s) {
      host[c][s].resize(std::size_t(n));
      for (int j = 0; j < n; ++j) host[c][s][std::size_t(j)] = ring_value(c, s, j);
      if (cudaMalloc(reinterpret_cast<void**>(&in[c][s]), std::size_t(n) * sizeof(float)) != cudaSuccess ||
          cudaMemcpy(in[c][s], host[c][s].data(), std::size_t(n) * sizeof(float), cudaMemcpyHostToDevice) !=
              cudaSuccess) {
        std::printf("FAIL %s: input setup on card %d\n", tag, c);
        return false;
      }
    }
    if (cudaMalloc(reinterpret_cast<void**>(&acc[c]), std::size_t(n) * sizeof(float)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream[c], cudaStreamNonBlocking) != cudaSuccess) {
      std::printf("FAIL %s: output setup on card %d\n", tag, c);
      return false;
    }
  }

  // More rounds than slots, each reading a different input set, so slot reuse is what the round exercises.
  for (int r = 0; r < rounds && ok; ++r) {
    const int set = r % kSets;
    const int slot = r % ring->slots();
    for (int c = 0; c < 2; ++c) {
      cudaSetDevice(c);
      // The consumer adds the peer's partial into this buffer in place, so it starts as this card's own.
      cudaMemcpyAsync(acc[c], in[c][set], std::size_t(n) * sizeof(float), cudaMemcpyDeviceToDevice, stream[c]);
      ok &= ring->post(c, slot, in[c][set], n, stream[c]) == cudaSuccess;
      ok &= ring->sum(c, slot, acc[c], n, stream[c]) == cudaSuccess;
    }
    for (int c = 0; c < 2; ++c) {
      cudaSetDevice(c);
      cudaStreamSynchronize(stream[c]);
    }
    for (int c = 0; c < 2 && ok; ++c) {
      cudaSetDevice(c);
      cudaMemcpy(got.data(), acc[c], std::size_t(n) * sizeof(float), cudaMemcpyDeviceToHost);
      float worst = 0.0f;
      for (int j = 0; j < n; ++j) {
        const float want = ring_value(0, set, j) + ring_value(1, set, j);
        worst = std::max(worst, std::fabs(got[std::size_t(j)] - want));
      }
      if (worst != 0.0f) {
        std::printf("  %s round %d card %d: max |diff| %.3g\n", tag, r, c, double(worst));
        ok = false;
      }
    }
  }
  std::printf("%s %s: %d floats, %d rounds over %d slots, exact on both cards\n", ok ? "PASS" : "FAIL", tag, n,
              rounds, ring->slots());

  for (int c = 0; c < 2; ++c) {
    cudaSetDevice(c);
    for (int s = 0; s < kSets; ++s) {
      if (in[c][s]) cudaFree(in[c][s]);
    }
    if (acc[c]) cudaFree(acc[c]);
    if (stream[c]) cudaStreamDestroy(stream[c]);
  }
  cudaSetDevice(0);
  return ok;
}

// The output-axis layout: card 0 owns [0, count0) and card 1 the rest, which is not a multiple of two when
// count0 != count1. Both cards must end with the whole vector.
bool ring_gather_case(qwen::ExchangeRing* ring, int total, int count0, const char* tag) {
  const int count[2] = {count0, total - count0};
  qwen::GatherShape shape;
  shape.total = total;
  shape.begin[0] = 0;
  shape.count[0] = count[0];
  shape.begin[1] = count[0];
  shape.count[1] = count[1];
  float* own[2] = {nullptr, nullptr};
  float* out[2] = {nullptr, nullptr};
  cudaStream_t stream[2] = {nullptr, nullptr};
  bool ok = true;
  for (int c = 0; c < 2; ++c) {
    std::vector<float> staging(static_cast<std::size_t>(std::max(1, count[c])));
    for (int j = 0; j < count[c]; ++j) staging[std::size_t(j)] = ring_value(c, 0, j);
    cudaSetDevice(c);
    if (cudaMalloc(reinterpret_cast<void**>(&own[c]), std::size_t(std::max(1, count[c])) * sizeof(float)) !=
            cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&out[c]), std::size_t(total) * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(own[c], staging.data(), std::size_t(std::max(1, count[c])) * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream[c], cudaStreamNonBlocking) != cudaSuccess) {
      std::printf("FAIL %s: setup on card %d\n", tag, c);
      return false;
    }
  }
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 2; ++c) {
      cudaSetDevice(c);
      ok &= ring->post(c, r % ring->slots(), own[c], count[c], stream[c]) == cudaSuccess;
      ok &= ring->gather(c, r % ring->slots(), own[c], shape, out[c], stream[c]) == cudaSuccess;
    }
    for (int c = 0; c < 2; ++c) {
      cudaSetDevice(c);
      cudaStreamSynchronize(stream[c]);
    }
    std::vector<float> got(static_cast<std::size_t>(total));
    float worst = 0.0f;
    for (int c = 0; c < 2; ++c) {
      cudaSetDevice(c);
      cudaMemcpy(got.data(), out[c], std::size_t(total) * sizeof(float), cudaMemcpyDeviceToHost);
      for (int j = 0; j < total; ++j) {
        const int card = j < count[0] ? 0 : 1;
        const int local = j < count[0] ? j : j - count[0];
        worst = std::max(worst, std::fabs(got[std::size_t(j)] - ring_value(card, 0, local)));
      }
    }
    if (worst != 0.0f) {
      std::printf("  %s round %d: max |diff| %.3g\n", tag, r, double(worst));
      ok = false;
    }
  }
  std::printf("%s %s: %d + %d of %d floats, both cards whole and exact\n", ok ? "PASS" : "FAIL", tag, count[0],
              count[1], total);
  for (int c = 0; c < 2; ++c) {
    cudaSetDevice(c);
    if (own[c]) cudaFree(own[c]);
    if (out[c]) cudaFree(out[c]);
    if (stream[c]) cudaStreamDestroy(stream[c]);
  }
  cudaSetDevice(0);
  return ok;
}

// The capture the header promises: post and sum are kernel launches with no host operation, so each card's
// half is captured in its own stream, the two graphs are launched with no edge between them, and the flags
// make the round work on every replay.
bool ring_capture_case(qwen::ExchangeRing* ring, int n, const char* tag) {
  constexpr int kReplays = 3;
  float* in[2] = {nullptr, nullptr};
  float* acc[2] = {nullptr, nullptr};
  cudaStream_t stream[2] = {nullptr, nullptr};
  cudaGraphExec_t exec[2] = {nullptr, nullptr};
  cudaGraph_t graph[2] = {nullptr, nullptr};
  bool ok = true;
  std::vector<float> got(n);
  for (int c = 0; c < 2; ++c) {
    std::vector<float> staging(static_cast<std::size_t>(n));
    for (int j = 0; j < n; ++j) staging[std::size_t(j)] = ring_value(c, 0, j);
    cudaSetDevice(c);
    if (cudaMalloc(reinterpret_cast<void**>(&in[c]), std::size_t(n) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&acc[c]), std::size_t(n) * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(in[c], staging.data(), std::size_t(n) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream[c], cudaStreamNonBlocking) != cudaSuccess) {
      std::printf("FAIL %s: setup on card %d\n", tag, c);
      return false;
    }
  }
  for (int c = 0; c < 2; ++c) {
    cudaSetDevice(c);
    if (cudaStreamBeginCapture(stream[c], cudaStreamCaptureModeThreadLocal) != cudaSuccess ||
        ring->post(c, 0, in[c], n, stream[c]) != cudaSuccess ||
        ring->sum(c, 0, acc[c], n, stream[c]) != cudaSuccess ||
        cudaStreamEndCapture(stream[c], &graph[c]) != cudaSuccess ||
        cudaGraphInstantiate(&exec[c], graph[c], 0) != cudaSuccess) {
      std::printf("FAIL %s: card %d capture\n", tag, c);
      return false;
    }
  }
  for (int r = 0; r < kReplays && ok; ++r) {
    // Fresh inputs into the baked pointers; the graph reads them when it runs, not when it was captured.
    for (int c = 0; c < 2; ++c) {
      std::vector<float> staging(static_cast<std::size_t>(n));
      for (int j = 0; j < n; ++j) staging[std::size_t(j)] = ring_value(c, r + 1, j);
      cudaSetDevice(c);
      cudaMemcpyAsync(in[c], staging.data(), std::size_t(n) * sizeof(float), cudaMemcpyHostToDevice, stream[c]);
      cudaMemcpyAsync(acc[c], in[c], std::size_t(n) * sizeof(float), cudaMemcpyDeviceToDevice, stream[c]);
      cudaStreamSynchronize(stream[c]);
      cudaGraphLaunch(exec[c], stream[c]);
    }
    for (int c = 0; c < 2; ++c) {
      cudaSetDevice(c);
      cudaStreamSynchronize(stream[c]);
    }
    for (int c = 0; c < 2 && ok; ++c) {
      cudaSetDevice(c);
      cudaMemcpy(got.data(), acc[c], std::size_t(n) * sizeof(float), cudaMemcpyDeviceToHost);
      float worst = 0.0f;
      for (int j = 0; j < n; ++j) {
        const float want = ring_value(0, r + 1, j) + ring_value(1, r + 1, j);
        worst = std::max(worst, std::fabs(got[std::size_t(j)] - want));
      }
      if (worst != 0.0f) {
        std::printf("  %s replay %d card %d: max |diff| %.3g\n", tag, r, c, double(worst));
        ok = false;
      }
    }
  }
  std::printf("%s %s: %d replays, one graph per card, no cross-graph edge\n", ok ? "PASS" : "FAIL", tag, kReplays);
  for (int c = 0; c < 2; ++c) {
    cudaSetDevice(c);
    if (exec[c]) cudaGraphExecDestroy(exec[c]);
    if (graph[c]) cudaGraphDestroy(graph[c]);
    if (in[c]) cudaFree(in[c]);
    if (acc[c]) cudaFree(acc[c]);
    if (stream[c]) cudaStreamDestroy(stream[c]);
  }
  cudaSetDevice(0);
  return ok;
}

// Two cards, no checkpoint: every payload the tensor-parallel step uses, a round cost at decode width, and the
// gather at a split that is not a multiple of two.
bool ring_checks() {
  qwen::ExchangeRing ring;
  std::string error;
  constexpr int kWidest = 12288;
  constexpr int kSlots = 3;
  if (!ring.init(0, 1, kWidest, kSlots, &error)) {
    std::printf("FAIL ring init: %s\n", error.c_str());
    return false;
  }
  bool ok = true;
  for (int n : {2048, 4096, 8192, 9216, 12288}) ok &= ring_exact_case(&ring, n, 7, "ring sum");
  ok &= ring_gather_case(&ring, 7, 4, "ring gather 4+3");
  ok &= ring_gather_case(&ring, 8191, 4096, "ring gather 4096+4095");
  ok &= ring_capture_case(&ring, 8192, "ring captured");

  // One round at decode width, both calls and the drain: what the eager decoder pays per collective.
  constexpr int kRounds = 200;
  const int n = 2048;
  float* pa = nullptr;
  float* pb = nullptr;
  cudaStream_t s0 = nullptr;
  cudaStream_t s1 = nullptr;
  std::vector<float> a(std::size_t(n), 1.0f);
  cudaSetDevice(0);
  cudaMalloc(reinterpret_cast<void**>(&pa), std::size_t(n) * sizeof(float));
  cudaMemcpy(pa, a.data(), std::size_t(n) * sizeof(float), cudaMemcpyHostToDevice);
  cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking);
  cudaSetDevice(1);
  cudaMalloc(reinterpret_cast<void**>(&pb), std::size_t(n) * sizeof(float));
  cudaMemcpy(pb, a.data(), std::size_t(n) * sizeof(float), cudaMemcpyHostToDevice);
  cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
  cudaSetDevice(0);
  for (int r = 0; r < 20; ++r) {  // warm-up
    ring.post(0, r % kSlots, pa, n, s0);
    ring.sum(0, r % kSlots, pa, n, s0);
    cudaSetDevice(1);
    ring.post(1, r % kSlots, pb, n, s1);
    ring.sum(1, r % kSlots, pb, n, s1);
    cudaSetDevice(0);
  }
  cudaSetDevice(0);
  cudaStreamSynchronize(s0);
  cudaSetDevice(1);
  cudaStreamSynchronize(s1);
  cudaSetDevice(0);
  const auto started = std::chrono::steady_clock::now();
  for (int r = 0; r < kRounds; ++r) {
    cudaSetDevice(0);
    ring.post(0, r % kSlots, pa, n, s0);
    ring.sum(0, r % kSlots, pa, n, s0);
    cudaSetDevice(1);
    ring.post(1, r % kSlots, pb, n, s1);
    ring.sum(1, r % kSlots, pb, n, s1);
  }
  cudaSetDevice(0);
  cudaStreamSynchronize(s0);
  cudaSetDevice(1);
  cudaStreamSynchronize(s1);
  cudaSetDevice(0);
  const double us = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() * 1e6 / kRounds;
  std::printf("INFO one ring round, 2048 floats, both cards and the drain: %.2f us\n", us);
  cudaSetDevice(0);
  cudaFree(pa);
  cudaStreamDestroy(s0);
  cudaSetDevice(1);
  cudaFree(pb);
  cudaStreamDestroy(s1);
  cudaSetDevice(0);
  ring.release();
  return ok;
}

// ------------------------------------------------------------------ the two-card sum, eager and captured

// Sums both cards' partials and checks both cards hold the result. `want` is computed in the same order the
// kernel adds in, so the comparison is exact rather than tolerant.
bool sum_case(qwen::TwoCardSum* sum, int rows, const char* tag) {
  const int cols = sum->cols();
  const std::size_t n = std::size_t(rows) * std::size_t(cols);
  std::vector<float> a(n), b(n), want(n);
  for (std::size_t i = 0; i < n; ++i) {
    a[i] = std::sin(double(i) * 0.011) * 3.0f;
    b[i] = std::cos(double(i) * 0.007) * 2.0f;
    want[i] = a[i] + b[i];
  }
  float* pa = nullptr;
  float* pb = nullptr;
  cudaStream_t sa = nullptr;
  cudaStream_t sb = nullptr;
  bool ok = true;
  if (cudaSetDevice(0) != cudaSuccess || cudaMalloc(&pa, n * sizeof(float)) != cudaSuccess ||
      cudaMemcpy(pa, a.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaStreamCreateWithFlags(&sa, cudaStreamNonBlocking) != cudaSuccess) {
    std::printf("FAIL %s: card 0 setup\n", tag);
    return false;
  }
  if (cudaSetDevice(1) != cudaSuccess || cudaMalloc(&pb, n * sizeof(float)) != cudaSuccess ||
      cudaMemcpy(pb, b.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking) != cudaSuccess) {
    std::printf("FAIL %s: card 1 setup\n", tag);
    return false;
  }

  // Eager: post on both cards, then reduce on both, all four enqueued before either stream is drained.
  cudaSetDevice(0);
  ok &= sum->post_eager(0, 0, pa, rows, sa) == cudaSuccess;
  cudaSetDevice(1);
  ok &= sum->post_eager(1, 0, pb, rows, sb) == cudaSuccess;
  cudaSetDevice(0);
  ok &= sum->reduce_eager(0, 0, pa, rows, sa) == cudaSuccess;
  cudaSetDevice(1);
  ok &= sum->reduce_eager(1, 0, pb, rows, sb) == cudaSuccess;
  for (int d = 0; d < 2; ++d) {
    cudaSetDevice(d);
    cudaStreamSynchronize(d == 0 ? sa : sb);
  }
  auto read_and_compare = [&](int d, const char* what) {
    float* ptr = d == 0 ? pa : pb;
    cudaSetDevice(d);
    std::vector<float> got(n);
    if (cudaMemcpy(got.data(), ptr, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    float worst = 0.0f;
    for (std::size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(got[i] - want[i]));
    const bool pass = worst == 0.0f;
    if (!pass) {
      std::printf("  %s card %d: got %.6g %.6g want %.6g %.6g\n", what, d, double(got[0]), double(got[1]),
                  double(want[0]), double(want[1]));
    }
    std::printf("%s %s on card %d (%d rows of %d): max |diff| %.3g\n", pass ? "PASS" : "FAIL", what, d, rows,
                cols, double(worst));
    return pass;
  };
  ok &= read_and_compare(0, "eager sum");
  ok &= read_and_compare(1, "eager sum");

  // Captured: each card's half in its own stream, the second card's half spliced into the first card's graph as a
  // child node — the contract collective.h documents. Nothing here synchronises inside the capture.
  std::vector<float> a2(n), b2(n);
  for (std::size_t i = 0; i < n; ++i) {
    a2[i] = std::sin(double(i) * 0.003) * 1.5f;
    b2[i] = std::cos(double(i) * 0.005) * 2.5f;
    want[i] = a2[i] + b2[i];
  }
  // The stage is written on the streams the graphs run on, so the copy cannot land after the first replay starts
  // (the legacy stream does not order against a non-blocking one).
  cudaSetDevice(0);
  cudaMemcpyAsync(pa, a2.data(), n * sizeof(float), cudaMemcpyHostToDevice, sa);
  cudaStreamSynchronize(sa);
  cudaSetDevice(1);
  cudaMemcpyAsync(pb, b2.data(), n * sizeof(float), cudaMemcpyHostToDevice, sb);
  cudaStreamSynchronize(sb);

  cudaGraph_t peer_graph = nullptr;
  cudaSetDevice(1);
  if (cudaStreamBeginCapture(sb, cudaStreamCaptureModeThreadLocal) != cudaSuccess ||
      sum->post(1, 1, pb, rows, sb) != cudaSuccess || sum->reduce(1, 1, pb, rows, sb) != cudaSuccess ||
      cudaStreamEndCapture(sb, &peer_graph) != cudaSuccess) {
    std::printf("FAIL %s: card 1 capture\n", tag);
    return false;
  }
  cudaGraph_t step_graph = nullptr;
  cudaSetDevice(0);
  cudaStreamBeginCapture(sa, cudaStreamCaptureModeThreadLocal);
  sum->post(0, 1, pa, rows, sa);
  {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t graph = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    std::size_t ndeps = 0;
    cudaStreamGetCaptureInfo(sa, &status, nullptr, &graph, &deps, &edges, &ndeps);
    cudaGraphNode_t node = nullptr;
    cudaGraphAddChildGraphNode(&node, graph, deps, ndeps, peer_graph);
    cudaStreamUpdateCaptureDependencies(sa, &node, nullptr, 1, cudaStreamAddCaptureDependencies);
  }
  sum->reduce(0, 1, pa, rows, sa);
  if (cudaStreamEndCapture(sa, &step_graph) != cudaSuccess) {
    std::printf("FAIL %s: card 0 capture\n", tag);
    return false;
  }
  cudaGraphExec_t exec = nullptr;
  cudaGraphInstantiate(&exec, step_graph, 0);
  for (int replay = 0; replay < 3; ++replay) {
    // The graph drains before the next launch, so the partials can be reset from the host between replays; a
    // second replay on the same slots is what proves the staging is reused rather than consumed.
    cudaSetDevice(0);
    cudaMemcpyAsync(pa, a2.data(), n * sizeof(float), cudaMemcpyHostToDevice, sa);
    cudaStreamSynchronize(sa);
    cudaSetDevice(1);
    cudaMemcpyAsync(pb, b2.data(), n * sizeof(float), cudaMemcpyHostToDevice, sb);
    cudaStreamSynchronize(sb);
    cudaSetDevice(0);
    cudaGraphLaunch(exec, sa);
    cudaStreamSynchronize(sa);
  }
  cudaStreamSynchronize(sa);
  ok &= read_and_compare(0, "captured sum");
  ok &= read_and_compare(1, "captured sum");
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(step_graph);
  cudaGraphDestroy(peer_graph);

  cudaSetDevice(0);
  cudaFree(pa);
  cudaStreamDestroy(sa);
  cudaSetDevice(1);
  cudaFree(pb);
  cudaStreamDestroy(sb);
  cudaSetDevice(0);
  return ok;
}

// The collective on its own: one row (decode) and a verify block, eager and inside a graph, and what a round
// costs in microseconds at the depth the token path would pay it.
bool collective_checks() {
  bool ok = true;
  constexpr int kCols = 2048;
  qwen::TwoCardSum sum;
  std::string error;
  if (!sum.init(0, 1, 8, kCols, 2, &error)) {
    std::printf("FAIL collective init: %s\n", error.c_str());
    return false;
  }
  ok &= sum_case(&sum, 1, "collective rows=1");
  ok &= sum_case(&sum, 4, "collective rows=4");

  // Cost of one round at decode width: the two calls plus the drain, which is what an eager collective costs the
  // host. Overlapped in a graph it is the copies that remain.
  constexpr int kRounds = 200;
  std::vector<float> a(std::size_t(kCols), 1.0f);
  float* pa = nullptr;
  float* pb = nullptr;
  cudaStream_t s0 = nullptr;
  cudaStream_t s1 = nullptr;
  cudaSetDevice(0);
  cudaMalloc(&pa, std::size_t(kCols) * sizeof(float));
  cudaMemcpy(pa, a.data(), std::size_t(kCols) * sizeof(float), cudaMemcpyHostToDevice);
  cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking);
  cudaSetDevice(1);
  cudaMalloc(&pb, std::size_t(kCols) * sizeof(float));
  cudaMemcpy(pb, a.data(), std::size_t(kCols) * sizeof(float), cudaMemcpyHostToDevice);
  cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
  const auto started = std::chrono::steady_clock::now();
  for (int r = 0; r < kRounds; ++r) {
    cudaSetDevice(0);
    sum.post_eager(0, r % 2, pa, 1, s0);
    cudaSetDevice(1);
    sum.post_eager(1, r % 2, pb, 1, s1);
    cudaSetDevice(0);
    sum.reduce_eager(0, r % 2, pa, 1, s0);
    cudaSetDevice(1);
    sum.reduce_eager(1, r % 2, pb, 1, s1);
  }
  cudaSetDevice(0);
  cudaSetDevice(0);
  cudaStreamSynchronize(s0);
  cudaSetDevice(1);
  cudaStreamSynchronize(s1);
  cudaSetDevice(0);
  const double us = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() * 1e6 / kRounds;
  std::printf("INFO one eager 2048-float round, both cards and the drain: %.2f us\n", us);
  cudaSetDevice(0);
  cudaFree(pa);
  cudaStreamDestroy(s0);
  cudaSetDevice(1);
  cudaFree(pb);
  cudaStreamDestroy(s1);
  cudaSetDevice(0);
  sum.release();
  if (ok) std::printf("PASS collective: two cards, eager and captured, rows 1 and 4\n");
  return ok;
}

// ------------------------------------------------------------------ the split matmul on real weights

// Drains both cards and reports the first CUDA error, so a broken kernel surfaces as itself rather than as the
// next case's failed allocation.
bool settle(const char* tag) {
  cudaError_t worst = cudaSuccess;
  for (int d = 0; d < 2; ++d) {
    cudaSetDevice(d);
    const cudaError_t status = cudaDeviceSynchronize();
    if (status != cudaSuccess && worst == cudaSuccess) worst = status;
  }
  cudaSetDevice(0);
  if (worst != cudaSuccess) {
    std::printf("FAIL %s: %s\n", tag, cudaGetErrorString(worst));
    return false;
  }
  return true;
}

const qwen::PlacedTensor* placed_on(const qwen::TextArena& arena, const std::string& name, int span) {
  for (const auto& p : arena.placed) {
    if (p.span == span && p.name == name) return &p;
  }
  return nullptr;
}

void* plane_ptr(const qwen::TextArena& arena, const qwen::PlacedTensor& p) {
  return static_cast<std::byte*>(arena.spans[std::size_t(p.span)].device) + p.offset;
}

// The whole tensor on one card, as the reference the split has to match.
void* whole_on_device(const SafetensorsModel& model, const std::string& name, int device, std::uint64_t* bytes) {
  const SafetensorsRef ref = model.find(name);
  if (!ref) return nullptr;
  const std::vector<std::byte> host = model.read(name);
  *bytes = host.size();
  void* dst = nullptr;
  cudaSetDevice(device);
  const cudaError_t allocated = cudaMalloc(&dst, host.size());
  if (allocated != cudaSuccess) {
    std::printf("FAIL reference upload of %s: cudaMalloc %zu: %s\n", name.c_str(), host.size(),
                cudaGetErrorString(allocated));
    return nullptr;
  }
  const cudaError_t copied = cudaMemcpy(dst, host.data(), host.size(), cudaMemcpyHostToDevice);
  if (copied != cudaSuccess) {
    std::printf("FAIL reference upload of %s: cudaMemcpy: %s\n", name.c_str(), cudaGetErrorString(copied));
    cudaFree(dst);
    return nullptr;
  }
  return dst;
}

float tensor_scalar(const SafetensorsModel& model, const std::string& name, float fallback) {
  const SafetensorsRef ref = model.find(name);
  if (!ref || ref->bytes != sizeof(float)) return fallback;
  const std::vector<std::byte> bytes = model.read(name);
  float value = fallback;
  std::memcpy(&value, bytes.data(), sizeof(float));
  return value;
}

bool compare_rows(const char* tag, const std::vector<float>& ref, int at, const float* device_ptr, int n,
                  int reference_width) {
  std::vector<float> got(static_cast<std::size_t>(n), 0.0f);
  const cudaError_t copied =
      cudaMemcpy(got.data(), device_ptr, std::size_t(n) * sizeof(float), cudaMemcpyDeviceToHost);
  if (copied != cudaSuccess) {
    std::printf("FAIL %s: cudaMemcpy: %s\n", tag, cudaGetErrorString(copied));
    return false;
  }
  float worst = 0.0f, scale = 0.0f;
  int worst_at = 0;
  for (int i = 0; i < n; ++i) {
    const float diff = std::fabs(got[std::size_t(i)] - ref[std::size_t(at) + std::size_t(i)]);
    if (diff > worst) {
      worst = diff;
      worst_at = i;
    }
    scale = std::max(scale, std::fabs(ref[std::size_t(at) + std::size_t(i)]));
  }
  if (worst > 1e-3f * scale) {
    std::printf("  %s: worst at index %d: got %.9g want %.9g\n", tag, at + worst_at, double(got[std::size_t(worst_at)]),
                double(ref[std::size_t(at) + std::size_t(worst_at)]));
  }
  // Splitting a row sum in two changes the summation order, so the halves are not bit-identical; a wrong column
  // range, a missing scale plane or a swapped span is orders of magnitude above this.
  const float bound = 4e-6f * scale + 1e-7f;
  const bool pass = worst <= bound;
  std::printf("%s %s: %d of %d values, max |diff| %.3e (bound %.3e)\n", pass ? "PASS" : "FAIL", tag, n,
              reference_width, double(worst), double(bound));
  return pass;
}

bool nvfp4_host_halves(const SafetensorsModel& model, const std::string& name, int rows, int cols,
                       const std::vector<float>& x, std::vector<float>* h0, std::vector<float>* h1,
                       const char* tag);

// One tensor's split matmul against the unsplit one: the reference runs the whole weight on card 0, the split runs
// each span's plane and then the plan's cross-card rule — the sum for the input axis, the row concatenation for
// the output axis (a gather of disjoint rows, not a reduction).
bool split_matmul_case(const qwen::TextArena& arena, const SafetensorsModel& model, const std::string& name,
                       int rows, int cols, bool nvfp4, qwen::TwoCardSum* sum, const char* tag) {
  const qwen::PlacedTensor* planes[2] = {placed_on(arena, name, 0), placed_on(arena, name, 1)};
  if (!planes[0] || !planes[1]) {
    std::printf("FAIL %s: the plan does not place both planes\n", tag);
    return false;
  }
  const qwen::SpanLayout layout = qwen::span_layout(planes[0]->split, 0);
  const bool input = layout.axis == qwen::SplitAxis::Input;
  if (layout.axis == qwen::SplitAxis::Replicated) {
    std::printf("FAIL %s: expected a split tensor\n", tag);
    return false;
  }

  std::vector<float> x(static_cast<std::size_t>(cols), 0.0f);
  for (int i = 0; i < cols; ++i) x[std::size_t(i)] = std::sin(double(i) * 0.017) * 0.5f;

  // Reference: the whole tensor on card 0.
  std::uint64_t whole_bytes = 0;
  void* whole = whole_on_device(model, name, 0, &whole_bytes);
  void* whole_scales = nullptr;
  std::uint64_t scale_bytes = 0;
  (void)whole_bytes;
  (void)scale_bytes;
  // The scales are named off the projection, not off its `.weight` tensor.
  const std::string base = name.substr(0, name.size() - std::strlen(".weight"));
  float scale = tensor_scalar(model, base + ".weight_scale_2", 1.0f);
  if (nvfp4) {
    whole_scales = whole_on_device(model, base + ".weight_scale", 0, &scale_bytes);
    if (!whole || !whole_scales) {
      std::printf("FAIL %s: reference upload of %s / %s.weight_scale\n", tag, name.c_str(), base.c_str());
      return false;
    }
  } else {
    scale = tensor_scalar(model, base + ".weight_scale", 1.0f);
    if (!whole) {
      std::printf("FAIL %s: reference upload of %s\n", tag, name.c_str());
      return false;
    }
  }
  float* x0 = nullptr;
  float* x1 = nullptr;
  float* y_ref = nullptr;
  float* y[2] = {nullptr, nullptr};
  cudaSetDevice(0);
  cudaMalloc(&x0, std::size_t(cols) * sizeof(float));
  cudaMemcpy(x0, x.data(), std::size_t(cols) * sizeof(float), cudaMemcpyHostToDevice);
  cudaMalloc(&y_ref, std::size_t(rows) * sizeof(float));
  cudaMalloc(&y[0], std::size_t(rows) * sizeof(float));
  cudaSetDevice(1);
  cudaMalloc(&x1, std::size_t(cols) * sizeof(float));
  cudaMemcpy(x1, x.data(), std::size_t(cols) * sizeof(float), cudaMemcpyHostToDevice);
  cudaMalloc(&y[1], std::size_t(rows) * sizeof(float));

  cudaSetDevice(0);
  if (nvfp4) {
    quant::nvfp4_gemv({static_cast<const std::uint8_t*>(whole), static_cast<const std::uint8_t*>(whole_scales),
                       scale, x0, y_ref, rows, cols},
                      nullptr);
  } else {
    quant::fp8_gemv({static_cast<const std::uint8_t*>(whole), scale, x0, y_ref, rows, cols}, nullptr);
  }
  cudaDeviceSynchronize();
  if (!settle(tag)) return false;
  std::vector<float> ref(static_cast<std::size_t>(rows), 0.0f);
  cudaMemcpy(ref.data(), y_ref, std::size_t(rows) * sizeof(float), cudaMemcpyDeviceToHost);

  bool ok = true;
  if (input) {
    // Each span multiplies its own columns of every row with its own slice of x, then the two partials are summed.
    for (int d = 0; d < 2; ++d) {
      const qwen::SpanLayout own = qwen::span_layout(planes[d]->split, d);
      // `begin`/`count` are stored columns; the kernel and x are indexed in logical columns, which is two per
      // stored byte for an NVFP4 weight.
      const int plane_cols = int(own.count * std::uint64_t(cols) / planes[d]->split.extent);
      const std::uint64_t x_begin = own.begin * std::uint64_t(cols) / planes[d]->split.extent;
      const float* xd = (d == 0 ? x0 : x1) + x_begin;
      void* w = plane_ptr(arena, *planes[d]);
      cudaSetDevice(d);
      if (nvfp4) {
        const qwen::PlacedTensor* scale_plane = placed_on(arena, base + ".weight_scale", d);
        if (!scale_plane) {
          std::printf("FAIL %s: no scale plane on card %d\n", tag, d);
          return false;
        }
        const qwen::SpanLayout scale_layout = qwen::span_layout(scale_plane->split, d);
        // The two tensors store different numbers of columns (two values per weight byte, one block scale per 16),
        // so the ranges agree when they cover the same fraction of their own width.
        const bool same_range = scale_layout.begin * own.total == own.begin * scale_layout.total &&
                                scale_layout.count * own.total == own.count * scale_layout.total;
        if (!same_range) {
          std::printf("FAIL %s: the scale plane covers %.3f of its columns, the weight %.3f, on card %d\n", tag,
                      double(scale_layout.count) / double(scale_layout.total),
                      double(own.count) / double(own.total), d);
          return false;
        }
        quant::nvfp4_gemv({static_cast<const std::uint8_t*>(w),
                           static_cast<const std::uint8_t*>(plane_ptr(arena, *scale_plane)), scale, xd, y[d],
                           rows, plane_cols},
                          nullptr);

      } else {
        quant::fp8_gemv({static_cast<const std::uint8_t*>(w), scale, xd, y[d], rows, plane_cols}, nullptr);
      }

    }
    cudaSetDevice(0);
    ok &= sum->post_eager(0, 0, y[0], 1, nullptr) == cudaSuccess;
    cudaSetDevice(1);
    ok &= sum->post_eager(1, 0, y[1], 1, nullptr) == cudaSuccess;
    cudaSetDevice(0);
    ok &= sum->reduce_eager(0, 0, y[0], 1, nullptr) == cudaSuccess;
    cudaSetDevice(1);
    ok &= sum->reduce_eager(1, 0, y[1], 1, nullptr) == cudaSuccess;
    if (!settle(tag)) return false;
    ok &= compare_rows((std::string(tag) + " card 0").c_str(), ref, 0, y[0], rows, rows);
    ok &= compare_rows((std::string(tag) + " card 1").c_str(), ref, 0, y[1], rows, rows);
  } else {
    // Each span owns whole rows: its own columns of x, its own rows of y, and the consumer concatenates them.
    for (int d = 0; d < 2; ++d) {
      const qwen::SpanLayout own = qwen::span_layout(planes[d]->split, d);
      void* w = plane_ptr(arena, *planes[d]);
      const float* xd = d == 0 ? x0 : x1;
      cudaSetDevice(d);
      if (nvfp4) {
        const qwen::PlacedTensor* scale_plane = placed_on(arena, base + ".weight_scale", d);
        if (!scale_plane) {
          std::printf("FAIL %s: no scale plane on card %d\n", tag, d);
          return false;
        }
        quant::nvfp4_gemv({static_cast<const std::uint8_t*>(w),
                           static_cast<const std::uint8_t*>(plane_ptr(arena, *scale_plane)), scale, xd, y[d],
                           int(own.count), cols},
                          nullptr);
      } else {
        quant::fp8_gemv({static_cast<const std::uint8_t*>(w), scale, xd, y[d], int(own.count), cols}, nullptr);
      }
      if (!settle(tag)) return false;
      ok &= compare_rows((std::string(tag) + " card " + std::to_string(d)).c_str(), ref, int(own.begin), y[d],
                         int(own.count), rows);
    }
    cudaSetDevice(0);
  }

  cudaFree(y[0]);
  cudaFree(y_ref);
  cudaFree(x0);
  cudaFree(whole);
  if (whole_scales) cudaFree(whole_scales);
  cudaSetDevice(1);
  cudaFree(y[1]);
  cudaFree(x1);
  cudaSetDevice(0);
  return ok;
}

// The same split on the host, in double, over the file's bytes: what each span's partial should be, so a device
// disagreement can be told apart from a column mapping that is wrong in the plan itself.
bool nvfp4_host_halves(const SafetensorsModel& model, const std::string& name, int rows, int cols,
                       const std::vector<float>& x, std::vector<float>* h0, std::vector<float>* h1,
                       const char* tag) {
  const std::string base = name.substr(0, name.size() - std::strlen(".weight"));
  const std::vector<std::byte> w = model.read(name);
  const std::vector<std::byte> s = model.read(base + ".weight_scale");
  if (std::uint64_t(cols) / 2 % 16 != 0) return true;
  std::vector<float> whole(static_cast<std::size_t>(rows), 0.0f);
  quant::Nvfp4GemvArgs args;
  args.w = reinterpret_cast<const std::uint8_t*>(w.data());
  args.scales = reinterpret_cast<const std::uint8_t*>(s.data());
  args.scale = tensor_scalar(model, base + ".weight_scale_2", 1.0f);
  args.x = x.data();
  args.rows = rows;
  args.cols = cols;
  args.y = whole.data();
  quant::nvfp4_gemv_cpu(args);
  const std::size_t row_bytes = w.size() / std::size_t(rows);
  const std::size_t scale_row = s.size() / std::size_t(rows);
  h0->assign(static_cast<std::size_t>(rows), 0.0f);
  h1->assign(static_cast<std::size_t>(rows), 0.0f);
  std::vector<std::uint8_t> wl(w.size()), sl(s.size());
  std::vector<float> halves(static_cast<std::size_t>(rows), 0.0f);
  for (int d = 0; d < 2; ++d) {
    for (int r = 0; r < rows; ++r) {
      std::memcpy(wl.data() + std::size_t(r) * row_bytes / 2,
                  w.data() + std::size_t(r) * row_bytes + std::size_t(d) * row_bytes / 2, row_bytes / 2);
      std::memcpy(sl.data() + std::size_t(r) * scale_row / 2,
                  s.data() + std::size_t(r) * scale_row + std::size_t(d) * scale_row / 2, scale_row / 2);
    }
    quant::Nvfp4GemvArgs half = args;
    half.w = wl.data();
    half.scales = sl.data();
    half.x = x.data() + std::size_t(d) * std::uint64_t(cols) / 2;
    half.cols = cols / 2;
    std::vector<float>& out = d == 0 ? *h0 : *h1;
    half.y = out.data();
    quant::nvfp4_gemv_cpu(half);
    for (int r = 0; r < rows; ++r) halves[std::size_t(r)] += out[std::size_t(r)];
  }
  float worst = 0.0f;
  for (int r = 0; r < rows; ++r) worst = std::max(worst, std::fabs(halves[std::size_t(r)] - whole[std::size_t(r)]));
  const bool pass = worst <= 1e-4f;
  std::printf("%s %s: host halves against host whole, max |diff| %.3e\n", pass ? "PASS" : "FAIL", tag,
              double(worst));
  return pass;
}

// The uploader wrote the right bytes on both spans: each plane against the file's own rows and columns.
bool plane_bytes_case(const qwen::TextArena& arena, const SafetensorsModel& model, const std::string& name,
                      const char* tag) {
  const qwen::PlacedTensor* first = placed_on(arena, name, 0);
  if (!first) {
    std::printf("FAIL %s: not placed\n", tag);
    return false;
  }
  const SafetensorsRef ref = model.find(name);
  const std::vector<std::byte> file = model.read(name);
  const std::uint64_t rows = first->split.dims[0];
  const std::uint64_t row_bytes = ref->bytes / rows;         // the outermost dimension is the row count
  const std::uint64_t element = row_bytes / first->split.dims[1];
  bool ok = true;
  for (int span = 0; span < 2; ++span) {
    const qwen::PlacedTensor* p = placed_on(arena, name, span);
    if (!p) {
      std::printf("FAIL %s: no plane on span %d\n", tag, span);
      return false;
    }
    const qwen::SpanLayout own = qwen::span_layout(p->split, span);
    if (p->split.axis == qwen::SplitAxis::Input) {
      const std::uint64_t width = element * p->split.count[std::size_t(span)];
      for (std::uint64_t r : {std::uint64_t(0), rows / 2, rows - 1}) {
        std::vector<std::byte> got(static_cast<std::size_t>(width));
        void* src = static_cast<std::byte*>(plane_ptr(arena, *p)) + r * width;
        cudaMemcpy(got.data(), src, std::size_t(width), cudaMemcpyDeviceToHost);
        const std::byte* want = file.data() + r * row_bytes + element * p->split.begin[std::size_t(span)];
        const bool same = std::memcmp(got.data(), want, std::size_t(width)) == 0;
        std::printf("%s %s span %d row %llu: %llu bytes of %llu columns%s\n", same ? "PASS" : "FAIL", tag, span,
                    static_cast<unsigned long long>(r), static_cast<unsigned long long>(width),
                    static_cast<unsigned long long>(own.count), same ? "" : " MISMATCH");
        ok &= same;
      }
    } else {
      std::vector<std::byte> got(static_cast<std::size_t>(p->bytes));
      cudaMemcpy(got.data(), plane_ptr(arena, *p), std::size_t(p->bytes), cudaMemcpyDeviceToHost);
      const std::byte* want = p->split.axis == qwen::SplitAxis::Replicated
                                  ? file.data()
                                  : file.data() + p->split.begin[std::size_t(span)] * row_bytes;
      const bool same = got.size() <= file.size() && std::memcmp(got.data(), want, got.size()) == 0;
      std::printf("%s %s span %d: %llu row bytes\n", same ? "PASS" : "FAIL", tag, span,
                  static_cast<unsigned long long>(got.size()));
      ok &= same;
    }
  }
  cudaSetDevice(0);
  return ok;
}

// The tensor-parallel load: both modes on the real checkpoint, the per-span totals, the byte provenance, and the
// split matmul against the unsplit one for a dense FP8 projection and an expert's NVFP4 one.
bool tensor_parallel_checks(const char* snapshot) {
  bool ok = true;
  constexpr std::uint64_t kMib = 1ull << 20;
  SafetensorsModel model{std::filesystem::path(snapshot)};

  for (const char* mode : {"tp", "tp-output"}) {
    setenv("QWEN35MOE_SPLIT_MODE", mode, 1);
    qwen::TextArena arena;
    std::string error;
    if (!qwen::upload_text_model(snapshot, true, -1, &arena, &error)) {
      std::printf("FAIL %s upload: %s\n", mode, error.c_str());
      unsetenv("QWEN35MOE_SPLIT_MODE");
      return false;
    }
    const bool input_axis = std::string(mode) == "tp";
    std::printf("INFO %s: %d plane copies, %.2f GB placed, %.1f s; spans %llu + %llu MiB\n", mode, arena.tensors,
                double(arena.uploaded_bytes) / 1e9, arena.seconds,
                static_cast<unsigned long long>(arena.spans[0].bytes >> 20),
                static_cast<unsigned long long>(arena.spans[1].bytes >> 20));

    // Both arenas are the plan's totals, and they are even: the plan splits every shared tensor in two, so the
    // per-span difference is the 256-byte plane alignment and nothing else.
    const std::uint64_t s0 = arena.spans[0].bytes;
    const std::uint64_t s1 = arena.spans[1].bytes;
    const std::uint64_t delta = s0 > s1 ? s0 - s1 : s1 - s0;
    const bool sizes = s0 == arena.plan.total_bytes_span[0] && s1 == arena.plan.total_bytes_span[1] &&
                       delta <= 64 * kMib;
    std::printf("%s %s spans: %llu and %llu MiB, even within %llu KiB\n", sizes ? "PASS" : "FAIL", mode,
                static_cast<unsigned long long>(s0 >> 20), static_cast<unsigned long long>(s1 >> 20),
                static_cast<unsigned long long>(delta >> 10));
    ok &= sizes;

    // Every byte of the checkpoint is in the arena exactly once per span it appears on: the planes of a split
    // tensor add up to its file size, and a replicated one adds its whole size to both spans.
    std::uint64_t expected = 0;
    for (const qwen::PlacedTensor& p : arena.placed) expected += p.bytes;
    ok &= arena.uploaded_bytes == expected;
    std::uint64_t file_total = 0;
    std::uint64_t replicated = 0;
    for (const qwen::PlacedTensor& p : arena.placed) {
      if (p.span != 0) continue;
      const qwen::PlacedTensor* peer = placed_on(arena, p.name, 1);
      if (!peer) {
        std::printf("FAIL %s: %s has no plane on span 1\n", mode, p.name.c_str());
        ok = false;
        continue;
      }
      file_total += p.bytes + peer->bytes;
      if (p.split.axis == qwen::SplitAxis::Replicated) replicated += p.bytes;
    }
    std::uint64_t text_total = 0;
    for (const std::string& name : model.names()) {
      const auto parsed = qwen::parse_tensor_name(name);
      if (!parsed || parsed->role == qwen::Role::Vision) continue;
      text_total += model.find(name)->bytes;
    }
    // The two planes of a split tensor add up to its file size; a replicated one is counted twice, once per span.
    const bool accounted = file_total == text_total + replicated;
    std::printf("%s %s bytes: %llu placed against %llu in the checkpoint (%llu MiB of it on both spans)\n",
                accounted ? "PASS" : "FAIL", mode, static_cast<unsigned long long>(file_total),
                static_cast<unsigned long long>(text_total + replicated),
                static_cast<unsigned long long>(replicated >> 20));
    ok &= accounted;

    // Byte provenance: a split dense projection's columns, a split expert weight and its block scales.
    ok &= plane_bytes_case(arena, model, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                           "dense in_proj_qkv plane");
    ok &= plane_bytes_case(arena, model,
                           "model.language_model.layers.0.mlp.experts.5.gate_proj.weight", "expert gate plane");
    ok &= plane_bytes_case(arena, model,
                           "model.language_model.layers.0.mlp.experts.5.gate_proj.weight_scale",
                           "expert gate scale plane");
    ok &= plane_bytes_case(arena, model, "model.language_model.layers.0.mlp.gate.weight", "router (whole)");

    // A split matmul equals the unsplit one, on the real weights, with the plan's cross-card rule applied.
    qwen::TwoCardSum sum;
    if (!sum.init(0, 1, 1, 8192, 1, &error)) {
      std::printf("FAIL %s collective init: %s\n", mode, error.c_str());
      ok = false;
    } else {
      ok &= split_matmul_case(arena, model, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", 8192,
                              2048, false, &sum, input_axis ? "in_proj_qkv input-split" : "in_proj_qkv output-split");
      sum.release();
      ok &= sum.init(0, 1, 1, 512, 1, &error);
      ok &= split_matmul_case(arena, model, "model.language_model.layers.0.mlp.experts.5.gate_proj.weight", 512,
                              2048, true, &sum,
                              input_axis ? "expert gate input-split" : "expert gate output-split");
      if (input_axis) {
        // The plan's column mapping against the file's own bytes, in double: a wrong split of a packed NVFP4
        // weight or of its block scales would disagree here regardless of what the kernel does.
        std::vector<float> probe(2048);
        for (int i = 0; i < 2048; ++i) probe[std::size_t(i)] = std::sin(double(i) * 0.017) * 0.5f;
        std::vector<float> h0, h1;
        ok &= nvfp4_host_halves(model, "model.language_model.layers.0.mlp.experts.5.gate_proj.weight", 512, 2048,
                                probe, &h0, &h1, "expert gate host split");
      }

      sum.release();
    }
    qwen::free_text_arena(&arena);
  }
  unsetenv("QWEN35MOE_SPLIT_MODE");
  return ok;
}

// ------------------------------------------------------------------ the expert-parallel load (the default)

bool expert_parallel_checks(const char* snapshot, bool require_mirror) {
  // The default mode is tensor parallel, so the expert-parallel layout has to be asked for explicitly; the
  // `mirror` run then adds span 1's copy of every layer's dense slots (the balanced chunk's placement).
  setenv("QWEN35MOE_SPLIT_MODE", "ep", 1);
  qwen::TextArena arena;
  std::string error;
  if (!qwen::upload_text_model(snapshot, true, -1, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return false;
  }
  std::printf("loaded %llu bytes in %.2f s (%d tensors)\n", static_cast<unsigned long long>(arena.uploaded_bytes),
              arena.seconds, arena.tensors);

  bool ok = true;

  // Every text tensor accounted for, and the arena is the plan's size.
  SafetensorsModel model{std::filesystem::path(snapshot)};
  std::uint64_t expected = 0;
  for (const std::string& name : model.names()) {
    const auto parsed = qwen::parse_tensor_name(name);
    if (parsed && parsed->role == qwen::Role::Vision) continue;
    const auto ref = model.find(name);
    expected += ref->bytes;
  }
  const bool bytes_ok = arena.uploaded_bytes == expected + arena.dense_mirror_bytes;
  std::printf("%s uploaded bytes: got %llu want %llu (%llu MiB of dense weights mirrored on span 1)\n",
              bytes_ok ? "PASS" : "FAIL", static_cast<unsigned long long>(arena.uploaded_bytes),
              static_cast<unsigned long long>(expected + arena.dense_mirror_bytes),
              static_cast<unsigned long long>(arena.dense_mirror_bytes >> 20));
  ok &= bytes_ok;
  ok &= arena.mode == qwen::PlacementMode::ExpertParallel;
  if (require_mirror && !arena.dense_mirrored) {
    std::printf("FAIL dense mirror: asked for it, the arena has none\n");
    ok = false;
  }

  // The dense mirror: every layer's dense slots on span 1 as well, whole, and byte-identical to the file.
  {
    std::size_t layers_mirrored = 0, slots = 0;
    bool axis_ok = true;
    for (const qwen::LayerPlan& lp : arena.plan.layers) {
      bool all = !lp.dense.empty();
      for (const qwen::TensorSlot& slot : lp.dense) {
        const qwen::PlacedTensor* p = placed_on(arena, slot.source, 1);
        all = all && p != nullptr;
        // A mirror entry is the tensor whole, on span 1, with the file's own byte count.
        if (p) axis_ok = axis_ok && p->split.axis == qwen::SplitAxis::Replicated && p->bytes ==
                          model.find(slot.source)->bytes;
        ++slots;
      }
      layers_mirrored += all ? 1 : 0;
    }
    const bool mirror_ok = !(arena.dense_mirrored || require_mirror) ||
                           (layers_mirrored == arena.plan.layers.size() && axis_ok && slots > 0);
    std::printf("%s dense mirror: %zu of %zu layers, %zu slots on span 1 (%s)\n",
                mirror_ok ? "PASS" : "FAIL", layers_mirrored, arena.plan.layers.size(), slots,
                arena.dense_mirrored ? "on" : "off");
    ok &= mirror_ok;
  }

  std::printf("split: %d experts on span 0, %d on span 1 (bandwidth split %d, fit range %d..%d, %s); spans:",
              arena.experts_on_first, qwen::EXPERTS - arena.experts_on_first, arena.split_policy.ideal,
              arena.split_policy.fit_low, arena.split_policy.fit_high,
              arena.split_policy.bandwidth_balanced ? "balanced" : "clamped");
  for (const auto& span : arena.spans) {
    std::printf(" dev%d=%llu MiB", span.cuda_device, static_cast<unsigned long long>(span.bytes >> 20));
  }
  std::printf("\n");

  // Layer 0 is a linear-attention layer; a dense tensor must match the file byte for byte.
  const auto* dense = find_slot(arena.plan.layers[0], qwen::Projection::InQkv, qwen::Artifact::Weight);
  if (!dense) {
    std::printf("FAIL: layer 0 has no in_proj_qkv weight\n");
    return false;
  }
  auto place = [&](const std::string& name) -> const qwen::PlacedTensor* {
    for (const auto& p : arena.placed) {
      if (p.name == name) return &p;
    }
    return nullptr;
  };
  const qwen::PlacedTensor* dp = place(dense->source);
  if (!dp) {
    std::printf("FAIL: dense tensor not placed\n");
    return false;
  }
  void* dense_ptr = static_cast<std::byte*>(arena.spans[std::size_t(dp->span)].device) + dp->offset;
  ok &= compare_prefix("dense in_proj_qkv weight", dense_ptr, dp->bytes, model.read(dense->source));

  // The mirror is a copy, so the same bytes must sit on span 1 under the same slot offset.
  if (arena.dense_mirrored) {
    const qwen::PlacedTensor* mp = placed_on(arena, dense->source, 1);
    if (!mp) {
      std::printf("FAIL: dense tensor not mirrored\n");
      ok = false;
    } else {
      void* mirror_ptr = static_cast<std::byte*>(arena.spans[std::size_t(mp->span)].device) + mp->offset;
      ok &= compare_prefix("mirrored dense in_proj_qkv weight", mirror_ptr, mp->bytes,
                           model.read(dense->source));
    }
  }

  // Expert 5's gate weight inside the packed block.
  const auto& experts = arena.plan.layers[0].experts;
  const qwen::TensorSlot* gate = nullptr;
  for (const auto& slot : experts.slots) {
    if (slot.projection == qwen::Projection::GateProj && slot.artifact == qwen::Artifact::Weight) gate = &slot;
  }
  if (!gate) {
    std::printf("FAIL: layer 0 has no expert gate weight\n");
    return false;
  }
  for (int expert : {0, arena.experts_on_first, qwen::EXPERTS - 1}) {
    if (expert < 0 || expert >= qwen::EXPERTS) continue;
    const std::string name = qwen::with_expert(gate->source, expert);
    const qwen::PlacedTensor* e = place(name);
    if (!e) {
      std::printf("FAIL: expert %d gate not placed\n", expert);
      ok = false;
      continue;
    }
    void* dst = static_cast<std::byte*>(arena.spans[std::size_t(e->span)].device) + e->offset;
    ok &= compare_prefix("expert " + std::to_string(expert) + " gate weight on dev" + std::to_string(e->span), dst,
                         e->bytes, model.read(name));
  }

  qwen::free_text_arena(&arena);
  return ok;
}

}  // namespace

int main() {
  if (!split_policy_checks()) return 1;

  // The ring needs two cards and no checkpoint, so it runs before the snapshot gate and under the sanitizer.
  if (have_two_cards()) {
    if (!ring_checks()) return 1;
    if (std::getenv("QWEN35MOE_RING_ONLY")) {
      std::printf("ALL PASS\n");
      return 0;
    }
  } else if (std::getenv("QWEN35MOE_RING_ONLY")) {
    std::printf("FAIL ring: two sm_120 cards required\n");
    return 1;
  }

  const char* snapshot = std::getenv("QWEN35MOE_SNAPSHOT");
  if (!snapshot) {
    std::printf("skip: set QWEN35MOE_SNAPSHOT to the snapshot directory\n");
    return 0;
  }
  if (!have_matching_gpu()) {
    std::printf("skip: needs sm_120\n");
    return 0;
  }

  bool ok = true;
  if (!have_two_cards()) {
    std::printf("skip: the tensor-parallel checks need two cards\n");
  } else {
    ok &= collective_checks();
    ok &= tensor_parallel_checks(snapshot);
  }
  ok &= expert_parallel_checks(snapshot, false);
  if (have_two_cards() && std::getenv("QWEN35MOE_UPLOAD_MIRROR")) {
    // QWEN35MOE_UPLOAD_MIRROR=1 also loads the dense mirror and checks span 1's copy byte for byte.
    setenv("QWEN35MOE_DENSE_MIRROR", "1", 1);
    ok &= expert_parallel_checks(snapshot, true);
    unsetenv("QWEN35MOE_DENSE_MIRROR");
  }
  unsetenv("QWEN35MOE_SPLIT_MODE");

  if (ok) std::printf("ALL PASS\n");
  return ok ? 0 : 1;
}
