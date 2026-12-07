// End-to-end load of the real RadixArk checkpoint through plan_placement + upload_text_model, and the proofs
// of the two-card collective on this pack's shapes. The ring checks need two sm_120 cards but NO checkpoint
// (QWEN4_RING_ONLY=1 stops after them); the load checks run only when QWEN4_SNAPSHOT points at the snapshot
// directory (the checkpoint is 46.9 GB, so it is not part of a default test run). The load gate verifies the
// uploaded bytes, byte-compares a dense tensor and one span-1 expert's planes against the files, and proves
// the PLE n-gram table stayed on the host side: arena totals exclude it, and a gathered row equals the same
// row read sequentially through read_shard.
#include "common/test_util.h"

#include "arch/qwen4/model/collective.h"
#include "arch/qwen4/model/placement.h"
#include "arch/qwen4/model/ple_store.h"
#include "arch/qwen4/model/uploader.h"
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

namespace q4 = oblinfer::arch::qwen4;

namespace {

#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                                 \
    }                                                                               \
  } while (0)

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

std::vector<float> host_pattern(std::size_t n, unsigned seed) {
  std::vector<float> v(n);
  std::uint32_t s = seed | 1u;
  for (auto& x : v) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    // Small integers: every sum the gates form (up to 7 accumulations) is exact in fp32, so the
    // checks compare bitwise instead of against a tolerance.
    x = float(std::int32_t(s % 2048u)) - 1024.0f;
  }
  return v;
}

// --------------------------------------------------------------------------- collective, no checkpoint

void test_two_card_sum(const int devs[2]) {
  q4::TwoCardSum sum;
  std::string error;
  CHECK(sum.init(devs[0], devs[1], /*rows=*/2, /*cols=*/2048, /*slots=*/4, &error));
  constexpr int kRows = 2, kCols = 2048;
  const std::size_t n = std::size_t(kRows) * kCols;
  const std::vector<float> a = host_pattern(n, 11), b = host_pattern(n, 22);
  float* pa[2] = {nullptr, nullptr};
  for (int c = 0; c < 2; ++c) {
    CHECK(cudaSetDevice(devs[c]) == cudaSuccess);
    CHECK(cudaMalloc(&pa[c], n * sizeof(float)) == cudaSuccess);
  }
  for (int round = 0; round < 6; ++round) {  // past the slot count: reuse must serialize correctly
    const int slot = round % sum.slots();
    const std::vector<float>* src[2] = {&a, &b};
    for (int c = 0; c < 2; ++c) {
      CHECK(cudaSetDevice(devs[c]) == cudaSuccess);
      CHECK(cudaMemcpy(pa[c], src[c]->data(), n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
      CHECK(sum.post_eager(c, slot, pa[c], kRows, nullptr) == cudaSuccess);
    }
    for (int c = 0; c < 2; ++c) {
      CHECK(cudaSetDevice(devs[c]) == cudaSuccess);
      CHECK(sum.reduce_eager(c, slot, pa[c], kRows, nullptr) == cudaSuccess);
    }
    CHECK(cudaSetDevice(devs[0]) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(cudaSetDevice(devs[1]) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> got(n);
    for (int c = 0; c < 2; ++c) {
      CHECK(cudaSetDevice(devs[c]) == cudaSuccess);
      CHECK(cudaMemcpy(got.data(), pa[c], n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
      for (std::size_t i = 0; i < n; ++i) CHECK(got[i] == a[i] + b[i]);
    }
  }
  for (int c = 0; c < 2; ++c) {
    CHECK(cudaSetDevice(devs[c]) == cudaSuccess);
    cudaFree(pa[c]);
  }
  sum.release();
  std::printf("PASS two-card sum, 6 rounds over 4 slots, exact\n");
}

void test_exchange_ring(const int devs[2]) {
  q4::ExchangeRing ring;
  std::string error;
  CHECK(ring.init(devs[0], devs[1], /*cols=*/2048 * 8, q4::ExchangeRing::kDefaultSlots, &error));
  constexpr int kN = 2048;
  const std::size_t n = std::size_t(kN);
  // The fused form's contract: acc IS the partial (the matmul's own buffer is the accumulator) -
  // publish own, then acc += peer. In lockstep every round doubles, so 7 rounds leave 2^6 (a+b).
  float* pa[2] = {nullptr, nullptr};
  const std::vector<float> a = host_pattern(n, 33), b = host_pattern(n, 44);
  for (int c = 0; c < 2; ++c) {
    CHECK(cudaSetDevice(devs[c]) == cudaSuccess);
    CHECK(cudaMalloc(&pa[c], n * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(pa[c], (c == 0 ? a : b).data(), n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
  }
  for (int round = 0; round < 7; ++round) {
    const int slot = round % ring.slots();
    for (int c = 0; c < 2; ++c) {
      CHECK(cudaSetDevice(devs[c]) == cudaSuccess);
      CHECK(ring.post_sum(c, slot, pa[c], pa[c], kN, nullptr) == cudaSuccess);
    }
    CHECK(cudaSetDevice(devs[0]) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(cudaSetDevice(devs[1]) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
  }
  std::vector<float> got(n);
  for (int c = 0; c < 2; ++c) {
    CHECK(cudaSetDevice(devs[c]) == cudaSuccess);
    CHECK(cudaMemcpy(got.data(), pa[c], n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    // Both cards publish their accumulated value each round and add the peer's, so a round in
    // lockstep doubles: after round 1 both hold a+b, after 7 both hold 2^6 (a+b). Exact on integers.
    for (std::size_t i = 0; i < n; ++i) CHECK(got[i] == 64.0f * (a[i] + b[i]));
  }

  // The gather form at a split that is not a multiple of two (5:3 of 8).
  q4::GatherShape shape;
  shape.total = 8;
  shape.begin[0] = 0; shape.count[0] = 5;
  shape.begin[1] = 5; shape.count[1] = 3;
  const std::size_t m = 8;
  float* pg[2] = {nullptr, nullptr};
  float* out[2] = {nullptr, nullptr};
  const std::vector<float> ga = host_pattern(m, 55), gb = host_pattern(m, 66);
  for (int c = 0; c < 2; ++c) {
    CHECK(cudaSetDevice(devs[c]) == cudaSuccess);
    CHECK(cudaMalloc(&pg[c], m * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&out[c], m * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(pg[c], (c == 0 ? ga : gb).data() + shape.begin[c],
                     std::size_t(shape.count[c]) * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
  }
  for (int c = 0; c < 2; ++c) {
    CHECK(cudaSetDevice(devs[c]) == cudaSuccess);
    CHECK(ring.post_gather(c, 0, pg[c], shape, out[c], nullptr) == cudaSuccess);
  }
  CHECK(cudaSetDevice(devs[0]) == cudaSuccess);
  CHECK(cudaDeviceSynchronize() == cudaSuccess);
  CHECK(cudaSetDevice(devs[1]) == cudaSuccess);
  CHECK(cudaDeviceSynchronize() == cudaSuccess);
  std::vector<float> whole(m);
  for (int c = 0; c < 2; ++c) {
    CHECK(cudaSetDevice(devs[c]) == cudaSuccess);
    CHECK(cudaMemcpy(whole.data(), out[c], m * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (std::size_t i = 0; i < m; ++i) {
      const float want = i < 5 ? ga[i] : gb[i];
      CHECK(whole[i] == want);
    }
  }
  for (int c = 0; c < 2; ++c) {
    CHECK(cudaSetDevice(devs[c]) == cudaSuccess);
    cudaFree(pa[c]); cudaFree(pg[c]); cudaFree(out[c]);
  }
  ring.release();
  std::printf("PASS exchange ring: 7 post_sum rounds exact, 5:3 gather exact\n");
}

// --------------------------------------------------------------------------- real-checkpoint load

const q4::PlacedTensor* find_placed(const q4::TextArena& arena, const std::string& name) {
  for (const q4::PlacedTensor& p : arena.placed) {
    if (p.name == name) return &p;
  }
  return nullptr;
}

void check_bytes_equal(const q4::TextArena& arena, const q4::PlacedTensor& placed,
                       const std::vector<std::byte>& file_bytes, const char* tag) {
  std::vector<std::byte> got(file_bytes.size());
  const q4::DeviceSpan& span = arena.spans[std::size_t(placed.span)];
  CHECK(cudaSetDevice(span.cuda_device) == cudaSuccess);
  CHECK(cudaMemcpy(got.data(), static_cast<std::byte*>(span.device) + placed.offset,
                   got.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(got == file_bytes);
  std::printf("PASS byte-compare %s (%zu B, span %d)\n", tag, got.size(), placed.span);
}

void test_load(const std::filesystem::path& snapshot) {
  const auto started = std::chrono::steady_clock::now();
  q4::TextArena arena;
  std::string error;
  CHECK(q4::upload_text_model(snapshot, /*include_mtp=*/true, /*experts_on_first=*/-1, &arena, &error));

  // Equal-card hosts want halves; the ROOM clamp decides the real answer, and on turbo it binds: span 0
  // holds the whole model area + dense areas (~7.3 GB), leaving ~6.1 GiB for experts -> 71/185. The gate
  // asserts the mechanism (bandwidth-ideal clamped into the fit range, consistent on the arena), not a
  // fixed number; PR-5e tunes the profile (K8V4, cache band ratio, embed/head placement) toward balance.
  CHECK(arena.plan.mode == q4::PlacementMode::ExpertParallel);
  CHECK(arena.split_policy.bandwidth_symmetric);
  CHECK(arena.experts_on_first == arena.split_policy.experts_on_first);
  CHECK(arena.experts_on_first ==
        std::clamp(arena.split_policy.ideal, arena.split_policy.fit_low, arena.split_policy.fit_high));
  CHECK(arena.experts_on_first > 0 && arena.experts_on_first < q4::EXPERTS);

  // The host PLE block: geometry from the plan, opened by the loader, NOT in any arena.
  CHECK(arena.plan.ple.present);
  CHECK(arena.plan.ple.shards == q4::SPLIT_NGRAM_PARTS);
  CHECK(arena.plan.ple.total_rows == 160'003'584);
  CHECK(arena.plan.ple.table_bytes == 160'003'584ull * 128);
  CHECK(arena.ple != nullptr);
  CHECK(arena.ple->params().total_rows == arena.plan.ple.total_rows);
  std::uint64_t placed_total = 0;
  for (const q4::PlacedTensor& p : arena.placed) {
    CHECK(p.name.find("ngram_embedding.shard_") == std::string::npos);  // host tensors are never placed
    placed_total += p.bytes;
  }
  CHECK(placed_total == arena.uploaded_bytes);
  for (const q4::DeviceSpan& span : arena.spans) {
    CHECK(span.bytes < (16ull << 30));  // the table would blow the budget; it is not there
  }

  // Byte-comparisons against the files: a dense BF16 tensor, a span-1 expert's NVFP4 planes, the packed MTP
  // block, and the final mixer.
  SafetensorsModel probe(snapshot);
  auto file_bytes = [&](const std::string& name) { return probe.read(name); };
  const std::string q3 = "model.language_model.layers.3.self_attn.q_proj.weight";
  const q4::PlacedTensor* q = find_placed(arena, q3);
  CHECK(q != nullptr);
  check_bytes_equal(arena, *q, file_bytes(q3), "layer 3 q_proj (BF16 dense)");

  const std::string e200 = "model.language_model.layers.0.mlp.experts.200.gate_proj.weight";
  const q4::PlacedTensor* e = find_placed(arena, e200);
  CHECK(e != nullptr);
  CHECK(e->span == 1);  // expert 200 >= 128 lands on span 1
  check_bytes_equal(arena, *e, file_bytes(e200), "layer 0 expert 200 gate planes (NVFP4, span 1)");
  const std::string e200s = "model.language_model.layers.0.mlp.experts.200.gate_proj.weight_scale";
  check_bytes_equal(arena, *find_placed(arena, e200s), file_bytes(e200s), "expert 200 block scales");

  const std::string mtp = "mtp.layers.0.mlp.experts.gate_up_proj";
  const q4::PlacedTensor* mp = find_placed(arena, mtp);
  CHECK(mp != nullptr);
  CHECK(mp->span == 0);  // packed blocks stay whole on span 0
  check_bytes_equal(arena, *mp, file_bytes(mtp), "packed MTP gate_up (BF16 rank-3)");

  const std::string mix = "model.language_model.hyper_connection_mixer.hc_norm.weight";
  check_bytes_equal(arena, *find_placed(arena, mix), file_bytes(mix), "final GR mixer norm");

  // The indexer tensor of a full layer parses + places (the 5x128 whole-row rule).
  CHECK(find_placed(arena, "model.language_model.layers.7.self_attn.indexer.index_qk_proj.weight") != nullptr);

  // PLE through the arena's store: a gathered row equals the same row read sequentially from its shard.
  const std::int32_t tokens[4] = {1234, 5678, q4::EOS_TOKEN_ID, 90};
  std::vector<std::uint8_t> staging(4 * q4::PLE_EMBED_DIM);
  arena.ple->gather_tokens(tokens, 4, q4::NgramHistory::start(q4::EOS_TOKEN_ID), staging.data());
  std::vector<std::uint64_t> ids(std::size_t(4) * 16);
  q4::ngram_row_ids(arena.ple->params(), tokens, 4, q4::NgramHistory::start(q4::EOS_TOKEN_ID), ids.data());
  std::vector<std::uint8_t> shard(arena.ple->shard_bytes());
  for (int t = 0; t < 4; ++t) {
    for (int h = 0; h < 16; ++h) {
      const std::uint64_t row = ids[std::size_t(t) * 16 + h];
      const int s = int(row / arena.ple->params().shard_rows);
      const std::uint64_t local = row % arena.ple->params().shard_rows;
      arena.ple->read_shard(s, shard.data());
      CHECK(std::memcmp(shard.data() + local * 128,
                        staging.data() + std::size_t(t) * q4::PLE_EMBED_DIM + h * 128, 128) == 0);
    }
  }
  std::printf("PASS ple gather through the arena store matches read_shard rows\n");

  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  std::printf("PASS real-checkpoint load: %d tensors, %.2f GB to the arenas, %.2f GB host PLE, %.1f s\n",
              arena.tensors, double(arena.uploaded_bytes) / 1e9,
              double(arena.plan.ple.table_bytes) / 1e9, secs);
  q4::free_text_arena(&arena);
}

}  // namespace

int main() {
  if (!have_two_cards()) {
    std::printf("skip: two sm_120 devices required (collective + load gates)\n");
    return 0;
  }
  const int devs[2] = {0, 1};
  test_two_card_sum(devs);
  test_exchange_ring(devs);
  if (const char* only = std::getenv("QWEN4_RING_ONLY"); only && *only && std::string(only) != "0") {
    std::printf("ALL PASS (ring only)\n");
    return 0;
  }
  const char* snapshot = std::getenv("QWEN4_SNAPSHOT");
  if (!snapshot || !*snapshot) {
    std::printf("ALL PASS (collective; set QWEN4_SNAPSHOT for the real-checkpoint load gate)\n");
    return 0;
  }
  test_load(snapshot);
  std::printf("ALL PASS\n");
  return 0;
}
