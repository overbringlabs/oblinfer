#pragma once

// The RAM/mmap-backed (and VRAM-uploadable) per-layer n-gram embedding (PLE) row store of
// Qwen4-35B-A3B.
//
// The 160,003,584 x 128 FP8-E4M3 n-gram table ships as 128 contiguous shards
// (`shard_0` .. `shard_127`, each 1,250,028 rows x 128 B, 20.48 GB / 19.07 GiB total) with a
// single FP32 (or BF16) `weight_scale`.
//   - On GPUs with enough VRAM headroom the model runtime uploads all 128 shards contiguously to
//     VRAM via `read_shard()` and releases the host mappings (the ple_gather_dequant kernel path).
//   - On this checkout's 2x16 GB deployment the table never lives in VRAM: the shards stay mapped
//     read-only in host RAM, with a multi-threaded parallel gather for prefill batches and a
//     non-blocking sequential page-cache prewarm when the system RAM has headroom
//     (D-20261205-01; NVMe-mmap on supra, host-resident on turbo).
//
// The hash (Qwen4MoeTextNGramEmbedding): for token x_t with history
//   h1 = x_{t-1},  h2 = (x_{t-1} == eos) ? eos : x_{t-2}
// (positions before sequence start read as eos):
//   mixed2 = x_t*m0 ^ h1*m1,  mixed3 = mixed2 ^ h2*m2
//   row[h] = mixed2 % size[h] + offset[h]   for heads 0..7   (bigrams)
//   row[h] = mixed3 % size[h] + offset[h]   for heads 8..15  (trigrams)
// ple_gather_dequant (kernels/ple/ple.h) computes the same rows on device; the store test checks
// both against an independent transcription of the transformers formula.
//
// Ported from qwengine's io/ple_store (github.com/satellitedown/qwengine); tensor names match the
// pack's name classifier (tensor_names.cpp).

#include "arch/qwen4/model/model_data.h"
#include "core/safetensors.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace oblinfer::arch::qwen4 {

inline constexpr int NGRAM_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM;   // 16
inline constexpr int NGRAM_HEADS_PER_ORDER = HEADS_PER_NGRAM;            // 8
inline constexpr int NGRAM_ROW_BYTES = PLE_EMBED_DIM / NGRAM_HEADS;      // 128 B (FP8 E4M3)
inline constexpr int NGRAM_SHARDS = SPLIT_NGRAM_PARTS;                   // 128

struct PleParams {
  std::int64_t multipliers[3] = {};
  std::int64_t head_sizes[NGRAM_HEADS] = {};
  std::int64_t head_offsets[NGRAM_HEADS] = {};
  std::int32_t eos = EOS_TOKEN_ID;
  float weight_scale = 1.0f;
  std::uint64_t shard_rows = 0;
  std::uint64_t total_rows = 0;
};

// The {prev1, prev2} tail a sequence carries between chunks (and into CUDA-graph decode).
struct NgramHistory {
  std::int32_t prev1 = EOS_TOKEN_ID;  // x_{t-1}
  std::int32_t prev2 = EOS_TOKEN_ID;  // x_{t-2}

  static NgramHistory start(std::int32_t eos = EOS_TOKEN_ID) { return NgramHistory{eos, eos}; }
  // The history after consuming tokens[0..n).
  [[nodiscard]] NgramHistory advanced(const std::int32_t* tokens, int n) const;
};

// Computes the global row ids out[T][16] for tokens[0..T) following `history`.
void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out);

class PleStore {
 public:
  // Parses the PLE block of `model` (128 shards + metadata), validates the hash ranges, and maps
  // every shard read-only. Throws std::runtime_error on a missing/malformed tensor.
  explicit PleStore(const SafetensorsModel& model, std::int32_t eos = EOS_TOKEN_ID);
  ~PleStore();

  PleStore(const PleStore&) = delete;
  PleStore& operator=(const PleStore&) = delete;

  [[nodiscard]] const PleParams& params() const noexcept { return params_; }
  [[nodiscard]] float weight_scale() const noexcept { return params_.weight_scale; }
  [[nodiscard]] std::uint64_t shard_bytes() const noexcept {
    return params_.shard_rows * NGRAM_ROW_BYTES;
  }
  [[nodiscard]] std::uint64_t table_bytes() const noexcept {
    return params_.total_rows * NGRAM_ROW_BYTES;
  }
  // Host gathers issued so far (T * 16 rows each); the runtime uses it for load-balance reports.
  [[nodiscard]] std::uint64_t lookups() const noexcept {
    return lookups_.load(std::memory_order_relaxed);
  }
  void note_lookups(std::uint64_t n) noexcept { lookups_.fetch_add(n, std::memory_order_relaxed); }

  // Reads shard `s` (0..NGRAM_SHARDS-1, shard_bytes() bytes) sequentially from its file into
  // `dst` - the path a runtime uploads the table directly to VRAM with. Works after
  // release_host_mappings().
  void read_shard(int s, void* dst) const;

  // Releases the host mappings once the table has been uploaded to VRAM. Idempotent; after it,
  // gather_tokens() is undefined (read_shard() and the params still work).
  void release_host_mappings();

  // Starts a non-blocking sequential reader that warms the Linux page cache, but only when the
  // system has enough MemAvailable headroom (table + 8 GiB) or OBLINFER_PLE_PREWARM=1 forces it.
  // The destructor joins the thread. Calling it twice is a no-op the second time.
  void start_background_prewarm();

  // Gathers the raw FP8 E4M3 rows [T][16][128] of tokens[0..T) into `staging` (T * 2048 bytes,
  // 16-byte aligned), following `history`. T >= 64 gathers with multiple threads (DRAM/NVMe
  // concurrency); smaller batches run on the calling thread.
  void gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                     std::uint8_t* staging);

 private:
  struct Shard {
    const SafetensorsFile* file = nullptr;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
    void* mapped = nullptr;  // base + offset into the file mapping; nullptr after release
  };

  // One whole-file read-only mapping per distinct shard file: safetensors tensor offsets are not
  // page-aligned, and mmap demands an aligned offset, so shards are never mapped individually.
  struct FileMap {
    const SafetensorsFile* file = nullptr;
    void* base = nullptr;
    std::uint64_t bytes = 0;
  };

  PleParams params_;
  std::vector<Shard> shards_;
  std::vector<FileMap> file_maps_;
  std::atomic<std::uint64_t> lookups_{0};
  std::thread prewarm_;
  std::mutex prewarm_mutex_;
  bool prewarm_started_ = false;
};

}  // namespace oblinfer::arch::qwen4