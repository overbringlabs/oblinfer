// The PLE row store: parse + mmap the 128 FP8 shards, parallel host gather, page-cache prewarm.
// Ported from qwengine's io/ple_store (github.com/satellitedown/qwengine) onto oblinfer's
// safetensors reader; the hash matches ple_gather_dequant (kernels/ple/ple.h) and the transformers
// Qwen4MoeTextNGramEmbedding reference.
#include "arch/qwen4/model/ple_store.h"

#include <spdlog/spdlog.h>

#include <sys/mman.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace oblinfer::arch::qwen4 {
namespace {

// The checkpoint publishes the PLE block under layers.1 while ple_layer_ids is [2]
// (model_data.h); the name classifier pins the same prefix.
std::string ple_prefix() {
  return "model.language_model.layers." + std::to_string(PLE_TENSOR_LAYER) + ".ple.ple_embedding.";
}

std::uint64_t read_mem_available_bytes() {
  std::ifstream in("/proc/meminfo");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("MemAvailable:", 0) != 0) continue;
    std::istringstream val(line.substr(sizeof("MemAvailable:") - 1));
    std::uint64_t kb = 0;
    if (val >> kb) return kb * 1024;
    return 0;
  }
  return 0;
}

}  // namespace

NgramHistory NgramHistory::advanced(const std::int32_t* tokens, int n) const {
  NgramHistory out = *this;
  if (n > 0) {
    out.prev2 = (n > 1) ? tokens[n - 2] : out.prev1;
    out.prev1 = tokens[n - 1];
  }
  return out;
}

void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out) {
  std::int32_t prev1 = history.prev1, prev2 = history.prev2;
  for (int t = 0; t < T; ++t) {
    const std::int64_t x0 = tokens[t];
    const std::int64_t h1 = prev1;
    const std::int64_t h2 = (prev1 == p.eos) ? p.eos : prev2;
    const std::int64_t mixed2 = (x0 * p.multipliers[0]) ^ (h1 * p.multipliers[1]);
    const std::int64_t mixed3 = mixed2 ^ (h2 * p.multipliers[2]);
    std::uint64_t* o = out + std::size_t(t) * NGRAM_HEADS;
    for (int h = 0; h < NGRAM_HEADS_PER_ORDER; ++h) {
      o[h] = std::uint64_t(mixed2 % p.head_sizes[h] + p.head_offsets[h]);
      o[NGRAM_HEADS_PER_ORDER + h] =
          std::uint64_t(mixed3 % p.head_sizes[NGRAM_HEADS_PER_ORDER + h] +
                        p.head_offsets[NGRAM_HEADS_PER_ORDER + h]);
    }
    prev2 = prev1;
    prev1 = tokens[t];
  }
}

PleStore::PleStore(const SafetensorsModel& model, std::int32_t eos) {
  params_.eos = eos;
  const std::string pre = ple_prefix();

  auto read_meta = [&](const std::string& suffix, int n, std::int64_t* out) {
    const SafetensorsRef ref = model.at(pre + suffix);
    const SafetensorsTensor& t = *ref.tensor;
    if (t.dtype != "I64" || t.numel() != n) {
      throw std::runtime_error("qwen4 PLE " + suffix + ": expected I64[" + std::to_string(n) +
                               "], got " + t.dtype + "[" + std::to_string(t.numel()) + "]");
    }
    ref.file->read(t, out);
  };
  read_meta("layer_multipliers", 3, params_.multipliers);
  read_meta("ngram_heads_vocab_sizes", NGRAM_HEADS, params_.head_sizes);
  read_meta("ngram_heads_offsets", NGRAM_HEADS, params_.head_offsets);

  {
    const SafetensorsRef ref = model.at(pre + "ngram_embedding.weight_scale");
    const SafetensorsTensor& t = *ref.tensor;
    if (t.dtype == "F32" && t.numel() == 1) {
      ref.file->read(t, &params_.weight_scale);
    } else if (t.dtype == "BF16" && t.numel() == 1) {
      std::uint16_t bits = 0;
      ref.file->read(t, &bits);
      const std::uint32_t w = std::uint32_t(bits) << 16;
      std::memcpy(&params_.weight_scale, &w, 4);
    } else {
      throw std::runtime_error("qwen4 PLE ngram_embedding.weight_scale: expected F32[1] or "
                               "BF16[1], got " +
                               t.dtype + "[" + std::to_string(t.numel()) + "]");
    }
  }

  shards_.resize(NGRAM_SHARDS);
  std::uint64_t shard_rows = 0;
  for (int s = 0; s < NGRAM_SHARDS; ++s) {
    const SafetensorsRef ref =
        model.at(pre + "ngram_embedding.shard_" + std::to_string(s) + ".weight");
    const SafetensorsTensor& t = *ref.tensor;
    if (t.dtype != "F8_E4M3") {
      throw std::runtime_error("qwen4 PLE shard " + std::to_string(s) + ": expected F8_E4M3, got " +
                               t.dtype);
    }
    if (t.shape.size() != 2 || t.shape[1] != NGRAM_ROW_BYTES) {
      throw std::runtime_error("qwen4 PLE shard " + std::to_string(s) + ": expected [" +
                               std::to_string(t.shape.empty() ? 0 : t.shape[0]) + ", " +
                               std::to_string(NGRAM_ROW_BYTES) + "], got rank " +
                               std::to_string(t.shape.size()));
    }
    if (s == 0) {
      shard_rows = static_cast<std::uint64_t>(t.shape[0]);
    } else if (static_cast<std::uint64_t>(t.shape[0]) != shard_rows) {
      throw std::runtime_error("qwen4 PLE shard " + std::to_string(s) + ": row count " +
                               std::to_string(t.shape[0]) + " != shard 0's " +
                               std::to_string(shard_rows));
    }
    shards_[s] = Shard{ref.file, t.offset, t.bytes};
  }
  params_.shard_rows = shard_rows;
  params_.total_rows = shard_rows * NGRAM_SHARDS;

  for (int h = 0; h < NGRAM_HEADS; ++h) {
    if (params_.head_sizes[h] <= 0 || params_.head_offsets[h] < 0 ||
        params_.head_offsets[h] + params_.head_sizes[h] >
            static_cast<std::int64_t>(params_.total_rows)) {
      throw std::runtime_error("qwen4 PLE head " + std::to_string(h) + ": range [" +
                               std::to_string(params_.head_offsets[h]) + ", " +
                               std::to_string(params_.head_offsets[h] + params_.head_sizes[h]) +
                               ") exceeds the " + std::to_string(params_.total_rows) +
                               "-row table");
    }
  }

  for (int s = 0; s < NGRAM_SHARDS; ++s) {
    const SafetensorsFile* file = shards_[s].file;
    void* base = nullptr;
    for (const FileMap& fm : file_maps_) {
      if (fm.file == file) {
        base = fm.base;
        break;
      }
    }
    if (base == nullptr) {
      base = ::mmap(nullptr, file->file_size(), PROT_READ, MAP_PRIVATE, file->fd(), 0);
      if (base == MAP_FAILED) {
        release_host_mappings();
        throw std::runtime_error("qwen4 PLE: mmap of " + file->path().string() + " failed");
      }
      file_maps_.push_back(FileMap{file, base, file->file_size()});
    }
    shards_[s].mapped = static_cast<char*>(base) + shards_[s].offset;
  }
}

PleStore::~PleStore() {
  if (prewarm_.joinable()) prewarm_.join();
  release_host_mappings();
}

void PleStore::read_shard(int s, void* dst) const {
  if (s < 0 || s >= NGRAM_SHARDS) {
    throw std::out_of_range("qwen4 PLE: shard " + std::to_string(s) + " out of range");
  }
  const Shard& sh = shards_[s];
  sh.file->read_range(sh.offset, sh.bytes, dst);
}

void PleStore::release_host_mappings() {
  for (Shard& sh : shards_) sh.mapped = nullptr;
  for (FileMap& fm : file_maps_) ::munmap(fm.base, fm.bytes);
  file_maps_.clear();
}

void PleStore::start_background_prewarm() {
  std::lock_guard<std::mutex> lock(prewarm_mutex_);
  if (prewarm_started_) return;
  prewarm_started_ = true;
  const char* force = std::getenv("OBLINFER_PLE_PREWARM");
  const bool forced = force != nullptr && std::string_view(force) == "1";
  if (!forced) {
    const std::uint64_t avail = read_mem_available_bytes();
    if (avail < table_bytes() + (8ull << 30)) {
      spdlog::warn("qwen4 PLE prewarm skipped: {} MiB MemAvailable < {} MiB table + 8 GiB "
                   "headroom",
                   avail >> 20, table_bytes() >> 20);
      return;
    }
  }
  const std::uint64_t bytes_per_shard = shard_bytes();
  prewarm_ = std::thread([this, bytes_per_shard] {
    std::vector<char> scratch(1 << 20);
    for (int s = 0; s < NGRAM_SHARDS; ++s) {
      const Shard& sh = shards_[s];
      for (std::uint64_t off = 0; off < sh.bytes; off += scratch.size()) {
        const std::uint64_t n = std::min<std::uint64_t>(scratch.size(), sh.bytes - off);
        sh.file->read_range(sh.offset + off, n, scratch.data());
      }
    }
    spdlog::info("qwen4 PLE prewarm done: {:.2f} GiB read sequentially",
                 double(table_bytes()) / (1ull << 30));
  });
}

void PleStore::gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                             std::uint8_t* staging) {
  if (T <= 0) return;
  std::vector<std::uint64_t> ids(std::size_t(T) * NGRAM_HEADS);
  ngram_row_ids(params_, tokens, T, history, ids.data());
  note_lookups(std::uint64_t(T) * NGRAM_HEADS);

  const std::uint64_t rows = params_.shard_rows;
  auto gather_range = [&](int t0, int t1) {
    for (int t = t0; t < t1; ++t) {
      std::uint8_t* dst = staging + std::size_t(t) * PLE_EMBED_DIM;
      const std::uint64_t* row_ids = ids.data() + std::size_t(t) * NGRAM_HEADS;
      for (int h = 0; h < NGRAM_HEADS; ++h) {
        const std::uint64_t row = row_ids[h];
        const Shard& sh = shards_[static_cast<std::size_t>(row / rows)];
        const std::uint64_t local = row % rows;
        std::memcpy(dst + std::size_t(h) * NGRAM_ROW_BYTES,
                    static_cast<const std::uint8_t*>(sh.mapped) + local * NGRAM_ROW_BYTES,
                    NGRAM_ROW_BYTES);
      }
    }
  };

  // Big batches gather with several threads: the rows scatter over the whole table, so concurrency
  // is what fills the DRAM/NVMe queue.
  int nthreads = 1;
  if (T >= 64) {
    const unsigned hw = std::thread::hardware_concurrency();
    nthreads = std::clamp<int>(static_cast<int>(hw == 0 ? 1 : hw), 1, 8);
    if (T / nthreads < 32) nthreads = std::max(1, T / 32);
  }
  if (nthreads <= 1) {
    gather_range(0, T);
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(nthreads));
  const int chunk = (T + nthreads - 1) / nthreads;
  for (int i = 0; i < nthreads; ++i) {
    const int t0 = i * chunk;
    const int t1 = std::min(T, t0 + chunk);
    if (t0 >= t1) break;
    threads.emplace_back(gather_range, t0, t1);
  }
  for (std::thread& th : threads) th.join();
}

}  // namespace oblinfer::arch::qwen4