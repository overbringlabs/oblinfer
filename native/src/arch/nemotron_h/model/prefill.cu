#include "arch/nemotron_h/model/prefill.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace oblinfer::arch::nemotron_h {

bool prefill_bounds_ok(const ResolvedConfig& cfg, std::int64_t start_pos, std::size_t count) {
  if (start_pos < 0 || start_pos >= cfg.max_pos) return false;
  const auto room = static_cast<std::uint64_t>(cfg.max_pos - start_pos);
  return static_cast<std::uint64_t>(count) <= room;
}

PrefillStats prefill_chunked(NemotronDecoder* decoder, std::span<const int32_t> ids, std::int64_t start_pos,
                             int chunk, cudaStream_t stream,
                             const std::function<void(std::int64_t, int)>& after_chunk) {
  if (decoder == nullptr) throw std::runtime_error("nemotron_h prefill: null decoder");
  if (chunk <= 0) throw std::runtime_error("nemotron_h prefill: chunk must be positive");
  if (!prefill_bounds_ok(decoder->config(), start_pos, ids.size()))
    throw std::runtime_error("nemotron_h prefill: position range outside config ceiling");

  const auto t0 = std::chrono::steady_clock::now();
  int chunks = 0;
  for (std::size_t off = 0; off < ids.size(); off += static_cast<std::size_t>(chunk)) {
    const int n = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(chunk), ids.size() - off));
    decoder->prefill_chunk(ids.data() + off, start_pos + static_cast<std::int64_t>(off), n, stream);
    if (after_chunk) after_chunk(start_pos + static_cast<std::int64_t>(off), n);
    ++chunks;
  }
  const auto t1 = std::chrono::steady_clock::now();
  return {std::chrono::duration<double>(t1 - t0).count(), chunks};
}

}  // namespace oblinfer::arch::nemotron_h
