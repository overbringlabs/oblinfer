// Chunked prefill for Nemotron-H: advances decoder Mamba states and attention KV caches in order.
#pragma once

#include "arch/nemotron_h/model/config.h"
#include "arch/nemotron_h/model/decoder.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

namespace oblinfer::arch::nemotron_h {

struct PrefillStats {
  double seconds = 0.0;
  int chunks = 0;
};

// Range guard shared by the runtime and the config-only test path.
bool prefill_bounds_ok(const ResolvedConfig& cfg, std::int64_t start_pos, std::size_t count);

// Feeds `ids` starting at absolute `start_pos`, `chunk` tokens at a time. Mutates decoder state and KV caches.
// `after_chunk` runs once per chunk with (chunk start position, chunk length) once that chunk's state is live.
PrefillStats prefill_chunked(NemotronDecoder* decoder, std::span<const int32_t> ids, std::int64_t start_pos,
                             int chunk, cudaStream_t stream,
                             const std::function<void(std::int64_t, int)>& after_chunk = nullptr);

}  // namespace oblinfer::arch::nemotron_h
