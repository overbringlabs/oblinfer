// Prefill driver: a prompt ingested through the prefill-width block instead of one token at a time.
//
// step() is the correctness path, so a prompt of P tokens costs P passes over the 2.24 GB of weights, P
// lm_head passes of 286 MB and P logits readbacks of 993 KB with an argmax each. The batch block reads the
// weights once for BATCH_MAX rows and the prefill block reads them once for a whole chunk; a prompt needs its
// rows ingested, not sampled. This walks the prompt in chunks of kPrefillChunk rows through
// Decoder::step_chunk_ingest (one tiled GEMM per dense projection, the grouped expert GEMM over the chunk's
// pairs, the head only for the rows the caller names), so the prompt costs its weight traffic once per chunk
// instead of once per token. One head over the last chunk is therefore what a prompt costs beyond that.
//
// The first eight positions of a prompt that starts at position 0 go through Decoder::step instead: those rows
// are then the token path's to the last bit, which is the anchor the depth bench's state gate compares. From
// position 8 on a chunk's rows are the token path's positions from the same activations, and only the last bits
// differ, because a 64-row tile sums the projections in another order.
//
// Rows are contiguous in position: ids[0] sits at `pos`, ids[n-1] at pos + n - 1.
#pragma once

#include <span>
#include <string>
#include <vector>

#include "vision/qwen3vl/mrope.h"

namespace oblinfer::arch::qwen35moe {

class Decoder;
class MtpDrafter;

// Prompt rows one pass over the weights covers. QWEN35MOE_PREFILL_CHUNK overrides it, clamped to
// [BATCH_MAX, Decoder::kPrefillRows]. 1024 (lever #1, R-20261207-02 §3): the grouped expert block reaches
// every expert by 256 rows, so the wider chunk buys MoE nothing — what it buys is the halved KV re-read and
// halved round count per token at depth, measured on the chunk-vs-token A/B below (not yet banked: the
// 512-vs-1024 A/B rows of f9a7127's message were a mislabeled arm and are WITHDRAWN pending re-measure).
inline constexpr int kPrefillChunk = 1024;

// Ingests ids[0..n-1] at pos..pos+n-1. `logit_rows` are prompt row indices (0-based inside `ids`) whose logits
// are wanted; `logits` receives them in the order given, VOCAB floats each, and is resized for that. An empty
// `logit_rows` runs no head and reads nothing back — the last chunk of a prefill is the one that needs logits.
//
// With `drafter` the same pass also fills the drafter's prompt-cache rows, a chunk of residuals at a time through
// MtpDrafter::fill_cache_batch: row q of the cache is (token q, trunk residual q - 1), so the chunk that ingested
// position q is the one that can hand it over. The rows the prefill produces that a chunk cannot are the very
// first (row 0 reads its own residual) and each chunk's first row (which reads the previous chunk's last
// residual); both are filled from the row the pass already holds, so the warm-up costs the trunk no extra work.
bool prefill(Decoder& decoder, const int* ids, int n, int pos, const std::vector<int>& logit_rows,
             std::vector<float>* logits, std::string* error, MtpDrafter* drafter = nullptr,
             const std::int32_t* pos_t = nullptr, const std::int32_t* pos_h = nullptr,
             const std::int32_t* pos_w = nullptr,
             std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices = {});

// The common case: ingest the prompt and keep the last row's logits, which is the distribution a request
// samples its first token from.
bool prefill_last(Decoder& decoder, const int* ids, int n, int pos, std::vector<float>* logits,
                  std::string* error, MtpDrafter* drafter = nullptr, const std::int32_t* pos_t = nullptr,
                  const std::int32_t* pos_h = nullptr, const std::int32_t* pos_w = nullptr,
                  std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices = {});

}  // namespace oblinfer::arch::qwen35moe
