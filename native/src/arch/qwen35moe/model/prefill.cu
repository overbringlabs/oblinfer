#include "arch/qwen35moe/model/prefill.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "arch/qwen35moe/kernels/batch/batch_gemv.h"
#include "arch/qwen35moe/model/decoder.h"
#include "arch/qwen35moe/model/model_data.h"

namespace ingine::arch::qwen35moe {

namespace {

// The rows one pass over the weights covers: kPrefillChunk, clamped to what the decoder's chunk state holds.
// QWEN35MOE_PREFILL_CHUNK exists to sweep the chunk width against the launch count and the expert traffic.
int chunk_rows() {
  const char* v = std::getenv("QWEN35MOE_PREFILL_CHUNK");
  const int rows = v ? std::atoi(v) : kPrefillChunk;
  return std::clamp(rows, kernels::BATCH_MAX, Decoder::kPrefillRows);
}

}  // namespace

bool prefill(Decoder& decoder, const int* ids, int n, int pos, const std::vector<int>& logit_rows,
             std::vector<float>* logits, std::string* error) {
  try {
    if (!logits) throw std::runtime_error("prefill: null logits");
    if (n < 0) throw std::runtime_error("prefill: negative length");
    if (n > 0 && !ids) throw std::runtime_error("prefill: null ids");
    for (int row : logit_rows) {
      if (row < 0 || row >= n) {
        throw std::runtime_error("prefill: logits row " + std::to_string(row) + " outside the " +
                                 std::to_string(n) + "-token prompt");
      }
    }
    logits->assign(logit_rows.size() * std::size_t(VOCAB), 0.0f);
    const int chunk = chunk_rows();
    std::vector<int> local;
    std::vector<int> slot;
    std::vector<float> staged;
    for (int start = 0; start < n;) {
      // The first block of a prompt that starts at position 0 is ingested by the token path itself, so the
      // prompt's first cache rows are the per-token run's to the last byte and the state gate anchors on them.
      // Eight steps, ~6 ms each on the two-card box; a chunk past them is compared on its own.
      if (pos == 0 && start == 0 && n > kernels::BATCH_MAX) {
        for (int t = 0; t < kernels::BATCH_MAX; ++t) {
          int next = 0;
          if (!decoder.step(ids[t], pos + t, &next, error)) return false;
          for (std::size_t k = 0; k < logit_rows.size(); ++k) {
            if (logit_rows[k] == t) {
              std::memcpy(&(*logits)[k * std::size_t(VOCAB)], decoder.logits().data(),
                          std::size_t(VOCAB) * sizeof(float));
            }
          }
        }
        start = kernels::BATCH_MAX;
        continue;
      }
      const int rows = std::min(chunk, n - start);

      // The requested rows that fall in this chunk, as row indices inside the block, with the slot each one's
      // logits belong in (the caller's order is not the block's order).
      local.clear();
      slot.clear();
      for (std::size_t k = 0; k < logit_rows.size(); ++k) {
        if (logit_rows[k] >= start && logit_rows[k] < start + rows) {
          local.push_back(logit_rows[k] - start);
          slot.push_back(static_cast<int>(k));
        }
      }
      const int count = static_cast<int>(local.size());
      if (count > 0) staged.resize(std::size_t(count) * VOCAB);
      if (!decoder.step_chunk_ingest(ids + start, rows, pos + start, count > 0 ? local.data() : nullptr, count,
                                     count > 0 ? staged.data() : nullptr, error)) {
        return false;
      }
      for (int j = 0; j < count; ++j) {
        std::memcpy(&(*logits)[std::size_t(slot[j]) * VOCAB], &staged[std::size_t(j) * VOCAB],
                    std::size_t(VOCAB) * sizeof(float));
      }
      start += rows;
    }
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool prefill_last(Decoder& decoder, const int* ids, int n, int pos, std::vector<float>* logits,
                  std::string* error) {
  if (n <= 0) {
    if (error) *error = "prefill_last: empty prompt";
    return false;
  }
  const std::vector<int> last{n - 1};
  return prefill(decoder, ids, n, pos, last, logits, error);
}

}  // namespace ingine::arch::qwen35moe
