#include "arch/qwen35moe/model/prefill.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "arch/qwen35moe/kernels/batch/batch_gemv.h"
#include "arch/qwen35moe/model/decoder.h"
#include "arch/qwen35moe/model/model_data.h"

namespace ingine::arch::qwen35moe {

namespace {

// The batch kernels are instantiated for 1..BATCH_MAX rows and a block of BATCH_MAX is where the weight read
// is amortised best: one pass over the weights per eight prompt tokens.
constexpr int kPrefillChunk = kernels::BATCH_MAX;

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
    std::vector<float> staged;
    for (int start = 0; start < n; start += kPrefillChunk) {
      const int rows = std::min(kPrefillChunk, n - start);
      // The requested rows that fall in this chunk, as row indices inside the block, with the slot each one's
      // logits belong in (the caller's order is not the block's order).
      int local[kPrefillChunk];
      int slot[kPrefillChunk];
      int count = 0;
      for (std::size_t k = 0; k < logit_rows.size(); ++k) {
        if (logit_rows[k] >= start && logit_rows[k] < start + rows) {
          local[count] = logit_rows[k] - start;
          slot[count] = static_cast<int>(k);
          ++count;
        }
      }
      if (count > 0) staged.resize(std::size_t(count) * VOCAB);
      if (!decoder.step_batch_ingest(ids + start, rows, pos + start, count > 0 ? local : nullptr, count,
                                     count > 0 ? staged.data() : nullptr, error)) {
        return false;
      }
      for (int j = 0; j < count; ++j) {
        std::memcpy(&(*logits)[std::size_t(slot[j]) * VOCAB], &staged[std::size_t(j) * VOCAB],
                    std::size_t(VOCAB) * sizeof(float));
      }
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
