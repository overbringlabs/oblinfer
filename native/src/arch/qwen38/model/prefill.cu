// Phase 5 P0: chunked prompt ingestion. step_batch() runs n teacher-forced rows (1..8) through the whole
// model in one weight pass per matmul — the verify step's shape, and exactly what prefill needs: a prompt
// row attends only to earlier positions (the store plus the causal staircase are already the verify
// kernel's contract), no acceptance logic is involved, and every 8 rows amortise one read of the span's
// weights instead of eight. This turns ingestion from the decode loop's ~150 tok/s into one pass per chunk.
//
// The batched GDN scan agrees with the per-token recurrence to fp32 rounding, not bitwise (decoder.h's
// step_batch contract; the staged kernel reduces as a tree). The gate that measures what that costs lives
// in tests/model/test_qwen38_prefill.cpp: the continuation ids after a chunked ingest must equal the
// continuation ids after the per-token ingest of the same stream. A dense pack has no router, so unlike
// the qwen35moe P0 audit there is no discrete-flip escape hatch to blame: a mismatch is a defect to
// root-cause against the committed states, not a rounding regime to accept.
#include "arch/qwen38/model/decoder.h"

#include <algorithm>

namespace ingine::arch::qwen38 {

bool Decoder::prefill(const int* ids, int len, int pos, int* next, std::string* error) {
  if (!ids || !next) {
    if (error) *error = "prefill: null argument";
    return false;
  }
  if (len < 1) {
    if (error) *error = "prefill: empty prompt";
    return false;
  }
  if (pos < 0 || pos + len > max_pos()) {
    if (error) *error = "prefill: positions outside the cache";
    return false;
  }
  int scratch[kBatchMax];
  int last = 0;  // the row of the final chunk that carries the prompt's last token
  for (int p = 0; p < len;) {
    const int n = std::min(len - p, kBatchMax);
    if (!step_batch(ids + p, n, pos + p, scratch, error)) return false;
    p += n;
    last = n - 1;
  }
  *next = scratch[last];
  return true;
}

}  // namespace ingine::arch::qwen38
