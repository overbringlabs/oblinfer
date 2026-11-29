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
#include "arch/qwen38/model/mtp.h"

#include <algorithm>

namespace ingine::arch::qwen38 {

bool Decoder::prefill(const int* ids, int len, int pos, int* next, std::string* error) {
  return prefill(ids, len, pos, next, nullptr, error);
}

bool Decoder::prefill(const int* ids, int len, int pos, int* next, MtpDrafter* drafter,
                      std::string* error) {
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
  if (drafter) {
    // P1: the carried fc-hidden for the very first chunk. Position pos-1's residual is unknown to a
    // cold fill (the warm chain never runs at p=0 either), so row 0 of chunk 0 gets zeros; every
    // later chunk carries the true residual of its predecessor's last row. The batch scratch is
    // lazily created by step_batch and hshift lives in it, so make sure it exists before touching it.
    if (!ensure_batch_scratch(error)) return false;
    use(1);
    if (cudaMemsetAsync(batch_[1].hshift + std::size_t(kBatchMax) * Qwen38Shape::HIDDEN, 0,
                        sizeof(float) * Qwen38Shape::HIDDEN, stream(1)) != cudaSuccess) {
      if (error) *error = "prefill: carried residual clear failed";
      return false;
    }
  }
  for (int p = 0; p < len;) {
    const int n = std::min(len - p, kBatchMax);
    if (!step_batch(ids + p, n, pos + p, scratch, error)) return false;
    if (drafter) {
      use(1);
      const cudaStream_t st = stream(1);
      float* hs = batch_[1].hshift;
      const float* carry = hs + std::size_t(kBatchMax) * Qwen38Shape::HIDDEN;
      const float* res = batch_hidden(1);  // valid until the next step_batch
      if (cudaMemcpyAsync(hs, carry, sizeof(float) * Qwen38Shape::HIDDEN, cudaMemcpyDeviceToDevice, st) !=
          cudaSuccess) {
        if (error) *error = "prefill: shift copy failed";
        return false;
      }
      if (n > 1 && cudaMemcpyAsync(hs + Qwen38Shape::HIDDEN, res,
                                   sizeof(float) * Qwen38Shape::HIDDEN * (n - 1), cudaMemcpyDeviceToDevice,
                                   st) != cudaSuccess) {
        if (error) *error = "prefill: shift copy failed";
        return false;
      }
      if (cudaMemcpyAsync(const_cast<float*>(carry), res + std::size_t(n - 1) * Qwen38Shape::HIDDEN,
                          sizeof(float) * Qwen38Shape::HIDDEN, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        if (error) *error = "prefill: carry copy failed";
        return false;
      }
      // P1 parity rule: position 0 is never in the drafter's cache — the warm chain starts its loop at
      // row 1, so the plane's row 0 holds zeros in the established flow. Match that: skip row 0 of the
      // first chunk (its fc-hidden half would have no defined predecessor anyway).
      const int fstart = (pos + p == 0) ? 1 : 0;
      if (n > fstart && !drafter->fill_cache_batch(ids + p + fstart, hs + fstart * Qwen38Shape::HIDDEN,
                                                   n - fstart, pos + p + fstart, error))
        return false;
    }
    p += n;
    last = n - 1;
  }
  *next = scratch[last];
  return true;
}

}  // namespace ingine::arch::qwen38
