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
#include <chrono>
#include <cstdio>

namespace oblinfer::arch::qwen38 {

namespace {
// Re-express image slices (row_in_chunk relative to ids[0]) for a window [from, to), clamped and shifted.
std::vector<vision::qwen3vl::VisionChunkSlice> slice_window(
    std::span<const vision::qwen3vl::VisionChunkSlice> slices, int from, int to) {
  std::vector<vision::qwen3vl::VisionChunkSlice> out;
  for (const vision::qwen3vl::VisionChunkSlice& sl : slices) {
    const int begin = std::max(from, sl.row_in_chunk);
    const int end = std::min(to, sl.row_in_chunk + sl.count);
    if (end <= begin) continue;
    vision::qwen3vl::VisionChunkSlice w;
    w.row_in_chunk = begin - from;
    w.count = end - begin;
    w.src_host = sl.src_host + std::size_t(begin - sl.row_in_chunk) * Qwen38Shape::HIDDEN;
    out.push_back(w);
  }
  return out;
}
}  // namespace

bool Decoder::prefill(const int* ids, int len, int pos, int* next, std::string* error) {
  return prefill(ids, len, pos, next, nullptr, error);
}

bool Decoder::prefill(const int* ids, int len, int pos, int* next, MtpDrafter* drafter, std::string* error,
                      const std::int32_t* pos_t, const std::int32_t* pos_h, const std::int32_t* pos_w,
                      std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices) {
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
  // P3b -> default flipped 2026-12-02 (route B): wide chunk ingest IS the serving default. The
  // 8-row step_batch chain violates the spec-vs-plain ids contract at 117k (w-ses4: diverge@5,
  // 2026-12-02 — the deep family-gap tie class), never takes the tile-GEMM/flash-mma gains, and the
  // server injects no env, so the old cautious default shipped the broken path. QWEN38_PREFILL_CHUNK
  // pins any width 8..kChunkRows (8 = legacy escape hatch, still the bisection instrument).
  int chunk_rows = kChunkRows;
  if (const char* e = std::getenv("QWEN38_PREFILL_CHUNK")) {
    const int v = std::atoi(e);
    if (v > kBatchMax && v <= kChunkRows) chunk_rows = v;
    if (v == kBatchMax) chunk_rows = kBatchMax;
  }
  if (drafter) {
    // P1: the carried fc-hidden for the very first chunk. Position pos-1's residual is unknown to a
    // cold fill (the warm chain never runs at p=0 either), so row 0 of chunk 0 gets zeros; every
    // later chunk carries the true residual of its predecessor's last row. The hshift tile lives in
    // whichever scratch the driver mode allocates lazily, so make sure that one exists first.
    if (chunk_rows > kBatchMax) {
      if (!ensure_chunk_scratch(error)) return false;
      use(1);
      if (cudaMemsetAsync(chunk_[1].hshift + std::size_t(kChunkRows) * Qwen38Shape::HIDDEN, 0,
                          sizeof(float) * Qwen38Shape::HIDDEN, stream(1)) != cudaSuccess) {
        if (error) *error = "prefill: carried residual clear failed";
        return false;
      }
    } else {
      if (!batch_ready_ && !ensure_batch_scratch(error)) return false;  // caller-gated allocator
      use(1);
      if (cudaMemsetAsync(batch_[1].hshift + std::size_t(kBatchMax) * Qwen38Shape::HIDDEN, 0,
                          sizeof(float) * Qwen38Shape::HIDDEN, stream(1)) != cudaSuccess) {
        if (error) *error = "prefill: carried residual clear failed";
        return false;
      }
    }
  }
  for (int p = 0; p < len;) {
    const int n = std::min(len - p, chunk_rows);
    // QWEN38_CHUNK_FORCE: route even <=8-row chunks through step_chunk (width-8 bisection: if this
    // diverges where step_batch is proven, the bug is in step_chunk's body, not in wide widths).
    const bool force = std::getenv("QWEN38_CHUNK_FORCE") != nullptr;
    const bool wide = n > kBatchMax || force || pos_t != nullptr;  // vision windows cannot run step_batch
    if (wide) {
      // P3b wide ingest: tile-GEMM spans + chunk GDN scan. The head runs only on the final chunk.
      int seed_row = -1;
      if (!step_chunk(ids + p, n, pos + p, p + n >= len ? &seed_row : nullptr, error,
                      pos_t ? pos_t + p : nullptr, pos_h ? pos_h + p : nullptr, pos_w ? pos_w + p : nullptr,
                      slice_window(vision_slices, p, p + n)))
        return false;
      if (p + n >= len) {
        scratch[0] = seed_row;  // continuation of the prompt's last row
        last = 0;
      }
    } else if (!step_batch(ids + p, n, pos + p, scratch, error)) {
      return false;
    }
    if (drafter) {
      use(1);
      const cudaStream_t st = stream(1);
      float* hs = wide ? chunk_[1].hshift : batch_[1].hshift;
      const float* carry = hs + std::size_t(wide ? kChunkRows : kBatchMax) * Qwen38Shape::HIDDEN;
      // The chunk's residual rows: step_chunk leaves chunk_[1].x as the final trunk residual per row;
      // batch mode reads the batch scratch. Both valid until the next ingest call.
      const float* res = wide ? chunk_[1].x : batch_hidden(1);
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
      // M9 (L7 review): fill-lap timing under QWEN38_CHUNK_TIME — settles the fill's true cost band
      // (3-8 s model vs the retracted 130-172 s subtraction) without touching anything else.
      static const bool ftime = std::getenv("QWEN38_CHUNK_TIME") != nullptr;
      static double fill_ms = 0.0;
      static int fill_calls = 0;
      static struct FillAcc {
        ~FillAcc() {
          if (fill_calls) {
            std::printf("[fill-time] %d calls, %.1f ms total\n", fill_calls, fill_ms);
            std::fflush(stdout);
          }
        }
      } facc;
      const auto ft0 = std::chrono::steady_clock::now();
      if (n > fstart && !drafter->fill_cache_batch(ids + p + fstart, hs + fstart * Qwen38Shape::HIDDEN,
                                                   n - fstart, pos + p + fstart, error,
                                                   pos_t ? pos_t + p + fstart : nullptr,
                                                   pos_h ? pos_h + p + fstart : nullptr,
                                                   pos_w ? pos_w + p + fstart : nullptr,
                                                   slice_window(vision_slices, p + fstart, p + n)))
        return false;
      if (ftime) {
        fill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ft0).count();
        ++fill_calls;
      }
    }
    p += n;
    // Wide chunks seed exactly one row — scratch[0]. The unconditional last = n - 1 read
    // scratch[63] past the 8-element stack array: every chunk-64 "got" id was garbage (2026-11-30).
    last = wide ? 0 : n - 1;
    ingest_wide_ = wide;
    ingest_begin_ = p - n;  // ingest_hidden maps an absolute position to the last chunk's rows
  }
  *next = scratch[last];
  return true;
}

}  // namespace oblinfer::arch::qwen38
