#include "arch/qwen35moe/model/prefill.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

#include "arch/qwen35moe/kernels/batch/batch_gemv.h"
#include "arch/qwen35moe/model/decoder.h"
#include "arch/qwen35moe/model/model_data.h"
#include "arch/qwen35moe/model/mtp.h"

namespace oblinfer::arch::qwen35moe {

namespace {

// The rows one pass over the weights covers: kPrefillChunk, clamped to what the decoder's chunk state holds.
// QWEN35MOE_PREFILL_CHUNK exists to sweep the chunk width against the launch count and the expert traffic.
int chunk_rows() {
  const char* v = std::getenv("QWEN35MOE_PREFILL_CHUNK");
  const int rows = v ? std::atoi(v) : kPrefillChunk;
  return std::clamp(rows, kernels::BATCH_MAX, Decoder::kPrefillRows);
}

// Re-express the caller's image slices (row_in_chunk relative to ids[0]) for a window of rows [from, to),
// clamped and shifted. Text runs pass an empty span and get an empty one back.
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
    w.src_host = sl.src_host + std::size_t(begin - sl.row_in_chunk) * HIDDEN;
    out.push_back(w);
  }
  return out;
}

// The drafter's cache rows a chunk makes fillable. Row q is (token q, trunk residual q - 1), so the chunk that
// ingested position q holds every row's hidden state but its first: chunk row j is the residual of position
// pos + start + j, which is what row pos + start + j + 1 reads. The first row of the chunk (and row 0 of a
// prompt) reads the residual the pass already holds — the previous chunk's last, or, at the very start, its own
// row, which is the unscored seed the acceptance harness has always used.
bool fill_drafter_chunk(MtpDrafter& drafter, const int* ids, int start, int rows, int pos, const float* prev,
                        const float* residuals, std::string* error, const std::int32_t* pos_t,
                        const std::int32_t* pos_h, const std::int32_t* pos_w,
                        std::span<const vision::qwen3vl::VisionChunkSlice> slices,
                        const float* chunk_embed, bool sync_tail = true) {
  const float* first = prev ? prev : residuals;
  // Row windows: the seed row is ids[start]; the batch is ids[start+1 .. start+rows), so the vision arrays
  // and slices shift by one between the two calls (empty slices and null arrays on a text run do nothing).
  if (!drafter.fill_cache_batch(ids + start, first, 1, pos + start, error, pos_t ? pos_t + start : nullptr,
                                pos_h ? pos_h + start : nullptr, pos_w ? pos_w + start : nullptr,
                                slice_window(slices, start, start + 1), chunk_embed, start, sync_tail)) {
    return false;
  }
  if (rows > 1 && !drafter.fill_cache_batch(ids + start + 1, residuals, rows - 1, pos + start + 1, error,
                                            pos_t ? pos_t + start + 1 : nullptr,
                                            pos_h ? pos_h + start + 1 : nullptr,
                                            pos_w ? pos_w + start + 1 : nullptr,
                                            slice_window(slices, start + 1, start + rows), chunk_embed, start + 1,
                                            sync_tail)) {
    return false;
  }
  return true;
}

}  // namespace

bool prefill(Decoder& decoder, const int* ids, int n, int pos, const std::vector<int>& logit_rows,
             std::vector<float>* logits, std::string* error, MtpDrafter* drafter, const std::int32_t* pos_t,
             const std::int32_t* pos_h, const std::int32_t* pos_w,
             std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices) {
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

    // The drafter feed's device rows: the previous chunk's last residual (one row, reused) and the eight the
    // token path keeps while it steps, which are what the batch needs after it.
    auto free_row = [](float* p) {
      if (p) cudaFree(p);
    };
    std::unique_ptr<float, decltype(free_row)> prev_row(nullptr, free_row);
    std::unique_ptr<float, decltype(free_row)> token_rows(nullptr, free_row);
    // Layer split: the chunk rows staged onto the primary for the drafter feed (lazy, one chunk wide).
    std::unique_ptr<float, decltype(free_row)> staged_rows(nullptr, free_row);
    if (drafter) cudaSetDevice(decoder.primary_device());
    if (drafter) {
      float* p = nullptr;
      if (cudaMalloc(reinterpret_cast<void**>(&p),
                     std::size_t(kernels::BATCH_MAX) * HIDDEN * sizeof(float)) != cudaSuccess) {
        throw std::runtime_error("prefill: drafter feed row allocation");
      }
      token_rows.reset(p);
      p = nullptr;
      if (cudaMalloc(reinterpret_cast<void**>(&p), std::size_t(HIDDEN) * sizeof(float)) != cudaSuccess) {
        throw std::runtime_error("prefill: drafter feed previous-row allocation");
      }
      prev_row.reset(p);
    }
    float* const prev = prev_row.get();
    const float* first = nullptr;  // the residual of the position before the chunk, once a chunk has run

    std::vector<int> local;
    std::vector<int> slot;
    std::vector<float> staged;
    for (int start = 0; start < n;) {
      // The first block of a prompt that starts at position 0 is ingested by the token path itself, so the
      // prompt's first cache rows are the per-token run's to the last byte and the state gate anchors on them.
      // Eight steps, ~6 ms each on the two-card box; a chunk past them is compared on its own.
      // A multimodal prompt skips it: step() carries scalar positions and cannot place an image at row 4.
      if (pos == 0 && start == 0 && n > kernels::BATCH_MAX && pos_t == nullptr) {
        for (int t = 0; t < kernels::BATCH_MAX; ++t) {
          int next = 0;
          if (!decoder.step(ids[t], pos + t, &next, error)) return false;
          for (std::size_t k = 0; k < logit_rows.size(); ++k) {
            if (logit_rows[k] == t) {
              std::memcpy(&(*logits)[k * std::size_t(VOCAB)], decoder.logits().data(),
                          std::size_t(VOCAB) * sizeof(float));
            }
          }
          if (drafter) {
            if (cudaMemcpy(token_rows.get() + std::size_t(t) * HIDDEN, decoder.residual_dev(),
                           std::size_t(HIDDEN) * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess) {
              throw std::runtime_error("prefill: drafter feed residual copy");
            }
          }
        }
        if (drafter) {
          // Row 0 reads the first position's own residual; rows 1..7 read residuals 0..6, one call.
          if (!drafter->fill_cache_batch(ids, token_rows.get(), 1, pos, error)) return false;
          if (!drafter->fill_cache_batch(ids + 1, token_rows.get(), kernels::BATCH_MAX - 1, pos + 1, error)) {
            return false;
          }
          if (cudaMemcpy(prev, token_rows.get() + std::size_t(kernels::BATCH_MAX - 1) * HIDDEN,
                         std::size_t(HIDDEN) * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess) {
            throw std::runtime_error("prefill: drafter feed previous-row copy");
          }
          first = prev;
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
      // step_chunk_ingest wants the arrays sliced to this chunk: the same rows window [start, start + rows).
      const auto chunk_slices = slice_window(vision_slices, start, start + rows);
      if (!decoder.step_chunk_ingest(ids + start, rows, pos + start, count > 0 ? local.data() : nullptr, count,
                                     count > 0 ? staged.data() : nullptr, error,
                                     pos_t ? pos_t + start : nullptr, pos_h ? pos_h + start : nullptr,
                                     pos_w ? pos_w + start : nullptr, chunk_slices)) {
        return false;
      }
      for (int j = 0; j < count; ++j) {
        std::memcpy(&(*logits)[std::size_t(slot[j]) * VOCAB], &staged[std::size_t(j) * VOCAB],
                    std::size_t(VOCAB) * sizeof(float));
      }
      if (drafter) {
        // The chunk's residuals live on the decoder's stream and the fill runs on the drafter's. Overlapped
        // prefill (PR-2b-2-ii) replaces the device-wide sync with the block's done-event on the drafter's
        // stream, and the previous-row copy rides that stream so its enqueue is the feed witness the next
        // block's A stage waits. Without overlap the old contract stands: sync, copy, fill.
        const bool ov = decoder.chunk_feed_active();
        if (ov) {
          if (!drafter->wait_for_event(decoder.chunk_b_done_event()))
            throw std::runtime_error("prefill: drafter feed wait failed");
        } else if (cudaDeviceSynchronize() != cudaSuccess) {
          throw std::runtime_error("prefill: drafter feed sync");
        }
        const float* residuals = decoder.chunk_residual_dev(0);
        if (!residuals) throw std::runtime_error("prefill: the chunk left no residual rows");
        // Layer split: the rows sit on the last layer's owner card; the fill's kernels are bound to the
        // primary and would fault on a remote pointer. Stage the chunk's rows over (cross-device D2D is
        // runtime-staged; 8 MB a chunk against a ~220 ms block is noise). `residuals` doubles as the
        // embedding rows (chunk_embed_dev reads the same x buffer), so one stage serves both.
        if (decoder.chunk_residual_on_peer()) {
          if (!staged_rows) {
            float* p = nullptr;
            if (cudaMalloc(reinterpret_cast<void**>(&p),
                           std::size_t(Decoder::kPrefillRows) * HIDDEN * sizeof(float)) != cudaSuccess)
              throw std::runtime_error("prefill: drafter feed row staging");
            staged_rows.reset(p);
          }
          if (cudaMemcpy(staged_rows.get(), residuals, std::size_t(rows) * HIDDEN * sizeof(float),
                         cudaMemcpyDeviceToDevice) != cudaSuccess)
            throw std::runtime_error("prefill: drafter feed row stage copy");
          residuals = staged_rows.get();
        }
        if (!fill_drafter_chunk(*drafter, ids, start, rows, pos, first, residuals, error, pos_t, pos_h, pos_w,
                                vision_slices, staged_rows ? staged_rows.get() + std::size_t(start) * HIDDEN
                                                           : decoder.chunk_embed_dev(start),
                                !ov))
          return false;
        if (ov) {
          if (cudaMemcpyAsync(prev, residuals + std::size_t(rows - 1) * HIDDEN, std::size_t(HIDDEN) * sizeof(float),
                              cudaMemcpyDeviceToDevice, drafter->feed_stream()) != cudaSuccess)
            throw std::runtime_error("prefill: drafter feed previous-row async copy");
          decoder.chunk_record_feed(drafter->feed_stream());
        } else if (cudaMemcpy(prev, residuals + std::size_t(rows - 1) * HIDDEN, std::size_t(HIDDEN) * sizeof(float),
                              cudaMemcpyDeviceToDevice) != cudaSuccess) {
          throw std::runtime_error("prefill: drafter feed previous-row copy");
        }
        first = prev;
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
                  std::string* error, MtpDrafter* drafter, const std::int32_t* pos_t, const std::int32_t* pos_h,
                  const std::int32_t* pos_w, std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices) {
  if (n <= 0) {
    if (error) *error = "prefill_last: empty prompt";
    return false;
  }
  const std::vector<int> last{n - 1};
  return prefill(decoder, ids, n, pos, last, logits, error, drafter, pos_t, pos_h, pos_w, vision_slices);
}

}  // namespace oblinfer::arch::qwen35moe
