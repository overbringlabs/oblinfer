#include "arch/qwen38/model/uploader.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "arch/qwen38/model/mtp_fp8.h"
#include "arch/qwen38/model/tensor_names.h"
#include "core/safetensors.h"

namespace oblinfer::arch::qwen38 {
namespace {

// One gather run of a column plane: the file read, both pitched copies and the syncs stay under this
// size, so a big plane is a handful of runs (the qwen35moe uploader's shape).
constexpr std::uint64_t kGatherStageBytes = 8ull << 20;

bool fail(std::string* error, const std::string& what) {
  if (error) *error = what;
  return false;
}

}  // namespace

bool upload_text_model(const std::filesystem::path& snapshot_dir, TextArena* out, std::string* error) {
  const auto started = std::chrono::steady_clock::now();

  // Optional FP8 storage of the MTP block: the eight big BF16 matrices are re-encoded e4m3 on the way
  // in so the drafter reads half the bytes. Off unless asked; the decoder reads the same variable and
  // switches its MTP GEMVs to fp8_gemv. The block's norms stay BF16.
  const bool mtp_fp8 = [] {
    const char* v = std::getenv("QWEN38_MTP_FP8");
    return v != nullptr && std::string(v) == "1";
  }();

  // Optional FP8 storage of the embedding table (D-20261204-04 L2): the replicated [VOCAB, HIDDEN]
  // BF16 lookup table (2.45 GiB per card) re-encoded to packed e4m3 with one per-tensor scale,
  // halving it. The decoder reads the same variable and routes every embedding lookup through the
  // dequantizing gather. Gated by model_qwen38_prefill_quality before any default flip.
  const bool embed_fp8 = [] {
    const char* v = std::getenv("QWEN38_EMBED_FP8");
    return v != nullptr && std::string(v) == "1";
  }();

  std::unique_ptr<SafetensorsModel> model;
  try {
    model = std::make_unique<SafetensorsModel>(snapshot_dir);
  } catch (const std::exception& e) {
    return fail(error, std::string("open checkpoint: ") + e.what());
  }

  // Real headers: every tensor carries its name, stored bytes and stored shape. Vision is classified
  // and skipped; anything the classifier rejects is a hard error, never a silent pass.
  std::vector<TensorSize> sizes;
  std::vector<std::string> all_names = model->names();
  sizes.reserve(all_names.size());
  int vision = 0;
  for (const std::string& name : all_names) {
    const std::optional<TensorName> parsed = parse_tensor_name(name);
    if (!parsed) return fail(error, name + ": unknown name");
    if (parsed->role == Role::Vision) {
      ++vision;
      continue;
    }
    const SafetensorsRef ref = model->find(name);
    TensorSize size{name, ref->bytes, {}};
    size.shape.reserve(ref->shape.size());
    for (const std::int64_t d : ref->shape) size.shape.push_back(std::uint64_t(d));
    sizes.push_back(std::move(size));
  }

  std::string plan_error;
  const auto planned = plan_placement(std::span<const TensorSize>(sizes.data(), sizes.size()), &plan_error,
                                      gdn_split_enabled());
  if (!planned) return fail(error, "placement: " + plan_error);
  const PlacementPlan& plan = *planned;

  TextArena arena;
  arena.plan = plan;
  for (int d = 0; d < 2; ++d) {
    DeviceSpan span;
    span.cuda_device = d;
    span.bytes = std::max<std::uint64_t>(plan.total_bytes_span[std::size_t(d)], 1);
    if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
    if (cudaMalloc(&span.device, span.bytes) != cudaSuccess) {
      return fail(error, "cudaMalloc of " + std::to_string(span.bytes >> 20) + " MiB on device " +
                             std::to_string(d) + " failed");
    }
    arena.spans.push_back(span);
  }

  std::vector<UploadRequest> requests[2];
  cudaStream_t streams[2] = {nullptr, nullptr};
  void* stage = nullptr;
  std::uint64_t stage_bytes = 0;
  void* fp8_stage = nullptr;  // e4m3 codes of one gather run, both spans' halves
  std::uint64_t fp8_stage_bytes = 0;
  std::uint64_t placed_bytes = 0;
  std::uint64_t read_bytes = 0;
  int tensors = 0;

  auto base = [&](int d) { return static_cast<std::byte*>(arena.spans[std::size_t(d)].device); };
  auto ensure_gather_buffers = [&]() -> bool {
    if (streams[0] != nullptr) return true;
    for (int d = 0; d < 2; ++d) {
      if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
      if (cudaStreamCreateWithFlags(&streams[d], cudaStreamNonBlocking) != cudaSuccess) {
        fail(error, "gather stream creation failed");
        return false;
      }
    }
    return true;
  };

  // One slot of the plan against its stored tensor: 0-D scales go to host; whole-row planes
  // (replicated, output split) become contiguous upload requests on both spans; column planes stage
  // through pinned memory and take their columns with one pitched copy per run.
  auto place_slot = [&](const TensorSlot& slot) -> bool {
    const SafetensorsRef ref = model->find(slot.source);
    if (!ref) return fail(error, "missing tensor: " + slot.source);
    ++tensors;
    if (ref->shape.empty()) {  // 0-D artifact: per-tensor scale or calibration scalar, host-side value
      if (ref->bytes != 4) return fail(error, slot.source + ": 0-D tensor is not 4 bytes");
      float value = 0.0f;
      ref.file->read_range(ref->offset, 4, &value);
      arena.scalars.emplace(slot.source, value);
      return true;
    }
    if (mtp_fp8 && slot.parsed.mtp && slot.parsed.role == Role::Dense &&
        slot.parsed.artifact == Artifact::Weight) {
      // QWEN38_MTP_FP8: the MTP block's big BF16 matrices re-encoded to packed e4m3 with one
      // per-tensor scale, on either split axis. The source formula is the same for both: span d
      // reads stage + r*row_bytes + d*width (the column half for Input planes, the row half for
      // Output ones — width = row_bytes/2 either way) and writes span_cols = width/2 contiguous
      // codes per row; the drafter's mtp_gemv reads [rows, span_cols] in both cases. fc/o/down
      // are Input-split, q/k/v/gate/up are Output-split (placement.cpp axis_of).
      // The per-tensor scale is amax / 448 over the WHOLE matrix (both spans share it), so it
      // needs a pass before the converting one. The packed fp8 plane occupies the first half of
      // the BF16-sized slot and the rest is zeroed. Technical debt: the arena keeps the BF16
      // footprint (half of every span's plane unused) because shrinking the slot changes both
      // spans' totals and the 256-byte alignment of every following plane — a placement change,
      // not an uploader one.
      if (ref->shape.size() != 2 || ref->bytes % ref->shape[0] != 0) {
        return fail(error, slot.source + ": mtp fp8 needs a 2-D matrix");
      }
      const std::uint64_t rows = std::uint64_t(ref->shape[0]);
      const std::uint64_t row_bytes = ref->bytes / rows;
      const std::uint64_t width = row_bytes / 2;  // bytes per span row = BF16 values per span row
      const std::uint64_t span_cols = width / 2;  // fp8 bytes per span row
      if (span_cols == 0 || slot.bytes_span[0] != width * rows || slot.bytes_span[1] != width * rows) {
        return fail(error, slot.source + ": mtp fp8 plane and planned sizes disagree");
      }
      if (stage == nullptr || stage_bytes < std::max(kGatherStageBytes, row_bytes)) {
        if (stage != nullptr) cudaFreeHost(stage);
        stage_bytes = std::max(kGatherStageBytes, row_bytes);
        if (cudaHostAlloc(&stage, std::size_t(stage_bytes), cudaHostAllocDefault) != cudaSuccess) {
          stage = nullptr;
          return fail(error, "pinned gather staging of " + std::to_string(stage_bytes >> 20) + " MiB failed");
        }
      }
      if (!ensure_gather_buffers()) return false;
      const std::uint64_t per_run = std::max<std::uint64_t>(1, stage_bytes / row_bytes);
      const std::uint64_t conv_bytes = per_run * span_cols * 2;
      if (fp8_stage == nullptr || fp8_stage_bytes < conv_bytes) {
        if (fp8_stage != nullptr) cudaFreeHost(fp8_stage);
        fp8_stage_bytes = conv_bytes;
        if (cudaHostAlloc(&fp8_stage, std::size_t(fp8_stage_bytes), cudaHostAllocDefault) != cudaSuccess) {
          fp8_stage = nullptr;
          return fail(error, "pinned fp8 staging of " + std::to_string(fp8_stage_bytes >> 20) + " MiB failed");
        }
      }
      const std::uint64_t values_per_row = row_bytes / 2;
      float amax = 0.0f;
      for (std::uint64_t row = 0; row < rows; row += per_run) {
        const std::uint64_t n = std::min(per_run, rows - row);
        ref.file->read_range(ref->offset + row * row_bytes, n * row_bytes, stage);
        const std::byte* p = static_cast<const std::byte*>(stage);
        for (std::uint64_t i = 0; i < n * values_per_row; ++i) {
          std::uint16_t bits;
          std::memcpy(&bits, p + 2 * i, 2);
          amax = std::max(amax, std::fabs(bf16_bits_to_float(bits)));
        }
      }
      const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;
      double max_dev = 0.0;
      for (std::uint64_t row = 0; row < rows; row += per_run) {
        const std::uint64_t n = std::min(per_run, rows - row);
        ref.file->read_range(ref->offset + row * row_bytes, n * row_bytes, stage);
        std::uint8_t* codes = static_cast<std::uint8_t*>(fp8_stage);
        for (int d = 0; d < 2; ++d) {
          const std::byte* half = static_cast<const std::byte*>(stage) + d * width;
          std::uint8_t* out = codes + std::size_t(d) * n * span_cols;
          for (std::uint64_t r = 0; r < n; ++r) {
            const std::byte* src_row = half + r * row_bytes;
            for (std::uint64_t c = 0; c < span_cols; ++c) {
              std::uint16_t bits;
              std::memcpy(&bits, src_row + 2 * c, 2);
              const float w = bf16_bits_to_float(bits);
              const std::uint8_t code = float_to_e4m3_code(w / scale);
              out[r * span_cols + c] = code;
              max_dev = std::max(max_dev, double(std::fabs(e4m3_code_to_float(code) * scale - w)));
            }
          }
        }
        for (int d = 0; d < 2; ++d) {
          if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
          const cudaError_t status =
              cudaMemcpyAsync(base(d) + slot.span_offset[d] + row * span_cols,
                              codes + std::size_t(d) * n * span_cols, std::size_t(n * span_cols),
                              cudaMemcpyHostToDevice, streams[d]);
          if (status != cudaSuccess) {
            return fail(error, "mtp fp8 upload of " + slot.source + ": " + cudaGetErrorString(status));
          }
        }
        for (int d = 0; d < 2; ++d) {
          if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
          if (cudaStreamSynchronize(streams[d]) != cudaSuccess) return fail(error, "mtp fp8 sync failed");
        }
        read_bytes += n * row_bytes;
      }
      const std::uint64_t packed = rows * span_cols;
      for (int d = 0; d < 2; ++d) {
        if (slot.bytes_span[d] <= packed) continue;
        if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
        if (cudaMemsetAsync(base(d) + slot.span_offset[d] + packed, 0, slot.bytes_span[d] - packed,
                            streams[d]) != cudaSuccess) {
          return fail(error, "mtp fp8 plane tail clear failed");
        }
      }
      for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
        if (cudaStreamSynchronize(streams[d]) != cudaSuccess) return fail(error, "mtp fp8 tail sync failed");
      }
      // The decoder's fp8 branch reads this scalar with the same source-derived key the trunk scales use.
      const std::string stem = slot.source.substr(0, slot.source.rfind('.'));
      arena.scalars[stem + ".weight_scale"] = scale;
      std::fprintf(stderr, "INFO mtp-fp8: %s relmaxdev=%.6g scale=%.6g\n", slot.source.c_str(),
                   amax > 0.0f ? max_dev / double(amax) : 0.0, double(scale));
      std::fflush(stderr);
      placed_bytes += slot.bytes_span[0] + slot.bytes_span[1];
      return true;
    }
    if (embed_fp8 && slot.parsed.projection == Projection::EmbedTokens &&
        slot.parsed.artifact == Artifact::Weight) {
      // The whole table is replicated on both spans; the packed e4m3 plane (one byte per BF16
      // value) occupies the first half of the slot and the rest is zeroed — the same technical
      // debt as the MTP planes (shrinking the slot is a placement change). One per-tensor scale,
      // amax / 448 over the whole table; the decoder's gather multiplies the decoded code by it.
      if (ref->shape.size() != 2 || ref->bytes % ref->shape[0] != 0) {
        return fail(error, slot.source + ": embed fp8 needs a 2-D table");
      }
      if (slot.axis != SplitAxis::Replicated || slot.bytes_span[0] != ref->bytes ||
          slot.bytes_span[1] != ref->bytes) {
        return fail(error, slot.source + ": embed fp8 expects the replicated plane");
      }
      const std::uint64_t rows = std::uint64_t(ref->shape[0]);
      const std::uint64_t row_bytes = ref->bytes / rows;  // BF16 bytes per row
      const std::uint64_t cols = row_bytes / 2;           // values per row = packed bytes per row
      if (stage == nullptr || stage_bytes < std::max(kGatherStageBytes, row_bytes)) {
        if (stage != nullptr) cudaFreeHost(stage);
        stage_bytes = std::max(kGatherStageBytes, row_bytes);
        if (cudaHostAlloc(&stage, std::size_t(stage_bytes), cudaHostAllocDefault) != cudaSuccess) {
          stage = nullptr;
          return fail(error, "pinned gather staging of " + std::to_string(stage_bytes >> 20) + " MiB failed");
        }
      }
      if (!ensure_gather_buffers()) return false;
      const std::uint64_t per_run = std::max<std::uint64_t>(1, stage_bytes / row_bytes);
      const std::uint64_t conv_bytes = per_run * cols;
      if (fp8_stage == nullptr || fp8_stage_bytes < conv_bytes) {
        if (fp8_stage != nullptr) cudaFreeHost(fp8_stage);
        fp8_stage_bytes = conv_bytes;
        if (cudaHostAlloc(&fp8_stage, std::size_t(fp8_stage_bytes), cudaHostAllocDefault) != cudaSuccess) {
          fp8_stage = nullptr;
          return fail(error, "pinned fp8 staging of " + std::to_string(fp8_stage_bytes >> 20) + " MiB failed");
        }
      }
      float amax = 0.0f;
      for (std::uint64_t row = 0; row < rows; row += per_run) {
        const std::uint64_t n = std::min(per_run, rows - row);
        ref.file->read_range(ref->offset + row * row_bytes, n * row_bytes, stage);
        const std::byte* p = static_cast<const std::byte*>(stage);
        for (std::uint64_t i = 0; i < n * cols; ++i) {
          std::uint16_t bits;
          std::memcpy(&bits, p + 2 * i, 2);
          amax = std::max(amax, std::fabs(bf16_bits_to_float(bits)));
        }
      }
      const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;
      double max_dev = 0.0;
      for (std::uint64_t row = 0; row < rows; row += per_run) {
        const std::uint64_t n = std::min(per_run, rows - row);
        ref.file->read_range(ref->offset + row * row_bytes, n * row_bytes, stage);
        std::uint8_t* codes = static_cast<std::uint8_t*>(fp8_stage);
        const std::byte* p = static_cast<const std::byte*>(stage);
        for (std::uint64_t i = 0; i < n * cols; ++i) {
          std::uint16_t bits;
          std::memcpy(&bits, p + 2 * i, 2);
          const float w = bf16_bits_to_float(bits);
          const std::uint8_t code = float_to_e4m3_code(w / scale);
          codes[i] = code;
          max_dev = std::max(max_dev, double(std::fabs(e4m3_code_to_float(code) * scale - w)));
        }
        for (int d = 0; d < 2; ++d) {  // the packed plane is identical on both spans
          if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
          const cudaError_t status = cudaMemcpyAsync(base(d) + slot.span_offset[d] + row * cols, codes,
                                                     std::size_t(n * cols), cudaMemcpyHostToDevice, streams[d]);
          if (status != cudaSuccess) {
            return fail(error, "embed fp8 upload of " + slot.source + ": " + cudaGetErrorString(status));
          }
        }
        for (int d = 0; d < 2; ++d) {
          if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
          if (cudaStreamSynchronize(streams[d]) != cudaSuccess) return fail(error, "embed fp8 sync failed");
        }
        read_bytes += n * row_bytes;
      }
      const std::uint64_t packed = rows * cols;
      for (int d = 0; d < 2; ++d) {
        if (slot.bytes_span[d] <= packed) continue;
        if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
        if (cudaMemsetAsync(base(d) + slot.span_offset[d] + packed, 0, slot.bytes_span[d] - packed,
                            streams[d]) != cudaSuccess) {
          return fail(error, "embed fp8 plane tail clear failed");
        }
      }
      for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
        if (cudaStreamSynchronize(streams[d]) != cudaSuccess) return fail(error, "embed fp8 tail sync failed");
      }
      const std::string stem = slot.source.substr(0, slot.source.rfind('.'));
      arena.scalars[stem + ".weight_scale"] = scale;
      std::fprintf(stderr, "INFO embed-fp8: %s relmaxdev=%.6g scale=%.6g\n", slot.source.c_str(),
                   amax > 0.0f ? max_dev / double(amax) : 0.0, double(scale));
      std::fflush(stderr);
      placed_bytes += slot.bytes_span[0] + slot.bytes_span[1];
      return true;
    }
    if (slot.axis == SplitAxis::OutputHead) {
      // GDN head split (plans/20261202_gdn-head-split.md): the [q|k|v] planes cut at HEAD halves —
      // card d gets rows [q d*Q/2 | k d*Q/2 | v d*V/2] of the plane-concatenated source, gathered
      // into one contiguous card block in the same [q_h|k_h|v_h] order the card-local body reads.
      // q:k:v = 1:1:3 of the front dim (LIN_CONV_DIM), so qk_tot = R/5, v_tot = 3R/5.
      const std::uint64_t R = ref->shape[0];
      if (R % 10 != 0 || slot.bytes_span[0] != ref->bytes / 2 || slot.bytes_span[1] != ref->bytes / 2)
        return fail(error, slot.source + ": plane and stored sizes disagree");
      const std::uint64_t rows = R, row_bytes = ref->bytes / rows;
      const std::uint64_t qk_half = rows / 10, v_half = 3 * rows / 10, qk_tot = rows / 5;
      for (int d = 0; d < 2; ++d) {
        const std::uint64_t run_beg[3] = {std::uint64_t(d) * qk_half, qk_tot + std::uint64_t(d) * qk_half,
                                          2 * qk_tot + std::uint64_t(d) * v_half};
        const std::uint64_t run_cnt[3] = {qk_half, qk_half, v_half};
        std::uint64_t dst_off = 0;
        for (int r = 0; r < 3; ++r) {
          requests[d].push_back({ref.file, ref->offset + run_beg[r] * row_bytes, run_cnt[r] * row_bytes,
                                 base(d) + slot.span_offset[d] + dst_off});
          dst_off += run_cnt[r] * row_bytes;
        }
        placed_bytes += slot.bytes_span[d];
      }
      return true;
    }
    if (slot.axis != SplitAxis::Input) {
      for (int d = 0; d < 2; ++d) {
        // Replicated: the whole file range on both spans. Output: span d holds rows [d*rows/2, ...),
        // a contiguous byte half of a row-major tensor.
        const std::uint64_t src_begin = slot.axis == SplitAxis::Output ? ref->bytes / 2 * std::uint64_t(d) : 0;
        if (slot.bytes_span[d] != (slot.axis == SplitAxis::Output ? ref->bytes / 2 : ref->bytes)) {
          return fail(error, slot.source + ": plane and stored sizes disagree");
        }
        requests[d].push_back({ref.file, ref->offset + src_begin, slot.bytes_span[d],
                               base(d) + slot.span_offset[d]});
        placed_bytes += slot.bytes_span[d];
      }
      return true;
    }
    // Input axis: a column plane. Rows of the stored matrix stay intact; the last dimension halves.
    if (ref->shape.size() != 2 || ref->shape.back() % 2 != 0 || ref->bytes % ref->shape[0] != 0) {
      return fail(error, slot.source + ": cannot split this shape on its input axis");
    }
    const std::uint64_t rows = std::uint64_t(ref->shape[0]);
    const std::uint64_t row_bytes = ref->bytes / rows;
    const std::uint64_t width = row_bytes / 2;  // both spans' halves are equal on this plan
    if (slot.bytes_span[0] != width * rows || slot.bytes_span[1] != width * rows) {
      return fail(error, slot.source + ": column plane and planned sizes disagree");
    }
    if (stage == nullptr || stage_bytes < std::max(kGatherStageBytes, row_bytes)) {
      if (stage != nullptr) cudaFreeHost(stage);
      stage_bytes = std::max(kGatherStageBytes, row_bytes);
      if (cudaHostAlloc(&stage, std::size_t(stage_bytes), cudaHostAllocDefault) != cudaSuccess) {
        stage = nullptr;
        return fail(error, "pinned gather staging of " + std::to_string(stage_bytes >> 20) + " MiB failed");
      }
      if (!ensure_gather_buffers()) return false;
    }
    const std::uint64_t per_run = std::max<std::uint64_t>(1, stage_bytes / row_bytes);
    (void)cudaGetLastError();  // clear any sticky status so the copy reports its own failure
    for (std::uint64_t row = 0; row < rows; row += per_run) {
      const std::uint64_t n = std::min(per_run, rows - row);
      ref.file->read_range(ref->offset + row * row_bytes, n * row_bytes, stage);
      for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
        const cudaError_t status = cudaMemcpy2DAsync(
            base(d) + slot.span_offset[d] + row * width, std::size_t(width),
            static_cast<const std::byte*>(stage) + d * width, std::size_t(row_bytes), std::size_t(width),
            std::size_t(n), cudaMemcpyHostToDevice, streams[d]);
        if (status != cudaSuccess) {
          char detail[512];
          std::snprintf(detail, sizeof(detail),
                        "gather copy of %s: %s (dev %d row %llu n %llu row_bytes %llu width %llu "
                        "src %p dst %p stream %p)",
                        slot.source.c_str(), cudaGetErrorString(status), d,
                        static_cast<unsigned long long>(row), static_cast<unsigned long long>(n),
                        static_cast<unsigned long long>(row_bytes), static_cast<unsigned long long>(width),
                        static_cast<const void*>(static_cast<const std::byte*>(stage) + d * width),
                        static_cast<const void*>(static_cast<std::byte*>(base(d)) + slot.span_offset[d] +
                                                 row * width),
                        static_cast<const void*>(streams[d]));
          return fail(error, detail);
        }
      }
      for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
        if (cudaStreamSynchronize(streams[d]) != cudaSuccess) return fail(error, "gather sync failed");
      }
      read_bytes += n * row_bytes;
    }
    placed_bytes += slot.bytes_span[0] + slot.bytes_span[1];
    return true;
  };

  for (const TensorSlot& slot : plan.model) {
    if (!place_slot(slot)) return false;
  }
  for (const LayerPlan& lp : plan.layers) {
    for (const TensorSlot& slot : lp.slots) {
      if (!place_slot(slot)) return false;
    }
  }

  for (int d = 0; d < 2; ++d) {
    if (requests[d].empty()) continue;
    if (cudaSetDevice(d) != cudaSuccess) return fail(error, "cudaSetDevice failed");
    DeviceUploader uploader({}, d);
    uploader.upload(requests[d], nullptr);
  }
  if (streams[0] != nullptr) {
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(d);
      cudaStreamDestroy(streams[d]);
    }
  }
  if (stage != nullptr) cudaFreeHost(stage);
  if (fp8_stage != nullptr) cudaFreeHost(fp8_stage);
  cudaSetDevice(arena.spans[0].cuda_device);

  arena.tensors = tensors;
  arena.uploaded_bytes = placed_bytes;
  arena.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  std::fprintf(stderr,
               "[qwen38] tensor-parallel load: %llu + %llu MiB arenas, %d tensors placed, %.2f GB crossed, "
               "%d vision skipped, %.1f s\n",
               static_cast<unsigned long long>(arena.spans[0].bytes >> 20),
               static_cast<unsigned long long>(arena.spans[1].bytes >> 20), tensors,
               double(placed_bytes) / 1e9, vision, arena.seconds);
  std::fflush(stderr);
  *out = std::move(arena);
  return true;
}

void free_text_arena(TextArena* arena) {
  if (!arena) return;
  for (DeviceSpan& span : arena->spans) {
    if (!span.device) continue;
    cudaSetDevice(span.cuda_device);
    cudaFree(span.device);
    span.device = nullptr;
  }
  arena->spans.clear();
}

}  // namespace oblinfer::arch::qwen38
