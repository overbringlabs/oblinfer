#include "arch/qwen38/model/uploader.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "arch/qwen38/model/tensor_names.h"
#include "core/safetensors.h"

namespace ingine::arch::qwen38 {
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
  const auto planned = plan_placement(std::span<const TensorSize>(sizes.data(), sizes.size()), &plan_error);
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
      const TensorSlot abs = [slot, &lp]() {
        TensorSlot s = slot;
        s.span_offset[0] += lp.arena_offset_span[0];
        s.span_offset[1] += lp.arena_offset_span[1];
        return s;
      }();
      if (!place_slot(abs)) return false;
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

}  // namespace ingine::arch::qwen38
