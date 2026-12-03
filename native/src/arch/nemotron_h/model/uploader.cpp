#include "arch/nemotron_h/model/uploader.h"

#include "arch/nemotron_h/model/placement.h"
#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <exception>
#include <string>
#include <vector>

namespace oblinfer::arch::nemotron_h {
namespace {

constexpr std::uint64_t kSpanBudget = 13ull << 30;  // 15 GiB leaves no room for the GUI on device 0

bool fail(std::string* error, const std::string& message) {
  if (error != nullptr) *error = message;
  return false;
}

bool quantized(std::string_view dtype) {
  return dtype == "F8_E4M3" || dtype == "F8_E5M2" || dtype == "U8";
}

// Packed 4-bit weights (U8 storage) carry a block scale and a tensor scale; FP8 weights carry only the block scale.
bool scales_complete(const SafetensorsModel& model, const PlacedTensor& tensor) {
  if (tensor.info.scale != ScaleKind::None) return true;
  const SafetensorsRef ref = model.find(tensor.name);
  if (!ref || !quantized(ref->dtype)) return true;
  // Scale names replace nothing: `foo.weight_scale` sits beside `foo.weight` (append `_scale` to the full name).
  if (!model.contains(tensor.name + "_scale")) return false;
  return ref->dtype != "U8" || model.contains(tensor.name + "_scale_2");
}

}  // namespace

bool upload_nemotron_model(const std::filesystem::path& dir, const ResolvedConfig& cfg, int second_gpu,
                           WeightBlock* out, std::string* error) {
  if (out == nullptr) return fail(error, "null WeightBlock");
  *out = WeightBlock{};
  try {
    const SafetensorsModel model(dir);
    const PlacementPlan plan = plan_placement(model, cfg, kSpanBudget);

    // Validate before touching CUDA: a checkpoint with a missing scale must fail on any host.
    for (const PlacedTensor& tensor : plan.tensors) {
      if (!model.contains(tensor.name)) return fail(error, "missing tensor " + tensor.name);
      if (!scales_complete(model, tensor)) return fail(error, "missing scale for " + tensor.name);
    }

    const int devices[2] = {0, second_gpu};
    if (plan.span_bytes[1] > 0 && second_gpu < 0) return fail(error, "second_gpu needed for span 1");

    out->plan = plan;
    out->spans.resize(2);
    for (int span = 0; span < 2; ++span) {
      DeviceSpan& s = out->spans[span];
      s.cuda_device = devices[span];
      s.bytes = plan.span_bytes[span];
      if (s.bytes == 0) continue;
      if (cudaSetDevice(s.cuda_device) != cudaSuccess) return fail(error, "cudaSetDevice failed");
      if (cudaMallocAsync(&s.device, s.bytes, cudaStreamPerThread) != cudaSuccess)
        return fail(error, "cudaMallocAsync failed on device " + std::to_string(s.cuda_device) + " for " +
                               std::to_string(s.bytes >> 20) + " MiB");
    }

    for (int span = 0; span < 2; ++span) {
      if (out->spans[span].bytes == 0) continue;
      std::vector<UploadRequest> requests;
      requests.reserve(plan.tensors.size());
      for (const PlacedTensor& tensor : plan.tensors) {
        if (tensor.span != span) continue;
        const SafetensorsRef ref = model.at(tensor.name);
        void* dst = static_cast<std::byte*>(out->spans[span].device) + tensor.offset;
        requests.push_back(upload_request(ref, dst));
      }
      if (cudaSetDevice(out->spans[span].cuda_device) != cudaSuccess) return fail(error, "cudaSetDevice failed");
      DeviceUploader uploader({}, out->spans[span].cuda_device);
      uploader.upload(requests, nullptr);
    }
    out->placed = plan.tensors;
    return true;
  } catch (const std::exception& e) {
    free_weight_block(out);
    return fail(error, e.what());
  }
}

void free_weight_block(WeightBlock* block) {
  if (block == nullptr) return;
  for (DeviceSpan& span : block->spans) {
    if (span.device == nullptr) continue;
    cudaSetDevice(span.cuda_device);
    cudaFreeAsync(span.device, cudaStreamPerThread);
    cudaStreamSynchronize(cudaStreamPerThread);
    span.device = nullptr;
  }
  block->spans.clear();
  block->placed.clear();
  block->plan = PlacementPlan{};
}

}  // namespace oblinfer::arch::nemotron_h
