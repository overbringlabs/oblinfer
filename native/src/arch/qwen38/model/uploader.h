// Loads the text half of a dense Qwen3.5/3.8 checkpoint into the two-span tensor-parallel arena that
// plan_placement lays out: every span holds the model area and every layer area, each weight split on the
// axis the plan names. The streaming, chunking and pinned staging come from core/safetensors; the column
// planes (input-axis splits) gather through one pinned block exactly as the qwen35moe uploader does.
//
// Vision tensors are filtered before placement: the text path never reads them (classified and skipped,
// the same deliberate skip the classifier records). The MTP block is placed — it costs ~0.37 GB a span on
// this checkpoint family and Phase 4 needs it in the arena — but Phase 1's decoder does not step it.
// With QWEN38_MTP_FP8=1 the block's eight big BF16 matrices are stored e4m3 instead: one per-tensor
// amax/448 scale, the packed plane in the first half of the BF16-sized slot (model/mtp_fp8.h holds the
// codec; decoder.cu switches the drafter's GEMVs to fp8_gemv).
//
// The 0-D F32 scale artifacts (per-tensor weight_scale, weight_scale_2, input_scale) are read to host
// into TextArena::scalars: a kernel takes them by value, never a pointer. The step table resolves
// (layer, projection, artifact) -> device planes from the plan directly; no name lookup at step time.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "arch/qwen38/model/placement.h"

namespace oblinfer::arch::qwen38 {

// One device's arena. Both spans hold the model area and every layer area; `bytes` is the plan's total
// for that span.
struct DeviceSpan {
  int cuda_device = 0;
  void* device = nullptr;
  std::uint64_t bytes = 0;
};

struct TextArena {
  std::vector<DeviceSpan> spans;
  PlacementPlan plan;
  // 0-D F32 artifacts read whole to host: source tensor name -> value.
  std::unordered_map<std::string, float> scalars;
  int tensors = 0;             // source tensors placed (vision skip excluded)
  std::uint64_t uploaded_bytes = 0;  // bytes that crossed to device memory
  double seconds = 0;
};

// Reads the snapshot directory (one .safetensors file or model.safetensors.index.json + shards), places
// the text inventory, and fills `out`. Returns false and fills `error` when the directory is not a
// checkpoint, a tensor name the classifier rejects is present, a split extent is odd, or an allocation
// fails. Every stored shape is used as found: the plan never assumes the deriver's predictions here.
bool upload_text_model(const std::filesystem::path& snapshot_dir, TextArena* out, std::string* error);

void free_text_arena(TextArena* arena);

}  // namespace oblinfer::arch::qwen38
