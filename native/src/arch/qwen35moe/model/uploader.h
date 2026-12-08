// Loads the text half of a Qwen3.6-35B-A3B checkpoint into device arenas laid out by plan_placement: the model
// area (embeddings, head, MTP glue), then each layer's dense slots, then its packed expert block. The streaming,
// chunking and pinned staging come from core/safetensors.
//
// Two placements come out of the same plan (placement.h). The default is expert parallel: span 0 holds the model
// area, every layer's dense slots and the first `experts_on_first` experts, span 1 the remaining experts. With
// QWEN35MOE_SPLIT_MODE=tp (or tp-output) every weight tensor is split per its own layout instead, and both spans
// hold the model area, every layer's dense area and every layer's expert block — the tensor-parallel arena, whose
// per-span totals the plan carries.
//
// The decoder consumes the expert-parallel placement only (decoder.cu resolves a name to one span and reads each
// matmul whole), so `tp` loads and verifies but must not be stepped through the decoder yet. See the TODO on the
// warning this prints at load.
//
// Vision tensors are not uploaded here: the text path never reads them, and they cost 0.9 GB. The shared
// vision/qwen3vl tower loads them on its own device; `vision_reserve_bytes` (vision on, span 1) keeps the
// capacity ladder from spending the VRAM that tower will later take, so a vision-enabled boot degrades KV
// at load time deterministically instead of failing the first image request.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

#include "arch/qwen35moe/model/placement.h"

namespace oblinfer::arch::qwen35moe {

// One device's slice of the model. Expert parallel: span 0 holds the model area, every layer's dense slots and
// the first `experts_on_first` experts of each layer, span 1 the remaining experts. Tensor parallel: both spans
// hold the model area, the dense areas and a plane of every expert. `cuda_device` is the device it was allocated
// on and `bytes` the plan's total for that span.
struct DeviceSpan {
  int cuda_device = 0;
  void* device = nullptr;
  std::uint64_t bytes = 0;
};

// Where one source tensor's plane landed: `span` indexes TextArena::spans. A tensor the mode splits has one entry
// per span (same name, different `span`), and `split` says which range of it that span holds and whether its
// output is a partial. An expert-parallel arena has one entry per tensor, whole, with `split.axis` replicated.
struct PlacedTensor {
  std::string name;
  int span = 0;
  std::uint64_t offset = 0;
  std::uint64_t bytes = 0;
  TensorSplit split;
};

struct TextArena {
  std::vector<DeviceSpan> spans;
  std::vector<PlacedTensor> placed;  // one entry per source tensor and span; unmatched names excluded
  PlacementPlan plan;
  int experts_on_first = 0;
  ExpertSplit split_policy;  // the numbers behind the split; `ideal` is 0 for an explicit override
  PlacementMode mode = PlacementMode::ExpertParallel;
  int tensors = 0;          // source tensors enqueued
  std::uint64_t uploaded_bytes = 0;
  double seconds = 0;
  // Expert parallel with the dense mirror: span 1 also holds a copy of every layer's dense slots (the
  // projections, the norms, the router and the shared expert), so a chunk can run both cards on one layer
  // (decoder.h). Their `placed` entries carry span 1 and the whole tensor's byte count; the routed experts are
  // the only tensors that still live on one span.
  bool dense_mirrored = false;
  std::uint64_t dense_mirror_bytes = 0;  // the dense area span 1 holds a copy of
};

// `experts_on_first`: routed experts of each layer packed onto span 0. Negative picks the split from the read
// bandwidth of the two devices, clamped to what their free memory holds after the dense weights, the cache and
// the workspace; the free-memory proportion stands in when the devices read alike. An explicit value is used
// as given, so a split that does not fit fails at the allocation. QWEN35MOE_SPLIT_MODE selects the layout:
// `ep` (default), `tp` (matmuls split on their input axis) or `tp-output` (on their output axis), and
// QWEN35MOE_SPLIT_MODE=tp ignores `experts_on_first` because no expert moves between the spans. Returns false
// and fills `error` when the directory is not a safetensors checkpoint, a tensor name is unknown, the placement
// is malformed, or an allocation fails.
// Peak DRAM bandwidth from the device attributes (memory clock x bus width), 0 when a query fails. The split
// policy and the KV band cut both need the same number, so it is public rather than file-local.
std::uint64_t device_bandwidth(int cuda_device);

// `drafter_wanted` (layer split): the serving path will load the MTP drafter on the primary card after the
// arena upload (include_mtp=false drops the block from the plan), so the byte-balance charges its footprint
// to span 0. Callers that never load a drafter (the bench) pass false.
bool upload_text_model(const std::filesystem::path& snapshot_dir, bool include_mtp, int experts_on_first,
                       TextArena* out, std::string* error, int primary_device = -1, int secondary_device = -1,
                       std::uint64_t vision_reserve_bytes = 0, bool drafter_wanted = false);

void free_text_arena(TextArena* arena);

// Source tensor name of expert `expert` for a per-expert slot whose stored name is expert 0's.
std::string with_expert(const std::string& name, int expert);

}  // namespace oblinfer::arch::qwen35moe
