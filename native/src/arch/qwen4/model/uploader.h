// Loads the text half of a Qwen4-35B-A3B checkpoint into device arenas laid out by plan_placement: the model
// area (embeddings, head, MTP glue), then each layer's dense slots, then its packed expert block. The
// streaming, chunking and pinned staging come from core/safetensors. Ported from the qwen35moe pack's
// uploader with the pack's own loading rules (see the PLE note below and placement.h).
//
// Two placements come out of the same plan. The default is expert parallel - the serving layout
// (D-20261205-01): span 0 holds the model area, every layer's dense slots and the first `experts_on_first`
// experts, span 1 the remaining experts. With QWEN4_SPLIT_MODE=tp (or tp-in / tp-output / layer) every weight
// tensor is split per its own layout instead; those arenas load and verify but the decoder (PR-5c) steps only
// the expert-parallel one, same contract as qwen35moe's.
//
// The PLE n-gram table is the pack's one host-resident block (D-20261205-01): its 128 FP8 shards + metadata
// never get arena bytes and never touch CUDA. After the arena upload succeeds, the loader opens a PleStore
// over the same SafetensorsModel - which the arena therefore keeps alive, because PleStore mmaps the shard
// FILES and its read_shard/prewarm path reads them long after this function returns. The PLE mixer tensors
// (key_proj/value_proj BF16, conv1d, the three norms) upload as ordinary layer-1 dense slots RAW: the FP32
// (1+w) conversion the ple_mix/gr kernels consume happens at decode init (PR-5c), not here - the same rule
// qwengine applies at load, deferred to keep the arena arithmetic shape-only.
//
// Vision tensors are not uploaded here: the text path never reads them, and they cost ~0.9 GB.
// `vision_reserve_bytes` keeps the capacity ladder from spending the VRAM a later vision tower will take.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "arch/qwen4/model/ple_store.h"
#include "arch/qwen4/model/placement.h"
#include "core/safetensors.h"

namespace oblinfer::arch::qwen4 {

// One device's slice of the model. Expert parallel: span 0 holds the model area, every layer's dense slots and
// the first `experts_on_first` experts of each layer, span 1 the remaining experts. Tensor parallel: both
// spans hold the model area, the dense areas and a plane of every expert.
struct DeviceSpan {
  int cuda_device = 0;
  void* device = nullptr;
  std::uint64_t bytes = 0;
};

// Where one source tensor's plane landed: `span` indexes TextArena::spans. A tensor the mode splits has one
// entry per span (same name, different `span`), and `split` says which range of it that span holds and
// whether its output is a partial. An expert-parallel arena has one entry per tensor, whole, with
// `split.axis` replicated.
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
  // Expert parallel with the dense mirror: span 1 also holds a copy of every layer's dense slots, so a chunk
  // can run both cards on one layer (decoder.h, PR-5c). QWEN4_DENSE_MIRROR=1.
  bool dense_mirrored = false;
  std::uint64_t dense_mirror_bytes = 0;
  // The host-resident PLE row store + the checkpoint it maps. The store's mmaps and prewarm reads live on the
  // open files, so the model outlives the upload and lives as long as the arena.
  std::unique_ptr<SafetensorsModel> model;
  std::unique_ptr<PleStore> ple;
};

// `experts_on_first`: routed experts of each layer packed onto span 0. Negative picks the split from the read
// bandwidth of the two devices, clamped to what their free memory holds after the dense weights, the cache and
// the workspace; the free-memory proportion stands in when the devices read alike. An explicit value is used
// as given. QWEN4_SPLIT_MODE selects the layout (`ep` default, `tp`, `tp-in`, `tp-output`, `layer`).
// Returns false and fills `error` when the directory is not a safetensors checkpoint, a tensor name is
// unknown, the placement is malformed, or an allocation fails.
// Peak DRAM bandwidth from the device attributes (memory clock x bus width), 0 when a query fails. The split
// policy and the KV band cut both need the same number, so it is public rather than file-local.
std::uint64_t device_bandwidth(int cuda_device);

bool upload_text_model(const std::filesystem::path& snapshot_dir, bool include_mtp, int experts_on_first,
                       TextArena* out, std::string* error, int primary_device = -1, int secondary_device = -1,
                       std::uint64_t vision_reserve_bytes = 0);

void free_text_arena(TextArena* arena);

// Source tensor name of expert `expert` for a per-expert slot whose stored name is expert 0's.
std::string with_expert(const std::string& name, int expert);

}  // namespace oblinfer::arch::qwen4
