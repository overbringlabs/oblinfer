// Placement of a resolved checkpoint's tensors: dense slots in the order they are loaded, and for each MoE
// layer one contiguous expert block whose stride covers every artifact of one expert. The loader streams
// source tensors into these offsets; the MoE kernel then sees one base pointer per packed block.
//
// The planner takes the actual byte sizes and stored shapes of the checkpoint's tensors (read from the
// safetensors headers) and never assumes a scale dtype. One exporter publishes this architecture (RadixArk
// NVFP4), so there is no dialect detection - unlike qwen35moe, the inventory either parses or the plan fails.
//
// Two layouts come out of the same inventory. The **expert-parallel** one (the fields with no suffix: `offset`,
// `stride`, `arena_offset`, `total_bytes`) puts every tensor whole on one span and splits the routed experts
// between them - the serving layout (D-20261205-01). The **tensor-parallel** one (`split`, `span_offset`,
// `*_span`, `total_bytes_span`) gives each weight tensor a layout of its own: split along one named axis
// across the two spans, or replicated.
//
// The PLE n-gram table is never placed in the arena: the 128 FP8 shards + their metadata are host-resident
// (NVMe-mmap on supra, page-cache resident on turbo, D-20261205-01), consumed through PleStore
// (model/ple_store.h). The planner validates them (shard count, equal rows, row width) and reports the
// geometry in `PlePlan`; the PLE mixer tensors (key/value projections, norms, conv) are small and DO live in
// layer 1's dense area like any other weight.
//
// Why the per-tensor split exists: with experts split per card and no P2P, every layer stages router ids,
// weights and partials through host memory and the step waits for the slower card (the qwen35moe
// plans/20261127_qwen36-tensor-parallel.md finding, inherited here). Splitting every tensor instead leaves
// one cross-card operation per matmul, an activation-sized partial sum.
// Host-only, no CUDA.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "arch/qwen4/model/tensor_names.h"

namespace oblinfer::arch::qwen4 {

struct TensorSize {
  std::string name;
  std::uint64_t bytes = 0;
  // Stored shape, outermost first (safetensors order). A caller that has only the byte count leaves it empty:
  // the expert-parallel layout needs nothing more, and the tensor-parallel one then keeps the tensor whole.
  std::vector<std::uint64_t> shape;
};

// ------------------------------------------------------------ per-tensor split across the two spans (TP)

// The axis a tensor is shared on. `Input` is the innermost stored dimension (ne[0], the matmul's reduction
// axis): each span holds a slice of every row and its matmul output is a partial that the two-card sum
// reduces, so the collective costs one partial per matmul. `Output` is the outermost stored dimension
// (ne[1], the rows; for a stacked expert tensor, the expert axis): each span holds whole rows, so the
// outputs are disjoint and the consumer gathers them instead of summing.
enum class SplitAxis : std::uint8_t { Replicated, Input, Output, OutputHead };

struct TensorSplit {
  SplitAxis axis = SplitAxis::Replicated;
  std::uint64_t dims[3] = {1, 1, 1};  // stored shape, outermost first; dims[rank..] stay 1
  std::uint64_t extent = 0;           // the tensor's extent along `axis` (a stored element count)
  std::uint64_t begin[2] = {0, 0};    // first stored element of this span's range along `axis`
  std::uint64_t count[2] = {0, 0};    // stored elements along `axis` this span holds
  std::uint64_t bytes[2] = {0, 0};    // bytes of this span's plane: they sum to the tensor whole when split,
                                      // and each is the whole tensor when replicated
  bool partial = false;               // this span's matmul output is a partial sum: reduce it with the peer's
};

// What a kernel asks of one span's plane: is the tensor split, what is my range, do I reduce afterwards.
// The plane is contiguous (`bytes[span]`), `rows` stored elements long and `bytes[span] / rows` bytes wide.
struct SpanLayout {
  SplitAxis axis = SplitAxis::Replicated;
  std::uint64_t begin = 0;  // first element of this span's range along `axis`
  std::uint64_t count = 0;  // elements along `axis` this span holds (the plane's columns when `axis` is Input)
  std::uint64_t total = 0;  // the axis' full extent
  std::uint64_t rows = 0;   // stored outermost dimension: the plane's rows, or the stack of a rank-3 expert tensor
  std::uint64_t cols = 0;   // this span's stored row length (dims[1] for a rank-2 tensor, `count` on the Input axis)
  bool partial = false;
  [[nodiscard]] bool split() const noexcept { return axis != SplitAxis::Replicated; }
};

SpanLayout span_layout(const TensorSplit& split, int span);

// Which of the two layouts a plan describes. The serving profile is ExpertParallel (D-20261205-01); the
// tensor-parallel modes exist for measurement, the same machinery as qwen35moe's.
enum class PlacementMode : std::uint8_t {
  ExpertParallel,
  TensorParallelInput,
  TensorParallelOutput,
  TensorParallelMixed,
  // The trunk's layers cut contiguously: the first half of the layers lives whole on span 0, the second half
  // plus the head on span 1, and a token crosses cards once where the halves meet.
  LayerParallel,
};

// Which span owns the layer a tensor belongs to under the layer split. Model-level tensors have fixed homes:
// the embedding on the first span, the head and the MTP block on the last.
[[nodiscard]] inline int layer_parallel_owner(bool embedding, bool head_or_mtp, int layer) noexcept {
  if (embedding) return 0;
  if (head_or_mtp) return 1;
  return layer >= LAYERS / 2 ? 1 : 0;
}

// Do the routed experts' planes hold whole output rows (a gather) or a column slice (a sum)?
[[nodiscard]] inline bool experts_on_output_axis(PlacementMode mode) noexcept {
  return mode == PlacementMode::TensorParallelOutput || mode == PlacementMode::TensorParallelMixed;
}

// "" and "ep" (the serving default), "layer"/"pipeline"/"pp", "tp"/"tp-mixed"/"mixed", "tp-in"/"input",
// "tp-output"/"output"; nullopt for anything else. The uploader reads QWEN4_SPLIT_MODE through this.
std::optional<PlacementMode> parse_placement_mode(std::string_view text);

struct TensorSlot {
  std::string source;
  Projection projection = Projection::None;
  Artifact artifact = Artifact::Weight;
  std::uint64_t offset = 0;
  TensorSplit split;                      // how the two spans share this tensor
  std::uint64_t span_offset[2] = {0, 0};  // where each span's plane starts inside the slot's area
};

// One routed expert's artifacts, laid out gate, up, down; inside a projection in artifact order
// weight, weight_scale, weight_scale_2, input_scale. Only the artifacts the export ships are included.
struct ExpertBlockPlan {
  std::uint64_t stride = 0;        // bytes of one expert
  std::uint64_t bytes = 0;         // EXPERTS * stride, or the packed total
  std::uint64_t arena_offset = 0;  // where this block starts in the model arena
  // Tensor parallel: one expert's planes on each span, the block's size per span and where it starts.
  std::uint64_t stride_span[2] = {0, 0};
  std::uint64_t bytes_span[2] = {0, 0};
  std::uint64_t arena_offset_span[2] = {0, 0};
  std::vector<TensorSlot> slots;
};

struct LayerPlan {
  int layer = 0;  // LAYERS is the MTP block
  std::vector<TensorSlot> dense;
  std::uint64_t dense_bytes = 0;
  std::uint64_t dense_arena_offset = 0;  // where this layer's dense slots start
  std::uint64_t dense_bytes_span[2] = {0, 0};          // tensor parallel: the dense area per span
  std::uint64_t dense_arena_offset_span[2] = {0, 0};
  bool has_experts = false;
  ExpertBlockPlan experts;
};

// The host-resident PLE n-gram table: validated geometry, never arena bytes. `ple_store` consumes this to
// size its mappings and the gather staging; the capacity ladder subtracts `table_bytes` from HOST RAM (not
// VRAM) when it prices a run.
struct PlePlan {
  bool present = false;
  int shards = 0;                       // must reach SPLIT_NGRAM_PARTS
  std::uint64_t rows_per_shard = 0;     // equal across shards or the plan fails
  std::uint64_t row_bytes = 0;          // NGRAM_ROW_BYTES (128) or the plan fails
  std::uint64_t total_rows = 0;         // rows_per_shard * shards
  std::uint64_t table_bytes = 0;        // total_rows * row_bytes
  bool meta = false;                    // layer_multipliers + vocab_sizes + offsets + weight_scale seen
};

struct PlacementPlan {
  std::vector<LayerPlan> layers;  // LAYERS + MTP_LAYERS entries
  std::vector<TensorSlot> model;  // embeddings, head, MTP glue; offsets from 0
  std::uint64_t total_bytes = 0;  // the full arena - the PLE table is NOT in it
  // Tensor parallel: the per-span arena, which starts with the model area on both spans and then holds each
  // layer's dense area and expert block in the same order as the expert-parallel arena.
  std::uint64_t total_bytes_span[2] = {0, 0};
  std::uint64_t model_bytes_span[2] = {0, 0};
  PlacementMode mode = PlacementMode::ExpertParallel;
  PlePlan ple;
};

// Nullopt on a malformed checkpoint; `error` then names the offending tensor.
// Checks: every name is known, no duplicates, every routed-expert layer carries the same slot set with
// identical sizes, every dense layer present in the checkpoint is planned, and the PLE block is complete
// (128 equal shards + metadata). `mode` chooses the axis the tensor-parallel layout is computed with; the
// layout itself is filled in every mode, from the inventory alone. `include_mtp = false` drops the MTP block
// from the plan entirely, so the arena does not reserve it (the drafter loads separately).
std::optional<PlacementPlan> plan_placement(std::span<const TensorSize> tensors, std::string* error,
                                            PlacementMode mode = PlacementMode::ExpertParallel,
                                            bool include_mtp = true);

// --------------------------------------------------------------- routed-expert split between the two spans

// What the split decision needs to know about the machine. `bandwidth` is bytes/s as the driver reports it
// (memory clock times bus width, doubled for the DDR transfer); `room` is the bytes each span can give the
// expert blocks once the weights it must hold, its share of the cache and its workspace are subtracted.
struct ExpertFit {
  std::uint64_t per_expert_bytes = 0;  // bytes one expert adds to a span, summed over the per-expert layers
  std::uint64_t packed_bytes = 0;      // expert bytes no split can move: a packed block stays on span 0
  std::uint64_t room[2] = {0, 0};
  std::uint64_t bandwidth[2] = {0, 0};
};

struct ExpertSplit {
  int experts_on_first = 0;
  int ideal = 0;                     // the bandwidth (or, on a tie, room) share, before the clamp
  bool fits = true;                  // false: no split of the experts fits both spans at once
  bool bandwidth_balanced = false;   // the fit allowed `ideal`, so both cards finish together
  bool bandwidth_symmetric = false;  // the devices read alike; `ideal` is then proportional to room
  int fit_low = 0, fit_high = 0;     // the range the room allows
};

// The two cards read their expert blocks in parallel and the step waits for the slower one, so the split that
// finishes both together gives each span the share of the experts its bandwidth can read in the same time.
// Both target hosts are pairs of EQUAL cards (2x 5070 Ti, 2x 5060 Ti), so the symmetric branch - halves -
// is the serving answer on supra AND turbo; the link asymmetry (Gen5 x8/x8 vs Gen4 x8+x4) prices the
// collective rounds, not this split.
ExpertSplit plan_expert_split(const ExpertFit& fit);

}  // namespace oblinfer::arch::qwen4
