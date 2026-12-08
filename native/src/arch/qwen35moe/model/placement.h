// Placement of a resolved checkpoint's tensors: dense slots in the order they are loaded, and for each MoE
// layer one contiguous expert block whose stride covers every artifact of one expert. The loader streams
// source tensors into these offsets; the MoE kernel then sees one base pointer per packed block.
//
// The planner takes the actual byte sizes and stored shapes of the checkpoint's tensors (read from the
// safetensors headers) and never assumes a scale dtype, so the same code serves the NVIDIA and Ornith exports
// and any future one.
//
// Two layouts come out of the same inventory. The **expert-parallel** one (the fields with no suffix: `offset`,
// `stride`, `arena_offset`, `total_bytes`) puts every tensor whole on one span and splits the routed experts
// between them. The **tensor-parallel** one (`split`, `span_offset`, `*_span`, `total_bytes_span`) gives each
// weight tensor a layout of its own: split along one named axis across the two spans, or replicated.
//
// Why: with experts split per card and no P2P, every layer stages router ids, weights and partials through
// host memory and the step waits for the slower card (plans/20261127_qwen36-tensor-parallel.md). Splitting
// every tensor instead leaves one cross-card operation per matmul, an activation-sized partial sum.
// Host-only, no CUDA.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "arch/qwen35moe/model/tensor_names.h"

namespace oblinfer::arch::qwen35moe {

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
// reduces, so the collective costs one partial per matmul. `Output` is the outermost stored dimension (ne[1],
// the rows; for a stacked expert tensor, the expert axis): each span holds whole rows, so the outputs are
// disjoint and the consumer gathers them instead of summing.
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

// `dims`, `extent`, `begin` and `count` count *stored* elements, which is what the file and the plane hold: an
// NVFP4 weight stores two values per byte and one block scale per 16, so its plane's logical column range is
// `count * logical_width / extent`. A consumer that knows the matmul's logical width (HIDDEN, MOE_INTER, ...)
// scales once; nothing here assumes a dtype.

// What a kernel asks of one span's plane: is the tensor split, what is my range, do I reduce afterwards. The
// plane is contiguous (`bytes[span]`), `rows` stored elements long and `bytes[span] / rows` bytes wide.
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

// Which of the two layouts a plan describes, and for the tensor-parallel ones, which axis the matmul tensors
// take. The axis is a measurement: both are implemented so the split can be decided by numbers.
//
// `TensorParallelMixed` is the tensor-parallel layout with one axis per tensor class: every dense tensor on the
// input axis (one round sums the two partials), and the trunk's routed-expert planes on the output axis (each span
// owns whole rows of every expert, so the verify block's expert round gathers disjoint rows instead of summing a
// whole one). The expert axis is per-tensor state, not a mode, so the decoder reads it from the plan; a dense
// tensor stays on the input axis in this mode, which is what keeps one round per matmul group.
enum class PlacementMode : std::uint8_t {
  ExpertParallel,
  TensorParallelInput,
  TensorParallelOutput,
  TensorParallelMixed,
  // The trunk's layers are cut contiguously: the first half of the layers lives whole on span 0, the second half
  // plus the head on span 1, and a token crosses cards once where the halves meet. Nothing is split inside a
  // layer, so there is no per-layer round at all. On a narrow link (PCIe 4.0 x4) that is the only way to keep
  // the interconnect out of the step; the price is that the two halves run in sequence per token, so a prefill
  // has to pipeline chunks across them to use both cards at once.
  LayerParallel,
  // True Megatron column+row tensor parallel: 2 allreduces of HIDDEN (2048) per layer = 80 rounds total.
  // Q/K/V, InQkv/Conv1d (OutputHead), InZ/InA/InB/ALog/DtBias, routed+shared Gate/Up, and LmHead are Output-split;
  // OProj, OutProj, and routed+shared DownProj are Input-split. Zero allreduce on Q/K/V, GDN inputs, or MoE gate/up.
  TensorParallelMegatron,
};

// Which span owns the layer a tensor belongs to under the layer split. Model-level tensors have fixed homes:
// the embedding and the vision tower on the first span; the head and the MTP block on the pipeline's END,
// which is span 1 while any trunk layer sits there and span 0 when the byte-balanced split point moves them
// all (the head runs where its layer's residual is produced, so the end is a consequence of the split, never
// a constant). The MTP block follows the head's home: the drafter (mtp.cu) binds the primary card, but the
// block's arena copy is the trunk's, and splitting the pair would put the pipeline end's weights on one card
// and its head on the other. Trunk layers split at `split`: [0, split) on span 0, [split, LAYERS) on span 1
// (plan_placement balances the bytes - the fixed half handed span 1 2.2 GiB more with the unsloth export's
// fp8 tail and the 262k cache did not fit the tight card).
[[nodiscard]] inline int layer_parallel_owner(bool embedding_or_vision, bool head_or_mtp, int layer,
                                              int split = LAYERS / 2, int head_home = 1) noexcept {
  if (embedding_or_vision) return 0;
  if (head_or_mtp) return head_home;
  return layer >= split ? 1 : 0;
}

// Do the routed experts' planes hold whole output rows (a gather) or a column slice (a sum)? True under the
// output-axis and the mixed layouts; the decoder's expert passes and their round both key on it.
[[nodiscard]] inline bool experts_on_output_axis(PlacementMode mode) noexcept {
  return mode == PlacementMode::TensorParallelOutput || mode == PlacementMode::TensorParallelMixed;
}

// "" and "tp" (= the mixed layout), "tp-in"/"tp-input"/"input" (every plane on the input axis, the A/B), "ep"
// and "tp-output"; nullopt for anything else. The uploader reads QWEN35MOE_SPLIT_MODE through this.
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
  // Tensor parallel: one expert's planes on each span, the block's size per span (EXPERTS * stride_span, or the
  // packed total) and where it starts. A span holds every expert's plane, not a subset of the experts.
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

struct PlacementPlan {
  std::vector<LayerPlan> layers;  // LAYERS + MTP_LAYERS entries
  std::vector<TensorSlot> model;  // embeddings, head, MTP glue, vision; offsets from 0
  std::uint64_t total_bytes = 0;  // the full arena
  // Tensor parallel: the per-span arena, which starts with the model area on both spans and then holds each
  // layer's dense area and expert block in the same order as the expert-parallel arena.
  std::uint64_t total_bytes_span[2] = {0, 0};
  std::uint64_t model_bytes_span[2] = {0, 0};
  PlacementMode mode = PlacementMode::ExpertParallel;
  // LayerParallel: the byte-balanced contiguous split point - layers [0, layer_split) on span 0, the rest on
  // span 1 (layer_parallel_owner). Every other mode keeps LAYERS / 2, which nothing reads.
  int layer_split = LAYERS / 2;
  // LayerParallel: the span holding the pipeline's end (head, and the MTP block when the plan carries it).
  // 1 while the trunk's tail layers sit on span 1; 0 when the byte balance moved every layer to span 0.
  int head_home = 1;
  Dialect dialect = Dialect::Unknown;
};

// Nullopt on a malformed checkpoint; `error` then names the offending tensor.
// Checks: every name is known, no duplicates, every routed-expert layer carries the same slot set with
// identical sizes, and every dense layer present in the checkpoint is planned.
// `mode` chooses the axis the tensor-parallel layout is computed with; the layout itself is filled in every
// mode, from the inventory alone, so a caller can inspect it before switching (`PlacementPlan::mode`).
// `include_mtp = false` drops the MTP block from the plan entirely, so the arena does not reserve it. Serving
// passes `include_mtp = false` (generator.cpp) and loads the drafter separately; reserving it there cost
// 1,646 MiB on span 0 that was never written (T-20261204-09). `drafter_wanted` tells the layer split's byte
// balance that the drafter's load footprint (~block + cache + buffers) will land on span 0 after the upload,
// so the split point accounts for it; callers that never load a drafter pass false.
std::optional<PlacementPlan> plan_placement(std::span<const TensorSize> tensors, std::string* error,
                                            PlacementMode mode = PlacementMode::ExpertParallel,
                                            bool include_mtp = true, bool drafter_wanted = false);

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
// finishes both together gives each span the share of the experts its bandwidth can read in the same time. When
// a span's room cannot hold that share the clamp wins, and the caller is told which end bound it.
ExpertSplit plan_expert_split(const ExpertFit& fit);

}  // namespace oblinfer::arch::qwen35moe
