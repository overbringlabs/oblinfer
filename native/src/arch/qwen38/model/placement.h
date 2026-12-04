// Placement of a resolved checkpoint's dense 27B tensors in the two-card tensor-parallel arena.
//
// There is no expert dimension in this model, so the only split that shortens anything is tensor
// parallel: every matmul weight is shared between the two spans along one named axis, everything
// else is replicated. The two layouts:
//   Output axis (outermost stored dim, the rows): each span holds whole disjoint rows, the outputs
//     are disjoint and the consumer uses its slice, no exchange. lm_head lands here (each card
//     argmaxes its vocab half, merge = two host floats) — and since the R2 split (reviews/
//     20261201_gap-collation-adversarial-ranking.md) gate/up too: card d's 8704 inter rows are
//     exactly down's input-span columns, so the 57%-of-bytes gateup round is gone.
//   Input axis (innermost stored dim, the reduction): each span holds a slice of every row, its
//     matmul output is a partial, and the cross-card sum reduces it. Every projection lands here
//     — the MoE pack's proven form. The GDN input trio and its per-head params replicate instead:
//     the in_proj_qkv row layout [all q | all k | all v] cuts whole delta-rule heads unevenly at
//     the row half, so both cards run the full recurrence over their own copy of the state, and
//     only out_proj splits.
// With every split exactly half and everything else replicated, the two spans' byte totals are
// equal by construction; plan_placement checks it, because a planner that forgets one tensor
// quietly breaks the property.
//
// The planner takes the actual byte sizes and stored shapes of the checkpoint's tensors (read from
// the safetensors headers at load time) and never assumes a scale dtype, the same contract as the
// MoE pack's planner. Until the checkpoint is on disk, derived_tensor_sizes produces those sizes
// from the name, the shape's dimensions and the quantization layout this repository decodes
// (native/src/kernels/quant/gemv.h): FP8 one byte per value plus one F32 tensor scale; NVFP4 two
// values per byte plus an e4m3 block scale per 16 plus one F32 tensor scale; plain tensors BF16.
// The DaisyRose headers verified every pinned assumption on 2026-11-27 (in_proj_a/b row counts, the
// GDN norm's head_dim width, BF16 A_log/dt_bias, mtp.fc's 2x-hidden reduction): the derived whole
// matches the stored text bytes at 19.558 GiB to the byte.
//
// The 333-tensor vision tower classifies but is not placed: text runs skip it deliberately.
// KV cache and GDN recurrent state are runtime allocations, not weight arena; the plan reports the
// GDN state per span (replicated with the recurrence, the head-split copy is half) so the fit check
// has all three terms. Host-only, no CUDA.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "arch/qwen38/model/model_data.h"
#include "arch/qwen38/model/tensor_names.h"

namespace oblinfer::arch::qwen38 {

struct TensorSize {
  std::string name;
  std::uint64_t bytes = 0;
  // Stored shape, outermost first (safetensors order).
  std::vector<std::uint64_t> shape;
};

enum class SplitAxis : std::uint8_t { Replicated, Output, Input, OutputHead };

// GDN head split (plans/20261202_gdn-head-split.md, D-20261204-03): one reader for uploader AND
// decoder — the placement and the body math MUST agree or the model computes garbage, so the flag
// lives here and is read exactly once per process.
//
// DEFAULT ON since 2026-12-04 (Isaak). Per-card GDN head halves delete the linear layers' wide qkvz
// reduce, taking the exchange from 176 to 128 logical rounds/token (kRoundsPerToken ->
// kRoundsPerTokenSplit, decoder.h) — measured +4.9% greedy tg @117k (49.3 -> 51.7 tok/s) and +13.1%
// pp. QWEN38_GDN_SPLIT=0 opts out, for A/B and as the escape hatch.
//
// Accepted cost: the two deep spec near-tie slots re-roll (mid-60k L+35 margin 0.003, ses-117k L+5
// margin 0.12) — the exposure D-20261203-02 quantified and held opt-in for. Isaak accepted it, which
// is that ruling's own reopen trigger, and the tolerance gate (D-20261203-01) permits near-tie flips.
// Greedy/plain streams are bitwise-equal across both configs at every measured window.
inline bool gdn_split_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("QWEN38_GDN_SPLIT");
    return !(e && e[0] == '0');
  }();
  return on;
}

struct TensorSlot {
  std::string source;
  TensorName parsed;
  SplitAxis axis = SplitAxis::Replicated;
  std::uint64_t bytes = 0;          // the tensor whole
  std::uint64_t span_offset[2] = {0, 0};  // ABSOLUTE per-span arena offset (the layer base is baked in)
  std::uint64_t bytes_span[2] = {0, 0};
  bool partial = false;             // this span's matmul output is a partial sum: reduce with the peer
};

struct LayerPlan {
  int layer = 0;  // LAYERS is the MTP block
  std::vector<TensorSlot> slots;
  std::uint64_t bytes_span[2] = {0, 0};
  std::uint64_t arena_offset_span[2] = {0, 0};
};

struct PlacementPlan {
  std::vector<TensorSlot> model;  // embeddings, head, MTP glue: replicated, on both spans
  std::vector<LayerPlan> layers;  // LAYERS + the MTP block, in checkpoint order
  std::uint64_t total_bytes = 0;  // the whole (replicated-count) arena
  std::uint64_t total_bytes_span[2] = {0, 0};
  std::uint64_t model_bytes_span[2] = {0, 0};
  std::uint64_t skipped_vision = 0;  // tensor count, classified and deliberately unplaced
  std::uint64_t reductions = 0;      // Input-split slots: one cross-card sum per token each
  std::uint64_t gdn_state_bytes_span[2] = {0, 0};  // runtime, replicated per span
};

// Nullopt on a malformed inventory; `error` then names the offending tensor. Checks: every name
// classifies, no duplicates, every trunk layer present, the MTP block present. The two spans'
// totals must be equal; a plan that violates it is a defect, not a result.
std::optional<PlacementPlan> plan_placement(std::span<const TensorSize> tensors, std::string* error,
                                            bool gdn_split = false);

// The Phase 0 sizes for a whole inventory: shape from the shape's dimensions, bytes from the
// artifacts the tensors ship (weight_scale_2 marks NVFP4, weight_scale alone FP8) and the stored
// dtypes above. Vision tensors come out with zero bytes and an empty shape: they are classified
// and skipped, never placed. Nullopt when a name the classifier rejects or a quantized weight is
// not rank 2; `error` then names it.
std::optional<std::vector<TensorSize>> derived_tensor_sizes(std::span<const std::string> names,
                                                            std::string* error);

}  // namespace oblinfer::arch::qwen38
