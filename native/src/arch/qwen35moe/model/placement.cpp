#include "arch/qwen35moe/model/placement.h"

#include <algorithm>
#include <map>
#include <set>
#include <tuple>

namespace oblinfer::arch::qwen35moe {
namespace {

int projection_rank(Projection p) {
  switch (p) {
    case Projection::GateProj: return 0;
    case Projection::GateUpProj: return 0;
    case Projection::UpProj: return 1;
    case Projection::DownProj: return 2;
    default: return 9;
  }
}

int artifact_rank(Artifact a) {
  switch (a) {
    case Artifact::Weight: return 0;
    case Artifact::WeightScale: return 1;
    case Artifact::WeightScale2: return 2;
    case Artifact::InputScale: return 3;
  }
  return 9;
}

using SlotKey = std::pair<Projection, Artifact>;

struct ExpertTemplate {
  // One entry per (projection, artifact) with the byte size taken from its first occurrence.
  std::map<SlotKey, std::pair<std::string, std::uint64_t>> slots;
  std::map<SlotKey, TensorSplit> splits;         // every expert of a key has the same shape, so one split serves
  std::set<SlotKey> all_keys;          // keys every expert must carry
  std::set<std::pair<int, SlotKey>> seen_pairs;  // (expert, key) to catch duplicates
  bool packed = false;                 // GateUpProj/DownProj dialect: one tensor covers every expert
  bool active = false;
};

// ------------------------------------------------------------------- per-tensor split (tensor parallel)

// A tensor is worth splitting when the half a span stops holding pays for the collective that reduces its
// output: one collective costs about the 5 us a card needs for 4 MB of read at its ceiling, so half of this is
// the floor. Below it the tensor stays whole on both spans (the GDN `in_proj_a`/`b` rows, the conv).
constexpr std::uint64_t kMinSplitBytes = 512ull << 10;
// An input split makes a span reduce a partial as wide as the matmul's output. Above this width the reduce is
// wider than any activation the pack produces, so the tensor is not input split.
constexpr std::uint64_t kMaxReduceFloats = std::uint64_t(HIDDEN) * 4;
// A plane starts on a 16-float boundary so a kernel's 16-byte loads stay aligned; the expert-parallel layout
// keeps its pack-by-size placement because its weights are read one row at a time.
constexpr std::uint64_t kPlaneAlign = 256;
// ...except that a prefill-width read is not a row at a time: the dense tile stages a weight row with
// `cp.async` of 8 and 16 bytes, and pack-by-size left the expert-parallel dense slots at 4 mod 8 (the FP8
// planes are byte-packed, and a 0-D scale of 4 bytes sits between them). So a dense slot of the
// expert-parallel layout starts on a 16-byte boundary; the area sizes are rounded the same way so the next
// area, which the uploader lays out by summing them, starts aligned too.
constexpr std::uint64_t kDenseSlotAlign = 16;

std::uint64_t align_up(std::uint64_t value, std::uint64_t unit) { return (value + unit - 1) / unit * unit; }

// The layout of a tensor no span shares, with the shape and the bytes carried through for the consumer.
TensorSplit whole_tensor(const TensorSize& tensor) {
  TensorSplit split;
  for (std::size_t i = 0; i < 3 && i < tensor.shape.size(); ++i) split.dims[i] = tensor.shape[i];
  split.extent = split.dims[0];
  split.count[0] = split.count[1] = split.extent;
  split.bytes[0] = split.bytes[1] = tensor.bytes;
  return split;
}

// QWEN35MOE_MTP_SPAN0=0 restores the Megatron layout's replication of the MTP block; unset, or any other value,
// keeps the block whole on span 0 with a zero-byte plane on span 1. The value is read, not the presence (the
// rule `QWEN35MOE_PREFILL_FP8MMA` in decoder.cu states, from the pinned-env lessons of 2026-12-02): a pinned =0
// has to mean off in an A/B. Read once per plan and passed down, not once per tensor — `plan_tensor_split` runs
// over the whole inventory, 124,000 tensors, and a per-tensor getenv is the cost being avoided; a per-plan read
// still lets one process compare both placements, which is what the host test needs to do.
bool mtp_span0_only() {
  const char* value = std::getenv("QWEN35MOE_MTP_SPAN0");
  return !(value != nullptr && std::string_view(value) == "0");
}

// The split of one tensor, from its typed key, its stored shape and its byte count alone — no tensor name is
// consulted, so a checkpoint with other dimensions plans the same way. In order:
//   - fewer than two dimensions: nothing to share along a matmul axis (a norm row, a per-tensor scale, the
//     depthwise conv) -> whole;
//   - the router -> whole: both spans must pick the same experts, and they do that from the same logits;
//   - the embedding table and the head -> whole: one table row and one argmax are single-value dependencies
//     per token, so a split buys a cross-card merge per token (a row broadcast, an argmax merge) that costs
//     more than the ~1.2 GB of duplication it saves, and no primitive here does either. Vocab splitting them
//     is a follow-up that brings its own primitive;
//   - an odd extent or an odd byte count -> whole: the halves would not be whole elements or rows;
//   - under kMinSplitBytes -> whole: the half does not pay for the collective;
//   - an input split whose reduce would exceed kMaxReduceFloats -> whole, unless the tensor is a routed expert
//     (its per-invocation output is one expert's rows, at most MOE_INTER wide).
//
// Under the mixed layout the routed experts of the trunk's layers take the output axis: a row of an expert's
// plane is a whole output row, so the block the verify block assembles is disjoint and a gather moves half of
// what a sum would. Every other tensor, the shared expert and the MTP block included, keeps the input axis.
TensorSplit plan_tensor_split(const TensorSize& tensor, const TensorName& parsed, PlacementMode mode,
                              bool mtp_span0, bool replicated_embed, int layer_split, int head_home) {
  TensorSplit split = whole_tensor(tensor);
  if (mode == PlacementMode::LayerParallel) {
    // The MTP block is the drafter's bytes, not the trunk's: it lives whole on span 0 (the primary card) in
    // EVERY layout - ep reserves it there, megatron places it there (mtp_span0_only), and the layer split does
    // the same. When the arena carries it (include_mtp: the bench, drafter-less runs) it is the only copy:
    // MtpDrafter::init_from_arena borrows the planes instead of loading a second one, so no card ever pays
    // twice. Serving drops it from the arena (include_mtp=false) and the drafter loads its own copy on the
    // primary card after the upload.
    if (parsed.mtp || parsed.layer == LAYERS) {
      split.bytes[0] = tensor.bytes;
      split.bytes[1] = 0;
      return split;
    }
    const int owner = layer_parallel_owner(parsed.role == Role::Embedding || parsed.role == Role::Vision,
                                           parsed.role == Role::Head, parsed.layer, layer_split, head_home);
    split.bytes[std::size_t(owner)] = tensor.bytes;
    split.bytes[std::size_t(1 - owner)] = 0;
    return split;
  }
  if (mode == PlacementMode::TensorParallelMegatron) {
    // The MTP block goes whole onto span 0 and leaves span 1 empty; everything else in this branch is Megatron
    // column+row TP on the trunk's layers and the head, and the model-level embeddings, norms and routers stay
    // replicated, because both cards look up `tp_embed_[d]` and run their own norms.
    //
    // Span 0 owns the drafter's block because span 1 never reads it. mtp.h:129-137: the drafter takes card 0's
    // embedding table, lm_head and hidden rows and "the pair has no peer access", so "moving the drafter to card
    // 1 is not an option", and `init_from_arena` (mtp.cu:798-803) resolves every borrowed plane through
    // `p.span == 0` and requires the run to stay on the arena's first device. The head's card-1 half of the
    // vocabulary comes from `peer_head_w`, which points at the *trunk* `lm_head` rows (Role::Head, already
    // SplitAxis::Output), not at any MTP tensor. No kernel on card 1 reads this block, so the second copy was
    // spending 1,611 MiB of a 16 GB card on dead bytes (`mtp.cu:39-58` fixes the block at 1,689,281,536 B) —
    // and the expert-parallel layout already reserves the block
    // in span 0, which is the home this branch is now agreeing with.
    //
    // The shape is the layer split's, so nothing new has to handle it: `axis` stays Replicated, which is what
    // `whole_tensor` produces and what LayerParallel leaves on both spans, so `span_layout` still reports the
    // stored extent and no consumer takes a plane range from it; the uploader's place() pushes a request of
    // `split.bytes[d]` bytes per span, so span 1's zero length is a no-op; and `QWEN35MOE_PLAN_CHECK`'s guard
    // below already covers a zero-byte plane, because that split is what the layer layout emits.
    // QWEN35MOE_MTP_SPAN0=0 restores the replicated form (see `mtp_span0_only`).
    if (parsed.mtp || parsed.layer == LAYERS) {
      if (mtp_span0) {
        split.bytes[0] = tensor.bytes;
        split.bytes[1] = 0;
      }
      return split;
    }
    // The embedding is replicated while the drafter may borrow it (it reads card 0's whole table), and
    // vocab-split when serving does not upload the block: each span holds half the rows and the lookup
    // zero-fills the peer's half, so one exchange round restores the whole row bitwise (T-20261204-09 Fix 4).
    if (parsed.role == Role::Norm || parsed.role == Role::Router) return split;
    if (parsed.role == Role::Embedding && replicated_embed) return split;
    if (parsed.projection == Projection::SharedGate) return split;
    SplitAxis axis = SplitAxis::Replicated;
    if (parsed.role == Role::Head || (parsed.role == Role::Embedding && !replicated_embed)) {
      axis = SplitAxis::Output;
    } else if (parsed.role == Role::GdnParam) {
      axis = SplitAxis::Output;  // A_log / dt_bias [32] -> 16 per card
    } else if (parsed.role == Role::Dense) {
      switch (parsed.projection) {
        case Projection::InQkv:
        case Projection::Conv1d: axis = SplitAxis::OutputHead; break;
        case Projection::InZ:
        case Projection::InA:
        case Projection::InB:
        case Projection::QProj:
        case Projection::KProj:
        case Projection::VProj: axis = SplitAxis::Output; break;
        case Projection::OProj:
        case Projection::OutProj: axis = SplitAxis::Input; break;
        default: break;
      }
    } else if (parsed.role == Role::SharedExpert || parsed.role == Role::Expert) {
      switch (parsed.projection) {
        case Projection::GateProj:
        case Projection::UpProj: axis = SplitAxis::Output; break;
        case Projection::DownProj: axis = SplitAxis::Input; break;
        default: break;
      }
    }
    if (axis == SplitAxis::Replicated || tensor.shape.empty()) return split;
    const std::size_t axis_dim = axis == SplitAxis::Input ? tensor.shape.size() - 1 : 0;
    const std::uint64_t extent = tensor.shape[axis_dim];
    if (extent < 2 || extent % 2 != 0 || tensor.bytes % 2 != 0) return split;
    if (axis == SplitAxis::OutputHead && extent % 8 != 0) return split;
    split.axis = axis;
    split.extent = extent;
    split.begin[0] = 0;
    split.count[0] = extent / 2;
    split.begin[1] = split.count[0];
    split.count[1] = extent - split.count[0];
    split.bytes[0] = tensor.bytes / 2;
    split.bytes[1] = tensor.bytes - split.bytes[0];
    split.partial = (axis == SplitAxis::Input);
    return split;
  }
  if (tensor.shape.size() < 2 || tensor.shape.size() > 3) return split;
  if (parsed.role == Role::Norm || parsed.role == Role::GdnParam || parsed.role == Role::Router ||
      parsed.role == Role::Embedding || parsed.role == Role::Head) {
    return split;
  }
  // A rank-3 tensor is a stack over experts, so its outermost dimension is not a matmul axis; the pack's only
  // other rank-3 tensor is the depthwise conv, which has no axis to share.
  if (tensor.shape.size() == 3 && parsed.role != Role::Expert) return split;
  const bool expert_rows =
      parsed.role == Role::Expert && tensor.shape.size() == 2 && parsed.layer >= 0 && parsed.layer < LAYERS;
  const bool input = mode != PlacementMode::TensorParallelOutput &&
                     !(expert_rows && mode == PlacementMode::TensorParallelMixed);
  const std::size_t axis_dim = input ? tensor.shape.size() - 1 : 0;
  const std::uint64_t extent = tensor.shape[axis_dim];
  if (extent < 2 || extent % 2 != 0 || tensor.bytes % 2 != 0) return split;
  if (tensor.bytes < kMinSplitBytes) return split;
  if (input && parsed.role != Role::Expert && tensor.shape[0] > kMaxReduceFloats) return split;

  split.axis = input ? SplitAxis::Input : SplitAxis::Output;
  split.extent = extent;
  split.begin[0] = 0;
  split.count[0] = extent / 2;
  split.begin[1] = split.count[0];
  split.count[1] = extent - split.count[0];
  split.bytes[0] = tensor.bytes / 2;
  split.bytes[1] = tensor.bytes - split.bytes[0];
  split.partial = input;
  return split;
}

// A scale follows the matmul it scales: same axis, same halves, whether or not its own byte count clears the
// break-even. A kernel reads a column range of the weight and the matching range of its block scales, so the two
// must be cut the same way. A 0-D per-tensor scale (the FP8 `weight_scale`, `weight_scale_2`, `input_scale`) has
// no axis and stays whole on both spans, which is what its one value means.
//
// An artifact of a tensor that is not split at all has no axis to follow, so the layouts that move a whole plane
// onto one span decide the artifact themselves: the layer split always does, and the Megatron one does for the
// MTP block. Without that second case the block's scales would stay replicated after its weights had moved to
// span 0 alone, which is a plane on the card that never reads it and a plan whose span totals do not add up.
TensorSplit plan_artifact_split(const TensorSize& tensor, const TensorName& parsed, const TensorSplit* weight,
                                PlacementMode mode, bool mtp_span0, bool replicated_embed, int layer_split,
                                int head_home) {
  const bool mtp_block = mode == PlacementMode::TensorParallelMegatron && (parsed.mtp || parsed.layer == LAYERS);
  if (mode == PlacementMode::LayerParallel || (mtp_span0 && mtp_block)) {
    return plan_tensor_split(tensor, parsed, mode, mtp_span0, replicated_embed, layer_split, head_home);
  }
  if (weight == nullptr)
    return plan_tensor_split(tensor, parsed, mode, mtp_span0, replicated_embed, layer_split, head_home);
  const TensorSplit& it_value = *weight;
  TensorSplit split = whole_tensor(tensor);
  if (it_value.axis == SplitAxis::Replicated) return split;
  if (tensor.shape.size() < 2 || tensor.shape.size() > 3) return split;
  const std::size_t axis_dim = it_value.axis == SplitAxis::Input ? tensor.shape.size() - 1 : 0;
  const std::uint64_t extent = tensor.shape[axis_dim];
  if (extent < 2 || extent % 2 != 0 || tensor.bytes % 2 != 0) return split;
  split.axis = it_value.axis;
  split.extent = extent;
  split.count[0] = extent / 2;
  split.begin[1] = split.count[0];
  split.count[1] = extent - split.count[0];
  split.bytes[0] = tensor.bytes / 2;
  split.bytes[1] = tensor.bytes - split.bytes[0];
  return split;  // an artifact is a matmul's input, never its output: no reduction of its own
}

}  // namespace

SpanLayout span_layout(const TensorSplit& split, int span) {
  const std::size_t s = span == 0 ? 0 : 1;
  SpanLayout out;
  out.axis = split.axis;
  out.begin = split.begin[s];
  out.count = split.count[s];
  out.total = split.extent;
  out.partial = split.partial;
  if (split.axis == SplitAxis::Input) {
    out.rows = split.dims[0];
    out.cols = split.count[s];
  } else if (split.axis == SplitAxis::Output || split.axis == SplitAxis::OutputHead) {
    out.rows = split.count[s];
    out.cols = split.dims[1];
  } else {
    out.rows = split.dims[0];
    out.cols = split.dims[1];
  }
  return out;
}

std::optional<PlacementMode> parse_placement_mode(std::string_view text) {
  // Empty means "choose from the topology", and the choice is the expert split. Measured on supra at 251,658
  // (2026-11-29, K8V8): prefill 106.4 ms a chunk against the mixed layout's 283.2, plain decode 149-161 tok/s at
  // 32k against 118-122, and the speculative loop 224.0 against 232.0 — 3.5% the other way, on the one axis where
  // the dense balance pays. Prefill is the user's TTFT at long context, so it wins the default. The tensor-parallel
  // layouts stay reachable: `tp`/`tp-mixed` for the loop, `tp-in` for every plane on the input axis, `tp-output` for
  // the older output-axis split. A narrow link or an unequal pair changes the arithmetic and wants its own
  // measurement; ep's hop is the one cost that a slower slot inflates.
  if (text.empty() || text == "ep" || text == "expert") return PlacementMode::ExpertParallel;
  if (text == "layer" || text == "pipeline" || text == "pp") return PlacementMode::LayerParallel;
  if (text == "megatron" || text == "tp-megatron") return PlacementMode::TensorParallelMegatron;
  if (text == "tp" || text == "tp-mixed" || text == "mixed") return PlacementMode::TensorParallelMixed;
  if (text == "tp-in" || text == "tp-input" || text == "input") return PlacementMode::TensorParallelInput;
  if (text == "tp-output" || text == "output") return PlacementMode::TensorParallelOutput;
  return std::nullopt;
}

std::optional<PlacementPlan> plan_placement(std::span<const TensorSize> tensors, std::string* error,
                                            PlacementMode mode, bool include_mtp, bool drafter_wanted) {
  auto fail = [&](const std::string& what) -> std::optional<PlacementPlan> {
    if (error) *error = what;
    return std::nullopt;
  };

  PlacementPlan plan;
  std::vector<std::string> names;
  names.reserve(tensors.size());
  for (const TensorSize& t : tensors) names.push_back(t.name);
  plan.dialect = detect_dialect(names);
  // Read once for the whole inventory, not once per tensor: this function plans 124,000 of them.
  const bool mtp_span0 = mtp_span0_only();
  // The table is vocab-split even when the drafter is uploaded: it no longer looks the id up (the trunk's
  // embedding row is handed to it), so card 0 does not need the peer's half. QWEN35MOE_EMBED_REPLICATED=1 is
  // the A/B back to the replicated table.
  const bool replicated_embed = std::getenv("QWEN35MOE_EMBED_REPLICATED") != nullptr;

  // LayerParallel: the byte-balanced contiguous split point, computed before the first pass. Each layer's whole
  // byte count is independent of the ownership decision (a layer lands on exactly one span), so the balance
  // follows from the raw inventory: model-level bytes have fixed homes (embedding/norms -> span 0, head and MTP
  // block -> span 1), and the gap to balance against is the ~300 MiB/layer fp8-vs-NVFP4 delta of the unsloth
  // export - alignment padding (tens of bytes a slot) cannot move the argmin. The fixed LAYERS/2 half handed
  // span 1 12525 MiB against span 0's 10285, and the 262k cache did not fit the tight card (579 MiB free,
  // cudaMalloc OOM at the rows warmup).
  int layer_split = LAYERS / 2;
  int head_home = 1;  // the layer split's pipeline end; recomputed below from the split point
  if (mode == PlacementMode::LayerParallel) {
    // The balance is over EFFECTIVE per-card bytes, not arena bytes: each span's cursor starts at its own
    // padded model base (span 0: embedding + norms + head + the MTP block when the arena carries it; span 1:
    // the final norm), then advances through the layer areas it owns. Serving drops the block from the arena
    // and MtpDrafter loads its own copy on the primary card instead (mtp.cu binds the primary device), so
    // the drafter's footprint is charged to span 0's base in that case - the same bytes either way, never
    // twice. The pipeline's END is span 0 because the drafter borrows the trunk's lm_head and embedding rows
    // from the primary card (build_trunk_head resolves span 0's planes, and MtpDrafter::init refuses to
    // start without them); the executor hops the tail residual back before the final norm and head, keyed
    // off the plan's head_home so placement and step cannot disagree.
    std::uint64_t drafter_bytes = 0;
    std::uint64_t layer_bytes[LAYERS] = {};
    std::uint64_t model0 = 0, model1 = 0;  // arena model bytes per span, head on span 0 (the drafter home)
    for (const TensorSize& t : tensors) {
      const std::optional<TensorName> parsed = parse_tensor_name(t.name);
      if (!parsed || parsed->role == Role::Vision) continue;
      if (parsed->layer < 0) {
        (parsed->role == Role::Head ? model0 : model1) += t.bytes;
        continue;
      }
      if (parsed->layer < LAYERS) {
        layer_bytes[parsed->layer] += t.bytes;  // packed expert stacks carry the trunk layer in `layer`
        continue;
      }
      // The MTP block (layer == LAYERS): charged to span 0 - placed there by plan_tensor_split when the
      // arena carries it, loaded there by the drafter when it does not.
      drafter_bytes += t.bytes;
      if (include_mtp) model0 += t.bytes;
    }
    // One pricing: the end is span 0 (head + block there); the balance just cuts the trunk. The drafter's
    // load footprint rides on span 0 when the caller says a drafter will load after this upload (serving
    // with --spec): the block's bytes plus its q4_0 cache and buffers (~400 MiB total overhead).
    const std::uint64_t base0 = align_up(model0, kDenseSlotAlign);
    const std::uint64_t base1 = align_up(model1, kDenseSlotAlign);
    const std::uint64_t drafter_load =
        drafter_wanted && !include_mtp ? drafter_bytes + (400ull << 20) : 0;
    std::uint64_t total = base0 + base1 + drafter_load;
    std::uint64_t layer_area = 0;
    for (int l = 0; l < LAYERS; ++l) layer_area += align_up(layer_bytes[l], kDenseSlotAlign);
    total += layer_area;
    std::uint64_t run = base0 + drafter_load;
    std::uint64_t best = ~0ull;
    int k = LAYERS / 2;
    for (int c = 0; c <= LAYERS; ++c) {
      if (c > 0) run += align_up(layer_bytes[c - 1], kDenseSlotAlign);
      const std::uint64_t gap = run * 2 > total ? run * 2 - total : total - run * 2;
      if (gap < best) {
        best = gap;
        k = c;
      }
    }
    layer_split = k;
    head_home = 0;
  }

  std::set<std::string> seen;
  std::vector<LayerPlan> layers(LAYERS + MTP_LAYERS);
  for (int l = 0; l < LAYERS + MTP_LAYERS; ++l) layers[l].layer = l;

  std::map<int, ExpertTemplate> templates;
  std::uint64_t model_bytes = 0;

  // First pass: the axis every matmul takes, from its weight tensor, so its scales can follow it below. A scale is
  // grouped with the weight it scales by layer, projection and expert-ness, never by name.
  using GroupKey = std::tuple<int, int, int>;
  auto group_key = [](const TensorName& key) {
    return GroupKey{key.layer, int(key.projection), key.role == Role::Expert ? 1 : 0};
  };
  std::map<GroupKey, TensorSplit> weight_split;
  for (const TensorSize& t : tensors) {
    const std::optional<TensorName> parsed = parse_tensor_name(t.name);
    if (!parsed || parsed->role == Role::Vision || parsed->artifact != Artifact::Weight) continue;
    if (!include_mtp && parsed->layer >= LAYERS) continue;
    weight_split[group_key(*parsed)] =
        plan_tensor_split(t, *parsed, mode, mtp_span0, replicated_embed, layer_split, head_home);
  }

  for (const TensorSize& t : tensors) {
    if (!seen.insert(t.name).second) return fail("duplicate tensor: " + t.name);
    const std::optional<TensorName> parsed = parse_tensor_name(t.name);
    if (!parsed) return fail("unknown tensor name: " + t.name);
    if (parsed->role == Role::Vision) continue;  // loaded separately by the vision path when enabled
    if (!include_mtp && parsed->layer >= LAYERS) continue;  // not uploaded: do not reserve it either

    if (parsed->role != Role::Expert) {
      TensorSlot slot{t.name, parsed->projection, parsed->artifact, 0};
      const auto group = weight_split.find(group_key(*parsed));
      slot.split = parsed->artifact == Artifact::Weight
                       ? plan_tensor_split(t, *parsed, mode, mtp_span0, replicated_embed, layer_split, head_home)
                       : plan_artifact_split(t, *parsed, group == weight_split.end() ? nullptr : &group->second,
                                             mode, mtp_span0, replicated_embed, layer_split, head_home);
      if (parsed->layer < 0) {
        model_bytes = align_up(model_bytes, kDenseSlotAlign);
        slot.offset = model_bytes;
        model_bytes += t.bytes;
        plan.model.push_back(std::move(slot));
      } else {
        LayerPlan& lp = layers[parsed->layer];
        lp.dense_bytes = align_up(lp.dense_bytes, kDenseSlotAlign);
        slot.offset = lp.dense_bytes;
        lp.dense_bytes += t.bytes;
        lp.dense.push_back(std::move(slot));
      }
      plan.total_bytes += t.bytes;
      continue;
    }

    LayerPlan& lp = layers[parsed->layer];
    lp.has_experts = true;
    ExpertTemplate& tmpl = templates[parsed->layer];
    // Packing is a property of the name shape: only `mlp.experts.<gate_up_proj|down_proj>` parses without an
    // expert id, and only those two projections can be packed.
    const bool packed = parsed->expert < 0;
    if (packed && parsed->projection != Projection::GateUpProj && parsed->projection != Projection::DownProj) {
      return fail("expert tensor without an expert id for a per-expert projection: " + t.name);
    }
    if (packed) {
      if (tmpl.active && !tmpl.packed) return fail("mixed packed and per-expert tensors in layer " +
                                                   std::to_string(parsed->layer));
      tmpl.packed = true;
    } else if (tmpl.active && tmpl.packed) {
      return fail("mixed packed and per-expert tensors in layer " + std::to_string(parsed->layer));
    }
    tmpl.active = true;

    const SlotKey key{parsed->projection, parsed->artifact};
    if (!tmpl.seen_pairs.insert({packed ? -1 : parsed->expert, key}).second) {
      return fail("duplicate expert artifact: " + t.name);
    }
    const auto it = tmpl.slots.find(key);
    if (it == tmpl.slots.end()) {
      tmpl.slots.emplace(key, std::make_pair(t.name, t.bytes));
      const auto group = weight_split.find(group_key(*parsed));
      tmpl.splits.emplace(key, parsed->artifact == Artifact::Weight
                                   ? plan_tensor_split(t, *parsed, mode, mtp_span0, replicated_embed, layer_split,
                                                       head_home)
                                   : plan_artifact_split(t, *parsed,
                                                         group == weight_split.end() ? nullptr : &group->second,
                                                         mode, mtp_span0, replicated_embed, layer_split, head_home));
    } else if (it->second.second != t.bytes) {
      return fail("expert artifact size differs between experts: " + t.name);
    }
    tmpl.all_keys.insert(key);
  }

  for (const auto& [layer, tmpl] : templates) {
    if (!tmpl.active) continue;
    LayerPlan& lp = layers[layer];
    std::vector<SlotKey> keys(tmpl.slots.size());
    std::size_t i = 0;
    for (const auto& [key, value] : tmpl.slots) keys[i++] = key;
    std::sort(keys.begin(), keys.end(), [](const SlotKey& a, const SlotKey& b) {
      return std::make_tuple(projection_rank(a.first), artifact_rank(a.second)) <
             std::make_tuple(projection_rank(b.first), artifact_rank(b.second));
    });

    std::uint64_t offset = 0;
    for (const SlotKey& key : keys) {
      const auto& [source, bytes] = tmpl.slots.at(key);
      TensorSlot slot{source, key.first, key.second, offset};
      slot.split = tmpl.splits.at(key);
      lp.experts.slots.push_back(std::move(slot));
      offset += bytes;
    }
    // The stride is the pitch between experts, and every kernel that walks an expert block by arithmetic
    // (base + e * stride) then reads 16-byte vectors. An unaligned stride made expert 1 land at 8 mod 16, which
    // is a misaligned access on the first vector load of the second expert.
    lp.experts.stride = align_up(offset, 16);

    if (tmpl.packed) {
      // The packed tensors already hold every expert; the block is one aligned stride.
      lp.experts.bytes = lp.experts.stride;
    } else {
      // Every expert must carry every key, or the stride would mix layouts.
      for (int e = 0; e < EXPERTS; ++e) {
        for (const SlotKey& key : keys) {
          if (!tmpl.seen_pairs.contains({e, key})) {
            return fail("layer " + std::to_string(layer) + " expert " + std::to_string(e) + " is missing a " +
                        std::to_string(int(key.second)) + " artifact of projection " +
                        std::to_string(int(key.first)));
          }
        }
      }
      lp.experts.bytes = lp.experts.stride * std::uint64_t(EXPERTS);
    }
    plan.total_bytes += lp.experts.bytes;
  }

  for (int l = 0; l < LAYERS; ++l) {
    if (layers[l].dense.empty() && !layers[l].has_experts) {
      return fail("layer " + std::to_string(l) + " has no tensors");
    }
  }

  // Arena layout: model area first, then each layer's dense slots followed by its expert block. The areas are
  // rounded to the dense slot alignment so the next area, laid out by summing them, starts aligned too.
  std::uint64_t cursor = align_up(model_bytes, kDenseSlotAlign);
  for (LayerPlan& lp : layers) {
    lp.dense_arena_offset = cursor;
    lp.dense_bytes = align_up(lp.dense_bytes, kDenseSlotAlign);
    cursor += lp.dense_bytes;
    if (lp.has_experts) {
      lp.experts.arena_offset = cursor;
      cursor += lp.experts.bytes;
    }
  }
  plan.total_bytes = cursor;

  // Tensor-parallel arena, in the same order on both spans: the model area, then every layer's dense area and
  // expert block. Each slot's planes are sized by its own split, so a span's total follows from the inventory.
  std::uint64_t span_cursor[2] = {0, 0};
  for (TensorSlot& slot : plan.model) {
    for (int d = 0; d < 2; ++d) {
      span_cursor[d] = align_up(span_cursor[d], kPlaneAlign);
      slot.span_offset[d] = span_cursor[d];
      span_cursor[d] += slot.split.bytes[std::size_t(d)];
    }
  }
  plan.model_bytes_span[0] = span_cursor[0];
  plan.model_bytes_span[1] = span_cursor[1];
  for (LayerPlan& lp : layers) {
    for (int d = 0; d < 2; ++d) {
      span_cursor[d] = align_up(span_cursor[d], kPlaneAlign);
      lp.dense_arena_offset_span[d] = span_cursor[d];
    }
    std::uint64_t dense_end[2] = {lp.dense_arena_offset_span[0], lp.dense_arena_offset_span[1]};
    for (TensorSlot& slot : lp.dense) {
      for (int d = 0; d < 2; ++d) {
        dense_end[d] = align_up(dense_end[d], kPlaneAlign);
        slot.span_offset[d] = dense_end[d] - lp.dense_arena_offset_span[d];
        dense_end[d] += slot.split.bytes[std::size_t(d)];
      }
    }
    lp.dense_bytes_span[0] = dense_end[0] - lp.dense_arena_offset_span[0];
    lp.dense_bytes_span[1] = dense_end[1] - lp.dense_arena_offset_span[1];
    span_cursor[0] = dense_end[0];
    span_cursor[1] = dense_end[1];
    if (!lp.has_experts) continue;
    const bool packed = templates.at(lp.layer).packed;
    std::uint64_t stride_span[2] = {0, 0};
    for (TensorSlot& slot : lp.experts.slots) {
      for (int d = 0; d < 2; ++d) {
        stride_span[d] = align_up(stride_span[d], kPlaneAlign);
        slot.span_offset[d] = stride_span[d];
        stride_span[d] += slot.split.bytes[std::size_t(d)];
      }
    }
    // The same rule as the expert-parallel stride: kernels walk an expert block as base + e * stride with
    // 16-byte vector loads, so the pitch must be a multiple of 16 on each span too. The 4-byte scale
    // artifacts leave the padded sum 4 mod 16 without this.
    for (int d = 0; d < 2; ++d) stride_span[d] = align_up(stride_span[d], 16);
    for (int d = 0; d < 2; ++d) {
      span_cursor[d] = align_up(span_cursor[d], kPlaneAlign);
      lp.experts.arena_offset_span[d] = span_cursor[d];
      lp.experts.stride_span[d] = stride_span[d];
      lp.experts.bytes_span[d] = packed ? stride_span[d] : stride_span[d] * std::uint64_t(EXPERTS);
      span_cursor[d] += lp.experts.bytes_span[d];
    }
  }
  plan.total_bytes_span[0] = span_cursor[0];
  plan.total_bytes_span[1] = span_cursor[1];
  plan.mode = mode;
  plan.layer_split = layer_split;
  plan.head_home = head_home;
  plan.layers = std::move(layers);
  // QWEN35MOE_PLAN_CHECK: every plane must end inside the span that holds it. The layer split puts a tensor's
  // whole plane on one span and a zero-byte plane on the other, a shape no earlier layout produced, so this is
  // the cheap guard that a slot was not sized for one span and offset in another.
  if (std::getenv("QWEN35MOE_PLAN_CHECK") != nullptr) {
    auto overrun = [&](const char* what, int layer, int d, std::uint64_t begin, std::uint64_t bytes) {
      if (begin + bytes <= plan.total_bytes_span[d]) return;
      std::fprintf(stderr, "[plan] OVERRUN %s layer %d span %d: %llu + %llu > %llu\n", what, layer, d,
                   static_cast<unsigned long long>(begin), static_cast<unsigned long long>(bytes),
                   static_cast<unsigned long long>(plan.total_bytes_span[d]));
    };
    for (const TensorSlot& slot : plan.model) {
      for (int d = 0; d < 2; ++d) overrun(slot.source.c_str(), -1, d, slot.span_offset[d], slot.split.bytes[d]);
    }
    for (const LayerPlan& lp : plan.layers) {
      for (int d = 0; d < 2; ++d) {
        overrun("dense area", lp.layer, d, lp.dense_arena_offset_span[d], lp.dense_bytes_span[d]);
        overrun("expert area", lp.layer, d, lp.experts.arena_offset_span[d], lp.experts.bytes_span[d]);
        for (const TensorSlot& slot : lp.dense)
          overrun(slot.source.c_str(), lp.layer, d, lp.dense_arena_offset_span[d] + slot.span_offset[d],
                  slot.split.bytes[d]);
        for (const TensorSlot& slot : lp.experts.slots)
          overrun(slot.source.c_str(), lp.layer, d, lp.experts.arena_offset_span[d] + slot.span_offset[d],
                  slot.split.bytes[d]);
      }
    }
    std::fprintf(stderr, "[plan] check done: spans %.0f / %.0f MiB\n", double(plan.total_bytes_span[0]) / 1048576.0,
                 double(plan.total_bytes_span[1]) / 1048576.0);
    // The worst misalignment of the non-expert slots of the expert-parallel arena, which is what a dense tile's
    // `cp.async` staging needs (kDenseSlotAlign). An expert-parallel base is a slot offset inside an area whose
    // base the uploader picks by summing the areas, so this is the readout that the sums stayed aligned.
    std::uint64_t worst_dense_misalign = 0;
    auto note_align = [&](std::uint64_t offset) {
      worst_dense_misalign = std::max(worst_dense_misalign, offset % kDenseSlotAlign);
    };
    for (const TensorSlot& slot : plan.model) note_align(slot.offset);
    for (const LayerPlan& lp : plan.layers)
      for (const TensorSlot& slot : lp.dense) note_align(slot.offset);
    std::fprintf(stderr, "[plan] dense slots: worst offset %% %llu = %llu\n",
                 static_cast<unsigned long long>(kDenseSlotAlign),
                 static_cast<unsigned long long>(worst_dense_misalign));
    // The fused expert table synthesises each expert's base as ptr - e * stride - off, so a stride that is not a
    // multiple of the widest vector load misaligns every expert after the first.
    for (const LayerPlan& lp : plan.layers) {
      if (!lp.has_experts) continue;
      std::fprintf(stderr, "[plan] layer %d stride=%llu (mod16=%llu, mod256=%llu) stride_span=%llu/%llu\n", lp.layer,
                   static_cast<unsigned long long>(lp.experts.stride),
                   static_cast<unsigned long long>(lp.experts.stride % 16),
                   static_cast<unsigned long long>(lp.experts.stride % 256),
                   static_cast<unsigned long long>(lp.experts.stride_span[0]),
                   static_cast<unsigned long long>(lp.experts.stride_span[1]));
    }
    std::fflush(stderr);
    std::fflush(stderr);
  }
  return plan;
}

ExpertSplit plan_expert_split(const ExpertFit& fit) {
  ExpertSplit out;
  // The room each span allows. Both bounds are exact because expert bytes are linear in the split: every
  // per-expert layer contributes the same stride for each of its experts, and a packed block cannot move.
  out.fit_high = EXPERTS;
  if (fit.per_expert_bytes > 0) {
    const std::uint64_t roomable = fit.room[0] > fit.packed_bytes ? fit.room[0] - fit.packed_bytes : 0;
    out.fit_high = int(std::min<std::uint64_t>(EXPERTS, roomable / fit.per_expert_bytes));
    const std::uint64_t second = fit.room[1] / fit.per_expert_bytes;
    out.fit_low = second >= EXPERTS ? 0 : EXPERTS - int(second);
  }
  out.fits = out.fit_low <= out.fit_high;

  const std::uint64_t bw0 = fit.bandwidth[0];
  const std::uint64_t bw1 = fit.bandwidth[1];
  // Within a fifth the two cards read alike. Then the split follows the bandwidth like any other, which on matching
  // cards is halves: measured on 2x 5070 Ti, 118/138, 128/128, 136/120, 141/115 and 148/108 all land within 0.4% of
  // each other at 258048, so the tie goes to the split that reads as intended and leaves the fit clamp to protect
  // the spans. Weighting by free room instead handed the second card 146 experts on two identical cards.
  out.bandwidth_symmetric = bw0 == 0 || bw1 == 0 || std::max(bw0, bw1) * 5 < std::min(bw0, bw1) * 6;
  const std::uint64_t weight0 = bw0 == 0 ? 1 : bw0;
  const std::uint64_t weight1 = bw1 == 0 ? 1 : bw1;
  const std::uint64_t total = weight0 + weight1;
  out.ideal = total == 0 ? 0 : int(std::min<std::uint64_t>(
                                      EXPERTS, (std::uint64_t(EXPERTS) * weight0 + total / 2) / total));

  out.experts_on_first = out.fits ? std::clamp(out.ideal, out.fit_low, out.fit_high) : out.fit_high;
  out.bandwidth_balanced = out.fits && !out.bandwidth_symmetric && out.experts_on_first == out.ideal;
  return out;
}

}  // namespace oblinfer::arch::qwen35moe
