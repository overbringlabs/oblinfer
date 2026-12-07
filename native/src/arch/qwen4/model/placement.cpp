// Placement planner for the Qwen4-35B-A3B pack. Copy-adapted from the qwen35moe pack's placement.cpp
// (same arena arithmetic, same split machinery) with three pack-specific changes: the PLE n-gram table is
// validated as a HOST block and never gets arena offsets; there is no dialect detection (one exporter);
// and the indexer's fused index_qk_proj stays whole because its 640 rows are 5x128 - a halving would cut
// through the Q/K boundary.
#include "arch/qwen4/model/placement.h"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <set>
#include <tuple>

namespace oblinfer::arch::qwen4 {
namespace {

// The n-gram row geometry, from the constants (kept out of ple_store.h so this stays CUDA-free and
// core-free): 16 heads of PLE_EMBED_DIM/16 = 128 FP8 bytes.
constexpr int kNgramHeads = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM;                       // 16
constexpr std::uint64_t kNgramRowBytes = PLE_EMBED_DIM / kNgramHeads;                 // 128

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
// the floor. Below it the tensor stays whole on both spans (the GDN `in_proj_a`/`b` rows, the small vectors).
constexpr std::uint64_t kMinSplitBytes = 512ull << 10;
// An input split makes a span reduce a partial as wide as the matmul's output. Above this width the reduce is
// wider than any activation the pack produces, so the tensor is not input split.
constexpr std::uint64_t kMaxReduceFloats = std::uint64_t(HIDDEN) * 4;
// A plane starts on a 16-float boundary so a kernel's 16-byte loads stay aligned.
constexpr std::uint64_t kPlaneAlign = 256;
// Dense slots start on a 16-byte boundary: a prefill-width read stages a weight row with `cp.async` of 8 and
// 16 bytes, and pack-by-size placement leaves byte-packed planes and 4-byte scales at 4 mod 8 otherwise. The
// area sizes are rounded the same way so the next area starts aligned too.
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

// The split of one tensor, from its typed key, its stored shape and its byte count alone. In order:
//   - fewer than two dimensions: nothing to share along a matmul axis (a norm row, a per-tensor scale, the
//     depthwise conv) -> whole;
//   - the norms, the GDN parameter rows, the router, the embedding table and the head -> whole: both spans
//     must pick the same experts from the same logits, and a split table/head needs the vocab-parallel
//     primitive the pack does not have yet (the qwen38 T-20261204-10 follow-up, not this planner);
//   - the indexer's index_qk_proj -> whole: its 640 rows are 4x128 Q + 1x128 K, and a halving (320) cuts
//     through that boundary;
//   - an odd extent or an odd byte count -> whole: the halves would not be whole elements or rows;
//   - under kMinSplitBytes -> whole: the half does not pay for the collective;
//   - an input split whose reduce would exceed kMaxReduceFloats -> whole, unless the tensor is a routed
//     expert (its per-invocation output is one expert's rows, at most MOE_INTER wide).
TensorSplit plan_tensor_split(const TensorSize& tensor, const TensorName& parsed, PlacementMode mode) {
  TensorSplit split = whole_tensor(tensor);
  if (mode == PlacementMode::LayerParallel) {
    const int owner = layer_parallel_owner(parsed.role == Role::Embedding,
                                           parsed.role == Role::Head || parsed.mtp || parsed.layer == LAYERS,
                                           parsed.layer);
    split.bytes[std::size_t(owner)] = tensor.bytes;
    split.bytes[std::size_t(1 - owner)] = 0;
    return split;
  }
  if (tensor.shape.size() < 2 || tensor.shape.size() > 3) return split;
  if (parsed.role == Role::Norm || parsed.role == Role::GdnParam || parsed.role == Role::Router ||
      parsed.role == Role::Embedding || parsed.role == Role::Head) {
    return split;
  }
  if (parsed.projection == Projection::IndexQk) return split;  // 5x128 rows: no clean halving
  // A rank-3 tensor is a stack over experts, so its outermost dimension is not a matmul axis; the pack's
  // other rank-3 tensors (the PLE conv1d [8192,1,4]) have no axis to share.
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
// break-even. A kernel reads a column range of the weight and the matching range of its block scales, so the
// two must be cut the same way. A 0-D per-tensor scale has no axis and stays whole on both spans.
//
// An artifact of a tensor that is not split at all has no axis to follow; the layer split decides artifacts
// by owning the whole tensor on one span.
TensorSplit plan_artifact_split(const TensorSize& tensor, const TensorName& parsed, const TensorSplit* weight,
                                PlacementMode mode) {
  if (mode == PlacementMode::LayerParallel) {
    return plan_tensor_split(tensor, parsed, mode);
  }
  if (weight == nullptr) return plan_tensor_split(tensor, parsed, mode);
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

// ------------------------------------------------------------- PLE host-table validation

// The n-gram table's shards + metadata never enter the arena (D-20261205-01: host-resident / NVMe-mmap,
// never VRAM). They must form the complete published block: SPLIT_NGRAM_PARTS equal [R, 128] shards, the
// three I64 meta tensors and the single table scale. Anything partial is a different export than this
// pack targets, and a silently half-validated table is a gather that reads off the end of a mapping.
struct PleAccum {
  int shards = 0;
  int meta = 0;
  int scale = 0;
  std::uint64_t rows = 0;
  bool rows_uniform = true;
};

bool ple_host_tensor(const TensorName& parsed) {
  return parsed.role == Role::Ple &&
         (parsed.projection == Projection::PleTable || parsed.projection == Projection::PleMeta);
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
  // Empty means "choose from the topology", and the choice is the expert split: EP is the serving layout
  // (D-20261205-01) and the qwen35moe measurement that found prefill dominating the default carries over -
  // both target hosts are equal-card pairs on links that price the mixed layout's per-matmul rounds higher
  // than EP's per-layer hop. The tensor-parallel layouts stay reachable for measurement.
  if (text.empty() || text == "ep" || text == "expert") return PlacementMode::ExpertParallel;
  if (text == "layer" || text == "pipeline" || text == "pp") return PlacementMode::LayerParallel;
  if (text == "tp" || text == "tp-mixed" || text == "mixed") return PlacementMode::TensorParallelMixed;
  if (text == "tp-in" || text == "tp-input" || text == "input") return PlacementMode::TensorParallelInput;
  if (text == "tp-output" || text == "output") return PlacementMode::TensorParallelOutput;
  return std::nullopt;
}

std::optional<PlacementPlan> plan_placement(std::span<const TensorSize> tensors, std::string* error,
                                            PlacementMode mode, bool include_mtp) {
  auto fail = [&](const std::string& what) -> std::optional<PlacementPlan> {
    if (error) *error = what;
    return std::nullopt;
  };

  PlacementPlan plan;

  std::set<std::string> seen;
  std::vector<LayerPlan> layers(LAYERS + MTP_LAYERS);
  for (int l = 0; l < LAYERS + MTP_LAYERS; ++l) layers[l].layer = l;

  std::map<int, ExpertTemplate> templates;
  std::uint64_t model_bytes = 0;
  PleAccum ple;

  // First pass: the axis every matmul takes, from its weight tensor, so its scales can follow it below. A
  // scale is grouped with the weight it scales by layer, projection and expert-ness, never by name.
  using GroupKey = std::tuple<int, int, int>;
  auto group_key = [](const TensorName& key) {
    return GroupKey{key.layer, int(key.projection), key.role == Role::Expert ? 1 : 0};
  };
  std::map<GroupKey, TensorSplit> weight_split;
  for (const TensorSize& t : tensors) {
    const std::optional<TensorName> parsed = parse_tensor_name(t.name);
    if (!parsed || parsed->role == Role::Vision || parsed->artifact != Artifact::Weight) continue;
    if (ple_host_tensor(*parsed)) continue;
    if (!include_mtp && (parsed->mtp || parsed->layer >= LAYERS)) continue;
    weight_split[group_key(*parsed)] = plan_tensor_split(t, *parsed, mode);
  }

  for (const TensorSize& t : tensors) {
    if (!seen.insert(t.name).second) return fail("duplicate tensor: " + t.name);
    const std::optional<TensorName> parsed = parse_tensor_name(t.name);
    if (!parsed) return fail("unknown tensor name: " + t.name);
    if (parsed->role == Role::Vision) continue;  // loaded separately by the vision path when enabled
    if (!include_mtp && (parsed->mtp || parsed->layer >= LAYERS)) continue;  // not uploaded: no reservation

    // The host-resident PLE block: validate, never place.
    if (ple_host_tensor(*parsed)) {
      if (parsed->projection == Projection::PleMeta) {
        ++ple.meta;
      } else if (parsed->shard >= 0) {
        ++ple.shards;
        if (parsed->shard >= SPLIT_NGRAM_PARTS) return fail("PLE shard index out of range: " + t.name);
        const std::uint64_t rows = t.shape.size() == 2 ? t.shape[0] : 0;
        if (t.shape.size() != 2 || t.shape[1] != kNgramRowBytes) {
          return fail("PLE shard must be [rows, " + std::to_string(kNgramRowBytes) + "]: " + t.name);
        }
        if (ple.rows == 0) {
          ple.rows = rows;
        } else if (rows != ple.rows) {
          ple.rows_uniform = false;
        }
        if (t.bytes != rows * kNgramRowBytes) return fail("PLE shard bytes disagree with its shape: " + t.name);
      } else {
        ++ple.scale;
      }
      continue;
    }

    if (parsed->role != Role::Expert) {
      TensorSlot slot{t.name, parsed->projection, parsed->artifact, 0};
      const auto group = weight_split.find(group_key(*parsed));
      slot.split = parsed->artifact == Artifact::Weight
                       ? plan_tensor_split(t, *parsed, mode)
                       : plan_artifact_split(t, *parsed, group == weight_split.end() ? nullptr : &group->second,
                                             mode);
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
    // expert id, and only those two projections can be packed (the MTP block's BF16 experts).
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
                                   ? plan_tensor_split(t, *parsed, mode)
                                   : plan_artifact_split(t, *parsed,
                                                         group == weight_split.end() ? nullptr : &group->second,
                                                         mode));
    } else if (it->second.second != t.bytes) {
      return fail("expert artifact size differs between experts: " + t.name);
    }
    tmpl.all_keys.insert(key);
  }

  // The PLE block is all-or-nothing: this pack targets the RadixArk export, whose table is mandatory
  // (ple_layer_ids [2]; serving without it is not a configuration).
  if (ple.shards == 0 && ple.meta == 0 && ple.scale == 0) {
    return fail("checkpoint carries no PLE n-gram block (RadixArk export is the pack's only target)");
  }
  if (ple.shards != SPLIT_NGRAM_PARTS) {
    return fail("PLE block has " + std::to_string(ple.shards) + " shards, expected " +
                std::to_string(SPLIT_NGRAM_PARTS));
  }
  if (!ple.rows_uniform) return fail("PLE shards have unequal row counts");
  if (ple.meta != 3) return fail("PLE block has " + std::to_string(ple.meta) + " meta tensors, expected 3");
  if (ple.scale != 1) return fail("PLE block has " + std::to_string(ple.scale) + " table scales, expected 1");
  plan.ple.present = true;
  plan.ple.shards = ple.shards;
  plan.ple.rows_per_shard = ple.rows;
  plan.ple.row_bytes = kNgramRowBytes;
  plan.ple.total_rows = ple.rows * std::uint64_t(SPLIT_NGRAM_PARTS);
  plan.ple.table_bytes = plan.ple.total_rows * kNgramRowBytes;
  plan.ple.meta = true;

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
    // (base + e * stride) then reads 16-byte vectors. An unaligned stride misaligns every expert after the
    // first.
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
    // 16-byte vector loads, so the pitch must be a multiple of 16 on each span too.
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
  plan.layers = std::move(layers);
  // QWEN4_PLAN_CHECK: every plane must end inside the span that holds it. The layer split puts a tensor's
  // whole plane on one span and a zero-byte plane on the other, so this is the cheap guard that a slot was
  // not sized for one span and offset in another.
  if (std::getenv("QWEN4_PLAN_CHECK") != nullptr) {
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
    // The worst misalignment of the non-expert slots of the expert-parallel arena, which is what a dense
    // tile's `cp.async` staging needs (kDenseSlotAlign).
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
    // The fused expert table synthesises each expert's base as ptr - e * stride - off, so a stride that is
    // not a multiple of the widest vector load misaligns every expert after the first.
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
  // Within a fifth the two cards read alike; then the tie goes to halves. Both serving hosts are equal-card
  // pairs (2x 5070 Ti at 896 GB/s, 2x 5060 Ti at 448 GB/s), so this branch - not the weighted one - is the
  // answer on supra AND turbo; the weighted branch exists for an unequal pair someone might build later.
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

}  // namespace oblinfer::arch::qwen4
