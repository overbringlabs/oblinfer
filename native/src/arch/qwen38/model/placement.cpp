#include "arch/qwen38/model/placement.h"

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace oblinfer::arch::qwen38 {
namespace {

// Mathematical (unpacked) dimensions per projection, outermost first. The quantization packing is
// applied in derived_tensor_sizes, so these are the logical shapes.
std::optional<std::vector<std::uint64_t>> base_shape(const TensorName& n) {
  using S = Qwen38Shape;
  const auto u = [](int v) { return static_cast<std::uint64_t>(v); };
  switch (n.projection) {
    case Projection::QProj: return std::vector<std::uint64_t>{u(S::Q_PROJ_ROWS), u(S::HIDDEN)};
    case Projection::KProj:
    case Projection::VProj: return std::vector<std::uint64_t>{u(S::KV_DIM), u(S::HIDDEN)};
    case Projection::OProj: return std::vector<std::uint64_t>{u(S::HIDDEN), u(S::Q_DIM)};
    case Projection::InQkv: return std::vector<std::uint64_t>{u(S::LIN_CONV_DIM), u(S::HIDDEN)};
    case Projection::InZ: return std::vector<std::uint64_t>{u(S::LIN_VALUE_DIM_TOT), u(S::HIDDEN)};
    // Header-verified on DaisyRose 2026-11-27: in_proj_a and in_proj_b both carry one row per value
    // head (the GDN gate params), the GDN norm weight is one value-head_dim (shared per head), and
    // A_log/dt_bias are BF16 [value heads]. mtp.fc reduces over the embedding|hidden concat.
    case Projection::InA:
    case Projection::InB: return std::vector<std::uint64_t>{u(S::LIN_VALUE_HEADS), u(S::HIDDEN)};
    case Projection::OutProj: return std::vector<std::uint64_t>{u(S::HIDDEN), u(S::LIN_VALUE_DIM_TOT)};
    case Projection::Conv1d: return std::vector<std::uint64_t>{u(S::LIN_CONV_DIM), 1, CONV_K};
    case Projection::ALog:
    case Projection::DtBias: return std::vector<std::uint64_t>{u(S::LIN_VALUE_HEADS)};
    case Projection::GdnNorm: return std::vector<std::uint64_t>{u(LIN_VALUE_DIM)};
    case Projection::GateProj:
    case Projection::UpProj: return std::vector<std::uint64_t>{u(S::INTERMEDIATE), u(S::HIDDEN)};
    case Projection::DownProj: return std::vector<std::uint64_t>{u(S::HIDDEN), u(S::INTERMEDIATE)};
    case Projection::MtpFc: return std::vector<std::uint64_t>{u(S::HIDDEN), u(2 * S::HIDDEN)};
    case Projection::NormIn:
    case Projection::NormOut:
    case Projection::FinalNorm:
    case Projection::MtpNorm:
    case Projection::MtpPreFcEmbedding:
    case Projection::MtpPreFcHidden: return std::vector<std::uint64_t>{u(S::HIDDEN)};
    case Projection::QNorm:
    case Projection::KNorm: return std::vector<std::uint64_t>{u(HEAD_DIM)};
    case Projection::EmbedTokens:
    case Projection::LmHead: return std::vector<std::uint64_t>{u(VOCAB), u(S::HIDDEN)};
    default: return std::nullopt;  // Vision, None
  }
}

namespace {

// Plane alignment in the arena. The kernels read float4/uint32 words and the uploader's pitched
// cudaMemcpy2DAsync requires 16-byte-aligned destinations; the qwen35moe arena aligns to 256 and so
// does this one. A scalar (0-D) slot stays 4-byte packed: it is never read on device.
constexpr std::uint64_t kPlaneAlign = 256;

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1) & ~(a - 1); }

}  // namespace

// The matmul's split, in the MoE pack's proven tensor-parallel form: every projection keeps full
// rows and half the columns on each span, computes its partial against the replicated residual,
// and one exchange round sums the pair. The GDN input projections and their per-head params
// replicate because the in_proj_qkv row layout [all q | all k | all v] cuts whole delta-rule heads
// unevenly at the row half (value head h needs key head h/3), so both cards hold the qkv/z block
// and run the full recurrence over their own copy of the state; a head-aligned plane is a Phase 3
// choice, priced by the reduction count. lm_head keeps its vocab rows split: whole rows are
// contiguous, and each card argmaxes its own half, so the merge is two host floats and no round.
SplitAxis axis_of(const TensorName& n, bool gdn_split) {
  // GDN head split (plans/20261202_gdn-head-split.md): with the flag, the GDN planes go per-card
  // HEADS — q/k/v/z row halves align at the 3:1 v:k head ratio (48->24, 16->8 per card), so card d
  // owns whole delta-rule heads end to end. InQkv/Conv1d need the plane-aware row gather
  // (OutputHead); the single-plane ones are plain contiguous row halves (Output). OutProj keeps
  // its Input split: its column half is exactly the card's v-head block. The old "uneven cut" note
  // applied to splitting the 16384-row CONCAT; per-plane runs never cut a head.
  if (gdn_split) {
    switch (n.projection) {
      case Projection::InQkv:
      case Projection::Conv1d: return SplitAxis::OutputHead;
      case Projection::InZ:
      case Projection::InA:
      case Projection::InB:
      case Projection::ALog:
      case Projection::DtBias: return SplitAxis::Output;
      // GdnNorm stays REPLICATED: the weight is [LIN_VALUE_DIM] — one vector shared by every
      // value head (derived_tensor_sizes + kernels/gdn/gates.h), not per-head rows. An Output
      // split would hand each card 64 of 128 values and the norm reads weight[0..127].
      // (Half-1 defect, caught at the half-3 read-through; the plan's touch list never listed it.)
      default: break;
    }
  }
  switch (n.projection) {
    case Projection::OProj:
    case Projection::InQkv:
    case Projection::InZ:
    case Projection::OutProj:
    case Projection::DownProj:
    case Projection::MtpFc:
      return SplitAxis::Input;
    case Projection::QProj:
    case Projection::KProj:
    case Projection::VProj:
      // QGate head split: card d owns Q heads [d*HEADS/2, (d+1)*HEADS/2) and KV heads
      // [d*KV_HEADS/2, (d+1)*KV_HEADS/2) at full columns — matching o_proj's Input column half
      // exactly and deleting the qgate exchange round on all 16 full layers + MTP.
      return SplitAxis::Output;
    case Projection::GateProj:
    case Projection::UpProj:
      // R2 (reviews/20261201): gate/up land on the Output axis — whole rows [d*INTER/2, (d+1)*INTER/2)
      // at full columns. Card d then OWNS its inter half, the silu product sits exactly at down's
      // input-span column block, and the gateup exchange round disappears (57.14% of wire bytes).
      // Row ranges are contiguous for weights AND NVFP4 scale planes, so bytes per span stay equal.
      return SplitAxis::Output;
    case Projection::LmHead:
      return SplitAxis::Output;
    default:
      return SplitAxis::Replicated;
  }
}

std::uint64_t prod(const std::vector<std::uint64_t>& dims) {
  std::uint64_t p = 1;
  for (std::uint64_t d : dims) p *= d;
  return p;
}

}  // namespace

std::optional<std::vector<TensorSize>> derived_tensor_sizes(std::span<const std::string> names,
                                                            std::string* error) {
  // Which base names ship which scale artifacts: weight_scale_2 marks NVFP4, weight_scale alone
  // FP8, neither a plain tensor. The format is a property of the artifacts the tensor ships.
  const std::set<std::string> all(names.begin(), names.end());
  auto has = [&](std::string_view base) { return all.count(std::string(base)) != 0; };

  std::vector<TensorSize> out;
  out.reserve(names.size());
  for (const std::string& name : names) {
    const std::optional<TensorName> parsed = parse_tensor_name(name);
    if (!parsed) {
      if (error) *error = name + ": unknown name";
      return std::nullopt;
    }
    TensorSize ts;
    ts.name = name;
    if (parsed->role == Role::Vision) {
      out.push_back(std::move(ts));  // classified and skipped: no size is derived or needed
      continue;
    }
    const std::optional<std::vector<std::uint64_t>> base = base_shape(*parsed);
    if (!base) {
      if (error) *error = name + ": no shape for this projection";
      return std::nullopt;
    }
    const std::uint64_t rows = base->front();
    const std::uint64_t cols = base->size() > 1 ? base->back() : 0;
    // The format is read from the base (weight) name's siblings: "X.weight" checks for
    // "X.weight_scale[_2]", and the scales check for "X.weight_scale_2" the same way.
    const size_t dot = name.rfind('.');
    const std::string stem = dot != std::string::npos ? name.substr(0, dot) : name;
    const bool nvfp4 = has(stem + ".weight_scale_2");
    const bool fp8 = !nvfp4 && has(stem + ".weight_scale");
    if (parsed->artifact == Artifact::Weight) {
      if (nvfp4 || fp8) {
        if (base->size() != 2) {
          if (error) *error = name + ": quantized non-rank-2 weight";
          return std::nullopt;
        }
        if (nvfp4) {
          ts.shape = {rows, cols / 2};
          ts.bytes = rows * cols / 2;
        } else {
          ts.shape = *base;
          ts.bytes = rows * cols;
        }
      } else {
        // Plain tensors are BF16 — header-verified on DaisyRose 2026-11-27, A_log and dt_bias
        // included (the 35B MoE checkpoint keeps those two FP32; this export does not).
        ts.shape = *base;
        ts.bytes = prod(*base) * 2;
      }
    } else if (parsed->artifact == Artifact::WeightScale) {
      if (nvfp4) {
        if (base->size() != 2 || cols % 16 != 0) {
          if (error) *error = name + ": NVFP4 block scale on a non-rank-2 or non-16-multiple weight";
          return std::nullopt;
        }
        ts.shape = {rows, cols / 16};
        ts.bytes = rows * cols / 16;
      } else {
        ts.shape = {};
        ts.bytes = 4;  // F32 per-tensor scale
      }
    } else {  // WeightScale2, InputScale: F32 per tensor in every export
      ts.shape = {};
      ts.bytes = 4;
    }
    out.push_back(std::move(ts));
  }
  return out;
}

std::optional<PlacementPlan> plan_placement(std::span<const TensorSize> tensors, std::string* error,
                                            bool gdn_split) {
  auto fail = [&](std::string what, std::string reason) {
    if (error) *error = std::move(what) + ": " + std::move(reason);
    return std::optional<PlacementPlan>{};
  };

  PlacementPlan plan;
  std::set<std::string> seen;
  int trunk_seen[Qwen38Shape::LAYERS] = {0};
  int mtp_tensors = 0;
  bool has_embed = false, has_final = false, has_head = false;

  struct Entry {
    const TensorSize* ts;
    std::optional<TensorName> parsed;
  };
  std::vector<Entry> model_entries, layer_entries;

  for (const TensorSize& ts : tensors) {
    const auto parsed = parse_tensor_name(ts.name);
    if (!parsed) return fail(ts.name, "unknown name");
    if (!seen.insert(ts.name).second) return fail(ts.name, "duplicate");
    Entry e{&ts, parsed};
    if (parsed->role == Role::Vision) {
      ++plan.skipped_vision;
      continue;
    }
    if (parsed->layer < 0) {
      if (parsed->projection == Projection::EmbedTokens) has_embed = true;
      if (parsed->projection == Projection::FinalNorm) has_final = true;
      if (parsed->projection == Projection::LmHead) has_head = true;
      model_entries.push_back(e);
    } else {
      if (parsed->mtp) {
        ++mtp_tensors;
      } else {
        if (parsed->layer >= Qwen38Shape::LAYERS) return fail(ts.name, "trunk layer out of range");
        ++trunk_seen[parsed->layer];
      }
      layer_entries.push_back(e);
    }
  }
  for (int l = 0; l < Qwen38Shape::LAYERS; ++l) {
    if (trunk_seen[l] == 0) return fail("layer " + std::to_string(l), "missing from the inventory");
  }
  if (!has_embed || !has_final || !has_head) return fail("model", "embed_tokens, final norm or lm_head missing");
  if (mtp_tensors == 0) return fail("mtp", "block missing");

  std::uint64_t total_whole = 0;
  std::uint64_t model_cursor[2] = {0, 0};
  std::uint64_t reduction_count = 0;

  auto place = [&](const Entry& e, TensorSlot& slot, std::uint64_t cursor[2]) {
    const TensorSize& ts = *e.ts;
    slot.source = ts.name;
    slot.parsed = *e.parsed;
    slot.bytes = ts.bytes;
    // A scale with a stored matrix follows its weight's split; a scalar scale replicates.
    slot.axis = axis_of(slot.parsed, gdn_split);
    if (slot.parsed.artifact != Artifact::Weight && ts.shape.size() < 2) slot.axis = SplitAxis::Replicated;
    if (slot.axis == SplitAxis::Replicated || ts.shape.empty()) {
      slot.bytes_span[0] = slot.bytes_span[1] = ts.bytes;
    } else if (slot.axis == SplitAxis::Output || slot.axis == SplitAxis::OutputHead) {
      // OutputHead halves the ROW count too — the difference is only WHICH rows (plane runs), applied
      // by the uploader's gather.
      if (ts.shape.front() % 2 != 0) return false;
      slot.bytes_span[0] = slot.bytes_span[1] = ts.bytes / 2;
    } else {
      if (ts.shape.back() % 2 != 0) return false;
      slot.bytes_span[0] = slot.bytes_span[1] = ts.bytes / 2;
    }
    slot.partial = slot.axis == SplitAxis::Input && slot.parsed.artifact == Artifact::Weight;
    // Align each plane to kPlaneAlign so a pitched upload or a float4 kernel read never lands on a
    // drift created by the 4-byte scalar slots before it. The cursor advances by the aligned size, so
    // both spans stay even and each arena's total is the last plane's aligned end.
    slot.span_offset[0] = align_up(cursor[0], kPlaneAlign);
    slot.span_offset[1] = align_up(cursor[1], kPlaneAlign);
    cursor[0] = slot.span_offset[0] + align_up(slot.bytes_span[0], kPlaneAlign);
    cursor[1] = slot.span_offset[1] + align_up(slot.bytes_span[1], kPlaneAlign);
    return true;
  };

  for (const Entry& e : model_entries) {
    TensorSlot slot;
    if (!place(e, slot, model_cursor)) return fail(e.ts->name, "odd split extent");
    plan.model.push_back(std::move(slot));
    total_whole += e.ts->bytes;
    if (plan.model.back().partial) ++reduction_count;
  }
  plan.model_bytes_span[0] = model_cursor[0];
  plan.model_bytes_span[1] = model_cursor[1];
  // The arena packs the model area first, then every layer area: the span total starts at the model
  // cursor. (It is not 0 after the model loop: an arena sized to the layer bytes alone would put the
  // last layers out of bounds, which is exactly what the 256-byte-aligned planes exposed at layer 45.)
  plan.total_bytes_span[0] = model_cursor[0];
  plan.total_bytes_span[1] = model_cursor[1];

  for (int l = 0; l <= Qwen38Shape::LAYERS; ++l) {
    LayerPlan lp;
    lp.layer = l;
    std::uint64_t cursor[2] = {0, 0};
    for (const Entry& e : layer_entries) {
      if (e.parsed->layer != l) continue;
      TensorSlot slot;
      if (!place(e, slot, cursor)) return fail(e.ts->name, "odd split extent");
      lp.slots.push_back(std::move(slot));
    }
    if (l < Qwen38Shape::LAYERS && lp.slots.empty()) {
      return fail("layer " + std::to_string(l), "missing from the inventory");
    }
    lp.bytes_span[0] = cursor[0];
    lp.bytes_span[1] = cursor[1];
    // Each layer area packs after everything placed before it (model area seeded into the total).
    lp.arena_offset_span[0] = plan.total_bytes_span[0];
    lp.arena_offset_span[1] = plan.total_bytes_span[1];
    plan.total_bytes_span[0] += cursor[0];
    plan.total_bytes_span[1] += cursor[1];
    // Bake the layer base into every slot: consumers use span_offset as the ABSOLUTE arena offset,
    // so the uploader and the decoder's table builder cannot disagree about the base.
    for (TensorSlot& s : lp.slots) {
      s.span_offset[0] += lp.arena_offset_span[0];
      s.span_offset[1] += lp.arena_offset_span[1];
      if (s.partial) ++reduction_count;
      total_whole += s.bytes;
    }
    plan.layers.push_back(std::move(lp));
  }

  plan.total_bytes = total_whole;
  plan.reductions = reduction_count;
  // GDN recurrent state, replicated with the recurrence the step runs: every value head's 128x128
  // FP32 state and the depthwise conv's last CONV_K-1 inputs, per linear layer, on each span. The
  // head-split copy is half these numbers and waits on a Phase 3 kernel instantiation.
  const std::uint64_t per_layer =
      Qwen38Shape::LIN_VALUE_HEADS * 128 * 128 * 4 +
      Qwen38Shape::LIN_CONV_DIM * (CONV_K - 1) * 4;
  plan.gdn_state_bytes_span[0] = plan.gdn_state_bytes_span[1] =
      Qwen38Shape::NUM_LINEAR_LAYERS * per_layer;

  if (plan.total_bytes_span[0] != plan.total_bytes_span[1]) {
    const std::uint64_t a = plan.total_bytes_span[0], b = plan.total_bytes_span[1];
    return fail("spans", "differ by " + std::to_string(a > b ? a - b : b - a) + " bytes");
  }
  return plan;
}

}  // namespace oblinfer::arch::qwen38
