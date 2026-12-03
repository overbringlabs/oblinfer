// Placement planner for the Qwen3.6-35B-A3B packs: dense slots and one contiguous expert block per MoE
// layer, from the two published export dialects. Host only; the byte sizes are synthetic because the
// planner takes them from the caller (the safetensors headers) and must stay dtype-agnostic.
#include "arch/qwen35moe/model/placement.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace qwen = oblinfer::arch::qwen35moe;

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);   \
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)

namespace {

std::uint64_t bytes_for(qwen::Projection projection, qwen::Artifact artifact) {
  if (artifact == qwen::Artifact::Weight) {
    if (projection == qwen::Projection::GateUpProj) return 2000;
    if (projection == qwen::Projection::DownProj) return 1000;
    return 1000;
  }
  if (artifact == qwen::Artifact::WeightScale) return 64;
  if (artifact == qwen::Artifact::WeightScale2) return 4;
  return 4;  // input_scale
}

void add(std::vector<qwen::TensorSize>& out, const std::string& name, qwen::Projection projection,
         qwen::Artifact artifact) {
  out.push_back({name, bytes_for(projection, artifact)});
}

void add_quantized(std::vector<qwen::TensorSize>& out, const std::string& base, qwen::Projection projection,
                   bool with_input_scale) {
  add(out, base + ".weight", projection, qwen::Artifact::Weight);
  add(out, base + ".weight_scale", projection, qwen::Artifact::WeightScale);
  add(out, base + ".weight_scale_2", projection, qwen::Artifact::WeightScale2);
  if (with_input_scale) add(out, base + ".input_scale", projection, qwen::Artifact::InputScale);
}

std::vector<qwen::TensorSize> checkpoint(bool ornith, bool with_mtp_experts = true) {
  std::vector<qwen::TensorSize> out;
  const bool q = !ornith;
  for (int l = 0; l < qwen::LAYERS; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l);
    add(out, p + ".input_layernorm.weight", qwen::Projection::None, qwen::Artifact::Weight);
    add(out, p + ".post_attention_layernorm.weight", qwen::Projection::None, qwen::Artifact::Weight);
    add(out, p + ".mlp.gate.weight", qwen::Projection::Router, qwen::Artifact::Weight);
    add(out, p + ".mlp.shared_expert_gate.weight", qwen::Projection::SharedGate, qwen::Artifact::Weight);
    if (l % qwen::FULL_ATTENTION_INTERVAL == qwen::FULL_ATTENTION_INTERVAL - 1) {
      add_quantized(out, p + ".self_attn.q_proj", qwen::Projection::QProj, q);
      add_quantized(out, p + ".self_attn.k_proj", qwen::Projection::KProj, q);
      add_quantized(out, p + ".self_attn.v_proj", qwen::Projection::VProj, q);
      add_quantized(out, p + ".self_attn.o_proj", qwen::Projection::OProj, q);
      add(out, p + ".self_attn.q_norm.weight", qwen::Projection::QNorm, qwen::Artifact::Weight);
      add(out, p + ".self_attn.k_norm.weight", qwen::Projection::KNorm, qwen::Artifact::Weight);
    } else {
      add_quantized(out, p + ".linear_attn.in_proj_qkv", qwen::Projection::InQkv, q);
      add_quantized(out, p + ".linear_attn.in_proj_z", qwen::Projection::InZ, q);
      add_quantized(out, p + ".linear_attn.out_proj", qwen::Projection::OutProj, q);
      add(out, p + ".linear_attn.in_proj_a.weight", qwen::Projection::InA, qwen::Artifact::Weight);
      add(out, p + ".linear_attn.in_proj_b.weight", qwen::Projection::InB, qwen::Artifact::Weight);
      add(out, p + ".linear_attn.conv1d.weight", qwen::Projection::Conv1d, qwen::Artifact::Weight);
      add(out, p + ".linear_attn.A_log", qwen::Projection::ALog, qwen::Artifact::Weight);
      add(out, p + ".linear_attn.dt_bias", qwen::Projection::DtBias, qwen::Artifact::Weight);
      add(out, p + ".linear_attn.norm.weight", qwen::Projection::None, qwen::Artifact::Weight);
    }
  }
  add(out, "model.language_model.embed_tokens.weight", qwen::Projection::None, qwen::Artifact::Weight);
  add_quantized(out, "lm_head", qwen::Projection::LmHead, q);

  // Experts on two layers only; the planner checks the other layers have dense tensors.
  for (int l : {0, 3}) {
    const std::string p = "model.language_model.layers." + std::to_string(l);
    for (int e = 0; e < qwen::EXPERTS; ++e) {
      const std::string b = p + ".mlp.experts." + std::to_string(e);
      add_quantized(out, b + ".gate_proj", qwen::Projection::GateProj, q);
      add_quantized(out, b + ".up_proj", qwen::Projection::UpProj, q);
      add_quantized(out, b + ".down_proj", qwen::Projection::DownProj, q);
    }
  }

  add(out, "mtp.fc.weight", qwen::Projection::None, qwen::Artifact::Weight);
  add(out, "mtp.pre_fc_norm_embedding.weight", qwen::Projection::None, qwen::Artifact::Weight);
  add(out, "mtp.pre_fc_norm_hidden.weight", qwen::Projection::None, qwen::Artifact::Weight);
  add(out, "mtp.norm.weight", qwen::Projection::None, qwen::Artifact::Weight);
  add(out, "mtp.layers.0.input_layernorm.weight", qwen::Projection::None, qwen::Artifact::Weight);
  add(out, "mtp.layers.0.self_attn.q_proj.weight", qwen::Projection::QProj, qwen::Artifact::Weight);
  if (with_mtp_experts) {
    if (ornith) {
      for (int e = 0; e < qwen::EXPERTS; ++e) {
        const std::string b = "mtp.layers.0.mlp.experts." + std::to_string(e);
        add_quantized(out, b + ".gate_proj", qwen::Projection::GateProj, false);
        add_quantized(out, b + ".up_proj", qwen::Projection::UpProj, false);
        add_quantized(out, b + ".down_proj", qwen::Projection::DownProj, false);
      }
    } else {
      add(out, "mtp.layers.0.mlp.experts.gate_up_proj", qwen::Projection::GateUpProj, qwen::Artifact::Weight);
      add(out, "mtp.layers.0.mlp.experts.down_proj", qwen::Projection::DownProj, qwen::Artifact::Weight);
    }
  }
  return out;
}

const qwen::LayerPlan& layer(const qwen::PlacementPlan& plan, int l) {
  CHECK(l >= 0 && l < int(plan.layers.size()));
  return plan.layers[std::size_t(l)];
}

// ---------------------------------------------------------------- tensor-parallel fixture and checks
//
// The synthetic checkpoint above carries byte counts only, which is all the expert-parallel layout needs. The
// tensor-parallel rules read the stored shape and the byte count, so this fixture gives the same inventory this
// pack's real snapshot has (safetensors order, packed NVFP4 weights as one stored byte per two values), scaled
// down to descriptors only — no bytes are allocated.

void shape_for(const qwen::TensorName& key, std::vector<std::uint64_t>* shape, std::uint64_t* bytes) {
  using qwen::Artifact;
  using qwen::Projection;
  using qwen::Role;
  auto set = [&](std::uint64_t r, std::uint64_t c, std::uint64_t element) {
    shape->assign({r, c});
    *bytes = r * c * element;
  };
  if (key.artifact == Artifact::WeightScale2 || key.artifact == Artifact::InputScale ||
      (key.artifact == Artifact::WeightScale && key.projection != Projection::GateProj &&
       key.projection != Projection::UpProj && key.projection != Projection::DownProj &&
       key.projection != Projection::GateUpProj && key.projection != Projection::LmHead)) {
    shape->clear();  // a per-tensor scale: one F32, a 0-D tensor
    *bytes = 4;
    return;
  }
  switch (key.projection) {
    case Projection::GateProj:
    case Projection::UpProj:
      if (key.artifact == Artifact::WeightScale) {
        set(512, 128, 1);
      } else {
        set(512, 1024, 1);  // NVFP4: two values per stored byte
      }
      return;
    case Projection::DownProj:
      if (key.artifact == Artifact::WeightScale) {
        set(2048, 32, 1);
      } else if (key.role == Role::Expert) {
        set(2048, 256, 1);
      } else {
        set(2048, 512, 2);  // the MTP shared expert is BF16 in this export
      }
      return;
    case Projection::GateUpProj:
      set(256 * 1024, 2048, 2);  // MTP packed experts: every expert's gate and up rows in one tensor
      return;
    case Projection::InQkv:
    case Projection::QProj:
      set(8192, 2048, 1);
      return;
    case Projection::InZ:
      set(4096, 2048, 1);
      return;
    case Projection::OutProj:
    case Projection::OProj:
      set(2048, 4096, 1);
      return;
    case Projection::KProj:
    case Projection::VProj:
      set(512, 2048, 1);
      return;
    case Projection::Router:
      set(256, 2048, 2);
      return;
    case Projection::SharedGate:
      set(1, 2048, 2);
      return;
    case Projection::InA:
    case Projection::InB:
      set(32, 2048, 2);
      return;
    case Projection::LmHead:
      if (key.artifact == Artifact::WeightScale) {
        set(248320, 128, 1);
      } else {
        set(248320, 1024, 1);
      }
      return;
    case Projection::ALog:
    case Projection::DtBias:
      *shape = {32};
      *bytes = 64;
      return;
    case Projection::QNorm:
    case Projection::KNorm:
      *shape = {256};
      *bytes = 512;
      return;
    case Projection::Conv1d:
      *shape = {8192, 1, 4};
      *bytes = 8192 * 4 * 2;
      return;
    case Projection::None:
      break;
  }
  if (key.role == Role::Embedding) {
    set(248320, 2048, 2);
    return;
  }
  if (key.role == Role::Mtp) {
    set(2048, 4096, 2);  // fc and pre_fc projections
    return;
  }
  // A 1-D norm row (input/post attention, the GDN gated norm, the final norm) is 2048 or 4096 wide.
  *shape = {2048};
  *bytes = 4096;
}

std::vector<qwen::TensorSize> tp_checkpoint() {
  std::vector<qwen::TensorSize> out = checkpoint(false);
  for (qwen::TensorSize& tensor : out) {
    const auto key = qwen::parse_tensor_name(tensor.name);
    CHECK(key.has_value());
    // A norm row is 1-D whatever its layer type; the fixture keys it off the name so the projection table below
    // only has to know the matmuls.
    if (tensor.name.find("norm") != std::string::npos && tensor.name.find("proj") == std::string::npos) {
      tensor.shape = {2048};
      tensor.bytes = 4096;
      continue;
    }
    std::vector<std::uint64_t> shape;
    std::uint64_t bytes = 0;
    shape_for(*key, &shape, &bytes);
    tensor.shape = std::move(shape);
    tensor.bytes = bytes;
  }
  return out;
}

const qwen::TensorSlot* find(const qwen::PlacementPlan& plan, const std::string& name) {
  for (const auto& slot : plan.model) {
    if (slot.source == name) return &slot;
  }
  for (const auto& lp : plan.layers) {
    for (const auto& slot : lp.dense) {
      if (slot.source == name) return &slot;
    }
    for (const auto& slot : lp.experts.slots) {
      if (slot.source == name) return &slot;
    }
  }
  return nullptr;
}

// One mode's plan checked against the same three questions: does every matmul tensor split on the promised
// axis, is the rest whole, and does the arena cover every tensor with nothing unaccounted for.
int tensor_parallel_case(qwen::PlacementMode mode) {
  std::vector<qwen::TensorSize> tensors = tp_checkpoint();
  std::string error;
  const auto plan = qwen::plan_placement(tensors, &error, mode);
  if (!plan) std::fprintf(stderr, "tp plan failed: %s\n", error.c_str());
  CHECK(plan.has_value());
  CHECK(plan->mode == mode);
  // The mixed layout is two axes: every dense plane on the input axis and the routed experts on the output one.
  const bool input = mode != qwen::PlacementMode::TensorParallelOutput;
  const bool expert_input = mode != qwen::PlacementMode::TensorParallelOutput &&
                            mode != qwen::PlacementMode::TensorParallelMixed;

  // Matmul weights: half each way, the span's range recorded, and a partial only on the input axis.
  const qwen::TensorSlot* qkv = find(*plan, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
  CHECK(qkv != nullptr);
  CHECK(qkv->split.axis == (input ? qwen::SplitAxis::Input : qwen::SplitAxis::Output));
  CHECK(qkv->split.partial == input);
  CHECK(qkv->split.bytes[0] == qkv->split.bytes[1]);
  CHECK(qkv->split.bytes[0] + qkv->split.bytes[1] == 8192ull * 2048ull);
  CHECK(qkv->split.begin[0] == 0);
  if (input) {
    CHECK(qkv->split.extent == 2048);
    CHECK(qkv->split.count[0] == 1024 && qkv->split.count[1] == 1024);
    CHECK(qkv->split.dims[0] == 8192 && qkv->split.dims[1] == 2048);
  } else {
    CHECK(qkv->split.extent == 8192);
    CHECK(qkv->split.count[0] == 4096 && qkv->split.count[1] == 4096);
  }

  // The two cards' planes are where the plan says, and a consumer reads its range and its reduce off span_layout.
  qwen::SpanLayout l0 = qwen::span_layout(qkv->split, 0);
  qwen::SpanLayout l1 = qwen::span_layout(qkv->split, 1);
  CHECK(l0.split());
  CHECK(l0.begin == 0 && l1.begin == qkv->split.begin[1]);
  if (input) {
    CHECK(l0.rows == 8192 && l0.cols == 1024 && l1.cols == 1024);
  } else {
    CHECK(l0.rows == 4096 && l0.cols == 2048);
  }
  CHECK(l0.partial == input && l1.partial == input);
  CHECK(l0.count + l1.count == l0.total);

  // An expert's NVFP4 weight and its block scales follow the same axis, so a kernel's column range lines up with
  // its scale range: 512 stored weight bytes and 64 stored scale bytes per row are half of 1024 and 128.
  const qwen::LayerPlan& l0plan = layer(*plan, 0);
  const qwen::TensorSlot* gate = nullptr;
  const qwen::TensorSlot* gate_scale = nullptr;
  for (const auto& slot : l0plan.experts.slots) {
    if (slot.projection == qwen::Projection::GateProj && slot.artifact == qwen::Artifact::Weight) gate = &slot;
    if (slot.projection == qwen::Projection::GateProj && slot.artifact == qwen::Artifact::WeightScale) {
      gate_scale = &slot;
    }
  }
  CHECK(gate != nullptr && gate_scale != nullptr);
  CHECK(gate->split.axis == (expert_input ? qwen::SplitAxis::Input : qwen::SplitAxis::Output));
  CHECK(gate_scale->split.axis == gate->split.axis);
  // The NVFP4 weight stores two values per byte and the block scale one per 16 values, so a span's column range
  // is eight stored weight columns per stored scale column.
  if (expert_input) {
    CHECK(qwen::span_layout(gate->split, 1).cols == qwen::span_layout(gate_scale->split, 1).cols * 8);
  }

  // Whole on both spans: the router (both cards must pick the same experts), the vocabulary, the norms, the 1-D
  // GDN parameters, the depthwise conv, and a tensor too small to pay for a collective.
  for (const char* name : {"model.language_model.layers.0.mlp.gate.weight",
                           "model.language_model.embed_tokens.weight", "lm_head.weight", "lm_head.weight_scale",
                           "model.language_model.layers.0.input_layernorm.weight",
                           "model.language_model.layers.0.linear_attn.conv1d.weight",
                           "model.language_model.layers.0.linear_attn.in_proj_a.weight",
                           "model.language_model.layers.0.linear_attn.A_log",
                           "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale"}) {
    const qwen::TensorSlot* slot = find(*plan, name);
    CHECK(slot != nullptr);
    CHECK(slot->split.axis == qwen::SplitAxis::Replicated);
    CHECK(slot->split.bytes[0] == slot->split.bytes[1]);
    CHECK(qwen::span_layout(slot->split, 0).rows == qwen::span_layout(slot->split, 1).rows);
  }
  // The vocabulary rule is a decision, not an oversight: the head is 248,320 outputs wide, so an input split
  // would reduce 1 MB per token.
  CHECK(find(*plan, "lm_head.weight")->split.bytes[0] == 248320ull * 1024ull);

  // No gaps: both arenas rebuilt from the slots alone match the plan's totals exactly. The only slack is the
  // 256-byte plane alignment, and the rebuild applies it the same way, so these are equalities, not bounds.
  auto align256 = [](std::uint64_t v) { return (v + 255) / 256 * 256; };
  for (int d = 0; d < 2; ++d) {
    std::uint64_t cursor = 0;
    for (const auto& slot : plan->model) cursor = align256(cursor) + slot.split.bytes[std::size_t(d)];
    CHECK(cursor == plan->model_bytes_span[d]);
    for (const auto& lp : plan->layers) {
      const std::uint64_t area = align256(cursor);
      cursor = area;
      for (const auto& slot : lp.dense) cursor = align256(cursor) + slot.split.bytes[std::size_t(d)];
      CHECK(cursor - area == lp.dense_bytes_span[d]);
      if (!lp.has_experts) continue;
      std::uint64_t stride = 0;
      for (const auto& slot : lp.experts.slots) stride = align256(stride) + slot.split.bytes[std::size_t(d)];
      // The planner aligns the pitch to 16 after the last slot (kernels walk base + e * stride with
      // 16-byte loads, and a 4-byte scale artifact leaves the sum short); the rebuild applies the same rule.
      stride = (stride + 15) / 16 * 16;
      CHECK(stride == lp.experts.stride_span[d]);
      CHECK(lp.experts.bytes_span[d] == stride * std::uint64_t(qwen::EXPERTS) ||
            lp.experts.bytes_span[d] == stride);
      cursor = align256(cursor) + lp.experts.bytes_span[d];
    }
    CHECK(cursor == plan->total_bytes_span[d]);
  }
  const std::uint64_t even = plan->total_bytes_span[0] > plan->total_bytes_span[1]
                                 ? plan->total_bytes_span[0] - plan->total_bytes_span[1]
                                 : plan->total_bytes_span[1] - plan->total_bytes_span[0];
  CHECK(even <= 64ull << 20);  // the two arenas are even by construction

  // Every expert block holds all EXPERTS experts' planes on each span, so a span reads its own bytes for any of
  // them: one expert's stride on a span is half the whole-tensor stride, plus the plane alignment inside it.
  const qwen::LayerPlan& with_experts = layer(*plan, 0);
  const std::uint64_t half_stride = with_experts.experts.stride / 2;
  CHECK(with_experts.experts.stride_span[0] >= half_stride);
  CHECK(with_experts.experts.stride_span[0] - half_stride <= with_experts.experts.slots.size() * 256);
  CHECK(with_experts.experts.stride_span[1] >= half_stride);
  CHECK(with_experts.experts.bytes_span[0] == with_experts.experts.stride_span[0] * std::uint64_t(qwen::EXPERTS));
  return 0;
}

// The rules must come from the inventory, not from this pack's numbers: a checkpoint with other dims plans the
// same way, and a matmul tensor under the collective's break-even stays whole.
int other_shapes_case() {
  std::vector<qwen::TensorSize> tensors = tp_checkpoint();
  for (qwen::TensorSize& tensor : tensors) {
    const auto key = qwen::parse_tensor_name(tensor.name);
    CHECK(key.has_value());
    if (key->projection == qwen::Projection::InQkv && key->artifact == qwen::Artifact::Weight) {
      tensor.shape = {6144, 3072};
      tensor.bytes = 6144ull * 3072ull;
    }
    if (key->projection == qwen::Projection::InZ && key->artifact == qwen::Artifact::Weight) {
      tensor.shape = {3072, 3072};
      tensor.bytes = 3072ull * 3072ull;
    }
    if (key->projection == qwen::Projection::InA && key->artifact == qwen::Artifact::Weight) {
      tensor.shape = {24, 3072};
      tensor.bytes = 24ull * 3072ull * 2;
    }
    if (key->projection == qwen::Projection::KProj && key->artifact == qwen::Artifact::Weight) {
      tensor.shape = {384, 3072};
      tensor.bytes = 384ull * 3072ull;
    }
  }
  std::string error;
  const auto plan = qwen::plan_placement(tensors, &error, qwen::PlacementMode::TensorParallelInput);
  CHECK(plan.has_value());
  const qwen::TensorSlot* qkv = find(*plan, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
  CHECK(qkv->split.axis == qwen::SplitAxis::Input);
  CHECK(qkv->split.extent == 3072 && qkv->split.count[0] == 1536);
  CHECK(qkv->split.dims[0] == 6144);
  // 24 rows of 3072 is 147,456 bytes: under the collective's break-even, so it stays whole even though the shape
  // would split.
  const qwen::TensorSlot* in_a = find(*plan, "model.language_model.layers.0.linear_attn.in_proj_a.weight");
  CHECK(in_a->split.axis == qwen::SplitAxis::Replicated);
  // A 384-row projection is over the break-even and splits like any other.
  const qwen::TensorSlot* k = find(*plan, "model.language_model.layers.11.self_attn.k_proj.weight");
  CHECK(k == nullptr || k->split.axis == qwen::SplitAxis::Input);
  return 0;
}

int mode_parse_case() {
  CHECK(qwen::parse_placement_mode("") == qwen::PlacementMode::ExpertParallel);
  CHECK(qwen::parse_placement_mode("ep") == qwen::PlacementMode::ExpertParallel);
  CHECK(qwen::parse_placement_mode("tp") == qwen::PlacementMode::TensorParallelMixed);
  CHECK(qwen::parse_placement_mode("tp-in") == qwen::PlacementMode::TensorParallelInput);
  CHECK(qwen::parse_placement_mode("layer") == qwen::PlacementMode::LayerParallel);
  CHECK(qwen::parse_placement_mode("tp-output") == qwen::PlacementMode::TensorParallelOutput);
  CHECK(!qwen::parse_placement_mode("tensor").has_value());
  CHECK(!qwen::parse_placement_mode("Ep").has_value());
  return 0;
}

int replicated_layout_case() {
  qwen::TensorSplit split;
  split.dims[0] = 2048;
  split.dims[1] = 2048;
  split.extent = 2048;
  split.count[0] = split.count[1] = 2048;
  split.bytes[0] = split.bytes[1] = 2048 * 4;
  const qwen::SpanLayout layout = qwen::span_layout(split, 1);
  CHECK(!layout.split());
  CHECK(layout.rows == 2048 && layout.cols == 2048);
  CHECK(!layout.partial);
  return 0;
}

int nvidia_case() {
  std::vector<qwen::TensorSize> tensors = checkpoint(false);
  std::string error;
  const auto plan = qwen::plan_placement(tensors, &error);
  if (!plan) std::fprintf(stderr, "nvidia plan failed: %s\n", error.c_str());
  CHECK(plan.has_value());
  CHECK(plan->dialect == qwen::Dialect::Nvidia);
  CHECK(plan->layers.size() == std::size_t(qwen::LAYERS + qwen::MTP_LAYERS));

  const qwen::LayerPlan& l0 = layer(*plan, 0);
  CHECK(l0.has_experts);
  // Four artifacts per projection, each 1000/64/4/4 bytes: stride 3216.
  CHECK(l0.experts.stride == 3216);
  CHECK(l0.experts.bytes == 3216 * std::uint64_t(qwen::EXPERTS));
  CHECK(l0.experts.slots.size() == 12);
  CHECK(l0.experts.slots[0].projection == qwen::Projection::GateProj);
  CHECK(l0.experts.slots[0].artifact == qwen::Artifact::Weight);
  CHECK(l0.experts.slots[0].offset == 0);
  CHECK(l0.experts.slots[1].artifact == qwen::Artifact::WeightScale);
  CHECK(l0.experts.slots[1].offset == 1000);
  CHECK(l0.experts.slots[3].artifact == qwen::Artifact::InputScale);
  CHECK(l0.experts.slots[3].offset == 1068);
  CHECK(l0.experts.slots[4].projection == qwen::Projection::UpProj);
  CHECK(l0.experts.slots[4].offset == 1072);
  CHECK(l0.experts.slots[11].offset == 3212);

  // Dense layers carry no expert block.
  CHECK(!layer(*plan, 1).has_experts);
  CHECK(layer(*plan, 1).dense_bytes > 0);
  CHECK(!layer(*plan, 3).dense.empty());

  // Packed MTP experts: one block, no per-expert multiplication.
  const qwen::LayerPlan& mtp = layer(*plan, qwen::LAYERS);
  CHECK(mtp.has_experts);
  CHECK(mtp.experts.slots.size() == 2);
  // 3000 rounded up to the 16-byte expert pitch every kernel's vector loads need.
  CHECK(mtp.experts.stride == 3008);
  CHECK(mtp.experts.bytes == 3008);

  CHECK(!plan->model.empty());
  CHECK(plan->total_bytes > 0);
  return 0;
}

int ornith_case() {
  std::vector<qwen::TensorSize> tensors = checkpoint(true);
  std::string error;
  const auto plan = qwen::plan_placement(tensors, &error);
  if (!plan) std::fprintf(stderr, "ornith plan failed: %s\n", error.c_str());
  CHECK(plan.has_value());
  CHECK(plan->dialect == qwen::Dialect::Ornith);
  const qwen::LayerPlan& l0 = layer(*plan, 0);
  // Three artifacts per projection: 1000 + 64 + 4.
  CHECK(l0.experts.stride == 3216);  // 3204 rounded to the 16-byte expert pitch
  CHECK(l0.experts.slots.size() == 9);
  CHECK(layer(*plan, qwen::LAYERS).experts.bytes == 3216 * std::uint64_t(qwen::EXPERTS));
  return 0;
}

int error_cases() {
  // A missing artifact on one expert must be caught, not silently mixed into the stride.
  {
    std::vector<qwen::TensorSize> tensors = checkpoint(false);
    for (auto it = tensors.begin(); it != tensors.end(); ++it) {
      if (it->name == "model.language_model.layers.0.mlp.experts.17.down_proj.input_scale") {
        tensors.erase(it);
        break;
      }
    }
    std::string error;
    const auto plan = qwen::plan_placement(tensors, &error);
    CHECK(!plan.has_value());
    CHECK(error.find("expert 17") != std::string::npos);
  }
  // A size that differs between experts must be caught.
  {
    std::vector<qwen::TensorSize> tensors = checkpoint(false);
    for (auto& t : tensors) {
      if (t.name == "model.language_model.layers.0.mlp.experts.5.gate_proj.weight") t.bytes += 1;
    }
    std::string error;
    const auto plan = qwen::plan_placement(tensors, &error);
    CHECK(!plan.has_value());
    CHECK(error.find("size differs") != std::string::npos);
  }
  // Duplicates and unknown names are rejected.
  {
    std::vector<qwen::TensorSize> tensors = checkpoint(false);
    tensors.push_back(tensors.front());
    std::string error;
    CHECK(!qwen::plan_placement(tensors, &error).has_value());
    CHECK(error.find("duplicate") != std::string::npos);
  }
  {
    std::vector<qwen::TensorSize> tensors = checkpoint(false);
    tensors.push_back({"model.language_model.layers.0.mlp.experts.0.bogus.weight", 4});
    std::string error;
    CHECK(!qwen::plan_placement(tensors, &error).has_value());
    CHECK(error.find("unknown") != std::string::npos);
  }
  return 0;
}

}  // namespace

int main() {
  nvidia_case();
  ornith_case();
  error_cases();
  tensor_parallel_case(qwen::PlacementMode::TensorParallelInput);
  tensor_parallel_case(qwen::PlacementMode::TensorParallelOutput);
  tensor_parallel_case(qwen::PlacementMode::TensorParallelMixed);
  other_shapes_case();
  mode_parse_case();
  replicated_layout_case();
  std::printf("qwen35moe placement: ok\n");
  return 0;
}
