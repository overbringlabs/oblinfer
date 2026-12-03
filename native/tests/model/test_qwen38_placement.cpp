// Placement planner for the Qwen3.5/3.8 dense-hybrid 27B: the tensor-parallel two-span arena from
// the inventory's sizes, with the Phase 0 deriver (name, shape dimensions and the repository's
// quantization layout) standing in for the safetensors headers until the checkpoint is on disk.
// The two spans' byte totals must be equal; the plan also reports the per-span GDN state, the
// reduction count (one cross-card sum per token each) and the fit table.
//
// With one argument the test checks a file of real tensor names, one per line: derive, plan and
// print the table (`model_qwen38_placement <names.txt>`). Host only: no GPU, no model files.
#include "arch/qwen38/model/placement.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace qwen = oblinfer::arch::qwen38;

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);   \
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)

namespace {

std::vector<std::string> trunk_layer(int l, bool nvfp4_gdn) {
  std::vector<std::string> out;
  const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
  auto add = [&](std::string name) { out.push_back(std::move(name)); };
  add(p + "input_layernorm.weight");
  add(p + "post_attention_layernorm.weight");
  if (l % 4 != 3) {
    for (const char* proj : {"in_proj_qkv", "in_proj_z", "out_proj"}) {
      const std::string base = p + "linear_attn." + proj;
      add(base + ".weight");
      add(base + ".weight_scale");
      if (nvfp4_gdn) add(base + ".weight_scale_2");
      add(base + ".input_scale");
    }
    add(p + "linear_attn.in_proj_a.weight");
    add(p + "linear_attn.in_proj_b.weight");
    add(p + "linear_attn.conv1d.weight");
    add(p + "linear_attn.A_log");
    add(p + "linear_attn.dt_bias");
    add(p + "linear_attn.norm.weight");
  } else {
    for (const char* proj : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
      const std::string base = p + "self_attn." + proj;
      add(base + ".weight");
      add(base + ".weight_scale");
      add(base + ".input_scale");
    }
    add(p + "self_attn.q_norm.weight");
    add(p + "self_attn.k_norm.weight");
  }
  for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
    const std::string base = p + "mlp." + proj;
    add(base + ".weight");
    add(base + ".weight_scale");
    add(base + ".weight_scale_2");
    add(base + ".input_scale");
  }
  return out;
}

// `grafted`: the QAD MTP block (no fc, no glue). `nvfp4_gdn`: the QAD GDN projections, where the
// first 38 linear layers in index order store NVFP4.
std::vector<std::string> names(bool grafted, bool nvfp4_gdn) {
  std::vector<std::string> out;
  auto add = [&](std::string name) { out.push_back(std::move(name)); };
  add("model.language_model.embed_tokens.weight");
  for (int l = 0; l < qwen::Qwen38Shape::LAYERS; ++l) {
    bool nvfp4 = false;
    if (nvfp4_gdn) {
      int linear = 0;
      for (int k = 0; k <= l; ++k) {
        if (k % 4 != 3) ++linear;
      }
      nvfp4 = l % 4 != 3 && linear <= 38;
    }
    for (const std::string& name : trunk_layer(l, nvfp4)) out.push_back(std::move(name));
  }
  add("model.language_model.norm.weight");
  for (const char* a : {"weight", "weight_scale", "weight_scale_2", "input_scale"}) {
    add(std::string("lm_head.") + a);
  }
  add("model.visual.blocks.0.attn.qkv.weight");
  add("model.visual.merger.norm.weight");
  add("mtp.layers.0.input_layernorm.weight");
  add("mtp.layers.0.post_attention_layernorm.weight");
  for (const char* proj : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
    add(std::string("mtp.layers.0.self_attn.") + proj + ".weight");
  }
  add("mtp.layers.0.self_attn.q_norm.weight");
  add("mtp.layers.0.self_attn.k_norm.weight");
  for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
    add(std::string("mtp.layers.0.mlp.") + proj + ".weight");
  }
  if (!grafted) {
    add("mtp.fc.weight");
    add("mtp.norm.weight");
    add("mtp.pre_fc_norm_embedding.weight");
    add("mtp.pre_fc_norm_hidden.weight");
  }
  return out;
}

double gb(std::uint64_t bytes) { return bytes / 1073741824.0; }

int check_inventory(const std::vector<std::string>& all, bool report) {
  std::string error;
  const auto sizes = qwen::derived_tensor_sizes(all, &error);
  if (!sizes) {
    std::fprintf(stderr, "derive: %s\n", error.c_str());
    return 1;
  }
  std::vector<std::string> names;
  for (const auto& ts : *sizes) names.push_back(ts.name);
  std::optional<qwen::PlacementPlan> plan = qwen::plan_placement(
      std::span<const qwen::TensorSize>(sizes->data(), sizes->size()), &error);
  if (!plan) {
    std::fprintf(stderr, "plan: %s\n", error.c_str());
    return 1;
  }
  CHECK(plan->total_bytes_span[0] == plan->total_bytes_span[1]);
  if (report) {
    std::printf("%zu names, %zu vision skipped, %zu reductions per token\n", all.size(),
                plan->skipped_vision, plan->reductions);
    std::printf("weights per span %7.3f GB | whole %7.3f GB\n", gb(plan->total_bytes_span[0]),
                gb(plan->total_bytes));
    std::printf("model area per span %5.3f GB | gdn state per span %5.3f GB\n",
                gb(plan->model_bytes_span[0]), gb(plan->gdn_state_bytes_span[0]));
  }
  return 0;
}

}  // namespace

int check_names_file(const char* path) {
  std::FILE* f = std::fopen(path, "r");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path);
    return 2;
  }
  std::vector<std::string> all;
  char line[512];
  while (std::fgets(line, sizeof(line), f)) {
    std::string name(line);
    while (!name.empty() && (name.back() == '\n' || name.back() == '\r')) name.pop_back();
    if (!name.empty()) all.push_back(std::move(name));
  }
  std::fclose(f);
  return check_inventory(all, true);
}

int main(int argc, char** argv) {
  if (argc > 1) return check_names_file(argv[1]);

  for (const bool grafted : {false, true}) {
    const std::vector<std::string> all = names(grafted, grafted);
    std::string error;
    const auto sizes = qwen::derived_tensor_sizes(all, &error);
    CHECK(sizes.has_value());
    std::optional<qwen::PlacementPlan> plan = qwen::plan_placement(
        std::span<const qwen::TensorSize>(sizes->data(), sizes->size()), &error);
    CHECK(plan.has_value());
    // The split is exactly half everywhere and the rest replicates: the spans are equal by
    // construction, and the plan checks it anyway.
    CHECK(plan->total_bytes_span[0] == plan->total_bytes_span[1]);
    CHECK(plan->model_bytes_span[0] == plan->model_bytes_span[1]);
    CHECK(plan->gdn_state_bytes_span[0] == plan->gdn_state_bytes_span[1]);
    // One cross-card sum per Input-split matmul: GDN in_qkv/in_z/out_proj on 48 linear layers (144),
    // full-attn o_proj on 16 trunk layers + MTP (17; q/k/v are Output head-split), down_proj on 64
    // layers + MTP (65), and mtp.fc on native (+1) => 226 grafted / 227 native.
    CHECK(plan->reductions == (grafted ? 226 : 227));
    CHECK(plan->skipped_vision == 2);
    // Per-layer slot counts: a linear layer carries 29 tensors (FP8 GDN projections) or 32
    // (NVFP4), a full layer 28, the MTP block 11 grafted / 15 native.
    for (const qwen::LayerPlan& lp : plan->layers) {
      int want;
      if (lp.layer == qwen::Qwen38Shape::LAYERS) {
        // The grafted MTP block is the 11-tensor layer alone; the native block adds the four
        // glue tensors (fc, norm, the two pre_fc norms), all placed in the same arena layer.
        want = grafted ? 11 : 15;
      } else if (lp.layer % 4 == 3) {
        want = 28;
      } else if (grafted) {
        int linear = 0;
        for (int k = 0; k <= lp.layer; ++k) {
          if (k % 4 != 3) ++linear;
        }
        want = linear <= 38 ? 32 : 29;  // the first 38 linear layers in index order are NVFP4
      } else {
        want = 29;
      }
      CHECK(static_cast<int>(lp.slots.size()) == want);
    }
    // The model area is replicated: embedding whole on both spans, lm_head split on the vocab.
    std::uint64_t embed = 0, head = 0;
    for (const qwen::TensorSlot& slot : plan->model) {
      if (slot.parsed.projection == qwen::Projection::EmbedTokens) embed = slot.bytes;
      if (slot.parsed.projection == qwen::Projection::LmHead && slot.parsed.artifact == qwen::Artifact::Weight) {
        head = slot.bytes;
      }
    }
    // embed_tokens is plain bf16 (2 bytes per value), lm_head NVFP4 (two values per byte).
    CHECK(embed == static_cast<std::uint64_t>(qwen::VOCAB) * qwen::Qwen38Shape::HIDDEN * 2);
    CHECK(head == static_cast<std::uint64_t>(qwen::VOCAB) * qwen::Qwen38Shape::HIDDEN / 2);
  }

  // GDN head split (QWEN38_GDN_SPLIT, plans/20261202_gdn-head-split.md): InQkv/Conv1d go to
  // OutputHead (plane-run row halves gathered contiguous at upload), InZ/InA/InB/ALog/DtBias to
  // Output (contiguous row halves at the head-halved planes), OutProj KEEPS its Input split (the
  // column half is exactly the card's v-head block), and GdnNorm stays REPLICATED — the weight is
  // one shared [v_dim] vector (kernels/gdn/gates.h), an Output split would halve the 128 values.
  // Reductions drop by the two GDN members of every linear layer (96); spans stay equal per plane.
  for (const bool grafted : {false, true}) {
    const std::vector<std::string> all = names(grafted, grafted);
    std::string error;
    const auto sizes = qwen::derived_tensor_sizes(all, &error);
    CHECK(sizes.has_value());
    const auto plan = qwen::plan_placement(
        std::span<const qwen::TensorSize>(sizes->data(), sizes->size()), &error, true);
    CHECK(plan.has_value());
    CHECK(plan->total_bytes_span[0] == plan->total_bytes_span[1]);
    CHECK(plan->reductions == (grafted ? 226 - 96 : 227 - 96));
    for (const qwen::LayerPlan& lp : plan->layers) {
      auto axis = [&lp](qwen::Projection pr) {
        for (const qwen::TensorSlot& s : lp.slots)
          if (s.parsed.projection == pr && s.parsed.artifact == qwen::Artifact::Weight) return s.axis;
        std::fprintf(stderr, "placement(%d): projection slot missing\n", int(pr));
        std::exit(1);
      };
      if (lp.layer % 4 == 3 || lp.layer == qwen::Qwen38Shape::LAYERS) {
        CHECK(axis(qwen::Projection::QProj) == qwen::SplitAxis::Output);
        CHECK(axis(qwen::Projection::KProj) == qwen::SplitAxis::Output);
        CHECK(axis(qwen::Projection::VProj) == qwen::SplitAxis::Output);
        CHECK(axis(qwen::Projection::OProj) == qwen::SplitAxis::Input);
        continue;
      }
      CHECK(axis(qwen::Projection::Conv1d) == qwen::SplitAxis::OutputHead);
      CHECK(axis(qwen::Projection::InZ) == qwen::SplitAxis::Output);
      CHECK(axis(qwen::Projection::InA) == qwen::SplitAxis::Output);
      CHECK(axis(qwen::Projection::InB) == qwen::SplitAxis::Output);
      CHECK(axis(qwen::Projection::ALog) == qwen::SplitAxis::Output);
      CHECK(axis(qwen::Projection::DtBias) == qwen::SplitAxis::Output);
      CHECK(axis(qwen::Projection::GdnNorm) == qwen::SplitAxis::Replicated);
      CHECK(axis(qwen::Projection::OutProj) == qwen::SplitAxis::Input);
    }
  }

  // The derived sizes are the gate's arithmetic. The text-only arena must land near the
  // checkpoint's published size minus the vision tower (NV-3.6 / DaisyRose 21.92 GB, QAD 19.90 GB
  // published, both carrying the 333-tensor tower this inventory skips), within the plain-tensor
  // dtype rule (all BF16, header-verified on DaisyRose; mtp.fc at 2x-hidden columns included).
  {
    std::string error;
    const auto native = qwen::derived_tensor_sizes(names(false, false), &error);
    CHECK(native.has_value());
    std::uint64_t whole = 0;
    for (const qwen::TensorSize& ts : *native) whole += ts.bytes;
    const double gb = whole / 1073741824.0;
    CHECK(gb > 18.5 && gb < 21.0);
    // The arena's per-span requirement: split halves plus whole replicated planes (the embedding is
    // the bulk of it), so it exceeds the naive half of the whole.
    const auto nplan = qwen::plan_placement(
        std::span<const qwen::TensorSize>(native->data(), native->size()), &error);
    CHECK(nplan.has_value());
    CHECK(nplan->total_bytes_span[0] > whole / 2);
    std::printf("qwen38 placement: %7.3f GB whole, %7.3f GB per span, %llu reductions\n", gb,
                nplan->total_bytes_span[0] / 1073741824.0,
                static_cast<unsigned long long>(nplan->reductions));
    const auto grafted = qwen::derived_tensor_sizes(names(true, true), &error);
    CHECK(grafted.has_value());
    std::uint64_t whole_q = 0;
    for (const qwen::TensorSize& ts : *grafted) whole_q += ts.bytes;
    const double gb_q = whole_q / 1073741824.0;
    CHECK(gb_q > 16.0 && gb_q < 19.0);
    std::printf("qwen38 placement: %7.3f GB whole (grafted inventory)\n", gb_q);
  }

  return 0;
}
