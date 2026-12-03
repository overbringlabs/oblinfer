// The Qwen3.5/3.8 dense-hybrid tensor-name classifier against the three published 27B export
// dialects: nvidia/Qwen3.6-27B-NVFP4 and RadixArk/DaisyRose-27B-NVFP4 (2,194 tensors each, native
// MTP, FP8 attention and GDN projections, NVFP4 dense MLP and head) and nvidia/Qwen3.8-27B-NVFP4-QAD
// (2,304 tensors, grafted MTP, the three GDN projections split 38 NVFP4 / 10 FP8 layer to layer).
// Both differences are checkpoint properties the loader reads off the artifacts and the MTP variant,
// never name-grammar differences, so all three inventories map onto the same typed keys. Host only:
// no GPU, no model files.
//
// With one argument the test checks a file of real tensor names, one per line: every line must
// classify. This is how a new export is checked against the pack before anyone downloads its
// weights (`model_qwen38_names <names.txt>`).
#include "arch/qwen38/model/tensor_names.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace qwen = oblinfer::arch::qwen38;

#define CHECK(cond)                                                                          \
  do {                                                                                       \
    if (!(cond)) {                                                                           \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);          \
      std::exit(1);                                                                          \
    }                                                                                        \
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

// The QAD export splits in_proj_qkv/in_proj_z/out_proj 38 NVFP4 / 10 FP8 layer to layer; the first
// 38 linear layers in index order are NVFP4 here. The exact layer set is a checkpoint property the
// classifier reads off the artifacts per tensor, so any 38 of the 48 stand in for it.
const std::set<int>& nvfp4_linear_layers() {
  static const std::set<int> layers = [] {
    std::set<int> out;
    for (int l = 0; l < qwen::Qwen38Shape::LAYERS && out.size() < 38; ++l) {
      if (l % 4 != 3) out.insert(l);
    }
    return out;
  }();
  return layers;
}

// `grafted`: the QAD MTP block (no fc, no glue) instead of the native 15-tensor head.
// `nvfp4_gdn`: the QAD GDN projections, where most of the layers store NVFP4.
std::vector<std::string> names(bool grafted, bool nvfp4_gdn) {
  std::vector<std::string> out;
  auto add = [&](std::string name) { out.push_back(std::move(name)); };
  add("model.language_model.embed_tokens.weight");
  for (int l = 0; l < qwen::Qwen38Shape::LAYERS; ++l) {
    const bool nvfp4 = nvfp4_gdn && nvfp4_linear_layers().count(l) == 1;
    for (const std::string& name : trunk_layer(l, nvfp4)) out.push_back(std::move(name));
  }
  add("model.language_model.norm.weight");
  for (const char* a : {"weight", "weight_scale", "weight_scale_2", "input_scale"}) {
    add(std::string("lm_head.") + a);
  }
  add("model.visual.blocks.0.attn.qkv.weight");
  add("model.visual.blocks.0.mlp.linear_fc1.bias");
  add("model.visual.merger.norm.weight");
  add("model.visual.pos_embed.weight");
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

int count_role(const std::vector<std::string>& all, qwen::Role role) {
  int n = 0;
  for (const std::string& name : all) {
    const auto parsed = qwen::parse_tensor_name(name);
    CHECK(parsed.has_value());
    if (parsed->role == role) ++n;
  }
  return n;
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

  std::set<std::string> unknown_roots;
  int rejected = 0;
  for (const std::string& name : all) {
    if (!qwen::parse_tensor_name(name)) {
      ++rejected;
      // Group by prefix so a whole missing family shows as one line.
      const std::size_t keep = name.find(".layers.");
      unknown_roots.insert(keep == std::string::npos ? name : name.substr(0, keep));
    }
  }
  const char* variant =
      qwen::detect_mtp_variant(all) == qwen::MtpVariant::Native   ? "native"
      : qwen::detect_mtp_variant(all) == qwen::MtpVariant::Grafted ? "grafted"
                                                                    : "unknown";
  std::printf("%zu names, mtp %s, %d rejected\n", all.size(), variant, rejected);
  for (const std::string& root : unknown_roots) std::printf("  unclassified family: %s\n", root.c_str());
  return rejected == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc > 1) return check_names_file(argv[1]);

  const std::vector<std::string> native = names(false, false);   // NV-3.6 / DaisyRose grammar
  const std::vector<std::string> grafted = names(true, true);    // QAD grammar

  // The synthetic sets stand in for the full inventories: the exports' exact tensor counts
  // (2,194 native, 2,304 grafted) with the 333-tensor vision tower replaced by 4 stand-ins.
  CHECK(native.size() == 2194 - 333 + 4);
  CHECK(grafted.size() == 2304 - 333 + 4);

  CHECK(qwen::detect_mtp_variant(native) == qwen::MtpVariant::Native);
  CHECK(qwen::detect_mtp_variant(grafted) == qwen::MtpVariant::Grafted);
  CHECK(qwen::detect_mtp_variant({}) == qwen::MtpVariant::Unknown);

  // Every name of both inventories classifies; the layer split lands on the shape's table.
  const int layers = qwen::Qwen38Shape::LAYERS;
  CHECK(count_role(native, qwen::Role::Vision) == 4);
  CHECK(count_role(grafted, qwen::Role::Vision) == 4);
  {
    std::set<int> full, linear;
    for (const std::string& name : native) {
      const auto parsed = qwen::parse_tensor_name(name);
      CHECK(parsed.has_value());
      if (parsed->layer < 0 || parsed->layer >= layers) continue;
      if (parsed->projection == qwen::Projection::ALog) linear.insert(parsed->layer);
      if (parsed->projection == qwen::Projection::QProj) full.insert(parsed->layer);
    }
    CHECK(linear.size() == qwen::Qwen38Shape::NUM_LINEAR_LAYERS);
    CHECK(full.size() == qwen::Qwen38Shape::NUM_FULL_LAYERS);
  }

  // The per-projection NVFP4/FP8 split is read off the artifacts: 38 of the 48 GDN layers in the
  // grafted inventory carry weight_scale_2, the 10 others do not, same projection either way.
  {
    int scale2 = 0, scale1 = 0;
    for (const std::string& name : grafted) {
      const auto parsed = qwen::parse_tensor_name(name);
      CHECK(parsed.has_value());
      if (parsed->projection != qwen::Projection::InQkv || parsed->mtp) continue;
      if (parsed->artifact == qwen::Artifact::WeightScale2) ++scale2;
      if (parsed->artifact == qwen::Artifact::WeightScale) ++scale1;
    }
    CHECK(scale2 == 38);
    CHECK(scale1 == 48);
  }

  // Model-level roles agree across variants: the same name parses to the same key either way.
  for (const char* name : {"model.language_model.embed_tokens.weight", "model.language_model.norm.weight",
                           "lm_head.weight", "lm_head.weight_scale_2",
                           "mtp.layers.0.self_attn.q_proj.weight", "mtp.layers.0.mlp.gate_proj.weight",
                           "mtp.layers.0.self_attn.k_norm.weight",
                           "model.language_model.layers.0.linear_attn.A_log",
                           "model.language_model.layers.0.linear_attn.dt_bias",
                           "model.language_model.layers.3.self_attn.q_norm.weight"}) {
    const auto a = qwen::parse_tensor_name(name);
    CHECK(a.has_value());
    if (name[0] == 'm' && name[1] == 't') {
      CHECK(a->mtp && a->layer == layers);
    }
  }

  // The MTP glue lands on its own projections, weight only.
  for (const char* name : {"mtp.fc.weight", "mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight",
                           "mtp.pre_fc_norm_hidden.weight"}) {
    const auto parsed = qwen::parse_tensor_name(name);
    CHECK(parsed.has_value());
    CHECK(parsed->mtp && parsed->layer == layers && parsed->artifact == qwen::Artifact::Weight);
  }

  // The layer kind fixes the attention family: a mixed name is rejected, as are out-of-range
  // layers, a second MTP layer, and any suffix outside the four artifacts.
  for (const char* name : {
           "model.language_model.layers.3.linear_attn.in_proj_qkv.weight",  // linear family, full layer
           "model.language_model.layers.0.self_attn.q_proj.weight",          // self_attn on a linear layer
           "model.language_model.layers.64.mlp.gate_proj.weight",            // past the last layer
           "model.language_model.layers.0.mlp.bogus_proj.weight",
           "model.language_model.layers.0.linear_attn.in_proj_a.weight_scale",
           "model.language_model.layers.0.linear_attn.in_proj_qkv.bogus",
           "model.language_model.layers.0.linear_attn.A_log.weight",
           "model.language_model.layers.0.input_layernorm.weight_scale",
           "mtp.layers.1.self_attn.q_proj.weight",
           "mtp.layers.0.bogus.weight",
           "mtp.fc.weight_scale",
           "lm_head.bogus",
           "model.language_model.bogus.weight",
           "other.model.tensor",
           "model.language_model.layers.0.a.b.c.d.e.f",
       }) {
    if (qwen::parse_tensor_name(name)) std::fprintf(stderr, "accepted unknown name: %s\n", name);
    CHECK(!qwen::parse_tensor_name(name).has_value());
  }

  // The vision tower is recognised as a family and carries no layer.
  for (const char* name : {"model.visual.blocks.26.attn.proj.bias", "model.visual.patch_embed.proj.weight",
                           "model.visual.pos_embed.weight", "model.visual.something.future.weight"}) {
    const auto vision = qwen::parse_tensor_name(name);
    CHECK(vision.has_value());
    CHECK(vision->role == qwen::Role::Vision && vision->projection == qwen::Projection::Vision &&
          vision->layer == -1);
  }

  std::printf("qwen38 tensor names: %zu native, %zu grafted, 0 rejected\n", native.size(), grafted.size());
  return 0;
}
