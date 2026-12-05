// The RadixArk Qwen4-35B-A3B NVFP4 tensor-name classifier against the published export layout: numbered
// per-expert NVFP4 weights with input_scale, GR tensors on three mixers, the QSA indexer, the 128-shard FP8
// PLE table under layers.1, and an MTP block with packed experts. The checkpoint has no per-layer or final
// norms (GR's hc_norm covers them), so those names must be rejected. Host only: no GPU, no model files.
//
// Given a file of real names (one per line), every line must classify, and the unrecognised ones are
// reported by family - that is how this scaffold was verified against the live index of 124,267 names.
#include "arch/qwen4/model/tensor_names.h"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace qwen = oblinfer::arch::qwen4;

namespace {

#define CHECK(cond)                         \
  do {                                      \
    if (!(cond)) {                          \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                         \
    }                                       \
  } while (0)

using Key = std::tuple<int, qwen::Projection, int>;

// The synthetic name set: every name shape the export is expected to publish.
std::vector<std::string> radixark_names() {
  std::vector<std::string> out;
  auto add = [&out](std::string name) { out.push_back(std::move(name)); };

  const std::string layer_prefix = "model.language_model.layers.";
  // GR mixers exist per layer (attn side + mlp side) and at model level.
  for (const char* mixer : {"attn_hyper_connection", "mlp_hyper_connection"}) {
    for (const char* t : {"hc_norm", "block_inject_weight", "input_mix_weight_up", "input_mix_weight_down"}) {
      add(layer_prefix + "0." + std::string(mixer) + "." + t + ".weight");
      add(layer_prefix + "3." + std::string(mixer) + "." + t + ".weight");
    }
  }
  add("model.language_model.hyper_connection_mixer.hc_norm.weight");
  add("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
  add("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");

  // Linear (GDN) layer 0 and full-attention layer 3.
  for (int l = 0; l <= 3; ++l) {
    if (l == 0) {
      for (const char* proj : {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "conv1d", "norm"}) {
        add(layer_prefix + "0.linear_attn." + proj + ".weight");
      }
      add(layer_prefix + "0.linear_attn.A_log");
      add(layer_prefix + "0.linear_attn.dt_bias");
    } else {
      for (const char* proj : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
        add(layer_prefix + "3.self_attn." + proj + ".weight");
      }
      add(layer_prefix + "3.self_attn.q_norm.weight");
      add(layer_prefix + "3.self_attn.k_norm.weight");
      add(layer_prefix + "3.self_attn.indexer.index_qk_proj.weight");
      add(layer_prefix + "3.self_attn.indexer.q_layernorm.weight");
      add(layer_prefix + "3.self_attn.indexer.k_layernorm.weight");
    }
    // MoE: router, shared gate, shared expert, two sampled experts with NVFP4 artifacts.
    add(layer_prefix + std::to_string(l) + ".mlp.gate.weight");
    add(layer_prefix + std::to_string(l) + ".mlp.shared_expert_gate.weight");
    for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
      const std::string base = layer_prefix + std::to_string(l) + ".mlp.shared_expert." + proj;
      add(base + ".weight");
      add(base + ".weight_scale");
      add(base + ".weight_scale_2");
      add(base + ".input_scale");
    }
    for (int e = 0; e < 2; ++e) {
      for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
        const std::string base = layer_prefix + std::to_string(l) + ".mlp.experts." + std::to_string(e) + "." + proj;
        add(base + ".weight");
        add(base + ".weight_scale");
        add(base + ".input_scale");
      }
    }
  }

  // embed_tokens + lm_head, PLE block, three metadata tensors, the table scale, and the sampled shards.
  add("model.language_model.embed_tokens.weight");
  add("lm_head.weight");
  const std::string ple = layer_prefix + std::to_string(qwen::PLE_TENSOR_LAYER) + ".ple.";
  for (const char* t : {"conv1d", "key_proj", "value_proj", "norm_conv", "norm_key", "norm_query"}) {
    add(ple + t + ".weight");
  }
  add(ple + "ple_embedding.layer_multipliers");
  add(ple + "ple_embedding.ngram_heads_offsets");
  add(ple + "ple_embedding.ngram_heads_vocab_sizes");
  for (int s : {0, 63, qwen::SPLIT_NGRAM_PARTS - 1}) {
    add(ple + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight");
  }
  add(ple + "ple_embedding.ngram_embedding.weight_scale");

  // MTP block: glue, its own GR mixer, one full-attention layer with QSA, MoE, packed experts.
  add("mtp.fc_embedding.weight");
  add("mtp.fc_hidden.weight");
  add("mtp.pre_fc_norm_embedding.weight");
  add("mtp.pre_fc_norm_hidden.weight");
  // The MTP model-level mixer carries no attn/mlp sub-part and no block_inject; per-layer GR sits under layers.0.
  for (const char* t : {"hc_norm", "input_mix_weight_up", "input_mix_weight_down"}) {
    add("mtp.hyper_connection_mixer." + std::string(t) + ".weight");
  }
  for (const char* mixer : {"attn_hyper_connection", "mlp_hyper_connection"}) {
    for (const char* t : {"hc_norm", "block_inject_weight", "input_mix_weight_up", "input_mix_weight_down"}) {
      add("mtp.layers.0." + std::string(mixer) + "." + t + ".weight");
    }
  }
  for (const char* proj : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
    add("mtp.layers.0.self_attn." + std::string(proj) + ".weight");
  }
  add("mtp.layers.0.self_attn.q_norm.weight");
  add("mtp.layers.0.self_attn.k_norm.weight");
  add("mtp.layers.0.self_attn.indexer.index_qk_proj.weight");
  add("mtp.layers.0.self_attn.indexer.q_layernorm.weight");
  add("mtp.layers.0.self_attn.indexer.k_layernorm.weight");
  add("mtp.layers.0.mlp.gate.weight");
  add("mtp.layers.0.mlp.shared_expert_gate.weight");
  for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
    add("mtp.layers.0.mlp.shared_expert." + std::string(proj) + ".weight");
  }
  add("mtp.layers.0.mlp.experts.gate_up_proj");
  add("mtp.layers.0.mlp.experts.down_proj");

  // Vision tower: the shared Qwen3-VL loader consumes the raw names; the pack classifies the whole prefix.
  add("model.visual.blocks.0.attn.qkv.weight");
  add("model.visual.merger.linear_fc1.weight");
  add("model.visual.patch_embed.proj.weight");
  add("model.visual.pos_embed.weight");

  return out;
}

// Expert weight keys: one per (layer, projection, expert), the unit the placement pass keys on. Packed MTP
// experts unpack to full coverage, so every MTP expert yields three keys.
std::set<Key> expert_weight_keys(const std::vector<std::string>& all) {
  std::set<Key> out;
  for (const std::string& name : all) {
    const std::optional<qwen::TensorName> n = qwen::parse_tensor_name(name);
    if (!n || n->role != qwen::Role::Expert) continue;
    if (n->projection == qwen::Projection::GateUpProj) {
      for (int e = 0; e < qwen::EXPERTS; ++e) {
        out.emplace(n->layer, qwen::Projection::GateProj, e);
        out.emplace(n->layer, qwen::Projection::UpProj, e);
      }
    } else if (n->projection == qwen::Projection::DownProj && n->expert < 0) {
      // The packed MTP down tensor holds every expert in one tensor.
      for (int e = 0; e < qwen::EXPERTS; ++e) out.emplace(n->layer, qwen::Projection::DownProj, e);
    } else if (n->expert >= 0) {
      out.emplace(n->layer, n->projection, n->expert);
    }
  }
  return out;
}

// A file of real tensor names, one per line, classifies every line and reports the ones the loader would not
// recognise. This is how a new export is checked against the pack before anyone downloads its weights.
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
  std::printf("%zu names, %d rejected\n", all.size(), rejected);
  for (const std::string& root : unknown_roots) std::printf(" unclassified family: %s\n", root.c_str());
  return rejected == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) return check_names_file(argv[1]);
  const std::vector<std::string> all = radixark_names();

  for (const std::string& name : all) {
    if (!qwen::parse_tensor_name(name)) std::fprintf(stderr, "name rejected: %s\n", name.c_str());
    CHECK(qwen::parse_tensor_name(name).has_value());
  }

  // GR tensors of the two mixers are distinct keys (the decoder consumes them separately).
  const auto attn_hc = qwen::parse_tensor_name("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight");
  const auto mlp_hc = qwen::parse_tensor_name("model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight");
  CHECK(attn_hc && mlp_hc && *attn_hc != *mlp_hc);
  CHECK(attn_hc->role == qwen::Role::HyperConnection && attn_hc->mixer == 0);
  CHECK(mlp_hc->mixer == 1);
  const auto model_hc = qwen::parse_tensor_name("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
  CHECK(model_hc && model_hc->mixer == -1 && model_hc->layer == -1);

  // QSA indexer tensors carry their own role; the indexer norms keep the QNorm/KNorm projections.
  const auto idx = qwen::parse_tensor_name("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight");
  CHECK(idx && idx->role == qwen::Role::QsaIndexer && idx->projection == qwen::Projection::IndexQk && idx->layer == 3);
  const auto idx_q = qwen::parse_tensor_name("model.language_model.layers.3.self_attn.indexer.q_layernorm.weight");
  CHECK(idx_q && idx_q->role == qwen::Role::QsaIndexer && idx_q->projection == qwen::Projection::QNorm);

  // PLE shards are indexed; the table scale and metadata are distinct keys on the same layer.
  const auto shard = qwen::parse_tensor_name("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight");
  CHECK(shard && shard->role == qwen::Role::Ple && shard->projection == qwen::Projection::PleTable &&
        shard->shard == qwen::SPLIT_NGRAM_PARTS - 1 && shard->artifact == qwen::Artifact::Weight);
  const auto scale = qwen::parse_tensor_name("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale");
  CHECK(scale && scale->projection == qwen::Projection::PleTable && scale->artifact == qwen::Artifact::WeightScale);
  const auto meta = qwen::parse_tensor_name("model.language_model.layers.1.ple.ple_embedding.layer_multipliers");
  CHECK(meta && meta->role == qwen::Role::Ple && meta->projection == qwen::Projection::PleMeta);

  // Expert weights cover every sampled layer (MTP's packed experts unpack too).
  CHECK(expert_weight_keys(all).size() == 4 /*sampled layers*/ * 2 /*experts*/ * 3 /*projections*/ +
        qwen::EXPERTS * 3 /*MTP packed, unpacked*/);

  // The MTP block lands on layer LAYERS; its packed experts unpack to full coverage.
  int mtp_layer_experts = 0;
  for (const Key& key : expert_weight_keys(all)) {
    if (std::get<0>(key) == qwen::LAYERS) ++mtp_layer_experts;
  }
  CHECK(mtp_layer_experts == qwen::EXPERTS * 3);
  const auto mtp_mixer = qwen::parse_tensor_name("mtp.hyper_connection_mixer.hc_norm.weight");
  CHECK(mtp_mixer && mtp_mixer->mtp && mtp_mixer->layer == qwen::LAYERS);
  const auto mtp_glue = qwen::parse_tensor_name("mtp.fc_embedding.weight");
  CHECK(mtp_glue && mtp_glue->role == qwen::Role::Mtp && mtp_glue->projection == qwen::Projection::FcEmbedding);

  // The vision tower is recognised and carries no layer or expert.
  const auto vision = qwen::parse_tensor_name("model.visual.blocks.0.mlp.linear_fc1.weight");
  CHECK(vision && vision->role == qwen::Role::Vision && vision->layer == -1);

  // Unknown names are rejected rather than guessed. This pack has no per-layer or final norms (GR covers
  // them), no dense MLP layers, and the PLE block exists only under layers.1.
  for (const char* name : {
       "model.language_model.layers.0.input_layernorm.weight",
       "model.language_model.layers.0.post_attention_layernorm.weight",
       "model.language_model.norm.weight",
       "model.language_model.layers.0.ple.conv1d.weight",
       "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_128.weight",
       "model.language_model.layers.40.self_attn.q_proj.weight",
       "model.language_model.layers.0.mlp.experts.256.gate_proj.weight",
       "model.language_model.layers.0.mlp.experts.0.bogus.weight",
       "model.language_model.layers.0.mlp.experts.0.gate_proj",
       "model.language_model.layers.0.self_attn.indexer.bogus.weight",
       "mtp.fc.weight",
       "mtp.layers.3.fc_embedding.weight",
       "other.model.tensor",
       "model.language_model.layers.0.a.b.c.d.e.f",
     }) {
    if (qwen::parse_tensor_name(name)) std::fprintf(stderr, "accepted unknown name: %s\n", name);
    CHECK(!qwen::parse_tensor_name(name).has_value());
  }

  std::printf("qwen4 tensor names: %zu names, %zu expert keys\n", all.size(), expert_weight_keys(all).size());
  return 0;
}