#include "arch/qwen4/model/tensor_names.h"

#include <array>

namespace oblinfer::arch::qwen4 {
namespace {

constexpr std::string_view kModelPrefix = "model.language_model.";
constexpr std::string_view kMtpPrefix = "mtp.";
constexpr std::string_view kLayersPrefix = "layers.";
constexpr std::string_view kMixerPrefix = "hyper_connection_mixer.";

bool parse_int(std::string_view text, int* out) {
  if (text.empty()) return false;
  int value = 0;
  for (char c : text) {
    if (c < '0' || c > '9') return false;
    value = value * 10 + (c - '0');
    if (value > 1000000) return false;
  }
  *out = value;
  return true;
}

std::optional<Artifact> artifact_of(std::string_view last) {
  if (last == "weight") return Artifact::Weight;
  if (last == "weight_scale") return Artifact::WeightScale;
  if (last == "weight_scale_2") return Artifact::WeightScale2;
  if (last == "input_scale") return Artifact::InputScale;
  return std::nullopt;
}

// Splits on '.', at most kMax parts; a longer name is unknown to this pack.
constexpr int kMaxParts = 6;

struct Parts {
  std::array<std::string_view, kMaxParts> part;
  int count = 0;
};

std::optional<Parts> split(std::string_view body) {
  Parts out;
  size_t begin = 0;
  while (true) {
    if (out.count == kMaxParts) return std::nullopt;
    const size_t dot = body.find('.', begin);
    if (dot == std::string_view::npos) {
      out.part[out.count++] = body.substr(begin);
      return out;
    }
    out.part[out.count++] = body.substr(begin, dot - begin);
    begin = dot + 1;
  }
}

std::optional<TensorName> dense(std::string_view artifact_text, Role role, Projection projection,
                                TensorName base) {
  const std::optional<Artifact> artifact = artifact_of(artifact_text);
  if (!artifact) return std::nullopt;
  base.role = role;
  base.projection = projection;
  base.artifact = *artifact;
  return base;
}

// Gate/up/down of a routed or shared expert.
std::optional<Projection> mlp_projection(std::string_view name) {
  if (name == "gate_proj") return Projection::GateProj;
  if (name == "up_proj") return Projection::UpProj;
  if (name == "down_proj") return Projection::DownProj;
  return std::nullopt;
}

// The hyper-connection tensors: hc_norm, block_inject_weight, input_mix_weight_{up,down}.weight. `mixer` names
// the sublayer the tensor wraps; the model-level mixer has no side.
std::optional<TensorName> hyper_connection(std::string_view mixer, std::string_view tensor,
                                           std::string_view artifact_text, TensorName base) {
  Projection proj;
  if (tensor == "hc_norm") proj = Projection::HcNorm;
  else if (tensor == "block_inject_weight") proj = Projection::HcBlockInject;
  else if (tensor == "input_mix_weight_up") proj = Projection::HcMixUp;
  else if (tensor == "input_mix_weight_down") proj = Projection::HcMixDown;
  else return std::nullopt;
  base.mixer = mixer == "attn_hyper_connection" ? 0 : (mixer == "mlp_hyper_connection" ? 1 : -1);
  return dense(artifact_text, Role::HyperConnection, proj, base);
}

std::optional<TensorName> classify_body(std::string_view body, TensorName base) {
  const std::optional<Parts> parts = split(body);
  if (!parts) return std::nullopt;
  const auto& p = parts->part;
  const int n = parts->count;

  if ((p[0] == "hyper_connection_mixer" || p[0] == "attn_hyper_connection" || p[0] == "mlp_hyper_connection") &&
      n == 3) {
    return hyper_connection(p[0], p[1], p[2], base);
  }

  if (p[0] == "self_attn" && n >= 2) {
    // QSA indexer: q/k layernorms and the index_qk projection that scores compressed keys.
    if (n == 4 && p[1] == "indexer") {
      if (p[2] == "index_qk_proj") return dense(p[3], Role::QsaIndexer, Projection::IndexQk, base);
      if (p[2] == "q_layernorm") return dense(p[3], Role::QsaIndexer, Projection::QNorm, base);
      if (p[2] == "k_layernorm") return dense(p[3], Role::QsaIndexer, Projection::KNorm, base);
      return std::nullopt;
    }
    if (n != 3) return std::nullopt;
    if (p[1] == "q_norm") return dense(p[2], Role::Norm, Projection::QNorm, base);
    if (p[1] == "k_norm") return dense(p[2], Role::Norm, Projection::KNorm, base);
    if (p[1] == "q_proj") return dense(p[2], Role::Dense, Projection::QProj, base);
    if (p[1] == "k_proj") return dense(p[2], Role::Dense, Projection::KProj, base);
    if (p[1] == "v_proj") return dense(p[2], Role::Dense, Projection::VProj, base);
    if (p[1] == "o_proj") return dense(p[2], Role::Dense, Projection::OProj, base);
    return std::nullopt;
  }

  if (p[0] == "linear_attn" && n >= 2) {
    if (n == 2) {
      if (p[1] == "A_log") return dense("weight", Role::GdnParam, Projection::ALog, base);
      if (p[1] == "dt_bias") return dense("weight", Role::GdnParam, Projection::DtBias, base);
      return std::nullopt;
    }
    if (n != 3) return std::nullopt;
    if (p[1] == "in_proj_qkv") return dense(p[2], Role::Dense, Projection::InQkv, base);
    if (p[1] == "in_proj_z") return dense(p[2], Role::Dense, Projection::InZ, base);
    if (p[1] == "in_proj_a") return dense(p[2], Role::Dense, Projection::InA, base);
    if (p[1] == "in_proj_b") return dense(p[2], Role::Dense, Projection::InB, base);
    if (p[1] == "out_proj") return dense(p[2], Role::Dense, Projection::OutProj, base);
    if (p[1] == "conv1d") return dense(p[2], Role::Dense, Projection::Conv1d, base);
    if (p[1] == "norm") return dense(p[2], Role::Norm, Projection::None, base);
    return std::nullopt;
  }

  if (p[0] == "embed_tokens" && n == 2) {
    return dense(p[1], Role::Embedding, Projection::None, base);
  }

  // PLE: the checkpoint publishes one PLE block, under layers.1 (ple_layer_ids is [2]).
  if (p[0] == "ple") {
    if (base.layer != PLE_TENSOR_LAYER) return std::nullopt;
    if (n == 3) {
      if (p[1] == "conv1d") return dense(p[2], Role::Ple, Projection::PleConv, base);
      if (p[1] == "key_proj") return dense(p[2], Role::Ple, Projection::PleKey, base);
      if (p[1] == "value_proj") return dense(p[2], Role::Ple, Projection::PleValue, base);
      if (p[1] == "norm_conv") return dense(p[2], Role::Ple, Projection::PleNormConv, base);
      if (p[1] == "norm_key") return dense(p[2], Role::Ple, Projection::PleNormKey, base);
      if (p[1] == "norm_query") return dense(p[2], Role::Ple, Projection::PleNormQuery, base);
      // Metadata tensors carry no artifact suffix.
      if (p[1] == "ple_embedding" && (p[2] == "layer_multipliers" || p[2] == "ngram_heads_offsets" ||
                                      p[2] == "ngram_heads_vocab_sizes")) {
        base.role = Role::Ple;
        base.projection = Projection::PleMeta;
        return base;
      }
      return std::nullopt;
    }
    if (p[1] == "ple_embedding") {
      if (n == 4 && p[2] == "ngram_embedding" && p[3] == "weight_scale") {
        return dense(p[3], Role::Ple, Projection::PleTable, base);  // one FP8 scale for the whole table
      }
      if (n == 5 && p[2] == "ngram_embedding" && p[3].starts_with("shard_") && p[4] == "weight") {
        int shard = -1;
        if (!parse_int(p[3].substr(6), &shard) || shard >= SPLIT_NGRAM_PARTS) return std::nullopt;
        base.shard = shard;
        return dense(p[4], Role::Ple, Projection::PleTable, base);
      }
    }
    return std::nullopt;
  }

  if (p[0] == "mlp" && n >= 2) {
    if (p[1] == "gate" && n == 3) return dense(p[2], Role::Router, Projection::Router, base);
    if (p[1] == "shared_expert_gate" && n == 3) {
      return dense(p[2], Role::SharedExpert, Projection::SharedGate, base);
    }
    if (p[1] == "shared_expert" && n == 4) {
      const std::optional<Projection> proj = mlp_projection(p[2]);
      if (!proj) return std::nullopt;
      return dense(p[3], Role::SharedExpert, *proj, base);
    }
    if (p[1] != "experts") return std::nullopt;
    if (n == 3) {  // packed: experts.gate_up_proj, experts.down_proj (the MTP block; no artifact suffix)
      if (p[2] == "gate_up_proj") return dense("weight", Role::Expert, Projection::GateUpProj, base);
      if (p[2] == "down_proj") return dense("weight", Role::Expert, Projection::DownProj, base);
      return std::nullopt;
    }
    if (n == 5) {  // per expert: experts.<id>.<proj>.<artifact>
      int expert = -1;
      if (!parse_int(p[2], &expert) || expert >= EXPERTS) return std::nullopt;
      const std::optional<Projection> proj = mlp_projection(p[3]);
      if (!proj) return std::nullopt;
      base.expert = expert;
      return dense(p[4], Role::Expert, *proj, base);
    }
    return std::nullopt;
  }

  return std::nullopt;
}

std::optional<TensorName> parse_mtp(std::string_view body) {
  TensorName base;
  base.mtp = true;
  if (body.starts_with(kLayersPrefix)) {
    body.remove_prefix(kLayersPrefix.size());
    const size_t dot = body.find('.');
    if (dot == std::string_view::npos) return std::nullopt;
    int index = -1;
    if (!parse_int(body.substr(0, dot), &index) || index >= MTP_LAYERS) return std::nullopt;
    base.layer = LAYERS;
    return classify_body(body.substr(dot + 1), base);
  }
  if (body.starts_with(kMixerPrefix)) {
    base.layer = LAYERS;
    return classify_body(body, base);
  }
  // MTP glue: fc_embedding, fc_hidden, pre_fc_norm_embedding, pre_fc_norm_hidden.
  const std::optional<Parts> parts = split(body);
  if (!parts || parts->count != 2) return std::nullopt;
  const std::optional<Artifact> artifact = artifact_of(parts->part[1]);
  if (!artifact) return std::nullopt;
  Projection proj;
  if (parts->part[0] == "fc_embedding") proj = Projection::FcEmbedding;
  else if (parts->part[0] == "fc_hidden") proj = Projection::FcHidden;
  else if (parts->part[0] == "pre_fc_norm_embedding") proj = Projection::PreFcNormEmbedding;
  else if (parts->part[0] == "pre_fc_norm_hidden") proj = Projection::PreFcNormHidden;
  else return std::nullopt;
  base.role = Role::Mtp;
  base.projection = proj;
  base.artifact = *artifact;
  return base;
}

}  // namespace

std::optional<TensorName> parse_tensor_name(std::string_view name) {
  if (name.starts_with("model.visual.")) {
    TensorName vision;
    vision.role = Role::Vision;
    return vision;
  }
  if (name.starts_with("lm_head.")) {
    TensorName base;
    return dense(name.substr(name.rfind('.') + 1), Role::Head, Projection::LmHead, base);
  }
  if (name.starts_with(kMtpPrefix)) return parse_mtp(name.substr(kMtpPrefix.size()));
  if (!name.starts_with(kModelPrefix)) return std::nullopt;
  name.remove_prefix(kModelPrefix.size());
  if (name.starts_with("embed_tokens.") || name.starts_with(kMixerPrefix)) {
    TensorName base;
    return classify_body(name, base);
  }
  if (!name.starts_with(kLayersPrefix)) return std::nullopt;
  name.remove_prefix(kLayersPrefix.size());
  const size_t dot = name.find('.');
  if (dot == std::string_view::npos) return std::nullopt;
  int layer = -1;
  if (!parse_int(name.substr(0, dot), &layer) || layer >= LAYERS) return std::nullopt;
  TensorName base;
  base.layer = layer;
  return classify_body(name.substr(dot + 1), base);
}

}  // namespace oblinfer::arch::qwen4