#include "arch/qwen38/model/tensor_names.h"

#include <utility>

namespace oblinfer::arch::qwen38 {
namespace {

constexpr std::string_view kTrunk = "model.language_model.layers.";
constexpr std::string_view kMtp = "mtp.";
constexpr std::string_view kVision = "model.visual.";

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

// "q_proj.weight" -> QProj/Weight: the projection name must be the one named, the artifact one of
// the four. Nullopt otherwise; nothing here guesses.
std::optional<std::pair<Projection, Artifact>> proj_of(std::string_view suffix, std::string_view prefix,
                                                       Projection projection) {
  if (!suffix.starts_with(prefix)) return std::nullopt;
  const std::string_view tail = suffix.substr(prefix.size());
  if (tail.size() < 2 || tail[0] != '.') return std::nullopt;
  const std::optional<Artifact> artifact = artifact_of(tail.substr(1));
  if (!artifact) return std::nullopt;
  return std::pair{projection, *artifact};
}

std::optional<Projection> mlp_projection(std::string_view name) {
  if (name == "gate_proj") return Projection::GateProj;
  if (name == "up_proj") return Projection::UpProj;
  if (name == "down_proj") return Projection::DownProj;
  return std::nullopt;
}

TensorName name_of(Role role, Projection projection, Artifact artifact, int layer, bool mtp) {
  return TensorName{role, projection, artifact, layer, mtp};
}

// self_attn of a full-attention layer (trunk or MTP): q/k/v/o projections with the four artifacts,
// q/k norms weight only.
std::optional<TensorName> full_attn(std::string_view rest, int layer, bool mtp) {
  const std::string_view body = rest.substr(10);  // "self_attn."
  if (body.starts_with("q_norm")) {
    if (body == "q_norm.weight") return name_of(Role::Norm, Projection::QNorm, Artifact::Weight, layer, mtp);
    return std::nullopt;
  }
  if (body.starts_with("k_norm")) {
    if (body == "k_norm.weight") return name_of(Role::Norm, Projection::KNorm, Artifact::Weight, layer, mtp);
    return std::nullopt;
  }
  if (const auto q = proj_of(body, "q_proj", Projection::QProj)) return name_of(Role::Dense, q->first, q->second, layer, mtp);
  if (const auto k = proj_of(body, "k_proj", Projection::KProj)) return name_of(Role::Dense, k->first, k->second, layer, mtp);
  if (const auto v = proj_of(body, "v_proj", Projection::VProj)) return name_of(Role::Dense, v->first, v->second, layer, mtp);
  if (const auto o = proj_of(body, "o_proj", Projection::OProj)) return name_of(Role::Dense, o->first, o->second, layer, mtp);
  return std::nullopt;
}

// mlp of any layer (trunk or MTP): dense gate/up/down with the four artifacts.
std::optional<TensorName> mlp(std::string_view rest, int layer, bool mtp) {
  const std::string_view body = rest.substr(4);  // "mlp."
  const size_t dot = body.find('.');
  if (dot == std::string_view::npos) return std::nullopt;
  const std::optional<Projection> projection = mlp_projection(body.substr(0, dot));
  if (!projection) return std::nullopt;
  const std::optional<Artifact> artifact = artifact_of(body.substr(dot + 1));
  if (!artifact) return std::nullopt;
  return name_of(Role::Dense, *projection, *artifact, layer, mtp);
}

// linear_attn of a linear-attention layer: qkv and z with the four artifacts, a and b weight only,
// out_proj with the four, conv1d weight only, A_log and dt_bias bare, norm weight only.
std::optional<TensorName> linear_attn(std::string_view rest, int layer) {
  const std::string_view body = rest.substr(12);  // "linear_attn."
  if (body == "A_log") return name_of(Role::GdnParam, Projection::ALog, Artifact::Weight, layer, false);
  if (body == "dt_bias") return name_of(Role::GdnParam, Projection::DtBias, Artifact::Weight, layer, false);
  if (const auto qkv = proj_of(body, "in_proj_qkv", Projection::InQkv)) {
    return name_of(Role::Dense, qkv->first, qkv->second, layer, false);
  }
  if (const auto z = proj_of(body, "in_proj_z", Projection::InZ)) {
    return name_of(Role::Dense, z->first, z->second, layer, false);
  }
  if (body.starts_with("in_proj_a")) {
    if (body == "in_proj_a.weight") return name_of(Role::Dense, Projection::InA, Artifact::Weight, layer, false);
    return std::nullopt;
  }
  if (body.starts_with("in_proj_b")) {
    if (body == "in_proj_b.weight") return name_of(Role::Dense, Projection::InB, Artifact::Weight, layer, false);
    return std::nullopt;
  }
  if (const auto o = proj_of(body, "out_proj", Projection::OutProj)) {
    return name_of(Role::Dense, o->first, o->second, layer, false);
  }
  if (body == "conv1d.weight") return name_of(Role::Dense, Projection::Conv1d, Artifact::Weight, layer, false);
  if (body == "norm.weight") return name_of(Role::Norm, Projection::GdnNorm, Artifact::Weight, layer, false);
  return std::nullopt;
}

}  // namespace

std::optional<TensorName> parse_tensor_name(std::string_view name) {
  // The vision tower is one family, skipped whole for text; classified so the skip is deliberate.
  if (name.starts_with(kVision)) {
    return name_of(Role::Vision, Projection::Vision, Artifact::Weight, -1, false);
  }

  if (name.starts_with(kTrunk)) {
    const size_t dot = name.find('.', kTrunk.size());
    if (dot == std::string_view::npos) return std::nullopt;
    int layer = 0;
    if (!parse_int(name.substr(kTrunk.size(), dot - kTrunk.size()), &layer)) return std::nullopt;
    if (layer < 0 || layer >= Qwen38Shape::LAYERS) return std::nullopt;
    const std::string_view rest = name.substr(dot + 1);

    if (rest == "input_layernorm.weight") {
      return name_of(Role::Norm, Projection::NormIn, Artifact::Weight, layer, false);
    }
    if (rest == "post_attention_layernorm.weight") {
      return name_of(Role::Norm, Projection::NormOut, Artifact::Weight, layer, false);
    }
    if (rest.starts_with("mlp.")) return mlp(rest, layer, false);
    // The layer kind fixes which attention family the layer carries: a mixed name is another
    // architecture or a corrupt export, and is rejected.
    if (is_full_layer(layer)) {
      if (rest.starts_with("self_attn.")) return full_attn(rest, layer, false);
      return std::nullopt;
    }
    if (rest.starts_with("linear_attn.")) return linear_attn(rest, layer);
    return std::nullopt;
  }

  if (name == "model.language_model.embed_tokens.weight") {
    return name_of(Role::Embedding, Projection::EmbedTokens, Artifact::Weight, -1, false);
  }
  if (name == "model.language_model.norm.weight") {
    return name_of(Role::Norm, Projection::FinalNorm, Artifact::Weight, -1, false);
  }

  if (name.starts_with("lm_head.")) {
    const std::optional<Artifact> artifact = artifact_of(name.substr(8));
    if (!artifact) return std::nullopt;
    return name_of(Role::Head, Projection::LmHead, *artifact, -1, false);
  }

  if (name.starts_with(kMtp)) {
    if (name == "mtp.fc.weight") {
      return name_of(Role::Dense, Projection::MtpFc, Artifact::Weight, Qwen38Shape::LAYERS, true);
    }
    if (name == "mtp.norm.weight") {
      return name_of(Role::Norm, Projection::MtpNorm, Artifact::Weight, Qwen38Shape::LAYERS, true);
    }
    if (name == "mtp.pre_fc_norm_embedding.weight") {
      return name_of(Role::Norm, Projection::MtpPreFcEmbedding, Artifact::Weight, Qwen38Shape::LAYERS, true);
    }
    if (name == "mtp.pre_fc_norm_hidden.weight") {
      return name_of(Role::Norm, Projection::MtpPreFcHidden, Artifact::Weight, Qwen38Shape::LAYERS, true);
    }
    if (name.starts_with("mtp.layers.")) {
      const std::string_view tail = name.substr(11);  // "mtp.layers."
      const size_t dot = tail.find('.');
      if (dot == std::string_view::npos) return std::nullopt;
      int m = 0;
      if (!parse_int(tail.substr(0, dot), &m)) return std::nullopt;
      if (m < 0 || m >= MTP_LAYERS) return std::nullopt;
      const std::string_view rest = tail.substr(dot + 1);
      const int layer = Qwen38Shape::LAYERS;
      if (rest == "input_layernorm.weight") {
        return name_of(Role::Norm, Projection::NormIn, Artifact::Weight, layer, true);
      }
      if (rest == "post_attention_layernorm.weight") {
        return name_of(Role::Norm, Projection::NormOut, Artifact::Weight, layer, true);
      }
      if (rest.starts_with("mlp.")) return mlp(rest, layer, true);
      if (rest.starts_with("self_attn.")) return full_attn(rest, layer, true);
      return std::nullopt;
    }
    return std::nullopt;
  }

  return std::nullopt;
}

MtpVariant detect_mtp_variant(std::span<const std::string> names) {
  bool has_layers = false;
  bool has_fc = false;
  for (const std::string& name : names) {
    if (name.starts_with("mtp.layers.")) has_layers = true;
    if (name == "mtp.fc.weight") has_fc = true;
  }
  if (!has_layers) return MtpVariant::Unknown;
  return has_fc ? MtpVariant::Native : MtpVariant::Grafted;
}

}  // namespace oblinfer::arch::qwen38
