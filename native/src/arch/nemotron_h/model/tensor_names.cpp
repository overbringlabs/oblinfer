#include "arch/nemotron_h/model/tensor_names.h"

#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace oblinfer::arch::nemotron_h {
namespace {

constexpr std::string_view kLanguage = "language_model.";
constexpr std::string_view kLayer = "backbone.layers.";
constexpr std::string_view kMtp = "mtp.layers.";
constexpr std::string_view kExpert = "mixer.experts.";

constexpr TensorInfo kSkip{TensorKey::Skip, ScaleKind::None, -1, -1, -1};

[[noreturn]] void unknown(const std::string& name) {
  throw std::runtime_error("nemotron_h: unknown tensor name " + name);
}

bool skipped(std::string_view s) {
  return s.starts_with("vision_model.") || s.starts_with("sound_config.") || s.starts_with("mlp1.");
}

int number(std::string_view s) {
  int v = -1;
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
  if (ec != std::errc{} || end != s.data() + s.size()) throw std::runtime_error("nemotron_h: bad tensor index");
  return v;
}

ScaleKind peel_scale(std::string& s) {
  static constexpr std::pair<std::string_view, ScaleKind> suffixes[] = {
      {".weight_scale_2", ScaleKind::Weight2}, {".weight_scale", ScaleKind::Weight},
      {".input_scale", ScaleKind::Input},      {".k_scale", ScaleKind::K},
      {".v_scale", ScaleKind::V},
  };
  for (const auto& [suffix, kind] : suffixes) {
    if (s.size() >= suffix.size() && std::string_view(s).substr(s.size() - suffix.size()) == suffix) {
      s.resize(s.size() - suffix.size());
      return kind;
    }
  }
  return ScaleKind::None;
}

// Classify a `mixer.*` tail. `mtp` selects the MTP variants of the shared/expert and attention keys.
TensorInfo mixer(std::string rest, bool mtp) {
  const ScaleKind scale = peel_scale(rest);
  if (rest == "mixer.conv1d.bias") return {TensorKey::MambaConvBias, scale, -1, -1, -1};
  if (rest == "mixer.conv1d.weight") return {TensorKey::MambaConvWeight, scale, -1, -1, -1};
  if (rest.ends_with(".weight")) rest.resize(rest.size() - 7);

  if (rest == "mixer.A_log") return {TensorKey::MambaALog, scale, -1, -1, -1};
  if (rest == "mixer.D") return {TensorKey::MambaD, scale, -1, -1, -1};
  if (rest == "mixer.dt_bias") return {TensorKey::MambaDtBias, scale, -1, -1, -1};
  if (rest == "mixer.in_proj") return {TensorKey::MambaInProj, scale, -1, -1, -1};
  if (rest == "mixer.out_proj") return {TensorKey::MambaOutProj, scale, -1, -1, -1};
  if (rest == "mixer.norm") return {TensorKey::MambaNorm, scale, -1, -1, -1};
  if (rest == "mixer.fc1_latent_proj") return {TensorKey::MoeLatentDown, scale, -1, -1, -1};
  if (rest == "mixer.fc2_latent_proj") return {TensorKey::MoeLatentUp, scale, -1, -1, -1};
  if (rest == "mixer.q_proj") return {mtp ? TensorKey::MtpAttnQ : TensorKey::AttnQ, scale, -1, -1, -1};
  if (rest == "mixer.k_proj") return {mtp ? TensorKey::MtpAttnK : TensorKey::AttnK, scale, -1, -1, -1};
  if (rest == "mixer.v_proj") return {mtp ? TensorKey::MtpAttnV : TensorKey::AttnV, scale, -1, -1, -1};
  if (rest == "mixer.o_proj") return {mtp ? TensorKey::MtpAttnO : TensorKey::AttnO, scale, -1, -1, -1};
  if (rest == "mixer.gate") return {mtp ? TensorKey::MtpRouterGate : TensorKey::RouterGate, scale, -1, -1, -1};
  if (rest == "mixer.gate.e_score_correction_bias")
    return {mtp ? TensorKey::MtpRouterGate : TensorKey::RouterBias, scale, -1, -1, -1};

  if (rest.starts_with(kExpert)) {
    const std::size_t dot = rest.find('.', kExpert.size());
    if (dot == std::string::npos) unknown(rest);
    const int expert = number(std::string_view(rest).substr(kExpert.size(), dot - kExpert.size()));
    const std::string_view tail = std::string_view(rest).substr(dot + 1);
    if (tail == "up_proj") return {mtp ? TensorKey::MtpExpertUp : TensorKey::ExpertUp, scale, -1, expert, -1};
    if (tail == "down_proj") return {mtp ? TensorKey::MtpExpertDown : TensorKey::ExpertDown, scale, -1, expert, -1};
    unknown(rest);
  }
  if (rest.starts_with("mixer.shared_experts.")) {
    const bool up = rest.ends_with("up_proj");
    if (!up && !rest.ends_with("down_proj")) unknown(rest);
    if (mtp) return {up ? TensorKey::MtpExpertUp : TensorKey::MtpExpertDown, scale, -1, -1, -1};
    return {up ? TensorKey::SharedUp : TensorKey::SharedDown, scale, -1, -1, -1};
  }
  unknown(rest);
}

}  // namespace

TensorInfo classify_tensor(std::string_view name) {
  if (skipped(name)) return kSkip;
  const std::string_view s = name.starts_with(kLanguage) ? name.substr(kLanguage.size()) : name;
  if (skipped(s)) return kSkip;

  std::string body(s);
  std::string peeled = body;
  const ScaleKind top_scale = peel_scale(peeled);
  // peel_scale removes `.weight_scale...` including `.weight`; strip plain `.weight` too so both forms agree.
  if (peeled.ends_with(".weight")) peeled.resize(peeled.size() - 7);
  if (peeled == "backbone.embeddings") return {TensorKey::Embed, top_scale, -1, -1, -1};
  if (peeled == "lm_head") return {TensorKey::LmHead, top_scale, -1, -1, -1};
  if (peeled == "backbone.norm_f") return {TensorKey::FinalNorm, top_scale, -1, -1, -1};

  if (body.starts_with(kMtp)) {
    const std::size_t dot = body.find('.', kMtp.size());
    if (dot == std::string::npos) unknown(body);
    const int mtp_layer = number(std::string_view(body).substr(kMtp.size(), dot - kMtp.size()));
    const std::string tail = body.substr(dot + 1);
    if (tail.starts_with("mixer.")) {
      TensorInfo t = mixer(tail, true);
      t.mtp_layer = mtp_layer;
      return t;
    }
    std::string x = tail;
    const ScaleKind scale = peel_scale(x);
    if (x.ends_with(".weight")) x.resize(x.size() - 7);
    if (x == "eh_proj") return {TensorKey::MtpEHProj, scale, -1, -1, mtp_layer};
    if (x == "enorm") return {TensorKey::MtpENorm, scale, -1, -1, mtp_layer};
    if (x == "hnorm") return {TensorKey::MtpHNorm, scale, -1, -1, mtp_layer};
    if (x == "norm" || x == "final_layernorm") return {TensorKey::MtpNorm, scale, -1, -1, mtp_layer};
    unknown(body);
  }

  if (body.starts_with(kLayer)) {
    const std::size_t dot = body.find('.', kLayer.size());
    if (dot == std::string::npos) unknown(body);
    const int layer = number(std::string_view(body).substr(kLayer.size(), dot - kLayer.size()));
    std::string tail = body.substr(dot + 1);
    if (tail.starts_with("mixer.")) {
      TensorInfo t = mixer(tail, false);
      t.layer = layer;
      return t;
    }
    const ScaleKind scale = peel_scale(tail);
    if (tail == "norm.weight") return {TensorKey::LayerNorm, scale, layer, -1, -1};
    unknown(body);
  }

  unknown(body);
}

}  // namespace oblinfer::arch::nemotron_h
