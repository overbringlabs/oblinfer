// Tensor-name classifier against real Lightning/Bolt/MTP checkpoint keys, plus a full-index sweep.
#include "arch/nemotron_h/model/tensor_names.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <string>
#include <string_view>

namespace {

using namespace oblinfer::arch::nemotron_h;
using json = nlohmann::json;

bool ok = true;

void expect(bool c, const std::string& what) {
  if (!c) {
    std::printf("FAIL %s\n", what.c_str());
    ok = false;
  }
}

void check(std::string_view name, TensorKey key, ScaleKind scale, int layer = -1, int expert = -1,
           int mtp_layer = -1) {
  try {
    const TensorInfo t = classify_tensor(name);
    expect(t.key == key && t.scale == scale && t.layer == layer && t.expert == expert && t.mtp_layer == mtp_layer,
           std::string(name) + " → wrong classification");
  } catch (const std::exception& e) {
    expect(false, std::string(name) + " threw: " + e.what());
  }
}

bool throws(std::string_view name) {
  try {
    classify_tensor(name);
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  check("backbone.layers.0.mixer.in_proj.weight", TensorKey::MambaInProj, ScaleKind::None, 0);
  check("backbone.layers.0.mixer.in_proj.weight_scale", TensorKey::MambaInProj, ScaleKind::Weight, 0);
  check("backbone.layers.0.mixer.in_proj.input_scale", TensorKey::MambaInProj, ScaleKind::Input, 0);
  check("backbone.layers.0.mixer.A_log", TensorKey::MambaALog, ScaleKind::None, 0);
  check("backbone.layers.1.mixer.experts.30.up_proj.weight_scale_2", TensorKey::ExpertUp, ScaleKind::Weight2, 1, 30);
  check("backbone.layers.5.mixer.k_proj.k_scale", TensorKey::AttnK, ScaleKind::K, 5);
  check("mtp.layers.0.eh_proj.weight", TensorKey::MtpEHProj, ScaleKind::None, -1, -1, 0);
  check("language_model.backbone.layers.1.mixer.in_proj.weight_scale_2", TensorKey::MambaInProj, ScaleKind::Weight2,
        1);

  // Guards against the two easy misclassifications: shared_experts is not experts, and Bolt's latent MoE
  // projections are text tensors (llama.cpp maps them to MOE_LATENT_DOWN/UP).
  check("backbone.layers.2.mixer.shared_experts.up_proj.weight", TensorKey::SharedUp, ScaleKind::None, 2);
  check("language_model.backbone.layers.3.mixer.fc1_latent_proj.weight", TensorKey::MoeLatentDown, ScaleKind::None, 3);
  check("language_model.backbone.layers.3.mixer.fc2_latent_proj.weight", TensorKey::MoeLatentUp, ScaleKind::None, 3);
  check("lm_head.weight_scale_2", TensorKey::LmHead, ScaleKind::Weight2);
  check("mtp.layers.1.mixer.experts.7.down_proj.weight", TensorKey::MtpExpertDown, ScaleKind::None, -1, 7, 1);

  check("vision_model.radio_model.model.blocks.0.norm1.weight", TensorKey::Skip, ScaleKind::None);
  check("mlp1.0.weight", TensorKey::Skip, ScaleKind::None);
  check("sound_config.0.weight", TensorKey::Skip, ScaleKind::None);
  expect(throws("not.a.model.tensor"), "unknown name throws");

  if (const char* index = std::getenv("NEMOTRON_H_INDEX")) {
    std::ifstream in(index);
    expect(static_cast<bool>(in), "NEMOTRON_H_INDEX readable");
    if (in) {
      json j;
      in >> j;
      const auto& wm = j.at("weight_map");
      const bool bolt = wm.contains("language_model.backbone.embeddings.weight");
      int expert_up_none = 0;
      for (auto it = wm.begin(); it != wm.end(); ++it) {
        const std::string name = it.key();
        const bool skip = name.starts_with("vision_model.") || name.starts_with("sound_config.") ||
                          name.starts_with("mlp1.");
        bool threw = false;
        TensorInfo t{};
        try {
          t = classify_tensor(name);
        } catch (const std::exception&) {
          threw = true;
        }
        if (skip) {
          expect(!threw && t.key == TensorKey::Skip, "skipped prefix " + name);
        } else {
          expect(!threw && t.key != TensorKey::Skip, "text tensor " + name);
          if (!threw && t.key == TensorKey::ExpertUp && t.scale == ScaleKind::None) ++expert_up_none;
        }
      }
      // Lightning: 23 MoE layers x 128 experts. Bolt: sum(n_routed_experts) over its 40 MoE blocks.
      expect(expert_up_none == (bolt ? 13824 : 2944), "ExpertUp/None weight count");
      std::printf("index sweep: %s, %zu keys, ExpertUp/None=%d\n", bolt ? "Bolt" : "Lightning", wm.size(),
                  expert_up_none);
    }
  }

  std::printf("%s nemotron_h tensor names\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
