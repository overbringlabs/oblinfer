// Name grammar + inventory verification for the LFM3 pack. See tensor_names.h for the verified
// grammar; every expected shape traces to model_data.h constants (config- and file-derived).

#include "arch/lfm3/model/tensor_names.h"
#include "arch/lfm3/model/model_data.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>

namespace oblinfer::arch::lfm3 {
namespace {

bool parse_int(std::string_view s, int& out) {
  if (s.empty() || s.size() > 3) return false;
  int v = 0;
  for (const char c : s) {
    if (c < '0' || c > '9') return false;
    v = v * 10 + (c - '0');
  }
  out = v;
  return true;
}

bool starts_blk(std::string_view& name, int& layer) {
  if (name.rfind("blk.", 0) != 0) return false;
  const auto dot = name.find('.', 4);
  if (dot == std::string_view::npos) return false;
  if (!parse_int(name.substr(4, dot - 4), layer)) return false;
  if (layer < 0 || layer >= LAYERS) return false;
  name = name.substr(dot + 1);
  return true;
}

std::string issue_str(const char* fmt, std::string_view a, std::string_view b) {
  char buf[512];
  std::snprintf(buf, sizeof(buf), fmt, std::string(a).c_str(), std::string(b).c_str());
  return buf;
}

struct ShapeType {
  std::array<std::int64_t, 4> ne;
  int rank;
};

bool same_shape(const RawTensor& t, const ShapeType& e) {
  if (t.rank != e.rank) return false;
  for (int i = 0; i < e.rank; ++i) {
    if (t.ne[i] != e.ne[i]) return false;
  }
  return true;
}

} // namespace

std::optional<TensorKey> classify(std::string_view name) {
  if (name == "token_embd.weight") return TensorKey{Role::TokEmb, Role::TokEmb, -1};
  if (name == "output_norm.weight") return TensorKey{Role::OutNorm, Role::OutNorm, -1};
  if (name == "rope_freqs.weight") return TensorKey{Role::RopeFreqs, Role::RopeFreqs, -1};

  std::string_view rest = name;
  int layer = -1;
  if (!starts_blk(rest, layer)) return std::nullopt;

  // {role, base}: base identifies the projection for .scale/.input_scale companions.
  static const std::map<std::string_view, std::pair<Role, Role>> table = {
    {"attn_norm.weight", {Role::AttnNorm, Role::AttnNorm}},
    {"ffn_norm.weight", {Role::FfnNorm, Role::FfnNorm}},
    {"post_attention_norm.weight", {Role::PostAttnNorm, Role::PostAttnNorm}},
    {"post_ffw_norm.weight", {Role::PostFfnNorm, Role::PostFfnNorm}},
    {"attn_q.weight", {Role::AttnQ, Role::AttnQ}},
    {"attn_k.weight", {Role::AttnK, Role::AttnK}},
    {"attn_v.weight", {Role::AttnV, Role::AttnV}},
    {"attn_output.weight", {Role::AttnO, Role::AttnO}},
    {"attn_gate.weight", {Role::AttnGate, Role::AttnGate}},
    {"attn_q_norm.weight", {Role::QNorm, Role::QNorm}},
    {"attn_k_norm.weight", {Role::KNorm, Role::KNorm}},
    {"shortconv.conv.weight", {Role::ConvKernel, Role::ConvKernel}},
    {"shortconv.in_proj.weight", {Role::ConvIn, Role::ConvIn}},
    {"shortconv.out_proj.weight", {Role::ConvOut, Role::ConvOut}},
    {"ffn_gate.weight", {Role::FfnGate, Role::FfnGate}},
    {"ffn_up.weight", {Role::FfnUp, Role::FfnUp}},
    {"ffn_down.weight", {Role::FfnDown, Role::FfnDown}},
    {"ffn_gate.scale", {Role::Scale, Role::FfnGate}},
    {"ffn_up.scale", {Role::Scale, Role::FfnUp}},
    {"ffn_down.scale", {Role::Scale, Role::FfnDown}},
    {"ffn_gate.input_scale", {Role::InputScale, Role::FfnGate}},
    {"ffn_up.input_scale", {Role::InputScale, Role::FfnUp}},
    {"ffn_down.input_scale", {Role::InputScale, Role::FfnDown}},
  };
  const auto it = table.find(rest);
  if (it == table.end()) return std::nullopt;
  return TensorKey{it->second.first, it->second.second, layer};
}

std::string name_of(Role role, int layer) {
  const std::string p = layer >= 0 ? "blk." + std::to_string(layer) + "." : "";
  switch (role) {
    case Role::TokEmb: return "token_embd.weight";
    case Role::OutNorm: return "output_norm.weight";
    case Role::RopeFreqs: return "rope_freqs.weight";
    case Role::AttnNorm: return p + "attn_norm.weight";
    case Role::FfnNorm: return p + "ffn_norm.weight";
    case Role::PostAttnNorm: return p + "post_attention_norm.weight";
    case Role::PostFfnNorm: return p + "post_ffw_norm.weight";
    case Role::AttnQ: return p + "attn_q.weight";
    case Role::AttnK: return p + "attn_k.weight";
    case Role::AttnV: return p + "attn_v.weight";
    case Role::AttnO: return p + "attn_output.weight";
    case Role::AttnGate: return p + "attn_gate.weight";
    case Role::QNorm: return p + "attn_q_norm.weight";
    case Role::KNorm: return p + "attn_k_norm.weight";
    case Role::ConvKernel: return p + "shortconv.conv.weight";
    case Role::ConvIn: return p + "shortconv.in_proj.weight";
    case Role::ConvOut: return p + "shortconv.out_proj.weight";
    case Role::FfnGate: return p + "ffn_gate.weight";
    case Role::FfnUp: return p + "ffn_up.weight";
    case Role::FfnDown: return p + "ffn_down.weight";
    case Role::Scale:
    case Role::InputScale: return "";
  }
  return "";
}

std::string_view role_name(Role r) {
  switch (r) {
    case Role::TokEmb: return "tok_emb";
    case Role::OutNorm: return "out_norm";
    case Role::RopeFreqs: return "rope_freqs";
    case Role::AttnNorm: return "attn_norm";
    case Role::FfnNorm: return "ffn_norm";
    case Role::PostAttnNorm: return "post_attn_norm";
    case Role::PostFfnNorm: return "post_ffn_norm";
    case Role::AttnQ: return "attn_q";
    case Role::AttnK: return "attn_k";
    case Role::AttnV: return "attn_v";
    case Role::AttnO: return "attn_o";
    case Role::AttnGate: return "attn_gate";
    case Role::QNorm: return "q_norm";
    case Role::KNorm: return "k_norm";
    case Role::ConvKernel: return "conv_kernel";
    case Role::ConvIn: return "conv_in";
    case Role::ConvOut: return "conv_out";
    case Role::FfnGate: return "ffn_gate";
    case Role::FfnUp: return "ffn_up";
    case Role::FfnDown: return "ffn_down";
    case Role::Scale: return "scale";
    case Role::InputScale: return "input_scale";
  }
  return "?";
}

std::vector<InventoryIssue> check_inventory(std::span<const RawTensor> tensors) {
  std::vector<InventoryIssue> issues;
  auto bad = [&](std::string msg) { issues.push_back({std::move(msg)}); };

  std::set<std::string> seen;
  std::map<int, std::set<Role>> per_layer;
  std::map<Role, int> global_count;

  for (const auto& t : tensors) {
    if (!seen.insert(std::string(t.name)).second) bad(issue_str("duplicate tensor %s%s", t.name, {}));
  }

  for (const auto& t : tensors) {
    const auto key = classify(t.name);
    if (!key) {
      bad(issue_str("unclassified tensor name %s%s", t.name, {}));
      continue;
    }
    const bool linear_role = key->layer >= 0 && (key->role == Role::AttnQ || key->role == Role::AttnK ||
                                                 key->role == Role::AttnV || key->role == Role::AttnO ||
                                                 key->role == Role::AttnGate || key->role == Role::ConvIn ||
                                                 key->role == Role::ConvOut || key->role == Role::FfnGate ||
                                                 key->role == Role::FfnUp || key->role == Role::FfnDown);

    // type rules
    const bool type_ok = [&] {
      switch (key->role) {
        case Role::TokEmb: return t.ggml_type == GGML_Q8_0 || t.ggml_type == GGML_F32;
        case Role::AttnQ: case Role::AttnK: case Role::AttnV: case Role::AttnO: case Role::AttnGate:
        case Role::ConvIn: case Role::ConvOut:
          return t.ggml_type == GGML_Q8_0 || t.ggml_type == GGML_F32;
        case Role::FfnGate: case Role::FfnUp: case Role::FfnDown:
          return t.ggml_type == GGML_Q8_0 || t.ggml_type == GGML_NVFP4 || t.ggml_type == GGML_F32;
        case Role::Scale: case Role::InputScale: return t.ggml_type == GGML_F32;
        default: return t.ggml_type == GGML_F32;  // norms, rope, conv kernel
      }
    }();
    if (!type_ok) {
      char buf[256];
      std::snprintf(buf, sizeof(buf), "tensor %s: unexpected ggml type %u", std::string(t.name).c_str(),
                    t.ggml_type);
      bad(buf);
    }
    (void)linear_role;

    // shape rules (constants from model_data.h)
    static const ShapeType kHidden{ {HIDDEN, 1, 1, 1}, 1 };
    static const ShapeType kRope{ {HEAD_DIM / 2, 1, 1, 1}, 1 };
    static const ShapeType kHead{ {HEAD_DIM, 1, 1, 1}, 1 };
    static const ShapeType kTokEmb{ {HIDDEN, VOCAB, 1, 1}, 2 };
    static const ShapeType kQ{ {HIDDEN, HEADS * HEAD_DIM, 1, 1}, 2 };
    static const ShapeType kKV{ {HIDDEN, KV_HEADS * HEAD_DIM, 1, 1}, 2 };
    static const ShapeType kGate{ {HIDDEN, GATE_HEADS, 1, 1}, 2 };
    static const ShapeType kConvK{ {CONVK, HIDDEN, 1, 1}, 2 };
    static const ShapeType kConvIn{ {HIDDEN, CONV_INNER, 1, 1}, 2 };
    static const ShapeType kSquare{ {HIDDEN, HIDDEN, 1, 1}, 2 };
    static const ShapeType kFfnW{ {HIDDEN, FFN, 1, 1}, 2 };
    static const ShapeType kFfnD{ {FFN, HIDDEN, 1, 1}, 2 };
    static const ShapeType kScalar{ {1, 1, 1, 1}, 1 };
    const ShapeType* want = nullptr;
    switch (key->role) {
      case Role::TokEmb: want = &kTokEmb; break;
      case Role::OutNorm: case Role::AttnNorm: case Role::FfnNorm: case Role::PostAttnNorm:
      case Role::PostFfnNorm: want = &kHidden; break;
      case Role::RopeFreqs: want = &kRope; break;
      case Role::QNorm: case Role::KNorm: want = &kHead; break;
      case Role::AttnQ: want = &kQ; break;
      case Role::AttnK: case Role::AttnV: want = &kKV; break;
      case Role::AttnO: want = &kSquare; break;
      case Role::AttnGate: want = &kGate; break;
      case Role::ConvKernel: want = &kConvK; break;
      case Role::ConvIn: want = &kConvIn; break;
      case Role::ConvOut: want = &kSquare; break;
      case Role::FfnGate: case Role::FfnUp: want = &kFfnW; break;
      case Role::FfnDown: want = &kFfnD; break;
      case Role::Scale: case Role::InputScale: want = &kScalar; break;
    }
    if (want && !same_shape(t, *want)) {
      char buf[256];
      std::snprintf(buf, sizeof(buf), "tensor %s: unexpected shape", std::string(t.name).c_str());
      bad(buf);
    }

    if (key->layer < 0) {
      ++global_count[key->role];
    } else {
      per_layer[key->layer].insert(key->role);
    }
  }

  // globals exactly once
  for (const auto r : {Role::TokEmb, Role::OutNorm, Role::RopeFreqs}) {
    if (global_count[r] != 1) {
      char buf[128];
      std::snprintf(buf, sizeof(buf), "global role %s seen %d times (want 1)",
                    std::string(role_name(r)).c_str(), global_count[r]);
      bad(buf);
    }
  }

  // per-layer completeness against the kind table
  for (int l = 0; l < LAYERS; ++l) {
    const auto& have = per_layer[l];
    auto need = [&](Role r) {
      if (!have.count(r)) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "layer %d missing role %s", l, std::string(role_name(r)).c_str());
        bad(buf);
      }
    };
    for (const Role r : {Role::AttnNorm, Role::FfnNorm, Role::PostAttnNorm, Role::PostFfnNorm,
                         Role::FfnGate, Role::FfnUp, Role::FfnDown}) {
      need(r);
    }
    if (is_conv_layer(l)) {
      for (const Role r : {Role::ConvKernel, Role::ConvIn, Role::ConvOut}) need(r);
      for (const Role r : {Role::AttnQ, Role::AttnK, Role::AttnV, Role::AttnO, Role::AttnGate, Role::QNorm, Role::KNorm}) {
        if (have.count(r)) {
          char buf[160];
          std::snprintf(buf, sizeof(buf), "conv layer %d has attention role %s", l, std::string(role_name(r)).c_str());
          bad(buf);
        }
      }
    } else {
      for (const Role r : {Role::AttnQ, Role::AttnK, Role::AttnV, Role::AttnO, Role::AttnGate, Role::QNorm, Role::KNorm}) need(r);
      if (have.count(Role::ConvKernel) || have.count(Role::ConvIn) || have.count(Role::ConvOut)) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "attention layer %d has shortconv tensors", l);
        bad(buf);
      }
    }
  }

  // any leftover per-layer roles (extra)
  const std::set<Role> allowed = {Role::AttnNorm, Role::FfnNorm, Role::PostAttnNorm, Role::PostFfnNorm,
                                  Role::AttnQ, Role::AttnK, Role::AttnV, Role::AttnO, Role::AttnGate,
                                  Role::QNorm, Role::KNorm, Role::ConvKernel, Role::ConvIn, Role::ConvOut,
                                  Role::FfnGate, Role::FfnUp, Role::FfnDown, Role::Scale, Role::InputScale};
  for (const auto& [l, roles] : per_layer) {
    for (const auto r : roles) {
      if (!allowed.count(r)) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "layer %d unexpected role", l);
        bad(buf);
      }
    }
  }

  // scale/input_scale pairing: count(ffn NVFP4 weights) == count(scale) == count(input_scale)
  std::map<std::string, std::uint32_t> ffn_types;
  int n_scale = 0, n_iscale = 0;
  for (const auto& t : tensors) {
    const auto key = classify(t.name);
    if (!key) continue;
    if (key->role == Role::FfnGate || key->role == Role::FfnUp || key->role == Role::FfnDown) {
      ffn_types[std::string(std::string_view(t.name).substr(0, t.name.size() - strlen(".weight")))] = t.ggml_type;
    } else if (key->role == Role::Scale) {
      ++n_scale;
    } else if (key->role == Role::InputScale) {
      ++n_iscale;
    }
  }
  int n_fp4 = 0;
  for (const auto& [base, ty] : ffn_types) n_fp4 += (ty == GGML_NVFP4);
  if (n_fp4 != n_scale || n_fp4 != n_iscale) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "nvfp4 ffn tensors: %d, scale: %d, input_scale: %d (must be equal)", n_fp4,
                  n_scale, n_iscale);
    bad(buf);
  }

  return issues;
}

} // namespace oblinfer::arch::lfm3
