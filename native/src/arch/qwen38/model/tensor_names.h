// Tensor names of the Qwen3.5/3.8 dense-hybrid family (qwen3_5_text), parsed into typed keys.
//
// All three published 27B exports share one name grammar:
//   nvidia/Qwen3.6-27B-NVFP4        2,194 tensors
//   nvidia/Qwen3.8-27B-NVFP4-QAD    2,304 tensors
//   RadixArk/DaisyRose-27B-NVFP4    2,194 tensors
// Every name is model.language_model.* (64 layers, 3 linear + 1 full attention), lm_head.*,
// model.visual.* (333-tensor tower) or mtp.* (a one-layer block).
//
// The exports differ in two ways, both checkpoint properties the loader must know, neither a
// grammar difference:
//   - the MTP variant: native (mtp.fc plus the three glue tensors, 15 tensors) or grafted
//     (QAD ships no mtp.fc and no glue, 11 tensors; the fc adapter is grafted from a sibling);
//   - which projections store NVFP4 (weight plus weight_scale plus weight_scale_2) versus FP8
//     (weight plus weight_scale). In the QAD export the split varies from layer to layer within
//     one projection (38 NVFP4, 10 FP8 on in_proj_qkv, in_proj_z and out_proj).
// So the classifier maps every tensor onto one set of keys and the quantization format is read
// off the artifacts a tensor actually ships, never assumed from its projection.
//
// Host-only: no CUDA, no core/ headers, so the name tests run everywhere.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "arch/qwen38/model/model_data.h"

namespace oblinfer::arch::qwen38 {

// The MTP block the checkpoint ships. The loader picks the drafter glue from this.
enum class MtpVariant : std::uint8_t { Unknown, Native, Grafted };

enum class Role : std::uint8_t {
  Norm,       // input/post attention layer norms, q/k norm, GDN norm, final norm, MTP norms
  GdnParam,   // A_log, dt_bias
  Dense,      // a quantized or plain dense projection (attention, GDN, MLP, MTP layer, mtp.fc)
  Embedding,
  Head,       // lm_head
  Vision,     // model.visual.*: classified so the loader skips the tower deliberately
};

enum class Projection : std::uint8_t {
  None,
  // full attention
  QProj, KProj, VProj, OProj, QNorm, KNorm,
  // linear attention (GDN)
  InQkv, InZ, InA, InB, OutProj, Conv1d, ALog, DtBias, GdnNorm,
  // dense MLP
  GateProj, UpProj, DownProj,
  // model-level
  NormIn, NormOut, FinalNorm, EmbedTokens, LmHead,
  // MTP
  MtpFc, MtpNorm, MtpPreFcEmbedding, MtpPreFcHidden,
  Vision,
};

enum class Artifact : std::uint8_t { Weight, WeightScale, WeightScale2, InputScale };

struct TensorName {
  Role role = Role::Dense;
  Projection projection = Projection::None;
  Artifact artifact = Artifact::Weight;
  int layer = -1;   // 0..LAYERS-1 for the trunk, LAYERS for the MTP block, -1 for model-level
  bool mtp = false;

  bool operator==(const TensorName&) const = default;
};

// Nullopt for a name this pack does not know: a suffix outside the four artifacts, a layer
// outside the shape's range, self_attn on a linear-attention layer (or vice versa), an MTP
// layer number past MTP_LAYERS, or a prefix that belongs to another architecture.
std::optional<TensorName> parse_tensor_name(std::string_view name);

// Native when the set carries mtp.fc, Grafted when it carries mtp.layers but no mtp.fc, Unknown
// when it carries no MTP tensors at all. Cheap, O(names) with one pass.
MtpVariant detect_mtp_variant(std::span<const std::string> names);

}  // namespace oblinfer::arch::qwen38
