// Tensor names of the Qwen4-35B-A3B pack (RadixArk NVFP4 export), parsed into typed keys.
//
// One exporter publishes this architecture: model.language_model.* trunk, numbered per-expert NVFP4 weights
// with input_scale, a 128-shard FP8 PLE table under layers.1, hyper-connection (GR) tensors around every
// sublayer, a QSA indexer on the full-attention layers, and an MTP block whose experts are packed. The
// checkpoint carries no per-layer input/post_attention norms and no final text norm - the hyper-connection's
// hc_norm covers both - so the classifier rejects those names rather than guessing.
//
// Host-only: no CUDA, no core/ headers, so the name tests run everywhere. Header-only packs compile
// this translation unit on every build (see CMakeLists.txt).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "arch/qwen4/model/model_data.h"

namespace oblinfer::arch::qwen4 {

enum class Role : std::uint8_t {
  Norm,       // q/k norm, GDN norm (this pack has no per-layer input/post norms)
  GdnParam,   // A_log, dt_bias
  Dense,      // a quantized or plain dense projection (attention, GDN)
  Router,     // mlp.gate: the router scores
  SharedExpert,
  Expert,     // one routed expert, or a packed expert tensor (expert == -1)
  HyperConnection,  // GR: hc_norm, block inject, input-mix up/down, on one of the three mixers
  QsaIndexer,       // block-sparse attention indexer: q/k layernorms + index_qk_proj
  Ple,              // PLE block: conv/proj/norms + ngram table shards and metadata
  Embedding,
  Head,
  Mtp,        // MTP glue: fc_embedding, fc_hidden, pre_fc_norm_embedding, pre_fc_norm_hidden
  Vision,     // model.visual.* catch-all; the shared Qwen3-VL tower loader consumes the raw names
};

enum class Projection : std::uint8_t {
  None,
  InQkv, InZ, InA, InB, OutProj, Conv1d, ALog, DtBias,
  QProj, KProj, VProj, OProj, QNorm, KNorm,
  GateProj, UpProj, DownProj, GateUpProj,  // GateUpProj: packed gate and up rows in one tensor
  Router, SharedGate, LmHead,
  HcNorm, HcBlockInject, HcMixUp, HcMixDown,  // hyper-connection mixer tensors
  IndexQk,                                    // indexer.index_qk_proj
  PleConv, PleKey, PleValue, PleNormConv, PleNormKey, PleNormQuery,
  PleTable,  // ngram_embedding shard weight, or the table's single FP8 scale
  PleMeta,   // layer_multipliers, ngram_heads_offsets, ngram_heads_vocab_sizes (no artifact suffix)
  FcEmbedding, FcHidden, PreFcNormEmbedding, PreFcNormHidden,  // MTP glue
};

enum class Artifact : std::uint8_t { Weight, WeightScale, WeightScale2, InputScale };

struct TensorName {
  Role role = Role::Dense;
  Projection projection = Projection::None;
  Artifact artifact = Artifact::Weight;
  int layer = -1;   // LAYERS for the MTP block, -1 for model-level tensors
  int expert = -1;  // routed expert id; -1 for a packed tensor or a non-expert tensor
  int shard = -1;   // PLE ngram table shard (0..SPLIT_NGRAM_PARTS-1); -1 elsewhere
  int mixer = -1;   // hyper-connection side: 0 attn, 1 mlp, -1 model-level mixer
  bool mtp = false;

  bool operator==(const TensorName&) const = default;
};

// Nullopt for a name this pack does not know: an unknown projection, a missing or unknown artifact, or a
// prefix that belongs to another architecture.
std::optional<TensorName> parse_tensor_name(std::string_view name);

}  // namespace oblinfer::arch::qwen4