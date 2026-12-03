// Tensor-name classifier for Nemotron-H checkpoints (Lightning, Bolt, MTP, DFlash).
#pragma once

#include <string_view>

namespace oblinfer::arch::nemotron_h {

enum class TensorKey {
  Skip,
  Embed,
  LmHead,
  FinalNorm,
  LayerNorm,
  MambaNorm,
  MambaALog,
  MambaD,
  MambaDtBias,
  MambaConvWeight,
  MambaConvBias,
  MambaInProj,
  MambaOutProj,
  AttnQ,
  AttnK,
  AttnV,
  AttnO,
  AttnNorm,
  RouterGate,
  RouterBias,
  ExpertUp,
  ExpertDown,
  SharedUp,
  SharedDown,
  MtpENorm,
  MtpHNorm,
  MtpEHProj,
  MtpAttnQ,
  MtpAttnK,
  MtpAttnV,
  MtpAttnO,
  MtpNorm,
  MtpRouterGate,
  MtpExpertUp,
  MtpExpertDown,
  // Bolt-only latent MoE projections (llama.cpp MOE_LATENT_DOWN/UP): experts run in a 1024-d latent space.
  MoeLatentDown,
  MoeLatentUp
};

enum class ScaleKind { None, Weight, Weight2, Input, K, V };

struct TensorInfo {
  TensorKey key;
  ScaleKind scale;
  int layer;
  int expert;
  int mtp_layer;
};

TensorInfo classify_tensor(std::string_view name);

}  // namespace oblinfer::arch::nemotron_h
