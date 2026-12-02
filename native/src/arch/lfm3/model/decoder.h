// Eager single-sequence decoder for LFM3 (one card, f32 activations + f32 KV): the step-7 assembly
// of the verified units — gather -> [norm -> (shortconv | attn) -> post-norm -> +res -> norm ->
// SwiGLU-FFN -> post-ffn-norm -> +res] x24 -> out_norm -> tied vocab GEMV -> argmax.
//
// Op order pinned from llama.cpp 51ab45e3c lfm3.cpp in the step-6 findings (plan
// 20261202_lfm3-pack.md): silu on the GATE branch, rope over all 128 head dims, q/k RMS before rope,
// full layers rotate with the loaded freqs tensor, swa layers compute pow(freq_base_swa, -i/64).
// Gate for this step is greedy-token identity against a llama.cpp anchor run on this box with
// f32 KV, fa off, temp 0 — correctness first; CUDA graphs and the KV dtype decision land in step 8.
#pragma once

#include "arch/lfm3/model/weights.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <vector>

namespace ingine::arch::lfm3 {

class Lfm3Decoder {
 public:
  // Loads via Lfm3Weights and reserves KV caches for max_ctx positions (swa layers keep 256-rings).
  explicit Lfm3Decoder(const std::filesystem::path& gguf, int max_ctx = 4096, int device = 0);
  ~Lfm3Decoder();

  Lfm3Decoder(const Lfm3Decoder&) = delete;
  Lfm3Decoder& operator=(const Lfm3Decoder&) = delete;

  // Advance one token at the internal cursor (0-based position of THIS token), return argmax id.
  std::int32_t step(std::int32_t token);
  void prefill(const std::vector<std::int32_t>& ids) { for (const auto t : ids) step(t); }

  [[nodiscard]] int cursor() const noexcept { return pos_; }
  [[nodiscard]] const std::vector<float>& logits() const { return hl_; }  // host copy after last step
  [[nodiscard]] const std::vector<float>& hidden() const { return hh_; }  // out_norm output, last step
  void reset();
  [[nodiscard]] double last_step_ms() const noexcept { return step_ms_; }

  // host rope scale per llama.cpp: powf(base, -2/128); full layers divide by the factor tensor
  static float theta_scale_full();
  static float theta_scale_swa();

 private:
  // one q8/nvfp4 GEMV dispatch over loaded planes (f32-stored linear roles are rejected)
  void gemv(const Entry& e, const float* in, float* out);
  float* k_base(int slot) const;  // slot: 0..NUM_FULL-1 full rows, NUM_FULL.. ring rows
  float* v_base(int slot) const;

  const Lfm3Weights w_;
  int max_ctx_;
  int pos_ = 0;
  double step_ms_ = 0.0;
  std::vector<float> hl_, hh_;

  void* ws_ = nullptr;
  float *x_, *n1_, *h_, *q_, *kraw_, *vraw_, *g_, *z_, *y_, *fg_, *fu_, *act_, *logits_;
  float *kc_ = nullptr, *vc_ = nullptr, *st_ = nullptr;
  std::vector<int> attn_slot_;  // layer -> cache slot (-1 conv)
  std::size_t kv_full_bytes_ = 0, kv_swa_bytes_ = 0, conv_bytes_ = 0;
};

} // namespace ingine::arch::lfm3
