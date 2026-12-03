// Eager + graph single-sequence decoder for LFM3 (one card, f32 activations + f32 KV): the step-7
// assembly of the verified units — gather -> [norm -> (shortconv | attn) -> post-norm -> +res ->
// norm -> SwiGLU-FFN -> post-ffn-norm -> +res] x24 -> out_norm -> tied vocab GEMV -> argmax.
//
// Op order + numeric conventions pinned from llama.cpp 51ab45e3c (plan 20261202_lfm3-pack.md
// findings): q8_1-activation GEMVs, silu on the GATE branch, rope as factor-DIVIDE over the full
// 128-dim pairing span (the 1e30 factors pass the tail through), q/k RMS before rope.
//
// Graphability (step 8): token and position live in DEVICE CELLS (d_ctl[0], d_ctl[1]); the step is
// one launch sequence with no host values and no un-pinned copies, so one capture replays at every
// position. Logits/hidden readbacks are pinned and opt-in (off in the graphed bench path).
#pragma once

#include "arch/lfm3/model/weights.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <vector>

namespace oblinfer::arch::lfm3 {

class Lfm3Decoder {
 public:
  explicit Lfm3Decoder(const std::filesystem::path& gguf, int max_ctx = 4096, int device = 0);
  ~Lfm3Decoder();

  Lfm3Decoder(const Lfm3Decoder&) = delete;
  Lfm3Decoder& operator=(const Lfm3Decoder&) = delete;

  // Advance one token at the current position (device cell), return argmax id. Eager path.
  std::int32_t step(std::int32_t token);
  // Chunked prefill: q8_gemm (M=8) for projections, shortconv_chunk for conv, token-loop attention.
  void prefill(const std::vector<std::int32_t>& ids);

  // Graph mode: capture the whole step once (after a warm-up step), replay per token.
  void capture();                       // requires >=1 eager step done
  std::int32_t step_graph(std::int32_t token);
  [[nodiscard]] bool graph_ready() const noexcept { return exec_ != nullptr; }

  void set_readback(bool on);           // pinned copies of logits + hidden after each step (default on)
  [[nodiscard]] int cursor() const noexcept { return pos_; }
  [[nodiscard]] const std::vector<float>& logits() const { return hl_; }
  [[nodiscard]] const std::vector<float>& hidden() const { return hh_; }
  void reset();
  // Jump the position cursor (bench aid: replay at depth over the zero-initialised cache rows).
  void seek(int pos) { pos_ = pos; }
  [[nodiscard]] double last_step_ms() const noexcept { return step_ms_; }

 private:
  static float theta_scale_full();
  static float theta_scale_swa();

  void launch_step();  // the entire per-token sequence on s_, reading d_ctl_ (no syncs; stream-safe
                       // for eager use AND graph capture)

  const Lfm3Weights w_;
  int max_ctx_;
  int pos_ = 0;
  double step_ms_ = 0.0;
  bool readback_ = true;
  std::vector<float> hl_, hh_;

  void* ws_ = nullptr;
  float *x_, *n1_, *h_, *q_, *kraw_, *vraw_, *g_, *z_, *y_, *fg_, *fu_, *act_, *logits_;
  float *kc_ = nullptr, *vc_ = nullptr, *st_ = nullptr;
  float *sm_ = nullptr, *sl_ = nullptr, *so_ = nullptr;  // split-K attention scratch (shared)
  int maxch_ = 0;
  int* d_ctl_ = nullptr;      // [0]=token cell, [1]=pos cell, [2]=argmax scratch
  int* h_ctl_ = nullptr;      // pinned mirror of d_ctl_
  float *pin_log_ = nullptr, *pin_hid_ = nullptr;  // pinned readback staging (capturable memcpys)
  cudaStream_t s_ = nullptr;  // every launch + copy lives here (capture requires non-legacy)
  cudaGraphExec_t exec_ = nullptr;
  std::vector<int> attn_slot_;
  std::size_t kv_full_bytes_ = 0, kv_swa_bytes_ = 0, conv_bytes_ = 0;

  float* k_base(int slot) const;
  float* v_base(int slot) const;
  void gemv(const class Entry& e, const float* in, float* out, const float* rms_w = nullptr);
  void gemv_group(const Group& g, const float* in, float* out, const float* rms_w = nullptr);
  void gemm(const Entry& e, const float* x, float* y, int M);
  void gemm_group(const Group& g, const float* x, float* y, int M);
  void ensure_prefill();
  void prefill_chunk(const std::int32_t* toks, int M);

  static constexpr int kPrefillM = 512;  // whole 512 prompt in one chunk; tiles_m=4 share W via L2
  void* pws_ = nullptr;
  float *px_ = nullptr, *pn1_ = nullptr, *ph_ = nullptr, *pq_ = nullptr, *pz_ = nullptr, *py_ = nullptr,
        *pgu_ = nullptr, *pact_ = nullptr;
  int* d_toks_ = nullptr;
  int* d_pos_ = nullptr;
  float *psm_ = nullptr, *psl_ = nullptr, *pso_ = nullptr;
  // Pre-quantized activations for the prefill GEMMs: qx [kPrefillM][FFN] int8, qdx [kPrefillM][FFN/32].
  std::int8_t* pqx_ = nullptr;
  float* pqdx_ = nullptr;
};

} // namespace oblinfer::arch::lfm3
