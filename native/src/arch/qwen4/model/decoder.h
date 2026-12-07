// Decoder of the Qwen4-35B-A3B pack: one token per step, greedy sampling, expert-parallel arenas.
// This is the correctness path (PR-5c-i): eager launches on the legacy stream, the MoE hop through
// pinned slots with events exactly like qwen35moe's step, and the router's scalar read back to the
// host. The verify block, chunked prefill, the decode graph and the banded/quantized KV cache are
// later sub-slices (plan 20261207_qwen4-slice5-engine.md); the KV cache here is BF16 contiguous,
// which caps the serving depth until the q8_0 path lands.
//
// Weights come from a loaded TextArena (uploader.h): the `placed` table gives every tensor's span and
// offset, resolved once at init. The residual is the hyper-connection STACK: x_ is [hc*HIDDEN] fp32
// (4 streams), and every sublayer is wrapped by gr_read/gr_write (kernels/gr). The PLE block runs at
// the start of layer 1 (ple_layer_ids [2] is 1-based - modeling_qwen4_exp.py:1265 indexes layer_idx+1):
// a host gather through PleStore, FP8 dequant, the key/value projections, and ple_mix adding into the
// stack in place. The full-attention layers run the QSA chain (kernels/qsa) over BF16 contiguous
// caches (main K/V [max_pos, KV_HEADS, HEAD_DIM] and the indexer raw-key cache [max_pos, 128] per
// full layer, all on span 0); the linear layers reuse the shared GDN kernels with BF16 dense GEMVs.
//
// Gamma provenance (L-20261207-01): two norm families with opposite conventions. Qwen4ExpTextRMSNorm
// (hc_norm, q/k_norm, indexer layernorms, PLE norms, pre_fc_norm) stores the RAW delta w and applies
// (1 + w): the GR and indexer kernels fold it internally on the bf16 values, the attention qk-norm and
// PLE mixer take an fp32 view with the one folded (Decoder::f32(name, true)). Qwen4ExpTextRMSNormGated
// (the GDN `norm`) is init to ones and multiplies PLAIN, so its stored weight is the full multiplier
// (~0.95, sampled) — f32(name, false), never +1 (a +1 there nearly doubles the GDN output).
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <cuda_bf16.h>

#include "arch/qwen4/kernels/gr/gr.h"
#include "arch/qwen4/model/uploader.h"

namespace oblinfer::arch::qwen4 {

class Decoder {
 public:
  Decoder();
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  // Resolves the arena's placements, builds the fused expert tables, allocates activations, states
  // and the BF16 caches. `max_pos` must fit the capacity the uploader priced. Throws nothing: false
  // + error on any failure.
  bool init(const TextArena& arena, int max_pos, std::string* error);

  // One greedy decode step: token at index `pos` in, next token out. Eager, host-argmax.
  bool step(int token, int pos, int* next_token, std::string* error);

  // Clears the recurrence, conv and PLE state for a fresh sequence (caches are overwritten by pos).
  void reset_state();

  // PR-5c-ii de-risk: capture the head region (final mixer gr_read -> lm_head gemv -> device argmax) into a
  // CUDA graph on a named stream, replay it, and check the replayed argmax equals the eager one. No position
  // and no cross-device hop, so it isolates the question "are qwen4's kernels graph-capturable at all" from
  // the harder splice/patch problems. Returns false with the reason if capture/instantiate/replay fails.
  bool graph_probe(int pos, std::string* error);

  // PR-5c-ii hop de-risk: capture one MoE layer's moe() (which contains the cross-device hop) inline on a
  // named stream, replay, and compare moe_out_ to the eager result. If the peer half (launched on s1_/dev1_)
  // is dropped at capture, the replay loses it and differs - proving the child-graph splice is mandatory.
  bool hop_probe(std::string* error);

  // PR-5c-ii full-step capture de-risk: run the whole GPU body (embed -> 40 layers -> mixer -> head -> argmax)
  // eagerly at (pos, token) for a reference argmax, then capture the identical enqueue_body on a named stream,
  // instantiate, replay, and check the replayed argmax equals the eager one. This is the fixed-position case
  // (no position patching yet): it proves the full step - PLE gather at capture time, every layer, the inline
  // cross-device hop, the head - captures and replays as one graph. Returns false with the reason on any step.
  bool full_capture_probe(int pos, int token, std::string* error);

  // The last step's logits (host, VOCAB).
  const std::vector<float>& logits() const { return logits_host_; }
  int max_pos() const { return max_pos_; }
  int primary_device() const { return dev0_; }

  // The trunk's final hyper-connection stack after the last layer's mlp write, pre-final-mixer - exactly the
  // [HC_COUNT*HIDDEN] FP32 residual the MTP drafter feeds its fc_hidden. Valid until the next step() overwrites
  // it, so the MTP reads it right after the step that produced it.
  const float* stack() const { return s_; }

 private:
  void* ptr(const std::string& name) const;             // span-0-resolved placement
  float scalar(const std::string& name, float fallback) const;
  const float* f32(const std::string& name, bool plus_one);  // lazy fp32 view of a bf16 tensor

  void ple_stage(int token);                             // gather + dequant + projections + mix
  void dump_bin(const char* file, const void* buf, std::size_t bytes);  // QWEN4_DUMP bisection hook
  void gr_read(const std::string& base, bool with_inject, float* mixed, float* inject);
  void gr_write(const float* block_out, const float* inject);  // writes back into s_ in place
  void linear_layer(int l);
  void full_layer(int l, int pos);
  void moe(int l);

  // PR-5c-ii: the step's GPU body (embed -> 40 layers -> mixer -> head -> argmax) enqueued on st_, with no
  // host syncs and no dumps. step() wraps it with the host-side token write / logits read / drain; the graph
  // capture wraps it with cudaStreamBeginCapture/EndCapture. Reads token from token_dev_, writes argmax_dev_.
  void enqueue_body(int pos, int token);

  const TextArena* arena_ = nullptr;
  bool dump_step0_ = false;  // QWEN4_DUMP active for the current pos-0 step
  int dump_pos_ = -1, dump_tok_ = -1;
  std::map<std::string, const PlacedTensor*> placed_;
  std::map<std::string, float> scalars_;
  std::map<std::string, float*> f32_;

  int dev0_ = 0, dev1_ = 0, max_pos_ = 0;

  // stream state + per-sublayer staging (span 0)
  float* s_ = nullptr;        // [hc*HIDDEN] the GR stack, in place through ple_mix and writes
  float* h_ = nullptr;        // [HIDDEN] gr_read mixed (sublayer input)
  float* h2_ = nullptr;       // [HIDDEN] mlp-side mixed
  float* y_ = nullptr;        // [HIDDEN] sublayer output before write
  float* inject_ = nullptr;   // [hc]
  kernels::GrWorkspace gr_ws_{};

  // GDN
  float* qkv_ = nullptr, *qkv2_ = nullptr, *z_ = nullptr, *a_ = nullptr, *b_ = nullptr;
  float* beta_ = nullptr, *g_ = nullptr, *gout_ = nullptr;
  float* gdn_state_ = nullptr;   // [NUM_LINEAR_LAYERS][v_heads][k_dim][v_dim]
  float* conv_state_ = nullptr;  // [NUM_LINEAR_LAYERS][CONV_K-1][LIN_CONV_DIM]

  // full attention (fp32 activations)
  float* qgate_ = nullptr;       // [2*Q_DIM]
  float* q_attn_ = nullptr, *gate_attn_ = nullptr;  // [Q_DIM] each
  float* k_ = nullptr, *v_ = nullptr;               // [KV_DIM]
  float* attn_out_ = nullptr;                        // [Q_DIM] gated attend result
  float* idxqk_ = nullptr;                           // [640] indexer raw q|k
  // BF16 contiguous caches, one slab per full-attention layer, span 0. K and V are separate slabs
  // with row stride KV_DIM - exactly the two pointers qsa_attend takes.
  __nv_bfloat16* k_cache_ = nullptr;  // [NUM_FULL][max_pos][KV_DIM]
  __nv_bfloat16* v_cache_ = nullptr;
  __nv_bfloat16* idx_cache_ = nullptr;  // [NUM_FULL][max_pos][IDX_DIM]
  float* scores_ = nullptr;             // [NUM_FULL][max_pos/IDX_R]
  int* sel_ = nullptr;                  // [NUM_FULL][IDX_TOPK_BLOCKS]
  int* n_sel_ = nullptr;                // [NUM_FULL]

  // PLE host path
  PleStore* ple_ = nullptr;             // borrowed from the arena
  void* ple_staging_host_ = nullptr;    // pinned [PLE_EMBED_DIM] raw FP8 rows
  std::uint8_t* ple_staging_dev_ = nullptr;
  __nv_bfloat16* ple_e_ = nullptr;      // [PLE_EMBED_DIM] dequantized
  float* ple_e32_ = nullptr;            // fp32 view for the GEMVs
  float* ple_k32_ = nullptr;            // [PLE_STREAM_HIDDEN] key_proj out
  float* ple_v32_ = nullptr;            // [PLE_EMBED_DIM] value_proj out
  __nv_bfloat16* ple_k_ = nullptr;      // bf16 for ple_mix
  __nv_bfloat16* ple_v_ = nullptr;
  __nv_bfloat16* ple_conv_state_ = nullptr;  // [PLE_CONV_STATE][PLE_STREAM_HIDDEN]
  __nv_bfloat16* ple_c_record_ = nullptr;    // [PLE_MAX_STEP_TOKENS][PLE_STREAM_HIDDEN]
  float* ple_ws_ = nullptr;                    // gate scratch for T=1
  std::size_t ple_ws_bytes_ = 0;
  NgramHistory ple_hist_ = NgramHistory::start(EOS_TOKEN_ID);

  // MoE
  float* moe_out_ = nullptr, *shared_out_ = nullptr, *shared_h_ = nullptr, *shared_up_ = nullptr;
  float* router_logits_ = nullptr;
  int* ids_dev_ = nullptr;
  float* weights_dev_ = nullptr;
  float* gate_scalar_ = nullptr;      // [1] shared_expert_gate logit
  // The fused expert tables use qwen35moe's kernel ABI (same NVFP4 dialect); the layout stays
  // file-local to the .cu so this header does not pull another pack's kernels in.
  void* fused_host_[2] = {nullptr, nullptr};   // std::vector<FusedExpertLayer>* per span
  void* fused_dev_[2] = {nullptr, nullptr};
  float* fscratch_gate_[2] = {nullptr, nullptr};
  float* fscratch_up_[2] = {nullptr, nullptr};
  float* fscratch_down_[2] = {nullptr, nullptr};
  int experts_on_first_ = 0;

  // hop: pinned host slots (2-deep by layer parity) + one peer stream; a cross-device cudaMemcpy is
  // ordered against the source device only, so every peer-side transfer rides s1_.
  struct Exchange;
  Exchange* pinned_ = nullptr;
  cudaStream_t s1_ = nullptr;
  // PR-5c-ii hop choreography: per-slot events replace the synchronous hop memcpys. ev_x_[i] marks the home
  // D2H of (h2_/ids/weights) into pinned slot i done (the peer waits it before its H2D); ev_y_[i] marks the
  // peer D2H of its expert result into slot i done (the home waits it before the merge). Indexed by l&1, the
  // same parity as the pinned slots, so a slot is never reused before its peer read has been waited on.
  cudaEvent_t ev_x_[2] = {nullptr, nullptr};
  cudaEvent_t ev_y_[2] = {nullptr, nullptr};
  // PR-5c-ii capture: st_ is the stream every step kernel is enqueued on. Eager uses the legacy stream
  // (nullptr); enqueue_graph sets it to the capture stream so the whole step lands in one graph.
  cudaStream_t st_ = nullptr;
  cudaStream_t graph_stream_ = nullptr;
  float* peer_x_ = nullptr, *peer_h_ = nullptr, *peer_up_ = nullptr, *peer_out_ = nullptr;
  int* peer_ids_ = nullptr;
  float* peer_weights_ = nullptr;

  // head
  float* logits_dev_ = nullptr;
  int* argmax_dev_ = nullptr;  // device argmax of the logits (PR-5c-ii: graph-capturable greedy, no host scan)
  int* token_dev_ = nullptr;   // the step's input token on device (PR-5c-ii: embed reads it, capture-safe)
  std::vector<float> logits_host_;

  std::vector<void*> allocs_;          // device buffers, freed in ~Decoder per their card
  std::vector<std::pair<int, void*>> alloc_dev_;
};

}  // namespace oblinfer::arch::qwen4
