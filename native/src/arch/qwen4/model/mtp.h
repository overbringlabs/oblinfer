// MTP drafter of the Qwen4-35B-A3B pack (plan 20261207_qwen4-slice5-engine.md, PR-5d): the checkpoint's
// single nextn block, replayed to propose candidate continuations for speculative verify.
//
// Unlike the qwen35moe drafter (a layernorm nextn block with one fc over concat([e_n, h_n])), this block is
// a full trunk decoder layer: it enters through a per-stream fc over the trunk's hyper-connection STACK and
// exits through its own final mixer, and its layer body is the same GR-wrapped QSA attention + MoE the trunk
// runs. The one structural difference from a trunk full layer is the experts: the MTP block ships them packed
// BF16 (`mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}`, no per-expert NVFP4 artifacts), so the routed
// pass is qwen35moe's bf16_moe_apply, not the NVFP4 fused table.
//
// The forward, in order (the resolved formula, vLLM qwen4_exp/mtp.py via basalt's proven mtp/forward.cpp):
//   hn  = rms(trunk_stack[HC*HIDDEN], pre_fc_norm_hidden)      (1 + w), one norm over the whole stack
//   h2[c] = fc_hidden @ hn[c*HIDDEN]                            per stream, [HIDDEN] -> [HIDDEN], HC streams
//   en  = rms(embed[draft_token], pre_fc_norm_embedding)        (1 + w)
//   e2  = fc_embedding @ en                                     [HIDDEN]
//   s[c]  = fp32(bf16(h2[c] + e2))                              the drafter stack, e2 broadcast to every stream
//   gr_read(mtp.layers.0.attn_hyper_connection) -> mixed, inject
//   QSA full-attention layer (self_attn + indexer) over the drafter's own cache at `pos` -> y
//   gr_write(y, inject)
//   gr_read(mtp.layers.0.mlp_hyper_connection) -> mixed2, inject2
//   packed-BF16 MoE (router top-8 + shared expert) -> moe_out
//   gr_write(moe_out, inject2)
//   gr_read(mtp.hyper_connection_mixer, no inject) -> head_in
//   draft = argmax(lm_head . head_in)
//
// The trunk artifacts it borrows but never owns are the embedding table and the NVFP4 lm_head; the MTP block
// itself (dense slots + packed experts) is uploaded whole onto span 0 by the expert-parallel planner, so the
// drafter runs entirely on the arena's first device - no hop, no peer access, exactly like qwen35moe's
// accept-loop drafter. Everything is FP32 on the device; the weights stay in their stored BF16.
//
// Prefill fills the drafter cache by calling draft() teacher-forced once per prompt position: the row it
// appends is a function of (trunk stack at p, token at p+1) and nothing else, and the draft token it also
// produces is simply ignored until the real chain begins. (A K/V-append-only fill_row is a later speed slice.)
//
// draft_chain() runs n drafts of one chain: row 0 takes the trunk stack and the seed token; rows i>0 take the
// previous row's final residual (the stack the layer hands on, not the trunk's) and the token that row
// drafted. This is the self-fed sequence the spec_depth gate scores against the trunk's greedy continuation.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <cuda_bf16.h>

#include "arch/qwen4/kernels/gr/gr.h"
#include "arch/qwen4/model/uploader.h"

namespace oblinfer::arch::qwen4 {

class MtpDrafter {
 public:
  MtpDrafter();
  ~MtpDrafter();
  MtpDrafter(const MtpDrafter&) = delete;
  MtpDrafter& operator=(const MtpDrafter&) = delete;

  // Resolves the arena's MTP placements (all on span 0), builds the (1 + w) fp32 views of the fc norms, and
  // allocates the drafter's own single-layer BF16 cache (`max_pos` deep) plus its FP32 activations. `max_pos`
  // must fit the capacity the uploader priced. Returns false + error on any failure; throws nothing.
  bool init_from_arena(const TextArena& arena, int max_pos, std::string* error);

  // One draft. `trunk_stack` is the [HC_COUNT*HIDDEN] FP32 residual that enters fc_hidden (the trunk's stack
  // for row 0, the previous row's residual for a chain); `draft_token` supplies the embedding half; `pos` is
  // the drafter cache row. Appends the row, runs the block, writes the greedy draft token to `next_token`,
  // and leaves the block's final residual in the chain buffer for the next row.
  bool draft(const float* trunk_stack, int draft_token, int pos, int* next_token, std::string* error);

  // n self-fed drafts of one chain starting at cache row `pos`. tokens[0] is the first draft; row i reads
  // row i-1's residual and its drafted token. Returns the number of drafts completed (== n on success).
  int draft_chain(const float* trunk_stack, int seed_token, int pos, int n, std::vector<int>& tokens,
                  std::string* error);

  // The chain buffer (the last draft's final residual) - the hidden input a subsequent row reads.
  const float* chain_stack() const { return chain_; }

  void reset();  // zeroes the drafter cache selection state for a fresh sequence
  int max_pos() const { return max_pos_; }

 private:
  void* ptr(const std::string& name) const;                  // span-0-resolved placement
  const float* f32(const std::string& name, bool plus_one);  // lazy fp32 view of a bf16 tensor

  void fc_input(const float* trunk_stack, int draft_token);  // hn/h2/en/e2 -> s_ (the drafter stack)
  void gr_read(const std::string& base, bool with_inject, float* mixed, float* inject);
  void gr_write(const float* block_out, const float* inject);
  void qsa_layer(int pos);   // self_attn + QSA over the drafter cache, reads mixed_ -> y_
  void moe();                // packed BF16 routed experts + shared expert, reads mixed2_ -> moe_out_

  const TextArena* arena_ = nullptr;
  std::map<std::string, const PlacedTensor*> placed_;
  std::map<std::string, float*> f32_;
  int dev0_ = 0, max_pos_ = 0;

  // stack + staging (span 0)
  float* s_ = nullptr;       // [HC*HIDDEN] the drafter stack, in place through the gr writes
  float* chain_ = nullptr;   // [HC*HIDDEN] the block's final residual, handed to the next chain row
  float* hn_ = nullptr;      // [HC*HIDDEN] normed input stack (fc_hidden operand)
  float* h2_ = nullptr;      // [HC*HIDDEN] fc_hidden output, per stream
  float* emb_ = nullptr;     // [HIDDEN] embedding row of the draft token
  float* en_ = nullptr;      // [HIDDEN] normed embedding (fc_embedding operand)
  float* e2_ = nullptr;      // [HIDDEN] fc_embedding output
  float* mixed_ = nullptr;   // [HIDDEN] gr_read mixed (attention input)
  float* mixed2_ = nullptr;  // [HIDDEN] gr_read mixed (mlp input)
  float* y_ = nullptr;       // [HIDDEN] sublayer output before write
  float* inject_ = nullptr;  // [HC]
  float* inject2_ = nullptr; // [HC]
  kernels::GrWorkspace gr_ws_{};

  // QSA activations + the drafter's own single-layer BF16 cache
  float* qgate_ = nullptr;    // [Q_PROJ_ROWS]
  float* q_attn_ = nullptr;   // [Q_DIM]
  float* gate_attn_ = nullptr;
  float* k_ = nullptr, *v_ = nullptr;  // [KV_DIM]
  float* attn_out_ = nullptr;          // [Q_DIM]
  float* idxqk_ = nullptr;             // [IDX_HEADS*IDX_DIM + IDX_DIM]
  __nv_bfloat16* k_cache_ = nullptr;   // [max_pos][KV_DIM]
  __nv_bfloat16* v_cache_ = nullptr;
  __nv_bfloat16* idx_cache_ = nullptr; // [max_pos][IDX_DIM]
  float* scores_ = nullptr;            // [max_pos/IDX_R]
  int* sel_ = nullptr;                 // [IDX_TOPK_BLOCKS]
  int* n_sel_ = nullptr;               // [1]

  // MoE (packed BF16)
  float* moe_out_ = nullptr;    // [HIDDEN]
  float* shared_out_ = nullptr; // [HIDDEN]
  float* shared_h_ = nullptr;   // [SHARED_INTER]
  float* shared_up_ = nullptr;  // [SHARED_INTER]
  float* router_logits_ = nullptr;
  int* ids_ = nullptr;          // [TOP_K]
  float* weights_ = nullptr;    // [TOP_K]
  float* gate_scalar_ = nullptr;
  float* moe_scratch_ = nullptr;  // [TOP_K*MOE_INTER] bf16_moe_apply scratch_h

  // head
  float* logits_dev_ = nullptr;
  std::vector<float> logits_host_;

  std::vector<std::pair<int, void*>> allocs_;
};

}  // namespace oblinfer::arch::qwen4
