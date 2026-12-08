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
#include <cuda_runtime.h>

#include "arch/qwen4/kernels/gr/gr.h"
#include "arch/qwen4/kernels/head/lmhead_jmeans.h"
#include "arch/qwen4/model/uploader.h"

namespace oblinfer::arch::qwen4 {

// PR-5c-ii position patching. The rope / QSA / KV-append kernels take their position-derived values by value,
// so a captured node bakes the position that was current at capture time; a replay at a different position must
// rewrite them. Each pos-bearing launch is recorded as one kernel node plus the list of int fields inside its
// argument struct, each with how it derives from the position:
//   POS                       value = pos                       (rope angle, KV row)
//   POS_PLUS_1                value = pos + 1                   (QSA n_kv: keys 0..pos inclusive)
//   POS_PLUS_1_DIV_R          value = (pos + 1) / IDX_R         (indexer complete blocks)
//   POS_PLUS_1_DIV_R_MUL_R    value = ((pos + 1) / IDX_R)*IDX_R (tail_start: first unindexed key)
// The capture opens a window around a launch, takes the node it appended, and verifies the node holds the
// recorded argument - so a launch that dropped out of the capture cannot pass unnoticed.
struct PosField {
  std::size_t offset;  // byte offset of the int field within the argument struct
  enum Derive { POS, POS_PLUS_1, POS_PLUS_1_DIV_R, POS_PLUS_1_DIV_R_MUL_R } derive;
};

struct PosNode {
  cudaGraphNode_t node = nullptr;
  cudaKernelNodeParams params{};  // func/grid/block as captured; kernelParams and extra cleared
  std::vector<char> bytes;        // the captured argument struct, fields rewritten in place per replay
  std::vector<PosField> fields;
};

class Qwen4GraphCapture {
 public:
  void begin(cudaStream_t stream);
  // `expected` is the number of nodes the launch must append (one kernel per pos-bearing wrapper). A mismatch
  // throws - the capture did not do what the caller asked, which is the signal to run eagerly.
  void end(cudaStream_t stream, const void* args, std::size_t size, std::vector<PosField> fields, int expected = 1);
  std::vector<PosNode> take() { return std::move(pos_nodes_); }

 private:
  std::size_t window_ = 0;
  bool open_ = false;
  std::vector<PosNode> pos_nodes_;
};

// Rewrites every recorded field to its value at `pos` and pushes it into the live executable. Returns false with
// the reason on the first node that refuses the patch. The caller must have drained the previous replay first.
bool patch_positions(cudaGraphExec_t exec, std::vector<PosNode>& nodes, int pos, std::string* error);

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

  // The maximum verify width step_batch handles in one block: the mma N dimension of the exact-argmax head
  // (lm_head_ids accepts B in 1..8). A wider speculative block loops two calls.
  static constexpr int kVerifyMax = 8;

  // PR-5c-ii batched verify forward: process n tokens (ids[0..n-1]) at positions pos..pos+n-1 in ONE
  // forward, advancing the KV/GDN/conv/GR/PLE-hist caches causally, and emit n greedy ids from one batched
  // lm_head_ids over the collected head_in rows. n is 1..kVerifyMax. This is the speculative-decode verify
  // primitive (the multi-hundreds lever): the target checks n draft candidates in one pass instead of n
  // serial steps. Increment 1 loops the per-token body (correct by construction) and batches only the head;
  // the per-layer GEMVs become batched in the next increment, validated by the same "batched == n serial
  // greedy" gate. Returns false + error on any CUDA failure or n out of range.
  bool step_batch(const int* ids, int n, int pos, int* next_tokens, std::string* error);

  // PR-5c-ii SpecLoop (skeleton): speculative decoding with a model-free context-lookup drafter + the
  // step_batch verify. From `seed`, generate n_tokens tokens by repeatedly drafting up to kVerifyMax-1
  // continuations (the tokens that followed the longest earlier match of the recent suffix), verifying the
  // block in ONE step_batch, and accepting the longest prefix the target agrees with plus the target's
  // correction. Because the verify is exact, the output is LOSSLESS - identical to the pure greedy sequence,
  // which the gate asserts. Returns false on any step_batch failure. Serving wiring is a follow-on; the
  // QWEN4_SPEC gate drives this directly.
  bool spec_generate(int seed, int n_tokens, std::vector<int>* out, std::string* error);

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

  // PR-5c-ii position-patch de-risk: capture the body at cap_pos (recording its position-bearing nodes), then
  // replay that SAME graph patched to a different position rep_pos, and check the replayed argmax equals an
  // eager body at rep_pos. This is the real decode-graph question - can one captured step be reused across
  // positions by rewriting the baked position fields. cap_pos and rep_pos must sit in the same qsa_score grid
  // bucket so the launch grids match (rep_pos = cap_pos + 1 is always safe); grid patching for cross-bucket
  // replays is the integration slice. Uses a fixed token so only the position varies. Returns false with the
  // reason on any step.
  bool full_patch_probe(int cap_pos, int rep_pos, std::string* error);

  // PR-5c-ii decode-graph integration: greedy-decode `n` tokens through ONE captured graph - eager for the
  // first few positions (n_complete 0, no qsa_score node to patch), then capture at the first scored position
  // and replay it, patching the position each step, for the rest. The FNV-1a seq-hash over the greedy ids must
  // equal the pure-eager baseline's, and the wall time is the tg win the whole capture exists for. Assumes one
  // qsa_score grid bucket (n small enough that the grid never changes); cross-bucket recapture is the follow-on
  // slice. Returns false with the reason if the graph deviates from eager or any CUDA step fails.
  bool graph_decode_probe(int n, std::string* error);

  // The last step's logits (host, VOCAB).
  const std::vector<float>& logits() const { return logits_host_; }
  int max_pos() const { return max_pos_; }
  int primary_device() const { return dev0_; }

  // PR-5e quality gate: toggle the MXFP6 dispatch at runtime (only meaningful when QWEN4_DENSE_MXFP6 built the
  // planes; mxfp6_ready() reports that). Lets one decoder score BF16 vs MXFP6 on the same sequence.
  bool mxfp6_ready() const { return mxfp6_ready_; }
  void set_use_mxfp6(bool u) { use_mxfp6_ = u && mxfp6_ready_; }
  bool mxfp8_ready() const { return mxfp8_ready_; }
  void set_use_mxfp8(bool u) { use_mxfp8_ = u && mxfp8_ready_; }

  // PR-5f: the jmeans MXFP6 exact-argmax lm_head. QWEN4_LM_JMEANS builds the side table at init and
  // auto-enables the exact head; lm_jmeans_ready()/use_lm_jmeans() let a gate re-verify state. The
  // batched-verify forward (step_batch) calls lm_head_ids() with up to 8 h-rows in one exact scan -
  // B<=8 is the mma's N dimension; more rows split into B=8 calls. The head emits ids only (no
  // logits buffer): full-logit modes keep the BF16 reference path.
  bool lm_jmeans_ready() const { return lm6_.rows > 0; }
  bool using_lm_jmeans() const { return use_lm_jmeans_; }
  void set_use_lm_jmeans(bool u) { use_lm_jmeans_ = u && lm6_.rows > 0; }
  cudaError_t lm_head_ids(const float* x, int B, int* out_ids, cudaStream_t stream) {
    return kernels::lmhead_exact_argmax(lm6_, static_cast<const __nv_bfloat16*>(ptr("lm_head.weight")), x,
                                        B, out_ids, lm6_scratch_, lm_grid_, stream);
  }

  // The trunk's final hyper-connection stack after the last layer's mlp write, pre-final-mixer - exactly the
  // [HC_COUNT*HIDDEN] FP32 residual the MTP drafter feeds its fc_hidden. Valid until the next step() overwrites
  // it, so the MTP reads it right after the step that produced it.
  const float* stack() const { return s_; }

 private:
  void* ptr(const std::string& name) const;             // span-0-resolved placement
  float scalar(const std::string& name, float fallback) const;
  const float* f32(const std::string& name, bool plus_one);  // lazy fp32 view of a bf16 tensor

  // PR-5e: quantize the GDN/QSA-indexer dense planes to MXFP6 at init (when QWEN4_DENSE_MXFP6 is set), and the
  // dispatch used at those call sites - mxfp6_gemv when use_mxfp6_ && the plane is quantized, else gemv_bf16.
  void build_mxfp6_planes();
  void build_mxfp8_planes();
  void build_lmhead_jmeans();  // PR-5f: side table + auto-enable under QWEN4_LM_JMEANS
  cudaError_t dense_gemv(const std::string& name, const float* x, float* y, int rows, int cols, cudaStream_t s);

  void ple_gather_host(int token);                       // CPU n-gram gather + ple_hist_ advance (outside graph)
  void ple_stage_gpu();                                  // upload + dequant + projections + mix (capturable)
  void dump_bin(const char* file, const void* buf, std::size_t bytes);  // QWEN4_DUMP bisection hook
  void gr_read(const std::string& base, bool with_inject, float* mixed, float* inject);
  void gr_write(const float* block_out, const float* inject);  // writes back into s_ in place
  void linear_layer(int l);
  void full_layer(int l, int pos);
  void moe(int l);

  // PR-5c-ii: the step's GPU body (embed -> 40 layers -> mixer -> head -> argmax) enqueued on st_, with no
  // host syncs and no dumps. The PLE CPU gather is NOT here (the caller runs ple_gather_host first); at layer 1
  // the body calls ple_stage_gpu, which uploads the staging the gather filled. step() wraps it with the
  // host-side token write / logits read / drain; the graph capture wraps it with cudaStreamBeginCapture/EndCapture.
  void enqueue_body(int pos);

  // PR-5c-ii step_batch: enqueue_body WITHOUT the head - embed -> 40 layers -> the final mixer gr_read,
  // leaving the head_in (the pre-head trunk residual) in h_. step_batch runs this once per verify position,
  // copies each position's h_ into a multi-row head_in_all_, then does one batched lm_head_ids over the
  // block. enqueue_body is this plus the head, so the serial step and the graph capture are unchanged.
  void enqueue_body_layers(int pos);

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
  // PR-5c-ii: during a capture this points at the recorder so full_layer registers its position-bearing
  // nodes; eager and the fixed-position probes leave it null (the begin/end guards are skipped).
  Qwen4GraphCapture* cap_ = nullptr;

  // PR-5e MXFP6 dense planes (GDN / QSA-indexer projections). When QWEN4_DENSE_MXFP6 is set, init quantizes
  // those BF16 weights to e2m3 codes + block-32 UE8M0 scales (kept alongside the BF16, which stays for the
  // reference path). use_mxfp6_ toggles the dispatch at runtime so one decoder can score BF16 vs MXFP6 for the
  // quality gate. lm_head is NOT here - it stays BF16 for PR-5f's QWEN4_LM_JMEANS hook.
  bool mxfp6_ready_ = false;
  bool use_mxfp6_ = false;
  std::map<std::string, std::pair<std::uint8_t*, std::uint8_t*>> mxfp6_w_;  // name -> {e2m3 codes, UE8M0 scales}

  // PR-5e MXFP8 dense planes (shared_expert gate/up/down - the always-active MLP, the biggest single BF16 block).
  bool mxfp8_ready_ = false;
  bool use_mxfp8_ = false;
  std::map<std::string, std::pair<std::uint8_t*, std::uint8_t*>> mxfp8_w_;  // name -> {e4m3 codes, UE8M0 scales}
  float* peer_x_ = nullptr, *peer_h_ = nullptr, *peer_up_ = nullptr, *peer_out_ = nullptr;
  int* peer_ids_ = nullptr;
  float* peer_weights_ = nullptr;

  // head
  float* logits_dev_ = nullptr;
  int* argmax_dev_ = nullptr;  // device argmax of the logits (PR-5c-ii: graph-capturable greedy, no host scan)
  int* token_dev_ = nullptr;   // the step's input token on device (PR-5c-ii: embed reads it, capture-safe)
  std::vector<float> logits_host_;

  // PR-5c-ii step_batch (batched verify forward): the multi-row head_in collected across the verify block
  // (row stride HIDDEN=2048, exactly the contiguous layout lm_head_ids requires) and the batched argmax ids.
  // Sized for one full block; a wider verify loops two. Allocated in init on span 0 (alloc_dev_ frees them).
  float* head_in_all_ = nullptr;        // [kVerifyMax, HIDDEN] fp32 head_in rows
  int* next_ids_dev_ = nullptr;         // [kVerifyMax] device ids from the batched head

  // PR-5c-ii step_batch increment 2: the multi-row activation buffers for the batched verify forward. Each is
  // [kVerifyMax, <width>] row-major (row stride = the width), so one batched GEMV reads a weight row once and
  // dots it against all n rows. The causal parts (attention, GDN, MoE experts, GR) run per-row over these via
  // row slices, reusing the existing single-row kernels unchanged (their Args take pointers, not the members).
  // Mirrors qwen35moe's BatchActs. Allocated in init on span 0; alloc_dev_ frees them.
  struct BatchActs {
    int* in_ids = nullptr;          // [n] the block's input token ids on device (batched embed reads these)
    float* s = nullptr;             // [n, HC_COUNT*HIDDEN] the GR stack
    float* h = nullptr;             // [n, HIDDEN] attn-side gr_read mixed
    float* h2 = nullptr;            // [n, HIDDEN] mlp-side gr_read mixed
    float* y = nullptr;             // [n, HIDDEN] sublayer output before gr_write
    float* inject = nullptr;        // [n, HC_COUNT] gr inject
    float* moe = nullptr;           // [n, HIDDEN] routed-expert output
    float* shared = nullptr;        // [n, HIDDEN] shared-expert output
    float* shared_h = nullptr;      // [n, SHARED_INTER] shared gate / silu product
    float* shared_up = nullptr;     // [n, SHARED_INTER] shared up
    float* router_logits = nullptr; // [n, ROUTER_EXPERTS]
    int* router_ids = nullptr;      // [n, ROUTER_TOP_K]
    float* router_weights = nullptr;// [n, ROUTER_TOP_K]
    float* qkv = nullptr;           // [n, LIN_CONV_DIM] conv input
    float* qkv2 = nullptr;          // [n, LIN_CONV_DIM] conv output
    float* z = nullptr;             // [n, LIN_VALUE_DIM_TOT]
    float* a = nullptr;             // [n, LIN_VALUE_HEADS]
    float* b = nullptr;             // [n, LIN_VALUE_HEADS]
    float* beta = nullptr;          // [n, LIN_VALUE_HEADS]
    float* g = nullptr;             // [n, LIN_VALUE_HEADS]
    float* gout = nullptr;          // [n, LIN_VALUE_DIM_TOT]
    float* qgate = nullptr;         // [n, Q_PROJ_ROWS]
    float* q_attn = nullptr;        // [n, Q_DIM]
    float* gate_attn = nullptr;     // [n, Q_DIM]
    float* k = nullptr;             // [n, KV_DIM]
    float* v = nullptr;             // [n, KV_DIM]
    float* attn_out = nullptr;      // [n, Q_DIM] gated attend result
  } ba_{};

  // PR-5f: the jmeans-MXFP6 side table + scratch for the exact-argmax lm_head (QWEN4_LM_JMEANS). The BF16
  // lm_head stays in the arena: the survivor verify re-scores against it, so ids are bit-identical to
  // dense::gemv_bf16+argmax by construction. Buffers ride alloc_dev_, ~Decoder frees them per card.
  kernels::LmheadMxfp6 lm6_{};
  kernels::LmheadJmScratch lm6_scratch_{};
  bool use_lm_jmeans_ = false;
  int lm_grid_ = 0;  // scan grid: 5 x SM count (C3 wave-fit)

  std::vector<void*> allocs_;          // device buffers, freed in ~Decoder per their card
  std::vector<std::pair<int, void*>> alloc_dev_;
};

}  // namespace oblinfer::arch::qwen4
