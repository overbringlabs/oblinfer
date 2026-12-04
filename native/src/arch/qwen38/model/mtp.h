// The MTP drafter of Qwen3.8-27B (plan 20261127_qwen38-27b-handoff.md, Phase 4-A): the checkpoint's
// single nextn block, replayed to propose candidate continuations for speculative verify.
//
// The block is a full-attention layer (24 q heads with the output gate, 4 KV heads, 256 head dims —
// the same geometry the trunk's full layers run) plus a dense BF16 MLP, entered through the fc over
// concat([rms(embed), rms(hidden)]) and exited through mtp.norm into the shared lm_head. Because the
// MTP matrices are placed Input-split like every trunk matmul, the forward is a TP replay on both
// spans — five exchange rounds, fp32 wire, exactly the step's parity conventions — and it reuses the
// step's activation workspace between steps (nothing else runs on these streams in that window; the
// trunk residual a.x the chain needs as h_0 is staged by the caller before the next step overwrites
// it). The drafter's KV is its own BF16 plane pair per span, indexed by the same positions as the
// trunk cache; rejected rows are simply overwritten by the next chain.
//
// The hidden that enters a chain row is FP32: unlike the qwen35moe drafter there is no bf16 round
// trip — this pack's streams never leave fp32 — and row i>0 reads the previous row's mtp.norm output
// directly, the way draft_chain() of the MoE module feeds chain_bf16_.
//
// draft_chain() runs the n forwards on the stream, then scores all n h' rows with ONE pass of the
// batched NVFP4 head per span (kernels/batch/batch_gemv.h, the pack copy) and merges the vocab halves
// on the host like step() merges its argmax pair. Positions are per-forward by-value arguments, so a
// future graph pass registers each row's nodes individually (§4's note for the MoE chain applies
// unchanged). This module is eager-only until Phase 4-C graphs it.
#pragma once

#include <span>
#include <string>

#include <cuda_runtime.h>

#include "vision/qwen3vl/mrope.h"

namespace oblinfer::arch::qwen38 {

class Decoder;

class MtpDrafter {
 public:
  // The verify-width bound of the batched head kernels (kernels/batch/batch_gemv.h BATCH_MAX).
  static constexpr int kChainMax = 8;
  static constexpr int kMtpFill = 8;  // tile width of fill_cache_batch (the trunk chunk width)

  MtpDrafter() = default;
  ~MtpDrafter();
  MtpDrafter(const MtpDrafter&) = delete;
  MtpDrafter& operator=(const MtpDrafter&) = delete;

  // Resolves against an initialized decoder (its tables, ring, streams, and activation workspace are
  // borrowed, never copied), allocates the drafter's chain rows, per-span logits and KV planes.
  // `max_pos` bounds the cache and must not exceed the decoder's.
  bool init(Decoder& dec, int max_pos, std::string* error);
  void release();

  // Proposes n continuations of the candidate prefix `tokens[0..n-1]`, whose rows sit at positions
  // pos..pos+n-1. `hidden0[d]` is the trunk residual stream on span d (acts_[d].x after the step that
  // produced tokens[0]) staged by the caller to survive until the chain runs; rows i>0 chain through
  // the module's own h' rows. Enqueues on both step streams, syncs them, writes the n proposed ids to
  // the host array `out_tokens`. Round calls land in the decoder's rounds() like the step's.
  bool draft_chain(const int* tokens, const float* const* hidden0, int n, int pos, int* out_tokens,
                   std::string* error);

  // Phase 5 P1: fill the drafter's own cache for `n` PROMPT rows without running its attention, MLP or head.
  // Each row's fc consumes (embed(token_i), hidden[i]) — hidden is a device [n, HIDDEN] array holding the
  // TRUNK hidden of the position BEFORE each row, i.e. shifted by one from step_batch's per-row outputs —
  // and the pass writes only the k/v cache rows. The four weight reads (fc per span half, k, v) run at
  // tile width so the plane traffic falls with the tile; the chain's sequential rounds/residuals that only
  // attention outputs need are skipped entirely. Positions may be any monotonic ingest order; the plane is
  // indexed by position. Returns the tile loop's first failure. (kMtpFillRows = 8: the trunk's chunk width.)
  bool fill_cache_batch(const int* tokens, const float* hidden, int n, int pos, std::string* error,
                        const std::int32_t* pos_t = nullptr, const std::int32_t* pos_h = nullptr,
                        const std::int32_t* pos_w = nullptr,
                        std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices = {});

  // Multimodal RoPE: draft angles at `pos + delta` (chain positions), cache rows keep `pos` (set once
  // per generate() call; 0 = text, paths bitwise unchanged).
  void set_rope_delta(int delta) { rope_delta_ = delta; }
  int rope_delta() const { return rope_delta_; }

  // The chain's row-0 h' buffer per span: after a draft_chain call, reading these device pointers
  // (in sync order) yields the last row's mtp.norm output — the hidden input the next self-fed
  // draft takes. Span d's pointer is a device pointer on that card.
  float* chain_hidden(int d) { return span_[d].hrows; }

  // Test-only plane visibility for the P1 fill-vs-warm byte comparison (no production caller).
  const void* kv_k_test(int d) const { return span_[d].kv_k; }
  const void* kv_v_test(int d) const { return span_[d].kv_v; }
  std::size_t vrow_test(int d, int which) const { return span_[d].vrow[which]; }  // value bytes per position
  std::size_t voff_test(int d, int which) const { return span_[d].voff[which]; }  // where scales start

  // The drafter cache needs the same rollback discipline as GDN state: a rejected round leaves
  // wrong-token rows at positions the NEXT round's window attends (proved in spec5: R2's garbage
  // row poisoned R3's clean-seeded draft). Snapshot covers the widest possible write window of a
  // round (kChainMax rows at `pos`); restore rewrites them.
  void snapshot_rows(int pos, int n);
  void restore_rows(int pos, int n);

 private:
  // Chain phases. Each runs the card's work for ONE span, and the driver alternates d=0, d=1
  // between the rounds — round() keys its slot on the pair index of its two calls, so a phase
  // that let one card run all its rounds before the peer started deadlocks the ring (the first
  // 4-A run hung exactly there, 2026-11-28). These mirror the step's per-card phase methods.
  void enter_card(int d, int token, const float* const* hidden0, int i);  // embed/pre-norm/fc half
  void qkv_card(int d, int i);          // input norm, q/k/v gemv
  void mixer_card(int d, int i, int pos);  // rope, cache, flash splits, combine, gate, o_proj
  void post_card(int d, int i);         // attention residual, post norm, gate/up gemv
  void down_card(int d, int i);         // silu, down gemv
  void close_card(int d, int i);        // mlp residual, mtp.norm into hrows[i]

  // Per-span buffers the chain allocates beside the borrowed workspace (the step's acts_ cover the
  // wide temporaries; these are the drafter-only additions).
  struct PerSpan {
    float* hrows = nullptr;    // [kChainMax, HIDDEN] mtp.norm outputs feeding the batched head
    float* logits = nullptr;   // [kChainMax, this span's head rows]
    int* ids = nullptr;        // [kChainMax] this half's argmax
    float* vals = nullptr;     // [kChainMax] and its values, for the host merge
    void* kv_k = nullptr;      // Q8_0 plane pair for this span's two KV heads (serving types,
    void* kv_v = nullptr;      // Q4_0 — the drafter must not be the BF16 memory hog at 258k)
    unsigned char* snap_k = nullptr;   // [kChainMax] row windows: values rows then scale rows
    unsigned char* snap_v = nullptr;
    // fill_cache_batch scratch (P1): tile rows of exactly the activations the cache path reads. Span 0's
    // fe holds pre-normed embedding rows, span 1's the shifted trunk residuals; the trunk's own batch
    // buffers are never touched. Nothing outside fill_cache_batch reads or writes these.
    float* fe = nullptr;   // [kMtpFill, HIDDEN] fc input rows
    float* fx = nullptr;   // [kMtpFill, HIDDEN] fc output partial rows (the round sums the pair)
    float* fn = nullptr;   // [kMtpFill, HIDDEN] input-layernorm rows
    float* fq = nullptr;   // [kMtpFill, Q_PROJ_ROWS + 2 * KV_DIM] q/k/v rows, the WQGATE layout
    std::size_t kb_bytes = 0, vb_bytes = 0;   // full plane sizes (alloc + clear only)
    std::size_t vrow[2] = {0, 0};             // bytes per position in the values array, K then V
    std::size_t voff[2] = {0, 0};             // offset where each plane's scale array begins
    int snap_pos = -1;
  };

  Decoder* dec_ = nullptr;
  int max_pos_ = 0;
  int rope_delta_ = 0;                  // decode-time MRoPE angle shift for draft angles (0 = text)
  int* fill_pos_[2] = {nullptr, nullptr};      // [3, kMtpFill * 64] device MRoPE staging per span
  __nv_bfloat16* fill_rows_[2] = {nullptr, nullptr};  // [kMtpFill * 64, HIDDEN] device row staging per span
  PerSpan span_[2];
  int* ids_pinned_ = nullptr;   // [2, kChainMax] ids and values of both halves, read once per chain
  float* vals_pinned_ = nullptr;
};

}  // namespace oblinfer::arch::qwen38
