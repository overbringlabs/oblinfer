// One-token tensor-parallel decode step of the dense Qwen3.5/3.8 hybrid: the Phase 1 correctness path.
//
// Both spans hold the model area and every layer area (placement.h, uploader.h) and run the same step
// mirrored on their own stream. Activations are FP32. Every projection keeps full rows and half the
// columns on each span: the GEMV reads this span's column slice of the replicated activation and writes
// a partial, and one exchange round sums the pair in place. The GDN runs the full 48-head recurrence on
// each card's own replicated state (the row-half of in_proj_qkv cannot align delta-rule heads); the
// mixer is head-split (card d owns KV heads 2d, 2d+1 in its own cache and query heads 12d..12d+11);
// lm_head keeps the vocab split, each card argmaxes its own half, and the step merges two host floats.
//
// The eager path is the Phase 1 correctness path; Phase 3 added the per-card CUDA-graph step (pass
// QWEN38_GRAPH=1, decode_graph.h) and the flash-attention splits. The verify batch and the MTP drafter
// are Phase 4 (plan 20261127_qwen38-27b-handoff.md §7).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_bf16.h>

#include "arch/qwen38/kernels/attn/decode_attn.h"
#include "arch/qwen38/kernels/attn/prefill_flash.h"
#include "arch/qwen38/kernels/batch/batch_attn.h"
#include "arch/qwen38/model/collective.h"
#include "arch/qwen38/model/decode_graph.h"
#include "arch/qwen38/model/uploader.h"
#include "vision/qwen3vl/mrope.h"

namespace oblinfer::arch::qwen38 {

class MtpDrafter;  // model/mtp.h — the pack's Phase-4 module; prefill's optional drafter argument

class Decoder {
 public:
  friend class MtpDrafter;  // model/mtp.h — the pack's own Phase-4 module; shares the step's tables

  Decoder();
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  // Resolves the step tables from the arena's plan, converts the BF16 small tensors to FP32 once, and
  // allocates activations, the replicated GDN/conv state and the KV caches. `max_pos` bounds the caches;
  // the KV sides default to the serving profile (Q8_0 K, Q4_0 V) unless QWEN38_CTK/CTV override them.
  bool init(const TextArena& arena, int max_pos, std::string* error);

  // Runs one token at `pos` (0-based, strictly increasing) on both spans and writes the greedy next
  // token. Returns false with `error` set when a launch or a round fails. With QWEN38_GRAPH=1 the step
  // runs as one replayed graph per card (Phase 3, decode_graph.h); a refused capture turns the run
  // eager for good and says why.
  bool step(int token, int pos, int* next_token, std::string* error);

  // Phase 4-B: n rows (1..8) of teacher-forced tokens at positions pos..pos+n-1 through the whole
  // model in one weight pass per matmul — the speculative verify step. next[j] is this row's greedy
  // continuation, written host-side after the merge of both vocab halves. Eager driver: rounds run in
  // the pair order lesson L-20261128-02 pins (device set, both cards consecutive per logical round).
  // The batched GDN scan agrees with the single-row recurrence to fp32 rounding, not bitwise (the
  // staged kernel's reduction tree); the 4-B gate measures what that costs on real ids.
  bool step_batch(const int* ids, int n, int pos, int* next, std::string* error);

  // Phase 5 P0: ingest a prompt of `len` teacher-forced ids at positions pos..pos+len-1 in chunks of
  // kBatchMax rows (the driver of step_batch, prefill.cu). `next` is the greedy continuation of the
  // prompt's last row. Eager, like step_batch; the graph path is untouched and builds lazily on the
  // first step() after the prompt. With a drafter (P1), each chunk additionally fills the drafter's
  // cache rows from the chunk's own residual tile — the same rows draft_chain would have stored.
  bool prefill(const int* ids, int len, int pos, int* next, std::string* error);
  // Vision (multimodal RoPE) form: host arrays of 3-D rope positions for the window (null = text, bitwise
  // path unchanged) and the tower's pinned BF16 embedding rows for the image-token positions.
  bool prefill(const int* ids, int len, int pos, int* next, MtpDrafter* drafter, std::string* error,
               const std::int32_t* pos_t = nullptr, const std::int32_t* pos_h = nullptr,
               const std::int32_t* pos_w = nullptr,
               std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices = {});

  // Phase 5 P3b: one wide chunk (1..kChunkRows rows) of teacher-forced tokens through the whole trunk,
  // dense spans on the prefill-width tile GEMM (kernels/prefill), GDN through the chunk scan (one state
  // pass per layer), attention in 8-row sub-blocks so a chunk's rows are causal within it. The batched
  // verify kernel caps at BATCH_MAX rows by its partial layout; the sub-block loop is the sibling pack's
  // answer, kept until the flash port replaces it. Eager, like step_batch.
  bool step_chunk(const int* ids, int n, int pos, int* next, std::string* error,
                  const std::int32_t* pos_t = nullptr, const std::int32_t* pos_h = nullptr,
                  const std::int32_t* pos_w = nullptr,
                  std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices = {});
  // The chunk's trunk residual rows [n, HIDDEN] on one span (the drafter fill's hidden feed).
  const float* chunk_residual(int d) const { return chunk_[d].x; }

  // Route B width strike 2026-12-02: 64 -> 128. Weight-streaming stages amortize (mlp -20 pct, qkv
  // -11, attn -23; pp @117k 342 -> 301 s = 389 tok/s), and the P3b chunk==batch bitwise INVARIANT
  // HOLDS at 128 (identity -1) but BREAKS at 256 (diverge@5, and 3x slower — past the scan's tile
  // cap; its own comment names 128). 256 is not a free knob: the wide form must stay bitwise to the
  // step walk or the ids contract dies.
  static constexpr int kChunkRows = 512;
  // Split-K columns one flash call runs (chunk.cu); the partial buffer sizes to this.
  static constexpr int kFlashSplits = 8;
  // ---- the graph hooks of decode_graph.h (the capture module drives enqueue on one card's stream;
  // everything else here is the pack's own business) ----
  // The trunk residual row of span d after the last step (the MTP chain's h_0 input source).
  const float* residual(int d) const { return acts_[d].x; }
  // The trunk residual row that step() ACTUALLY produced: batch_[d].x row 0 once the batch1 eager
  // route (the default since 2026-12-02, decoder.cu step()) ran, acts_[d].x for the scalar path.
  // Tests stashing the drafter hidden after plain steps must use this — residual() is stale under
  // batch1 (P1 parity failed at idx1 on exactly that).
  const float* step_residual(int d) const { return plain_via_batch_ ? batch_[d].x : acts_[d].x; }
  bool plain_via_batch_ = false;  // set by step() at both returns
  int max_pos() const { return max_pos_; }

  // Multimodal RoPE: after an image-bearing prompt, decode/verify rope angles use `pos + rope_delta`
  // while KV slots stay at `pos`. Set once per generate() call; 0 = text (bitwise path unchanged).
  void set_rope_delta(int delta) { rope_delta_ = delta; }
  int rope_delta() const { return rope_delta_; }
  int capture_pos() const { return kGraphCapturePos; }
  int graph_device(int d) const { return d == 0 ? dev0_ : dev1_; }
  cudaStream_t graph_stream(int d) const { return stream(d); }
  int* token_dev(int d) const { return token_dev_[d]; }
  int graph_pos_nodes_expected() const { return 3 * Qwen38Shape::NUM_FULL_LAYERS; }
  bool prepare_graph(int d, std::string* error);
  // The verify step's per-row trunk residuals [kBatchMax, HIDDEN] (device, this span's card): after
  // step_batch returns, row j is the hidden the next speculative round's draft needs for an
  // accepted depth j. Valid until the next step_batch call.
  const float* batch_hidden(int d) const { return batch_[d].x; }
  // Per-row vocab-half logits for margin audits (tests): batch rows [8, VOCAB/2] on the span's card,
  // valid until the next step_batch. Scalar steps expose the same half via step_logits.
  const float* batch_logits(int d, int row) const { return batch_[d].logits + std::size_t(row) * (VOCAB / 2); }
  const float* step_logits(int d) const { return acts_[d].logits; }
  // The trunk residual of the most recent prefill, wherever the driver actually wrote it: wide
  // chunks leave the per-row residuals in the chunk scratch, not the batch scratch. Tests that
  // hand-derived "(L-1)&7 into batch_hidden" read a stale buffer at width > 8 (spec-depth R1 0/3,
  // 2026-11-30). `pos` must be a row of the last ingested chunk; valid until the next ingest.
  const float* ingest_hidden(int d, int pos) const {
    const int row = pos - ingest_begin_;
    const float* base = ingest_wide_ ? chunk_[d].x : batch_[d].x;
    return base + std::size_t(row) * Qwen38Shape::HIDDEN;
  }
  // Speculative rollback surface (used by the 4-C loop before it lands inside the decoder itself):
  // checkpoint the GDN/conv state before a verify, restore on rejection. KV needs neither: positions
  // rewind and the next verify overwrites the rejected rows.
  bool ensure_checkpoint(std::string* error);
  void checkpoint_gdn();
  void restore_gdn();
  // 4-D: with per-row snapshots written by step_batch, rollback to "state after accepted row a" is
  // one D2D sweep (~157 MB, ~0.35 ms) instead of restore + replay of a+1 verify rows. False = a is
  // outside the window; the caller falls back to restore_gdn + a replay verify.
  bool restore_gdn_row(int a);
  // Serving cold turn (model/generator.cpp): GDN/conv state is RECURRENT - stale contents leak into
  // every fresh position - so it must be zeroed to restart a conversation. KV and drafter rows are
  // written by the coming prefill before any read (the same overwrite discipline the spec replay
  // path relies on), so they are left alone. Sizes follow the gdn_* helpers (card under the split).
  bool reset_states(std::string* error);

  // One card's whole step, enqueued in the same relative order the eager per-card calls produce. The
  // three position-bearing launches register their nodes with `cap`. Never switches the device and
  // never syncs: the caller holds the capture window and the device this card owns.
  void enqueue_graph_card(int d, int pos, GraphCapture* cap);

  // Rounds enqueued by the steps so far (a property of the call sites, reported once per run).
  // A replayed graph never calls round(), so its fixed per-token count is added here instead.
  int rounds() const { return rounds_ + graph_replays_ * (gdn_split_ ? kRoundsPerTokenSplit : kRoundsPerToken); }

  // Half-4 (plans/20261202_gdn-head-split.md): the GDN-split card sizes, single-sourced so every
  // ALLOCATION matches the half-3 walk math (strides are card-width under the flag). Default path
  // returns the full constants.
  int gdn_heads() const { return gdn_split_ ? Qwen38Shape::LIN_VALUE_HEADS / 2 : Qwen38Shape::LIN_VALUE_HEADS; }
  int gdn_kdim_tot() const { return gdn_split_ ? Qwen38Shape::LIN_KEY_DIM_TOT / 2 : Qwen38Shape::LIN_KEY_DIM_TOT; }
  int gdn_conv_dim() const { return gdn_split_ ? Qwen38Shape::LIN_CONV_DIM / 2 : Qwen38Shape::LIN_CONV_DIM; }
  int gdn_vdim_tot() const { return gdn_split_ ? Qwen38Shape::LIN_VALUE_DIM_TOT / 2 : Qwen38Shape::LIN_VALUE_DIM_TOT; }
  int gdn_wqkv() const { return gdn_conv_dim() + gdn_vdim_tot(); }
  std::size_t gdn_state_f() const {
    return std::size_t(Qwen38Shape::NUM_LINEAR_LAYERS) * gdn_heads() * LIN_KEY_DIM * LIN_VALUE_DIM;
  }
  std::size_t gdn_conv_f() const {
    return std::size_t(Qwen38Shape::NUM_LINEAR_LAYERS) * (CONV_K - 1) * gdn_conv_dim();
  }
  int attn_splits() const { return attn_splits_; }
  kernels::KvType kv_type_k() const { return kv_type_k_; }
  kernels::KvType kv_type_v() const { return kv_type_v_; }

  // Phase 2 test seam: run the layer stack but return after layer `l` with the card-0 residual stream
  // captured (step() then reports next_token = -1 and skips the head). One capture per step; a second
  // probe needs a fresh init (the per-layer state is written once per call). Debug path only.
  // The other vectors are the card-0 buffers as the captured layer left them (normed input h, summed
  // qkv+z block, conv output, gated-norm output, mixer/out_proj y after its round, post-norm h2,
  // summed gate/up block, silu product) — sized by Shape; empty entries where a layer kind skips them.
  struct LayerCapture {
    std::vector<float> x, h, qkvz, qkv2, gout, y, h2, gateup, inter, qgate, attn;
  };
  void capture_after_layer(int l) { capture_layer_ = l; }
  const LayerCapture& captured() const { return capture_; }
  const std::vector<float>& captured_residual() const { return capture_.x; }

 private:
  // This span's view of an input-split weight: full rows, half the columns, plus the block-scale plane
  // for NVFP4 and the per-tensor scalar both cards share.
  struct TpMatmul {
    const std::uint8_t* w[2] = {nullptr, nullptr};
    const std::uint8_t* s[2] = {nullptr, nullptr};  // NVFP4 block scales; null for FP8
    float scale = 1.0f;
    int rows = 0;
    int cols = 0;        // logical input width of the whole tensor
    int span_cols = 0;   // cols/2
    int span_begin[2] = {0, 0};  // first logical column this span reads
    bool output = false;  // gate/up (R2 split): spans hold whole ROW ranges, full columns; then
                          // rows = span rows, span_begin = first logical ROW, no exchange round
    bool nvfp4() const { return s[0] != nullptr; }
  };

  // The output-split head: full columns, one vocab row range per span.
  struct HeadMatmul {
    const std::uint8_t* w[2] = {nullptr, nullptr};
    const std::uint8_t* s[2] = {nullptr, nullptr};
    float scale = 1.0f;
    int rows[2] = {0, 0};  // vocab rows this span computes
    int cols = 0;
  };

  struct TpLayer {
    // GDN layer: in_proj_qkv, in_proj_z, out_proj split; the gate params and conv replicate.
    TpMatmul in_qkv, in_z, out_proj;
    const __nv_bfloat16* in_a[2] = {nullptr, nullptr};  // [value heads, HIDDEN]
    const __nv_bfloat16* in_b[2] = {nullptr, nullptr};
    const float* conv_w[2] = {nullptr, nullptr};    // [LIN_CONV_DIM, CONV_K]
    const float* dt_bias[2] = {nullptr, nullptr};   // [value heads]
    const float* a_log[2] = {nullptr, nullptr};
    const float* gdn_norm[2] = {nullptr, nullptr};  // [value head_dim]
    // Full layer: q (query+gate rows), k, v, o_proj.
    TpMatmul q_proj, k_proj, v_proj, o_proj;
    const float* q_norm[2] = {nullptr, nullptr};  // [head_dim]
    const float* k_norm[2] = {nullptr, nullptr};
    // MLP on every layer.
    TpMatmul gate, up, down;
    // Norms on every layer (FP32, plus-one convention already applied).
    const float* input_norm[2] = {nullptr, nullptr};
    const float* post_norm[2] = {nullptr, nullptr};
  };

  // This span's activation block: everything the step touches, laid out once at init.
  struct Acts {
    float* x = nullptr;        // [HIDDEN] residual stream
    float* h = nullptr;        // [HIDDEN] normed mixer input
    float* h2 = nullptr;       // [HIDDEN] normed MLP input
    float* y = nullptr;        // [HIDDEN] mixer/out_proj partial target
    float* qkvz = nullptr;     // [LIN_CONV_DIM + LIN_VALUE_DIM_TOT] the qkv+z round block
    float* qkv2 = nullptr;     // [LIN_CONV_DIM] conv output
    float* a = nullptr;        // [LIN_VALUE_HEADS]
    float* b = nullptr;
    float* beta = nullptr;
    float* g = nullptr;
    float* gout = nullptr;     // [LIN_VALUE_DIM_TOT]
    float* qgate = nullptr;    // [Q_PROJ_ROWS + 2*KV_DIM] the attention round block
    float* q = nullptr;        // [Q_DIM]
    float* gate = nullptr;     // [Q_DIM]
    float* attn = nullptr;     // [Q_DIM] mixer output, full head rows (this card's range written)
    float* gateup = nullptr;   // [2 * INTERMEDIATE] the gate+up round block
    float* inter = nullptr;    // [INTERMEDIATE] silu(gate)*up
    float* logits = nullptr;   // [VOCAB/2] this span's vocab half
    kernels::SplitState* partial = nullptr;  // [12 heads][attn_splits] flash columns
    float* gdn_state = nullptr;  // [NUM_LINEAR_LAYERS, heads, k_dim, v_dim] replicated
    float* conv_state = nullptr;  // [NUM_LINEAR_LAYERS, CONV_K-1, LIN_CONV_DIM]
    void* kv_k[16] = {};       // [full layers] this span's KV-head planes
    void* kv_v[16] = {};
  };

  void linear_layer(int l, int pos);
  void full_layer(int l, int pos);
  void mlp(int l);
  void body(int token, int pos);
  void round(int d, float* block, int n);
  void round_bf16(int d, float* block, int n);
  void round_chunk_pair(float* block0, float* block1, int n);
  void gemv(int d, const TpMatmul& m, const float* x, float* y, int rows);
  // The MTP block's GEMV: BF16 normally, the converted e4m3 plane when QWEN38_MTP_FP8=1 stored it
  // (uploader.cpp). `local_input` leaves the input base alone for the fc, whose per-span half is the
  // whole input — it is already this span's share, so no span_begin offset applies.
  void mtp_gemv(int d, const TpMatmul& m, const float* x, float* y, int rows, bool local_input = false);
  // One embedding lookup, format-selected at init by QWEN38_EMBED_FP8 (the uploader converts the
  // plane and writes the scale scalar; both must agree or the row reads garbage).
  cudaError_t embed_row(int d, int row, float* out, cudaStream_t st) const;
  cudaError_t embed_row_dev(int d, const int* row_dev, float* out, cudaStream_t st) const;
  cudaError_t embed_rows(int d, const int* ids, float* x, int n, cudaStream_t st) const;

  // The per-card phase units both drivers share: the eager layer functions run each phase for d=0
  // then d=1 (the Phase-1/2/3 sequence, unchanged), and the capture pass runs the same units for one
  // card in sequence order. A unit never calls cudaSetDevice and never syncs; the eager driver owns
  // the span switch (use(d)), and the graph module owns the device for a capture window.
  void use(int d);  // .cu: the eager drivers' span switch (the capture pass never calls it)
  void norm_in_card(int d, int l);
  void gdn_qkv_card(int d, int l);
  void gdn_body_card(int d, int l, int lin);
  void attn_proj_card(int d, int l);
  void attn_body_card(int d, int l, int pos, int cache, GraphCapture* cap);
  void mlp_up_card(int d, int l);
  void mlp_down_card(int d, int l);
  void mlp_res_card(int d, int l);
  void head_card(int d, int pos);
  bool build_graphs(std::string* error);

  // Phase 4-B batch scratch: [kBatchMax, width] row blocks per span for step_batch, allocated on the
  // first use so single-token runs never pay. Strides follow the single-row layouts widened by rows.
  static constexpr int kBatchMax = 8;  // kernels/batch BATCH_MAX
  static constexpr int kSnapWin = 4;   // 4-D snapshot rows per layer; deeper rejects replay
  struct BatchActs {
    float* x = nullptr;      // [8, HIDDEN] residual
    float* hshift = nullptr;  // [kBatchMax + 1, HIDDEN] prefill's shifted fc-hidden tile; row kBatchMax
                              // is the carried residual of the previous chunk (P1, prefill.cu)
    float* h = nullptr;      // [8, HIDDEN]
    float* h2 = nullptr;     // [8, HIDDEN]
    float* y = nullptr;      // [8, HIDDEN]
    float* qkvz = nullptr;   // [8, LIN_CONV_DIM + LIN_VALUE_DIM_TOT]
    float* qkv2 = nullptr;   // [8, LIN_CONV_DIM] conv out
    float* gq = nullptr;     // [8, LIN_KEY_DIM_TOT]
    float* gk = nullptr;     // [8, LIN_KEY_DIM_TOT]
    float* gv = nullptr;     // [8, LIN_VALUE_DIM_TOT]
    float* a = nullptr;      // [8, LIN_VALUE_HEADS]
    float* b = nullptr;
    float* beta = nullptr;
    float* g = nullptr;
    float* gout = nullptr;   // [8, LIN_VALUE_DIM_TOT]
    float* qgate = nullptr;  // [8, Q_PROJ_ROWS + 2*KV_DIM]
    float* q = nullptr;      // [8, Q_DIM]
    float* gate = nullptr;   // [8, Q_DIM]
    float* kn = nullptr;     // [8, KV_DIM] gathered from qgate rows
    float* vn = nullptr;     // [8, KV_DIM]
    float* attn = nullptr;   // [8, Q_DIM]
    float* gateup = nullptr; // [8, 2*INTERMEDIATE]
    float* inter = nullptr;  // [8, INTERMEDIATE]
    float* logits = nullptr; // [8, VOCAB/2]
    kernels::BatchSplitState* bpartial = nullptr;  // [ATTN_HEADS/2, max(attn_splits_, attn_splits_deep_)]
    float* gsnaps = nullptr;   // [NUM_LINEAR_LAYERS][kBatchMax][heads,kd,vd] 4-D row snapshots
    float* csnaps = nullptr;   // [NUM_LINEAR_LAYERS][kBatchMax][(CONV_K-1)*conv_dim]
    int* ids = nullptr;      // [8] staged token ids
    int* argmax = nullptr;   // [8] ids per row (this half)
    float* argmax_val = nullptr;
    int* next_host = nullptr;    // pinned [2, 8] ids and vals
    float* next_val_host = nullptr;
  };
  bool ensure_batch_scratch(std::string* error);
  // Phase 4-C rollback state: a second copy of the GDN recurrent + conv state per span, checkpointed
  // before a speculative verify and restored on rejection (the trunk KV needs no copy — positions
  // rewind and the next verify overwrites the stale rows).
  // Phase 4-C rollback state: a second copy of the GDN recurrent + conv state per span. The buffers
  // are owned here; the public entry points above drive the copies.
  float* ckpt_state_[2] = {nullptr, nullptr};  // [NUM_LINEAR_LAYERS, heads, k, v] + conv tail
  float* ckpt_conv_[2] = {nullptr, nullptr};
  // One span's n-row GEMV against a resolved plane pair: same span-column story as gemv(), widened
  // to n rows with explicit strides; y is [n, rows] at row pitch ys.
  void gb(int d, const TpMatmul& m, const float* x, int xs, float* y, int ys, int rows, int n);
  BatchActs batch_[2];
  // Phase 5 P3b: the wide-chunk twins — same fields, kChunkRows rows, no snapshot buffers (a chunk
  // never rolls back) and no pinned host arrays (the head's next[] reuses the batch ones at row 0..7
  // only for the LAST chunk; intermediate chunks produce no visible next id).
  struct ChunkActs {
    float* x = nullptr;      // [kChunkRows, HIDDEN] residual (also the drafter fill's feed source)
    float* hshift = nullptr; // [kChunkRows + 1, HIDDEN] shifted tile; row kChunkRows is the carry
    float* h = nullptr;
    float* h2 = nullptr;
    float* y = nullptr;
    float* qkvz = nullptr;   // [kChunkRows, LIN_CONV_DIM + LIN_VALUE_DIM_TOT]
    float* qkv2 = nullptr;
    float* gq = nullptr;
    float* gk = nullptr;
    float* gv = nullptr;
    float* a = nullptr;
    float* b = nullptr;
    float* beta = nullptr;
    float* g = nullptr;
    float* gout = nullptr;
    float* qgate = nullptr;  // [kChunkRows, Q_PROJ_ROWS + 2*KV_DIM]
    float* q = nullptr;
    float* gate = nullptr;
    float* kn = nullptr;
    float* vn = nullptr;
    float* attn = nullptr;
    float* gateup = nullptr;
    float* inter = nullptr;
    float* logits = nullptr;  // [1, VOCAB/2] — final chunk only computes row n-1
    // Flash prefill-attention partials (QWEN38_CHUNK_FLASH): [S::HEADS/2, kChunkRows, kFlashSplits]
    kernels::PrefillSplitState* flash_partial = nullptr;
    // Pre-staged activation buffer for fast occ-2 prefill GEMMs (f16 / fp8 / fp4) + fp4 block scales.
    void* a_stage = nullptr;
    std::uint8_t* a_scales = nullptr;
    // Pre-dequantized f16 KV scratch for prefill_flash_v2 `[0=K, 1=V]`, allocated lazily with OOM fallback.
    void* kv_f16[2] = {nullptr, nullptr};
    int* pos_t = nullptr;            // [kChunkRows] MRoPE axes (chunk-row indexed)
    int* pos_h = nullptr;
    int* pos_w = nullptr;
    __nv_bfloat16* vision_rows = nullptr;  // [kChunkRows, HIDDEN] staging for the tower's rows
    int* ids = nullptr;
    int* argmax = nullptr;
    float* argmax_val = nullptr;
  };
  ChunkActs chunk_[2];
  bool ensure_chunk_scratch(std::string* error);
  bool batch_ready_ = false;
  int ingest_begin_ = 0;   // first absolute position of the last prefill chunk
  bool ingest_wide_ = false;  // it ran through step_chunk (chunk scratch holds its residual rows)
  bool build_matmul(const std::vector<TensorSlot>& slots, const std::string& base, Projection p, int rows,
                    int cols, TpMatmul* out, std::string* error, bool is_bf16 = false);
  float* f32_on(const std::vector<TensorSlot>& slots, const std::string& base, Projection p, bool plus_one,
                int span, std::string* error);

  const TextArena* arena_ = nullptr;
  int max_pos_ = 0;
  int rope_delta_ = 0;  // decode-time MRoPE angle shift (set_rope_delta; 0 for text)
  bool chunk_mrope_ = false;  // the current step_chunk window carries 3-D positions + vision rows
  std::span<const vision::qwen3vl::VisionChunkSlice> chunk_slices_;
  std::vector<int> safe_ids_;  // host scratch: chunk ids with image placeholders sanitized
  void ensure_chunk_vision();  // lazily allocate the chunk MRoPE arrays and row staging on both spans
  void chunk_inject_vision(int n);  // stage chunk_slices_ rows into chunk_[d].x (no-op for text)
  int dev0_ = 0;
  int dev1_ = 1;
  cudaStream_t s0_ = nullptr;  // card 0 runs on the legacy default stream; s1_ carries card 1
  cudaStream_t s1_ = nullptr;
  cudaStream_t stream(int d) const { return d == 0 ? s0_ : s1_; }

  TpLayer layers_[Qwen38Shape::LAYERS + 1];  // index LAYERS is the MTP block (loaded, not stepped yet)

  // MTP glue tensors (plan §6): the fc over the concat of the two pre-norms, and the three norms. The
  // fc is Input-split like every matmul — each span holds half its columns, which for this matrix is
  // exactly the embedding half (span 0) and the hidden half (span 1).
  struct TpMtp {
    TpMatmul fc;
    const float* norm[2] = {nullptr, nullptr};             // [HIDDEN] drafter output norm
    const float* pre_fc_embedding[2] = {nullptr, nullptr};  // [HIDDEN]
    const float* pre_fc_hidden[2] = {nullptr, nullptr};     // [HIDDEN]
  };
  TpMtp mtp_;
  HeadMatmul head_;
  const __nv_bfloat16* embed_[2] = {nullptr, nullptr};
  const std::uint8_t* embed8_[2] = {nullptr, nullptr};  // QWEN38_EMBED_FP8=1: the packed e4m3 table
  float embed_scale_ = 1.0f;                            // its per-tensor scale, from the arena scalars
  const float* final_norm_[2] = {nullptr, nullptr};
  Acts acts_[2];
  ExchangeRing ring_;

  kernels::KvType kv_type_k_ = kernels::KvType::Bf16;
  kernels::KvType kv_type_v_ = kernels::KvType::Bf16;
  bool step_trace_ = false;  // QWEN38_STEP_TRACE=1: per-layer progress and a per-layer drain
  bool nocoll_ = false;      // QWEN38_NOCOLL=1: rounds become no-ops (wrong math, isolates faults)
  bool mtp_fp8_ = false;     // QWEN38_MTP_FP8=1: the MTP matrices were stored e4m3 by the uploader
  bool embed_fp8_ = false;   // QWEN38_EMBED_FP8=1: the embedding table was stored e4m3 by the uploader
  bool gdn_split_ = false;   // per-card GDN head halves (plans/20261202_gdn-head-split.md). Set in init()
                             // from placement.gdn_split_enabled() — DEFAULT ON, QWEN38_GDN_SPLIT=0 opts out
                             // (D-20261204-03). MUST agree with the uploader's read of the same function;
                             // the pre-init false is never used, init() always assigns it.

  // Flash decode columns: one wave of split blocks per card. Each column of this pack's 12-head range
  // costs 3 blocks (HPAIR=4 pairing), so the column count is SMs/3 — fixed for the whole context, which
  // keeps one graph bucket and a constant partial size. QWEN38_SPLITS pins it for A/B measurement.
  int splits_at(int /*pos*/) const { return attn_splits_; }
  // Verify splits for the mma regime (deep prefixes): that shape runs 2 grid-x blocks per card, so its
  // column wave wants ~one block pair per SM, not sm/3. Raising the n=1 count instead REGRESSED 1k spec
  // by 5% (pin A/B 2026-11-29: 69.98 vs 73.66), so the counts are separate: decode stays sm/3, the deep
  // verify launches use this. QWEN38_SPLITS pins both.
  int sm_count_ = 0;
  int attn_splits_ = 1;
  int attn_splits_deep_ = 1;
  int capture_layer_ = -1;   // Phase 2 seam; -1 = no capture
  bool capture_hit_ = false;
  LayerCapture capture_;

  // Phase 3 graph decode. use_graph_ is QWEN38_GRAPH=1, cleared for good by the first capture
  // refusal. The capture pass routes round() through the frozen per-card sequence (cap_rounds_),
  // identical for both cards so the replayed slot pairings agree; the eager counter is untouched.
  bool use_graph_ = false;
  CardGraph graphs_[2];
  int* token_dev_[2] = {nullptr, nullptr};
  bool capturing_ = false;
  int cap_rounds_ = 0;
  int graph_replays_ = 0;
  bool batch_graph_on_ = true;
  std::unordered_map<std::uint64_t, std::array<CardGraph, 2>> batch_graphs_;
  void enqueue_batch_card(int d, int n, int pos, int splits, bool use_mma, GraphCapture* cap);
  std::array<CardGraph, 2>* batch_graph_for(int n, int pos, int splits, bool use_mma);
  bool batch_graph_run(std::array<CardGraph, 2>* pair, const int* ids, int n, int pos, int* next, std::string* error);
  static constexpr int kGraphCapturePos = 2;      // any in-cache pos; the replay patches it
  static constexpr int kRoundsPerToken =
      2 * (Qwen38Shape::NUM_LINEAR_LAYERS * 3 + Qwen38Shape::NUM_FULL_LAYERS * 2);
  // QGate + GDN head split: every layer (48 linear + 16 full) has exactly 2 round pairs (o/out + down).
  static constexpr int kRoundsPerTokenSplit = 2 * Qwen38Shape::LAYERS * 2;
  // Init-time conversions (FP32 views of BF16 planes) and their owner device, freed by the destructor.
  std::vector<std::pair<int, void*>> owned_;
  int rounds_ = 0;
  bool argmax_pinned_ready_ = false;
  int* argmax_dev_[2] = {nullptr, nullptr};     // [1] each span's local argmax index
  float* argmax_val_dev_[2] = {nullptr, nullptr};
  int* argmax_host_ = nullptr;                  // pinned [2]
  float* argmax_val_host_ = nullptr;            // pinned [2]
};

}  // namespace oblinfer::arch::qwen38
