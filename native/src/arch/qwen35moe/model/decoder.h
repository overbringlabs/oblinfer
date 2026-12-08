// Decoder of the Qwen3.6-35B-A3B pack: one token per step, greedy sampling.
//
// Weights come from a loaded TextArena (uploader.h): the `placed` table gives every tensor's device span and
// offset, so the driver only resolves names once at init. Activations are FP32; KV caches are BF16, q8_0 or
// q4_0 (selectable per side) in a position-major layout per full-attention layer; the GDN state and conv
// history live on the device for the linear layers.
//
// This is the correctness path: the router ids and weights are copied to the host each layer because the
// MoE driver takes host arrays. The speed pass removes that with a device-side routing loop.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_bf16.h>

#include "arch/qwen35moe/kernels/attn/decode_attn.h"
#include "arch/qwen35moe/kernels/attn/kv_bands.h"
#include "arch/qwen35moe/kernels/attn/prefill_flash.h"

#include "arch/qwen35moe/kernels/batch/batch_attn.h"
#include "arch/qwen35moe/kernels/batch/batch_gemv.h"
#include "arch/qwen35moe/kernels/batch/batch_moe.h"
#include "arch/qwen35moe/kernels/moe/fused_experts.h"
#include "arch/qwen35moe/kernels/moe/router.h"
#include "arch/qwen35moe/kernels/prefill/prefill_gemm.h"
#include "arch/qwen35moe/kernels/prefill/prefill_moe.h"
#include "arch/qwen35moe/model/collective.h"
#include "arch/qwen35moe/model/decode_graph.h"
#include "arch/qwen35moe/model/uploader.h"
#include "vision/qwen3vl/mrope.h"

namespace oblinfer::arch::qwen35moe {

class Decoder {
 public:
  Decoder();
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  // `max_pos` bounds both the KV caches and the positions the router may see.
  bool init(const TextArena& arena, int max_pos, std::string* error);
  int primary_device() const { return dev0_; }

  // Multimodal RoPE: after a prompt containing images, the rope angle of a decode position is
  // `pos + rope_delta` while its KV slot stays `pos`. The generator sets it once per prompt (0 = text-only,
  // every path bitwise unchanged) and clears it on reset_linear_state.
  void set_rope_delta(int delta) { rope_delta_ = delta; }
  int rope_delta() const { return rope_delta_; }

  // Runs one token at `pos` (0-based, strictly increasing) and writes the greedy next token.
  bool step(int token, int pos, int* next_token, std::string* error);

  // ---- verify width: n positions in one pass over the weights (spec-decode K2/K3) ----
  //
  // Runs ids[0..n-1] at positions pos..pos+n-1 and writes the greedy next token of each position, so a
  // speculative verify costs one pass over the weights instead of n. n is 1..BATCH_MAX (8).
  //
  // n = 1 is the single-token step, which is exact by construction and faster; the batch kernels order their
  // reductions differently (eight contiguous columns per lane instead of stride-32 column pairs), so a batch
  // pass at n = 1 could never be bit-identical to it. QWEN35MOE_BATCH_AT_ONE=1 forces the batch path at n = 1
  // for measurement and for the tolerance test.
  //
  // With QWEN35MOE_GRAPH=1 the loop is captured per (n, attention-split bucket) and a replay is one launch: see
  // prepare_batch_graph. It needs one KV cache per full-attention layer, so a two-card band plan stays eager
  // (bands_split() says which case a run is in).
  bool step_batch(const int* ids, int n, int pos, int* next_tokens, std::string* error);

  // ---- prefill width: the same block ingested for its rows, head only where asked ----
  //
  // step_batch samples: one head over every row, an argmax over every row and a readback of every row's id.
  // A prefill ingests rows, so this runs the same block — the same KV rows and the same recurrent state for
  // all n positions — and runs the head only for the `head_count` rows named in `head_rows` (row indices
  // inside the block), reading those rows' logits back into `logits` in the order given, VOCAB floats each.
  // With head_count = 0 the head is skipped and nothing is read back: a prompt chunk that is not the last one
  // costs no 993 KB logits readback and no argmax. n is 1..BATCH_MAX and the block always takes the batched
  // path (the whole point); no graph is replayed.
  bool step_batch_ingest(const int* ids, int n, int pos, const int* head_rows, int head_count, float* logits,
                         std::string* error);

  // ---- prefill width: a chunk of prompt rows in one pass over the weights ----
  //
  // step_batch_ingest amortises one weight read over eight rows, which is where the batch kernels stop. A prompt
  // wants the read amortised over the whole chunk instead, so this runs n rows (1..kPrefillRows) through the
  // prefill-width member of the pack (kernels/prefill): every dense projection is one 64-row x 64-token tiled
  // GEMM over the chunk, the routed experts are the grouped expert GEMM over the chunk's 8n pairs, and the
  // shared expert is the same dense tile. The two stages that are serial in position keep their order: the GDN
  // scan runs BATCH_MAX positions at a time because the recurrence advances in position, and the full-attention
  // mixer runs BATCH_MAX rows at a time so that each sub-block's cache rows are stored before the next one
  // queries them — row 8 of a chunk attends to rows 0..7 of it. The head runs only on `head_rows`, read back in
  // that order, VOCAB floats each. Under tp-output the output-axis layout has no chunked form and this ingests a
  // token at a time, exactly as step_batch_ingest does.
  // The widest chunk the chunk state is allocated for. 128 was the first width that made the grouped expert block
  // pay; 256 is where an expert sees eight rows instead of four, which is the next step on its staging cost, and the
  // chunk state's cost is linear in it (the largest buffer, the tp grouped-MoE stage, is 12,288 floats a row).
  // The default chunk stays at kPrefillChunk; QWEN35MOE_PREFILL_CHUNK selects up to this.
  static constexpr int kPrefillRows = 1024;
  // Vision (multimodal RoPE) form: `pos_t/h/w` are host arrays of n 3-D rope positions (null = the plain
  // scalar path, bitwise unchanged); `vision_slices` names the pinned BF16 [HIDDEN] rows of the tower that
  // replace the embedding of the image-token rows. Both are consumed inside this call only.
  bool step_chunk_ingest(const int* ids, int n, int pos, const int* head_rows, int head_count, float* logits,
                         std::string* error, const std::int32_t* pos_t = nullptr, const std::int32_t* pos_h = nullptr,
                         const std::int32_t* pos_w = nullptr,
                         std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices = {});
  // Logits of position t of the last step_batch (VOCAB values), or null when they were not kept: the block
  // reads back one argmax per position, and the full logits only under QWEN35MOE_BATCH_LOGITS=1.
  const float* batch_logits(int t) const;
  // The trunk residual of position t of the last step_batch (HIDDEN values, after the last layer and before the
  // final norm), kept under the same flag. Separating it from the logits is what tells a rounding difference
  // that the lm_head amplifies apart from one the router picks up as a near tie.
  const float* batch_residual(int t) const;

  // GDN rollback. A rejected draft cannot recompute the linear-attention state, so the accept loop copies the
  // recurrent and conv state aside before a verify step and restores it when a draft is rejected. Trunk KV
  // needs no rollback: a rejected position's rows are simply overwritten, because the position counter only
  // advances over accepted tokens.
  bool checkpoint_gdn(std::string* error);
  bool restore_gdn(std::string* error);
  // A second checkpoint the accept loop's per-round one does not overwrite. checkpoint_gdn/restore_gdn are the
  // loop's (one before each verify, restored on a rejection); a harness that runs several arms from the state a
  // prompt left (plain decode, the loop, a fixed-k sweep) anchors it here and restores between arms.
  bool save_anchor_gdn(std::string* error);
  bool restore_anchor_gdn(std::string* error);
  // The accept loop's rollback, and why it is not the checkpoint alone: a verify block advances the GDN
  // recurrence over every row, but only the longest accepted prefix belongs to the sequence. Replaying that
  // prefix through the whole trunk costs a verify step again. Instead, record each linear layer's recurrent
  // inputs while the verify runs (three device copies a layer, ~0.3 ms) and, after restore_gdn, replay only the
  // recurrence: the inputs are causal, so the accepted rows' are exactly the sequence's. Trunk KV needs no
  // rollback, and neither does the drafter's cache: a rejected row sits past the position counter and is
  // overwritten before any step reads it.
  void record_linear_inputs(bool on) { linear_record_ = on; }
  // Restores the checkpoint, then advances the recurrent and conv state over rows 0..rows-1 of the last
  // recorded verify block. `rows` is the accepted prefix length (1 means only the block's first row).
  bool replay_linear_prefix(int rows, std::string* error);

  // The trunk hidden a draft reads, on card 0 and valid until the next step: the single-token step's residual
  // row, row `t` of the last verify block, or row `t` of the last step_chunk_ingest block. A draft's `pos`
  // needs the residual of the position before it, which is what these return.
  const float* residual_dev() const { return x_; }
  const float* batch_residual_dev(int t) const;
  const float* chunk_residual_dev(int t) const;
  // Layer split: true when the last chunk's residual rows sit on the peer card (the last layer's owner), so
  // a drafter kernel bound to the primary must not dereference them. False outside the layer split.
  bool chunk_residual_on_peer() const { return layer_split_ && active_span_ != 0; }
  // Layer split: the residual rows the drafter's fill reads live on the card the last layer ran on, while the
  // drafter is bound to the primary. These stage the requested row into a primary-card buffer (one row, HIDDEN
  // floats) and return it; outside the layer split they are the plain accessors above, no copy.
  const float* residual_for_drafter(std::string* err);
  const float* batch_residual_for_drafter(int t, std::string* err);
  // PR-2b-2-ii (overlap): the drafter feed's cross-stream contract. The feed reads the last chunk
  // block's residual rows, so it waits cev_b_[0][last set] (B done) instead of device-syncing, and
  // records cev_feed_[last set] when its copy is enqueued - A(k+2) waits that, not cev_b, because
  // the feed reads set k%2 AFTER B(k). chunk_feed_active() is false when the last block ran the
  // sequential path (partial/vision), where the driver's device sync still applies.
  bool chunk_overlap_active() const { return chunk_overlap_; }
  bool chunk_feed_active() const { return chunk_feed_armed_; }
  int chunk_last_set() const { return chunk_last_set_; }  // the set the last block used
  // The event the drafter feed must wait (B of the last block, card 0) and the witness the feed records
  // on its own stream when its copies are enqueued; A(k+2) waits that, not cev_b, because the feed reads
  // set k%2 AFTER B(k).
  cudaEvent_t chunk_b_done_event() const { return cev_b_[0][chunk_last_set_]; }
  void chunk_record_feed(cudaStream_t feed_stream);
  // Row `t` of the last chunk's embedding rows on card 0 (the vocab-split table's local half, already
  // reduced across the pair), which is what the drafter's fill needs for the same position.
  const float* chunk_embed_dev(int t) const;
  // Row `t` of the last verify block's embedding rows on card 0.
  const float* batch_embed_dev(int t) const;
  // The trunk's embedding row for the current token on card 0, valid until the next step.
  const float* embed_row_dev() const { return embed_row_; }
  // Host copy of the trunk residual the last step() left (HIDDEN floats), for comparing a batch pass against
  // the sequential path. A measurement path: it forces a device-to-host copy.
  bool read_residual(std::vector<float>* out, std::string* error);

  // ---- measurement: what an ingestion path left, so two of them can be compared instead of guessed at ----
  //
  // A prefill can be ingested a token at a time or in blocks, and the two order their fp32 sums differently.
  // These calls expose the state itself — the trunk residual, the linear-attention state and the KV cache rows —
  // because a logits difference says that something diverged, not what. All four force device-to-host copies;
  // no serving path may call them.
  //
  // Zeroes the GDN recurrent and conv state (what init leaves), on every span in use.
  bool reset_linear_state(std::string* error);
  // One span's linear-attention state, flat: the GDN recurrent array [NUM_LINEAR_LAYERS, heads, key, value] then
  // the conv history [NUM_LINEAR_LAYERS, CONV_K - 1, LIN_CONV_DIM]. Span 1 exists under tensor parallel and
  // under the layer split, where the two cards each hold their own layers' recurrence.
  bool read_linear_state(int span, std::vector<float>* out, std::string* error);
  // Trunk residual of row `row` of the last batch block (HIDDEN floats, before the final norm).
  bool read_batch_residual(int row, std::vector<float>* out, std::string* error);
  // The first `rows` cache rows of full-attention layer `slot`, band `band`: per row, the key side's values then
  // its quantization scales, and the same for the value side. `*_row_bytes` is one row of that side.
  bool read_kv_rows(int slot, int band, int rows, std::vector<std::uint8_t>* key, std::vector<std::uint8_t>* val,
                    std::size_t* key_row_bytes, std::size_t* val_row_bytes, std::string* error);
  // Routing recorded under QWEN35MOE_ROUTE_LOG: records of (layer, position, then ROUTER_TOP_K expert ids), one
  // per routed position, in the order the layers ran. The token path appends one position per layer, a batch
  // block n, so two ingestion paths over the same prompt produce the same records in a different order.
  static constexpr int kRouteRecord = 2 + kernels::ROUTER_TOP_K;
  const std::vector<int>& route_log() const { return route_log_; }
  // Two floats per routing record: the lowest score of the chosen eight and the highest score outside them. A
  // difference between two paths whose routing differs is a tie when that pair of scores is as close as the two
  // paths' router logits are.
  const std::vector<float>& route_gap_log() const { return route_gap_log_; }
  void clear_route_log() {
    route_log_.clear();
    route_gap_log_.clear();
  }

  // Host copy of the last step's logits.
  const std::vector<float>& logits() const { return logits_host_; }

  // ---- the per-token graph of decode_graph.h: one captured step per attention-split bucket ----

  // Allocates what a capture needs (the two step-input ints, the card-0 capture stream) and captures the
  // card-1 halves of every MoE layer once. Idempotent; a graph bucket is built from it.
  bool prepare_graph(std::string* error);
  int max_pos() const { return max_pos_; }
  // KV cache formats per cache: trunk (-ctk/-ctv) and drafter (-ctkd/-ctvd). The drafter module does not exist
  // yet, so its pair carries only the setting and its default (K4V4); no drafter cache is allocated.
  kernels::KvType kv_type_k() const { return kv_type_k_; }
  kernels::KvType kv_type_v() const { return kv_type_v_; }
  kernels::KvType kv_type_k_drafter() const { return kv_type_k_drafter_; }
  kernels::KvType kv_type_v_drafter() const { return kv_type_v_drafter_; }
  // The bucket `pos` falls in, and one position inside a bucket to capture the step at.
  int splits_at(int pos) const;
  int capture_pos(int splits) const;
  // Card 1's half of MoE layer `l`: H2D of the staged routing, the local experts, D2H of the result. Null on a
  // single card, or before prepare_graph.
  cudaGraph_t hop_graph(int l) const;
  cudaStream_t graph_stream() const { return cap0_; }
  int* token_dev() const { return token_dev_; }
  int* pos_dev() const { return pos_dev_; }
  // The graph body: one token from the embedding read out of token_dev_ through the lm_head GEMV, enqueued on
  // the capture stream with the position-bearing launches registered.
  void enqueue_graph(int pos, DecodeGraphCapture* cap);

  // ---- the n-token verify step as one graph ----
  //
  // One capture per (n, attention-split bucket) and a replay that patches only the position, the n token ids
  // and the destination of the output copy. What a capture cannot hold is card 1's half of a *banded* attention
  // launch: those kernels carry the position by value, and a spliced child graph — the only way to get a second
  // card's work into the step graph — is frozen once the executable exists (decode_graph.h has the
  // measurements). bands_split() is exactly the case a capture is not built for.
  //
  // Allocates the batch state and captures card 1's half of every MoE layer at width n. Idempotent per width.
  bool prepare_batch_graph(int n, std::string* error);
  // The verify step at width n: the embedding rows read out of the staged ids, the layer loop, the head, the
  // argmax and the copy of its n ints into the decoder's pinned staging, enqueued on the capture stream with
  // the position-bearing launches and the output copy registered.
  void enqueue_batch_graph(int n, int pos, DecodeGraphCapture* cap);
  // True when some full-attention layer's KV plan puts band 1 on the other card.
  bool bands_split() const;
  // The device block the verify step's embedding node reads its n token ids from.
  int* batch_ids_dev() const { return ba_.dev_ids; }

 private:
  struct ExpertRow {
    struct Args {
      const std::uint8_t* w = nullptr;
      const std::uint8_t* scales = nullptr;
      float scale = 1.0f;
    };
    Args gate, up, down;
    int span = 0;  // which device holds this expert
  };

  struct FusedTable {
    std::vector<kernels::FusedExpertLayer> host;  // LAYERS * EXPERTS, indexed [layer * EXPERTS + expert]
    kernels::FusedExpertLayer* device = nullptr;
  };

  // ------------------------------------------------------------ tensor-parallel weights
  //
  // Under `QWEN35MOE_SPLIT_MODE=tp` every weight tensor keeps all of its rows on both spans and half of its
  // columns (placement.h, SplitAxis::Input): a matmul is y_partial = W[rows, my columns] @ x[my columns], and
  // the two partials are summed by one exchange round. Under `tp-output` each span owns whole output rows
  // instead, and the round assembles the vector. Activations are replicated either way: norms, residuals and the
  // GDN recurrence run on both cards. `TpMatmul` is a matrix's per-span view, resolved once at init so the
  // per-token path does no name lookup.
  struct TpMatmul {
    const std::uint8_t* w[2] = {nullptr, nullptr};
    const std::uint8_t* s[2] = {nullptr, nullptr};  // block scales (NVFP4 only)
    float scale = 1.0f;                             // per-tensor weight scale
    // Per-output-row BF16 weight scales (the unsloth NVFP4 export's [rows, 1] weight_scale tensors),
    // resolved per span at init: replicated for an Input-split matrix, this span's row half for an
    // Output-split one. Null on the per-tensor checkpoints, where `scale` rules as before.
    const __nv_bfloat16* row_scales[2] = {nullptr, nullptr};
    int rows = 0;                                   // output rows, both spans alike
    int cols = 0;                                   // input width of the whole tensor
    int span_cols[2] = {0, 0};                      // this span's logical input columns
    int span_begin[2] = {0, 0};                     // first input column this span reads
    int out_begin[2] = {0, 0};                      // output rows this span computes, and where they start
    int out_rows[2] = {0, 0};                       // (Output axis only; the rest compute every row)
    bool split = false;                             // false: replicated, no round
    bool output = false;                            // true: the round gathers, false: it sums
    [[nodiscard]] bool nvfp4() const noexcept { return s[0] != nullptr; }
  };

  // One span's view of a MoE layer's routed-expert block. Every expert of the layer sits in the same stride on
  // that span, so the kernel needs the block base, the stride and the per-projection offsets only.
  struct TpExpertBlock {
    const std::uint8_t* base = nullptr;
    std::int64_t stride = 0;
    std::int64_t gate_w = 0, up_w = 0, down_w = 0;
    std::int64_t gate_s = 0, up_s = 0, down_s = 0;
    int gate_cols = 0, gate_begin = 0;   // this span's logical columns of gate/up, and where they start
    int down_cols = 0, down_h_begin = 0;  // the same for down, over the intermediate width
    int row_begin = 0, row_count = MOE_INTER;      // the output rows of gate/up this span computes
    int down_row_begin = 0, down_row_count = HIDDEN;  // the same for down
  };

  struct TpLayer {
    TpMatmul in_qkv, in_z, out_proj;
    const std::uint8_t* in_a[2] = {nullptr, nullptr};
    const std::uint8_t* in_b[2] = {nullptr, nullptr};
    TpMatmul q_proj, k_proj, v_proj, o_proj;
    TpMatmul shared_gate, shared_up, shared_down;
    // The unsloth export's mixed dialect: layers 0-31 ship NVFP4 experts, layers 32-39 ship FP8
    // experts with per-row BF16 scales. Detected from the plane byte counts at table build.
    bool experts_fp8 = false;
    bool shared_fp8 = false;
    const std::uint8_t* router[2] = {nullptr, nullptr};
    const __nv_bfloat16* shared_gate_w[2] = {nullptr, nullptr};
    TpExpertBlock experts[2];
    const float* input_norm[2] = {nullptr, nullptr};
    const float* post_norm[2] = {nullptr, nullptr};
    const float* conv_w[2] = {nullptr, nullptr};
    const float* dt_bias[2] = {nullptr, nullptr};
    const float* a_log[2] = {nullptr, nullptr};
    const float* gdn_norm[2] = {nullptr, nullptr};
    const float* q_norm[2] = {nullptr, nullptr};
    const float* k_norm[2] = {nullptr, nullptr};
  };

  // A span's activation buffers. Span 0 aliases the single-card members below, so the expert-parallel path and
  // the tensor-parallel one share the allocation code; span 1 is allocated only under tp.
  struct Acts {
    float* x = nullptr;
    float* h = nullptr;
    float* h2 = nullptr;
    float* y = nullptr;
    float* qkv = nullptr;
    float* qkv2 = nullptr;
    float* z = nullptr;
    float* a = nullptr;
    float* b = nullptr;
    float* beta = nullptr;
    float* g = nullptr;
    float* gout = nullptr;
    float* q_lin = nullptr;
    float* k_lin = nullptr;
    float* v_lin = nullptr;
    float* qgate = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* attn = nullptr;
    float* q_attn = nullptr;    // this span's query heads of the mixer, split out of qgate and rotated
    float* gate_attn = nullptr;  // the same heads' output gate
    float* moe = nullptr;
    float* shared = nullptr;
    float* sh = nullptr;
    float* su = nullptr;
    float* gdn_state = nullptr;
    float* conv_state = nullptr;
    float* gdn_ckpt = nullptr;  // this span's rollback copy (tp keeps one per card)
    float* conv_ckpt = nullptr;
    int* ids = nullptr;
    float* weights = nullptr;
    float* router_logits = nullptr;
    float* logits = nullptr;    // head output: the last layer's card runs the head, so this is per-span too
    int* argmax = nullptr;
    float* argmax_val = nullptr;
    float* scale2 = nullptr;  // [LAYERS, EXPERTS, 3] per-expert weight_scale_2
  };

  const PlacedTensor* plane(const std::string& name, int span) const;
  void* span_base(int span) const;
  const float* f32_on(const std::string& name, bool plus_one, int span);
  // The chunk path's FP32 view of a small tensor. Under tp and the dense mirror a shard reads its own span's
  // plane; under the layer split a tensor has one plane, on the card that owns its layer, which is the running
  // one, so it resolves by name the way the step path does.
  const float* chunk_f32(const std::string& name, bool plus_one, int shard_card);
  void build_tp_tables();
  TpMatmul tp_matmul(const std::string& base, int rows, int cols, bool nvfp4);
  void alloc_span_acts(int d);

  // ---- the step's exchange: collective.h's ExchangeRing ----
  //
  // One round is one launch per card: the card's partial goes into its ring slot, the launch waits for the
  // peer's fill and adds it in place (or gathers it). The cross-card edge is a flag in mapped host memory, so no
  // event is recorded, nothing is baked into a graph, and a round rides the card's own step stream - the slot
  // count and the streams are in decoder.cu's measurement note.
  void tp_exchange_init();
  void tp_exchange_free();
  // This span's plane of one matmul into `y`, on `st`: `rows` wide, reading `x` from the span's first column.
  void tp_gemv(int card, const TpMatmul& m, const float* x, float* y, int rows, cudaStream_t st);
  void tp_gemv_local(int card, const TpMatmul& m, const float* x, float* y, cudaStream_t st);
  // `count` of this span's FP8 projections over one shared input row, in a single launch; falls back to
  // tp_gemv_local per entry for any shape the group cannot serve. Single-token step only (n = 1).
  void tp_gemv_group(int card, const TpMatmul* const* m, float* const* y, int count, const float* x,
                     cudaStream_t st);
  // One matmul of the step: this span's plane, then the round that leaves the whole output at `block + offset`
  // on both cards.
  void tp_mm(int card, const TpMatmul& m, const float* x, float* block, int offset);
  // A round whose payload is not a matmul's output: this card's partial at `block` is summed in place.
  void tp_sum_round(int card, float* block, int n);
  // The output-axis equivalent for a block that is `groups` intervals of `stride` floats: this span holds its
  // own `count` rows of each interval and both cards end with every interval whole in `out`. The routed
  // experts' gate/up block is sixteen intervals, the down block and every dense matmul just one.
  void tp_gather_rows(int card, const float* own, int groups, int stride, const int begin[2], const int count[2],
                      float* out);
  // One round of the MoE block under the output-axis expert layout: `rows` rows of `groups` intervals of `stride`
  // floats in `out`, each interval this span's `count[card]` rows at `begin[card]` (disjoint between the spans),
  // then the shared expert's partials at `sum_begin`, which the pair adds. `payload` is each card's packed block
  // and `out` each card's assembled stage. Both halves are enqueued here, so it is called once a round — not
  // inside a per-card loop, which enqueues the round twice and measured 2.4x the rounds' cost at n = 1.
  void tp_expert_gather(int rows, int groups, int stride, int group, const int begin[2], const int count[2],
                        int sum_begin, int sum_count, float* const payload[2], float* const out[2]);
  // The same handshake used as a one-way copy: card 0 gathers its own row and card 1 gathers it from the peer,
  // so both end with card 0's block. Used once per full-attention layer to give card 1 the mixer output the
  // split `o_proj` needs.
  void tp_broadcast(int bucket);
  void tp_body(int token, int pos);
  void tp_linear_layer(int l, int pos);
  void tp_full_layer(int l, int pos);
  void tp_moe(int l);
  // One exchange round that turns the vocab-split lookup's zero-filled rows into the whole row on both spans.
  void tp_embed_round(int d, float* x, int rows, int slot, cudaStream_t st);
  void tp_step_batch(const int* ids, int n, int pos, int* next_tokens);
  // QWEN35MOE_TP_COLLTEST=N: prices one round at every payload width the call sites use, N rounds each.
  // Measurement only.
  void tp_collective_probe(int rounds);
  void tp_gdn_copies(bool save);

  // ---- the verify block under tensor parallel: n rows in one pass over each span's plane ----
  //
  // The width-batched kernels are the expert-parallel path's; a tp plane holds half of every tensor's input
  // columns, so the block runs the same layer loop as tp_body over n rows: each projection is one n-row GEMV per
  // span, its group is summed by one ring round of n rows, and the mixer, the GDN recurrence and the attention
  // run locally on both cards over the same replicated activations. The routed experts keep the split kernels'
  // arithmetic, looped over the block's rows so an expert's weight rows are read once for all of them.
  void ensure_tp_batch();
  // The output-axis layout keeps its planes whole per span and is not batched: n single-token steps.
  void tp_batch_serial(const int* ids, int n, int pos, int* next_tokens);
  // The block without its head: the layer loop and the final norm card 0's head reads.
  void tp_batch_trunk(const int* ids, int n, int pos);
  void tp_batch_body(const int* ids, int n, int pos, int* next_tokens);
  void tp_batch_linear_layer(int l, int n);
  void tp_batch_full_layer(int l, int pos, int n);
  void tp_batch_moe(int l, int n);
  void tp_batch_gemv_local(int card, const TpMatmul& m, const float* x, int x_stride, float* y, int y_stride, int n);
  void meg_batch_linear_layer(int l, int n);
  void meg_batch_full_layer(int l, int pos, int n);
  void meg_batch_moe(int l, int n);
  void meg_batch_trunk(const int* ids, int n, int pos);
  void meg_batch_body(const int* ids, int n, int pos, int* next_tokens);
  void meg_batch_enqueue_card(int d, int n, int pos, cudaStream_t st, DecodeGraphCapture* cap);
  std::array<DecodeGraph, 2>* meg_batch_graph_for(int n, int pos);
  bool meg_batch_graph_run(std::array<DecodeGraph, 2>* pair, const int* ids, int n, int pos, int* next_tokens,
                           std::string* error);
  // One projection's n-row plane into `y`: rows and columns are the tensor's, `x_stride` is the row length of
  // the activation (a span reads a column slice of a wider row) and `y_stride` the row length of the output.
  void tp_batch_gemv(int card, const TpMatmul& m, const float* x, int x_stride, float* y, int y_stride, int n);
  // One ring round over a span's n-row block: both cards' partials are summed in place, so both end with the
  // whole group. `floats` is the payload of one round, n rows of the fused group.
  void tp_batch_round(float* const block[2], int floats, int bucket = 0);
  // The same handshake as a one-way copy of card 0's block to card 1 (a whole cache on card 0).
  void tp_batch_broadcast(float* const block[2], int floats);

  void* ptr(const std::string& name) const;
  // One span's copy of a tensor that both cards hold whole: under the dense mirror every layer's dense slots are
  // placed on both spans, so a chunk stage addresses card d's copy by the same name (uploader.h).
  const void* weight_on(int card, const std::string& name) const;
  // FP32 view of a BF16 checkpoint tensor (norms, A_log, dt_bias, conv1d): converted once at first use.
  // `plus_one` applies the Qwen3_5MoeRMSNorm convention y = x/rms * (1 + w); the GDN gated norm uses w.
  const float* f32(const std::string& name, bool plus_one = false);
  float scalar(const std::string& name, float fallback) const;
  // The unsloth NVFP4 export carries per-output-row BF16 weight scales: a `<base>.weight_scale` tensor of
  // `rows * 2` bytes instead of the 4-byte per-tensor F32 scalar. Returns the placed vector for one span,
  // or null when the base uses the scalar form (every other checkpoint). The span's copy must hold exactly
  // `rows` BF16 values: the replication of an Input-split matrix's scales, or this span's row half of an
  // Output-split one — anything else is not the row form and reads as null.
  const __nv_bfloat16* row_scales_for(const std::string& base, int span, int rows) const;
  bool head_fp8_ = false;  // lm_head is FP8 E4M3 (unsloth) rather than NVFP4 (nvidia)
  int row_scaled_planes_ = 0;  // init diagnostic: FP8 planes that resolved a per-row scale vector
  void fp8_gemv(const std::string& base, const float* x, float* y, int rows, int cols);
  void nvfp4_gemv(const std::string& base, const float* x, float* y, int rows, int cols);

  void layer(int l, int pos);
  void linear_layer(int l);
  void full_layer(int l, int pos);
  void moe(int l);

  // ---- the batch path's private half: same layers, n rows ----
  void ensure_batch();
  void ensure_gdn_checkpoint();
  // `captured` marks the graph form: the id block is already in device memory (a replay stages it) and nothing
  // in here may read an activation back to the host.
  void batch_trunk(const int* ids, int n, int pos, bool captured);
  // The head for the rows named, from the last trunk's final-normed activations. One row at a time: a prefill
  // asks for the last prompt row, not for a block.
  void batch_head_rows(const int* rows, int count);
  // Appends one routing record per row of `ids_dev` when QWEN35MOE_ROUTE_LOG is set. Never called inside a
  // capture: it copies to the host.
  void log_route(int l, int pos0, int rows, const int* ids_dev, const float* logits_dev);
  void batch_body(const int* ids, int n, int pos, bool captured);
  void batch_linear_layer(int l, int n);
  void batch_full_layer(int l, int pos, int n);
  void batch_moe(int l, int n, bool captured);
  // The full-attention layer's attention at verify width, one cache or two. `m` is the block's query, its new
  // K/V rows, its output and its split states: the verify block's own buffers for step_batch, one span's or one
  // chunk's buffers for the prefill paths.
  struct Mixer {
    const float* q = nullptr;
    const float* k = nullptr;
    const float* v = nullptr;
    float* out = nullptr;
    kernels::BatchSplitState* partial = nullptr;
  };
  void batch_attention_local(int slot, int pos, int n, const Mixer& m);
  void batch_attention_bands(int slot, int pos, int n, const Mixer& m);
  // The KV-head plan's verify attention: each band holds one KV head over the whole position range, and both
  // run the decode path once per query row.
  void batch_attention_heads(int slot, int pos, int n, int splits, const Mixer& m);
  // Card 1's half of MoE layer `l` at width n, captured on its own as a child graph.
  cudaGraph_t batch_hop_graph(int l, int n) const;
  // The captured verify step for (n, `pos`'s bucket), building it on first use.
  DecodeGraph* batch_graph_for(int n, int pos);

  // ---- the prefill chunk's private half: the same layers, kPrefillRows rows ----  //
  // `chunk_*` is the expert-parallel half (all dense weights on card 0, the routed experts split), `tp_chunk_*`
  // the tensor-parallel one (each span computes its plane and one ring round per group).
  struct ChunkDense {
    const void* w = nullptr;
    const std::uint8_t* s = nullptr;  // block scales, NVFP4 only
    float scale = 1.0f;
    const __nv_bfloat16* row_scales = nullptr;  // per-output-row FP8 scales (unsloth); chunk_gemm applies
                                                // them in one pass over the tile's output after the GEMM
    int rows = 0;
    int cols = 0;   // this card's columns of the weight
    int begin = 0;  // first column of this card's slice inside the activation row
    kernels::PrefillWeight type = kernels::PrefillWeight::Fp8;
  };
  // One projection of the chunk on one card through the prefill GEMM, on that card's stream: `rows` rows of the
  // chunk starting at `row_begin`, whole output rows over the weight's full reduction range.
  // `st` overrides the card's primary stream (the overlap's A section launches on the secondary ones).
  void chunk_gemm(int card, const ChunkDense& m, const float* x, int x_stride, float* y, int y_stride,
                  int row_begin, int rows, cudaStream_t st = nullptr);
  ChunkDense chunk_dense(int card, const std::string& base, int rows, int cols,
                         kernels::PrefillWeight type) const;
  void ensure_chunk();
  void chunk_trunk(const int* ids, int n, int pos);
  // The head on the requested rows only: row j of `rows` lands at logits + j * VOCAB.
  void chunk_head_rows(const float* x, const int* rows, int count, float* logits);
  void chunk_linear_layer(int l, int n);
  void chunk_full_layer(int l, int pos, int n);
  void chunk_moe(int l, int n);
  // The mixer of one full-attention layer over n rows: the chunk kernel above when the card addresses the cache
  // whole and the chunk reaches a query tile, the BATCH_MAX-row sub-blocks below that and for a position band.
  void chunk_attention(int slot, int pos, int n, const float* q, const float* k, const float* v, float* out,
                       kernels::BatchSplitState* partial);
  // The chunk-width mixer (kernels/attn/prefill_flash): store the chunk's rows, attend the whole chunk in one
  // pass, merge its key splits. `band` is a cache the card addresses whole — both KV heads for an ep cache, one
  // KV head for a tp card — and `partial` that card's split states.
  void chunk_attention_flash(const Mixer& m, int pos, int n, const KvBand& band, int kv_heads, int kv_head_base,
                             int head_begin, int head_count, kernels::PrefillSplitState* partial,
                             cudaStream_t stream);
  // The mixer when the KV plan is a head split and there is no peer chunk state (ep at a capacity that engages
  // the bands): the chunk's q / new K/V cross through pinned memory and the peer's half of the output comes back,
  // the verify block's exchange at chunk width.
  void chunk_attention_head_split(int pos, int n, const Mixer& m, const KvBands& bands);
  int chunk_attn_splits(int head_count, int n, int impl, int kv_heads) const;
  // The GDN scan over n rows: launches of at most GDN_CHUNK_MAX with the state carried in place (the WY
  // kernel keeps it in registers), or the BATCH_MAX-row sub-blocks when pinned off.
  void chunk_gdn_steps(int l, int n, float* state, const float* q, const float* k, const float* v,
                       const float* beta, const float* g, float* out, cudaStream_t st);
  void tp_chunk_trunk(const int* ids, int n, int pos);
  // PR-2b-2-ii: the trunk split. A = {ids H2D, embedding, embed round, vision inject} - the only work with NO
  // dependency on the previous block - runs on s2_/s3_; B = the 40 layers + final norm on s_/s1_ (stream order
  // IS the gdn/conv/KV carry). set alternates the act buffers; the sequential path always uses 0.
  void tp_chunk_A(const int* ids, int n, int set, bool l0_pre = false);
  void tp_chunk_B(int n, int pos, int set, bool l0_pre = false);
  void tp_chunk_linear_layer(int l, int n, int set = 0, int phase = 0);  // phase: 0 full, 1 in_proj only, 2 rest
  void tp_chunk_full_layer(int l, int pos, int n, int set = 0);
  void tp_chunk_moe(int l, int n, int set = 0);

  // ---- the balanced expert-parallel chunk: both cards on one layer ----------------------------------------
  //
  // `ep` with the dense mirror (uploader.h, QWEN35MOE_DENSE_MIRROR=1) gives the chunk a token-row range per
  // card: card d runs every dense GEMM of the layer for rows [begin[d], begin[d] + count[d]) over the weight's
  // full reduction range. Whole output rows, no partial sums and no change of reduction order, so a row is bit
  // for bit what one card computes for it, and a single row — decode — stays where it is.
  //
  // Everything a row's shard produces stays in the shard: the norms, the residual, the shared expert and the
  // routed experts' merged output. Only two things cross, and only where the layer makes them cross:
  //   - the GDN scan is serial in position, so card 0's rows advance the recurrent and conv state and card 1's
  //     rows advance it from there (2 MB of state and 96 KB of conv history a linear layer);
  //   - the full-attention cache is card 0's, so card 1's rows of q/k/v cross on the way in (2.6 MB) and their
  //     share of the mixer output on the way back (2 MB a full layer).
  // The routed experts need every row on both cards, so the pair swaps its row ranges twice a layer — the MoE
  // input with its routing, then the merged partial — through one pinned slot per parity of the layer index.
  //
  // MEASURED (supra, 2x 5070 Ti, K8V8, 256-row chunks, 2026-11-29): the split does not pay at this chunk width,
  // and the staged profile says why. Per chunk at 1024 positions, one card (the `ep` path this is the A/B
  // against) spends linear-in 14.0, GDN 9.4, linear-out 4.2, attention projections 4.7, mixer 1.7, router 8.0,
  // experts 19.3, shared 4.7 ms; the split takes the dense stages to 8.8 / 2.9 / 3.1 / mixer 4.2 and the router
  // to 5.5, but the GDN goes 9.4 -> 20.0 (state copies are 8.4 MB a linear layer, 10.6 ms a chunk), the expert
  // stage 19.3 -> 24.7 (the pair now needs each other's rows before it starts) and the mixer 1.7 -> 4.2 (the
  // q/k/v block crosses). Net prefill 3146 -> 2900 tok/s at 1024, 3199 -> 2934 at 4096 and 2315 -> 2175 at
  // 16384. The FLOP split is 79/21 as the plan says; the wall-clock split is not, because the experts are
  // DRAM-bound and the GDN is a 9.4 ms serial stage that the pair can only run one card at a time.
  struct ChunkSplit {
    int begin[2] = {0, 0};
    int count[2] = {0, 0};
    [[nodiscard]] bool on() const noexcept {
      return count[0] > 0 && count[1] > 0 && begin[1] == count[0];
    }
  };
  // What a stage of one card covers: `begin` rows of the chunk from `row_begin`, on `card`.
  struct Shard {
    int card = 0;
    int row_begin = 0;
    int rows = 0;
    [[nodiscard]] bool empty() const noexcept { return rows <= 0; }
  };
  bool chunk_balanced() const noexcept { return dense_mirror_ && dev1_ != dev0_; }
  void chunk_split_plan(int n);
  // One card's shard of the chunk: the rows it owns, empty when the balanced path is not in use.
  Shard shard(int card) const;
  // The chunk buffer set a shard runs on — `ca_`, `cm_`, `batch_`, `chunk_partial_` are indexed by this. Under the
  // row split the shard index is the card; under the layer split the shards collapse to one (no row crosses) and
  // that shard runs on the layer's owner, whose sets live at `active_span_`.
  int chunk_set(int card) const { return layer_split_ ? active_span_ : card; }
  // The two-card staging of the fast path, one slot per parity of the layer index; `[dir]` is the card that
  // posts it. A round is: the poster's device-to-host copy, its ready event, the peer's wait and host-to-device
  // copy. The parity keeps a layer's staging out of its successor's way.
  struct ChunkShard {
    float* rows[2] = {nullptr, nullptr};     // [dir]: the poster's rows of an activation, HIDDEN wide
    float* partial[2] = {nullptr, nullptr};  // [dir]: the poster's expert output, for the peer's rows
    int* ids[2] = {nullptr, nullptr};        // [dir]: kPrefillRows x TOP_K
    float* weights[2] = {nullptr, nullptr};
    float* qkv = nullptr;                    // card 1 -> card 0: q, then k, then v, full rows
    float* attn = nullptr;                   // card 0 -> card 1: the mixer's output rows
    float* state[2] = {nullptr, nullptr};    // [dir]: the GDN state, then the conv history
    cudaEvent_t ready_rows[2] = {};          // [dir]: the rows and their routing are staged
    cudaEvent_t ready_part[2] = {};          // [dir]: the expert partial is staged
    cudaEvent_t ready_state[2] = {};         // [dir]: the chained state is staged
    cudaEvent_t ready_qkv = nullptr;
    cudaEvent_t ready_attn = nullptr;
  };
  ChunkShard cshard_[2];
  float* chunk_xstage_ = nullptr;          // the residual stream's rows, staged at both ends of the chunk
  cudaEvent_t cx_embed_ = nullptr;         // card 0's embedding rows are staged
  cudaEvent_t cx_gather_ = nullptr;        // card 1's rows of the trunk's output are staged
  float* chunk_state_1_ = nullptr;         // card 1's own recurrent state and conv history
  float* chunk_conv_1_ = nullptr;
  bool chunk_bal_ready_ = false;
  float chunk_split_ratio_ = 0.5f;  // QWEN35MOE_CHUNK_SPLIT: card 0's share of the chunk's rows

  // One token's kernels on `s_`: the embedding, the LAYERS layers, the final norm and the lm_head GEMV. The
  // eager path passes the token id as an argument; a capture reads it from token_dev_ so one graph serves every
  // token, and registers the position-bearing launches so the replay can rewrite them. Both issue the same
  // kernels in the same order. The host readback stays in step().
  void body(int token, int pos, bool captured);
  // Wraps a launch whose by-value argument carries the position: a plain call when not capturing.
  template <typename Args, typename Launch>
  void at(const Args& args, std::size_t pos_offset, Launch&& launch, bool is_rope = false);
  // The same for a launch that appends several nodes with different argument lists, which the batch attention
  // does: two store kernels take the struct plus a side, the verify kernel takes the struct alone. `counts` names
  // each node's argument count, in launch order.
  template <typename Args, typename Launch>
  void at_multi(const Args& args, std::size_t pos_offset, const int* counts, int expected, Launch&& launch,
                bool is_rope = false);
  // Stream-ordered equivalents of the synchronous CUDA calls. A cudaMemset or cudaMemcpy issued during a
  // capture enqueues nothing and reports no error, so the captured path must not use them.
  void clear(void* p, std::size_t bytes);
  void copy(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind);
  // Blocking device-to-host read of the step outputs, ordered against `s_`.
  void read_back(void* dst, const void* src, std::size_t bytes);
  // The captured step for `pos`'s bucket, building it on first use. Null when the graph is off, not yet
  // primed, or unavailable for this bucket.
  DecodeGraph* graph_for(int pos);

  // The old fixed rule's column width, one flash-decode split per this many positions; QWEN35MOE_ATTN_SPLITS_WAVE=0
  // keeps it for an A/B against the wave rule.
  static constexpr int kSplitPositions = 2048;

  const TextArena* arena_ = nullptr;
  std::unordered_map<std::string, const PlacedTensor*> placed_;
  std::unordered_map<std::string, std::array<const PlacedTensor*, 2>> planes_;  // [name][span]
  std::unordered_map<std::string, float> scalars_;
  std::vector<std::vector<ExpertRow>> experts_;
  std::unordered_map<std::string, float*> f32_;
  int max_pos_ = 0;
  int last_pos_ = 0;

  // activations and small states
  float* x_ = nullptr;
  float* h_ = nullptr;    // normed hidden, MoE input
  float* h2_ = nullptr;   // post-attention norm output
  float* y_ = nullptr;    // projection output before the residual add
  float* qkv_ = nullptr;  // conv input
  float* qkv2_ = nullptr; // conv output
  float* z_ = nullptr;    // GDN gate projection
  float* a_ = nullptr;
  float* b_ = nullptr;
  float* beta_ = nullptr;
  float* g_ = nullptr;
  float* gout_ = nullptr;   // GDN output before the gated norm
  float* q_lin_ = nullptr;  // gathered q/k/v when the export keeps the per-key-head grouping
  float* k_lin_ = nullptr;
  float* v_lin_ = nullptr;
  bool grouped_qkv_ = false;
  float* qgate_ = nullptr;  // q_proj rows: query then gate
  float* k_ = nullptr;
  float* v_ = nullptr;
  float* attn_ = nullptr;
  float* q_attn_ = nullptr;   // contiguous query half of q_proj
  float* gate_attn_ = nullptr;  // contiguous gate half of q_proj
  float* moe_out_ = nullptr;
  float* shared_out_ = nullptr;
  float* shared_h_ = nullptr;
  float* shared_up_ = nullptr;
  float* logits_ = nullptr;
  kernels::SplitState* kv_partial_home_ = nullptr;  // the init allocation, before any rebind_acts alias

  kernels::SplitState* kv_partial_ = nullptr;  // [ATTN_HEADS * kMaxSplits]
  KvBands kv_bands_[NUM_FULL_LAYERS] = {};  // one plan per full-attention layer; count 1 is the plain cache
  KvBandExchange kv_exchange_ = {};          // peer staging for a two-card plan, shared by every layer
  bool kv_bands_on_ = false;       // QWEN35MOE_KV_BANDS=1 and a two-card plan that fitted
  int kv_band_min_pos_ = 0;        // capacity below which the plan is not split (measured break-even)
  float kv_band_ratio_ = KV_BAND_RATIO;  // card 0 : card 1 share of the positions
  bool attn_splits_wave_ = true;         // the wave rule; QWEN35MOE_ATTN_SPLITS_WAVE=0 restores the fixed split
  int attn_splits_pin_ = 0;              // QWEN35MOE_ATTN_SPLITS=n: pin the column count for an A/B sweep
  int sm_count_ = 1;                     // multiprocessors on card 0, which is what the wave rule counts
  kernels::KvType kv_type_k_ = kernels::KvType::Bf16;  // -ctk
  kernels::KvType kv_type_v_ = kernels::KvType::Bf16;  // -ctv
  kernels::KvType kv_type_k_drafter_ = kernels::KvType::Q4_0;  // -ctkd, for the drafter's own cache
  kernels::KvType kv_type_v_drafter_ = kernels::KvType::Q4_0;  // -ctvd
  float* gdn_state_ = nullptr;   // [NUM_LINEAR_LAYERS, LIN_VALUE_HEADS, LIN_KEY_DIM, LIN_VALUE_DIM]
  float* conv_state_ = nullptr;  // [NUM_LINEAR_LAYERS, CONV_K - 1, LIN_CONV_DIM]

  // Layer split: a logical span is a role (primary, peer), and the table says which physical arena plays it for
  // the layer being run. Under every other layout the map is the identity and never moves, so all the code that
  // says "span 0" keeps meaning card 0.
  int span_of_[2] = {0, 1};
  int active_span_ = 0;  // which logical role the last layer ran on
  int layer_span_[LAYERS + MTP_LAYERS] = {};  // the logical span that owns each layer
  bool layer_split_ = false;
  // Drafter-feed bridge (layer split): one primary-card row, lazily allocated.
  float* feed_row_dev_ = nullptr;
  // Multimodal RoPE state (see set_rope_delta): the decode-time angle shift, and the per-chunk MRoPE arrays
  // and vision embedding slices armed by step_chunk_ingest for the duration of one call.
  int rope_delta_ = 0;
  bool chunk_mrope_ = false;
  std::span<const vision::qwen3vl::VisionChunkSlice> chunk_slices_;
  std::vector<int> safe_ids_;  // host scratch: ids with image placeholders sanitized, [kPrefillRows]
  void ensure_chunk_vision();  // the MRoPE arrays and BF16 row staging on every chunk card (lazy, first image)
  void chunk_inject_vision();  // stage chunk_slices_ into ca_[d].x on the cards that hold the chunk's rows

  int dev0_ = 0;
  int dev1_ = 1;
  float* peer_x_ = nullptr;    // device 1: MoE input
  float* peer_h_ = nullptr;    // device 1: expert intermediate
  float* peer_up_ = nullptr;   // device 1: expert intermediate
  float* peer_out_ = nullptr;  // device 1: expert output
  float* pinned_in_ = nullptr;
  float* pinned_out_ = nullptr;

  FusedTable fused_[2];
  float* fscratch_gate_[2] = {};
  float* fscratch_up_[2] = {};
  float* fscratch_down_[2] = {};
  int* peer_ids_ = nullptr;
  float* peer_weights_ = nullptr;

  // Double-buffered pinned exchange: x + ids + weights out, y back. One slot per parity of the layer index.
  struct Exchange {
    float x[HIDDEN];
    int ids[8];
    float weights[8];
    float y[HIDDEN];
  };
  Exchange* pinned_ = nullptr;             // [2]
  int exch_ = 0;
  cudaStream_t s1_ = nullptr;
  cudaEvent_t ev_x_[2] = {};               // card 0 records, card 1 waits
  cudaEvent_t ev_x_free_[2] = {};          // card 1 records, card 0 waits
  cudaEvent_t ev_y_[2] = {};               // card 1 records, card 0 waits
  cudaEvent_t ev_y_free_[2] = {};          // card 0 records, card 1 waits
  __nv_bfloat16* peer_router_ = nullptr;  // [LAYERS][ROUTER_EXPERTS][HIDDEN]: the router replicated on card 1

  float* router_logits_ = nullptr;
  int* ids_dev_ = nullptr;
  float* weights_dev_ = nullptr;
  int* argmax_dev_ = nullptr;
  std::vector<float> logits_host_;

  // Graph decode. `s_` is the stream the step's kernels go to: the legacy default stream for the eager path,
  // cap0_ while capturing and replaying. `cap_` is non-null only inside a capture.
  bool use_graph_ = false;     // QWEN35MOE_GRAPH=1; cleared for good by the first capture failure
  bool graph_reported_ = false;
  bool primed_ = false;  // one eager step first: it loads every module a capture is not allowed to load
  cudaStream_t s_ = nullptr;
  cudaStream_t cap0_ = nullptr;
  DecodeGraphCapture* cap_ = nullptr;
  int* token_dev_ = nullptr;
  int* pos_dev_ = nullptr;
  std::vector<cudaGraph_t> hop_graphs_;  // [LAYERS], captured on device 1
  std::unordered_map<int, DecodeGraph> graphs_;

  // ------------------------------------------------------------------ verify-width state (step_batch)
  //
  // Every activation is [BATCH_MAX, width], row-major and contiguous, so row t is position t and a flat
  // launch over n * width covers the block. Allocated on the first step_batch: a single-token run never
  // touches them.
  struct BatchActs {
    float* x = nullptr;       // [n, HIDDEN], the residual stream
    float* h = nullptr;       // [n, HIDDEN], normed mixer input, then the normed lm_head input
    float* h2 = nullptr;      // [n, HIDDEN], normed MoE input
    float* y = nullptr;       // [n, HIDDEN], mixer output
    float* moe = nullptr;     // [n, HIDDEN], routed-expert output (both cards merged)
    float* shared = nullptr;  // [n, HIDDEN], shared-expert output
    float* sh = nullptr;      // [n, SHARED_INTER], shared gate, then the silu product
    float* su = nullptr;      // [n, SHARED_INTER], shared up
    float* qkv = nullptr;     // [n, LIN_CONV_DIM], conv input
    float* qkv2 = nullptr;    // [n, LIN_CONV_DIM], conv output
    float* z = nullptr;       // [n, LIN_VALUE_DIM_TOT]
    float* a = nullptr;       // [n, LIN_VALUE_HEADS]
    float* b = nullptr;
    float* beta = nullptr;
    float* g = nullptr;
    float* gout = nullptr;    // [n, LIN_VALUE_DIM_TOT]
    float* q_lin = nullptr;   // [n, LIN_KEY_DIM_TOT], gathered q/k/v for the recurrence
    float* k_lin = nullptr;
    float* v_lin = nullptr;   // [n, LIN_VALUE_DIM_TOT]
    float* qgate = nullptr;   // [n, Q_PROJ_ROWS]
    float* q = nullptr;       // [n, Q_DIM]
    float* gate = nullptr;    // [n, Q_DIM]
    float* attn = nullptr;    // [n, Q_DIM]
    float* k = nullptr;       // [n, KV_DIM]
    float* v = nullptr;       // [n, KV_DIM]
    float* logits = nullptr;  // [n, VOCAB]
    kernels::BatchSplitState* partial = nullptr;  // [HEADS, kMaxSplits]
    kernels::BatchSplitState* band_states = nullptr;  // [HEADS, 2]: the two bands' merges of their own columns
    // The KV-head plan runs the verify block through the decode path, which keeps its splits in SplitStates.
    kernels::SplitState* head_states = nullptr;  // [HEADS, kMaxSplits]
    float* router_logits = nullptr;               // [n, ROUTER_EXPERTS]
    int* ids = nullptr;        // [n, ROUTER_TOP_K]
    float* weights = nullptr;  // [n, ROUTER_TOP_K]
    int* argmax = nullptr;     // [n]
    int* dev_ids = nullptr;    // [n], the block's token ids for the embedding rows
  };

  // The MoE hop at verify width: one pinned slot per parity of the layer index, n rows of hidden state plus the
  // n x top-k routing, and n rows back.
  struct BatchExchange {
    float x[kernels::BATCH_MAX][HIDDEN];
    int ids[kernels::BATCH_MAX][kernels::ROUTER_TOP_K];
    float weights[kernels::BATCH_MAX][kernels::ROUTER_TOP_K];
    float y[kernels::BATCH_MAX][HIDDEN];
  };

  struct BatchCard {
    float* gate = nullptr;   // [BATCH_PAIRS, MOE_INTER] after the silu step
    float* up = nullptr;     // [BATCH_PAIRS, MOE_INTER]
    float* down = nullptr;   // [BATCH_PAIRS, HIDDEN]
    int* unique_ids = nullptr;
    int* unique_count = nullptr;
    int* pair_unique = nullptr;
    int* pair_of = nullptr;
    int* rows = nullptr;
    kernels::BatchExpertBlock* layers = nullptr;  // [LAYERS * EXPERTS]
    void* peer_x = nullptr;   // card 1 only: the block's hidden states
    void* peer_y = nullptr;   // card 1 only: its expert partial
    int* peer_ids = nullptr;  // card 1 only
    float* peer_weights = nullptr;
  };

  BatchActs ba_;
  // The layer split runs one layer on one card, so each card needs its own activation set: the roles swap between
  // them at the layer where the halves meet, and the residual stream crosses once.
  BatchActs ba_alt_;
  bool ba_alt_ready_ = false;
  int phys_[2] = {0, 0};                 // the physical device behind each logical role
  cudaStream_t streams_[2] = {nullptr, nullptr};
  cudaStream_t layer_streams_[2] = {nullptr, nullptr};  // private per-card streams, layer mode only
  void* layer_stage_[2] = {nullptr, nullptr};              // 2-slot pinned bridge for pipelined residual handoff
  int* layer_ids_[2] = {nullptr, nullptr};                 // 2-slot pinned host ids for async chunk H2D
  cudaEvent_t layer_d2h_done_[2] = {nullptr, nullptr};     // phys_[0]: D2H into layer_stage_[slot] complete
  cudaEvent_t layer_h2d_done_[2] = {nullptr, nullptr};     // phys_[1]: H2D out of layer_stage_[slot] complete
  cudaEvent_t layer_ids_done_[2] = {nullptr, nullptr};     // phys_[0]: H2D out of layer_ids_[slot] complete
  bool layer_h2d_pending_[2] = {false, false};
  bool layer_ids_pending_[2] = {false, false};
  int layer_stage_slot_ = 0;
  int layer_ids_slot_ = 0;
  bool layer_pipe_ = true;  // QWEN35MOE_LAYER_PIPE=0 forces synchronous serial handoff for A/B
  bool layer_roles_ready_ = false;
  // Which residual stream crosses `layer_stage_` when a layer's owner changes: the single-token members, the
  // verify block's pair, or the prefill chunk's per-card sets. All three are `rows` x HIDDEN floats.
  enum Residual : int { kStepResidual = 0, kBatchResidual = 1, kChunkResidual = 2 };
  void activate_layer(int layer, int rows, int residual);
  void ensure_layer_roles();
  void reseed_span0();
  void rebind_acts(int span);
  BatchCard batch_[2];
  BatchExchange* bpinned_ = nullptr;  // [2]

  // Two-band attention at verify width: the peer card runs the flash columns its band owns, merges them into
  // one state per head, and only those states cross (66 KB per layer) — not the per-column states.
  struct BatchBand {
    float* q = nullptr;   // peer-side [n, HEADS, HEAD_DIM]
    float* k = nullptr;   // peer-side [n, KV_HEADS, HEAD_DIM]
    float* v = nullptr;
    float* out = nullptr;             // peer-side [n, HEADS, HEAD_DIM]: a KV-head band's own half of the block
    kernels::BatchSplitState* partial = nullptr;       // [HEADS, kMaxSplits]
    kernels::BatchSplitState* band_states = nullptr;   // [HEADS, 2]
    kernels::SplitState* head_states = nullptr;        // [HEADS, kMaxSplits], the KV-head plan's splits
    float* pinned = nullptr;          // host: q, then k, then v, then the peer's HEADS band states or its half
                                      // of `out`
    cudaEvent_t q_ready = nullptr;      // host card records, peer waits
    cudaEvent_t q_consumed = nullptr;   // peer records, host card waits
    cudaEvent_t states_ready = nullptr; // peer records, host card waits
    cudaEvent_t states_consumed = nullptr;  // host card records, peer waits
    bool q_pending = false;       // the pinned query has not been consumed by the peer yet
    bool states_pending = false;  // the peer's states have not been merged yet
  };
  BatchBand band1_;  // the peer's half of the banded attention; allocated with the rest of the batch state
  cudaEvent_t bev_x_[2] = {};         // card 0 records, card 1 waits
  cudaEvent_t bev_x_free_[2] = {};    // card 1 records, card 0 waits
  cudaEvent_t bev_y_[2] = {};         // card 1 records, card 0 waits
  cudaEvent_t bev_y_free_[2] = {};    // card 0 records, card 1 waits
  int bexch_ = 0;
  bool batch_ready_ = false;
  bool batch_logits_kept_ = false;      // QWEN35MOE_BATCH_LOGITS=1: read the block's logits back
  std::vector<float> batch_logits_host_;    // [n, VOCAB] when kept
  std::vector<float> batch_residual_host_;  // [n, HIDDEN] when kept
  std::vector<int> route_log_;              // QWEN35MOE_ROUTE_LOG: see kRouteRecord
  std::vector<float> route_gap_log_;        // and the 8th/9th score per record
  bool route_log_on_ = false;

  float* gdn_ckpt_ = nullptr;   // [NUM_LINEAR_LAYERS, heads, key, value] FP32
  float* conv_ckpt_ = nullptr;  // [NUM_LINEAR_LAYERS, CONV_K - 1, LIN_CONV_DIM]
  bool gdn_ckpt_ready_ = false;
  float* gdn_anchor_[2] = {nullptr, nullptr};  // per span: the harness's state, see save_anchor_gdn
  float* conv_anchor_[2] = {nullptr, nullptr};

  // ---- the accept loop's recorded recurrent inputs ----
  //
  // Per span and linear layer, the conv input and the two gate projections of the last verify block, copied out
  // before the layer's buffers are reused by the next one. Written only while `linear_record_` is armed; the
  // replay reads them after a restore instead of re-running the trunk over the accepted prefix.
  bool linear_record_ = false;
  int linear_record_rows_ = 0;
  float* lin_rec_qkv_[2] = {nullptr, nullptr};  // [NUM_LINEAR_LAYERS][BATCH_MAX][LIN_CONV_DIM]
  float* lin_rec_a_[2] = {nullptr, nullptr};    // [NUM_LINEAR_LAYERS][BATCH_MAX][LIN_VALUE_HEADS]
  float* lin_rec_b_[2] = {nullptr, nullptr};
  void ensure_linear_record();
  void record_linear_layer(int span, int slot, int n, const float* qkv, const float* a, const float* b);

  // ---- the verify step's graphs ----
  //
  // Card 1's MoE half is position-free, so it is captured once per width and spliced into every bucket of that
  // width, exactly as the single-token hop is. The step graphs themselves are keyed by (n, split bucket) and
  // hold the patched nodes: the position-bearing launches, and the output copy whose destination is the
  // caller's array.
  std::vector<cudaGraph_t> batch_hop_graphs_;  // [n * LAYERS + l], captured on device 1
  std::vector<char> batch_hop_done_;           // which widths have their hop graphs
  std::unordered_map<int, DecodeGraph> batch_graphs_;
  bool batch_primed_[kernels::BATCH_MAX + 1] = {};  // one eager block per width before its first capture
  bool batch_graph_off_ = false;      // a refused capture turns the verify path eager for the rest of the run
  bool batch_graph_reported_ = false;
  int* argmax_host_ = nullptr;  // pinned [BATCH_MAX]: the output copy's destination while capturing

  // ---- prefill-width state (step_chunk_ingest) ----
  //
  // Every activation is [kPrefillRows, width], row-major and contiguous, so a layer's row passes are one launch
  // over n * width. Allocated on the first chunk, so a decode-only run never touches it. `ca_[0]` is card 0's
  // set; under tp `ca_[1]` is the peer's copy of the same block.
  struct ChunkActs {
    float* x = nullptr;       // [n, HIDDEN], the residual stream
    float* h = nullptr;       // [n, HIDDEN], normed mixer input; the final norm's output on card 0
    float* h2 = nullptr;      // [n, HIDDEN], normed MoE input
    float* y = nullptr;       // [n, HIDDEN], mixer output; the peer's MoE partial lands here
    float* moe = nullptr;     // [n, HIDDEN], routed-expert output (both cards merged)
    float* moe_peer = nullptr;  // [n, HIDDEN], the peer's share of that merge (balanced chunks only)
    float* shared = nullptr;  // [n, HIDDEN], shared-expert output
    float* sh = nullptr;      // [n, SHARED_INTER]
    float* su = nullptr;      // [n, SHARED_INTER]
    float* qkv = nullptr;     // [n, LIN_CONV_DIM]
    float* qkv2 = nullptr;    // [n, LIN_CONV_DIM]
    float* z = nullptr;       // [n, LIN_VALUE_DIM_TOT]
    float* a = nullptr;       // [n, LIN_VALUE_HEADS]
    float* b = nullptr;
    float* beta = nullptr;
    float* g = nullptr;
    float* gout = nullptr;    // [n, LIN_VALUE_DIM_TOT]
    float* q_lin = nullptr;   // [n, LIN_KEY_DIM_TOT]
    float* k_lin = nullptr;
    float* v_lin = nullptr;   // [n, LIN_VALUE_DIM_TOT]
    float* qgate = nullptr;   // [n, Q_PROJ_ROWS]
    float* q = nullptr;       // [n, Q_DIM], post q_norm and rotary
    float* gate = nullptr;    // [n, Q_DIM]
    float* attn = nullptr;    // [n, Q_DIM]
    float* k = nullptr;       // [n, KV_DIM]
    float* v = nullptr;       // [n, KV_DIM]
    float* router_logits = nullptr;  // [n, ROUTER_EXPERTS]
    int* ids = nullptr;              // [n, ROUTER_TOP_K]
    float* weights = nullptr;        // [n, ROUTER_TOP_K]
    int* dev_ids = nullptr;          // [n]
    // Vision chunk scratch, allocated with the first image-bearing prefill (null until then, zero cost for
    // text): the 3-D rope positions of the chunk's rows and the staged BF16 embedding rows.
    int* pos_t = nullptr;            // [kPrefillRows]
    int* pos_h = nullptr;
    int* pos_w = nullptr;
    __nv_bfloat16* vision_rows = nullptr;  // [kPrefillRows, HIDDEN]
  };
  // The expert-parallel chunk's grouped-expert scratch, one set per card, and its hop slot.
  struct ChunkMoeCard {
    float* gate = nullptr;   // [kPrefillRows * TOP_K, MOE_INTER]
    float* up = nullptr;
    float* down = nullptr;   // [kPrefillRows * TOP_K, HIDDEN]
    void* plan_mem = nullptr;
    kernels::PrefillMoePlan plan;
    float* peer_x = nullptr;       // card 1 only
    float* peer_y = nullptr;
    int* peer_ids = nullptr;
    float* peer_weights = nullptr;
    // bf16 transport of the hop, used by the FP4 expert form (whose activations are already e2m1): halves the
    // bytes on the wire, and its ~4e-3 of rounding is orders below that form's 3e-1 bound. The lossless form
    // (QWEN35MOE_PREFILL_FP4=0) keeps the fp32 path, so its byte gate is untouched.
    void* x_bf = nullptr;  // [kPrefillRows * HIDDEN] bf16
    void* y_bf = nullptr;
  };
  ChunkActs ca_[2];
  // PR-2b-2 (overlap): a second ChunkActs set per card so block k+1's A section can write its buffers while
  // block k's B section still reads the other set. Armed only under megatron TP when the card's headroom
  // covers it (the sets are ~450 MB/card at 1024 rows - measured, not guessed); s2_/s3_ carry A, s_/s1_
  // carry B, and the event pairs (cev_a: A done, cev_b: B done, cev_feed: the drafter feed done) are the
  // only cross-stream edges. The feed event matters: A(k+2) reuses set k%2, which the drafter feed reads
  // AFTER B(k) - waiting only on cev_b would let A(k+2) overwrite the residuals mid-feed (collision caught
  // at design time, 2026-12-07).
  ChunkActs ca2_[2];
  bool chunk_overlap_ = false;
  cudaStream_t s2_ = nullptr, s3_ = nullptr;
  cudaEvent_t cev_a_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};  // [card][set] A done on s2/s3
  cudaEvent_t cev_b_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};  // [card][set] B done on s/s1
  cudaEvent_t cev_feed_[2] = {nullptr, nullptr};                        // [set] drafter feed done
  int chunk_parity_ = 0;
  int chunk_last_set_ = 0;  // the set the most recent trunk call used (the head and the feed read from it)
  bool chunk_feed_armed_ = false;  // the last block ran the overlapped path (feed events valid)
  ChunkActs& chunk_acts(int d, int set) { return set ? ca2_[d] : ca_[d]; }
  const ChunkActs& chunk_acts(int d, int set) const { return set ? ca2_[d] : ca_[d]; }
  ChunkMoeCard cm_[2];
  float* chunk_pinned_ = nullptr;  // [2 slots]: x, ids, weights, y of one chunk layer
  bool dense_mirror_ = false;      // span 1 holds every layer's dense slots (uploader.h)
  ChunkSplit csplit_;              // the balanced chunk's row ranges, one per card
  float* chunk_head_ = nullptr;    // device staging for the requested head rows' logits
  int chunk_head_rows_ = 0;
  float* chunk_stage_[2] = {nullptr, nullptr};  // tp: [span] grouped-MoE stage, kPrefillRows * kChunkMoeWidth
  float* chunk_mid_[2] = {nullptr, nullptr};    // tp: [span] down block, kPrefillRows * 2 * HIDDEN
  float* chunk_own_[2] = {nullptr, nullptr};    // tp: [span] the output-axis experts' payload at chunk width
  kernels::BatchExpertBlock* meg_experts_[2] = {nullptr, nullptr};
  float* chunk_head_1_ = nullptr;
  int chunk_head_1_rows_ = 0;
  cudaEvent_t cev_x_[2] = {};
  cudaEvent_t cev_x_free_[2] = {};
  cudaEvent_t cev_y_[2] = {};
  cudaEvent_t cev_y_free_[2] = {};
  bool chunk_ready_ = false;
  int chunk_last_rows_ = 0;   // rows of the last ingested block, and whether it was a chunk or the verify block
  bool chunk_last_ = false;
  bool chunk_mma_ = false;
  bool chunk_fp4_ = false;  // QWEN35MOE_PREFILL_MMA=1: the fp16 tensor-core form instead of the fp32 one
  std::size_t chunk_kv_f16_bytes_ = 0;  // ensure_chunk: the v2 scratch's per-side bytes, 0 = not allocated
  // QWEN35MOE_PREFILL_FP8MMA=1: the FP8 dense linears on the native e4m3 tensor core instead of mma-f16.
  bool chunk_fp8mma_ = false;
  // The serial stages at chunk width. QWEN35MOE_PREFILL_ATTN=0 and QWEN35MOE_GDN_CHUNK=0 pin the BATCH_MAX-row
  // loop for either, which is the A/B against the sub-block path; QWEN35MOE_PREFILL_ATTN_TILE (32|64) and
  // QWEN35MOE_PREFILL_ATTN_SPLITS (1..kChunkAttnSplits) pin the mixer's shape for a sweep.
  bool chunk_attn_flash_ = true;
  bool chunk_gdn_scan_ = true;
  int chunk_attn_tile_ = kernels::PREFILL_TILE_Q;
  int chunk_attn_splits_ = 0;  // 0 takes the rule in chunk_attn_splits
  // Tensor cores for the chunked mixer (kernels/attn/attn_mma.cuh): one block per (KV head, split, 16-row tile)
  // owning the whole GQA group, so a KV row is decoded once for the eight heads that read it. On by default;
  // QWEN35MOE_ATTN_FFMA=1 pins the FFMA tiles of both this and the single-token path.
  bool attn_mma_ = true;
  // The single-token / verify path's tensor-core form, which serves a whole KV group per block and so gets half
  // the blocks a quad-head FFMA block does: 0.92x at depth, measured. QWEN35MOE_ATTN_MMA=1 opts in.
  bool attn_step_mma_ = false;
  // PrefillSplitState per (query head, chunk row, split): the chunked mixer's only scratch beyond the batch
  // block's. One per span, sized for the widest head range a span runs.
  static constexpr int kChunkAttnSplits = 4;
  kernels::PrefillSplitState* chunk_partial_[2] = {nullptr, nullptr};
  // V2 flash-attention pre-dequantized f16 KV scratch `[span][0=K, 1=V]`, allocated in ensure_chunk().
  // attn_mma_v2_: 0 = off (v1 mma), 1 = v2 f16-acc (default), 2 = v2 f32-acc.
  int attn_mma_v2_ = 1;
  void* chunk_kv_f16_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
  // QWEN35MOE_CHUNK_PROF=1: one event per stage transition of a chunk, printed per chunk as ms. Measurement only.
  bool prof_on_ = false;
  std::vector<cudaEvent_t> prof_ev_;
  std::vector<int> prof_stage_;
  int prof_n_ = 0;
  double prof_acc_[16] = {};
  void prof_mark(int stage);
  void prof_flush();
  // The grouped MoE stage's row: the eight selected experts' gate rows, then their up rows, then the shared
  // expert's gate and up. tp_batch_moe's `kStage`, and what one chunk round moves per row.
  static constexpr int kChunkMoeWidth = 2 * TOP_K * MOE_INTER + 2 * SHARED_INTER;


  // ---- tensor-parallel state ----
  //
  // Under tp the step is not captured: every stage runs on both cards and each round switches the host
  // thread's device, which a capture cannot hold (the same reason a two-card band plan stays eager,
  // decode_graph.h).
  bool tp_ = false;
  // The mixer under tp: card d owns KV head d over the whole position range, the query heads that group onto
  // it, and its own cache — so attention is local on both cards and the mixer output feeds each span's o_proj
  // plane directly. Set at init only when the KV plan is a head split and o_proj's plane is exactly one KV
  // head's query heads; otherwise the cache stays whole on card 0.
  bool tp_head_split_ = false;
  kernels::SplitState* tp_kv_partial_[2] = {nullptr, nullptr};  // [span]: the mixer's columns, per card
  // SplitAxis::Output: every round gathers and no matmul sums. Exact but slower than the input-axis layout
  // (supra, 1024 positions: 8.99 against 6.40 ms a token), so it stays a mode and not the default.
  bool tp_output_ = false;
  // The routed experts' planes hold whole output rows (placement.h, experts_on_output_axis): the mixed layout,
  // where every dense plane still sums. The expert passes and their round branch on this, not on `tp_output_`.
  bool tp_experts_output_ = false;
  bool tp_megatron_ = false;
  // PR-2b-1: pair-granularity rounds take slots from this counter (both cards' posts happen inside one host
  // call, so the slot is trivially identical across cards). Per-card-granularity decode posts (tp_mm,
  // tp_sum_round, tp_gather_rows) stay on slot 0: they are stream-sequential and pairing them through a
  // shared counter would need the d==0-first assumption to hold forever.
  int tp_round_seq_ = 0;
  float* argmax_val_dev_ = nullptr;
  void megatron_ensure_experts();
  bool tp_bf16_wire_ = true;  // QWEN35MOE_TP_BF16_WIRE=0 keeps fp32 wire on prefill chunks
  bool meg_use_graph_ = true;  // QWEN35MOE_GRAPH=0 disables Megatron dual-card decode graphs
  cudaStream_t meg_cap_[2] = {nullptr, nullptr};
  int* meg_token_dev_[2] = {nullptr, nullptr};
  int* meg_pos_dev_[2] = {nullptr, nullptr};
  std::unordered_map<int, std::array<DecodeGraph, 2>> meg_graphs_;
  void meg_enqueue_card(int d, int pos, cudaStream_t st, DecodeGraphCapture* cap);
  std::array<DecodeGraph, 2>* meg_graph_for(int pos);
  bool meg_graph_run(std::array<DecodeGraph, 2>* pair, int token, int pos, std::string* error);
  TpLayer tp_layers_[LAYERS];
  Acts acts_[2];                       // [0] aliases the members below, [1] exists only under tp
  float* tp_stage_[2][4] = {};         // [span][width bucket]: the block a round moves, summed or gathered in it
  static constexpr int kTpRingCols = 12288;  // the widest payload one round moves
  ExchangeRing tp_ring_;
  bool tp_nocoll_ = false;             // QWEN35MOE_TP_NOCOLL: price the step without its exchange
  float* tp_own_[2] = {nullptr, nullptr};  // [span]: the output rows this span computed, before a gather
  const __nv_bfloat16* tp_embed_[2] = {nullptr, nullptr};
  // Vocab-split embedding (T-20261204-09 Fix 4): when serving does not upload the MTP block the table is
  // Output-split, so this span holds rows [embed_lo_[d], embed_hi_[d]) of the stored table and the lookup
  // zero-fills the peer's half; one exchange round then restores the whole row bitwise.
  int embed_lo_[2] = {0, 0};
  int embed_hi_[2] = {0, 0};
  bool embed_split_ = false;
  // The trunk's embedding row for the current token, kept on card 0 so the drafter can reuse it instead of
  // looking the id up in a table that, under the vocab split, holds only half the rows on that card.
  float* embed_row_ = nullptr;
  const float* tp_final_norm_[2] = {nullptr, nullptr};
  TpMatmul tp_lm_head_;
  int tp_collectives_ = 0;             // count of rounds enqueued, reported once

  // ---- the verify block's per-span state ----
  //
  // The row-major [n, width] layout of BatchActs, one set per span: under tp every card runs the same layer
  // loop over its own planes, its own GDN state and its own KV head, and the ring leaves both with the same
  // activations. Allocated on the first step_batch, so a single-token run never touches it.
  struct TpBatchActs {
    float* x = nullptr;
    float* h = nullptr;
    float* h2 = nullptr;
    float* y = nullptr;
    float* qkv = nullptr;      // [n, LIN_CONV_DIM]
    float* qkv2 = nullptr;     // [n, LIN_CONV_DIM]
    float* z = nullptr;        // [n, LIN_VALUE_DIM_TOT]
    float* a = nullptr;        // [n, LIN_VALUE_HEADS]
    float* b = nullptr;
    float* beta = nullptr;
    float* g = nullptr;
    float* gout = nullptr;     // [n, LIN_VALUE_DIM_TOT]
    float* q_lin = nullptr;    // [n, LIN_KEY_DIM_TOT]
    float* k_lin = nullptr;
    float* v_lin = nullptr;    // [n, LIN_VALUE_DIM_TOT]
    float* qgate = nullptr;    // [n, Q_PROJ_ROWS]
    float* q = nullptr;        // [n, Q_DIM], post q_norm and rotary
    float* gate = nullptr;     // [n, Q_DIM]
    float* attn = nullptr;     // [n, Q_DIM]
    float* k = nullptr;        // [n, KV_DIM]
    float* v = nullptr;        // [n, KV_DIM]
    float* moe = nullptr;      // [n, HIDDEN]
    float* shared = nullptr;   // [n, HIDDEN]
    int* ids = nullptr;        // [n, ROUTER_TOP_K]
    float* weights = nullptr;  // [n, ROUTER_TOP_K]
    float* router_logits = nullptr;  // [n, ROUTER_EXPERTS]
    kernels::BatchSplitState* partial = nullptr;  // [HEADS, kMaxSplits], this span's KV heads
    int* dev_ids = nullptr;    // [n], this span's embedding rows
    // The dedup plan of the routed experts at verify width. The union of the block's n * TOP_K (token, expert)
    // pairs is built on the device in first-seen order, so one read of an expert's plane serves every token
    // that selected it (kernels/batch/batch_moe.h's plan shape).
    int* plan_unique = nullptr;   // [BATCH_PAIRS], first-seen order
    int* plan_count = nullptr;    // one int
    int* plan_pair_of = nullptr;  // [BATCH_PAIRS * BATCH_MAX] -> pair (t * TOP_K + k), -1 when unused
    int* plan_rows = nullptr;     // [BATCH_PAIRS] pairs the unique expert holds
  };
  TpBatchActs tb_[2];
  // One contiguous staging per card so a layer's independent projections cross in one ring round instead of
  // one per projection: `qkv` then `z` for a linear layer, `q`, `k` then `v` for a full one. The sub-blocks
  // stay contiguous at their own row widths, so the consumers above read them unchanged.
  float* tp_fused_[2] = {nullptr, nullptr};
  // The two fused groups' per-row blocks, `BATCH_MAX * width` floats each: [1] is the MoE gate/up block
  // (routed gate, routed up, shared gate, shared up = 9216 a row) and [0] the down block (routed down then
  // shared down = 4096 a row).
  float* tp_bstage_[2][2] = {};
  // The verify block's MoE payload under the output-axis expert layout: [span][BATCH_MAX] rows of the routed
  // gate/up rows this span computed followed by the shared expert's partials, and the same for the down block.
  // Sized to the input-axis widths, so a split of halves or a lopsided one both fit.
  float* tp_bmoe_up_[2] = {nullptr, nullptr};
  float* tp_bmoe_dn_[2] = {nullptr, nullptr};
  // The tile down pass's shared budget, from the device (99 KB on the 5070 Ti): a verify block whose staged pair
  // set is wider runs the four-row kernel instead.
  std::size_t down_tile_smem_ = 0;
  float* tp_batch_logits_ = nullptr;  // card 0, [BATCH_MAX, VOCAB]
  int* tp_batch_argmax_ = nullptr;    // card 0, [BATCH_MAX]
  float* meg_head_part_val_[2] = {nullptr, nullptr};
  int* meg_head_part_idx_[2] = {nullptr, nullptr};
  int* meg_head_tok_[2] = {nullptr, nullptr};
  float* meg_head_val_[2] = {nullptr, nullptr};
  float* meg_head_logits_[2] = {nullptr, nullptr};  // [BATCH_MAX, out_rows] FP8-head form (unsloth)
  int meg_head_chunks_[2] = {0, 0};
  std::unordered_map<int, std::array<DecodeGraph, 2>> meg_batch_graphs_;
  int* meg_batch_ids_pin_ = nullptr;   // [BATCH_MAX] pinned host ids
  int* meg_batch_tok_pin_ = nullptr;   // [2 * BATCH_MAX] pinned host winning ids per card
  float* meg_batch_val_pin_ = nullptr; // [2 * BATCH_MAX] pinned host winning vals per card
  bool tp_batch_ready_ = false;
  bool tp_batch_serial_reported_ = false;
  // QWEN35MOE_TP_MOE_PROF=1: card 0's event pairs inside tp_batch_moe, accumulated over a step's layers and
  // printed once per step_batch. `mark(i)` closes stage i; the interval from the previous mark is that stage's.
  // Measurement only.
  bool tp_moe_prof_ = false;
  // QWEN35MOE_TP_SPIN=1 (PR-2b PR-0): per-card device histograms [8 bucket ns, rounds] the poked bf16
  // chunk rounds accumulate (%globaltimer wall nanoseconds); printed and reset by chunk_prof_flush.
  // nullptr unless the env is set.
  unsigned long long* spin_probe_[2] = {nullptr, nullptr};
  std::vector<cudaEvent_t> tp_moe_ev_;
  std::vector<cudaEvent_t> tp_moe_ev1_;  // PR-0b: the same marks on card 1's stream, for per-card stage walls
  // PR-0c sub-stage marks: per layer, codes 0-3 the mixer sections and 4-6 the MoE sections, recorded on the
  // card whose d-loop iteration just ended (the megatron chunk runs a card's whole section before the other's).
  // Interval (c, c+1) per card attributes the ~0.6 ms/layer work excess the spin probe measured.
  static constexpr int kSubCodes = 8;
  std::vector<cudaEvent_t> tp_sub_ev_[2];
  void tp_sub_mark(int d, int l, int code);
  std::vector<int> tp_moe_stage_;
  static constexpr int kTpMoeStages = 10;
  double tp_moe_acc_[kTpMoeStages] = {};
  int tp_moe_marks_ = 0;
  void tp_moe_prof_mark(int stage);
  void tp_moe_prof_flush();
  // P-20261207-02 PR-0: the same event ring read with the chunk's stage names. Marks inside tp_chunk_trunk:
  // 0 opens a layer (input norm + mixer), 1 closes the mixer, 2 closes the MoE stage; [2,0next) is the glue.
  void chunk_prof_flush();
};

}  // namespace oblinfer::arch::qwen35moe
