// MTP draft head of Qwen3.6-35B-A3B as a standalone module: the checkpoint's single nextn block, which the
// speculative decode path (plans/20261126_qwen36-spec-decode.md, K4) uses to propose the next K tokens.
//
// The block is one full-attention layer plus one MoE layer, unquantised (19 BF16 tensors, 1.689 GB), and it
// borrows two trunk artifacts instead of copying them: the token embedding table and the NVFP4 lm_head. Its K/V
// cache is its own (one layer, 2 KV heads x 256 dims per position per side) and its type is selectable, Q4_0 by
// default.
//
// The forward, in order (guards from ~/git/llama.cpp src/models/qwen3next.cpp graph_mtp and the HF block):
//   e   = embed_tokens[draft_token]
//   e_n = rms(e, mtp.pre_fc_norm_embedding)          x/rms * (1 + w), the trunk's convention
//   h_n = rms(h, mtp.pre_fc_norm_hidden)             `h` is the trunk hidden state, pre-final-norm
//   x   = mtp.fc . concat([e_n, h_n])                embedding half first, 4096 columns
//   sa  = x
//   x   = rms(x, mtp.layers.0.input_layernorm)
//   q   = q_proj(x), 8192 rows = 16 heads of [query | gate]; k = k_proj(x), v = v_proj(x)
//   q,k = per-head rms (q_norm/k_norm), partial rotary on 64 of 256 dims, mrope text axis (1-D)
//   a   = causal attention over the drafter cache at `pos`; a *= sigmoid(gate); x = sa + o_proj(a)
//   sp  = x
//   x   = rms(x, mtp.layers.0.post_attention_layernorm)
//   x   = sp + sum_k w_k experts_k(x) + sigmoid(shared_expert_gate . x) * shared_expert(x)
//   h'  = rms(x, mtp.norm)
//   draft = argmax(lm_head . h')
//
// Everything is FP32 on the device; the weights stay in their stored BF16. A draft call runs on the module's own
// stream and synchronises once, because the greedy token is returned as a host int.
//
// draft_chain() runs n drafts of a candidate chain as one step: the n forwards keep their own attention and
// expert work, and the trunk's 286 MB NVFP4 lm_head is read once for all n rows instead of once per draft. That
// head is 72% of a draft (0.608 of 0.829 ms), so a chain stops being linear in its length.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "arch/qwen35moe/kernels/mtp/mtp_attn.h"
#include "arch/qwen35moe/model/decoder.h"
#include "arch/qwen35moe/model/model_data.h"
#include "vision/qwen3vl/mrope.h"

namespace oblinfer::arch::qwen35moe {

// The cache element format of the drafter's layer; see kernels/mtp/mtp_attn.h for the Q4_0 layout.
using MtpKvType = kernels::MtpKvType;

// Q4_0 is the default: 0.15 GB at 262144 positions instead of 0.51 GB as BF16, at the cost measured in the
// test's cache_quality_case(). A drafter only has to propose tokens.
inline constexpr MtpKvType kMtpKvDefault = MtpKvType::Q4_0;

// The trunk artifacts the drafter reads but never owns.
struct MtpTrunkHead {
  const __nv_bfloat16* embed_tokens = nullptr;  // [VOCAB, HIDDEN] BF16
  const std::uint8_t* head_w = nullptr;         // lm_head NVFP4 weight, [VOCAB, HIDDEN / 2] e2m1 pairs
  const std::uint8_t* head_scales = nullptr;    // lm_head NVFP4 block scales, [VOCAB, HIDDEN / 16] e4m3
  float head_scale = 1.0f;                      // lm_head weight_scale_2
  // The unsloth NVFP4 export ships lm_head as FP8 E4M3 [VOCAB, HIDDEN] with per-output-row BF16 scales:
  // head_w is then the e4m3 bytes and head_scales the row vector (same tensor name, different reading).
  bool head_fp8 = false;
  // Optional second-card vocab split (used by tp-megatron): card 0 owns rows [0, head_rows),
  // peer_device owns rows [head_rows, head_rows + peer_head_rows). Zero means full VOCAB on card 0.
  int head_rows = 0;
  int peer_device = -1;
  const std::uint8_t* peer_head_w = nullptr;
  const std::uint8_t* peer_head_scales = nullptr;
  int peer_head_rows = 0;
};

// Device time of one draft, split the way the VRAM and bandwidth budget needs it: the dense projections, the
// attention over the drafter cache, the routed experts, the shared expert (with the two residual adds that close
// the MoE block) and the lm_head with its argmax. Filled only when a caller passes the struct to draft().
struct MtpTiming {
  float dense_ms = 0.0f;
  float attn_ms = 0.0f;
  float routed_ms = 0.0f;
  float shared_ms = 0.0f;
  float head_ms = 0.0f;
};

// The deepest candidate chain draft_chain() runs in one call: eight drafts is as far as a chain is worth
// carrying, and every row of the batched head needs a row of logits.
inline constexpr int kMtpChainMax = 8;

// Positions one pass over the batched fill's weights covers. fill_cache_batch walks its n rows in tiles of this
// width, so the projections' weight read falls by this factor against the per-row fill; the tile's accumulators
// are the register cost, and 32 of them a lane still leave the block fully resident.
inline constexpr int kFillTokens = 32;

// Device time of one draft_chain(), summed over its n forwards plus the single batched head that closes the
// chain. mtp.norm is per position inside a chain, so it is charged to `shared_ms` here; draft() charges it to
// `head_ms`, which is where it sits in that call's launch order.
struct MtpChainTiming {
  float dense_ms = 0.0f;
  float attn_ms = 0.0f;
  float routed_ms = 0.0f;
  float shared_ms = 0.0f;
  float head_ms = 0.0f;     // the batched lm_head with its argmax over all n rows
  float forward_ms = 0.0f;  // dense + attn + routed + shared
};

// One tensor of the head as loaded: enough for a test to check every shape and sample any byte of the upload.
struct MtpTensors {
  std::string name;
  std::vector<std::int64_t> shape;  // outermost dimension first, as the safetensors header stores it
  std::uint64_t bytes = 0;
  std::uint64_t offset = 0;  // from the module's weight block
};

class MtpDrafter {
 public:
  MtpDrafter();
  ~MtpDrafter();
  MtpDrafter(const MtpDrafter&) = delete;
  MtpDrafter& operator=(const MtpDrafter&) = delete;

  // Loads the 19 BF16 tensors from `snapshot_dir` (a directory holding model.safetensors.index.json or
  // model.safetensors), allocates the weight block and a `max_pos`-deep K/V cache of `kv_type` on `cuda_device`,
  // and converts the seven norm vectors to FP32 with the (1 + w) convention. Returns false and fills `error`
  // when a tensor is missing, is not BF16, or has a shape other than the one this architecture fixes: there is
  // no fallback, a head that does not match is not a drafter.
  bool init(const std::filesystem::path& snapshot_dir, const MtpTrunkHead& trunk, int max_pos, MtpKvType kv_type,
            int cuda_device, std::string* error);

  // The same block when the trunk arena already holds it: upload_text_model(..., include_mtp=true, ...) places
  // the 19 tensors in the last layer's dense and expert slots, which the expert-parallel layout reserves in span
  // 0 whether or not it fills them. The drafter then borrows those bytes instead of its own 1.69 GB, which is
  // what lets the accept loop run under `ep` at 262144: card 0 has no free 1.69 GB beside its expert half, and
  // moving the drafter to card 1 is not an option (it reads card 0's embedding table, lm_head and hidden rows,
  // and the pair has no peer access). Only the cache and the activations are allocated here; the run must stay on
  // the arena's first device.
  bool init_from_arena(const TextArena& arena, const MtpTrunkHead& trunk, int max_pos, MtpKvType kv_type,
                       std::string* error);

  // One draft: appends the cache row of `token` seen from the trunk hidden state `hidden` (a device row of
  // HIDDEN BF16 values, pre-final-norm) at `pos`, runs the block, and writes the greedy token. `pos` must be in
  // [0, max_pos) and the cache rows below it belong to the caller's position history, as in the trunk: replaying
  // a position overwrites its row and leaves the rest alone. All launches go to the module's stream; the call
  // returns once the token is known.
  bool draft(int token, const __nv_bfloat16* hidden, int pos, int* next_token, std::string* error,
             MtpTiming* timing = nullptr);

  // A chain of n <= kMtpChainMax drafts as one step. `tokens` is a host array of the n tokens the trunk will
  // verify, `hidden` the device BF16 row of HIDDEN values draft() takes (the trunk's state before the first
  // candidate), and out_tokens receives the n greedy tokens. Draft i consumes tokens[i] and the h' draft i-1
  // produced, writes its cache row at pos + i, and keeps its own h'; the trunk's NVFP4 head then runs once over
  // all n rows. Between drafts h' is rounded to the BF16 row draft() would have been handed, so a row of a chain
  // is the row a serial draft() of the same token, hidden and position produces.
  //
  // The chain is what makes a draft count affordable: the forwards stay per token (27% of a draft), the 286 MB
  // head is read once. The caller supplies the tokens, so this is the teacher-forced replay a verify step runs;
  // in a self-feeding greedy chain the head's argmax gates the next draft and the forwards are serial, which is
  // draft()'s shape and keeps it.
  //
  // pos + n must stay inside [0, max_pos). One synchronisation, at the end, and out_tokens is host-side.
  bool draft_chain(const int* tokens, const __nv_bfloat16* hidden, int n, int pos, int* out_tokens,
                   std::string* error, MtpChainTiming* timing = nullptr);

  // A self-feeding chain, which is what a speculative round needs: draft 0 consumes `seed` at `pos` and draft i
  // consumes the token draft i-1 proposed. The head of draft i must run before draft i+1's forward, because that
  // forward embeds the token, so this is one row of the vocabulary GEMV a draft instead of the one pass a
  // teacher-forced chain pays. The token stays on the device (kernels/quant/gemv.h's fused argmax writes it and
  // the next forward's embedding reads it), so the whole chain runs on one stream and the call synchronises once,
  // when the n ids are read back. `hidden` is the trunk residual row before `pos`, FP32 on the device (the trunk
  // keeps its residual in FP32; the BF16 row draft() takes is converted here, as it is between drafts).
  // chain_logits() is not written: a self-feeding draft needs the argmax, not the row.
  bool draft_auto(int seed, const float* hidden, int n, int pos, int* out_tokens, std::string* error,
                  MtpChainTiming* timing = nullptr);

  // The drafter's cache warm-up over prompt rows: one forward a row, no head and no token. Draft i of a round
  // attends over every earlier row, so a run that starts mid-context needs rows 0..pos-1 filled with the same
  // (token, trunk hidden) pairs a chain would have written. `hidden` is [n, HIDDEN] FP32 device rows, row i
  // being the trunk residual of position pos + i - 1.
  bool fill_cache(const int* tokens, const float* hidden, int n, int pos, std::string* error,
                  const float* embed_rows = nullptr, int embed_row = 0);

  // The batched form of fill_cache: the same rows, the same bytes, one pass over the projections' weights per
  // kFillTokens positions instead of one per position. It is the reference's arithmetic to the bit — a Q4_0
  // cache turns a moved reduction into moved nibbles, so every kernel under it carries the per-row kernel's
  // order — and it is not the reference's work: the cache holds the layer's pre-attention K/V, which depends on
  // (token, trunk residual) alone, so the batch has no causal dependency between its rows and the attention, the
  // experts and the head that follow the store are not run at all. A prompt tile therefore reads `fc`, `k_proj`
  // and `v_proj` once for all of its rows and nothing else. `tokens` and `hidden` have fill_cache's layout, and
  // most callers hand a whole prefill chunk over at once.
  bool fill_cache_batch(const int* tokens, const float* hidden, int n, int pos, std::string* error,
                        const std::int32_t* pos_t = nullptr, const std::int32_t* pos_h = nullptr,
                        const std::int32_t* pos_w = nullptr,
                        std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices = {},
                        const float* embed_rows = nullptr, int embed_row = 0, bool sync_tail = true);
  // PR-2b-2-ii (overlap): the drafter's fill runs on this module's stream, which is NOT ordered against the
  // trunk's. The chunked-prefill feed therefore waits the trunk block's done-event here before filling, and
  // the driver records the feed witness on the same stream afterwards. fill_cache_batch's own tail sync stays
  // (the feed is host-synchronous by design); what this removes is the per-block cudaDeviceSynchronize, which
  // otherwise blocks the SECONDARY stream's next A stage from ever being enqueued in time.
  bool wait_for_event(cudaEvent_t ev);
  // The module's stream, for the feed's previous-row copy and its witness record (PR-2b-2-ii).
  cudaStream_t feed_stream() const { return stream_; }

  // The logits row the last draft's argmax came from, on the device [VOCAB].
  const float* logits() const { return logits_; }
  // h' of the last draft, after mtp.norm, on the device [HIDDEN].
  const float* last_hidden() const { return out_; }
  // The last draft_chain()'s n logits rows [n * VOCAB], h' rows [n * HIDDEN] and greedy tokens [n], device-side.
  // They keep what the chain produced; draft() writes logits() / last_hidden() / router_ids() and not these.
  const float* chain_logits() const { return chain_logits_; }
  const float* chain_hidden() const { return chain_hidden_; }
  const int* chain_ids() const { return chain_ids_; }
  // Router ids of the last draft, on the device [TOP_K], highest logit first.
  const int* router_ids() const { return ids_; }

  // The K/V cache of the last draft: one side each, in `kv_type()`'s layout. Null before init.
  const void* k_cache() const { return k_cache_; }
  const void* v_cache() const { return v_cache_; }
  MtpKvType kv_type() const { return kv_type_; }
  int max_pos() const { return max_pos_; }
  // Multimodal RoPE: after an image-bearing prompt, the drafter's own rope angles sit at `pos + delta`
  // (its cache rows keep the `pos` slot index), mirroring the trunk. 0 = text, paths bitwise unchanged.
  void set_rope_delta(int delta) { rope_delta_ = delta; }
  int rope_delta() const { return rope_delta_; }
  // Base of the weight block and the inventory inside it, in load order; a borrowed block (init_from_arena) has
  // its tensors in two runs of the trunk arena, so the offsets are relative to the first of them.
  const void* weights() const { return weights_; }
  const std::vector<MtpTensors>& tensors() const { return tensors_; }

  // What init allocated: the 19 tensors, both cache sides, the FP32 activations and the split states.
  std::uint64_t weight_bytes() const { return weight_bytes_; }
  std::uint64_t cache_bytes() const { return 2 * kernels::mtp_kv_bytes(kv_type_, max_pos_); }
  std::uint64_t total_bytes() const { return weight_bytes_ + cache_bytes() + scratch_bytes_; }

 private:
  // The twelve projections of the head, resolved once at init.
  struct Weights {
    const __nv_bfloat16* fc = nullptr;                 // [HIDDEN, 2 * HIDDEN]
    const __nv_bfloat16* q_proj = nullptr;             // [Q_PROJ_ROWS, HIDDEN]
    const __nv_bfloat16* k_proj = nullptr;             // [KV_DIM, HIDDEN]
    const __nv_bfloat16* v_proj = nullptr;             // [KV_DIM, HIDDEN]
    const __nv_bfloat16* o_proj = nullptr;             // [HIDDEN, Q_DIM]
    const __nv_bfloat16* router = nullptr;             // [EXPERTS, HIDDEN]
    const __nv_bfloat16* gate_up = nullptr;            // [EXPERTS, 2 * MOE_INTER, HIDDEN]
    const __nv_bfloat16* down = nullptr;               // [EXPERTS, HIDDEN, MOE_INTER]
    const __nv_bfloat16* shared_gate = nullptr;        // [SHARED_INTER, HIDDEN]
    const __nv_bfloat16* shared_up = nullptr;          // [SHARED_INTER, HIDDEN]
    const __nv_bfloat16* shared_down = nullptr;        // [HIDDEN, SHARED_INTER]
    const __nv_bfloat16* shared_gate_scalar = nullptr; // [1, HIDDEN]
  };
  // The seven norm vectors, FP32 with the (1 + w) convention already applied.
  struct Norms {
    const float* embed = nullptr;   // mtp.pre_fc_norm_embedding
    const float* hidden = nullptr;  // mtp.pre_fc_norm_hidden
    const float* input = nullptr;   // mtp.layers.0.input_layernorm
    const float* post = nullptr;    // mtp.layers.0.post_attention_layernorm
    const float* q = nullptr;       // mtp.layers.0.self_attn.q_norm
    const float* k = nullptr;       // mtp.layers.0.self_attn.k_norm
    const float* final = nullptr;   // mtp.norm
  };

  bool load_weights(const std::filesystem::path& snapshot_dir, std::string* error);
  bool load_norms(const std::filesystem::path& snapshot_dir, std::string* error);
  bool allocate(int max_pos, MtpKvType kv_type, std::string* error);
  void release();

  // One MTP forward at `pos`: everything up to and including mtp.norm, whose HIDDEN values land in out_row.
  // Draft i of a chain is this with out_row = chain_hidden_ + i * HIDDEN. With `timed`, the six phase boundaries
  // are recorded on events_[0..6] and stage_times() reads them once the stream has completed. A non-null
  // `token_dev` overrides `token` with a device id, which is how draft_auto embeds the token the previous
  // draft's fused argmax left on the device.
  bool forward(int token, const __nv_bfloat16* hidden, int pos, float* out_row, bool timed, std::string* error,
               const int* token_dev = nullptr, const float* embed_row = nullptr);

  // The six phase times of the last timed forward: dense before the cache store, attention, dense after the
  // merge, routed experts, shared expert with the residual adds, mtp.norm. Requires the recording stream to have
  // completed.
  void stage_times(float stages[6]);

  // The trunk's NVFP4 head over rows `first .. first + n - 1` of chain_hidden_: one pass over the 286 MB of
  // weights for all n rows, with each row's greedy index folded into that pass (kernels/quant/gemv.h's
  // nvfp4_gemv_argmax) and its logits written for the callers that expose them. `first` is nonzero only for
  // draft_auto's one-row-per-draft form.
  bool chain_head_rows(int first, int n, std::string* error);
  bool chain_head(int n, std::string* error) { return chain_head_rows(0, n, error); }

  // The trunk artifacts, borrowed for the module's lifetime.
  const __nv_bfloat16* embed_tokens_ = nullptr;
  const std::uint8_t* head_w_ = nullptr;
  const std::uint8_t* head_scales_ = nullptr;
  float head_scale_ = 1.0f;
  bool head_fp8_ = false;            // the FP8 head form (unsloth): gemv to logits, then dense::argmax
  float* head_logits_ = nullptr;     // [kMtpChainMax, head_rows_] scratch, allocated only for head_fp8_
  int head_rows_ = VOCAB;
  int peer_device_ = -1;
  const std::uint8_t* peer_head_w_ = nullptr;
  const std::uint8_t* peer_head_scales_ = nullptr;
  int peer_head_rows_ = 0;
  cudaStream_t peer_stream_ = nullptr;
  cudaEvent_t head_x_ready_ = nullptr;
  float* peer_x_ = nullptr;
  float* peer_part_val_ = nullptr;
  int* peer_part_idx_ = nullptr;
  int peer_argmax_chunks_ = 0;
  int* peer_tokens_ = nullptr;
  float* peer_token_vals_ = nullptr;
  float* peer_logits_ = nullptr;
  float* head_token_vals_ = nullptr;
  float* head_x_pin_ = nullptr;
  int* head_idx_pin_ = nullptr;   // [2 * kMtpChainMax]
  float* head_val_pin_ = nullptr; // [2 * kMtpChainMax]
  bool run_head_argmax(const float* x_dev, int n, float* logits_out, int* tokens_dev_out, std::string* error);

  int device_ = -1;
  int sm_count_ = 0;
  int max_pos_ = 0;
  int rope_delta_ = 0;                    // multimodal rope shift for the draft angles (set_rope_delta)
  __nv_bfloat16* fill_vstage_ = nullptr;  // [kFillTokens, HIDDEN] pinned->device staging for vision rows
  int* fill_pos_stage_ = nullptr;         // [3, kFillTokens] device staging for the tile's MRoPE axes
  MtpKvType kv_type_ = MtpKvType::Q4_0;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t events_[8] = {};

  void* weights_ = nullptr;
  std::uint64_t weight_bytes_ = 0;
  bool owns_weights_ = true;  // false when the trunk arena holds them (init_from_arena)
  std::uint64_t scratch_bytes_ = 0;
  std::vector<MtpTensors> tensors_;
  Weights w_;
  Norms n_;
  std::vector<float*> norm_storage_;  // the FP32 copies `n_` points into

  void* k_cache_ = nullptr;
  void* v_cache_ = nullptr;

  float* e_ = nullptr;        // embedding row of the draft token
  float* hf_ = nullptr;       // trunk hidden row, FP32
  float* cat_ = nullptr;      // [2 * HIDDEN] embedding half first, then hidden half
  float* x_ = nullptr;        // running residual stream
  float* h_ = nullptr;        // attention input, normed
  float* qgate_ = nullptr;    // [Q_PROJ_ROWS] per head [query | gate]
  float* q_ = nullptr;        // [Q_DIM] contiguous query half
  float* gate_ = nullptr;     // [Q_DIM] contiguous gate half
  float* k_ = nullptr;        // [KV_DIM]
  float* v_ = nullptr;        // [KV_DIM]
  float* attn_ = nullptr;     // [Q_DIM]
  float* y_ = nullptr;        // projection output before the residual add
  float* h2_ = nullptr;       // MoE input, normed
  float* moe_ = nullptr;      // routed-expert output
  float* shared_ = nullptr;   // shared-expert output
  float* sh_ = nullptr;       // [SHARED_INTER] shared gate projection
  float* su_ = nullptr;       // [SHARED_INTER] shared up projection
  float* expert_h_ = nullptr; // [TOP_K * MOE_INTER]
  float* out_ = nullptr;      // h' after mtp.norm
  float* logits_ = nullptr;   // [VOCAB]
  float* router_logits_ = nullptr;  // [EXPERTS]
  int* ids_ = nullptr;        // [TOP_K]
  float* weights_r_ = nullptr;     // [TOP_K] router weights
  int* argmax_ = nullptr;
  float* argmax_part_val_ = nullptr;  // [argmax_chunks_ * kMtpChainMax]: the vocab chunks' fused candidates
  int* argmax_part_idx_ = nullptr;
  int argmax_chunks_ = 0;
  kernels::SplitState* partial_ = nullptr;  // [ATTN_HEADS * kMaxSplits]

  // The chain's per-draft rows: h' of draft i at chain_hidden_ + i * HIDDEN, its logits at chain_logits_ +
  // i * VOCAB, and the BF16 row drafts 1.. chain from; chain_ids_ takes the n argmaxes.
  float* chain_hidden_ = nullptr;      // [kMtpChainMax * HIDDEN]
  float* chain_logits_ = nullptr;      // [kMtpChainMax * VOCAB]
  __nv_bfloat16* chain_bf16_ = nullptr;  // [HIDDEN]
  int* chain_ids_ = nullptr;           // [kMtpChainMax]

  // The batched fill's tile scratch: kFillTokens rows of every activation the cache path reads. The per-row fill
  // and every draft path keep their own one-row buffers; nothing here is touched outside fill_cache_batch.
  struct FillScratch {
    int* ids = nullptr;    // [kFillTokens] the tile's token ids, uploaded a tile at a time
    float* e = nullptr;    // [kFillTokens, HIDDEN] embedding rows
    float* cat = nullptr;  // [kFillTokens, 2 * HIDDEN] embedding half first, then the trunk hidden half
    float* x = nullptr;    // [kFillTokens, HIDDEN] fc output, the layer's input
    float* h = nullptr;    // [kFillTokens, HIDDEN] input-layernorm output
    float* k = nullptr;    // [kFillTokens, KV_DIM] k_proj, normalised and rotated in place
    float* v = nullptr;    // [kFillTokens, KV_DIM]
  };
  FillScratch fill_;
};

// ------------------------------------------------------------------------------------------------ accept loop
//
// One round is: draft k candidates from the accepted prefix, verify them in one step_batch over [seed,
// candidates], accept the longest prefix where the trunk's own id matches, and take the trunk's next token after
// it. `pos` advances by accepted + 1 and the trunk hidden the next draft reads is the verify row of the last
// accepted token, which the verify computed causally and so is exact.
//
// The loop lives here, header-only, because it is the one place both modules meet: Decoder does not know the
// drafter and the drafter does not know Decoder, and the two are separate object libraries. A serving caller
// (K6) instantiates it; the harness drives it for the gates and the tables.
//
// Rollback: the verify advances the GDN recurrence over every rail, so a rejected rail is more state than the
// sequence has. Decoder::replay_linear_prefix restores the checkpoint and replays the recurrence over the
// accepted prefix from the inputs the verify recorded — the KV caches (trunk and drafter) need nothing.

struct SpecOptions {
  int max_drafts = kMtpChainMax;  // hard cap; the verify block is one row wider, so BATCH_MAX - 1 is the real cap
  int default_drafts = 3;         // rounds before the acceptance/cost history exists, and non-adaptive runs
  int warmup_rounds = 2;          // rounds at `default_drafts` while the cost and acceptance EMAs fill
  bool adaptive = true;           // choose the count from the measured alpha/cost curve each round
  bool rollback = true;           // false keeps the whole block's state: a measurement arm, ids WILL diverge
  bool fill_rows = true;          // write the cache rows a chain cannot (the all-accepted candidate, plain tokens)
  bool rerun_rollback = false;    // restore and re-run the accepted prefix through the trunk (the A/B arm)
};

struct SpecStats {
  long long rounds = 0;         // verify rounds (k > 0)
  long long plain_steps = 0;    // rounds that decoded a single token instead
  long long tokens = 0;         // tokens emitted
  long long drafted = 0;        // candidates proposed
  long long accepted = 0;       // candidates whose id the trunk reproduced
  long long rollbacks = 0;      // rounds where accepted < drafted
  long long replay_rows = 0;    // rows the recurrent replay advanced, summed
  long long verify_rows = 0;    // rows the verify blocks processed, summed
  double draft_ms = 0.0;        // wall time of draft_auto, summed
  double verify_ms = 0.0;       // wall time of step_batch, summed
  double checkpoint_ms = 0.0;   // wall time of checkpoint_gdn, summed
  double rollback_ms = 0.0;     // wall time of replay_linear_prefix, summed
  double plain_ms = 0.0;        // wall time of plain single-token steps, summed
  double fill_ms = 0.0;         // drafter cache rows the loop had to write outside a chain
  long long fills = 0;
  double wall_ms = 0.0;         // the whole generate call
  std::array<long long, kMtpChainMax + 1> requested{};      // rounds by draft count asked
  std::array<long long, kMtpChainMax + 1> accepted_hist{};  // rounds by accepted candidates
  std::array<long long, kMtpChainMax> candidate_samples{};  // per candidate index, chains that reached it
  std::array<long long, kMtpChainMax> candidate_hits{};
  std::array<double, kernels::BATCH_MAX + 1> verify_ema{};  // ms per verify width, measured
  std::array<char, kernels::BATCH_MAX + 1> verify_seen{};
  double draft_ema = 0.0;       // ms per candidate
  double rollback_ema = 0.0;    // ms per rollback
  double plain_ema = 0.0;       // ms per plain token
  std::array<double, kMtpChainMax> alpha_ema{};  // recency-weighted acceptance rate per candidate index
  int consecutive_plain = 0;                     // plain steps since last verify round (prevents adaptive starvation)

  // alpha_i, the acceptance rate of candidate i + 1, from the samples the run has.
  double alpha(int index) const {
    if (index < 0 || index >= kMtpChainMax || candidate_samples[std::size_t(index)] == 0) return 0.0;
    return double(candidate_hits[std::size_t(index)]) / double(candidate_samples[std::size_t(index)]);
  }
};

namespace spec_detail {

inline void ema(double* slot, double value, double weight) {
  *slot = *slot <= 0.0 ? value : (1.0 - weight) * *slot + weight * value;
}

// The draft count the round should use. A draft is worth carrying while the tokens it adds beat what it costs:
// the rule maximizes E(k) / T(k) over k, with E the product of the measured acceptance rates and T the measured
// verify, draft and (probability-weighted) rollback cost. Plain decoding is k = 0, so the loop falls back to one
// token a step whenever no draft pays — the decision is per round, not a setting.
//
// An index the run has not sampled yet inherits its predecessor's rate: acceptance falls with depth, so that is
// the optimistic side of the estimate, and the first rounds at `default_drafts` are what sample the indices.
inline double alpha_hat(const SpecStats& s, int index) {
  for (int i = index; i >= 0; --i) {
    if (s.candidate_samples[std::size_t(i)] > 0) {
      return s.alpha_ema[std::size_t(i)] > 0.0 ? s.alpha_ema[std::size_t(i)] : s.alpha(i);
    }
  }
  return 0.0;
}

inline int choose_drafts(const SpecStats& s, const SpecOptions& o, int kmax) {
  if (kmax <= 0) return 0;
  if (!o.adaptive || s.rounds < o.warmup_rounds || s.plain_ema <= 0.0) {
    return std::min(o.default_drafts, kmax);
  }
  // Periodic re-probe prevents permanent starvation if early prose drove alpha down before structured/code text.
  constexpr int kReprobeEvery = 8;
  if (s.consecutive_plain >= kReprobeEvery) {
    return std::min(std::max(1, std::min(2, o.default_drafts)), kmax);
  }
  double slope = 0.25 * s.plain_ema;  // ms of one extra verify row, until a warmed width has been measured
  for (int n = kernels::BATCH_MAX; n >= 2; --n) {
    if (s.verify_seen[std::size_t(n)] >= 2) {
      slope = std::max(0.0, (s.verify_ema[std::size_t(n)] - s.plain_ema) / double(n - 1));
      break;
    }
  }
  double best_value = 1.0 / s.plain_ema;
  int best_k = 0;
  double run = 1.0, stay = 1.0, expected = 1.0;
  for (int k = 1; k <= kmax; ++k) {
    const double a = alpha_hat(s, k - 1);
    if (a <= 0.0) break;
    run *= a;                                   // a1..ak
    stay *= a;                                  // probability every candidate of the round is accepted
    expected += run;                            // E(k) = 1 + a1 + a1a2 + ... + a1..ak
    const double reject = 1.0 - stay;
    const double n = double(k + 1);
    const double verify = s.verify_seen[std::size_t(k + 1)] >= 2
                              ? s.verify_ema[std::size_t(k + 1)]
                              : s.plain_ema + (n - 1.0) * slope;
    const double cost = verify + k * s.draft_ema + reject * s.rollback_ema;
    if (cost <= 0.0) break;
    const double ratio = expected / cost;
    if (ratio > best_value) {
      best_value = ratio;
      best_k = k;
    }
  }
  return best_k;
}

}  // namespace spec_detail

// Generates exactly `count` greedy tokens from the state the prompt left: `first_token` is the token the prompt's
// last row produced, at position `pos`. The drafter's cache must already hold rows 0..pos-1 (fill_cache).
// `start_hidden` is the trunk residual of position `pos - 1` (the prefill's last row): it fills the drafter's
// cache row for the token a plain step consumes. Without it the ids stay exact but one cache row a round is left
// stale, which costs acceptance. The first round decodes a single token whatever the rule says, because that
// measurement is what a draft has to beat and it keeps this arm's first token identical to a plain run's.
// Appends to `out`; `stats` is accumulated across calls when non-null.
inline bool spec_generate(Decoder* decoder, MtpDrafter* drafter, const SpecOptions& options, int first_token,
                          int pos, const float* start_hidden, int count, std::vector<int>* out, SpecStats* stats,
                          std::string* error) {
  using clock = std::chrono::steady_clock;
  auto ms = [](clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
  };
  if (!decoder || !drafter || !out) {
    if (error) *error = "spec_generate: null argument";
    return false;
  }
  if (count < 1) {
    if (error) *error = "spec_generate: count must be positive";
    return false;
  }
  SpecStats local;
  SpecStats& st = stats ? *stats : local;
  // The rollback replays the accepted prefix from the verify's own recurrent inputs.
  if (options.rollback) decoder->record_linear_inputs(true);
  const auto start = clock::now();
  const std::size_t target = out->size() + std::size_t(count);
  out->reserve(target);

  out->push_back(first_token);
  ++st.tokens;
  int pending = first_token;   // consumed at `pos`, already emitted
  const float* hidden = start_hidden;  // trunk residual behind `pending`; null only without a start row
  const int max_pos = decoder->max_pos();
  bool first_round = true;  // one plain step first: it is the rate a draft has to beat, and the two arms start alike

  while (out->size() < target) {
    const int room = max_pos - 1 - pos;  // the verify block occupies pos..pos+k
    const int kmax = std::min(std::min(options.max_drafts, kernels::BATCH_MAX - 1), room);
    const int k = first_round ? 0 : (hidden ? spec_detail::choose_drafts(st, options, kmax) : 0);

    if (k <= 0) {
      // A plain step does not touch the drafter, so the cache row of the token it consumes is written here; the
      // next round's draft attends over it.
      if (hidden && options.fill_rows) {
        const auto t_fill = clock::now();
        int row_token = pending;
        if (!drafter->fill_cache(&row_token, hidden, 1, pos, error)) return false;
        st.fill_ms += ms(t_fill);
        ++st.fills;
      }
      const auto t0 = clock::now();
      int next = -1;
      if (!decoder->step(pending, pos, &next, error)) return false;
      const double dt = ms(t0);
      st.plain_ms += dt;
      ++st.plain_steps;
      ++st.consecutive_plain;
      spec_detail::ema(&st.plain_ema, dt, 0.5);
      out->push_back(next);
      ++st.tokens;
      pending = next;
      hidden = decoder->residual_for_drafter(error);
      ++pos;
      first_round = false;
      continue;
    }

    // ---- draft ----
    std::vector<int> cand(std::size_t(k), -1);
    const auto t_draft = clock::now();
    if (!drafter->draft_auto(pending, hidden, k, pos, cand.data(), error)) return false;
    const double draft_ms = ms(t_draft);
    st.draft_ms += draft_ms;
    st.drafted += k;
    st.requested[std::size_t(k)] += 1;
    spec_detail::ema(&st.draft_ema, draft_ms / k, 0.4);

    // ---- verify ----
    const auto t_ckpt = clock::now();
    if (!decoder->checkpoint_gdn(error)) return false;
    const double ckpt_ms = ms(t_ckpt);
    st.checkpoint_ms += ckpt_ms;

    std::vector<int> ids(std::size_t(k + 1), -1);
    ids[0] = pending;
    for (int i = 0; i < k; ++i) ids[std::size_t(i + 1)] = cand[std::size_t(i)];
    std::vector<int> next(std::size_t(k + 1), -1);
    const auto t_verify = clock::now();
    if (!decoder->step_batch(ids.data(), k + 1, pos, next.data(), error)) return false;
    const double verify_ms = ms(t_verify);
    st.verify_ms += verify_ms;
    st.verify_rows += k + 1;

    // The candidate statistics feed the next round's rule, so they are recorded before it runs.
    // Call 1 for a verify width may include one-time CUDA graph capture; call 2 overwrites it with pure replay.
    const double seen = verify_ms + ckpt_ms;
    const int count = int(st.verify_seen[std::size_t(k + 1)]);
    st.verify_ema[std::size_t(k + 1)] =
        count < 2 ? seen : (0.5 * st.verify_ema[std::size_t(k + 1)] + 0.5 * seen);
    if (count < 2) st.verify_seen[std::size_t(k + 1)] = char(count + 1);

    int accepted = 0;
    while (accepted < k && cand[std::size_t(accepted)] == next[std::size_t(accepted)]) ++accepted;
    st.accepted += accepted;
    st.accepted_hist[std::size_t(accepted)] += 1;
    for (int i = 0; i < k; ++i) {
      if (i > accepted) break;  // candidate i + 1 is only sampled when the earlier ones were accepted
      ++st.candidate_samples[std::size_t(i)];
      if (i < accepted) ++st.candidate_hits[std::size_t(i)];
      const double hit = i < accepted ? 1.0 : 0.0;
      st.alpha_ema[std::size_t(i)] = st.candidate_samples[std::size_t(i)] == 1
                                         ? hit
                                         : 0.85 * st.alpha_ema[std::size_t(i)] + 0.15 * hit;
    }
    st.consecutive_plain = 0;
    (void)0;

    // ---- emit: the accepted candidates, then the trunk's own token after them ----
    for (int i = 0; i < accepted && out->size() < target; ++i) {
      out->push_back(cand[std::size_t(i)]);
      ++st.tokens;
    }
    if (out->size() < target) {
      out->push_back(next[std::size_t(accepted)]);
      ++st.tokens;
    }

    // ---- advance: the trunk residual of the last accepted row is the next draft's hidden ----
    const float* row = decoder->batch_residual_for_drafter(accepted, error);
    if (accepted == k && row && options.fill_rows) {
      // The last accepted candidate was never a draft *input*, so no chain wrote its cache row; the verify's
      // residual of the position before it is what that row needs.
      const float* before = decoder->batch_residual_for_drafter(k - 1, error);
      if (!before) {
        if (error) *error = "spec_generate: the verify block left no residual row for the last candidate";
        return false;
      }
      const auto t_fill = clock::now();
      int row_token = cand[std::size_t(k - 1)];
      if (!drafter->fill_cache(&row_token, before, 1, pos + k, error)) return false;
      st.fill_ms += ms(t_fill);
      ++st.fills;
    }
    if (!row) {
      if (error) *error = "spec_generate: the verify block left no residual row";
      return false;
    }
    if (accepted < k && options.rollback) {
      const auto t_roll = clock::now();
      if (options.rerun_rollback) {
        // The A/B arm: restore and run the accepted prefix through the whole trunk again. The ids are the ones
        // the verify already used, and its result is not needed (the verify's next[accepted] is causally exact),
        // so this measures the replay against a second full pass at the accepted width.
        std::vector<int> prefix(ids.begin(), ids.begin() + accepted + 1);
        std::vector<int> again(prefix.size(), -1);
        if (!decoder->restore_gdn(error)) return false;
        if (!decoder->step_batch(prefix.data(), accepted + 1, pos, again.data(), error)) return false;
      } else if (!decoder->replay_linear_prefix(accepted + 1, error)) {
        return false;
      }
      const double roll_ms = ms(t_roll);
      st.rollback_ms += roll_ms;
      ++st.rollbacks;
      st.replay_rows += accepted + 1;
      spec_detail::ema(&st.rollback_ema, roll_ms, 0.4);
    }
    pending = next[std::size_t(accepted)];
    hidden = row;
    pos += accepted + 1;
    first_round = false;
    ++st.rounds;
  }

  st.wall_ms += ms(start);
  if (options.rollback) decoder->record_linear_inputs(false);
  return true;
}

}  // namespace oblinfer::arch::qwen35moe
