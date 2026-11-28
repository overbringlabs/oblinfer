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
#include "arch/qwen38/model/collective.h"
#include "arch/qwen38/model/decode_graph.h"
#include "arch/qwen38/model/uploader.h"

namespace ingine::arch::qwen38 {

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

  // ---- the graph hooks of decode_graph.h (the capture module drives enqueue on one card's stream;
  // everything else here is the pack's own business) ----
  // The trunk residual row of span d after the last step (the MTP chain's h_0 input source).
  const float* residual(int d) const { return acts_[d].x; }
  int max_pos() const { return max_pos_; }
  int capture_pos() const { return kGraphCapturePos; }
  int graph_device(int d) const { return d == 0 ? dev0_ : dev1_; }
  cudaStream_t graph_stream(int d) const { return stream(d); }
  int* token_dev(int d) const { return token_dev_[d]; }
  int graph_pos_nodes_expected() const { return 3 * Qwen38Shape::NUM_FULL_LAYERS; }
  bool prepare_graph(int d, std::string* error);
  // One card's whole step, enqueued in the same relative order the eager per-card calls produce. The
  // three position-bearing launches register their nodes with `cap`. Never switches the device and
  // never syncs: the caller holds the capture window and the device this card owns.
  void enqueue_graph_card(int d, int pos, GraphCapture* cap);

  // Rounds enqueued by the steps so far (a property of the call sites, reported once per run).
  // A replayed graph never calls round(), so its fixed per-token count is added here instead.
  int rounds() const { return rounds_ + graph_replays_ * kRoundsPerToken; }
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
  void gemv(int d, const TpMatmul& m, const float* x, float* y, int rows);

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
  bool build_matmul(const std::vector<TensorSlot>& slots, const std::string& base, Projection p, int rows,
                    int cols, TpMatmul* out, std::string* error, bool is_bf16 = false);
  float* f32_on(const std::vector<TensorSlot>& slots, const std::string& base, Projection p, bool plus_one,
                int span, std::string* error);

  const TextArena* arena_ = nullptr;
  int max_pos_ = 0;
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
  const float* final_norm_[2] = {nullptr, nullptr};
  Acts acts_[2];
  ExchangeRing ring_;

  kernels::KvType kv_type_k_ = kernels::KvType::Bf16;
  kernels::KvType kv_type_v_ = kernels::KvType::Bf16;
  bool step_trace_ = false;  // QWEN38_STEP_TRACE=1: per-layer progress and a per-layer drain
  bool nocoll_ = false;      // QWEN38_NOCOLL=1: rounds become no-ops (wrong math, isolates faults)

  // Flash decode columns: one wave of split blocks per card. Each column of this pack's 12-head range
  // costs 3 blocks (HPAIR=4 pairing), so the column count is SMs/3 — fixed for the whole context, which
  // keeps one graph bucket and a constant partial size. QWEN38_SPLITS pins it for A/B measurement.
  int splits_at(int /*pos*/) const { return attn_splits_; }
  int sm_count_ = 0;
  int attn_splits_ = 1;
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
  static constexpr int kGraphCapturePos = 2;      // any in-cache pos; the replay patches it
  static constexpr int kRoundsPerToken = 2 * Qwen38Shape::LAYERS * 4;  // round() calls per step

  // Init-time conversions (FP32 views of BF16 planes) and their owner device, freed by the destructor.
  std::vector<std::pair<int, void*>> owned_;
  int rounds_ = 0;
  bool argmax_pinned_ready_ = false;
  int* argmax_dev_[2] = {nullptr, nullptr};     // [1] each span's local argmax index
  float* argmax_val_dev_[2] = {nullptr, nullptr};
  int* argmax_host_ = nullptr;                  // pinned [2]
  float* argmax_val_host_ = nullptr;            // pinned [2]
};

}  // namespace ingine::arch::qwen38
