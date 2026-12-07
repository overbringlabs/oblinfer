// DFlash block-diffusion drafter of Qwen3.6-35B-A3B as a standalone module: the second draft type of the
// speculative decode path (plans/20261126_qwen36-spec-decode.md, K4 is the MTP head; this is the block drafter).
//
// The checkpoint is ornith-ai/Ornith-1.5-35B-A3B-DFlash, arch DFlashDraftModel: 0.772 GB, 69 BF16 tensors,
// 6 layers (5 sliding-attention at window 4096 and 1 full-attention, all with 32 query / 8 KV heads of head_dim
// 128), a dense MLP of 6144, hidden 2048, vocab 248320, full rotary (all 128 dims) at theta 1e7. It proposes a
// block of up to 16 tokens in one parallel pass by masked prediction, conditioned on the trunk's hidden states
// from layers dflash_config.target_layer_ids = [1, 6, 11, 16, 22, 27, 32, 37].
//
// Two trunk artifacts are borrowed, never copied: the token embedding table and the NVFP4 lm_head.
//
// The forward, per call (the family's DFlash draft model code: RadixArk/Qwen3.8-27B-DSpark ships dflash.py for the
// same DFlashDraftModel class and the same config fields Ornith publishes; `ctx` is the positions the block is
// conditioned on):
//   x_ctx = hidden_norm(fc(concat(taps)))               [ctx_rows, HIDDEN], taps concatenated per position
//   h     = embed[block_token]                          [block, HIDDEN]
//   for each layer l:
//     k_ctx = rope(k_norm(k_proj(x_ctx)), pos of each row)   v_ctx = v_proj(x_ctx)
//     k_ctx/v_ctx are appended to layer l's own BF16 cache; the block rows are not cached
//     q      = rope(q_norm(q_proj(rms(h, input_layernorm))), block positions)
//     k_b    = rope(k_norm(k_proj(rms(h, input_layernorm))), block positions), v_b = v_proj(...)
//     a      = block attention(q, [cached context rows][k_b rows], mask below)
//     h      = h + o_proj(a)
//     h      = h + down(silu(gate(rms(h, post_attention_layernorm))) * up(...))
//   logits[j] = lm_head(rms(h_j, norm))                 one argmax per block position
//
// The mask is the block-diffusion part: a block query sees every cached context row inside its layer's window and
// every row of the block, bidirectionally (kernels/dflash/dflash_attn.h). Row j predicts the token after block
// position j, so a block of 16 draft rows plus the anchor the caller puts in block_tokens[0] is one pass.
//
// The norms are Qwen3RMSNorm (out = x/rms * w), *not* the trunk's (1 + w) convention. The published checkpoint
// settles it: all 26 norm tensors are BF16 0x3F80, exactly 1.0, which is an identity gain here and would be a 2x
// gain under the trunk's convention (whose own norm tensors sit at mean 0.03 and -0.10, 27% and 76% of them
// negative). The device runs FP32 activations over the stored BF16 weights; the cache is BF16.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "arch/qwen35moe/kernels/dflash/dflash_attn.h"
#include "arch/qwen35moe/model/model_data.h"

namespace oblinfer::arch::qwen35moe {

// The draft model's shape, as the checkpoint's config.json publishes it. The defaults are the Ornith DFlash
// drafter; a test overrides them to run the same code path on small weights.
struct DFlashShape {
  int hidden = 2048;
  int layers = 6;        // num_hidden_layers
  int heads = 32;
  int kv_heads = 8;
  int head_dim = 128;
  int intermediate = 6144;  // dense MLP, no experts
  int taps = 8;             // len(target_layer_ids)
  int block = 16;           // dflash_config.block_size
  int window = 4096;        // sliding_window; every layer but the last is sliding
  int vocab = VOCAB;        // rows of the borrowed lm_head

  int q_dim() const { return heads * head_dim; }
  int kv_dim() const { return kv_heads * head_dim; }
  int tap_cols() const { return taps * hidden; }
  // layer_types is five sliding_attention then one full_attention.
  bool is_full_layer(int layer) const { return layer == layers - 1; }
  // Ring size of a sliding layer's cache at `max_pos` positions.
  int cache_rows(int max_pos) const { return window < max_pos ? window : max_pos; }
};

inline constexpr DFlashShape kOrnithDFlashShape{};

// dflash_config.mask_token_id: the id the trunk's tokenizer reserves for a position the block has not
// predicted yet. The module treats it as an ordinary id; only the caller's block protocol needs it.
inline constexpr int kDFlashMaskToken = 248077;

// rope_parameters: rope_type default (full 128-dim rotary) at rope_theta 1e7.
inline constexpr float kDFlashRopeTheta = 1.0e7f;

// The trunk artifacts the drafter reads but never owns.
struct DFlashTrunkHead {
  const __nv_bfloat16* embed_tokens = nullptr;  // [VOCAB, HIDDEN] BF16
  const std::uint8_t* head_w = nullptr;         // lm_head NVFP4 weight, [VOCAB, HIDDEN / 2] e2m1 pairs
  const std::uint8_t* head_scales = nullptr;    // lm_head NVFP4 block scales, [VOCAB, HIDDEN / 16] e4m3
  float head_scale = 1.0f;                      // lm_head weight_scale_2
  bool head_fp8 = false;  // the FP8 head form (unsloth) is not supported here; init refuses it
};

// One tensor of the drafter as loaded: enough for a test to check every shape and sample any byte of the upload.
struct DFlashTensor {
  std::string name;
  std::vector<std::int64_t> shape;  // outermost dimension first, as the safetensors header stores it
  std::uint64_t bytes = 0;
  std::uint64_t offset = 0;  // from the module's weight block
};

// Phase costs of one draft call in milliseconds, filled by the most recent call made with set_timing(true).
// `layer_attn_ms` has one entry per layer, so a caller can separate the sliding layers from the full one;
// `mlp_ms` is every layer's MLP block summed. The phases are the boundaries in `draft`: the token embedding,
// the fusion of the context (fc over the taps plus hidden_norm), each layer's attention half, each layer's MLP
// half, and the final norm with the lm_head rows and the argmax.
struct DFlashTiming {
  double embed_ms = 0;
  double fc_ms = 0;
  std::vector<double> layer_attn_ms;
  double mlp_ms = 0;
  double head_ms = 0;
  double total_ms = 0;
};

class DFlashDrafter {
 public:
  DFlashDrafter();
  ~DFlashDrafter();
  DFlashDrafter(const DFlashDrafter&) = delete;
  DFlashDrafter& operator=(const DFlashDrafter&) = delete;

  // Loads the 69 BF16 tensors from `snapshot_dir` (a directory holding model.safetensors.index.json or
  // model.safetensors), allocates the weight block, the per-layer BF16 K/V caches (`max_pos` rows for the full
  // layer, `window` for each sliding one) and the block scratch, and converts the six norms per layer to FP32.
  // Returns false and fills `error` when the directory is not a checkpoint, a tensor is missing, is not BF16, or
  // has a shape other than the one `shape` fixes, or when a 64-byte sample of the upload differs from the file:
  // there is no fallback, a checkpoint that does not match is not this drafter.
  bool init(const std::filesystem::path& snapshot_dir, const DFlashTrunkHead& trunk, const DFlashShape& shape,
            int max_pos, int cuda_device, std::string* error);

  // Compares three 64-byte windows of every tensor (the whole tensor when it is smaller) between
  // `snapshot_dir`'s files and the uploaded weight block. init runs it; it is public so a test can corrupt a
  // file and watch the check refuse the result.
  bool verify_samples(const std::filesystem::path& snapshot_dir, std::string* error) const;

  // One draft pass. `taps` is the device BF16 buffer [ctx_rows][shape.taps * shape.hidden]: for each of the
  // `ctx_rows` conditioned positions, the trunk's hidden rows at the eight target layers, concatenated in
  // target_layer_ids order. The rows sit at positions pos .. pos + ctx_rows - 1 and are appended to every
  // layer's cache, so a caller must pass context positions in ascending order exactly once (a replay rewrites
  // the rows it covers and leaves the rest alone, as the trunk's step() does).
  //
  // `block_tokens` is a host array of `block_len` ids: [0] is the anchor token already standing at position
  // pos + ctx_rows, the rest are the ids drafted so far, mask_token_id (kDFlashMaskToken) where the block is
  // still unknown. Row j of the result is the greedy token the block predicts after block position j, i.e.
  // position pos + ctx_rows + j + 1. One synchronisation, because the tokens are returned host-side.
  // logits() and block_hidden() keep the device rows this call produced.
  bool draft(const __nv_bfloat16* taps, int ctx_rows, int pos, const int* block_tokens, int block_len,
             int* out_tokens, std::string* error);

  const DFlashShape& shape() const { return shape_; }
  int max_pos() const { return max_pos_; }
  // Base of the contiguous weight block and the inventory inside it, in load order.
  const void* weights() const { return weights_; }
  const std::vector<DFlashTensor>& tensors() const { return tensors_; }

  // CUDA-event timing of the phases above, off by default because the marks cost a few microseconds per call.
  // Enabling it allocates one event per mark (4 + 2 per layer) on the first timed call; disabling keeps them.
  void set_timing(bool on) { timing_on_ = on; }
  const DFlashTiming& timing() const { return timing_; }

  // The last draft's per-block-position logits [block * vocab] and final hidden rows [block * hidden], on the
  // device; block_ids() is its [block] greedy tokens.
  const float* logits() const { return logits_; }
  const float* block_hidden() const { return out_hidden_; }
  const int* block_ids() const { return block_ids_; }

  // What init allocated: the weight block, both cache sides of every layer, and the block scratch.
  std::uint64_t weight_bytes() const { return weight_bytes_; }
  std::uint64_t cache_bytes() const;  // both sides of all layers
  std::uint64_t scratch_bytes() const { return scratch_bytes_; }
  std::uint64_t total_bytes() const { return weight_bytes_ + cache_bytes() + scratch_bytes_; }

  // The same numbers without a checkpoint, from the inventory and the shape: what the module allocates at
  // `max_pos`. weight_bytes() is the 256-byte-aligned sum of the 69 tensor sizes.
  static std::uint64_t weights_bytes(const DFlashShape& shape);
  static std::uint64_t cache_bytes(const DFlashShape& shape, int max_pos);
  static std::uint64_t scratch_bytes(const DFlashShape& shape);

 private:
  struct Layer {
    const __nv_bfloat16* q_proj = nullptr;   // [q_dim, hidden]
    const __nv_bfloat16* k_proj = nullptr;   // [kv_dim, hidden]
    const __nv_bfloat16* v_proj = nullptr;   // [kv_dim, hidden]
    const __nv_bfloat16* o_proj = nullptr;   // [hidden, q_dim]
    const __nv_bfloat16* gate = nullptr;     // [intermediate, hidden]
    const __nv_bfloat16* up = nullptr;       // [intermediate, hidden]
    const __nv_bfloat16* down = nullptr;     // [hidden, intermediate]
    const float* input_norm = nullptr;       // [hidden]
    const float* post_norm = nullptr;        // [hidden]
    const float* q_norm = nullptr;           // [head_dim]
    const float* k_norm = nullptr;           // [head_dim]
    void* k_cache = nullptr;                 // [cache_rows, kv_dim] BF16
    void* v_cache = nullptr;
    int cache_rows = 0;
    int window = 0;                          // 0: the full-attention layer
  };

  bool load(const std::filesystem::path& snapshot_dir, std::string* error);
  bool load_norms(const std::filesystem::path& snapshot_dir, std::string* error);
  bool allocate(int max_pos, std::string* error);
  void release();

  // The fused context: taps -> fc -> hidden_norm, in ctx_.
  void fuse_context(const __nv_bfloat16* taps, int ctx_rows);

  DFlashShape shape_;
  int max_pos_ = 0;
  int device_ = -1;
  cudaStream_t stream_ = nullptr;

  const __nv_bfloat16* embed_tokens_ = nullptr;
  const std::uint8_t* head_w_ = nullptr;
  const std::uint8_t* head_scales_ = nullptr;
  float head_scale_ = 1.0f;

  void* weights_ = nullptr;
  std::uint64_t weight_bytes_ = 0;
  std::uint64_t scratch_bytes_ = 0;
  std::vector<DFlashTensor> tensors_;

  const __nv_bfloat16* fc_ = nullptr;      // [hidden, taps * hidden]
  const float* hidden_norm_ = nullptr;     // [hidden]
  const float* final_norm_ = nullptr;      // [hidden]
  std::vector<Layer> layers_;
  std::vector<float*> norm_storage_;       // the FP32 copies the layer and final norms point into

  void* k_cache_ = nullptr;  // one block, every layer's side
  void* v_cache_ = nullptr;

  int ctx_cap_ = 0;          // shape.block + 1: the most context rows one call may append
  float* taps_f_ = nullptr;  // [ctx_cap * tap_cols]
  float* ctx_ = nullptr;     // [ctx_cap * hidden], the fused context
  float* k_ctx_ = nullptr;   // [ctx_cap * kv_dim]
  float* v_ctx_ = nullptr;
  float* h_ = nullptr;       // [block * hidden], the running block residual
  float* xn_ = nullptr;      // [block * hidden], the normed input of a projection
  float* q_ = nullptr;       // [block * q_dim]
  float* k_b_ = nullptr;     // [block * kv_dim]
  float* v_b_ = nullptr;
  float* attn_ = nullptr;    // [block * q_dim]
  float* y_ = nullptr;       // [block * hidden], a projection output before the residual add
  float* g_ = nullptr;       // [block * intermediate]
  float* u_ = nullptr;       // [block * intermediate]
  float* out_hidden_ = nullptr;  // [block * hidden], after the final norm
  float* logits_ = nullptr;      // [block * vocab]
  int* block_ids_ = nullptr;     // [block]
  int* block_tokens_ = nullptr;  // [block], the ids the embedding lookup reads

  bool timing_on_ = false;
  DFlashTiming timing_;
  std::vector<cudaEvent_t> timing_events_;
};

}  // namespace oblinfer::arch::qwen35moe
