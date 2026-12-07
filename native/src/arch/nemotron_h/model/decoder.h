// One-token decode of the three Nemotron-H layer kinds over the two placement spans. Weights stay where the
// placement plan put them; only the FP32 residual row hops between devices, once per span change.
#pragma once

#include "arch/nemotron_h/kernels/attn/decode_attn.h"
#include "arch/nemotron_h/kernels/mamba/mamba.h"
#include "arch/nemotron_h/kernels/moe/experts.h"
#include "arch/nemotron_h/model/config.h"
#include "arch/nemotron_h/model/uploader.h"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace oblinfer::arch::nemotron_h {

class NemotronDecoder {
 public:
  NemotronDecoder(WeightBlock&& block, const ResolvedConfig& cfg, int second_gpu);
  ~NemotronDecoder();
  NemotronDecoder(const NemotronDecoder&) = delete;
  NemotronDecoder& operator=(const NemotronDecoder&) = delete;

  // Runs one token at a 0-based position and writes VOCAB logits to `logits` (host). Throws on out-of-range
  // positions, a cache band overrun, or a CUDA failure. `stream` is accepted for call-site symmetry; the step
  // uses the two device streams created at init so cross-span hops stay ordered by events.
  void step(int32_t token, int64_t pos, std::vector<float>* logits, cudaStream_t stream = nullptr);
  // Advances Mamba states and attention caches for `n` consecutive positions starting at `start_pos`.
  void prefill_chunk(const int32_t* ids, int64_t start_pos, int n, cudaStream_t stream = nullptr);
  void capture_aux(std::array<void*, 12>* out) const;
  // The six DFlash target features for the last step/prefill_chunk, one [rows, hidden] FP32 slab per tap on
  // device 0, in dflash.target_layers order.
  void aux_rows(const float* out[6]) const;
  int layer_device(int layer) const;
  const ResolvedConfig& config() const { return cfg_; }

 private:
  struct Layer {
    int span = 0;
    float* norm = nullptr;  // FP32, plus-one folded in

    // Mamba-2 mixer.
    const void* in_proj = nullptr;
    const float* in_scale = nullptr;
    const __nv_bfloat16* a_log = nullptr;
    const __nv_bfloat16* dt_bias = nullptr;
    const __nv_bfloat16* d = nullptr;
    const __nv_bfloat16* conv_w = nullptr;
    const __nv_bfloat16* conv_b = nullptr;
    const __nv_bfloat16* norm_w = nullptr;
    const void* out_proj = nullptr;
    const float* out_scale = nullptr;
    kernels::MambaState state{};
    kernels::MambaShape mamba{};

    // Sparse MoE block.
    const float* gate = nullptr;
    const float* bias = nullptr;
    kernels::PackedWeights up{};
    kernels::PackedWeights down{};
    kernels::PackedWeights shared_up{};
    kernels::PackedWeights shared_down{};
    std::vector<float> expert_up_scale;    // per-expert F32 weight_scale_2, host
    std::vector<float> expert_down_scale;
    MoeBlockConfig moe{};

    // Full attention block.
    const __nv_bfloat16* q_w = nullptr;
    const __nv_bfloat16* k_w = nullptr;
    const __nv_bfloat16* v_w = nullptr;
    const __nv_bfloat16* o_w = nullptr;
    float k_scale = 1.0f;
    float v_scale = 1.0f;
    void* kv_k = nullptr;
    void* kv_v = nullptr;
    int attn_index = -1;
  };

  // Prefill chunk buffers, kept across chunks: the shape only changes when the chunk grows.
  struct PrefillBatch {
    float* x = nullptr;
    float* h = nullptr;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* attn = nullptr;
    float* out = nullptr;
    int* ids = nullptr;
    float* weights = nullptr;
    float* route_scores = nullptr;  // [rows, experts] router scratch, kept so route_moe never allocates
  };

  struct Acts {
    float* x = nullptr;
    float* h = nullptr;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* attn = nullptr;
    float* out = nullptr;
    int* ids = nullptr;
    float* weights = nullptr;
    float* route_scores = nullptr;  // [1, experts] router scratch
    float* moe_up = nullptr;        // [max(intermediate, shared_intermediate)] MoE step scratch
    float* moe_act = nullptr;       // same
    float* moe_down = nullptr;      // [hidden]
    float* logits = nullptr;
    kernels::DecodeSplitState* attn_split = nullptr;  // [heads, kAttnMaxSplits] split-K decode scratch
  };

  WeightBlock block_;
  ResolvedConfig cfg_;
  int dev_[2] = {0, 0};
  cudaStream_t stream_[2] = {nullptr, nullptr};
  cudaEvent_t event_[2] = {nullptr, nullptr};
  std::unordered_map<std::string, const PlacedTensor*> named_;
  std::vector<Layer> layers_;
  std::vector<std::pair<int, void*>> owned_;
  Acts acts_[2]{};
  PrefillBatch prefill_[2];
  int prefill_rows_cap_ = 0;
  const __nv_bfloat16* embed_ = nullptr;
  float* final_norm_ = nullptr;
  kernels::PackedWeights head_{};
  std::array<float*, 12> aux_{};
  float* aux_rows_[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  int aux_rows_cap_ = 0;
  int hidden_ = 0;
  int heads_ = 0;
  int max_topk_ = 1;
  int max_experts_ = 0;
  int max_moe_inter_ = 0;
  int aux_layer_[12] = {};
  bool aux_final_[12] = {};

  const PlacedTensor* find(const std::string& name) const;
  void* ptr(const std::string& name, int span) const;
  float scalar(const std::string& name, int span) const;
  float* f32_from_bf16(const std::string& name, int span, int count);
  void own(int device, void* p);
  void ensure_aux_rows(int rows);
  void ensure_prefill_rows(int rows);
  void capture_tap(int tap, int span, const float* src, int rows);
  void add_into(int span, float* x, const float* y, int n);
  int hop_to(int to, int from, int tokens = 1);
  int hop_to(int to, int from, float* dst, const float* src, int tokens);
  void build_tables();
  void build_buffers();
};

}  // namespace oblinfer::arch::nemotron_h
