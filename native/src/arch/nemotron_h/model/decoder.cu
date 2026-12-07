#include "arch/nemotron_h/model/decoder.h"

#include "kernels/attn/decode_attn.h"
#include "kernels/attn/prefill_attn.h"
#include "kernels/dense/dense_ops.h"
#include "kernels/moe/router.h"
#include "kernels/quant/gemv.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oblinfer::arch::nemotron_h {
namespace {

using oblinfer::kernels::dense::gemv_bf16;
using oblinfer::kernels::dense::rms_norm;

void check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string("nemotron_h decode: ") + what + ": " + cudaGetErrorString(err));
}

void check(cudaError_t err, const std::string& what) { check(err, what.c_str()); }

int hidden_of(ShapeId shape) { return shape == ShapeId::Lightning30 ? Shape30::HIDDEN : Shape74::HIDDEN; }
int heads_of(ShapeId shape) { return shape == ShapeId::Lightning30 ? Shape30::HEADS : Shape74::HEADS; }

LayerKind kind_of(ShapeId shape, int layer) {
  return shape == ShapeId::Lightning30 ? Shape30::LAYER_KIND[static_cast<std::size_t>(layer)]
                                       : Shape74::LAYER_KIND[static_cast<std::size_t>(layer)];
}

int mamba_index_of(ShapeId shape, int layer) {
  return shape == ShapeId::Lightning30 ? Shape30::MAMBA_INDEX[static_cast<std::size_t>(layer)]
                                       : Shape74::MAMBA_INDEX[static_cast<std::size_t>(layer)];
}

int moe_index_of(ShapeId shape, int layer) {
  return shape == ShapeId::Lightning30 ? Shape30::MOE_INDEX[static_cast<std::size_t>(layer)]
                                       : Shape74::MOE_INDEX[static_cast<std::size_t>(layer)];
}

int attn_index_of(ShapeId shape, int layer) {
  return shape == ShapeId::Lightning30 ? Shape30::ATTENTION_INDEX[static_cast<std::size_t>(layer)]
                                       : Shape74::ATTENTION_INDEX[static_cast<std::size_t>(layer)];
}

kernels::MambaShape mamba_shape_of(ShapeId shape) {
  return shape == ShapeId::Lightning30 ? kernels::kLightningMamba : kernels::kBoltMamba;
}

std::string layer_prefix(int layer) { return "backbone.layers." + std::to_string(layer) + "."; }

__global__ void add_kernel(float* x, const float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += y[i];
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* src, float* dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __bfloat162float(src[i]);
}

}  // namespace

NemotronDecoder::NemotronDecoder(WeightBlock&& block, const ResolvedConfig& cfg, int second_gpu)
    : block_(std::move(block)), cfg_(cfg) {
  hidden_ = hidden_of(cfg_.shape);
  heads_ = heads_of(cfg_.shape);
  for (const MoeBlockConfig& m : cfg_.moe) {
    max_topk_ = std::max(max_topk_, m.top_k);
    max_experts_ = std::max(max_experts_, m.experts);
    max_moe_inter_ = std::max(max_moe_inter_, std::max(m.intermediate, m.shared_intermediate));
  }

  dev_[0] = block_.spans.size() > 0 ? block_.spans[0].cuda_device : 0;
  dev_[1] = block_.spans.size() > 1 ? block_.spans[1].cuda_device : second_gpu;
  for (int span = 0; span < 2; ++span) {
    check(cudaSetDevice(dev_[span]), "cudaSetDevice");
    check(cudaStreamCreate(&stream_[span]), "cudaStreamCreate");
    check(cudaEventCreateWithFlags(&event_[span], cudaEventDisableTiming), "cudaEventCreateWithFlags");
  }

  for (const PlacedTensor& t : block_.placed) named_.emplace(t.name, &t);
  layers_.resize(static_cast<std::size_t>(cfg_.layers));
  build_tables();
  build_buffers();
}

NemotronDecoder::~NemotronDecoder() {
  for (int span = 0; span < 2; ++span) {
    cudaSetDevice(dev_[span]);
    const PrefillBatch& b = prefill_[span];
    for (void* p : {static_cast<void*>(b.x), static_cast<void*>(b.h), static_cast<void*>(b.q),
                    static_cast<void*>(b.k), static_cast<void*>(b.v), static_cast<void*>(b.attn),
                    static_cast<void*>(b.out), static_cast<void*>(b.ids), static_cast<void*>(b.weights),
                    static_cast<void*>(b.route_scores)})
      if (p != nullptr) cudaFree(p);
  }
  cudaSetDevice(dev_[0]);
  for (float* p : aux_rows_) {
    if (p != nullptr) cudaFree(p);
  }
  for (const auto& entry : owned_) {
    cudaSetDevice(entry.first);
    cudaFree(entry.second);
  }
  for (int span = 0; span < 2; ++span) {
    cudaSetDevice(dev_[span]);
    if (event_[span] != nullptr) cudaEventDestroy(event_[span]);
    if (stream_[span] != nullptr) cudaStreamDestroy(stream_[span]);
  }
  free_weight_block(&block_);
}

const PlacedTensor* NemotronDecoder::find(const std::string& name) const {
  const auto it = named_.find(name);
  if (it == named_.end()) throw std::runtime_error("nemotron_h decode: missing weight " + name);
  return it->second;
}

void* NemotronDecoder::ptr(const std::string& name, int span) const {
  const PlacedTensor* t = find(name);
  if (t->span != span)
    throw std::runtime_error("nemotron_h decode: " + name + " on span " + std::to_string(t->span) + ", expected " +
                             std::to_string(span));
  return static_cast<std::byte*>(block_.spans[static_cast<std::size_t>(span)].device) + t->offset;
}

float NemotronDecoder::scalar(const std::string& name, int span) const {
  float value = 0.0f;
  check(cudaSetDevice(dev_[span]), "cudaSetDevice");
  check(cudaMemcpy(&value, ptr(name, span), sizeof(value), cudaMemcpyDeviceToHost), "scalar read " + name);
  return value;
}

void NemotronDecoder::own(int device, void* p) {
  if (p != nullptr) owned_.emplace_back(device, p);
}

void NemotronDecoder::ensure_aux_rows(int rows) {
  if (rows <= aux_rows_cap_) return;
  check(cudaSetDevice(dev_[0]), "cudaSetDevice");
  for (float*& slab : aux_rows_) {
    if (slab != nullptr) check(cudaFree(slab), "aux rows free");
    check(cudaMalloc(&slab, static_cast<std::size_t>(rows) * hidden_ * sizeof(float)), "aux rows alloc");
  }
  aux_rows_cap_ = rows;
}

void NemotronDecoder::ensure_prefill_rows(int rows) {
  if (rows <= prefill_rows_cap_) return;
  const std::size_t r = static_cast<std::size_t>(rows);
  for (int span = 0; span < 2; ++span) {
    check(cudaSetDevice(dev_[span]), "cudaSetDevice");
    PrefillBatch& b = prefill_[span];
    for (void* p : {static_cast<void*>(b.x), static_cast<void*>(b.h), static_cast<void*>(b.q),
                    static_cast<void*>(b.k), static_cast<void*>(b.v), static_cast<void*>(b.attn),
                    static_cast<void*>(b.out), static_cast<void*>(b.ids), static_cast<void*>(b.weights),
                    static_cast<void*>(b.route_scores)})
      if (p != nullptr) check(cudaFree(p), "prefill scratch free");
    b = PrefillBatch{};
    check(cudaMalloc(reinterpret_cast<void**>(&b.x), r * hidden_ * sizeof(float)), "prefill scratch alloc");
    check(cudaMalloc(reinterpret_cast<void**>(&b.h), r * hidden_ * sizeof(float)), "prefill scratch alloc");
    check(cudaMalloc(reinterpret_cast<void**>(&b.q), r * Q_DIM * sizeof(float)), "prefill scratch alloc");
    check(cudaMalloc(reinterpret_cast<void**>(&b.k), r * KV_DIM * sizeof(float)), "prefill scratch alloc");
    check(cudaMalloc(reinterpret_cast<void**>(&b.v), r * KV_DIM * sizeof(float)), "prefill scratch alloc");
    check(cudaMalloc(reinterpret_cast<void**>(&b.attn), r * Q_DIM * sizeof(float)), "prefill scratch alloc");
    check(cudaMalloc(reinterpret_cast<void**>(&b.out), r * hidden_ * sizeof(float)), "prefill scratch alloc");
    check(cudaMalloc(reinterpret_cast<void**>(&b.ids), r * max_topk_ * sizeof(int)), "prefill scratch alloc");
    check(cudaMalloc(reinterpret_cast<void**>(&b.weights), r * max_topk_ * sizeof(float)), "prefill scratch alloc");
    check(cudaMalloc(reinterpret_cast<void**>(&b.route_scores), r * max_experts_ * sizeof(float)),
          "prefill scratch alloc");
  }
  prefill_rows_cap_ = rows;
}

// The tap slabs live on device 0. A span-0 tap copies straight on that stream. A span-1 tap needs the copy
// bridged between the streams so it lands after this layer and before the next layer overwrites the slab.
void NemotronDecoder::capture_tap(int tap, int span, const float* src, int rows) {
  const std::size_t bytes = static_cast<std::size_t>(rows) * hidden_ * sizeof(float);
  if (span == 0) {
    check(cudaMemcpyAsync(aux_rows_[tap], src, bytes, cudaMemcpyDeviceToDevice, stream_[0]), "aux tap");
    return;
  }
  check(cudaSetDevice(dev_[1]), "cudaSetDevice");
  check(cudaEventRecord(event_[1], stream_[1]), "event record");
  check(cudaSetDevice(dev_[0]), "cudaSetDevice");
  check(cudaStreamWaitEvent(stream_[0], event_[1], 0), "event wait");
  check(cudaMemcpyAsync(aux_rows_[tap], src, bytes, cudaMemcpyDeviceToDevice, stream_[0]), "aux tap");
  check(cudaEventRecord(event_[0], stream_[0]), "event record");
  check(cudaSetDevice(dev_[1]), "cudaSetDevice");
  check(cudaStreamWaitEvent(stream_[1], event_[0], 0), "event wait");
  check(cudaSetDevice(dev_[span]), "cudaSetDevice");
}

void NemotronDecoder::add_into(int span, float* x, const float* y, int n) {
  add_kernel<<<(n + 255) / 256, 256, 0, stream_[span]>>>(x, y, n);
}

float* NemotronDecoder::f32_from_bf16(const std::string& name, int span, int count) {
  const auto* src = static_cast<const __nv_bfloat16*>(ptr(name, span));
  check(cudaSetDevice(dev_[span]), "cudaSetDevice");
  void* p = nullptr;
  check(cudaMalloc(&p, static_cast<std::size_t>(count) * sizeof(float)), "norm conversion alloc");
  own(dev_[span], p);
  bf16_to_f32_kernel<<<(count + 255) / 256, 256, 0, stream_[span]>>>(src, static_cast<float*>(p), count);
  return static_cast<float*>(p);
}

int NemotronDecoder::hop_to(int to, int from, int tokens) {
  return hop_to(to, from, acts_[to].x, acts_[from].x, tokens);
}

int NemotronDecoder::hop_to(int to, int from, float* dst, const float* src, int tokens) {
  if (to == from) return from;
  check(cudaSetDevice(dev_[from]), "cudaSetDevice");
  check(cudaEventRecord(event_[from], stream_[from]), "event record");
  check(cudaSetDevice(dev_[to]), "cudaSetDevice");
  check(cudaStreamWaitEvent(stream_[to], event_[from], 0), "event wait");
  check(cudaMemcpyAsync(dst, src, static_cast<std::size_t>(hidden_) * tokens * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_[to]),
        "cross-device hidden hop");
  return to;
}

void NemotronDecoder::build_tables() {
  const int cut = block_.plan.cut_layer;
  for (int l = 0; l < cfg_.layers; ++l) {
    Layer& layer = layers_[static_cast<std::size_t>(l)];
    layer.span = l >= cut ? 1 : 0;
    const std::string p = layer_prefix(l);
    layer.norm = f32_from_bf16(p + "norm.weight", layer.span, hidden_);
    const LayerKind kind = kind_of(cfg_.shape, l);

    if (kind == LayerKind::Mamba) {
      layer.mamba = mamba_shape_of(cfg_.shape);
      layer.in_proj = ptr(p + "mixer.in_proj.weight", layer.span);
      layer.in_scale = static_cast<const float*>(ptr(p + "mixer.in_proj.weight_scale", layer.span));
      layer.a_log = static_cast<const __nv_bfloat16*>(ptr(p + "mixer.A_log", layer.span));
      layer.dt_bias = static_cast<const __nv_bfloat16*>(ptr(p + "mixer.dt_bias", layer.span));
      layer.d = static_cast<const __nv_bfloat16*>(ptr(p + "mixer.D", layer.span));
      layer.conv_w = static_cast<const __nv_bfloat16*>(ptr(p + "mixer.conv1d.weight", layer.span));
      layer.conv_b = static_cast<const __nv_bfloat16*>(ptr(p + "mixer.conv1d.bias", layer.span));
      layer.norm_w = static_cast<const __nv_bfloat16*>(ptr(p + "mixer.norm.weight", layer.span));
      layer.out_proj = ptr(p + "mixer.out_proj.weight", layer.span);
      layer.out_scale = static_cast<const float*>(ptr(p + "mixer.out_proj.weight_scale", layer.span));
    } else if (kind == LayerKind::Moe) {
      const int mi = moe_index_of(cfg_.shape, l);
      layer.moe = cfg_.moe[static_cast<std::size_t>(mi)];
      layer.gate = static_cast<const float*>(ptr(p + "mixer.gate.weight", layer.span));
      layer.bias = static_cast<const float*>(ptr(p + "mixer.gate.e_score_correction_bias", layer.span));
      const std::string prefix = p + "mixer.";
      layer.up = {ptr(prefix + "experts.0.up_proj.weight", layer.span),
                  ptr(prefix + "experts.0.up_proj.weight_scale", layer.span),
                  scalar(prefix + "experts.0.up_proj.weight_scale_2", layer.span)};
      layer.down = {ptr(prefix + "experts.0.down_proj.weight", layer.span),
                    ptr(prefix + "experts.0.down_proj.weight_scale", layer.span),
                    scalar(prefix + "experts.0.down_proj.weight_scale_2", layer.span)};
      layer.shared_up = {ptr(prefix + "shared_experts.up_proj.weight", layer.span),
                         ptr(prefix + "shared_experts.up_proj.weight_scale", layer.span),
                         scalar(prefix + "shared_experts.up_proj.weight_scale_2", layer.span)};
      layer.shared_down = {ptr(prefix + "shared_experts.down_proj.weight", layer.span),
                           ptr(prefix + "shared_experts.down_proj.weight_scale", layer.span),
                           scalar(prefix + "shared_experts.down_proj.weight_scale_2", layer.span)};
      // Each routed expert has its own F32 weight_scale_2 (they differ by up to ~2x), so the per-tensor scalar in
      // `up`/`down` cannot stand in for the routed sum.
      layer.expert_up_scale.resize(static_cast<std::size_t>(layer.moe.experts));
      layer.expert_down_scale.resize(static_cast<std::size_t>(layer.moe.experts));
      for (int e = 0; e < layer.moe.experts; ++e) {
        const std::string xp = prefix + "experts." + std::to_string(e) + ".";
        layer.expert_up_scale[static_cast<std::size_t>(e)] = scalar(xp + "up_proj.weight_scale_2", layer.span);
        layer.expert_down_scale[static_cast<std::size_t>(e)] =
            scalar(xp + "down_proj.weight_scale_2", layer.span);
      }
    } else {
      layer.q_w = static_cast<const __nv_bfloat16*>(ptr(p + "mixer.q_proj.weight", layer.span));
      layer.k_w = static_cast<const __nv_bfloat16*>(ptr(p + "mixer.k_proj.weight", layer.span));
      layer.v_w = static_cast<const __nv_bfloat16*>(ptr(p + "mixer.v_proj.weight", layer.span));
      layer.o_w = static_cast<const __nv_bfloat16*>(ptr(p + "mixer.o_proj.weight", layer.span));
      layer.k_scale = scalar(p + "mixer.k_proj.k_scale", layer.span);
      layer.v_scale = scalar(p + "mixer.v_proj.v_scale", layer.span);
      layer.attn_index = attn_index_of(cfg_.shape, l);
    }
  }

  embed_ = static_cast<const __nv_bfloat16*>(ptr("backbone.embeddings.weight", 0));
  final_norm_ = f32_from_bf16("backbone.norm_f.weight", 0, hidden_);
  head_ = {ptr("lm_head.weight", 0), ptr("lm_head.weight_scale", 0), scalar("lm_head.weight_scale_2", 0)};

  // DFlash's target_layers are [2, 6, 20, 30, 42, 52] and llama reads t_layer_inp[il] = inpL (the residual
  // stream entering layer il). Capturing the residual after layer L - 1 is the same tensor, so the even slots
  // land one layer early: [1, 5, 19, 29, 41, 51].
  constexpr int kAuxLayers[12] = {1, 2, 5, 6, 19, 20, 29, 30, 41, 42, 51, 52};
  for (int i = 0; i < 12; ++i) {
    aux_final_[i] = false;
    aux_layer_[i] = (i % 2 == 0) ? kAuxLayers[i] : kAuxLayers[i] - 1;
  }
}

void NemotronDecoder::build_buffers() {
  const auto alloc = [&](int span, std::size_t bytes) -> void* {
    check(cudaSetDevice(dev_[span]), "cudaSetDevice");
    void* p = nullptr;
    check(cudaMalloc(&p, bytes), "activation alloc");
    own(dev_[span], p);
    return p;
  };
  const auto zero = [&](int span, void* p, std::size_t bytes) {
    check(cudaMemsetAsync(p, 0, bytes, stream_[span]), "state zero");
  };
  const int q_dim = Q_DIM;
  const int kv_dim = KV_DIM;
  for (int span = 0; span < 2; ++span) {
    Acts& a = acts_[span];
    a.x = static_cast<float*>(alloc(span, static_cast<std::size_t>(hidden_) * sizeof(float)));
    a.h = static_cast<float*>(alloc(span, static_cast<std::size_t>(hidden_) * sizeof(float)));
    a.q = static_cast<float*>(alloc(span, static_cast<std::size_t>(q_dim) * sizeof(float)));
    a.k = static_cast<float*>(alloc(span, static_cast<std::size_t>(kv_dim) * sizeof(float)));
    a.v = static_cast<float*>(alloc(span, static_cast<std::size_t>(kv_dim) * sizeof(float)));
    a.attn = static_cast<float*>(alloc(span, static_cast<std::size_t>(q_dim) * sizeof(float)));
    a.out = static_cast<float*>(alloc(span, static_cast<std::size_t>(hidden_) * sizeof(float)));
    a.ids = static_cast<int*>(alloc(span, static_cast<std::size_t>(max_topk_) * sizeof(int)));
    a.weights = static_cast<float*>(alloc(span, static_cast<std::size_t>(max_topk_) * sizeof(float)));
    a.route_scores = static_cast<float*>(alloc(span, static_cast<std::size_t>(max_experts_) * sizeof(float)));
    a.moe_up = static_cast<float*>(alloc(span, static_cast<std::size_t>(max_moe_inter_) * sizeof(float)));
    a.moe_act = static_cast<float*>(alloc(span, static_cast<std::size_t>(max_moe_inter_) * sizeof(float)));
    a.moe_down = static_cast<float*>(alloc(span, static_cast<std::size_t>(hidden_) * sizeof(float)));
    a.attn_split = static_cast<kernels::DecodeSplitState*>(
        alloc(span, static_cast<std::size_t>(heads_) * kernels::kAttnMaxSplits * sizeof(kernels::DecodeSplitState)));
  }
  acts_[0].logits = static_cast<float*>(alloc(0, static_cast<std::size_t>(VOCAB) * sizeof(float)));

  const std::uint64_t kv_bytes = static_cast<std::uint64_t>(cfg_.max_pos) * KV_HEADS * HEAD_DIM;
  for (int l = 0; l < cfg_.layers; ++l) {
    Layer& layer = layers_[static_cast<std::size_t>(l)];
    if (kind_of(cfg_.shape, l) == LayerKind::Mamba) {
      const kernels::MambaShape s = layer.mamba;
      const std::size_t conv_bytes = static_cast<std::size_t>(s.conv_k - 1) * s.conv_dim * sizeof(float);
      const std::size_t ssm_bytes = static_cast<std::size_t>(s.heads) * s.state * s.head_dim * sizeof(float);
      layer.state.conv = alloc(layer.span, conv_bytes);
      layer.state.ssm = alloc(layer.span, ssm_bytes);
      zero(layer.span, layer.state.conv, conv_bytes);
      zero(layer.span, layer.state.ssm, ssm_bytes);
    } else if (kind_of(cfg_.shape, l) == LayerKind::Attention) {
      layer.kv_k = alloc(layer.span, static_cast<std::size_t>(kv_bytes));
      layer.kv_v = alloc(layer.span, static_cast<std::size_t>(kv_bytes));
    }
  }

  for (int i = 0; i < 12; ++i) {
    const int layer = aux_layer_[i];
    const int span = aux_final_[i] || layer < 0 || layer >= cfg_.layers ? 0 : layers_[static_cast<std::size_t>(layer)].span;
    aux_[i] = static_cast<float*>(alloc(span, static_cast<std::size_t>(hidden_) * sizeof(float)));
  }
}

void NemotronDecoder::capture_aux(std::array<void*, 12>* out) const {
  if (out == nullptr) return;
  for (int i = 0; i < 12; ++i) (*out)[static_cast<std::size_t>(i)] = aux_[static_cast<std::size_t>(i)];
}

void NemotronDecoder::aux_rows(const float* out[6]) const {
  for (int t = 0; t < 6; ++t) out[t] = aux_rows_[t];
}

int NemotronDecoder::layer_device(int layer) const {
  if (layer < 0 || layer >= cfg_.layers) return -1;
  return layers_[static_cast<std::size_t>(layer)].span;
}

void NemotronDecoder::step(int32_t token, int64_t pos, std::vector<float>* logits, cudaStream_t) {
  if (logits == nullptr) throw std::runtime_error("nemotron_h decode: null logits");
  if (pos < 0 || pos >= cfg_.max_pos)
    throw std::runtime_error("nemotron_h decode: position " + std::to_string(pos) + " outside [0, " +
                             std::to_string(cfg_.max_pos) + ")");

  check(cudaSetDevice(dev_[0]), "cudaSetDevice");
  ensure_aux_rows(1);
  check(oblinfer::kernels::dense::embedding_row(embed_, token, acts_[0].x, hidden_, stream_[0]), "embedding");
  if (std::getenv("NEMOTRON_H_DUMP_LAYERS") != nullptr) {
    float head[3] = {0, 0, 0}, tail[3] = {0, 0, 0};
    check(cudaMemcpy(head, acts_[0].x, 3 * sizeof(float), cudaMemcpyDeviceToHost), "dump emb");
    check(cudaMemcpy(tail, acts_[0].x + hidden_ - 3, 3 * sizeof(float), cudaMemcpyDeviceToHost), "dump emb");
    std::printf("EMB pos=%lld %9.5f %9.5f %9.5f | %9.5f %9.5f %9.5f\n", static_cast<long long>(pos), head[0],
                head[1], head[2], tail[0], tail[1], tail[2]);
  }

  int span = 0;
  for (int l = 0; l < cfg_.layers; ++l) {
    Layer& layer = layers_[static_cast<std::size_t>(l)];
    span = hop_to(layer.span, span);
    Acts& a = acts_[static_cast<std::size_t>(span)];
    check(cudaSetDevice(dev_[span]), "cudaSetDevice");
    check(rms_norm(a.x, layer.norm, a.h, hidden_, EPS, stream_[span]), "layer norm");
    if (std::getenv("NEMOTRON_H_DUMP_LAYERS") != nullptr) {
      float head[3] = {0, 0, 0}, tail[3] = {0, 0, 0};
      check(cudaMemcpy(head, a.h, 3 * sizeof(float), cudaMemcpyDeviceToHost), "dump norm");
      check(cudaMemcpy(tail, a.h + hidden_ - 3, 3 * sizeof(float), cudaMemcpyDeviceToHost), "dump norm");
      std::printf("NORM pos=%lld l=%d %9.5f %9.5f %9.5f | %9.5f %9.5f %9.5f\n", static_cast<long long>(pos), l,
                  head[0], head[1], head[2], tail[0], tail[1], tail[2]);
    }

    switch (kind_of(cfg_.shape, l)) {
      case LayerKind::Mamba: {
        kernels::MambaCommon common;
        common.input = a.h;
        common.in_proj = layer.in_proj;
        common.in_scale = layer.in_scale;
        common.a_log = layer.a_log;
        common.dt_bias = layer.dt_bias;
        common.d = layer.d;
        common.conv_w = layer.conv_w;
        common.conv_b = layer.conv_b;
        common.norm_w = layer.norm_w;
        common.out_proj = layer.out_proj;
        common.out_scale = layer.out_scale;
        common.state = layer.state;
        common.shape = layer.mamba;
        kernels::MambaStepArgs args = kernels::step_args(common);
        args.out = a.out;
        kernels::mamba_step(args, stream_[span]);
        break;
      }
      case LayerKind::Moe: {
        kernels::route_moe(layer.gate, layer.bias, a.h, 1, hidden_, layer.moe, a.ids, a.weights, stream_[span],
                           a.route_scores);
        // TEMP diagnostic: the router's expert ids and normalised weights.
        if (std::getenv("NEMOTRON_H_DUMP_FULL") != nullptr) {
          std::vector<int> ids(static_cast<std::size_t>(layer.moe.top_k));
          std::vector<float> ws(ids.size());
          check(cudaMemcpy(ids.data(), a.ids, ids.size() * sizeof(int), cudaMemcpyDeviceToHost), "dump ids");
          check(cudaMemcpy(ws.data(), a.weights, ws.size() * sizeof(float), cudaMemcpyDeviceToHost), "dump w");
          std::printf("ROUTE l=%d", l);
          for (std::size_t i = 0; i < ids.size(); ++i) std::printf(" %d(%.4f)", ids[i], ws[i]);
          std::printf("\n");
        }
        kernels::MoeStepArgs args;
        args.x = a.h;
        args.up = layer.up;
        args.down = layer.down;
        args.shared_up = layer.shared_up;
        args.shared_down = layer.shared_down;
        args.expert_up_scale = layer.expert_up_scale.data();
        args.expert_down_scale = layer.expert_down_scale.data();
        args.ids = a.ids;
        args.weights = a.weights;
        args.tokens = 1;
        args.hidden = hidden_;
        args.cfg = layer.moe;
        args.out = a.out;
        args.scratch_up = a.moe_up;
        args.scratch_act = a.moe_act;
        args.scratch_down = a.moe_down;
        kernels::moe_step(args, stream_[span]);
        break;
      }
      case LayerKind::Attention: {
        check(gemv_bf16(layer.q_w, a.h, a.q, Q_DIM, hidden_, stream_[span]), "q gemv");
        check(gemv_bf16(layer.k_w, a.h, a.k, KV_DIM, hidden_, stream_[span]), "k gemv");
        check(gemv_bf16(layer.v_w, a.h, a.v, KV_DIM, hidden_, stream_[span]), "v gemv");
        // Nemotron-H attention has no rotary embedding and no q/k norm: llama.cpp's nemotron-h graph calls
        // build_qkv then build_attn with no rope node, and the checkpoint carries no q_norm/k_norm tensors.
        kernels::AttnArgs attn;
        attn.q = a.q;
        attn.k_new = a.k;
        attn.v_new = a.v;
        attn.k_cache = layer.kv_k;
        attn.v_cache = layer.kv_v;
        attn.k_scale = layer.k_scale;
        attn.v_scale = layer.v_scale;
        attn.out = a.attn;
        attn.position = pos;
        attn.pos_begin = 0;
        attn.pos_count = pos + 1;
        attn.cache_rows = cfg_.max_pos;
        attn.max_pos = cfg_.max_pos;
        attn.heads = heads_;
        attn.kv_heads = KV_HEADS;
        attn.head_dim = HEAD_DIM;
        // Split-K: the depth slope is the serial position loop, so past ~8k cached positions the same body runs
        // in `splits` blocks and one combine. NEMOTRON_H_ATTN_SPLITS forces a count for the bench sweep.
        attn.partial = a.attn_split;
        attn.splits = kernels::decode_attn_auto_splits(pos + 1);
        if (const char* forced = std::getenv("NEMOTRON_H_ATTN_SPLITS")) {
          const int n = std::atoi(forced);
          if (n > 0) attn.splits = n < kernels::kAttnMaxSplits ? n : kernels::kAttnMaxSplits;
        }
        if (!kernels::decode_attn(attn, stream_[span]))
          throw std::runtime_error("nemotron_h decode: attention cache band overrun at " + std::to_string(pos));
        // TEMP diagnostic: the post-attention buffer (before o_proj) for the NumPy reference.
        if (const char* dir = std::getenv("NEMOTRON_H_DUMP_FULL")) {
          std::vector<float> attn_out(static_cast<std::size_t>(Q_DIM));
          check(cudaMemcpy(attn_out.data(), a.attn, attn_out.size() * sizeof(float), cudaMemcpyDeviceToHost),
                "full dump attn");
          std::vector<float> vout(static_cast<std::size_t>(KV_DIM));
          check(cudaMemcpy(vout.data(), a.v, vout.size() * sizeof(float), cudaMemcpyDeviceToHost), "full dump v");
          char path[512];
          std::snprintf(path, sizeof(path), "%s/l%02d_p%lld_attn.bin", dir, l, static_cast<long long>(pos));
          if (FILE* f = std::fopen(path, "wb")) {
            std::fwrite(attn_out.data(), sizeof(float), attn_out.size(), f);
            std::fclose(f);
          }
          std::snprintf(path, sizeof(path), "%s/l%02d_p%lld_v.bin", dir, l, static_cast<long long>(pos));
          if (FILE* f = std::fopen(path, "wb")) {
            std::fwrite(vout.data(), sizeof(float), vout.size(), f);
            std::fclose(f);
          }
        }
        check(gemv_bf16(layer.o_w, a.attn, a.out, hidden_, Q_DIM, stream_[span]), "o gemv");
        break;
      }
    }
    add_into(span, a.x, a.out, hidden_);
    // TEMP diagnostic: per-layer branch output (pre-residual) and residual head/tail for llama-debug comparison.
    if (std::getenv("NEMOTRON_H_DUMP_LAYERS") != nullptr) {
      float bh[3] = {0, 0, 0}, bt[3] = {0, 0, 0}, head[3] = {0, 0, 0}, tail[3] = {0, 0, 0};
      check(cudaMemcpy(bh, a.out, 3 * sizeof(float), cudaMemcpyDeviceToHost), "dump branch");
      check(cudaMemcpy(bt, a.out + hidden_ - 3, 3 * sizeof(float), cudaMemcpyDeviceToHost), "dump branch");
      check(cudaMemcpy(head, a.x, 3 * sizeof(float), cudaMemcpyDeviceToHost), "dump head");
      check(cudaMemcpy(tail, a.x + hidden_ - 3, 3 * sizeof(float), cudaMemcpyDeviceToHost), "dump tail");
      std::printf("BRANCH pos=%lld l=%d %9.5f %9.5f %9.5f | %9.5f %9.5f %9.5f\n", static_cast<long long>(pos), l,
                  bh[0], bh[1], bh[2], bt[0], bt[1], bt[2]);
      std::printf("LAYER pos=%lld l=%d %9.5f %9.5f %9.5f | %9.5f %9.5f %9.5f\n", static_cast<long long>(pos), l,
                  head[0], head[1], head[2], tail[0], tail[1], tail[2]);
    }
    // TEMP diagnostic: full fp32 residual and branch vectors for the NumPy HF reference.
    if (const char* dir = std::getenv("NEMOTRON_H_DUMP_FULL")) {
      std::vector<float> x(hidden_), branch(hidden_);
      check(cudaMemcpy(x.data(), a.x, hidden_ * sizeof(float), cudaMemcpyDeviceToHost), "full dump x");
      check(cudaMemcpy(branch.data(), a.out, hidden_ * sizeof(float), cudaMemcpyDeviceToHost), "full dump branch");
      char path[512];
      std::snprintf(path, sizeof(path), "%s/l%02d_p%lld_x.bin", dir, l, static_cast<long long>(pos));
      if (FILE* f = std::fopen(path, "wb")) { std::fwrite(x.data(), sizeof(float), hidden_, f); std::fclose(f); }
      std::snprintf(path, sizeof(path), "%s/l%02d_p%lld_b.bin", dir, l, static_cast<long long>(pos));
      if (FILE* f = std::fopen(path, "wb")) { std::fwrite(branch.data(), sizeof(float), hidden_, f); std::fclose(f); }
    }
    for (int i = 0; i < 12; ++i) {
      if (aux_final_[i] || aux_layer_[i] != l) continue;
      check(cudaMemcpyAsync(aux_[static_cast<std::size_t>(i)], a.x,
                            static_cast<std::size_t>(hidden_) * sizeof(float), cudaMemcpyDeviceToDevice,
                            stream_[span]),
            "aux capture");
      if (i % 2 == 0) capture_tap(i / 2, span, a.x, 1);
    }
  }

  span = hop_to(0, span);
  Acts& a = acts_[0];
  check(cudaSetDevice(dev_[0]), "cudaSetDevice");
  check(rms_norm(a.x, final_norm_, a.h, hidden_, EPS, stream_[0]), "final norm");
  oblinfer::kernels::quant::Nvfp4GemvArgs args;
  args.w = static_cast<const std::uint8_t*>(head_.w);
  args.scales = static_cast<const std::uint8_t*>(head_.scales);
  args.scale = head_.scale;
  args.x = a.h;
  args.y = a.logits;
  args.rows = VOCAB;
  args.cols = hidden_;
  check(oblinfer::kernels::quant::nvfp4_gemv(args, stream_[0]), "lm_head gemv");

  logits->resize(static_cast<std::size_t>(VOCAB));
  check(cudaMemcpyAsync(logits->data(), a.logits, static_cast<std::size_t>(VOCAB) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_[0]), "logits copy");
  check(cudaStreamSynchronize(stream_[0]), "logits sync");
  if (std::getenv("NEMOTRON_H_DUMP_LAYERS") != nullptr) {
    const std::vector<float>& l = *logits;
    float nh[3] = {0, 0, 0}, nt[3] = {0, 0, 0};
    check(cudaMemcpy(nh, a.h, 3 * sizeof(float), cudaMemcpyDeviceToHost), "dump fnorm");
    check(cudaMemcpy(nt, a.h + hidden_ - 3, 3 * sizeof(float), cudaMemcpyDeviceToHost), "dump fnorm");
    std::printf("FNORM pos=%lld %9.5f %9.5f %9.5f | %9.5f %9.5f %9.5f\n", static_cast<long long>(pos), nh[0], nh[1],
                nh[2], nt[0], nt[1], nt[2]);
    std::printf("LOGITS %9.5f %9.5f %9.5f | %9.5f %9.5f %9.5f\n", l[0], l[1], l[2], l[VOCAB - 3], l[VOCAB - 2],
                l[VOCAB - 1]);
    std::vector<float> copy = l;
    std::printf("TOP5");
    for (int i = 0; i < 5; ++i) {
      const auto at = std::max_element(copy.begin(), copy.end());
      std::printf(" %d(%.3f)", static_cast<int>(at - copy.begin()), *at);
      *at = -1e30f;
    }
    std::printf("\n");
  }
}

void NemotronDecoder::prefill_chunk(const int32_t* ids, int64_t pos0, int n, cudaStream_t) {
  if (ids == nullptr || n <= 0) throw std::runtime_error("nemotron_h prefill: empty chunk");
  if (pos0 < 0 || pos0 + n > cfg_.max_pos)
    throw std::runtime_error("nemotron_h prefill: position range outside config ceiling");
  ensure_aux_rows(n);

  using Batch = PrefillBatch;
  ensure_prefill_rows(n);
  const std::size_t rows = static_cast<std::size_t>(n);
  Batch b[2]{prefill_[0], prefill_[1]};

  check(cudaSetDevice(dev_[0]), "cudaSetDevice");
  // NEMOTRON_H_CHUNK_TIME=1 attributes a chunk's wall time to its stages. Every segment is synchronised, so the
  // number is attribution, not throughput: the two spans stop overlapping. Never leave it on for a timed row.
  const bool time_stages = std::getenv("NEMOTRON_H_CHUNK_TIME") != nullptr;
  struct StageMs {
    double embed = 0, hop = 0, norm = 0, mamba = 0, moe = 0, attn = 0, resid = 0;
  };
  StageMs stage;
  const auto mark = [] { return std::chrono::steady_clock::now(); };
  const auto lap = [&](double& acc, std::chrono::steady_clock::time_point t0, cudaStream_t s) {
    if (!time_stages) return;
    check(cudaStreamSynchronize(s), "stage timer sync");
    acc += std::chrono::duration<double, std::milli>(mark() - t0).count();
  };
  auto t0 = mark();
  for (int t = 0; t < n; ++t)
    check(oblinfer::kernels::dense::embedding_row(embed_, ids[t], b[0].x + static_cast<std::size_t>(t) * hidden_,
                                                hidden_, stream_[0]),
          "embedding");
  lap(stage.embed, t0, stream_[0]);

  int span = 0;
  for (int l = 0; l < cfg_.layers; ++l) {
    Layer& layer = layers_[static_cast<std::size_t>(l)];
    t0 = mark();
    span = hop_to(layer.span, span, b[layer.span].x, b[span].x, n);
    lap(stage.hop, t0, stream_[span]);
    Acts& a = acts_[static_cast<std::size_t>(span)];  // stream/ones only; rows live in b[span]
    check(cudaSetDevice(dev_[span]), "cudaSetDevice");
    t0 = mark();
    for (int t = 0; t < n; ++t)
      check(rms_norm(b[span].x + static_cast<std::size_t>(t) * hidden_, layer.norm,
                     b[span].h + static_cast<std::size_t>(t) * hidden_, hidden_, EPS, stream_[span]),
            "layer norm");
    lap(stage.norm, t0, stream_[span]);

    const LayerKind kind = kind_of(cfg_.shape, l);
    double& kind_ms = kind == LayerKind::Mamba ? stage.mamba : (kind == LayerKind::Moe ? stage.moe : stage.attn);
    t0 = mark();
    switch (kind) {
      case LayerKind::Mamba: {
        kernels::MambaCommon common;
        common.input = b[span].h;
        common.in_proj = layer.in_proj;
        common.in_scale = layer.in_scale;
        common.a_log = layer.a_log;
        common.dt_bias = layer.dt_bias;
        common.d = layer.d;
        common.conv_w = layer.conv_w;
        common.conv_b = layer.conv_b;
        common.norm_w = layer.norm_w;
        common.out_proj = layer.out_proj;
        common.out_scale = layer.out_scale;
        common.state = layer.state;
        common.shape = layer.mamba;
        common.batch = n;
        kernels::MambaPrefillArgs args = kernels::prefill_args(common);
        args.tokens_in = b[span].h;
        args.out = b[span].out;
        args.tokens = n;
        args.chunk = n;
        kernels::mamba_prefill(args, stream_[span]);
        break;
      }
      case LayerKind::Moe: {
        kernels::route_moe(layer.gate, layer.bias, b[span].h, n, hidden_, layer.moe, b[span].ids, b[span].weights,
                           stream_[span], b[span].route_scores);
        kernels::MoeStepArgs args;
        args.x = b[span].h;
        args.up = layer.up;
        args.down = layer.down;
        args.shared_up = layer.shared_up;
        args.shared_down = layer.shared_down;
        args.expert_up_scale = layer.expert_up_scale.data();
        args.expert_down_scale = layer.expert_down_scale.data();
        args.ids = b[span].ids;
        args.weights = b[span].weights;
        args.tokens = n;
        args.hidden = hidden_;
        args.cfg = layer.moe;
        args.out = b[span].out;
        args.scratch_up = acts_[span].moe_up;
        args.scratch_act = acts_[span].moe_act;
        args.scratch_down = acts_[span].moe_down;
        kernels::moe_step(args, stream_[span]);
        break;
      }
      case LayerKind::Attention: {
        for (int t = 0; t < n; ++t) {
          const std::size_t row = static_cast<std::size_t>(t);
          check(gemv_bf16(layer.q_w, b[span].h + row * hidden_, b[span].q + row * Q_DIM, Q_DIM, hidden_,
                          stream_[span]), "q gemv");
          check(gemv_bf16(layer.k_w, b[span].h + row * hidden_, b[span].k + row * KV_DIM, KV_DIM, hidden_,
                          stream_[span]), "k gemv");
          check(gemv_bf16(layer.v_w, b[span].h + row * hidden_, b[span].v + row * KV_DIM, KV_DIM, hidden_,
                          stream_[span]), "v gemv");
        }
        kernels::AttnPrefillArgs args;
        args.q = b[span].q;
        args.k_new = b[span].k;
        args.v_new = b[span].v;
        args.k_cache = layer.kv_k;
        args.v_cache = layer.kv_v;
        args.k_scale = layer.k_scale;
        args.v_scale = layer.v_scale;
        args.out = b[span].attn;
        args.pos0 = pos0;
        args.n = n;
        args.pos_begin = 0;
        args.cache_rows = cfg_.max_pos;
        args.max_pos = cfg_.max_pos;
        args.heads = heads_;
        args.kv_heads = KV_HEADS;
        args.head_dim = HEAD_DIM;
        if (!kernels::prefill_attn(args, stream_[span]))
          throw std::runtime_error("nemotron_h prefill: attention cache band overrun at " + std::to_string(pos0));
        for (int t = 0; t < n; ++t) {
          const std::size_t row = static_cast<std::size_t>(t);
          check(gemv_bf16(layer.o_w, b[span].attn + row * Q_DIM, b[span].out + row * hidden_, hidden_, Q_DIM,
                          stream_[span]), "o gemv");
        }
        break;
      }
    }
    lap(kind_ms, t0, stream_[span]);
    t0 = mark();
    add_into(span, b[span].x, b[span].out, static_cast<int>(rows * hidden_));
    // TEMP diagnostic, mirrors the step path's NEMOTRON_H_DUMP_LAYERS: only the chunk's last row is comparable to
    // a step() call, and that is the row the whole comparison ends on.
    if (std::getenv("NEMOTRON_H_DUMP_LAYERS") != nullptr) {
      float bh[3] = {0, 0, 0}, bt[3] = {0, 0, 0}, head[3] = {0, 0, 0}, tail[3] = {0, 0, 0};
      const std::size_t last = (rows - 1) * hidden_;
      check(cudaMemcpy(bh, b[span].out + last, 3 * sizeof(float), cudaMemcpyDeviceToHost), "dump branch");
      check(cudaMemcpy(bt, b[span].out + last + hidden_ - 3, 3 * sizeof(float), cudaMemcpyDeviceToHost),
            "dump branch");
      check(cudaMemcpy(head, b[span].x + last, 3 * sizeof(float), cudaMemcpyDeviceToHost), "dump head");
      check(cudaMemcpy(tail, b[span].x + last + hidden_ - 3, 3 * sizeof(float), cudaMemcpyDeviceToHost),
            "dump tail");
      std::printf("PREBRANCH pos=%lld l=%d %9.5f %9.5f %9.5f | %9.5f %9.5f %9.5f\n",
                  static_cast<long long>(pos0 + n - 1), l, bh[0], bh[1], bh[2], bt[0], bt[1], bt[2]);
      std::printf("PRELAYER pos=%lld l=%d %9.5f %9.5f %9.5f | %9.5f %9.5f %9.5f\n",
                  static_cast<long long>(pos0 + n - 1), l, head[0], head[1], head[2], tail[0], tail[1], tail[2]);
    }
    for (int i = 0; i < 12; ++i) {
      if (aux_layer_[i] != l) continue;
      check(cudaMemcpyAsync(aux_[static_cast<std::size_t>(i)], b[span].x + (rows - 1) * hidden_,
                            static_cast<std::size_t>(hidden_) * sizeof(float), cudaMemcpyDeviceToDevice,
                            stream_[span]), "aux capture");
      if (i % 2 == 0) capture_tap(i / 2, span, b[span].x, rows);
    }
    lap(stage.resid, t0, stream_[span]);
    (void)a;
  }

  if (time_stages) {
    std::fprintf(stderr,
                 "nemotron_h chunk n=%d pos=%lld ms: embed %.2f hop %.2f norm %.2f mamba %.2f moe %.2f attn "
                 "%.2f resid %.2f\n",
                 n, static_cast<long long>(pos0), stage.embed, stage.hop, stage.norm, stage.mamba, stage.moe,
                 stage.attn, stage.resid);
  }
}

}  // namespace oblinfer::arch::nemotron_h
