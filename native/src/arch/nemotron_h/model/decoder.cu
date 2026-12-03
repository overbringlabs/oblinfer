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
  for (const MoeBlockConfig& m : cfg_.moe) max_topk_ = std::max(max_topk_, m.top_k);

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
    std::vector<float> ones(static_cast<std::size_t>(HEAD_DIM), 1.0f);
    ones_[span] = static_cast<float*>(alloc(span, ones.size() * sizeof(float)));
    check(cudaMemcpy(ones_[span], ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice), "ones copy");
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
  check(oblinfer::kernels::dense::embedding_row(embed_, token, acts_[0].x, hidden_, stream_[0]), "embedding");

  int span = 0;
  for (int l = 0; l < cfg_.layers; ++l) {
    Layer& layer = layers_[static_cast<std::size_t>(l)];
    span = hop_to(layer.span, span);
    Acts& a = acts_[static_cast<std::size_t>(span)];
    check(cudaSetDevice(dev_[span]), "cudaSetDevice");
    check(rms_norm(a.x, layer.norm, a.h, hidden_, EPS, stream_[span]), "layer norm");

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
        kernels::route_moe(layer.gate, layer.bias, a.h, 1, hidden_, layer.moe, a.ids, a.weights, stream_[span]);
        kernels::MoeStepArgs args;
        args.x = a.h;
        args.up = layer.up;
        args.down = layer.down;
        args.shared_up = layer.shared_up;
        args.shared_down = layer.shared_down;
        args.ids = a.ids;
        args.weights = a.weights;
        args.tokens = 1;
        args.hidden = hidden_;
        args.cfg = layer.moe;
        args.out = a.out;
        kernels::moe_step(args, stream_[span]);
        break;
      }
      case LayerKind::Attention: {
        check(gemv_bf16(layer.q_w, a.h, a.q, Q_DIM, hidden_, stream_[span]), "q gemv");
        check(gemv_bf16(layer.k_w, a.h, a.k, KV_DIM, hidden_, stream_[span]), "k gemv");
        check(gemv_bf16(layer.v_w, a.h, a.v, KV_DIM, hidden_, stream_[span]), "v gemv");
        kernels::RopeNormArgs rope;
        rope.q = a.q;
        rope.k = a.k;
        rope.q_weight = ones_[span];
        rope.k_weight = ones_[span];
        rope.heads = heads_;
        rope.kv_heads = KV_HEADS;
        rope.head_dim = HEAD_DIM;
        rope.pos = pos;
        kernels::rope_norm(rope, stream_[span]);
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
        if (!kernels::decode_attn(attn, stream_[span]))
          throw std::runtime_error("nemotron_h decode: attention cache band overrun at " + std::to_string(pos));
        check(gemv_bf16(layer.o_w, a.attn, a.out, hidden_, Q_DIM, stream_[span]), "o gemv");
        break;
      }
    }
    add_into(span, a.x, a.out, hidden_);
    for (int i = 0; i < 12; ++i) {
      if (aux_final_[i] || aux_layer_[i] != l) continue;
      check(cudaMemcpyAsync(aux_[static_cast<std::size_t>(i)], a.x,
                            static_cast<std::size_t>(hidden_) * sizeof(float), cudaMemcpyDeviceToDevice,
                            stream_[span]),
            "aux capture");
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
}

void NemotronDecoder::prefill_chunk(const int32_t* ids, int64_t pos0, int n, cudaStream_t) {
  if (ids == nullptr || n <= 0) throw std::runtime_error("nemotron_h prefill: empty chunk");
  if (pos0 < 0 || pos0 + n > cfg_.max_pos)
    throw std::runtime_error("nemotron_h prefill: position range outside config ceiling");

  struct Batch {
    float* x = nullptr;
    float* h = nullptr;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* attn = nullptr;
    float* out = nullptr;
    int* ids = nullptr;
    float* weights = nullptr;
  };
  Batch b[2]{};
  std::vector<void*> scratch[2];
  const auto alloc = [&](int span, std::size_t bytes) -> void* {
    check(cudaSetDevice(dev_[span]), "cudaSetDevice");
    void* p = nullptr;
    check(cudaMalloc(&p, bytes), "prefill scratch alloc");
    scratch[static_cast<std::size_t>(span)].push_back(p);
    return p;
  };
  const std::size_t rows = static_cast<std::size_t>(n);
  for (int span = 0; span < 2; ++span) {
    b[span].x = static_cast<float*>(alloc(span, rows * hidden_ * sizeof(float)));
    b[span].h = static_cast<float*>(alloc(span, rows * hidden_ * sizeof(float)));
    b[span].q = static_cast<float*>(alloc(span, rows * Q_DIM * sizeof(float)));
    b[span].k = static_cast<float*>(alloc(span, rows * KV_DIM * sizeof(float)));
    b[span].v = static_cast<float*>(alloc(span, rows * KV_DIM * sizeof(float)));
    b[span].attn = static_cast<float*>(alloc(span, rows * Q_DIM * sizeof(float)));
    b[span].out = static_cast<float*>(alloc(span, rows * hidden_ * sizeof(float)));
    b[span].ids = static_cast<int*>(alloc(span, rows * max_topk_ * sizeof(int)));
    b[span].weights = static_cast<float*>(alloc(span, rows * max_topk_ * sizeof(float)));
  }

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
                           stream_[span]);
        kernels::MoeStepArgs args;
        args.x = b[span].h;
        args.up = layer.up;
        args.down = layer.down;
        args.shared_up = layer.shared_up;
        args.shared_down = layer.shared_down;
        args.ids = b[span].ids;
        args.weights = b[span].weights;
        args.tokens = n;
        args.hidden = hidden_;
        args.cfg = layer.moe;
        args.out = b[span].out;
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
          kernels::RopeNormArgs rope;
          rope.q = b[span].q + row * Q_DIM;
          rope.k = b[span].k + row * KV_DIM;
          rope.q_weight = ones_[span];
          rope.k_weight = ones_[span];
          rope.heads = heads_;
          rope.kv_heads = KV_HEADS;
          rope.head_dim = HEAD_DIM;
          rope.pos = pos0 + t;
          kernels::rope_norm(rope, stream_[span]);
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
    for (int i = 0; i < 12; ++i) {
      if (aux_layer_[i] != l) continue;
      check(cudaMemcpyAsync(aux_[static_cast<std::size_t>(i)], b[span].x + (rows - 1) * hidden_,
                            static_cast<std::size_t>(hidden_) * sizeof(float), cudaMemcpyDeviceToDevice,
                            stream_[span]), "aux capture");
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

  for (int span = 0; span < 2; ++span) {
    check(cudaSetDevice(dev_[span]), "cudaSetDevice");
    for (void* p : scratch[static_cast<std::size_t>(span)]) check(cudaFree(p), "prefill scratch free");
  }
}

}  // namespace oblinfer::arch::nemotron_h
