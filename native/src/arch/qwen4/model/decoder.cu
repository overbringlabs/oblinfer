// The Qwen4-35B-A3B eager decode step (PR-5c-i: correctness path). One token per call, legacy stream
// on span 0, the peer card driven synchronously around the MoE hop, greedy host argmax. The kernel
// surface is the pack's own (kernels/qsa, kernels/gr, kernels/ple) plus the shared GDN/dense kernels
// and qwen35moe's router/fused-MoE/split-rope kernels - the expert dialect and the trunk geometry are
// identical between the two packs, so those TUs link as-is (the nemotron pack's dflash link is the
// precedent). See decoder.h for the flow and the gamma provenance rule (L-20261207-01).
#include "arch/qwen4/model/decoder.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "arch/qwen35moe/kernels/attn/rope_norm.h"
#include "arch/qwen35moe/kernels/moe/fused_experts.h"
#include "arch/qwen35moe/kernels/moe/moe_apply.h"
#include "arch/qwen4/kernels/moe/router.h"
#include "arch/qwen4/kernels/ple/ple.h"
#include "arch/qwen4/kernels/qsa/qsa.h"
#include "kernels/dense/dense_ops.h"
#include "kernels/gdn/conv.h"
#include "kernels/gdn/gates.h"
#include "kernels/gdn/gdn.h"
#include "kernels/quant/gemv.h"

namespace oblinfer::arch::qwen4 {
namespace {

namespace xattn = oblinfer::arch::qwen35moe::kernels;   // rope/split, router, fused MoE, axpy
namespace gdn = oblinfer::kernels::gdn;
namespace dense = oblinfer::kernels::dense;
namespace quant = oblinfer::kernels::quant;
namespace ple_k = oblinfer::arch::qwen4::kernels;

constexpr const char* kLayer = "model.language_model.layers.";
constexpr const char* kPle = "model.language_model.layers.1.ple.";

void check(cudaError_t err, const char* what) {
  if (err == cudaSuccess) return;
  throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

float bf16f(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

// ------------------------------------------------------------------ inline kernels

// The GR stack starts as the embedding broadcast to the hc streams (modeling: embed.repeat(1,1,hc)).
// The token is read from device memory (PR-5c-ii) so a captured graph node does not bake the row pointer.
__global__ void embed_to_stack_kernel(const __nv_bfloat16* __restrict__ table,
                                      const int* __restrict__ token_dev, float* __restrict__ s) {
  const __nv_bfloat16* row = table + std::size_t(token_dev[0]) * HIDDEN;
  for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
    const float v = __bfloat162float(row[i]);
#pragma unroll
    for (int c = 0; c < HC_COUNT; ++c) s[c * HIDDEN + i] = v;
  }
}

// PR-5c-ii step_batch increment 2: the batched embedding. One block per verify row; each block broadcasts its
// token's embedding row into the HC streams of s_all[row]. Replaces n single-token embed launches with one
// grid-n launch. Same per-row layout as embed_to_stack_kernel, so a row matches the serial stack exactly.
__global__ void embed_to_stack_batch_kernel(const __nv_bfloat16* __restrict__ table,
                                            const int* __restrict__ ids, float* __restrict__ s_all) {
  float* dst = s_all + std::size_t(blockIdx.x) * (HC_COUNT * HIDDEN);
  const __nv_bfloat16* emb = table + std::size_t(ids[blockIdx.x]) * HIDDEN;
  for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
    const float v = __bfloat162float(emb[i]);
#pragma unroll
    for (int c = 0; c < HC_COUNT; ++c) dst[c * HIDDEN + i] = v;
  }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    out[i] = __float2bfloat16_rn(in[i]);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    out[i] = __bfloat162float(in[i]);
}

// One token's K and V rows into the two BF16 cache slabs. Takes the row BASE and the position so the captured
// graph node holds `pos` as a plain scalar field the replay rewrites (PR-5c-ii position patching), instead of a
// row pointer baked from the capture-time position. The row address is computed on-device.
struct AppendKvArgs {
  const float* __restrict__ k;
  const float* __restrict__ v;
  __nv_bfloat16* __restrict__ k_base;
  __nv_bfloat16* __restrict__ v_base;
  int pos;
  int kv_dim;
};
__global__ void append_kv_kernel(AppendKvArgs a) {
  __nv_bfloat16* k_row = a.k_base + std::size_t(a.pos) * a.kv_dim;
  __nv_bfloat16* v_row = a.v_base + std::size_t(a.pos) * a.kv_dim;
  for (int i = threadIdx.x; i < a.kv_dim; i += blockDim.x) {
    k_row[i] = __float2bfloat16_rn(a.k[i]);
    v_row[i] = __float2bfloat16_rn(a.v[i]);
  }
}

struct AppendIdxkArgs {
  const float* __restrict__ raw;
  __nv_bfloat16* __restrict__ base;
  int pos;
  int dim;
};
__global__ void append_idxk_kernel(AppendIdxkArgs a) {
  __nv_bfloat16* row = a.base + std::size_t(a.pos) * a.dim;
  for (int i = threadIdx.x; i < a.dim; i += blockDim.x)
    row[i] = __float2bfloat16_rn(a.raw[i]);
}

__global__ void silu_mul_kernel(float* __restrict__ gate_out, const float* __restrict__ up_out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const float g = gate_out[i];
    gate_out[i] = g / (1.0f + expf(-g)) * up_out[i];
  }
}

// The shared-expert gate folded on the device (PR-5c-ii: removes the host scalar read, a capture blocker).
// w = 1/(1+exp(-gs)) with a DOUBLE exp rounded to float - matching glibc's correctly-rounded std::exp(float)
// bit-for-bit, so the fold does not perturb the result (the seq-hash proves it). moe_out_ += w*shared_out_.
__global__ void shared_merge_kernel(float* __restrict__ moe_out, const float* __restrict__ shared_out,
                                    const float* __restrict__ gate_scalar) {
  const float w = 1.0f / (1.0f + (float)exp(-(double)gate_scalar[0]));
  for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) moe_out[i] += w * shared_out[i];
}

}  // namespace

namespace {
// The fused-table layout is qwen35moe's kernel ABI (same NVFP4 expert dialect).
using FusedLayer = xattn::FusedExpertLayer;
}  // namespace

struct Decoder::Exchange {
  float x[HIDDEN];
  int ids[ple_k::ROUTER_TOP_K];
  float weights[ple_k::ROUTER_TOP_K];
  float y[HIDDEN];
};

Decoder::Decoder() = default;

Decoder::~Decoder() {
  if (s1_) cudaStreamDestroy(s1_);
  // Hop events: destroy each in the device context it was created in (ev_x_ on span 0, ev_y_ on span 1).
  cudaSetDevice(dev0_);
  for (int i = 0; i < 2; ++i) if (ev_x_[i]) cudaEventDestroy(ev_x_[i]);
  if (dev1_ != dev0_) {
    cudaSetDevice(dev1_);
    for (int i = 0; i < 2; ++i) if (ev_y_[i]) cudaEventDestroy(ev_y_[i]);
    cudaSetDevice(dev0_);
  }
  if (pinned_) cudaFreeHost(pinned_);
  if (ple_staging_host_) cudaFreeHost(ple_staging_host_);
  for (auto& [key, p] : f32_) {
    (void)key;
    if (p) cudaFree(p);
  }
  for (int d = 0; d < 2; ++d) {
    if (fused_host_[d]) delete static_cast<std::vector<FusedLayer>*>(fused_host_[d]);
  }
  // alloc_dev_ pairs are (device, ptr); switch per entry so frees land on the owning card.
  for (auto& [dev, p] : alloc_dev_) {
    if (!p) continue;
    cudaSetDevice(dev);
    cudaFree(p);
  }
}

void* Decoder::ptr(const std::string& name) const {
  const auto it = placed_.find(name);
  if (it == placed_.end()) throw std::runtime_error("tensor not placed: " + name);
  const PlacedTensor& p = *it->second;
  return static_cast<std::byte*>(arena_->spans[std::size_t(p.span)].device) + p.offset;
}

float Decoder::scalar(const std::string& name, float fallback) const {
  const auto it = scalars_.find(name);
  return it == scalars_.end() ? fallback : it->second;
}

const float* Decoder::f32(const std::string& name, bool plus_one) {
  const std::string key = plus_one ? name + "#1" : name;
  const auto hit = f32_.find(key);
  if (hit != f32_.end()) return hit->second;
  const auto it = placed_.find(name);
  if (it == placed_.end()) throw std::runtime_error("tensor not placed: " + name);
  const PlacedTensor& p = *it->second;
  const std::size_t count = p.bytes / 2;  // bf16 source
  std::vector<__nv_bfloat16> staging(count);
  check(cudaSetDevice(arena_->spans[std::size_t(p.span)].cuda_device), "f32 device");
  check(cudaMemcpy(staging.data(), ptr(name), p.bytes, cudaMemcpyDeviceToHost), "bf16 read");
  std::vector<float> fp32(count);
  for (std::size_t i = 0; i < count; ++i) fp32[i] = bf16f(staging[i]) + (plus_one ? 1.0f : 0.0f);
  float* device = nullptr;
  check(cudaMalloc(&device, count * 4), "f32 view alloc");
  alloc_dev_.emplace_back(arena_->spans[std::size_t(p.span)].cuda_device, device);
  check(cudaMemcpy(device, fp32.data(), count * 4, cudaMemcpyHostToDevice), "f32 write");
  f32_[key] = device;
  return device;
}

bool Decoder::init(const TextArena& arena, int max_pos, std::string* error) {
  try {
    arena_ = &arena;
    if (arena.mode != PlacementMode::ExpertParallel) {
      if (error) *error = "the eager decoder steps the expert-parallel arena only (PR-5c)";
      return false;
    }
    max_pos_ = max_pos;
    dev0_ = arena.spans[0].cuda_device;
    dev1_ = arena.spans.size() > 1 ? arena.spans[1].cuda_device : dev0_;
    experts_on_first_ = arena.experts_on_first;
    ple_ = arena.ple.get();
    check(cudaSetDevice(dev0_), "set device 0");

    for (const PlacedTensor& p : arena.placed) {
      const auto hit = placed_.find(p.name);
      if (hit == placed_.end() || (hit->second->bytes == 0 && p.bytes != 0)) placed_[p.name] = &p;
    }
    // 4-byte F32 scale artifacts become host scalars (per-expert weight_scale_2 / input_scale).
    for (const PlacedTensor& p : arena.placed) {
      if (p.bytes != 4 || placed_.at(p.name) != &p) continue;
      const std::string& n = p.name;
      if (n.ends_with(".weight_scale_2") || n.ends_with(".input_scale")) {
        float value = 0.0f;
        check(cudaSetDevice(arena.spans[std::size_t(p.span)].cuda_device), "scale device");
        check(cudaMemcpy(&value, ptr(n), 4, cudaMemcpyDeviceToHost), "scale read");
        scalars_[n] = value;
      }
    }
    check(cudaSetDevice(dev0_), "set device 0");

    auto alloc_at = [this](std::size_t bytes) {
      void* p = nullptr;
      check(cudaMalloc(&p, std::max<std::size_t>(bytes, 1)), "alloc");
      int dev = -1;
      check(cudaGetDevice(&dev), "alloc device");
      alloc_dev_.emplace_back(dev, p);
      return p;
    };

    s_ = static_cast<float*>(alloc_at(HC_COUNT * HIDDEN * 4));
    h_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    h2_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    y_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    inject_ = static_cast<float*>(alloc_at(HC_COUNT * 4));

    // GDN
    qkv_ = static_cast<float*>(alloc_at(LIN_CONV_DIM * 4));
    qkv2_ = static_cast<float*>(alloc_at(LIN_CONV_DIM * 4));
    z_ = static_cast<float*>(alloc_at(LIN_VALUE_DIM_TOT * 4));
    a_ = static_cast<float*>(alloc_at(LIN_VALUE_HEADS * 4));
    b_ = static_cast<float*>(alloc_at(LIN_VALUE_HEADS * 4));
    beta_ = static_cast<float*>(alloc_at(LIN_VALUE_HEADS * 4));
    g_ = static_cast<float*>(alloc_at(LIN_VALUE_HEADS * 4));
    gout_ = static_cast<float*>(alloc_at(LIN_VALUE_DIM_TOT * 4));
    gdn_state_ = static_cast<float*>(
        alloc_at(std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4));
    conv_state_ = static_cast<float*>(
        alloc_at(std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4));
    check(cudaMemset(gdn_state_, 0,
                     std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4),
          "gdn state zero");
    check(cudaMemset(conv_state_, 0, std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4),
          "gdn conv zero");

    // full attention
    qgate_ = static_cast<float*>(alloc_at(Q_PROJ_ROWS * 4));
    q_attn_ = static_cast<float*>(alloc_at(Q_DIM * 4));
    gate_attn_ = static_cast<float*>(alloc_at(Q_DIM * 4));
    k_ = static_cast<float*>(alloc_at(KV_DIM * 4));
    v_ = static_cast<float*>(alloc_at(KV_DIM * 4));
    attn_out_ = static_cast<float*>(alloc_at(Q_DIM * 4));
    idxqk_ = static_cast<float*>(alloc_at((INDEXER_N_HEADS * INDEXER_HEAD_DIM + INDEXER_HEAD_DIM) * 4));
    k_cache_ = static_cast<__nv_bfloat16*>(
        alloc_at(std::size_t(NUM_FULL_LAYERS) * max_pos * KV_DIM * 2));
    v_cache_ = static_cast<__nv_bfloat16*>(
        alloc_at(std::size_t(NUM_FULL_LAYERS) * max_pos * KV_DIM * 2));
    idx_cache_ = static_cast<__nv_bfloat16*>(
        alloc_at(std::size_t(NUM_FULL_LAYERS) * max_pos * INDEXER_HEAD_DIM * 2));
    scores_ = static_cast<float*>(alloc_at(std::size_t(NUM_FULL_LAYERS) * (max_pos / 4) * 4));
    sel_ = static_cast<int*>(alloc_at(std::size_t(NUM_FULL_LAYERS) * ple_k::IDX_TOPK_BLOCKS * sizeof(int)));
    n_sel_ = static_cast<int*>(alloc_at(NUM_FULL_LAYERS * sizeof(int)));
    check(cudaMemset(n_sel_, 0, NUM_FULL_LAYERS * sizeof(int)), "n_sel zero");

    // PLE host path
    check(cudaHostAlloc(&ple_staging_host_, PLE_EMBED_DIM, cudaHostAllocDefault), "ple staging host");
    ple_staging_dev_ = static_cast<std::uint8_t*>(alloc_at(PLE_EMBED_DIM));
    ple_e_ = static_cast<__nv_bfloat16*>(alloc_at(PLE_EMBED_DIM * 2));
    ple_e32_ = static_cast<float*>(alloc_at(PLE_EMBED_DIM * 4));
    ple_k32_ = static_cast<float*>(alloc_at(ple_k::PLE_STREAM_HIDDEN * 4));
    ple_v32_ = static_cast<float*>(alloc_at(PLE_EMBED_DIM * 4));
    ple_k_ = static_cast<__nv_bfloat16*>(alloc_at(ple_k::PLE_STREAM_HIDDEN * 2));
    ple_v_ = static_cast<__nv_bfloat16*>(alloc_at(PLE_EMBED_DIM * 2));
    ple_conv_state_ = static_cast<__nv_bfloat16*>(
        alloc_at(std::size_t(ple_k::PLE_CONV_STATE) * ple_k::PLE_STREAM_HIDDEN * 2));
    ple_c_record_ = static_cast<__nv_bfloat16*>(
        alloc_at(std::size_t(ple_k::PLE_MAX_STEP_TOKENS) * ple_k::PLE_STREAM_HIDDEN * 2));
    check(cudaMemset(ple_conv_state_, 0, std::size_t(ple_k::PLE_CONV_STATE) * ple_k::PLE_STREAM_HIDDEN * 2),
          "ple conv zero");
    ple_ws_bytes_ = ple_k::ple_mix_workspace_bytes(1);
    ple_ws_ = static_cast<float*>(alloc_at(ple_ws_bytes_ + 16));

    // MoE
    moe_out_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    shared_out_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    shared_h_ = static_cast<float*>(alloc_at(SHARED_INTER * 4));
    shared_up_ = static_cast<float*>(alloc_at(SHARED_INTER * 4));
    router_logits_ = static_cast<float*>(alloc_at(ple_k::ROUTER_EXPERTS * 4));
    ids_dev_ = static_cast<int*>(alloc_at(ple_k::ROUTER_TOP_K * sizeof(int)));
    weights_dev_ = static_cast<float*>(alloc_at(ple_k::ROUTER_TOP_K * 4));
    gate_scalar_ = static_cast<float*>(alloc_at(4));
    logits_dev_ = static_cast<float*>(alloc_at(std::size_t(VOCAB) * 4));
    argmax_dev_ = static_cast<int*>(alloc_at(sizeof(int)));
    token_dev_ = static_cast<int*>(alloc_at(sizeof(int)));
    // PR-5c-ii step_batch: the multi-row head_in (row stride HIDDEN=2048, exactly the contiguous layout
    // lm_head_ids requires) collected across the verify block, and the batched argmax ids. Sized for a full
    // block (kVerifyMax=8); a wider verify loops two blocks. alloc_dev_ frees both on span 0.
    head_in_all_ = static_cast<float*>(alloc_at(std::size_t(kVerifyMax) * HIDDEN * 4));
    next_ids_dev_ = static_cast<int*>(alloc_at(std::size_t(kVerifyMax) * sizeof(int)));
    // PR-5c-ii step_batch increment 2: the multi-row activation buffers. Row-major [kVerifyMax, width]; the
    // batched GEMVs read them whole, the causal/GR/expert kernels take a row slice (pointer = base + i*width).
    // Sized once for a full block; alloc_dev_ frees them on span 0.
    {
      auto rows = [&](std::size_t width) {
        return static_cast<float*>(alloc_at(std::size_t(kVerifyMax) * width * 4));
      };
      ba_.in_ids = static_cast<int*>(alloc_at(std::size_t(kVerifyMax) * sizeof(int)));
      ba_.s = rows(HC_COUNT * HIDDEN);
      ba_.h = rows(HIDDEN);
      ba_.h2 = rows(HIDDEN);
      ba_.y = rows(HIDDEN);
      ba_.inject = rows(HC_COUNT);
      ba_.moe = rows(HIDDEN);
      ba_.shared = rows(HIDDEN);
      ba_.shared_h = rows(SHARED_INTER);
      ba_.shared_up = rows(SHARED_INTER);
      ba_.router_logits = rows(ple_k::ROUTER_EXPERTS);
      ba_.router_weights = rows(ple_k::ROUTER_TOP_K);
      ba_.router_ids = static_cast<int*>(alloc_at(std::size_t(kVerifyMax) * ple_k::ROUTER_TOP_K * sizeof(int)));
      ba_.qkv = rows(LIN_CONV_DIM);
      ba_.qkv2 = rows(LIN_CONV_DIM);
      ba_.z = rows(LIN_VALUE_DIM_TOT);
      ba_.a = rows(LIN_VALUE_HEADS);
      ba_.b = rows(LIN_VALUE_HEADS);
      ba_.beta = rows(LIN_VALUE_HEADS);
      ba_.g = rows(LIN_VALUE_HEADS);
      ba_.gout = rows(LIN_VALUE_DIM_TOT);
      ba_.qgate = rows(Q_PROJ_ROWS);
      ba_.q_attn = rows(Q_DIM);
      ba_.gate_attn = rows(Q_DIM);
      ba_.attn_out = rows(Q_DIM);
      ba_.k = rows(KV_DIM);
      ba_.v = rows(KV_DIM);
    }
    logits_host_.resize(VOCAB);

    // Fused expert tables, one per span, entry [l * EXPERTS + e]; a foreign expert has stride 0 and
    // the kernel skips it - both cards run the same ids and each contributes its own experts.
    for (int d = 0; d < 2; ++d) {
      fused_host_[d] = new std::vector<FusedLayer>(std::size_t(LAYERS) * EXPERTS);
    }
    for (int l = 0; l < LAYERS; ++l) {
      const LayerPlan& lp = arena.plan.layers[std::size_t(l)];
      if (!lp.has_experts) throw std::runtime_error("layer " + std::to_string(l) + " has no expert block");
      int off[3][4] = {};
      for (const TensorSlot& slot : lp.experts.slots) {
        const int proj = slot.projection == Projection::GateProj ? 0
                         : slot.projection == Projection::UpProj ? 1 : 2;
        const int art = slot.artifact == Artifact::Weight          ? 0
                        : slot.artifact == Artifact::WeightScale   ? 1
                        : slot.artifact == Artifact::WeightScale2  ? 2
                                                                   : 3;
        off[proj][art] = int(slot.offset);
      }
      const int stride = int(lp.experts.stride);
      for (int e = 0; e < EXPERTS; ++e) {
        const std::string ebase = kLayer + std::to_string(l) + ".mlp.experts." + std::to_string(e) + ".";
        const int span = placed_.at(ebase + "gate_proj.weight")->span;
        const float gate2 = scalar(ebase + "gate_proj.weight_scale_2", 1.0f);
        const float up2 = scalar(ebase + "up_proj.weight_scale_2", 1.0f);
        const float down2 = scalar(ebase + "down_proj.weight_scale_2", 1.0f);
        for (int d = 0; d < 2; ++d) {
          FusedLayer& f = (*static_cast<std::vector<FusedLayer>*>(fused_host_[d]))[std::size_t(l) *
                                                                                   EXPERTS + e];
          if (span != d) {
            f.stride_bytes = 0;
            continue;
          }
          f.stride_bytes = stride;
          f.scale_stride_bytes = stride;
          f.gate_weight_off = off[0][0];
          f.up_weight_off = off[1][0];
          f.down_weight_off = off[2][0];
          f.gate_scale_off = off[0][1];
          f.up_scale_off = off[1][1];
          f.down_scale_off = off[2][1];
          f.gate_scale2 = gate2;
          f.up_scale2 = up2;
          f.down_scale2 = down2;
          f.w_base = static_cast<const std::uint8_t*>(ptr(ebase + "gate_proj.weight")) -
                     std::size_t(e) * std::size_t(stride) - std::size_t(off[0][0]);
          f.s_base = static_cast<const std::uint8_t*>(ptr(ebase + "gate_proj.weight_scale")) -
                     std::size_t(e) * std::size_t(stride) - std::size_t(off[0][1]);
        }
      }
    }
    for (int d = 0; d < 2; ++d) {
      auto* host = static_cast<std::vector<FusedLayer>*>(fused_host_[d]);
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "table device");
      void* dev = nullptr;
      check(cudaMalloc(&dev, host->size() * sizeof(FusedLayer)), "table alloc");
      alloc_dev_.emplace_back(d == 0 ? dev0_ : dev1_, dev);
      check(cudaMemcpy(dev, host->data(), host->size() * sizeof(FusedLayer), cudaMemcpyHostToDevice),
            "table upload");
      fused_dev_[d] = dev;
      const std::size_t scratch = std::size_t(ple_k::ROUTER_TOP_K) * MOE_INTER * 4;
      for (float** s : {&fscratch_gate_[d], &fscratch_up_[d]}) {
        void* p = nullptr;
        check(cudaMalloc(&p, scratch), "moe scratch");
        alloc_dev_.emplace_back(d == 0 ? dev0_ : dev1_, p);
        *s = static_cast<float*>(p);
      }
      void* p = nullptr;
      check(cudaMalloc(&p, std::size_t(ple_k::ROUTER_TOP_K) * HIDDEN * 4), "moe scratch down");
      alloc_dev_.emplace_back(d == 0 ? dev0_ : dev1_, p);
      fscratch_down_[d] = static_cast<float*>(p);
    }

    // peer staging + the pinned hop slots (2-deep ping-pong by layer parity)
    check(cudaSetDevice(dev1_), "set device 1");
    check(cudaStreamCreateWithFlags(&s1_, cudaStreamNonBlocking), "stream 1");
    auto peer_alloc = [this](float** out, std::size_t bytes) {
      void* p = nullptr;
      check(cudaMalloc(&p, bytes), "peer alloc");
      alloc_dev_.emplace_back(dev1_, p);
      *out = static_cast<float*>(p);
    };
    peer_alloc(&peer_x_, HIDDEN * 4);
    peer_alloc(&peer_h_, SHARED_INTER * 4);
    peer_alloc(&peer_up_, SHARED_INTER * 4);
    peer_alloc(&peer_out_, HIDDEN * 4);
    int* pid = nullptr;
    check(cudaMalloc(&pid, ple_k::ROUTER_TOP_K * 4), "peer ids");
    alloc_dev_.emplace_back(dev1_, pid);
    peer_ids_ = pid;
    peer_alloc(&peer_weights_, ple_k::ROUTER_TOP_K * 4);
    // The peer-side hop event is created in the dev1_ context (recorded on s1_); the home-side event in the
    // dev0_ context (recorded on the step stream). Cross-device waits between them are legal; DisableTiming
    // because they are pure ordering edges.
    for (int i = 0; i < 2; ++i)
      check(cudaEventCreateWithFlags(&ev_y_[i], cudaEventDisableTiming), "ev_y create");
    check(cudaSetDevice(dev0_), "set device 0");
    for (int i = 0; i < 2; ++i)
      check(cudaEventCreateWithFlags(&ev_x_[i], cudaEventDisableTiming), "ev_x create");
    check(cudaHostAlloc(reinterpret_cast<void**>(&pinned_), 2 * sizeof(Exchange), cudaHostAllocDefault),
          "hop pinned");

    // The GR workspace (xn, gated, lo for one token) - explicit, caller-owned (gr.h contract).
    {
      const ple_k::GrShapes shapes{HIDDEN, HC_COUNT, HC_LOWRANK};
      void* base = alloc_at(ple_k::gr_workspace_bytes(shapes) + 16);
      ple_k::gr_workspace_init(shapes, base, gr_ws_);
    }

    // Init hygiene: every cache-like buffer starts zeroed, so a fresh arena and a reused one read
    // identically before the first write per position (the determinism gate's precondition).
    check(cudaMemset(k_cache_, 0, std::size_t(NUM_FULL_LAYERS) * max_pos * KV_DIM * 2), "k zero");
    check(cudaMemset(v_cache_, 0, std::size_t(NUM_FULL_LAYERS) * max_pos * KV_DIM * 2), "v zero");
    check(cudaMemset(idx_cache_, 0, std::size_t(NUM_FULL_LAYERS) * max_pos * INDEXER_HEAD_DIM * 2),
          "idx zero");
    check(cudaMemset(scores_, 0, std::size_t(NUM_FULL_LAYERS) * (max_pos / 4) * 4), "scores zero");
    check(cudaMemset(ple_c_record_, 0,
                     std::size_t(ple_k::PLE_MAX_STEP_TOKENS) * ple_k::PLE_STREAM_HIDDEN * 2),
          "c_record zero");
    check(cudaMemset(ple_ws_, 0, ple_ws_bytes_), "ple ws zero");

    check(cudaDeviceSynchronize(), "init handoff card 0");
    if (dev1_ != dev0_) {
      check(cudaSetDevice(dev1_), "init handoff device 1");
      check(cudaDeviceSynchronize(), "init handoff card 1");
      check(cudaSetDevice(dev0_), "init handoff restore");
    }
    build_mxfp6_planes();  // PR-5e: no-op unless QWEN4_DENSE_MXFP6 is set
    build_mxfp8_planes();  // PR-5e: no-op unless QWEN4_DENSE_MXFP8 is set
    build_lmhead_jmeans();  // PR-5f: no-op unless QWEN4_LM_JMEANS is set (auto-enables the exact head)
    std::fprintf(stderr,
                 "[qwen4] decoder init: max_pos %d, kv caches %.2f GB + indexer %.2f GB, experts %d/%d, "
                 "ple table %llu MiB\n",
                 max_pos_,
                 2.0 * double(std::size_t(NUM_FULL_LAYERS) * max_pos * KV_DIM * 2) / 1e9,
                 double(std::size_t(NUM_FULL_LAYERS) * max_pos * INDEXER_HEAD_DIM * 2) / 1e9,
                 experts_on_first_, EXPERTS - experts_on_first_,
                 static_cast<unsigned long long>(ple_->table_bytes() >> 20));
    std::fflush(stderr);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

// PR-5e: quantize the GDN (linear_attn) and QSA-indexer dense planes to MXFP6 at init. No-op unless
// QWEN4_DENSE_MXFP6 is set, so the default BF16 path (and every byte-identical test) is untouched. The BF16
// weights stay in the arena; the MXFP6 codes/scales are extra buffers (alloc_dev_ frees them), and the runtime
// use_mxfp6_ flag picks the path per call - which lets one decoder score BF16 vs MXFP6 for the quality gate.
// The lm_head and the main q/k/v/o are deliberately NOT here (lm_head is PR-5f's; q/k/v/o need their own tier
// check). Any plane whose cols isn't a multiple of 32 is skipped (stays BF16) rather than silently mis-sized.
void Decoder::build_mxfp6_planes() {
  if (!std::getenv("QWEN4_DENSE_MXFP6")) return;
  auto alloc_at = [this](std::size_t bytes) {
    void* p = nullptr;
    check(cudaMalloc(&p, std::max<std::size_t>(bytes, 1)), "mxfp6 alloc");
    int dev = -1;
    check(cudaGetDevice(&dev), "mxfp6 alloc dev");
    alloc_dev_.emplace_back(dev, p);
    return p;
  };
  auto quantize_one = [&](const std::string& name, int rows, int cols) {
    if (cols <= 0 || cols % 32) return;  // block-32 MXFP6 needs cols % 32 == 0; else stay BF16
    const auto it = placed_.find(name);
    if (it == placed_.end()) return;     // plane absent from this checkpoint - leave the site on BF16
    const int dev = arena_->spans[std::size_t(it->second->span)].cuda_device;
    check(cudaSetDevice(dev), "mxfp6 quant device");
    const __nv_bfloat16* w = static_cast<const __nv_bfloat16*>(ptr(name));
    std::uint8_t* codes = static_cast<std::uint8_t*>(alloc_at(std::size_t(rows) * cols));
    std::uint8_t* scales = static_cast<std::uint8_t*>(alloc_at(std::size_t(rows) * (cols / 32)));
    check(quant::quantize_bf16_to_mxfp6_rows(w, codes, scales, rows, cols, nullptr), "mxfp6 quantize");
    mxfp6_w_[name] = {codes, scales};
  };
  for (int l = 0; l < LAYERS; ++l) {
    if (is_full_layer(l)) {
      quantize_one(kLayer + std::to_string(l) + ".self_attn.indexer.index_qk_proj.weight",
                   ple_k::IDX_HEADS * ple_k::IDX_DIM + ple_k::IDX_DIM, HIDDEN);
    } else {
      const std::string lp = kLayer + std::to_string(l) + ".linear_attn.";
      quantize_one(lp + "in_proj_qkv.weight", LIN_CONV_DIM, HIDDEN);
      quantize_one(lp + "in_proj_z.weight", LIN_VALUE_DIM_TOT, HIDDEN);
      quantize_one(lp + "in_proj_a.weight", LIN_VALUE_HEADS, HIDDEN);
      quantize_one(lp + "in_proj_b.weight", LIN_VALUE_HEADS, HIDDEN);
      quantize_one(lp + "out_proj.weight", HIDDEN, LIN_VALUE_DIM_TOT);
    }
  }
  check(cudaSetDevice(dev0_), "mxfp6 restore device");
  mxfp6_ready_ = !mxfp6_w_.empty();
  std::fprintf(stderr, "[qwen4] MXFP6 dense planes built: %zu (QWEN4_DENSE_MXFP6)\n", mxfp6_w_.size());
}

// PR-5e: quantize the shared-expert MLPs (gate/up/down, every layer - the always-active expert) to MXFP8
// block-32 at init. No-op unless QWEN4_DENSE_MXFP8. C1: per-row FP8 e4m3 costs -1.50% GSM8K on the shared
// expert; the block-32 scale restores it. The shared_expert_gate scalar (1 row) stays BF16 (negligible bytes).
void Decoder::build_mxfp8_planes() {
  if (!std::getenv("QWEN4_DENSE_MXFP8")) return;
  auto alloc_at = [this](std::size_t bytes) {
    void* p = nullptr;
    check(cudaMalloc(&p, std::max<std::size_t>(bytes, 1)), "mxfp8 alloc");
    int dev = -1;
    check(cudaGetDevice(&dev), "mxfp8 alloc dev");
    alloc_dev_.emplace_back(dev, p);
    return p;
  };
  auto quantize_one = [&](const std::string& name, int rows, int cols) {
    if (cols <= 0 || cols % 32) return;
    const auto it = placed_.find(name);
    if (it == placed_.end()) return;
    const int dev = arena_->spans[std::size_t(it->second->span)].cuda_device;
    check(cudaSetDevice(dev), "mxfp8 quant device");
    const __nv_bfloat16* w = static_cast<const __nv_bfloat16*>(ptr(name));
    std::uint8_t* codes = static_cast<std::uint8_t*>(alloc_at(std::size_t(rows) * cols));
    std::uint8_t* scales = static_cast<std::uint8_t*>(alloc_at(std::size_t(rows) * (cols / 32)));
    check(quant::quantize_bf16_to_mxfp8_rows(w, codes, scales, rows, cols, nullptr), "mxfp8 quantize");
    mxfp8_w_[name] = {codes, scales};
  };
  for (int l = 0; l < LAYERS; ++l) {
    const std::string mp = kLayer + std::to_string(l) + ".mlp.shared_expert.";
    quantize_one(mp + "gate_proj.weight", SHARED_INTER, HIDDEN);
    quantize_one(mp + "up_proj.weight", SHARED_INTER, HIDDEN);
    quantize_one(mp + "down_proj.weight", HIDDEN, SHARED_INTER);
  }
  check(cudaSetDevice(dev0_), "mxfp8 restore device");
  mxfp8_ready_ = !mxfp8_w_.empty();
  std::fprintf(stderr, "[qwen4] MXFP8 dense planes built: %zu (QWEN4_DENSE_MXFP8)\n", mxfp8_w_.size());
}

// PR-5f: build the jmeans-MXFP6 side table for the lm_head at init and auto-enable the exact-argmax
// head when QWEN4_LM_JMEANS is set. The BF16 lm_head stays in the arena - the survivor pass re-scores
// against it in dense::gemv_bf16 order, so ids are bit-identical to gemv_bf16+argmax by construction
// (gate: kernels_qwen4_lmhead, real dump, 256/256 both hosts, commit 3008eb8). Buffers ride
// alloc_dev_ (~Decoder frees per card); the scan grid is wave-fit 5 x SMs (C3 discipline).
void Decoder::build_lmhead_jmeans() {
  if (!std::getenv("QWEN4_LM_JMEANS")) return;
  const auto it = placed_.find("lm_head.weight");
  if (it == placed_.end()) {
    std::fprintf(stderr, "[qwen4] QWEN4_LM_JMEANS: lm_head.weight not placed - head stays BF16\n");
    return;
  }
  const int dev = arena_->spans[std::size_t(it->second->span)].cuda_device;
  check(cudaSetDevice(dev), "lmhead jmeans device");
  if (kernels::lmhead_mxfp6_alloc(lm6_, VOCAB) != cudaSuccess)
    throw std::runtime_error("lmhead jmeans table alloc");
  if (kernels::lmhead_jm_scratch_alloc(lm6_scratch_) != cudaSuccess)
    throw std::runtime_error("lmhead jmeans scratch alloc");
  for (void* p : {reinterpret_cast<void*>(lm6_.lo4), reinterpret_cast<void*>(lm6_.hi2),
                  reinterpret_cast<void*>(lm6_.sc), reinterpret_cast<void*>(lm6_.w_norm),
                  reinterpret_cast<void*>(lm6_.fp6_eps), reinterpret_cast<void*>(lm6_scratch_.x_fp8)})
    alloc_dev_.emplace_back(dev, p);
  int sms = 0;
  check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "lmhead jmeans sms");
  lm_grid_ = 5 * sms;
  check(kernels::lmhead_mxfp6_build(lm6_, static_cast<const __nv_bfloat16*>(ptr("lm_head.weight")), nullptr),
        "lmhead jmeans build");
  check(cudaDeviceSynchronize(), "lmhead jmeans build drain");
  if (dev != dev0_) check(cudaSetDevice(dev0_), "lmhead jmeans restore");
  use_lm_jmeans_ = true;
  std::fprintf(stderr,
               "[qwen4] MXFP6 jmeans lm_head built: side %.2f GB, scan grid %d (%d SMs), span %d "
               "(QWEN4_LM_JMEANS)\n",
               double(std::size_t(VOCAB) * 1608) / 1e9, lm_grid_, sms, int(it->second->span));
}

cudaError_t Decoder::dense_gemv(const std::string& name, const float* x, float* y, int rows, int cols,
                               cudaStream_t s) {
  if (use_mxfp6_) {
    const auto it = mxfp6_w_.find(name);
    if (it != mxfp6_w_.end()) {
      quant::Mxfp6GemvArgs a;
      a.w = it->second.first;
      a.scales = it->second.second;
      a.x = x;
      a.y = y;
      a.rows = rows;
      a.cols = cols;
      return quant::mxfp6_gemv(a, s);
    }
  }
  if (use_mxfp8_) {
    const auto it = mxfp8_w_.find(name);
    if (it != mxfp8_w_.end()) {
      quant::Mxfp8GemvArgs a;
      a.w = it->second.first;
      a.scales = it->second.second;
      a.x = x;
      a.y = y;
      a.rows = rows;
      a.cols = cols;
      return quant::mxfp8_gemv(a, s);
    }
  }
  return dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(name)), x, y, rows, cols, s);
}

void Decoder::reset_state() {
  check(cudaSetDevice(dev0_), "reset device");
  check(cudaMemset(gdn_state_, 0,
                   std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4),
        "gdn reset");
  check(cudaMemset(conv_state_, 0, std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4),
        "gdn conv reset");
  check(cudaMemset(ple_conv_state_, 0, std::size_t(ple_k::PLE_CONV_STATE) * ple_k::PLE_STREAM_HIDDEN * 2),
        "ple conv reset");
  check(cudaMemset(n_sel_, 0, NUM_FULL_LAYERS * sizeof(int)), "n_sel reset");
  check(cudaDeviceSynchronize(), "reset drain");
  ple_hist_ = NgramHistory::start(EOS_TOKEN_ID);
}

namespace {
// The graph a stream is capturing into, plus how many nodes it holds so far. Captured nodes keep launch order,
// so the range a single launch produced is a contiguous window at the end of the list.
cudaGraph_t capturing_graph(cudaStream_t stream, std::size_t* nodes) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  cudaGraph_t graph = nullptr;
  const cudaGraphNode_t* deps = nullptr;
  const cudaGraphEdgeData* edges = nullptr;
  std::size_t n = 0;
  check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, &edges, &n), "capture state");
  if (status != cudaStreamCaptureStatusActive) throw std::runtime_error("the step stream is not capturing");
  if (nodes) {
    std::size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count), "captured node count");
    *nodes = count;
  }
  return graph;
}
}  // namespace

void Qwen4GraphCapture::begin(cudaStream_t stream) {
  if (open_) throw std::runtime_error("a capture window is already open");
  capturing_graph(stream, &window_);
  open_ = true;
}

void Qwen4GraphCapture::end(cudaStream_t stream, const void* args, std::size_t size,
                            std::vector<PosField> fields, int expected) {
  if (!open_) throw std::runtime_error("no capture window is open");
  open_ = false;
  std::size_t after = 0;
  cudaGraph_t graph = capturing_graph(stream, &after);
  if (after - window_ != std::size_t(expected))
    throw std::runtime_error("the position-bearing launch added " + std::to_string(after - window_) +
                             " nodes instead of " + std::to_string(expected));
  std::vector<cudaGraphNode_t> nodes(after);
  check(cudaGraphGetNodes(graph, nodes.data(), &after), "captured nodes");
  // Every pos-bearing argument struct opens with a pointer member. Reading the first 8 bytes of the recorded
  // argument and of the node's captured buffer and requiring them equal catches a launch that dropped out of
  // the capture or a node that is not the one we wrapped - the fields themselves are copied from the node, so
  // they are correct by construction.
  const void* want_key = *static_cast<const void* const*>(args);
  for (std::size_t i = window_; i < after; ++i) {
    cudaGraphNodeType type = cudaGraphNodeTypeKernel;
    check(cudaGraphNodeGetType(nodes[i], &type), "captured node type");
    if (type != cudaGraphNodeTypeKernel)
      throw std::runtime_error("a position-bearing launch captured a node that is not a kernel");
    cudaKernelNodeParams p{};
    check(cudaGraphKernelNodeGetParams(nodes[i], &p), "captured node params");
    if (!p.func || !p.kernelParams || !p.kernelParams[0])
      throw std::runtime_error("a captured kernel node exposes no argument buffer");
    const void* node_key = *static_cast<const void* const*>(p.kernelParams[0]);
    if (node_key != want_key)
      throw std::runtime_error("a captured node does not hold the argument it was recorded with");
    PosNode pn;
    pn.node = nodes[i];
    pn.params = p;
    pn.params.kernelParams = nullptr;  // the node's own array is not ours to keep
    pn.params.extra = nullptr;
    pn.bytes.assign(static_cast<const char*>(p.kernelParams[0]),
                    static_cast<const char*>(p.kernelParams[0]) + size);
    pn.fields = fields;
    pos_nodes_.push_back(std::move(pn));
  }
}

bool patch_positions(cudaGraphExec_t exec, std::vector<PosNode>& nodes, int pos, std::string* error) {
  for (auto& node : nodes) {
    for (const auto& f : node.fields) {
      int v;
      switch (f.derive) {
        case PosField::POS: v = pos; break;
        case PosField::POS_PLUS_1: v = pos + 1; break;
        case PosField::POS_PLUS_1_DIV_R: v = (pos + 1) / ple_k::IDX_R; break;
        case PosField::POS_PLUS_1_DIV_R_MUL_R: v = ((pos + 1) / ple_k::IDX_R) * ple_k::IDX_R; break;
        default: v = pos; break;
      }
      if (f.offset + sizeof(v) > node.bytes.size()) {
        if (error) *error = "the captured argument is shorter than its position field";
        return false;
      }
      std::memcpy(node.bytes.data() + f.offset, &v, sizeof(v));
    }
    // The argument struct is the kernel's single by-value parameter; the array only has to outlive the call.
    void* kp = node.bytes.data();
    cudaKernelNodeParams p = node.params;
    p.kernelParams = &kp;
    p.extra = nullptr;
    const cudaError_t err = cudaGraphExecKernelNodeSetParams(exec, node.node, &p);
    if (err != cudaSuccess) {
      if (error) *error = std::string("rewrite the captured position: ") + cudaGetErrorString(err);
      return false;
    }
  }
  return true;
}

bool Decoder::graph_probe(int pos, std::string* error) {
  (void)pos;  // the head region carries no position; kept for signature symmetry with the future capture.
  try {
    check(cudaSetDevice(dev0_), "probe device");
    // s_ is the final stack from the caller's preceding step. Eager head -> reference argmax.
    gr_read("model.language_model.hyper_connection_mixer", false, h_, nullptr);
    check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr("lm_head.weight")), h_, logits_dev_,
                           VOCAB, HIDDEN, nullptr), "probe head");
    check(dense::argmax(logits_dev_, VOCAB, argmax_dev_, nullptr, nullptr), "probe argmax");
    int eager = -1;
    check(cudaMemcpy(&eager, argmax_dev_, sizeof(int), cudaMemcpyDeviceToHost), "probe eager read");

    // Capture the identical head region on a named non-blocking stream (the legacy stream cannot capture).
    cudaStream_t cs = nullptr;
    check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "probe stream");
    const cudaError_t berr = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
    if (berr != cudaSuccess) {
      cudaStreamDestroy(cs);
      if (error) *error = std::string("begin capture: ") + cudaGetErrorString(berr);
      return false;
    }
    st_ = cs;
    gr_read("model.language_model.hyper_connection_mixer", false, h_, nullptr);
    check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr("lm_head.weight")), h_, logits_dev_,
                           VOCAB, HIDDEN, st_), "probe cap head");
    check(dense::argmax(logits_dev_, VOCAB, argmax_dev_, nullptr, st_), "probe cap argmax");
    st_ = nullptr;
    cudaGraph_t graph = nullptr;
    const cudaError_t enderr = cudaStreamEndCapture(cs, &graph);
    if (enderr != cudaSuccess || !graph) {
      cudaStreamDestroy(cs);
      if (error) *error = std::string("end capture: ") + cudaGetErrorString(enderr);
      return false;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t ierr = cudaGraphInstantiate(&exec, graph, 0);
    if (ierr != cudaSuccess) {
      cudaGraphDestroy(graph); cudaStreamDestroy(cs);
      if (error) *error = std::string("instantiate: ") + cudaGetErrorString(ierr);
      return false;
    }
    int zero = -1;
    check(cudaMemcpy(argmax_dev_, &zero, sizeof(int), cudaMemcpyHostToDevice), "probe reset argmax");
    const cudaError_t lerr = cudaGraphLaunch(exec, cs);
    if (lerr != cudaSuccess) {
      cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(cs);
      if (error) *error = std::string("launch: ") + cudaGetErrorString(lerr);
      return false;
    }
    check(cudaStreamSynchronize(cs), "probe sync");
    int replay = -1;
    check(cudaMemcpy(&replay, argmax_dev_, sizeof(int), cudaMemcpyDeviceToHost), "probe replay read");

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(cs);
    std::fprintf(stderr, "[qwen4] graph_probe: eager argmax %d, replay argmax %d\n", eager, replay);
    if (replay != eager) {
      if (error) *error = "replayed argmax differs from eager";
      return false;
    }
    return true;
  } catch (const std::exception& e) {
    st_ = nullptr;
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::hop_probe(std::string* error) {
  try {
    check(cudaSetDevice(dev0_), "hop probe device");
    const int l = LAYERS - 1;
    // Capture moe(l) with the current h2_ (call it A). The peer half rides s1_/dev1_.
    cudaStream_t cs = nullptr;
    check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "hop stream");
    const cudaError_t berr = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
    if (berr != cudaSuccess) {
      cudaStreamDestroy(cs);
      if (error) *error = std::string("begin capture: ") + cudaGetErrorString(berr);
      return false;
    }
    st_ = cs;
    moe(l);
    st_ = nullptr;
    cudaGraph_t graph = nullptr;
    const cudaError_t enderr = cudaStreamEndCapture(cs, &graph);
    if (enderr != cudaSuccess || !graph) {
      cudaStreamDestroy(cs);
      if (error) *error = std::string("end capture: ") + cudaGetErrorString(enderr);
      return false;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t ierr = cudaGraphInstantiate(&exec, graph, 0);
    if (ierr != cudaSuccess) {
      cudaGraphDestroy(graph); cudaStreamDestroy(cs);
      if (error) *error = std::string("instantiate: ") + cudaGetErrorString(ierr);
      return false;
    }

    // Perturb h2_ A -> B. A correctly-captured peer recomputes from B on replay; a peer dropped at capture
    // keeps the stale capture-time slot.y (A), so the replay diverges from an eager run at B.
    std::vector<float> h2(HIDDEN);
    check(cudaMemcpy(h2.data(), h2_, HIDDEN * 4, cudaMemcpyDeviceToHost), "hop read h2");
    for (float& x : h2) x *= 2.0f;
    check(cudaMemcpy(h2_, h2.data(), HIDDEN * 4, cudaMemcpyHostToDevice), "hop write h2");

    check(cudaMemset(moe_out_, 0, HIDDEN * 4), "hop reset");
    const cudaError_t lerr = cudaGraphLaunch(exec, cs);
    if (lerr != cudaSuccess) {
      cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(cs);
      if (error) *error = std::string("launch: ") + cudaGetErrorString(lerr);
      return false;
    }
    check(cudaStreamSynchronize(cs), "hop sync");
    std::vector<float> got(HIDDEN);
    check(cudaMemcpy(got.data(), moe_out_, HIDDEN * 4, cudaMemcpyDeviceToHost), "hop read got");

    // Eager moe(l) at the same perturbed h2_ -> reference.
    moe(l);
    std::vector<float> ref(HIDDEN);
    check(cudaMemcpy(ref.data(), moe_out_, HIDDEN * 4, cudaMemcpyDeviceToHost), "hop read ref");

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(cs);
    double maxdiff = 0.0;
    for (int i = 0; i < HIDDEN; ++i) maxdiff = std::max(maxdiff, std::fabs(double(got[i]) - ref[i]));
    std::fprintf(stderr, "[qwen4] hop_probe: max |replay-eager| after h2_ x2 = %.6f\n", maxdiff);
    if (maxdiff > 1e-3) {
      if (error) *error = "peer hop dropped at capture -> child-graph splice is mandatory";
      return false;
    }
    return true;
  } catch (const std::exception& e) {
    st_ = nullptr;
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::full_capture_probe(int pos, int token, std::string* error) {
  try {
    check(cudaSetDevice(dev0_), "full capture device");
    dump_step0_ = false;  // no dumps - the dump reads are host syncs and would break capture.
    // Eager reference: run the body at (pos, token) -> argmax E. The caches advance to pos; the KV write at
    // pos is deterministic (same token/pos), so the capture and replay below re-write the same values and
    // read the same KV[0..pos] - the fixed-position case is self-consistent.
    check(cudaMemcpy(token_dev_, &token, sizeof(int), cudaMemcpyHostToDevice), "full eager token");
    st_ = nullptr;
    ple_gather_host(token);
    enqueue_body(pos);
    check(cudaGetLastError(), "full eager launch");
    check(cudaDeviceSynchronize(), "full eager sync");
    int eager = -1;
    check(cudaMemcpy(&eager, argmax_dev_, sizeof(int), cudaMemcpyDeviceToHost), "full eager read");

    // Capture the identical body on a named non-blocking stream (the legacy stream cannot capture).
    cudaStream_t cs = nullptr;
    check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "full stream");
    const cudaError_t berr = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
    if (berr != cudaSuccess) {
      cudaStreamDestroy(cs);
      if (error) *error = std::string("begin capture: ") + cudaGetErrorString(berr);
      return false;
    }
    st_ = cs;
    enqueue_body(pos);
    st_ = nullptr;
    cudaGraph_t graph = nullptr;
    const cudaError_t enderr = cudaStreamEndCapture(cs, &graph);
    if (enderr != cudaSuccess || !graph) {
      cudaStreamDestroy(cs);
      if (error) *error = std::string("end capture: ") + cudaGetErrorString(enderr);
      return false;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t ierr = cudaGraphInstantiate(&exec, graph, 0);
    if (ierr != cudaSuccess) {
      cudaGraphDestroy(graph); cudaStreamDestroy(cs);
      if (error) *error = std::string("instantiate: ") + cudaGetErrorString(ierr);
      return false;
    }
    int zero = -1;
    check(cudaMemcpy(argmax_dev_, &zero, sizeof(int), cudaMemcpyHostToDevice), "full reset argmax");
    const cudaError_t lerr = cudaGraphLaunch(exec, cs);
    if (lerr != cudaSuccess) {
      cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(cs);
      if (error) *error = std::string("launch: ") + cudaGetErrorString(lerr);
      return false;
    }
    check(cudaStreamSynchronize(cs), "full sync");
    int replay = -1;
    check(cudaMemcpy(&replay, argmax_dev_, sizeof(int), cudaMemcpyDeviceToHost), "full replay read");

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(cs);
    std::fprintf(stderr, "[qwen4] full_capture_probe: eager argmax %d, replay argmax %d\n", eager, replay);
    if (replay != eager) {
      if (error) *error = "replayed argmax differs from eager";
      return false;
    }
    return true;
  } catch (const std::exception& e) {
    st_ = nullptr;
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::full_patch_probe(int cap_pos, int rep_pos, std::string* error) {
  cudaStream_t cs = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  auto cleanup = [&] {
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    if (cs) cudaStreamDestroy(cs);
    cap_ = nullptr;
    st_ = nullptr;
  };
  try {
    check(cudaSetDevice(dev0_), "patch probe device");
    dump_step0_ = false;
    const int tok = 760;  // fixed token throughout: only the position varies, so eager and replay share state.
    // 1. Fill the caches and ple_hist_ to cap_pos-1 with eager steps.
    for (int i = 0; i < cap_pos; ++i) { int nx = -1; if (!step(tok, i, &nx, error)) return false; }
    // 2. Capture the body at cap_pos. The CPU gather runs at capture time (staging for cap_pos, hist advances);
    //    the graph records the upload that reads it and every position-bearing kernel below.
    check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "patch stream");
    Qwen4GraphCapture cap;
    const cudaError_t berr = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
    if (berr != cudaSuccess) { cleanup(); if (error) *error = std::string("begin capture: ") + cudaGetErrorString(berr); return false; }
    ple_gather_host(tok);
    st_ = cs; cap_ = &cap;
    enqueue_body(cap_pos);
    cap_ = nullptr; st_ = nullptr;
    const cudaError_t enderr = cudaStreamEndCapture(cs, &graph);
    if (enderr != cudaSuccess || !graph) { cleanup(); if (error) *error = std::string("end capture: ") + cudaGetErrorString(enderr); return false; }
    std::vector<PosNode> pos_nodes = cap.take();
    const cudaError_t ierr = cudaGraphInstantiate(&exec, graph, 0);
    if (ierr != cudaSuccess) { cleanup(); if (error) *error = std::string("instantiate: ") + cudaGetErrorString(ierr); return false; }
    // 3. Fill cap_pos+1..rep_pos-1 eagerly so the caches reach rep_pos-1.
    for (int i = cap_pos + 1; i < rep_pos; ++i) { int nx = -1; if (!step(tok, i, &nx, error)) { cleanup(); return false; } }
    // 4. Eager reference at rep_pos: fresh gather (staging for rep_pos), body, argmax E.
    ple_gather_host(tok);
    check(cudaMemcpy(token_dev_, &tok, sizeof(int), cudaMemcpyHostToDevice), "patch eager token");
    st_ = nullptr;
    enqueue_body(rep_pos);
    check(cudaGetLastError(), "patch eager launch");
    check(cudaDeviceSynchronize(), "patch eager sync");
    int eager = -1;
    check(cudaMemcpy(&eager, argmax_dev_, sizeof(int), cudaMemcpyDeviceToHost), "patch eager read");
    // 5. Rewrite the captured position to rep_pos and replay the SAME graph. The staging is still rep_pos's
    //    (step 4's gather), so the graph's captured upload reads the fresh n-gram rows; the KV write at rep_pos
    //    is deterministic, so the replay re-writes the same row the eager reference wrote.
    if (!patch_positions(exec, pos_nodes, rep_pos, error)) { cleanup(); return false; }
    check(cudaMemcpy(token_dev_, &tok, sizeof(int), cudaMemcpyHostToDevice), "patch replay token");
    const cudaError_t lerr = cudaGraphLaunch(exec, cs);
    if (lerr != cudaSuccess) { cleanup(); if (error) *error = std::string("launch: ") + cudaGetErrorString(lerr); return false; }
    check(cudaStreamSynchronize(cs), "patch replay sync");
    int replay = -1;
    check(cudaMemcpy(&replay, argmax_dev_, sizeof(int), cudaMemcpyDeviceToHost), "patch replay read");
    cleanup();
    std::fprintf(stderr, "[qwen4] full_patch_probe: cap %d rep %d pos_nodes %zu eager argmax %d replay argmax %d\n",
                 cap_pos, rep_pos, pos_nodes.size(), eager, replay);
    if (replay != eager) {
      if (error) *error = "patched replay argmax differs from eager at rep_pos";
      return false;
    }
    return true;
  } catch (const std::exception& e) {
    cleanup();
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::graph_decode_probe(int n, std::string* error) {
  using ull = unsigned long long;
  auto fnv = [](ull h, int t) { return (h ^ (unsigned)t) * 1099511628211ull; };
  const ull SEED = 1469598103934665603ull;
  check(cudaSetDevice(dev0_), "graph decode device");
  dump_step0_ = false;

  // 1. Pure-eager baseline over the greedy sequence.
  reset_state();
  int tok = 760;
  ull h_e = SEED;
  const auto te0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i) {
    int nx = -1;
    if (!step(tok, i, &nx, error)) return false;
    h_e = fnv(h_e, tok);
    tok = nx;
  }
  const auto te1 = std::chrono::steady_clock::now();
  const double eager_ms = std::chrono::duration<double, std::milli>(te1 - te0).count();

  // 2. Graph decode: eager for the n_complete==0 prefix, then one captured graph replayed with the position
  //    rewritten each step. Stays inside a single qsa_score grid bucket (n small), so the baked grid is right.
  reset_state();
  tok = 760;
  ull h_g = SEED;
  cudaStream_t cs = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  std::vector<PosNode> nodes;
  auto free_graph = [&] {
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    if (cs) cudaStreamDestroy(cs);
    exec = nullptr; graph = nullptr; cs = nullptr; nodes.clear(); cap_ = nullptr; st_ = nullptr;
  };
  bool built = false;
  double build_ms = 0.0, replay_ms = 0.0, gather_ms = 0.0;
  int replays = 0;
  for (int i = 0; i < n; ++i) {
    const int n_complete = (i + 1) / ple_k::IDX_R;
    if (n_complete < 1) {  // no qsa_score node exists to patch; run this step eagerly
      int nx = -1;
      if (!step(tok, i, &nx, error)) { free_graph(); return false; }
      h_g = fnv(h_g, tok);
      tok = nx;
      continue;
    }
    if (!built) {
      // Capture the body at position i (caches are at i-1 from the eager prefix). The PLE staging content is
      // irrelevant at capture (the upload node records the pinned-buffer read; the value is set at replay).
      const auto tb0 = std::chrono::steady_clock::now();
      check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "graph decode stream");
      Qwen4GraphCapture cap;
      const cudaError_t berr = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
      if (berr != cudaSuccess) { free_graph(); if (error) *error = std::string("begin capture: ") + cudaGetErrorString(berr); return false; }
      st_ = cs; cap_ = &cap;
      enqueue_body(i);
      cap_ = nullptr; st_ = nullptr;
      const cudaError_t enderr = cudaStreamEndCapture(cs, &graph);
      if (enderr != cudaSuccess || !graph) { free_graph(); if (error) *error = std::string("end capture: ") + cudaGetErrorString(enderr); return false; }
      nodes = cap.take();
      const cudaError_t ierr = cudaGraphInstantiate(&exec, graph, 0);
      if (ierr != cudaSuccess) { free_graph(); if (error) *error = std::string("instantiate: ") + cudaGetErrorString(ierr); return false; }
      const auto tb1 = std::chrono::steady_clock::now();
      build_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
      built = true;
    }
    // Fresh gather for this token, rewrite the position into the captured nodes, replay, read the greedy id.
    const auto tr0 = std::chrono::steady_clock::now();
    ple_gather_host(tok);
    const auto trg = std::chrono::steady_clock::now();
    check(cudaMemcpy(token_dev_, &tok, sizeof(int), cudaMemcpyHostToDevice), "graph decode token");
    if (!patch_positions(exec, nodes, i, error)) { free_graph(); return false; }
    const cudaError_t lerr = cudaGraphLaunch(exec, cs);
    if (lerr != cudaSuccess) { free_graph(); if (error) *error = std::string("launch: ") + cudaGetErrorString(lerr); return false; }
    check(cudaStreamSynchronize(cs), "graph decode sync");
    int nx = -1;
    check(cudaMemcpy(&nx, argmax_dev_, sizeof(int), cudaMemcpyDeviceToHost), "graph decode read");
    const auto tr1 = std::chrono::steady_clock::now();
    replay_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();
    gather_ms += std::chrono::duration<double, std::milli>(trg - tr0).count();
    ++replays;
    h_g = fnv(h_g, tok);
    tok = nx;
  }
  free_graph();

  const double eager_rate = eager_ms / n;
  const double replay_rate = replays ? replay_ms / replays : 0.0;
  std::fprintf(stderr, "[qwen4] graph_decode_probe: %d steps, eager hash %016llx, graph hash %016llx\n", n, h_e, h_g);
  std::fprintf(stderr, "[qwen4]   eager %.1f ms (%.2f tok/s, %.2f ms/tok); build %.1f ms; %d replays %.1f ms (%.2f tok/s, %.2f ms/tok) of which gather %.2f ms/tok\n",
               eager_ms, n * 1000.0 / eager_ms, eager_rate, build_ms, replays, replay_ms,
               replay_rate > 0 ? 1000.0 / replay_rate : 0.0, replay_rate, replays ? gather_ms / replays : 0.0);
  if (h_g != h_e) {
    if (error) *error = "graph decode seq-hash differs from eager";
    return false;
  }
  return true;
}

// ------------------------------------------------------------------ the step's stages

void Decoder::gr_read(const std::string& base, bool with_inject, float* mixed, float* inject) {
  ple_k::GrReadArgs a;
  a.R = s_;
  a.w_norm = static_cast<const __nv_bfloat16*>(ptr(base + ".hc_norm.weight"));
  a.w_down = static_cast<const __nv_bfloat16*>(ptr(base + ".input_mix_weight_down.weight"));
  a.w_up = static_cast<const __nv_bfloat16*>(ptr(base + ".input_mix_weight_up.weight"));
  a.w_inject = with_inject ? static_cast<const __nv_bfloat16*>(ptr(base + ".block_inject_weight.weight"))
                           : nullptr;
  a.eps = EPS;
  a.shapes = {HIDDEN, HC_COUNT, HC_LOWRANK};
  a.ws = &gr_ws_;
  a.mixed = mixed;
  a.inject = inject;
  check(ple_k::gr_read(a, st_), "gr_read");
}

void Decoder::gr_write(const float* block_out, const float* inject) {
  ple_k::GrWriteArgs a;
  a.R = s_;
  a.block_out = block_out;
  a.inject = inject;
  a.shapes = {HIDDEN, HC_COUNT, HC_LOWRANK};
  a.R_out = s_;
  check(ple_k::gr_write(a, st_), "gr_write");
}

// PR-5c-ii PLE split-capture: the n-gram gather is pure CPU work (the PleStore mmap + the pinned staging), so
// it cannot live inside the graph. The decode loop calls this eagerly before each step/replay - it fills
// ple_staging_host_ and advances ple_hist_ - and ple_stage_gpu() below uploads and consumes that staging. For
// a replayed graph the gather re-runs with the new token, the captured upload re-reads the fresh pinned rows,
// and the dequant/projections/mix replay unchanged.
void Decoder::ple_gather_host(int token) {
  ple_->gather_tokens(&token, 1, ple_hist_, static_cast<std::uint8_t*>(ple_staging_host_));
  ple_hist_ = ple_hist_.advanced(&token, 1);
}

void Decoder::ple_stage_gpu() {
  // The staging upload is on st_ (not the legacy stream) so it is captured and replays against the fresh
  // pinned rows the eager gather wrote; in the eager path st_ is nullptr, so this is the same call as before.
  check(cudaMemcpyAsync(ple_staging_dev_, ple_staging_host_, PLE_EMBED_DIM, cudaMemcpyHostToDevice,
                        st_), "ple staging up");
  check(ple_k::ple_dequant(ple_staging_dev_, 1, ple_->weight_scale(), ple_e_, st_), "ple dequant");
  bf16_to_f32_kernel<<<1, 256, 0, st_>>>(ple_e_, ple_e32_, PLE_EMBED_DIM);
  const std::string p = kPle;
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "key_proj.weight")), ple_e32_,
                         ple_k32_, ple_k::PLE_STREAM_HIDDEN, PLE_EMBED_DIM, st_), "ple key_proj");
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "value_proj.weight")), ple_e32_,
                         ple_v32_, PLE_EMBED_DIM, PLE_EMBED_DIM, st_), "ple value_proj");
  f32_to_bf16_kernel<<<8, 256, 0, st_>>>(ple_k32_, ple_k_, ple_k::PLE_STREAM_HIDDEN);
  f32_to_bf16_kernel<<<2, 256, 0, st_>>>(ple_v32_, ple_v_, PLE_EMBED_DIM);
  const ple_k::PleMixWeights mw{
      f32(p + "norm_key.weight", true), f32(p + "norm_query.weight", true),
      f32(p + "norm_conv.weight", true), f32(p + "conv1d.weight", false)};
  check(ple_k::ple_mix(s_, ple_k_, ple_v_, mw, ple_conv_state_, ple_c_record_, 1, /*commit=*/true,
                       ple_ws_, ple_ws_bytes_, st_), "ple_mix");
}

void Decoder::linear_layer(int l) {
  const std::string p = kLayer + std::to_string(l) + ".linear_attn.";
  const int slot = LINEAR_INDEX[l];
  check(dense_gemv(p + "in_proj_qkv.weight", h_, qkv_, LIN_CONV_DIM, HIDDEN, st_), "gdn qkv");
  check(dense_gemv(p + "in_proj_z.weight", h_, z_, LIN_VALUE_DIM_TOT, HIDDEN, st_), "gdn z");
  check(dense_gemv(p + "in_proj_a.weight", h_, a_, LIN_VALUE_HEADS, HIDDEN, st_), "gdn a");
  check(dense_gemv(p + "in_proj_b.weight", h_, b_, LIN_VALUE_HEADS, HIDDEN, st_), "gdn b");

  gdn::ConvStepArgs conv;
  conv.x = qkv_;
  conv.weight = f32(p + "conv1d.weight", false);
  conv.history = conv_state_ + std::size_t(slot) * (CONV_K - 1) * LIN_CONV_DIM;
  conv.y = qkv2_;
  conv.conv_dim = LIN_CONV_DIM;
  check(gdn::conv_silu_step(conv, st_), "gdn conv");

  gdn::GdnGateArgs gates;
  gates.a = a_;
  gates.b = b_;
  gates.dt_bias = f32(p + "dt_bias", false);
  gates.a_log = f32(p + "A_log", false);
  gates.beta = beta_;
  gates.g = g_;
  gates.heads = LIN_VALUE_HEADS;
  check(gdn::gdn_gates(gates, st_), "gdn gates");

  gdn::GdnStepArgs step;
  step.q = qkv2_;
  step.k = qkv2_ + LIN_KEY_DIM_TOT;
  step.v = qkv2_ + 2 * LIN_KEY_DIM_TOT;
  step.beta = beta_;
  step.g = g_;
  step.state = gdn_state_ + std::size_t(slot) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM;
  step.out = gout_;
  step.v_heads = LIN_VALUE_HEADS;
  check(gdn::gdn_recurrent_step(step, st_), "gdn step");
  if (l == 0 && dump_step0_) dump_bin("l0_gout_pre.bin", gout_, LIN_VALUE_DIM_TOT * 4);

  gdn::GatedNormArgs norm;
  norm.x = gout_;
  norm.z = z_;
  norm.weight = f32(p + "norm.weight", false);  // RMSNormGated: stored as the full multiplier (~1), used plain
  norm.v_heads = LIN_VALUE_HEADS;
  norm.v_dim = LIN_VALUE_DIM;
  norm.eps = EPS;
  norm.gate_sigmoid = true;  // qwen4exp output_gate_type = "sigmoid" (not silu as in Qwen3.x)
  check(gdn::gated_norm(norm, st_), "gdn norm");
  if (l == 0 && dump_step0_) { dump_bin("l0_gout_post.bin", gout_, LIN_VALUE_DIM_TOT * 4); dump_bin("l0_z.bin", z_, LIN_VALUE_DIM_TOT * 4); }

  check(dense_gemv(p + "out_proj.weight", gout_, y_, HIDDEN, LIN_VALUE_DIM_TOT, st_), "gdn out_proj");
}

void Decoder::full_layer(int l, int pos) {
  const std::string p = kLayer + std::to_string(l) + ".self_attn.";
  const int slot = FULL_INDEX[l];
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "q_proj.weight")), h_, qgate_,
                         Q_PROJ_ROWS, HIDDEN, st_), "q_proj");
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "k_proj.weight")), h_, k_,
                         KV_DIM, HIDDEN, st_), "k_proj");
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "v_proj.weight")), h_, v_,
                         KV_DIM, HIDDEN, st_), "v_proj");

  xattn::SplitQGateArgs split;
  split.qgate = qgate_;
  split.q = q_attn_;
  split.gate = gate_attn_;
  split.heads = HEADS;
  split.head_dim = HEAD_DIM;
  check(xattn::split_q_gate(split, st_), "split q gate");

  xattn::NormRopeArgs rope;
  rope.q = q_attn_;
  rope.k = k_;
  rope.q_weight = f32(p + "q_norm.weight", true);
  rope.k_weight = f32(p + "k_norm.weight", true);
  rope.pos = pos;
  rope.eps = EPS;
  if (cap_) cap_->begin(st_);
  check(xattn::qk_norm_rope(rope, st_), "qk norm rope");
  if (cap_) cap_->end(st_, &rope, sizeof(rope), std::vector<PosField>{{offsetof(xattn::NormRopeArgs, pos), PosField::POS}});

  AppendKvArgs akv;
  akv.k = k_;
  akv.v = v_;
  akv.k_base = k_cache_ + std::size_t(slot) * max_pos_ * KV_DIM;
  akv.v_base = v_cache_ + std::size_t(slot) * max_pos_ * KV_DIM;
  akv.pos = pos;
  akv.kv_dim = KV_DIM;
  if (cap_) cap_->begin(st_);
  append_kv_kernel<<<1, 256, 0, st_>>>(akv);
  if (cap_) cap_->end(st_, &akv, sizeof(akv), std::vector<PosField>{{offsetof(AppendKvArgs, pos), PosField::POS}});

  // The indexer: one fused projection, the query half normed + rotated, the key row cached raw.
  check(dense_gemv(p + "indexer.index_qk_proj.weight", h_, idxqk_,
                   ple_k::IDX_HEADS * ple_k::IDX_DIM + ple_k::IDX_DIM, HIDDEN, st_), "indexer proj");
  ple_k::QsaQNormRopeArgs qa;
  qa.q = idxqk_;
  qa.q_weight = static_cast<const __nv_bfloat16*>(ptr(p + "indexer.q_layernorm.weight"));
  qa.pos = pos;
  if (cap_) cap_->begin(st_);
  check(ple_k::qsa_q_norm_rope(qa, st_), "indexer q rope");
  if (cap_) cap_->end(st_, &qa, sizeof(qa), std::vector<PosField>{{offsetof(ple_k::QsaQNormRopeArgs, pos), PosField::POS}});
  AppendIdxkArgs aidx;
  aidx.raw = idxqk_ + ple_k::IDX_HEADS * ple_k::IDX_DIM;
  aidx.base = idx_cache_ + std::size_t(slot) * max_pos_ * ple_k::IDX_DIM;
  aidx.pos = pos;
  aidx.dim = ple_k::IDX_DIM;
  if (cap_) cap_->begin(st_);
  append_idxk_kernel<<<1, 128, 0, st_>>>(aidx);
  if (cap_) cap_->end(st_, &aidx, sizeof(aidx), std::vector<PosField>{{offsetof(AppendIdxkArgs, pos), PosField::POS}});

  float* scores = scores_ + std::size_t(slot) * (max_pos_ / ple_k::IDX_R);
  ple_k::QsaScoreArgs sa;
  sa.q_idx = idxqk_;
  sa.raw_keys = idx_cache_ + std::size_t(slot) * max_pos_ * ple_k::IDX_DIM;
  sa.k_weight = static_cast<const __nv_bfloat16*>(ptr(p + "indexer.k_layernorm.weight"));
  sa.n_kv = pos + 1;
  sa.scores = scores;
  if (cap_) cap_->begin(st_);
  check(ple_k::qsa_score(sa, st_), "indexer score");
  if (cap_) cap_->end(st_, &sa, sizeof(sa), std::vector<PosField>{{offsetof(ple_k::QsaScoreArgs, n_kv), PosField::POS_PLUS_1}});

  int* sel = sel_ + std::size_t(slot) * ple_k::IDX_TOPK_BLOCKS;
  int* n_sel = n_sel_ + slot;
  ple_k::QsaSelectArgs se;
  se.scores = scores;
  se.n_complete = (pos + 1) / ple_k::IDX_R;
  se.sel_blocks = sel;
  se.n_sel = n_sel;
  if (cap_) cap_->begin(st_);
  check(ple_k::qsa_select(se, st_), "indexer select");
  if (cap_) cap_->end(st_, &se, sizeof(se), std::vector<PosField>{{offsetof(ple_k::QsaSelectArgs, n_complete), PosField::POS_PLUS_1_DIV_R}});

  ple_k::QsaAttendArgs at;
  at.q = q_attn_;
  at.gate = gate_attn_;
  at.k_cache = k_cache_ + std::size_t(slot) * max_pos_ * KV_DIM;
  at.v_cache = v_cache_ + std::size_t(slot) * max_pos_ * KV_DIM;
  at.sel_blocks = sel;
  at.n_sel = n_sel;
  at.tail_start = se.n_complete * ple_k::IDX_R;
  at.n_kv = pos + 1;
  at.out = attn_out_;
  if (cap_) cap_->begin(st_);
  check(ple_k::qsa_attend(at, st_), "qsa attend");
  if (cap_) cap_->end(st_, &at, sizeof(at), std::vector<PosField>{
      {offsetof(ple_k::QsaAttendArgs, n_kv), PosField::POS_PLUS_1},
      {offsetof(ple_k::QsaAttendArgs, tail_start), PosField::POS_PLUS_1_DIV_R_MUL_R}});
  if (l == 3 && dump_step0_) {
    dump_bin("l3_q.bin", q_attn_, Q_DIM * 4);
    dump_bin("l3_gate.bin", gate_attn_, Q_DIM * 4);
    dump_bin("l3_attend_out.bin", attn_out_, Q_DIM * 4);
    const __nv_bfloat16* kc = k_cache_ + std::size_t(slot) * max_pos_ * KV_DIM;
    const __nv_bfloat16* vc = v_cache_ + std::size_t(slot) * max_pos_ * KV_DIM;
    dump_bin("l3_kcache.bin", kc, std::size_t(pos + 1) * KV_DIM * 2);
    dump_bin("l3_vcache.bin", vc, std::size_t(pos + 1) * KV_DIM * 2);
    dump_bin("l3_sel.bin", sel, ple_k::IDX_TOPK_BLOCKS * 4);
    dump_bin("l3_nsel.bin", n_sel, 4);
  }

  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "o_proj.weight")), attn_out_, y_,
                         HIDDEN, Q_DIM, st_), "o_proj");
}

void Decoder::moe(int l) {
  const std::string p = kLayer + std::to_string(l) + ".mlp.";
  const bool dump_moe = l == 0 && dump_step0_;
  ple_k::RouterArgs router;
  router.weight = static_cast<const __nv_bfloat16*>(ptr(p + "gate.weight"));
  router.x = h2_;
  router.ids = ids_dev_;
  router.weights = weights_dev_;
  router.logits = router_logits_;
  check(ple_k::route(router, st_), "router");

  // The peer's expert pass, then this card's own. The hop bounces through pinned host memory: a
  // cross-device cudaMemcpy is ordered against the SOURCE device's streams only, so the peer kernel
  // on the non-blocking s1_ must be fed by copies ENQUEUED on s1_ (the qwen35moe Exchange-slot
  // pattern; direct D2D here read stale peer buffers across layers - the PR-5c-i race).
  const bool hop = dev1_ != dev0_ && experts_on_first_ < EXPERTS;
  // PR-5c-ii event choreography: the hop memcpys are async and ordered by per-slot events, so the host never
  // stalls on a cudaMemcpy/cudaStreamSynchronize - it enqueues the whole layer and the two cards pipeline.
  // Ordering (the PR-5c-i race rule): the peer's H2D of slot.x waits ev_x_ (home D2H done); the home's H2D of
  // slot.y waits ev_y_ (peer D2H done). Every copy is enqueued on the stream that reads its source device.
  Exchange& slot = pinned_[l & 1];
  if (hop) {
    check(cudaMemcpyAsync(slot.x, h2_, HIDDEN * 4, cudaMemcpyDeviceToHost, st_), "hop x down");
    check(cudaMemcpyAsync(slot.ids, ids_dev_, ple_k::ROUTER_TOP_K * 4, cudaMemcpyDeviceToHost, st_),
          "hop ids");
    check(cudaMemcpyAsync(slot.weights, weights_dev_, ple_k::ROUTER_TOP_K * 4, cudaMemcpyDeviceToHost, st_),
          "hop weights");
    check(cudaEventRecord(ev_x_[l & 1], st_), "hop record x");
    check(cudaSetDevice(dev1_), "hop peer device");
    check(cudaStreamWaitEvent(s1_, ev_x_[l & 1], 0), "hop peer wait x");
    check(cudaMemcpyAsync(peer_x_, slot.x, HIDDEN * 4, cudaMemcpyHostToDevice, s1_), "hop x up");
    check(cudaMemcpyAsync(peer_ids_, slot.ids, ple_k::ROUTER_TOP_K * 4, cudaMemcpyHostToDevice, s1_),
          "hop ids up");
    check(cudaMemcpyAsync(peer_weights_, slot.weights, ple_k::ROUTER_TOP_K * 4, cudaMemcpyHostToDevice,
                          s1_), "hop weights up");
    xattn::FusedMoeArgs a1;
    a1.layers = static_cast<FusedLayer*>(fused_dev_[1]) + l * EXPERTS;
    a1.x = peer_x_;
    a1.ids = peer_ids_;
    a1.weights = peer_weights_;
    a1.y = peer_out_;
    a1.scratch_gate = fscratch_gate_[1];
    a1.scratch_up = fscratch_up_[1];
    a1.scratch_down = fscratch_down_[1];
    check(xattn::fused_moe_apply(a1, s1_), "fused moe peer");
    check(cudaMemcpyAsync(slot.y, peer_out_, HIDDEN * 4, cudaMemcpyDeviceToHost, s1_), "hop y down");
    check(cudaEventRecord(ev_y_[l & 1], s1_), "hop record y");
    check(cudaSetDevice(dev0_), "hop home device");
  }

  xattn::FusedMoeArgs a0;
  a0.layers = static_cast<FusedLayer*>(fused_dev_[0]) + l * EXPERTS;
  a0.x = h2_;
  a0.ids = ids_dev_;
  a0.weights = weights_dev_;
  a0.y = moe_out_;
  a0.scratch_gate = fscratch_gate_[0];
  a0.scratch_up = fscratch_up_[0];
  a0.scratch_down = fscratch_down_[0];
  check(xattn::fused_moe_apply(a0, st_), "fused moe home");

  // PR-5c-ii hop choreography: the shared expert's BF16 projections are independent of the peer's
  // routed pass, so compute them BEFORE joining s1_ - they then overlap the peer experts on the home
  // stream instead of serialising after the join, and the gate-scalar host read hides behind the peer.
  // The shared partial is still folded LAST (moe_out_ = home, then +peer, then +w*shared), so the
  // addition order - and therefore the bits - are unchanged (the determinism gate proves it).
  check(dense_gemv(p + "shared_expert.gate_proj.weight", h2_, shared_h_, SHARED_INTER, HIDDEN, st_), "shared gate");
  check(dense_gemv(p + "shared_expert.up_proj.weight", h2_, shared_up_, SHARED_INTER, HIDDEN, st_), "shared up");
  silu_mul_kernel<<<4, 256, 0, st_>>>(shared_h_, shared_up_, SHARED_INTER);
  check(dense_gemv(p + "shared_expert.down_proj.weight", shared_h_, shared_out_, HIDDEN, SHARED_INTER, st_),
        "shared down");
  check(dense::gemv_bf16(
            static_cast<const __nv_bfloat16*>(ptr(p + "shared_expert_gate.weight")), h2_, gate_scalar_,
            1, HIDDEN, st_), "shared gate scalar");
  // The gate scalar stays on the device (PR-5c-ii): shared_merge_kernel below folds the sigmoid in, so there
  // is no host read to stall the step or block graph capture.

  if (hop) {
    if (dump_moe) dump_bin("l0_moe_home.bin", moe_out_, HIDDEN * 4);
    // Device-side wait on the peer result (ev_y_ recorded on s1_): the home stream blocks, the host does not.
    check(cudaStreamWaitEvent(st_, ev_y_[l & 1], 0), "hop home wait y");
    check(cudaMemcpyAsync(y_, slot.y, HIDDEN * 4, cudaMemcpyHostToDevice, st_), "hop y up");
    check(xattn::axpy(moe_out_, y_, 1.0f, HIDDEN, st_), "merge expert partials");
    if (dump_moe) dump_bin("l0_moe_merged.bin", moe_out_, HIDDEN * 4);
  } else if (dump_moe) {
    dump_bin("l0_moe_home.bin", moe_out_, HIDDEN * 4);
    dump_bin("l0_moe_merged.bin", moe_out_, HIDDEN * 4);
  }

  shared_merge_kernel<<<1, 256, 0, st_>>>(moe_out_, shared_out_, gate_scalar_);
  check(cudaGetLastError(), "shared merge");
}

void Decoder::dump_bin(const char* file, const void* buf, std::size_t bytes) {
  const char* dir = std::getenv("QWEN4_DUMP");
  if (!dir) return;
  int dev = -1;
  cudaGetDevice(&dev);
  std::fprintf(stderr, "[dump] %s dev=%d tok=%d pos=%d buf=%p\n", file, dev, dump_tok_, dump_pos_, buf);
  std::vector<float> host(bytes / 4);
  check(cudaMemcpy(host.data(), buf, bytes, cudaMemcpyDeviceToHost), "dump read");
  const std::string path = std::string(dir) + "/" + file;
  if (FILE* fp = std::fopen(path.c_str(), "wb")) {
    std::fwrite(host.data(), 4, host.size(), fp);
    std::fclose(fp);
  }
}

// PR-5c-ii: the step's GPU body, enqueued on st_ with no host syncs and no dumps unless dump_step0_ is set
// (the capture path leaves it false, so the body is pure stream work). step() wraps it with the host-side
// token write / logits read / drain; the graph capture wraps it with cudaStreamBeginCapture/EndCapture.
// Reads token from token_dev_ (written before the call), leaves the head_in in h_ (no argmax here - the head
// is enqueue_body's job). The PLE CPU gather is the caller's job (ple_gather_host before this); at layer 1
// the body runs ple_stage_gpu on the staging it filled.
void Decoder::enqueue_body_layers(int pos) {
  embed_to_stack_kernel<<<1, 256, 0, st_>>>(
      static_cast<const __nv_bfloat16*>(ptr("model.language_model.embed_tokens.weight")), token_dev_, s_);
  for (int l = 0; l < LAYERS; ++l) {
    if (l == PLE_TENSOR_LAYER && dump_step0_) dump_bin("ple_in.bin", s_, HC_COUNT * HIDDEN * 4);
    if (l == PLE_TENSOR_LAYER) ple_stage_gpu();
    if (l == PLE_TENSOR_LAYER && dump_step0_) dump_bin("ple_out.bin", s_, HC_COUNT * HIDDEN * 4);
    gr_read(kLayer + std::to_string(l) + ".attn_hyper_connection", true, h_, inject_);
    if (l == 0 && dump_step0_) dump_bin("l0_attn_in.bin", h_, HIDDEN * 4);
    if (l == 3 && dump_step0_) dump_bin("l3_attn_in.bin", h_, HIDDEN * 4);
    if (is_full_layer(l)) full_layer(l, pos); else linear_layer(l);
    if (l == 3 && dump_step0_) dump_bin("l3_attn_out.bin", y_, HIDDEN * 4);
    if (l == 0 && dump_step0_) dump_bin("l0_attn_y.bin", y_, HIDDEN * 4);
    gr_write(y_, inject_);
    gr_read(kLayer + std::to_string(l) + ".mlp_hyper_connection", true, h2_, inject_);
    moe(l);
    if (dump_step0_) {
      char nm[48];
      std::snprintf(nm, sizeof nm, "l%02d_router_ids.bin", l);
      dump_bin(nm, ids_dev_, ple_k::ROUTER_TOP_K * 4);
      std::snprintf(nm, sizeof nm, "l%02d_router_weights.bin", l);
      dump_bin(nm, weights_dev_, ple_k::ROUTER_TOP_K * 4);
    }
    if (l == 0 && dump_step0_) {
      dump_bin("l0_mlp_mixed.bin", h2_, HIDDEN * 4);
      dump_bin("l0_router_ids.bin", ids_dev_, ple_k::ROUTER_TOP_K * 4);
      dump_bin("l0_router_weights.bin", weights_dev_, ple_k::ROUTER_TOP_K * 4);
      dump_bin("l0_shared.bin", shared_out_, HIDDEN * 4);
      dump_bin("l0_moe_out.bin", moe_out_, HIDDEN * 4);
    }
    gr_write(moe_out_, inject_);
    if (l == 0 && dump_step0_) dump_bin("l0_stack_after.bin", s_, HC_COUNT * HIDDEN * 4);
    if (l == 1 && dump_step0_) {
      dump_bin("l1_stack_after.bin", s_, HC_COUNT * HIDDEN * 4);
      dump_bin("l1_ple_mixed.bin", h_, HIDDEN * 4);
    }
  }
  gr_read("model.language_model.hyper_connection_mixer", false, h_, nullptr);
  if (dump_step0_) dump_bin("head_in.bin", h_, HIDDEN * 4);
}

void Decoder::enqueue_body(int pos) {
  enqueue_body_layers(pos);
  if (use_lm_jmeans_) {
    check(kernels::lmhead_exact_argmax(lm6_, static_cast<const __nv_bfloat16*>(ptr("lm_head.weight")), h_,
                                       1, argmax_dev_, lm6_scratch_, lm_grid_, st_), "lm_head jmeans");
    if (dump_step0_)  // dump/anchor triage modes need the reference logits too: run the BF16 head as well
      check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr("lm_head.weight")), h_, logits_dev_,
                             VOCAB, HIDDEN, st_), "lm_head (dump)");
  } else {
    check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr("lm_head.weight")), h_, logits_dev_,
                           VOCAB, HIDDEN, st_), "lm_head");
    check(dense::argmax(logits_dev_, VOCAB, argmax_dev_, nullptr, st_), "argmax");
  }
}

bool Decoder::step(int token, int pos, int* next_token, std::string* error) {
  try {
    if (pos < 0 || pos >= max_pos_) {
      if (error) *error = "position out of range";
      return false;
    }
    check(cudaSetDevice(dev0_), "step device");
    // QWEN4_DUMP=<dir>: write the activations of step QWEN4_DUMP_POS (default 0) for the numpy
    // bisection (ref_layers.py), plus the full logits of that step.
    static const int dpos = [] {
      const char* v = std::getenv("QWEN4_DUMP_POS");
      return v ? std::atoi(v) : 0;
    }();
    const bool dumping = pos == dpos && std::getenv("QWEN4_DUMP") != nullptr;
  dump_step0_ = dumping;
  dump_pos_ = pos;
  dump_tok_ = token;
    check(cudaMemcpy(token_dev_, &token, sizeof(int), cudaMemcpyHostToDevice), "token dev");
    st_ = nullptr;
    ple_gather_host(token);
    enqueue_body(pos);
    check(cudaGetLastError(), "body launch");
    if (!use_lm_jmeans_ || dumping)  // the jmeans head emits ids only; logits exist only for the ref/dump path
      check(cudaMemcpy(logits_host_.data(), logits_dev_, std::size_t(VOCAB) * 4,
                       cudaMemcpyDeviceToHost), "logits read");
    if (dumping) {
      dump_bin("logits.bin", logits_dev_, std::size_t(VOCAB) * 4);
      std::vector<int> order(VOCAB);
      for (int i = 0; i < VOCAB; ++i) order[i] = i;
      std::partial_sort(order.begin(), order.begin() + 8, order.end(), [&](int a, int b) {
        return logits_host_[a] > logits_host_[b];
      });
      for (int k = 0; k < 8; ++k)
        std::fprintf(stderr, "[top] %d id=%d logit=%.5f\n", k, order[k], logits_host_[order[k]]);
    }
    // The correctness path drains both cards at the step boundary; the graph/verify work replaces
    // this with the event choreography (PR-5c-ii).
    check(cudaDeviceSynchronize(), "step drain");
    check(cudaMemcpy(next_token, argmax_dev_, sizeof(int), cudaMemcpyDeviceToHost), "argmax read");
    check(cudaGetLastError(), "step launch tail");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

// PR-5c-ii batched verify forward. Increment 1: the per-token body is looped over the n positions (the same
// kernels and the same causal cache advancement as the serial step, so position p+i's head_in equals the
// serial h_ at that position by construction), collected into the multi-row head_in_all_, then ONE batched
// exact-argmax head over the block. The head is the only piece batched here; the per-layer GEMVs become
// batched in the next increment, and this same call is the oracle the "batched == n serial greedy" gate runs.
bool Decoder::step_batch(const int* ids, int n, int pos, int* next_tokens, std::string* error) {
  try {
    if (n < 1 || n > kVerifyMax) {
      if (error) *error = "step_batch n must be in [1, kVerifyMax]";
      return false;
    }
    if (pos < 0 || pos + n > max_pos_) {
      if (error) *error = "step_batch position out of range";
      return false;
    }
    // step_batch's head is the batched exact-argmax scan (lm_head_ids, B<=8). That needs the jmeans side
    // table, built at init only under QWEN4_LM_JMEANS (3859771 left it default-OFF until the trunk canary
    // passed). Fail loudly rather than run lm_head_ids against an empty table.
    if (!lm_jmeans_ready()) {
      if (error) *error = "step_batch needs the jmeans exact-argmax head: run with QWEN4_LM_JMEANS=1";
      return false;
    }
    check(cudaSetDevice(dev0_), "step_batch device");
    st_ = nullptr;
    for (int i = 0; i < n; ++i) {
      check(cudaMemcpy(token_dev_, &ids[i], sizeof(int), cudaMemcpyHostToDevice), "step_batch token");
      ple_gather_host(ids[i]);            // advances ple_hist_ exactly as the serial step would
      enqueue_body_layers(pos + i);       // embed -> 40 layers -> mixer, leaves head_in in h_
      check(cudaGetLastError(), "step_batch body");
      check(cudaMemcpyAsync(head_in_all_ + std::size_t(i) * HIDDEN, h_, HIDDEN * 4,
                            cudaMemcpyDeviceToDevice, st_), "step_batch head_in");
    }
    // One exact-argmax scan over the n contiguous head_in rows (stride HIDDEN=2048) -> n device ids.
    check(lm_head_ids(head_in_all_, n, next_ids_dev_, st_), "step_batch head");
    check(cudaStreamSynchronize(st_), "step_batch drain");
    check(cudaMemcpy(next_tokens, next_ids_dev_, std::size_t(n) * sizeof(int), cudaMemcpyDeviceToHost),
          "step_batch ids");
    check(cudaGetLastError(), "step_batch tail");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

namespace {
// PR-5c-ii SpecLoop: model-free context-lookup drafter (inkling-style). Find the longest suffix of `hist`
// (up to 8 tokens) that occurred earlier in `hist`, and propose the tokens that followed that earlier
// occurrence, up to max_n. No trained block - it exploits repeated n-grams, which code/JSON/boilerplate
// have in abundance. Empty when there is no earlier match (the verify then runs at width 1 == greedy).
std::vector<int> context_draft(const std::vector<int>& hist, int max_n) {
  std::vector<int> out;
  if (hist.size() < 2 || max_n < 1) return out;
  const int top = std::min<int>(8, static_cast<int>(hist.size()) - 1);
  for (int k = top; k >= 1 && out.empty(); --k) {
    const auto tail = hist.end() - k;
    for (int j = 0; j + k < static_cast<int>(hist.size()); ++j) {
      if (std::equal(tail, hist.end(), hist.begin() + j)) {
        for (int t = j + k; t < static_cast<int>(hist.size()) && static_cast<int>(out.size()) < max_n; ++t)
          out.push_back(hist[t]);
        break;
      }
    }
  }
  return out;
}
}  // namespace

// PR-5c-ii SpecLoop skeleton. Draft -> verify (one step_batch) -> accept. Lossless by construction: the
// accepted drafts equal the target's own greedy predictions and the emitted correction is the target's
// next token, so the output is exactly the greedy sequence, just produced in fewer, wider forwards.
bool Decoder::spec_generate(int seed, int n_tokens, std::vector<int>* out, std::string* error) {
  try {
    if (n_tokens < 0) {
      if (error) *error = "spec_generate: negative n_tokens";
      return false;
    }
    if (!lm_jmeans_ready()) {
      if (error) *error = "spec_generate needs the jmeans exact head: run with QWEN4_LM_JMEANS=1";
      return false;
    }
    out->clear();
    out->push_back(seed);
    int pos = 0;  // position of out.back(); out[i] sits at position i.
    while (static_cast<int>(out->size()) <= n_tokens) {
      const int cur = out->back();
      const std::vector<int> drafts = context_draft(*out, kVerifyMax - 1);
      std::vector<int> block;
      block.reserve(drafts.size() + 1);
      block.push_back(cur);
      for (int d : drafts) block.push_back(d);
      const int N = static_cast<int>(block.size());
      std::vector<int> next(N);
      if (!step_batch(block.data(), N, pos, next.data(), error)) return false;
      // next[j] is the target's token for position pos+j+1; drafts[j] is the draft for the same position.
      // Accept the longest prefix where they agree; the first disagreement (or the tail) is corrected by
      // next[k], which is always the true greedy token.
      int k = 0;
      while (k < static_cast<int>(drafts.size()) && drafts[k] == next[k]) ++k;
      for (int j = 0; j < k; ++j) out->push_back(drafts[j]);
      out->push_back(next[k]);
      pos += k + 1;
    }
    out->resize(n_tokens + 1);  // trim any overshoot to exactly seed + n_tokens.
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

}  // namespace oblinfer::arch::qwen4
