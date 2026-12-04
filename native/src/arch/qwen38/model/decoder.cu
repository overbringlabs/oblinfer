#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/kernels/batch/batch_gdn.h"
#include "arch/qwen38/kernels/batch/batch_gemv.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "arch/qwen38/kernels/attn/rope_norm.h"
#include "arch/qwen38/model/model_data.h"
#include "kernels/dense/dense_ops.h"
#include "kernels/gdn/conv.h"
#include "kernels/gdn/gates.h"
#include "kernels/gdn/gdn.h"
#include "kernels/quant/gemv.h"

namespace oblinfer::arch::qwen38 {
namespace attn = kernels;                     // the pack's attention/rope/elementwise kernels
namespace gdn = ::oblinfer::kernels::gdn;       // shared GDN step, conv, gates
namespace dense = ::oblinfer::kernels::dense;   // shared bf16 GEMV, RMSNorm, embedding, argmax
namespace quant = ::oblinfer::kernels::quant;   // shared FP8 / NVFP4 GEMV

namespace {

using S = Qwen38Shape;

struct StepError : std::runtime_error {
  explicit StepError(const std::string& what) : std::runtime_error(what) {}
};

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw StepError(std::string(what) + ": " + cudaGetErrorString(status));
}

const TensorSlot* find_slot(const std::vector<TensorSlot>& slots, Projection p, Artifact a) {
  for (const TensorSlot& s : slots) {
    if (s.parsed.projection == p && s.parsed.artifact == a) return &s;
  }
  return nullptr;
}

}  // namespace

Decoder::Decoder() = default;

Decoder::~Decoder() {
  qwen_graph_free(&graphs_[0]);
  qwen_graph_free(&graphs_[1]);
  for (auto& [k, pair] : batch_graphs_) {
    (void)k;
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(d == 0 ? dev0_ : dev1_);
      qwen_graph_free(&pair[std::size_t(d)]);
    }
  }
  batch_graphs_.clear();
  batch_[0].next_host = batch_[1].next_host = nullptr;
  batch_[0].next_val_host = batch_[1].next_val_host = nullptr;
  for (auto& [dev, p] : owned_) {
    cudaSetDevice(dev);
    cudaFree(p);
  }
  owned_.clear();
  ring_.release();
  if (argmax_pinned_ready_) {
    cudaFreeHost(argmax_host_);
    cudaFreeHost(argmax_val_host_);
    argmax_pinned_ready_ = false;
  }
  if (s0_ != nullptr) {
    cudaStreamDestroy(s0_);
    s0_ = nullptr;
  }
  if (s1_ != nullptr) {
    cudaStreamDestroy(s1_);
    s1_ = nullptr;
  }
}

// ---------------------------------------------------------------------------------------------- tables

// One input-split matmul: the weight plane per span, the block-scale plane when NVFP4, and the
// per-tensor scalar from the host side of the load. Both scale paths (FP8 weight_scale, NVFP4
// weight_scale_2) are the scalar names the uploader parked in TextArena::scalars.
bool Decoder::build_matmul(const std::vector<TensorSlot>& slots, const std::string& base, Projection p,
                           int rows, int cols, TpMatmul* out, std::string* error, bool is_bf16) {
  const TensorSlot* w = find_slot(slots, p, Artifact::Weight);
  if (!w) {
    if (error) *error = base + ": weight slot missing from the plan";
    return false;
  }
  if (w->axis != SplitAxis::Input && w->axis != SplitAxis::Output && w->axis != SplitAxis::OutputHead) {
    if (error) *error = base + ": expected a split weight";
    return false;
  }
  if (w->axis == SplitAxis::Output || w->axis == SplitAxis::OutputHead) {
    // gate/up (R2): the span holds a contiguous ROW range at full columns. Present the view so the
    // existing gemv/cg/sg primitives need no offset logic: span rows, full cols, x untouched.
    // OutputHead (GDN split): same view — the card's head rows were gathered contiguous at upload.
    out->rows = rows / 2;
    out->cols = cols;
    out->span_cols = cols;
    out->span_begin[0] = 0;
    out->span_begin[1] = 0;
    out->output = true;
    for (int d = 0; d < 2; ++d)
      out->w[d] = static_cast<const std::uint8_t*>(arena_->spans[d].device) + w->span_offset[d];
    // fall through to the shared scale/plane lookup below
  } else {
    out->rows = rows;
    out->cols = cols;
    out->span_cols = cols / 2;
    out->span_begin[0] = 0;
    out->span_begin[1] = cols / 2;
    out->output = false;
    for (int d = 0; d < 2; ++d)
      out->w[d] = static_cast<const std::uint8_t*>(arena_->spans[d].device) + w->span_offset[d];
  }
  // A BF16 plane carries no scale (MTP default) and nvfp4() stays false (s[] null); the converted
  // MTP case (QWEN38_MTP_FP8=1) falls through to the per-tensor FP8 scalar the uploader wrote.
  if (is_bf16) {
    out->scale = 1.0f;
    return true;
  }
  // A matrix weight_scale (not in the host scalar table) marks NVFP4; a 0-D one marks FP8.
  const TensorSlot* s = find_slot(slots, p, Artifact::WeightScale);
  const bool matrix_scale = s != nullptr && arena_->scalars.count(s->source) == 0;
  if (matrix_scale) {
    for (int d = 0; d < 2; ++d) {
      out->s[d] = static_cast<const std::uint8_t*>(arena_->spans[d].device) + s->span_offset[d];
    }
    const auto it = arena_->scalars.find(base + ".weight_scale_2");
    if (it == arena_->scalars.end()) {
      if (error) *error = base + ": NVFP4 weight without weight_scale_2";
      return false;
    }
    out->scale = it->second;
  } else {
    // Keyed by the weight's source name: for the trunk that is the label base, and for a converted
    // MTP plane it is the checkpoint name (mtp.layers.*) the uploader wrote the scale under.
    const std::string stem = w->source.substr(0, w->source.rfind('.'));
    const auto it = arena_->scalars.find(stem + ".weight_scale");
    if (it == arena_->scalars.end()) {
      if (error) *error = base + ": weight without its FP8 scale";
      return false;
    }
    out->scale = it->second;
  }
  return true;
}

// FP32 view of one span's BF16 plane, converted once at init. `plus_one` bakes the HF RMSNorm
// convention (y = x/rms * (1 + w)) into the weight so the kernel multiplies by the stored value.
float* Decoder::f32_on(const std::vector<TensorSlot>& slots, const std::string& base, Projection p,
                       bool plus_one, int span, std::string* error) {
  const TensorSlot* slot = find_slot(slots, p, Artifact::Weight);
  if (!slot) {
    if (error) *error = base + ": plane missing from the plan";
    return nullptr;
  }
  const int dev = arena_->spans[std::size_t(span)].cuda_device;
  check(cudaSetDevice(dev), "f32 device");
  const std::size_t count = slot->bytes_span[std::size_t(span)] / 2;
  std::vector<__nv_bfloat16> staging(count);
  const void* src = static_cast<const std::byte*>(arena_->spans[std::size_t(span)].device) +
                    slot->span_offset[std::size_t(span)];
  check(cudaMemcpy(staging.data(), src, slot->bytes_span[std::size_t(span)], cudaMemcpyDeviceToHost),
        "bf16 read");
  std::vector<float> fp32(count);
  for (std::size_t i = 0; i < count; ++i) {
    fp32[i] = __bfloat162float(staging[i]) + (plus_one ? 1.0f : 0.0f);
  }
  float* device = nullptr;
  check(cudaMalloc(reinterpret_cast<void**>(&device), count * 4), "f32 alloc");
  owned_.emplace_back(dev, device);
  check(cudaMemcpy(device, fp32.data(), count * 4, cudaMemcpyHostToDevice), "f32 write");
  return device;
}

bool Decoder::init(const TextArena& arena, int max_pos, std::string* error) {
  try {
    step_trace_ = std::getenv("QWEN38_STEP_TRACE") != nullptr;
    nocoll_ = std::getenv("QWEN38_NOCOLL") != nullptr;
    // The shared reader lives in placement.h so the uploader's gather and this body math can never
    // disagree within a process (the first thing init does after this is the arena build).
    gdn_split_ = gdn_split_enabled();
    // Optional FP8 storage of the MTP block: uploader.cpp re-encoded the eight big matrices at load,
    // so the drafter GEMVs e4m3 planes. Read before the layer tables because the MTP block's
    // build_matmul resolves its per-tensor scale from the scalar table.
    const char* mtp_fp8 = std::getenv("QWEN38_MTP_FP8");
    mtp_fp8_ = mtp_fp8 != nullptr && std::string(mtp_fp8) == "1";
    // KV side types, the anchor's house convention: the serving profile runs q8_0 K / q4_0 V, and
    // greedy ids only match a reference run when both sides carry the same cache rounding.
    auto kv_from_env = [](const char* v, kernels::KvType fallback) {
      if (v == nullptr) return fallback;
      if (std::strcmp(v, "bf16") == 0) return kernels::KvType::Bf16;
      if (std::strcmp(v, "q8_0") == 0) return kernels::KvType::Q8_0;
      if (std::strcmp(v, "q4_0") == 0) return kernels::KvType::Q4_0;
      return fallback;
    };
    // KV side types default to the serving profile (config.yaml: -ctk q8_0 -ctv q4_0 for both NVFP4
    // Qwen3.8 entries); the env vars exist for A/B runs, and the drafter's K4V4 arrives with Phase 4.
    kv_type_k_ = kv_from_env(std::getenv("QWEN38_CTK"), kernels::KvType::Q8_0);
    kv_type_v_ = kv_from_env(std::getenv("QWEN38_CTV"), kernels::KvType::Q4_0);
    // Phase 3 graph decode: one captured replay per card (decode_graph.h). The step trace and the
    // NOCOLL fault-hunt are eager diagnostics and switch the graphs off.
    use_graph_ = std::getenv("QWEN38_GRAPH") && std::string(std::getenv("QWEN38_GRAPH")) == "1";
    const char* bg_env = std::getenv("QWEN38_BATCH_GRAPH");
    batch_graph_on_ = !(bg_env && std::string(bg_env) == "0") && !step_trace_ && !nocoll_;
    if (use_graph_ && (step_trace_ || nocoll_)) {
      std::fprintf(stderr, "[qwen38] QWEN38_GRAPH=1 ignored: %s runs eager\n",
                   step_trace_ ? "QWEN38_STEP_TRACE" : "QWEN38_NOCOLL");
      std::fflush(stderr);
      use_graph_ = false;
    }
    arena_ = &arena;
    max_pos_ = max_pos;
    dev0_ = arena.spans[0].cuda_device;
    dev1_ = arena.spans[1].cuda_device;
    if (s0_ == nullptr) {
      check(cudaSetDevice(dev0_), "set device 0");
      // Card 0 runs on its own non-blocking stream, not the legacy null stream: the null stream's
      // implicit synchronization is what stalls the first spin round when card 1 publishes later.
      check(cudaStreamCreateWithFlags(&s0_, cudaStreamNonBlocking), "stream 0");
    }
    if (s1_ == nullptr) {
      check(cudaSetDevice(dev1_), "set device 1");
      check(cudaStreamCreateWithFlags(&s1_, cudaStreamNonBlocking), "stream 1");
      check(cudaSetDevice(dev0_), "set device 0");
    }

    // ------------------------------------------------------------------ model-level tensors
    const auto& model = arena.plan.model;
    for (int d = 0; d < 2; ++d) {
      const TensorSlot* e = find_slot(model, Projection::EmbedTokens, Artifact::Weight);
      const TensorSlot* f = find_slot(model, Projection::FinalNorm, Artifact::Weight);
      if (!e || !f) throw StepError("model area: embedding or final norm missing");
      embed_[d] = reinterpret_cast<const __nv_bfloat16*>(
          static_cast<const std::byte*>(arena.spans[d].device) + e->span_offset[d]);
      embed8_[d] = reinterpret_cast<const std::uint8_t*>(
          static_cast<const std::byte*>(arena.spans[d].device) + e->span_offset[d]);
    }
    embed_fp8_ = [] {
      const char* v = std::getenv("QWEN38_EMBED_FP8");
      return v != nullptr && std::string(v) == "1";
    }();
    if (embed_fp8_) {
      const TensorSlot* e = find_slot(model, Projection::EmbedTokens, Artifact::Weight);
      const std::string key = e->source.substr(0, e->source.rfind('.')) + ".weight_scale";
      const auto it = arena.scalars.find(key);
      if (it == arena.scalars.end()) throw StepError("embed fp8: " + e->source + " converted without its scale");
      embed_scale_ = it->second;
    }
    final_norm_[0] = f32_on(model, "model.language_model.norm", Projection::FinalNorm, true, 0, error);
    final_norm_[1] = f32_on(model, "model.language_model.norm", Projection::FinalNorm, true, 1, error);
    if (!final_norm_[0] || !final_norm_[1]) return false;

    const TensorSlot* hw = find_slot(model, Projection::LmHead, Artifact::Weight);
    const TensorSlot* hs = find_slot(model, Projection::LmHead, Artifact::WeightScale);
    if (!hw || !hs || hw->axis != SplitAxis::Output) throw StepError("lm_head: expected row-split planes");
    head_.cols = S::HIDDEN;
    head_.rows[0] = int(hw->bytes_span[0] / (std::uint64_t(S::HIDDEN) / 2));
    head_.rows[1] = int(hw->bytes_span[1] / (std::uint64_t(S::HIDDEN) / 2));
    for (int d = 0; d < 2; ++d) {
      head_.w[d] = static_cast<const std::uint8_t*>(arena.spans[d].device) + hw->span_offset[d];
      head_.s[d] = static_cast<const std::uint8_t*>(arena.spans[d].device) + hs->span_offset[d];
    }
    const auto hscale = arena.scalars.find("lm_head.weight_scale_2");
    if (hscale == arena.scalars.end()) throw StepError("lm_head: no weight_scale_2");
    head_.scale = hscale->second;

    // ------------------------------------------------------------------ layer tables (the MTP block is
    // entry LAYERS of the plan, resolved like a full layer; the trunk loop below never steps it)
    for (int l = 0; l < S::LAYERS + 1; ++l) {
      const LayerPlan& lp = arena.plan.layers[std::size_t(l)];
      if (lp.layer != l) throw StepError("plan: layer order changed");
      TpLayer& t = layers_[l];
      const bool bf16 = (l == S::LAYERS) && !mtp_fp8_;  // MTP: BF16 unless the uploader converted it
      const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
      // The MTP block is a full-attention layer outside the trunk's 3/1 cycle; lookup is by
      // Projection, so the name prefix is only the error label.
      if (is_full_layer(l) || l == S::LAYERS) {
        if (!build_matmul(lp.slots, p + "self_attn.q_proj", Projection::QProj, Q_PROJ_ROWS, S::HIDDEN,
                          &t.q_proj, error, bf16) ||
            !build_matmul(lp.slots, p + "self_attn.k_proj", Projection::KProj, S::KV_DIM, S::HIDDEN,
                          &t.k_proj, error, bf16) ||
            !build_matmul(lp.slots, p + "self_attn.v_proj", Projection::VProj, S::KV_DIM, S::HIDDEN,
                          &t.v_proj, error, bf16) ||
            !build_matmul(lp.slots, p + "self_attn.o_proj", Projection::OProj, S::HIDDEN, S::Q_DIM,
                          &t.o_proj, error, bf16))
          return false;
        // QGate Output head split: card d computes its local Q/K/V head half directly into compact
        // [HEADS/2, D] buffers, so o_proj reads from offset 0 on both cards.
        t.o_proj.span_begin[0] = 0;
        t.o_proj.span_begin[1] = 0;
        t.q_norm[0] = f32_on(lp.slots, p + "self_attn.q_norm", Projection::QNorm, true, 0, error);
        t.q_norm[1] = f32_on(lp.slots, p + "self_attn.q_norm", Projection::QNorm, true, 1, error);
        t.k_norm[0] = f32_on(lp.slots, p + "self_attn.k_norm", Projection::KNorm, true, 0, error);
        t.k_norm[1] = f32_on(lp.slots, p + "self_attn.k_norm", Projection::KNorm, true, 1, error);
        if (!t.q_norm[0] || !t.q_norm[1] || !t.k_norm[0] || !t.k_norm[1]) return false;
      } else {
        if (!build_matmul(lp.slots, p + "linear_attn.in_proj_qkv", Projection::InQkv, S::LIN_CONV_DIM,
                          S::HIDDEN, &t.in_qkv, error) ||
            !build_matmul(lp.slots, p + "linear_attn.in_proj_z", Projection::InZ, S::LIN_VALUE_DIM_TOT,
                          S::HIDDEN, &t.in_z, error) ||
            !build_matmul(lp.slots, p + "linear_attn.out_proj", Projection::OutProj, S::HIDDEN,
                          S::LIN_VALUE_DIM_TOT, &t.out_proj, error))
          return false;
        if (gdn_split_) {
          // GDN head split: gout is CARD-LOCAL (24 v-heads, 3072 values), and the card's out_proj
          // column half is exactly those heads' columns (contiguous halves at the v-plane), so both
          // spans read x from 0. Set once at build — never per call. (plans/20261202_gdn-head-split.md)
          t.out_proj.span_begin[0] = 0;
          t.out_proj.span_begin[1] = 0;
        }
        for (int d = 0; d < 2; ++d) {
          const TensorSlot* ia = find_slot(lp.slots, Projection::InA, Artifact::Weight);
          const TensorSlot* ib = find_slot(lp.slots, Projection::InB, Artifact::Weight);
          if (!ia || !ib) throw StepError("GDN gates missing at layer " + std::to_string(l));
          // Byte-pointer arithmetic first: span_offset is BYTES, and pointer addition on a typed
          // pointer scales by the element size.
          t.in_a[d] = reinterpret_cast<const __nv_bfloat16*>(
              static_cast<const std::byte*>(arena.spans[d].device) + ia->span_offset[d]);
          t.in_b[d] = reinterpret_cast<const __nv_bfloat16*>(
              static_cast<const std::byte*>(arena.spans[d].device) + ib->span_offset[d]);
        }
        t.conv_w[0] = f32_on(lp.slots, p + "linear_attn.conv1d", Projection::Conv1d, false, 0, error);
        t.conv_w[1] = f32_on(lp.slots, p + "linear_attn.conv1d", Projection::Conv1d, false, 1, error);
        t.dt_bias[0] = f32_on(lp.slots, p + "linear_attn.dt_bias", Projection::DtBias, false, 0, error);
        t.dt_bias[1] = f32_on(lp.slots, p + "linear_attn.dt_bias", Projection::DtBias, false, 1, error);
        t.a_log[0] = f32_on(lp.slots, p + "linear_attn.A_log", Projection::ALog, false, 0, error);
        t.a_log[1] = f32_on(lp.slots, p + "linear_attn.A_log", Projection::ALog, false, 1, error);
        t.gdn_norm[0] = f32_on(lp.slots, p + "linear_attn.norm", Projection::GdnNorm, false, 0, error);
        t.gdn_norm[1] = f32_on(lp.slots, p + "linear_attn.norm", Projection::GdnNorm, false, 1, error);
        if (!t.conv_w[0] || !t.dt_bias[0] || !t.a_log[0] || !t.gdn_norm[0] || !t.conv_w[1]) return false;
      }
      if (!build_matmul(lp.slots, p + "mlp.gate_proj", Projection::GateProj, S::INTERMEDIATE, S::HIDDEN,
                        &t.gate, error, bf16) ||
          !build_matmul(lp.slots, p + "mlp.up_proj", Projection::UpProj, S::INTERMEDIATE, S::HIDDEN,
                        &t.up, error, bf16) ||
          !build_matmul(lp.slots, p + "mlp.down_proj", Projection::DownProj, S::HIDDEN, S::INTERMEDIATE,
                        &t.down, error, bf16))
        return false;
      t.input_norm[0] = f32_on(lp.slots, p + "input_layernorm", Projection::NormIn, true, 0, error);
      t.input_norm[1] = f32_on(lp.slots, p + "input_layernorm", Projection::NormIn, true, 1, error);
      t.post_norm[0] = f32_on(lp.slots, p + "post_attention_layernorm", Projection::NormOut, true, 0, error);
      t.post_norm[1] = f32_on(lp.slots, p + "post_attention_layernorm", Projection::NormOut, true, 1, error);
      if (!t.input_norm[0] || !t.input_norm[1] || !t.post_norm[0] || !t.post_norm[1]) return false;
      if (step_trace_ && l == 0) {
        const TensorSlot* ia = find_slot(lp.slots, Projection::InA, Artifact::Weight);
        const TensorSlot* ib = find_slot(lp.slots, Projection::InB, Artifact::Weight);
        std::printf("[ptr] arena %p/%p size %llu | InA off %llu/%llu bytes_span %llu | InB off %llu/%llu | "
                    "plane %p %p\n",
                    arena.spans[0].device, arena.spans[1].device,
                    static_cast<unsigned long long>(arena.spans[0].bytes),
                    static_cast<unsigned long long>(ia ? ia->span_offset[0] : 0),
                    static_cast<unsigned long long>(ia ? ia->span_offset[1] : 0),
                    static_cast<unsigned long long>(ia ? ia->bytes_span[0] : 0),
                    static_cast<unsigned long long>(ib ? ib->span_offset[0] : 0),
                    static_cast<unsigned long long>(ib ? ib->span_offset[1] : 0),
                    static_cast<const void*>(t.in_a[0]), static_cast<const void*>(t.in_b[0]));
        std::fflush(stdout);
      }
    }
    // MTP glue (fc, the two pre-norms, the drafter norm): resolved from the MTP block's plan entry.
    {
      const LayerPlan& mp = arena.plan.layers[std::size_t(S::LAYERS)];
      if (!build_matmul(mp.slots, "mtp.fc", Projection::MtpFc, S::HIDDEN, 2 * S::HIDDEN, &mtp_.fc, error,
                        !mtp_fp8_))
        return false;
      for (int d = 0; d < 2; ++d) {
        mtp_.norm[d] = f32_on(mp.slots, "mtp.norm", Projection::MtpNorm, true, d, error);
        mtp_.pre_fc_embedding[d] =
            f32_on(mp.slots, "mtp.pre_fc_norm_embedding", Projection::MtpPreFcEmbedding, true, d, error);
        mtp_.pre_fc_hidden[d] =
            f32_on(mp.slots, "mtp.pre_fc_norm_hidden", Projection::MtpPreFcHidden, true, d, error);
        if (!mtp_.norm[d] || !mtp_.pre_fc_embedding[d] || !mtp_.pre_fc_hidden[d]) return false;
      }
    }

    // ------------------------------------------------------------------ activations, state, caches
    auto alloc = [&](int d, std::size_t bytes) -> void* {
      check(cudaSetDevice(arena_->spans[std::size_t(d)].cuda_device), "alloc device");
      void* p = nullptr;
      check(cudaMalloc(&p, bytes), "activation alloc");
      owned_.emplace_back(arena_->spans[std::size_t(d)].cuda_device, p);
      return p;
    };
    check(cudaSetDevice(dev0_), "sm device");
    check(cudaDeviceGetAttribute(&sm_count_, cudaDevAttrMultiProcessorCount, dev0_), "sm count");
    {
      const int pin = std::getenv("QWEN38_SPLITS") ? std::atoi(std::getenv("QWEN38_SPLITS")) : 0;
      const int columns = sm_count_ / 3;  // 12 heads / HPAIR 4 = three blocks per column
      // The pin escapes the wave rule entirely: A/B measurements need counts far above it (the
      // natural count sits at ~1 block/SM and the kernel is latency-bound there).
      attn_splits_ = std::max(1, pin > 0 ? pin : std::min(columns, kernels::kMaxSplits));
      attn_splits_deep_ = std::max(1, pin > 0 ? pin : sm_count_);
    }
    for (int d = 0; d < 2; ++d) {
      Acts& a = acts_[d];
      a.x = static_cast<float*>(alloc(d, std::size_t(S::HIDDEN) * 4));
      a.h = static_cast<float*>(alloc(d, std::size_t(S::HIDDEN) * 4));
      a.h2 = static_cast<float*>(alloc(d, std::size_t(S::HIDDEN) * 4));
      a.y = static_cast<float*>(alloc(d, std::size_t(S::HIDDEN) * 4));
      a.qkvz = static_cast<float*>(alloc(d, std::size_t(gdn_wqkv()) * 4));
      a.qkv2 = static_cast<float*>(alloc(d, std::size_t(gdn_conv_dim()) * 4));
      // One block of 4 x value-heads: a, b, beta and g are slices of it.
      a.a = static_cast<float*>(alloc(d, 4 * std::size_t(gdn_heads()) * 4));
      a.b = a.a + gdn_heads();
      a.beta = a.b + gdn_heads();
      a.g = a.beta + gdn_heads();
      a.gout = static_cast<float*>(alloc(d, std::size_t(gdn_vdim_tot()) * 4));
      a.qgate = static_cast<float*>(alloc(d, std::size_t(Q_PROJ_ROWS + 2 * S::KV_DIM) * 4));
      a.q = static_cast<float*>(alloc(d, 2 * std::size_t(S::Q_DIM) * 4));  // q and its gate slice
      a.gate = a.q + S::Q_DIM;
      a.attn = static_cast<float*>(alloc(d, std::size_t(S::Q_DIM) * 4));
      a.gateup = static_cast<float*>(alloc(d, std::size_t(2) * S::INTERMEDIATE * 4));
      a.inter = static_cast<float*>(alloc(d, std::size_t(S::INTERMEDIATE) * 4));
      a.logits = static_cast<float*>(alloc(d, std::size_t(VOCAB / 2) * 4));
      a.partial = static_cast<kernels::SplitState*>(
          alloc(d, std::size_t(S::HEADS / 2) * std::size_t(attn_splits_) * sizeof(kernels::SplitState)));
      const std::size_t gdn_bytes = gdn_state_f() * 4;  // card-sized under the split (half 4)
      a.gdn_state = static_cast<float*>(alloc(d, gdn_bytes));
      check(cudaMemset(a.gdn_state, 0, gdn_bytes), "gdn state clear");
      const std::size_t conv_bytes = gdn_conv_f() * 4;
      a.conv_state = static_cast<float*>(alloc(d, conv_bytes));
      check(cudaMemset(a.conv_state, 0, conv_bytes), "conv state clear");
      for (int f = 0; f < S::NUM_FULL_LAYERS; ++f) {
        const std::size_t kb = attn::kv_cache_bytes(kv_type_k_, max_pos, 2);
        const std::size_t vb = attn::kv_cache_bytes(kv_type_v_, max_pos, 2);
        a.kv_k[f] = alloc(d, kb);
        a.kv_v[f] = alloc(d, vb);
        check(cudaMemset(a.kv_k[f], 0, kb), "kv k clear");
        check(cudaMemset(a.kv_v[f], 0, vb), "kv v clear");
      }
    }

    std::string ring_error;
    // Ring slots must hold the widest round payload of any driver: the batched MLP block is
    // kBatchMax * 2 * INTERMEDIATE floats; the single-token rounds (max 2 * INTERMEDIATE) use a
    // leading slice. The ring is Decoder-owned host-mapped memory, outside the arena plan.
    // Slot width must cover the widest round payload — post-gateup-split (66d4f4f) that is qkvz at
    // LIN_CONV_DIM + LIN_VALUE_DIM_TOT = 16384 floats/row, sized off the chunk width not the batch.
    // Pinned: kDefaultSlots x 2 directions x this width x 4B = ~25 MB (the pre-split formula sized
    // the deleted gateup round and said 7.5 MB on a 62 GB host — both stale, L5 review 2026-12-01).
    const int ring_cols = kChunkRows * (gdn_split_ ? S::HIDDEN : (S::LIN_CONV_DIM + S::LIN_VALUE_DIM_TOT));
    if (!ring_.init(dev0_, dev1_, ring_cols, ExchangeRing::kDefaultSlots, &ring_error)) {
      if (error) *error = ring_error;
      return false;
    }
    check(cudaSetDevice(dev0_), "argmax device");
    check(cudaMalloc(reinterpret_cast<void**>(&argmax_dev_[0]), 4), "argmax dev 0");
    check(cudaMalloc(reinterpret_cast<void**>(&argmax_val_dev_[0]), 4), "argmax val 0");
    owned_.emplace_back(dev0_, argmax_dev_[0]);
    owned_.emplace_back(dev0_, argmax_val_dev_[0]);
    check(cudaSetDevice(dev1_), "argmax device 1");
    check(cudaMalloc(reinterpret_cast<void**>(&argmax_dev_[1]), 4), "argmax dev 1");
    check(cudaMalloc(reinterpret_cast<void**>(&argmax_val_dev_[1]), 4), "argmax val 1");
    owned_.emplace_back(dev1_, argmax_dev_[1]);
    owned_.emplace_back(dev1_, argmax_val_dev_[1]);
    check(cudaHostAlloc(reinterpret_cast<void**>(&argmax_host_), 2 * 4, cudaHostAllocDefault), "argmax pin");
    check(cudaHostAlloc(reinterpret_cast<void**>(&argmax_val_host_), 2 * 4, cudaHostAllocDefault),
          "argmax val pin");
    argmax_pinned_ready_ = true;
    check(cudaSetDevice(dev0_), "restore device 0");
    if (std::getenv("QWEN38_MEM_DEBUG")) {
      std::size_t f0 = 0, f1 = 0, tot = 0;
      cudaSetDevice(dev0_);
      cudaMemGetInfo(&f0, &tot);
      cudaSetDevice(dev1_);
      cudaMemGetInfo(&f1, &tot);
      cudaSetDevice(dev0_);
      std::fprintf(stderr, "[q38-mem] decoder init done: free d0=%zu MiB d1=%zu MiB (max_pos=%d)\n", f0 >> 20,
                   f1 >> 20, max_pos_);
      std::fflush(stderr);
    }
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

// ------------------------------------------------------------------------------------------------ step

void Decoder::gemv(int d, const TpMatmul& m, const float* x, float* y, int rows) {
  const cudaStream_t st = stream(d);
  const float* xs = x + m.span_begin[d];
  if (m.nvfp4()) {
    quant::Nvfp4GemvArgs g;
    g.w = m.w[d];
    g.scales = m.s[d];
    g.scale = m.scale;
    g.x = xs;
    g.y = y;
    g.rows = rows;
    g.cols = m.span_cols;
    check(quant::nvfp4_gemv(g, st), "nvfp4 gemv");
    return;
  }
  quant::Fp8GemvArgs g;
  g.w = m.w[d];
  g.scale = m.scale;
  g.x = xs;
  g.y = y;
  g.rows = rows;
  g.cols = m.span_cols;
  check(quant::fp8_gemv(g, st), "fp8 gemv");
}

void Decoder::mtp_gemv(int d, const TpMatmul& m, const float* x, float* y, int rows, bool local_input) {
  const cudaStream_t st = stream(d);
  const float* xs = local_input ? x : x + m.span_begin[d];
  if (mtp_fp8_) {
    quant::Fp8GemvArgs g;
    g.w = m.w[d];
    g.scale = m.scale;
    g.x = xs;
    g.y = y;
    g.rows = rows;
    g.cols = m.span_cols;
    check(quant::fp8_gemv(g, st), "mtp fp8 gemv");
    return;
  }
  check(dense::gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(m.w[d]), xs, y, rows, m.span_cols, st),
        "mtp bf16 gemv");
}

cudaError_t Decoder::embed_row(int d, int row, float* out, cudaStream_t st) const {
  if (embed_fp8_) return embedding_row_fp8(embed8_[d], embed_scale_, row, out, S::HIDDEN, st);
  return dense::embedding_row(embed_[d], row, out, S::HIDDEN, st);
}

cudaError_t Decoder::embed_row_dev(int d, const int* row_dev, float* out, cudaStream_t st) const {
  if (embed_fp8_) return embedding_row_dev_fp8(embed8_[d], embed_scale_, row_dev, out, S::HIDDEN, st);
  return embedding_row_dev(embed_[d], row_dev, out, S::HIDDEN, st);
}

cudaError_t Decoder::embed_rows(int d, const int* ids, float* x, int n, cudaStream_t st) const {
  if (embed_fp8_) return kernels::embedding_rows_fp8(embed8_[d], embed_scale_, ids, x, n, S::HIDDEN, st);
  return kernels::embedding_rows(embed_[d], ids, x, n, S::HIDDEN, st);
}

// One exchange round on card d's stream: publish the partial, add the peer's into the same block.
void Decoder::round(int d, float* block, int n) {
  if (nocoll_) return;  // QWEN38_NOCOLL=1: skip the handshake so a kernel fault surfaces on its own
  // round() is called once per card for each logical round (d=0 then d=1), so both cards of a round
  // must share a slot: key it on the pair index, not the per-call count. The capture pass sees one
  // card only; its slot sequence is the same 0,1,2,... the eager pairing produces per card, and the
  // frozen order repeats identically on the other card's graph, keeping every round paired.
  const int seq = capturing_ ? cap_rounds_++ : rounds_ / 2;
  const int slot = seq % ring_.slots();
  check(ring_.post_sum(d, slot, block, block, n, stream(d)), "exchange round");
  if (step_trace_) std::printf("[round] card %d slot %d n %d\n", d, slot, n), std::fflush(stdout);
  if (!capturing_) ++rounds_;
}

void Decoder::round_bf16(int d, float* block, int n) {
  if (nocoll_) return;
  static const bool bf16_on = [] {
    const char* e = std::getenv("QWEN38_BF16_WIRE");
    return !(e && e[0] == '0');
  }();
  const int seq = capturing_ ? cap_rounds_++ : rounds_ / 2;
  const int slot = seq % ring_.slots();
  const bool use_bf16 = bf16_on && n >= 32 * S::HIDDEN;
  check(use_bf16 ? ring_.post_sum_bf16(d, slot, block, block, n, stream(d))
                 : ring_.post_sum(d, slot, block, block, n, stream(d)),
        "exchange round bf16");
  if (step_trace_) std::printf("[round] card %d slot %d n %d bf16=%d\n", d, slot, n, int(use_bf16)), std::fflush(stdout);
  if (!capturing_) ++rounds_;
}

void Decoder::round_chunk_pair(float* block0, float* block1, int n) {
  if (nocoll_) return;
  static const bool dma_on = [] {
    const char* e = std::getenv("QWEN38_DMA_WIRE");
    return !(e && e[0] == '0');
  }();
  static const bool bf16_on = [] {
    const char* e = std::getenv("QWEN38_BF16_WIRE");
    return !(e && e[0] == '0');
  }();
  if (dma_on && bf16_on && n >= 64 * S::HIDDEN) {
    check(ring_.post_sum_bf16_dma(block0, block1, n, s0_, s1_), "exchange round bf16 dma");
    rounds_ += 2;
    return;
  }
  use(0); round_bf16(0, block0, n);
  use(1); round_bf16(1, block1, n);
}

// ------------------------------------------------------------------ per-card phase units
//
// Each unit enqueues strictly on stream(d) and assumes the caller made this span's device current:
// the eager drivers call use(d) between spans, and the graph module sets the device once for a whole
// capture window (a cudaSetDevice inside a capture would execute the peer's launch once at capture
// time instead of holding it — plan §8). The eager sequence is the Phase-1..3 order unchanged:
// every phase runs for d=0 then d=1, so the per-card relative order the capture pass enqueues is
// exactly what the eager path produced on that stream all along.

void Decoder::use(int d) {
  check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
}

void Decoder::norm_in_card(int d, int l) {
  const Acts& a = acts_[d];
  check(dense::rms_norm(a.x, layers_[l].input_norm[d], a.h, S::HIDDEN, EPS, stream(d)), "input norm");
}

void Decoder::gdn_qkv_card(int d, int l) {
  const TpLayer& t = layers_[l];
  const Acts& a = acts_[d];
  // Group: qkv + z read the same sliced residual; one summed block feeds conv and the gate norm.
  if (gdn_split_) {
    // Per-card head halves (plans/20261202_gdn-head-split.md): the planes are card-gathered
    // [q_h|k_h|v_h] + card z, and the heads this card computes are exactly the rows it holds —
    // the qkvz exchange round disappears.
    gemv(d, t.in_qkv, a.h, a.qkvz, S::LIN_CONV_DIM / 2);
    gemv(d, t.in_z, a.h, a.qkvz + S::LIN_CONV_DIM / 2, S::LIN_VALUE_DIM_TOT / 2);
    return;
  }
  gemv(d, t.in_qkv, a.h, a.qkvz, S::LIN_CONV_DIM);
  gemv(d, t.in_z, a.h, a.qkvz + S::LIN_CONV_DIM, S::LIN_VALUE_DIM_TOT);
  round(d, a.qkvz, S::LIN_CONV_DIM + S::LIN_VALUE_DIM_TOT);
}

void Decoder::gdn_body_card(int d, int l, int lin) {
  const TpLayer& t = layers_[l];
  const Acts& a = acts_[d];
  const cudaStream_t st = stream(d);
  // GDN head split card constants (plans/20261202_gdn-head-split.md): a card runs 24 v-heads + 8
  // k-heads over the gathered plane [q_h 1024 | k_h 1024 | v_h 3072 | z_h 3072]. Buffers stay
  // full-size — these are STRIDES and ROW COUNTS (shrinking them is half-4 cleanup).
  const int vheads = gdn_split_ ? S::LIN_VALUE_HEADS / 2 : S::LIN_VALUE_HEADS;
  const int kdim_tot = gdn_split_ ? S::LIN_KEY_DIM_TOT / 2 : S::LIN_KEY_DIM_TOT;
  const int convd = gdn_split_ ? S::LIN_CONV_DIM / 2 : S::LIN_CONV_DIM;
  if (step_trace_) std::printf("[host] layer %d d %d body start\n", l, d), std::fflush(stdout);
  check(dense::gemv_bf16(t.in_a[d], a.h, a.a, vheads, S::HIDDEN, st), "in_proj_a");
  check(dense::gemv_bf16(t.in_b[d], a.h, a.b, vheads, S::HIDDEN, st), "in_proj_b");
  if (step_trace_) std::printf("[host] layer %d d %d gates gemv ok\n", l, d), std::fflush(stdout);

  gdn::ConvStepArgs conv;
  conv.x = a.qkvz;
  conv.weight = t.conv_w[d];
  conv.history = a.conv_state + std::size_t(lin) * (CONV_K - 1) * convd;
  conv.y = a.qkv2;
  conv.conv_dim = convd;
  check(gdn::conv_silu_step(conv, st), "conv step");

  gdn::GdnGateArgs gates;
  gates.a = a.a;
  gates.b = a.b;
  gates.dt_bias = t.dt_bias[d];
  gates.a_log = t.a_log[d];
  gates.beta = a.beta;
  gates.g = a.g;
  gates.heads = vheads;
  check(gdn::gdn_gates(gates, st), "gdn gates");
  if (step_trace_) std::printf("[host] layer %d d %d conv+gates ok\n", l, d), std::fflush(stdout);

  gdn::GdnStepArgs step;
  step.q = a.qkv2;
  step.k = a.qkv2 + kdim_tot;
  step.v = a.qkv2 + 2 * kdim_tot;
  step.beta = a.beta;
  step.g = a.g;
  step.state = a.gdn_state + std::size_t(lin) * vheads * LIN_KEY_DIM * LIN_VALUE_DIM;
  step.out = a.gout;
  step.v_heads = vheads;
  check(gdn::gdn_recurrent_step(step, st), "gdn step");

  gdn::GatedNormArgs norm;
  norm.x = a.gout;
  norm.z = a.qkvz + convd;
  norm.weight = t.gdn_norm[d];
  norm.v_heads = vheads;
  norm.v_dim = LIN_VALUE_DIM;
  norm.eps = EPS;
  check(gdn::gated_norm(norm, st), "gdn norm");
  if (step_trace_) std::printf("[host] layer %d d %d gdn step+norm ok\n", l, d), std::fflush(stdout);

  gemv(d, t.out_proj, a.gout, a.y, S::HIDDEN);
  round(d, a.y, S::HIDDEN);
  if (step_trace_) std::printf("[host] layer %d d %d round returned\n", l, d), std::fflush(stdout);
  check(attn::axpy(a.x, a.y, 1.0f, S::HIDDEN, st), "attention residual");
  if (step_trace_) std::printf("[host] layer %d d %d axpy ok\n", l, d), std::fflush(stdout);
  check(dense::rms_norm(a.x, t.post_norm[d], a.h2, S::HIDDEN, EPS, st), "post norm");
  if (step_trace_) std::printf("[host] layer %d d %d post norm ok\n", l, d), std::fflush(stdout);
}

void Decoder::attn_proj_card(int d, int l) {
  const TpLayer& t = layers_[l];
  const Acts& a = acts_[d];
  constexpr int QPR = Q_PROJ_ROWS / 2;
  constexpr int KVD = S::KV_DIM / 2;
  gemv(d, t.q_proj, a.h, a.qgate, QPR);
  gemv(d, t.k_proj, a.h, a.qgate + QPR, KVD);
  gemv(d, t.v_proj, a.h, a.qgate + QPR + KVD, KVD);
}

void Decoder::attn_body_card(int d, int l, int pos, int cache, GraphCapture* cap) {
  const TpLayer& t = layers_[l];
  Acts& a = acts_[d];
  const cudaStream_t st = stream(d);
  constexpr int QPR = Q_PROJ_ROWS / 2;
  constexpr int KVD = S::KV_DIM / 2;
  constexpr int QH = S::HEADS / 2;
  constexpr int KVH = S::KV_HEADS / 2;

  attn::SplitQGateArgs split;
  split.qgate = a.qgate;
  split.q = a.q;
  split.gate = a.gate;
  split.heads = QH;
  split.head_dim = HEAD_DIM;
  check(attn::split_q_gate(split, st), "split q/gate");

  attn::NormRopeArgs rope;
  rope.q = a.q;
  rope.k = a.qgate + QPR;
  rope.q_weight = t.q_norm[d];
  rope.k_weight = t.k_norm[d];
  rope.pos = pos + rope_delta_;
  rope.eps = EPS;
  rope.q_heads = QH;
  rope.kv_heads = KVH;
  if (cap != nullptr) cap->begin(st);
  check(attn::qk_norm_rope(rope, st), "qk norm rope");
  if (cap != nullptr) cap->end(st, &rope, sizeof(rope), offsetof(attn::NormRopeArgs, pos));

  attn::DecodeAttnArgs dec;
  dec.q = a.q;
  dec.k_new = a.qgate + QPR;
  dec.v_new = a.qgate + QPR + KVD;
  dec.k_cache = a.kv_k[cache];
  dec.v_cache = a.kv_v[cache];
  dec.kv_type_k = kv_type_k_;
  dec.kv_type_v = kv_type_v_;
  dec.out = a.attn;
  dec.pos = pos;
  dec.max_pos = max_pos_;
  dec.head_begin = d * QH;
  dec.head_count = QH;
  dec.kv_heads = KVH;
  dec.kv_head_base = d * KVH;
  dec.q_stride_heads = QH;
  dec.kv_stride_heads = KVH;
  dec.partial = nullptr;
  dec.splits = 0;
  if (cap != nullptr) cap->begin(st);
  check(attn::decode_kv_store(dec, st), "kv store");
  if (cap != nullptr) cap->end(st, &dec, sizeof(dec), offsetof(attn::DecodeAttnArgs, pos));
  dec.splits = splits_at(pos);
  dec.partial = a.partial;
  if (cap != nullptr) cap->begin(st);
  check(attn::decode_split(dec, dec.splits, st), "attn split");
  if (cap != nullptr) cap->end(st, &dec, sizeof(dec), offsetof(attn::DecodeAttnArgs, pos));
  check(attn::decode_combine(dec, st), "attn combine");

  attn::OutputGateArgs gate;
  gate.x = a.attn;
  gate.gate = a.gate;
  gate.count = QH * HEAD_DIM;
  check(attn::output_gate(gate, st), "output gate");

  gemv(d, t.o_proj, a.attn, a.y, S::HIDDEN);
  round(d, a.y, S::HIDDEN);
  check(attn::axpy(a.x, a.y, 1.0f, S::HIDDEN, st), "attention residual");
  check(dense::rms_norm(a.x, t.post_norm[d], a.h2, S::HIDDEN, EPS, st), "post norm");
}

// gate/up are OUTPUT-split (R2): card d owns rows [d*INTER/2, (d+1)*INTER/2) at full columns and
// computes its product block locally — the gateup exchange round is gone (57% of wire bytes).
void Decoder::mlp_up_card(int d, int l) {
  const TpLayer& t = layers_[l];
  const Acts& a = acts_[d];
  const int half = S::INTERMEDIATE / 2;
  gemv(d, t.gate, a.h2, a.gateup, half);
  gemv(d, t.up, a.h2, a.gateup + half, half);
}

void Decoder::mlp_down_card(int d, int l) {
  const TpLayer& t = layers_[l];
  const Acts& a = acts_[d];
  const int half = S::INTERMEDIATE / 2;
  // the product lands exactly in down's input-span column block (span_begin[d] = d*half of the
  // INTERMEDIATE-wide inter row), so down's gemv is unchanged
  check(attn::silu_mul(a.inter + d * half, a.gateup, a.gateup + half, half, stream(d)),
        "silu mul");
  gemv(d, t.down, a.inter, a.y, S::HIDDEN);
  round(d, a.y, S::HIDDEN);
}

void Decoder::mlp_res_card(int d, int l) {
  (void)l;
  const Acts& a = acts_[d];
  check(attn::axpy(a.x, a.y, 1.0f, S::HIDDEN, stream(d)), "mlp residual");
}

// ---------------------------------------------------------------------------------------------- drivers

void Decoder::linear_layer(int l, int pos) {
  for (int d = 0; d < 2; ++d) {
    use(d);
    norm_in_card(d, l);
  }
  for (int d = 0; d < 2; ++d) {
    use(d);
    gdn_qkv_card(d, l);
  }
  if (step_trace_) {
    // Report what each stream sync and each round launch actually returned; a silent 0/0 direction
    // means card 1's round never ran, and the only way that survives a sync is a swallowed error.
    check(cudaSetDevice(dev0_), "t0");
    const cudaError_t e0 = cudaStreamSynchronize(s0_);
    check(cudaSetDevice(dev1_), "t1");
    const cudaError_t e1 = cudaStreamSynchronize(s1_);
    unsigned int flags[12];
    ring_.flags_snapshot(flags);
    // flags layout: [direction][slot][posted, taken], 3 slots: dir0 slot0 = 0/1, dir1 slot0 = 6/7.
    std::printf("[step] layer %d qkvz sync e0=%s e1=%s; dir0 p/t %u/%u dir1 p/t %u/%u\n", l,
                cudaGetErrorString(e0), cudaGetErrorString(e1), flags[0], flags[1], flags[6], flags[7]);
    std::fflush(stdout);
    if (e0 != cudaSuccess || e1 != cudaSuccess) throw StepError("qkvz sync error");
  }
  int lin = 0;
  for (int i = 0; i < l; ++i) lin += is_full_layer(i) ? 0 : 1;
  for (int d = 0; d < 2; ++d) {
    use(d);
    gdn_body_card(d, l, lin);
  }
  if (step_trace_ && !nocoll_) {
    check(cudaSetDevice(dev0_), "t0");
    check(cudaStreamSynchronize(s0_), "gdn trace sync 0");
    check(cudaSetDevice(dev1_), "t1");
    check(cudaStreamSynchronize(s1_), "gdn trace sync 1");
    std::printf("[step] layer %d gdn body clean\n", l);
    std::fflush(stdout);
  }
  if (step_trace_ && l == 0 && pos == 0) {
    float v[6];
    const Acts& a0 = acts_[0];
    const TpLayer& t = layers_[l];
    check(cudaSetDevice(dev0_), "dbg dev");
    std::vector<float> hv(S::HIDDEN), xv(S::HIDDEN);
    check(cudaMemcpy(xv.data(), a0.x, S::HIDDEN * 4, cudaMemcpyDeviceToHost), "dbg xfull");
    check(cudaMemcpy(hv.data(), a0.h, S::HIDDEN * 4, cudaMemcpyDeviceToHost), "dbg hfull");
    int nx = 0, nh = 0;
    double ax = 0.0, ah = 0.0;
    for (int i = 0; i < S::HIDDEN; ++i) {
      if (!std::isfinite(xv[i])) ++nx; else ax += std::fabs(xv[i]);
      if (!std::isfinite(hv[i])) ++nh; else ah += std::fabs(hv[i]);
    }
    std::printf("[dbg0] x nonfinite %d sumabs %.3f | h nonfinite %d sumabs %.3f\n", nx, ax, nh, ah);
    std::printf("[dbg0] h: %.5f %.5f | qkvz: ", hv[0], hv[1]);
    check(cudaMemcpy(v, a0.qkvz, 24, cudaMemcpyDeviceToHost), "dbg qkvz");
    std::printf("%.5f %.5f | conv: ", v[0], v[1]);
    check(cudaMemcpy(v, a0.qkv2, 24, cudaMemcpyDeviceToHost), "dbg conv");
    std::printf("%.5f %.5f | a/b: ", v[0], v[1]);
    check(cudaMemcpy(v, a0.a, 24, cudaMemcpyDeviceToHost), "dbg abg");
    std::printf("%.4f %.4f beta %.4f | ", v[0], v[2], v[4]);
    float al[4], dtb[4];
    check(cudaMemcpy(al, t.a_log[0], 16, cudaMemcpyDeviceToHost), "dbg alog");
    check(cudaMemcpy(dtb, t.dt_bias[0], 16, cudaMemcpyDeviceToHost), "dbg dtb");
    std::printf("A_log %.4g %.4g %.4g %.4g dtb %.4g %.4g\n", al[0], al[1], al[2], al[3], dtb[0], dtb[1]);
    std::fflush(stdout);
  }
  mlp(l);
  for (int d = 0; d < 2; ++d) {
    use(d);
    mlp_res_card(d, l);
  }
}

void Decoder::full_layer(int l, int pos) {
  for (int d = 0; d < 2; ++d) {
    use(d);
    norm_in_card(d, l);
  }
  for (int d = 0; d < 2; ++d) {
    use(d);
    attn_proj_card(d, l);
  }
  const int cache = l / FULL_ATTENTION_INTERVAL;  // this layer's KV plane index (FULL_INDEX table order)
  for (int d = 0; d < 2; ++d) {
    use(d);
    attn_body_card(d, l, pos, cache, nullptr);
  }
  mlp(l);
  for (int d = 0; d < 2; ++d) {
    use(d);
    mlp_res_card(d, l);
  }
}

void Decoder::mlp(int l) {
  // Two groups, one round each: the round slot rotation (and the stream pairing) assumes exactly one
  // round per d-step, so the summed gate/up block and the down partial must sit in separate loops.
  for (int d = 0; d < 2; ++d) {
    use(d);
    mlp_up_card(d, l);
  }
  for (int d = 0; d < 2; ++d) {
    use(d);
    mlp_down_card(d, l);
  }
}

void Decoder::head_card(int d, int pos) {
  const Acts& a = acts_[d];
  // Final norm on both spans (identical input, identical weight): each card needs its own h for its
  // vocab half of the head. The head is NVFP4 output-split, so each GEMV reads the full row.
  check(dense::rms_norm(a.x, final_norm_[d], a.h, S::HIDDEN, EPS, stream(d)), "final norm");
  quant::Nvfp4GemvArgs g;
  g.w = head_.w[d];
  g.scales = head_.s[d];
  g.scale = head_.scale;
  g.x = a.h;
  g.y = a.logits;
  g.rows = head_.rows[d];
  g.cols = head_.cols;
  check(quant::nvfp4_gemv(g, stream(d)), "lm_head half");
  check(dense::argmax(a.logits, head_.rows[d], argmax_dev_[d], argmax_val_dev_[d], stream(d)), "argmax");
  if (step_trace_ && d == 0) {
    // Dump the chain: residual x, normed h, first logits — one line per step, for the collapse hunt.
    float hx[3], hh[3], hl[3];
    check(cudaSetDevice(dev0_), "dbg dev");
    check(cudaMemcpy(hx, a.x, 12, cudaMemcpyDeviceToHost), "dbg x");
    check(cudaMemcpy(hh, a.h, 12, cudaMemcpyDeviceToHost), "dbg h");
    check(cudaMemcpy(hl, a.logits, 12, cudaMemcpyDeviceToHost), "dbg logits");
    std::printf("[dbg] pos %d x %.4f %.4f %.4f | h %.4f %.4f %.4f | logits %.4f %.4f %.4f\n", pos,
                hx[0], hx[1], hx[2], hh[0], hh[1], hh[2], hl[0], hl[1], hl[2]);
    std::fflush(stdout);
  }
  check(cudaMemcpyAsync(argmax_host_ + d, argmax_dev_[d], 4, cudaMemcpyDeviceToHost, stream(d)),
        "argmax idx copy");
  check(cudaMemcpyAsync(argmax_val_host_ + d, argmax_val_dev_[d], 4, cudaMemcpyDeviceToHost, stream(d)),
        "argmax val copy");
}

void Decoder::body(int token, int pos) {
  for (int d = 0; d < 2; ++d) {
    use(d);
    check(embed_row(d, token, acts_[d].x, stream(d)), "embedding");
  }
  if (step_trace_) {
    float ev[3];
    check(cudaSetDevice(dev0_), "dbg dev");
    check(cudaMemcpy(ev, acts_[0].x, 12, cudaMemcpyDeviceToHost), "dbg embed");
    std::printf("[dbg] pos %d embed token %d x %.6f %.6f %.6f\n", pos, token, ev[0], ev[1], ev[2]);
    std::fflush(stdout);
  }
  for (int l = 0; l < S::LAYERS; ++l) {
    if (step_trace_) std::printf("[step] token pos=%d layer %d %s\n", pos, l, is_full_layer(l) ? "full" : "linear"), std::fflush(stdout);
    if (is_full_layer(l)) full_layer(l, pos);
    else linear_layer(l, pos);
    if (capture_layer_ >= 0 && l == capture_layer_) {
      // Mark only — the copy happens in step() AFTER both streams sync: card 0's work runs on the
      // non-blocking s0_, and a synchronous default-stream memcpy would not be ordered against it.
      capture_hit_ = true;
      return;
    }
    if (step_trace_ && (l == 0 || l == 1 || l == 3 || l == 63)) {
      float xv[3], norm = 0.0f;
      check(cudaSetDevice(dev0_), "dbg dev");
      check(cudaMemcpy(xv, acts_[0].x, 12, cudaMemcpyDeviceToHost), "dbg layer x");
      for (int i = 0; i < 3; ++i) norm += xv[i] * xv[i];
      std::printf("[dbg] pos %d after layer %d x %.6f %.6f %.6f\n", pos, l, xv[0], xv[1], xv[2]);
      (void)norm;
      std::fflush(stdout);
    }
    if (step_trace_) {  // drain both cards so a faulting kernel is attributed to its layer
      cudaError_t e0, e1;
      cudaSetDevice(dev0_);
      e0 = cudaStreamSynchronize(s0_);
      cudaSetDevice(dev1_);
      e1 = cudaStreamSynchronize(s1_);
      if (e0 != cudaSuccess || e1 != cudaSuccess)
        throw StepError("layer " + std::to_string(l) + ": " +
                        cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
    }
  }
  for (int d = 0; d < 2; ++d) {
    use(d);
    head_card(d, pos);
  }
}

// ---------------------------------------------------------------------------------------------- graphs

bool Decoder::prepare_graph(int d, std::string* error) {
  (void)error;
  if (token_dev_[d] != nullptr) return true;
  check(cudaSetDevice(graph_device(d)), "graph token device");
  check(cudaMalloc(reinterpret_cast<void**>(&token_dev_[d]), sizeof(int)), "graph token int");
  owned_.emplace_back(graph_device(d), token_dev_[d]);
  return true;
}

void Decoder::enqueue_graph_card(int d, int pos, GraphCapture* cap) {
  // One card's whole step, in the eager path's per-card relative order. No use(d) inside: the
  // capture window belongs to this card's stream and the caller holds its device current. The
  // embedding reads the token from token_dev_[d], so one graph serves every token; the position is
  // an argument the capture records and qwen_graph_run rewrites per replay (decode_graph.h).
  capturing_ = true;
  cap_rounds_ = 0;
  const Acts& a = acts_[d];
  check(embed_row_dev(d, token_dev_[d], a.x, stream(d)), "graph embedding");
  for (int l = 0; l < S::LAYERS; ++l) {
    norm_in_card(d, l);
    if (is_full_layer(l)) {
      attn_proj_card(d, l);
      attn_body_card(d, l, pos, l / FULL_ATTENTION_INTERVAL, cap);
    } else {
      int lin = 0;
      for (int i = 0; i < l; ++i) lin += is_full_layer(i) ? 0 : 1;
      gdn_qkv_card(d, l);
      gdn_body_card(d, l, lin);
    }
    mlp_up_card(d, l);
    mlp_down_card(d, l);
    mlp_res_card(d, l);
  }
  head_card(d, pos);
  capturing_ = false;
}

bool Decoder::build_graphs(std::string* error) {
  for (int d = 0; d < 2; ++d) {
    if (!qwen_graph_build(&graphs_[d], *this, d, error)) {
      qwen_graph_free(&graphs_[0]);
      qwen_graph_free(&graphs_[1]);
      return false;
    }
  }
  check(cudaSetDevice(dev0_), "graph build restore");
  return true;
}


namespace {
// Layer-residual dumper for the step_chunk audit. One record per (tag, layer, row0): u32 layer,
// u32 row0, u32 rows, u32 pitch, then rows x pitch floats (span 0's stream, where every
// card-symmetric value lands identically). Pitch is the buffer's real row width — the stage
// records ride qkvz (WQKV) and gout (LIN_VALUE_DIM_TOT), not HIDDEN; a fixed-HIDDEN read aliased
// garbage across rows (audit4 forensics, 2026-11-30). Env QWEN38_CHUNK_DUMP=<prefix> enables;
// files are <prefix>.<tag>.
void dump_layers(const char* tag, int layer, const float* x, int row0, int rows, int dev,
                 int pitch = S::HIDDEN) {
  const char* pre = std::getenv("QWEN38_CHUNK_DUMP");
  if (!pre || rows <= 0) return;
  std::string nm = std::string(pre) + "." + tag;
  FILE* f = std::fopen(nm.c_str(), "ab");
  if (!f) return;
  std::vector<float> host(std::size_t(rows) * pitch);
  cudaSetDevice(dev);
  cudaDeviceSynchronize();  // streams are non-blocking: a null-stream copy would race the computes
  cudaMemcpy(host.data(), x, sizeof(float) * host.size(), cudaMemcpyDeviceToHost);
  unsigned int l = unsigned(layer), r0 = unsigned(row0), rn = unsigned(rows), rp = unsigned(pitch);
  std::fwrite(&l, 4, 1, f);
  std::fwrite(&r0, 4, 1, f);
  std::fwrite(&rn, 4, 1, f);
  std::fwrite(&rp, 4, 1, f);
  std::fwrite(host.data(), 4, host.size(), f);
  std::fclose(f);
}
}  // namespace

bool Decoder::ensure_batch_scratch(std::string* error) {
  try {
    for (int d = 0; d < 2; ++d) {
      const int dev = d == 0 ? dev0_ : dev1_;
      check(cudaSetDevice(dev), "batch scratch device");
      BatchActs& b = batch_[d];
      auto a = [&](float** p, std::size_t floats) {
        const std::size_t bytes = floats * 4;
        const cudaError_t st = cudaMalloc(reinterpret_cast<void**>(p), bytes);
        if (st != cudaSuccess) {
          // Name the request and the headroom, not just the error: at deep --max-ctx the KV cache has
          // already taken the memory, and "out of memory" alone does not say how far short the run is
          // (T-20261204-10 needs the residual to size the fix).
          std::size_t fr = 0, tot = 0;
          cudaMemGetInfo(&fr, &tot);
          const std::string msg = "batch scratch alloc: wanted " + std::to_string(bytes >> 20) +
                                  " MiB, " + std::to_string(fr >> 20) + " MiB free of " +
                                  std::to_string(tot >> 20) + " MiB on card " + std::to_string(dev);
          check(st, msg.c_str());
        }
        owned_.emplace_back(dev, static_cast<void*>(*p));
      };
      auto ai = [&](int** p, std::size_t count) {
        check(cudaMalloc(reinterpret_cast<void**>(p), count * sizeof(int)), "batch scratch alloc");
        owned_.emplace_back(dev, static_cast<void*>(*p));
      };
      const int K = kBatchMax;
      // qkvz/qkv2/gq/gk/gv/gout/head-gate sizing goes through the gdn_* helpers (half 4): card-
      // width under QWEN38_GDN_SPLIT, full otherwise — matching the step_batch walk exactly.
      const int WQGATE = Q_PROJ_ROWS + 2 * S::KV_DIM;
      a(&b.x, std::size_t(K) * S::HIDDEN);
      a(&b.hshift, (std::size_t(K) + 1) * S::HIDDEN);
      a(&b.h, std::size_t(K) * S::HIDDEN);
      a(&b.h2, std::size_t(K) * S::HIDDEN);
      a(&b.y, std::size_t(K) * S::HIDDEN);
      a(&b.qkvz, std::size_t(K) * gdn_wqkv());
      a(&b.qkv2, std::size_t(K) * gdn_conv_dim());
      a(&b.gq, std::size_t(K) * gdn_kdim_tot());
      a(&b.gk, std::size_t(K) * gdn_kdim_tot());
      a(&b.gv, std::size_t(K) * gdn_vdim_tot());
      a(&b.a, std::size_t(K) * gdn_heads());
      a(&b.b, std::size_t(K) * gdn_heads());
      a(&b.beta, std::size_t(K) * gdn_heads());
      a(&b.g, std::size_t(K) * gdn_heads());
      a(&b.gout, std::size_t(K) * gdn_vdim_tot());
      a(&b.qgate, std::size_t(K) * WQGATE);
      a(&b.q, std::size_t(K) * S::Q_DIM);
      a(&b.gate, std::size_t(K) * S::Q_DIM);
      a(&b.kn, std::size_t(K) * S::KV_DIM);
      a(&b.vn, std::size_t(K) * S::KV_DIM);
      a(&b.attn, std::size_t(K) * S::Q_DIM);
      a(&b.gateup, std::size_t(K) * 2 * S::INTERMEDIATE);
      a(&b.inter, std::size_t(K) * S::INTERMEDIATE);
      a(&b.logits, std::size_t(K) * (VOCAB / 2));
      // Sized by attn_splits_, never kMaxSplits: a QWEN38_SPLITS pin escapes the wave cap and the kernels
      // index partial[h_local * splits + split] (a 70-pin on the default 64-sizing wrote ~590 KB past the
      // allocation in the 2026-11-29 A/B and the ids gates still passed — silent heap straddle). The
      // SplitState alloc in init already follows this rule; this one must too.
      check(cudaMalloc(reinterpret_cast<void**>(&b.bpartial),
                       std::size_t(S::HEADS / 2) * std::size_t(std::max(attn_splits_, attn_splits_deep_)) *
                           sizeof(attn::BatchSplitState)),
            "batch partial alloc");
      owned_.emplace_back(dev, static_cast<void*>(b.bpartial));
      // 4-D row snapshots: state after each verify row, per linear layer, sized to the rollback
      // window kSnapWin (accept depths beyond it fall back to checkpoint+replay in the driver).
      const std::size_t statelen = std::size_t(gdn_heads()) * LIN_KEY_DIM * LIN_VALUE_DIM;
      a(&b.gsnaps, std::size_t(NUM_LINEAR_LAYERS) * kSnapWin * statelen);
      a(&b.csnaps, std::size_t(NUM_LINEAR_LAYERS) * kSnapWin * (CONV_K - 1) * gdn_conv_dim());
      ai(&b.ids, K);
      ai(&b.argmax, K);
      a(&b.argmax_val, K);
    }
    check(cudaSetDevice(dev0_), "batch pinned device");
    check(cudaMallocHost(reinterpret_cast<void**>(&batch_[0].next_host), 2 * kBatchMax * sizeof(int)),
          "batch pinned ids");
    check(cudaMallocHost(reinterpret_cast<void**>(&batch_[0].next_val_host), 2 * kBatchMax * sizeof(float)),
          "batch pinned vals");
    batch_[1].next_host = batch_[0].next_host + kBatchMax;
    batch_[1].next_val_host = batch_[0].next_val_host + kBatchMax;
    batch_ready_ = true;
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::ensure_checkpoint(std::string* error) {
  if (ckpt_state_[0] && ckpt_state_[1]) return true;
  try {
    const std::size_t state_f = gdn_state_f();  // card-sized under the split (half 4)
    const std::size_t conv_f = gdn_conv_f();
    for (int d = 0; d < 2; ++d) {
      const int dev = d == 0 ? dev0_ : dev1_;
      check(cudaSetDevice(dev), "ckpt device");
      check(cudaMalloc(reinterpret_cast<void**>(&ckpt_state_[d]), state_f * 4), "ckpt state alloc");
      owned_.emplace_back(dev, static_cast<void*>(ckpt_state_[d]));
      check(cudaMalloc(reinterpret_cast<void**>(&ckpt_conv_[d]), conv_f * 4), "ckpt conv alloc");
      owned_.emplace_back(dev, static_cast<void*>(ckpt_conv_[d]));
    }
    check(cudaSetDevice(dev0_), "ckpt restore device");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

// One D2D pair each way per span; ~157 MB each copy, ~0.35 ms per span at streaming bandwidth, the two
// cards' copies run on their own streams (MoE pack's measured checkpoint cost, same shape of buffer).
void Decoder::checkpoint_gdn() {
  // Lazy ring: callers (the k=4 test driver included) may snapshot a boundary without first calling
  // ensure_checkpoint; the 2026-11-30 speck line aborted on a null dst when it tried.
  std::string eerr;
  if (!ensure_checkpoint(&eerr)) throw StepError("decoder: checkpoint ring: " + eerr);
  const std::size_t state_f = gdn_state_f();  // card-sized under the split (half 4)
  const std::size_t conv_f = gdn_conv_f();
  for (int d = 0; d < 2; ++d) {
    use(d);
    check(cudaMemcpyAsync(ckpt_state_[d], acts_[d].gdn_state, state_f * 4, cudaMemcpyDeviceToDevice,
                          stream(d)), "ckpt state");
    check(cudaMemcpyAsync(ckpt_conv_[d], acts_[d].conv_state, conv_f * 4, cudaMemcpyDeviceToDevice,
                          stream(d)), "ckpt conv");
  }
  use(0);
}

void Decoder::restore_gdn() {
  const std::size_t state_f = gdn_state_f();  // card-sized under the split (half 4)
  const std::size_t conv_f = gdn_conv_f();
  for (int d = 0; d < 2; ++d) {
    use(d);
    check(cudaMemcpyAsync(acts_[d].gdn_state, ckpt_state_[d], state_f * 4, cudaMemcpyDeviceToDevice,
                          stream(d)), "restore state");
    check(cudaMemcpyAsync(acts_[d].conv_state, ckpt_conv_[d], conv_f * 4, cudaMemcpyDeviceToDevice,
                          stream(d)), "restore conv");
  }
  use(0);
}

// 4-D rollback: restore the linear-layer state + conv history to "just after verify row a" from the
// scan's own snapshots (96 D2D copies, ~157 MB, ~0.35 ms) — no checkpoint, no replay. Returns false
// when a is outside the snapshot window; the caller then falls back to restore_gdn + replay.
bool Decoder::restore_gdn_row(int a) {
  if (a >= kSnapWin) return false;
  // Card strides under the GDN split — these MUST match the writers (gdn_recurrent_steps/conv use
  // runtime v_heads/conv_dim) and the per-lin bases in step_batch, or a rollback row lands wrong.
  const std::size_t statelen = std::size_t(gdn_heads()) * LIN_KEY_DIM * LIN_VALUE_DIM;
  const std::size_t convlen = std::size_t(CONV_K - 1) * gdn_conv_dim();
  for (int d = 0; d < 2; ++d) {
    use(d);
    for (int lin = 0; lin < NUM_LINEAR_LAYERS; ++lin) {
      check(cudaMemcpyAsync(acts_[d].gdn_state + std::size_t(lin) * statelen,
                            batch_[d].gsnaps + (std::size_t(lin) * kSnapWin + a) * statelen,
                            statelen * 4, cudaMemcpyDeviceToDevice, stream(d)), "row snap state");
      check(cudaMemcpyAsync(acts_[d].conv_state + std::size_t(lin) * convlen,
                            batch_[d].csnaps + (std::size_t(lin) * kSnapWin + a) * convlen,
                            convlen * 4, cudaMemcpyDeviceToDevice, stream(d)), "row snap conv");
    }
  }
  use(0);
  return true;
}

bool Decoder::reset_states(std::string* error) {
  rope_delta_ = 0;  // a cold conversation has no image-shifted rope
  // Cold-turn reset (model/generator.cpp): zero the recurrent state on both spans; card-sized under
  // the GDN split (gdn_state_f/gdn_conv_f), full otherwise. KV/drafter rows are overwritten by the
  // next prefill before any read - untouched here.
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "reset set device");
    check(cudaMemset(acts_[d].gdn_state, 0, gdn_state_f() * 4), "reset gdn state");
    check(cudaMemset(acts_[d].conv_state, 0, gdn_conv_f() * 4), "reset conv state");
  }
  use(0);
  return true;
}

void Decoder::gb(int d, const TpMatmul& m, const float* x, int xs, float* y, int ys, int rows, int n) {
  const cudaStream_t st = stream(d);
  const float* xr = x + m.span_begin[d];
  if (m.nvfp4()) {
    kernels::Nvfp4GemvBatchArgs g;
    g.w = m.w[d];
    g.scales = m.s[d];
    g.scale = m.scale;
    g.x = xr;
    g.y = y;
    g.rows = rows;
    g.cols = m.span_cols;
    g.n = n;
    g.x_stride = xs;
    g.y_stride = ys;
    check(kernels::nvfp4_gemv_batch(g, st), "batch nvfp4 gemv");
    return;
  }
  kernels::Fp8GemvBatchArgs g;
  g.w = m.w[d];
  g.scale = m.scale;
  g.x = xr;
  g.y = y;
  g.rows = rows;
  g.cols = m.span_cols;
  g.n = n;
  g.x_stride = xs;
  g.y_stride = ys;
  check(kernels::fp8_gemv_batch(g, st), "batch fp8 gemv");
}

namespace {
// One qgate row block's k/v parts into the contiguous [n, KV_DIM] rows the batch attention expects.
__global__ __launch_bounds__(256) void qgate_gather_kernel(const float* qgate, float* kn, float* vn, int n,
                                                           int row_pitch, int k_off, int kv_dim) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * 2 * kv_dim) return;
  const int t = i / (2 * kv_dim);
  const int j = i - t * 2 * kv_dim;
  const int kv = j >= kv_dim;
  const int e = kv ? j - kv_dim : j;
  const float v = qgate[std::size_t(t) * row_pitch + k_off + kv * kv_dim + e];
  (kv ? vn : kn)[std::size_t(t) * kv_dim + e] = v;
}
}  // namespace

void Decoder::enqueue_batch_card(int d, int n, int pos, int splits, bool use_mma, GraphCapture* cap) {
  (void)use_mma;
  capturing_ = true;
  cap_rounds_ = 0;
  const bool gs = gdn_split_;
  const int vheads = gs ? S::LIN_VALUE_HEADS / 2 : S::LIN_VALUE_HEADS;
  const int convd = gs ? S::LIN_CONV_DIM / 2 : S::LIN_CONV_DIM;
  const int vdim_tot = gs ? S::LIN_VALUE_DIM_TOT / 2 : S::LIN_VALUE_DIM_TOT;
  const int WQKV = gs ? (S::LIN_CONV_DIM + S::LIN_VALUE_DIM_TOT) / 2
                      : S::LIN_CONV_DIM + S::LIN_VALUE_DIM_TOT;
  constexpr int QPR = Q_PROJ_ROWS / 2;
  constexpr int KVD = S::KV_DIM / 2;
  constexpr int QH = S::HEADS / 2;
  constexpr int KVH = S::KV_HEADS / 2;
  constexpr int WQGATE = QPR + 2 * KVD;
  constexpr int IHALF = S::INTERMEDIATE / 2;
  const bool fused_ring = (S::HIDDEN == 5120);
  const cudaStream_t st = stream(d);
  Decoder::BatchActs& b = batch_[d];

  auto cap_round_add_norm = [&](const float* partial, float* x, const float* nw, float* norm_out) {
    const int slot = (cap_rounds_++) % ring_.slots();
    check(ring_.post_sum_add_rmsnorm_rows(d, slot, partial, x, nw, norm_out, n, EPS, st),
          "bg fused round+add+norm");
  };

  check(embed_rows(d, b.ids, b.x, n, st), "bg embed");
  if (fused_ring) {
    check(kernels::rms_norm_rows(b.x, layers_[0].input_norm[d], b.h, n, S::HIDDEN, EPS, st), "bg input norm 0");
  }
  int lin = 0;
  for (int l = 0; l < S::LAYERS; ++l) {
    const TpLayer& t = layers_[l];
    if (!fused_ring) {
      check(kernels::rms_norm_rows(b.x, t.input_norm[d], b.h, n, S::HIDDEN, EPS, st), "bg input norm");
    }
    if (is_full_layer(l)) {
      const int cache = l / FULL_ATTENTION_INTERVAL;
      gb(d, t.q_proj, b.h, S::HIDDEN, b.qgate, WQGATE, QPR, n);
      gb(d, t.k_proj, b.h, S::HIDDEN, b.qgate + QPR, WQGATE, KVD, n);
      gb(d, t.v_proj, b.h, S::HIDDEN, b.qgate + QPR + KVD, WQGATE, KVD, n);
      qgate_gather_kernel<<<(n * 2 * KVD + 255) / 256, 256, 0, st>>>(b.qgate, b.kn, b.vn, n, WQGATE, QPR, KVD);
      check(cudaGetLastError(), "bg qgate gather");
      check(attn::split_q_gate_rows(b.qgate, b.q, b.gate, n, QH, HEAD_DIM, WQGATE, st), "bg split");
      kernels::QkNormRopeRowsArgs rope;
      rope.q = b.q;
      rope.k = b.kn;
      rope.q_weight = t.q_norm[d];
      rope.k_weight = t.k_norm[d];
      rope.pos0 = pos + rope_delta_;
      rope.n = n;
      rope.eps = EPS;
      rope.q_heads = QH;
      rope.kv_heads = KVH;
      cap->begin(st);
      check(kernels::qk_norm_rope_rows(rope, st), "bg rope rows");
      cap->end(st, &rope, sizeof(rope), offsetof(kernels::QkNormRopeRowsArgs, pos0));

      kernels::BatchAttnArgs ba;
      ba.q = b.q;
      ba.k_new = b.kn;
      ba.v_new = b.vn;
      ba.k_cache = acts_[d].kv_k[cache];
      ba.v_cache = acts_[d].kv_v[cache];
      ba.kv_type_k = kv_type_k_;
      ba.kv_type_v = kv_type_v_;
      ba.out = b.attn;
      ba.pos0 = pos;
      ba.max_pos = max_pos_;
      ba.cache_rows = max_pos_;
      ba.head_begin = d * QH;
      ba.head_count = QH;
      ba.kv_heads = KVH;
      ba.kv_head_base = d * KVH;
      ba.q_stride_heads = QH;
      ba.kv_stride_heads = KVH;
      ba.partial = b.bpartial;
      ba.n = n;
      ba.splits = splits;
      cap->begin(st);
      check(kernels::batch_attention_store_k(ba, st), "bg store k");
      cap->end(st, &ba, sizeof(ba), offsetof(kernels::BatchAttnArgs, pos0));
      cap->begin(st);
      check(kernels::batch_attention_store_v(ba, st), "bg store v");
      cap->end(st, &ba, sizeof(ba), offsetof(kernels::BatchAttnArgs, pos0));
      cap->begin(st);
      check(kernels::batch_attention_verify_only(ba, st), "bg verify");
      cap->end(st, &ba, sizeof(ba), offsetof(kernels::BatchAttnArgs, pos0));
      check(kernels::batch_attention_combine(ba, st), "bg combine");
      check(attn::output_gate_rows(b.attn, b.gate, n, QH * HEAD_DIM, QH * HEAD_DIM, QH * HEAD_DIM, st),
            "bg outgate");
      gb(d, t.o_proj, b.attn, QH * HEAD_DIM, b.y, S::HIDDEN, S::HIDDEN, n);
      if (fused_ring) cap_round_add_norm(b.y, b.x, t.post_norm[d], b.h2);
      else round(d, b.y, n * S::HIDDEN);
    } else {
      gb(d, t.in_qkv, b.h, S::HIDDEN, b.qkvz, WQKV, convd, n);
      gb(d, t.in_z, b.h, S::HIDDEN, b.qkvz + convd, WQKV, vdim_tot, n);
      if (!gs) round(d, b.qkvz, n * WQKV);
      kernels::GdnAbGatesRowsArgs ab;
      ab.w_a = t.in_a[d];
      ab.w_b = t.in_b[d];
      ab.h = b.h;
      ab.dt_bias = t.dt_bias[d];
      ab.a_log = t.a_log[d];
      ab.beta = b.beta;
      ab.g = b.g;
      ab.heads = vheads;
      ab.hidden = S::HIDDEN;
      ab.rows = n;
      check(kernels::gdn_ab_gates_rows(ab, st), "bg ab gates");
      kernels::ConvStepsArgs conv;
      conv.x = b.qkvz;
      conv.x_stride = WQKV;
      conv.weight = t.conv_w[d];
      conv.history = acts_[d].conv_state + std::size_t(lin) * (CONV_K - 1) * convd;
      conv.y = b.qkv2;
      conv.conv_dim = convd;
      conv.n = n;
      conv.snaps = b.csnaps + std::size_t(lin) * kSnapWin * (CONV_K - 1) * convd;
      conv.snap_end = n - 1 < kSnapWin ? n - 1 : kSnapWin;
      check(kernels::conv_silu_steps(conv, st), "bg conv");
      kernels::GatherQkvRowsArgs gg;
      gg.qkv = b.qkv2;
      gg.q = b.gq;
      gg.k = b.gk;
      gg.v = b.gv;
      gg.key_heads = gs ? LIN_KEY_HEADS / 2 : LIN_KEY_HEADS;
      gg.key_dim = LIN_KEY_DIM;
      gg.value_heads = vheads;
      gg.value_dim = LIN_VALUE_DIM;
      gg.rows = n;
      gg.qkv_stride = convd;
      gg.grouped = false;
      check(kernels::gather_qkv_rows(gg, st), "bg gather qkv");
      kernels::GdnStepsArgs step;
      step.q = b.gq;
      step.k = b.gk;
      step.v = b.gv;
      step.beta = b.beta;
      step.g = b.g;
      step.state = acts_[d].gdn_state + std::size_t(lin) * vheads * LIN_KEY_DIM * LIN_VALUE_DIM;
      step.out = b.gout;
      step.v_heads = vheads;
      step.n = n;
      step.snaps = b.gsnaps + std::size_t(lin) * kSnapWin * vheads * LIN_KEY_DIM * LIN_VALUE_DIM;
      step.snap_end = n - 1 < kSnapWin ? n - 1 : kSnapWin;
      check(kernels::gdn_recurrent_steps(step, st), "bg gdn scan");
      kernels::GatedNormRowsArgs norm;
      norm.x = b.gout;
      norm.z = b.qkvz + convd;
      norm.z_stride = WQKV;
      norm.weight = t.gdn_norm[d];
      norm.heads = vheads;
      norm.v_dim = LIN_VALUE_DIM;
      norm.rows = n;
      norm.eps = EPS;
      check(kernels::gated_norm_rows(norm, st), "bg gated norm");
      gb(d, t.out_proj, b.gout, vdim_tot, b.y, S::HIDDEN, S::HIDDEN, n);
      if (fused_ring) cap_round_add_norm(b.y, b.x, t.post_norm[d], b.h2);
      else round(d, b.y, n * S::HIDDEN);
      ++lin;
    }
    if (!fused_ring) {
      check(attn::axpy(b.x, b.y, 1.0f, std::size_t(n) * S::HIDDEN, st), "bg attn res");
      check(kernels::rms_norm_rows(b.x, t.post_norm[d], b.h2, n, S::HIDDEN, EPS, st), "bg post norm");
    }
    if (t.gate.nvfp4() && t.up.nvfp4() && (S::HIDDEN % 512 == 0)) {
      kernels::Nvfp4GateUpSiluBatchArgs gu;
      gu.gw = t.gate.w[d];
      gu.gs = t.gate.s[d];
      gu.gscale = t.gate.scale;
      gu.uw = t.up.w[d];
      gu.us = t.up.s[d];
      gu.uscale = t.up.scale;
      gu.x = b.h2;
      gu.y = b.inter + d * IHALF;
      gu.rows = IHALF;
      gu.cols = S::HIDDEN;
      gu.n = n;
      gu.x_stride = S::HIDDEN;
      gu.y_stride = S::INTERMEDIATE;
      check(kernels::nvfp4_gate_up_silu_batch(gu, st), "bg gate+up+silu");
    } else {
      gb(d, t.gate, b.h2, S::HIDDEN, b.gateup, S::INTERMEDIATE, IHALF, n);
      gb(d, t.up, b.h2, S::HIDDEN, b.gateup + IHALF, S::INTERMEDIATE, IHALF, n);
      check(attn::silu_mul_rows(b.inter, b.gateup, n, IHALF, S::INTERMEDIATE, d * IHALF, S::INTERMEDIATE, st),
            "bg silu");
    }
    gb(d, t.down, b.inter, S::INTERMEDIATE, b.y, S::HIDDEN, S::HIDDEN, n);
    if (fused_ring) {
      const float* nw = (l + 1 < S::LAYERS) ? layers_[l + 1].input_norm[d] : final_norm_[d];
      cap_round_add_norm(b.y, b.x, nw, b.h);
    } else {
      round(d, b.y, n * S::HIDDEN);
      check(attn::axpy(b.x, b.y, 1.0f, std::size_t(n) * S::HIDDEN, st), "bg mlp res");
    }
  }
  if (!fused_ring) {
    check(kernels::rms_norm_rows(b.x, final_norm_[d], b.h, n, S::HIDDEN, EPS, st), "bg final norm");
  }
  kernels::Nvfp4GemvBatchArgs g;
  g.w = head_.w[d];
  g.scales = head_.s[d];
  g.scale = head_.scale;
  g.x = b.h;
  g.y = b.logits;
  g.rows = head_.rows[d];
  g.cols = S::HIDDEN;
  g.n = n;
  g.y_stride = head_.rows[d];
  check(kernels::nvfp4_gemv_batch(g, st), "bg head");
  check(kernels::argmax_rows(b.logits, n, head_.rows[d], b.argmax, b.argmax_val, st), "bg argmax");
  check(cudaMemcpyAsync(batch_[d].next_host, b.argmax, n * sizeof(int), cudaMemcpyDeviceToHost, st), "bg next ids");
  check(cudaMemcpyAsync(batch_[d].next_val_host, b.argmax_val, n * sizeof(float), cudaMemcpyDeviceToHost, st),
        "bg next vals");
  capturing_ = false;
}

std::array<CardGraph, 2>* Decoder::batch_graph_for(int n, int pos, int splits, bool use_mma) {
  if (!batch_graph_on_) return nullptr;
  const std::uint64_t key = (std::uint64_t(n) << 16) | (std::uint64_t(splits) << 1) | std::uint64_t(use_mma ? 1 : 0);
  auto it = batch_graphs_.find(key);
  if (it != batch_graphs_.end()) return &it->second;
  try {
    auto& pair = batch_graphs_[key];
    for (int d = 0; d < 2; ++d) {
      CardGraph& g = pair[std::size_t(d)];
      g.card = d;
      use(d);
      const cudaStream_t st = stream(d);
      check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "bg begin capture");
      cudaGraph_t gr = nullptr;
      GraphCapture cap;
      try {
        enqueue_batch_card(d, n, pos, splits, use_mma, &cap);
      } catch (...) {
        capturing_ = false;
        if (cudaStreamEndCapture(st, &gr) == cudaSuccess && gr) cudaGraphDestroy(gr);
        throw;
      }
      check(cudaStreamEndCapture(st, &gr), "bg end capture");
      if (cap.pos_nodes() != 4 * S::NUM_FULL_LAYERS) {
        cudaGraphDestroy(gr);
        throw StepError("batch graph pos nodes mismatch: got " + std::to_string(cap.pos_nodes()));
      }
      g.graph = gr;
      check(cudaGraphInstantiate(&g.exec, gr, 0), "bg instantiate");
      g.pos_nodes = cap.take_pos_nodes();
      check(cudaGraphUpload(g.exec, st), "bg upload");
    }
    use(0);
    std::fprintf(stderr, "[qwen38] batch graph captured: n=%d splits=%d mma=%d (%zu+%zu pos-patched nodes)\n",
                 n, splits, int(use_mma), pair[0].pos_nodes.size(), pair[1].pos_nodes.size());
    std::fflush(stderr);
    return &pair;
  } catch (const std::exception& e) {
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(d == 0 ? dev0_ : dev1_);
      qwen_graph_free(&batch_graphs_[key][std::size_t(d)]);
    }
    batch_graphs_.erase(key);
    cudaSetDevice(dev0_);
    batch_graph_on_ = false;
    std::fprintf(stderr, "[qwen38] batch graph off, running eager: %s\n", e.what());
    std::fflush(stderr);
    return nullptr;
  }
}

bool Decoder::batch_graph_run(std::array<CardGraph, 2>* pair, const int* ids, int n, int pos, int* next,
                              std::string* error) {
  try {
    for (int d = 0; d < 2; ++d) {
      use(d);
      std::string perr;
      if (!qwen_graph_patch_positions(&(*pair)[std::size_t(d)], pos, &perr, rope_delta_))
        throw StepError("batch graph patch: " + perr);
      const cudaStream_t st = stream(d);
      check(cudaMemcpyAsync(batch_[d].ids, ids, n * sizeof(int), cudaMemcpyHostToDevice, st), "bg ids");
      check(cudaGraphLaunch((*pair)[std::size_t(d)].exec, st), "bg launch");
    }
    use(0);
    check(cudaStreamSynchronize(s0_), "bg sync 0");
    use(1);
    check(cudaStreamSynchronize(s1_), "bg sync 1");
    use(0);
    for (int j = 0; j < n; ++j) {
      const int win = batch_[1].next_val_host[j] > batch_[0].next_val_host[j] ? 1 : 0;
      next[j] = batch_[win].next_host[j] + (win ? head_.rows[0] : 0);
    }
    ++graph_replays_;
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::step_batch(const int* ids, int n, int pos, int* next, std::string* error) {
  try {
    if (!ids || !next) throw StepError("step_batch: null argument");
    if (n < 1 || n > kBatchMax) throw StepError("step_batch: n outside 1..8");
    if (pos < 0 || pos + n > max_pos_) throw StepError("step_batch: positions outside the cache");
    if (step_trace_ || nocoll_ || capturing_) throw StepError("step_batch: not available in trace/nocoll/capture");
    if (!batch_ready_ && !ensure_batch_scratch(error)) return false;
    capture_hit_ = false;

    if (batch_graph_on_ && !std::getenv("QWEN38_CHUNK_DUMP")) {
      kernels::BatchAttnArgs probe;
      probe.pos0 = pos;
      probe.n = n;
      probe.max_pos = max_pos_;
      probe.head_begin = 0;
      probe.head_count = S::HEADS / 2;
      probe.kv_heads = S::KV_HEADS / 2;
      probe.kv_head_base = 0;
      const bool use_mma = kernels::batch_verify_wants_mma(probe);
      const int splits = use_mma ? attn_splits_deep_ : attn_splits_;
      if (auto* pair = batch_graph_for(n, pos, splits, use_mma)) {
        return batch_graph_run(pair, ids, n, pos, next, error);
      }
    }
    // follow the card block [q_h|k_h|v_h|z_h]; scratch buffers stay full-size.
    const bool gs = gdn_split_;
    const int vheads = gs ? S::LIN_VALUE_HEADS / 2 : S::LIN_VALUE_HEADS;
    const int convd = gs ? S::LIN_CONV_DIM / 2 : S::LIN_CONV_DIM;
    const int vdim_tot = gs ? S::LIN_VALUE_DIM_TOT / 2 : S::LIN_VALUE_DIM_TOT;
    const int WQKV = gs ? (S::LIN_CONV_DIM + S::LIN_VALUE_DIM_TOT) / 2
                        : S::LIN_CONV_DIM + S::LIN_VALUE_DIM_TOT;
    constexpr int QPR = Q_PROJ_ROWS / 2;
    constexpr int KVD = S::KV_DIM / 2;
    constexpr int QH = S::HEADS / 2;
    constexpr int KVH = S::KV_HEADS / 2;
    constexpr int WQGATE = QPR + 2 * KVD;

    const bool fused_ring = (S::HIDDEN == 5120);
    auto round_add_norm = [&](int d, const float* partial, float* x, const float* nw, float* norm_out) {
      const int seq = rounds_ / 2;
      const int slot = seq % ring_.slots();
      check(ring_.post_sum_add_rmsnorm_rows(d, slot, partial, x, nw, norm_out, n, EPS, stream(d)),
            "b fused round+add+norm");
      ++rounds_;
    };

    for (int d = 0; d < 2; ++d) {
      use(d);
      check(cudaMemcpyAsync(batch_[d].ids, ids, n * sizeof(int), cudaMemcpyHostToDevice, stream(d)),
            "ids stage");
      check(embed_rows(d, batch_[d].ids, batch_[d].x, n, stream(d)),
            "batch embed");
      if (fused_ring) {
        check(kernels::rms_norm_rows(batch_[d].x, layers_[0].input_norm[d], batch_[d].h, n, S::HIDDEN, EPS,
                                     stream(d)),
              "b input norm 0");
      }
    }

    int lin = 0;
    for (int l = 0; l < S::LAYERS; ++l) {
      const TpLayer& t = layers_[l];
      const bool full = is_full_layer(l);
      if (!fused_ring) {
        for (int d = 0; d < 2; ++d) {
          use(d);
          check(kernels::rms_norm_rows(batch_[d].x, t.input_norm[d], batch_[d].h, n, S::HIDDEN, EPS,
                                       stream(d)), "b input norm");
        }
      }
      if (full) {
        const int cache = l / FULL_ATTENTION_INTERVAL;
        for (int d = 0; d < 2; ++d) {
          use(d);
          Decoder::BatchActs& b = batch_[d];
          const cudaStream_t st = stream(d);
          gb(d, t.q_proj, b.h, S::HIDDEN, b.qgate, WQGATE, QPR, n);
          gb(d, t.k_proj, b.h, S::HIDDEN, b.qgate + QPR, WQGATE, KVD, n);
          gb(d, t.v_proj, b.h, S::HIDDEN, b.qgate + QPR + KVD, WQGATE, KVD, n);
          qgate_gather_kernel<<<(n * 2 * KVD + 255) / 256, 256, 0, st>>>(
              b.qgate, b.kn, b.vn, n, WQGATE, QPR, KVD);
          check(cudaGetLastError(), "qgate gather");
          check(attn::split_q_gate_rows(b.qgate, b.q, b.gate, n, QH, HEAD_DIM, WQGATE, st), "b split");
          kernels::QkNormRopeRowsArgs rope;
          rope.q = b.q;
          rope.k = b.kn;
          rope.q_weight = t.q_norm[d];
          rope.k_weight = t.k_norm[d];
          rope.pos0 = pos + rope_delta_;
          rope.n = n;
          rope.eps = EPS;
          rope.q_heads = QH;
          rope.kv_heads = KVH;
          check(kernels::qk_norm_rope_rows(rope, st), "b rope rows");
          kernels::BatchAttnArgs ba;
          ba.q = b.q;
          ba.k_new = b.kn;
          ba.v_new = b.vn;
          ba.k_cache = acts_[d].kv_k[cache];
          ba.v_cache = acts_[d].kv_v[cache];
          ba.kv_type_k = kv_type_k_;
          ba.kv_type_v = kv_type_v_;
          ba.out = b.attn;
          ba.pos0 = pos;
          ba.max_pos = max_pos_;
          ba.head_begin = d * QH;
          ba.head_count = QH;
          ba.kv_heads = KVH;
          ba.kv_head_base = d * KVH;
          ba.q_stride_heads = QH;
          ba.kv_stride_heads = KVH;
          ba.partial = b.bpartial;
          ba.n = n;
          ba.splits = kernels::batch_verify_wants_mma(ba) ? attn_splits_deep_ : attn_splits_;
          check(kernels::batch_attention(ba, st), "b attention");
          check(attn::output_gate_rows(b.attn, b.gate, n, QH * HEAD_DIM, QH * HEAD_DIM, QH * HEAD_DIM, st),
                "b outgate");
          gb(d, t.o_proj, b.attn, QH * HEAD_DIM, b.y, S::HIDDEN, S::HIDDEN, n);
        }
        if (fused_ring) {
          use(0); round_add_norm(0, batch_[0].y, batch_[0].x, t.post_norm[0], batch_[0].h2);
          use(1); round_add_norm(1, batch_[1].y, batch_[1].x, t.post_norm[1], batch_[1].h2);
        } else {
          use(0); round(0, batch_[0].y, n * S::HIDDEN);
          use(1); round(1, batch_[1].y, n * S::HIDDEN);
        }
        if (std::getenv("QWEN38_CHUNK_DUMP")) dump_layers("batch", 100 + l, batch_[0].y, pos, n, dev0_);
      } else {
        for (int d = 0; d < 2; ++d) {
          use(d);
          Decoder::BatchActs& b = batch_[d];
          gb(d, t.in_qkv, b.h, S::HIDDEN, b.qkvz, WQKV, convd, n);
          gb(d, t.in_z, b.h, S::HIDDEN, b.qkvz + convd, WQKV, vdim_tot, n);
        }
        if (!gs) {  // GDN split: qkvz is card-local end to end — the round disappears (plan half-3)
          use(0); round(0, batch_[0].qkvz, n * WQKV);
          use(1); round(1, batch_[1].qkvz, n * WQKV);
        }
        if (std::getenv("QWEN38_CHUNK_DUMP")) dump_layers("batch", 300 + l, batch_[0].qkvz, pos, n, dev0_, WQKV);
        for (int d = 0; d < 2; ++d) {
          use(d);
          Decoder::BatchActs& b = batch_[d];
          const cudaStream_t st = stream(d);
          kernels::GdnAbGatesRowsArgs ab;
          ab.w_a = t.in_a[d];
          ab.w_b = t.in_b[d];
          ab.h = b.h;
          ab.dt_bias = t.dt_bias[d];
          ab.a_log = t.a_log[d];
          ab.beta = b.beta;
          ab.g = b.g;
          ab.heads = vheads;
          ab.hidden = S::HIDDEN;
          ab.rows = n;
          check(kernels::gdn_ab_gates_rows(ab, st), "b ab gates");
          kernels::ConvStepsArgs conv;
          conv.x = b.qkvz;
          conv.x_stride = WQKV;
          conv.weight = t.conv_w[d];
          conv.history = acts_[d].conv_state + std::size_t(lin) * (CONV_K - 1) * convd;
          conv.y = b.qkv2;
          conv.conv_dim = convd;
          conv.n = n;
          conv.snaps = b.csnaps + std::size_t(lin) * kSnapWin * (CONV_K - 1) * convd;
          conv.snap_end = n - 1 < kSnapWin ? n - 1 : kSnapWin;
          check(kernels::conv_silu_steps(conv, st), "b conv");
          kernels::GatherQkvRowsArgs gg;
          gg.qkv = b.qkv2;
          gg.q = b.gq;
          gg.k = b.gk;
          gg.v = b.gv;
          gg.key_heads = gs ? LIN_KEY_HEADS / 2 : LIN_KEY_HEADS;
          gg.key_dim = LIN_KEY_DIM;
          gg.value_heads = vheads;
          gg.value_dim = LIN_VALUE_DIM;
          gg.rows = n;
          gg.qkv_stride = convd;
          gg.grouped = false;
          check(kernels::gather_qkv_rows(gg, st), "b gather qkv");
          kernels::GdnStepsArgs step;
          step.q = b.gq;
          step.k = b.gk;
          step.v = b.gv;
          step.beta = b.beta;
          step.g = b.g;
          step.state = acts_[d].gdn_state + std::size_t(lin) * vheads * LIN_KEY_DIM * LIN_VALUE_DIM;
          step.out = b.gout;
          step.v_heads = vheads;
          step.n = n;
          step.snaps = b.gsnaps + std::size_t(lin) * kSnapWin * vheads * LIN_KEY_DIM * LIN_VALUE_DIM;
          step.snap_end = n - 1 < kSnapWin ? n - 1 : kSnapWin;
          check(kernels::gdn_recurrent_steps(step, st), "b gdn scan");
          if (std::getenv("QWEN38_CHUNK_DUMP")) dump_layers("batch", 200 + l, batch_[0].gout, pos, n, dev0_, vdim_tot);
          kernels::GatedNormRowsArgs norm;
          norm.x = b.gout;
          norm.z = b.qkvz + convd;
          norm.z_stride = WQKV;
          norm.weight = t.gdn_norm[d];
          norm.heads = vheads;
          norm.v_dim = LIN_VALUE_DIM;
          norm.rows = n;
          norm.eps = EPS;
          check(kernels::gated_norm_rows(norm, st), "b gated norm");
          gb(d, t.out_proj, b.gout, vdim_tot, b.y, S::HIDDEN, S::HIDDEN, n);
        }
        if (fused_ring) {
          use(0); round_add_norm(0, batch_[0].y, batch_[0].x, t.post_norm[0], batch_[0].h2);
          use(1); round_add_norm(1, batch_[1].y, batch_[1].x, t.post_norm[1], batch_[1].h2);
        } else {
          use(0); round(0, batch_[0].y, n * S::HIDDEN);
          use(1); round(1, batch_[1].y, n * S::HIDDEN);
        }
        ++lin;
      }
      if (!fused_ring) {
        for (int d = 0; d < 2; ++d) {
          use(d);
          Decoder::BatchActs& b = batch_[d];
          check(attn::axpy(b.x, b.y, 1.0f, std::size_t(n) * S::HIDDEN, stream(d)), "b attn residual");
          check(kernels::rms_norm_rows(b.x, t.post_norm[d], b.h2, n, S::HIDDEN, EPS, stream(d)), "b post norm");
        }
      }
      const int ihalf = S::INTERMEDIATE / 2;
      for (int d = 0; d < 2; ++d) {
        use(d);
        Decoder::BatchActs& b = batch_[d];
        const cudaStream_t st = stream(d);
        if (t.gate.nvfp4() && t.up.nvfp4() && (S::HIDDEN % 512 == 0)) {
          kernels::Nvfp4GateUpSiluBatchArgs gu;
          gu.gw = t.gate.w[d];
          gu.gs = t.gate.s[d];
          gu.gscale = t.gate.scale;
          gu.uw = t.up.w[d];
          gu.us = t.up.s[d];
          gu.uscale = t.up.scale;
          gu.x = b.h2;
          gu.y = b.inter + d * ihalf;
          gu.rows = ihalf;
          gu.cols = S::HIDDEN;
          gu.n = n;
          gu.x_stride = S::HIDDEN;
          gu.y_stride = S::INTERMEDIATE;
          check(kernels::nvfp4_gate_up_silu_batch(gu, st), "b gate+up+silu");
        } else {
          gb(d, t.gate, b.h2, S::HIDDEN, b.gateup, S::INTERMEDIATE, ihalf, n);
          gb(d, t.up, b.h2, S::HIDDEN, b.gateup + ihalf, S::INTERMEDIATE, ihalf, n);
          check(attn::silu_mul_rows(b.inter, b.gateup, n, ihalf, S::INTERMEDIATE, d * ihalf, S::INTERMEDIATE, st),
                "b silu");
        }
        gb(d, t.down, b.inter, S::INTERMEDIATE, b.y, S::HIDDEN, S::HIDDEN, n);
      }
      if (fused_ring) {
        const float* nw0 = (l + 1 < S::LAYERS) ? layers_[l + 1].input_norm[0] : final_norm_[0];
        const float* nw1 = (l + 1 < S::LAYERS) ? layers_[l + 1].input_norm[1] : final_norm_[1];
        use(0); round_add_norm(0, batch_[0].y, batch_[0].x, nw0, batch_[0].h);
        use(1); round_add_norm(1, batch_[1].y, batch_[1].x, nw1, batch_[1].h);
      } else {
        use(0); round(0, batch_[0].y, n * S::HIDDEN);
        use(1); round(1, batch_[1].y, n * S::HIDDEN);
        for (int d = 0; d < 2; ++d) {
          use(d);
          check(attn::axpy(batch_[d].x, batch_[d].y, 1.0f, std::size_t(n) * S::HIDDEN, stream(d)),
                "b mlp residual");
        }
      }
      if (std::getenv("QWEN38_CHUNK_DUMP")) dump_layers("batch", l, batch_[0].x, pos, n, dev0_);
    }

    // Final norm (already done by fused_ring's last down round!), batched head, argmax, host merge.
    for (int d = 0; d < 2; ++d) {
      use(d);
      Decoder::BatchActs& b = batch_[d];
      const cudaStream_t st = stream(d);
      if (!fused_ring) {
        check(kernels::rms_norm_rows(b.x, final_norm_[d], b.h, n, S::HIDDEN, EPS, st), "b final norm");
      }
      kernels::Nvfp4GemvBatchArgs g;
      g.w = head_.w[d];
      g.scales = head_.s[d];
      g.scale = head_.scale;
      g.x = b.h;
      g.y = b.logits;
      g.rows = head_.rows[d];
      g.cols = S::HIDDEN;
      g.n = n;
      g.y_stride = head_.rows[d];
      check(kernels::nvfp4_gemv_batch(g, st), "b head");
      check(kernels::argmax_rows(b.logits, n, head_.rows[d], b.argmax, b.argmax_val, st), "b argmax");
      check(cudaMemcpyAsync(batch_[d].next_host, b.argmax, n * sizeof(int), cudaMemcpyDeviceToHost, st),
            "b ids copy");
      check(cudaMemcpyAsync(batch_[d].next_val_host, b.argmax_val, n * sizeof(float),
                            cudaMemcpyDeviceToHost, st), "b vals copy");
    }
    check(cudaStreamSynchronize(s0_), "b sync 0");
    check(cudaSetDevice(dev1_), "b sync device");
    check(cudaStreamSynchronize(s1_), "b sync 1");
    check(cudaSetDevice(dev0_), "b restore device");
    for (int j = 0; j < n; ++j) {
      const int win = batch_[1].next_val_host[j] > batch_[0].next_val_host[j] ? 1 : 0;
      next[j] = batch_[win].next_host[j] + (win ? head_.rows[0] : 0);
    }
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::step(int token, int pos, int* next_token, std::string* error) {
  // Item 5 slice 1 (reviews/20261201) -> DEFAULT ON 2026-12-02 (route A, D-20261201-02): plain decode
  // runs the batch chain at n=1, making spec-vs-plain identity structural on the scalar-vs-batch
  // axis (unify's A-vs-B term) and eager decode +30% (56.2 vs 43.0). Production gate: b1-margins,
  // zero pins, ALL PASS identity -1, margins 0.037/0.055 vs the ~0.02 deep family delta.
  // QWEN38_DECODE_BATCH1=0 opts back to the scalar chain (bisection instrument kept). Eager only —
  // step_batch refuses capture; the graph path never sees this.
  static const bool batch1 = [] {
    const char* e = std::getenv("QWEN38_DECODE_BATCH1");
    return !(e && e[0] == '0');
  }();
  if (batch1 && !capturing_) {
    plain_via_batch_ = true;
    return step_batch(&token, 1, pos, next_token, error);
  }
  plain_via_batch_ = false;
  try {
    capture_ = LayerCapture{};
    capture_hit_ = false;
    // Phase 3: the graphed path replaces body() with one replay per card; the sync, the capture
    // seam (eager-only) and the greedy merge below are the same for both paths.
    bool graphed = false;
    if (use_graph_ && capture_layer_ < 0) {
      if (!graphs_[0].ready()) {
        std::string gerr;
        if (!build_graphs(&gerr)) {
          capturing_ = false;  // a failed capture may have left the window flag set
          std::fprintf(stderr, "[qwen38] graph refused, stepping eager: %s\n", gerr.c_str());
          std::fflush(stderr);
          use_graph_ = false;
        }
      }
      if (use_graph_) {
        use(0);
        if (!qwen_graph_run(&graphs_[0], *this, 0, token, pos, error, rope_delta_)) return false;
        use(1);
        if (!qwen_graph_run(&graphs_[1], *this, 1, token, pos, error, rope_delta_)) return false;
        use(0);
        ++graph_replays_;
        graphed = true;
      }
    }
    if (!graphed) body(token, pos);
    check(cudaStreamSynchronize(s0_), "sync card 0");
    check(cudaSetDevice(dev1_), "sync device");
    check(cudaStreamSynchronize(s1_), "sync card 1");
    check(cudaSetDevice(dev0_), "restore device");
    if (capture_hit_) {  // both streams drained; the default-stream copies are ordered
      const Acts& a = acts_[0];
      auto cp = [&](std::vector<float>& dst, const float* src, int n) {
        dst.resize(n);
        check(cudaMemcpy(dst.data(), src, std::size_t(n) * 4, cudaMemcpyDeviceToHost), "capture copy");
      };
      cp(capture_.x, a.x, S::HIDDEN);
      cp(capture_.h, a.h, S::HIDDEN);
      cp(capture_.h2, a.h2, S::HIDDEN);
      cp(capture_.y, a.y, S::HIDDEN);
      cp(capture_.qkvz, a.qkvz, S::LIN_CONV_DIM + S::LIN_VALUE_DIM_TOT);
      cp(capture_.qkv2, a.qkv2, S::LIN_CONV_DIM);
      cp(capture_.gout, a.gout, S::LIN_VALUE_DIM_TOT);
      cp(capture_.gateup, a.gateup, 2 * S::INTERMEDIATE);
      cp(capture_.inter, a.inter, S::INTERMEDIATE);
      cp(capture_.qgate, a.qgate, Q_PROJ_ROWS + 2 * S::KV_DIM);
      cp(capture_.attn, a.attn, S::Q_DIM);
      *next_token = -1;
      return true;
    }
    // Greedy merge of the two vocab halves: each card argmaxed its own range.
    const int win = argmax_val_host_[1] > argmax_val_host_[0] ? 1 : 0;
    *next_token = argmax_host_[win] + win * head_.rows[0];
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

}  // namespace oblinfer::arch::qwen38
