#include "arch/nemotron_h/model/dflash.h"

#include "arch/qwen35moe/kernels/dflash/dflash_attn.h"
#include "arch/qwen35moe/kernels/dflash/dflash_ops.h"
#include "core/safetensors.h"
#include "kernels/dense/dense_ops.h"
#include "kernels/quant/gemv.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oblinfer::arch::nemotron_h {
namespace {

using json = nlohmann::json;
namespace dfl = oblinfer::arch::qwen35moe::kernels;
namespace dense = oblinfer::kernels::dense;
namespace quant = oblinfer::kernels::quant;

constexpr int kHidden = Shape30::HIDDEN;
constexpr int kQDIM = Shape30::Q_DIM;
constexpr int kKvDim = Shape30::KV_DIM;
constexpr int kHeadDim = HEAD_DIM;
constexpr int kHeads = Shape30::HEADS;
constexpr int kKvHeads = KV_HEADS;
constexpr int kInter = 6144;
constexpr int kLayers = 6;
constexpr int kTaps = 6;
constexpr int kMaxBlock = dfl::kDFlashMaxBlock;
constexpr int kInjectRows = 64;  // feature rows fused per inject pass; bounds the staging buffers
constexpr int kThreads = 256;
constexpr float kEps = 1.0e-6f;
constexpr float kRopeTheta = 10000.0f;
constexpr float kRopeFactor = 128.0f;
constexpr int kOrigCtx = 8192;
constexpr float kYarnBetaFast = 32.0f;
constexpr float kYarnBetaSlow = 1.0f;
constexpr int kTargetIds[6] = {1, 5, 19, 29, 41, 51};
constexpr int kAuxIds[6] = {2, 6, 20, 30, 42, 52};

void check(cudaError_t err, const std::string& what) {
  if (err != cudaSuccess) throw std::runtime_error("nemotron_h DFlash: " + what + ": " + cudaGetErrorString(err));
}

json read_json(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("nemotron_h DFlash: cannot open " + path.string());
  json j;
  in >> j;
  return j;
}

std::vector<std::int64_t> shape_of(std::initializer_list<std::int64_t> dims) {
  return std::vector<std::int64_t>(dims.begin(), dims.end());
}

__device__ __forceinline__ float yarn_corr_dim(float beta, float base) {
  return float(kHeadDim) * logf(float(kOrigCtx) / (beta * 2.0f * float(M_PI))) / (2.0f * logf(base));
}

// Per-head RMSNorm then GGML YaRN rotary. `x` is row-major [rows, heads * head_dim] and is rewritten in place;
// low pairs extrapolate, high pairs interpolate by 128. The magnitude rescaling cancels between llama.cpp's
// cparams and its rope kernel, so no mscale is applied.
__global__ __launch_bounds__(kHeadDim) void qk_norm_yarn_rope(float* x, const float* w, int rows, int heads,
                                                              int pos) {
  const int head = blockIdx.x;
  const int row = blockIdx.y;
  const int d = threadIdx.x;
  const int half = kHeadDim / 2;
  const std::size_t base = (std::size_t(row) * heads + head) * kHeadDim;
  float* head_x = x + base;
  __shared__ float normed[kHeadDim];

  __shared__ float warp_sums[4];
  __shared__ float inv;
  float acc = head_x[d] * head_x[d];
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if ((d & 31) == 0) warp_sums[d >> 5] = acc;
  __syncthreads();
  if (d == 0) {
    float total = 0.0f;
    for (int i = 0; i < 4; ++i) total += warp_sums[i];
    inv = rsqrtf(total / float(kHeadDim) + kEps);
  }
  __syncthreads();
  for (int i = 0; i < kHeadDim; ++i) normed[i] = head_x[i] * inv * w[i];
  __syncthreads();

  if (d < half) {
    const float low = floorf(yarn_corr_dim(kYarnBetaFast, kRopeTheta));
    const float high = ceilf(yarn_corr_dim(kYarnBetaSlow, kRopeTheta));
    const float base_freq = powf(kRopeTheta, -2.0f * float(d) / float(kHeadDim));
    const float extrap = float(pos + row) * base_freq;
    const float y = (float(d) - low) / fmaxf(0.001f, high - low);
    const float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
    const float angle = extrap / kRopeFactor * (1.0f - ramp) + extrap * ramp;
    const float c = cosf(angle), s = sinf(angle);
    const float a = normed[d], b = normed[d + half];
    head_x[d] = a * c - b * s;
    head_x[d + half] = a * s + b * c;
  }
}

__global__ void markov_row_kernel(const __nv_bfloat16* w, const int* prev, float* out, int rank) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rank) out[i] = __bfloat162float(w[std::size_t(*prev) * rank + i]);
}

__global__ void add_bias_kernel(float* logits, const float* bias, int vocab) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < vocab) logits[i] += bias[i];
}

}  // namespace

struct NemotronDflash::Impl {
  int max_pos = 0;
  int ctx_cap = 0;
  int mask = 990;
  bool dspark = false;
  int rank = 0;
  std::vector<void*> owned;

  const __nv_bfloat16* embed = nullptr;
  const std::uint8_t* head_w = nullptr;
  const std::uint8_t* head_scales = nullptr;
  float head_scale = 1.0f;
  float* hidden_norm = nullptr;
  float* final_norm = nullptr;

  const std::uint8_t* fc_w = nullptr;
  const std::uint8_t* fc_scales = nullptr;
  float fc_scale = 1.0f;

  struct Layer {
    float* norm = nullptr;
    float* post_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    const __nv_bfloat16* q = nullptr;
    const __nv_bfloat16* k = nullptr;
    const __nv_bfloat16* v = nullptr;
    const __nv_bfloat16* o = nullptr;
    const std::uint8_t* gate_w = nullptr;
    const std::uint8_t* gate_s = nullptr;
    float gate_scale = 1.0f;
    const std::uint8_t* up_w = nullptr;
    const std::uint8_t* up_s = nullptr;
    float up_scale = 1.0f;
    const std::uint8_t* down_w = nullptr;
    const std::uint8_t* down_s = nullptr;
    float down_scale = 1.0f;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
  };
  std::vector<Layer> layers;

  const __nv_bfloat16* markov_w1 = nullptr;
  const std::uint8_t* markov_w2 = nullptr;
  const std::uint8_t* markov_w2_s = nullptr;
  float markov_w2_scale = 1.0f;

  float* taps = nullptr;
  float* in_feat = nullptr;
  int* block_ids = nullptr;
  float* x = nullptr;
  float* normed = nullptr;
  float* q = nullptr;
  float* k = nullptr;
  float* v = nullptr;
  float* attn = nullptr;
  float* y = nullptr;
  float* gate = nullptr;
  float* up = nullptr;
  float* down = nullptr;
  float* fused = nullptr;
  float* ctx_k = nullptr;
  float* ctx_v = nullptr;
  float* logits = nullptr;
  int* ids = nullptr;
  int* anchor_dev = nullptr;
  float* markov = nullptr;
  float* bias = nullptr;

  ~Impl() {
    for (void* p : owned) cudaFree(p);
  }

  void* alloc(std::size_t bytes) {
    void* p = nullptr;
    check(cudaMalloc(&p, bytes), "cudaMalloc");
    owned.push_back(p);
    return p;
  }

  template <typename T>
  T* alloc_f32(std::size_t count) {
    return static_cast<T*>(alloc(count * sizeof(float)));
  }
};

NemotronDflash::NemotronDflash() = default;
NemotronDflash::~NemotronDflash() = default;

bool NemotronDflash::load(const std::filesystem::path& dir, const ResolvedConfig& target, int ctx_cap,
                          std::string* error) {
  impl_.reset();
  try {
    check(cudaSetDevice(0), "cudaSetDevice");
    if (ctx_cap < 1) throw std::runtime_error("draft context ring must be positive");
    if (target.shape != ShapeId::Lightning30) throw std::runtime_error("Lightning checkpoint required");
    if (target.draft_dir.empty()) throw std::runtime_error("no sibling DFlash checkpoint");
    const json target_cfg = read_json(dir / "config.json");
    const json draft_cfg = read_json(target.draft_dir / "config.json");
    if (target_cfg.value("hidden_size", 0) != kHidden || draft_cfg.value("hidden_size", 0) != kHidden)
      throw std::runtime_error("hidden_size mismatch: DFlash needs " + std::to_string(kHidden));
    if (target_cfg.value("vocab_size", 0) != VOCAB || draft_cfg.value("vocab_size", 0) != VOCAB)
      throw std::runtime_error("vocab_size mismatch: DFlash needs " + std::to_string(VOCAB));

    // A target that publishes rope scaling must agree with the draft's YaRN. Lightning's NVFP4 card publishes
    // only rope_theta, in which case the draft's YaRN is the only scaling and is accepted.
    const auto draft_rope = draft_cfg.at("rope_parameters");
    if (draft_rope.value("rope_type", "") != "yarn" ||
        std::fabs(draft_rope.value("factor", 0.0) - double(kRopeFactor)) > 1e-6 ||
        draft_rope.value("original_max_position_embeddings", 0) != kOrigCtx ||
        std::fabs(draft_rope.value("rope_theta", 0.0) - double(kRopeTheta)) > 1e-6)
      throw std::runtime_error("rope_parameters mismatch: DFlash needs YaRN 128/8192/10000");
    if (target_cfg.contains("rope_parameters") && !target_cfg["rope_parameters"].is_null()) {
      const auto& rope = target_cfg["rope_parameters"];
      if (rope.value("rope_type", "") != "yarn" ||
          std::fabs(rope.value("factor", 0.0) - draft_rope.value("factor", 0.0)) > 1e-6 ||
          rope.value("original_max_position_embeddings", 0) != kOrigCtx)
        throw std::runtime_error("rope_parameters disagree with target");
    } else if (std::fabs(target_cfg.value("rope_theta", double(kRopeTheta)) - double(kRopeTheta)) > 1e-6) {
      throw std::runtime_error("rope_theta disagrees with target");
    }

    const auto ids = draft_cfg.at("dflash_config").at("target_layer_ids").get<std::vector<int>>();
    const auto aux = draft_cfg.at("eagle_aux_hidden_state_layer_ids").get<std::vector<int>>();
    if (!std::equal(ids.begin(), ids.end(), std::begin(kTargetIds)) ||
        !std::equal(aux.begin(), aux.end(), std::begin(kAuxIds)))
      throw std::runtime_error("unexpected DFlash target/aux layer ids");

    auto p = std::make_unique<Impl>();
    p->max_pos = target.max_pos;
    p->ctx_cap = ctx_cap;
    p->mask = draft_cfg.at("dflash_config").value("mask_token_id", 990);
    const SafetensorsModel draft(target.draft_dir);
    const SafetensorsModel base(dir);

    const auto upload = [&](const SafetensorsModel& model, const std::string& name, const std::string& dtype,
                            const std::vector<std::int64_t>& shape) {
      const SafetensorsRef ref = model.at(name);  // throws with the missing name
      if (ref->dtype != dtype || ref->shape != shape)
        throw std::runtime_error("nemotron_h DFlash: unexpected dtype/shape for " + name);
      const auto host = model.read(name);
      void* dst = p->alloc(host.size());
      check(cudaMemcpy(dst, host.data(), host.size(), cudaMemcpyHostToDevice), "upload " + name);
      return dst;
    };
    const auto load_bf16 = [&](const SafetensorsModel& model, const std::string& name,
                               const std::vector<std::int64_t>& shape) {
      return static_cast<const __nv_bfloat16*>(upload(model, name, "BF16", shape));
    };
    const auto load_packed = [&](const SafetensorsModel& model, const std::string& name, const std::string& dtype,
                                 const std::vector<std::int64_t>& shape) {
      return static_cast<const std::uint8_t*>(upload(model, name, dtype, shape));
    };
    const auto scalar = [&](const SafetensorsModel& model, const std::string& name) {
      const auto host = model.read(name);
      if (host.size() != sizeof(float)) throw std::runtime_error("nemotron_h DFlash: bad scalar " + name);
      float f = 0.0f;
      std::memcpy(&f, host.data(), sizeof(f));
      return f;
    };
    const auto load_norm = [&](const SafetensorsModel& model, const std::string& name, int count) {
      const auto* src = load_bf16(model, name, shape_of({count}));
      float* dst = p->alloc_f32<float>(static_cast<std::size_t>(count));
      check(dfl::bf16_rows_to_f32(src, dst, count, nullptr), "bf16 norm upload");
      return dst;
    };

    p->embed = load_bf16(draft, "embed_tokens.weight", shape_of({VOCAB, kHidden}));
    p->hidden_norm = load_norm(draft, "hidden_norm.weight", kHidden);
    p->final_norm = load_norm(draft, "norm.weight", kHidden);
    p->fc_w = load_packed(draft, "fc.weight", "U8", shape_of({kHidden, kTaps * kHidden / 2}));
    p->fc_scales = load_packed(draft, "fc.weight_scale", "F8_E4M3", shape_of({kHidden, kTaps * kHidden / 16}));
    p->fc_scale = scalar(draft, "fc.weight_scale_2");
    p->head_w = load_packed(base, "lm_head.weight", "U8", shape_of({VOCAB, kHidden / 2}));
    p->head_scales = load_packed(base, "lm_head.weight_scale", "F8_E4M3", shape_of({VOCAB, kHidden / 16}));
    p->head_scale = scalar(base, "lm_head.weight_scale_2");

    p->layers.resize(kLayers);
    for (int l = 0; l < kLayers; ++l) {
      const std::string pre = "layers." + std::to_string(l) + ".";
      Impl::Layer& layer = p->layers[static_cast<std::size_t>(l)];
      layer.norm = load_norm(draft, pre + "input_layernorm.weight", kHidden);
      layer.post_norm = load_norm(draft, pre + "post_attention_layernorm.weight", kHidden);
      layer.q_norm = load_norm(draft, pre + "self_attn.q_norm.weight", kHeadDim);
      layer.k_norm = load_norm(draft, pre + "self_attn.k_norm.weight", kHeadDim);
      layer.q = load_bf16(draft, pre + "self_attn.q_proj.weight", shape_of({kQDIM, kHidden}));
      layer.k = load_bf16(draft, pre + "self_attn.k_proj.weight", shape_of({kKvDim, kHidden}));
      layer.v = load_bf16(draft, pre + "self_attn.v_proj.weight", shape_of({kKvDim, kHidden}));
      layer.o = load_bf16(draft, pre + "self_attn.o_proj.weight", shape_of({kHidden, kQDIM}));
      layer.gate_w = load_packed(draft, pre + "mlp.gate_proj.weight", "U8", shape_of({kInter, kHidden / 2}));
      layer.gate_s = load_packed(draft, pre + "mlp.gate_proj.weight_scale", "F8_E4M3",
                                 shape_of({kInter, kHidden / 16}));
      layer.gate_scale = scalar(draft, pre + "mlp.gate_proj.weight_scale_2");
      layer.up_w = load_packed(draft, pre + "mlp.up_proj.weight", "U8", shape_of({kInter, kHidden / 2}));
      layer.up_s = load_packed(draft, pre + "mlp.up_proj.weight_scale", "F8_E4M3", shape_of({kInter, kHidden / 16}));
      layer.up_scale = scalar(draft, pre + "mlp.up_proj.weight_scale_2");
      layer.down_w = load_packed(draft, pre + "mlp.down_proj.weight", "U8", shape_of({kHidden, kInter / 2}));
      layer.down_s = load_packed(draft, pre + "mlp.down_proj.weight_scale", "F8_E4M3",
                                 shape_of({kHidden, kInter / 16}));
      layer.down_scale = scalar(draft, pre + "mlp.down_proj.weight_scale_2");
      layer.k_cache = p->alloc(static_cast<std::size_t>(ctx_cap) * kKvDim * sizeof(__nv_bfloat16));
      layer.v_cache = p->alloc(static_cast<std::size_t>(ctx_cap) * kKvDim * sizeof(__nv_bfloat16));
    }

    // Plain DFlash ships no DSpark weights. When they exist, only the Markov logit fixup is used; the DSpark
    // causal/SWA body is not part of this draft graph.
    if (draft.contains("markov_head.markov_w1.weight") && draft.contains("markov_head.markov_w2.weight")) {
      const int rank = static_cast<int>(draft.at("markov_head.markov_w1.weight")->shape.at(1));
      if (rank <= 0 || rank > 1024 || rank % 16 != 0) throw std::runtime_error("unexpected Markov rank");
      p->rank = rank;
      p->dspark = true;
      p->markov_w1 = load_bf16(draft, "markov_head.markov_w1.weight", shape_of({VOCAB, rank}));
      p->markov_w2 = load_packed(draft, "markov_head.markov_w2.weight", "U8", shape_of({VOCAB, rank / 2}));
      p->markov_w2_s = load_packed(draft, "markov_head.markov_w2.weight_scale", "F8_E4M3",
                                   shape_of({VOCAB, rank / 16}));
      p->markov_w2_scale = scalar(draft, "markov_head.markov_w2.weight_scale_2");
    }

    p->in_feat = p->alloc_f32<float>(static_cast<std::size_t>(kInjectRows) * kTaps * kHidden);
    p->fused = p->alloc_f32<float>(static_cast<std::size_t>(kInjectRows) * kHidden);
    p->ctx_k = p->alloc_f32<float>(static_cast<std::size_t>(kInjectRows) * kKvDim);
    p->ctx_v = p->alloc_f32<float>(static_cast<std::size_t>(kInjectRows) * kKvDim);
    p->block_ids = static_cast<int*>(p->alloc(static_cast<std::size_t>(kMaxBlock) * sizeof(int)));
    p->x = p->alloc_f32<float>(static_cast<std::size_t>(kMaxBlock) * kHidden);
    p->normed = p->alloc_f32<float>(static_cast<std::size_t>(kMaxBlock) * kHidden);
    p->q = p->alloc_f32<float>(static_cast<std::size_t>(kMaxBlock) * kQDIM);
    p->k = p->alloc_f32<float>(static_cast<std::size_t>(kMaxBlock) * kKvDim);
    p->v = p->alloc_f32<float>(static_cast<std::size_t>(kMaxBlock) * kKvDim);
    p->attn = p->alloc_f32<float>(static_cast<std::size_t>(kMaxBlock) * kQDIM);
    p->y = p->alloc_f32<float>(static_cast<std::size_t>(kMaxBlock) * kHidden);
    p->gate = p->alloc_f32<float>(static_cast<std::size_t>(kMaxBlock) * kInter);
    p->up = p->alloc_f32<float>(static_cast<std::size_t>(kMaxBlock) * kInter);
    p->down = p->alloc_f32<float>(static_cast<std::size_t>(kMaxBlock) * kHidden);
    p->logits = p->alloc_f32<float>(static_cast<std::size_t>(kMaxBlock) * VOCAB);
    p->ids = static_cast<int*>(p->alloc(static_cast<std::size_t>(kMaxBlock) * sizeof(int)));
    p->anchor_dev = static_cast<int*>(p->alloc(sizeof(int)));
    if (p->dspark) {
      p->markov = p->alloc_f32<float>(static_cast<std::size_t>(p->rank));
      p->bias = p->alloc_f32<float>(VOCAB);
    }

    check(cudaGetLastError(), "load kernels");
    check(cudaDeviceSynchronize(), "load sync");
    impl_ = std::move(p);
    if (error) error->clear();
    return true;
  } catch (const std::exception& e) {
    impl_.reset();
    if (error) *error = e.what();
    return false;
  }
}

void NemotronDflash::inject(const float* const taps[6], int rows, int64_t pos0, cudaStream_t stream) {
  if (impl_ == nullptr || taps == nullptr || rows <= 0)
    throw std::runtime_error("nemotron_h DFlash: inject before load or empty batch");
  if (pos0 < 0 || pos0 + rows > impl_->max_pos)
    throw std::runtime_error("nemotron_h DFlash: inject position out of range");
  Impl& m = *impl_;
  check(cudaSetDevice(0), "cudaSetDevice");

  for (int base = 0; base < rows; base += kInjectRows) {
    const int n = std::min(kInjectRows, rows - base);
    // Gather the six per-tap slabs into [n, kTaps, kHidden] so fc sees the trained column order.
    for (int k = 0; k < kTaps; ++k)
      check(cudaMemcpy2DAsync(m.in_feat + std::size_t(k) * kHidden,
                              std::size_t(kTaps) * kHidden * sizeof(float), taps[k] + std::size_t(base) * kHidden,
                              std::size_t(kHidden) * sizeof(float), std::size_t(kHidden) * sizeof(float), n,
                              cudaMemcpyDeviceToDevice, stream),
            "gather target features");
    for (int r = 0; r < n; ++r) {
      quant::Nvfp4GemvArgs fc;
      fc.w = m.fc_w;
      fc.scales = m.fc_scales;
      fc.scale = m.fc_scale;
      fc.x = m.in_feat + std::size_t(r) * kTaps * kHidden;
      fc.y = m.fused + std::size_t(r) * kHidden;
      fc.rows = kHidden;
      fc.cols = kTaps * kHidden;
      check(quant::nvfp4_gemv(fc, stream), "feature fusion");
    }
    check(dfl::dflash_rms_norm_rows(m.fused, m.hidden_norm, m.fused, n, kHidden, kEps, stream), "feature norm");

    for (int l = 0; l < kLayers; ++l) {
      const Impl::Layer& layer = m.layers[static_cast<std::size_t>(l)];
      check(dfl::gemv_bf16_rows(layer.k, m.fused, m.ctx_k, kKvDim, kHidden, n, stream), "context k");
      check(dfl::gemv_bf16_rows(layer.v, m.fused, m.ctx_v, kKvDim, kHidden, n, stream), "context v");
      qk_norm_yarn_rope<<<dim3(kKvHeads, n), kHeadDim, 0, stream>>>(
          m.ctx_k, layer.k_norm, n, kKvHeads, static_cast<int>(pos0 + base));
      check(cudaGetLastError(), "context rope");
      dfl::DFlashKvStoreArgs store;
      store.k_cache = layer.k_cache;
      store.v_cache = layer.v_cache;
      store.k = m.ctx_k;
      store.v = m.ctx_v;
      store.rows = n;
      store.width = kKvDim;
      store.pos = static_cast<int>(pos0 + base);
      store.cache_rows = m.ctx_cap;
      check(dfl::dflash_kv_store_rows(store, stream), "context kv store");
    }
  }
}

void NemotronDflash::draft_block(int32_t anchor, int64_t pos, int32_t* out, int n, cudaStream_t stream) {
  if (impl_ == nullptr || out == nullptr || n <= 0 || n + 1 > kMaxBlock)
    throw std::runtime_error("nemotron_h DFlash: draft before load or bad block size");
  if (anchor < 0 || anchor >= VOCAB || pos < 1 || pos >= impl_->max_pos)
    throw std::runtime_error("nemotron_h DFlash: token/position out of range");
  Impl& m = *impl_;
  const int block = n + 1;
  check(cudaSetDevice(0), "cudaSetDevice");

  std::array<int, kMaxBlock> ids{};
  ids[0] = anchor;
  for (int t = 1; t < block; ++t) ids[static_cast<std::size_t>(t)] = m.mask;
  check(cudaMemcpyAsync(m.block_ids, ids.data(), static_cast<std::size_t>(block) * sizeof(int),
                        cudaMemcpyHostToDevice, stream),
        "copy block tokens");
  check(cudaMemcpyAsync(m.anchor_dev, &anchor, sizeof(int), cudaMemcpyHostToDevice, stream), "copy anchor");

  check(dfl::dflash_embedding_rows(m.embed, m.block_ids, m.x, block, kHidden, stream), "block embedding");
  for (int l = 0; l < kLayers; ++l) {
    const Impl::Layer& layer = m.layers[static_cast<std::size_t>(l)];
    check(dfl::dflash_rms_norm_rows(m.x, layer.norm, m.normed, block, kHidden, kEps, stream), "attn norm");
    check(dfl::gemv_bf16_rows(layer.q, m.normed, m.q, kQDIM, kHidden, block, stream), "q proj");
    check(dfl::gemv_bf16_rows(layer.k, m.normed, m.k, kKvDim, kHidden, block, stream), "k proj");
    check(dfl::gemv_bf16_rows(layer.v, m.normed, m.v, kKvDim, kHidden, block, stream), "v proj");
    qk_norm_yarn_rope<<<dim3(kHeads, block), kHeadDim, 0, stream>>>(m.q, layer.q_norm, block, kHeads,
                                                                    static_cast<int>(pos));
    qk_norm_yarn_rope<<<dim3(kKvHeads, block), kHeadDim, 0, stream>>>(m.k, layer.k_norm, block, kKvHeads,
                                                                      static_cast<int>(pos));
    check(cudaGetLastError(), "block rope");

    dfl::DFlashAttnArgs attn;
    attn.q = m.q;
    attn.k_block = m.k;
    attn.v_block = m.v;
    attn.k_cache = layer.k_cache;
    attn.v_cache = layer.v_cache;
    attn.out = m.attn;
    attn.block = block;
    attn.heads = kHeads;
    attn.kv_heads = kKvHeads;
    attn.head_dim = kHeadDim;
    attn.ctx_rows = static_cast<int>(std::min<std::int64_t>(pos, m.ctx_cap));
    attn.block_start = static_cast<int>(pos);
    attn.cache_rows = m.ctx_cap;
    attn.window = 0;
    check(dfl::dflash_block_attention(attn, stream), "block attention");
    check(dfl::gemv_bf16_rows(layer.o, m.attn, m.y, kHidden, kQDIM, block, stream), "o proj");
    check(dfl::add_in_place(m.x, m.y, static_cast<int>(block) * kHidden, stream), "attn residual");

    check(dfl::dflash_rms_norm_rows(m.x, layer.post_norm, m.normed, block, kHidden, kEps, stream), "ffn norm");
    for (int t = 0; t < block; ++t) {
      quant::Nvfp4GemvArgs gemv;
      gemv.w = layer.gate_w;
      gemv.scales = layer.gate_s;
      gemv.scale = layer.gate_scale;
      gemv.x = m.normed + std::size_t(t) * kHidden;
      gemv.y = m.gate + std::size_t(t) * kInter;
      gemv.rows = kInter;
      gemv.cols = kHidden;
      check(quant::nvfp4_gemv(gemv, stream), "gate proj");
      gemv.w = layer.up_w;
      gemv.scales = layer.up_s;
      gemv.scale = layer.up_scale;
      gemv.y = m.up + std::size_t(t) * kInter;
      check(quant::nvfp4_gemv(gemv, stream), "up proj");
    }
    check(dfl::silu_mul(m.gate, m.up, static_cast<int>(block) * kInter, stream), "swiglu");
    for (int t = 0; t < block; ++t) {
      quant::Nvfp4GemvArgs gemv;
      gemv.w = layer.down_w;
      gemv.scales = layer.down_s;
      gemv.scale = layer.down_scale;
      gemv.x = m.gate + std::size_t(t) * kInter;
      gemv.y = m.down + std::size_t(t) * kHidden;
      gemv.rows = kHidden;
      gemv.cols = kInter;
      check(quant::nvfp4_gemv(gemv, stream), "down proj");
    }
    check(dfl::add_in_place(m.x, m.down, static_cast<int>(block) * kHidden, stream), "ffn residual");
  }

  check(dfl::dflash_rms_norm_rows(m.x, m.final_norm, m.normed, block, kHidden, kEps, stream), "final norm");
  for (int t = 0; t < n; ++t) {
    quant::Nvfp4GemvArgs head;
    head.w = m.head_w;
    head.scales = m.head_scales;
    head.scale = m.head_scale;
    head.x = m.normed + std::size_t(t + 1) * kHidden;
    head.y = m.logits + std::size_t(t) * VOCAB;
    head.rows = VOCAB;
    head.cols = kHidden;
    check(quant::nvfp4_gemv(head, stream), "lm head");
    if (m.dspark) {
      const int* prev = t == 0 ? m.anchor_dev : m.ids + (t - 1);
      markov_row_kernel<<<(m.rank + kThreads - 1) / kThreads, kThreads, 0, stream>>>(m.markov_w1, prev, m.markov,
                                                                                     m.rank);
      quant::Nvfp4GemvArgs bias;
      bias.w = m.markov_w2;
      bias.scales = m.markov_w2_s;
      bias.scale = m.markov_w2_scale;
      bias.x = m.markov;
      bias.y = m.bias;
      bias.rows = VOCAB;
      bias.cols = m.rank;
      check(quant::nvfp4_gemv(bias, stream), "markov bias");
      add_bias_kernel<<<(VOCAB + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
          m.logits + std::size_t(t) * VOCAB, m.bias, VOCAB);
    }
    check(dense::argmax(m.logits + std::size_t(t) * VOCAB, VOCAB, m.ids + t, nullptr, stream),
          "draft argmax");
  }
  check(cudaGetLastError(), "draft kernels");
  check(cudaStreamSynchronize(stream), "draft sync");
  check(cudaMemcpy(out, m.ids, static_cast<std::size_t>(n) * sizeof(int32_t), cudaMemcpyDeviceToHost),
        "draft token readback");
}

bool NemotronDflash::has_dspark() const { return impl_ != nullptr && impl_->dspark; }

}  // namespace oblinfer::arch::nemotron_h
