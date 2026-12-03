#include "arch/nemotron_h/model/mtp.h"

#include "arch/nemotron_h/model/config.h"
#include "core/safetensors.h"
#include "kernels/attn/decode_attn.h"
#include "kernels/dense/dense_ops.h"
#include "kernels/moe/router.h"
#include "kernels/quant/gemv.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oblinfer::arch::nemotron_h {
namespace {

using namespace kernels;
namespace dense = oblinfer::kernels::dense;
namespace quant = oblinfer::kernels::quant;

constexpr int kHidden = Shape30::HIDDEN;
constexpr int kQDIM = Shape30::Q_DIM;
constexpr int kKvDim = Shape30::KV_DIM;
constexpr int kHeadDim = HEAD_DIM;
constexpr int kExperts = Shape30::EXPERTS;
constexpr int kTopK = Shape30::TOP_K;
constexpr int kInter = Shape30::MOE_INTER;
constexpr int kSharedInter = Shape30::SHARED_INTER;
constexpr int kThreads = 256;

void check(cudaError_t err, const std::string& what) {
  if (err != cudaSuccess) throw std::runtime_error("nemotron_h MTP: " + what + ": " + cudaGetErrorString(err));
}

// Shared-memory reduction inside one 256-thread block. Every caller has `__shared__ float red[kThreads]`.
__device__ __forceinline__ float block_sum(float v, float* red) {
  const int tid = threadIdx.x;
  red[tid] = v;
  __syncthreads();
  for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
    if (tid < off) red[tid] += red[tid + off];
    __syncthreads();
  }
  return red[0];
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* src, float* dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __bfloat162float(src[i]);
}

// e_norm is the embedding half of the MTP fusion; h_norm is the last trunk layer's hidden half.
__global__ void concat_kernel(const float* e, const float* h, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = e[i];
    out[n + i] = h[i];
  }
}

// The MTP head's final norm is a LayerNorm (not RMS) on Lightning.
__global__ void ln_kernel(const float* x, const float* w, float* y, int n, float eps) {
  __shared__ float red[kThreads];
  float local = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) local += x[i] * x[i];
  const float mean = block_sum(local, red) / float(n);
  local = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float d = x[i] - mean;
    local += d * d;
  }
  const float inv = rsqrtf(block_sum(local, red) / float(n) + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    y[i] = (x[i] - mean) * inv * w[i];
}

__global__ void add_kernel(const float* a, const float* b, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

// One block per (selected slot, expert row). `ids == nullptr` means the shared expert: one slot, expert 0.
__global__ void expert_gate_kernel(const __nv_bfloat16* up, const float* x, float* act, const int* ids,
                                   int intermediate, int hidden) {
  __shared__ float red[kThreads];
  const int slot = blockIdx.x;
  const int row = blockIdx.y;
  const int expert = ids == nullptr ? 0 : ids[slot];
  const __nv_bfloat16* w = up + (std::size_t(expert) * intermediate + row) * hidden;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) acc += __bfloat162float(w[i]) * x[i];
  const float v = block_sum(acc, red);
  if (threadIdx.x == 0) act[std::size_t(slot) * intermediate + row] = v > 0.0f ? v * v : 0.0f;
}

// One block per output row; walks every selected slot so the residual write is one kernel.
__global__ void expert_down_kernel(const __nv_bfloat16* down, const float* act, const int* ids,
                                   const float* weights, int slots, int rows, int intermediate, float* out) {
  __shared__ float red[kThreads];
  const int row = blockIdx.x;
  float total = 0.0f;
  for (int slot = 0; slot < slots; ++slot) {
    const int expert = ids == nullptr ? 0 : ids[slot];
    const __nv_bfloat16* w = down + (std::size_t(expert) * rows + row) * intermediate;
    const float* a = act + std::size_t(slot) * intermediate;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < intermediate; i += blockDim.x) acc += __bfloat162float(w[i]) * a[i];
    total += block_sum(acc, red) * (weights == nullptr ? 1.0f : weights[slot]);
  }
  if (threadIdx.x == 0) out[row] = total;
}

std::vector<std::int64_t> shape_of(std::initializer_list<int> dims) {
  std::vector<std::int64_t> out;
  for (int d : dims) out.push_back(d);
  return out;
}

}  // namespace

struct NemotronMtp::Impl {
  int max_pos = 0;
  std::vector<void*> owned;
  MoeBlockConfig moe{};

  const __nv_bfloat16* embed = nullptr;
  const std::uint8_t* head_w = nullptr;
  const std::uint8_t* head_scales = nullptr;
  float head_scale = 1.0f;

  float* hnorm = nullptr;
  float* enorm = nullptr;
  const __nv_bfloat16* eh_proj = nullptr;
  float* attn_norm = nullptr;
  const __nv_bfloat16* q_w = nullptr;
  const __nv_bfloat16* k_w = nullptr;
  const __nv_bfloat16* v_w = nullptr;
  const __nv_bfloat16* o_w = nullptr;
  float* ffn_norm = nullptr;
  const __nv_bfloat16* gate_bf16 = nullptr;
  float* gate = nullptr;
  const float* bias = nullptr;
  const __nv_bfloat16* expert_up = nullptr;
  const __nv_bfloat16* expert_down = nullptr;
  const __nv_bfloat16* shared_up = nullptr;
  const __nv_bfloat16* shared_down = nullptr;
  float* final_norm = nullptr;

  void* kv = nullptr;
  float* e = nullptr;
  float* hn = nullptr;
  float* cat = nullptr;
  float* x = nullptr;
  float* normed = nullptr;
  float* q = nullptr;
  float* k = nullptr;
  float* v = nullptr;
  float* attn = nullptr;
  float* y = nullptr;
  float* moe_in = nullptr;
  float* act = nullptr;
  float* routed = nullptr;
  float* shared_act = nullptr;
  float* shared = nullptr;
  float* final = nullptr;
  float* logits = nullptr;
  int* ids = nullptr;
  float* weights = nullptr;
  int* argmax = nullptr;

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

NemotronMtp::NemotronMtp() = default;
NemotronMtp::~NemotronMtp() = default;

bool NemotronMtp::load(const std::filesystem::path& model_dir, std::string* error) {
  impl_.reset();
  try {
    check(cudaSetDevice(0), "cudaSetDevice");
    const ResolvedConfig cfg = resolve_config(model_dir);
    if (cfg.shape != ShapeId::Lightning30 || !cfg.has_mtp || cfg.mtp_steps != NEXTN_PREDICT_LAYERS)
      throw std::runtime_error("nemotron_h MTP: Lightning checkpoint with MTP required");
    if (cfg.moe[1].experts != kExperts || cfg.moe[1].top_k != kTopK ||
        cfg.moe[1].intermediate != kInter || cfg.moe[1].shared_intermediate != kSharedInter)
      throw std::runtime_error("nemotron_h MTP: unexpected MoE geometry");

    auto p = std::make_unique<Impl>();
    p->max_pos = cfg.max_pos;
    p->moe = cfg.moe[1];
    const SafetensorsModel model(model_dir);

    const auto load_bf16 = [&](const std::string& name, const std::vector<std::int64_t>& shape) {
      const SafetensorsRef ref = model.at(name);  // throws with the missing name
      if (ref->dtype != "BF16" || ref->shape != shape)
        throw std::runtime_error("nemotron_h MTP: unexpected dtype/shape for " + name);
      const std::vector<std::byte> host = model.read(name);
      void* dst = p->alloc(host.size());
      check(cudaMemcpy(dst, host.data(), host.size(), cudaMemcpyHostToDevice), "upload " + name);
      return static_cast<const __nv_bfloat16*>(dst);
    };
    const auto load_norm = [&](const std::string& name, int count) {
      const __nv_bfloat16* src = load_bf16(name, shape_of({count}));
      float* dst = p->alloc_f32<float>(static_cast<std::size_t>(count));
      bf16_to_f32_kernel<<<(count + kThreads - 1) / kThreads, kThreads>>>(src, dst, count);
      return dst;
    };
    const auto load_f32 = [&](const std::string& name, const std::vector<std::int64_t>& shape) {
      const SafetensorsRef ref = model.at(name);
      if (ref->dtype != "F32" || ref->shape != shape)
        throw std::runtime_error("nemotron_h MTP: unexpected dtype/shape for " + name);
      const std::vector<std::byte> host = model.read(name);
      void* dst = p->alloc(host.size());
      check(cudaMemcpy(dst, host.data(), host.size(), cudaMemcpyHostToDevice), "upload " + name);
      return static_cast<const float*>(dst);
    };
    const auto load_packed = [&](const std::string& name, const std::string& dtype,
                                 const std::vector<std::int64_t>& shape) {
      const SafetensorsRef ref = model.at(name);
      if (ref->dtype != dtype || ref->shape != shape)
        throw std::runtime_error("nemotron_h MTP: unexpected dtype/shape for " + name);
      const std::vector<std::byte> host = model.read(name);
      void* dst = p->alloc(host.size());
      check(cudaMemcpy(dst, host.data(), host.size(), cudaMemcpyHostToDevice), "upload " + name);
      return static_cast<const std::uint8_t*>(dst);
    };

    // Checked first so a directory without the MTP head fails with the missing tensor's name.
    p->eh_proj = load_bf16("mtp.layers.0.eh_proj.weight", shape_of({kHidden, 2 * kHidden}));
    p->enorm = load_norm("mtp.layers.0.enorm.weight", kHidden);
    p->hnorm = load_norm("mtp.layers.0.hnorm.weight", kHidden);
    p->q_w = load_bf16("mtp.layers.0.mixer.q_proj.weight", shape_of({kQDIM, kHidden}));
    p->k_w = load_bf16("mtp.layers.0.mixer.k_proj.weight", shape_of({kKvDim, kHidden}));
    p->v_w = load_bf16("mtp.layers.0.mixer.v_proj.weight", shape_of({kKvDim, kHidden}));
    p->o_w = load_bf16("mtp.layers.0.mixer.o_proj.weight", shape_of({kHidden, kQDIM}));
    p->attn_norm = load_norm("mtp.layers.0.norm.weight", kHidden);
    p->ffn_norm = load_norm("mtp.layers.1.norm.weight", kHidden);
    p->final_norm = load_norm("mtp.layers.1.final_layernorm.weight", kHidden);
    p->gate_bf16 = load_bf16("mtp.layers.1.mixer.gate.weight", shape_of({kExperts, kHidden}));
    p->bias = load_f32("mtp.layers.1.mixer.gate.e_score_correction_bias", shape_of({kExperts}));
    // One contiguous allocation per projection: the device kernels index by numeric expert id, so per-expert
    // cudaMalloc blocks would make pointer arithmetic cross allocation boundaries.
    p->expert_up = static_cast<const __nv_bfloat16*>(p->alloc(std::size_t(kExperts) * kInter * kHidden * 2));
    p->expert_down = static_cast<const __nv_bfloat16*>(p->alloc(std::size_t(kExperts) * kHidden * kInter * 2));
    const auto copy_expert = [&](const std::string& name, const std::vector<std::int64_t>& shape, void* dst) {
      const SafetensorsRef ref = model.at(name);
      if (ref->dtype != "BF16" || ref->shape != shape)
        throw std::runtime_error("nemotron_h MTP: unexpected dtype/shape for " + name);
      const std::vector<std::byte> host = model.read(name);
      check(cudaMemcpy(dst, host.data(), host.size(), cudaMemcpyHostToDevice), "upload " + name);
    };
    auto* up_dev = const_cast<__nv_bfloat16*>(p->expert_up);
    auto* down_dev = const_cast<__nv_bfloat16*>(p->expert_down);
    const std::size_t up_elems = static_cast<std::size_t>(kInter) * kHidden;
    const std::size_t down_elems = static_cast<std::size_t>(kHidden) * kInter;
    for (int e = 0; e < kExperts; ++e) {
      const std::string id = std::to_string(e);
      copy_expert("mtp.layers.1.mixer.experts." + id + ".up_proj.weight", shape_of({kInter, kHidden}),
                  up_dev + static_cast<std::size_t>(e) * up_elems);
      copy_expert("mtp.layers.1.mixer.experts." + id + ".down_proj.weight", shape_of({kHidden, kInter}),
                  down_dev + static_cast<std::size_t>(e) * down_elems);
    }
    p->shared_up = load_bf16("mtp.layers.1.mixer.shared_experts.up_proj.weight", shape_of({kSharedInter, kHidden}));
    p->shared_down = load_bf16("mtp.layers.1.mixer.shared_experts.down_proj.weight", shape_of({kHidden, kSharedInter}));

    p->embed = load_bf16("backbone.embeddings.weight", shape_of({VOCAB, kHidden}));
    p->head_w = load_packed("lm_head.weight", "U8", shape_of({VOCAB, kHidden / 2}));
    p->head_scales = load_packed("lm_head.weight_scale", "F8_E4M3", shape_of({VOCAB, kHidden / 16}));
    const auto scale2 = model.read("lm_head.weight_scale_2");
    if (scale2.size() != sizeof(float)) throw std::runtime_error("nemotron_h MTP: bad lm_head.weight_scale_2");
    std::memcpy(&p->head_scale, scale2.data(), sizeof(float));

    p->gate = p->alloc_f32<float>(std::size_t(kExperts) * kHidden);
    bf16_to_f32_kernel<<<(std::size_t(kExperts) * kHidden + kThreads - 1) / kThreads, kThreads>>>(
        p->gate_bf16, p->gate, kExperts * kHidden);

    const std::size_t kv_elems = static_cast<std::size_t>(p->max_pos) * kKvDim;
    p->kv = p->alloc(2 * kv_elems);
    check(cudaMemset(p->kv, 0, 2 * kv_elems), "kv memset");

    p->e = p->alloc_f32<float>(kHidden);
    p->hn = p->alloc_f32<float>(kHidden);
    p->cat = p->alloc_f32<float>(2 * kHidden);
    p->x = p->alloc_f32<float>(kHidden);
    p->normed = p->alloc_f32<float>(kHidden);
    p->q = p->alloc_f32<float>(kQDIM);
    p->k = p->alloc_f32<float>(kKvDim);
    p->v = p->alloc_f32<float>(kKvDim);
    p->attn = p->alloc_f32<float>(kQDIM);
    p->y = p->alloc_f32<float>(kHidden);
    p->moe_in = p->alloc_f32<float>(kHidden);
    p->act = p->alloc_f32<float>(kTopK * kInter);
    p->routed = p->alloc_f32<float>(kHidden);
    p->shared_act = p->alloc_f32<float>(kSharedInter);
    p->shared = p->alloc_f32<float>(kHidden);
    p->final = p->alloc_f32<float>(kHidden);
    p->logits = p->alloc_f32<float>(VOCAB);
    p->ids = static_cast<int*>(p->alloc(std::size_t(kTopK) * sizeof(int)));
    p->weights = p->alloc_f32<float>(kTopK);
    p->argmax = static_cast<int*>(p->alloc(sizeof(int)));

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

void NemotronMtp::draft(const void* hidden, const void* const aux[12], int32_t token, int64_t pos, int32_t* out,
                        cudaStream_t stream) {
  if (impl_ == nullptr || out == nullptr || aux == nullptr || aux[11] == nullptr)
    throw std::runtime_error("nemotron_h MTP: draft before load or null argument");
  if (pos < 0 || pos >= impl_->max_pos || token < 0 || token >= VOCAB)
    throw std::runtime_error("nemotron_h MTP: token/position out of range");
  (void)hidden;  // MTP consumes the last layer's pre-final-norm row, not the trunk's final-normed row.
  Impl& m = *impl_;
  check(cudaSetDevice(0), "cudaSetDevice");

  check(dense::embedding_row(m.embed, token, m.e, kHidden, stream), "mtp embedding");
  check(dense::rms_norm(static_cast<const float*>(aux[11]), m.hnorm, m.hn, kHidden, EPS, stream), "mtp hnorm");
  check(dense::rms_norm(m.e, m.enorm, m.e, kHidden, EPS, stream), "mtp enorm");
  concat_kernel<<<(2 * kHidden + kThreads - 1) / kThreads, kThreads, 0, stream>>>(m.e, m.hn, m.cat, kHidden);
  check(cudaGetLastError(), "mtp concat");
  check(dense::gemv_bf16(m.eh_proj, m.cat, m.x, kHidden, 2 * kHidden, stream), "mtp eh_proj");

  check(dense::rms_norm(m.x, m.attn_norm, m.normed, kHidden, EPS, stream), "mtp attn norm");
  check(dense::gemv_bf16(m.q_w, m.normed, m.q, kQDIM, kHidden, stream), "mtp q");
  check(dense::gemv_bf16(m.k_w, m.normed, m.k, kKvDim, kHidden, stream), "mtp k");
  check(dense::gemv_bf16(m.v_w, m.normed, m.v, kKvDim, kHidden, stream), "mtp v");

  kernels::AttnArgs attn;
  attn.q = m.q;
  attn.k_new = m.k;
  attn.v_new = m.v;
  attn.k_cache = m.kv;
  attn.v_cache = static_cast<std::uint8_t*>(m.kv) + static_cast<std::size_t>(m.max_pos) * kKvDim;
  attn.k_scale = 1.0f;
  attn.v_scale = 1.0f;
  attn.out = m.attn;
  attn.position = pos;
  attn.pos_begin = 0;
  attn.pos_count = pos + 1;
  attn.cache_rows = m.max_pos;
  attn.max_pos = m.max_pos;
  attn.heads = Shape30::HEADS;
  attn.kv_heads = KV_HEADS;
  attn.head_dim = kHeadDim;
  attn.kv_fp8 = true;  // MTP has no K/V scale tensors; unit scale matches the encoding used by the oracle.
  if (!kernels::decode_attn(attn, stream)) throw std::runtime_error("nemotron_h MTP: attention cache band overrun");
  check(dense::gemv_bf16(m.o_w, m.attn, m.y, kHidden, kQDIM, stream), "mtp o");
  add_kernel<<<(kHidden + kThreads - 1) / kThreads, kThreads, 0, stream>>>(m.x, m.y, m.x, kHidden);
  check(cudaGetLastError(), "mtp attn residual");

  check(dense::rms_norm(m.x, m.ffn_norm, m.moe_in, kHidden, EPS, stream), "mtp ffn norm");
  route_moe(m.gate, m.bias, m.moe_in, 1, kHidden, m.moe, m.ids, m.weights, stream);
  expert_gate_kernel<<<dim3(kTopK, kInter), kThreads, 0, stream>>>(m.expert_up, m.moe_in, m.act, m.ids, kInter,
                                                                  kHidden);
  check(cudaGetLastError(), "mtp expert gate");
  expert_down_kernel<<<kHidden, kThreads, 0, stream>>>(m.expert_down, m.act, m.ids, m.weights, kTopK, kHidden,
                                                       kInter, m.routed);
  check(cudaGetLastError(), "mtp expert down");
  expert_gate_kernel<<<dim3(1, kSharedInter), kThreads, 0, stream>>>(m.shared_up, m.moe_in, m.shared_act, nullptr,
                                                                     kSharedInter, kHidden);
  check(cudaGetLastError(), "mtp shared gate");
  expert_down_kernel<<<kHidden, kThreads, 0, stream>>>(m.shared_down, m.shared_act, nullptr, nullptr, 1, kHidden,
                                                       kSharedInter, m.shared);
  check(cudaGetLastError(), "mtp shared down");
  add_kernel<<<(kHidden + kThreads - 1) / kThreads, kThreads, 0, stream>>>(m.x, m.routed, m.x, kHidden);
  add_kernel<<<(kHidden + kThreads - 1) / kThreads, kThreads, 0, stream>>>(m.x, m.shared, m.x, kHidden);
  check(cudaGetLastError(), "mtp ffn residual");

  ln_kernel<<<1, kThreads, 0, stream>>>(m.x, m.final_norm, m.final, kHidden, EPS);
  check(cudaGetLastError(), "mtp final norm");
  quant::Nvfp4GemvArgs head;
  head.w = m.head_w;
  head.scales = m.head_scales;
  head.scale = m.head_scale;
  head.x = m.final;
  head.y = m.logits;
  head.rows = VOCAB;
  head.cols = kHidden;
  check(quant::nvfp4_gemv(head, stream), "mtp lm_head");
  check(dense::argmax(m.logits, VOCAB, m.argmax, nullptr, stream), "mtp argmax");
  check(cudaStreamSynchronize(stream), "mtp sync");
  check(cudaMemcpy(out, m.argmax, sizeof(int32_t), cudaMemcpyDeviceToHost), "mtp token readback");
}

}  // namespace oblinfer::arch::nemotron_h
