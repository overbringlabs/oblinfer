// The Qwen4-35B-A3B MTP drafter (PR-5d): the eager correctness path of the nextn block. It reuses the pack's
// own GR / QSA / router kernels and qwen35moe's bf16_moe_apply (the packed BF16 routed experts) and rope/split
// TUs - the trunk geometry and the expert dialect are identical between the packs, the same precedent that lets
// the eager decoder link them. The layer body is a transcription of the trunk's full_layer + moe with the mtp
// name prefix and a single-slot cache; the only genuinely new arithmetic is the per-stream fc input.
#include "arch/qwen4/model/mtp.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "arch/qwen35moe/kernels/attn/rope_norm.h"
#include "arch/qwen35moe/kernels/moe/moe_apply.h"
#include "arch/qwen35moe/kernels/mtp/mtp_experts.h"
#include "arch/qwen4/kernels/moe/router.h"
#include "arch/qwen4/kernels/qsa/qsa.h"
#include "kernels/dense/dense_ops.h"

namespace oblinfer::arch::qwen4 {
namespace {

namespace xattn = oblinfer::arch::qwen35moe::kernels;   // rope/split, axpy, bf16 packed MoE
namespace dense = oblinfer::kernels::dense;
namespace ple_k = oblinfer::arch::qwen4::kernels;

constexpr const char* kMtp = "mtp.";
constexpr const char* kMtpLayer = "mtp.layers.0.";
constexpr const char* kEmbed = "model.language_model.embed_tokens.weight";
constexpr const char* kHead = "lm_head.weight";

void check(cudaError_t err, const char* what) {
  if (err == cudaSuccess) return;
  throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

// ------------------------------------------------------------------ inline kernels

// x[i] = float(bf16(x[i])) in place: the fc-input norms hand their operand to the projections at the
// precision the reference rounds to (vLLM's rms returns bf16; the plan's "then bf16").
__global__ void round_bf16_kernel(float* __restrict__ x, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    x[i] = __bfloat162float(__float2bfloat16_rn(x[i]));
}

// s[c*HIDDEN + i] = float(bf16(h2[c*HIDDEN + i] + e2[i])): the drafter stack, the embedding half broadcast
// to every stream, rounded exactly as the plan's X_mtp[t][s] = fp32(bf16(h[t][s] + e[t])).
__global__ void add_streams_kernel(const float* __restrict__ h2, const float* __restrict__ e2,
                                   float* __restrict__ s) {
  for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
    const float e = e2[i];
#pragma unroll
    for (int c = 0; c < HC_COUNT; ++c) {
      const float v = h2[c * HIDDEN + i] + e;
      s[c * HIDDEN + i] = __bfloat162float(__float2bfloat16_rn(v));
    }
  }
}

// One token's K and V rows into the drafter's BF16 cache slabs (row stride KV_DIM).
__global__ void append_kv_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                 __nv_bfloat16* __restrict__ k_row,
                                 __nv_bfloat16* __restrict__ v_row) {
  for (int i = threadIdx.x; i < KV_DIM; i += blockDim.x) {
    k_row[i] = __float2bfloat16_rn(k[i]);
    v_row[i] = __float2bfloat16_rn(v[i]);
  }
}

__global__ void append_idxk_kernel(const float* __restrict__ raw, __nv_bfloat16* __restrict__ row) {
  for (int i = threadIdx.x; i < INDEXER_HEAD_DIM; i += blockDim.x)
    row[i] = __float2bfloat16_rn(raw[i]);
}

__global__ void silu_mul_kernel(float* __restrict__ gate_out, const float* __restrict__ up_out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const float g = gate_out[i];
    gate_out[i] = g / (1.0f + expf(-g)) * up_out[i];
  }
}

}  // namespace

MtpDrafter::MtpDrafter() = default;

MtpDrafter::~MtpDrafter() {
  for (auto& [key, p] : f32_) {
    (void)key;
    if (p) cudaFree(p);
  }
  for (auto& [dev, p] : allocs_) {
    if (!p) continue;
    cudaSetDevice(dev);
    cudaFree(p);
  }
}

void* MtpDrafter::ptr(const std::string& name) const {
  const auto it = placed_.find(name);
  if (it == placed_.end()) throw std::runtime_error("mtp tensor not placed: " + name);
  const PlacedTensor& p = *it->second;
  return static_cast<std::byte*>(arena_->spans[std::size_t(p.span)].device) + p.offset;
}

const float* MtpDrafter::f32(const std::string& name, bool plus_one) {
  const std::string key = plus_one ? name + "#1" : name;
  const auto hit = f32_.find(key);
  if (hit != f32_.end()) return hit->second;
  const auto it = placed_.find(name);
  if (it == placed_.end()) throw std::runtime_error("mtp tensor not placed: " + name);
  const PlacedTensor& p = *it->second;
  const std::size_t count = p.bytes / 2;  // bf16 source
  std::vector<__nv_bfloat16> staging(count);
  check(cudaSetDevice(arena_->spans[std::size_t(p.span)].cuda_device), "f32 device");
  check(cudaMemcpy(staging.data(), ptr(name), p.bytes, cudaMemcpyDeviceToHost), "bf16 read");
  std::vector<float> fp32(count);
  for (std::size_t i = 0; i < count; ++i)
    fp32[i] = __bfloat162float(staging[i]) + (plus_one ? 1.0f : 0.0f);
  float* device = nullptr;
  check(cudaMalloc(&device, count * 4), "f32 view alloc");
  allocs_.emplace_back(arena_->spans[std::size_t(p.span)].cuda_device, device);
  check(cudaMemcpy(device, fp32.data(), count * 4, cudaMemcpyHostToDevice), "f32 write");
  f32_[key] = device;
  return device;
}

bool MtpDrafter::init_from_arena(const TextArena& arena, int max_pos, std::string* error) {
  try {
    arena_ = &arena;
    max_pos_ = max_pos;
    dev0_ = arena.spans[0].cuda_device;
    check(cudaSetDevice(dev0_), "mtp set device 0");

    for (const PlacedTensor& p : arena.placed) {
      const auto hit = placed_.find(p.name);
      if (hit == placed_.end() || (hit->second->bytes == 0 && p.bytes != 0)) placed_[p.name] = &p;
    }
    // The drafter reads the trunk artifacts on span 0; refuse if the export split them away from card 0.
    for (const char* borrowed : {kEmbed, kHead}) {
      const auto it = placed_.find(borrowed);
      if (it == placed_.end()) {
        if (error) *error = std::string("mtp: borrowed trunk tensor missing: ") + borrowed;
        return false;
      }
      if (it->second->span != 0) {
        if (error) *error = std::string("mtp: borrowed trunk tensor off span 0: ") + borrowed;
        return false;
      }
    }

    auto alloc_at = [this](std::size_t bytes) {
      void* p = nullptr;
      check(cudaMalloc(&p, std::max<std::size_t>(bytes, 1)), "mtp alloc");
      allocs_.emplace_back(dev0_, p);
      return p;
    };

    // stack + staging
    s_ = static_cast<float*>(alloc_at(HC_COUNT * HIDDEN * 4));
    chain_ = static_cast<float*>(alloc_at(HC_COUNT * HIDDEN * 4));
    hn_ = static_cast<float*>(alloc_at(HC_COUNT * HIDDEN * 4));
    h2_ = static_cast<float*>(alloc_at(HC_COUNT * HIDDEN * 4));
    emb_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    en_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    e2_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    mixed_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    mixed2_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    y_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    inject_ = static_cast<float*>(alloc_at(HC_COUNT * 4));
    inject2_ = static_cast<float*>(alloc_at(HC_COUNT * 4));

    // QSA activations + the drafter's own single-layer BF16 cache
    qgate_ = static_cast<float*>(alloc_at(Q_PROJ_ROWS * 4));
    q_attn_ = static_cast<float*>(alloc_at(Q_DIM * 4));
    gate_attn_ = static_cast<float*>(alloc_at(Q_DIM * 4));
    k_ = static_cast<float*>(alloc_at(KV_DIM * 4));
    v_ = static_cast<float*>(alloc_at(KV_DIM * 4));
    attn_out_ = static_cast<float*>(alloc_at(Q_DIM * 4));
    idxqk_ = static_cast<float*>(alloc_at((INDEXER_N_HEADS * INDEXER_HEAD_DIM + INDEXER_HEAD_DIM) * 4));
    k_cache_ = static_cast<__nv_bfloat16*>(alloc_at(std::size_t(max_pos) * KV_DIM * 2));
    v_cache_ = static_cast<__nv_bfloat16*>(alloc_at(std::size_t(max_pos) * KV_DIM * 2));
    idx_cache_ = static_cast<__nv_bfloat16*>(alloc_at(std::size_t(max_pos) * INDEXER_HEAD_DIM * 2));
    scores_ = static_cast<float*>(alloc_at(std::size_t(max_pos / ple_k::IDX_R) * 4));
    sel_ = static_cast<int*>(alloc_at(ple_k::IDX_TOPK_BLOCKS * sizeof(int)));
    n_sel_ = static_cast<int*>(alloc_at(sizeof(int)));

    // MoE (packed BF16)
    moe_out_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    shared_out_ = static_cast<float*>(alloc_at(HIDDEN * 4));
    shared_h_ = static_cast<float*>(alloc_at(SHARED_INTER * 4));
    shared_up_ = static_cast<float*>(alloc_at(SHARED_INTER * 4));
    router_logits_ = static_cast<float*>(alloc_at(ple_k::ROUTER_EXPERTS * 4));
    ids_ = static_cast<int*>(alloc_at(ple_k::ROUTER_TOP_K * sizeof(int)));
    weights_ = static_cast<float*>(alloc_at(ple_k::ROUTER_TOP_K * 4));
    gate_scalar_ = static_cast<float*>(alloc_at(4));
    moe_scratch_ = static_cast<float*>(alloc_at(std::size_t(ple_k::ROUTER_TOP_K) * MOE_INTER * 4));

    logits_dev_ = static_cast<float*>(alloc_at(std::size_t(VOCAB) * 4));
    logits_host_.resize(VOCAB);

    // The GR workspace (xn, gated, lo for one token) - explicit, caller-owned (gr.h contract).
    {
      const ple_k::GrShapes shapes{HIDDEN, HC_COUNT, HC_LOWRANK};
      void* base = alloc_at(ple_k::gr_workspace_bytes(shapes) + 16);
      ple_k::gr_workspace_init(shapes, base, gr_ws_);
    }

    // Init hygiene: the cache-like buffers start zeroed so a fresh arena and a reused one read identically
    // before the first write per position (the determinism precondition the trunk decoder uses).
    check(cudaMemset(k_cache_, 0, std::size_t(max_pos) * KV_DIM * 2), "mtp k zero");
    check(cudaMemset(v_cache_, 0, std::size_t(max_pos) * KV_DIM * 2), "mtp v zero");
    check(cudaMemset(idx_cache_, 0, std::size_t(max_pos) * INDEXER_HEAD_DIM * 2), "mtp idx zero");
    check(cudaMemset(n_sel_, 0, sizeof(int)), "mtp n_sel zero");

    check(cudaDeviceSynchronize(), "mtp init drain");
    std::fprintf(stderr, "[qwen4] mtp drafter init: max_pos %d, cache %.2f GB, packed BF16 experts on span 0\n",
                 max_pos_,
                 2.0 * double(std::size_t(max_pos) * KV_DIM * 2 + std::size_t(max_pos) * INDEXER_HEAD_DIM * 2) / 1e9);
    std::fflush(stderr);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

void MtpDrafter::reset() {
  check(cudaSetDevice(dev0_), "mtp reset device");
  check(cudaMemset(n_sel_, 0, sizeof(int)), "mtp n_sel reset");
  check(cudaDeviceSynchronize(), "mtp reset drain");
}

// ------------------------------------------------------------------ the forward stages

void MtpDrafter::fc_input(const float* trunk_stack, int draft_token) {
  // hn = rms(trunk_stack, pre_fc_norm_hidden) over the whole [HC*HIDDEN] stack, then rounded to bf16.
  check(dense::rms_norm(trunk_stack, f32(kMtp + std::string("pre_fc_norm_hidden.weight"), true), hn_,
                        HC_COUNT * HIDDEN, EPS, nullptr),
        "mtp pre_fc_norm_hidden");
  round_bf16_kernel<<<(HC_COUNT * HIDDEN + 255) / 256, 256>>>(hn_, HC_COUNT * HIDDEN);
  check(cudaGetLastError(), "mtp round hn");

  // h2[c] = fc_hidden @ hn[c*HIDDEN], the same weight shared across the HC streams.
  const auto* fch = static_cast<const __nv_bfloat16*>(ptr(kMtp + std::string("fc_hidden.weight")));
  for (int c = 0; c < HC_COUNT; ++c)
    check(dense::gemv_bf16(fch, hn_ + std::size_t(c) * HIDDEN, h2_ + std::size_t(c) * HIDDEN, HIDDEN,
                           HIDDEN, nullptr),
          "mtp fc_hidden");

  // e2 = fc_embedding @ rms(embed[draft_token], pre_fc_norm_embedding).
  check(dense::embedding_row(static_cast<const __nv_bfloat16*>(ptr(kEmbed)), draft_token, emb_, HIDDEN,
                             nullptr),
        "mtp embed");
  check(dense::rms_norm(emb_, f32(kMtp + std::string("pre_fc_norm_embedding.weight"), true), en_, HIDDEN,
                        EPS, nullptr),
        "mtp pre_fc_norm_embedding");
  round_bf16_kernel<<<(HIDDEN + 255) / 256, 256>>>(en_, HIDDEN);
  check(cudaGetLastError(), "mtp round en");
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(kMtp + std::string("fc_embedding.weight"))),
                         en_, e2_, HIDDEN, HIDDEN, nullptr),
        "mtp fc_embedding");

  // s[c] = fp32(bf16(h2[c] + e2)).
  add_streams_kernel<<<1, 256>>>(h2_, e2_, s_);
  check(cudaGetLastError(), "mtp add_streams");
}

void MtpDrafter::gr_read(const std::string& base, bool with_inject, float* mixed, float* inject) {
  ple_k::GrReadArgs a;
  a.R = s_;
  a.w_norm = static_cast<const __nv_bfloat16*>(ptr(base + ".hc_norm.weight"));
  a.w_down = static_cast<const __nv_bfloat16*>(ptr(base + ".input_mix_weight_down.weight"));
  a.w_up = static_cast<const __nv_bfloat16*>(ptr(base + ".input_mix_weight_up.weight"));
  a.w_inject =
      with_inject ? static_cast<const __nv_bfloat16*>(ptr(base + ".block_inject_weight.weight")) : nullptr;
  a.eps = EPS;
  a.shapes = {HIDDEN, HC_COUNT, HC_LOWRANK};
  a.ws = &gr_ws_;
  a.mixed = mixed;
  a.inject = inject;
  check(ple_k::gr_read(a, nullptr), "mtp gr_read");
}

void MtpDrafter::gr_write(const float* block_out, const float* inject) {
  ple_k::GrWriteArgs a;
  a.R = s_;
  a.block_out = block_out;
  a.inject = inject;
  a.shapes = {HIDDEN, HC_COUNT, HC_LOWRANK};
  a.R_out = s_;
  check(ple_k::gr_write(a, nullptr), "mtp gr_write");
}

void MtpDrafter::qsa_layer(int pos) {
  const std::string p = kMtpLayer + std::string("self_attn.");
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "q_proj.weight")), mixed_, qgate_,
                         Q_PROJ_ROWS, HIDDEN, nullptr),
        "mtp q_proj");
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "k_proj.weight")), mixed_, k_, KV_DIM,
                         HIDDEN, nullptr),
        "mtp k_proj");
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "v_proj.weight")), mixed_, v_, KV_DIM,
                         HIDDEN, nullptr),
        "mtp v_proj");

  xattn::SplitQGateArgs split;
  split.qgate = qgate_;
  split.q = q_attn_;
  split.gate = gate_attn_;
  split.heads = HEADS;
  split.head_dim = HEAD_DIM;
  check(xattn::split_q_gate(split, nullptr), "mtp split q gate");

  xattn::NormRopeArgs rope;
  rope.q = q_attn_;
  rope.k = k_;
  rope.q_weight = f32(p + "q_norm.weight", true);
  rope.k_weight = f32(p + "k_norm.weight", true);
  rope.pos = pos;
  rope.eps = EPS;
  check(xattn::qk_norm_rope(rope, nullptr), "mtp qk norm rope");

  append_kv_kernel<<<1, 256>>>(k_, v_, k_cache_ + std::size_t(pos) * KV_DIM,
                               v_cache_ + std::size_t(pos) * KV_DIM);
  check(cudaGetLastError(), "mtp append kv");

  // The indexer: one fused projection, the query half normed + rotated, the key row cached raw.
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "indexer.index_qk_proj.weight")),
                         mixed_, idxqk_, ple_k::IDX_HEADS * ple_k::IDX_DIM + ple_k::IDX_DIM, HIDDEN, nullptr),
        "mtp indexer proj");
  ple_k::QsaQNormRopeArgs qa;
  qa.q = idxqk_;
  qa.q_weight = static_cast<const __nv_bfloat16*>(ptr(p + "indexer.q_layernorm.weight"));
  qa.pos = pos;
  check(ple_k::qsa_q_norm_rope(qa, nullptr), "mtp indexer q rope");
  append_idxk_kernel<<<1, 128>>>(idxqk_ + ple_k::IDX_HEADS * ple_k::IDX_DIM,
                                 idx_cache_ + std::size_t(pos) * ple_k::IDX_DIM);
  check(cudaGetLastError(), "mtp append idxk");

  ple_k::QsaScoreArgs sa;
  sa.q_idx = idxqk_;
  sa.raw_keys = idx_cache_;
  sa.k_weight = static_cast<const __nv_bfloat16*>(ptr(p + "indexer.k_layernorm.weight"));
  sa.n_kv = pos + 1;
  sa.scores = scores_;
  check(ple_k::qsa_score(sa, nullptr), "mtp indexer score");

  ple_k::QsaSelectArgs se;
  se.scores = scores_;
  se.n_complete = (pos + 1) / ple_k::IDX_R;
  se.sel_blocks = sel_;
  se.n_sel = n_sel_;
  check(ple_k::qsa_select(se, nullptr), "mtp indexer select");

  ple_k::QsaAttendArgs at;
  at.q = q_attn_;
  at.gate = gate_attn_;
  at.k_cache = k_cache_;
  at.v_cache = v_cache_;
  at.sel_blocks = sel_;
  at.n_sel = n_sel_;
  at.tail_start = se.n_complete * ple_k::IDX_R;
  at.n_kv = pos + 1;
  at.out = attn_out_;
  check(ple_k::qsa_attend(at, nullptr), "mtp qsa attend");

  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "o_proj.weight")), attn_out_, y_,
                         HIDDEN, Q_DIM, nullptr),
        "mtp o_proj");
}

void MtpDrafter::moe() {
  const std::string p = kMtpLayer + std::string("mlp.");
  ple_k::RouterArgs router;
  router.weight = static_cast<const __nv_bfloat16*>(ptr(p + "gate.weight"));
  router.x = mixed2_;
  router.ids = ids_;
  router.weights = weights_;
  router.logits = router_logits_;
  check(ple_k::route(router, nullptr), "mtp router");

  // The routed experts: packed BF16, ids and weights read on the device (qwen35moe's bf16_moe_apply).
  xattn::Bf16MoeArgs a;
  a.gate_up = static_cast<const __nv_bfloat16*>(ptr(p + "experts.gate_up_proj"));
  a.down = static_cast<const __nv_bfloat16*>(ptr(p + "experts.down_proj"));
  a.x = mixed2_;
  a.ids = ids_;
  a.weights = weights_;
  a.y = moe_out_;
  a.scratch_h = moe_scratch_;
  check(xattn::bf16_moe_apply(a, nullptr), "mtp bf16 moe");

  // The shared expert: BF16 dense projections, gated by sigmoid(shared_expert_gate . x).
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "shared_expert.gate_proj.weight")),
                         mixed2_, shared_h_, SHARED_INTER, HIDDEN, nullptr),
        "mtp shared gate");
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "shared_expert.up_proj.weight")),
                         mixed2_, shared_up_, SHARED_INTER, HIDDEN, nullptr),
        "mtp shared up");
  silu_mul_kernel<<<4, 256>>>(shared_h_, shared_up_, SHARED_INTER);
  check(cudaGetLastError(), "mtp shared silu");
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "shared_expert.down_proj.weight")),
                         shared_h_, shared_out_, HIDDEN, SHARED_INTER, nullptr),
        "mtp shared down");
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "shared_expert_gate.weight")), mixed2_,
                         gate_scalar_, 1, HIDDEN, nullptr),
        "mtp shared gate scalar");
  float gs = 0.0f;
  check(cudaMemcpy(&gs, gate_scalar_, 4, cudaMemcpyDeviceToHost), "mtp shared gate read");
  const float w = 1.0f / (1.0f + std::exp(-gs));
  check(xattn::axpy(moe_out_, shared_out_, w, HIDDEN, nullptr), "mtp shared merge");
}

bool MtpDrafter::draft(const float* trunk_stack, int draft_token, int pos, int* next_token,
                       std::string* error) {
  try {
    if (pos < 0 || pos >= max_pos_) {
      if (error) *error = "mtp position out of range";
      return false;
    }
    check(cudaSetDevice(dev0_), "mtp draft device");
    fc_input(trunk_stack, draft_token);
    gr_read(kMtpLayer + std::string("attn_hyper_connection"), true, mixed_, inject_);
    qsa_layer(pos);
    gr_write(y_, inject_);
    gr_read(kMtpLayer + std::string("mlp_hyper_connection"), true, mixed2_, inject2_);
    moe();
    gr_write(moe_out_, inject2_);

    // Hand the block's final residual to the next chain row before the mixer reads it (the mixer is
    // read-only on the stack, but the next draft overwrites s_ with its own input).
    check(cudaMemcpyAsync(chain_, s_, std::size_t(HC_COUNT) * HIDDEN * 4, cudaMemcpyDeviceToDevice,
                          nullptr),
          "mtp chain copy");

    gr_read(kMtp + std::string("hyper_connection_mixer"), false, mixed_, nullptr);
    check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(kHead)), mixed_, logits_dev_, VOCAB,
                           HIDDEN, nullptr),
          "mtp head");
    check(cudaMemcpy(logits_host_.data(), logits_dev_, std::size_t(VOCAB) * 4, cudaMemcpyDeviceToHost),
          "mtp logits read");
    check(cudaDeviceSynchronize(), "mtp draft drain");
    *next_token = int(std::max_element(logits_host_.begin(), logits_host_.end()) - logits_host_.begin());
    check(cudaGetLastError(), "mtp draft tail");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

int MtpDrafter::draft_chain(const float* trunk_stack, int seed_token, int pos, int n,
                            std::vector<int>& tokens, std::string* error) {
  tokens.clear();
  const float* stack_in = trunk_stack;
  int token = seed_token;
  for (int i = 0; i < n; ++i) {
    int next = -1;
    if (!draft(stack_in, token, pos + i, &next, error)) return int(tokens.size());
    tokens.push_back(next);
    stack_in = chain_;  // rows i>0 read the previous row's residual, not the trunk's
    token = next;
  }
  return int(tokens.size());
}

}  // namespace oblinfer::arch::qwen4
