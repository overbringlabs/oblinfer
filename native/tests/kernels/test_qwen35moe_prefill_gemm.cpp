// Parity of the prefill-width GEMMs against the shipped decode kernels, on the real checkpoint.
//
// Three paths are compared at M = 1, 8, 64, 128 and 512:
//   * dense FP8    — layer 0's `linear_attn.in_proj_qkv` [8192, 2048], against the shipped single-token
//                    `fp8_gemv` run once per row;
//   * dense BF16   — layer 0's `mlp.gate.weight` [256, 2048] (the router), against `dense::gemv_bf16`;
//   * dense NVFP4  — `lm_head` [248320, 2048], against the shipped `nvfp4_gemv`;
//   * grouped      — layer 0's routed experts over a real 512-position prompt: the real router ids and the
//                    real softmax weights of every position, against the shipped `nvfp4_gemv` chain per
//                    (token, expert) pair.
// Every activation row is a real one: the harness runs layer 0 (embedding, RMSNorm, GDN, residual, post
// attention RMSNorm) over the 512-token prompt with the single-token kernels and records the post-attention
// norm and the router output of every position.
//
// Tolerances: the fp32 paths (FFMA) must agree with the shipped kernels to 1e-5 of the output scale, which is
// max|a - b| / max|b| over the whole matrix — fp32 reduction order, nothing else. The mma-f16 path rounds
// activations and weights to fp16 and is held to 2e-3 of the same scale; it prints what it got.
//
// Skipped unless QWEN35MOE_SNAPSHOT points at nvidia/Qwen3.6-35B-A3B-NVFP4, and off sm_120.
#include "common/test_util.h"

#include "arch/qwen35moe/kernels/batch/batch_moe.h"
#include "arch/qwen35moe/kernels/moe/moe_apply.h"
#include "arch/qwen35moe/kernels/moe/router.h"
#include "arch/qwen35moe/kernels/prefill/prefill_gemm.h"
#include "arch/qwen35moe/kernels/prefill/prefill_moe.h"
#include "arch/qwen35moe/model/model_data.h"
#include "arch/qwen35moe/model/placement.h"
#include "arch/qwen35moe/model/uploader.h"
#include "kernels/dense/dense_ops.h"
#include "kernels/gdn/conv.h"
#include "kernels/gdn/gates.h"
#include "kernels/gdn/gdn.h"
#include "kernels/quant/gemv.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace ingine;
using namespace ingine::test;
namespace qwen = ingine::arch::qwen35moe;
namespace bk = ingine::arch::qwen35moe::kernels;
namespace dense = ingine::kernels::dense;
namespace gdn = ingine::kernels::gdn;
namespace quant = ingine::kernels::quant;

namespace {

bool ok_all = true;
long checks_run = 0;

void check(bool cond, const std::string& what) {
  ++checks_run;
  std::printf("%s %s\n", cond ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  ok_all = ok_all && cond;
}

bool have_sm120() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return false;
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  return p.major == 12 && p.minor == 0;
}

#define CUDA_OK(expr)                                                        \
  do {                                                                       \
    cudaError_t e_ = (expr);                                                 \
    if (e_ != cudaSuccess) {                                                 \
      std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #expr,     \
                   cudaGetErrorString(e_));                                  \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

std::string layer_name(int l, const char* suffix) {
  return "model.language_model.layers." + std::to_string(l) + "." + suffix;
}

// max|a - b| and max|b| over a device matrix, in 8 MB windows so nothing large lands on the host.
struct Diff {
  double worst = 0.0;
  double scale = 0.0;
  double rel() const { return worst / (scale > 0 ? scale : 1.0); }
};

void diff_accum(const float* a, const float* b, std::size_t count, Diff* d) {
  constexpr std::size_t kWindow = 2u << 20;
  std::vector<float> ha(kWindow), hb(kWindow);
  for (std::size_t off = 0; off < count; off += kWindow) {
    const std::size_t n = std::min(kWindow, count - off);
    cudaError_t e = cudaMemcpy(ha.data(), a + off, n * 4, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
      std::printf("diff_accum: copy a off=%zu n=%zu count=%zu: %s\n", off, n, count, cudaGetErrorString(e));
      std::exit(1);
    }
    e = cudaMemcpy(hb.data(), b + off, n * 4, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
      std::printf("diff_accum: copy b off=%zu n=%zu count=%zu: %s\n", off, n, count, cudaGetErrorString(e));
      std::exit(1);
    }
    for (std::size_t i = 0; i < n; ++i) {
      d->worst = std::max(d->worst, std::fabs(double(ha[i]) - double(hb[i])));
      d->scale = std::max(d->scale, std::fabs(double(hb[i])));
    }
  }
}

// ---- the checkpoint ---------------------------------------------------------------------------------------

struct Model {
  qwen::TextArena* arena = nullptr;
  std::map<std::string, const qwen::PlacedTensor*> placed;
  std::map<std::string, float> scalars;
  std::map<std::string, float*> f32cache;
  int dev0 = 0, dev1 = 0;

  const void* ptr(const std::string& name) const {
    const auto it = placed.find(name);
    if (it == placed.end()) throw std::runtime_error("not placed: " + name);
    const qwen::PlacedTensor& p = *it->second;
    return static_cast<std::byte*>(arena->spans[std::size_t(p.span)].device) + p.offset;
  }
  int device_of(const std::string& name) const {
    return arena->spans[std::size_t(placed.at(name)->span)].cuda_device;
  }
  float scalar(const std::string& name, float fallback) const {
    const auto it = scalars.find(name);
    return it == scalars.end() ? fallback : it->second;
  }
  // A bf16 (or, with plus_one, bf16 + 1) tensor as fp32 on dev0; the chain kernels want fp32 norms.
  const float* f32(const std::string& name, bool plus_one) {
    const std::string key = plus_one ? name + "#1" : name;
    const auto hit = f32cache.find(key);
    if (hit != f32cache.end()) return hit->second;
    const std::size_t count = placed.at(name)->bytes / 2;
    std::vector<__nv_bfloat16> staging(count);
    CUDA_OK(cudaSetDevice(device_of(name)));
    CUDA_OK(cudaMemcpy(staging.data(), ptr(name), count * 2, cudaMemcpyDeviceToHost));
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) out[i] = __bfloat162float(staging[i]) + (plus_one ? 1.0f : 0.0f);
    CUDA_OK(cudaSetDevice(dev0));
    float* dev = nullptr;
    CUDA_OK(cudaMalloc(&dev, count * 4));
    CUDA_OK(cudaMemcpy(dev, out.data(), count * 4, cudaMemcpyHostToDevice));
    f32cache[key] = dev;
    return dev;
  }

  void init(qwen::TextArena& ar) {
    arena = &ar;
    dev0 = arena->spans[0].cuda_device;
    dev1 = arena->spans.size() > 1 ? arena->spans[1].cuda_device : dev0;
    for (const auto& p : arena->placed) placed[p.name] = &p;
    for (const auto& p : arena->placed) {
      const bool s2 = p.name.ends_with(".weight_scale_2");
      const bool s1 = !s2 && p.name.ends_with(".weight_scale");
      if (p.bytes == 4 && (s1 || s2)) {
        CUDA_OK(cudaSetDevice(device_of(p.name)));
        float v = 0.0f;
        CUDA_OK(cudaMemcpy(&v, ptr(p.name), 4, cudaMemcpyDeviceToHost));
        scalars[p.name] = v;
      }
    }
    CUDA_OK(cudaSetDevice(dev0));
  }
};

// ---- layer 0 of the prompt, single-token kernels ----------------------------------------------------------
//
// Only layer 0 is run: its post-attention norm is what the MoE router reads, and it is a real activation of a
// real 512-token prompt (layer 0 is a linear-attention layer, so the recurrence is carried across positions).

struct Layer0 {
  Model* m = nullptr;
  float *x = nullptr, *h = nullptr, *h2 = nullptr, *qkv = nullptr, *qkv2 = nullptr, *z = nullptr, *a = nullptr,
        *b = nullptr, *beta = nullptr, *g = nullptr, *gout = nullptr, *y = nullptr;
  float* gdn_state = nullptr;
  float* conv_state = nullptr;
  int* ids_dev = nullptr;
  float* wts_dev = nullptr;
  float* router_logits = nullptr;

  void init(Model& model) {
    m = &model;
    auto alloc = [&](float** p, std::size_t count) { CUDA_OK(cudaMalloc(reinterpret_cast<void**>(p), count * 4)); };
    alloc(&x, qwen::HIDDEN);
    alloc(&h, qwen::HIDDEN);
    alloc(&h2, qwen::HIDDEN);
    alloc(&y, qwen::HIDDEN);
    alloc(&qkv, qwen::LIN_CONV_DIM);
    alloc(&qkv2, qwen::LIN_CONV_DIM);
    alloc(&z, qwen::LIN_VALUE_DIM_TOT);
    alloc(&a, qwen::LIN_VALUE_HEADS);
    alloc(&b, qwen::LIN_VALUE_HEADS);
    alloc(&beta, qwen::LIN_VALUE_HEADS);
    alloc(&g, qwen::LIN_VALUE_HEADS);
    alloc(&gout, qwen::LIN_VALUE_DIM_TOT);
    alloc(&gdn_state, std::size_t(qwen::LIN_VALUE_HEADS) * qwen::LIN_KEY_DIM * qwen::LIN_VALUE_DIM);
    alloc(&conv_state, std::size_t(qwen::CONV_K - 1) * qwen::LIN_CONV_DIM);
    CUDA_OK(cudaMemset(gdn_state, 0,
                       std::size_t(qwen::LIN_VALUE_HEADS) * qwen::LIN_KEY_DIM * qwen::LIN_VALUE_DIM * 4));
    CUDA_OK(cudaMemset(conv_state, 0, std::size_t(qwen::CONV_K - 1) * qwen::LIN_CONV_DIM * 4));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&ids_dev), qwen::TOP_K * 4));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&wts_dev), qwen::TOP_K * 4));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&router_logits), qwen::EXPERTS * 4));
  }

  void fp8(const std::string& base, const float* xv, float* yv, int rows, int cols) {
    const quant::Fp8GemvArgs args{static_cast<const std::uint8_t*>(m->ptr(base + ".weight")),
                                  m->scalar(base + ".weight_scale", 1.0f), xv, yv, rows, cols};
    CUDA_OK(quant::fp8_gemv(args, nullptr));
  }

  // One position: embedding -> input norm -> GDN layer -> residual -> post-attention norm. Leaves the
  // post-attention norm in `h2` and the router output in ids_dev / wts_dev.
  void step(int token) {
    const auto* embed =
        static_cast<const __nv_bfloat16*>(m->ptr("model.language_model.embed_tokens.weight"));
    CUDA_OK(dense::embedding_row(embed, token, x, qwen::HIDDEN, nullptr));
    CUDA_OK(dense::rms_norm(x, m->f32(layer_name(0, "input_layernorm.weight"), true), h, qwen::HIDDEN,
                            qwen::EPS, nullptr));

    const std::string p = layer_name(0, "linear_attn.");
    fp8(p + "in_proj_qkv", h, qkv, qwen::LIN_CONV_DIM, qwen::HIDDEN);
    fp8(p + "in_proj_z", h, z, qwen::LIN_VALUE_DIM_TOT, qwen::HIDDEN);
    CUDA_OK(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(m->ptr(p + "in_proj_a.weight")), h, a,
                             qwen::LIN_VALUE_HEADS, qwen::HIDDEN, nullptr));
    CUDA_OK(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(m->ptr(p + "in_proj_b.weight")), h, b,
                             qwen::LIN_VALUE_HEADS, qwen::HIDDEN, nullptr));

    gdn::ConvStepArgs conv;
    conv.x = qkv;
    conv.weight = m->f32(p + "conv1d.weight", false);
    conv.history = conv_state;
    conv.y = qkv2;
    conv.conv_dim = qwen::LIN_CONV_DIM;
    CUDA_OK(gdn::conv_silu_step(conv, nullptr));

    gdn::GdnGateArgs gates;
    gates.a = a;
    gates.b = b;
    gates.dt_bias = m->f32(p + "dt_bias", false);
    gates.a_log = m->f32(p + "A_log", false);
    gates.beta = beta;
    gates.g = g;
    gates.heads = qwen::LIN_VALUE_HEADS;
    CUDA_OK(gdn::gdn_gates(gates, nullptr));

    gdn::GdnStepArgs step;
    step.q = qkv2;
    step.k = qkv2 + qwen::LIN_KEY_DIM_TOT;
    step.v = qkv2 + 2 * qwen::LIN_KEY_DIM_TOT;
    step.beta = beta;
    step.g = g;
    step.state = gdn_state;
    step.out = gout;
    step.v_heads = qwen::LIN_VALUE_HEADS;
    CUDA_OK(gdn::gdn_recurrent_step(step, nullptr));

    gdn::GatedNormArgs norm;
    norm.x = gout;
    norm.z = z;
    norm.weight = m->f32(p + "norm.weight", false);
    norm.v_heads = qwen::LIN_VALUE_HEADS;
    norm.v_dim = qwen::LIN_VALUE_DIM;
    norm.eps = qwen::EPS;
    CUDA_OK(gdn::gated_norm(norm, nullptr));

    fp8(p + "out_proj", gout, y, qwen::HIDDEN, qwen::LIN_VALUE_DIM_TOT);
    CUDA_OK(bk::axpy(x, y, 1.0f, qwen::HIDDEN, nullptr));
    CUDA_OK(dense::rms_norm(x, m->f32(layer_name(0, "post_attention_layernorm.weight"), true), h2,
                            qwen::HIDDEN, qwen::EPS, nullptr));

    bk::RouterArgs router;
    router.weight = static_cast<const __nv_bfloat16*>(m->ptr(layer_name(0, "mlp.gate.weight")));
    router.x = h2;
    router.ids = ids_dev;
    router.weights = wts_dev;
    router.logits = router_logits;
    CUDA_OK(bk::route(router, nullptr));
  }
};

// Per-layer routed expert table in the shape the grouped path addresses (`BatchExpertBlock`), from the
// placement plan, for one card.
std::vector<bk::BatchExpertBlock> expert_table(Model& m, int l, int card) {
  std::vector<bk::BatchExpertBlock> table(qwen::EXPERTS);
  const qwen::LayerPlan& lp = m.arena->plan.layers[std::size_t(l)];
  std::int64_t off[3][2] = {};
  for (const qwen::TensorSlot& slot : lp.experts.slots) {
    const int proj = slot.projection == qwen::Projection::GateProj   ? 0
                     : slot.projection == qwen::Projection::UpProj   ? 1
                     : slot.projection == qwen::Projection::DownProj ? 2
                                                                     : 3;
    const int art = slot.artifact == qwen::Artifact::Weight ? 0 : slot.artifact == qwen::Artifact::WeightScale ? 1 : 2;
    if (proj < 3 && art < 2) off[proj][art] = std::int64_t(slot.offset);
  }
  const std::int64_t stride = std::int64_t(lp.experts.stride);
  for (int e = 0; e < qwen::EXPERTS; ++e) {
    const std::string base = layer_name(l, "mlp.experts.") + std::to_string(e) + ".";
    const auto it = m.placed.find(base + "gate_proj.weight");
    if (it == m.placed.end()) continue;
    const qwen::PlacedTensor& w = *it->second;
    if (m.arena->spans[std::size_t(w.span)].cuda_device != card) continue;  // expert on the other card
    bk::BatchExpertBlock& b = table[std::size_t(e)];
    b.w_base = static_cast<const std::uint8_t*>(m.ptr(base + "gate_proj.weight")) -
               std::size_t(e) * std::size_t(stride) - std::size_t(off[0][0]);
    b.s_base = static_cast<const std::uint8_t*>(m.ptr(base + "gate_proj.weight_scale")) -
               std::size_t(e) * std::size_t(stride) - std::size_t(off[0][1]);
    b.stride_bytes = stride;
    b.scale_stride_bytes = stride;
    b.gate_w = off[0][0];
    b.up_w = off[1][0];
    b.down_w = off[2][0];
    b.gate_s = off[0][1];
    b.up_s = off[1][1];
    b.down_s = off[2][1];
    b.gate_scale2 = m.scalar(base + "gate_proj.weight_scale_2", 1.0f);
    b.up_scale2 = m.scalar(base + "up_proj.weight_scale_2", 1.0f);
    b.down_scale2 = m.scalar(base + "down_proj.weight_scale_2", 1.0f);
  }
  return table;
}

// The shipped decode path for one (token, expert) pair on this card: three shipped GEMVs with the silu and the
// router weight on the host, exactly the arithmetic `kernels/moe/moe_apply.cu` folds into registers.
void pair_reference(const bk::BatchExpertBlock& L, int e, const float* x_row, float w, std::vector<float>* acc,
                    float* scratch_g, float* scratch_u, float* scratch_d, std::vector<float>* host_h) {
  const std::uint8_t* wb = L.w_base + std::size_t(e) * std::size_t(L.stride_bytes);
  const std::uint8_t* sb = L.s_base + std::size_t(e) * std::size_t(L.scale_stride_bytes);
  const quant::Nvfp4GemvArgs g{wb + L.gate_w, sb + L.gate_s, L.gate_scale2, x_row, scratch_g, bk::MOE_INTER,
                               bk::MOE_HIDDEN};
  const quant::Nvfp4GemvArgs u{wb + L.up_w, sb + L.up_s, L.up_scale2, x_row, scratch_u, bk::MOE_INTER,
                               bk::MOE_HIDDEN};
  CUDA_OK(quant::nvfp4_gemv(g, nullptr));
  CUDA_OK(quant::nvfp4_gemv(u, nullptr));
  std::vector<float>& h = *host_h;
  h.resize(bk::MOE_INTER);
  CUDA_OK(cudaMemcpy(h.data(), scratch_g, bk::MOE_INTER * 4, cudaMemcpyDeviceToHost));
  std::vector<float> up(bk::MOE_INTER);
  CUDA_OK(cudaMemcpy(up.data(), scratch_u, bk::MOE_INTER * 4, cudaMemcpyDeviceToHost));
  for (int i = 0; i < bk::MOE_INTER; ++i) h[std::size_t(i)] = (h[std::size_t(i)] / (1.0f + std::exp(-h[std::size_t(i)]))) * up[std::size_t(i)];
  CUDA_OK(cudaMemcpy(scratch_d, h.data(), bk::MOE_INTER * 4, cudaMemcpyHostToDevice));
  const quant::Nvfp4GemvArgs d{wb + L.down_w, sb + L.down_s, L.down_scale2, scratch_d, scratch_d + bk::MOE_INTER,
                               bk::MOE_HIDDEN, bk::MOE_INTER};
  CUDA_OK(quant::nvfp4_gemv(d, nullptr));
  std::vector<float> down(bk::MOE_HIDDEN);
  CUDA_OK(cudaMemcpy(down.data(), scratch_d + bk::MOE_INTER, bk::MOE_HIDDEN * 4, cudaMemcpyDeviceToHost));
  for (int i = 0; i < bk::MOE_HIDDEN; ++i) (*acc)[std::size_t(i)] += w * down[std::size_t(i)];
}

}  // namespace

int main() {
  const char* snapshot = std::getenv("QWEN35MOE_SNAPSHOT");
  if (!snapshot) {
    std::printf("skip: set QWEN35MOE_SNAPSHOT\n");
    return 77;
  }
  if (!have_sm120()) {
    std::printf("skip: needs sm_120\n");
    return 77;
  }

  // The grouped expert path is the expert-parallel one: an expert lives whole on one card or contributes
  // zeros. The harness pins the placement instead of inheriting the ambient default (which is tp on a pair).
  setenv("QWEN35MOE_SPLIT_MODE", "ep", 1);
  qwen::TextArena arena;
  std::string error;
  if (!qwen::upload_text_model(snapshot, false, -1, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }
  std::printf("stage: uploaded %llu bytes in %.2f s, experts %d/%d, placement %s\n",
              static_cast<unsigned long long>(arena.uploaded_bytes), arena.seconds, arena.experts_on_first,
              qwen::EXPERTS - arena.experts_on_first,
              arena.mode == qwen::PlacementMode::ExpertParallel ? "ep" : "not-ep");
  if (arena.mode != qwen::PlacementMode::ExpertParallel) {
    std::printf("FAIL: the grouped path needs the expert-parallel placement\n");
    return 1;
  }
  std::fflush(stdout);

  Model model;
  model.init(arena);
  Layer0 l0;
  l0.init(model);

  // ---- real prompt: 512 positions through layer 0, recording h2 and the router output
  const int kM = bk::PREFILL_MAX_M;
  const int prompt_len = int(std::getenv("PREFILL_TEST_M") ? std::atoi(std::getenv("PREFILL_TEST_M")) : kM);
  std::vector<int> prompt;
  {
    // The chain harness's prompt, repeated and shifted to the test width: real tokens, real embeddings.
    const std::vector<int> seed = {9707, 11,  1879, 314, 2419, 13, 9656, 11,  625, 429, 316, 3645, 702, 562, 310, 279};
    for (int i = 0; i < prompt_len; ++i) prompt.push_back(seed[std::size_t(i) % seed.size()] + (i / 16) * 37);
  }
  std::vector<float> h2_log;
  std::vector<int> ids_log;
  std::vector<float> wts_log;
  h2_log.reserve(std::size_t(prompt_len) * qwen::HIDDEN);
  ids_log.reserve(std::size_t(prompt_len) * qwen::TOP_K);
  wts_log.reserve(std::size_t(prompt_len) * qwen::TOP_K);
  {
    cudaEvent_t a, b;
    CUDA_OK(cudaEventCreate(&a));
    CUDA_OK(cudaEventCreate(&b));
    CUDA_OK(cudaEventRecord(a));
    for (int i = 0; i < prompt_len; ++i) {
      l0.step(prompt[std::size_t(i)]);
      std::vector<float> h2(qwen::HIDDEN);
      CUDA_OK(cudaMemcpy(h2.data(), l0.h2, qwen::HIDDEN * 4, cudaMemcpyDeviceToHost));
      h2_log.insert(h2_log.end(), h2.begin(), h2.end());
      int ids[qwen::TOP_K];
      float wts[qwen::TOP_K];
      CUDA_OK(cudaMemcpy(ids, l0.ids_dev, qwen::TOP_K * 4, cudaMemcpyDeviceToHost));
      CUDA_OK(cudaMemcpy(wts, l0.wts_dev, qwen::TOP_K * 4, cudaMemcpyDeviceToHost));
      ids_log.insert(ids_log.end(), ids, ids + qwen::TOP_K);
      wts_log.insert(wts_log.end(), wts, wts + qwen::TOP_K);
    }
    CUDA_OK(cudaEventRecord(b));
    CUDA_OK(cudaEventSynchronize(b));
    float ms = 0.f;
    CUDA_OK(cudaEventElapsedTime(&ms, a, b));
    std::printf("stage: %d real positions through layer 0 in %.1f ms (%.1f tok/s single-token path)\n",
                prompt_len, double(ms), prompt_len / (double(ms) / 1e3));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }

  float* xdev = nullptr;
  CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&xdev), std::size_t(kM) * qwen::HIDDEN * 4));
  CUDA_OK(cudaMemcpy(xdev, h2_log.data(), h2_log.size() * 4, cudaMemcpyHostToDevice));

  const int widths[5] = {1, 8, 64, 128, 512};

  // ---- dense FP8, dense BF16 and the NVFP4 head, against the shipped per-token kernels
  struct DenseCase {
    const char* name;
    const char* base;
    int rows;
    int cols;
    bk::PrefillWeight type;
  };
  const DenseCase dense_cases[3] = {
      {"in_proj_qkv", "model.language_model.layers.0.linear_attn.in_proj_qkv", 8192, 2048,
       bk::PrefillWeight::Fp8},
      {"mlp.gate", "model.language_model.layers.0.mlp.gate", 256, 2048, bk::PrefillWeight::Bf16},
      {"lm_head", "lm_head", 248320, 2048, bk::PrefillWeight::Nvfp4},
  };
  for (const DenseCase& c : dense_cases) {
    float* y = nullptr;
    float* ref = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&y), std::size_t(kM) * c.rows * 4));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&ref), std::size_t(8) * c.rows * 4));
    bk::PrefillGemmArgs args;
    args.w = model.ptr(std::string(c.base) + ".weight");
    args.scale = model.scalar(std::string(c.base) + (c.type == bk::PrefillWeight::Nvfp4 ? ".weight_scale_2"
                                                                                          : ".weight_scale"),
                              1.0f);
    args.scales = c.type == bk::PrefillWeight::Nvfp4
                      ? static_cast<const std::uint8_t*>(model.ptr(std::string(c.base) + ".weight_scale"))
                      : nullptr;
    args.x = xdev;
    args.y = y;
    args.rows = c.rows;
    args.cols = c.cols;
    args.type = c.type;
    std::printf("\ndense %s %s [%d, %d]\n", c.name, c.type == bk::PrefillWeight::Fp8 ? "FP8"
                                                : c.type == bk::PrefillWeight::Bf16 ? "BF16"
                                                                                    : "NVFP4",
                c.rows, c.cols);
    // The shipped reference is computed eight rows at a time (its own buffer is eight rows) but every row of
    // every M is compared.
    auto compare = [&](int m) {
      Diff d;
      for (int base = 0; base < m; base += 8) {
        const int cnt = std::min(8, m - base);
        for (int t = 0; t < cnt; ++t) {
          float* yt = ref + std::size_t(t) * c.rows;
          const float* xt = xdev + std::size_t(base + t) * c.cols;
          if (c.type == bk::PrefillWeight::Fp8) {
            const quant::Fp8GemvArgs a{static_cast<const std::uint8_t*>(args.w), args.scale, xt, yt, c.rows,
                                       c.cols};
            CUDA_OK(quant::fp8_gemv(a, nullptr));
          } else if (c.type == bk::PrefillWeight::Bf16) {
            CUDA_OK(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(args.w), xt, yt, c.rows, c.cols, nullptr));
          } else {
            const quant::Nvfp4GemvArgs a{static_cast<const std::uint8_t*>(args.w), args.scales, args.scale, xt, yt,
                                         c.rows, c.cols};
            CUDA_OK(quant::nvfp4_gemv(a, nullptr));
          }
        }
        CUDA_OK(cudaDeviceSynchronize());
        diff_accum(y + std::size_t(base) * c.rows, ref, std::size_t(cnt) * c.rows, &d);
      }
      return d.rel();
    };
    for (int m : widths) {
      if (m > prompt_len) continue;
      args.m = m;
      args.mode = bk::PrefillGemm::MmaF16;
      CUDA_OK(bk::prefill_gemm(args, nullptr));
      CUDA_OK(cudaDeviceSynchronize());
      const double d_mma = compare(m);
      args.mode = bk::PrefillGemm::Ffma;
      CUDA_OK(bk::prefill_gemm(args, nullptr));
      CUDA_OK(cudaDeviceSynchronize());
      const double d_ffma = compare(m);
      char line[256];
      std::snprintf(line, sizeof(line), "M=%3d rows %6d ffma %.2e mma %.2e", m, c.rows, d_ffma, d_mma);
      check(d_ffma <= 1e-5, std::string(c.name) + " " + line + " (ffma bound 1e-5)");
      check(d_mma <= 2e-3, std::string(c.name) + " " + line + " (mma bound 2e-3)");
    }
    CUDA_OK(cudaFree(y));
    CUDA_OK(cudaFree(ref));
  }

  // ---- grouped experts on real router output, per card
  {
    const int kPairsMax = kM * qwen::TOP_K;
    std::vector<bk::BatchExpertBlock> table = expert_table(model, 0, model.dev0);
    std::vector<bk::BatchExpertBlock> table1 = expert_table(model, 0, model.dev1);
    bk::BatchExpertBlock* table_dev[2] = {nullptr, nullptr};
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&table_dev[0]), table.size() * sizeof(bk::BatchExpertBlock)));
    CUDA_OK(cudaMemcpy(table_dev[0], table.data(), table.size() * sizeof(bk::BatchExpertBlock),
                       cudaMemcpyHostToDevice));
    if (model.dev1 != model.dev0) {
      CUDA_OK(cudaSetDevice(model.dev1));
      CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&table_dev[1]), table1.size() * sizeof(bk::BatchExpertBlock)));
      CUDA_OK(cudaMemcpy(table_dev[1], table1.data(), table1.size() * sizeof(bk::BatchExpertBlock),
                         cudaMemcpyHostToDevice));
      CUDA_OK(cudaSetDevice(model.dev0));
    }
    int local[2] = {0, 0};
    for (int card = 0; card < 2; ++card) {
      const std::vector<bk::BatchExpertBlock>& t = card == 0 ? table : table1;
      for (const auto& b : t) local[card] += b.stride_bytes != 0 ? 1 : 0;
    }
    std::printf("\nlayer 0 experts local to card 0/1: %d/%d of %d\n", local[0], local[1], qwen::EXPERTS);

    for (int card = 0; card < 2; ++card) {
      if (card == 1 && model.dev1 == model.dev0) break;
      const int dev = card == 0 ? model.dev0 : model.dev1;
      CUDA_OK(cudaSetDevice(dev));
      float *xd = nullptr, *yd = nullptr, *sg = nullptr, *su = nullptr, *sd = nullptr, *xr = nullptr;
      int *ids = nullptr, *ids_host = nullptr;
      float* wts = nullptr;
      void* plan_mem = nullptr;
      CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&xd), std::size_t(kM) * qwen::HIDDEN * 4));
      CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&xr), qwen::HIDDEN * 4));
      CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&yd), std::size_t(kM) * qwen::HIDDEN * 4));
      CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&sg), std::size_t(kPairsMax) * bk::MOE_INTER * 4));
      CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&su), std::size_t(kPairsMax) * bk::MOE_INTER * 4));
      CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&sd), std::size_t(kPairsMax) * bk::MOE_HIDDEN * 4));
      CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&ids), std::size_t(kPairsMax) * 4));
      CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&wts), std::size_t(kPairsMax) * 4));
      CUDA_OK(cudaMallocHost(reinterpret_cast<void**>(&ids_host), std::size_t(kPairsMax) * 4));
      CUDA_OK(cudaMalloc(&plan_mem, bk::prefill_moe_plan_bytes()));
      CUDA_OK(cudaMemcpy(xd, h2_log.data(), h2_log.size() * 4, cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(ids, ids_log.data(), ids_log.size() * 4, cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(wts, wts_log.data(), wts_log.size() * 4, cudaMemcpyHostToDevice));
      bk::PrefillMoePlan plan;
      check(bk::prefill_moe_plan_attach(plan_mem, &plan), "plan attach");

      for (int m : widths) {
        if (m > prompt_len) continue;
        const int pairs = m * qwen::TOP_K;
        bk::PrefillMoeArgs args;
        args.layers = table_dev[card];
        args.x = xd;
        args.ids = ids;
        args.weights = wts;
        args.y = yd;
        args.scratch_gate = sg;
        args.scratch_up = su;
        args.scratch_down = sd;
        args.plan = plan;
        args.m = m;
        CUDA_OK(bk::prefill_moe_apply(args, nullptr));
        CUDA_OK(cudaDeviceSynchronize());

        // Reference: the shipped GEMV chain per pair, skipping experts this card does not hold (zeros).
        std::vector<float> y_ref(std::size_t(m) * qwen::HIDDEN, 0.0f);
        std::vector<float> acc(qwen::HIDDEN);
        std::vector<float> host_h;
        std::vector<float> x_row(qwen::HIDDEN);
        const std::vector<bk::BatchExpertBlock>& t = card == 0 ? table : table1;
        for (int tok = 0; tok < m; ++tok) {
          std::fill(acc.begin(), acc.end(), 0.0f);
          CUDA_OK(cudaMemcpy(x_row.data(), xd + std::size_t(tok) * qwen::HIDDEN, qwen::HIDDEN * 4,
                             cudaMemcpyDeviceToHost));
          CUDA_OK(cudaMemcpy(xr, x_row.data(), qwen::HIDDEN * 4, cudaMemcpyHostToDevice));
          for (int k = 0; k < qwen::TOP_K; ++k) {
            const int e = ids_log[std::size_t(tok) * qwen::TOP_K + k];
            if (t[std::size_t(e)].stride_bytes == 0) continue;  // on the other card
            pair_reference(t[std::size_t(e)], e, xr, wts_log[std::size_t(tok) * qwen::TOP_K + k], &acc, sg, su, sd,
                           &host_h);
          }
          std::copy(acc.begin(), acc.end(), y_ref.begin() + std::ptrdiff_t(tok) * qwen::HIDDEN);
        }
        std::vector<float> y_got(std::size_t(m) * qwen::HIDDEN);
        CUDA_OK(cudaMemcpy(y_got.data(), yd, y_got.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0.0, scale = 0.0;
        for (std::size_t i = 0; i < y_ref.size(); ++i) {
          worst = std::max(worst, std::fabs(double(y_got[i]) - double(y_ref[i])));
          scale = std::max(scale, std::fabs(double(y_ref[i])));
        }
        const double rel = worst / (scale > 0 ? scale : 1.0);
        char line[256];
        std::snprintf(line, sizeof(line), "card %d M=%3d pairs %4d rel %.2e scale %.3g", card, m, pairs, rel, scale);
        check(rel <= 1e-5, std::string("grouped ") + line + " (bound 1e-5)");

        // The mma-f16 form over the same real router output: fp16-staged weights and activations, fp32
        // accumulate. Its error is fp16 rounding, held to 2e-3 of the same scale; the fp32 path above keeps
        // the 1e-5 contract.
        args.gemm = bk::PrefillGemm::MmaF16;
        CUDA_OK(bk::prefill_moe_apply(args, nullptr));
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> y_mma(std::size_t(m) * qwen::HIDDEN);
        CUDA_OK(cudaMemcpy(y_mma.data(), yd, y_mma.size() * 4, cudaMemcpyDeviceToHost));
        double worst_m = 0.0;
        for (std::size_t i = 0; i < y_ref.size(); ++i)
          worst_m = std::max(worst_m, std::fabs(double(y_mma[i]) - double(y_ref[i])));
        const double rel_m = worst_m / (scale > 0 ? scale : 1.0);
        std::snprintf(line, sizeof(line), "card %d M=%3d pairs %4d rel %.2e scale %.3g", card, m, pairs, rel_m,
                      scale);
        check(rel_m <= 2e-3, std::string("grouped mma-f16 ") + line + " (bound 2e-3)");
        args.gemm = bk::PrefillGemm::Ffma;
        CUDA_OK(cudaSetDevice(dev));
      }
      CUDA_OK(cudaFree(xd));
      CUDA_OK(cudaFree(xr));
      CUDA_OK(cudaFree(yd));
      CUDA_OK(cudaFree(sg));
      CUDA_OK(cudaFree(su));
      CUDA_OK(cudaFree(sd));
      CUDA_OK(cudaFree(ids));
      CUDA_OK(cudaFree(wts));
      CUDA_OK(cudaFree(plan_mem));
      cudaFreeHost(ids_host);
      CUDA_OK(cudaSetDevice(model.dev0));
    }
  }

  std::printf("\n%d checks, %s\n", checks_run, ok_all ? "all PASS" : "FAILURES");
  return ok_all ? 0 : 1;
}
