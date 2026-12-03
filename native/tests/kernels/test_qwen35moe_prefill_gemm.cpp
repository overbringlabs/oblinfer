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
// The native FP4 tensor-core path (`PrefillGemm::Fp4Mma`) runs on the NVFP4 shapes with the checkpoint's own
// per-tensor `input_scale`: the activation side is quantized to e2m1 with one ue4m3 scale per 16 columns, so
// its error is 4-bit activation quantization, not reduction order. It is held to the bound in
// kFp4DenseBound/kFp4MoeBound, which is set from the measured error. On the FP8 and BF16 shapes the mode must
// be rejected (there is no e2m1 B operand), and that rejection is checked.
//
// PREFILL_SANITIZE=1 instead runs one Fp4Mma launch of the dense NVFP4 head and of the grouped expert path at
// M = 64 and M = 512 over synthetic activations and router ids, with no reference pass, for
// `compute-sanitizer --tool memcheck`.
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

using namespace oblinfer;
using namespace oblinfer::test;
namespace qwen = oblinfer::arch::qwen35moe;
namespace bk = oblinfer::arch::qwen35moe::kernels;
namespace dense = oblinfer::kernels::dense;
namespace gdn = oblinfer::kernels::gdn;
namespace quant = oblinfer::kernels::quant;

namespace {

bool ok_all = true;
long checks_run = 0;

// Fp4Mma bound, of the output scale (max|a - b| / max|b|). Both operands are e2m1 with one ue4m3 scale per 16
// columns, so the error is the 4-bit quantization of the activation side on top of the checkpoint's own weight
// quantization, not a reduction-order difference: per-element activation error is ~1/8 of the group maximum, and
// a 2048-term dot product with cancellation carries that through at ~1e-1 of the matrix maximum. Measured
// (sm_120a, 2x RTX 5070 Ti): dense NVFP4 `lm_head` 8.1e-2 .. 1.1e-1 over M = 1..512; grouped 2.7e-2 .. 1.25e-1
// (card 1 at M = 1 is the worst). 2e-1 leaves 1.6x over the worst measurement and still fails hard on a wrong
// fragment or scale order, which the synthetic layout pin pins at 1e-5 independently of the quantizer.
constexpr double kFp4DenseBound = 2e-1;
constexpr double kFp4MoeBound = 2e-1;

// Fp8Mma bound (native e4m3 QMMA m16n8k32), of the output scale. The weight side is exact — e4m3 is what the
// checkpoint stores — so the whole error is the activation rounding to a 3-bit mantissa, one rung finer than
// the e2m1 side of the fp4 arm. Measured (sm_120a, 2x RTX 5070 Ti, 2026-12-03, real layer-0 activations,
// in_proj_qkv [8192,2048]): 2.7e-2 at M=1 and M=8, 1.5e-2 .. 1.7e-2 at M = 64 .. 512, against the fp16 arm's
// 1.3e-4 at the same rows. 5e-2 leaves 1.8x over the worst measurement, the same margin the fp4 arm carries,
// and still fails hard on a wrong fragment or a byte order that moved.
constexpr double kFp8DenseBound = 5e-2;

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
      const bool s0 = p.name.ends_with(".input_scale");
      if (p.bytes == 4 && (s1 || s2 || s0)) {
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

// Per-tensor activation scale of layer l's routed experts, [EXPERTS][3] gate/up/down, the layout the grouped
// Fp4Mma path reads. Experts without a placed tensor keep 1 (the kernel never reads a remote expert's scale).
std::vector<float> expert_input_scale(Model& m, int l) {
  std::vector<float> out(std::size_t(qwen::EXPERTS) * 3, 1.0f);
  for (int e = 0; e < qwen::EXPERTS; ++e) {
    const std::string base = layer_name(l, "mlp.experts.") + std::to_string(e) + ".";
    if (m.placed.find(base + "gate_proj.weight") == m.placed.end()) continue;
    out[std::size_t(e) * 3 + 0] = m.scalar(base + "gate_proj.input_scale", 1.0f);
    out[std::size_t(e) * 3 + 1] = m.scalar(base + "up_proj.input_scale", 1.0f);
    out[std::size_t(e) * 3 + 2] = m.scalar(base + "down_proj.input_scale", 1.0f);
  }
  return out;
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

// ---- FP4 fragment-layout pin -------------------------------------------------------------------------------
//
// The tensor-core path rests on orderings that a wrong guess turns into an O(1) error: which 16-column group
// each byte of a 64-column scale word addresses, which (row, column quarter) each A register holds, the B
// fragment's row-is-K / column-is-N mapping, and the D store. (The nibble order inside a byte is not
// observable: A and B use the same packing, so a consistent swap contracts the same columns.) This builds an
// NVFP4 weight and an activation the quantizer reproduces exactly — e2m1 levels times a power-of-two block
// scale, input_scale 1 — so the product is known on the host from the same bytes, independently of how good
// the activation quantization is.
void fp4_layout_pin() {
  constexpr int kN = 64;   // one output-row tile
  constexpr int kK = 128;  // two k64 steps
  constexpr int kM = 64;   // four 16-token fragments
  constexpr int kRowW = kK / 2, kScaleW = kK / 16;
  std::vector<std::uint8_t> w(std::size_t(kN) * kRowW);
  std::vector<std::uint8_t> ws(std::size_t(kN) * kScaleW);
  std::vector<float> x(std::size_t(kM) * kK);
  std::vector<float> ref(std::size_t(kM) * kN);

  // Weight: byte k/2 holds column k (low nibble) and k+1 (high nibble); block scales 1, 2, 4, 8 repeat along
  // the row, so the four groups of a k64 step always differ.
  for (int n = 0; n < kN; ++n) {
    for (int g = 0; g < kScaleW; ++g) ws[std::size_t(n) * kScaleW + g] = std::uint8_t(0x38 + 8 * (g & 3));
    for (int k = 0; k < kK; k += 2) {
      const std::uint8_t lo = std::uint8_t(((n * 5 + k * 3) & 7) | (((n + k) & 1) << 3));
      const std::uint8_t hi = std::uint8_t(((n * 5 + (k + 1) * 3) & 7) | (((n + k + 1) & 1) << 3));
      w[std::size_t(n) * kRowW + k / 2] = std::uint8_t(lo | (hi << 4));
    }
  }
  // Activation: every group is an exact e2m1 level times that group's power-of-two scale, and carries a 6.0 so
  // the quantizer's amax/6 lands exactly on the scale (no rounding, no saturation).
  for (int t = 0; t < kM; ++t) {
    for (int g = 0; g < kScaleW; ++g) {
      const float s = float(1 << (g & 3));
      for (int j = 0; j < 16; ++j) {
        const int mag = j == 15 ? 7 : ((t * 3 + g * 5 + j * 7) & 7);
        const float sign = ((t + g + j) & 1) ? -1.0f : 1.0f;
        x[std::size_t(t) * kK + g * 16 + j] = sign * quant::e2m1_to_float(std::uint8_t(mag)) * s;
      }
    }
  }
  for (int t = 0; t < kM; ++t) {
    for (int n = 0; n < kN; ++n) {
      double acc = 0.0;
      for (int k = 0; k < kK; ++k) {
        const std::uint8_t b = w[std::size_t(n) * kRowW + k / 2];
        const std::uint8_t c = (k & 1) ? std::uint8_t(b >> 4) : std::uint8_t(b & 0x0f);
        const float sw = quant::fp8_e4m3_to_float(ws[std::size_t(n) * kScaleW + k / 16]);
        acc += double(x[std::size_t(t) * kK + k]) * double(quant::e2m1_to_float(c)) * double(sw);
      }
      ref[std::size_t(t) * kN + n] = float(acc);
    }
  }

  std::uint8_t *wd = nullptr, *sd = nullptr;
  float *xd = nullptr, *yd = nullptr;
  CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&wd), w.size()));
  CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&sd), ws.size()));
  CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&xd), x.size() * 4));
  CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&yd), std::size_t(kM) * kN * 4));
  CUDA_OK(cudaMemcpy(wd, w.data(), w.size(), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(sd, ws.data(), ws.size(), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(xd, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
  bk::PrefillGemmArgs a;
  a.w = wd;
  a.scales = sd;
  a.scale = 1.0f;
  a.input_scale = 1.0f;
  a.x = xd;
  a.y = yd;
  a.rows = kN;
  a.cols = kK;
  a.m = kM;
  a.type = bk::PrefillWeight::Nvfp4;
  a.mode = bk::PrefillGemm::Fp4Mma;
  CUDA_OK(bk::prefill_gemm(a, nullptr));
  CUDA_OK(cudaDeviceSynchronize());
  std::vector<float> got(std::size_t(kM) * kN);
  CUDA_OK(cudaMemcpy(got.data(), yd, got.size() * 4, cudaMemcpyDeviceToHost));
  double worst = 0.0, scale = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    worst = std::max(worst, std::fabs(double(got[i]) - double(ref[i])));
    scale = std::max(scale, std::fabs(double(ref[i])));
  }
  char line[160];
  std::snprintf(line, sizeof(line), "fp4 layout pin M=%d K=%d N=%d exact-product rel %.2e", kM, kK, kN,
                worst / (scale > 0 ? scale : 1.0));
  check(worst / (scale > 0 ? scale : 1.0) <= 1e-5, line);
  CUDA_OK(cudaFree(wd));
  CUDA_OK(cudaFree(sd));
  CUDA_OK(cudaFree(xd));
  CUDA_OK(cudaFree(yd));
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

  // Synthetic and checkpoint-free, so it also runs inside the sanitizer pass.
  std::printf("\n");
  fp4_layout_pin();

  // PREFILL_SANITIZE=1 runs only the new arithmetic: one Fp4Mma launch of the dense NVFP4 head and of the
  // grouped expert path at M = 64 and M = 512 over synthetic activations and router ids, with no reference
  // pass, so `compute-sanitizer --tool memcheck` finishes in minutes. The default run below does the parity.
  if (std::getenv("PREFILL_SANITIZE")) {
    const std::vector<bk::BatchExpertBlock> table = expert_table(model, 0, model.dev0);
    bk::BatchExpertBlock* table_dev = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&table_dev), table.size() * sizeof(bk::BatchExpertBlock)));
    CUDA_OK(cudaMemcpy(table_dev, table.data(), table.size() * sizeof(bk::BatchExpertBlock),
                       cudaMemcpyHostToDevice));
    const std::vector<float> iscale_host = expert_input_scale(model, 0);
    float* iscale = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&iscale), iscale_host.size() * 4));
    CUDA_OK(cudaMemcpy(iscale, iscale_host.data(), iscale_host.size() * 4, cudaMemcpyHostToDevice));

    float* xd = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&xd), std::size_t(bk::PREFILL_MAX_M) * qwen::HIDDEN * 4));
    {
      std::vector<float> hx(std::size_t(bk::PREFILL_MAX_M) * qwen::HIDDEN);
      for (std::size_t i = 0; i < hx.size(); ++i) hx[i] = float(int(i % 17) - 8) * 0.125f;
      CUDA_OK(cudaMemcpy(xd, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    }
    const std::size_t pairs_max = std::size_t(bk::PREFILL_MAX_M) * qwen::TOP_K;
    int* ids = nullptr;
    float* wts = nullptr;
    {
      std::vector<int> hi(pairs_max);
      for (std::size_t i = 0; i < hi.size(); ++i) hi[i] = int(i % qwen::EXPERTS);
      std::vector<float> hw(hi.size(), 1.0f / float(qwen::TOP_K));
      CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&ids), hi.size() * 4));
      CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&wts), hw.size() * 4));
      CUDA_OK(cudaMemcpy(ids, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(wts, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
    }
    float *yd = nullptr, *sg = nullptr, *su = nullptr, *sd = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&yd), std::size_t(bk::PREFILL_MAX_M) * qwen::HIDDEN * 4));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&sg), pairs_max * bk::MOE_INTER * 4));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&su), pairs_max * bk::MOE_INTER * 4));
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&sd), pairs_max * bk::MOE_HIDDEN * 4));
    void* plan_mem = nullptr;
    CUDA_OK(cudaMalloc(&plan_mem, bk::prefill_moe_plan_bytes()));
    bk::PrefillMoePlan plan;
    check(bk::prefill_moe_plan_attach(plan_mem, &plan), "sanitize plan attach");

    float* yh = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&yh), std::size_t(bk::PREFILL_MAX_M) * 248320 * 4));
    bk::PrefillGemmArgs dense;
    dense.w = model.ptr("lm_head.weight");
    dense.scales = static_cast<const std::uint8_t*>(model.ptr("lm_head.weight_scale"));
    dense.scale = model.scalar("lm_head.weight_scale_2", 1.0f);
    dense.input_scale = model.scalar("lm_head.input_scale", 1.0f);
    dense.x = xd;
    dense.y = yh;
    dense.rows = 248320;
    dense.cols = qwen::HIDDEN;
    dense.type = bk::PrefillWeight::Nvfp4;
    dense.mode = bk::PrefillGemm::Fp4Mma;
    for (int m : {64, 512}) {
      dense.m = m;
      CUDA_OK(bk::prefill_gemm(dense, nullptr));
      bk::PrefillMoeArgs moe;
      moe.layers = table_dev;
      moe.x = xd;
      moe.ids = ids;
      moe.weights = wts;
      moe.y = yd;
      moe.scratch_gate = sg;
      moe.scratch_up = su;
      moe.scratch_down = sd;
      moe.plan = plan;
      moe.m = m;
      moe.input_scale = iscale;
      moe.gemm = bk::PrefillGemm::Fp4Mma;
      CUDA_OK(bk::prefill_moe_apply(moe, nullptr));
      if (m == 512) {  // the 32-slot grouped tile as well
        moe.tile_rows = 32;
        CUDA_OK(bk::prefill_moe_apply(moe, nullptr));
      }
      CUDA_OK(cudaDeviceSynchronize());
      std::printf("sanitize: M=%d dense NVFP4 Fp4Mma + grouped Fp4Mma launched\n", m);
    }
    CUDA_OK(cudaFree(yh));
    CUDA_OK(cudaFree(yd));
    CUDA_OK(cudaFree(sg));
    CUDA_OK(cudaFree(su));
    CUDA_OK(cudaFree(sd));
    CUDA_OK(cudaFree(ids));
    CUDA_OK(cudaFree(wts));
    CUDA_OK(cudaFree(xd));
    CUDA_OK(cudaFree(iscale));
    CUDA_OK(cudaFree(table_dev));
    CUDA_OK(cudaFree(plan_mem));
    std::printf("\n%d checks, %s\n", checks_run, ok_all ? "all PASS" : "FAILURES");
    return ok_all ? 0 : 1;
  }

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

  const int widths[6] = {1, 8, 64, 128, 256, 512};

  // ---- dense FP8, dense BF16 and the NVFP4 head, against the shipped per-token kernels
  struct DenseCase {
    const char* name;
    const char* base;
    int rows;
    int cols;
    bk::PrefillWeight type;
  };
  const DenseCase dense_cases[4] = {
      {"in_proj_qkv", "model.language_model.layers.0.linear_attn.in_proj_qkv", 8192, 2048,
       bk::PrefillWeight::Fp8},
      {"mlp.gate", "model.language_model.layers.0.mlp.gate", 256, 2048, bk::PrefillWeight::Bf16},
      {"lm_head", "lm_head", 248320, 2048, bk::PrefillWeight::Nvfp4},
      // A projection narrower than one output-row tile: four blocks at a 256-row chunk, so the launcher splits
      // the reduction range and adds the partials. The same 1e-5 / 2e-3 bounds hold either way.
      {"in_proj_a", "model.language_model.layers.0.linear_attn.in_proj_a", 32, 2048,
       bk::PrefillWeight::Bf16},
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
    args.input_scale = model.scalar(std::string(c.base) + ".input_scale", 1.0f);
    std::printf("\ndense %s %s [%d, %d]  weight scale %.6g  input scale %.6g\n", c.name,
                c.type == bk::PrefillWeight::Fp8    ? "FP8"
                : c.type == bk::PrefillWeight::Bf16 ? "BF16"
                                                    : "NVFP4",
                c.rows, c.cols, args.scale, args.input_scale);
    if (c.type == bk::PrefillWeight::Fp8) {
      // The two numbers the native e4m3 arm depends on: the plane base's alignment, which is what the cp.async
      // ring stages 16 bytes from (placement.cpp, kDenseSlotAlign), and the real activation range, which is
      // what the tile's e4m3 tensor scale has to keep inside the 448 the format saturates at.
      double amax = 0.0;
      std::size_t over = 0;
      for (std::size_t i = 0; i < h2_log.size(); ++i) {
        const double v = std::fabs(double(h2_log[i]));
        if (v > amax) amax = v;
        if (v > 448.0) ++over;
      }
      std::printf("fp8 plane align=%zu  real |x| amax %.4g  %zu of %zu values over the 448 e4m3 ceiling\n",
                  std::size_t(reinterpret_cast<std::uintptr_t>(args.w) & 15u), amax, over, h2_log.size());
    }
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
      // Native FP4 tensor cores over the same shipped reference and the checkpoint's own `input_scale`. An FP8
      // or BF16 weight tile has no e2m1 B operand, so that mode must be rejected before any launch.
      if (c.type == bk::PrefillWeight::Nvfp4) {
        args.mode = bk::PrefillGemm::Fp4Mma;
        CUDA_OK(bk::prefill_gemm(args, nullptr));
        CUDA_OK(cudaDeviceSynchronize());
        const double d_fp4 = compare(m);
        char l4[256];
        std::snprintf(l4, sizeof(l4), "M=%3d rows %6d fp4 %.2e", m, c.rows, d_fp4);
        check(d_fp4 <= kFp4DenseBound, std::string(c.name) + " " + l4 + " (fp4 bound 2e-1)");
      } else {
        args.mode = bk::PrefillGemm::Fp4Mma;
        const cudaError_t rejected = bk::prefill_gemm(args, nullptr);
        check(rejected != cudaSuccess,
              std::string(c.name) + " rejects Fp4Mma with a non-NVFP4 weight");
        args.mode = bk::PrefillGemm::Ffma;
      }
      // Native e4m3 tensor cores (QMMA m16n8k32) over the FP8 planes, against the same shipped reference. The
      // weight side is exact - e4m3 is what the checkpoint stores - and the activation side carries this
      // class's own quantization, so it is bounded like the fp4 arm rather than by the fp16 bound. The row
      // runs when the build can assemble the instruction; off sm_120a the mode is rejected and checked.
      if (c.type == bk::PrefillWeight::Fp8) {
        args.mode = bk::PrefillGemm::Fp8Mma;
        CUDA_OK(bk::prefill_gemm(args, nullptr));
        CUDA_OK(cudaDeviceSynchronize());
        const double d_fp8 = compare(m);
        char l8[256];
        std::snprintf(l8, sizeof(l8), "M=%3d rows %6d e4m3 %.2e", m, c.rows, d_fp8);
        check(d_fp8 <= kFp8DenseBound, std::string(c.name) + " " + l8 + " (e4m3 bound 5e-2)");
        if (m == widths[5]) std::printf("  e4m3 arm: %.2e vs mma-f16 %.2e at M=%d\n", d_fp8, d_mma, m);
      }
      if (c.type != bk::PrefillWeight::Fp8) {
        args.mode = bk::PrefillGemm::Fp8Mma;
        const cudaError_t rejected = bk::prefill_gemm(args, nullptr);
        check(rejected != cudaSuccess,
              std::string(c.name) + " rejects Fp8Mma with a non-FP8 weight");
        args.mode = bk::PrefillGemm::Ffma;
      }
      // A projection narrower than one output-row tile splits its reduction range by default. Pin it off and
      // hold the same fp32 bound, so the split's reassociation is the only difference.
      if (c.rows <= bk::PREFILL_N_TILE) {
        args.split_k = -1;
        args.mode = bk::PrefillGemm::Ffma;
        CUDA_OK(bk::prefill_gemm(args, nullptr));
        CUDA_OK(cudaDeviceSynchronize());
        const double d_unsplit = compare(m);
        args.split_k = 0;
        char lu[256];
        std::snprintf(lu, sizeof(lu), "M=%3d rows %6d unsplit ffma %.2e", m, c.rows, d_unsplit);
        check(d_unsplit <= 1e-5, std::string(c.name) + " " + lu + " (ffma bound 1e-5)");
      }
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

    // Per-expert, per-projection activation scale, [EXPERTS][3] gate/up/down, the layout the grouped Fp4Mma
    // path reads.
    const std::vector<float> iscale_host = expert_input_scale(model, 0);

    for (int card = 0; card < 2; ++card) {
      if (card == 1 && model.dev1 == model.dev0) break;
      const int dev = card == 0 ? model.dev0 : model.dev1;
      CUDA_OK(cudaSetDevice(dev));
      float *xd = nullptr, *yd = nullptr, *sg = nullptr, *su = nullptr, *sd = nullptr, *xr = nullptr;
      float* iscale = nullptr;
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
      CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&iscale), iscale_host.size() * 4));
      CUDA_OK(cudaMallocHost(reinterpret_cast<void**>(&ids_host), std::size_t(kPairsMax) * 4));
      CUDA_OK(cudaMalloc(&plan_mem, bk::prefill_moe_plan_bytes()));
      CUDA_OK(cudaMemcpy(xd, h2_log.data(), h2_log.size() * 4, cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(ids, ids_log.data(), ids_log.size() * 4, cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(wts, wts_log.data(), wts_log.size() * 4, cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(iscale, iscale_host.data(), iscale_host.size() * 4, cudaMemcpyHostToDevice));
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

        // The native FP4 form over the same real router output and the checkpoint's per-expert,
        // per-projection `input_scale`. Both sides are 4-bit, so it carries its own bound.
        args.gemm = bk::PrefillGemm::Fp4Mma;
        args.input_scale = iscale;
        CUDA_OK(bk::prefill_moe_apply(args, nullptr));
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> y_fp4(std::size_t(m) * qwen::HIDDEN);
        CUDA_OK(cudaMemcpy(y_fp4.data(), yd, y_fp4.size() * 4, cudaMemcpyDeviceToHost));
        double worst_p = 0.0;
        for (std::size_t i = 0; i < y_ref.size(); ++i)
          worst_p = std::max(worst_p, std::fabs(double(y_fp4[i]) - double(y_ref[i])));
        const double rel_p = worst_p / (scale > 0 ? scale : 1.0);
        std::snprintf(line, sizeof(line), "card %d M=%3d pairs %4d rel %.2e scale %.3g", card, m, pairs, rel_p,
                      scale);
        check(rel_p <= kFp4MoeBound, std::string("grouped fp4 ") + line + " (bound 2e-1)");
        // The other shipped grouped instantiation: a 32-slot tile, which the row heuristic never picks at this
        // width (512 tokens over 256 experts average 16) but `tile_rows` can force.
        if (m == 512) {
          args.tile_rows = 32;
          CUDA_OK(bk::prefill_moe_apply(args, nullptr));
          CUDA_OK(cudaDeviceSynchronize());
          std::vector<float> y32(std::size_t(m) * qwen::HIDDEN);
          CUDA_OK(cudaMemcpy(y32.data(), yd, y32.size() * 4, cudaMemcpyDeviceToHost));
          double worst32 = 0.0;
          for (std::size_t i = 0; i < y_ref.size(); ++i)
            worst32 = std::max(worst32, std::fabs(double(y32[i]) - double(y_ref[i])));
          const double rel32 = worst32 / (scale > 0 ? scale : 1.0);
          std::snprintf(line, sizeof(line), "card %d M=%3d pairs %4d tile32 rel %.2e scale %.3g", card, m, pairs,
                        rel32, scale);
          check(rel32 <= kFp4MoeBound, std::string("grouped fp4 ") + line + " (bound 2e-1)");
          args.tile_rows = 0;
        }
        args.gemm = bk::PrefillGemm::Ffma;
        args.input_scale = nullptr;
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
      CUDA_OK(cudaFree(iscale));
      CUDA_OK(cudaFree(plan_mem));
      cudaFreeHost(ids_host);
      CUDA_OK(cudaSetDevice(model.dev0));
    }
  }

  std::printf("\n%d checks, %s\n", checks_run, ok_all ? "all PASS" : "FAILURES");
  return ok_all ? 0 : 1;
}
