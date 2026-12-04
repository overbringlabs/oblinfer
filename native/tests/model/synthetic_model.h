// The synthetic Inkling model shared by the model_runtime and model_determinism canaries: random weights in
// the real layouts; experts shared by all layers and routing pinned to 8 experts, so it needs well under
// 2 GB of GPU memory. Extracted verbatim from test_runtime.cpp so the cross-process canary reuses the exact
// same builder, weights seeds and prompt seed.
#pragma once

#include "common/test_util.h"

#include "kernels/dense/dense.h"
#include "model/runtime.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <initializer_list>
#include <vector>

namespace oblinfer::test::synth {

using namespace oblinfer::model;  // the builder reads like the runtime headers

inline constexpr int kVocab = 4096;  // unembedding rows used by the synthetic model (the rest are zero; token ids stay below)
inline constexpr int kExperts = 8;   // experts actually allocated (the router bias pins routing to them)
inline constexpr int H = HIDDEN;

struct Gen {
  Rng rng{77};
  std::vector<DeviceBuffer>& st;
  cudaStream_t stream;

  void* up(const void* host, std::size_t bytes) {
    st.emplace_back(bytes);
    st.back().copy_from_host(host, bytes);
    return st.back().p;
  }
  Tensor f32(std::initializer_list<std::int32_t> shape, double sd, double mean = 0) {
    std::size_t n = 1;
    for (auto d : shape) n *= std::size_t(d);
    std::vector<float> h(n);
    for (auto& x : h) x = float(mean + rng.normal() * sd);
    return rm(up(h.data(), n * 4), DType::FP32, shape);
  }
  Tensor bf16(std::initializer_list<std::int32_t> shape, double sd) {
    std::size_t n = 1;
    for (auto d : shape) n *= std::size_t(d);
    std::vector<__nv_bfloat16> h(n);
    for (auto& x : h) x = float_to_bf16(float(rng.normal() * sd));
    return rm(up(h.data(), n * 2), DType::BF16, shape);
  }
  Dense fp8(int rows, int cols, double sd) {
    const Tensor b = bf16({rows, cols}, sd);
    st.emplace_back(std::size_t(rows) * cols);
    void* q = st.back().p;
    st.emplace_back(std::size_t(rows) * 4);
    float* s = static_cast<float*>(st.back().p);
    kernels::dense::fp8_rows(static_cast<const __nv_bfloat16*>(b.data), rows, cols, q, s, stream);
    OBLINFER_TEST_CUDA(cudaStreamSynchronize(stream));
    return Dense{rm(q, DType::FP8_E4M3FN, {rows, cols}), rm(s, DType::FP32, {rows})};
  }
  Tensor bytes(std::initializer_list<std::int32_t> shape, DType dt, int lo, int hi) {
    std::size_t n = 1;
    for (auto d : shape) n *= std::size_t(d);
    std::vector<std::uint8_t> h(n);
    for (auto& x : h) x = std::uint8_t(lo + int(rng.next() % std::uint64_t(hi - lo + 1)));
    return rm(up(h.data(), n), dt, shape);
  }
};

inline Weights synthetic_weights(cudaStream_t stream) {
  Weights w;
  w.storage.reserve(1024);
  Gen g{Rng(77), w.storage, stream};
  w.dense_fp8 = true;
  // experts shared by every layer (NVFP4); only experts 0..7 exist, the router bias selects exactly them
  Experts ex;
  ex.fmt = ExpertFormat::NVFP4;
  ex.w13 = g.bytes({kExperts, 2 * INTER, H / 2}, DType::U8, 0, 255);
  ex.w13_scale = g.bytes({kExperts, 2 * INTER, H / 16}, DType::FP8_E4M3FN, 0x30, 0x48);  // E4M3 ~ 0.5..4
  ex.w2 = g.bytes({kExperts, H, INTER / 2}, DType::U8, 0, 255);
  ex.w2_scale = g.bytes({kExperts, H, INTER / 16}, DType::FP8_E4M3FN, 0x30, 0x48);
  ex.w13_factor = g.f32({EXPERTS}, 0.0, 0.004);
  ex.w2_factor = g.f32({EXPERTS}, 0.0, 0.004);
  std::vector<float> bias(EXPERTS, 0.f);
  for (int e = 0; e < kExperts; ++e) bias[e] = 10.f;
  const Tensor router_bias = rm(g.up(bias.data(), bias.size() * 4), DType::FP32, {EXPERTS});

  const Dense wproj[2] = {g.fp8(PROJ_ROWS_SLIDING, H, 0.02), g.fp8(PROJ_ROWS_FULL, H, 0.02)};
  const Dense wo = g.fp8(H, HEADS * HEAD_DIM, 0.02);
  const Tensor ones3 = g.f32({3, H}, 0.05, 1.0), ones1 = g.f32({1, H}, 0.05, 1.0);
  for (int l = 0; l < LAYERS; ++l) {
    Layer L;
    L.idx = l;
    L.full = is_full_layer(l);
    L.loop = is_loop_layer(l);
    L.wproj = wproj[L.full];
    L.wo = wo;
    L.q_scale = g.f32({HEADS, HEAD_DIM}, 0.1, 1.0);
    L.r_scale = g.f32({HEADS, D_REL}, 0.1, 1.0);
    L.rel_proj = g.f32({D_REL, REL_EXTENT}, 0.3);
    if (L.full) {
      L.k_static = g.f32({CONV_K, KV_DIM}, 0.3);
      L.v_static = g.f32({CONV_K, KV_DIM}, 0.3);
    } else {
      L.k_conv = g.f32({KV_DIM, CONV_K}, 0.3);
      L.v_conv = g.f32({KV_DIM, CONV_K}, 0.3);
    }
    L.attn_conv = g.f32({H, CONV_K}, 0.3);
    L.mlp_conv = g.f32({H, CONV_K}, 0.3);
    L.router_bf16 = g.bf16({EXPERTS, H}, 0.02);
    L.router_bias = router_bias;
    if (l > 0) L.attn_query = g.f32({L.full ? 3 : 1, H}, 0.05);
    L.mlp_query = g.f32({1, H}, 0.05);
    L.attn_norm3 = ones3;
    L.attn_norm_mix = L.full ? ones3 : rm(ones3.data, DType::FP32, {1, H});
    L.mlp_norm1 = ones1;
    if (L.loop) {
      L.qkv_gate_down = g.bf16({3, GATE_RANK, 2 * H}, 0.02);
      L.qkv_gate_forget16 = g.bf16({3, H, GATE_RANK}, 0.1);
      L.qkv_gate_gain16 = g.bf16({3, H, GATE_RANK}, 0.1);
      L.mlp1_gate_down = g.bf16({1, GATE_RANK, 2 * H}, 0.02);
      L.mlp1_gate_forget16 = g.bf16({1, H, GATE_RANK}, 0.1);
      L.mlp1_gate_gain16 = g.bf16({1, H, GATE_RANK}, 0.1);
    }
    L.experts = ex;
    w.layers.push_back(L);
    w.expert_formats[l] = ExpertFormat::NVFP4;
  }
  w.embed = g.bf16({kVocab, H}, 0.05);
  w.embed_norm = g.f32({H}, 0.05, 1.0);
  w.final_query = g.f32({1, H}, 0.05);
  w.final_norm = g.f32({H}, 0.05, 1.0);
  w.message_queries = g.f32({LOOP_END - LOOP_START, 4, H}, 0.05);
  // the head and the prefill read every vocabulary row: rows >= kVocab are zero (logit 0), below the best of
  // the random rows, so greedy and top-k sampled tokens stay below kVocab
  const Dense used = g.fp8(kVocab, H, 0.05);
  const std::size_t q_bytes = std::size_t(UNPADDED_VOCAB) * H, s_bytes = std::size_t(UNPADDED_VOCAB) * 4;
  w.storage.emplace_back(q_bytes);
  void* q = w.storage.back().p;
  w.storage.emplace_back(s_bytes);
  void* sc = w.storage.back().p;
  OBLINFER_TEST_CUDA(cudaMemsetAsync(q, 0, q_bytes, stream));
  OBLINFER_TEST_CUDA(cudaMemsetAsync(sc, 0, s_bytes, stream));
  OBLINFER_TEST_CUDA(cudaMemcpyAsync(q, used.w.data, std::size_t(kVocab) * H, cudaMemcpyDeviceToDevice, stream));
  OBLINFER_TEST_CUDA(cudaMemcpyAsync(sc, used.scale.data, std::size_t(kVocab) * 4, cudaMemcpyDeviceToDevice, stream));
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(stream));
  w.unembed = Dense{rm(q, DType::FP8_E4M3FN, {UNPADDED_VOCAB, H}), rm(sc, DType::FP32, {UNPADDED_VOCAB})};
  return w;
}

}  // namespace oblinfer::test::synth
