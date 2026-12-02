// Eager decoder: see decoder.h for the pinned op order. Every unit below carries its own fp64-oracle
// gate (q8/nvfp4 gemv, shortconv, norm_rope_store, attn_decode); this file is wiring plus three tiny
// kernels (q8 embedding gather, residual add, swiglu). Logits go to the host every step (also feeds
// the debug/KL path); the step-8 graph restructures that.

#include "model/decoder.h"

#include "arch/lfm3/kernels/attn/attn.h"
#include "arch/lfm3/kernels/quant/q8_gemv.h"
#include "arch/lfm3/kernels/shortconv.h"
#include "arch/lfm3/model/model_data.h"
#include "kernels/dense/dense_ops.h"
#include "kernels/quant/gemv.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace ingine::arch::lfm3 {
namespace {

std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t(255); }

__global__ void emb_gather_kernel(const std::int8_t* __restrict__ w, const std::uint16_t* __restrict__ sc,
                                  int tok, float* __restrict__ out) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  const float s = __half2float(*reinterpret_cast<const __half*>(&sc[std::size_t(tok) * (HIDDEN / 32) + d / 32]));
  out[d] = s * float(w[std::size_t(tok) * HIDDEN + d]);
}

__global__ void add_kernel(float* __restrict__ x, const float* __restrict__ y) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  x[d] += y[d];
}

// silu(g) * u  — silu on the GATE branch (llama.cpp LLM_FFN_PAR; step-6 findings)
__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ a) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  a[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
}

void sync_or_throw(const char* where) {
  const cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) throw std::runtime_error(std::string("lfm3 decoder: ") + where + ": " +
                                                 cudaGetErrorString(e));
}

// llama.cpp host math: theta_scale = powf(freq_base, -2.0f/n_dims), n_dims = HEAD_DIM (128)
float tscale(float base) { return powf(base, -2.0f / float(HEAD_DIM)); }

} // namespace

float Lfm3Decoder::theta_scale_full() { return tscale(ROPE_THETA_FULL); }
float Lfm3Decoder::theta_scale_swa() { return tscale(ROPE_THETA_SWA); }

Lfm3Decoder::Lfm3Decoder(const std::filesystem::path& gguf, int max_ctx, int device)
    : w_(gguf), max_ctx_(max_ctx) {
  if (max_ctx < 2) throw std::runtime_error("lfm3 decoder: max_ctx must be >= 2");
  cudaSetDevice(device);

  std::size_t ws = 0;
  const auto take = [&ws](std::size_t bytes) {
    const std::size_t at = ws;
    ws = align256(ws + bytes);
    return at;
  };
  const std::size_t o_x = take(HIDDEN * 4), o_n1 = take(HIDDEN * 4), o_h = take(HIDDEN * 4),
                    o_q = take(HEADS * HEAD_DIM * 4), o_k = take(KV_HEADS * HEAD_DIM * 4),
                    o_v = take(KV_HEADS * HEAD_DIM * 4), o_g = take(HEADS * 4), o_z = take(3 * HIDDEN * 4),
                    o_y = take(HIDDEN * 4), o_fg = take(FFN * 4), o_fu = take(FFN * 4),
                    o_act = take(FFN * 4), o_log = take(std::size_t(VOCAB) * 4);
  if (cudaMalloc(&ws_, ws) != cudaSuccess) throw std::runtime_error("lfm3 decoder: workspace alloc failed");
  auto* base = static_cast<std::uint8_t*>(ws_);
  x_ = reinterpret_cast<float*>(base + o_x);
  n1_ = reinterpret_cast<float*>(base + o_n1);
  h_ = reinterpret_cast<float*>(base + o_h);
  q_ = reinterpret_cast<float*>(base + o_q);
  kraw_ = reinterpret_cast<float*>(base + o_k);
  vraw_ = reinterpret_cast<float*>(base + o_v);
  g_ = reinterpret_cast<float*>(base + o_g);
  z_ = reinterpret_cast<float*>(base + o_z);
  y_ = reinterpret_cast<float*>(base + o_y);
  fg_ = reinterpret_cast<float*>(base + o_fg);
  fu_ = reinterpret_cast<float*>(base + o_fu);
  act_ = reinterpret_cast<float*>(base + o_act);
  logits_ = reinterpret_cast<float*>(base + o_log);
  hl_.assign(VOCAB, 0.f);
  hh_.assign(HIDDEN, 0.f);

  kv_full_bytes_ = std::size_t(NUM_FULL) * max_ctx * KV_HEADS * HEAD_DIM * 4;
  kv_swa_bytes_ = std::size_t(NUM_SWA) * SWA_WINDOW * KV_HEADS * HEAD_DIM * 4;
  conv_bytes_ = std::size_t(NUM_CONV) * HIDDEN * 6 * 4;
  if (cudaMalloc(&kc_, kv_full_bytes_ + kv_swa_bytes_) != cudaSuccess)
    throw std::runtime_error("lfm3 decoder: K cache alloc failed");
  if (cudaMalloc(&vc_, kv_full_bytes_ + kv_swa_bytes_) != cudaSuccess) {
    cudaFree(kc_);
    throw std::runtime_error("lfm3 decoder: V cache alloc failed");
  }
  if (cudaMalloc(&st_, conv_bytes_) != cudaSuccess) {
    cudaFree(kc_);
    cudaFree(vc_);
    throw std::runtime_error("lfm3 decoder: conv state alloc failed");
  }

  attn_slot_.assign(LAYERS, -1);
  int fs = 0, ss = 0;
  for (int l = 0; l < LAYERS; ++l) {
    if (is_full_layer(l)) attn_slot_[l] = fs++;
    else if (is_swa_layer(l)) attn_slot_[l] = NUM_FULL + ss++;
  }

  reset();
}

Lfm3Decoder::~Lfm3Decoder() {
  cudaFree(ws_);
  cudaFree(kc_);
  cudaFree(vc_);
  cudaFree(st_);
}

void Lfm3Decoder::reset() {
  pos_ = 0;
  cudaMemset(kc_, 0, kv_full_bytes_ + kv_swa_bytes_);
  cudaMemset(vc_, 0, kv_full_bytes_ + kv_swa_bytes_);
  cudaMemset(st_, 0, conv_bytes_);
}

float* Lfm3Decoder::k_base(int slot) const {
  return slot < NUM_FULL ? kc_ + std::size_t(slot) * max_ctx_ * KV_HEADS * HEAD_DIM
                         : kc_ + (kv_full_bytes_ / 4) + std::size_t(slot - NUM_FULL) * SWA_WINDOW * KV_HEADS * HEAD_DIM;
}

float* Lfm3Decoder::v_base(int slot) const {
  return slot < NUM_FULL ? vc_ + std::size_t(slot) * max_ctx_ * KV_HEADS * HEAD_DIM
                         : vc_ + (kv_full_bytes_ / 4) + std::size_t(slot - NUM_FULL) * SWA_WINDOW * KV_HEADS * HEAD_DIM;
}

void Lfm3Decoder::gemv(const Entry& e, const float* in, float* out) {
  if (e.stored == Stored::Q8) {
    Q8GemvArgs a;
    a.w = static_cast<const std::int8_t*>(e.data);
    a.sc = static_cast<const std::uint16_t*>(e.scales);
    a.x = in;
    a.y = out;
    a.rows = e.rows;
    a.cols = e.cols;
    if (q8_gemv(a, 0) != cudaSuccess) throw std::runtime_error("lfm3 decoder: q8_gemv launch");
  } else if (e.stored == Stored::Nvfp4) {
    kernels::quant::Nvfp4GemvArgs a;
    a.w = static_cast<const std::uint8_t*>(e.data);
    a.scales = static_cast<const std::uint8_t*>(e.scales);
    a.scale = e.scale;
    a.x = in;
    a.y = out;
    a.rows = e.rows;
    a.cols = e.cols;
    if (kernels::quant::nvfp4_gemv(a, 0) != cudaSuccess) throw std::runtime_error("lfm3 decoder: nvfp4_gemv launch");
  } else {
    throw std::runtime_error("lfm3 decoder: gemv on an f32-stored role");
  }
}

std::int32_t Lfm3Decoder::step(const std::int32_t token) {
  const auto t0 = std::chrono::steady_clock::now();
  const int pos = pos_;
  if (pos >= max_ctx_) throw std::runtime_error("lfm3 decoder: position beyond max_ctx");

  const Entry& emb = w_.at(Role::TokEmb);
  if (emb.stored != Stored::Q8) throw std::runtime_error("lfm3 decoder: q8 embedding assumed");
  emb_gather_kernel<<<HIDDEN / 256, 256>>>(static_cast<const std::int8_t*>(emb.data),
                                           static_cast<const std::uint16_t*>(emb.scales), token, x_);

  int conv_slot = 0;
  for (int l = 0; l < LAYERS; ++l) {
    const float* attn_norm_w = static_cast<const float*>(w_.at(Role::AttnNorm, l).data);
    kernels::dense::rms_norm(x_, attn_norm_w, n1_, HIDDEN, EPS, 0);

    if (is_conv_layer(l)) {
      const float* st = static_cast<float*>(st_) + std::size_t(conv_slot) * HIDDEN * 6;
      gemv(w_.at(Role::ConvIn, l), n1_, z_);
      shortconv_decode(z_, static_cast<const float*>(w_.at(Role::ConvKernel, l).data),
                       const_cast<float*>(st), y_, 0);
      gemv(w_.at(Role::ConvOut, l), y_, h_);
      ++conv_slot;
    } else {
      const int slot = attn_slot_[l];
      const bool swa = is_swa_layer(l);
      gemv(w_.at(Role::AttnQ, l), n1_, q_);
      gemv(w_.at(Role::AttnK, l), n1_, kraw_);
      gemv(w_.at(Role::AttnV, l), n1_, vraw_);
      gemv(w_.at(Role::AttnGate, l), n1_, g_);
      const int row = swa ? (pos % SWA_WINDOW) : pos;
      float* krow = k_base(slot) + std::size_t(row) * KV_HEADS * HEAD_DIM;
      float* vrow = v_base(slot) + std::size_t(row) * KV_HEADS * HEAD_DIM;
      const float* fr = swa ? nullptr : static_cast<const float*>(w_.at(Role::RopeFreqs).data);
      norm_rope_store(q_, kraw_, vraw_, static_cast<const float*>(w_.at(Role::QNorm, l).data),
                      static_cast<const float*>(w_.at(Role::KNorm, l).data), fr,
                      swa ? theta_scale_swa() : theta_scale_full(), EPS, pos, q_, krow, vrow, 0);
      const int n_valid = swa ? (pos + 1 < SWA_WINDOW ? pos + 1 : SWA_WINDOW) : pos + 1;
      attn_decode(q_, k_base(slot), v_base(slot), g_, n_valid, pos, swa ? SWA_WINDOW : 0, y_, 0);
      gemv(w_.at(Role::AttnO, l), y_, h_);
    }

    kernels::dense::rms_norm(h_, static_cast<const float*>(w_.at(Role::PostAttnNorm, l).data), n1_, HIDDEN, EPS, 0);
    add_kernel<<<HIDDEN / 256, 256>>>(x_, n1_);

    kernels::dense::rms_norm(x_, static_cast<const float*>(w_.at(Role::FfnNorm, l).data), n1_, HIDDEN, EPS, 0);
    gemv(w_.at(Role::FfnGate, l), n1_, fg_);
    gemv(w_.at(Role::FfnUp, l), n1_, fu_);
    swiglu_kernel<<<FFN / 256, 256>>>(fg_, fu_, act_);
    gemv(w_.at(Role::FfnDown, l), act_, h_);
    kernels::dense::rms_norm(h_, static_cast<const float*>(w_.at(Role::PostFfnNorm, l).data), n1_, HIDDEN, EPS, 0);
    add_kernel<<<HIDDEN / 256, 256>>>(x_, n1_);
  }

  kernels::dense::rms_norm(x_, static_cast<const float*>(w_.at(Role::OutNorm).data), n1_, HIDDEN, EPS, 0);
  cudaMemcpy(hh_.data(), n1_, HIDDEN * 4, cudaMemcpyDeviceToHost);  // pre-logit fingerprint
  gemv(emb, n1_, logits_);  // tied output: same q8 planes
  cudaMemcpy(hl_.data(), logits_, std::size_t(VOCAB) * 4, cudaMemcpyDeviceToHost);
  sync_or_throw("step");

  const std::int32_t next = std::int32_t(std::max_element(hl_.begin(), hl_.end()) - hl_.begin());
  pos_ = pos + 1;
  step_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return next;
}

} // namespace ingine::arch::lfm3
