// Eager + graph decoder. See decoder.h for the pinned conventions. launch_step() is the single
// source of truth for the per-token sequence: eager steps and the captured graph execute exactly it,
// reading token/pos from d_ctl_. Everything runs on s_ (capture forbids the legacy stream);
// readback memcpys target pinned staging so they are legal inside the graph.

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
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ingine::arch::lfm3 {
namespace {

std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t(255); }

// d_ctl: [0]=token (advance writes argmax here), [1]=pos, [2]=argmax out
__global__ void advance_kernel(int* ctl) { ctl[0] = ctl[2]; ctl[1] += 1; }

__global__ void emb_gather_kernel(const std::int8_t* __restrict__ w, const std::uint16_t* __restrict__ sc,
                                  const int* tok, float* __restrict__ out) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int t = *tok;
  const float s = __half2float(*reinterpret_cast<const __half*>(&sc[std::size_t(t) * (HIDDEN / 32) + d / 32]));
  out[d] = s * float(w[std::size_t(t) * HIDDEN + d]);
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

__global__ void emb_gather_rows_kernel(const std::int8_t* __restrict__ w, const std::uint16_t* __restrict__ sc,
                                       const int* toks, float* __restrict__ out) {
  const int m = blockIdx.y;
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int t = toks[m];
  const float s = __half2float(*reinterpret_cast<const __half*>(&sc[std::size_t(t) * (HIDDEN / 32) + d / 32]));
  out[std::size_t(m) * HIDDEN + d] = s * float(w[std::size_t(t) * HIDDEN + d]);
}

__global__ void add_rows_kernel(float* __restrict__ x, const float* __restrict__ y, int n) {
  const int m = blockIdx.y;
  const int d = blockIdx.x * 256 + threadIdx.x;
  x[std::size_t(m) * n + d] += y[std::size_t(m) * n + d];
}

__global__ void swiglu_rows_kernel(const float* __restrict__ gu, float* __restrict__ a, int n) {
  const int m = blockIdx.y;
  const int i = blockIdx.x * 256 + threadIdx.x;
  const float gv = gu[std::size_t(m) * (2 * n) + i];
  const float uv = gu[std::size_t(m) * (2 * n) + n + i];
  a[std::size_t(m) * n + i] = (gv / (1.0f + expf(-gv))) * uv;
}

__global__ void rms_rows_kernel(const float* __restrict__ x, const float* __restrict__ weight, float* __restrict__ y,
                                int n, float eps) {
  constexpr int kT = 256;
  __shared__ float warp_sums[kT / 32];
  __shared__ float inv;
  const float* xr = x + std::size_t(blockIdx.x) * n;
  float* yr = y + std::size_t(blockIdx.x) * n;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float sum = 0.f;
  for (int i = threadIdx.x; i < n; i += kT) sum += xr[i] * xr[i];
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
  if (lane == 0) warp_sums[warp] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.f;
    for (int w = 0; w < kT / 32; ++w) total += warp_sums[w];
    inv = rsqrtf(total / float(n) + eps);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += kT) yr[i] = xr[i] * inv * weight[i];
}

void sync_or_throw(const char* where, cudaStream_t s) {
  const cudaError_t e = cudaStreamSynchronize(s);
  if (e != cudaSuccess) throw std::runtime_error(std::string("lfm3 decoder: ") + where + ": " +
                                                 cudaGetErrorString(e));
}

// llama.cpp host math: theta_scale = powf(base, -2.0f/n_dims), n_dims = HEAD_DIM (128)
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
  // qkv slice layout (group-fused GEMV output): q[2048] | k[512] | v[512] | gate[16]
  constexpr int QKV_ROWS = HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM + HEADS;  // 3088
  const std::size_t o_x = take(HIDDEN * 4), o_n1 = take(HIDDEN * 4), o_h = take(HIDDEN * 4),
                    o_q = take(QKV_ROWS * 4), o_z = take(3 * HIDDEN * 4), o_y = take(HIDDEN * 4),
                    o_gu = take(2 * FFN * 4), o_act = take(FFN * 4), o_log = take(std::size_t(VOCAB) * 4);
  if (cudaMalloc(&ws_, ws) != cudaSuccess) throw std::runtime_error("lfm3 decoder: workspace alloc failed");
  auto* base = static_cast<std::uint8_t*>(ws_);
  x_ = reinterpret_cast<float*>(base + o_x);
  n1_ = reinterpret_cast<float*>(base + o_n1);
  h_ = reinterpret_cast<float*>(base + o_h);
  q_ = reinterpret_cast<float*>(base + o_q);  // qkv group output: 3088 contiguous rows
  kraw_ = q_ + HEADS * HEAD_DIM;
  vraw_ = kraw_ + KV_HEADS * HEAD_DIM;
  g_ = vraw_ + KV_HEADS * HEAD_DIM;
  z_ = reinterpret_cast<float*>(base + o_z);
  y_ = reinterpret_cast<float*>(base + o_y);
  fg_ = reinterpret_cast<float*>(base + o_gu);  // gate|up group output: 2*FFN rows
  fu_ = fg_ + FFN;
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
  maxch_ = (max_ctx + ATTN_CHUNK - 1) / ATTN_CHUNK + 1;
  if (cudaMalloc(&sm_, std::size_t(HEADS) * maxch_ * 4) != cudaSuccess ||
      cudaMalloc(&sl_, std::size_t(HEADS) * maxch_ * 4) != cudaSuccess ||
      cudaMalloc(&so_, std::size_t(HEADS) * maxch_ * HEAD_DIM * 4) != cudaSuccess)
    throw std::runtime_error("lfm3 decoder: attn scratch alloc");
  if (cudaMalloc(&d_ctl_, 3 * sizeof(int)) != cudaSuccess) throw std::runtime_error("lfm3 decoder: ctl alloc");
  if (cudaMallocHost(&h_ctl_, 3 * sizeof(int)) != cudaSuccess) throw std::runtime_error("lfm3 decoder: ctl pin");
  if (cudaMallocHost(&pin_log_, std::size_t(VOCAB) * 4) != cudaSuccess ||
      cudaMallocHost(&pin_hid_, HIDDEN * 4) != cudaSuccess)
    throw std::runtime_error("lfm3 decoder: readback pin");
  if (cudaStreamCreate(&s_) != cudaSuccess) throw std::runtime_error("lfm3 decoder: stream");

  attn_slot_.assign(LAYERS, -1);
  int fs = 0, ss = 0;
  for (int l = 0; l < LAYERS; ++l) {
    if (is_full_layer(l)) attn_slot_[l] = fs++;
    else if (is_swa_layer(l)) attn_slot_[l] = NUM_FULL + ss++;
  }

  reset();
}

Lfm3Decoder::~Lfm3Decoder() {
  if (exec_) cudaGraphExecDestroy(exec_);
  if (s_) cudaStreamDestroy(s_);
  cudaFree(sm_);
  cudaFree(sl_);
  cudaFree(so_);
  cudaFree(ws_);
  cudaFree(kc_);
  cudaFree(vc_);
  cudaFree(st_);
  cudaFree(d_ctl_);
  cudaFreeHost(h_ctl_);
  cudaFreeHost(pin_log_);
  cudaFreeHost(pin_hid_);
  cudaFree(pws_);
  cudaFree(d_toks_);
}

void Lfm3Decoder::reset() {
  pos_ = 0;
  cudaMemset(kc_, 0, kv_full_bytes_ + kv_swa_bytes_);
  cudaMemset(vc_, 0, kv_full_bytes_ + kv_swa_bytes_);
  cudaMemset(st_, 0, conv_bytes_);
  if (exec_) {
    cudaGraphExecDestroy(exec_);
    exec_ = nullptr;
  }
}

void Lfm3Decoder::set_readback(bool on) { readback_ = on; }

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
    if (q8_gemv(a, s_) != cudaSuccess) throw std::runtime_error("lfm3 decoder: q8_gemv launch");
  } else if (e.stored == Stored::Nvfp4) {
    kernels::quant::Nvfp4GemvArgs a;
    a.w = static_cast<const std::uint8_t*>(e.data);
    a.scales = static_cast<const std::uint8_t*>(e.scales);
    a.scale = e.scale;
    a.x = in;
    a.y = out;
    a.rows = e.rows;
    a.cols = e.cols;
    if (kernels::quant::nvfp4_gemv(a, s_) != cudaSuccess)
      throw std::runtime_error("lfm3 decoder: nvfp4_gemv launch");
  } else {
    throw std::runtime_error("lfm3 decoder: gemv on an f32-stored role");
  }
}

void Lfm3Decoder::launch_step() {
  const int* dpos = d_ctl_ + 1;
  const Entry& emb = w_.at(Role::TokEmb);
  emb_gather_kernel<<<HIDDEN / 256, 256, 0, s_>>>(static_cast<const std::int8_t*>(emb.data),
                                                  static_cast<const std::uint16_t*>(emb.scales), d_ctl_, x_);

  int conv_slot = 0;
  for (int l = 0; l < LAYERS; ++l) {
    kernels::dense::rms_norm(x_, static_cast<const float*>(w_.at(Role::AttnNorm, l).data), n1_, HIDDEN, EPS, s_);

    if (is_conv_layer(l)) {
      float* st = static_cast<float*>(st_) + std::size_t(conv_slot) * HIDDEN * 6;
      gemv(w_.at(Role::ConvIn, l), n1_, z_);
      shortconv_decode(z_, static_cast<const float*>(w_.at(Role::ConvKernel, l).data), st, y_, s_);
      gemv(w_.at(Role::ConvOut, l), y_, h_);
      ++conv_slot;
    } else {
      const int slot = attn_slot_[l];
      const bool swa = is_swa_layer(l);
      const Group& qg = w_.qkv_group(l);
      if (qg.rows > 0) {
        gemv_group(qg, n1_, q_);  // one launch: q|k|v|gate rows land in the qkv_ slices
      } else {
        gemv(w_.at(Role::AttnQ, l), n1_, q_);
        gemv(w_.at(Role::AttnK, l), n1_, kraw_);
        gemv(w_.at(Role::AttnV, l), n1_, vraw_);
        gemv(w_.at(Role::AttnGate, l), n1_, g_);
      }
      const float* fr = swa ? nullptr : static_cast<const float*>(w_.at(Role::RopeFreqs).data);
      norm_rope_store(q_, kraw_, vraw_, static_cast<const float*>(w_.at(Role::QNorm, l).data),
                      static_cast<const float*>(w_.at(Role::KNorm, l).data), fr,
                      swa ? theta_scale_swa() : theta_scale_full(), EPS, dpos, swa ? SWA_WINDOW : 0, q_,
                      k_base(slot), v_base(slot), s_);
      attn_decode(q_, k_base(slot), v_base(slot), g_, dpos, swa ? SWA_WINDOW : 0, sm_, sl_, so_, maxch_,
                  y_, s_);
      gemv(w_.at(Role::AttnO, l), y_, h_);
    }

    kernels::dense::rms_norm(h_, static_cast<const float*>(w_.at(Role::PostAttnNorm, l).data), n1_, HIDDEN,
                             EPS, s_);
    add_kernel<<<HIDDEN / 256, 256, 0, s_>>>(x_, n1_);

    kernels::dense::rms_norm(x_, static_cast<const float*>(w_.at(Role::FfnNorm, l).data), n1_, HIDDEN, EPS, s_);
    const Group& ggu = w_.gateup_group(l);
    if (ggu.rows > 0) {
      gemv_group(ggu, n1_, fg_);  // gate rows then up rows -> fg_/fu_ are adjacent slices
    } else {
      gemv(w_.at(Role::FfnGate, l), n1_, fg_);
      gemv(w_.at(Role::FfnUp, l), n1_, fu_);
    }
    swiglu_kernel<<<FFN / 256, 256, 0, s_>>>(fg_, fu_, act_);
    gemv(w_.at(Role::FfnDown, l), act_, h_);
    kernels::dense::rms_norm(h_, static_cast<const float*>(w_.at(Role::PostFfnNorm, l).data), n1_, HIDDEN,
                             EPS, s_);
    add_kernel<<<HIDDEN / 256, 256, 0, s_>>>(x_, n1_);
  }

  kernels::dense::rms_norm(x_, static_cast<const float*>(w_.at(Role::OutNorm).data), n1_, HIDDEN, EPS, s_);
  if (readback_) cudaMemcpyAsync(pin_hid_, n1_, HIDDEN * 4, cudaMemcpyDeviceToHost, s_);
  gemv(emb, n1_, logits_);  // tied output: same q8 planes
  if (readback_) cudaMemcpyAsync(pin_log_, logits_, std::size_t(VOCAB) * 4, cudaMemcpyDeviceToHost, s_);
  kernels::dense::argmax(logits_, VOCAB, d_ctl_ + 2, nullptr, s_);
  advance_kernel<<<1, 1, 0, s_>>>(d_ctl_);
}

void Lfm3Decoder::gemv_group(const Group& g, const float* in, float* out) {
  Q8GemvArgs a;
  a.w = static_cast<const std::int8_t*>(g.data);
  a.sc = static_cast<const std::uint16_t*>(g.scales);
  a.x = in;
  a.y = out;
  a.rows = g.rows;
  a.cols = g.cols;
  if (q8_gemv(a, s_) != cudaSuccess) throw std::runtime_error("lfm3 decoder: group gemv launch");
}

void Lfm3Decoder::gemm(const Entry& e, const float* x, float* y, int M) {
  if (e.stored != Stored::Q8) throw std::runtime_error("lfm3 prefill: gemm needs Q8");
  Q8GemmArgs a;
  a.w = static_cast<const std::int8_t*>(e.data);
  a.sc = static_cast<const std::uint16_t*>(e.scales);
  a.x = x;
  a.y = y;
  a.rows = e.rows;
  a.cols = e.cols;
  a.M = M;
  const cudaError_t err = q8_gemm(a, s_);
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("lfm3 prefill: gemm launch ") + cudaGetErrorString(err));
}

void Lfm3Decoder::gemm_group(const Group& g, const float* x, float* y, int M) {
  if (g.rows <= 0 || !g.data)
    throw std::runtime_error("lfm3 prefill: empty group");
  Q8GemmArgs a;
  a.w = static_cast<const std::int8_t*>(g.data);
  a.sc = static_cast<const std::uint16_t*>(g.scales);
  a.x = x;
  a.y = y;
  a.rows = g.rows;
  a.cols = g.cols;
  a.M = M;
  const cudaError_t e = q8_gemm(a, s_);
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("lfm3 prefill: group gemm ") + std::to_string(g.rows) + "x" +
                             std::to_string(g.cols) + " M=" + std::to_string(M) + " " + cudaGetErrorString(e));
}

void Lfm3Decoder::ensure_prefill() {
  if (pws_) return;
  constexpr int QKV_ROWS = HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM + HEADS;
  std::size_t ws = 0;
  const auto take = [&ws](std::size_t bytes) {
    const std::size_t at = ws;
    ws = align256(ws + bytes);
    return at;
  };
  const std::size_t o_x = take(std::size_t(kPrefillM) * HIDDEN * 4);
  const std::size_t o_n1 = take(std::size_t(kPrefillM) * HIDDEN * 4);
  const std::size_t o_h = take(std::size_t(kPrefillM) * HIDDEN * 4);
  const std::size_t o_q = take(std::size_t(kPrefillM) * QKV_ROWS * 4);
  const std::size_t o_z = take(std::size_t(kPrefillM) * 3 * HIDDEN * 4);
  const std::size_t o_y = take(std::size_t(kPrefillM) * HIDDEN * 4);
  const std::size_t o_gu = take(std::size_t(kPrefillM) * 2 * FFN * 4);
  const std::size_t o_act = take(std::size_t(kPrefillM) * FFN * 4);
  if (cudaMalloc(&pws_, ws) != cudaSuccess) throw std::runtime_error("lfm3 prefill: workspace");
  auto* base = static_cast<std::uint8_t*>(pws_);
  px_ = reinterpret_cast<float*>(base + o_x);
  pn1_ = reinterpret_cast<float*>(base + o_n1);
  ph_ = reinterpret_cast<float*>(base + o_h);
  pq_ = reinterpret_cast<float*>(base + o_q);
  pz_ = reinterpret_cast<float*>(base + o_z);
  py_ = reinterpret_cast<float*>(base + o_y);
  pgu_ = reinterpret_cast<float*>(base + o_gu);
  pact_ = reinterpret_cast<float*>(base + o_act);
  if (cudaMalloc(&d_toks_, kPrefillM * sizeof(int)) != cudaSuccess)
    throw std::runtime_error("lfm3 prefill: toks");
}

void Lfm3Decoder::prefill(const std::vector<std::int32_t>& ids) {
  const char* chunk = std::getenv("LFM3_PREFILL_CHUNK");
  if (chunk && chunk[0] == '1') {
    if (ids.empty()) return;
    ensure_prefill();
    int off = 0;
    while (off < int(ids.size())) {
      const int rem = int(ids.size()) - off;
      if (rem >= kPrefillM) {
        prefill_chunk(ids.data() + off, kPrefillM);
        off += kPrefillM;
      } else {
        for (int i = off; i < int(ids.size()); ++i) step(ids[i]);
        break;
      }
    }
    return;
  }
  for (const auto t : ids) step(t);
}

void Lfm3Decoder::prefill_chunk(const std::int32_t* toks, int M) {
  constexpr int QKV_ROWS = HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM + HEADS;
  const Entry& emb = w_.at(Role::TokEmb);
  int ht[kPrefillM];
  for (int m = 0; m < M; ++m) ht[m] = toks[m];
  for (int m = 0; m < M; ++m) {
    cudaMemcpyAsync(d_ctl_, ht + m, sizeof(int), cudaMemcpyHostToDevice, s_);
    emb_gather_kernel<<<HIDDEN / 256, 256, 0, s_>>>(static_cast<const std::int8_t*>(emb.data),
                                                    static_cast<const std::uint16_t*>(emb.scales), d_ctl_,
                                                    px_ + std::size_t(m) * HIDDEN);
  }

  int conv_slot = 0;
  for (int l = 0; l < LAYERS; ++l) {
    for (int m = 0; m < M; ++m)
      kernels::dense::rms_norm(px_ + std::size_t(m) * HIDDEN,
                               static_cast<const float*>(w_.at(Role::AttnNorm, l).data),
                               pn1_ + std::size_t(m) * HIDDEN, HIDDEN, EPS, s_);
    if (is_conv_layer(l)) {
      float* st = static_cast<float*>(st_) + std::size_t(conv_slot) * HIDDEN * 6;
      for (int m = 0; m < M; ++m) {
        gemv(w_.at(Role::ConvIn, l), pn1_ + std::size_t(m) * HIDDEN, pz_ + std::size_t(m) * 3 * HIDDEN);
        if (shortconv_decode(pz_ + std::size_t(m) * 3 * HIDDEN,
                             static_cast<const float*>(w_.at(Role::ConvKernel, l).data), st,
                             py_ + std::size_t(m) * HIDDEN, s_) != cudaSuccess)
          throw std::runtime_error("lfm3 prefill: shortconv");
        gemv(w_.at(Role::ConvOut, l), py_ + std::size_t(m) * HIDDEN, ph_ + std::size_t(m) * HIDDEN);
      }
      ++conv_slot;
    } else {
      const int slot = attn_slot_[l];
      const bool swa = is_swa_layer(l);
      const Group& qg = w_.qkv_group(l);
      for (int m = 0; m < M; ++m) {
        if (qg.rows > 0) gemv_group(qg, pn1_ + std::size_t(m) * HIDDEN, pq_ + std::size_t(m) * QKV_ROWS);
        else {
          gemv(w_.at(Role::AttnQ, l), pn1_ + std::size_t(m) * HIDDEN, pq_ + std::size_t(m) * QKV_ROWS);
        }
      }
      const float* fr = swa ? nullptr : static_cast<const float*>(w_.at(Role::RopeFreqs).data);
      int hp[kPrefillM];
      for (int m = 0; m < M; ++m) hp[m] = pos_ + m;
      for (int m = 0; m < M; ++m) {
        cudaMemcpyAsync(d_ctl_ + 1, hp + m, sizeof(int), cudaMemcpyHostToDevice, s_);
        float* qm = pq_ + std::size_t(m) * QKV_ROWS;
        float* km = qm + HEADS * HEAD_DIM;
        float* vm = km + KV_HEADS * HEAD_DIM;
        float* gm = vm + KV_HEADS * HEAD_DIM;
        norm_rope_store(qm, km, vm, static_cast<const float*>(w_.at(Role::QNorm, l).data),
                        static_cast<const float*>(w_.at(Role::KNorm, l).data), fr,
                        swa ? theta_scale_swa() : theta_scale_full(), EPS, d_ctl_ + 1, swa ? SWA_WINDOW : 0, qm,
                        k_base(slot), v_base(slot), s_);
        attn_decode(qm, k_base(slot), v_base(slot), gm, d_ctl_ + 1, swa ? SWA_WINDOW : 0, sm_, sl_, so_, maxch_,
                    py_ + std::size_t(m) * HIDDEN, s_);
      }
      for (int m = 0; m < M; ++m)
        gemv(w_.at(Role::AttnO, l), py_ + std::size_t(m) * HIDDEN, ph_ + std::size_t(m) * HIDDEN);
    }
    for (int m = 0; m < M; ++m) {
      kernels::dense::rms_norm(ph_ + std::size_t(m) * HIDDEN,
                               static_cast<const float*>(w_.at(Role::PostAttnNorm, l).data),
                               pn1_ + std::size_t(m) * HIDDEN, HIDDEN, EPS, s_);
      add_kernel<<<HIDDEN / 256, 256, 0, s_>>>(px_ + std::size_t(m) * HIDDEN, pn1_ + std::size_t(m) * HIDDEN);
      kernels::dense::rms_norm(px_ + std::size_t(m) * HIDDEN,
                               static_cast<const float*>(w_.at(Role::FfnNorm, l).data),
                               pn1_ + std::size_t(m) * HIDDEN, HIDDEN, EPS, s_);
      const Group& ggu = w_.gateup_group(l);
      if (ggu.rows > 0) gemv_group(ggu, pn1_ + std::size_t(m) * HIDDEN, pgu_ + std::size_t(m) * 2 * FFN);
      else {
        gemv(w_.at(Role::FfnGate, l), pn1_ + std::size_t(m) * HIDDEN, pgu_ + std::size_t(m) * 2 * FFN);
        gemv(w_.at(Role::FfnUp, l), pn1_ + std::size_t(m) * HIDDEN, pgu_ + std::size_t(m) * 2 * FFN + FFN);
      }
      swiglu_kernel<<<FFN / 256, 256, 0, s_>>>(pgu_ + std::size_t(m) * 2 * FFN,
                                               pgu_ + std::size_t(m) * 2 * FFN + FFN,
                                               pact_ + std::size_t(m) * FFN);
      gemv(w_.at(Role::FfnDown, l), pact_ + std::size_t(m) * FFN, ph_ + std::size_t(m) * HIDDEN);
      kernels::dense::rms_norm(ph_ + std::size_t(m) * HIDDEN,
                               static_cast<const float*>(w_.at(Role::PostFfnNorm, l).data),
                               pn1_ + std::size_t(m) * HIDDEN, HIDDEN, EPS, s_);
      add_kernel<<<HIDDEN / 256, 256, 0, s_>>>(px_ + std::size_t(m) * HIDDEN, pn1_ + std::size_t(m) * HIDDEN);
    }
  }
  pos_ += M;
  sync_or_throw("prefill_chunk", s_);
}

std::int32_t Lfm3Decoder::step(const std::int32_t token) {
  const auto t0 = std::chrono::steady_clock::now();
  if (pos_ >= max_ctx_) throw std::runtime_error("lfm3 decoder: position beyond max_ctx");
  h_ctl_[0] = token;
  h_ctl_[1] = pos_;
  cudaMemcpyAsync(d_ctl_, h_ctl_, 2 * sizeof(int), cudaMemcpyHostToDevice, s_);
  launch_step();
  sync_or_throw("step", s_);
  cudaMemcpy(h_ctl_, d_ctl_, 2 * sizeof(int), cudaMemcpyDeviceToHost);  // post-advance cells
  if (readback_) {
    std::memcpy(hl_.data(), pin_log_, std::size_t(VOCAB) * 4);
    std::memcpy(hh_.data(), pin_hid_, HIDDEN * 4);
  }
  const std::int32_t next = h_ctl_[0];
  pos_ = h_ctl_[1];
  step_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return next;
}

void Lfm3Decoder::capture() {
  if (exec_) {
    cudaGraphExecDestroy(exec_);
    exec_ = nullptr;
  }
  cudaStreamSynchronize(s_);  // warm-up work complete before capture begins
  cudaGraph_t graph = nullptr;
  if (cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
    throw std::runtime_error("lfm3 decoder: begin capture");
  try {
    launch_step();
  } catch (...) {
    cudaStreamEndCapture(s_, &graph);
    if (graph) cudaGraphDestroy(graph);
    throw;
  }
  if (cudaStreamEndCapture(s_, &graph) != cudaSuccess || !graph)
    throw std::runtime_error("lfm3 decoder: end capture");
  if (cudaGraphInstantiate(&exec_, graph, nullptr, nullptr, 0) != cudaSuccess) {
    cudaGraphDestroy(graph);
    throw std::runtime_error("lfm3 decoder: instantiate");
  }
  cudaGraphDestroy(graph);
}

std::int32_t Lfm3Decoder::step_graph(const std::int32_t token) {
  const auto t0 = std::chrono::steady_clock::now();
  if (!exec_) throw std::runtime_error("lfm3 decoder: no graph captured");
  if (pos_ >= max_ctx_) throw std::runtime_error("lfm3 decoder: position beyond max_ctx");
  h_ctl_[0] = token;
  h_ctl_[1] = pos_;
  cudaMemcpyAsync(d_ctl_, h_ctl_, 2 * sizeof(int), cudaMemcpyHostToDevice, s_);
  if (cudaGraphLaunch(exec_, s_) != cudaSuccess) throw std::runtime_error("lfm3 decoder: graph launch");
  sync_or_throw("step_graph", s_);
  cudaMemcpy(h_ctl_, d_ctl_, 2 * sizeof(int), cudaMemcpyDeviceToHost);
  if (readback_) {
    std::memcpy(hl_.data(), pin_log_, std::size_t(VOCAB) * 4);
    std::memcpy(hh_.data(), pin_hid_, HIDDEN * 4);
  }
  const std::int32_t next = h_ctl_[0];
  pos_ = h_ctl_[1];
  step_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return next;
}

} // namespace ingine::arch::lfm3
