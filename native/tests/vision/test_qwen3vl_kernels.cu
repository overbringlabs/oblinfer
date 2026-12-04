// FP64/FP32 oracle tests for the shared Qwen3.5 vision tower's elementwise kernels, the axial ViT RoPE
// (against the transformers goldens of tools/qwen3vl_vision_oracle.py when available) and the text MRoPE
// plan. GPU test; the oracle-directory comparisons are skipped silently when the goldens are absent.

#include "core/device.h"
#include "vision/qwen3vl/kernels.h"
#include "vision/qwen3vl/mrope.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace oblinfer;
namespace vk = oblinfer::vision::qwen3vl;

int failures = 0;
#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);  \
      ++failures;                                                                    \
    }                                                                                \
  } while (0)

std::uint64_t rng_state = 0x5EED1234ABCDull;
std::uint32_t rnd() {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return std::uint32_t(rng_state >> 16);
}
float rndf(float lo, float hi) { return lo + (hi - lo) * float(rnd() >> 8) / float(1u << 24); }

std::vector<float> read_f32(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return {};
  std::vector<float> out(std::filesystem::file_size(p) / 4);
  f.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size() * 4));
  return out;
}
std::vector<std::int32_t> read_i32(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return {};
  std::vector<std::int32_t> out(std::filesystem::file_size(p) / 4);
  f.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size() * 4));
  return out;
}

const fs::path kOracle = [] {
  const char* d = std::getenv("QWEN3VL_ORACLE_DIR");
  return d && *d ? fs::path(d) : fs::path();
}();

// ---------------------------------------------------------------- patchify + add_bias + embed

void test_patchify_embed() {
  const int height = 64, width = 96;  // rows 2, cols 3, S 24, Sp 64
  const int rows = height / vk::TILE, cols = width / vk::TILE;
  const int S = 4 * rows * cols, Sp = 64;
  std::vector<std::uint8_t> rgb(std::size_t(height) * width * 3);
  for (auto& v : rgb) v = std::uint8_t(rnd() & 0xFF);

  std::uint8_t* d_rgb = nullptr;
  __nv_bfloat16* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_rgb, rgb.size()));
  CUDA_CHECK(cudaMalloc(&d_out, std::size_t(Sp) * vk::PATCH_DIM * 2));
  CUDA_CHECK(cudaMemcpy(d_rgb, rgb.data(), rgb.size(), cudaMemcpyHostToDevice));
  vk::patchify(d_rgb, height, width, rows, cols, d_out, Sp, 0);
  std::vector<__nv_bfloat16> out(std::size_t(Sp) * vk::PATCH_DIM);
  CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * 2, cudaMemcpyDeviceToHost));

  int bad = 0;
  for (int p = 0; p < S; ++p) {
    const int tile = p >> 2, in = p & 3;
    const int pr = (tile / cols) * 2 + (in >> 1), pc = (tile % cols) * 2 + (in & 1);
    for (int e = 0; e < vk::PATCH_DIM; ++e) {
      const int ct = e / 256, q = e % 256, c = ct >> 1, py = q / 16, px = q % 16;
      const float v = float(rgb[(std::size_t(pr * 16 + py) * width + pc * 16 + px) * 3 + c]);
      const float want = (v - 127.5f) / 127.5f;  // exact fp32 (fdiv_rn of exact fp32 operands)
      bad += out[std::size_t(p) * vk::PATCH_DIM + e] != __float2bfloat16_rn(want);
    }
  }
  for (int p = S; p < Sp; ++p)
    for (int e = 0; e < vk::PATCH_DIM; ++e) bad += out[std::size_t(p) * vk::PATCH_DIM + e] != __nv_bfloat16{};
  CHECK(bad == 0);  // exact bf16 of the reference value, padding rows zero
  cudaFree(d_rgb);
  cudaFree(d_out);

  // add_bias: exact fp32 addition, in place, [M, N] with per-column bias
  const int M = 8, NB = 1024;
  std::vector<float> x(std::size_t(M) * NB), b(NB);
  for (auto& v : x) v = rndf(-8.f, 8.f);
  for (auto& v : b) v = rndf(-2.f, 2.f);
  const std::vector<float> keep = x;
  float *d_x = nullptr, *d_b = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, x.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_b, b.size() * 4));
  CUDA_CHECK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
  vk::add_bias(d_x, d_b, M, NB, 0);
  CUDA_CHECK(cudaMemcpy(x.data(), d_x, x.size() * 4, cudaMemcpyDeviceToHost));
  bool ok_bias = true;
  for (std::size_t i = 0; i < x.size(); ++i) ok_bias = ok_bias && x[i] == keep[i] + b[i % NB];
  CHECK(ok_bias);
  cudaFree(d_x);

  // embed: align_corners bilinear against an FP64 reference
  const int Hp = 2 * rows, Wp = 2 * cols;
  std::vector<float> patches(std::size_t(S) * vk::HIDDEN);
  for (auto& v : patches) v = rndf(-4.f, 4.f);
  std::vector<__nv_bfloat16> table(std::size_t(vk::POS_GRID) * vk::POS_GRID * vk::HIDDEN);
  for (auto& v : table) v = __float2bfloat16_rn(rndf(-3.f, 3.f));
  float* d_p = nullptr;
  __nv_bfloat16* d_t = nullptr;
  float* d_h = nullptr;
  CUDA_CHECK(cudaMalloc(&d_p, patches.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_t, table.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_h, std::size_t(Sp) * vk::HIDDEN * 4));
  CUDA_CHECK(cudaMemcpy(d_p, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_t, table.data(), table.size() * 2, cudaMemcpyHostToDevice));
  vk::embed_assemble(d_p, d_t, rows, cols, d_h, Sp, 0);
  std::vector<float> h(std::size_t(Sp) * vk::HIDDEN);
  CUDA_CHECK(cudaMemcpy(h.data(), d_h, h.size() * 4, cudaMemcpyDeviceToHost));

  double worst = 0;
  for (int p = 0; p < S; ++p) {
    const int tile = p >> 2, in = p & 3;
    const int pr = (tile / cols) * 2 + (in >> 1), pc = (tile % cols) * 2 + (in & 1);
    const float fy = Hp > 1 ? float(pr) * 47.0f / float(Hp - 1) : 0.0f;  // the kernel's fp32 taps, FP64 blend
    const float fx = Wp > 1 ? float(pc) * 47.0f / float(Wp - 1) : 0.0f;
    const int y0 = std::min(int(std::floor(fy)), 47), y1 = std::min(y0 + 1, 47);
    const int x0i = std::min(int(std::floor(fx)), 47), x1 = std::min(x0i + 1, 47);
    const double wy = double(fy) - std::floor(double(fy)), wx = double(fx) - std::floor(double(fx));
    auto at = [&](int r, int c, int col) {
      return double(__bfloat162float(table[(std::size_t(r) * vk::POS_GRID + c) * vk::HIDDEN + col]));
    };
    for (int col = 0; col < vk::HIDDEN; col += 37) {
      const double want = patches[std::size_t(p) * vk::HIDDEN + col] +
                          (1 - wy) * ((1 - wx) * at(y0, x0i, col) + wx * at(y0, x1, col)) +
                          wy * ((1 - wx) * at(y1, x0i, col) + wx * at(y1, x1, col));
      worst = std::max(worst, std::fabs(want - double(h[std::size_t(p) * vk::HIDDEN + col])));
    }
  }
  for (int p = S; p < Sp; ++p)
    for (int col = 0; col < vk::HIDDEN; col += 59) worst = std::max(worst, double(h[std::size_t(p) * vk::HIDDEN + col]));
  CHECK(worst < 1e-3);  // fp32 blend of ~unit values
  cudaFree(d_p);
  cudaFree(d_t);
  cudaFree(d_h);
  std::printf("patchify/add_bias/embed: ok (worst %.3g)\n", worst);
}

// ---------------------------------------------------------------- layernorm / bias_act / residual / merger

void test_row_ops() {
  const int M = 96;
  std::vector<float> x(std::size_t(M) * vk::HIDDEN), w(vk::HIDDEN), b(vk::HIDDEN);
  for (auto& v : x) v = rndf(-6.f, 6.f);
  for (auto& v : w) v = rndf(0.2f, 1.8f);
  for (auto& v : b) v = rndf(-1.f, 1.f);
  float *d_x = nullptr, *d_w = nullptr, *d_b = nullptr;
  void* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, x.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_w, w.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_b, b.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_out, std::max(std::size_t(M) * vk::HIDDEN, std::size_t(32) * vk::MERGED) * 2));
  CUDA_CHECK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
  vk::layernorm(d_x, d_w, d_b, M, d_out, false, 0);
  std::vector<__nv_bfloat16> out(x.size());
  CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * 2, cudaMemcpyDeviceToHost));
  double worst = 0;
  for (int r = 0; r < M; ++r) {
    double mean = 0, var = 0;
    for (int c = 0; c < vk::HIDDEN; ++c) mean += x[std::size_t(r) * vk::HIDDEN + c];
    mean /= vk::HIDDEN;
    for (int c = 0; c < vk::HIDDEN; ++c) {
      const double d = x[std::size_t(r) * vk::HIDDEN + c] - mean;
      var += d * d;
    }
    var /= vk::HIDDEN;
    const double s = 1.0 / std::sqrt(var + 1e-6);
    for (int c = 0; c < vk::HIDDEN; ++c) {
      const double want = (x[std::size_t(r) * vk::HIDDEN + c] - mean) * s * w[c] + b[c];
      worst = std::max(worst, std::fabs(want - __bfloat162float(out[std::size_t(r) * vk::HIDDEN + c])));
    }
  }
  CHECK(worst < 3e-2);  // bf16 output rounding on ~unit values

  // bias_act: all three kinds against FP64 references
  struct ActCase {
    vk::ActKind act;
    double (*fn)(double);
  };
  const ActCase cases[] = {
      {vk::ActKind::None, [](double v) { return v; }},
      {vk::ActKind::GeluTanh, [](double v) {
         return 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
       }},
      {vk::ActKind::GeluErf, [](double v) { return 0.5 * v * (1.0 + std::erf(v * 0.70710678118654752440)); }},
  };
  for (const ActCase& ac : cases) {
    vk::bias_act(d_x, d_b, M, vk::HIDDEN, ac.act, reinterpret_cast<__nv_bfloat16*>(d_out), 0);
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * 2, cudaMemcpyDeviceToHost));
    double worst_a = 0;
    for (std::size_t i = 0; i < out.size(); i += 97) {
      const double want = ac.fn(double(x[i]) + double(b[i % vk::HIDDEN]));
      worst_a = std::max(worst_a, std::fabs(want - __bfloat162float(out[i])) / std::max(1.0, std::fabs(want)));
    }
    CHECK(worst_a < 5e-3);
  }

  // bias_residual: h += y + bias (fresh inputs; the previous run of this kernel on d_h is done after)
  std::vector<float> h0(std::size_t(M) * vk::HIDDEN), y0(std::size_t(M) * vk::HIDDEN), hb(std::size_t(M) * vk::HIDDEN);
  for (auto& v : h0) v = rndf(-5.f, 5.f);
  for (auto& v : y0) v = rndf(-5.f, 5.f);
  float *d_h = nullptr, *d_y = nullptr;
  CUDA_CHECK(cudaMalloc(&d_h, h0.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_y, y0.size() * 4));
  CUDA_CHECK(cudaMemcpy(d_h, h0.data(), h0.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_y, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice));
  vk::bias_residual(d_y, d_b, M, vk::HIDDEN, d_h, 0);
  CUDA_CHECK(cudaMemcpy(hb.data(), d_h, hb.size() * 4, cudaMemcpyDeviceToHost));
  double worst_r = 0;
  for (std::size_t i = 0; i < hb.size(); ++i)
    worst_r = std::max(worst_r, std::fabs(double(hb[i]) - (double(h0[i]) + double(y0[i]) + double(b[i % vk::HIDDEN]))));
  CHECK(worst_r < 1e-3);

  // merger_pre: LN(1152) per patch row (d_h now holds the residual), then tile packing
  const int N = 20, Sp2 = 4 * N, Np = 32;  // hb == the device residual contents
  vk::merger_pre(d_h, d_w, d_b, N, Np, reinterpret_cast<__nv_bfloat16*>(d_out), 0);
  std::vector<__nv_bfloat16> mout(std::size_t(Np) * vk::MERGED);
  CUDA_CHECK(cudaMemcpy(mout.data(), d_out, mout.size() * 2, cudaMemcpyDeviceToHost));
  double worst_m = 0;
  for (int p = 0; p < Sp2; ++p) {
    double mean = 0, var = 0;
    for (int c = 0; c < vk::HIDDEN; ++c) mean += hb[std::size_t(p) * vk::HIDDEN + c];
    mean /= vk::HIDDEN;
    for (int c = 0; c < vk::HIDDEN; ++c) {
      const double d = hb[std::size_t(p) * vk::HIDDEN + c] - mean;
      var += d * d;
    }
    var /= vk::HIDDEN;
    const double s = 1.0 / std::sqrt(var + 1e-6);
    for (int c = 0; c < vk::HIDDEN; c += 53) {
      const double want = (hb[std::size_t(p) * vk::HIDDEN + c] - mean) * s * w[c] + b[c];
      const std::size_t idx = std::size_t(p / 4) * vk::MERGED + (p % 4) * vk::HIDDEN + c;
      worst_m = std::max(worst_m, std::fabs(want - __bfloat162float(mout[idx])));
    }
  }
  bool pad_zero = true;
  for (int t = N; t < Np; ++t)
    for (int c = 0; c < vk::MERGED; c += 17) pad_zero = pad_zero && mout[std::size_t(t) * vk::MERGED + c] == __nv_bfloat16{};
  CHECK(pad_zero);
  CHECK(worst_m < 3e-2);

  cudaFree(d_x);
  cudaFree(d_w);
  cudaFree(d_b);
  cudaFree(d_out);
  cudaFree(d_h);
  cudaFree(d_y);
  std::printf("layernorm/bias_act/residual/merger_pre: ok (worst %.3g)\n", std::max(worst, worst_m));
}

// ---------------------------------------------------------------- qkv_post (2-D axial ViT RoPE)

void test_qkv_post() {
  const int rows = 2, cols = 3, S = 4 * rows * cols, Sp = 64, H = vk::HIDDEN, HD = vk::HEAD_DIM;
  std::vector<float> qkv(std::size_t(Sp) * 3 * H), bias(3 * H), inv_freq(vk::ROPE_FREQS);
  for (auto& v : qkv) v = rndf(-4.f, 4.f);
  for (auto& v : bias) v = rndf(-1.f, 1.f);
  for (int j = 0; j < vk::ROPE_FREQS; ++j)
    inv_freq[j] = 1.0f / std::pow(10000.0f, float(2 * j) / float(2 * vk::ROPE_FREQS));
  float *d_qkv = nullptr, *d_b = nullptr, *d_f = nullptr;
  __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_vt = nullptr;
  CUDA_CHECK(cudaMalloc(&d_qkv, qkv.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_b, bias.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_f, inv_freq.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_q, std::size_t(vk::HEADS) * Sp * HD * 2));
  CUDA_CHECK(cudaMalloc(&d_k, std::size_t(vk::HEADS) * Sp * HD * 2));
  CUDA_CHECK(cudaMalloc(&d_vt, std::size_t(vk::HEADS) * Sp * HD * 2));
  CUDA_CHECK(cudaMemcpy(d_qkv, qkv.data(), qkv.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_f, inv_freq.data(), inv_freq.size() * 4, cudaMemcpyHostToDevice));
  vk::qkv_post(d_qkv, d_b, d_f, rows, cols, Sp, d_q, d_k, d_vt, 0);
  std::vector<__nv_bfloat16> q(std::size_t(vk::HEADS) * Sp * HD), kk(q.size()), vt(q.size());
  CUDA_CHECK(cudaMemcpy(q.data(), d_q, q.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(kk.data(), d_k, kk.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(vt.data(), d_vt, vt.size() * 2, cudaMemcpyDeviceToHost));

  // FP64 reference: split-half pairs (d, d + 36): j < 18 turns with the ROW, 18 <= j < 36 with the COLUMN.
  double worst = 0;
  for (int p = 0; p < S; ++p) {
    const int tile = p >> 2, in = p & 3;
    const int pr = (tile / cols) * 2 + (in >> 1), pc = (tile % cols) * 2 + (in & 1);
    for (int head = 0; head < vk::HEADS; ++head) {
      for (int j = 0; j < 36; ++j) {
        const int d = head * HD + j, d2 = head * HD + j + 36;
        const double pos = double(j < vk::ROPE_FREQS ? pr : pc);
        const double angle = pos * double(inv_freq[j % vk::ROPE_FREQS]);
        const double c = std::cos(angle), s = std::sin(angle);
        const double qa = qkv[std::size_t(p) * 3 * H + d] + bias[d];
        const double qb = qkv[std::size_t(p) * 3 * H + d2] + bias[d2];
        const std::size_t o = (std::size_t(head) * Sp + p) * HD + j;
        worst = std::max(worst, std::fabs(qa * c - qb * s - double(__bfloat162float(q[o]))));
        worst = std::max(worst, std::fabs(qb * c + qa * s - double(__bfloat162float(q[o + 36]))));
        const double ka = qkv[std::size_t(p) * 3 * H + H + d] + bias[H + d];
        const double kb = qkv[std::size_t(p) * 3 * H + H + d2] + bias[H + d2];
        worst = std::max(worst, std::fabs(ka * c - kb * s - double(__bfloat162float(kk[o]))));
        worst = std::max(worst, std::fabs(kb * c + ka * s - double(__bfloat162float(kk[o + 36]))));
        const double va = qkv[std::size_t(p) * 3 * H + 2 * H + d] + bias[2 * H + d];
        const double vb = qkv[std::size_t(p) * 3 * H + 2 * H + d2] + bias[2 * H + d2];
        const std::size_t vo = (std::size_t(head) * HD + j) * Sp + p;
        worst = std::max(worst, std::fabs(va - double(__bfloat162float(vt[vo]))));
        worst = std::max(worst, std::fabs(vb - double(__bfloat162float(vt[vo + 36 * Sp]))));
      }
    }
  }
  CHECK(worst < 5e-2);  // bf16 rounding on values up to ~8

  bool pad_zero = true;
  for (int head = 0; head < vk::HEADS; ++head)
    for (int p = S; p < Sp && pad_zero; ++p)
      for (int c = 0; c < HD; ++c) {
        pad_zero = pad_zero && q[(std::size_t(head) * Sp + p) * HD + c] == __nv_bfloat16{} &&
                   kk[(std::size_t(head) * Sp + p) * HD + c] == __nv_bfloat16{} &&
                   vt[(std::size_t(head) * HD + c) * Sp + p] == __nv_bfloat16{};
      }
  CHECK(pad_zero);

  // Against torch's goldens: inv_freq and the recomposed cos/sin of the same grid (1, 4, 6) must
  // reproduce the kernel's rotation bit-comparably (within bf16 output rounding).
  const auto g_cos = read_f32(kOracle / "vit_cos_grad_64x96.f32.bin");
  const auto g_sin = read_f32(kOracle / "vit_sin_grad_64x96.f32.bin");
  const auto g_f = read_f32(kOracle / "vit_inv_freq.f32.bin");
  if (g_cos.empty() || g_sin.empty() || g_f.empty()) {
    std::printf("qkv_post: ok (worst %.3g; torch goldens absent, comparison skipped)\n", worst);
  } else {
    CHECK(g_f.size() == vk::ROPE_FREQS);
    double wf = 0;
    for (int j = 0; j < vk::ROPE_FREQS; ++j) wf = std::max(wf, std::fabs(double(g_f[j]) - double(inv_freq[j])));
    CHECK(wf == 0.0);  // 1/10000^(2j/36) reproduces torch's fp32 pow bit for bit
    for (int p = 0; p < S; ++p) {
      for (int j = 0; j < 36; ++j) {
        const std::size_t g = std::size_t(p) * HD + j;
        CHECK(g_cos.size() == std::size_t(S) * HD && std::fabs(g_cos[g + 36] - g_cos[g]) < 1e-7f &&
              std::fabs(g_sin[g + 36] - g_sin[g]) < 1e-7f);  // [hw | hw] recomposition
        const std::size_t o = std::size_t(p) * HD + j;       // head 0, no head stride needed for the compare
        const double qa = qkv[std::size_t(p) * 3 * H + j] + bias[j];
        const double qb = qkv[std::size_t(p) * 3 * H + j + 36] + bias[j + 36];
        const std::size_t oo = (std::size_t(0) * Sp + p) * HD + j;
        CHECK(std::fabs(qa * g_cos[g] - qb * g_sin[g] - double(__bfloat162float(q[oo]))) < 5e-2);
        CHECK(std::fabs(qb * g_cos[g] + qa * g_sin[g] - double(__bfloat162float(q[oo + 36]))) < 5e-2);
        (void)o;
      }
    }
    std::printf("qkv_post: ok (worst %.3g, torch cos/sin goldens checked)\n", worst);
  }
  cudaFree(d_qkv);
  cudaFree(d_b);
  cudaFree(d_f);
  cudaFree(d_q);
  cudaFree(d_k);
  cudaFree(d_vt);
}

// ---------------------------------------------------------------- softmax + put_vision_rows

void test_softmax_put() {
  const int M = 48, ld = 64, S = 24;
  std::vector<float> scores(std::size_t(M) * ld);
  for (auto& v : scores) v = rndf(-20.f, 20.f);
  float* d_s = nullptr;
  __nv_bfloat16* d_p = nullptr;
  CUDA_CHECK(cudaMalloc(&d_s, scores.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_p, scores.size() * 2));
  CUDA_CHECK(cudaMemcpy(d_s, scores.data(), scores.size() * 4, cudaMemcpyHostToDevice));
  const float scale = 1.0f / std::sqrt(float(vk::HEAD_DIM));
  vk::softmax_rows(d_s, M, ld, S, scale, d_p, 0);
  std::vector<__nv_bfloat16> p(scores.size());
  CUDA_CHECK(cudaMemcpy(p.data(), d_p, p.size() * 2, cudaMemcpyDeviceToHost));
  double worst = 0;
  for (int r = 0; r < M; ++r) {
    double m = -1e300, sum = 0;
    for (int c = 0; c < S; ++c) m = std::max(m, double(scores[std::size_t(r) * ld + c]) * scale);
    for (int c = 0; c < S; ++c) sum += std::exp(double(scores[std::size_t(r) * ld + c]) * scale - m);
    for (int c = 0; c < ld; ++c) {
      const double want = c < S ? std::exp(double(scores[std::size_t(r) * ld + c]) * scale - m) / sum : 0.0;
      worst = std::max(worst, std::fabs(want - double(__bfloat162float(p[std::size_t(r) * ld + c]))));
    }
  }
  CHECK(worst < 3e-2);
  cudaFree(d_s);
  cudaFree(d_p);

  const int n = 7, hidden = 5120;
  std::vector<__nv_bfloat16> rows(std::size_t(n) * hidden);
  for (auto& v : rows) v = __float2bfloat16_rn(rndf(-9.f, 9.f));
  std::vector<float> x(std::size_t(n + 3) * hidden, 12345.f);
  __nv_bfloat16* d_r = nullptr;
  float* d_x = nullptr;
  CUDA_CHECK(cudaMalloc(&d_r, rows.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_x, x.size() * 4));
  CUDA_CHECK(cudaMemcpy(d_r, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
  vk::put_vision_rows(d_r, n, hidden, d_x, 0);
  CUDA_CHECK(cudaMemcpy(x.data(), d_x, x.size() * 4, cudaMemcpyDeviceToHost));
  bool ok = true;
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < hidden; ++c)
      ok = ok && x[std::size_t(r) * hidden + c] == __bfloat162float(rows[std::size_t(r) * hidden + c]);
  for (int c = 0; c < hidden && ok; ++c) ok = ok && x[std::size_t(n) * hidden + c] == 12345.f;  // tail untouched
  CHECK(ok);
  cudaFree(d_r);
  cudaFree(d_x);
  std::printf("softmax_rows/put_vision_rows: ok (worst %.3g)\n", worst);
}

// ---------------------------------------------------------------- MRoPE plan + interleaved axes

// Host mirror of imrope_pos's rules (the section counts and boundaries the CUDA probe must obey).
int imrope_axis_host(int d) {
  if (d % 3 == 1 && d < 33) return 1;
  if (d % 3 == 2 && d < 30) return 2;
  return 0;
}

void test_mrope() {
  // The oracle's synthetic prompt: text(5) image(2x3) text(4) image(4x2) text(3) = 26 tokens.
  const vk::MRoPEImage imgs[] = {{5, 2, 3}, {15, 4, 2}};
  const vk::MRoPEPlan p = vk::compute_mrope_positions(26, imgs);
  CHECK(p.rope_delta == -7);

  // Section census: 11 t, 11 h, 10 w over the 32 pairs.
  int nt = 0, nh = 0, nw = 0;
  for (int d = 0; d < 32; ++d) {
    nt += imrope_axis_host(d) == 0, nh += imrope_axis_host(d) == 1, nw += imrope_axis_host(d) == 2;
  }
  CHECK(nt == 11 && nh == 11 && nw == 10);

  const auto gt = read_i32(kOracle / "mrope_pos_t.i32.bin");
  const auto gh = read_i32(kOracle / "mrope_pos_h.i32.bin");
  const auto gw = read_i32(kOracle / "mrope_pos_w.i32.bin");
  if (!gt.empty()) {
    CHECK(gt.size() == 26 && gh.size() == 26 && gw.size() == 26);
    for (int i = 0; i < 26; ++i) {
      CHECK(p.pos_t[i] == gt[i]);
      CHECK(p.pos_h[i] == gh[i]);
      CHECK(p.pos_w[i] == gw[i]);
    }
    const auto dlt = read_i32(kOracle / "mrope_rope_delta.i32.bin");
    CHECK(!dlt.empty() && p.rope_delta == dlt[0]);
    std::printf("mrope plan: checked against torch get_rope_index goldens\n");
  } else {
    // Without goldens: the hand-verified table.
    CHECK(p.pos_t[4] == 4 && p.pos_t[5] == 5 && p.pos_t[10] == 5 && p.pos_t[11] == 8);
    CHECK(p.pos_h[5] == 5 && p.pos_w[5] == 5 && p.pos_h[7] == 6 && p.pos_w[7] == 6 && p.pos_w[10] == 7);
    CHECK(p.pos_h[25] == 18 && p.pos_t[25] == 18);
    std::printf("mrope plan: goldens absent, checked against the hand table\n");
  }
}

// Device probe: rotate a full 64-column rotary window exactly like the packs' kernels will, and
// compare against the torch goldens (mrope_q + mrope_q_rot from the interleaved axes).
__global__ void probe_mrope(const int32_t* pt, const int32_t* ph, const int32_t* pw, const float* q, float* qr,
                            int rows) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  for (int d = threadIdx.x; d < 32; d += blockDim.x) {
    const int pos = vk::imrope_pos(d, pt[r], ph[r], pw[r]);
    const float angle = float(pos) * powf(10000000.0f, -2.0f * float(d) / 64.0f);
    float s, c;
    sincosf(angle, &s, &c);
    const float a = q[std::size_t(r) * 64 + d], b = q[std::size_t(r) * 64 + d + 32];
    qr[std::size_t(r) * 64 + d] = a * c - b * s;
    qr[std::size_t(r) * 64 + d + 32] = b * c + a * s;
  }
}

void test_mrope_rotation() {
  const auto pt = read_i32(kOracle / "mrope_pos_t.i32.bin");
  const auto ph = read_i32(kOracle / "mrope_pos_h.i32.bin");
  const auto pw = read_i32(kOracle / "mrope_pos_w.i32.bin");
  const auto qc = read_f32(kOracle / "mrope_q.f32.bin");
  const auto ref = read_f32(kOracle / "mrope_q_rot.f32.bin");
  if (pt.empty() || qc.empty() || ref.empty()) {
    std::printf("mrope rotation: skipped (no oracle)\n");
    return;
  }
  const int rows = 26;
  int32_t *d_t = nullptr, *d_h = nullptr, *d_w = nullptr;
  float *d_q = nullptr, *d_o = nullptr;
  CUDA_CHECK(cudaMalloc(&d_t, rows * 4));
  CUDA_CHECK(cudaMalloc(&d_h, rows * 4));
  CUDA_CHECK(cudaMalloc(&d_w, rows * 4));
  CUDA_CHECK(cudaMalloc(&d_q, qc.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_o, qc.size() * 4));
  CUDA_CHECK(cudaMemcpy(d_t, pt.data(), rows * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_h, ph.data(), rows * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_w, pw.data(), rows * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_q, qc.data(), qc.size() * 4, cudaMemcpyHostToDevice));
  probe_mrope<<<rows, 32, 0, 0>>>(d_t, d_h, d_w, d_q, d_o, rows);
  std::vector<float> out(qc.size());
  CUDA_CHECK(cudaMemcpy(out.data(), d_o, out.size() * 4, cudaMemcpyDeviceToHost));
  double worst = 0;
  for (std::size_t i = 0; i < out.size(); ++i) worst = std::max(worst, std::fabs(double(out[i]) - double(ref[i])));
  CHECK(worst < 2e-5);  // fp32 sincos/powf vs torch fp32 (q values ~N(0,1))
  std::printf("mrope rotation: ok (worst %.3g vs torch, %zu values)\n", worst, out.size());
  cudaFree(d_t);
  cudaFree(d_h);
  cudaFree(d_w);
  cudaFree(d_q);
  cudaFree(d_o);
}

}  // namespace

int main() {
  CUDA_CHECK(cudaSetDevice(0));
  test_patchify_embed();
  test_row_ops();
  test_qkv_post();
  test_softmax_put();
  test_mrope();
  test_mrope_rotation();
  if (failures) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
