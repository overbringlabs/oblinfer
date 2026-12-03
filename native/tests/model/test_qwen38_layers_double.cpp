// Phase 2 per-layer oracle (plan 20261127_qwen38-27b-handoff.md §7): the dense 27B engine's layer stack
// on REAL checkpoint bytes against an independent FP64 host forward. The engine runs layers 0..l via
// the capture seam and returns the residual; the host recomputes the same chain from the safetensors
// bytes — dequantising fp8/nvfp4 in double, replicating only the conversions the engine provably makes
// (BF16->F32 weight cast, the +1 baked at load, the bf16 kv store).
//
// This is the interpretation-bearing leg the synthetic oracles cannot carry: the [q(2048) k(2048)
// v(6144)] row layout, the GDN group map (value head h -> key head h/3), the attention group map
// (query head h -> kv h/6), the interleaved [q gate] halves per head, the conv tap order, the delta
// rule — a wrong one diverges at the first captured layer, not at token 16.
//
// Layers 0/1 (GDN) and 3 (full attention) at pos 0: no rope angle, single-row softmax. Skips without
// QWEN38_SNAPSHOT or two sm_120 cards. The engine side needs the GPU; run through /tmp/gpu-run.sh.
#include "common/test_util.h"

#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/uploader.h"
#include "core/safetensors.h"
#include "kernels/quant/gemv.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::test;
namespace qwen = oblinfer::arch::qwen38;
namespace quant = oblinfer::kernels::quant;
using S = qwen::Qwen38Shape;

namespace {

inline double e4m3(std::uint8_t c) { return double(quant::fp8_e4m3_to_float(c)); }

inline double e2m1(std::uint8_t n) { return double(quant::e2m1_to_float(n)); }

inline double bf16_at(const std::vector<std::byte>& b, std::size_t i) {
  const std::uint16_t bits =
      std::uint16_t(std::uint8_t(b[2 * i])) | std::uint16_t(std::uint16_t(std::uint8_t(b[2 * i + 1])) << 8);
  const std::uint32_t u = std::uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return double(f);
}

bool have_two_cards() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return false;
  for (int d = 0; d < 2; ++d) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, d) != cudaSuccess) return false;
    if (p.major != 12 || p.minor != 0) return false;
  }
  return true;
}

// A quantized weight read whole: nvfp4 detected by the weight_scale_2 sibling (the same rule the
// deriver and the headers agree on).
struct QW {
  std::vector<std::byte> bytes;    // stored payload (nvfp4: packed nibbles [rows, cols/2])
  std::vector<std::byte> bscales;  // nvfp4: e4m3 [rows, cols/16]
  double scale = 1.0;
  int rows = 0, cols = 0;
  bool nvfp4 = false;
};

double scalar_at(const SafetensorsModel& m, const std::string& name) {
  const std::vector<std::byte> b = m.read(name);
  float f;
  std::memcpy(&f, b.data(), 4);
  return double(f);
}

QW read_qw(const SafetensorsModel& m, const std::string& base) {
  QW w;
  const SafetensorsRef rw = m.find(base + ".weight");
  if (!rw) throw std::runtime_error("missing " + base);
  w.nvfp4 = static_cast<bool>(m.find(base + ".weight_scale_2"));
  w.rows = int(rw->shape[0]);
  w.bytes = m.read(base + ".weight");
  if (w.nvfp4) {
    w.cols = int(rw->shape[1]) * 2;
    w.bscales = m.read(base + ".weight_scale");
    w.scale = scalar_at(m, base + ".weight_scale_2");
  } else {
    w.cols = int(rw->shape[1]);
    w.scale = scalar_at(m, base + ".weight_scale");
  }
  return w;
}

void gemv_d(const QW& w, const double* x, double* y) {
  std::vector<double> row(std::size_t(w.cols));
  const std::size_t row_bytes = w.nvfp4 ? std::size_t(w.cols) / 2 : std::size_t(w.cols);
  for (int r = 0; r < w.rows; ++r) {
    const std::byte* wr = w.bytes.data() + std::size_t(r) * row_bytes;
    const std::byte* sr = w.nvfp4 ? w.bscales.data() + std::size_t(r) * (std::size_t(w.cols) / 16) : nullptr;
    for (int c = 0; c < w.cols; ++c) {
      if (w.nvfp4) {
        const std::uint8_t byte = std::uint8_t(wr[c / 2]);
        const double s = e4m3(std::uint8_t(sr[c / 16])) * w.scale;
        row[c] = e2m1(c % 2 ? byte >> 4 : byte & 0x0fu) * s;
      } else {
        row[c] = e4m3(std::uint8_t(wr[c])) * w.scale;
      }
    }
    double acc = 0.0;
    for (int c = 0; c < w.cols; ++c) acc += row[c] * x[c];
    y[r] = acc;
  }
}

// BF16 [rows, cols] matvec (the replicated in_proj_a/b).
void gemv_bf16_d(const SafetensorsModel& m, const std::string& name, const double* x, int rows,
                 int cols, double* y) {
  const std::vector<std::byte> b = m.read(name);
  for (int r = 0; r < rows; ++r) {
    double acc = 0.0;
    for (int c = 0; c < cols; ++c) acc += bf16_at(b, std::size_t(r) * cols + c) * x[c];
    y[r] = acc;
  }
}

std::vector<double> col_bf16(const SafetensorsModel& m, const std::string& name, bool plus_one) {
  const std::vector<std::byte> b = m.read(name);
  std::vector<double> out(b.size() / 2);
  for (std::size_t i = 0; i < out.size(); ++i) {
    const float f = float(bf16_at(b, i));
    out[i] = double(plus_one ? f + 1.0f : f);  // the engine's float add, replicated exactly
  }
  return out;
}

inline double softplus_d(double z) { return z > 20.0 ? z : std::log1p(std::exp(z)); }

void rms_norm_d(const double* x, const double* w, int n, double* y) {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += x[i] * x[i];
  const double inv = 1.0 / std::sqrt(sum / double(n) + 1e-6);
  for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

double bf16_round(double x) {  // the engine's bf16 kv store
  const float f = float(x);
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  const std::uint32_t ru = u & 0xFFFF0000u;
  float r;
  std::memcpy(&r, &ru, 4);
  return double(r);
}

struct Bound {
  bool ok;
};

Bound bound(const char* tag, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
  if (got.size() != ref.size()) {
    std::printf("FAIL %s: size mismatch got=%zu ref=%zu\n", tag, got.size(), ref.size());
    return {false};
  }
  double worst = 0.0, rms = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    worst = std::max(worst, std::fabs(double(got[i]) - ref[i]));
    rms += ref[i] * ref[i];
  }
  rms = std::sqrt(rms / double(ref.size()));
  const double ratio = worst / (rms > 1e-12 ? rms : 1.0);
  const bool ok = std::isfinite(ratio) && ratio <= tol;
  std::printf("%s %s: max_abs=%.3e rms(ref)=%.3e ratio=%.3e (tol %.1e)\n", ok ? "PASS" : "FAIL", tag,
              worst, rms, ratio, tol);
  return {ok};
}

bool engine_residual(const qwen::TextArena& arena, int tok, int layer,
                     qwen::Decoder::LayerCapture* out, std::string* error) {
  qwen::Decoder dec;
  if (!dec.init(arena, 32, error)) return false;
  dec.capture_after_layer(layer);
  int next = 0;
  if (!dec.step(tok, 0, &next, error)) return false;
  if (next != -1) {
    *error = "capture did not fire";
    return false;
  }
  *out = dec.captured();
  return true;
}

// host fp64 forward through layers 0..last, starting from the embedding row of tok, at pos 0.
// When last is a GDN layer (l%4!=3) it also records the stage buffers of that layer so the caller can
// pin which stage diverges (h, qkvz [qkv|z], qkv2=conv+silu, gout=after gated norm, y=out_proj,
// h2=post-norm, gateup [gate|up], inter=silu*up).
struct HostStages {
  std::vector<double> h, qkvz, qkv2, gout, y, h2, gateup, inter, qgate, attn;
};
std::vector<double> host_layers(const SafetensorsModel& m, int tok, int last, HostStages* stages = nullptr) {
  std::vector<double> x(S::HIDDEN);
  {
    const SafetensorsRef r = m.find("model.language_model.embed_tokens.weight");
    std::vector<std::byte> row(std::size_t(S::HIDDEN) * 2);
    r.file->read_range(r->offset + std::size_t(tok) * std::size_t(S::HIDDEN) * 2, row.size(), row.data());
    for (int i = 0; i < S::HIDDEN; ++i) x[i] = bf16_at(row, std::size_t(i));
  }
  for (int l = 0; l <= last; ++l) {
    const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
    std::vector<double> h(S::HIDDEN), y(S::HIDDEN), h2(S::HIDDEN), y2(S::HIDDEN);
    rms_norm_d(x.data(), col_bf16(m, p + "input_layernorm.weight", true).data(), S::HIDDEN, h.data());
    if (stages && l == last) stages->h = h;
    if (l % 4 != 3) {
      const QW qkv = read_qw(m, p + "linear_attn.in_proj_qkv");
      const QW z = read_qw(m, p + "linear_attn.in_proj_z");
      const QW op = read_qw(m, p + "linear_attn.out_proj");
      std::vector<double> qk(10240), zz(6144);
      gemv_d(qkv, h.data(), qk.data());
      gemv_d(z, h.data(), zz.data());
      if (stages && l == last) {
        stages->qkvz = qk;
        stages->qkvz.insert(stages->qkvz.end(), zz.begin(), zz.end());
      }
      // conv1d, zero history at pos 0: only the newest tap sees x, then silu (torch semantics)
      const std::vector<std::byte> cw = m.read(p + "linear_attn.conv1d.weight");  // bf16 [10240, 1, 4]
      std::vector<double> mix(10240);
      for (int c = 0; c < 10240; ++c) {
        const double w3 = bf16_at(cw, std::size_t(c) * 4 + 3);
        const double u = qk[c] * w3;
        mix[c] = u / (1.0 + std::exp(-u));
      }
      if (stages && l == last) stages->qkv2 = mix;
      std::vector<double> aa(48), bb(48);
      gemv_bf16_d(m, p + "linear_attn.in_proj_a.weight", h.data(), 48, S::HIDDEN, aa.data());
      gemv_bf16_d(m, p + "linear_attn.in_proj_b.weight", h.data(), 48, S::HIDDEN, bb.data());
      const std::vector<double> alog = col_bf16(m, p + "linear_attn.A_log", false);
      const std::vector<double> dtb = col_bf16(m, p + "linear_attn.dt_bias", false);
      std::vector<double> beta(48), g(48);
      for (int h1 = 0; h1 < 48; ++h1) {
        beta[h1] = 1.0 / (1.0 + std::exp(-bb[h1]));
        g[h1] = -std::exp(alog[h1]) * softplus_d(aa[h1] + dtb[h1]);
      }
      // delta rule from the zero state: S = beta * k_hat v^T (g decays 0), read out = S^T q_hat.
      // Inputs are POST-conv (mix), exactly as the engine feeds a.qkv2 to the kernel. The q_hat scale
      // carries the extra 1/sqrt(K_DIM) the gdn contract pins (test_gdn's closed form).
      const std::vector<double> gn = col_bf16(m, p + "linear_attn.norm.weight", false);
      std::vector<double> gout(6144);
      for (int h3 = 0; h3 < 48; ++h3) {
        const int kh = h3 / 3;
        double qn = 0.0, kn = 0.0;
        for (int d = 0; d < 128; ++d) {
          qn += mix[kh * 128 + d] * mix[kh * 128 + d];
          kn += mix[2048 + kh * 128 + d] * mix[2048 + kh * 128 + d];
        }
        const double qs = 1.0 / std::sqrt(qn + 1e-6) / std::sqrt(128.0);
        const double ks = 1.0 / std::sqrt(kn + 1e-6);
        double dot = 0.0;
        for (int d = 0; d < 128; ++d) dot += mix[kh * 128 + d] * qs * mix[2048 + kh * 128 + d] * ks;
        const double w = beta[h3] * dot;  // exp(g) on a zero state is still zero
        (void)g;
        for (int d = 0; d < 128; ++d) gout[h3 * 128 + d] = w * mix[4096 + h3 * 128 + d];
      }
      // gated norm: per-value-head RMS over head_dim, times silu(z); the norm weight has no +1
      for (int h3 = 0; h3 < 48; ++h3) {
        double sum = 0.0;
        for (int d = 0; d < 128; ++d) sum += gout[h3 * 128 + d] * gout[h3 * 128 + d];
        const double inv = 1.0 / std::sqrt(sum / 128.0 + 1e-6);
        for (int d = 0; d < 128; ++d) {
          const double zn = zz[h3 * 128 + d];
          gout[h3 * 128 + d] = gout[h3 * 128 + d] * inv * gn[d] * (zn / (1.0 + std::exp(-zn)));
        }
      }
      gemv_d(op, gout.data(), y.data());
      for (int i = 0; i < S::HIDDEN; ++i) x[i] += y[i];
      if (stages && l == last) stages->gout = gout;
    } else {
      const QW qp = read_qw(m, p + "self_attn.q_proj");
      const QW kp = read_qw(m, p + "self_attn.k_proj");
      const QW vp = read_qw(m, p + "self_attn.v_proj");
      const QW op = read_qw(m, p + "self_attn.o_proj");
      std::vector<double> qg(12288), kk(1024), vv(1024);
      gemv_d(qp, h.data(), qg.data());
      gemv_d(kp, h.data(), kk.data());
      gemv_d(vp, h.data(), vv.data());
      const std::vector<double> qw = col_bf16(m, p + "self_attn.q_norm.weight", true);
      const std::vector<double> kw = col_bf16(m, p + "self_attn.k_norm.weight", true);
      auto norm_head = [](double* xh, const double* w) {
        double sum = 0.0;
        for (int i = 0; i < 256; ++i) sum += xh[i] * xh[i];
        const double inv = 1.0 / std::sqrt(sum / 256.0 + 1e-6);
        for (int i = 0; i < 256; ++i) xh[i] *= inv * w[i];
      };
      for (int hh = 0; hh < 24; ++hh) norm_head(qg.data() + hh * 512, qw.data());  // query half of each head
      for (int hh = 0; hh < 4; ++hh) norm_head(kk.data() + hh * 256, kw.data());
      // pos 0: angles are 0 (identity rotary), the single-row softmax is exactly 1, so each head
      // outputs the bf16-rounded v of its grouped KV head (heads h -> kv h/6), through the gate.
      std::vector<double> attn(6144);
      for (int hh = 0; hh < 24; ++hh) {
        for (int d = 0; d < 256; ++d) {
          const double v = bf16_round(vv[(hh / 6) * 256 + d]);
          const double gate = qg[hh * 512 + 256 + d];  // gate half, un-normed and un-rotated
          attn[hh * 256 + d] = v * (1.0 / (1.0 + std::exp(-gate)));
        }
      }
      if (stages && l == last) stages->attn = attn;
      gemv_d(op, attn.data(), y.data());
      for (int i = 0; i < S::HIDDEN; ++i) x[i] += y[i];
    }
    rms_norm_d(x.data(), col_bf16(m, p + "post_attention_layernorm.weight", true).data(), S::HIDDEN,
               h2.data());
    if (stages && l == last) stages->h2 = h2;
    const QW gw = read_qw(m, p + "mlp.gate_proj");
    const QW uw = read_qw(m, p + "mlp.up_proj");
    const QW dw = read_qw(m, p + "mlp.down_proj");
    std::vector<double> gu(17408), uu(17408), inter(17408);
    gemv_d(gw, h2.data(), gu.data());
    gemv_d(uw, h2.data(), uu.data());
    for (int i = 0; i < 17408; ++i) inter[i] = gu[i] / (1.0 + std::exp(-gu[i])) * uu[i];
    if (stages && l == last) {
      stages->gateup = gu;
      stages->gateup.insert(stages->gateup.end(), uu.begin(), uu.end());
      stages->inter = inter;
    }
    gemv_d(dw, inter.data(), y2.data());
    for (int i = 0; i < S::HIDDEN; ++i) x[i] += y2[i];
  }
  return x;
}

}  // namespace

int main() {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  if (!have_two_cards()) {
    std::printf("skip: needs two sm_120 cards\n");
    return 0;
  }
  const char* snapshot = std::getenv("QWEN38_SNAPSHOT");
  std::string fallback =
      "/DATA/llm/huggingface/hub/models--RadixArk--DaisyRose-27B-NVFP4/snapshots/"
      "d7a485994f1cc0c756efb9f157a9842b2df703fc";
  if (!snapshot) {
    if (std::filesystem::exists(fallback)) snapshot = fallback.c_str();
    else {
      std::printf("skip: set QWEN38_SNAPSHOT\n");
      return 0;
    }
  }
  SafetensorsModel model{std::filesystem::path(snapshot)};
  qwen::TextArena arena;
  std::string error;
  const auto t0 = std::chrono::steady_clock::now();
  if (!qwen::upload_text_model(snapshot, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }
  std::printf("INFO upload %.1f s\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

  bool ok = true;
  const int tok = 1879;  // the anchor prompt's first token
  for (int layer : {0, 1, 3}) {
    qwen::Decoder::LayerCapture cap;
    if (!engine_residual(arena, tok, layer, &cap, &error)) {
      std::printf("FAIL engine capture layer %d: %s\n", layer, error.c_str());
      ok = false;
      break;
    }
    const auto t1 = std::chrono::steady_clock::now();
    HostStages st;
    const std::vector<double> ref = host_layers(model, tok, layer, &st);
    std::printf("INFO fp64 layers 0..%d on host: %.1f s\n", layer,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
    const bool gdn = layer % 4 != 3;
    std::string tag;
    if (gdn) {
      tag = "L" + std::to_string(layer) + " h";
      ok &= bound(tag.c_str(), cap.h, st.h, 2e-3).ok;
      tag = "L" + std::to_string(layer) + " qkvz";
      ok &= bound(tag.c_str(), cap.qkvz, st.qkvz, 2e-3).ok;
      tag = "L" + std::to_string(layer) + " conv";
      ok &= bound(tag.c_str(), cap.qkv2, st.qkv2, 2e-3).ok;
      tag = "L" + std::to_string(layer) + " gout";
      ok &= bound(tag.c_str(), cap.gout, st.gout, 2e-3).ok;
    } else {
      // Card 0's attn buffer holds only ITS head range (0..11); rows 12..23 belong to card 1's copy.
      tag = "L" + std::to_string(layer) + " attn(h0..11)";
      const std::vector<double> st_head(st.attn.begin(), st.attn.begin() + 12 * 256);
      const std::vector<float> cap_head(cap.attn.begin(), cap.attn.begin() + 12 * 256);
      ok &= bound(tag.c_str(), cap_head, st_head, 2e-3).ok;  // gated attention output, o_proj's input
    }
    tag = "L" + std::to_string(layer) + " h2";
    ok &= bound(tag.c_str(), cap.h2, st.h2, 2e-3).ok;
    tag = "L" + std::to_string(layer) + " gateup";
    ok &= bound(tag.c_str(), cap.gateup, st.gateup, 2e-3).ok;
    tag = "L" + std::to_string(layer) + " inter";
    ok &= bound(tag.c_str(), cap.inter, st.inter, 2e-3).ok;
    tag = "L" + std::to_string(layer) + " residual";
    ok &= bound(tag.c_str(), cap.x, ref, 2e-3).ok;
  }
  qwen::free_text_arena(&arena);
  std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
  return ok ? 0 : 1;
}
