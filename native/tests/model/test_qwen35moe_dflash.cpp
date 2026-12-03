// DFlash block-diffusion drafter (src/arch/qwen35moe/model/dflash.{h,cu}) without the real checkpoint, in five
// parts:
//   1. the loader: the 69 tensor names of the published header on a synthetic checkpoint this test writes as a
//      safetensors file, its refusals (no checkpoint, missing tensor, wrong dtype, wrong shape), the 256-byte
//      weight block, and the 64-byte sample check against the file bytes -- including a corrupted file;
//   2. the block mask written out as a matrix: 4 queries over 6 context rows and 4 block rows, at window 8, 4 and
//      1, against kernels::dflash_key_visible;
//   3. the whole forward against an FP64 host reference implemented here: the FC fusion over eight taps, six dense
//      layers (five sliding, one full), the ring cache, the block mask, GQA, the norms and the full rotary, over
//      four consecutive draft calls so the cache accumulates and the ring wraps;
//   4. the same forward at the two other shapes a caller uses: an empty context and a short block;
//   5. the footprint: the module at 262144 positions for the real Ornith shape, and the measured allocation of
//      the small shape against the static formulas.
// Needs an sm_120 device; no model download. If QWEN35MOE_DFLASH_SNAPSHOT and QWEN35MOE_SNAPSHOT are set, the
// real drafter and the trunk's embedding table and lm_head are loaded and measured too.
#include "common/test_util.h"

#include "arch/qwen35moe/kernels/batch/batch_gemv.h"
#include "arch/qwen35moe/kernels/dflash/dflash_attn.h"
#include "arch/qwen35moe/model/dflash.h"
#include "core/safetensors.h"
#include "kernels/quant/gemv.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace oblinfer::test;

namespace qwen = oblinfer::arch::qwen35moe;
namespace dfl = oblinfer::arch::qwen35moe::kernels;
namespace quant = oblinfer::kernels::quant;
namespace fs = std::filesystem;

namespace {

bool have_matching_gpu() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return false;
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  return p.major == 12 && p.minor == 0;
}

bool fail(const std::string& what) {
  std::printf("FAIL %s\n", what.c_str());
  return false;
}

// A scratch directory under the system temp dir, removed with the test.
class TempDir {
 public:
  explicit TempDir() {
    const char* root = std::getenv("TMPDIR");
    std::string base = root && *root ? std::string(root) + "/oblinfer-dflash-XXXXXX" : "/tmp/oblinfer-dflash-XXXXXX";
    std::vector<char> buf(base.begin(), base.end());
    buf.push_back('\0');
    const char* made = ::mkdtemp(buf.data());
    if (!made) throw std::runtime_error("mkdtemp failed");
    path_ = made;
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

// --------------------------------------------------------------------------------- the synthetic checkpoint

struct TensorSpec {
  std::string name;
  std::vector<std::int64_t> shape;
};

// The 69 tensors of the published header, generated from the shape (the loader builds the same list).
std::vector<TensorSpec> inventory(const qwen::DFlashShape& s) {
  std::vector<TensorSpec> out;
  out.push_back({"fc.weight", {s.hidden, s.tap_cols()}});
  out.push_back({"hidden_norm.weight", {s.hidden}});
  for (int l = 0; l < s.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    out.push_back({p + "input_layernorm.weight", {s.hidden}});
    out.push_back({p + "mlp.down_proj.weight", {s.hidden, s.intermediate}});
    out.push_back({p + "mlp.gate_proj.weight", {s.intermediate, s.hidden}});
    out.push_back({p + "mlp.up_proj.weight", {s.intermediate, s.hidden}});
    out.push_back({p + "post_attention_layernorm.weight", {s.hidden}});
    out.push_back({p + "self_attn.k_norm.weight", {s.head_dim}});
    out.push_back({p + "self_attn.k_proj.weight", {s.kv_dim(), s.hidden}});
    out.push_back({p + "self_attn.o_proj.weight", {s.hidden, s.q_dim()}});
    out.push_back({p + "self_attn.q_norm.weight", {s.head_dim}});
    out.push_back({p + "self_attn.q_proj.weight", {s.q_dim(), s.hidden}});
    out.push_back({p + "self_attn.v_proj.weight", {s.kv_dim(), s.hidden}});
  }
  out.push_back({"norm.weight", {s.hidden}});
  return out;
}

bool norm_like(const std::string& name) {
  return name == "hidden_norm.weight" || name == "norm.weight" || name.find("layernorm.weight") != std::string::npos ||
         name.find("_norm.weight") != std::string::npos;
}

std::uint64_t product(const std::vector<std::int64_t>& shape) {
  std::uint64_t n = 1;
  for (std::int64_t d : shape) n *= static_cast<std::uint64_t>(d);
  return n;
}

// The knobs a refusal case turns: drop one tensor, store one as F16, or give one the wrong shape.
struct SynthOptions {
  std::string drop;
  std::string as_f16;
  std::string wrong_shape;
  std::int64_t wrong_dim = 0;
};

// Writes <dir>/model.safetensors: an 8-byte header length, the JSON header, then each tensor's bytes laid out on
// a 64-byte boundary.
void write_checkpoint(const fs::path& dir, const qwen::DFlashShape& s, std::uint64_t seed, const SynthOptions& opt) {
  fs::create_directories(dir);
  struct Out {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::byte> bytes;
    std::uint64_t begin = 0;
  };
  std::vector<Out> outs;
  std::uint64_t offset = 0;
  for (const TensorSpec& t : inventory(s)) {
    if (!opt.drop.empty() && t.name == opt.drop) continue;
    Out o;
    o.name = t.name;
    o.dtype = t.name == opt.as_f16 ? "F16" : "BF16";
    o.shape = t.shape;
    if (!opt.wrong_shape.empty() && t.name == opt.wrong_shape) o.shape.back() = opt.wrong_dim;
    const std::uint64_t count = product(o.shape);
    const std::uint64_t bytes = count * 2;
    o.bytes.resize(std::size_t(bytes));
    Rng rng(seed ^ std::hash<std::string>{}(t.name));
    std::vector<__nv_bfloat16> values(static_cast<std::size_t>(count));
    const bool norm = norm_like(t.name);
    const double scale = norm ? 0.15 : (t.name == "fc.weight" ? 0.05 : 0.07);
    for (std::uint64_t i = 0; i < count; ++i) {
      values[std::size_t(i)] = float_to_bf16(float((norm ? 1.0 : 0.0) + scale * rng.normal()));
    }
    std::memcpy(o.bytes.data(), values.data(), values.size() * sizeof(__nv_bfloat16));
    o.begin = offset;
    offset = (offset + bytes + 63) / 64 * 64;
    outs.push_back(std::move(o));
  }
  std::string header = "{\"__metadata__\":{\"format\":\"pt\"}";
  for (const Out& o : outs) {
    std::string shape;
    for (std::int64_t d : o.shape) shape += (shape.empty() ? "" : ",") + std::to_string(d);
    header += ",\"" + o.name + "\":{\"dtype\":\"" + o.dtype + "\",\"shape\":[" + shape +
              "],\"data_offsets\":[" + std::to_string(o.begin) + "," + std::to_string(o.begin + o.bytes.size()) +
              "]}";
  }
  header += "}";
  std::ofstream file(dir / "model.safetensors", std::ios::binary);
  const std::uint64_t header_len = header.size();
  file.write(reinterpret_cast<const char*>(&header_len), 8);
  file.write(header.data(), std::streamsize(header.size()));
  for (const Out& o : outs) {
    file.seekp(std::streamoff(8 + header_len + o.begin));
    file.write(reinterpret_cast<const char*>(o.bytes.data()), std::streamsize(o.bytes.size()));
  }
  file.seekp(std::streamoff(8 + header_len + offset - 1));
  file.put('\0');
  if (!file) throw std::runtime_error("writing the synthetic checkpoint failed");
}

std::vector<double> read_doubles(const oblinfer::SafetensorsModel& model, const std::string& name,
                                 std::uint64_t count) {
  const std::vector<std::byte> bytes = model.read(name);
  std::vector<__nv_bfloat16> bf(static_cast<std::size_t>(count));
  std::memcpy(bf.data(), bytes.data(), bytes.size());
  std::vector<double> out(static_cast<std::size_t>(count));
  for (std::uint64_t i = 0; i < count; ++i) out[std::size_t(i)] = bf16_to_float(bf[std::size_t(i)]);
  return out;
}

// ----------------------------------------------------------------------------------------- the FP64 reference

double ref_silu(double v) { return v / (1.0 + std::exp(-v)); }
double as_bf16(double v) { return double(round_bf16(float(v))); }

void ref_gemv(const std::vector<double>& w, int rows, int cols, const std::vector<double>& x,
              std::vector<double>* y) {
  y->assign(std::size_t(rows), 0.0);
  for (int r = 0; r < rows; ++r) {
    double acc = 0.0;
    for (int c = 0; c < cols; ++c) acc += w[std::size_t(r) * cols + c] * x[std::size_t(c)];
    (*y)[std::size_t(r)] = acc;
  }
}

// Qwen3RMSNorm: x / rms(x) * weight, weight as stored (no (1 + w)).
void ref_norm(const std::vector<double>& x, const std::vector<double>& weight, std::vector<double>* y) {
  double sum = 0.0;
  for (double v : x) sum += v * v;
  const double inv = 1.0 / std::sqrt(sum / double(x.size()) + 1e-6);
  y->resize(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) (*y)[i] = x[i] * inv * weight[i];
}

// The whole drafter in FP64 over the checkpoint's bytes. Its cache, its mask arithmetic and its rope are written
// out here rather than shared with the kernels, so the comparison is of two implementations.
class Reference {
 public:
  // `embed` is the trunk's BF16 table, [vocab, hidden]; the reference keeps the pointer because the double copy
  // of the real 248320 x 2048 table would cost 4 GB.
  Reference(const fs::path& dir, const qwen::DFlashShape& shape, const __nv_bfloat16* embed,
            const std::vector<std::uint8_t>& head_w, const std::vector<std::uint8_t>& head_scales, float head_scale)
      : shape_(shape),
        model_(dir),
        embed_(embed),
        head_w_(head_w),
        head_scales_(head_scales),
        head_scale_(double(head_scale)) {
    fc_ = read("fc.weight", std::uint64_t(shape.hidden) * shape.tap_cols());
    hidden_norm_ = read("hidden_norm.weight", std::uint64_t(shape.hidden));
    final_norm_ = read("norm.weight", std::uint64_t(shape.hidden));
    layers_.resize(std::size_t(shape.layers));
    for (int l = 0; l < shape.layers; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".";
      Layer& layer = layers_[std::size_t(l)];
      layer.q = read(p + "self_attn.q_proj.weight", std::uint64_t(shape.q_dim()) * shape.hidden);
      layer.k = read(p + "self_attn.k_proj.weight", std::uint64_t(shape.kv_dim()) * shape.hidden);
      layer.v = read(p + "self_attn.v_proj.weight", std::uint64_t(shape.kv_dim()) * shape.hidden);
      layer.o = read(p + "self_attn.o_proj.weight", std::uint64_t(shape.hidden) * shape.q_dim());
      layer.gate = read(p + "mlp.gate_proj.weight", std::uint64_t(shape.intermediate) * shape.hidden);
      layer.up = read(p + "mlp.up_proj.weight", std::uint64_t(shape.intermediate) * shape.hidden);
      layer.down = read(p + "mlp.down_proj.weight", std::uint64_t(shape.hidden) * shape.intermediate);
      layer.in_n = read(p + "input_layernorm.weight", std::uint64_t(shape.hidden));
      layer.post_n = read(p + "post_attention_layernorm.weight", std::uint64_t(shape.hidden));
      layer.qn = read(p + "self_attn.q_norm.weight", std::uint64_t(shape.head_dim));
      layer.kn = read(p + "self_attn.k_norm.weight", std::uint64_t(shape.head_dim));
      layer.full = shape.is_full_layer(l);
      layer.window = layer.full ? 0 : shape.window;
    }
  }

  // The full layer allocates max_pos rows and a sliding one min(window, max_pos), as the module does. `ring_cap`
  // bounds both, for a run that only uses positions below the cap: the slot is pos % rows, so a ring of 64 rows
  // holds positions 0..63 exactly as a larger ring of the module would.
  void prepare(int max_pos, int ring_cap = 0) {
    for (Layer& layer : layers_) {
      layer.rows = layer.full ? max_pos : shape_.window;
      if (ring_cap > 0) layer.rows = std::min(layer.rows, ring_cap);
      layer.kc.assign(std::size_t(layer.rows) * shape_.kv_dim(), 0.0);
      layer.vc.assign(std::size_t(layer.rows) * shape_.kv_dim(), 0.0);
    }
  }

  void step(const std::vector<float>& taps, int ctx_rows, int pos, const std::vector<int>& block_tokens,
            int block_len, std::vector<double>* hidden, std::vector<double>* logits, std::vector<int>* ids) {
    const int H = shape_.hidden;
    const int taps_cols = shape_.tap_cols();
    const int kv_dim = shape_.kv_dim();
    const int q_dim = shape_.q_dim();
    const int dim = shape_.head_dim;
    const int group = shape_.heads / shape_.kv_heads;
    const int block_start = pos + ctx_rows;

    // The fused context: concat the eight taps of one position, project, normalise.
    std::vector<std::vector<double>> fused(static_cast<std::size_t>(ctx_rows));
    for (int r = 0; r < ctx_rows; ++r) {
      std::vector<double> cat(static_cast<std::size_t>(taps_cols));
      for (int i = 0; i < taps_cols; ++i) cat[std::size_t(i)] = double(taps[std::size_t(r) * taps_cols + i]);
      std::vector<double> fc;
      ref_gemv(fc_, H, taps_cols, cat, &fc);
      ref_norm(fc, hidden_norm_, &fused[std::size_t(r)]);
    }

    std::vector<std::vector<double>> h(static_cast<std::size_t>(block_len), std::vector<double>(static_cast<std::size_t>(H)));
    for (int j = 0; j < block_len; ++j) {
      for (int i = 0; i < H; ++i) {
        h[std::size_t(j)][std::size_t(i)] =
            double(bf16_to_float(embed_[std::size_t(block_tokens[std::size_t(j)]) * H + std::size_t(i)]));
      }
    }

    for (int l = 0; l < shape_.layers; ++l) {
      Layer& layer = layers_[std::size_t(l)];

      for (int r = 0; r < ctx_rows; ++r) {
        std::vector<double> kk, vv;
        ref_gemv(layer.k, kv_dim, H, fused[std::size_t(r)], &kk);
        ref_gemv(layer.v, kv_dim, H, fused[std::size_t(r)], &vv);
        head_norm_rope(&kk, shape_.kv_heads, layer.kn, pos + r);
        const int slot = (pos + r) % layer.rows;
        for (int i = 0; i < kv_dim; ++i) {
          layer.kc[std::size_t(slot) * kv_dim + std::size_t(i)] = as_bf16(kk[std::size_t(i)]);
          layer.vc[std::size_t(slot) * kv_dim + std::size_t(i)] = as_bf16(vv[std::size_t(i)]);
        }
      }

      // The rows physically in this layer's cache below the block; the window decides visibility below.
      const int ctx_keys = std::min(block_start, layer.rows);
      const std::size_t rows = static_cast<std::size_t>(block_len);
      // Every block row is projected from the same pre-attention hidden state, so the four projections run for the
      // whole block before the attention loop; the MLP then runs on each row's post-attention residual.
      std::vector<std::vector<double>> qs(rows), ks(rows), vs(rows);
      for (int j = 0; j < block_len; ++j) {
        std::vector<double> x;
        ref_norm(h[std::size_t(j)], layer.in_n, &x);
        ref_gemv(layer.q, q_dim, H, x, &qs[std::size_t(j)]);
        ref_gemv(layer.k, kv_dim, H, x, &ks[std::size_t(j)]);
        ref_gemv(layer.v, kv_dim, H, x, &vs[std::size_t(j)]);
        head_norm_rope(&qs[std::size_t(j)], shape_.heads, layer.qn, block_start + j);
        head_norm_rope(&ks[std::size_t(j)], shape_.kv_heads, layer.kn, block_start + j);
      }

      for (int j = 0; j < block_len; ++j) {
        const std::vector<double>& q = qs[std::size_t(j)];
        std::vector<double> attn(static_cast<std::size_t>(q_dim), 0.0);
        const double scale = 1.0 / std::sqrt(double(dim));
        for (int head = 0; head < shape_.heads; ++head) {
          const int kh = head / group;
          std::vector<double> scores(static_cast<std::size_t>(ctx_keys + block_len), 0.0);
          std::vector<bool> visible(static_cast<std::size_t>(ctx_keys + block_len), false);
          double m = -std::numeric_limits<double>::infinity();
          for (int key = 0; key < ctx_keys + block_len; ++key) {
            double dot = 0.0;
            if (key < ctx_keys) {
              const int key_pos = block_start - ctx_keys + key;
              // The mask, written out here: a context key is visible inside the layer's window.
              if (layer.window != 0 && (block_start + j) - key_pos >= layer.window) continue;
              const int slot = key_pos % layer.rows;
              for (int d = 0; d < dim; ++d) {
                dot += q[std::size_t(head * dim + d)] *
                       layer.kc[std::size_t(slot) * kv_dim + std::size_t(kh * dim + d)];
              }
            } else {
              const std::vector<double>& krow = ks[std::size_t(key - ctx_keys)];
              for (int d = 0; d < dim; ++d) {
                dot += q[std::size_t(head * dim + d)] * krow[std::size_t(kh * dim + d)];
              }
            }
            visible[std::size_t(key)] = true;
            scores[std::size_t(key)] = dot * scale;
            m = std::max(m, scores[std::size_t(key)]);
          }
          double sum = 0.0;
          std::vector<double> acc(static_cast<std::size_t>(dim), 0.0);
          for (int key = 0; key < ctx_keys + block_len; ++key) {
            if (!visible[std::size_t(key)]) continue;
            const double p = std::exp(scores[std::size_t(key)] - m);
            sum += p;
            if (key < ctx_keys) {
              const int slot = (block_start - ctx_keys + key) % layer.rows;
              for (int d = 0; d < dim; ++d) {
                acc[std::size_t(d)] += p * layer.vc[std::size_t(slot) * kv_dim + std::size_t(kh * dim + d)];
              }
            } else {
              const std::vector<double>& vrow = vs[std::size_t(key - ctx_keys)];
              for (int d = 0; d < dim; ++d) {
                acc[std::size_t(d)] += p * vrow[std::size_t(kh * dim + d)];
              }
            }
          }
          for (int d = 0; d < dim; ++d) attn[std::size_t(head * dim + d)] = acc[std::size_t(d)] / sum;
        }

        std::vector<double> proj;
        ref_gemv(layer.o, H, q_dim, attn, &proj);
        for (int i = 0; i < H; ++i) h[std::size_t(j)][std::size_t(i)] += proj[std::size_t(i)];
        std::vector<double> x;
        ref_norm(h[std::size_t(j)], layer.post_n, &x);
        std::vector<double> g, u, gs;
        ref_gemv(layer.gate, shape_.intermediate, H, x, &g);
        ref_gemv(layer.up, shape_.intermediate, H, x, &u);
        gs.resize(static_cast<std::size_t>(shape_.intermediate));
        for (int i = 0; i < shape_.intermediate; ++i) {
          gs[std::size_t(i)] = ref_silu(g[std::size_t(i)]) * u[std::size_t(i)];
        }
        ref_gemv(layer.down, H, shape_.intermediate, gs, &proj);
        for (int i = 0; i < H; ++i) h[std::size_t(j)][std::size_t(i)] += proj[std::size_t(i)];
      }
    }

    hidden->assign(std::size_t(block_len) * H, 0.0);
    logits->assign(std::size_t(block_len) * shape_.vocab, 0.0);
    ids->assign(std::size_t(block_len), 0);
    for (int j = 0; j < block_len; ++j) {
      std::vector<double> out;
      ref_norm(h[std::size_t(j)], final_norm_, &out);
      for (int i = 0; i < H; ++i) (*hidden)[std::size_t(j) * H + std::size_t(i)] = out[std::size_t(i)];
      for (int r = 0; r < shape_.vocab; ++r) {
        double acc = 0.0;
        for (int block = 0; block < H / 16; ++block) {
          const double scale = double(quant::fp8_e4m3_to_float(head_scales_[std::size_t(r) * (H / 16) + block]));
          for (int i = 0; i < 16; ++i) {
            const int c = block * 16 + i;
            const std::uint8_t byte = head_w_[std::size_t(r) * (H / 2) + std::size_t(c / 2)];
            const int code = (c & 1) ? int(byte >> 4) : int(byte & 0x0F);
            acc += double(quant::e2m1_to_float(std::uint8_t(code))) * scale * out[std::size_t(c)];
          }
        }
        (*logits)[std::size_t(j) * shape_.vocab + r] = acc * head_scale_;
      }
      int best = 0;
      for (int r = 1; r < shape_.vocab; ++r) {
        if ((*logits)[std::size_t(j) * shape_.vocab + r] > (*logits)[std::size_t(j) * shape_.vocab + best]) best = r;
      }
      (*ids)[std::size_t(j)] = best;
    }
  }

 private:
  struct Layer {
    std::vector<double> q, k, v, o, gate, up, down, in_n, post_n, qn, kn;
    std::vector<double> kc, vc;
    int rows = 0;
    int window = 0;
    bool full = false;
  };

  std::vector<double> read(const std::string& name, std::uint64_t count) const {
    return read_doubles(model_, name, count);
  }

  void head_norm_rope(std::vector<double>* x, int heads, const std::vector<double>& weight, int pos) const {
    const int dim = shape_.head_dim;
    const int half = dim / 2;
    for (int head = 0; head < heads; ++head) {
      double* base = x->data() + std::size_t(head) * dim;
      double sum = 0.0;
      for (int d = 0; d < dim; ++d) sum += base[d] * base[d];
      const double inv = 1.0 / std::sqrt(sum / double(dim) + 1e-6);
      std::vector<double> normed(static_cast<std::size_t>(dim));
      for (int d = 0; d < dim; ++d) normed[std::size_t(d)] = base[d] * inv * weight[std::size_t(d)];
      for (int i = 0; i < half; ++i) {
        const double angle = double(pos) * std::pow(double(qwen::kDFlashRopeTheta), -2.0 * double(i) / double(dim));
        const double c = std::cos(angle), s = std::sin(angle);
        base[i] = normed[std::size_t(i)] * c - normed[std::size_t(i + half)] * s;
        base[i + half] = normed[std::size_t(i)] * s + normed[std::size_t(i + half)] * c;
      }
    }
  }

  qwen::DFlashShape shape_;
  oblinfer::SafetensorsModel model_;
  const __nv_bfloat16* embed_ = nullptr;
  std::vector<std::uint8_t> head_w_, head_scales_;
  double head_scale_ = 1.0;
  std::vector<double> fc_, hidden_norm_, final_norm_;
  std::vector<Layer> layers_;
};

// ---------------------------------------------------------------------------------------- the borrowed trunk

struct Trunk {
  std::vector<__nv_bfloat16> embed;
  std::vector<std::uint8_t> head_w;
  std::vector<std::uint8_t> head_scales;
  float head_scale = 1.0f;
  void* d_embed = nullptr;
  void* d_head_w = nullptr;
  void* d_head_scales = nullptr;
  qwen::DFlashTrunkHead view;
};

// A synthetic trunk: the embedding table, and an NVFP4 lm_head the test can decode in FP64 itself.
Trunk make_trunk(const qwen::DFlashShape& s, std::uint64_t seed) {
  Trunk t;
  Rng rng(seed);
  t.embed.resize(std::size_t(s.vocab) * s.hidden);
  for (__nv_bfloat16& v : t.embed) v = float_to_bf16(float(1.2 * rng.normal()));
  t.head_w.resize(std::size_t(s.vocab) * (s.hidden / 2));
  for (std::uint8_t& b : t.head_w) b = std::uint8_t(rng.next() & 0xFF);
  t.head_scales.resize(std::size_t(s.vocab) * (s.hidden / 16));
  for (std::uint8_t& b : t.head_scales) b = std::uint8_t(0x28 + (rng.next() & 0x07));
  OBLINFER_TEST_CUDA(cudaMalloc(&t.d_embed, t.embed.size() * sizeof(__nv_bfloat16)));
  OBLINFER_TEST_CUDA(cudaMemcpy(t.d_embed, t.embed.data(), t.embed.size() * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMalloc(&t.d_head_w, t.head_w.size()));
  OBLINFER_TEST_CUDA(cudaMemcpy(t.d_head_w, t.head_w.data(), t.head_w.size(), cudaMemcpyHostToDevice));
  OBLINFER_TEST_CUDA(cudaMalloc(&t.d_head_scales, t.head_scales.size()));
  OBLINFER_TEST_CUDA(cudaMemcpy(t.d_head_scales, t.head_scales.data(), t.head_scales.size(),
                              cudaMemcpyHostToDevice));
  t.view.embed_tokens = static_cast<const __nv_bfloat16*>(t.d_embed);
  t.view.head_w = static_cast<const std::uint8_t*>(t.d_head_w);
  t.view.head_scales = static_cast<const std::uint8_t*>(t.d_head_scales);
  t.view.head_scale = t.head_scale;
  return t;
}

void free_trunk(Trunk* t) {
  if (t->d_embed) cudaFree(t->d_embed);
  if (t->d_head_w) cudaFree(t->d_head_w);
  if (t->d_head_scales) cudaFree(t->d_head_scales);
  t->d_embed = t->d_head_w = t->d_head_scales = nullptr;
}

// -------------------------------------------------------------------------------------------- the block mask

// Written out, not derived: queries 0..3 of a 4-row block over 6 context rows plus the 4 block rows. `1` is a
// visible key. The context rows sit at block_start - 6 .. block_start - 1, so query j's distance to context key
// k is j + 6 - k; block keys are always visible.
bool mask_matrix_case(int window, const bool (&expected)[4][10]) {
  bool ok = true;
  for (int q = 0; q < 4; ++q) {
    std::string got_row, want_row;
    for (int k = 0; k < 10; ++k) {
      const bool got = dfl::dflash_key_visible(q, k, 6, window);
      got_row += got ? '1' : '0';
      want_row += expected[q][k] ? '1' : '0';
      if (got != expected[q][k]) {
        std::printf("FAIL block mask window %d: query %d key %d is %d, the written-out matrix says %d\n", window, q, k,
                    int(got), int(expected[q][k]));
        ok = false;
      }
    }
    if (ok) std::printf("     block mask window %d, query %d: %s (want %s)\n", window, q, got_row.c_str(),
                        want_row.c_str());
  }
  std::printf("%s block mask window %d: the 4x10 matrix is the written-out one\n", ok ? "PASS" : "FAIL", window);
  return ok;
}

// The attention kernel on a two-key-wide case worked out by hand, so the kernel is checked on its own and not only
// through the module. q rows are e_i, every k row is e_i too, so a query's score against key i is 0.5 when the
// key's index equals the query's and 0 otherwise; the values are four distinct ramps. Expected outputs are in the
// comment of each check.
bool attention_hand_case() {
  constexpr int kBlock = 2, kCtx = 2, kDim = 4;
  const float q[kBlock * kDim] = {1, 0, 0, 0, 0, 1, 0, 0};
  const float kb[kBlock * kDim] = {1, 0, 0, 0, 0, 1, 0, 0};
  const float vb[kBlock * kDim] = {9, 10, 11, 12, 13, 14, 15, 16};
  const __nv_bfloat16 kc[kCtx * kDim] = {__float2bfloat16(1.0f), __float2bfloat16(0.0f), __float2bfloat16(0.0f),
                                         __float2bfloat16(0.0f), __float2bfloat16(0.0f), __float2bfloat16(1.0f),
                                         __float2bfloat16(0.0f), __float2bfloat16(0.0f)};
  const __nv_bfloat16 vc[kCtx * kDim] = {__float2bfloat16(1.0f),  __float2bfloat16(2.0f),  __float2bfloat16(3.0f),
                                         __float2bfloat16(4.0f),  __float2bfloat16(5.0f),  __float2bfloat16(6.0f),
                                         __float2bfloat16(7.0f),  __float2bfloat16(8.0f)};
  bool ok = true;
  for (int window : {0, 1}) {
    const int cache_rows = 8;
    DeviceArray<float> dq(std::vector<float>(q, q + kBlock * kDim));
    DeviceArray<float> dkb(std::vector<float>(kb, kb + kBlock * kDim));
    DeviceArray<float> dvb(std::vector<float>(vb, vb + kBlock * kDim));
    DeviceArray<__nv_bfloat16> dkc(std::vector<__nv_bfloat16>(kc, kc + kCtx * kDim));
    DeviceArray<__nv_bfloat16> dvc(std::vector<__nv_bfloat16>(vc, vc + kCtx * kDim));
    DeviceArray<float> out(kBlock * kDim);
    dfl::DFlashAttnArgs args;
    args.q = dq.get();
    args.k_block = dkb.get();
    args.v_block = dvb.get();
    args.k_cache = dkc.get();
    args.v_cache = dvc.get();
    args.out = out.get();
    args.block = kBlock;
    args.heads = 1;
    args.kv_heads = 1;
    args.head_dim = kDim;
    args.ctx_rows = kCtx;
    args.block_start = kCtx;  // context rows at positions 0 and 1
    args.cache_rows = cache_rows;
    args.window = window;
    if (dfl::dflash_block_attention(args, nullptr) != cudaSuccess) return fail("hand attention launch");
    OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
    const std::vector<float> got = out.download();

    // window 0: every key visible. Weights are e^.5/(2e^.5+2), 1/(2e^.5+2), e^.5/(2e^.5+2), 1/(2e^.5+2) for
    // query 0 and 1/(2e^.5+2), e^.5/(2e^.5+2), 1/(2e^.5+2), e^.5/(2e^.5+2) for query 1, over [ctx0 ctx1 b0 b1].
    // window 1: no context key is closer than one position, so the block pair carries half the weight each.
    const double e = std::exp(0.5);
    double want[kBlock * kDim] = {0};
    if (window == 0) {
      const double a = e / (2 * e + 2), b = 1.0 / (2 * e + 2);
      for (int d = 0; d < kDim; ++d) {
        want[d] = a * double(vc[d]) + b * double(vc[kDim + d]) + a * double(vb[d]) + b * double(vb[kDim + d]);
        want[kDim + d] = b * double(vc[d]) + a * double(vc[kDim + d]) + b * double(vb[d]) + a * double(vb[kDim + d]);
      }
    } else {
      // Only the block pair: the query's own row scores 0.5 and the other 0, so the weights are
      // e^.5/(e^.5+1) and 1/(e^.5+1), in the other order for query 1.
      const double a = e / (e + 1.0), b = 1.0 / (e + 1.0);
      for (int d = 0; d < kDim; ++d) {
        want[d] = a * double(vb[d]) + b * double(vb[kDim + d]);
        want[kDim + d] = b * double(vb[d]) + a * double(vb[kDim + d]);
      }
    }
    std::printf("%s block attention by hand, window %d: q0 %.5f (want %.5f), q1 %.5f (want %.5f)\n",
                ok ? "PASS" : "FAIL", window, got[0], want[0], got[kDim], want[kDim]);
    for (int i = 0; i < kBlock * kDim; ++i) {
      if (std::fabs(double(got[i]) - want[i]) > 1e-4) {
        std::printf("FAIL block attention by hand: element %d is %.6f, want %.6f\n", i, got[i], want[i]);
        ok = false;
      }
    }
  }
  return ok;
}

// One draft call against the FP64 reference: the same taps, tokens, positions and cache history on both sides.
// `tol` is the FP64 agreement gate, max_abs / rms(reference); `tokens_gate` is off for a real checkpoint whose
// logits can put two vocabulary entries closer than the fp32 noise, where the margin is printed instead.
struct ForwardCase {
  const char* tag = "";
  int pos = 0;
  int ctx_rows = 0;
  int block_len = 16;
  std::vector<int> tokens;
  double tol = 1e-4;
  bool tokens_gate = true;
};

bool compare_rows(const std::string& tag, const float* got, const std::vector<double>& ref, std::size_t n,
                  double tol) {
  return report(tag.c_str(), compare(got, ref.data(), n), tol);
}

double top1_margin(const std::vector<double>& logits, int vocab, int row) {
  double top1 = -std::numeric_limits<double>::infinity(), top2 = top1;
  for (int r = 0; r < vocab; ++r) {
    const double v = logits[std::size_t(row) * vocab + std::size_t(r)];
    if (v > top1) {
      top2 = top1;
      top1 = v;
    } else if (v > top2) {
      top2 = v;
    }
  }
  return top1 - top2;
}

bool run_case(qwen::DFlashDrafter& drafter, Reference& reference, const qwen::DFlashShape& s,
              const ForwardCase& c, std::uint64_t seed) {
  const int hidden = s.hidden;
  Rng rng(seed);
  std::vector<float> taps(static_cast<std::size_t>(c.ctx_rows) * s.tap_cols());
  for (float& v : taps) v = round_bf16(float(1.1 * rng.normal()));
  std::vector<__nv_bfloat16> bf(taps.size());
  for (std::size_t i = 0; i < taps.size(); ++i) bf[i] = float_to_bf16(taps[i]);
  void* d_taps = nullptr;
  if (!bf.empty()) {
    OBLINFER_TEST_CUDA(cudaMalloc(&d_taps, bf.size() * sizeof(__nv_bfloat16)));
    OBLINFER_TEST_CUDA(cudaMemcpy(d_taps, bf.data(), bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  }

  std::vector<int> got_ids(static_cast<std::size_t>(c.block_len));
  std::string error;
  const bool ran = drafter.draft(static_cast<const __nv_bfloat16*>(d_taps), c.ctx_rows, c.pos, c.tokens.data(),
                                 c.block_len, got_ids.data(), &error);
  if (d_taps) cudaFree(d_taps);
  if (!ran) return fail(std::string(c.tag) + ": " + error);

  std::vector<double> ref_hidden, ref_logits;
  std::vector<int> ref_ids;
  reference.step(taps, c.ctx_rows, c.pos, c.tokens, c.block_len, &ref_hidden, &ref_logits, &ref_ids);

  std::vector<float> got_hidden(static_cast<std::size_t>(c.block_len) * hidden);
  std::vector<float> got_logits(static_cast<std::size_t>(c.block_len) * s.vocab);
  OBLINFER_TEST_CUDA(cudaMemcpy(got_hidden.data(), drafter.block_hidden(), got_hidden.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
  OBLINFER_TEST_CUDA(cudaMemcpy(got_logits.data(), drafter.logits(), got_logits.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));

  bool ok = true;
  ok &= compare_rows(std::string(c.tag) + " hidden (pos " + std::to_string(c.pos) + ", ctx " +
                         std::to_string(c.ctx_rows) + ", block " + std::to_string(c.block_len) + ")",
                     got_hidden.data(), ref_hidden, got_hidden.size(), c.tol);
  ok &= compare_rows(std::string(c.tag) + " logits", got_logits.data(), ref_logits, got_logits.size(), c.tol);

  int first_diff = -1;
  double worst_margin = std::numeric_limits<double>::infinity();
  for (int j = 0; j < c.block_len; ++j) {
    if (got_ids[std::size_t(j)] != ref_ids[std::size_t(j)] && first_diff < 0) first_diff = j;
    worst_margin = std::min(worst_margin, top1_margin(ref_logits, s.vocab, j));
  }
  const bool same = first_diff < 0;
  const std::string token_note = same ? "identical" : "differ at block row " + std::to_string(first_diff);
  const bool gate = c.tokens_gate ? same : true;
  std::printf("%s %s tokens: %s (smallest reference top-1 margin %.4f)\n", gate ? "PASS" : "FAIL", c.tag,
              token_note.c_str(), worst_margin);
  return ok && gate;
}

// --------------------------------------------------------------------------------- the real checkpoint

// Everything the drafter borrows from the trunk: the BF16 token table and the NVFP4 lm_head, host and device.
// The host copies stay because the FP64 reference reads the table and decodes the head itself.
Trunk load_real_trunk(const fs::path& trunk_dir) {
  Trunk t;
  oblinfer::SafetensorsModel model(trunk_dir);
  const oblinfer::SafetensorsRef embed = model.at("model.language_model.embed_tokens.weight");
  const oblinfer::SafetensorsRef head_w = model.at("lm_head.weight");
  const oblinfer::SafetensorsRef scales = model.at("lm_head.weight_scale");
  const oblinfer::SafetensorsRef scale2 = model.at("lm_head.weight_scale_2");
  if (embed->dtype != "BF16") throw std::runtime_error("the trunk embedding table is " + embed->dtype);
  t.embed.resize(std::size_t(embed->bytes) / 2);
  embed.file->read_range(embed->offset, embed->bytes, t.embed.data());
  t.head_w.resize(std::size_t(head_w->bytes));
  head_w.file->read_range(head_w->offset, head_w->bytes, t.head_w.data());
  t.head_scales.resize(std::size_t(scales->bytes));
  scales.file->read_range(scales->offset, scales->bytes, t.head_scales.data());
  std::byte four[4];
  scale2.file->read_range(scale2->offset, 4, four);
  std::memcpy(&t.head_scale, four, 4);
  {
    oblinfer::DeviceUploader uploader({}, 0);
    OBLINFER_TEST_CUDA(cudaMalloc(&t.d_embed, t.embed.size() * sizeof(__nv_bfloat16)));
    OBLINFER_TEST_CUDA(cudaMalloc(&t.d_head_w, t.head_w.size()));
    OBLINFER_TEST_CUDA(cudaMalloc(&t.d_head_scales, t.head_scales.size()));
    const oblinfer::UploadRequest requests[] = {oblinfer::upload_request(embed, t.d_embed),
                                              oblinfer::upload_request(head_w, t.d_head_w),
                                              oblinfer::upload_request(scales, t.d_head_scales)};
    uploader.upload(requests, nullptr);
  }
  t.view.embed_tokens = static_cast<const __nv_bfloat16*>(t.d_embed);
  t.view.head_w = static_cast<const std::uint8_t*>(t.d_head_w);
  t.view.head_scales = static_cast<const std::uint8_t*>(t.d_head_scales);
  t.view.head_scale = t.head_scale;
  return t;
}

// The file against the shape, without a device: every tensor is BF16, the header holds exactly the drafter's
// inventory and nothing else, and the tensor bytes are what weights_bytes() predicts from the shape.
bool real_inventory_case(const fs::path& dir) {
  const qwen::DFlashShape real = qwen::kOrnithDFlashShape;
  oblinfer::SafetensorsModel model(dir);
  std::set<std::string> wanted;
  for (const TensorSpec& t : inventory(real)) wanted.insert(t.name);

  bool ok = true;
  int tensors = 0;
  std::uint64_t file_bytes = 0;
  for (const std::unique_ptr<oblinfer::SafetensorsFile>& file : model.files()) {
    for (const oblinfer::SafetensorsTensor& t : file->tensors()) {
      ++tensors;
      file_bytes += t.bytes;
      if (t.dtype != "BF16") {
        std::printf("FAIL %s is %s, the drafter's checkpoint is BF16 throughout\n", t.name.c_str(),
                    t.dtype.c_str());
        ok = false;
      }
      if (wanted.erase(t.name) != 1) {
        std::printf("FAIL %s is in the file but is not one of the drafter's tensors\n", t.name.c_str());
        ok = false;
      }
    }
  }
  if (!wanted.empty()) {
    std::printf("FAIL %zu tensors of the inventory are absent, first %s\n", wanted.size(),
                wanted.begin()->c_str());
    ok = false;
  }
  if (tensors != 69) {
    std::printf("FAIL the file holds %d tensors, the inventory has 69\n", tensors);
    ok = false;
  }
  const std::uint64_t weights = qwen::DFlashDrafter::weights_bytes(real);
  const bool total = weights == file_bytes;
  std::printf("%s the real checkpoint: %d BF16 tensors, %llu B of tensor data, weights_bytes(kOrnithDFlashShape) "
              "= %llu B\n",
              ok && total ? "PASS" : "FAIL", tensors, static_cast<unsigned long long>(file_bytes),
              static_cast<unsigned long long>(weights));
  return ok && total;
}

// The norm convention, from the stored values: plain Qwen3RMSNorm multiplies by the weight, so a norm tensor of
// 1.0 is an identity gain; the trunk's (1 + w) convention stores 0.0 for identity and its tensors are 0-centred
// with negative entries.
bool real_norm_case(const fs::path& dir) {
  oblinfer::SafetensorsModel model(dir);
  bool ok = true;
  int tensors = 0, off_identity = 0, negative = 0;
  for (const std::string& name : model.names()) {
    if (!norm_like(name)) continue;
    const std::vector<std::byte> bytes = model.read(name);
    std::vector<__nv_bfloat16> bf(bytes.size() / 2);
    std::memcpy(bf.data(), bytes.data(), bytes.size());
    double sum = 0.0, lo = 1e30, hi = -1e30;
    std::size_t neg = 0;
    for (const __nv_bfloat16 v : bf) {
      const double x = bf16_to_float(v);
      sum += x;
      lo = std::min(lo, x);
      hi = std::max(hi, x);
      if (x < 0.0) ++neg;
      if (x != 1.0) ++off_identity;
    }
    std::printf("     %-46s n %5zu mean % .6f min % .6f max % .6f negative %zu\n", name.c_str(), bf.size(),
                sum / double(bf.size()), lo, hi, neg);
    tensors += 1;
    negative += int(neg);
  }
  if (tensors != 26) {
    std::printf("FAIL %d norm tensors, the inventory has 26\n", tensors);
    ok = false;
  }
  // Every stored value is 1.0: an identity gain under (out = x/rms * w), a doubling under (out = x/rms * (1 + w)).
  // The file is published for transformers' Qwen3RMSNorm, so the plain reading is the one the values support.
  const bool plain = off_identity == 0 && negative == 0;
  std::printf("%s the real norms: %d tensors, %d values other than 1.0, %d negative -> plain Qwen3RMSNorm "
              "(out = x/rms * w) is the convention the checkpoint stores\n",
              plain && ok ? "PASS" : "FAIL", tensors, off_identity, negative);
  return ok && plain;
}

// The trunk's own norm tensors, for the contrast in the line above. Printed, not gated: it is another
// checkpoint's business.
void print_trunk_norm(const fs::path& trunk_dir) {
  oblinfer::SafetensorsModel model(trunk_dir);
  for (const char* name : {"model.language_model.layers.0.input_layernorm.weight",
                           "model.language_model.layers.0.post_attention_layernorm.weight",
                           "model.language_model.norm.weight"}) {
    if (!model.contains(name)) continue;
    const std::vector<std::byte> bytes = model.read(name);
    const auto* bf = reinterpret_cast<const __nv_bfloat16*>(bytes.data());
    const std::size_t n = bytes.size() / 2;
    double sum = 0.0, lo = 1e30, hi = -1e30;
    std::size_t neg = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const double x = bf16_to_float(bf[i]);
      sum += x;
      lo = std::min(lo, x);
      hi = std::max(hi, x);
      if (x < 0.0) ++neg;
    }
    std::printf("     trunk (1+w) %-46s mean % .6f min % .6f max % .6f negative %zu/%zu\n", name,
                sum / double(n), lo, hi, neg, n);
  }
}

// The real drafter's forward against the FP64 reference on the real weights, at the positions a caller uses:
// a fresh cache, a block after nine context rows, and a single context row.
bool real_forward_case(const fs::path& dir, const qwen::DFlashShape& shape, const Trunk& trunk) {
  qwen::DFlashDrafter drafter;
  std::string error;
  std::size_t before = 0, total = 0, after = 0;
  OBLINFER_TEST_CUDA(cudaMemGetInfo(&before, &total));
  if (!drafter.init(dir, trunk.view, shape, qwen::MAX_POS, 0, &error)) return fail("real init: " + error);
  OBLINFER_TEST_CUDA(cudaMemGetInfo(&after, &total));

  const bool samples = drafter.verify_samples(dir, &error);
  std::printf("%s the real drafter at 262144: %zu tensors, weights %.4f GB, KV %.4f GB, scratch %.4f GB, "
              "total %.4f GB (cudaMemGetInfo across init: %.4f GB gone)\n",
              samples && drafter.tensors().size() == 69 ? "PASS" : "FAIL", drafter.tensors().size(),
              double(drafter.weight_bytes()) / 1e9, double(drafter.cache_bytes()) / 1e9,
              double(drafter.scratch_bytes()) / 1e9, double(drafter.total_bytes()) / 1e9,
              double(before - after) / 1e9);
  std::printf("%s every tensor's three 64-byte samples agree with the file after the upload%s%s\n",
              samples ? "PASS" : "FAIL", samples ? "" : ": ", samples ? "" : error.c_str());

  Reference reference(dir, shape, trunk.embed.data(), trunk.head_w, trunk.head_scales, trunk.head_scale);
  // The cache ring of the maximum size would cost 2 GB of doubles; 64 rows hold positions 0..63 identically.
  reference.prepare(qwen::MAX_POS, 64);

  auto tokens = [](int block, int fill) {
    std::vector<int> t(std::size_t(block), qwen::kDFlashMaskToken);
    t[0] = 248044;  // EOS, a real id of this vocabulary
    if (block > 3) t[3] = 9707;
    if (block > 5) t[5] = fill;
    return t;
  };
  const ForwardCase cases[] = {{"real A fresh", 0, 0, 8, tokens(8, 17), 2e-4, false},
                               {"real B ctx 9", 8, 9, 8, tokens(8, 29), 2e-4, false},
                               {"real C ctx 1", 25, 1, 8, tokens(8, 3), 2e-4, false}};
  bool ok = samples;
  for (const ForwardCase& c : cases) ok &= run_case(drafter, reference, shape, c, 500 + c.pos);
  return ok;
}

// The cost of a block on the real weights, phase by phase, at 1k and at 262144, and the head's share of it.
bool real_cost_case(const fs::path& dir, const qwen::DFlashShape& shape, const Trunk& trunk) {
  qwen::DFlashDrafter drafter;
  std::string error;
  if (!drafter.init(dir, trunk.view, shape, qwen::MAX_POS, 0, &error)) return fail("cost-case init: " + error);

  Rng rng(4242);
  const int max_ctx = shape.block + 1;
  std::vector<__nv_bfloat16> taps(std::size_t(max_ctx) * shape.tap_cols());
  for (__nv_bfloat16& v : taps) v = float_to_bf16(float(0.6 * rng.normal()));
  void* d_taps = nullptr;
  OBLINFER_TEST_CUDA(cudaMalloc(&d_taps, taps.size() * sizeof(__nv_bfloat16)));
  OBLINFER_TEST_CUDA(
      cudaMemcpy(d_taps, taps.data(), taps.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  std::vector<int> tokens(shape.block, qwen::kDFlashMaskToken);
  tokens[0] = 248044;
  std::vector<int> out(std::size_t(shape.block));

  auto draft_once = [&](int ctx, int pos, int block) {
    const bool ran = drafter.draft(static_cast<const __nv_bfloat16*>(d_taps), ctx, pos, tokens.data(), block,
                                   out.data(), &error);
    if (!ran) throw std::runtime_error(error);
  };
  auto time_ms = [&](int reps, const std::function<void()>& fn) {
    cudaEvent_t a, b;
    OBLINFER_TEST_CUDA(cudaEventCreate(&a));
    OBLINFER_TEST_CUDA(cudaEventCreate(&b));
    fn();
    OBLINFER_TEST_CUDA(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) fn();
    OBLINFER_TEST_CUDA(cudaEventRecord(b));
    OBLINFER_TEST_CUDA(cudaEventSynchronize(b));
    float ms = 0.0f;
    OBLINFER_TEST_CUDA(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return double(ms) / reps;
  };

  struct Cfg {
    const char* depth;
    int max_pos;
    int block;
    int ctx;
  };
  const Cfg cfgs[] = {{"1k", 1024, 8, 1},       {"1k", 1024, 16, 1},
                      {"262k", qwen::MAX_POS, 8, 1}, {"262k", qwen::MAX_POS, 16, 1},
                      {"1k", 1024, 16, 17}};
  bool ok = true;
  for (const Cfg& c : cfgs) {
    const int pos = c.max_pos - c.ctx - c.block;
    if (pos < 0) {
      ok &= fail("cost case position underflow");
      continue;
    }
    std::string why;
    try {
      const double wall = time_ms(c.max_pos > 4096 ? 8 : 16, [&] { draft_once(c.ctx, pos, c.block); });
      drafter.set_timing(true);
      const int reps = c.max_pos > 4096 ? 4 : 8;
      qwen::DFlashTiming sum;
      sum.layer_attn_ms.assign(std::size_t(shape.layers), 0.0);
      for (int i = 0; i < reps; ++i) {
        draft_once(c.ctx, pos, c.block);
        const qwen::DFlashTiming& t = drafter.timing();
        sum.embed_ms += t.embed_ms;
        sum.fc_ms += t.fc_ms;
        sum.mlp_ms += t.mlp_ms;
        sum.head_ms += t.head_ms;
        sum.total_ms += t.total_ms;
        for (int l = 0; l < shape.layers; ++l) sum.layer_attn_ms[std::size_t(l)] += t.layer_attn_ms[std::size_t(l)];
      }
      drafter.set_timing(false);
      const double scale = 1.0 / reps;
      double sliding = 0.0;
      for (int l = 0; l + 1 < shape.layers; ++l) sliding += sum.layer_attn_ms[std::size_t(l)] * scale;
      const double full = sum.layer_attn_ms[std::size_t(shape.layers - 1)] * scale;
      const double head = sum.head_ms * scale, mlp = sum.mlp_ms * scale;
      const double timed = sum.total_ms * scale;
      const double head_share = timed > 0 ? head / timed : 0.0;
      std::printf("     block %2d at %-5s (ctx %d): wall %.3f ms, timed %.3f ms | embed %.3f  fc %5.3f  "
                  "attn 5x sliding %6.3f  full %7.3f  mlp %6.3f  head %7.3f (%.1f%% of the block)\n",
                  c.block, c.depth, c.ctx, wall, timed, sum.embed_ms * scale, sum.fc_ms * scale, sliding, full,
                  mlp, head, 100.0 * head_share);
    } catch (const std::exception& e) {
      why = e.what();
      ok &= fail(std::string("cost case ") + c.depth + ": " + why);
    }
  }

  // The head on its own: the drafter's row-at-a-time loop over the real 286 MB NVFP4 lm_head against one
  // nvfp4_gemv_batch pass over the same weights for n rows.
  {
    constexpr int kRows = 8;
    std::vector<float> hv(std::size_t(kRows) * shape.hidden);
    for (float& v : hv) v = float(0.02 * rng.normal());
    DeviceArray<float> h(hv);
    DeviceArray<float> logits(std::size_t(kRows) * shape.vocab);
    DeviceArray<float> seq_row(std::size_t(shape.vocab));
    std::vector<float> single(std::size_t(shape.vocab));
    std::vector<float> batched(std::size_t(shape.vocab));
    auto row_head = [&](int row, float* y) {
      quant::Nvfp4GemvArgs head;
      head.w = trunk.view.head_w;
      head.scales = trunk.view.head_scales;
      head.scale = trunk.view.head_scale;
      head.x = h.get() + std::size_t(row) * shape.hidden;
      head.y = y;
      head.rows = shape.vocab;
      head.cols = shape.hidden;
      OBLINFER_TEST_CUDA(quant::nvfp4_gemv(head, nullptr));
    };
    const double seq = time_ms(6, [&] {
      for (int r = 0; r < kRows; ++r) row_head(r, logits.get() + std::size_t(r) * shape.vocab);
    });
    std::printf("     head alone: %d rows, one nvfp4_gemv each: %.3f ms (%.3f ms per row over 286 MB of "
                "weights)\n",
                kRows, seq, seq / kRows);

    double ms_of[dfl::BATCH_MAX + 1] = {0.0};
    for (int n = 1; n <= dfl::BATCH_MAX; ++n) {
      dfl::Nvfp4GemvBatchArgs args;
      args.w = trunk.view.head_w;
      args.scales = trunk.view.head_scales;
      args.scale = trunk.view.head_scale;
      args.x = h.get();
      args.y = logits.get();
      args.rows = shape.vocab;
      args.cols = shape.hidden;
      args.n = n;
      ms_of[n] = time_ms(6, [&] { OBLINFER_TEST_CUDA(dfl::nvfp4_gemv_batch(args, nullptr)); });
      // One row of the batched pass against the same row of the single-row kernel: same bytes, other order.
      row_head(n - 1, seq_row.get());
      OBLINFER_TEST_CUDA(cudaMemcpy(batched.data(), logits.get() + std::size_t(n - 1) * shape.vocab,
                                  std::size_t(shape.vocab) * sizeof(float), cudaMemcpyDeviceToHost));
      OBLINFER_TEST_CUDA(cudaMemcpy(single.data(), seq_row.get(), std::size_t(shape.vocab) * sizeof(float),
                                  cudaMemcpyDeviceToHost));
      double worst = 0.0, rms = 0.0;
      for (int r = 0; r < shape.vocab; ++r) {
        worst = std::max(worst, std::fabs(double(batched[std::size_t(r)]) - double(single[std::size_t(r)])));
        rms += double(single[std::size_t(r)]) * double(single[std::size_t(r)]);
      }
      rms = std::sqrt(rms / double(shape.vocab));
      std::printf("     head batched n=%d: %.3f ms (n=1 %.3f); row %d against nvfp4_gemv max_abs %.3e = "
                  "%.3e of rms\n",
                  n, ms_of[n], ms_of[1], n - 1, worst, rms > 0 ? worst / rms : 0.0);
      if (rms > 0 && worst / rms > 2e-3) ok &= fail("the batched head disagrees with nvfp4_gemv");
    }

    // A block of 16 needs two n = 8 passes at this tree's BATCH_MAX; a block of 8 needs one.
    const double batched8 = dfl::BATCH_MAX >= 8 ? ms_of[8] : ms_of[dfl::BATCH_MAX] + 0.0;
    const double batched16 = dfl::BATCH_MAX >= 16 ? ms_of[16] : 2.0 * batched8;
    std::printf("%s a batched head pass: n=8 costs %.3f ms against %.3f ms of eight nvfp4_gemv calls (-%.0f%%); "
                "a block of 16 costs %.3f ms as two n=8 passes against %.3f ms (-%.0f%%); measured n=1..%d\n",
                "PASS", batched8, seq, 100.0 * (1.0 - batched8 / seq), batched16, 2.0 * seq,
                100.0 * (1.0 - batched16 / (2.0 * seq)), dfl::BATCH_MAX);
  }

  cudaFree(d_taps);
  return ok;
}

}  // namespace

int main() {
  if (!have_matching_gpu()) {
    std::printf("skip: needs sm_120\n");
    return 0;
  }
  bool ok = true;

  // Small but shaped like the checkpoint: six layers, five sliding (window 8) and one full, 4 query / 2 KV heads
  // of head_dim 16, dense MLP 96, eight taps, block 16, vocab 96.
  const qwen::DFlashShape small{64, 6, 4, 2, 16, 96, 8, 16, 8, 96};
  constexpr int kMaxPos = 64;

  TempDir tmp;
  const fs::path good = tmp.path() / "good";
  write_checkpoint(good, small, 11, {});
  Trunk trunk = make_trunk(small, 22);

  // ---- the published inventory, by arithmetic only -------------------------------------------------------
  {
    const std::vector<TensorSpec> real = inventory(qwen::kOrnithDFlashShape);
    const std::uint64_t bytes = qwen::DFlashDrafter::weights_bytes(qwen::kOrnithDFlashShape);
    const bool fixed = real.size() == 69 && bytes == 771812352ull;
    std::printf("%s the Ornith shape fixes 69 tensors totalling %llu bytes (the published header says 771812352)\n",
                fixed ? "PASS" : "FAIL", static_cast<unsigned long long>(bytes));
    ok &= fixed;
  }

  // ---- 1. the loader -------------------------------------------------------------------------------------
  {
    qwen::DFlashDrafter drafter;
    std::string error;
    std::size_t free_before = 0, total_mem = 0, free_after = 0;
    OBLINFER_TEST_CUDA(cudaMemGetInfo(&free_before, &total_mem));
    if (!drafter.init(good, trunk.view, small, kMaxPos, 0, &error)) {
      fail("init: " + error);
      free_trunk(&trunk);
      return 1;
    }
    OBLINFER_TEST_CUDA(cudaMemGetInfo(&free_after, &total_mem));
    oblinfer::SafetensorsModel model(good);
    const std::vector<TensorSpec> want = inventory(small);
    bool loaded = drafter.tensors().size() == want.size();
    if (!loaded) {
      fail(std::to_string(drafter.tensors().size()) + " tensors loaded, the header has " +
           std::to_string(want.size()));
    }
    std::uint64_t bytes = 0, next_offset = 0;
    std::vector<std::byte> file_bytes(64), device_bytes(64);
    const auto* base = static_cast<const std::byte*>(drafter.weights());
    for (std::size_t i = 0; loaded && i < want.size(); ++i) {
      const qwen::DFlashTensor& t = drafter.tensors()[i];
      const oblinfer::SafetensorsRef ref = model.find(t.name);
      if (t.name != want[i].name || t.shape != want[i].shape || !ref || ref->bytes != t.bytes ||
          t.offset != next_offset) {
        fail("tensor " + t.name + ": name, shape, size or 256-byte offset does not match the header");
        loaded = false;
        break;
      }
      bytes += t.bytes;
      next_offset = (next_offset + t.bytes + 255) / 256 * 256;
      const std::uint64_t window = std::min<std::uint64_t>(t.bytes, 64);
      const std::uint64_t samples[3] = {0, (t.bytes / 2) & ~std::uint64_t(63),
                                        (t.bytes - window) & ~std::uint64_t(63)};
      for (std::uint64_t at : samples) {
        ref.file->read_range(ref->offset + at, window, file_bytes.data());
        OBLINFER_TEST_CUDA(cudaMemcpy(device_bytes.data(), base + t.offset + at, window, cudaMemcpyDeviceToHost));
        if (std::memcmp(file_bytes.data(), device_bytes.data(), window) != 0) {
          fail(t.name + ": the bytes at " + std::to_string(at) + " differ from the file");
          loaded = false;
          break;
        }
      }
    }
    if (loaded) {
      std::printf("PASS load: %zu tensors, shapes, 256-byte offsets and 3x64-byte samples against the header, "
                  "%llu bytes\n",
                  drafter.tensors().size(), static_cast<unsigned long long>(bytes));
    }
    ok &= loaded;

    // The allocation the formulas predict, against what cudaMemGetInfo loses across this first init (no module
    // has been released yet, so nothing was waiting in the driver's free list to be reused). The driver hands out
    // device memory in 2 MB chunks, so the measured number is an upper bound of the module's own footprint.
    {
      const double measured = double(free_before - free_after);
      const double formula = double(drafter.total_bytes());
      const bool close = measured <= formula + 4e6;
      std::printf("%s footprint of the small shape: formula %.4f MB, cudaMemGetInfo lost %.4f MB (2 MB chunk "
                  "granularity)\n",
                  close ? "PASS" : "FAIL", formula / 1e6, measured / 1e6);
      ok &= close;
    }

    const bool sizes = drafter.weight_bytes() == qwen::DFlashDrafter::weights_bytes(small) &&
                       drafter.cache_bytes() == qwen::DFlashDrafter::cache_bytes(small, kMaxPos) &&
                       drafter.scratch_bytes() == qwen::DFlashDrafter::scratch_bytes(small) &&
                       drafter.total_bytes() ==
                           drafter.weight_bytes() + drafter.cache_bytes() + drafter.scratch_bytes();
    std::printf("%s footprint of the small shape: weights %llu B, cache %llu B (5 sliding x %d rows + 1 full x "
                "%d rows), scratch %llu B, total %llu B\n",
                sizes ? "PASS" : "FAIL", static_cast<unsigned long long>(drafter.weight_bytes()),
                static_cast<unsigned long long>(drafter.cache_bytes()), small.cache_rows(kMaxPos), kMaxPos,
                static_cast<unsigned long long>(drafter.scratch_bytes()),
                static_cast<unsigned long long>(drafter.total_bytes()));
    ok &= sizes;

    const bool samples = drafter.verify_samples(good, &error);
    std::printf("%s verify_samples on the clean checkpoint: %s\n", samples ? "PASS" : "FAIL",
                samples ? "all 69 tensors agree" : error.c_str());
    ok &= samples;

    // ---- 1b. the refusals --------------------------------------------------------------------------------
    auto refused = [&](const fs::path& dir, const qwen::DFlashShape& shape, int max_pos,
                       const qwen::DFlashTrunkHead& head, const char* needle, const char* what) {
      qwen::DFlashDrafter d;
      std::string why;
      const bool started = d.init(dir, head, shape, max_pos, 0, &why);
      const bool good_refusal = !started && why.find(needle) != std::string::npos && d.weights() == nullptr &&
                                d.max_pos() == 0;
      std::printf("%s %s: \"%s\"\n", good_refusal ? "PASS" : "FAIL", what, why.c_str());
      return good_refusal;
    };

    const fs::path empty = tmp.path() / "empty";
    fs::create_directories(empty);
    ok &= refused(empty, small, kMaxPos, trunk.view, "neither model.safetensors.index.json nor model.safetensors",
                  "a directory without a checkpoint is refused");

    const fs::path missing = tmp.path() / "missing";
    SynthOptions drop;
    drop.drop = "layers.2.mlp.down_proj.weight";
    write_checkpoint(missing, small, 12, drop);
    ok &= refused(missing, small, kMaxPos, trunk.view, "missing tensor: layers.2.mlp.down_proj.weight",
                  "a checkpoint without one tensor is refused");

    const fs::path f16 = tmp.path() / "f16";
    SynthOptions half;
    half.as_f16 = "layers.0.self_attn.q_proj.weight";
    write_checkpoint(f16, small, 13, half);
    ok &= refused(f16, small, kMaxPos, trunk.view, "is F16, the DFlash drafter is BF16",
                  "a tensor that is not BF16 is refused");

    const fs::path wrong_dir = tmp.path() / "shape";
    SynthOptions wrong;
    wrong.wrong_shape = "fc.weight";
    wrong.wrong_dim = 448;
    write_checkpoint(wrong_dir, small, 14, wrong);
    ok &= refused(wrong_dir, small, kMaxPos, trunk.view, "has shape [64,448], expected [64,512]",
                  "a tensor of the wrong shape is refused");

    qwen::DFlashTrunkHead nothing;
    ok &= refused(good, small, kMaxPos, nothing, "the trunk's embedding table and lm_head are required",
                  "an absent trunk head is refused");
    ok &= refused(good, small, 4, trunk.view, "max_pos must hold at least one block",
                  "a cache shorter than one block is refused");
  }

  // ---- 1c. a corrupted file is caught by the sample check -------------------------------------------------
  {
    const fs::path corrupt = tmp.path() / "corrupt";
    write_checkpoint(corrupt, small, 15, {});
    qwen::DFlashDrafter drafter;
    std::string error;
    if (!drafter.init(corrupt, trunk.view, small, kMaxPos, 0, &error)) {
      ok &= fail("corrupt-case init: " + error);
    } else {
      oblinfer::SafetensorsModel model(corrupt);
      const oblinfer::SafetensorsRef ref = model.at("layers.0.self_attn.q_proj.weight");
      const std::uint64_t at = ref->offset + ((ref->bytes / 2) & ~std::uint64_t(63));
      std::fstream file(corrupt / "model.safetensors", std::ios::in | std::ios::out | std::ios::binary);
      const std::uint64_t junk = 0x9e3779b97f4a7c15ull;
      file.seekp(std::streamoff(at));
      file.write(reinterpret_cast<const char*>(&junk), 8);
      file.close();
      std::string why;
      const bool caught = !drafter.verify_samples(corrupt, &why) &&
                          why.find("differ from the file after upload") != std::string::npos;
      std::printf("%s eight corrupted file bytes are caught by the sample check: \"%s\"\n",
                  caught ? "PASS" : "FAIL", why.c_str());
      ok &= caught;
    }
  }

  // ---- 2. the attention kernel on its own -----------------------------------------------------------------
  ok &= attention_hand_case();

  // ---- 2b. the block mask, written out ------------------------------------------------------------------
  {
    const bool full[4][10] = {
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
    };
    const bool w8[4][10] = {
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {0, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
    };
    const bool w4[4][10] = {
        {0, 0, 0, 1, 1, 1, 1, 1, 1, 1},
        {0, 0, 0, 0, 1, 1, 1, 1, 1, 1},
        {0, 0, 0, 0, 0, 1, 1, 1, 1, 1},
        {0, 0, 0, 0, 0, 0, 1, 1, 1, 1},
    };
    // window 1 keeps the key strictly closer than one position, i.e. no context key at all: the query itself is
    // never in the context half of the key sequence.
    const bool w1[4][10] = {
        {0, 0, 0, 0, 0, 0, 1, 1, 1, 1},
        {0, 0, 0, 0, 0, 0, 1, 1, 1, 1},
        {0, 0, 0, 0, 0, 0, 1, 1, 1, 1},
        {0, 0, 0, 0, 0, 0, 1, 1, 1, 1},
    };
    ok &= mask_matrix_case(0, full);
    ok &= mask_matrix_case(8, w8);
    ok &= mask_matrix_case(4, w4);
    ok &= mask_matrix_case(1, w1);
    bool no_ctx = true;
    for (int q = 0; q < 16; ++q) {
      for (int k = 0; k < 16; ++k) no_ctx &= dfl::dflash_key_visible(q, k, 0, 8);
    }
    std::printf("%s an empty context leaves the whole 16x16 block visible\n", no_ctx ? "PASS" : "FAIL");
    ok &= no_ctx;
  }

  // ---- 3. four calls against the FP64 reference ----------------------------------------------------------
  // The cache fills positions 0..38 in order: the window-8 sliding layers wrap their ring several times, call C
  // puts five context rows below the block so the window starts to bite, and call D keeps only one.
  auto make_tokens = [&](int block_len, std::uint64_t seed) {
    Rng rng(seed);
    std::vector<int> tokens(static_cast<std::size_t>(block_len));
    for (int& t : tokens) t = int(rng.next() % std::uint64_t(small.vocab));
    for (int j = 1; j < block_len; ++j) {
      if ((std::size_t(j) + seed) % 3 != 0) tokens[std::size_t(j)] = qwen::kDFlashMaskToken % small.vocab;
    }
    return tokens;
  };
  {
    qwen::DFlashDrafter drafter;
    std::string error;
    if (!drafter.init(good, trunk.view, small, kMaxPos, 0, &error)) {
      fail("forward init: " + error);
      free_trunk(&trunk);
      return 1;
    }
    Reference reference(good, small, trunk.embed.data(), trunk.head_w, trunk.head_scales, trunk.head_scale);
    reference.prepare(kMaxPos);

    const ForwardCase cases[] = {{"A fresh cache", 0, 2, 16, make_tokens(16, 1000)},
                                 {"B 16 accepted", 2, 16, 16, make_tokens(16, 1001)},
                                 {"C five below", 18, 5, 16, make_tokens(16, 1002)},
                                 {"D one below", 23, 1, 16, make_tokens(16, 1003)}};
    for (std::size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
      ok &= run_case(drafter, reference, small, cases[i], 1000 + i);
    }
  }

  // ---- 3b. the window is live: the same calls at window 64 give different logits -------------------------
  {
    qwen::DFlashShape wide = small;
    wide.window = kMaxPos;  // every context row stays inside the window for this many positions
    const fs::path dir = tmp.path() / "wide";
    write_checkpoint(dir, wide, 11, {});
    qwen::DFlashDrafter drafter;
    std::string error;
    if (!drafter.init(dir, trunk.view, wide, kMaxPos, 0, &error)) {
      ok &= fail("window-64 init: " + error);
    } else {
      Reference reference(dir, wide, trunk.embed.data(), trunk.head_w, trunk.head_scales, trunk.head_scale);
      reference.prepare(kMaxPos);
      qwen::DFlashDrafter narrow_drafter;
      std::unique_ptr<Reference> narrow_ref;
      if (!narrow_drafter.init(good, trunk.view, small, kMaxPos, 0, &error)) {
        ok &= fail("window-8 re-init: " + error);
      } else {
        narrow_ref = std::make_unique<Reference>(good, small, trunk.embed.data(), trunk.head_w, trunk.head_scales,
                                                 trunk.head_scale);
        narrow_ref->prepare(kMaxPos);
      }
      const ForwardCase wide_cases[] = {{"wide A", 0, 2, 16, make_tokens(16, 1000)},
                                        {"wide B", 2, 16, 16, make_tokens(16, 1001)},
                                        {"wide C", 18, 5, 16, make_tokens(16, 1002)},
                                        {"wide D", 23, 1, 16, make_tokens(16, 1003)}};
      for (std::size_t i = 0; i < sizeof(wide_cases) / sizeof(wide_cases[0]); ++i) {
        ok &= run_case(drafter, reference, wide, wide_cases[i], 1000 + i);
        if (narrow_ref) {
          ForwardCase narrow_case = wide_cases[i];
          narrow_case.tag = "narrow";
          ok &= run_case(narrow_drafter, *narrow_ref, small, narrow_case, 1000 + i);
        }
      }
      if (narrow_ref) {
        // Call D: the two windows differ, so the sliding mask is not a no-op.
        std::vector<float> got_wide(static_cast<std::size_t>(16) * wide.vocab);
        std::vector<float> got_narrow(static_cast<std::size_t>(16) * small.vocab);
        OBLINFER_TEST_CUDA(cudaMemcpy(got_wide.data(), drafter.logits(), got_wide.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost));
        OBLINFER_TEST_CUDA(cudaMemcpy(got_narrow.data(), narrow_drafter.logits(), got_narrow.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost));
        double worst = 0.0, rms = 0.0;
        for (std::size_t i = 0; i < got_wide.size(); ++i) {
          worst = std::max(worst, std::fabs(double(got_wide[i]) - double(got_narrow[i])));
          rms += double(got_wide[i]) * double(got_wide[i]);
        }
        rms = std::sqrt(rms / double(got_wide.size()));
        const bool live = rms > 0.0 && worst / rms > 1e-3;
        std::printf("%s the sliding window changes the draft: window 64 against window 8 at call D, max_abs %.3e "
                    "= %.3e of rms\n",
                    live ? "PASS" : "FAIL", worst, rms > 0.0 ? worst / rms : 0.0);
        ok &= live;
      }
    }
  }

  // ---- 4. the other shapes a caller uses -----------------------------------------------------------------
  {
    qwen::DFlashDrafter drafter;
    std::string error;
    if (!drafter.init(good, trunk.view, small, kMaxPos, 0, &error)) {
      ok &= fail("empty-context init: " + error);
    } else {
      Reference reference(good, small, trunk.embed.data(), trunk.head_w, trunk.head_scales, trunk.head_scale);
      reference.prepare(kMaxPos);
      Rng rng(303);
      std::vector<int> tokens(16);
      for (int& t : tokens) t = int(rng.next() % std::uint64_t(small.vocab));
      const ForwardCase empty_context{"empty context", 0, 0, 16, tokens};
      ok &= run_case(drafter, reference, small, empty_context, 2001);

      std::vector<int> short_tokens(5);
      for (int& t : short_tokens) t = int(rng.next() % std::uint64_t(small.vocab));
      const ForwardCase short_block{"short block", 0, 2, 5, short_tokens};
      ok &= run_case(drafter, reference, small, short_block, 2002);
    }
  }

  // ---- 5. the footprint at 262144 ------------------------------------------------------------------------
  {
    const qwen::DFlashShape real = qwen::kOrnithDFlashShape;
    const std::uint64_t weights = qwen::DFlashDrafter::weights_bytes(real);
    const std::uint64_t cache = qwen::DFlashDrafter::cache_bytes(real, qwen::MAX_POS);
    const std::uint64_t scratch = qwen::DFlashDrafter::scratch_bytes(real);
    const double row_bytes = double(real.kv_dim()) * 2 * 2;  // K and V, BF16
    std::printf("     Ornith DFlash at 262144 positions: weights %.4f GB, KV %.4f GB (5 sliding layers x %d rows "
                "+ 1 full layer x 262144 rows at %.0f B/row), scratch %.4f GB, total %.4f GB\n",
                double(weights) / 1e9, double(cache) / 1e9, real.cache_rows(qwen::MAX_POS), row_bytes,
                double(scratch) / 1e9, double(weights + cache + scratch) / 1e9);
    const bool fits = weights + cache + scratch < (std::uint64_t(4) << 30);
    std::printf("%s the drafter leaves %.2f GB of the two 16 GB cards' 32 GB for the trunk when both are resident\n",
                fits ? "PASS" : "FAIL", 32.0 - double(weights + cache + scratch) / 1e9);
    ok &= fits;

  }

  // ---- the real checkpoint, when it is on this machine ---------------------------------------------------
  {
    const char* dflash = std::getenv("QWEN35MOE_DFLASH_SNAPSHOT");
    const fs::path real_dir = dflash && *dflash ? fs::path(dflash) : fs::path();
    if (real_dir.empty() || !fs::exists(real_dir / "model.safetensors")) {
      std::printf("     skip: no Ornith DFlash checkpoint (%s); the synthetic cases above stand alone\n",
                  real_dir.empty() ? "QWEN35MOE_DFLASH_SNAPSHOT is not set"
                                   : "QWEN35MOE_DFLASH_SNAPSHOT holds no model.safetensors");
    } else {
      try {
        ok &= real_inventory_case(real_dir);
        ok &= real_norm_case(real_dir);
        const char* trunk_env = std::getenv("QWEN35MOE_SNAPSHOT");
        const fs::path trunk_dir = trunk_env && *trunk_env ? fs::path(trunk_env) : fs::path();
        if (trunk_dir.empty() || !fs::exists(trunk_dir / "model.safetensors.index.json")) {
          std::printf("     skip the real forward and cost cases: QWEN35MOE_SNAPSHOT is not a trunk checkpoint\n");
        } else {
          print_trunk_norm(trunk_dir);
          Trunk real_trunk = load_real_trunk(trunk_dir);
          ok &= real_forward_case(real_dir, qwen::kOrnithDFlashShape, real_trunk);
          ok &= real_cost_case(real_dir, qwen::kOrnithDFlashShape, real_trunk);
          free_trunk(&real_trunk);
        }
      } catch (const std::exception& e) {
        ok &= fail(std::string("real checkpoint: ") + e.what());
      }
    }
  }

  free_trunk(&trunk);
  if (ok) std::printf("ALL PASS\n");
  return ok ? 0 : 1;
}
