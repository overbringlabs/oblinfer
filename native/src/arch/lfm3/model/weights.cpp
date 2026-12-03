// GGUF -> device planes loader. See weights.h for the normalization contract. Host conversion runs
// single-threaded during load (the whole Q8 file converts in well under a second on turbo; if the
// measurement ever says otherwise, parallel pread+convert per tensor is the known next shape).

#include "model/weights.h"

#include "arch/lfm3/model/model_data.h"
#include "core/gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace oblinfer::arch::lfm3 {
namespace {

std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t(255); }

std::int64_t ne_of(const GgufTensor& t, int i) { return i < static_cast<int>(t.shape.size()) ? t.shape[i] : 1; }

struct Plan {
  const GgufTensor* gt;
  TensorKey key;
  Stored stored;
  int rows = 0;
  int cols = 0;
  std::size_t data_bytes = 0;
  std::size_t scale_bytes = 0;
  std::size_t data_off = 0;
  std::size_t scale_off = 0;
};

} // namespace

Lfm3Weights::Lfm3Weights(const std::filesystem::path& gguf) {
  const auto t0 = std::chrono::steady_clock::now();
  GgufFile f(gguf);

  // KV cross-check against the compiled constants before touching a single byte.
  const auto need = [&f](const char* meta_key, long want) {
    const long got = f.meta_int(meta_key);
    if (got != want) {
      char buf[256];
      std::snprintf(buf, sizeof(buf), "lfm3 loader: %s = %ld, pack compiled for %ld", meta_key, got, want);
      throw std::runtime_error(buf);
    }
  };
  if (!f.meta("lfm3.block_count")) throw std::runtime_error("lfm3 loader: not an lfm3 gguf (no lfm3.* keys)");
  need("lfm3.block_count", LAYERS);
  need("lfm3.embedding_length", HIDDEN);
  need("lfm3.feed_forward_length", FFN);
  need("lfm3.context_length", MAX_POS);
  // vocab: the GGUF has no lfm3.vocab_size key; VOCAB is enforced via the TokEmb shape in the
  // inventory gate below instead.
  need("lfm3.attention.head_count", HEADS);
  need("lfm3.attention.key_length", HEAD_DIM);
  need("lfm3.attention.sliding_window", SWA_WINDOW);
  {  // swa rope theta must equal the compiled constant (f32 KV value, compared as double)
    const auto* v = f.meta("lfm3.rope.freq_base_swa");
    if (!v) throw std::runtime_error("lfm3 loader: missing lfm3.rope.freq_base_swa");
    const double got = v->as_double();
    if (std::fabs(got - double(ROPE_THETA_SWA)) > 1e-3) {
      char buf[192];
      std::snprintf(buf, sizeof(buf), "lfm3 loader: freq_base_swa = %g, pack compiled for %g", got,
                    double(ROPE_THETA_SWA));
      throw std::runtime_error(buf);
    }
  }

  // inventory gate first
  std::vector<RawTensor> raw;
  raw.reserve(f.tensors().size());
  for (const auto& t : f.tensors()) {
    RawTensor r;
    r.name = t.name;
    r.ggml_type = static_cast<std::uint32_t>(t.type);
    r.rank = static_cast<int>(t.shape.size());
    for (int d = 0; d < r.rank && d < 4; ++d) r.ne[d] = t.shape[d];
    raw.push_back(r);
  }
  if (auto issues = check_inventory(raw); !issues.empty()) {
    std::string msg = "lfm3 loader: inventory rejected " + gguf.string();
    for (const auto& i : issues) msg += "\n  " + i.what;
    throw std::runtime_error(std::move(msg));
  }

  // plan the arena; .scale scalars attach to their base entry, .input_scale never loads.
  // Group placement (step 8): q|k|v|gate and gate|up members get adjacent cluster keys so their
  // planes land back-to-back (all sizes are 256-multiples -> bump allocation = zero padding gaps).
  std::vector<Plan> plans;
  std::map<long, float> scales;
  std::size_t total = 0;
  int seq = 0;
  const auto cluster_key = [](const TensorKey& ck, int ord) {
    const int l = ck.layer;
    switch (ck.role) {
      case Role::AttnQ: return 100000 + 4 * l + 0;
      case Role::AttnK: return 100000 + 4 * l + 1;
      case Role::AttnV: return 100000 + 4 * l + 2;
      case Role::AttnGate: return 100000 + 4 * l + 3;
      case Role::FfnGate: return 200000 + 2 * l + 0;
      case Role::FfnUp: return 200000 + 2 * l + 1;
      default: return 300000 + ord;
    }
  };
  std::vector<std::pair<int, Plan>> ordered;
  for (const auto& gt : f.tensors()) {
    const auto ck = *classify(gt.name);
    if (ck.role == Role::InputScale) continue;
    if (ck.role == Role::Scale) {
      float v = 0.f;
      f.read(gt, &v);
      scales.insert_or_assign(key(ck.base, ck.layer), v);
      continue;
    }
    Plan p{&gt, ck, Stored::F32};
    p.rows = static_cast<int>(ne_of(gt, 1));
    p.cols = static_cast<int>(ne_of(gt, 0));
    switch (gt.type) {
      case GgmlType::F32:
        p.stored = Stored::F32;
        p.data_bytes = std::size_t(gt.numel()) * 4;
        break;
      case GgmlType::Q8_0:
        p.stored = Stored::Q8;
        p.data_bytes = std::size_t(gt.numel());               // int8 plane
        p.scale_bytes = std::size_t(gt.numel()) / 32 * 2;     // f16 plane
        break;
      case GgmlType::NVFP4:
        p.stored = Stored::Nvfp4;
        p.data_bytes = std::size_t(gt.numel()) / 2;           // nibble plane
        p.scale_bytes = std::size_t(gt.numel()) / 16;         // e4m3 plane
        break;
      default:
        throw std::runtime_error("lfm3 loader: unsupported tensor type for " + gt.name);
    }
    ordered.emplace_back(cluster_key(ck, seq++), p);
  }
  std::stable_sort(ordered.begin(), ordered.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  for (auto& [kord, p] : ordered) plans.push_back(p);
  // Data planes first so q|k|v|gate and gate|up are contiguous (Group / next_eq).
  for (auto& p : plans) {
    p.data_off = total;
    total = align256(total + p.data_bytes);
  }
  for (auto& p : plans) {
    if (!p.scale_bytes) continue;
    p.scale_off = total;
    total = align256(total + p.scale_bytes);
  }

  if (cudaMalloc(&dev_, total) != cudaSuccess) throw std::runtime_error("lfm3 loader: cudaMalloc arena failed");
  bytes_ = total;

  // convert + upload
  std::vector<std::uint8_t> src, stage;
  auto* out = static_cast<std::uint8_t*>(dev_);
  for (const auto& p : plans) {
    const auto& gt = *p.gt;
    src.resize(static_cast<std::size_t>(gt.bytes));
    f.read(gt, src.data());
    if (p.stored == Stored::F32) {
      // cudaMemcpy, not memcpy: out points into the cudaMalloc'd arena (host writes fault without HMM)
      if (cudaMemcpy(out + p.data_off, src.data(), p.data_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        throw std::runtime_error("lfm3 loader: H2D f32 failed");
      }
      continue;
    }
    stage.assign(p.data_bytes + p.scale_bytes, 0);
    std::uint8_t* d = stage.data();
    std::uint8_t* s = stage.data() + p.data_bytes;
    if (p.stored == Stored::Q8) {
      // block_q8_0 = {f16 d; int8 qs[32]} : 34B stride, qs at +2
      const std::size_t nblk_row = std::size_t(p.cols) / 32;
      for (std::size_t r = 0; r < std::size_t(p.rows); ++r) {
        const std::uint8_t* rb = src.data() + r * nblk_row * 34;
        for (std::size_t b = 0; b < nblk_row; ++b) {
          std::memcpy(d + r * p.cols + b * 32, rb + b * 34 + 2, 32);
          std::memcpy(s + (r * nblk_row + b) * 2, rb + b * 34, 2);
        }
      }
    } else {
      // block_nvfp4 = [4 e4m3][32 nibbles] per 64 elements
      const std::size_t nb64_row = std::size_t(p.cols) / 64;
      for (std::size_t r = 0; r < std::size_t(p.rows); ++r) {
        const std::uint8_t* rb = src.data() + r * nb64_row * 36;
        for (std::size_t b = 0; b < nb64_row; ++b) {
          std::memcpy(s + r * std::size_t(p.cols) / 16 + b * 4, rb + b * 36, 4);
          std::memcpy(d + r * std::size_t(p.cols) / 2 + b * 32, rb + b * 36 + 4, 32);
        }
      }
    }
    if (cudaMemcpy(out + p.data_off, d, p.data_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      throw std::runtime_error("lfm3 loader: H2D data failed");
    }
    if (p.scale_bytes && cudaMemcpy(out + p.scale_off, s, p.scale_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      throw std::runtime_error("lfm3 loader: H2D scales failed");
    }
  }

  for (const auto& p : plans) {
    Entry e;
    e.stored = p.stored;
    e.rows = p.rows;
    e.cols = p.cols;
    e.data = out + p.data_off;
    e.scales = p.scale_bytes ? out + p.scale_off : nullptr;
    if (const auto sit = scales.find(key(p.key.role, p.key.layer)); sit != scales.end()) e.scale = sit->second;
    t_.insert_or_assign(key(p.key.role, p.key.layer), e);
  }

  // group descriptors (q8-only bundles; contiguity re-checked, not assumed)
  const auto data_bytes = [](const Entry& e) {
    switch (e.stored) {
      case Stored::F32: return std::size_t(e.rows) * e.cols * 4;
      case Stored::Q8: return std::size_t(e.rows) * e.cols;
      case Stored::Nvfp4: return std::size_t(e.rows) * e.cols / 2;
    }
    return std::size_t(0);
  };
  const auto scale_bytes = [](const Entry& e) {
    switch (e.stored) {
      case Stored::Q8: return std::size_t(e.rows) * e.cols / 32 * 2;
      case Stored::Nvfp4: return std::size_t(e.rows) * e.cols / 16;
      default: return std::size_t(0);
    }
  };
  const auto next_eq = [&](const Entry& a, const Entry& b) {
    return (const std::uint8_t*)b.data == (const std::uint8_t*)a.data + data_bytes(a) &&
           a.cols == b.cols && a.stored == b.stored &&
           (scale_bytes(a) == 0 ||
            (const std::uint8_t*)b.scales == (const std::uint8_t*)a.scales + scale_bytes(a));
  };
  qkv_.assign(LAYERS, Group{});
  gateup_.assign(LAYERS, Group{});
  for (int l = 0; l < LAYERS; ++l) {
    if (!is_attn_layer(l)) continue;
    const Entry& q = at(Role::AttnQ, l);
    const Entry& k = at(Role::AttnK, l);
    const Entry& v = at(Role::AttnV, l);
    const Entry& g = at(Role::AttnGate, l);
    if (q.stored == Stored::Q8 && next_eq(q, k) && next_eq(k, v) && next_eq(v, g)) {
      qkv_[l] = {q.data, q.scales, q.rows + k.rows + v.rows + g.rows, q.cols};
    }
  }
  for (int l = 0; l < LAYERS; ++l) {
    const Entry& gg = at(Role::FfnGate, l);
    const Entry& uu = at(Role::FfnUp, l);
    if (gg.stored == Stored::Q8 && uu.stored == Stored::Q8 && gg.cols == uu.cols && next_eq(gg, uu)) {
      gateup_[l] = {gg.data, gg.scales, gg.rows + uu.rows, gg.cols};
    }
  }

  load_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

Lfm3Weights::~Lfm3Weights() {
  if (dev_) cudaFree(dev_);
}

const Entry& Lfm3Weights::at(Role role, int layer) const {
  const auto it = t_.find(key(role, layer));
  if (it == t_.end()) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "lfm3 weights: missing %s layer %d", std::string(role_name(role)).c_str(), layer);
    throw std::runtime_error(buf);
  }
  return it->second;
}

bool Lfm3Weights::has(Role role, int layer) const { return t_.count(key(role, layer)) != 0; }

} // namespace oblinfer::arch::lfm3
