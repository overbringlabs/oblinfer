// Nemotron-H Lightning MTP draft head against an independent FP64 host reference of the same
// attention + MoE block. Uses real weights; no synthetic stand-ins for the MTP path.
#include "arch/nemotron_h/model/config.h"
#include "arch/nemotron_h/model/mtp.h"
#include "arch/nemotron_h/model/tensor_names.h"
#include "core/fixture.h"
#include "core/safetensors.h"
#include "kernels/quant/gemv.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::arch::nemotron_h;
using oblinfer::test::TempDir;
using oblinfer::test::write_safetensors;
namespace fs = std::filesystem;
namespace quant = oblinfer::kernels::quant;

namespace {

constexpr int kHidden = Shape30::HIDDEN;
constexpr int kHeads = Shape30::HEADS;
constexpr int kKvHeads = KV_HEADS;
constexpr int kHeadDim = HEAD_DIM;
constexpr int kQDIM = Shape30::Q_DIM;
constexpr int kKvDim = Shape30::KV_DIM;
constexpr int kExperts = Shape30::EXPERTS;
constexpr int kTopK = Shape30::TOP_K;
constexpr int kInter = Shape30::MOE_INTER;
constexpr int kSharedInter = Shape30::SHARED_INTER;
constexpr int kPos = 1024;
constexpr int kToken = 1;

bool ok = true;

void expect(bool c, const std::string& what) {
  if (!c) {
    std::printf("FAIL %s\n", what.c_str());
    ok = false;
  }
}

std::vector<std::uint8_t> read_tensor(const SafetensorsModel& model, const std::string& name) {
  const std::vector<std::byte> raw = model.read(name);
  std::vector<std::uint8_t> out(raw.size());
  if (!raw.empty()) std::memcpy(out.data(), raw.data(), raw.size());
  return out;
}

std::vector<std::uint8_t> read_range(const SafetensorsRef& ref, std::uint64_t offset, std::uint64_t bytes) {
  std::vector<std::uint8_t> out(static_cast<std::size_t>(bytes));
  if (bytes != 0) ref.file->read_range(ref->offset + offset, bytes, out.data());
  return out;
}

double bf16_at(const std::uint8_t* p) {
  const std::uint32_t bits = (static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8)) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return static_cast<double>(f);
}

float read_f32_scalar(const SafetensorsModel& model, const std::string& name) {
  const std::vector<std::uint8_t> raw = read_tensor(model, name);
  float f = 0.0f;
  if (raw.size() >= sizeof(f)) std::memcpy(&f, raw.data(), sizeof(f));
  return f;
}

std::vector<double> read_f32(const SafetensorsModel& model, const std::string& name, int count) {
  const std::vector<std::uint8_t> raw = read_tensor(model, name);
  std::vector<double> out(static_cast<std::size_t>(count), 0.0);
  for (int i = 0; i < count; ++i) {
    float f = 0.0f;
    std::memcpy(&f, raw.data() + static_cast<std::size_t>(i) * sizeof(f), sizeof(f));
    out[static_cast<std::size_t>(i)] = static_cast<double>(f);
  }
  return out;
}

std::vector<double> gemv_ref(const std::vector<std::uint8_t>& w, int rows, int cols,
                             const std::vector<double>& x) {
  std::vector<double> y(static_cast<std::size_t>(rows), 0.0);
  for (int r = 0; r < rows; ++r) {
    const std::uint8_t* row = w.data() + static_cast<std::size_t>(r) * cols * 2;
    double acc = 0.0;
    for (int c = 0; c < cols; ++c) acc += bf16_at(row + c * 2) * x[static_cast<std::size_t>(c)];
    y[static_cast<std::size_t>(r)] = acc;
  }
  return y;
}

std::vector<double> rms_ref(const std::vector<double>& x, const std::vector<std::uint8_t>& w, float eps) {
  double sum = 0.0;
  for (double v : x) sum += v * v;
  const double inv = 1.0 / std::sqrt(sum / static_cast<double>(x.size()) + eps);
  std::vector<double> out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inv * bf16_at(w.data() + i * 2);
  return out;
}

std::vector<double> ln_ref(const std::vector<double>& x, const std::vector<std::uint8_t>& w, float eps) {
  double mean = 0.0;
  for (double v : x) mean += v;
  mean /= static_cast<double>(x.size());
  double var = 0.0;
  for (double v : x) var += (v - mean) * (v - mean);
  var /= static_cast<double>(x.size());
  const double inv = 1.0 / std::sqrt(var + eps);
  std::vector<double> out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    out[i] = (x[i] - mean) * inv * bf16_at(w.data() + i * 2);
  return out;
}

// Same E4M3-FN encoding as the device KV store, scale fixed at 1.0 (MTP has no K/V scale tensors).
std::uint8_t fp8_encode(float value) {
  if (value == 0.0f) return 0;
  const bool sign = std::signbit(value);
  const float a = std::fabs(value);
  int exp = static_cast<int>(std::floor(std::log2(a))) + 7;
  if (exp < 1) {
    const int m = static_cast<int>(std::rint(a * 512.0f));
    return static_cast<std::uint8_t>((sign ? 0x80 : 0) | (m < 8 ? m : 7));
  }
  int m = static_cast<int>(std::rint(std::ldexp(a, 7 - exp) * 8.0f)) - 8;
  if (m >= 8) {
    ++exp;
    m = 0;
  }
  if (exp > 14) return static_cast<std::uint8_t>((sign ? 0x80 : 0) | 0x7E);
  return static_cast<std::uint8_t>((sign ? 0x80 : 0) | (exp << 3) | std::max(m, 0));
}

std::vector<double> attention_ref(const std::vector<double>& q, const std::vector<double>& k,
                                  const std::vector<double>& v, int pos) {
  std::vector<std::uint8_t> kc(static_cast<std::size_t>(kKvDim));
  std::vector<std::uint8_t> vc(static_cast<std::size_t>(kKvDim));
  for (int i = 0; i < kKvDim; ++i) {
    kc[static_cast<std::size_t>(i)] = fp8_encode(static_cast<float>(k[static_cast<std::size_t>(i)]));
    vc[static_cast<std::size_t>(i)] = fp8_encode(static_cast<float>(v[static_cast<std::size_t>(i)]));
  }
  std::vector<double> out(static_cast<std::size_t>(kQDIM), 0.0);
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
  for (int h = 0; h < kHeads; ++h) {
    const int kvh = h / (kHeads / kKvHeads);
    double logit = 0.0;
    for (int d = 0; d < kHeadDim; ++d)
      logit += q[static_cast<std::size_t>(h * kHeadDim + d)] *
               quant::fp8_e4m3_to_float(kc[static_cast<std::size_t>(kvh * kHeadDim + d)]) * scale;
    const double m = std::max(0.0, logit);
    const double past = static_cast<double>(pos) * std::exp(-m);
    const double cur = std::exp(logit - m);
    const double denom = past + cur;
    for (int d = 0; d < kHeadDim; ++d)
      out[static_cast<std::size_t>(h * kHeadDim + d)] =
          (cur / denom) * quant::fp8_e4m3_to_float(vc[static_cast<std::size_t>(kvh * kHeadDim + d)]);
  }
  return out;
}

struct RouterRef {
  std::array<int, kTopK> ids{};
  std::array<double, kTopK> weights{};
};

RouterRef route_ref(const std::vector<double>& gate, const std::vector<double>& bias,
                    const std::vector<double>& x) {
  RouterRef r;
  std::vector<double> score(static_cast<std::size_t>(kExperts)), biased(static_cast<std::size_t>(kExperts));
  for (int e = 0; e < kExperts; ++e) {
    double sum = 0.0;
    const std::size_t base = static_cast<std::size_t>(e) * kHidden;
    for (int i = 0; i < kHidden; ++i) sum += gate[base + static_cast<std::size_t>(i)] * x[static_cast<std::size_t>(i)];
    score[static_cast<std::size_t>(e)] = 1.0 / (1.0 + std::exp(-sum));
    biased[static_cast<std::size_t>(e)] = score[static_cast<std::size_t>(e)] + bias[static_cast<std::size_t>(e)];
  }
  std::vector<bool> used(static_cast<std::size_t>(kExperts), false);
  for (int k = 0; k < kTopK; ++k) {
    int best = -1;
    for (int e = 0; e < kExperts; ++e) {
      if (used[static_cast<std::size_t>(e)]) continue;
      if (best < 0 || biased[static_cast<std::size_t>(e)] > biased[static_cast<std::size_t>(best)]) best = e;
    }
    used[static_cast<std::size_t>(best)] = true;
    r.ids[static_cast<std::size_t>(k)] = best;
    r.weights[static_cast<std::size_t>(k)] = score[static_cast<std::size_t>(best)];
  }
  double sum = 0.0;
  for (double w : r.weights) sum += w;
  for (double& w : r.weights) w /= sum;
  return r;
}

std::vector<double> relu2(const std::vector<double>& x) {
  std::vector<double> out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) out[i] = x[i] > 0.0 ? x[i] * x[i] : 0.0;
  return out;
}

std::vector<double> expert_ref(const std::vector<std::uint8_t>& up, int inter,
                               const std::vector<std::uint8_t>& down, const std::vector<double>& x) {
  const auto act = relu2(gemv_ref(up, inter, kHidden, x));
  return gemv_ref(down, kHidden, inter, act);
}

int head_argmax_ref(const SafetensorsModel& model, const std::vector<double>& h) {
  const SafetensorsRef wref = model.at("lm_head.weight");
  const SafetensorsRef sref = model.at("lm_head.weight_scale");
  const std::vector<std::uint8_t> w = read_tensor(model, "lm_head.weight");
  const std::vector<std::uint8_t> s = read_tensor(model, "lm_head.weight_scale");
  const float tensor_scale = read_f32_scalar(model, "lm_head.weight_scale_2");
  const int cols = static_cast<int>(h.size());
  const int packed_cols = cols / 2;
  const int scale_cols = cols / 16;
  int best = -1, second = -1;
  double best_val = -1e300, second_val = -1e300;
  for (int row = 0; row < VOCAB; ++row) {
    const std::uint8_t* wr = w.data() + static_cast<std::size_t>(row) * packed_cols;
    const std::uint8_t* sr = s.data() + static_cast<std::size_t>(row) * scale_cols;
    double acc = 0.0;
    for (int c = 0; c < cols; ++c) {
      const std::uint8_t byte = wr[c / 2];
      const std::uint8_t code = (c & 1) ? byte >> 4 : byte & 0xF;
      acc += quant::e2m1_to_float(code) * quant::fp8_e4m3_to_float(sr[c / 16]) * h[static_cast<std::size_t>(c)];
    }
    const double val = acc * tensor_scale;
    if (val > best_val) {
      second = best;
      second_val = best_val;
      best = row;
      best_val = val;
    } else if (val > second_val) {
      second = row;
      second_val = val;
    }
  }
  std::printf("oracle argmax=%d value=%.6f gap=%.6f (second=%d)\n", best, best_val, best_val - second_val, second);
  (void)wref;
  (void)sref;
  return best;
}

int reference_token(const fs::path& dir, int token, int pos) {
  const SafetensorsModel model(dir);
  const auto hnorm_w = read_tensor(model, "mtp.layers.0.hnorm.weight");
  const auto enorm_w = read_tensor(model, "mtp.layers.0.enorm.weight");
  const auto eh_w = read_tensor(model, "mtp.layers.0.eh_proj.weight");
  const auto attn_norm_w = read_tensor(model, "mtp.layers.0.norm.weight");
  const auto q_w = read_tensor(model, "mtp.layers.0.mixer.q_proj.weight");
  const auto k_w = read_tensor(model, "mtp.layers.0.mixer.k_proj.weight");
  const auto v_w = read_tensor(model, "mtp.layers.0.mixer.v_proj.weight");
  const auto o_w = read_tensor(model, "mtp.layers.0.mixer.o_proj.weight");
  const auto ffn_norm_w = read_tensor(model, "mtp.layers.1.norm.weight");
  const auto gate_w = read_tensor(model, "mtp.layers.1.mixer.gate.weight");
  const auto bias = read_f32(model, "mtp.layers.1.mixer.gate.e_score_correction_bias", kExperts);
  const auto final_norm_w = read_tensor(model, "mtp.layers.1.final_layernorm.weight");

  const SafetensorsRef embed = model.at("backbone.embeddings.weight");
  const auto token_bytes = read_range(embed, static_cast<std::uint64_t>(token) * kHidden * 2, kHidden * 2);
  std::vector<double> e(static_cast<std::size_t>(kHidden));
  for (int i = 0; i < kHidden; ++i) e[static_cast<std::size_t>(i)] = bf16_at(token_bytes.data() + i * 2);

  std::vector<double> hidden(static_cast<std::size_t>(kHidden), 0.01);  // aux[11], pre-final-norm
  const auto en = rms_ref(e, enorm_w, EPS);
  const auto hn = rms_ref(hidden, hnorm_w, EPS);
  std::vector<double> cat(static_cast<std::size_t>(2 * kHidden));
  for (int i = 0; i < kHidden; ++i) {
    cat[static_cast<std::size_t>(i)] = en[static_cast<std::size_t>(i)];
    cat[static_cast<std::size_t>(kHidden + i)] = hn[static_cast<std::size_t>(i)];
  }
  auto x = gemv_ref(eh_w, kHidden, 2 * kHidden, cat);
  const auto sa = x;
  const auto x_norm = rms_ref(x, attn_norm_w, EPS);
  const auto q = gemv_ref(q_w, kQDIM, kHidden, x_norm);
  const auto k = gemv_ref(k_w, kKvDim, kHidden, x_norm);
  const auto v = gemv_ref(v_w, kKvDim, kHidden, x_norm);
  const auto attn = attention_ref(q, k, v, pos);
  const auto o = gemv_ref(o_w, kHidden, kQDIM, attn);
  for (int i = 0; i < kHidden; ++i) x[static_cast<std::size_t>(i)] += o[static_cast<std::size_t>(i)];
  const auto ffn_residual = x;

  const auto moe_in = rms_ref(x, ffn_norm_w, EPS);
  const auto gate = read_tensor(model, "mtp.layers.1.mixer.gate.weight");
  std::vector<double> gate_f32(static_cast<std::size_t>(kExperts) * kHidden);
  for (std::size_t i = 0; i < gate_f32.size(); ++i) gate_f32[i] = bf16_at(gate.data() + i * 2);
  const RouterRef router = route_ref(gate_f32, bias, moe_in);
  std::vector<double> moe_out(static_cast<std::size_t>(kHidden), 0.0);
  for (int s = 0; s < kTopK; ++s) {
    const int eid = router.ids[static_cast<std::size_t>(s)];
    const auto up = read_tensor(model, "mtp.layers.1.mixer.experts." + std::to_string(eid) + ".up_proj.weight");
    const auto down = read_tensor(model, "mtp.layers.1.mixer.experts." + std::to_string(eid) + ".down_proj.weight");
    const auto part = expert_ref(up, kInter, down, moe_in);
    for (int i = 0; i < kHidden; ++i)
      moe_out[static_cast<std::size_t>(i)] += router.weights[static_cast<std::size_t>(s)] * part[static_cast<std::size_t>(i)];
  }
  const auto su = read_tensor(model, "mtp.layers.1.mixer.shared_experts.up_proj.weight");
  const auto sd = read_tensor(model, "mtp.layers.1.mixer.shared_experts.down_proj.weight");
  const auto shared = expert_ref(su, kSharedInter, sd, moe_in);
  for (int i = 0; i < kHidden; ++i) {
    x[static_cast<std::size_t>(i)] = ffn_residual[static_cast<std::size_t>(i)] +
                                     moe_out[static_cast<std::size_t>(i)] + shared[static_cast<std::size_t>(i)];
  }
  const auto final = ln_ref(x, final_norm_w, EPS);
  return head_argmax_ref(model, final);
}

void check_classification(const fs::path& dir) {
  const SafetensorsModel model(dir);
  int mtp = 0, skipped = 0;
  for (const std::string& name : model.names()) {
    if (!name.starts_with("mtp.")) continue;
    ++mtp;
    if (classify_tensor(name).key == TensorKey::Skip) ++skipped;
  }
  expect(mtp == 270, "all 270 MTP tensors present");
  expect(skipped == 0, "no MTP tensor classified as Skip");
}

void check_missing_eh_proj(const fs::path& dir) {
  TempDir bad;
  fs::copy_file(dir / "config.json", bad.path / "config.json");
  write_safetensors(bad.path / "model.safetensors", {{"dummy", "F32", {1}, {0, 0, 0, 0}}});
  NemotronMtp mtp;
  std::string err;
  const bool loaded = mtp.load(bad.path, &err);
  expect(!loaded, "missing eh_proj rejected");
  expect(err.find("eh_proj") != std::string::npos, "error names eh_proj: " + err);
}

void check_draft(const fs::path& dir) {
  NemotronMtp mtp;
  std::string err;
  if (!mtp.load(dir, &err)) throw std::runtime_error("load failed: " + err);

  const int n = kHidden;
  std::vector<float> zeros(static_cast<std::size_t>(n), 0.0f);
  std::vector<float> state(static_cast<std::size_t>(n), 0.01f);
  void* zero_dev = nullptr;
  void* state_dev = nullptr;
  if (cudaMalloc(&zero_dev, zeros.size() * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&state_dev, state.size() * sizeof(float)) != cudaSuccess ||
      cudaMemcpy(zero_dev, zeros.data(), zeros.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(state_dev, state.data(), state.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
    throw std::runtime_error("aux allocation failed");

  std::array<void*, 12> aux{};
  for (int i = 0; i < 12; ++i) aux[static_cast<std::size_t>(i)] = zero_dev;
  aux[11] = state_dev;  // decoder's last-layer pre-final-norm hidden state

  int32_t got = -1;
  mtp.draft(zero_dev, aux.data(), kToken, kPos, &got, nullptr);
  const int want = reference_token(dir, kToken, kPos);
  std::printf("draft=%d oracle=%d\n", got, want);
  expect(got == want, "draft token matches FP64 host reference");

  cudaFree(zero_dev);
  cudaFree(state_dev);
}

}  // namespace

int main() {
  const char* snap = std::getenv("NEMOTRON_H_SNAPSHOT");
  if (snap == nullptr) {
    std::printf("skip: NEMOTRON_H_SNAPSHOT not set\n");
    return 77;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
    std::printf("skip: need GPU\n");
    return 77;
  }
  try {
    const fs::path dir = snap;
    check_classification(dir);
    check_missing_eh_proj(dir);
    check_draft(dir);
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    ok = false;
  }
  std::printf("%s nemotron_h mtp\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
