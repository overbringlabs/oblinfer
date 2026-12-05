// Nemotron-H Lightning DFlash drafter against an independent FP64 host forward of the same six-layer
// block-diffusion graph. Uses the real NVIDIA draft checkpoint and the real target's NVFP4 lm_head.
#include "arch/nemotron_h/model/config.h"
#include "arch/nemotron_h/model/dflash.h"
#include "core/fixture.h"
#include "core/safetensors.h"
#include "kernels/quant/gemv.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::arch::nemotron_h;
using oblinfer::test::TempDir;
namespace fs = std::filesystem;
namespace quant = oblinfer::kernels::quant;
using json = nlohmann::json;

namespace {

constexpr int kHidden = 2688;
constexpr int kHeads = 32;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 128;
constexpr int kQdim = 4096;
constexpr int kKvdim = 256;
constexpr int kInter = 6144;
constexpr int kVocab = 131072;
constexpr int kLayers = 6;
constexpr int kTaps = 6;
constexpr int kDraft = 7;
constexpr int kBlock = kDraft + 1;  // anchor row + one mask row per draft token
constexpr int kPos = 1024;
constexpr int kAnchor = 1446;
constexpr int kMask = 990;
constexpr double kEps = 1e-6;
constexpr double kTheta = 10000.0;
constexpr double kFactor = 128.0;
constexpr int kOrigCtx = 8192;
constexpr double kBetaFast = 32.0;
constexpr double kBetaSlow = 1.0;
constexpr int kTapAux[6] = {0, 2, 4, 6, 8, 10};
constexpr int kTargetLayers[6] = {1, 5, 19, 29, 41, 51};
constexpr int kAuxLayers[6] = {2, 6, 20, 30, 42, 52};

bool ok = true;

void expect(bool c, const std::string& what) {
  if (!c) {
    std::printf("FAIL %s\n", what.c_str());
    ok = false;
  }
}

std::vector<std::uint8_t> raw(const SafetensorsModel& model, const std::string& name) {
  const std::vector<std::byte> bytes = model.read(name);
  std::vector<std::uint8_t> out(bytes.size());
  if (!bytes.empty()) std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}

double bf16_at(const std::uint8_t* p) {
  const std::uint32_t bits = (std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8)) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return double(f);
}

double round_bf16(double v) {
  const float f = __bfloat162float(__float2bfloat16_rn(float(v)));
  return double(f);
}

float scalar_f32(const SafetensorsModel& model, const std::string& name) {
  const auto b = raw(model, name);
  float f = 0.0f;
  if (b.size() >= sizeof(f)) std::memcpy(&f, b.data(), sizeof(f));
  return f;
}

std::vector<double> bf16_vec(const std::uint8_t* p, int n) {
  std::vector<double> out(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = bf16_at(p + std::size_t(i) * 2);
  return out;
}

std::vector<double> gemv_bf16(const std::vector<std::uint8_t>& w, int rows, int cols,
                              const std::vector<double>& x) {
  std::vector<double> y(static_cast<std::size_t>(rows), 0.0);
  for (int r = 0; r < rows; ++r) {
    const std::uint8_t* row = w.data() + std::size_t(r) * cols * 2;
    double acc = 0.0;
    for (int c = 0; c < cols; ++c) acc += bf16_at(row + c * 2) * x[static_cast<std::size_t>(c)];
    y[static_cast<std::size_t>(r)] = acc;
  }
  return y;
}

std::vector<double> gemv_nvfp4(const std::vector<std::uint8_t>& w, const std::vector<std::uint8_t>& scales,
                               float scale, int rows, int cols, const std::vector<double>& x) {
  std::vector<double> y(static_cast<std::size_t>(rows), 0.0);
  for (int r = 0; r < rows; ++r) {
    const std::uint8_t* wr = w.data() + std::size_t(r) * (cols / 2);
    const std::uint8_t* sr = scales.data() + std::size_t(r) * (cols / 16);
    double acc = 0.0;
    for (int c = 0; c < cols; ++c) {
      const std::uint8_t byte = wr[c / 2];
      const std::uint8_t code = (c & 1) ? byte >> 4 : byte & 0xF;
      acc += quant::e2m1_to_float(code) * quant::fp8_e4m3_to_float(sr[c / 16]) * x[static_cast<std::size_t>(c)];
    }
    y[static_cast<std::size_t>(r)] = acc * double(scale);
  }
  return y;
}

std::vector<double> rms(const std::vector<double>& x, const std::vector<double>& w, double eps) {
  double sum = 0.0;
  for (double v : x) sum += v * v;
  const double inv = 1.0 / std::sqrt(sum / double(x.size()) + eps);
  std::vector<double> out(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inv * w[i];
  return out;
}

double corr_dim(double beta, double base) {
  return double(kHeadDim) * std::log(double(kOrigCtx) / (beta * 2.0 * M_PI)) / (2.0 * std::log(base));
}

// GGML YaRN: low rotary pairs extrapolate, high pairs interpolate by factor 128. The magnitude scale
// cancels between cparams and the rope kernel, so cos/sin are not rescaled.
void yarn_cos_sin(int pair, int pos, double& c, double& s) {
  const double low = std::floor(corr_dim(kBetaFast, kTheta));
  const double high = std::ceil(corr_dim(kBetaSlow, kTheta));
  const double base_freq = std::pow(kTheta, -2.0 * double(pair) / double(kHeadDim));
  const double extrap = double(pos) * base_freq;
  const double ratio = std::min(1.0, std::max(0.0, (double(pair) - low) / std::max(0.001, high - low)));
  const double ramp = 1.0 - ratio;
  const double angle = extrap / kFactor * (1.0 - ramp) + extrap * ramp;
  c = std::cos(angle);
  s = std::sin(angle);
}

std::vector<double> qk_norm_rope(const std::vector<double>& x, const std::vector<double>& w, int heads, int pos) {
  std::vector<double> out(x.size());
  const int half = kHeadDim / 2;
  for (int h = 0; h < heads; ++h) {
    const std::size_t base = std::size_t(h) * kHeadDim;
    std::vector<double> head(kHeadDim);
    for (int d = 0; d < kHeadDim; ++d) head[static_cast<std::size_t>(d)] = x[base + std::size_t(d)];
    head = rms(head, w, kEps);
    for (int p = 0; p < half; ++p) {
      double c = 0.0, s = 0.0;
      yarn_cos_sin(p, pos, c, s);
      const double a = head[static_cast<std::size_t>(p)];
      const double b = head[static_cast<std::size_t>(p + half)];
      out[base + std::size_t(p)] = a * c - b * s;
      out[base + std::size_t(p + half)] = a * s + b * c;
    }
  }
  return out;
}

struct LayerRef {
  std::vector<std::uint8_t> norm, post_norm, q_norm, k_norm;
  std::vector<std::uint8_t> q, k, v, o;
  std::vector<std::uint8_t> gate_w, gate_s, up_w, up_s, down_w, down_s;
  float gate_scale = 1.0f, up_scale = 1.0f, down_scale = 1.0f;
};

struct DraftRefs {
  std::vector<std::uint8_t> embed;
  std::vector<std::uint8_t> hidden_norm, final_norm;
  std::vector<std::uint8_t> fc_w, fc_s;
  float fc_scale = 1.0f;
  std::vector<LayerRef> layers;
};

DraftRefs load_draft(const fs::path& dir) {
  const SafetensorsModel model(dir);
  DraftRefs d;
  d.embed = raw(model, "embed_tokens.weight");
  d.hidden_norm = raw(model, "hidden_norm.weight");
  d.final_norm = raw(model, "norm.weight");
  d.fc_w = raw(model, "fc.weight");
  d.fc_s = raw(model, "fc.weight_scale");
  d.fc_scale = scalar_f32(model, "fc.weight_scale_2");
  d.layers.resize(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    LayerRef& r = d.layers[static_cast<std::size_t>(l)];
    r.norm = raw(model, p + "input_layernorm.weight");
    r.post_norm = raw(model, p + "post_attention_layernorm.weight");
    r.q_norm = raw(model, p + "self_attn.q_norm.weight");
    r.k_norm = raw(model, p + "self_attn.k_norm.weight");
    r.q = raw(model, p + "self_attn.q_proj.weight");
    r.k = raw(model, p + "self_attn.k_proj.weight");
    r.v = raw(model, p + "self_attn.v_proj.weight");
    r.o = raw(model, p + "self_attn.o_proj.weight");
    r.gate_w = raw(model, p + "mlp.gate_proj.weight");
    r.gate_s = raw(model, p + "mlp.gate_proj.weight_scale");
    r.gate_scale = scalar_f32(model, p + "mlp.gate_proj.weight_scale_2");
    r.up_w = raw(model, p + "mlp.up_proj.weight");
    r.up_s = raw(model, p + "mlp.up_proj.weight_scale");
    r.up_scale = scalar_f32(model, p + "mlp.up_proj.weight_scale_2");
    r.down_w = raw(model, p + "mlp.down_proj.weight");
    r.down_s = raw(model, p + "mlp.down_proj.weight_scale");
    r.down_scale = scalar_f32(model, p + "mlp.down_proj.weight_scale_2");
  }
  return d;
}

// One context row (the target features at pos-1) plus the whole block, which is bidirectionally visible.
std::vector<double> attention(const std::vector<double>& q, const std::vector<double>& k_ctx,
                              const std::vector<double>& v_ctx, const std::vector<double>& k_block,
                              const std::vector<double>& v_block) {
  const int keys = 1 + kBlock;
  const double scale = 1.0 / std::sqrt(double(kHeadDim));
  std::vector<double> out(static_cast<std::size_t>(kBlock * kQdim), 0.0);
  for (int t = 0; t < kBlock; ++t) {
    for (int h = 0; h < kHeads; ++h) {
      const int kvh = h / (kHeads / kKvHeads);
      std::vector<double> score(static_cast<std::size_t>(keys));
      double best = -1e300;
      for (int key = 0; key < keys; ++key) {
        const double* krow = key == 0 ? k_ctx.data() + std::size_t(kvh) * kHeadDim
                                      : k_block.data() + (std::size_t(key - 1) * kKvHeads + kvh) * kHeadDim;
        double dot = 0.0;
        for (int d = 0; d < kHeadDim; ++d)
          dot += q[(std::size_t(t) * kHeads + h) * kHeadDim + d] * krow[d];
        score[static_cast<std::size_t>(key)] = dot * scale;
        best = std::max(best, score[static_cast<std::size_t>(key)]);
      }
      double denom = 0.0;
      for (double& v : score) {
        v = std::exp(v - best);
        denom += v;
      }
      for (int d = 0; d < kHeadDim; ++d) {
        double acc = score[0] / denom * v_ctx[std::size_t(kvh) * kHeadDim + d];
        for (int key = 1; key < keys; ++key)
          acc += score[static_cast<std::size_t>(key)] / denom *
                 v_block[(std::size_t(key - 1) * kKvHeads + kvh) * kHeadDim + d];
        out[(std::size_t(t) * kHeads + h) * kHeadDim + d] = acc;
      }
    }
  }
  return out;
}

int head_argmax(const fs::path& target, const std::vector<double>& h) {
  const SafetensorsModel model(target);
  const auto w = raw(model, "lm_head.weight");
  const auto s = raw(model, "lm_head.weight_scale");
  const float scale = scalar_f32(model, "lm_head.weight_scale_2");
  int best = -1;
  double best_val = -1e300, second = -1e300;
  for (int row = 0; row < kVocab; ++row) {
    const std::uint8_t* wr = w.data() + std::size_t(row) * (kHidden / 2);
    const std::uint8_t* sr = s.data() + std::size_t(row) * (kHidden / 16);
    double acc = 0.0;
    for (int c = 0; c < kHidden; ++c) {
      const std::uint8_t byte = wr[c / 2];
      const std::uint8_t code = (c & 1) ? byte >> 4 : byte & 0xF;
      acc += quant::e2m1_to_float(code) * quant::fp8_e4m3_to_float(sr[c / 16]) * h[static_cast<std::size_t>(c)];
    }
    const double val = acc * double(scale);
    if (val > best_val) {
      second = best_val;
      best_val = val;
      best = row;
    } else if (val > second) {
      second = val;
    }
  }
  std::printf("oracle gap=%.6f\n", best_val - second);
  return best;
}

std::vector<float> aux_row(int slot, int i) {
  const float v = float(0.05 * std::sin(0.031 * double(i + 1) + 0.17 * double(slot)));
  return std::vector<float>(static_cast<std::size_t>(kHidden), v);
}

std::vector<int> reference(const fs::path& draft_dir, const fs::path& target) {
  const DraftRefs d = load_draft(draft_dir);
  const std::vector<double> hidden_norm = bf16_vec(d.hidden_norm.data(), kHidden);
  const std::vector<double> final_norm = bf16_vec(d.final_norm.data(), kHidden);

  std::vector<double> taps(static_cast<std::size_t>(kTaps * kHidden));
  for (int k = 0; k < kTaps; ++k) {
    const auto a = aux_row(kTapAux[k], 0);
    std::copy(a.begin(), a.end(), taps.begin() + std::size_t(k) * kHidden);
  }
  const auto fused = rms(gemv_nvfp4(d.fc_w, d.fc_s, d.fc_scale, kHidden, kTaps * kHidden, taps), hidden_norm, kEps);

  std::vector<std::vector<double>> x(static_cast<std::size_t>(kBlock));
  for (int t = 0; t < kBlock; ++t) {
    const int id = t == 0 ? kAnchor : kMask;
    x[static_cast<std::size_t>(t)] = bf16_vec(d.embed.data() + std::size_t(id) * kHidden * 2, kHidden);
  }

  for (int l = 0; l < kLayers; ++l) {
    const LayerRef& r = d.layers[static_cast<std::size_t>(l)];
    const auto enc_k = qk_norm_rope(gemv_bf16(r.k, kKvdim, kHidden, fused), bf16_vec(r.k_norm.data(), kHeadDim),
                                    kKvHeads, kPos - 1);
    auto enc_v = gemv_bf16(r.v, kKvdim, kHidden, fused);
    std::vector<double> k_ctx(kKvdim), v_ctx(kKvdim);  // the engine's BF16 KV cache
    for (int i = 0; i < kKvdim; ++i) {
      k_ctx[static_cast<std::size_t>(i)] = round_bf16(enc_k[static_cast<std::size_t>(i)]);
      v_ctx[static_cast<std::size_t>(i)] = round_bf16(enc_v[static_cast<std::size_t>(i)]);
    }
    const auto in_norm = bf16_vec(r.norm.data(), kHidden);
    const auto post_norm = bf16_vec(r.post_norm.data(), kHidden);
    const auto qw = bf16_vec(r.q_norm.data(), kHeadDim);
    const auto kw = bf16_vec(r.k_norm.data(), kHeadDim);

    std::vector<double> k_block(static_cast<std::size_t>(kBlock * kKvdim)),
        v_block(static_cast<std::size_t>(kBlock * kKvdim)), attn_in(static_cast<std::size_t>(kBlock * kQdim));
    for (int t = 0; t < kBlock; ++t) {
      const auto nrm = rms(x[static_cast<std::size_t>(t)], in_norm, kEps);
      const auto q = qk_norm_rope(gemv_bf16(r.q, kQdim, kHidden, nrm), qw, kHeads, kPos + t);
      const auto kb = qk_norm_rope(gemv_bf16(r.k, kKvdim, kHidden, nrm), kw, kKvHeads, kPos + t);
      const auto vb = gemv_bf16(r.v, kKvdim, kHidden, nrm);
      std::copy(q.begin(), q.end(), attn_in.begin() + std::size_t(t) * kQdim);
      std::copy(kb.begin(), kb.end(), k_block.begin() + std::size_t(t) * kKvdim);
      std::copy(vb.begin(), vb.end(), v_block.begin() + std::size_t(t) * kKvdim);
    }
    const auto attn = attention(attn_in, k_ctx, v_ctx, k_block, v_block);
    for (int t = 0; t < kBlock; ++t) {
      const auto proj = gemv_bf16(r.o, kHidden, kQdim,
                                  std::vector<double>(attn.begin() + std::size_t(t) * kQdim,
                                                      attn.begin() + std::size_t(t + 1) * kQdim));
      auto& cur = x[static_cast<std::size_t>(t)];
      for (int i = 0; i < kHidden; ++i) cur[static_cast<std::size_t>(i)] += proj[static_cast<std::size_t>(i)];
      const auto nrm = rms(cur, post_norm, kEps);
      const auto gate = gemv_nvfp4(r.gate_w, r.gate_s, r.gate_scale, kInter, kHidden, nrm);
      const auto up = gemv_nvfp4(r.up_w, r.up_s, r.up_scale, kInter, kHidden, nrm);
      std::vector<double> act(static_cast<std::size_t>(kInter));
      for (int i = 0; i < kInter; ++i) {
        const double g = gate[static_cast<std::size_t>(i)];
        act[static_cast<std::size_t>(i)] = (g / (1.0 + std::exp(-g))) * up[static_cast<std::size_t>(i)];
      }
      const auto down = gemv_nvfp4(r.down_w, r.down_s, r.down_scale, kHidden, kInter, act);
      for (int i = 0; i < kHidden; ++i) cur[static_cast<std::size_t>(i)] += down[static_cast<std::size_t>(i)];
    }
  }

  std::vector<int> out(static_cast<std::size_t>(kDraft));
  for (int t = 0; t < kDraft; ++t)
    out[static_cast<std::size_t>(t)] = head_argmax(target, rms(x[static_cast<std::size_t>(t + 1)], final_norm, kEps));
  return out;
}

void check_config(const fs::path& draft_dir) {
  std::ifstream in(draft_dir / "config.json");
  if (!in) throw std::runtime_error("cannot open draft config.json");
  json j;
  in >> j;
  const auto& dc = j.at("dflash_config");
  const auto targets = dc.at("target_layer_ids").get<std::vector<int>>();
  const auto aux = j.at("eagle_aux_hidden_state_layer_ids").get<std::vector<int>>();
  expect(targets == std::vector<int>(std::begin(kTargetLayers), std::end(kTargetLayers)), "target_layer_ids from draft config");
  expect(aux == std::vector<int>(std::begin(kAuxLayers), std::end(kAuxLayers)), "eagle_aux_hidden_state_layer_ids from draft config");
  const auto& rope = j.at("rope_parameters");
  expect(rope.at("rope_type").get<std::string>() == "yarn", "rope type yarn");
  expect(std::fabs(rope.at("factor").get<double>() - kFactor) < 1e-9, "YaRN factor 128");
  expect(rope.at("original_max_position_embeddings").get<int>() == kOrigCtx, "YaRN original context 8192");
  expect(dc.at("mask_token_id").get<int>() == kMask, "mask token id 990");
}

void check_hidden_mismatch(const fs::path& target, const ResolvedConfig& cfg) {
  std::ifstream in(target / "config.json");
  json j;
  in >> j;
  j["hidden_size"] = 4096;
  TempDir bad;
  { std::ofstream out(bad.path / "config.json"); out << j; }
  NemotronDflash flash;
  std::string err;
  expect(!flash.load(bad.path, cfg, 65536, &err), "draft with hidden_size 4096 rejected");
  expect(err.find("hidden") != std::string::npos, "error names hidden mismatch: " + err);
}

void check_dspark_fixture(const fs::path& target, const fs::path& draft_dir, const ResolvedConfig& cfg) {
  std::ifstream in(draft_dir / "config.json");
  json j;
  in >> j;
  j["dspark_fixup_head_type"] = "linear";
  j["dspark_markov_rank"] = 8;
  TempDir fixture;
  { std::ofstream out(fixture.path / "config.json"); out << j; }
  for (const auto& entry : fs::directory_iterator(draft_dir)) {
    if (entry.path().extension() == ".safetensors")
      fs::create_symlink(entry.path(), fixture.path / entry.path().filename());
  }
  ResolvedConfig with_fixture = cfg;
  with_fixture.draft_dir = fixture.path;
  NemotronDflash flash;
  std::string err;
  expect(flash.load(target, with_fixture, 65536, &err), "DSpark config fields accepted: " + err);
}

void check_block(const fs::path& draft_dir, const fs::path& target, const ResolvedConfig& cfg) {
  check_config(draft_dir);
  NemotronDflash flash;
  std::string err;
  if (!flash.load(target, cfg, 65536, &err)) throw std::runtime_error("load failed: " + err);
  expect(!flash.has_dspark(), "NVIDIA DFlash repo has no DSpark fixup");

  std::array<const float*, 6> taps{};
  std::vector<void*> owned;
  for (int k = 0; k < kTaps; ++k) {
    const auto host = aux_row(kTapAux[k], 0);
    void* p = nullptr;
    if (cudaMalloc(&p, host.size() * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(p, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
      throw std::runtime_error("aux allocation failed");
    owned.push_back(p);
    taps[static_cast<std::size_t>(k)] = static_cast<const float*>(p);
  }
  flash.inject(taps.data(), 1, kPos - 1, nullptr);
  std::vector<int> got(static_cast<std::size_t>(kDraft), -1);
  flash.draft_block(kAnchor, kPos, got.data(), kDraft, nullptr);
  const auto want = reference(draft_dir, target);
  for (int t = 0; t < kDraft; ++t)
    std::printf("draft %d got=%d oracle=%d\n", t, got[static_cast<std::size_t>(t)], want[static_cast<std::size_t>(t)]);
  expect(got == want, "all seven draft rows match the FP64 host oracle");
  for (void* p : owned) cudaFree(p);
}

}  // namespace

int main() {
  const char* draft_snap = std::getenv("NEMOTRON_H_DFLASH_SNAPSHOT");
  const char* target_snap = std::getenv("NEMOTRON_H_SNAPSHOT");
  if (draft_snap == nullptr || target_snap == nullptr) {
    std::printf("skip: NEMOTRON_H_DFLASH_SNAPSHOT and NEMOTRON_H_SNAPSHOT required\n");
    return 77;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
    std::printf("skip: need GPU\n");
    return 77;
  }
  try {
    const fs::path draft_dir = draft_snap;
    const fs::path target = target_snap;
    const ResolvedConfig cfg = resolve_config(target, draft_dir);
    check_hidden_mismatch(target, cfg);
    check_dspark_fixture(target, draft_dir, cfg);
    check_block(draft_dir, target, cfg);
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    ok = false;
  }
  std::printf("%s nemotron_h dflash\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
