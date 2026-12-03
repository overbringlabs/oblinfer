// Real-model quality gate for Next-Tier Blackwell prefill precision modes (FP8 E4M3 dense, NVFP4 mxf4nvf4 MoE).
// Evaluates on real Inkling-2-Mini weights (dual-GPU EP64 + KV-split + dense-fp8 + kv-fp8):
//   Part A: 16 direct prefill checkpoints (positions 512, 1024, ..., 8192 in T=512 chunks)
//   Part B: 256-token teacher-forced decode after production chunked prefill (8192 tokens, chunk=3072),
//           measuring KV-cache quality written by the prefill plus DSpark tap RMS rel diff.
// Usage:
//   prefill_quality --model-dir DIR [--ablation FILE] --corpus FILE [--device 1] [--second-gpu 0]
//                   [--save REF.bin | --compare REF.bin]
#include "core/arena.h"
#include "core/device.h"
#include "oblinfer/generator.h"
#include "model/model_data.h"
#include "model/prefill.h"
#include "model/runtime.h"
#include "text/tokenizer.h"
#include <cstring>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::model;

namespace {

struct LogitStats {
  double nll = 0;
  int top1 = 0;
  float top1_val = 0;
  float top2_val = 0;
};

struct Snapshot {
  std::uint32_t vocab = 0;
  std::uint32_t n_pre = 0;
  std::uint32_t n_dec = 0;
  std::uint32_t n_taps = 0;
  std::vector<std::int32_t> pre_targets;
  std::vector<std::int32_t> dec_targets;
  std::vector<float> pre_logits;  // [n_pre, vocab]
  std::vector<float> dec_logits;  // [n_dec, vocab]
  std::vector<float> taps;        // [NUM_TAPS, HIDDEN]
};

void save_snap(const std::string& path, const Snapshot& s) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open for write: " + path);
  f.write(reinterpret_cast<const char*>(&s.vocab), 4);
  f.write(reinterpret_cast<const char*>(&s.n_pre), 4);
  f.write(reinterpret_cast<const char*>(&s.n_dec), 4);
  f.write(reinterpret_cast<const char*>(&s.n_taps), 4);
  f.write(reinterpret_cast<const char*>(s.pre_targets.data()), s.pre_targets.size() * 4);
  f.write(reinterpret_cast<const char*>(s.dec_targets.data()), s.dec_targets.size() * 4);
  f.write(reinterpret_cast<const char*>(s.pre_logits.data()), s.pre_logits.size() * 4);
  f.write(reinterpret_cast<const char*>(s.dec_logits.data()), s.dec_logits.size() * 4);
  f.write(reinterpret_cast<const char*>(s.taps.data()), s.taps.size() * 4);
}

Snapshot load_snap(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open for read: " + path);
  Snapshot s;
  f.read(reinterpret_cast<char*>(&s.vocab), 4);
  f.read(reinterpret_cast<char*>(&s.n_pre), 4);
  f.read(reinterpret_cast<char*>(&s.n_dec), 4);
  f.read(reinterpret_cast<char*>(&s.n_taps), 4);
  s.pre_targets.resize(s.n_pre);
  s.dec_targets.resize(s.n_dec);
  s.pre_logits.resize(std::size_t(s.n_pre) * s.vocab);
  s.dec_logits.resize(std::size_t(s.n_dec) * s.vocab);
  s.taps.resize(s.n_taps);
  f.read(reinterpret_cast<char*>(s.pre_targets.data()), s.pre_targets.size() * 4);
  f.read(reinterpret_cast<char*>(s.dec_targets.data()), s.dec_targets.size() * 4);
  f.read(reinterpret_cast<char*>(s.pre_logits.data()), s.pre_logits.size() * 4);
  f.read(reinterpret_cast<char*>(s.dec_logits.data()), s.dec_logits.size() * 4);
  f.read(reinterpret_cast<char*>(s.taps.data()), s.taps.size() * 4);
  return s;
}

double nll_of(const float* logits, int V, int target, int* out_top1 = nullptr, float* out_margin = nullptr) {
  double m = -1e300;
  int best = 0;
  float best2 = -1e30f;
  for (int i = 0; i < V; ++i) {
    if (logits[i] > m) {
      best2 = float(m);
      m = logits[i];
      best = i;
    } else if (logits[i] > best2) {
      best2 = logits[i];
    }
  }
  double z = 0;
  for (int i = 0; i < V; ++i) z += std::exp(double(logits[i]) - m);
  if (out_top1) *out_top1 = best;
  if (out_margin) *out_margin = float(m) - best2;
  return -(double(logits[target]) - m - std::log(z));
}

bool in_top5(const float* logits, int V, int tok) {
  const float val = logits[tok];
  int greater = 0;
  for (int i = 0; i < V; ++i) {
    if (logits[i] > val) {
      if (++greater >= 5) return false;
    }
  }
  return true;
}

double kl_row(const float* p, const float* q, int V) {
  double mp = -1e300, mq = -1e300;
  for (int i = 0; i < V; ++i) {
    if (p[i] > mp) mp = p[i];
    if (q[i] > mq) mq = q[i];
  }
  double zp = 0, zq = 0;
  for (int i = 0; i < V; ++i) {
    zp += std::exp(double(p[i]) - mp);
    zq += std::exp(double(q[i]) - mq);
  }
  const double lzp = std::log(zp), lzq = std::log(zq);
  double k = 0;
  for (int i = 0; i < V; ++i) {
    const double lp = double(p[i]) - mp - lzp;
    const double lq = double(q[i]) - mq - lzq;
    k += std::exp(lp) * (lp - lq);
  }
  return k;
}

void report_section(const char* name, int N, int V, const float* ref_l, const float* got_l,
                    const std::int32_t* targets) {
  double ref_nll = 0, got_nll = 0, sum_kl = 0, max_kl = 0, sum_flip_margin = 0;
  int top1_ok = 0, top5_ok = 0, flips = 0;
  for (int i = 0; i < N; ++i) {
    const float* r = ref_l + std::size_t(i) * V;
    const float* g = got_l + std::size_t(i) * V;
    int rt1 = 0, gt1 = 0;
    float rm = 0;
    ref_nll += nll_of(r, V, targets[i], &rt1, &rm);
    got_nll += nll_of(g, V, targets[i], &gt1, nullptr);
    const double k = kl_row(r, g, V);
    sum_kl += k;
    max_kl = std::max(max_kl, k);
    if (rt1 == gt1) {
      ++top1_ok;
    } else {
      ++flips;
      sum_flip_margin += rm;
    }
    if (in_top5(g, V, rt1)) ++top5_ok;
  }
  ref_nll /= N;
  got_nll /= N;
  const double ref_ppl = std::exp(ref_nll);
  const double got_ppl = std::exp(got_nll);
  const double dppl_pct = 100.0 * (got_ppl - ref_ppl) / ref_ppl;
  std::printf(
      "  %-22s N=%3d | PPL %.4f -> %.4f (%+.3f%%) | mean_KL=%.4e max_KL=%.4e | top1=%d/%d (%.1f%%) top5=%d/%d | "
      "flip_margin=%.3f\n",
      name, N, ref_ppl, got_ppl, dppl_pct, sum_kl / N, max_kl, top1_ok, N, 100.0 * top1_ok / N, top5_ok, N,
      flips ? sum_flip_margin / flips : 0.0);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = "/mnt/nvme/llm/oblinfer/Inkling-2-Mini";
  std::string ablation;
  std::string corpus = "/home/tisaak/inkling-bar/ctx32k_same.txt";
  std::string save_path, compare_path;
  int dev0 = 1, dev1 = 0, split = 64, dec_steps = 256, tok_offset = 0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&] {
      if (i + 1 >= argc) throw std::invalid_argument("missing arg after " + a);
      return std::string(argv[++i]);
    };
    if (a == "--model-dir") model_dir = next();
    else if (a == "--ablation") ablation = next();
    else if (a == "--corpus") corpus = next();
    else if (a == "--device") dev0 = std::stoi(next());
    else if (a == "--second-gpu") dev1 = std::stoi(next());
    else if (a == "--expert-split") split = std::stoi(next());
    else if (a == "--dec-steps") dec_steps = std::stoi(next());
    else if (a == "--offset") tok_offset = std::stoi(next());
    else if (a == "--save") save_path = next();
    else if (a == "--compare") compare_path = next();
  }

  std::ifstream cf(corpus);
  if (!cf) throw std::runtime_error("cannot open corpus: " + corpus);
  std::string text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
  auto tok = oblinfer::text::Tokenizer::load(model_dir);
  std::vector<std::int32_t> all_ids = tok.encode(text, false);
  constexpr int kPreCheckpoints = 16;
  constexpr int kPreStep = 512;
  constexpr int kPreTotal = kPreCheckpoints * kPreStep;  // 8192
  const int kDecSteps = dec_steps;
  if (int(all_ids.size()) < tok_offset + kPreTotal + kDecSteps + 1)
    throw std::runtime_error("corpus too short: " + std::to_string(all_ids.size()));
  std::vector<std::int32_t> ids(all_ids.begin() + tok_offset, all_ids.begin() + tok_offset + kPreTotal + kDecSteps + 1);

  RuntimeOptions opt;
  opt.model_dir = model_dir;
  opt.ablation = ablation;
  opt.max_ctx = 16384;
  opt.device = dev0;
  opt.second_gpu = dev1;
  opt.expert_residency.split.fill(std::int16_t(split));
  opt.kv_split = true;
  opt.dense_fp8 = true;
  opt.kv_fp8 = true;
  Runtime rt(opt);
  const cudaStream_t s = rt.stream();
  Prefiller pre(rt.weights(), rt.ablation(), 3072, s, rt.second_device(), rt.state().kv_heads_hi != 0);

  DeviceBuffer d_ids(std::size_t(kPreTotal) * 4);
  CUDA_CHECK(cudaMemcpy(d_ids.p, ids.data(), std::size_t(kPreTotal) * 4, cudaMemcpyHostToDevice));
  DeviceBuffer d_logits(std::size_t(UNPADDED_VOCAB) * 4);
  DeviceBuffer d_taps(std::size_t(3072) * NUM_TAPS * HIDDEN * 2);

  Snapshot snap;
  snap.vocab = UNPADDED_VOCAB;
  snap.n_pre = kPreCheckpoints;
  snap.n_dec = kDecSteps;
  snap.n_taps = NUM_TAPS * HIDDEN;
  snap.pre_targets.resize(kPreCheckpoints);
  snap.dec_targets.resize(kDecSteps);
  snap.pre_logits.resize(std::size_t(kPreCheckpoints) * UNPADDED_VOCAB);
  snap.dec_logits.resize(std::size_t(kDecSteps) * UNPADDED_VOCAB);
  snap.taps.resize(snap.n_taps);

  // Part A: 16 direct prefill checkpoints (T=512 chunks)
  reset_state(rt.state(), s);
  for (int c = 0; c < kPreCheckpoints; ++c) {
    const int p0 = c * kPreStep;
    pre.run(rt.state(), static_cast<const std::int32_t*>(d_ids.p) + p0, kPreStep, p0, static_cast<float*>(d_logits.p));
    CUDA_CHECK(cudaStreamSynchronize(s));
    snap.pre_targets[c] = ids[p0 + kPreStep];
    CUDA_CHECK(cudaMemcpy(snap.pre_logits.data() + std::size_t(c) * UNPADDED_VOCAB, d_logits.p,
                          std::size_t(UNPADDED_VOCAB) * 4, cudaMemcpyDeviceToHost));
  }

  // Part B: production chunked prefill (3072+3072+2048 = 8192) + 256 teacher-forced decode steps
  reset_state(rt.state(), s);
  for (int p0 = 0; p0 < kPreTotal; p0 += 3072) {
    const int T = std::min(3072, kPreTotal - p0);
    Tensor taps = rm(d_taps.p, DType::BF16, {T, NUM_TAPS, HIDDEN});
    pre.run(rt.state(), static_cast<const std::int32_t*>(d_ids.p) + p0, T, p0, static_cast<float*>(d_logits.p), &taps);
    if (p0 + T == kPreTotal) {
      std::vector<std::uint16_t> h_taps(snap.n_taps);
      CUDA_CHECK(cudaMemcpyAsync(h_taps.data(),
                                 static_cast<const std::uint16_t*>(d_taps.p) + std::size_t(T - 1) * snap.n_taps,
                                 snap.n_taps * 2, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      for (std::size_t i = 0; i < snap.n_taps; ++i) {
        std::uint32_t u = std::uint32_t(h_taps[i]) << 16;
        float v = 0;
        std::memcpy(&v, &u, 4);
        snap.taps[i] = v;
      }
    }
  }
  for (int d = 0; d < kDecSteps; ++d) {
    const int pos = kPreTotal + d;
    std::int32_t tok_in = ids[pos];
    snap.dec_targets[d] = ids[pos + 1];
    rt.set_inputs(std::span<const std::int32_t>(&tok_in, 1), pos);
    const float* l = rt.run_step_eager(1);
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaMemcpy(snap.dec_logits.data() + std::size_t(d) * UNPADDED_VOCAB, l,
                          std::size_t(UNPADDED_VOCAB) * 4, cudaMemcpyDeviceToHost));
  }

  if (!save_path.empty()) {
    save_snap(save_path, snap);
    double pre_nll = 0, dec_nll = 0;
    for (int i = 0; i < kPreCheckpoints; ++i)
      pre_nll += nll_of(snap.pre_logits.data() + std::size_t(i) * UNPADDED_VOCAB, UNPADDED_VOCAB, snap.pre_targets[i]);
    for (int i = 0; i < kDecSteps; ++i)
      dec_nll += nll_of(snap.dec_logits.data() + std::size_t(i) * UNPADDED_VOCAB, UNPADDED_VOCAB, snap.dec_targets[i]);
    std::printf("SAVED reference %s | direct_pre PPL=%.4f | post_pre_decode(256) PPL=%.4f\n", save_path.c_str(),
                std::exp(pre_nll / kPreCheckpoints), std::exp(dec_nll / kDecSteps));
  }
  if (!compare_path.empty()) {
    const Snapshot ref = load_snap(compare_path);
    report_section("direct_prefill (16x512)", kPreCheckpoints, UNPADDED_VOCAB, ref.pre_logits.data(),
                   snap.pre_logits.data(), snap.pre_targets.data());
    report_section("post_pre_decode (256)", kDecSteps, UNPADDED_VOCAB, ref.dec_logits.data(), snap.dec_logits.data(),
                   snap.dec_targets.data());
    std::printf("  DSpark taps rel_rms:  ");
    for (int t = 0; t < NUM_TAPS; ++t) {
      double num = 0, den = 0;
      for (int h = 0; h < HIDDEN; ++h) {
        const double r = ref.taps[t * HIDDEN + h], g = snap.taps[t * HIDDEN + h];
        num += (g - r) * (g - r);
        den += r * r;
      }
      std::printf("tap%d=%.4f ", t, std::sqrt(num / std::max(den, 1e-12)));
    }
    std::printf("\n");
  }
  return 0;
}
