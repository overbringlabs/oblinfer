// Prefill MoE against FP64 oracles: router top-8 and weights, expert-sorted pair lists and tiles, grouped
// gate/up and down GEMMs over NVFP4 and MXFP8 experts (decoded as model.decode_experts), slot-ordered combine.
// Only the first kAlloc experts hold weights; the router bias steers every token to them (several tiles per
// expert, partial tiles).
#include "kernels/prefill/prefill.h"
#include "prefill/prefill_test.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace oblinfer::test;
using namespace oblinfer::test::prefill;
namespace pk = oblinfer::kernels::prefill;

namespace {

constexpr int H = 2304, I = 1152, E = 128, TOPK = 8;
constexpr int kAlloc = 10;
constexpr float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

struct Mat {  // one expert-stacked matrix [kAlloc, rows, cols] in checkpoint encoding
  int fmt, rows, cols;
  std::vector<uint8_t> codes, scales;
  std::vector<float> factor;
  std::vector<float> dec;  // decoded BF16 values [kAlloc, rows, cols]
  float value(int e, int r, int k) const { return dec[(size_t(e) * rows + r) * cols + k]; }
  void decode() {
    float e4[256];
    for (int c = 0; c < 256; ++c) e4[c] = e4m3_to_float(uint8_t(c));
    dec.resize(size_t(kAlloc) * rows * cols);
    for (int e = 0; e < kAlloc; ++e)
      for (int r = 0; r < rows; ++r)
        for (int k = 0; k < cols; ++k) {
          float v;
          if (fmt == 0) {
            const uint8_t b = codes[(size_t(e) * rows + r) * (cols / 2) + k / 2];
            const float s = e4[scales[(size_t(e) * rows + r) * (cols / 16) + k / 16]];
            v = rbf((kE2M1[(k & 1) ? b >> 4 : b & 0xf] * s) * factor[e]);
          } else {
            const float c = e4[codes[(size_t(e) * rows + r) * cols + k]];
            const int s = scales[(size_t(e) * rows + r) * (cols / 32) + k / 32];
            v = rbf(c * std::ldexp(1.f, s - 127));
          }
          dec[(size_t(e) * rows + r) * cols + k] = v;
        }
  }
};

Mat make_mat(Rng& rng, int fmt, int rows, int cols) {
  Mat m{fmt, rows, cols, {}, {}, {}, {}};
  if (fmt == 0) {
    m.codes.resize(size_t(kAlloc) * rows * cols / 2);
    for (auto& b : m.codes) b = uint8_t(rng.next());
    m.scales.resize(size_t(kAlloc) * rows * cols / 16);
    for (auto& s : m.scales) s = uint8_t(((5 + rng.next() % 4) << 3) | (rng.next() & 7));  // 2^-2 .. 2^2
    m.factor.resize(E, 0.f);
    for (int e = 0; e < kAlloc; ++e) m.factor[e] = float(rng.uniform(0.01, 0.03));
  } else {
    m.codes.resize(size_t(kAlloc) * rows * cols);
    for (auto& b : m.codes) b = uint8_t((rng.next() & 0x80) | ((1 + rng.next() % 9) << 3) | (rng.next() & 7));
    m.scales.resize(size_t(kAlloc) * rows * cols / 32);
    for (auto& s : m.scales) s = uint8_t(127 - 6 + int(rng.uniform(0, 3)));
  }
  m.decode();
  return m;
}

double act_ref(double g, double u) {
  g = rbf(g), u = rbf(u);
  return std::tanh(g / 4) * 4 * (1 / (1 + std::exp(-g))) * std::tanh(u / 25) * 25;
}

bool run(Rng& rng, int fmt, int T) {
  std::printf("-- %s, T=%d\n", fmt == 0 ? "NVFP4" : "MXFP8", T);
  const Mat w13 = make_mat(rng, fmt, 2 * I, H), w2 = make_mat(rng, fmt, H, I);
  std::vector<float> logits(size_t(T) * E), bias(E);
  for (auto& x : logits) x = float(rng.normal() * 2);
  for (int e = 0; e < E; ++e) bias[e] = e < kAlloc ? float(rng.uniform(-0.1, 0.1)) : -1e30f;
  std::vector<uint16_t> x(size_t(T) * H);
  for (auto& v : x) v = bf16_bits(float(rng.normal()));

  DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(size_t(T) * TOPK);
  DeviceArray<int> d_idx(size_t(T) * TOPK), counts(E), tiles_n(1), pair_token(size_t(T) * TOPK),
      pair_dst(size_t(T) * TOPK);
  DeviceArray<int4> tiles(pk::moe_tiles_capacity(T));
  DeviceArray<uint8_t> c13(w13.codes), s13(w13.scales), c2(w2.codes), s2(w2.scales);
  DeviceArray<float> f13(fmt == 0 ? w13.factor : std::vector<float>(1)), f2(fmt == 0 ? w2.factor : std::vector<float>(1));
  DeviceArray<uint16_t> d_x(x), act(size_t(T) * TOPK * I), down(size_t(T) * TOPK * H), out(size_t(T) * H);
  pk::MoeWork wk{counts.get(), tiles_n.get(), tiles.get(), pair_token.get(), pair_dst.get()};
  pk::MoeExperts ex{fmt, 0, pk::kExperts, c13.get(), s13.get(), fmt == 0 ? f13.get() : nullptr, c2.get(), s2.get(),
                    fmt == 0 ? f2.get() : nullptr};

  pk::moe_topk(d_logits.get(), d_bias.get(), T, d_idx.get(), d_wts.get(), counts.get(), nullptr);
  pk::moe_route(d_idx.get(), T, wk, 0, nullptr);
  pk::moe_gate_up(ex, reinterpret_cast<const __nv_bfloat16*>(d_x.get()), T, wk,
                  reinterpret_cast<__nv_bfloat16*>(act.get()), nullptr);
  pk::moe_down(ex, reinterpret_cast<const __nv_bfloat16*>(act.get()), T, wk,
               reinterpret_cast<__nv_bfloat16*>(down.get()), nullptr);
  pk::moe_combine(reinterpret_cast<const __nv_bfloat16*>(down.get()), d_wts.get(), T,
                  reinterpret_cast<__nv_bfloat16*>(out.get()), nullptr);
  OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
  bool ok = true;

  // router
  const auto idx = d_idx.download();
  const auto wts = d_wts.download();
  {
    size_t bad = 0;
    double max_rel = 0;
    for (int t = 0; t < T; ++t) {
      std::vector<int> order(E);
      std::iota(order.begin(), order.end(), 0);
      std::vector<double> s(E);
      for (int e = 0; e < E; ++e) s[e] = 1 / (1 + std::exp(-double(logits[size_t(t) * E + e])));
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] + bias[a] > s[b] + bias[b]; });
      double sum = 0;
      for (int k = 0; k < TOPK; ++k) sum += s[order[k]];
      for (int k = 0; k < TOPK; ++k) {
        bad += idx[size_t(t) * TOPK + k] != order[k];
        const double ref = s[order[k]] / (sum + 1e-20) * 8;
        max_rel = std::max(max_rel, std::fabs(wts[size_t(t) * TOPK + k] - ref) / ref);
      }
    }
    const bool pass = bad == 0 && max_rel < 1e-5;
    std::printf("%s topk: %zu index mismatches, max rel weight error %.2e\n", pass ? "PASS" : "FAIL", bad, max_rel);
    ok &= pass;
  }
  // routing
  const auto ptok = pair_token.download();
  const auto pdst = pair_dst.download();
  {
    const int nt = tiles_n.download()[0];
    const auto tl = tiles.download();
    std::vector<int> seen(size_t(T) * TOPK, 0);
    size_t bad = 0;
    int covered = 0;
    for (int i = 0; i < nt; ++i) {
      const int4 tile = tl[i];
      covered += tile.z;
      bad += tile.z <= 0 || tile.z > pk::moe_tile_rows(T);
      for (int r = 0; r < tile.z; ++r) {
        const int pp = tile.y + r, dst = pdst[pp];
        bad += dst / TOPK != ptok[pp] || idx[dst] != tile.x;
        ++seen[dst];
      }
    }
    for (int v : seen) bad += v != 1;
    bad += covered != T * TOPK;
    std::printf("%s route: %d tiles, %zu inconsistencies\n", bad ? "FAIL" : "PASS", nt, bad);
    ok &= bad == 0;
  }
  // gate/up and down on a subset of tokens; each stage from the GPU's input to it
  const auto act_g = act.download();
  const auto down_g = down.download();
  std::vector<int> pos_of(size_t(T) * TOPK);
  for (int pp = 0; pp < T * TOPK; ++pp) pos_of[pdst[pp]] = pp;
  {
    // allowances: FP32 accumulation (1e-6 of the sum of |terms|) and, for gate/up, a flip of the BF16 rounding of
    // g or u propagated through the activation; then one BF16 rounding of the output (rel 4e-3)
    std::vector<float> got_a, got_d;
    std::vector<double> ref_a, ref_d, abs_a, abs_d;
    auto act_raw = [](double g, double u) {
      return std::tanh(g / 4) * 4 * (1 / (1 + std::exp(-g))) * std::tanh(u / 25) * 25;
    };
    for (int t = 0; t < T; t += 7) {
      for (int k = 0; k < TOPK; ++k) {
        const int dst = t * TOPK + k, e = idx[dst], pp = pos_of[dst];
        for (int i = 0; i < I; i += 5) {
          double g = 0, u = 0, sg = 0, su = 0;
          for (int c = 0; c < H; ++c) {
            const double xv = bf16_val(x[size_t(t) * H + c]);
            const double tg = w13.value(e, 2 * i, c) * xv, tu = w13.value(e, 2 * i + 1, c) * xv;
            g += tg, u += tu, sg += std::fabs(tg), su += std::fabs(tu);
          }
          const double a = act_ref(g, u);
          const double gr = rbf(g), ur = rbf(u);
          const double dg = 1e-6 * sg + std::ldexp(std::fabs(gr), -7), du = 1e-6 * su + std::ldexp(std::fabs(ur), -7);
          abs_a.push_back(std::max(std::fabs(act_raw(gr + dg, ur) - a), std::fabs(act_raw(gr - dg, ur) - a)) +
                          std::max(std::fabs(act_raw(gr, ur + du) - a), std::fabs(act_raw(gr, ur - du) - a)) + 1e-30);
          ref_a.push_back(a);
          got_a.push_back(bf16_val(act_g[size_t(pp) * I + i]));
        }
        for (int n = 0; n < H; n += 9) {
          double acc = 0, s = 0;
          for (int c = 0; c < I; ++c) {
            const double term = w2.value(e, n, c) * double(bf16_val(act_g[size_t(pp) * I + c]));
            acc += term, s += std::fabs(term);
          }
          ref_d.push_back(acc);
          abs_d.push_back(1e-6 * s);
          got_d.push_back(bf16_val(down_g[size_t(dst) * H + n]));
        }
      }
    }
    ok &= check_close("gate_up", got_a, ref_a, 4e-3, abs_a);
    ok &= check_close("down", got_d, ref_d, 4e-3, abs_d);
  }
  {
    const auto out_g = out.download();
    std::vector<float> got;
    std::vector<double> ref;
    for (int t = 0; t < T; ++t)
      for (int c = 0; c < H; ++c) {
        float acc = 0.f;
        for (int k = 0; k < TOPK; ++k) {
          const float p = bf16_val(down_g[(size_t(t) * TOPK + k) * H + c]) * wts[size_t(t) * TOPK + k];
          acc = k == 0 ? p : acc + p;
        }
        ref.push_back(rbf(acc));
        got.push_back(bf16_val(out_g[size_t(t) * H + c]));
      }
    ok &= check_close("combine (exact)", got, ref, 0.0, 0.0);
  }
  return ok;
}

// 64/64 compact return: the second shard's owned pairs (experts >= split) travel contiguously and are
// scattered back by pair_dst. It must equal the full-row merge path, bit for bit. The shard partial-combine
// arms (f32 / f16 / fp8) are checked against the exact slot-ordered combine here too.
bool run_compact(Rng& rng, int fmt, int T) {
  std::printf("-- compact %s, T=%d\n", fmt == 0 ? "NVFP4" : "MXFP8", T);
  const int split = 5;  // experts [5, 10) play the second device's shard
  const Mat w13 = make_mat(rng, fmt, 2 * I, H), w2 = make_mat(rng, fmt, H, I);
  std::vector<float> logits(size_t(T) * E), bias(E);
  for (auto& x : logits) x = float(rng.normal() * 2);
  for (int e = 0; e < E; ++e) bias[e] = e < kAlloc ? float(rng.uniform(-0.1, 0.1)) : -1e30f;
  std::vector<uint16_t> x(size_t(T) * H);
  for (auto& v : x) v = bf16_bits(float(rng.normal()));

  DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(size_t(T) * TOPK);
  DeviceArray<int> d_idx(size_t(T) * TOPK), counts(E), tiles_n(1), pair_token(size_t(T) * TOPK),
      pair_dst(size_t(T) * TOPK), offs(1);
  DeviceArray<int4> tiles(pk::moe_tiles_capacity(T));
  DeviceArray<uint8_t> c13(w13.codes), s13(w13.scales), c2(w2.codes), s2(w2.scales);
  DeviceArray<float> f13(fmt == 0 ? w13.factor : std::vector<float>(1)), f2(fmt == 0 ? w2.factor : std::vector<float>(1));
  DeviceArray<uint16_t> d_x(x), act(size_t(T) * TOPK * I), down_ref(size_t(T) * TOPK * H),
      down_shard(size_t(T) * TOPK * H), down_compact(size_t(T) * TOPK * H);
  pk::MoeWork wk{counts.get(), tiles_n.get(), tiles.get(), pair_token.get(), pair_dst.get(), offs.get()};
  const pk::MoeExperts all{fmt, 0, pk::kExperts, c13.get(), s13.get(), fmt == 0 ? f13.get() : nullptr, c2.get(),
                           s2.get(), fmt == 0 ? f2.get() : nullptr};
  // MoeExperts holds the shard's own rows starting at its first expert (the loader's view).
  const size_t code_off = size_t(split) * size_t(H) * size_t(I) / (fmt == 0 ? 2 : 1);
  const size_t scale_off = size_t(split) * size_t(H) * size_t(I) / (fmt == 0 ? 16 : 32);
  const pk::MoeExperts shard{fmt, split, kAlloc - split, c2.get() + code_off, s2.get() + scale_off,
                             fmt == 0 ? f2.get() + split : nullptr,
                             c2.get() + code_off, s2.get() + scale_off,
                             fmt == 0 ? f2.get() + split : nullptr};

  pk::moe_topk(d_logits.get(), d_bias.get(), T, d_idx.get(), d_wts.get(), counts.get(), nullptr);
  pk::moe_route(d_idx.get(), T, wk, split, nullptr);
  auto* a = reinterpret_cast<const __nv_bfloat16*>(d_x.get());
  auto* ac = reinterpret_cast<__nv_bfloat16*>(act.get());
  pk::moe_gate_up(all, a, T, wk, ac, nullptr);
  pk::moe_down(all, ac, T, wk, reinterpret_cast<__nv_bfloat16*>(down_ref.get()), nullptr);
  pk::moe_down(shard, ac, T, wk, reinterpret_cast<__nv_bfloat16*>(down_shard.get()), nullptr);
  const int rank_base = offs.download()[0];
  pk::moe_down(shard, ac, T, wk, reinterpret_cast<__nv_bfloat16*>(down_compact.get()), nullptr, rank_base);
  OBLINFER_TEST_CUDA(cudaDeviceSynchronize());

  bool ok = true;
  ok &= rank_base > 0 && rank_base < T * TOPK;
  const auto ref = down_ref.download(), rows = down_shard.download(), comp = down_compact.download();
  const auto dst = pair_dst.download(), idx = d_idx.download();
  std::vector<uint16_t> got(size_t(T) * TOPK * H);
  for (size_t i = 0; i < got.size(); ++i) got[i] = ref[i];
  // full-row merge path (what the hop does today)
  for (int p = 0; p < T * TOPK; ++p)  // pair p's slot is dst[p]; its expert is idx[that slot]
    if (idx[dst[p]] >= split)
      for (int c = 0; c < H; ++c) got[size_t(dst[p]) * H + c] = rows[size_t(dst[p]) * H + c];
  // compact return: contiguous owned pairs, scattered by pair_dst
  std::vector<uint16_t> sc(size_t(T) * TOPK * H);
  for (size_t i = 0; i < sc.size(); ++i) sc[i] = ref[i];
  for (int p = rank_base; p < T * TOPK; ++p)
    for (int c = 0; c < H; ++c) sc[size_t(dst[p]) * H + c] = comp[size_t(p - rank_base) * H + c];
  size_t bad = 0;
  for (size_t i = 0; i < got.size(); ++i) bad += got[i] != sc[i];
  ok &= bad == 0;
  std::printf("%s compact scatter == full merge (%zu differing words), owned %d/%d\n", bad == 0 ? "PASS" : "FAIL",
              bad, T * TOPK - rank_base, T * TOPK);

  // Shard partial-combine (f32 and f16) vs exact slot-ordered combine.
  DeviceArray<uint16_t> out_exact(size_t(T) * H), out_f32(size_t(T) * H), out_f16(size_t(T) * H);
  DeviceArray<float> sum0(size_t(T) * H), sum1_f32(size_t(T) * H);
  DeviceArray<uint16_t> sum1_f16(size_t(T) * H);
  pk::moe_combine(reinterpret_cast<const __nv_bfloat16*>(down_ref.get()), d_wts.get(), T,
                  reinterpret_cast<__nv_bfloat16*>(out_exact.get()), nullptr);
  pk::moe_combine_shard_f32(reinterpret_cast<const __nv_bfloat16*>(down_ref.get()), d_wts.get(), d_idx.get(), T, 0,
                            split, sum0.get(), nullptr);
  pk::moe_combine_shard_f32(reinterpret_cast<const __nv_bfloat16*>(down_shard.get()), d_wts.get(), d_idx.get(), T,
                            split, E, sum1_f32.get(), nullptr);
  pk::moe_combine_add_f32(sum0.get(), sum1_f32.get(), T, reinterpret_cast<__nv_bfloat16*>(out_f32.get()), nullptr);
  pk::moe_combine_shard_f16(reinterpret_cast<const __nv_bfloat16*>(down_shard.get()), d_wts.get(), d_idx.get(), T,
                            split, E, reinterpret_cast<__half*>(sum1_f16.get()), nullptr);
  pk::moe_combine_add_f16(sum0.get(), reinterpret_cast<const __half*>(sum1_f16.get()), T,
                          reinterpret_cast<__nv_bfloat16*>(out_f16.get()), nullptr);
  OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
  const auto ref_o = out_exact.download(), g_f32 = out_f32.download(), g_f16 = out_f16.download();
  size_t diff_f32 = 0, bad_f32 = 0, diff_f16 = 0, bad_f16 = 0;
  for (size_t i = 0; i < ref_o.size(); ++i) {
    const float r = bf16_val(ref_o[i]);
    const float v32 = bf16_val(g_f32[i]), v16 = bf16_val(g_f16[i]);
    if (g_f32[i] != ref_o[i]) {
      ++diff_f32;
      const int ulp = std::abs(int(g_f32[i]) - int(ref_o[i]));
      if (ulp > 1 && std::fabs(v32 - r) > 1e-4f) ++bad_f32;
    }
    if (g_f16[i] != ref_o[i]) {
      ++diff_f16;
      if (std::fabs(v16 - r) > 4.0f) ++bad_f16;
    }
  }
  const bool p32 = bad_f32 == 0, p16 = bad_f16 == 0;
  std::printf("%s shard combine f32: %zu/%zu 1-ulp diffs, %zu >1-ulp\n", p32 ? "PASS" : "FAIL", diff_f32,
              ref_o.size(), bad_f32);
  std::printf("%s shard combine f16: %zu/%zu diffs, %zu >4.0\n", p16 ? "PASS" : "FAIL", diff_f16,
              ref_o.size(), bad_f16);
  ok &= p32 && p16;

  // FP8 rung (OBLINFER_HOP_RETURN=fp8): the shard partial sum returns as E4M3 codes + a per-row FP32 scale
  // from a block-wide amax reduction (18 warps). Three checks:
  // (1) block amax vs CPU amax: the kernel folds with the same __fadd_rn/__fmul_rn order as
  //     moe_combine_shard_f32, so scale[t] == (amax > 0 ? amax * (1.f/448.f) : 1.f) is bit-exact against
  //     the CPU amax of the downloaded f32 partial; any cross-warp reduce/broadcast bug breaks this first.
  // (2) bounded E4M3 error. Derivation: row amax A = max_c |s|, code c8 = RN_e4m3(s * 448 / A); with
  //     |v| = |448 s / A| <= 448, E4M3's 3 mantissa bits give ulp(v) = 2^(e-3) for v in [2^e, 2^(e+1)),
  //     so a normal |v| >= 2^-6 rounds with |v - c8| <= ulp/2 <= |v| * 2^-4; subnormals have ulp = 2^-9,
  //     |v - c8| <= 2^-10. Hence |v - c8| <= max(|v| * 2^-4, 2^-10) and after rescale by A/448:
  //     |dq - s| <= max(|s| * 2^-4, A * 2^-10 / 448) per channel (mantissa class 2^-4 relative; the
  //     per-row scale is what keeps the absolute floor at A * 2.2e-6, independent of |s|).
  // (3) end-to-end bf16(sum0 + dq) vs the exact slot-ordered combine: the quant term <= A * 2^-4 plus
  //     the BF16 rounding of both sides and the FP32 re-association of the split fold (2^-23 * sum|p|,
  //     sum|p| <= ~40 here) -> bound A * 2^-4 + |ref| * 2^-8 + 2e-4.
  const auto s1 = sum1_f32.download();
  DeviceArray<uint8_t> codes(size_t(T) * H);
  DeviceArray<float> hscale{size_t(T)};
  DeviceArray<uint16_t> out_fp8(size_t(T) * H);
  pk::moe_combine_shard_fp8(reinterpret_cast<const __nv_bfloat16*>(down_shard.get()), d_wts.get(), d_idx.get(),
                            T, split, E, codes.get(), hscale.get(), nullptr);
  pk::moe_combine_add_fp8(sum0.get(), codes.get(), hscale.get(), T, reinterpret_cast<__nv_bfloat16*>(out_fp8.get()),
                          nullptr);
  OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
  const auto got_codes = codes.download();
  const auto got_scale = hscale.download();
  const auto g_fp8 = out_fp8.download();
  size_t bad_sc = 0, zero_rows = 0, bad_q = 0, bad_e2e = 0;
  double worst_q = 0, worst_e2e = 0;
  for (int t = 0; t < T; ++t) {
    float A = 0.f;
    for (int c = 0; c < H; ++c) A = std::max(A, std::fabs(s1[size_t(t) * H + c]));
    const float sc_ref = A > 0.f ? A * (1.f / 448.f) : 1.f;
    bad_sc += got_scale[t] != sc_ref;
    zero_rows += A == 0.f;
    const float inv = A > 0.f ? got_scale[t] : 0.f;
    for (int c = 0; c < H; ++c) {
      const float s = s1[size_t(t) * H + c];
      const double err = std::fabs(double(e4m3_to_float(got_codes[size_t(t) * H + c])) * inv - double(s));
      const double lim = std::max(std::fabs(double(s)) * 0.0625, double(A) * (1.0 / 448.0 / 1024.0)) + 1e-6;
      if (err > lim) ++bad_q;
      worst_q = std::max(worst_q, err / lim);
      const double ref = bf16_val(ref_o[size_t(t) * H + c]);
      const double e2e = std::fabs(bf16_val(g_fp8[size_t(t) * H + c]) - ref);
      const double lim2 = double(A) * 0.0625 + std::fabs(ref) * (1.0 / 256.0) + 2e-4;
      if (e2e > lim2) ++bad_e2e;
      worst_e2e = std::max(worst_e2e, e2e / lim2);
    }
  }
  const bool p8 = bad_sc == 0 && bad_q == 0 && bad_e2e == 0;
  std::printf("%s shard combine fp8: %zu scale mismatches vs CPU amax (%zu zero rows exact), %zu quant-bound "
              "fails (worst %.3f of bound), %zu e2e fails (worst %.3f of bound)\n",
              p8 ? "PASS" : "FAIL", bad_sc, zero_rows, bad_q, worst_q, bad_e2e, worst_e2e);
  ok &= p8;
  return ok;
}

}  // namespace

int main() {
  if (skip_without_gpu()) return kSkip;
  Rng rng(77);
  bool ok = true;
  ok &= run(rng, 0, 200);
  ok &= run(rng, 1, 200);
  ok &= run(rng, 0, 9);
  ok &= run(rng, 0, 700);  // 64/128-row tiles (T > 512)
  ok &= run(rng, 1, 700);
  ok &= run_compact(rng, 0, 9);
  ok &= run_compact(rng, 1, 9);
  ok &= run_compact(rng, 0, 200);
  ok &= run_compact(rng, 1, 200);
  ok &= run_compact(rng, 0, 700);
  ok &= run_compact(rng, 1, 700);

  // Native sm_120a NVFP4 mxf4nvf4 pre-quantized wgemm vs BF16 wgemm RMS check (T=200)
  {
    const int T = 200;
    const Mat w13 = make_mat(rng, 0, 2 * I, H), w2 = make_mat(rng, 0, H, I);
    std::vector<float> logits(size_t(T) * E), bias(E);
    for (auto& x : logits) x = float(rng.normal() * 2);
    for (int e = 0; e < E; ++e) bias[e] = e < kAlloc ? float(rng.uniform(-0.1, 0.1)) : -1e30f;
    std::vector<uint16_t> x(size_t(T) * H);
    for (auto& v : x) v = bf16_bits(float(rng.normal()));
    DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(size_t(T) * TOPK);
    DeviceArray<int> d_idx(size_t(T) * TOPK), counts(E), tiles_n(1), pair_token(size_t(T) * TOPK),
        pair_dst(size_t(T) * TOPK);
    DeviceArray<int4> tiles(pk::moe_tiles_capacity(T));
    DeviceArray<uint8_t> c13(w13.codes), s13(w13.scales), c2(w2.codes), s2(w2.scales);
    DeviceArray<float> f13(w13.factor), f2(w2.factor);
    DeviceArray<uint16_t> d_x(x), act_bf(size_t(T) * TOPK * I), act_fp4(size_t(T) * TOPK * I);
    DeviceArray<uint16_t> down_bf(size_t(T) * TOPK * H), down_fp4(size_t(T) * TOPK * H);
    DeviceArray<uint8_t> x_fc(size_t(T) * (H / 2)), x_fs(size_t(T) * (H / 16));
    DeviceArray<uint8_t> a_fc(size_t(T) * TOPK * (I / 2)), a_fs(size_t(T) * TOPK * (I / 16));
    pk::Nvfp4Act xf{x_fc.get(), x_fs.get()}, af{a_fc.get(), a_fs.get()};
    pk::MoeWork wk{counts.get(), tiles_n.get(), tiles.get(), pair_token.get(), pair_dst.get()};
    pk::MoeExperts ex{0, 0, pk::kExperts, c13.get(), s13.get(), f13.get(), c2.get(), s2.get(), f2.get()};
    pk::moe_topk(d_logits.get(), d_bias.get(), T, d_idx.get(), d_wts.get(), counts.get(), nullptr);
    pk::moe_route(d_idx.get(), T, wk, 0, nullptr);
    pk::moe_gate_up(ex, reinterpret_cast<const __nv_bfloat16*>(d_x.get()), T, wk,
                    reinterpret_cast<__nv_bfloat16*>(act_bf.get()), nullptr);
    pk::moe_down(ex, reinterpret_cast<const __nv_bfloat16*>(act_bf.get()), T, wk,
                 reinterpret_cast<__nv_bfloat16*>(down_bf.get()), nullptr);
    pk::moe_quant_nvfp4(reinterpret_cast<const __nv_bfloat16*>(d_x.get()), T, H, xf, nullptr);
    pk::moe_gate_up(ex, reinterpret_cast<const __nv_bfloat16*>(d_x.get()), T, wk,
                    reinterpret_cast<__nv_bfloat16*>(act_fp4.get()), nullptr, &xf);
    pk::moe_quant_nvfp4(reinterpret_cast<const __nv_bfloat16*>(act_bf.get()), T * TOPK, I, af, nullptr);
    pk::moe_down(ex, reinterpret_cast<const __nv_bfloat16*>(act_bf.get()), T, wk,
                 reinterpret_cast<__nv_bfloat16*>(down_fp4.get()), nullptr, -1, &af);
    OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
    auto rel_rms = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
      double se = 0, sr = 0;
      for (size_t i = 0; i < a.size(); ++i) {
        const double va = bf16_val(a[i]), vb = bf16_val(b[i]);
        se += (va - vb) * (va - vb);
        sr += vb * vb;
      }
      return std::sqrt(se / sr);
    };
    const double ru = rel_rms(act_fp4.download(), act_bf.download());
    const double rd = rel_rms(down_fp4.download(), down_bf.download());
    const bool pass = ru < 0.18 && rd < 0.12;
    std::printf("%s nvfp4 tc vs bf16: gate_up rel_rms=%.4f, down rel_rms=%.4f\n", pass ? "PASS" : "FAIL", ru, rd);
    ok &= pass;
  }

  std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
  return ok ? 0 : 1;
}
