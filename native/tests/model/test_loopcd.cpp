// Unit + real-model verification for LoopCD (Loop Contrastive Decoding, matching caveman-so/caveling-2-mini).
// Part 1 (always runs, <1s, no model weights): FP64 CPU oracle checks for loopcd_guide_hidden (plain, ablated,
// ablated+detector), loopcd_guide_logits (fixed, adaptive, plausibility cutoff, answer_only mask),
// loopcd_answer_flags, and loopcd_in_answer.
// Part 2 (when OBLINFER_LOOPCD_MODEL_TEST=1): real Inkling-2-Mini dual-GPU checks for omega=0 exactness,
// answer_only zero-change inside thinking blocks, non-zero adaptive guidance inside answer blocks,
// and prefill-vs-decode KL consistency for both LoopCdMode::Hidden and LoopCdMode::Logits.
#include "core/arena.h"
#include "core/device.h"
#include "oblinfer/generator.h"
#include "model/model_data.h"
#include "model/model_kernels.h"
#include "model/prefill.h"
#include "model/runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::model;

namespace {

template <class T>
std::vector<T> download(const DeviceBuffer& buf, std::size_t n) {
  std::vector<T> out(n);
  CUDA_CHECK(cudaMemcpy(out.data(), buf.p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return out;
}

template <class T>
DeviceBuffer upload(const std::vector<T>& v) {
  DeviceBuffer b(v.size() * sizeof(T));
  CUDA_CHECK(cudaMemcpy(b.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return b;
}

double kl_div(const std::vector<float>& p_logits, const std::vector<float>& q_logits) {
  const double mp = *std::max_element(p_logits.begin(), p_logits.end());
  const double mq = *std::max_element(q_logits.begin(), q_logits.end());
  double zp = 0, zq = 0;
  for (std::size_t i = 0; i < p_logits.size(); ++i) {
    zp += std::exp(double(p_logits[i]) - mp);
    zq += std::exp(double(q_logits[i]) - mq);
  }
  double k = 0;
  for (std::size_t i = 0; i < p_logits.size(); ++i) {
    const double lp = double(p_logits[i]) - mp - std::log(zp);
    const double lq = double(q_logits[i]) - mq - std::log(zq);
    k += std::exp(lp) * (lp - lq);
  }
  return k;
}

bool test_answer_markers() {
  bool ok = true;
  auto chk = [&](const char* name, std::vector<std::int32_t> toks, bool exp) {
    const bool got = loopcd_in_answer(toks.data(), toks.size());
    if (got != exp) {
      std::printf("FAIL loopcd_in_answer %s: got %d expected %d\n", name, int(got), int(exp));
      ok = false;
    }
  };
  chk("empty", {}, false);
  chk("plain_prompt", {100, 200, 300}, false);
  chk("in_thinking", {100, 200008, 42, 43}, false);
  chk("in_text", {100, 200008, 42, 200004, 55, 56}, true);
  chk("in_tool_json", {100, 200049, 12}, true);
  chk("in_tool_text", {100, 200057, 12}, true);
  chk("in_tool_xml", {100, 200024, 12}, true);
  chk("text_then_thinking", {200004, 10, 200008, 20}, false);
  chk("tool_then_end_turn", {200004, 10, 200003, 20}, false);
  chk("user_turn_after_text", {200004, 10, 200001, 20}, false);

  // GPU loopcd_answer_flags across sequence of tokens with stateful transitions
  std::vector<std::int64_t> seq = {100, 200008, 10, 200004, 11, 12, 200008, 13, 200049, 14, 200003, 15};
  std::vector<std::int32_t> exp = {0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0};
  DeviceBuffer d_toks = upload(seq);
  DeviceBuffer d_state = upload(std::vector<std::int32_t>{0});
  DeviceBuffer d_out(seq.size() * sizeof(std::int32_t));
  loopcd_answer_flags(static_cast<const std::int64_t*>(d_toks.p), int(seq.size()),
                      static_cast<std::int32_t*>(d_state.p), static_cast<std::int32_t*>(d_out.p), nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  auto got = download<std::int32_t>(d_out, seq.size());
  auto final_st = download<std::int32_t>(d_state, 1);
  for (std::size_t i = 0; i < seq.size(); ++i) {
    if (got[i] != exp[i]) {
      std::printf("FAIL loopcd_answer_flags idx %zu: got %d expected %d\n", i, got[i], exp[i]);
      ok = false;
    }
  }
  if (final_st[0] != 0) {
    std::printf("FAIL loopcd_answer_flags final state: got %d expected 0\n", final_st[0]);
    ok = false;
  }
  if (ok) std::printf("PASS loopcd_answer_markers (host + device)\n");
  return ok;
}

bool test_guide_hidden() {
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int rows = 5;
  const float omega = 0.5f;

  auto run_case = [&](const char* name, bool use_abl, bool use_det, float det_thresh) {
    std::vector<float> b2_f(rows * HIDDEN), b2_r(rows * HIDDEN), e_r(rows * HIDDEN), part(rows * HIDDEN),
        y2(rows * HIDDEN), abl_r(HIDDEN), abl_d(HIDDEN);
    for (auto& v : b2_f) v = nd(rng);
    for (auto& v : b2_r) v = nd(rng);
    for (auto& v : e_r) v = nd(rng);
    for (auto& v : part) v = nd(rng);
    for (auto& v : y2) v = nd(rng);
    double nr = 0, nd_norm = 0;
    for (int i = 0; i < HIDDEN; ++i) {
      abl_r[i] = nd(rng);
      abl_d[i] = nd(rng);
      nr += double(abl_r[i]) * abl_r[i];
      nd_norm += double(abl_d[i]) * abl_d[i];
    }
    for (int i = 0; i < HIDDEN; ++i) {
      abl_r[i] /= float(std::sqrt(nr));
      abl_d[i] /= float(std::sqrt(nd_norm));
    }
    std::vector<float> abl_w = {0.8f, 0.1f, -0.5f, det_thresh};

    // CPU FP64 reference
    std::vector<double> ref_b2(rows * HIDDEN), ref_e(rows * HIDDEN);
    for (int r = 0; r < rows; ++r) {
      double dot_r = 0, dot_d = 0;
      for (int i = 0; i < HIDDEN; ++i) {
        const double yi = y2[r * HIDDEN + i];
        dot_r += yi * abl_r[i];
        dot_d += yi * abl_d[i];
      }
      double c = 0;
      if (use_abl) {
        if (!use_det || dot_d > abl_w[3]) c = double(abl_w[0]) * std::max(dot_r - double(abl_w[1]), double(abl_w[2]));
      }
      for (int i = 0; i < HIDDEN; ++i) {
        const std::size_t idx = std::size_t(r) * HIDDEN + i;
        const double y_clean = double(y2[idx]) - (use_abl ? c * double(abl_r[i]) : 0.0);
        const double en = double(part[idx]) + y_clean;
        ref_e[idx] = en + double(omega) * (en - double(e_r[idx]));
        ref_b2[idx] = double(b2_f[idx]) + double(omega) * (double(b2_f[idx]) - double(b2_r[idx]));
      }
    }

    DeviceBuffer d_b2f = upload(b2_f), d_b2r = upload(b2_r), d_ef(rows * HIDDEN * 4), d_er = upload(e_r),
                 d_part = upload(part), d_y2 = upload(y2), d_ar = upload(abl_r), d_ad = upload(abl_d),
                 d_aw = upload(abl_w);
    loopcd_guide_hidden(static_cast<float*>(d_b2f.p), static_cast<const float*>(d_b2r.p),
                        static_cast<float*>(d_ef.p), static_cast<const float*>(d_er.p),
                        static_cast<const float*>(d_part.p), static_cast<const float*>(d_y2.p),
                        use_abl ? static_cast<const float*>(d_ar.p) : nullptr,
                        use_det ? static_cast<const float*>(d_ad.p) : nullptr,
                        use_abl ? static_cast<const float*>(d_aw.p) : nullptr, omega, rows, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got_b2 = download<float>(d_b2f, rows * HIDDEN);
    auto got_e = download<float>(d_ef, rows * HIDDEN);
    double max_err_b2 = 0, max_err_e = 0;
    for (std::size_t i = 0; i < got_b2.size(); ++i) {
      max_err_b2 = std::max(max_err_b2, std::abs(double(got_b2[i]) - ref_b2[i]));
      max_err_e = std::max(max_err_e, std::abs(double(got_e[i]) - ref_e[i]));
    }
    const bool ok = max_err_b2 < 1e-5 && max_err_e < 1e-5;
    std::printf("%s loopcd_guide_hidden (%s): max_err b2=%.3e e=%.3e\n", ok ? "PASS" : "FAIL", name, max_err_b2,
                max_err_e);
    return ok;
  };

  bool ok = true;
  ok &= run_case("plain", false, false, 0.f);
  ok &= run_case("ablated", true, false, 0.f);
  ok &= run_case("ablated+detector", true, true, 0.0f);
  return ok;
}

bool test_guide_logits() {
  std::mt19937 rng(123);
  std::normal_distribution<float> nd(0.f, 3.f);
  const int rows = 4;
  const int V = 2048;  // exercises multi-stride loop over vocab + special token range

  auto run_case = [&](const char* name, float omega, float omega_max, bool adaptive, float plausibility,
                      bool answer_only, std::vector<std::int32_t> ans_flags) {
    std::vector<float> fin(rows * V), ref(rows * V);
    for (auto& v : fin) v = nd(rng);
    for (auto& v : ref) v = nd(rng);
    // Inject sharp peak in row 0, close tie in row 1, to exercise adaptive omega
    fin[0 * V + 17] = 18.f;
    fin[1 * V + 42] = 10.f;
    fin[1 * V + 43] = 9.9f;

    std::vector<double> expected(rows * V);
    for (int r = 0; r < rows; ++r) {
      double m = -std::numeric_limits<double>::infinity();
      for (int i = 0; i < V; ++i) m = std::max(m, double(fin[r * V + i]));
      double sum_exp = 0;
      for (int i = 0; i < V; ++i) sum_exp += std::exp(double(fin[r * V + i]) - m);
      double top1 = 0, top2 = 0;
      for (int i = 0; i < V; ++i) {
        const double p = std::exp(double(fin[r * V + i]) - m) / sum_exp;
        if (p > top1) {
          top2 = top1;
          top1 = p;
        } else if (p > top2) {
          top2 = p;
        }
      }
      const bool active = !answer_only || ans_flags[r] != 0;
      const double w = active ? (adaptive ? double(omega_max) * std::max(0.0, 1.0 - (top1 - top2)) : double(omega))
                              : 0.0;
      const double cutoff = plausibility > 0.f ? double(plausibility) * top1 : -1.0;
      for (int i = 0; i < V; ++i) {
        const double f = fin[r * V + i];
        const double rf = ref[r * V + i];
        const double p = std::exp(f - m) / sum_exp;
        if (active && cutoff > 0.0 && p < cutoff) {
          expected[r * V + i] = -1e9;
        } else {
          expected[r * V + i] = f + w * (f - rf);
        }
      }
    }

    DeviceBuffer d_fin = upload(fin), d_ref = upload(ref), d_ans = upload(ans_flags);
    loopcd_guide_logits(static_cast<float*>(d_fin.p), static_cast<const float*>(d_ref.p), rows, V, omega, omega_max,
                        adaptive, plausibility, answer_only, static_cast<const std::int32_t*>(d_ans.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto got = download<float>(d_fin, rows * V);
    double max_err = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (expected[i] <= -1e8) {
        if (!(got[i] < -1e30f)) max_err = 1e9;
      } else {
        max_err = std::max(max_err, std::abs(double(got[i]) - expected[i]));
      }
    }
    const bool ok = max_err < 1e-4;
    std::printf("%s loopcd_guide_logits (%s): max_err=%.3e\n", ok ? "PASS" : "FAIL", name, max_err);
    return ok;
  };

  bool ok = true;
  ok &= run_case("fixed", 0.5f, 0.5f, false, 0.f, false, {1, 1, 1, 1});
  ok &= run_case("adaptive+answer_only", 0.5f, 0.5f, true, 0.f, true, {1, 0, 1, 0});
  ok &= run_case("adaptive+plausibility", 0.5f, 0.5f, true, 0.1f, false, {1, 1, 1, 1});
  return ok;
}

bool test_model_loopcd() {
  const char* env = std::getenv("OBLINFER_LOOPCD_MODEL_TEST");
  if (!env || env[0] != '1') {
    std::printf("SKIP real-model LoopCD tests (set OBLINFER_LOOPCD_MODEL_TEST=1 to run)\n");
    return true;
  }
  const std::string model_dir =
      std::getenv("OBLINFER_MODEL_DIR") ? std::getenv("OBLINFER_MODEL_DIR") : "/mnt/nvme/llm/oblinfer/Inkling-2-Mini";
  const int dev0 = std::getenv("OBLINFER_TEST_DEV0") ? std::atoi(std::getenv("OBLINFER_TEST_DEV0")) : 1;
  const int dev1 = std::getenv("OBLINFER_TEST_DEV1") ? std::atoi(std::getenv("OBLINFER_TEST_DEV1")) : 0;

  // Test prompt ending inside thinking vs ending inside text answer
  const std::vector<std::int32_t> prompt_think = {200001, 1009, 319, 25, 200008, 4704, 3203, 62, 83, 151566, 196977};
  const std::vector<std::int32_t> prompt_ans = {200001, 1009, 319, 25, 200008, 4704, 200004, 3203, 62, 83, 151566};

  auto run_mode = [&](LoopCdOptions lc, const std::vector<std::int32_t>& ids, bool step_last4) {
    RuntimeOptions opt;
    opt.model_dir = model_dir;
    opt.ablation = model_dir + "/inkling-2-mini-abliterated.safetensors";
    opt.max_ctx = 4096;
    opt.device = dev0;
    opt.second_gpu = dev1;
    opt.expert_residency.split.fill(64);
    opt.kv_split = true;
    opt.dense_fp8 = true;
    opt.kv_fp8 = true;
    opt.loopcd = lc;
    Runtime rt(opt);
    Prefiller pre(rt.weights(), rt.ablation(), 512, rt.stream(), rt.second_device(), rt.state().kv_heads_hi != 0, lc);
    DeviceBuffer d_ids = upload(ids);
    DeviceBuffer d_logits(std::size_t(UNPADDED_VOCAB) * 4);
    const int n = int(ids.size());
    const int split = step_last4 ? n - 4 : n;
    pre.run(rt.state(), static_cast<const std::int32_t*>(d_ids.p), split, 0, static_cast<float*>(d_logits.p), nullptr,
            {}, loopcd_in_answer(ids.data(), std::size_t(split)));
    if (step_last4) {
      if (lc.active() && lc.mode == LoopCdMode::Logits && lc.answer_only)
        rt.set_loopcd_answer(loopcd_in_answer(ids.data(), std::size_t(split)));
      const float* last_p = nullptr;
      for (int p = split; p < n; ++p) {
        std::int32_t tok = ids[p];
        rt.set_inputs(std::span<const std::int32_t>(&tok, 1), p);
        last_p = rt.run_step_eager(1);
      }
      CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
      std::vector<float> out(UNPADDED_VOCAB);
      CUDA_CHECK(cudaMemcpy(out.data(), last_p, out.size() * 4, cudaMemcpyDeviceToHost));
      return out;
    }
    CUDA_CHECK(cudaStreamSynchronize(rt.stream()));
    return download<float>(d_logits, UNPADDED_VOCAB);
  };

  bool ok = true;
  const auto base_think = run_mode({}, prompt_think, false);
  const auto base_ans = run_mode({}, prompt_ans, false);

  // 0. Baseline (off) prefill vs decode on the same prompt
  const auto base_dec = run_mode({}, prompt_ans, true);
  const double kl_off = kl_div(base_ans, base_dec);
  std::printf("INFO model loopcd off prefill vs decode: KL=%.3e\n", kl_off);

  // 1. Recommended inside thinking block MUST equal off (KL == 0)
  LoopCdOptions rec = LoopCdOptions::recommended();
  const auto rec_think = run_mode(rec, prompt_think, false);
  const double kl_rec_think = kl_div(base_think, rec_think);
  const bool ok_think = kl_rec_think < 1e-10;
  std::printf("%s model loopcd recommended in thinking == off: KL=%.3e\n", ok_think ? "PASS" : "FAIL", kl_rec_think);
  ok &= ok_think;

  // 2. Recommended inside answer block MUST differ from off (guidance active)
  const auto rec_ans = run_mode(rec, prompt_ans, false);
  const double kl_rec_ans = kl_div(base_ans, rec_ans);
  const bool ok_ans = kl_rec_ans > 1e-5 && std::isfinite(kl_rec_ans);
  std::printf("%s model loopcd recommended in answer != off: KL=%.3e\n", ok_ans ? "PASS" : "FAIL", kl_rec_ans);
  ok &= ok_ans;

  // 3. Prefill vs decode consistency for LoopCD-Hidden
  LoopCdOptions hid;
  hid.mode = LoopCdMode::Hidden;
  hid.omega = 0.5f;
  const auto hid_pre = run_mode(hid, prompt_ans, false);
  const auto hid_dec = run_mode(hid, prompt_ans, true);
  const double kl_hid = kl_div(hid_pre, hid_dec);
  const bool ok_hid = kl_hid < std::max(5e-2, 5.0 * kl_off);
  std::printf("%s model loopcd hidden prefill vs decode: KL=%.3e (off=%.3e)\n", ok_hid ? "PASS" : "FAIL", kl_hid, kl_off);
  ok &= ok_hid;

  // 4. Prefill vs decode consistency for LoopCD-Logits (proves st.ref_* KV/conv parity)
  const auto rec_dec = run_mode(rec, prompt_ans, true);
  const double kl_log = kl_div(rec_ans, rec_dec);
  const bool ok_log = kl_log < std::max(5e-2, 5.0 * kl_off);
  std::printf("%s model loopcd logits(recommended) prefill vs decode: KL=%.3e (off=%.3e)\n", ok_log ? "PASS" : "FAIL", kl_log, kl_off);
  ok &= ok_log;

  return ok;
}

}  // namespace

int main() {
  bool ok = true;
  ok &= test_answer_markers();
  ok &= test_guide_hidden();
  ok &= test_guide_logits();
  ok &= test_model_loopcd();
  if (!ok) return 1;
  std::printf("ALL LOOPCD TESTS PASS\n");
  return 0;
}
