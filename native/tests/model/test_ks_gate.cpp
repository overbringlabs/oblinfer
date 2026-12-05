// The KS depth gate's host rule and the runtime's graph-arm selection (D-20261204-06, the KsEnvFix
// after the adversarial review of 504002e). OBLINFER_ATTN_KS is a tri-state pin: unset or a negative
// value = no pin (the depth gate decides), 1 = the shipped KS = 1 path pinned at EVERY depth (the A/B
// control column), 2 / 4 = the key-split arm pinned, anything else WARNS once and acts as unset —
// never silently as the KS = 1 pin. A width whose arm-1 graph was not captured (the ceiling clamps
// the arm away, or the capture failed) falls back to arm 0 — the gate is off there — and a width
// whose arm-0 graph failed steps eagerly; both must still produce the arm-0 result bit for bit.
// The env is read once per process (ks_env / gate_min_ctx are function-local statics), so each env
// configuration runs in a fresh child of this binary and the parent scores the receipts.
// Single device, < 2 GB of GPU memory, no model files; exit 77 only when no GPU is usable.
#include "common/test_util.h"
#include "synthetic_model.h"

#include "kernels/attn/attn.h"
#include "model/runtime.h"

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::test;
namespace attn = oblinfer::kernels::attn;
namespace model = oblinfer::model;

namespace {

constexpr int kVocab = synth::kVocab;
// the test threshold: low enough that the synthetic 2048-row runtime reaches it in one step
constexpr std::int64_t kMinCtx = 64;

bool report(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
  return ok;
}

void set_env(const char* ks, const char* min_ctx) {
  if (!ks || !*ks || std::string(ks) == "-")
    unsetenv("OBLINFER_ATTN_KS");
  else
    setenv("OBLINFER_ATTN_KS", ks, 1);
  if (!min_ctx || !*min_ctx || std::string(min_ctx) == "-")
    unsetenv("OBLINFER_ATTN_KS_MIN_CTX");
  else
    setenv("OBLINFER_ATTN_KS_MIN_CTX", min_ctx, 1);
}

// One env configuration: the pin (0 = none), the threshold and whether the gate is live. `warn`, when
// set, is the one-time warning the child must print; when null the child must NOT warn.
struct Case {
  const char* ks;
  const char* min_ctx;
  int pin;
  std::int64_t min_ctx_expect;
  bool gate_live;
  const char* warn;
};

const std::array<Case, 10> kCases{{
    {"-", "-", 0, 131072, true, nullptr},    // unset: the gate decides at the default 128k
    {"-", "0", 0, 0, false, nullptr},        // the gate is off: KS = 1 at every depth
    {"-", "64", 0, 64, true, nullptr},       // a lowered threshold the runtime can reach
    {"1", "-", 1, 131072, false, nullptr},   // the shipped path pinned: the A/B control
    {"2", "-", 2, 131072, false, nullptr},   // the key-split arm pinned
    {"4", "-", 4, 131072, false, nullptr},   // the KS = 4 rung pinned (dead by measurement, live by pin)
    {"0", "-", 0, 131072, true, "treating it as unset"},
    {"junk", "-", 0, 131072, true, "treating it as unset"},
    {"2x", "-", 0, 131072, true, "treating it as unset"},
    {"-1", "-", 0, 131072, true, nullptr},  // an explicit no pin, no warning
}};

// The host rule under one env configuration (a fresh process: the statics are read once).
int probe(int i) {
  if (skip_without_gpu()) return kSkip;
  const Case& c = kCases[std::size_t(i)];
  set_env(c.ks, c.min_ctx);
  bool ok = true;
  ok &= report(attn::ks_gate_live() == c.gate_live, "ks_gate_live");
  ok &= report(attn::ks_min_ctx() == c.min_ctx_expect, "ks_min_ctx");
  const std::int64_t deep = c.min_ctx_expect > 0 ? c.min_ctx_expect : 1;
  for (const bool f8 : {false, true}) {
    const int ceil = attn::ks_ceiling(1, f8, 8);
    const int want = c.pin ? std::min(c.pin, ceil) : std::min(2, ceil);
    const int got = attn::ks_auto(1, f8, 8, deep);
    ok &= report(ceil >= 1, std::string("ks_ceiling >= 1 (") + (f8 ? "fp8" : "bf16") + ")");
    // a CS = 16 device answers 1 whatever the ceiling; every other device answers min(pin | 2, ceiling)
    ok &= report(got == 1 || got == want,
                 std::string("ks_auto at depth = min(pin | 2, ceiling) (") + (f8 ? "fp8" : "bf16") + ")");
    if (c.pin == 1) ok &= report(got == 1, "the KS = 1 pin is the shipped path at every depth");
    if (c.min_ctx_expect > 0 && c.pin == 0)
      ok &= report(attn::ks_auto(1, f8, 8, c.min_ctx_expect - 1) == 1, "below the threshold is KS = 1");
    if (c.min_ctx_expect == 0)
      ok &= report(attn::ks_auto(1, f8, 8, 1 << 20) == 1, "a gate that is off is KS = 1 at any depth");
  }
  std::fflush(stdout);
  return ok ? 0 : 1;
}

std::vector<float> logits_rows(model::Runtime& rt, int m) {
  const std::size_t stride = std::size_t(rt.weights().unembed.rows());
  std::vector<float> all;
  for (int r = 0; r < m; ++r) {
    std::vector<float> h(kVocab);
    OBLINFER_TEST_CUDA(cudaMemcpyAsync(h.data(), static_cast<const float*>(rt.buffers(m).logits.data) + r * stride,
                                       h.size() * 4, cudaMemcpyDeviceToHost, rt.stream()));
    OBLINFER_TEST_CUDA(cudaStreamSynchronize(rt.stream()));
    all.insert(all.end(), h.begin(), h.end());
  }
  return all;
}

// The runtime's arm bookkeeping and the arm-0 fallback, under one env configuration.
int runtime_case(const std::string& mode) {
  if (skip_without_gpu()) return kSkip;
  const bool pinned = mode == "pinned";
  set_env(pinned ? "1" : "-", "64");
  model::RuntimeOptions opt;
  opt.max_ctx = 2048;
  opt.spec = true;
  opt.kv_fp8 = false;
  cudaStream_t s0;
  OBLINFER_TEST_CUDA(cudaStreamCreate(&s0));
  model::Weights w = synth::synthetic_weights(s0);
  OBLINFER_TEST_CUDA(cudaStreamDestroy(s0));
  model::Runtime rt(opt, std::move(w), model::load_ablation({}));
  const cudaStream_t s = rt.stream();
  const std::int32_t toks[8] = {11, 523, 7, 4000, 19, 2048, 3, 77};
  const std::array<int, 4> widths{1, 2, 4, 8};
  bool ok = true;
  ok &= report(attn::ks_min_ctx() == kMinCtx, "the test threshold is in force");
  ok &= report(attn::ks_gate_live() != pinned, pinned ? "the pin parks the gate" : "the gate is live");

  // below the threshold every width runs arm 0
  rt.set_depth(0);
  for (int m : widths)
    ok &= report(rt.graph_arm(m) == 0, "arm 0 below the threshold (width " + std::to_string(m) + ")");

  // at/above the threshold a width runs arm 1 only where arm 1 was captured
  rt.set_depth(kMinCtx);
  int arms = 0;
  for (int m : widths) {
    const int arm = rt.graph_arm(m);
    const int baked = rt.graph_ks(m, 1);
    ok &= report(arm == (baked > 0 ? 1 : 0),
                 "graph_arm is the baked arm (width " + std::to_string(m) + ", baked " + std::to_string(baked) + ")");
    ok &= report(baked == 0 || baked == 2,
                 "arm 1 bakes the gated KS = 2 (width " + std::to_string(m) + ", baked " + std::to_string(baked) + ")");
    arms += arm;
  }
  if (pinned) {
    ok &= report(arms == 0, "the KS = 1 pin captures no arm-1 graph");
    ok &= report(!rt.deep_switch(), "the pin has no deep switch");
  } else {
    ok &= report(rt.deep_switch() == (arms > 0), "deep_switch iff some width has an arm-1 graph");
  }

  // the fallback: a width without an arm-1 graph replays arm 0 — bit-identical to the eager step,
  // and the same on every replay. The cache rows a step writes are not part of Snapshot (only the
  // conv states and ring positions are), so the position is warmed by one eager step before the
  // comparison; the first replay after a restore is not comparable to anything.
  for (int m : widths) {
    if (rt.graph_arm(m) != 0) continue;
    model::reset_state(rt.state(), s);
    const model::Runtime::Snapshot snap = rt.snapshot();
    rt.set_inputs({toks, std::size_t(m)}, int(kMinCtx));
    rt.run_step_eager(m);
    const auto eager = logits_rows(rt, m);
    rt.restore(snap);
    rt.set_inputs({toks, std::size_t(m)}, int(kMinCtx));
    rt.run_step(m);
    const auto graph = logits_rows(rt, m);
    rt.restore(snap);
    rt.set_inputs({toks, std::size_t(m)}, int(kMinCtx));
    rt.run_step(m);
    const auto again = logits_rows(rt, m);
    ok &= report(eager == graph, "arm-0 fallback equals the eager step (width " + std::to_string(m) + ")");
    ok &= report(graph == again, "the arm-0 replay is the same every time (width " + std::to_string(m) + ")");
  }
  std::fflush(stdout);
  return ok ? 0 : 1;
}

// One fresh child process: its exit code, with everything it printed (stdout + stderr) in `output`.
int child_run(const std::string& exe, const std::string& args, std::string& output) {
  const std::string cmd = "\"" + exe + "\" " + args + " 2>&1";
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) return -1;
  char line[4096];
  while (fgets(line, sizeof(line), p)) output += line;
  const int st = pclose(p);
  return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 2 && std::string(argv[1]) == "--child") {
    if (std::string(argv[2]) == "probe") return probe(std::atoi(argv[3]));
    if (std::string(argv[2]) == "runtime") return runtime_case(argv[3]);
    std::fprintf(stderr, "model_ks_gate: unknown child mode '%s'\n", argv[2]);
    return 2;
  }
  if (skip_without_gpu()) return kSkip;

  std::string exe;
  if (std::array<char, 4096> link{}; readlink("/proc/self/exe", link.data(), link.size() - 1) > 0)
    exe = link.data();
  else
    exe = argv[0];

  bool ok = true;
  for (std::size_t i = 0; i < kCases.size(); ++i) {
    const Case& c = kCases[i];
    std::string output;
    const int code = child_run(exe, "--child probe " + std::to_string(i), output);
    std::printf("--- probe %zu: OBLINFER_ATTN_KS=%s OBLINFER_ATTN_KS_MIN_CTX=%s exit %d\n%s", i, c.ks, c.min_ctx,
                code, output.c_str());
    if (code == kSkip) {
      std::printf("skip: a probe child found no usable GPU\n");
      return kSkip;
    }
    ok &= code == 0;
    // the one-time warning is the other half of "never silently as the KS = 1 pin"
    ok &= c.warn ? output.find(c.warn) != std::string::npos
                 : output.find("treating it as unset") == std::string::npos;
  }
  for (const std::string& mode : {std::string("pinned"), std::string("auto")}) {
    std::string output;
    const int code = child_run(exe, "--child runtime " + mode, output);
    std::printf("--- runtime %s exit %d\n%s", mode.c_str(), code, output.c_str());
    if (code == kSkip) {
      std::printf("skip: the runtime child found no usable GPU\n");
      return kSkip;
    }
    ok &= code == 0;
  }
  std::printf("%s the KS env tri-state and the graph-arm fallback\n", ok ? "PASS" : "FAIL");
  std::fflush(stdout);
  return ok ? 0 : 1;
}