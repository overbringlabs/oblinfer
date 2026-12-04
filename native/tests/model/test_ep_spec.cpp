// Expert parallelism with DSpark: with experts on the second device a verify step spans two devices, so it is
// no switch graph; the speculative loop reads the verify width back and replays that width's step graph (the
// hop is a child graph node of it, Decoder::Capture). A greedy speculative generation must still walk the
// plain decode's tokens: the accept rule only takes drafts equal to the target's argmax. The prompt goes
// through the chunked Prefiller, whose remote layers hop
// their grouped expert GEMM, so this covers that path too.
// Two GPUs and the whole checkpoint (~16.5 GB across both cards): skips (77) unless OBLINFER_RESIDENCY_TEST=1.
// OBLINFER_TEST_DEV / OBLINFER_TEST_DEV2 pin the two-GPU device profile (default: the freest card primary,
// BUILD.md's `--device 1 --second-gpu 0` on the asymmetric pair); a profile whose VRAM cannot fit the load
// skips with a loud receipt instead of aborting (reviews/20261204_head-ep-spec-defect.md §3.3).
#include "common/test_util.h"
#include "oblinfer/generator.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::test;
namespace model = oblinfer::model;

namespace {

int g_failures = 0;

void expect(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) ++g_failures;
}

// The start of a captured agent prompt (test_forced), where a greedy continuation is confident enough that the
// verify widths' rounding does not move a tie.
const std::vector<std::int32_t> kPrompt = {200002, 200004, 1735,   149914, 220,    65281,  6,      82,     194368,
                                           163872, 171159, 13,     68014,  2,      154675, 198,    12,     167508,
                                           1255,   11,     150126, 151894, 12,     2409,   152725, 69137,  13,
                                           165179, 154393, 152059, 26,     152293, 220,    67211,  150665, 149882,
                                           150261, 1528,   183763, 13};

model::GenerateStats run(model::Generator& gen, int tokens, std::vector<std::int32_t>& out) {
  out.clear();
  model::Sampling greedy;  // temperature 0: the drafts are checked by equality
  return gen.generate(kPrompt, tokens, greedy, {}, [&](std::span<const std::int32_t> t) {
    out.insert(out.end(), t.begin(), t.end());
    return true;
  });
}

// The residency of the two-GPU runs: layers 19-23 keep their experts (4.55 GiB) on the second device.
// The devices come from the gate's two-GPU profile (choose_two_gpu_profile), not from a constant: pinning
// the primary to device 0 OOMed the whole-layer load deterministically on the rig whose device 0 drives the
// desktop (the report's §3.3 - device 0 there has ~13.7 GB free against the ~12.6 GB primary shard plus KV,
// contexts and pools).
model::RuntimeOptions options(const std::filesystem::path& dir, int primary, int second) {
  model::RuntimeOptions o;
  o.model_dir = dir;
  o.max_ctx = 4096;
  o.dense_fp8 = true;
  o.kv_fp8 = true;
  o.device = primary;
  o.second_gpu = second;
  for (int l = 19; l < model::EXPERT_RESIDENCY_LAYERS; ++l) o.expert_residency.split[l] = 0;
  return o;
}

}  // namespace

int main() {
  if (skip_without_gpu()) return kSkip;
  int devices = 0;
  OBLINFER_TEST_CUDA(cudaGetDeviceCount(&devices));
  if (devices < 2) {
    std::printf("skip: needs two CUDA devices, found %d\n", devices);
    return kSkip;
  }
  if (std::getenv("OBLINFER_RESIDENCY_TEST") == nullptr) {
    std::printf("skip: set OBLINFER_RESIDENCY_TEST=1 (loads the whole model, ~16.5 GB across both cards)\n");
    return kSkip;
  }
  // Pin the drafter's fallback seed (the hook in model/generator.cpp): before it the spec arm re-seeded
  // from std::random_device per generate, so the spec/acceptance rows moved with the seed, not the engine
  // (det2 probe plan H4). Fresh processes of this binary must now print identical spec lines.
  setenv("OBLINFER_SEED", "7", 1);
  const std::filesystem::path dir = OBLINFER_MODEL_DIR;
  if (!std::filesystem::exists(dir / "mtp.safetensors")) {
    std::printf("SKIP: model dir not set or incomplete - no mtp.safetensors in %s (configure the real "
                "checkpoint with -DOBLINFER_TEST_MODEL_DIR=<dir>, or export OBLINFER_MODEL_DIR before "
                "configuring)\n",
                dir.c_str());
    return kSkip;
  }
  int primary = 0, second = 0;
  if (!choose_two_gpu_profile(devices, primary, second)) return kSkip;

  const int tokens = 16;
  std::vector<std::int32_t> spec_out, plain_out;
  model::GenerateStats spec;
  {
    model::RuntimeOptions o = options(dir, primary, second);
    o.spec = true;
    auto gen = generator_or_skip(o);
    spec = run(*gen, tokens, spec_out);
  }
  {
    model::RuntimeOptions o = options(dir, primary, second);
    o.spec = false;
    auto gen = generator_or_skip(o);
    run(*gen, tokens, plain_out);
  }
  // a second fresh plain generator on the same checkpoint: cross-instance equality (the report's
  // mitigation 3). Before FIX-A the prefill FP8 GEMM algo was a per-instance wall-time lottery, so this
  // line, not the spec-vs-plain count, is the falsifiable determinism receipt.
  std::vector<std::int32_t> plain2_out;
  {
    model::RuntimeOptions o = options(dir, primary, second);
    o.spec = false;
    auto gen = generator_or_skip(o);
    run(*gen, tokens, plain2_out);
  }
  // a second fresh spec generator under the pinned seed: with the seed fixed, ids and acceptance counts
  // are engine-determined, so this equality is a determinism receipt; without the pin it was the historic
  // seed lottery the H4 rows confounded.
  std::vector<std::int32_t> spec2_out;
  model::GenerateStats spec2;
  {
    model::RuntimeOptions o = options(dir, primary, second);
    o.spec = true;
    auto gen = generator_or_skip(o);
    spec2 = run(*gen, tokens, spec2_out);
  }
  auto show = [](const char* name, const std::vector<std::int32_t>& v) {
    std::printf("%s:", name);
    for (std::int32_t t : v) std::printf(" %d", t);
    std::printf("\n");
  };
  show("spec", spec_out);
  show("plain", plain_out);
  show("plain2", plain2_out);
  show("spec2", spec2_out);
  std::printf("spec: %d rounds, %d accepted\n", spec.spec_rounds, spec.spec_accepted);
  std::printf("spec2: %d rounds, %d accepted\n", spec2.spec_rounds, spec2.spec_accepted);
  expect(plain2_out == plain_out, "two fresh plain generators emit the same ids");
  expect(spec2_out == spec_out, "two fresh spec generators at the pinned seed emit the same ids");

  expect(spec_out.size() == std::size_t(tokens) && plain_out.size() == std::size_t(tokens),
         "both runs emit the token budget");
  // The accounting of SpecLoop::generate (native/src/arch/inkling/model/spec.cpp): `out` is seeded with the
  // anchor itself (:154) and each round emits its accepted drafts + its one next token; the emit sits at the
  // TOP of the loop while `++rounds; accepted += acc` sit at its bottom (:206-218 vs :330-331), so the round
  // whose emit reaches the budget leaves through `break` uncounted. The counted rounds therefore account for
  // every emitted token:  rounds + accepted + 1 == emitted,  with `>` only if that last round ran past the
  // budget (its surplus is not emitted). The old check `rounds + accepted >= tokens` omitted the seed anchor:
  // identically false on a budget-exact run (measured 15 == tokens - 1 in 4/4 runs of three binaries, the
  // report's "second, independent defect") - unsatisfiable by construction, a test bug, never an engine
  // signal. It still catches a loop that never counts its rounds.
  expect(spec.spec_rounds > 0 && spec.spec_rounds + spec.spec_accepted + 1 >= int(spec_out.size()),
         "the speculative loop ran its rounds on the two-device verify step");
  int same = 0;
  for (std::size_t i = 0; i < spec_out.size() && i < plain_out.size(); ++i) same += spec_out[i] == plain_out[i];
  std::printf("positions equal to plain decode: %d of %d\n", same, tokens);
  // a width-2/4/8 verify rounds differently from the width-1 step, so one near tie may move (and everything
  // after it); a broken step moves most of the continuation
  expect(same >= tokens - 1, "greedy speculative decoding walks the plain decode's tokens");
  std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "OK", g_failures);
  return g_failures ? 1 : 0;
}
