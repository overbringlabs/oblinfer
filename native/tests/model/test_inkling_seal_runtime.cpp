// SealKV runtime gate (P-20261207-05 S3c-3/S3d): the synthetic model with seal4 ON.
// Graph replay equals the eager step bit for bit; two identical width-1 chains are identical;
// the prompt checkpoint round trip restores bit for bit (the checkpoint carries the true-frame
// regions + counters - the sealed blocks need nothing, see runtime.cpp's seal_checkpoint_tensors);
// conversation parking (checkpoint + seal-region rows) restores a continuation bit for bit after
// another conversation overwrote every region; and the spec rollback (snapshot/restore) is
// position-gated by the kDelta guard - stale sealed bytes above the restored boundary are
// ignored by the reader and re-packed by the step, so no seal state is rolled back.
#include "common/test_util.h"
#include "synthetic_model.h"

#include "model/runtime.h"

#include "oblinfer/generator.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::model;
using oblinfer::test::synth::synthetic_weights;

namespace {

constexpr int kVocab = oblinfer::test::synth::kVocab;

bool report(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
  return ok;
}

std::vector<float> logits_row(Runtime& rt, int m, int row) {
  const std::size_t stride = std::size_t(rt.weights().unembed.rows());
  std::vector<float> h(kVocab);
  OBLINFER_TEST_CUDA(cudaMemcpyAsync(h.data(),
                                     static_cast<const float*>(rt.buffers(m).logits.data) + row * stride,
                                     kVocab * 4, cudaMemcpyDeviceToHost, rt.stream()));
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(rt.stream()));
  return h;
}

bool finite(const std::vector<float>& v) {
  for (float x : v)
    if (!(x == x) || x > 1e30f || x < -1e30f) return false;
  return true;
}

bool run_seal() {
  RuntimeOptions opt;
  opt.max_ctx = 2048;
  opt.spec = true;
  opt.kv_fp8 = true;
  opt.kv_seal_b = 4;
  cudaStream_t s0;
  OBLINFER_TEST_CUDA(cudaStreamCreate(&s0));
  Weights w = synthetic_weights(s0);
  std::fprintf(stderr, "[sealrt] Runtime ctor (seal4)\n");
  Runtime rt(opt, std::move(w), load_ablation({}));
  std::fprintf(stderr, "[sealrt] Runtime ctor done\n");
  OBLINFER_TEST_CUDA(cudaStreamDestroy(s0));
  const cudaStream_t s = rt.stream();
  const std::int32_t toks[8] = {11, 523, 7, 4000, 19, 2048, 3, 77};
  bool ok = true;

  // 1. graph replay == the eager step, bit for bit (the seal mirror + step launch are captured too)
  reset_state(rt.state(), s);
  {
    std::fprintf(stderr, "[sealrt] case1 snapshot\n");
    const Runtime::Snapshot snap = rt.snapshot();
    std::fprintf(stderr, "[sealrt] case1 eager\n");
    rt.set_inputs({toks, 1}, 0);
    rt.run_step_eager(1);
    std::fprintf(stderr, "[sealrt] case1 eager logits\n");
    const auto eager = logits_row(rt, 1, 0);
    std::fprintf(stderr, "[sealrt] case1 restore\n");
    rt.restore(snap);
    std::fprintf(stderr, "[sealrt] case1 graph\n");
    rt.set_inputs({toks, 1}, 0);
    rt.run_step(1);
    std::fprintf(stderr, "[sealrt] case1 graph logits\n");
    const auto graph = logits_row(rt, 1, 0);
    ok &= report(finite(eager) && eager == graph, "seal4: graph replay equals the eager step");
  }

  // 2. determinism: two identical width-1 chains agree bit for bit
  std::fprintf(stderr, "[sealrt] case2\n");
  std::vector<float> a, b;
  for (int pass = 0; pass < 2; ++pass) {
    auto& out = pass ? b : a;
    reset_state(rt.state(), s);
    for (int i = 0; i < 64; ++i) {
      rt.decode_logits(toks[i % 8], i);
      const auto row = logits_row(rt, 1, 0);
      out.insert(out.end(), row.begin(), row.end());
    }
  }
  ok &= report(a == b && finite(a), "seal4: two identical chains agree bit for bit");

  // 3. rollback needs no seal state: snapshot at 40, decode past it, restore, continue - the
  //    continuation equals the never-rolled-back chain (the kDelta guard keeps sealed bytes)
  std::fprintf(stderr, "[sealrt] case3\n");
  {
    reset_state(rt.state(), s);
    for (int i = 0; i < 40; ++i) rt.decode_logits(toks[i % 8], i);
    const Runtime::Snapshot snap = rt.snapshot();
    for (int i = 40; i < 56; ++i) rt.decode_logits(toks[(i * 5 + 3) % 8], i);  // rejected round
    rt.restore(snap);
    std::vector<float> got;
    for (int i = 40; i < 56; ++i) {
      rt.decode_logits(toks[i % 8], i);
      const auto row = logits_row(rt, 1, 0);
      got.insert(got.end(), row.begin(), row.end());
    }
    std::vector<float> want(a.begin() + 40 * kVocab, a.begin() + 56 * kVocab);  // the chain's 40..56
    ok &= report(got.size() == want.size() && got == want,
                 "seal4: rollback to a snapshot continues exactly the never-rolled-back chain");
  }

  // 4. prompt checkpoint round trip: save at 1100 (the rings wrapped long ago), decode 20 more,
  //    restore, decode 20 - bit-identical to the saved continuation
  std::fprintf(stderr, "[sealrt] case4\n");
  std::vector<float> want4;
  {
    reset_state(rt.state(), s);
    for (int i = 0; i < 1100; ++i) rt.decode_logits(toks[i % 8], i);
    std::fprintf(stderr, "[sealrt] case4 decoded 1100\n");
    DeviceBuffer ck(rt.checkpoint_bytes());
    rt.save_checkpoint(ck.p);
    std::fprintf(stderr, "[sealrt] case4 saved\n");
    for (int i = 1100; i < 1120; ++i) {
      rt.decode_logits(toks[i % 8], i);
      const auto row = logits_row(rt, 1, 0);
      want4.insert(want4.end(), row.begin(), row.end());
    }
    rt.restore_checkpoint(ck.p);
    std::fprintf(stderr, "[sealrt] case4 restored\n");
    std::vector<float> got;
    for (int i = 1100; i < 1120; ++i) {
      rt.decode_logits(toks[i % 8], i);
      const auto row = logits_row(rt, 1, 0);
      got.insert(got.end(), row.begin(), row.end());
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "seal4: checkpoint round trip restores bit for bit (%.1f MB carried)",
                  double(rt.checkpoint_bytes()) / 1e6);
    ok &= report(got == want4, buf);
  }

  // 5. conversation parking (the test_runtime 8b discipline under seal): A decodes to n and
  //    parks (checkpoint + seal rows [0, n)); B overwrites every region; A's continuation after
  //    the restore is bit-identical to the parked one
  std::fprintf(stderr, "[sealrt] case5\n");
  {
    const int n = 1100, more = 20;
    auto run_a = [&](int from, int to, std::vector<float>* out) {
      for (int i = from; i < to; ++i) {
        rt.decode_logits(toks[i % 8], i);
        if (out) {
          const auto row = logits_row(rt, 1, 0);
          out->insert(out->end(), row.begin(), row.end());
        }
      }
    };
    reset_state(rt.state(), s);
    run_a(0, n, nullptr);
    std::vector<float> want5, got;
    run_a(n, n + more, &want5);
    reset_state(rt.state(), s);
    run_a(0, n, nullptr);
    DeviceBuffer ck(rt.checkpoint_bytes()), rows(rt.full_rows_bytes(n));
    rt.save_checkpoint(ck.p);
    rt.save_full_rows(rows.p, n);
    reset_state(rt.state(), s);
    for (int i = 0; i < 1500; ++i) rt.decode_logits(toks[(3 * i + 1) % 8], i);
    rt.restore_checkpoint(ck.p);
    rt.restore_full_rows(rows.p, n);
    run_a(n, n + more, &got);
    char buf[200];
    std::snprintf(buf, sizeof buf,
                  "seal4: parked conversation restores bit for bit after an overwrite (%.1f KB per position)",
                  double(rt.full_rows_bytes(n)) / n / 1e3);
    ok &= report(got.size() == want5.size() && got == want5, buf);
  }

  return ok;
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);  // breadcrumbs survive a crash
  if (cudaSetDevice(0) != cudaSuccess || cudaFree(0) != cudaSuccess) {
    std::printf("INFO no CUDA device: gate skipped\n");
    return 77;
  }
  std::fprintf(stderr, "[sealrt] construct\n");
  const bool ok = run_seal();
  std::fprintf(stderr, "[sealrt] done\n");
  std::printf(ok ? "model_inkling_seal_runtime PASS\n" : "model_inkling_seal_runtime FAIL\n");
  return ok ? 0 : 1;
}
