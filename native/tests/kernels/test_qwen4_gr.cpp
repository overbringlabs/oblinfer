// Gated residual (hyper-connection) decode kernels of the Qwen4-35B-A3B against FP64 oracles: the mix
// (per-stream RMSNorm -> silu bottleneck -> sigmoid gate -> mean over streams -> per-stream injection)
// and the write-back (2*sigmoid-centred weights into every stream). basalt gr_parity's catalogue of
// "details a prose reading gets wrong" is encoded as switches on the oracle: each rival reading must
// differ materially from the model's on a fixture, so a refactor cannot slide onto a rival that still
// passes. The zero-injection-is-a-plain-add property is asserted exactly. The CUDA half skips off sm_120.
#include "common/test_util.h"

#include "arch/qwen4/kernels/gr/gr.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace oblinfer::test;

namespace {

namespace gr = oblinfer::arch::qwen4::kernels;

bool have_matching_gpu() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
    std::printf("skip CUDA comparison: no CUDA device\n");
    return false;
  }
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  if (p.major != 12 || p.minor != 0) {
    std::printf("skip CUDA comparison: %s is sm_%d%d, the kernel builds for sm_120a\n", p.name, p.major,
                p.minor);
    return false;
  }
  return true;
}

std::vector<double> widen(const std::vector<float>& v) {
  std::vector<double> r(v.size());
  for (size_t i = 0; i < v.size(); ++i) r[i] = double(v[i]);
  return r;
}

bool compare(const char* tag, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
  double worst = 0.0, rms = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    worst = std::max(worst, std::fabs(double(got[i]) - ref[i]));
    rms += ref[i] * ref[i];
  }
  rms = std::sqrt(rms / double(ref.size()));
  const double ratio = worst / (rms > 1e-12 ? rms : 1.0);
  const bool ok = ratio <= tol;
  std::printf("%s %s: max_abs=%.3e rms(ref)=%.3e ratio=%.3e (tol %.1e)\n", ok ? "PASS" : "FAIL", tag, worst,
              rms, ratio, tol);
  return ok;
}

// The inverse gate: two readings of the same fixture must differ by AT LEAST min_ratio, or the fixture
// does not discriminate the rival reading and the equivalence gates would pass against it too.
bool differs(const char* tag, const std::vector<float>& got, const std::vector<double>& ref,
             double min_ratio) {
  double worst = 0.0, rms = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    worst = std::max(worst, std::fabs(double(got[i]) - ref[i]));
    rms += ref[i] * ref[i];
  }
  rms = std::sqrt(rms / double(ref.size()));
  const double ratio = worst / (rms > 1e-12 ? rms : 1.0);
  const bool ok = ratio >= min_ratio;
  std::printf("%s %s differs: max_abs=%.3e rms(ref)=%.3e ratio=%.3e (min %.1e)\n", ok ? "PASS" : "FAIL",
              tag, worst, rms, ratio, min_ratio);
  return ok;
}

struct Fixture {
  gr::GrShapes s;
  std::vector<float> R, block_out;
  std::vector<__nv_bfloat16> w_norm, w_down, w_up, w_inject;
  bool use_inject = true;
};

// Fan-in-scaled random weights so the gate stays in its responsive range (unit-variance weights would
// saturate sigmoid to 0/1 and hide structural errors); gamma stored as raw w around 0, like the export.
Fixture make_fixture(unsigned seed, long long n_embd, long long hc, long long hc_lr) {
  Fixture f;
  f.s = {n_embd, hc, hc_lr};
  const long long hn = hc * n_embd;
  Rng rng(seed);
  f.R.resize(size_t(hn));
  f.block_out.resize(size_t(n_embd));
  f.w_norm.resize(size_t(hn));
  f.w_down.resize(size_t(hc_lr) * size_t(hn));
  f.w_up.resize(size_t(hn) * size_t(hc_lr));
  f.w_inject.resize(size_t(hc) * size_t(hn));
  for (auto& v : f.R) v = float(rng.normal());
  for (auto& v : f.block_out) v = float(rng.normal());
  for (auto& v : f.w_norm) v = float_to_bf16(float(0.1 * rng.normal()));  // raw w; kernel adds the one
  for (auto& v : f.w_down) v = float_to_bf16(float(rng.normal() / std::sqrt(double(hn))));
  for (auto& v : f.w_up) v = float_to_bf16(float(rng.normal() / std::sqrt(double(hc_lr))));
  for (auto& v : f.w_inject) v = float_to_bf16(float(rng.normal() / std::sqrt(double(hn))));
  return f;
}

bool run_read(const Fixture& f, std::vector<float>& mixed, std::vector<float>& inject) {
  const long long hn = f.s.hc * f.s.n_embd;
  mixed.assign(size_t(f.s.n_embd), 0.0f);
  inject.assign(f.use_inject ? size_t(f.s.hc) : 0, 0.0f);
  float *d_R = nullptr, *d_mixed = nullptr, *d_inject = nullptr, *d_block = nullptr;
  __nv_bfloat16 *d_norm = nullptr, *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
  char* d_ws = nullptr;
  auto alloc = [&](void** p, size_t bytes) {
    return cudaMalloc(p, bytes) == cudaSuccess;
  };
  if (!alloc((void**)&d_R, size_t(hn) * 4) || !alloc((void**)&d_mixed, size_t(f.s.n_embd) * 4) ||
      !alloc((void**)&d_block, size_t(f.s.n_embd) * 4))
    return false;
  if (!alloc((void**)&d_norm, size_t(hn) * 2) || !alloc((void**)&d_down, f.w_down.size() * 2) ||
      !alloc((void**)&d_up, f.w_up.size() * 2))
    return false;
  if (f.use_inject && !alloc((void**)&d_inj, f.w_inject.size() * 2)) return false;
  if (!alloc((void**)&d_inject, (f.use_inject ? size_t(f.s.hc) : 0) * 4 + 16)) return false;
  const size_t ws_bytes = gr::gr_workspace_bytes(f.s);
  if (!alloc((void**)&d_ws, ws_bytes)) return false;
  gr::GrWorkspace ws;
  gr::gr_workspace_init(f.s, d_ws, ws);

  cudaMemcpy(d_R, f.R.data(), size_t(hn) * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_norm, f.w_norm.data(), size_t(hn) * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_down, f.w_down.data(), f.w_down.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_up, f.w_up.data(), f.w_up.size() * 2, cudaMemcpyHostToDevice);
  if (f.use_inject) cudaMemcpy(d_inj, f.w_inject.data(), f.w_inject.size() * 2, cudaMemcpyHostToDevice);

  gr::GrReadArgs args;
  args.R = d_R;
  args.w_norm = d_norm;
  args.w_down = d_down;
  args.w_up = d_up;
  args.w_inject = f.use_inject ? d_inj : nullptr;
  args.eps = 1e-6f;
  args.shapes = f.s;
  args.ws = &ws;
  args.mixed = d_mixed;
  args.inject = f.use_inject ? d_inject : nullptr;
  const cudaError_t e = gr::gr_read(args, 0);
  if (e != cudaSuccess) {
    std::printf("FAIL gr_read launch: %s\n", cudaGetErrorString(e));
    return false;
  }
  cudaDeviceSynchronize();
  cudaMemcpy(mixed.data(), d_mixed, size_t(f.s.n_embd) * 4, cudaMemcpyDeviceToHost);
  if (f.use_inject) cudaMemcpy(inject.data(), d_inject, size_t(f.s.hc) * 4, cudaMemcpyDeviceToHost);
  cudaFree(d_R);
  cudaFree(d_mixed);
  cudaFree(d_block);
  cudaFree(d_norm);
  cudaFree(d_down);
  cudaFree(d_up);
  cudaFree(d_inj);
  cudaFree(d_inject);
  cudaFree(d_ws);
  return true;
}

// Device gr_read + gr_write over a fixture, versus the oracle readings. tol gates the fp32-vs-fp64
// reduction noise; the rival catalogue below is what keeps the tolerance honest.
bool case_read_write(const char* tag, const Fixture& f, bool use_inject, double tol) {
  Fixture g = f;
  g.use_inject = use_inject;
  std::vector<float> mixed, inject, R_out;
  if (!run_read(g, mixed, inject)) return false;

  gr::GrReadArgs oargs;
  oargs.R = g.R.data();
  oargs.w_norm = g.w_norm.data();
  oargs.w_down = g.w_down.data();
  oargs.w_up = g.w_up.data();
  oargs.w_inject = use_inject ? g.w_inject.data() : nullptr;
  oargs.eps = 1e-6f;
  oargs.shapes = g.s;
  std::vector<float> o_mixed(size_t(g.s.n_embd)), o_inject(use_inject ? size_t(g.s.hc) : 0);
  gr::gr_read_oracle(oargs, {}, o_mixed.data(), use_inject ? o_inject.data() : nullptr);

  bool ok = compare((std::string(tag) + " mixed").c_str(), mixed, widen(o_mixed), tol);
  if (use_inject) ok &= compare((std::string(tag) + " inject").c_str(), inject, widen(o_inject), tol);

  // Write-back over the device injection. The final mixer (use_inject=false) has no write-back - inject
  // is untouched and there is nothing to compare - so skip the device and oracle write paths entirely
  // (copying an empty inject buffer would also poison the error state with an invalid-value memcpy).
  if (!use_inject) return ok;
  const long long hn = g.s.hc * g.s.n_embd;
  float *d_R = nullptr, *d_block = nullptr, *d_inj = nullptr, *d_out = nullptr;
  cudaMalloc((void**)&d_R, size_t(hn) * 4);
  cudaMalloc((void**)&d_block, size_t(g.s.n_embd) * 4);
  cudaMalloc((void**)&d_inj, size_t(g.s.hc) * 4);
  cudaMalloc((void**)&d_out, size_t(hn) * 4);
  cudaMemcpy(d_R, g.R.data(), size_t(hn) * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_block, g.block_out.data(), size_t(g.s.n_embd) * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_inj, inject.data(), size_t(g.s.hc) * 4, cudaMemcpyHostToDevice);
  gr::GrWriteArgs wargs;
  wargs.R = d_R;
  wargs.block_out = d_block;
  wargs.inject = d_inj;
  wargs.shapes = g.s;
  wargs.R_out = d_out;
  if (gr::gr_write(wargs, 0) != cudaSuccess) {
    std::printf("FAIL %s gr_write launch\n", tag);
    return false;
  }
  cudaDeviceSynchronize();
  R_out.resize(size_t(hn));
  cudaMemcpy(R_out.data(), d_out, size_t(hn) * 4, cudaMemcpyDeviceToHost);
  cudaFree(d_R);
  cudaFree(d_block);
  cudaFree(d_inj);
  cudaFree(d_out);

  gr::GrWriteArgs ores;
  ores.R = g.R.data();
  ores.block_out = g.block_out.data();
  ores.inject = o_inject.data();
  ores.shapes = g.s;
  std::vector<float> o_out(static_cast<size_t>(hn));
  ores.R_out = o_out.data();
  gr::gr_write_cpu(ores);
  ok &= compare((std::string(tag) + " R_out").c_str(), R_out, widen(o_out), tol);
  return ok;
}

}  // namespace

int main() {
  bool ok = true;

  // Workspace contract: sized, carveable, 16-byte aligned, non-overlapping regions.
  {
    const gr::GrShapes s{2560, 4, 320};
    const size_t bytes = gr::gr_workspace_bytes(s);
    gr::GrWorkspace w{};
    gr::gr_workspace_init(s, nullptr, w);
    ok &= w.bytes == bytes && bytes > 0;
    std::printf("%s workspace sizing: %zu bytes\n", w.bytes == bytes && bytes > 0 ? "PASS" : "FAIL", bytes);
    void* base = nullptr;
    if (cudaMalloc(&base, bytes) == cudaSuccess) {
      gr::gr_workspace_init(s, base, w);
      auto aligned16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
      const bool geo = aligned16(w.xn) && aligned16(w.gated) && aligned16(w.lo) && w.xn < w.gated &&
                       w.gated < w.lo;
      ok &= geo;
      std::printf("%s workspace carve: xn=%p gated=%p lo=%p\n", geo ? "PASS" : "FAIL", (void*)w.xn,
                  (void*)w.gated, (void*)w.lo);
      cudaFree(base);
    }
  }

  if (!have_matching_gpu()) {
    std::printf(ok ? "ALL PASS\n" : "FAILURES\n");
    return ok ? 0 : 1;
  }

  // Small irregular geometry, then the checkpoint's real one.
  ok &= case_read_write("small 64/3/17", make_fixture(101, 64, 3, 17), true, 1e-3);
  ok &= case_read_write("real 2560/4/320", make_fixture(102, 2560, 4, 320), true, 1e-3);

  // The FINAL mixer has no write-back: w_inject null, inject untouched, mixed still gated.
  {
    Fixture f = make_fixture(103, 64, 3, 17);
    f.use_inject = false;
    ok &= case_read_write("final mixer (null inject)", f, false, 1e-3);
  }

  // Zero injection is a plain residual add: 2*sigmoid(0) = 1 exactly, so R_out == R + block_out bitwise.
  {
    Fixture f = make_fixture(104, 64, 3, 17);
    std::vector<float> inject(size_t(f.s.hc), 0.0f);
    const long long hn = f.s.hc * f.s.n_embd;
    float *d_R = nullptr, *d_block = nullptr, *d_inj = nullptr, *d_out = nullptr;
    cudaMalloc((void**)&d_R, size_t(hn) * 4);
    cudaMalloc((void**)&d_block, size_t(f.s.n_embd) * 4);
    cudaMalloc((void**)&d_inj, size_t(f.s.hc) * 4);
    cudaMalloc((void**)&d_out, size_t(hn) * 4);
    cudaMemcpy(d_R, f.R.data(), size_t(hn) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_block, f.block_out.data(), size_t(f.s.n_embd) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_inj, inject.data(), size_t(f.s.hc) * 4, cudaMemcpyHostToDevice);
    gr::GrWriteArgs a;
    a.R = d_R;
    a.block_out = d_block;
    a.inject = d_inj;
    a.shapes = f.s;
    a.R_out = d_out;
    ok &= gr::gr_write(a, 0) == cudaSuccess;
    cudaDeviceSynchronize();
    std::vector<float> out(static_cast<size_t>(hn));
    cudaMemcpy(out.data(), d_out, size_t(hn) * 4, cudaMemcpyDeviceToHost);
    double worst = 0.0;
    for (long long c = 0; c < f.s.hc; ++c)
      for (long long j = 0; j < f.s.n_embd; ++j)
        worst = std::max(worst, std::fabs(double(out[c * f.s.n_embd + j] - (f.R[c * f.s.n_embd + j] + f.block_out[j]))));
    const bool exact = worst == 0.0;
    ok &= exact;
    std::printf("%s zero injection is a plain add: max_abs=%.3e\n", exact ? "PASS" : "FAIL", worst);
    cudaFree(d_R);
    cudaFree(d_block);
    cudaFree(d_inj);
    cudaFree(d_out);
  }

  // The rival-reading catalogue: each flipped reading of the oracle must differ materially from the
  // model's on the real-geometry fixture, or the equivalence gates above would pass against the rival.
  {
    const Fixture f = make_fixture(105, 2560, 4, 320);
    gr::GrReadArgs a;
    a.R = f.R.data();
    a.w_norm = f.w_norm.data();
    a.w_down = f.w_down.data();
    a.w_up = f.w_up.data();
    a.w_inject = f.w_inject.data();
    a.eps = 1e-6f;
    a.shapes = f.s;
    std::vector<float> want(size_t(f.s.n_embd)), rival(size_t(f.s.n_embd));
    std::vector<float> junk_inject(size_t(f.s.hc));
    gr::gr_read_oracle(a, {}, want.data(), junk_inject.data());
    struct { const char* tag; gr::GrOracleReading reading; double min_ratio; } rivals[] = {
        {"whole-stack norm", {false, true, false, false, false}, 1e-2},
        {"/hc outside silu", {true, false, false, false, false}, 1e-2},
        {"silu/sigmoid swapped", {true, true, true, false, false}, 1e-2},
        {"sum over streams", {true, true, false, true, false}, 1e-2},
        // BF16 activations are SUBTLY different (~1e-3), not structurally: the scalar fixture below is
        // what pins the device to the fp32 contract, this only proves the fixture sees the difference.
        {"bf16 activations", {true, true, false, false, true}, 3e-4},
    };
    for (const auto& r : rivals) {
      gr::gr_read_oracle(a, r.reading, rival.data(), nullptr);
      ok &= differs(r.tag, rival, widen(want), r.min_ratio);
    }
  }

  // Activation precision, isolated: R=1 and eps=0 make xn=gamma exactly (no reduction-order ambiguity),
  // and single-product diagonal weights leave lo's BF16 rounding as the only observable. The device must
  // sit on the fp32 contract: it matches the fp64 oracle to ~1e-7 and is materially away from the
  // BF16-activation oracle.
  {
    const gr::GrShapes s{8, 2, 2};
    const long long hn = 16;
    Fixture f;
    f.s = s;
    f.R.assign(size_t(hn), 1.0f);
    f.block_out.assign(size_t(8), 0.0f);
    f.w_norm.assign(size_t(hn), float_to_bf16(0.0f));  // w=0: gamma is exactly one (1 + w), xn = rmsnorm
    f.w_down.assign(size_t(2) * size_t(hn), float_to_bf16(0.0f));
    for (int k = 0; k < 2; ++k) f.w_down[size_t(k) * size_t(hn) + k] = float_to_bf16(8.0f);
    f.w_up.assign(size_t(hn) * 2, float_to_bf16(0.0f));
    for (long long i = 0; i < hn; ++i) f.w_up[size_t(i) * 2 + size_t(i % 2)] = float_to_bf16(1.0f);
    f.w_inject.assign(size_t(2) * size_t(hn), float_to_bf16(0.0f));
    f.w_inject[0] = float_to_bf16(0.5f);
    f.w_inject[size_t(hn) + 0] = float_to_bf16(0.5f);
    f.use_inject = true;

    std::vector<float> mixed, inject;
    if (!run_read(f, mixed, inject)) return false;
    gr::GrReadArgs a;
    a.R = f.R.data();
    a.w_norm = f.w_norm.data();
    a.w_down = f.w_down.data();
    a.w_up = f.w_up.data();
    a.w_inject = f.w_inject.data();
    a.eps = 0.0f;
    a.shapes = s;
    std::vector<float> m32(size_t(8)), i32(2), m16(size_t(8));
    gr::gr_read_oracle(a, {}, m32.data(), i32.data());
    gr::gr_read_oracle(a, gr::GrOracleReading{true, true, false, false, true}, m16.data(), nullptr);
    ok &= compare("scalar fp32 contract (mixed)", mixed, widen(m32), 1e-5);
    ok &= compare("scalar fp32 contract (inject)", inject, widen(i32), 1e-5);
    ok &= differs("scalar bf16-activation rival", mixed, widen(m16), 1e-5);
  }

  std::printf(ok ? "ALL PASS\n" : "FAILURES\n");
  return ok ? 0 : 1;
}