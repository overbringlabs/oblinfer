// Qwen4-35B-A3B PLE host path: FP8 E4M3 dequant bitwise against the host reference (device rows,
// host-mapped rows, subnormal/edge codes), the fused device-side hash + gather bitwise against
// ngram_row_ids + dequant (host and device history paths, the eos-clamped h2 included), the gated
// mixer against the FP64 oracle with the rival bf16-activation switch, and the conv-state fold
// semantics (commit, record-only, clamp, warm taps). The CUDA half skips off sm_120.
#include "common/test_util.h"

#include "arch/qwen4/kernels/ple/ple.h"
#include "arch/qwen4/model/ple_store.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace oblinfer::test;

namespace {

namespace pk = oblinfer::arch::qwen4::kernels;
namespace q4 = oblinfer::arch::qwen4;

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

std::vector<double> bf16_widen(const std::vector<__nv_bfloat16>& v) {
  std::vector<double> r(v.size());
  for (size_t i = 0; i < v.size(); ++i) r[i] = bf16_to_float(v[i]);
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

// The bf16-output gate: the device's fp32 chain and the oracle's FP64 chain can land on adjacent
// bf16 values where the exact result crosses a rounding boundary (expf/sqrtf and the block-sum
// order are not IEEE-identical to the double path), and a 1-ulp gv flip cascades through
// c = gv*rc*nc into a second ulp. Two ulps is therefore the noise floor; anything wider is a
// real defect. The flip BUDGET keeps the gate discriminating: the rival reading re-rounds every
// element, so it flips a large fraction of the tensor, not a measured handful (~316 of 524288
// at T=64, zero at T=1/8).
bool compare_bf16(const char* tag, const std::vector<__nv_bfloat16>& got,
                  const std::vector<__nv_bfloat16>& ref, size_t flip_budget) {
  size_t flips = 0, worst = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    std::uint16_t a = 0, b = 0;
    std::memcpy(&a, &got[i], 2);
    std::memcpy(&b, &ref[i], 2);
    const size_t la = a & 0x7fffu, lb = b & 0x7fffu;
    const size_t d = ((a >> 15) == (b >> 15)) ? (la > lb ? la - lb : lb - la) : la + lb;
    if (d > 0) ++flips;
    worst = std::max(worst, d);
  }
  const bool ok = worst <= 2 && flips <= flip_budget;
  std::printf("%s %s: flips=%zu of %zu worst_ulp=%zu (budget %zu)\n", ok ? "PASS" : "FAIL", tag,
              flips, ref.size(), worst, flip_budget);
  return ok;
}

bool check(const char* tag, bool cond) {
  std::printf("%s %s\n", cond ? "PASS" : "FAIL", tag);
  return cond;
}

// --------------------------------------------------------------------------- dequant

bool dequant_bitwise() {
  constexpr int T = 65;  // 64 random rows + 1 edge-code row
  std::vector<std::uint8_t> rows(size_t(T) * q4::PLE_EMBED_DIM);
  Rng rng(11);
  for (auto& b : rows) {
    std::uint8_t v = std::uint8_t(rng.next());
    if ((v & 0x7F) == 0x7F) v = std::uint8_t((v & 0x80) | 0x7E);  // NaN codes: not part of the contract
    b = v;
  }
  // Edge codes: zero, subnormal boundary, min/max normals, sign flips.
  const std::uint8_t edge[16] = {0x00, 0x01, 0x07, 0x08, 0x7E, 0x80, 0x81, 0xFE,
                                 0x02, 0x0F, 0x70, 0x88, 0x03, 0x76, 0x86, 0x04};
  for (int i = 0; i < q4::PLE_EMBED_DIM; ++i) {
    rows[size_t(T - 1) * q4::PLE_EMBED_DIM + i] = edge[i % 16];
  }

  const float scale = 0.0137f;
  std::vector<__nv_bfloat16> ref(size_t(T) * q4::PLE_EMBED_DIM);
  pk::ple_dequant_ref(rows.data(), T, scale, ref.data());

  bool ok = true;
  DeviceArray<std::uint8_t> d_rows(rows);
  DeviceArray<__nv_bfloat16> d_E(size_t(T) * q4::PLE_EMBED_DIM);
  cudaError_t e = pk::ple_dequant(d_rows.ptr, T, scale, d_E.ptr, nullptr);
  if (e != cudaSuccess) {
    std::printf("FAIL dequant device rows: %s\n", cudaGetErrorString(e));
    return false;
  }
  std::vector<__nv_bfloat16> got = d_E.download();
  const bool bits_ok = std::memcmp(got.data(), ref.data(), got.size() * sizeof(__nv_bfloat16)) == 0;
  std::printf("%s dequant device rows bitwise (%d rows)\n", bits_ok ? "PASS" : "FAIL", T);
  ok &= bits_ok;

  // Host-mapped rows: the slice-4 host path itself - the kernel reads host memory via sys loads.
  void* hm = nullptr;
  if (cudaHostAlloc(&hm, rows.size(), cudaHostAllocMapped) != cudaSuccess) {
    std::printf("FAIL dequant: cudaHostAlloc\n");
    return false;
  }
  std::memcpy(hm, rows.data(), rows.size());
  DeviceArray<__nv_bfloat16> d_E2(size_t(T) * q4::PLE_EMBED_DIM);
  e = pk::ple_dequant(static_cast<const std::uint8_t*>(hm), T, scale, d_E2.ptr, nullptr);
  cudaFreeHost(hm);
  if (e != cudaSuccess) {
    std::printf("FAIL dequant host-mapped rows: %s\n", cudaGetErrorString(e));
    return false;
  }
  std::vector<__nv_bfloat16> got2 = d_E2.download();
  const bool hm_ok = std::memcmp(got2.data(), ref.data(), got2.size() * sizeof(__nv_bfloat16)) == 0;
  std::printf("%s dequant host-mapped rows bitwise\n", hm_ok ? "PASS" : "FAIL");
  ok &= hm_ok;

  // Misaligned rows / E are rejected without launching.
  e = pk::ple_dequant(reinterpret_cast<const std::uint8_t*>(d_rows.ptr + 1), T, scale, d_E.ptr,
                      nullptr);
  ok &= check("dequant misaligned rows rejected", e == cudaErrorInvalidValue);
  e = pk::ple_dequant(d_rows.ptr, T, scale, reinterpret_cast<__nv_bfloat16*>(d_E.ptr + 1), nullptr);
  ok &= check("dequant misaligned E rejected", e == cudaErrorInvalidValue);
  return ok;
}

// --------------------------------------------------------------------------- gather

bool gather_bitwise() {
  constexpr int T = 200;
  constexpr std::int64_t HEAD = 8192;  // rows per head (synthetic)
  q4::PleParams p;
  p.multipliers[0] = 97;
  p.multipliers[1] = 89;
  p.multipliers[2] = 83;
  for (int h = 0; h < q4::NGRAM_HEADS; ++h) {
    p.head_sizes[h] = HEAD;
    p.head_offsets[h] = HEAD * h;
  }
  p.eos = q4::EOS_TOKEN_ID;
  const std::int64_t total = HEAD * q4::NGRAM_HEADS;

  Rng rng(7);
  std::vector<std::int32_t> tokens(T);
  for (auto& t : tokens) t = std::int32_t(rng.next() % 240000);
  tokens[7] = q4::EOS_TOKEN_ID;  // forces the h2 clamp at t=8

  std::vector<std::uint8_t> table(size_t(total) * q4::NGRAM_ROW_BYTES);
  for (auto& b : table) {
    std::uint8_t v = std::uint8_t(rng.next());
    if ((v & 0x7F) == 0x7F) v = std::uint8_t((v & 0x80) | 0x7E);
    b = v;
  }

  // Host reference: ngram_row_ids + gather + the dequant reference.
  std::vector<std::uint64_t> ids(size_t(T) * q4::NGRAM_HEADS);
  q4::ngram_row_ids(p, tokens.data(), T, q4::NgramHistory::start(q4::EOS_TOKEN_ID), ids.data());
  std::vector<std::uint8_t> gathered(size_t(T) * q4::PLE_EMBED_DIM);
  for (int t = 0; t < T; ++t) {
    for (int h = 0; h < q4::NGRAM_HEADS; ++h) {
      const std::uint64_t row = ids[size_t(t) * q4::NGRAM_HEADS + h];
      std::memcpy(&gathered[size_t(t) * q4::PLE_EMBED_DIM + h * q4::NGRAM_ROW_BYTES],
                  &table[size_t(row) * q4::NGRAM_ROW_BYTES], q4::NGRAM_ROW_BYTES);
    }
  }
  const float scale = 0.0137f;
  std::vector<__nv_bfloat16> ref(size_t(T) * q4::PLE_EMBED_DIM);
  pk::ple_dequant_ref(gathered.data(), T, scale, ref.data());

  // The fixture must actually discriminate the eos clamp, or the bitwise gate below proves nothing
  // about it: tokens[7] == eos, so h2 at t=8 must be eos, not tokens[6].
  const std::int64_t mixed2 = std::int64_t(tokens[8]) * 97 ^ std::int64_t(q4::EOS_TOKEN_ID) * 89;
  const bool discriminates =
      (mixed2 ^ (std::int64_t(q4::EOS_TOKEN_ID) * 83)) != (mixed2 ^ (std::int64_t(tokens[6]) * 83));
  bool ok = check("gather fixture discriminates the eos clamp", discriminates);

  // Device: upload the table, gather + dequant over both history paths.
  DeviceArray<std::uint8_t> d_table(table);
  DeviceArray<std::int32_t> d_tokens(tokens);
  DeviceArray<__nv_bfloat16> d_E(size_t(T) * q4::PLE_EMBED_DIM);
  DeviceArray<__nv_bfloat16> d_E2(size_t(T) * q4::PLE_EMBED_DIM);
  DeviceArray<std::int32_t> d_hist(2);
  d_hist.upload({q4::EOS_TOKEN_ID, q4::EOS_TOKEN_ID});

  pk::PleDeviceTable tbl;
  tbl.data = d_table.ptr;
  for (int i = 0; i < 3; ++i) tbl.multipliers[i] = p.multipliers[i];
  for (int h = 0; h < q4::NGRAM_HEADS; ++h) {
    tbl.head_sizes[h] = p.head_sizes[h];
    tbl.head_offsets[h] = p.head_offsets[h];
  }
  tbl.eos = q4::EOS_TOKEN_ID;
  tbl.weight_scale = scale;

  cudaError_t e = pk::ple_gather_dequant(tbl, d_tokens.ptr, T, nullptr, q4::EOS_TOKEN_ID,
                                         q4::EOS_TOKEN_ID, d_E.ptr, nullptr);
  if (e != cudaSuccess) {
    std::printf("FAIL gather host-history path: %s\n", cudaGetErrorString(e));
    return false;
  }
  e = pk::ple_gather_dequant(tbl, d_tokens.ptr, T, d_hist.ptr, q4::EOS_TOKEN_ID, q4::EOS_TOKEN_ID,
                             d_E2.ptr, nullptr);
  if (e != cudaSuccess) {
    std::printf("FAIL gather device-history path: %s\n", cudaGetErrorString(e));
    return false;
  }
  const std::vector<__nv_bfloat16> got = d_E.download();
  const std::vector<__nv_bfloat16> got2 = d_E2.download();
  const bool h_ok =
      std::memcmp(got.data(), ref.data(), got.size() * sizeof(__nv_bfloat16)) == 0;
  std::printf("%s gather+dequant host-history path bitwise (%d tokens, eos clamp at t=8)\n",
              h_ok ? "PASS" : "FAIL", T);
  ok &= h_ok;
  const bool d_ok =
      std::memcmp(got2.data(), ref.data(), got2.size() * sizeof(__nv_bfloat16)) == 0;
  std::printf("%s gather+dequant device-history path bitwise\n", d_ok ? "PASS" : "FAIL");
  ok &= d_ok;
  return ok;
}

// --------------------------------------------------------------------------- mixer

struct MixFixture {
  int T = 0;
  std::vector<float> X, norm_key, norm_query, norm_conv, conv_weight;
  std::vector<__nv_bfloat16> K, V, conv_state;
};

// Random X/K/V and (1 + w)-shaped norms; conv weights halved so the silu taps stay in range.
MixFixture make_mix_fixture(unsigned seed, int T) {
  MixFixture f;
  f.T = T;
  Rng rng(seed);
  f.X.resize(size_t(T) * pk::PLE_STREAM_HIDDEN);
  for (auto& v : f.X) v = float(rng.normal());
  f.K.resize(size_t(T) * pk::PLE_STREAM_HIDDEN);
  for (auto& v : f.K) v = float_to_bf16(float(rng.normal()));
  f.V.resize(size_t(T) * q4::PLE_EMBED_DIM);
  for (auto& v : f.V) v = float_to_bf16(float(rng.normal()));
  f.norm_key.resize(pk::PLE_STREAM_HIDDEN);
  f.norm_query.resize(pk::PLE_STREAM_HIDDEN);
  f.norm_conv.resize(pk::PLE_STREAM_HIDDEN);
  for (auto& v : f.norm_key) v = float(1.0 + 0.1 * rng.normal());
  for (auto& v : f.norm_query) v = float(1.0 + 0.1 * rng.normal());
  for (auto& v : f.norm_conv) v = float(1.0 + 0.1 * rng.normal());
  f.conv_weight.resize(size_t(pk::PLE_STREAM_HIDDEN) * pk::PLE_CONV_TAPS);
  for (auto& v : f.conv_weight) v = float(rng.normal() / 2.0);
  f.conv_state.resize(size_t(pk::PLE_CONV_STATE) * pk::PLE_STREAM_HIDDEN);
  for (auto& v : f.conv_state) v = float_to_bf16(float(rng.normal()));
  return f;
}

struct MixResult {
  std::vector<float> X_out, sig;
  std::vector<__nv_bfloat16> c_out, state_after;
};

bool run_mix(const MixFixture& f, bool commit, MixResult& r) {
  DeviceArray<float> d_X(f.X);
  DeviceArray<__nv_bfloat16> d_K(f.K), d_V(f.V);
  DeviceArray<float> d_nk(f.norm_key), d_nq(f.norm_query), d_nc(f.norm_conv), d_cw(f.conv_weight);
  DeviceArray<__nv_bfloat16> d_state(f.conv_state);
  DeviceArray<__nv_bfloat16> d_c(size_t(f.T) * pk::PLE_STREAM_HIDDEN);
  DeviceArray<float> d_ws((pk::ple_mix_workspace_bytes(f.T) + 3) / 4);
  const pk::PleMixWeights w{d_nk.ptr, d_nq.ptr, d_nc.ptr, d_cw.ptr};
  const cudaError_t e =
      pk::ple_mix(d_X.ptr, d_K.ptr, d_V.ptr, w, d_state.ptr, d_c.ptr, f.T, commit, d_ws.ptr,
                  pk::ple_mix_workspace_bytes(f.T), nullptr);
  if (e != cudaSuccess) {
    std::printf("FAIL mix T=%d commit=%d: %s\n", f.T, int(commit), cudaGetErrorString(e));
    return false;
  }
  r.X_out = d_X.download();
  r.c_out = d_c.download();
  r.sig = d_ws.download();
  r.state_after = d_state.download();
  return true;
}

// Oracle over the fixture, one reading.
void run_oracle(const MixFixture& f, bool bf16_activations, std::vector<float>& oX,
                std::vector<__nv_bfloat16>& oC, std::vector<float>& oSig) {
  oX.resize(size_t(f.T) * pk::PLE_STREAM_HIDDEN);
  oC.resize(size_t(f.T) * pk::PLE_STREAM_HIDDEN);
  oSig.resize(size_t(f.T) * pk::PLE_STREAMS);
  pk::PleMixOracleArgs a;
  a.X = f.X.data();
  a.K = f.K.data();
  a.V = f.V.data();
  a.norm_key = f.norm_key.data();
  a.norm_query = f.norm_query.data();
  a.norm_conv = f.norm_conv.data();
  a.conv_weight = f.conv_weight.data();
  a.conv_state = f.conv_state.data();
  a.T = f.T;
  a.X_out = oX.data();
  a.c_out = oC.data();
  a.gate_sig = oSig.data();
  pk::ple_mix_oracle(a, {bf16_activations});
}

std::vector<float> bf16_to_f32(const std::vector<__nv_bfloat16>& v) {
  std::vector<float> r(v.size());
  for (size_t i = 0; i < v.size(); ++i) r[i] = bf16_to_float(v[i]);
  return r;
}

// Device mix vs both oracle readings, record-only (conv_state must not move).
bool mix_vs_oracle(int T, unsigned seed, double tol_x, double tol_sig) {
  const MixFixture f = make_mix_fixture(seed, T);
  MixResult r;
  if (!run_mix(f, /*commit=*/false, r)) return false;
  bool ok = check("mix record-only leaves conv_state untouched", r.state_after == f.conv_state);

  std::vector<float> oX, oSig;
  std::vector<__nv_bfloat16> oC;
  run_oracle(f, /*bf16_activations=*/true, oX, oC, oSig);
  ok &= compare("mix X (model reading)", r.X_out, widen(oX), tol_x);
  ok &= compare_bf16("mix c record (model reading)", r.c_out, oC, 1024);
  ok &= compare("mix gate sig (model reading)", r.sig, widen(oSig), tol_sig);

  run_oracle(f, /*bf16_activations=*/false, oX, oC, oSig);
  ok &= differs("mix X rival bf16-off", r.X_out, widen(oX), 1e-4);
  ok &= differs("mix c rival bf16-off", bf16_to_f32(r.c_out), bf16_widen(oC), 1e-4);
  return ok;
}

// Prefill chunk: commit=true, and conv_state afterwards is bitwise ple_fold_ref(orig, c, T, T).
bool mix_commit(int T, unsigned seed, double tol_x, double tol_sig) {
  const MixFixture f = make_mix_fixture(seed, T);
  MixResult r;
  if (!run_mix(f, /*commit=*/true, r)) return false;
  bool ok = true;

  std::vector<float> oX, oSig;
  std::vector<__nv_bfloat16> oC;
  run_oracle(f, /*bf16_activations=*/true, oX, oC, oSig);
  ok &= compare("mix commit X (model reading)", r.X_out, widen(oX), tol_x);
  ok &= compare_bf16("mix commit c record (model reading)", r.c_out, oC, 1024);
  ok &= compare("mix commit gate sig (model reading)", r.sig, widen(oSig), tol_sig);

  std::vector<__nv_bfloat16> expect = f.conv_state;
  pk::ple_fold_ref(expect.data(), r.c_out.data(), T, T);
  ok &= check("mix commit: conv_state == last 9 of (orig || c), bitwise", r.state_after == expect);

  run_oracle(f, /*bf16_activations=*/false, oX, oC, oSig);
  ok &= differs("mix commit X rival bf16-off", r.X_out, widen(oX), 1e-4);
  return ok;
}

// ple_fold on its own: device count vs the host reference, clamps, and the null-count refusal.
bool fold_semantics() {
  constexpr int T = 8;
  const MixFixture f = make_mix_fixture(5, T);
  DeviceArray<float> d_X(f.X);
  DeviceArray<__nv_bfloat16> d_K(f.K), d_V(f.V);
  DeviceArray<float> d_nk(f.norm_key), d_nq(f.norm_query), d_nc(f.norm_conv), d_cw(f.conv_weight);
  DeviceArray<__nv_bfloat16> d_state(f.conv_state);
  DeviceArray<__nv_bfloat16> d_c(size_t(T) * pk::PLE_STREAM_HIDDEN);
  DeviceArray<float> d_ws((pk::ple_mix_workspace_bytes(T) + 3) / 4);
  const pk::PleMixWeights w{d_nk.ptr, d_nq.ptr, d_nc.ptr, d_cw.ptr};
  const cudaError_t e0 =
      pk::ple_mix(d_X.ptr, d_K.ptr, d_V.ptr, w, d_state.ptr, d_c.ptr, T, /*commit=*/false,
                  d_ws.ptr, pk::ple_mix_workspace_bytes(T), nullptr);
  if (e0 != cudaSuccess) {
    std::printf("FAIL fold_semantics mix: %s\n", cudaGetErrorString(e0));
    return false;
  }
  const std::vector<__nv_bfloat16> c_out = d_c.download();

  bool ok = true;
  DeviceArray<std::int32_t> d_n(1);
  DeviceArray<__nv_bfloat16> d_st(f.conv_state);
  struct Case {
    std::int32_t n;
    int expect_n;  // what ple_fold_ref clamps to
    const char* tag;
  };
  // max_commit stays at the T rows the mix above recorded; clamping beyond them would read rows
  // of c_record that were never written.
  for (const Case c : {Case{3, 3, "fold n=3 bitwise"},
                       Case{-2, 0, "fold n=-2 clamps to 0 (no-op) bitwise"},
                       Case{20, 8, "fold n=20 clamps to the recorded rows bitwise"}}) {
    d_n.upload({c.n});
    d_st.upload(f.conv_state);
    const cudaError_t e = pk::ple_fold(d_st.ptr, d_c.ptr, d_n.ptr, 8, nullptr);
    if (e != cudaSuccess) {
      std::printf("FAIL %s: %s\n", c.tag, cudaGetErrorString(e));
      ok = false;
      continue;
    }
    std::vector<__nv_bfloat16> expect = f.conv_state;
    pk::ple_fold_ref(expect.data(), c_out.data(), c.expect_n, 8);
    ok &= check(c.tag, d_st.download() == expect);
  }
  ok &= check("fold null n_commit rejected",
              pk::ple_fold(d_st.ptr, d_c.ptr, nullptr, 9, nullptr) == cudaErrorInvalidValue);
  return ok;
}

bool guards() {
  bool ok = true;
  // T = 0 is a no-op success for every entry point, even with null buffers.
  ok &= check("dequant T=0 no-op", pk::ple_dequant(nullptr, 0, 1.0f, nullptr, nullptr) == cudaSuccess);
  ok &= check("gather T=0 no-op",
              pk::ple_gather_dequant({}, nullptr, 0, nullptr, 0, 0, nullptr, nullptr) == cudaSuccess);
  ok &= check("mix T=0 no-op",
              pk::ple_mix(nullptr, nullptr, nullptr, {}, nullptr, nullptr, 0, false, nullptr, 0,
                          nullptr) == cudaSuccess);
  // Out-of-range T and record-only-over-cap are refused before anything else.
  ok &= check("mix T=-1 rejected",
              pk::ple_mix(nullptr, nullptr, nullptr, {}, nullptr, nullptr, -1, false, nullptr, 0,
                          nullptr) == cudaErrorInvalidValue);
  ok &= check("mix T=70000 rejected",
              pk::ple_mix(nullptr, nullptr, nullptr, {}, nullptr, nullptr, 70000, false, nullptr, 0,
                          nullptr) == cudaErrorInvalidValue);
  ok &= check("mix record-only T=9 rejected",
              pk::ple_mix(nullptr, nullptr, nullptr, {}, nullptr, nullptr, 9, false, nullptr, 0,
                          nullptr) == cudaErrorInvalidValue);

  // Workspace guards on a real T=1 call.
  const MixFixture f = make_mix_fixture(3, 1);
  DeviceArray<float> d_X(f.X);
  DeviceArray<__nv_bfloat16> d_K(f.K), d_V(f.V);
  DeviceArray<float> d_nk(f.norm_key), d_nq(f.norm_query), d_nc(f.norm_conv), d_cw(f.conv_weight);
  DeviceArray<__nv_bfloat16> d_state(f.conv_state);
  DeviceArray<__nv_bfloat16> d_c(size_t(1) * pk::PLE_STREAM_HIDDEN);
  DeviceArray<float> d_ws((pk::ple_mix_workspace_bytes(1) + 3) / 4);
  const pk::PleMixWeights w{d_nk.ptr, d_nq.ptr, d_nc.ptr, d_cw.ptr};
  ok &= check("mix null workspace rejected",
              pk::ple_mix(d_X.ptr, d_K.ptr, d_V.ptr, w, d_state.ptr, d_c.ptr, 1, false, nullptr,
                          0, nullptr) == cudaErrorInvalidValue);
  ok &= check("mix under-sized workspace rejected",
              pk::ple_mix(d_X.ptr, d_K.ptr, d_V.ptr, w, d_state.ptr, d_c.ptr, 1, false, d_ws.ptr,
                          pk::ple_mix_workspace_bytes(1) - 4, nullptr) == cudaErrorInvalidValue);
  ok &= check("mix misaligned workspace rejected",
              pk::ple_mix(d_X.ptr, d_K.ptr, d_V.ptr, w, d_state.ptr, d_c.ptr, 1, false,
                          reinterpret_cast<char*>(d_ws.ptr) + 4, pk::ple_mix_workspace_bytes(1),
                          nullptr) == cudaErrorInvalidValue);

  pk::PleDeviceTable tbl;  // data = nullptr
  DeviceArray<std::int32_t> d_tokens(1);
  DeviceArray<__nv_bfloat16> d_E(16);
  ok &= check("gather null table rejected",
              pk::ple_gather_dequant(tbl, d_tokens.ptr, 1, nullptr, 0, 0, d_E.ptr, nullptr) ==
                  cudaErrorInvalidValue);
  return ok;
}

}  // namespace

int main() {
  bool ok = true;
  // Host-only geometry + workspace sizing.
  ok &= check("geometry",
              pk::PLE_HEADS == 16 && pk::PLE_ROW_BYTES == 128 && pk::PLE_STREAMS == 4 &&
                  pk::PLE_STREAM_HIDDEN == 8192 && pk::PLE_CONV_STATE == 9 && pk::PLE_CONV_TAPS == 4 &&
                  pk::PLE_CONV_DILATION == 3 && pk::PLE_MAX_STEP_TOKENS == 8);
  ok &= check("workspace sizing", pk::ple_mix_workspace_bytes(0) == 0 &&
                              pk::ple_mix_workspace_bytes(1) == 16 &&
                              pk::ple_mix_workspace_bytes(8) == 128);
  if (!have_matching_gpu()) {
    std::printf(ok ? "ALL PASS (host half)\n" : "FAILURES (host half)\n");
    return ok ? 0 : 1;
  }
  ok &= dequant_bitwise();
  ok &= gather_bitwise();
  // fp32-vs-fp64 with BF16 rounding flips at the gate: the bound is one bf16 ulp of c/gv landing
  // in X (L-20261129-04 discipline, rounded-activations case).
  ok &= mix_vs_oracle(1, 21, 3e-3, 1e-4);
  ok &= mix_vs_oracle(8, 22, 3e-3, 1e-4);
  // T=64: the fp32-vs-FP64 gate chain flips a handful of bf16 c values at rounding boundaries,
  // and the X delta inherits a 1-ulp gv; 3e-2 is that noise floor. The rival-difference checks
  // (8.6e-2) and the flip budget keep the gate discriminating.
  ok &= mix_commit(64, 23, 3e-2, 1e-4);
  ok &= fold_semantics();
  ok &= guards();
  std::printf(ok ? "ALL PASS\n" : "FAILURES\n");
  return ok ? 0 : 1;
}