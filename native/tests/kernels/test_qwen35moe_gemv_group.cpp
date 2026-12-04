// Grouped FP8 GEMV: one launch over up to four independent projections that share their input activation,
// checked **bit-for-bit** against the very same projections issued as separate `fp8_gemv_batch` calls.
//
// The grouped kernel exists to cut launches in the tensor-parallel decode step (the attention round reads the
// normalized hidden state for q_proj, k_proj and v_proj; the GDN round reads it for in_proj_qkv and
// in_proj_z). Cutting launches is only legal if the outputs do not move at all: the pack's bitwise-ids gate
// compares greedy token ids, and one ulp anywhere in a projection would be a failure, not a rounding nit. So
// every case here is a memcmp over the whole output block, never a tolerance — a group and its sequence of
// standalone calls must write the same 32 bits per element, and the same bits in the same addresses (per-entry
// y pointers and y_strides are part of the comparison, not just the arithmetic).
//
// What that pins down, case by case:
//   * unequal row counts and a shared input at n = 1, 2, 4, 8, including the real per-card decode shapes
//     (q_proj 4096 / k_proj 256 / v_proj 256, in_qkv 4096 / in_z 2048) and a minimum-grid 8/16/24 case;
//   * mixed alignment inside one group, so the vector-load and byte-load instantiations are both live in a
//     single launch and each entry still lands on the instantiation its own `w` pointer selects standalone;
//   * three output layouts: per-entry buffers with the natural stride, one fused block where every entry is a
//     column slice at a common stride, and one where two entries share a base with genuinely different strides;
//   * a non-default x_stride, i.e. an activation row that is a slice of a wider row;
//   * the launcher's validation, in particular that an entry whose rows is not a multiple of the block row
//     quantum is rejected without launching (that rule is what stops a block straddling two entries), and that
//     entries past `count` are ignored rather than validated.
//
// One case is also compared against `fp8_gemv_batch_cpu` with a tolerance, which the memcmp cases cannot do:
// they prove the two GPU paths agree, not that either of them computes a GEMV.
//
// Synthetic bytes only — no snapshot, no model load — so it runs on any sm_120 card. The kernels are built for
// sm_120a, so the binary reports a skip (exit 77) elsewhere rather than passing vacuously.
#include "common/test_util.h"

#include "arch/qwen35moe/kernels/batch/batch_gemv.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::test;
namespace bk = oblinfer::arch::qwen35moe::kernels;

namespace {

bool ok_all = true;
long checks_run = 0;

void check(bool cond, const std::string& what) {
  ++checks_run;
  std::printf("%s %s\n", cond ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  ok_all = ok_all && cond;
}

bool have_sm120() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return false;
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  return p.major == 12 && p.minor == 0;
}

// Device allocation with the padding the group cases need: the deliberately misaligned weight bases are
// interior pointers of a 256-byte-aligned cudaMalloc, so no extra allocation is required to get a byte that is
// not 8-divisible.
struct DBuf {
  void* p = nullptr;
  std::size_t bytes = 0;
  DBuf() = default;
  explicit DBuf(std::size_t b) { alloc(b); }
  ~DBuf() {
    if (p) cudaFree(p);
  }
  DBuf(const DBuf&) = delete;
  DBuf& operator=(const DBuf&) = delete;
  DBuf(DBuf&& o) noexcept : p(o.p), bytes(o.bytes) {
    o.p = nullptr;
    o.bytes = 0;
  }
  DBuf& operator=(DBuf&& o) noexcept {
    if (this != &o) {
      if (p) cudaFree(p);
      p = o.p;
      bytes = o.bytes;
      o.p = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  void alloc(std::size_t b) {
    bytes = b;
    OBLINFER_TEST_CUDA(cudaMalloc(&p, b));
    OBLINFER_TEST_CUDA(cudaMemset(p, 0, b));
    OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  }
  template <class T>
  T* as() const {
    return static_cast<T*>(p);
  }
  void upload(const void* src, std::size_t b) {
    OBLINFER_TEST_CUDA(cudaMemcpy(p, src, b, cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  }
  void fill(int byte) {
    OBLINFER_TEST_CUDA(cudaMemset(p, byte, bytes));
    OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  }
  std::vector<float> download_floats() const {
    std::vector<float> h(bytes / sizeof(float));
    OBLINFER_TEST_CUDA(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost));
    return h;
  }
};

constexpr int kCols = 2048;  // HIDDEN
constexpr int kRowsBlock = bk::kGemvRowsPerBlock;
constexpr std::uint32_t kSentinel = 0xA5A5A5A5u;

// Finite e4m3 codes only: bit 0 cleared keeps the mantissa out of 111, so 0x7F/0xFF (the NaN codes) never
// appear while the whole positive and negative exponent range is walked. The sign is left to the generator.
std::uint8_t random_e4m3(Rng& rng) { return std::uint8_t(rng.next() & 0xFEu); }

bool is_sentinel(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof bits);
  return bits == kSentinel;
}

// How the entries' output pointers are arranged. The first two are the layouts the decode step really uses;
// the third stresses the per-entry stride field on its own.
enum YMode {
  kYSeparate,  // each entry owns a packed [n, rows] slot, y_stride left at 0 (natural)
  kYShared,    // one fused block: entry i is the column slice at its row offset, every stride = total rows
  kYRagged,    // two entries, one base, two different strides (see the note in make_y_layout)
};

struct CaseSpec {
  std::vector<int> rows;  // per entry, each a multiple of kRowsBlock
  std::vector<int> skew;  // byte offset of each entry's weight base: 0 aligned, 1 byte-load path
  int n = 1;
  YMode ymode = kYSeparate;
  int x_pad = 0;  // extra floats per activation row, so x is a slice of a wider row
};

std::string describe(const CaseSpec& s) {
  std::string t = "rows=";
  for (std::size_t i = 0; i < s.rows.size(); ++i) {
    if (i) t += "+";
    t += std::to_string(s.rows[i]);
  }
  t += " n=" + std::to_string(s.n);
  t += " skew=";
  for (std::size_t i = 0; i < s.skew.size(); ++i) {
    if (i) t += "/";
    t += std::to_string(s.skew[i]);
  }
  t += s.ymode == kYSeparate ? " y=separate" : (s.ymode == kYShared ? " y=fused-block" : " y=ragged-strides");
  if (s.x_pad) t += " x_stride=" + std::to_string(kCols + s.x_pad);
  return t;
}

// Per-entry (base offset, stride) within one shared output allocation, plus the float count it needs. The
// offsets are floats from the same base for both paths being compared, so a single memcmp of the allocation
// covers every entry's pointer, stride and value at once.
struct YLayout {
  std::vector<std::size_t> off;
  std::vector<int> stride;  // 0 means the natural rows
  std::size_t floats = 0;
};

YLayout make_y_layout(const CaseSpec& s, int total_rows) {
  const int count = int(s.rows.size());
  const int n = s.n;
  YLayout L;
  L.off.resize(count);
  L.stride.resize(count);

  if (s.ymode == kYSeparate) {
    int slot = 0;
    for (int i = 0; i < count; ++i) {
      L.off[i] = std::size_t(slot) * n;
      L.stride[i] = 0;
      slot += s.rows[i];
    }
    L.floats = std::size_t(slot) * n;
    return L;
  }

  if (s.ymode == kYShared) {
    int row_off = 0;
    for (int i = 0; i < count; ++i) {
      L.off[i] = std::size_t(row_off);
      L.stride[i] = total_rows;
      row_off += s.rows[i];
    }
    L.floats = std::size_t(total_rows) * n;
    return L;
  }

  // Entry 0 walks the block at twice the row total, entry 1 starts at entry 0's row count and walks it at
  // exactly the row total. Inside a period of 2 * total the second entry occupies [rows0, total) and
  // [rows0 + total, 2 * total), which is disjoint from the first entry's [0, rows0) in every period: two
  // entries, one base, two different strides, no collision, and the holes between them are places an entry
  // writing at the wrong stride would visibly land.
  OBLINFER_CHECK(count == 2);
  L.off[0] = 0;
  L.stride[0] = 2 * total_rows;
  L.off[1] = std::size_t(s.rows[0]);
  L.stride[1] = total_rows;
  const std::size_t end0 = std::size_t(n - 1) * std::size_t(L.stride[0]) + std::size_t(s.rows[0]);
  const std::size_t end1 = L.off[1] + std::size_t(n - 1) * std::size_t(L.stride[1]) + std::size_t(s.rows[1]);
  L.floats = end0 > end1 ? end0 : end1;
  return L;
}

// The check itself: identical inputs, one grouped launch versus `count` standalone launches, memcmp.
void run_case(const CaseSpec& spec, unsigned seed) {
  const std::string label = describe(spec);
  const int count = int(spec.rows.size());
  const int cols = kCols;
  const int n = spec.n;
  int total_rows = 0;
  for (int r : spec.rows) total_rows += r;
  OBLINFER_CHECK(count >= 1 && count <= bk::kGemvGroupMax);
  OBLINFER_CHECK(count == int(spec.skew.size()));

  const YLayout L = make_y_layout(spec, total_rows);
  const int xs = cols + spec.x_pad;

  Rng rng(seed);
  std::vector<std::vector<std::uint8_t>> hw(count);
  std::vector<float> scales(count);
  for (int i = 0; i < count; ++i) {
    hw[i].resize(std::size_t(spec.rows[i]) * cols + 8);  // +8: a skewed base reads one byte past the matrix
    for (auto& b : hw[i]) b = random_e4m3(rng);
    scales[i] = float(0.011 + 0.013 * i);  // distinct, so a scale taken from the wrong entry shows up
  }
  std::vector<float> hx(std::size_t(xs) * n);
  for (auto& v : hx) v = float(rng.normal());

  std::vector<DBuf> dw(count);
  std::vector<const std::uint8_t*> w(count);
  for (int i = 0; i < count; ++i) {
    dw[i].alloc(hw[i].size());
    dw[i].upload(hw[i].data(), hw[i].size());
    w[i] = dw[i].as<std::uint8_t>() + spec.skew[i];
    // The launcher's own test has to see what the case intends: skew 0 on the vector path, skew 1 on the
    // byte path. If this ever fails the group is not exercising two instantiations after all.
    OBLINFER_CHECK(((reinterpret_cast<std::uintptr_t>(w[i]) & 7u) == 0) == (spec.skew[i] == 0));
  }
  DBuf dx(std::size_t(xs) * n * sizeof(float));
  dx.upload(hx.data(), hx.size() * sizeof(float));
  const std::size_t ybytes = L.floats * sizeof(float);
  DBuf dyg(ybytes), dyb(ybytes);

  // ---- one grouped launch
  dyg.fill(0xA5);
  bk::Fp8GemvGroupArgs g;
  g.count = count;
  g.x = dx.as<float>();
  g.cols = cols;
  g.n = n;
  g.x_stride = spec.x_pad ? xs : 0;
  for (int i = 0; i < count; ++i) {
    g.e[i].w = w[i];
    g.e[i].scale = scales[i];
    g.e[i].rows = spec.rows[i];
    g.e[i].y = dyg.as<float>() + L.off[i];
    g.e[i].y_stride = L.stride[i];
  }
  check(bk::fp8_gemv_group(g, nullptr) == cudaSuccess, "fp8_gemv_group launch [" + label + "]");
  OBLINFER_TEST_CUDA(cudaDeviceSynchronize());

  // ---- the same work as `count` separate launches
  dyb.fill(0xA5);
  bool launched = true;
  for (int i = 0; i < count; ++i) {
    bk::Fp8GemvBatchArgs a;
    a.w = w[i];  // the same pointer, so the same alignment instantiation is chosen
    a.scale = scales[i];
    a.x = dx.as<float>();
    a.y = dyb.as<float>() + L.off[i];
    a.rows = spec.rows[i];
    a.cols = cols;
    a.n = n;
    a.x_stride = spec.x_pad ? xs : 0;
    a.y_stride = L.stride[i];
    launched = launched && bk::fp8_gemv_batch(a, nullptr) == cudaSuccess;
  }
  check(launched, "fp8_gemv_batch x" + std::to_string(count) + " launches [" + label + "]");
  OBLINFER_TEST_CUDA(cudaDeviceSynchronize());

  const std::vector<float> hy_g = dyg.download_floats();
  const std::vector<float> hy_b = dyb.download_floats();

  // ---- bitwise: whole block at once, then per entry so a failure names the projection
  const bool whole = std::memcmp(hy_g.data(), hy_b.data(), ybytes) == 0;
  std::string bad;
  for (int i = 0; i < count; ++i) {
    // Entry i's live floats are n rows of `rows_i` at its own stride, not one contiguous span: in the fused
    // and ragged layouts the rows interleave with the other entries', so the comparison walks them per row.
    const int ys = L.stride[i] ? L.stride[i] : spec.rows[i];
    bool one = true;
    for (int t = 0; t < n && one; ++t) {
      const std::size_t at = L.off[i] + std::size_t(t) * std::size_t(ys);
      one = std::memcmp(hy_g.data() + at, hy_b.data() + at, std::size_t(spec.rows[i]) * sizeof(float)) == 0;
    }
    if (!one) {
      if (!bad.empty()) bad += ",";
      bad += std::to_string(i);
    }
  }
  check(whole && bad.empty(), "bitwise group == " + std::to_string(count) + " separate [" + label + "]" +
                                  (bad.empty() ? "" : " (mismatched entries " + bad + ")"));

  // ---- not vacuously equal: every output row of every entry must have been written over the sentinel. The
  // layouts above tile or nearly tile the block, so the count is exact for the two real ones and a lower
  // bound for the ragged one, whose holes stay sentinel.
  long touched = 0;
  for (float v : hy_g) touched += is_sentinel(v) ? 0 : 1;
  const long written_rows = long(n) * long(total_rows);
  check(touched >= written_rows, "group wrote every output row [" + label + "] (" + std::to_string(touched) +
                                     " live floats, >= " + std::to_string(written_rows) + ")");
}

// One small group also against the FP64 host mirror, so the bitwise comparison above is anchored on something
// other than itself.
void run_fp64_anchor() {
  const CaseSpec spec = {{8, 16, 24}, {1, 0, 1}, 2, kYSeparate, 0};
  const int count = int(spec.rows.size()), n = spec.n, cols = kCols;
  int total_rows = 0;
  for (int r : spec.rows) total_rows += r;
  const YLayout L = make_y_layout(spec, total_rows);

  Rng rng(4242);
  std::vector<std::vector<std::uint8_t>> hw(count);
  std::vector<float> scales(count);
  for (int i = 0; i < count; ++i) {
    hw[i].resize(std::size_t(spec.rows[i]) * cols + 8);
    for (auto& b : hw[i]) b = random_e4m3(rng);
    scales[i] = float(0.011 + 0.013 * i);
  }
  std::vector<float> hx(std::size_t(cols) * n);
  for (auto& v : hx) v = float(rng.normal());
  std::vector<DBuf> dw(count);
  std::vector<const std::uint8_t*> w(count);
  for (int i = 0; i < count; ++i) {
    dw[i].alloc(hw[i].size());
    dw[i].upload(hw[i].data(), hw[i].size());
    w[i] = dw[i].as<std::uint8_t>() + spec.skew[i];
  }
  DBuf dx(std::size_t(cols) * n * sizeof(float));
  dx.upload(hx.data(), hx.size() * sizeof(float));
  DBuf dy(L.floats * sizeof(float));

  bk::Fp8GemvGroupArgs g;
  g.count = count;
  g.x = dx.as<float>();
  g.cols = cols;
  g.n = n;
  for (int i = 0; i < count; ++i) {
    g.e[i].w = w[i];
    g.e[i].scale = scales[i];
    g.e[i].rows = spec.rows[i];
    g.e[i].y = dy.as<float>() + L.off[i];
    g.e[i].y_stride = L.stride[i];
  }
  check(bk::fp8_gemv_group(g, nullptr) == cudaSuccess, "fp8_gemv_group launch [FP64 anchor]");
  OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
  const std::vector<float> got = dy.download_floats();

  double worst = 0.0, sq = 0.0;
  for (int i = 0; i < count; ++i) {
    std::vector<float> want(std::size_t(spec.rows[i]) * n);
    bk::Fp8GemvBatchArgs r;
    r.w = hw[i].data() + spec.skew[i];
    r.scale = scales[i];
    r.x = hx.data();
    r.y = want.data();
    r.rows = spec.rows[i];
    r.cols = cols;
    r.n = n;
    r.x_stride = 0;
    r.y_stride = 0;
    bk::fp8_gemv_batch_cpu(r);
    for (int t = 0; t < n; ++t) {
      const float* row = got.data() + L.off[i] + std::size_t(t) * spec.rows[i];
      for (int rr = 0; rr < spec.rows[i]; ++rr) {
        const double want_v = double(want[std::size_t(t) * spec.rows[i] + rr]);
        worst = std::max(worst, std::fabs(double(row[rr]) - want_v));
        sq += want_v * want_v;
      }
    }
  }
  const double rms = std::sqrt(sq / double(std::size_t(n) * total_rows));
  check(rms > 0.0 && worst <= 2e-5 * rms, "fp8_gemv_group vs FP64 host mirror: max_abs=" + std::to_string(worst) +
                                              " rms=" + std::to_string(rms));
}

// The launcher's contract on bad arguments, and in particular that a rejected group does not launch: the
// output block keeps the fill pattern it had beforehand.
void run_validation() {
  const int cols = kCols, n = 1;
  Rng rng(99);
  std::vector<std::uint8_t> hw(std::size_t(64) * cols + 8);
  for (auto& b : hw) b = random_e4m3(rng);
  DBuf dw(hw.size());
  dw.upload(hw.data(), hw.size());
  std::vector<float> hx(std::size_t(cols) * n);
  for (auto& v : hx) v = float(rng.normal());
  DBuf dx(std::size_t(cols) * n * sizeof(float));
  dx.upload(hx.data(), hx.size() * sizeof(float));
  DBuf dy(std::size_t(256) * n * sizeof(float));

  bk::Fp8GemvGroupArgs base;
  base.count = 1;
  base.x = dx.as<float>();
  base.cols = cols;
  base.n = n;
  base.x_stride = 0;
  base.e[0].w = dw.as<std::uint8_t>();
  base.e[0].scale = 0.02f;
  base.e[0].rows = 64;
  base.e[0].y = dy.as<float>();
  base.e[0].y_stride = 0;

  // A legal group first, as the thing the rejected calls must not reproduce.
  dy.fill(0xA5);
  check(bk::fp8_gemv_group(base, nullptr) == cudaSuccess, "validation baseline launch");
  OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
  const std::vector<float> written = dy.download_floats();
  long written_live = 0;
  for (float v : written) written_live += is_sentinel(v) ? 0 : 1;
  check(written_live == n * 64, "validation baseline wrote exactly its 64 rows");

  auto expect_reject = [&](bk::Fp8GemvGroupArgs a, const std::string& what) {
    dy.fill(0xA5);
    OBLINFER_TEST_CUDA(cudaGetLastError());  // drop anything an earlier case left pending
    const cudaError_t rc = bk::fp8_gemv_group(a, nullptr);
    OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
    const std::vector<float> after = dy.download_floats();
    bool untouched = true;
    for (float v : after) untouched = untouched && is_sentinel(v);
    check(rc == cudaErrorInvalidValue, "fp8_gemv_group returns cudaErrorInvalidValue for " + what);
    check(untouched, "fp8_gemv_group did not launch for " + what);
  };

  // `rows` off the block quantum: the rule that guarantees no block straddles two entries.
  bk::Fp8GemvGroupArgs a = base;
  a.e[0].rows = 63;
  expect_reject(a, "rows not a multiple of the block quantum");
  a = base;
  a.count = 2;
  a.e[1].w = dw.as<std::uint8_t>();
  a.e[1].rows = kRowsBlock + 3;  // legal-looking but one row past a block boundary
  a.e[1].y = dy.as<float>() + 64;
  expect_reject(a, "second entry rows not a multiple");
  a = base;
  a.count = 0;
  expect_reject(a, "count = 0");
  a = base;
  a.count = bk::kGemvGroupMax + 1;
  expect_reject(a, "count above kGemvGroupMax");
  a = base;
  a.n = 0;
  expect_reject(a, "n = 0");
  a = base;
  a.n = bk::BATCH_MAX + 1;
  expect_reject(a, "n above BATCH_MAX");
  a = base;
  a.cols = cols + 8;  // not a multiple of kWarpCols
  expect_reject(a, "cols not a multiple of kWarpCols");
  a = base;
  a.x = nullptr;
  expect_reject(a, "null x");
  a = base;
  a.e[0].w = nullptr;
  expect_reject(a, "null entry weight");
  a = base;
  a.e[0].y = nullptr;
  expect_reject(a, "null entry output");
  a = base;
  a.e[0].rows = 0;
  expect_reject(a, "an entry with no rows");

  // Entries at or past `count` are ignored, not validated: this group is legal with three null entries and
  // must write the same bits as the baseline single-entry group.
  a = base;
  a.e[1] = bk::Fp8GemvGroupEntry{};
  a.e[2] = bk::Fp8GemvGroupEntry{};
  a.e[3] = bk::Fp8GemvGroupEntry{};
  dy.fill(0xA5);
  check(bk::fp8_gemv_group(a, nullptr) == cudaSuccess, "null unused entries are accepted");
  OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
  const std::vector<float> unused_ok = dy.download_floats();
  check(std::memcmp(unused_ok.data(), written.data(), unused_ok.size() * sizeof(float)) == 0,
        "null unused entries do not change the output");
}

}  // namespace

int main() {
  if (skip_without_gpu()) return kSkip;
  if (!have_sm120()) {
    std::printf("skip: needs sm_120 (the pack builds for sm_120a)\n");
    return kSkip;
  }

  // The per-card decode shapes at every verify width the batch kernels are instantiated for: both of the
  // groups the fused call sites will replace, plus the minimum-grid and the four-entry shapes.
  const std::vector<CaseSpec> protos = {
      {{4096, 256, 256}, {0, 0, 0}, 1, kYSeparate, 0},      // q/k/v, all aligned, natural output
      {{4096, 256, 256}, {0, 1, 0}, 1, kYShared, 0},        // same round, k on the byte path, fused block
      {{4096, 256, 256}, {1, 0, 1}, 1, kYSeparate, 4},      // activation read out of a wider row
      {{4096, 2048}, {0, 0}, 1, kYSeparate, 0},             // in_proj_qkv + in_proj_z
      {{4096, 2048}, {1, 0}, 1, kYRagged, 0},               // same, one base, two different strides
      {{8, 16, 24}, {1, 0, 1}, 1, kYShared, 0},             // one block per entry, mixed instantiation
      {{256, 512, 8, 64}, {0, 1, 1, 0}, 1, kYSeparate, 2},  // a full four-entry group
  };

  const int ns[] = {1, 2, 4, 8};
  unsigned seed = 20261204u;
  for (int nn : ns) {
    for (CaseSpec spec : protos) {
      spec.n = nn;
      run_case(spec, seed += 1009u);
    }
  }

  run_fp64_anchor();
  run_validation();

  std::printf("%s (%ld checks)\n", ok_all ? "ALL PASS" : "FAILURES PRESENT", checks_run);
  return ok_all ? 0 : 1;
}
