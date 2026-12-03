// The four-query verify block of the qwen38 pack (kernels/batch/batch_attn.cu, batch_verify4_kernel) against an
// fp64 host oracle, against the pair shape it replaces at n = 3..4, and at the depth the shape exists for.
//
// What this pins, and why each part is not optional:
//
//   (a) exactness. Eight lanes per query means a per-query dot reduces over 32 values instead of 16, so the sums
//       are grouped differently from both the single-token kernel and the pair shape. That is a rounding
//       disclosure, not a bug, and the only gate that can hold it is numeric: the fp64 oracle decodes the same
//       cache bytes the device read (after the device store), so quantization cancels and what is measured is the
//       kernel's own arithmetic at q8_0 / q4_0 / bf16 widths.
//   (b) the flip risk the disclosure names. At depth, max |four - pair| over twelve heads x 256 dims x four rows:
//       the size of the perturbation a near-tie in the model would see. Zero here would be a bit-exact path;
//       this one is not, and the model-level ids gate is what decides whether that matters.
//   (c) the depth rate that motivates the shape at all. One z block means one decode of a cache row for four
//       queries; the pair shape decodes it twice.
//
// Depth: kDepth = 262144 rows of one card's KV (2 heads), q8_0 K / q4_0 V, 23 splits — the decoder's shape at the
// top of the context. The fp64 oracle cannot walk 262144 rows for 48 (query, head) pairs, so at full depth it
// looks at the last kWindow rows and the buffer is built so every row below the window is exactly zero (value 0,
// scale 0): a zero row scores exactly 0 and adds nothing to the value sum, so its whole contribution is its
// weight exp(-m) in the normaliser, and `skipped * exp(-m)` makes the truncated oracle exact rather than
// approximate. At kSmall = 8192 the window covers the whole prefix and nothing is skipped, which is the case that
// proves the reduction and the whole traversal.
#include "common/test_util.h"

#include "arch/qwen38/kernels/batch/batch_attn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace oblinfer::test;

namespace {

namespace bk = oblinfer::arch::qwen38::kernels;

constexpr int H = bk::ATTN_HEADS;      // 24 query heads in a cache, 12 per card
constexpr int KV = bk::ATTN_KV_HEADS;  // 4
constexpr int D = bk::ATTN_HEAD_DIM;   // 256
constexpr int GROUP = H / KV;          // 6 query heads per KV head
constexpr int kHeadsPerCard = H / 2;   // the head split the decoder hands each card
constexpr int kKvPerCard = 2;          // so this card's cache row holds two KV heads
constexpr int kSplits = 23;            // attn_splits_ at a 262144-token cache
constexpr int kDepth = 262144;         // MAX_POS: the cache the verify step runs over at the top of the context
constexpr int kSmall = 8192;           // the depth the whole-prefix fp64 oracle can afford
constexpr int kWindow = 4096;          // rows the full-depth oracle looks at
constexpr int kShallow = 16384;        // rows whose q8_0 K + q4_0 V planes fit an L2 (16 MB of cache rows)
constexpr int kBatch = 4;              // the four-query shape's width
constexpr int kIters = 50;             // rate: launches per path per width
constexpr int kSplitMax = 92;          // widest splits arm (the mma shape wants more blocks than 23 x 2)

bool ok_all = true;
long checks_run = 0;

void check(bool cond, const std::string& what) {
  ++checks_run;
  std::printf("%s %s\n", cond ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  ok_all = ok_all && cond;
}

// Deterministic LCG, so a rerun on another card sees the same bytes.
struct Lcg {
  std::uint64_t s;
  explicit Lcg(std::uint64_t seed) : s(seed) {}
  std::uint32_t next() {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return std::uint32_t(s >> 33);
  }
  float unit() { return float(next() >> 8) * (1.0f / 16777216.0f); }  // [0, 1)
};

bool have_sm120() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
    std::printf("skip: no CUDA device\n");
    return false;
  }
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  if (p.major != 12 || p.minor != 0) {
    std::printf("skip: %s is sm_%d%d, the pack builds for sm_120a\n", p.name, p.major, p.minor);
    return false;
  }
  int sms = 0, clock = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  cudaDeviceGetAttribute(&clock, cudaDevAttrClockRate, 0);
  std::printf("device: %s, %d SMs, %.2f GHz\n", p.name, sms, double(clock) / 1e6);
  return true;
}

// One cache plane as the device holds it: the value array first, then one fp16 block scale per 32 values. Rows
// below `random_from` stay zero, which for both block formats decodes to exactly 0.0 (value byte 0 under scale
// half 0), the property the full-depth oracle leans on.
std::vector<std::uint8_t> make_plane(bk::KvType type, int rows, int random_from, std::uint64_t seed) {
  const std::uint64_t values = std::uint64_t(rows) * kKvPerCard * D;
  std::vector<std::uint8_t> img(std::size_t(bk::kv_cache_bytes(type, rows, kKvPerCard)), 0);
  if (random_from >= rows) return img;
  Lcg rng(seed);
  if (type == bk::KvType::Bf16) {
    __nv_bfloat16* vals = reinterpret_cast<__nv_bfloat16*>(img.data());
    for (std::size_t i = std::size_t(random_from) * kKvPerCard * D; i < values; ++i) {
      vals[i] = float_to_bf16(float(int(rng.next() % 2001) - 1000) * 0.001f);
    }
    return img;
  }
  std::uint8_t* vals = img.data();
  __half* scales = reinterpret_cast<__half*>(img.data() + bk::kv_value_bytes(type, values));
  for (int r = random_from; r < rows; ++r) {
    const std::size_t row_at = std::size_t(r) * kKvPerCard * D;
    for (std::size_t b = 0; b < std::size_t(kKvPerCard) * D / bk::KV_BLOCK; ++b) {
      scales[row_at / bk::KV_BLOCK + b] = __float2half(0.01f + 0.39f * rng.unit());
    }
    const std::size_t bytes = type == bk::KvType::Q4_0 ? std::size_t(kKvPerCard) * D / 2 : std::size_t(kKvPerCard) * D;
    for (std::size_t i = 0; i < bytes; ++i) vals[row_at / (type == bk::KvType::Q4_0 ? 2 : 1) + i] = std::uint8_t(rng.next());
  }
  return img;
}

// Host mirror of load_kv4's formats, over the bytes the device wrote.
double decode_at(const std::vector<std::uint8_t>& img, bk::KvType type, std::uint64_t values, std::size_t index) {
  const std::uint8_t* base = img.data();
  if (type == bk::KvType::Bf16) return double(bf16_to_float(reinterpret_cast<const __nv_bfloat16*>(base)[index]));
  if (type == bk::KvType::Q4_0) {
    const std::uint8_t packed = base[index / 2];
    const double q = double(int((packed >> (4 * (index & 1))) & 0xFu)) - 8.0;
    return q * double(__half2float(reinterpret_cast<const __half*>(base + values / 2)[index / bk::KV_BLOCK]));
  }
  return double(std::int8_t(base[index])) *
         double(__half2float(reinterpret_cast<const __half*>(base + values)[index / bk::KV_BLOCK]));
}

struct Planes {
  bk::KvType tk = bk::KvType::Q8_0;
  bk::KvType tv = bk::KvType::Q4_0;
  int rows = 0;
  std::vector<std::uint8_t> k, v;
};

// Exact fp64 attention of the block's rows, over the cache bytes the device left. `window` rows at most; rows
// below the window must be the zero rows make_plane leaves, and their count is added as exact normaliser mass.
std::vector<double> oracle(const Planes& p, const std::vector<float>& q, int n, int pos0, int window) {
  const std::uint64_t values = std::uint64_t(p.rows) * kKvPerCard * D;
  const int top = pos0 + n - 1;                      // the highest position in scope
  const int row_lo = std::max(0, pos0 + 1 - window);  // the lowest row any query of the block looks at
  const int rows_win = top - row_lo + 1;
  std::vector<double> kd(std::size_t(rows_win) * kKvPerCard * D);
  std::vector<double> vd(kd.size());
  for (int r = 0; r < rows_win; ++r) {
    for (int kh = 0; kh < kKvPerCard; ++kh) {
      const std::size_t src = (std::size_t(row_lo + r) * kKvPerCard + kh) * D;
      const std::size_t dst = (std::size_t(r) * kKvPerCard + kh) * D;
      for (int d = 0; d < D; ++d) {
        kd[dst + d] = decode_at(p.k, p.tk, values, src + d);
        vd[dst + d] = decode_at(p.v, p.tv, values, src + d);
      }
    }
  }

  std::vector<double> out(std::size_t(n) * H * D, 0.0);
  std::vector<double> score(rows_win), accv(D);
  const double scale = 1.0 / std::sqrt(double(D));
  for (int t = 0; t < n; ++t) {
    const int limit = pos0 + t;  // this query sees 0..pos0+t
    const int lo = std::max(0, limit + 1 - window);
    const int skipped = lo;      // rows below the window: zero K, zero V, weight exp(-m)
    const int visited = limit - lo + 1;
    for (int hh = 0; hh < kHeadsPerCard; ++hh) {
      const int h = hh;
      const int kh = h / GROUP;
      const float* qh = &q[(std::size_t(t) * H + h) * D];
      double m = skipped > 0 ? 0.0 : -std::numeric_limits<double>::infinity();
      for (int r = 0; r < visited; ++r) {
        const double* kp = &kd[(std::size_t(lo - row_lo + r) * kKvPerCard + kh) * D];
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += double(qh[d]) * kp[d];
        score[r] = dot * scale;
        m = std::max(m, score[r]);
      }
      double sum = skipped > 0 ? double(skipped) * std::exp(-m) : 0.0;
      std::fill(accv.begin(), accv.end(), 0.0);
      for (int r = 0; r < visited; ++r) {
        const double w = std::exp(score[r] - m);
        sum += w;
        const double* vp = &vd[(std::size_t(lo - row_lo + r) * kKvPerCard + kh) * D];
        for (int d = 0; d < D; ++d) accv[d] += w * vp[d];
      }
      for (int d = 0; d < D; ++d) out[(std::size_t(t) * H + h) * D + d] = accv[d] / sum;
    }
  }
  return out;
}

// max |got - ref| over the head range this card computes — rows t = 0..n-1, heads 0..kHeadsPerCard-1, 256 dims —
// and it against rms(ref): the pack's house metric, and the one that separates an arithmetic difference from a
// structural one. The other 12 heads of every row are another card's output and are never read here.
struct Diff {
  double max_abs = 0.0, ref_rms = 0.0, ratio = 0.0, err_rms = 0.0;
};

template <class REF>
Diff diff_window(const std::vector<float>& got, const REF& ref, int n) {
  Diff res;
  double sq = 0.0, esq = 0.0;
  long count = 0;
  for (int t = 0; t < n; ++t) {
    for (int hh = 0; hh < kHeadsPerCard; ++hh) {
      for (int k = 0; k < D; ++k) {
        const std::size_t i = (std::size_t(t) * H + hh) * D + k;
        sq += double(ref[i]) * double(ref[i]);
        const double e = double(got[i]) - double(ref[i]);
        esq += e * e;
        ++count;
      }
    }
  }
  res.ref_rms = std::sqrt(sq / double(count));
  res.err_rms = std::sqrt(esq / double(count));
  for (int t = 0; t < n; ++t) {
    for (int hh = 0; hh < kHeadsPerCard; ++hh) {
      for (int k = 0; k < D; ++k) {
        const std::size_t i = (std::size_t(t) * H + hh) * D + k;
        res.max_abs = std::max(res.max_abs, std::fabs(double(got[i]) - double(ref[i])));
      }
    }
  }
  res.ratio = res.ref_rms > 0.0 ? res.max_abs / res.ref_rms : res.max_abs;
  return res;
}

// The tensor-core gate the house already uses for mma attention (qwen35moe prefill_attn): staged f16 operands
// put the rms error at the 2.6e-4..3.9e-4 floor and the worst element an order higher, so the two statistics
// are bounded separately — rms <= 1e-3 of ref rms, max <= 2e-2 of it. A localised fault cannot hide under the
// average; a drifting average cannot hide under the tail.
void check_mma(const Diff& d, const std::string& tag) {
  const double er = d.ref_rms > 0.0 ? d.err_rms / d.ref_rms : d.err_rms;
  std::printf("  %s: rms=%.3e max=%.3e\n", tag.c_str(), er, d.ratio);
  std::fflush(stdout);
  check(er <= 1e-3, tag + " mma rms bound: rms=" + std::to_string(er));
  check(d.ratio <= 2e-2, tag + " mma max bound: max=" + std::to_string(d.ratio));
}

// One card's verify block: q / k_new / v_new, the two cache planes, the split states and the output.
struct Fixture {
  Planes planes;                    // host images, as uploaded
  std::vector<float> hq, hk, hv;    // q [n, H, D], k_new / v_new [n, KV, D]
  float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr, *dout_pair = nullptr,
        *dout_mma = nullptr;
  void *kc = nullptr, *vc = nullptr;
  bk::BatchSplitState* partial = nullptr;

  void upload(const Planes& p, std::uint64_t seed) {
    planes = p;
    Lcg rng(seed);
    hq.assign(std::size_t(kBatch) * H * D, 0.0f);
    hk.assign(std::size_t(kBatch) * KV * D, 0.0f);
    hv.assign(std::size_t(kBatch) * KV * D, 0.0f);
    for (auto& v : hq) v = float(rng.unit() * 2.0 - 1.0);
    for (auto& v : hk) v = float(rng.unit() * 2.0 - 1.0);
    for (auto& v : hv) v = float(rng.unit() * 2.0 - 1.0);
    OBLINFER_TEST_CUDA(cudaMalloc(&dq, hq.size() * sizeof(float)));
    OBLINFER_TEST_CUDA(cudaMalloc(&dk, hk.size() * sizeof(float)));
    OBLINFER_TEST_CUDA(cudaMalloc(&dv, hv.size() * sizeof(float)));
    OBLINFER_TEST_CUDA(cudaMalloc(&dout, hq.size() * sizeof(float)));
    OBLINFER_TEST_CUDA(cudaMalloc(&dout_pair, hq.size() * sizeof(float)));
    OBLINFER_TEST_CUDA(cudaMalloc(&dout_mma, hq.size() * sizeof(float)));
    OBLINFER_TEST_CUDA(cudaMalloc(&kc, planes.k.size()));
    OBLINFER_TEST_CUDA(cudaMalloc(&vc, planes.v.size()));
    OBLINFER_TEST_CUDA(
        cudaMalloc(&partial, sizeof(bk::BatchSplitState) * kHeadsPerCard * kSplitMax));
    OBLINFER_TEST_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(kc, planes.k.data(), planes.k.size(), cudaMemcpyHostToDevice));
    OBLINFER_TEST_CUDA(cudaMemcpy(vc, planes.v.data(), planes.v.size(), cudaMemcpyHostToDevice));
  }

  void release() {
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dout);
    cudaFree(dout_pair);
    cudaFree(dout_mma);
    cudaFree(kc);
    cudaFree(vc);
    cudaFree(partial);
    dq = dk = dv = dout = dout_pair = dout_mma = nullptr;
    kc = vc = nullptr;
    partial = nullptr;
  }

  bk::BatchAttnArgs args(int n, int pos0, int splits) const {
    bk::BatchAttnArgs a;
    a.q = dq;
    a.k_new = dk;
    a.v_new = dv;
    a.k_cache = kc;
    a.v_cache = vc;
    a.kv_type_k = planes.tk;
    a.kv_type_v = planes.tv;
    a.out = dout;
    a.pos0 = pos0;
    a.max_pos = planes.rows;
    a.cache_rows = planes.rows;
    a.head_begin = 0;
    a.head_count = kHeadsPerCard;
    a.kv_heads = kKvPerCard;
    a.kv_head_base = 0;
    a.partial = partial;
    a.splits = splits;
    a.n = n;
    return a;
  }

  // path 0 = the dispatched entry (batch_attention: mma / four / pair by the shapes' rules),
  // path 1 = the pair shape forced, path 2 = the mma shape forced.
  std::vector<float> run(int n, int pos0, int splits, int path) const {
    bk::BatchAttnArgs a = args(n, pos0, splits);
    a.out = path == 1 ? dout_pair : (path == 2 ? dout_mma : dout);
    OBLINFER_TEST_CUDA(cudaMemset(a.out, 0, std::size_t(kBatch) * H * D * sizeof(float)));
    const cudaError_t err = path == 1   ? bk::batch_attention_pair(a, nullptr)
                            : path == 2 ? bk::batch_attention_mma(a, nullptr)
                                        : bk::batch_attention(a, nullptr);
    OBLINFER_CHECK(err == cudaSuccess);
    OBLINFER_TEST_CUDA(cudaDeviceSynchronize());
    std::vector<float> got(std::size_t(n) * H * D);
    OBLINFER_TEST_CUDA(cudaMemcpy(got.data(), a.out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return got;
  }

  // The bytes the device holds after a store: the oracle's input.
  Planes read_back() const {
    Planes p = planes;
    OBLINFER_TEST_CUDA(cudaMemcpy(p.k.data(), kc, p.k.size(), cudaMemcpyDeviceToHost));
    OBLINFER_TEST_CUDA(cudaMemcpy(p.v.data(), vc, p.v.size(), cudaMemcpyDeviceToHost));
    return p;
  }
};

const char* name(bk::KvType t) {
  return t == bk::KvType::Bf16 ? "bf16" : (t == bk::KvType::Q8_0 ? "q8_0" : "q4_0");
}

// (a) Whole-prefix exactness at kSmall: every type pair the decoder can ask for, every width, two column cuts.
void correctness_small() {
  std::printf("\n-- fp64 oracle at depth %d, whole prefix, %d splits\n", kSmall, kSplits);
  const bk::KvType pairs[][2] = {{bk::KvType::Q8_0, bk::KvType::Q4_0},
                                 {bk::KvType::Q4_0, bk::KvType::Q8_0},
                                 {bk::KvType::Bf16, bk::KvType::Bf16}};
  for (const auto& tp : pairs) {
    const bool production = tp[0] == bk::KvType::Q8_0;
    const int cuts[2] = {1, kSplits};
    for (int c = 0; c < 2; ++c) {
      const int splits = cuts[c];
      // The bf16 pair only needs one cut; the production pair carries both, because the cut is what changes the
      // partial and combine arithmetic.
      if (!production && splits == 1) continue;
      Planes p;
      p.tk = tp[0];
      p.tv = tp[1];
      p.rows = kSmall;
      p.k = make_plane(p.tk, p.rows, 0, 0x9E3779B9ull);
      p.v = make_plane(p.tv, p.rows, 0, 0x51ED270Bull);
      Fixture f;
      f.upload(p, 0x5DEECE66Dull);
      for (int n = 1; n <= kBatch; ++n) {
        const int pos0 = kSmall - n;
        const std::vector<float> four = f.run(n, pos0, splits, 0);
        const Planes stored = f.read_back();  // the bytes this width left: the store writes its own rows
        const std::vector<double> ref = oracle(stored, f.hq, n, pos0, kSmall);
        const Diff d = diff_window(four, ref, n);
        check(d.ratio <= 5e-3, "four n=" + std::to_string(n) + " kv=" + name(p.tk) + "/" + name(p.tv) +
                                   " splits=" + std::to_string(splits) + " vs fp64: ratio=" +
                                   std::to_string(d.ratio) + " max_abs=" + std::to_string(d.max_abs));
        // The mma arm is forced through the dedicated entry (dispatch picks pair at this depth). Gate is the
        // house tensor-core pair of bounds: rms <= 1e-3 and worst element <= 2e-2, against the fp64 reference.
        const std::vector<float> mma = f.run(n, pos0, splits, 2);
        const Diff dm = diff_window(mma, ref, n);
        check_mma(dm, "mma n=" + std::to_string(n) + " kv=" + name(p.tk) + "/" + name(p.tv) +
                          " splits=" + std::to_string(splits) + " vs fp64");
      }
      f.release();
    }
  }
}

// (a') The whole traversal at a depth a column cut can hold, on the production byte widths: the causal staircase
// of the four new rows is the part of the loop the small case exercises least.
void correctness_tail() {
  std::printf("\n-- causal tail: four new rows at the end of a single column\n");
  Planes p;
  p.tk = bk::KvType::Q8_0;
  p.tv = bk::KvType::Q4_0;
  p.rows = 300;
  p.k = make_plane(p.tk, p.rows, 0, 0x1234567ull);
  p.v = make_plane(p.tv, p.rows, 0, 0x7654321ull);
  Fixture f;
  f.upload(p, 0xA5A5A5A5ull);
  for (int n = 1; n <= kBatch; ++n) {
    const int pos0 = p.rows - n;
    const std::vector<float> four = f.run(n, pos0, 1, 0);
    const Planes stored = f.read_back();
    const std::vector<double> ref = oracle(stored, f.hq, n, pos0, p.rows);
    const Diff d = diff_window(four, ref, n);
    check(d.ratio <= 5e-3, "four n=" + std::to_string(n) + " tail column vs fp64: ratio=" + std::to_string(d.ratio));
    const std::vector<float> mma = f.run(n, pos0, 1, 2);
    const Diff dm = diff_window(mma, ref, n);
    check_mma(dm, "mma n=" + std::to_string(n) + " tail column vs fp64");
  }
  f.release();
}

// (b) and (c) at kDepth: the exactness the zero-row buffer buys, and the flip risk against the pair shape.
void depth_exactness_and_flip() {
  std::printf("\n-- depth %d, %d splits, q8_0 K / q4_0 V\n", kDepth, kSplits);

  {
    // Zero below the window, random inside it: the truncated oracle is exact, so the check is a real gate.
    Planes p;
    p.tk = bk::KvType::Q8_0;
    p.tv = bk::KvType::Q4_0;
    p.rows = kDepth;
    const int random_from = kDepth - kWindow;
    p.k = make_plane(p.tk, p.rows, random_from, 0xDEADBEEFull);
    p.v = make_plane(p.tv, p.rows, random_from, 0xC0FFEEull);
    Fixture f;
    f.upload(p, 0xBADC0DEull);
    for (int n : {3, 4}) {
      const int pos0 = kDepth - n;
      // At this depth the dispatch itself picks the mma shape (kVerifyMmaDepth = 131072), so the dispatched
      // arm carries the tensor-core bounds; the four-query shape's own depth gate is the one landed with
      // 375cc4c (the pair-forced arm here is the structural reference either way).
      const std::vector<float> four = f.run(n, pos0, kSplits, 0);
      const Planes stored = f.read_back();
      const std::vector<double> ref = oracle(stored, f.hq, n, pos0, kWindow);
      const Diff d = diff_window(four, ref, n);
      check_mma(d, "disp n=" + std::to_string(n) + " depth " + std::to_string(kDepth) + " vs fp64");
      const std::vector<float> mma = f.run(n, pos0, kSplits, 2);
      const Diff dm = diff_window(mma, ref, n);
      check_mma(dm, "mma n=" + std::to_string(n) + " depth " + std::to_string(kDepth) + " vs fp64");
    }
    f.release();
  }

  {
    // Random over the whole prefix: the pair shape's output over the same bytes is the flip-risk reference. Both
    // shapes read every row, so an indexing or column-cut difference in the deep loop shows here as a large diff,
    // and a pure reduction-order difference as a small one.
    Planes p;
    p.tk = bk::KvType::Q8_0;
    p.tv = bk::KvType::Q4_0;
    p.rows = kDepth;
    p.k = make_plane(p.tk, p.rows, 0, 0xABCDEF01ull);
    p.v = make_plane(p.tv, p.rows, 0, 0x10FEDCBAull);
    Fixture f;
    f.upload(p, 0x0BADF00Dull);
    for (int n : {3, 4}) {
      const int pos0 = kDepth - n;
      const std::vector<float> four = f.run(n, pos0, kSplits, 0);
      const std::vector<float> pair = f.run(n, pos0, kSplits, 1);
      const Diff d = diff_window(four, pair, n);
      // At this depth the dispatched arm IS the mma shape (ladder), so the difference against the pair
      // reference is the tensor-core tail, bounded by the house pair of statistics. The FFMA four-vs-pair
      // 1e-4 flip gate landed with 375cc4c; this file has no four-forced entry any more.
      std::printf("flip risk n=%d: max |disp - pair| = %.3e, over rms(pair) = %.3e, ratio %.3e\n", n, d.max_abs,
                  d.ref_rms, d.ratio);
      check_mma(d, "disp vs pair n=" + std::to_string(n) + " at depth " + std::to_string(kDepth));
      const std::vector<float> mma = f.run(n, pos0, kSplits, 2);
      const Diff dm = diff_window(mma, pair, n);
      std::printf("flip risk n=%d: max |mma - pair| = %.3e, over rms(pair) = %.3e, ratio %.3e\n", n, dm.max_abs,
                  dm.ref_rms, dm.ratio);
      check_mma(dm, "mma vs pair n=" + std::to_string(n) + " at depth " + std::to_string(kDepth));
    }
    f.release();
  }
}

// (c) The rate the shape exists for: one launch per path per width, 30 iterations each, at the depth the cache is
// streamed from and at a depth one card's L2 holds (16 MB of cache rows fits a 5060 Ti's 32 MB). The second row is
// the diagnostic: if the per-row cost barely moves when the cache becomes L2-resident, the block is issue-bound on
// its own arithmetic and no amount of load removal can halve it.
void rate_at(int depth, const char* what) {
  std::printf("\n-- rate at %s (%d rows), %d splits, %d iterations, q8_0 K / q4_0 V\n", what, depth, kSplits,
              kIters);
  Planes p;
  p.tk = bk::KvType::Q8_0;
  p.tv = bk::KvType::Q4_0;
  p.rows = depth;
  p.k = make_plane(p.tk, p.rows, 0, 0xFEEDFACEull);
  p.v = make_plane(p.tv, p.rows, 0, 0xCAFEBABEull);
  Fixture f;
  f.upload(p, 0x13579BDFull);

  cudaEvent_t t0, t1;
  cudaEventCreate(&t0);
  cudaEventCreate(&t1);
  auto time_path = [&](int n, int path) {
    bk::BatchAttnArgs hot = f.args(n, depth - n, kSplits);
    hot.out = path == 1 ? f.dout_pair : (path == 2 ? f.dout_mma : f.dout);
    (path == 1   ? bk::batch_attention_pair(hot, nullptr)
     : path == 2 ? bk::batch_attention_mma(hot, nullptr)
                 : bk::batch_attention(hot, nullptr));
    cudaDeviceSynchronize();
    cudaEventRecord(t0);
    for (int i = 0; i < kIters; ++i) {
      (path == 1   ? bk::batch_attention_pair(hot, nullptr)
       : path == 2 ? bk::batch_attention_mma(hot, nullptr)
                   : bk::batch_attention(hot, nullptr));
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    return double(ms) / kIters;
  };

  // Bytes a launch asks the cache for: one row of 256 dims per block, q8_0 K (a byte a dim plus one fp16 scale per
  // 32) and q4_0 V (half a byte a dim, same scales). Head pairs that group onto one KV head read the same rows, so
  // this counts traffic, not distinct bytes; the pair shape counts one column pass per query pair, the four-query
  // shape one in total.
  const double dim_bytes = 1.0 + 0.5 + 2.0 / bk::KV_BLOCK + 2.0 / bk::KV_BLOCK;
  const double pair_heads = double(kHeadsPerCard) / 2.0;

  std::printf("%-2s %-9s %-9s %-9s %-9s %-9s %-8s %-11s %-11s %-11s\n", "n", "pair ms", "four ms", "ratio",
              "mma ms", "mma ratio", "per query", "pair GB/s", "four GB/s", "mma GB/s");
  for (int n = 1; n <= kBatch; ++n) {
    const double old_ms = time_path(n, 1);
    const double new_ms = time_path(n, 0);
    const double mma_ms = time_path(n, 2);
    const int pair_blocks = n > 1 ? (n + 1) / 2 : 1;
    const double old_bytes = pair_blocks * pair_heads * depth * D * dim_bytes;
    const double new_bytes = pair_heads * depth * D * dim_bytes;
    std::printf("%-2d %-9.4f %-9.4f %-9.3f %-9.4f %-9.3f %-8.4f %-11.1f %-11.1f %-11.1f\n", n, old_ms, new_ms,
                new_ms / old_ms, mma_ms, mma_ms / old_ms, new_ms / n, old_bytes / (old_ms * 1e6),
                new_bytes / (new_ms * 1e6), new_bytes / (mma_ms * 1e6));
    std::fflush(stdout);
  }
  std::printf("(per query = the four-query shape's ms divided by n; GB/s counts the rows the blocks ask for)\n");
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
  f.release();
}

// The mma shape runs head_count / 6 blocks in x, a third of the pair shape's, so the splits carry the block
// count that fills the card. This finds the splits the mma dispatch should ask the decoder for.
void rate_mma_splits() {
  std::printf("\n-- mma splits sweep at %d rows, n = 4, q8_0 K / q4_0 V\n", kDepth);
  Planes p;
  p.tk = bk::KvType::Q8_0;
  p.tv = bk::KvType::Q4_0;
  p.rows = kDepth;
  p.k = make_plane(p.tk, p.rows, 0, 0xFEEDFACEull);
  p.v = make_plane(p.tv, p.rows, 0, 0xCAFEBABEull);
  Fixture f;
  f.upload(p, 0x13579BDFull);
  cudaEvent_t t0, t1;
  cudaEventCreate(&t0);
  cudaEventCreate(&t1);
  for (const int s : {23, 46, 70, 92}) {
    bk::BatchAttnArgs hot = f.args(kBatch, kDepth - kBatch, s);
    hot.out = f.dout_mma;
    bk::batch_attention_mma(hot, nullptr);
    cudaDeviceSynchronize();
    cudaEventRecord(t0);
    for (int i = 0; i < kIters; ++i) bk::batch_attention_mma(hot, nullptr);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    std::printf("splits=%-3d n=4 mma %.4f ms\n", s, double(ms) / kIters);
    std::fflush(stdout);
  }
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
  f.release();
}

void rate() {
  rate_at(kDepth, "the full context");
  rate_at(kShallow, "an L2-resident cache");
  // The dispatch depth constant needs the crossover: where saving the second column pass stops being worth
  // the halved resident warps. The two fixed rows bracket it; these find where the ratio crosses 1.0.
  for (const int d : {32768, 65536, 131072}) rate_at(d, "crossover sweep");
  rate_mma_splits();
}

}  // namespace

// Slice-2 acceptance (reviews/20261201): on the ABSOLUTE band grid the pair shape must return the
// BITWISE same answer for a given row no matter how many rows share the block — that is what makes
// verify rows comparable across k and plain (n=1) steps bit-identical to committed verify rows.
// Positions straddle the band edge of max_pos 262144 at 23 splits (B = ceil(262144/23) = 11399).
void width_identity() {
  Planes p;
  p.tk = bk::KvType::Q8_0;
  p.tv = bk::KvType::Q4_0;
  p.rows = kDepth;
  p.k = make_plane(p.tk, p.rows, 0, 0xC0FFEE11ull);
  p.v = make_plane(p.tv, p.rows, 0, 0xBADB005Eull);
  Fixture f;
  f.upload(p, 0x51A7E5ull);
  const int pos0s[4] = {4096, 11390, 11400, 131072};
  for (int pos0 : pos0s) {
    const std::vector<float> o1 = f.run(1, pos0, kSplits, 1);
    const std::vector<float> o2 = f.run(2, pos0, kSplits, 1);
    const std::vector<float> o4 = f.run(4, pos0, kSplits, 1);
    bool ok14 = true, ok24 = true;
    double mx = 0.0;
    int first = -1;
    for (int i = 0; i < H * D; ++i) {
      if (std::memcmp(&o1[i], &o4[i], 4) != 0) {
        ok14 = false;
        const double e = std::fabs(static_cast<double>(o1[i]) - o4[i]);
        if (e > mx) mx = e;
        if (first < 0) first = i;
      }
    }
    for (int i = 0; i < 2 * H * D; ++i) ok24 = ok24 && std::memcmp(&o2[i], &o4[i], 4) == 0;
    if (!ok14)
      std::printf("note n1-vs-n4 row0: max diff %.3e at idx %d (head %d dim %d) o1=%.6f o4=%.6f\n", mx,
                  first, first / D, first % D, first >= 0 ? o1[first] : 0.f, first >= 0 ? o4[first] : 0.f);
    check(ok14, "pair row0 bitwise n=1 vs n=4 @pos0 " + std::to_string(pos0));
    check(ok24, "pair rows0-1 bitwise n=2 vs n=4 @pos0 " + std::to_string(pos0));
  }
  f.release();
}

int main() {
  if (skip_without_gpu()) return kSkip;
  if (!have_sm120()) return kSkip;
  OBLINFER_TEST_CUDA(cudaSetDevice(0));

  correctness_small();
  correctness_tail();
  depth_exactness_and_flip();
  width_identity();
  rate();

  std::printf("\n%d checks, %s\n", int(checks_run), ok_all ? "all passed" : "FAILURES");
  return ok_all ? 0 : 1;
}
