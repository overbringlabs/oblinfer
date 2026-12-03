// Chunked causal attention of the Qwen3.6-35B-A3B full-attention layers (kernels/attn/prefill_flash.*): a
// whole chunk of query rows against the layer's cache in one pass, which is what a prefill wider than the
// eight-row verify block needs. The reference is FP64 over the *same* cache bytes, history included, so the
// q8_0 / q4_0 / bf16 decode and its per-block scales are exercised with real data instead of a zeroed cache.
//
// Covered:
//   - parity with the FP64 oracle at n = 1..512, both query tiles, with and without key splits;
//   - parity with the shipped path: the chunk against n single-token decode calls over the same cache, which
//     is the path prefill replaces;
//   - the causal staircase: every query row against its own prefix, by perturbing the chunk's later rows and
//     requiring the earlier rows to stay bit here for bit, and by poisoning the cache above the chunk;
//   - all three cache formats on both sides, and mixed K / V;
//   - the head split across two cards (kv_heads = 1, kv_head_base = card), which is the two-card prefill;
//   - the argument guards and the inert state an empty split writes.
//
// `--bench` times one layer's attention pass: the chunk kernel against the shipped per-8-row path at
// 32768 / 98304 / 258048 for n = 8 / 64 / 128 / 512, and the 512-row case across two cards. `--mma` runs the
// same sweep through the tensor-core blocks, which are one KV head's whole GQA group over 16 query rows.
//
// The CUDA comparison runs only on sm_120 (the pack builds for sm_120a) unless `--force` is given; the host
// halves run everywhere.
#include "common/test_util.h"

#include "arch/qwen35moe/kernels/attn/decode_attn.h"
#include "arch/qwen35moe/kernels/attn/prefill_flash.h"
#include "arch/qwen35moe/kernels/batch/batch_attn.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace oblinfer::test;

namespace {

namespace attn = oblinfer::arch::qwen35moe::kernels;
constexpr int H = attn::ATTN_HEADS;
constexpr int KV = attn::ATTN_KV_HEADS;
constexpr int D = attn::ATTN_HEAD_DIM;
constexpr int NARROW = attn::PREFILL_TILE_Q;        // 32 rows, 256 threads: the measured default
constexpr int WIDE = attn::PREFILL_TILE_Q_WIDE;     // 64 rows, 512 threads
constexpr float kSentinel = 1234.5f;

// The tensor-core chunk stages every KV tile to f16 before it multiplies, so its error floor is the f16 round of
// the staged operands: 2.4e-4 relative per element, an order below the cache's own q8_0 quantisation (5.8e-3).
// The FFMA chunk keeps the pack's 1e-5 gate; the mma form carries the two bounds its operands justify:
//   * RMS error over the whole chunk <= 1e-3 of the reference rms. Measured 2.6e-4..3.9e-4, i.e. the f16
//     operand floor once the softmax's average has spread it out.
//   * worst single element <= 2e-2 of the rms. Measured 8.0e-3 at n = 512 (2 M samples of a flat softmax, where
//     the reference rms is smallest); it is a tail statistic, so it is bounded separately instead of being
//     allowed to set the average.
constexpr double kMmaRmsTol = 1e-3;
constexpr double kMmaMaxTol = 2e-2;

// The mma path's gate: both the RMS and the worst element, so a localised fault cannot hide under a good average
// and a drifting average cannot hide under a loose tail bound.
bool close_mma(const char* tag, const std::vector<float>& got, const std::vector<float>& ref) {
  double worst = 0.0, sum2 = 0.0, err2 = 0.0;
  std::size_t at = 0, bad = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double e = double(got[i]) - double(ref[i]);
    sum2 += double(ref[i]) * double(ref[i]);
    err2 += e * e;
    if (!std::isfinite(got[i])) ++bad;
    if (std::fabs(e) > worst) {
      worst = std::fabs(e);
      at = i;
    }
  }
  const double rms = std::sqrt(sum2 / double(ref.size()));
  const double e_rms = std::sqrt(err2 / double(ref.size()));
  const bool ok = bad == 0 && e_rms <= kMmaRmsTol * rms && worst <= kMmaMaxTol * rms;
  std::printf("%s %s: err_rms=%.3e (%.2e of rms, tol %.0e) max_abs=%.3e (%.2e of rms, tol %.0e)%s"
              " worst=row %zu head %zu\n",
              ok ? "PASS" : "FAIL", tag, e_rms, e_rms / rms, kMmaRmsTol, worst, worst / rms, kMmaMaxTol,
              bad ? " non-finite" : "", at / (D * H), (at / D) % H);
  return ok;
}

bool have_usable_gpu(bool force) {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
    std::printf("skip CUDA comparison: no CUDA device\n");
    return false;
  }
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
  if (!force && (p.major != 12 || p.minor != 0)) {
    std::printf("skip CUDA comparison: %s is sm_%d%d, the kernel builds for sm_120a\n", p.name, p.major, p.minor);
    return false;
  }
  std::printf("device: %s (sm_%d%d, %d SMs)\n", p.name, p.major, p.minor, p.multiProcessorCount);
  return true;
}

const char* kv_label(attn::KvType t) {
  return t == attn::KvType::Q8_0 ? "q8_0" : t == attn::KvType::Q4_0 ? "q4_0" : "bf16";
}

const char* cache_name(attn::KvType tk, attn::KvType tv) {
  static char buf[64];  // the test is single-threaded
  if (tk == tv) return kv_label(tk);
  std::snprintf(buf, sizeof buf, "%s K, %s V", kv_label(tk), kv_label(tv));
  return buf;
}

bool is_v2_impl(int impl) { return impl == attn::kAttnMmaV2 || impl == attn::kAttnMmaV2F16; }
bool is_mma_impl(int impl) { return impl == attn::kAttnMma || is_v2_impl(impl); }
const char* impl_suffix(int impl) {
  return impl == attn::kAttnMma ? " mma" : impl == attn::kAttnMmaV2 ? " mma-v2" : impl == attn::kAttnMmaV2F16 ? " mma-v2-f16" : "";
}

// max |got - ref| against the rms of the reference, the bar every attention test in this pack uses.
bool close(const char* tag, const std::vector<float>& got, const std::vector<float>& ref, double tol = 1e-5) {
  double worst = 0.0, rms = 0.0;
  std::size_t at = 0;
  // A NaN compares false against every bound, so a non-finite output would pass the ratio test silently.
  std::size_t bad = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double e = std::fabs(double(got[i]) - double(ref[i]));
    rms += double(ref[i]) * double(ref[i]);
    if (!std::isfinite(got[i])) ++bad;
    if (e > worst) {
      worst = e;
      at = i;
    }
  }
  rms = std::sqrt(rms / double(ref.size()));
  double err2 = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double e = double(got[i]) - double(ref[i]);
    err2 += e * e;
  }
  const double ratio = worst / (rms > 1e-12 ? rms : 1.0);
  const bool ok = ratio <= tol && bad == 0;
  std::printf("%s %s: max_abs=%.3e rms(ref)=%.3e ratio=%.3e err_rms=%.3e (tol %.1e)%s worst=row %zu head %zu\n",
              ok ? "PASS" : "FAIL", tag, worst, rms, ratio, std::sqrt(err2 / double(ref.size())), tol,
              bad ? " non-finite" : "", at / (D * H), (at / D) % H);
  return ok;
}

bool bitwise_equal(const char* tag, const std::vector<float>& got, const std::vector<float>& ref) {
  bool same = got.size() == ref.size();
  for (std::size_t i = 0; same && i < got.size(); ++i) {
    if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
      std::printf("FAIL %s: first mismatch at row %zu head %zu dim %d got %.9g want %.9g\n", tag, i / (D * H),
                  (i / D) % H, int(i % D), double(got[i]), double(ref[i]));
      same = false;
    }
  }
  if (same) std::printf("PASS %s: bitwise equal\n", tag);
  return same;
}

float read_cache(const void* base, attn::KvType type, std::size_t index, std::uint64_t values) {
  if (type == attn::KvType::Bf16) return __bfloat162float(static_cast<const __nv_bfloat16*>(base)[index]);
  if (type == attn::KvType::Q4_0) {
    const std::uint8_t packed = attn::kv_q4_values(base)[index / 2];
    return (float(int((packed >> (4 * (index & 1))) & 0xFu)) - 8.0f) *
           __half2float(attn::kv_q4_scales(base, values)[index / attn::KV_BLOCK]);
  }
  return float(attn::kv_q8_values(const_cast<void*>(base))[index]) *
         __half2float(attn::kv_q8_scales(base, values)[index / attn::KV_BLOCK]);
}

// The cache's own quantisation, mirrored on the host: one fp16 scale per 32-value block over the values array.
// Rows past `filled` stay zero.
std::vector<std::uint8_t> fill_cache(const std::vector<float>& src, int max_pos, int kv_heads, attn::KvType type,
                                     int filled) {
  const std::size_t values = std::size_t(max_pos) * kv_heads * D;
  std::vector<std::uint8_t> bytes(std::size_t(attn::kv_cache_bytes(type, max_pos, kv_heads)));
  if (type == attn::KvType::Bf16) {
    auto* as_bf = reinterpret_cast<__nv_bfloat16*>(bytes.data());
    for (std::size_t i = 0; i < std::size_t(filled) * kv_heads * D; ++i) as_bf[i] = __float2bfloat16(src[i]);
    return bytes;
  }
  if (type == attn::KvType::Q4_0) {
    auto* vals4 = attn::kv_q4_values(bytes.data());
    auto* scales4 = const_cast<__half*>(attn::kv_q4_scales(bytes.data(), values));
    const std::size_t blocks = std::size_t(filled) * kv_heads * D / attn::KV_BLOCK;
    for (std::size_t blk = 0; blk < blocks; ++blk) {
      const float* row = src.data() + blk * attn::KV_BLOCK;
      float amax = 0.0f;
      for (int i = 0; i < attn::KV_BLOCK; ++i) amax = std::max(amax, std::fabs(row[i]));
      const float d = amax > 0.0f ? amax / 8.0f : 1.0f;
      scales4[blk] = __float2half(d);
      for (int i = 0; i < attn::KV_BLOCK / 2; ++i) {
        vals4[blk * (attn::KV_BLOCK / 2) + i] = std::uint8_t(attn::kv_q4_nibble(row[2 * i], d) |
                                                             attn::kv_q4_nibble(row[2 * i + 1], d) << 4);
      }
    }
    return bytes;
  }
  auto* vals = attn::kv_q8_values(bytes.data());
  auto* scales = const_cast<__half*>(attn::kv_q8_scales(bytes.data(), values));
  const std::size_t blocks = std::size_t(filled) * kv_heads * D / attn::KV_BLOCK;
  for (std::size_t blk = 0; blk < blocks; ++blk) {
    float vmax = 0.0f;
    for (int i = 0; i < attn::KV_BLOCK; ++i) vmax = std::max(vmax, std::fabs(src[blk * attn::KV_BLOCK + i]));
    const float d = vmax > 0.0f ? vmax / 127.0f : 1.0f;
    scales[blk] = __float2half(d);
    for (int i = 0; i < attn::KV_BLOCK; ++i)
      vals[blk * attn::KV_BLOCK + i] = std::int8_t(std::lround(src[blk * attn::KV_BLOCK + i] / d));
  }
  return bytes;
}

struct Case {
  int pos0 = 0;
  int n = 0;
  int max_pos = 0;
  attn::KvType tk = attn::KvType::Q8_0, tv = attn::KvType::Q8_0;
  int impl = attn::kAttnFfma;
  std::vector<float> q, k_new, v_new;
  std::vector<std::uint8_t> kc, vc;
};

// History below pos0, the chunk itself from k_new / v_new, and (optionally) a poisoned future above it: rows
// past the chunk are never in scope, so a kernel that reads them lands on 1e6 and shows up in the output.
Case make_case(int pos0, int n, int max_pos, attn::KvType tk, attn::KvType tv, unsigned seed,
               bool poison_future = true) {
  Case c;
  c.pos0 = pos0;
  c.n = n;
  c.max_pos = max_pos;
  c.tk = tk;
  c.tv = tv;
  Rng rng(seed);
  c.q.resize(std::size_t(n) * H * D);
  c.k_new.resize(std::size_t(n) * KV * D);
  c.v_new.resize(std::size_t(n) * KV * D);
  for (auto& v : c.q) v = float(rng.normal());
  for (auto& v : c.k_new) v = float(rng.normal());
  for (auto& v : c.v_new) v = float(rng.normal());
  std::vector<float> hist(std::size_t(max_pos) * KV * D), hist_v(std::size_t(max_pos) * KV * D);
  for (auto& v : hist) v = float(rng.normal());
  for (auto& v : hist_v) v = float(rng.normal());
  if (poison_future) {
    for (int p = pos0 + n; p < max_pos; ++p) {
      for (int h = 0; h < KV; ++h) {
        for (int d = 0; d < D; ++d) {
          const std::size_t at = (std::size_t(p) * KV + h) * D + d;
          hist[at] = 1e6f;
          hist_v[at] = 1e6f;
        }
      }
    }
  }
  c.kc = fill_cache(hist, max_pos, KV, tk, max_pos);
  c.vc = fill_cache(hist_v, max_pos, KV, tv, max_pos);
  return c;
}

attn::PrefillAttnArgs host_args(Case& c, float* out) {
  attn::PrefillAttnArgs a;
  a.q = c.q.data();
  a.k_new = c.k_new.data();
  a.v_new = c.v_new.data();
  a.k_cache = c.kc.data();
  a.v_cache = c.vc.data();
  a.out = out;
  a.pos0 = c.pos0;
  a.n = c.n;
  a.max_pos = c.max_pos;
  a.kv_type_k = c.tk;
  a.kv_type_v = c.tv;
  a.impl = c.impl;
  return a;
}

// One chunk on the device against the FP64 reference over the same bytes.
bool parity_case(const char* tag, int pos0, int n, int max_pos, int tile_q, int splits, attn::KvType tk,
                 attn::KvType tv, unsigned seed, int impl = attn::kAttnFfma) {
  Case c = make_case(pos0, n, max_pos, tk, tv, seed);
  c.impl = impl;
  Case cpu = c;
  std::vector<float> ref(std::size_t(n) * H * D, 0.0f);
  attn::prefill_attention_cpu(host_args(cpu, ref.data()));

  DeviceArray<float> dq(c.q), dk(c.k_new), dv(c.v_new), dout(std::size_t(n) * H * D);
  DeviceArray<std::uint8_t> dkc(c.kc), dvc(c.vc);
  DeviceArray<attn::PrefillSplitState> dpart(std::size_t(H) * n * splits);
  std::unique_ptr<DeviceArray<std::uint8_t>> dkf16, dvf16;
  attn::PrefillAttnArgs a = host_args(c, dout.get());
  a.q = dq.get();
  a.k_new = dk.get();
  a.v_new = dv.get();
  a.k_cache = dkc.get();
  a.v_cache = dvc.get();
  if (is_v2_impl(impl)) {
    const std::size_t fb = attn::prefill_kv_f16_bytes(max_pos, KV);
    dkf16.reset(new DeviceArray<std::uint8_t>(fb));
    dvf16.reset(new DeviceArray<std::uint8_t>(fb));
    a.k_f16 = dkf16->get();
    a.v_f16 = dvf16->get();
  }
  a.tile_q = tile_q;
  a.splits = splits;
  a.partial = splits > 1 ? dpart.get() : nullptr;
  if (attn::prefill_attention(a, nullptr) != cudaSuccess) {
    std::printf("FAIL %s: launch\n", tag);
    return false;
  }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));

  char name[192];
  std::snprintf(name, sizeof name, "%s n %d pos0 %d tile %d splits %d (%s cache)%s", tag, n, pos0, tile_q, splits,
                cache_name(tk, tv), impl_suffix(impl));
  const std::vector<float> got_all = dout.download();
  bool ok = is_mma_impl(impl) ? close_mma(name, got_all, ref) : close(name, got_all, ref);
  {
    // The device store and the FP64 mirror must leave the same bytes, or the two sides are not comparing the
    // same cache at all.
    const std::vector<std::uint8_t> dk = dkc.download(), dv = dvc.download();
    int bad_k = 0, bad_v = 0;
    for (std::size_t i = 0; i < cpu.kc.size(); ++i) bad_k += (dk[i] != cpu.kc[i]);
    for (std::size_t i = 0; i < cpu.vc.size(); ++i) bad_v += (dv[i] != cpu.vc[i]);
    // The two sides must be looking at the same cache: the store kernel's bytes are the mirror's, exactly.
    std::printf("%s %s: cache bytes vs the FP64 mirror: %d of %zu K, %d of %zu V differ\n",
                bad_k == 0 && bad_v == 0 ? "PASS" : "FAIL", name, bad_k, cpu.kc.size(), bad_v, cpu.vc.size());
    ok = ok && bad_k == 0 && bad_v == 0;
    // Rows whose error is far above the mean isolate a mask or staging fault from a rounding difference.
    double err2 = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) err2 += double(got_all[i] - ref[i]) * double(got_all[i] - ref[i]);
    const double e_rms = std::sqrt(err2 / double(ref.size()));
    if (e_rms > 0) {
      for (int t = 0; t < n; ++t) {
        double w = 0.0;
        for (int i = 0; i < H * D; ++i) {
          const std::size_t at = std::size_t(t) * H * D + i;
          w = std::max(w, std::fabs(double(got_all[at]) - double(ref[at])));
        }
        if (w > 20.0 * e_rms) std::printf("      row %d worst %.3e (%.1fx err rms)\n", t, w, w / e_rms);
      }
    }
  }

  if (splits > 1) {
    // An empty split must leave the inert state (m = -inf, l = 0, acc = 0) and must not poison the merge.
    const std::vector<attn::PrefillSplitState> states = dpart.download();
    int empty = 0;
    bool sane = true;
    for (int h = 0; h < H; ++h) {
      for (int t = 0; t < n; ++t) {
        for (int s = 0; s < splits; ++s) {
          const attn::PrefillSplitState& st = states[(std::size_t(h) * n + t) * splits + s];
          if (st.m == -INFINITY) {
            ++empty;
            if (st.l != 0.0f) sane = false;
            for (int d = 0; d < D; ++d)
              if (st.acc[d] != 0.0f) sane = false;
            continue;
          }
          if (!std::isfinite(st.m) || !std::isfinite(st.l) || st.l <= 0.0f) sane = false;
          for (int d = 0; d < D; ++d)
            if (!std::isfinite(st.acc[d])) sane = false;
        }
      }
    }
    std::printf("%s %s: split states sane (%d of %d empty)\n", sane ? "PASS" : "FAIL", name, empty,
                H * n * splits);
    ok = ok && sane;
  }
  return ok;
}

// The chunk against the shipped path it replaces: n single-token decode calls over the same cache. Both are
// FP32 implementations of the same softmax, so the bar is the same 1e-5 of the reference rms; the number
// printed is the kernel-to-kernel difference.
bool shipped_decode_case(const char* tag, int pos0, int n, attn::KvType type, unsigned seed,
                         int impl = attn::kAttnFfma) {
  Case c = make_case(pos0, n, pos0 + n + 8, type, type, seed);
  c.impl = impl;
  const int max_pos = c.max_pos;

  DeviceArray<float> cq(c.q), ck(c.k_new), cv(c.v_new), cout(std::size_t(n) * H * D);
  DeviceArray<std::uint8_t> ckc(c.kc), cvc(c.vc);
  std::unique_ptr<DeviceArray<std::uint8_t>> ckf16, cvf16;
  attn::PrefillAttnArgs a = host_args(c, cout.get());
  a.q = cq.get();
  a.k_new = ck.get();
  a.v_new = cv.get();
  a.k_cache = ckc.get();
  a.v_cache = cvc.get();
  if (is_v2_impl(impl)) {
    const std::size_t fb = attn::prefill_kv_f16_bytes(max_pos, KV);
    ckf16.reset(new DeviceArray<std::uint8_t>(fb));
    cvf16.reset(new DeviceArray<std::uint8_t>(fb));
    a.k_f16 = ckf16->get();
    a.v_f16 = cvf16->get();
  }
  a.splits = 1;
  if (attn::prefill_attention(a, nullptr) != cudaSuccess) {
    std::printf("FAIL %s: chunk launch\n", tag);
    return false;
  }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  const std::vector<float> chunk = cout.download();

  // The shipped path: a fresh copy of the same inputs, then one decode call per row at its own position.
  DeviceArray<float> dq(c.q), dk(c.k_new), dv(c.v_new), dout(std::size_t(n) * H * D);
  DeviceArray<std::uint8_t> dkc(c.kc), dvc(c.vc);
  for (int t = 0; t < n; ++t) {
    attn::DecodeAttnArgs d;
    d.q = dq.get() + std::size_t(t) * H * D;
    d.k_new = dk.get() + std::size_t(t) * KV * D;
    d.v_new = dv.get() + std::size_t(t) * KV * D;
    d.k_cache = dkc.get();
    d.v_cache = dvc.get();
    d.kv_type_k = type;
    d.kv_type_v = type;
    d.out = dout.get() + std::size_t(t) * H * D;
    d.pos = pos0 + t;
    d.max_pos = max_pos;
    if (attn::decode_attention(d, nullptr) != cudaSuccess) {
      std::printf("FAIL %s: decode launch at row %d\n", tag, t);
      return false;
    }
  }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));

  char name[160];
  std::snprintf(name, sizeof name, "%s: chunk n %d at pos0 %d vs %d single-token calls (%s)%s", tag, n, pos0, n,
                kv_label(type), impl_suffix(impl));
  return is_mma_impl(impl) ? close_mma(name, chunk, dout.download()) : close(name, chunk, dout.download());
}

bool run_chunk(const Case& in, std::vector<float>& out) {
  DeviceArray<float> dq(in.q), dk(in.k_new), dv(in.v_new);
  DeviceArray<std::uint8_t> dkc(in.kc), dvc(in.vc);
  DeviceArray<float> dout(out.size());
  Case copy = in;
  std::unique_ptr<DeviceArray<std::uint8_t>> dkf16, dvf16;
  attn::PrefillAttnArgs a = host_args(copy, dout.get());
  a.q = dq.get();
  a.k_new = dk.get();
  a.v_new = dv.get();
  a.k_cache = dkc.get();
  a.v_cache = dvc.get();
  if (is_v2_impl(in.impl)) {
    const std::size_t fb = attn::prefill_kv_f16_bytes(in.max_pos, KV);
    dkf16.reset(new DeviceArray<std::uint8_t>(fb));
    dvf16.reset(new DeviceArray<std::uint8_t>(fb));
    a.k_f16 = dkf16->get();
    a.v_f16 = dvf16->get();
  }
  if (attn::prefill_attention(a, nullptr) != cudaSuccess) return false;
  out = dout.download();
  return true;
}

// The causal staircase, in the direction that can fail: perturb the chunk's rows from `cut` up and require
// every row below it to stay bit here for bit, while at least one row at or above it moves. Then the same for
// a cache poisoned above the chunk, which no query may read at all.
bool causal_case(int pos0, int n, attn::KvType type, int impl = attn::kAttnFfma) {
  Case c = make_case(pos0, n, pos0 + n + 16, type, type, 91);
  c.impl = impl;
  Case clean = make_case(pos0, n, pos0 + n + 16, type, type, 91, /*poison_future=*/false);
  clean.impl = impl;
  const int cut = n / 2;

  std::vector<float> base(std::size_t(n) * H * D, 0.0f), bumped(base.size()), quiet(base.size());
  if (!run_chunk(c, base) || !run_chunk(clean, quiet)) {
    std::printf("FAIL causal: launch\n");
    return false;
  }
  char tail[128];
  std::snprintf(tail, sizeof tail, "causal tail (n %d, %s): the poisoned cache above the chunk changes nothing",
                n, kv_label(type));
  const bool ok = bitwise_equal(tail, quiet, base);

  // Rows at and above the cut carry different k and v: only the queries at or above it may notice.
  Case high = c;
  for (std::size_t i = std::size_t(cut) * KV * D; i < high.k_new.size(); ++i) {
    high.k_new[i] += 0.5f;
    high.v_new[i] -= 0.5f;
  }
  if (!run_chunk(high, bumped)) {
    std::printf("FAIL causal: second launch\n");
    return false;
  }

  bool below_same = true, above_moved = false;
  for (int t = 0; t < n; ++t) {
    for (std::size_t i = 0; i < std::size_t(H) * D; ++i) {
      const std::size_t at = std::size_t(t) * H * D + i;
      const bool same = std::memcmp(&base[at], &bumped[at], sizeof(float)) == 0;
      if (t < cut && !same) below_same = false;
      if (t >= cut && !same) above_moved = true;
    }
  }
  std::printf("%s causal staircase (n %d, cut %d, %s%s): rows below the cut unchanged, rows above moved\n",
              below_same && above_moved ? "PASS" : "FAIL", n, cut, kv_label(type), impl_suffix(impl));
  if (!below_same) std::printf("      a row below the cut read rows it must not see\n");
  if (!above_moved) std::printf("      the perturbation never reached the outputs, the case proves nothing\n");
  return ok && below_same && above_moved;
}

// Head split across two cards: card c holds one KV head (kv_heads = 1, kv_head_base = c) and attends the eight
// query heads that group onto it, which is how the two cards run prefill without exchanging anything. The two
// halves must rebuild the single-cache FP64 result.
bool head_split_case(int pos0, int n, attn::KvType type, unsigned seed, int impl = attn::kAttnFfma) {
  int devices = 0;
  OBLINFER_TEST_CUDA(cudaGetDeviceCount(&devices));
  const bool two = devices >= 2;
  if (!two) std::printf("note head split: one device, the two halves run in sequence\n");

  Case c = make_case(pos0, n, pos0 + n + 8, type, type, seed);
  c.impl = impl;
  Case cpu = c;
  std::vector<float> ref(std::size_t(n) * H * D, 0.0f);
  attn::prefill_attention_cpu(host_args(cpu, ref.data()));

  // Per card: the cache of one KV head, decoded from the whole cache's bytes so both cards start from the
  // values the single-cache run holds.
  std::vector<std::uint8_t> kc[2], vc[2];
  const std::uint64_t whole_values = std::uint64_t(c.max_pos) * KV * D;
  for (int card = 0; card < 2; ++card) {
    std::vector<float> slice(std::size_t(c.max_pos) * D), slice_v(slice.size());
    for (int p = 0; p < c.max_pos; ++p) {
      const std::size_t src = (std::size_t(p) * KV + card) * D;
      for (int d = 0; d < D; ++d) {
        slice[std::size_t(p) * D + d] = read_cache(c.kc.data(), type, src + d, whole_values);
        slice_v[std::size_t(p) * D + d] = read_cache(c.vc.data(), type, src + d, whole_values);
      }
    }
    kc[card] = fill_cache(slice, c.max_pos, 1, type, c.max_pos);
    vc[card] = fill_cache(slice_v, c.max_pos, 1, type, c.max_pos);
  }

  bool ok = true;
  for (int card = 0; card < 2; ++card) {
    if (two) OBLINFER_TEST_CUDA(cudaSetDevice(card));
    DeviceArray<float> dq(c.q), dk(c.k_new), dv(c.v_new), dout(std::size_t(n) * H * D);
    DeviceArray<std::uint8_t> dkc(kc[card]), dvc(vc[card]);
    std::unique_ptr<DeviceArray<std::uint8_t>> dkf16, dvf16;
    attn::PrefillAttnArgs a = host_args(c, dout.get());
    a.q = dq.get();
    a.k_new = dk.get();
    a.v_new = dv.get();
    a.k_cache = dkc.get();
    a.v_cache = dvc.get();
    if (is_v2_impl(impl)) {
      const std::size_t fb = attn::prefill_kv_f16_bytes(c.max_pos, 1);
      dkf16.reset(new DeviceArray<std::uint8_t>(fb));
      dvf16.reset(new DeviceArray<std::uint8_t>(fb));
      a.k_f16 = dkf16->get();
      a.v_f16 = dvf16->get();
    }
    a.kv_heads = 1;
    a.kv_head_base = card;
    a.head_begin = card * (H / 2);
    a.head_count = H / 2;
    a.splits = 1;
    if (attn::prefill_attention(a, nullptr) != cudaSuccess) {
      ok = false;
      continue;
    }
    OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
    const std::vector<float> got = dout.download();
    // Only this card's heads are its result: the other half is another card's output slice.
    std::vector<float> mine(std::size_t(n) * (H / 2) * D, 0.0f), want(mine.size(), 0.0f);
    for (int t = 0; t < n; ++t) {
      for (int h = 0; h < H / 2; ++h) {
        const std::size_t src = (std::size_t(t) * H + card * (H / 2) + h) * D;
        const std::size_t dst = (std::size_t(t) * (H / 2) + h) * D;
        for (int d = 0; d < D; ++d) {
          mine[dst + d] = got[src + d];
          want[dst + d] = ref[src + d];
        }
      }
    }
    char tag[160];
    std::snprintf(tag, sizeof tag, "head split card %d (heads %d..%d, %s%s, two devices %d)", card,
                  card * (H / 2), card * (H / 2) + H / 2 - 1, kv_label(type), impl_suffix(impl), int(two));
    ok = (is_mma_impl(impl) ? close_mma(tag, mine, want) : close(tag, mine, want)) && ok;
  }
  if (two) OBLINFER_TEST_CUDA(cudaSetDevice(0));
  return ok;
}

// The guards: a range or a chunk the kernel cannot serve is refused before anything is launched.
bool guard_case() {
  Case c = make_case(8, 8, 32, attn::KvType::Q8_0, attn::KvType::Q8_0, 5);
  std::vector<float> out(std::size_t(8) * H * D, kSentinel);
  const attn::PrefillAttnArgs base = host_args(c, out.data());
  struct Bad {
    const char* what;
    int n, pos0, max_pos, head_begin, head_count, kv_heads, kv_head_base, tile_q, splits;
  };
  const Bad bad[] = {
      {"n = 0", 0, 8, 32, 0, H, KV, 0, 0, 1},
      {"n = 513", 513, 0, 1024, 0, H, KV, 0, 0, 1},
      {"chunk past the cache", 8, 30, 32, 0, H, KV, 0, 0, 1},
      {"head range past 16", 8, 8, 32, H - 1, 2, KV, 0, 0, 1},
      {"empty head range", 8, 8, 32, 0, 0, KV, 0, 0, 1},
      {"head outside the cache's KV head", 8, 8, 32, H - 1, 1, 1, 0, 0, 1},
      {"kv_heads = 0", 8, 8, 32, 0, H, 0, 0, 0, 1},
      {"kv_head_base past 2", 8, 8, 32, 0, H, 1, 2, 0, 1},
      {"tile 24", 8, 8, 32, 0, H, KV, 0, 24, 1},
      {"splits = 0", 8, 8, 32, 0, H, KV, 0, 0, 0},
  };
  bool refused = true;
  for (const Bad& b : bad) {
    attn::PrefillAttnArgs a = base;
    a.n = b.n;
    a.pos0 = b.pos0;
    a.max_pos = b.max_pos;
    a.head_begin = b.head_begin;
    a.head_count = b.head_count;
    a.kv_heads = b.kv_heads;
    a.kv_head_base = b.kv_head_base;
    a.tile_q = b.tile_q;
    a.splits = b.splits;
    const bool got = attn::prefill_attention(a, nullptr) == cudaErrorInvalidValue;
    if (!got) std::printf("FAIL guard %s: not refused\n", b.what);
    refused = refused && got;
  }
  // A split plan with nowhere to put its states is refused too.
  {
    attn::PrefillAttnArgs a = base;
    a.splits = 4;
    a.partial = nullptr;
    const bool got = attn::prefill_attention(a, nullptr) == cudaErrorInvalidValue;
    if (!got) std::printf("FAIL guard split without partial: not refused\n");
    refused = refused && got;
  }
  // An mma block owns whole GQA groups, so a head window that cuts one has nowhere to write the heads past it:
  // refused rather than silently written. The FFMA tiles are per head and take the same window.
  {
    attn::PrefillAttnArgs a = base;
    a.impl = attn::kAttnMma;
    a.head_count = H - 1;
    const bool got = attn::prefill_attention(a, nullptr) == cudaErrorInvalidValue;
    if (!got) std::printf("FAIL guard mma group cut: not refused\n");
    refused = refused && got;
  }
  std::printf("%s guards: %zu malformed launches refused with cudaErrorInvalidValue\n", refused ? "PASS" : "FAIL",
              sizeof(bad) / sizeof(bad[0]) + 2);
  return refused;
}

bool closed_form_cpu() {
  // One query at position 0 sees exactly one cache row, so the softmax is 1 and the output is v through the
  // cache. Runs on every machine, so the oracle is checked without a GPU.
  Case c = make_case(0, 1, 4, attn::KvType::Bf16, attn::KvType::Bf16, 3, false);
  std::vector<float> out(std::size_t(H) * D, 0.0f);
  attn::prefill_attention_cpu(host_args(c, out.data()));
  bool ok = true;
  for (int h = 0; h < H; ++h) {
    const int kh = h / (H / KV);
    for (int d = 0; d < D; ++d) {
      const float want = __bfloat162float(__float2bfloat16(c.v_new[kh * D + d]));
      if (std::fabs(out[std::size_t(h) * D + d] - want) > 1e-6f) ok = false;
    }
  }
  std::printf("%s closed form: n = 1 at pos 0 returns v\n", ok ? "PASS" : "FAIL");
  return ok;
}

// ---------------------------------------------------------------- bench

double row_bytes(attn::KvType type) { return double(2 * attn::kv_cache_bytes(type, 1, 1)); }

// A cheap deterministic fill for the bench caches: the real thing would spend a second of rng per depth.
std::vector<std::uint8_t> bench_cache(int max_pos, int kv_heads, attn::KvType type, unsigned seed) {
  std::vector<float> src(std::size_t(max_pos) * kv_heads * D);
  std::uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
  for (auto& v : src) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    v = float(int(s % 2001) - 1000) * 0.001f;
  }
  return fill_cache(src, max_pos, kv_heads, type, max_pos);
}

struct Timer {
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  Timer() {
    OBLINFER_TEST_CUDA(cudaEventCreate(&e0));
    OBLINFER_TEST_CUDA(cudaEventCreate(&e1));
  }
  ~Timer() {
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
  }
  void start() { OBLINFER_TEST_CUDA(cudaEventRecord(e0)); }
  double stop_us(int iters) {
    OBLINFER_TEST_CUDA(cudaEventRecord(e1));
    OBLINFER_TEST_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    return double(ms) * 1000.0 / double(iters);
  }
};

// One depth's buffers: a cache that reaches `depth`, and q / k_new / v_new for the widest chunk, sliced by the
// width under test so every chunk ends at the same position.
struct BenchCtx {
  int depth = 0;
  attn::KvType type = attn::KvType::Q8_0;
  DeviceArray<float>* q = nullptr;
  DeviceArray<float>* k_new = nullptr;
  DeviceArray<float>* v_new = nullptr;
  DeviceArray<float>* out = nullptr;
  DeviceArray<std::uint8_t>* kc = nullptr;
  DeviceArray<std::uint8_t>* vc = nullptr;
  DeviceArray<std::uint8_t>* kf16 = nullptr;
  DeviceArray<std::uint8_t>* vf16 = nullptr;
};

double time_prefill(const BenchCtx& b, int pos0, int n, int row_off, int tile_q, int splits,
                    attn::PrefillSplitState* partial, int iters, double* demanded,
                    int impl = attn::kAttnFfma) {
  attn::PrefillAttnArgs a;
  a.q = b.q->get() + std::size_t(row_off) * H * D;
  a.k_new = b.k_new->get() + std::size_t(row_off) * KV * D;
  a.v_new = b.v_new->get() + std::size_t(row_off) * KV * D;
  a.k_cache = b.kc->get();
  a.v_cache = b.vc->get();
  a.kv_type_k = b.type;
  a.kv_type_v = b.type;
  a.impl = impl;
  if (is_v2_impl(impl)) {
    a.k_f16 = b.kf16->get();
    a.v_f16 = b.vf16->get();
  }
  a.out = b.out->get();
  a.pos0 = pos0;
  a.n = n;
  a.max_pos = b.depth;
  a.tile_q = tile_q;
  a.splits = splits;
  a.partial = splits > 1 ? partial : nullptr;
  // Every block streams its column once: one KV head's bytes per head, per tile, per row of the column.
  const int tiles = (n + tile_q - 1) / tile_q;
  *demanded = double(H) * double(tiles) * double(pos0 + n) * row_bytes(b.type);
  OBLINFER_TEST_CUDA(attn::prefill_attention(a, nullptr));  // warm the caches and the store
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  Timer t;
  t.start();
  for (int i = 0; i < iters; ++i) OBLINFER_TEST_CUDA(attn::prefill_attention(a, nullptr));
  return t.stop_us(iters);
}

// The shipped path: the chunk cut into verify blocks of BATCH_MAX rows, each a batch_attention call with the
// column count the decoder's rule picks for one cache (SMs / 4). Two queries per block, so the block count and
// the cache traffic scale with n / 2.
double time_shipped(const BenchCtx& b, int pos0, int n, int row_off, int splits, int iters, double* demanded) {
  constexpr int kBlock = 8;
  DeviceArray<attn::BatchSplitState> partial(std::size_t(H) * splits);
  double rows = 0.0;
  auto launch = [&] {
    for (int base = 0; base < n; base += kBlock) {
      const int here = std::min(kBlock, n - base);
      attn::BatchAttnArgs a;
      a.q = b.q->get() + std::size_t(row_off + base) * H * D;
      a.k_new = b.k_new->get() + std::size_t(row_off + base) * KV * D;
      a.v_new = b.v_new->get() + std::size_t(row_off + base) * KV * D;
      a.k_cache = b.kc->get();
      a.v_cache = b.vc->get();
      a.kv_type_k = b.type;
      a.kv_type_v = b.type;
      a.out = b.out->get() + std::size_t(base) * H * D;
      a.pos0 = pos0 + base;
      a.n = here;
      a.max_pos = b.depth;
      a.partial = partial.get();
      a.splits = splits;
      OBLINFER_TEST_CUDA(attn::batch_attention(a, nullptr));
      // A head pair per block, two query streams each, one pass over the column per query pair.
      rows += double(H) * 2.0 * double(pos0 + base + here);
    }
  };
  launch();
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  rows = 0.0;
  Timer t;
  t.start();
  for (int i = 0; i < iters; ++i) launch();
  const double us = t.stop_us(iters);
  *demanded = rows / double(iters) * row_bytes(b.type);
  return us;
}

int bench_mode(int impl = attn::kAttnFfma) {
  int sms = 70;
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, 0) == cudaSuccess) sms = p.multiProcessorCount;
  const int depths[] = {32768, 98304, 258048};
  const int widths[] = {8, 64, 128, 512};
  const int max_n = 512;
  const attn::KvType type = attn::KvType::Q8_0;
  const int shipped_splits = std::max(1, std::min(attn::kMaxSplits, sms / 4));

  const char* impl_label = impl == attn::kAttnMma ? "mma tiles" : impl == attn::kAttnMmaV2 ? "mma-v2 (f32 acc)" : impl == attn::kAttnMmaV2F16 ? "mma-v2 (f16 acc)" : "ffma lanes";
  std::printf("bench: %s, one layer, one card, q8_0 cache, %d SMs, %s\n", p.name, sms, impl_label);
  std::printf("bench: shipped path = batch_attention over 8-row blocks, %d columns (the decoder's rule)\n",
              shipped_splits);
  std::printf("%-8s %5s %9s %10s %6s %9s %10s %6s\n", "depth", "n", "pref_us", "pref_GB/s", "tile",
              "ship_us", "ship_GB/s", "splits");

  for (int depth : depths) {
    const int pos0 = depth - max_n;  // every width's chunk ends at `depth`
    BenchCtx b;
    b.depth = depth;
    b.type = type;
    DeviceArray<std::uint8_t> kc(bench_cache(depth, KV, type, 3)), vc(bench_cache(depth, KV, type, 5));
    Rng rng{unsigned(depth)};
    std::vector<float> q(std::size_t(max_n) * H * D), kn(std::size_t(max_n) * KV * D),
        vn(std::size_t(max_n) * KV * D);
    for (auto& v : q) v = float(rng.normal());
    for (auto& v : kn) v = float(rng.normal());
    for (auto& v : vn) v = float(rng.normal());
    DeviceArray<float> dq(q), dkn(kn), dvn(vn), out(std::size_t(max_n) * H * D);
    b.q = &dq;
    b.k_new = &dkn;
    b.v_new = &dvn;
    b.out = &out;
    b.kc = &kc;
    b.vc = &vc;
    std::unique_ptr<DeviceArray<std::uint8_t>> kf16, vf16;
    if (is_v2_impl(impl)) {
      const std::size_t fb = attn::prefill_kv_f16_bytes(depth, KV);
      kf16.reset(new DeviceArray<std::uint8_t>(fb));
      vf16.reset(new DeviceArray<std::uint8_t>(fb));
      b.kf16 = kf16.get();
      b.vf16 = vf16.get();
    }
    // The widest split plan any width asks for: 8 waves of the card.
    DeviceArray<attn::PrefillSplitState> partial(std::size_t(H) * max_n * 8);
    const int iters = depth >= 258048 ? 3 : 8;

    for (int n : widths) {
      const int row_off = max_n - n;
      double best_us = 1e30, best_demanded = 0.0;
      int best_splits = 1, best_tile = WIDE;
      for (int q : (is_mma_impl(impl) ? std::vector<int>{NARROW} : std::vector<int>{WIDE, NARROW})) {
        const int tile = q;
        const int tiles = (n + tile - 1) / tile;
        for (int splits : {1, 2, 4, 8, 16, 32}) {
          const int blocks = H * tiles * splits;
          // A plan under one wave leaves SMs idle; past eight waves the columns are too short to be worth it.
          if (blocks < sms || blocks > 8 * sms) continue;
          if (std::size_t(H) * n * splits > partial.count) continue;
          double demanded = 0.0;
          const double us =
              time_prefill(b, pos0, n, row_off, tile, splits, partial.get(), iters, &demanded, impl);
          std::printf("[sweep] depth %d n %d tile %d splits %d blocks %d: %.1f us, %.2f GB demanded, %.1f GB/s\n",
                      depth, n, tile, splits, blocks, us, demanded / 1e9, demanded / (us * 1e-6) / 1e9);
          if (us < best_us) {
            best_us = us;
            best_demanded = demanded;
            best_splits = splits;
            best_tile = tile;
          }
        }
      }
      double ship_demanded = 0.0;
      const double ship_us = time_shipped(b, pos0, n, row_off, shipped_splits, iters, &ship_demanded);
      std::printf("%-8d %5d %9.1f %10.1f %6d %9.1f %10.1f %6d   (%.2f GB vs %.2f GB)\n", depth, n, best_us,
                  best_demanded / (best_us * 1e-6) / 1e9, best_tile, ship_us,
                  ship_demanded / (ship_us * 1e-6) / 1e9, best_splits, best_demanded / 1e9, ship_demanded / 1e9);
      std::fflush(stdout);
    }
  }

  // The 512-row chunk across two cards, KV-head split: each card keeps one KV head and the eight query heads
  // that group onto it, so nothing crosses the link and each card's bytes are its own.
  {
    const int depth = 98304, n = 512, pos0 = depth - n;
    int devices = 0;
    OBLINFER_TEST_CUDA(cudaGetDeviceCount(&devices));
    if (devices < 2) {
      std::printf("bench: two-card case skipped, %d device\n", devices);
      return 0;
    }
    std::printf("\nbench two cards, KV-head split, 512 rows at depth %d:\n", depth);
    std::printf("%-6s %9s %10s\n", "card", "us", "GB/s");
    struct Card {
      std::unique_ptr<DeviceArray<std::uint8_t>> kc, vc;
      std::unique_ptr<DeviceArray<float>> q, kn, vn, out;
      cudaStream_t stream = nullptr;
    };
    Card card[2];
    const double demanded =
        double(H / 2) * double((n + WIDE - 1) / WIDE) * double(pos0 + n) * row_bytes(type);
    for (int c2 = 0; c2 < 2; ++c2) {
      OBLINFER_TEST_CUDA(cudaSetDevice(c2));
      // This card's cache holds one KV head over the whole range.
      card[c2].kc.reset(new DeviceArray<std::uint8_t>(bench_cache(depth, 1, type, 7u + c2)));
      card[c2].vc.reset(new DeviceArray<std::uint8_t>(bench_cache(depth, 1, type, 9u + c2)));
      Rng rng{unsigned(depth + c2)};
      std::vector<float> q(std::size_t(n) * H * D), kn(std::size_t(n) * KV * D), vn(std::size_t(n) * KV * D);
      for (auto& v : q) v = float(rng.normal());
      for (auto& v : kn) v = float(rng.normal());
      for (auto& v : vn) v = float(rng.normal());
      card[c2].q.reset(new DeviceArray<float>(q));
      card[c2].kn.reset(new DeviceArray<float>(kn));
      card[c2].vn.reset(new DeviceArray<float>(vn));
      card[c2].out.reset(new DeviceArray<float>(std::size_t(n) * H * D));
      OBLINFER_TEST_CUDA(cudaStreamCreate(&card[c2].stream));
    }
    auto launch = [&](int c2) {
      OBLINFER_TEST_CUDA(cudaSetDevice(c2));
      attn::PrefillAttnArgs a;
      a.q = card[c2].q->get();
      a.k_new = card[c2].kn->get();
      a.v_new = card[c2].vn->get();
      a.k_cache = card[c2].kc->get();
      a.v_cache = card[c2].vc->get();
      a.kv_type_k = type;
      a.kv_type_v = type;
      a.out = card[c2].out->get();
      a.pos0 = pos0;
      a.n = n;
      a.max_pos = depth;
      a.kv_heads = 1;
      a.kv_head_base = c2;
      a.head_begin = c2 * (H / 2);
      a.head_count = H / 2;
      a.tile_q = NARROW;
      a.splits = 1;
      OBLINFER_TEST_CUDA(attn::prefill_attention(a, card[c2].stream));
    };
    auto run_pair = [&] {
      launch(0);
      launch(1);
      OBLINFER_TEST_CUDA(cudaSetDevice(0));
      OBLINFER_TEST_CUDA(cudaStreamSynchronize(card[0].stream));
      OBLINFER_TEST_CUDA(cudaSetDevice(1));
      OBLINFER_TEST_CUDA(cudaStreamSynchronize(card[1].stream));
      OBLINFER_TEST_CUDA(cudaSetDevice(0));  // the wall timer's events belong to device 0
    };
    run_pair();  // warm up
    const int iters = 3;
    OBLINFER_TEST_CUDA(cudaSetDevice(0));
    Timer wall;
    wall.start();
    for (int i = 0; i < iters; ++i) run_pair();
    const double us = wall.stop_us(iters);
    for (int c2 = 0; c2 < 2; ++c2) {
      std::printf("%-6d %9.1f %10.1f\n", c2, us, demanded / (us * 1e-6) / 1e9);
    }
    for (int c2 = 0; c2 < 2; ++c2) {
      OBLINFER_TEST_CUDA(cudaSetDevice(c2));
      OBLINFER_TEST_CUDA(cudaStreamDestroy(card[c2].stream));
      card[c2].kc.reset();
      card[c2].vc.reset();
      card[c2].q.reset();
      card[c2].kn.reset();
      card[c2].vn.reset();
      card[c2].out.reset();
    }
    OBLINFER_TEST_CUDA(cudaSetDevice(0));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false, force = false, brief = false;
  int bench_impl = attn::kAttnFfma;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--bench") bench = true;
    else if (a == "--force") force = true;
    else if (a == "--brief") brief = true;
    else if (a == "--mma") bench_impl = attn::kAttnMma;
    else if (a == "--mma2") bench_impl = attn::kAttnMmaV2;
    else if (a == "--mma2-f16") bench_impl = attn::kAttnMmaV2F16;
  }

  if (!have_usable_gpu(force)) return kSkip;
  if (bench) return bench_mode(bench_impl);
  if (brief) {
    // The subset `compute-sanitizer --tool memcheck` runs: the two serving widths, a tail that is not a
    // multiple of the tile, a tail inside the causal staircase, and the two-card split.
    bool ok = parity_case("memcheck 64", 7, 64, 96, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 11);
    ok = parity_case("memcheck 100 (tail)", 5, 100, 128, NARROW, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 13) &&
         ok;
    ok = parity_case("memcheck 37 (tail, split)", 7, 37, 64, WIDE, 4, attn::KvType::Q4_0, attn::KvType::Q4_0, 12) &&
         ok;
    ok = parity_case("memcheck 512", 8, 512, 528, NARROW, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 22) && ok;
    ok = parity_case("memcheck 512 (wide)", 8, 512, 528, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 22) && ok;
    ok = causal_case(64, 64, attn::KvType::Q8_0) && ok;
    ok = head_split_case(32, 64, attn::KvType::Q8_0, 41) && ok;
    ok = parity_case("memcheck 64 (mma)", 7, 64, 96, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 11,
                     attn::kAttnMma) && ok;
    ok = parity_case("memcheck 512 (mma)", 8, 512, 528, NARROW, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 22,
                     attn::kAttnMma) && ok;
    ok = parity_case("memcheck 192 (mma, split)", 64, 192, 272, NARROW, 2, attn::KvType::Q8_0,
                     attn::KvType::Q8_0, 25, attn::kAttnMma) && ok;
    ok = causal_case(64, 64, attn::KvType::Q8_0, attn::kAttnMma) && ok;
    ok = head_split_case(32, 64, attn::KvType::Q8_0, 41, attn::kAttnMma) && ok;
    for (int v2 : {attn::kAttnMmaV2, attn::kAttnMmaV2F16}) {
      ok = parity_case("memcheck 64 (v2)", 7, 64, 96, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 11, v2) && ok;
      ok = parity_case("memcheck 512 (v2)", 8, 512, 528, NARROW, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 22, v2) && ok;
      ok = parity_case("memcheck 192 (v2, split)", 64, 192, 272, NARROW, 2, attn::KvType::Q8_0, attn::KvType::Q8_0, 25, v2) && ok;
      ok = causal_case(64, 64, attn::KvType::Q8_0, v2) && ok;
      ok = head_split_case(32, 64, attn::KvType::Q8_0, 41, v2) && ok;
    }
    std::printf(ok ? "ALL PASS\n" : "FAILURES\n");
    return ok ? 0 : 1;
  }

  bool ok = closed_form_cpu();
  ok = guard_case() && ok;

  // The widths the chunk is meant to serve at a depth the FP64 oracle can afford, both tiles, with and without
  // key splits, every cache format on both sides. The tail cases (n not a multiple of the tile, a staircase
  // that ends inside a tile) are the ones a mask or a staging guard usually gets wrong.
  ok = parity_case("wide tile", 7, 37, 64, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 11) && ok;
  ok = parity_case("wide tile, split", 7, 37, 64, WIDE, 4, attn::KvType::Q8_0, attn::KvType::Q8_0, 12) && ok;
  ok = parity_case("narrow tile", 5, 100, 128, NARROW, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 13) && ok;
  ok = parity_case("narrow tile, split", 5, 100, 128, NARROW, 8, attn::KvType::Q8_0, attn::KvType::Q8_0, 14) &&
       ok;
  ok = parity_case("one row", 0, 1, 8, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 15) && ok;
  ok = parity_case("tail of one tile", 3, 17, 32, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 16) && ok;
  ok = parity_case("bf16 both sides", 9, 64, 96, WIDE, 1, attn::KvType::Bf16, attn::KvType::Bf16, 17) && ok;
  ok = parity_case("q4_0 both sides", 9, 64, 96, WIDE, 1, attn::KvType::Q4_0, attn::KvType::Q4_0, 18) && ok;
  ok = parity_case("q8_0 K, q4_0 V", 9, 64, 96, WIDE, 2, attn::KvType::Q8_0, attn::KvType::Q4_0, 19) && ok;
  ok = parity_case("bf16 K, q8_0 V", 9, 64, 96, NARROW, 2, attn::KvType::Bf16, attn::KvType::Q8_0, 20) && ok;
  ok = parity_case("chunk 128", 16, 128, 160, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 21) && ok;
  ok = parity_case("chunk 256", 8, 256, 272, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 23) && ok;
  ok = parity_case("chunk 512", 8, 512, 528, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 22) && ok;
  ok = parity_case("chunk 512, narrow", 8, 512, 528, NARROW, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 22) && ok;

  ok = shipped_decode_case("shipped path", 24, 16, attn::KvType::Bf16, 31) && ok;
  ok = shipped_decode_case("shipped path", 40, 32, attn::KvType::Q8_0, 32) && ok;
  ok = shipped_decode_case("shipped path", 100, 8, attn::KvType::Q8_0, 33) && ok;
  ok = shipped_decode_case("shipped path", 8, 512, attn::KvType::Q8_0, 34) && ok;

  ok = causal_case(64, 64, attn::KvType::Q8_0) && ok;
  ok = causal_case(0, 64, attn::KvType::Bf16) && ok;
  ok = causal_case(128, 32, attn::KvType::Q8_0) && ok;

  ok = head_split_case(32, 64, attn::KvType::Q8_0, 41) && ok;
  ok = head_split_case(16, 128, attn::KvType::Bf16, 42) && ok;

  // The tensor-core chunk: the same widths, tiles and split plans at the mma bound, the causal staircase inside
  // the mma path, and the two-card KV-head split. The block owns a whole GQA group, so `tile_q` is the FFMA
  // knob and the mma cases vary the split count and the row count instead.
  constexpr int MMA = attn::kAttnMma;
  ok = parity_case("mma wide tile", 7, 37, 64, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 11, MMA) && ok;
  ok = parity_case("mma wide tile, split", 7, 37, 64, WIDE, 4, attn::KvType::Q8_0, attn::KvType::Q8_0, 12, MMA) && ok;
  ok = parity_case("mma narrow tile", 5, 100, 128, NARROW, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 13, MMA) && ok;
  ok = parity_case("mma narrow tile, split", 5, 100, 128, NARROW, 8, attn::KvType::Q8_0, attn::KvType::Q8_0, 14,
                   MMA) && ok;
  ok = parity_case("mma one row", 0, 1, 8, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 15, MMA) && ok;
  ok = parity_case("mma tail of one tile", 3, 17, 32, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 16, MMA) && ok;
  ok = parity_case("mma bf16 both sides", 9, 64, 96, WIDE, 1, attn::KvType::Bf16, attn::KvType::Bf16, 17, MMA) && ok;
  ok = parity_case("mma q4_0 both sides", 9, 64, 96, WIDE, 1, attn::KvType::Q4_0, attn::KvType::Q4_0, 18, MMA) && ok;
  ok = parity_case("mma q8_0 K, q4_0 V", 9, 64, 96, WIDE, 2, attn::KvType::Q8_0, attn::KvType::Q4_0, 19, MMA) && ok;
  ok = parity_case("mma bf16 K, q8_0 V", 9, 64, 96, NARROW, 2, attn::KvType::Bf16, attn::KvType::Q8_0, 20, MMA) && ok;
  ok = parity_case("mma chunk 256", 8, 256, 272, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 23, MMA) && ok;
  ok = parity_case("mma chunk 256, two splits", 8, 256, 272, WIDE, 2, attn::KvType::Q8_0, attn::KvType::Q8_0, 24,
                   MMA) && ok;
  ok = parity_case("mma chunk 192 (tail)", 64, 192, 272, WIDE, 2, attn::KvType::Q8_0, attn::KvType::Q8_0, 25, MMA) &&
       ok;
  ok = parity_case("mma chunk 512", 8, 512, 528, NARROW, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 22, MMA) && ok;
  ok = shipped_decode_case("mma shipped path", 40, 32, attn::KvType::Q8_0, 32, MMA) && ok;
  ok = causal_case(64, 64, attn::KvType::Q8_0, MMA) && ok;
  ok = causal_case(0, 64, attn::KvType::Bf16, MMA) && ok;
  ok = head_split_case(32, 64, attn::KvType::Q8_0, 41, MMA) && ok;

  for (int v2 : {attn::kAttnMmaV2, attn::kAttnMmaV2F16}) {
    ok = parity_case("v2 wide tile", 7, 37, 64, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 11, v2) && ok;
    ok = parity_case("v2 wide tile, split", 7, 37, 64, WIDE, 4, attn::KvType::Q8_0, attn::KvType::Q8_0, 12, v2) && ok;
    ok = parity_case("v2 narrow tile", 5, 100, 128, NARROW, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 13, v2) && ok;
    ok = parity_case("v2 narrow tile, split", 5, 100, 128, NARROW, 8, attn::KvType::Q8_0, attn::KvType::Q8_0, 14, v2) && ok;
    ok = parity_case("v2 one row", 0, 1, 8, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 15, v2) && ok;
    ok = parity_case("v2 tail", 3, 17, 32, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 16, v2) && ok;
    ok = parity_case("v2 bf16", 9, 64, 96, WIDE, 1, attn::KvType::Bf16, attn::KvType::Bf16, 17, v2) && ok;
    ok = parity_case("v2 q4_0", 9, 64, 96, WIDE, 1, attn::KvType::Q4_0, attn::KvType::Q4_0, 18, v2) && ok;
    ok = parity_case("v2 q8 K q4 V", 9, 64, 96, WIDE, 2, attn::KvType::Q8_0, attn::KvType::Q4_0, 19, v2) && ok;
    ok = parity_case("v2 chunk 256", 8, 256, 272, WIDE, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 23, v2) && ok;
    ok = parity_case("v2 chunk 256, split", 8, 256, 272, WIDE, 2, attn::KvType::Q8_0, attn::KvType::Q8_0, 24, v2) && ok;
    ok = parity_case("v2 chunk 512", 8, 512, 528, NARROW, 1, attn::KvType::Q8_0, attn::KvType::Q8_0, 22, v2) && ok;
    ok = shipped_decode_case("v2 shipped", 40, 32, attn::KvType::Q8_0, 32, v2) && ok;
    ok = causal_case(64, 64, attn::KvType::Q8_0, v2) && ok;
    ok = head_split_case(32, 64, attn::KvType::Q8_0, 41, v2) && ok;
  }

  if (!ok) {
    std::printf("FAILURES\n");
    return 1;
  }
  std::printf("ALL PASS\n");
  return 0;
}
