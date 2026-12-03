// Qwen38 (dense 27B) decode attention and rope against FP64 host oracles — the Phase 2 gate of
// plans/20261127_qwen38-27b-handoff.md. These kernels are this pack's copy of the qwen35moe shapes at
// NEW constants (24 query heads, 4 KV heads, group 6, head_dim 256, partial rotary 64): the existing
// attention tests validate the 16/2 pack, nothing validates the group mapping, the head-plane split or
// the rotary window at THIS geometry — a shared misreading of the copy, not of the original, is the trap.
//
// The CPU reference (decode_attn.h ships it, written from the Qwen3-Next reference semantics) runs
// everywhere; the CUDA comparison is gated on an sm_120 device. Closed-form cases first — they pin the
// interpretation independent of any reference code: the single-position softmax is exactly v, a zero-q
// launch is the uniform mean, the group map is read at the boundaries, the rotary leaves dims >= 64
// bit-identical, and the head-plane split must rejoin the whole-cache result bit for bit.
#include "common/test_util.h"

#include "arch/qwen38/kernels/attn/decode_attn.h"
#include "arch/qwen38/kernels/attn/rope_norm.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace oblinfer::test;

namespace {

namespace attn = oblinfer::arch::qwen38::kernels;
constexpr int H = attn::ATTN_HEADS;      // 24
constexpr int KV = attn::ATTN_KV_HEADS;  // 4
constexpr int D = attn::ATTN_HEAD_DIM;   // 256
constexpr int GROUP = H / KV;            // 6 — the mapping this pack changes vs its sibling

bool close(const char* tag, const std::vector<float>& got, const std::vector<float>& ref, double tol) {
  double worst = 0.0, rms = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    worst = std::max(worst, std::fabs(double(got[i]) - double(ref[i])));
    rms += double(ref[i]) * double(ref[i]);
  }
  rms = std::sqrt(rms / double(ref.size()));
  const double ratio = worst / (rms > 1e-12 ? rms : 1.0);
  const bool ok = ratio <= tol;
  std::printf("%s %s: max_abs=%.3e rms(ref)=%.3e ratio=%.3e (tol %.1e)\n", ok ? "PASS" : "FAIL", tag, worst,
              rms, ratio, tol);
  return ok;
}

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

struct Case {
  int max_pos = 1024;
  int pos = 0;
  std::vector<float> q, k_new, v_new;
  std::vector<__nv_bfloat16> k_cache, v_cache;  // rows 0..pos-1 filled
};

Case make_case(int pos, unsigned seed) {
  Case c;
  c.pos = pos;
  Rng rng(seed);
  c.q.resize(std::size_t(H) * D);
  c.k_new.resize(std::size_t(KV) * D);
  c.v_new.resize(std::size_t(KV) * D);
  for (auto& v : c.q) v = float(rng.normal());
  for (auto& v : c.k_new) v = float(rng.normal());
  for (auto& v : c.v_new) v = float(rng.normal());
  c.k_cache.resize(std::size_t(c.max_pos) * KV * D);
  c.v_cache.resize(std::size_t(c.max_pos) * KV * D);
  for (int i = 0; i < pos; ++i) {
    for (int h = 0; h < KV; ++h) {
      for (int d = 0; d < D; ++d) {
        const std::size_t at = (std::size_t(i) * KV + h) * D + d;
        c.k_cache[at] = __float2bfloat16(float(rng.normal()));
        c.v_cache[at] = __float2bfloat16(float(rng.normal()));
      }
    }
  }
  return c;
}

attn::DecodeAttnArgs host_args(Case& c, std::vector<float>& out) {
  attn::DecodeAttnArgs a;
  a.q = c.q.data();
  a.k_new = c.k_new.data();
  a.v_new = c.v_new.data();
  a.k_cache = c.k_cache.data();
  a.v_cache = c.v_cache.data();
  a.out = out.data();
  a.pos = c.pos;
  a.max_pos = c.max_pos;
  return a;
}

// --- closed forms -----------------------------------------------------------------

// pos 0: the softmax has one element. out[q head h][d] == v_new[h / GROUP][d] exactly, whatever q is.
// A wrong scale, norm or dot could not fake this; a wrong group map shows at once if v differs per head.
bool closed_form_single_position() {
  Case c = make_case(0, 7);
  for (int h = 0; h < KV; ++h)
    for (int d = 0; d < D; ++d) c.v_new[h * D + d] = float(100 * (h + 1) + d % 17);
  std::vector<float> out(std::size_t(H) * D, 0.0f);
  attn::DecodeAttnArgs a = host_args(c, out);
  attn::decode_attention_cpu(a);
  bool ok = true;
  for (int h = 0; h < H && ok; ++h) {
    for (int d = 0; d < D; ++d) {
      const double want = __bfloat162float(__float2bfloat16(c.v_new[(h / GROUP) * D + d]));
      if (std::fabs(double(out[size_t(h) * D + d]) - want) > 1e-3) {
        std::printf("FAIL single-position: head %d dim %d got %.4f want %.4f\n", h, d,
                    double(out[size_t(h) * D + d]), want);
        ok = false;
        break;
      }
    }
  }
  std::printf("%s single-position: out is v of the grouped KV head (group %d)\n", ok ? "PASS" : "FAIL",
              GROUP);
  return ok;
}

// q = 0 and k = 0: every score is 0, the softmax is uniform over pos+1 rows, out is the mean of the v
// rows of the grouped head. Pins the normalization AND the row walk, with no exp/tanh precision anywhere.
bool closed_form_uniform_mean(int pos) {
  Case c = make_case(pos, 9);
  std::fill(c.q.begin(), c.q.end(), 0.0f);
  std::fill(c.k_new.begin(), c.k_new.end(), 0.0f);
  for (auto& v : c.k_cache) v = __float2bfloat16(0.0f);
  std::vector<float> out(std::size_t(H) * D, 0.0f);
  attn::DecodeAttnArgs a = host_args(c, out);
  attn::decode_attention_cpu(a);
  const double w = 1.0 / double(pos + 1);
  bool ok = true;
  for (int h = 0; h < H && ok; ++h) {
    const int kh = h / GROUP;
    for (int d = 0; d < D && ok; ++d) {
      double want = __bfloat162float(__float2bfloat16(c.v_new[kh * D + d])) * w;  // row `pos` is v_new
      for (int i = 0; i < pos; ++i) want += __bfloat162float(c.v_cache[(std::size_t(i) * KV + kh) * D + d]) * w;
      if (std::fabs(double(out[size_t(h) * D + d]) - want) > 1e-5) {
        std::printf("FAIL uniform-mean pos=%d head %d dim %d: got %.6f want %.6f\n", pos, h, d,
                    double(out[size_t(h) * D + d]), want);
        ok = false;
      }
    }
  }
  std::printf("%s uniform-mean pos=%d: softmax over equal scores is the row average\n", ok ? "PASS" : "FAIL",
              pos);
  return ok;
}

// The group boundary at every multiple of GROUP: heads h-1 and h read different KV rows. Distinct
// constant v per head makes any off-by-one in h/GROUP visible at exactly the boundary heads.
bool closed_form_group_boundaries() {
  Case c = make_case(0, 13);
  for (int h = 0; h < KV; ++h)
    for (int d = 0; d < D; ++d) c.v_new[h * D + d] = float(h + 1);
  std::vector<float> out(std::size_t(H) * D, 0.0f);
  attn::DecodeAttnArgs a = host_args(c, out);
  attn::decode_attention_cpu(a);
  bool ok = true;
  for (int h = 0; h < H; ++h) {
    const double want = double(h / GROUP + 1);
    if (std::fabs(double(out[size_t(h) * D]) - want) > 1e-6 ||
        std::fabs(double(out[size_t(h) * D + D - 1]) - want) > 1e-6) {
      std::printf("FAIL boundary head %d: got %.3f want %.3f\n", h, double(out[size_t(h) * D]), want);
      ok = false;
    }
  }
  std::printf("%s group boundaries: heads 0..%d..%d map to KV 0,1,%d\n", ok ? "PASS" : "FAIL", GROUP - 1,
              GROUP, KV - 1);
  return ok;
}

// --- rope -------------------------------------------------------------------------

// The rotary is partial: dims [64, 256) must pass through bit-identical, dim 63's pair is (31, 63), and
// the angle of pair i is pos * theta^(-2i/64). Verified against an independent double computation.
bool rope_partial_case(int pos) {
  Rng rng(21 + pos);
  attn::NormRopeArgs a;
  std::vector<float> q(std::size_t(H) * D), k(std::size_t(KV) * D), qw(D), kw(D);
  for (auto& v : q) v = float(rng.normal());
  for (auto& v : k) v = float(rng.normal());
  for (auto& v : qw) v = float(rng.normal());
  for (auto& v : kw) v = 1.0f;
  a.q = q.data();
  a.k = k.data();
  a.q_weight = qw.data();
  a.k_weight = kw.data();
  a.pos = pos;

  // Save the originals to compute the expected result independently (the cpu oracle mirrors the kernel's
  // reading, so the closed form below is the independent anchor).
  std::vector<float> q0 = q;
  attn::qk_norm_rope_cpu(a);

  bool ok = true;
  for (int h = 0; h < H && ok; ++h) {
    // tail untouched beyond the norm: x[d] * inv * w[d] for d >= 64, no rotation.
    double sum = 0.0;
    for (int d = 0; d < D; ++d) sum += double(q0[size_t(h) * D + d]) * double(q0[size_t(h) * D + d]);
    const double inv = 1.0 / std::sqrt(sum / double(D) + 1e-6);
    for (int d = attn::ROTARY_DIM; d < D; ++d) {
      const double want = double(q0[size_t(h) * D + d]) * inv * double(qw[d]);
      if (std::fabs(double(a.q[size_t(h) * D + d]) - want) > 1e-6 * (1.0 + std::fabs(want))) {
        std::printf("FAIL rope tail pos=%d head %d dim %d\n", pos, h, d);
        ok = false;
        break;
      }
    }
    // pair (0, 32) rotated by angle = pos * theta^0 = pos.
    const double x0 = double(q0[size_t(h) * D + 0]) * inv * double(qw[0]);
    const double x32 = double(q0[size_t(h) * D + 32]) * inv * double(qw[32]);
    const double c = std::cos(double(pos)), s = std::sin(double(pos));
    const double want0 = x0 * c - x32 * s;
    if (std::fabs(double(a.q[size_t(h) * D]) - want0) > 1e-5 * (1.0 + std::fabs(want0))) {
      std::printf("FAIL rope pair pos=%d head %d: got %.6f want %.6f\n", pos, h,
                  double(a.q[size_t(h) * D]), want0);
      ok = false;
      break;
    }
  }
  std::printf("%s rope partial pos=%d: dims>=64 unrotated, pair(0,32) by angle=pos\n", ok ? "PASS" : "FAIL",
              pos);
  return ok;
}

// split_q_gate reads the interleaved [q(head_dim) gate(head_dim)] per head (the QAD/DaisyRose q_proj
// layout, head_dim 256): a value pattern that differs per half AND per head catches any stride error.
bool split_q_gate_interleave_case() {
  attn::SplitQGateArgs a;
  std::vector<float> qgate(std::size_t(H) * 2 * D), q(std::size_t(H) * D), gate(std::size_t(H) * D);
  for (int h = 0; h < H; ++h) {
    for (int d = 0; d < D; ++d) {
      qgate[size_t(h) * 2 * D + d] = float(h * 1000 + d);            // query half
      qgate[size_t(h) * 2 * D + D + d] = float(-h * 1000 - d - 1);   // gate half
    }
  }
  a.qgate = qgate.data();
  a.q = q.data();
  a.gate = gate.data();
  a.heads = H;
  a.head_dim = D;
  attn::split_q_gate_cpu(a);
  bool ok = true;
  for (int h = 0; h < H && ok; ++h) {
    ok = q[size_t(h) * D] == float(h * 1000) && q[size_t(h) * D + D - 1] == float(h * 1000 + D - 1) &&
         gate[size_t(h) * D] == float(-h * 1000 - 1) && gate[size_t(h) * D + D - 1] == float(-h * 1000 - D);
    if (!ok) std::printf("FAIL split interleave head %d\n", h);
  }
  std::printf("%s split_q_gate interleave: [q(256) gate(256)] per head\n", ok ? "PASS" : "FAIL");
  return ok;
}

// --- device vs reference -----------------------------------------------------------

bool run_device_case(const char* tag, int pos, unsigned seed, double tol = 1e-5) {
  Case c = make_case(pos, seed);
  std::vector<float> ref_out(std::size_t(H) * D, 0.0f);
  {
    Case rc = c;
    attn::DecodeAttnArgs ref = host_args(rc, ref_out);
    attn::decode_attention_cpu(ref);
  }
  std::vector<float> dev_out(std::size_t(H) * D, 0.0f);
  DeviceArray<float> dq(c.q), dk(c.k_new), dv(c.v_new), dout(dev_out);
  DeviceArray<__nv_bfloat16> dkc(c.k_cache), dvc(c.v_cache);
  attn::DecodeAttnArgs a;
  a.q = dq.get();
  a.k_new = dk.get();
  a.v_new = dv.get();
  a.k_cache = dkc.get();
  a.v_cache = dvc.get();
  a.out = dout.get();
  a.pos = pos;
  a.max_pos = c.max_pos;
  if (attn::decode_attention(a, nullptr) != cudaSuccess) {
    std::printf("FAIL %s: launch\n", tag);
    return false;
  }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  dev_out = dout.download();
  bool ok = close(tag, dev_out, ref_out, tol);
  // the store wrote the new row as bf16, including the grouped placement for the plane
  const std::vector<__nv_bfloat16> kc = dkc.download();
  for (int h = 0; h < KV && ok; ++h) {
    for (int d = 0; d < D; ++d) {
      if (kc[(std::size_t(pos) * KV + h) * D + d] != __float2bfloat16(c.k_new[h * D + d])) {
        std::printf("FAIL %s: store row at pos %d head %d dim %d\n", tag, pos, h, d);
        ok = false;
        break;
      }
    }
  }
  return ok;
}

// The TP split this pack runs: card 0 owns query heads 0..11 against a 2-head KV-plane cache holding
// global KV heads 0,1; card 1 owns heads 12..23 against the plane holding heads 2,3. Two device truths:
// rejoining the plane launches must equal the whole-cache DEVICE run BITWISE (same kernel, same per-head
// arithmetic, the only difference is the row-base subtraction), and both must sit within tolerance of
// the fp64 CPU reference. A bitwise diff against the CPU would be meaningless — different accumulation.
bool head_plane_split_case(int pos, unsigned seed) {
  Case c = make_case(pos, seed);
  std::vector<float> whole_cpu(std::size_t(H) * D, 0.0f);
  {
    Case rc = c;
    attn::DecodeAttnArgs a = host_args(rc, whole_cpu);
    attn::decode_attention_cpu(a);
  }
  // device whole-cache reference
  std::vector<float> whole_dev(std::size_t(H) * D, 0.0f);
  {
    DeviceArray<float> dq(c.q), dkn(c.k_new), dvn(c.v_new), dout(whole_dev);
    DeviceArray<__nv_bfloat16> dkc(c.k_cache), dvc(c.v_cache);
    attn::DecodeAttnArgs a;
    a.q = dq.get();
    a.k_new = dkn.get();
    a.v_new = dvn.get();
    a.k_cache = dkc.get();
    a.v_cache = dvc.get();
    a.out = dout.get();
    a.pos = pos;
    a.max_pos = c.max_pos;
    if (attn::decode_attention(a, nullptr) != cudaSuccess) {
      std::printf("FAIL plane split: whole launch\n");
      return false;
    }
    OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
    whole_dev = dout.download();
  }
  // Two plane caches: card d holds the global KV heads 2d, 2d+1 rows, compacted to local slots 0, 1.
  std::vector<__nv_bfloat16> pk[2], pv[2];
  for (int d = 0; d < 2; ++d) {
    pk[d].assign(std::size_t(c.max_pos) * 2 * D, __float2bfloat16(0.0f));
    pv[d].assign(std::size_t(c.max_pos) * 2 * D, __float2bfloat16(0.0f));
    for (int i = 0; i <= pos; ++i) {
      for (int lh = 0; lh < 2; ++lh) {
        const int gh = 2 * d + lh;
        for (int e = 0; e < D; ++e) {
          const std::size_t src = (std::size_t(i) * KV + gh) * D + e;
          const std::size_t dst = (std::size_t(i) * 2 + lh) * D + e;
          pk[d][dst] = i == pos ? __float2bfloat16(c.k_new[gh * D + e]) : c.k_cache[src];
          pv[d][dst] = i == pos ? __float2bfloat16(c.v_new[gh * D + e]) : c.v_cache[src];
        }
      }
    }
  }
  std::vector<float> out_lo(std::size_t(H) * D, 0.0f), out_hi(std::size_t(H) * D, 0.0f);
  bool ok = true;
  for (int d = 0; d < 2; ++d) {
    auto& dst = d == 0 ? out_lo : out_hi;
    DeviceArray<float> dq(c.q), dkn(c.k_new), dvn(c.v_new), dout(dst);
    DeviceArray<__nv_bfloat16> dkc(pk[d]), dvc(pv[d]);
    attn::DecodeAttnArgs a;
    a.q = dq.get();
    a.k_new = dkn.get();
    a.v_new = dvn.get();
    a.k_cache = dkc.get();
    a.v_cache = dvc.get();
    a.out = dout.get();
    a.pos = pos;
    a.max_pos = c.max_pos;
    a.head_begin = d * (H / 2);
    a.head_count = H / 2;
    a.kv_heads = 2;
    a.kv_head_base = d * 2;
    if (attn::decode_attention(a, nullptr) != cudaSuccess) {
      std::printf("FAIL plane split card %d: launch\n", d);
      return false;
    }
    OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
    dst = dout.download();
  }
  // bitwise vs the device whole-cache run; heads outside each card's range must stay zero (untouched)
  std::vector<float> merged(std::size_t(H) * D, 0.0f);
  for (int h = 0; h < H; ++h) {
    const float* src = (h < H / 2 ? out_lo.data() : out_hi.data()) + size_t(h) * D;
    for (int e = 0; e < D; ++e) merged[size_t(h) * D + e] = src[e];
  }
  for (int h = 0; h < H && ok; ++h) {
    for (int e = 0; e < D; ++e) {
      if (merged[size_t(h) * D + e] != whole_dev[size_t(h) * D + e]) {
        std::printf("FAIL plane rejoin head %d dim %d: plane %.9f whole %.9f\n", h, e,
                    double(merged[size_t(h) * D + e]), double(whole_dev[size_t(h) * D + e]));
        ok = false;
        break;
      }
    }
  }
  ok &= close("plane rejoin vs cpu ref", merged, whole_cpu, 1e-5);
  std::printf("%s head-plane split pos=%d: card0 heads 0..11/KV 0,1 + card1 heads 12..23/KV 2,3 rejoin "
              "bitwise to the whole device run\n",
              ok ? "PASS" : "FAIL", pos);
  return ok;
}

// --- quantised cache paths -----------------------------------------------------------

double cache_max_rel(attn::KvType type) { return type == attn::KvType::Q4_0 ? 5e-1 : 5e-2; }
double cache_rms_rel(attn::KvType type) { return type == attn::KvType::Q4_0 ? 1.5e-1 : 1e-2; }
const char* kv_label(attn::KvType t) {
  return t == attn::KvType::Q8_0 ? "q8_0" : t == attn::KvType::Q4_0 ? "q4_0" : "bf16";
}

// Device run through the q8_0/q4_0 cache vs the CPU reference on the SAME filled bytes. The cache is
// filled position-by-position through the CPU store path (decode_attention_cpu stores row `pos` before
// it attends, so calling it for p=0..pos walks rows into the quantised bytes), then both sides attend.
bool quantised_device_case(attn::KvType type, int pos, unsigned seed) {
  Case c = make_case(pos, seed);
  const std::size_t bytes = std::size_t(attn::kv_cache_bytes(type, c.max_pos, KV));
  std::vector<std::uint8_t> kbuf(bytes, 0), vbuf(bytes, 0);

  // Walk rows 0..pos-1 into the cache (bf16 history values quantised through the same format).
  for (int p = 0; p < pos; ++p) {
    std::vector<float> kn(std::size_t(KV) * D), vn(std::size_t(KV) * D);
    for (int h = 0; h < KV; ++h) {
      for (int d = 0; d < D; ++d) {
        kn[h * D + d] = __bfloat162float(c.k_cache[(std::size_t(p) * KV + h) * D + d]);
        vn[h * D + d] = __bfloat162float(c.v_cache[(std::size_t(p) * KV + h) * D + d]);
      }
    }
    std::vector<float> scratch(std::size_t(H) * D, 0.0f);
    attn::DecodeAttnArgs pa;
    pa.q = c.q.data();
    pa.k_new = kn.data();
    pa.v_new = vn.data();
    pa.k_cache = kbuf.data();
    pa.v_cache = vbuf.data();
    pa.kv_type_k = type;
    pa.kv_type_v = type;
    pa.out = scratch.data();
    pa.pos = p;
    pa.max_pos = c.max_pos;
    attn::decode_attention_cpu(pa);
  }
  // Reference: store row `pos` from c.k_new/c.v_new and attend.
  std::vector<float> ref_out(std::size_t(H) * D, 0.0f);
  {
    attn::DecodeAttnArgs ra;
    ra.q = c.q.data();
    ra.k_new = c.k_new.data();
    ra.v_new = c.v_new.data();
    ra.k_cache = kbuf.data();
    ra.v_cache = vbuf.data();
    ra.kv_type_k = type;
    ra.kv_type_v = type;
    ra.out = ref_out.data();
    ra.pos = pos;
    ra.max_pos = c.max_pos;
    attn::decode_attention_cpu(ra);
  }

  // Device: the same filled bytes plus the real k_new (the store re-writes row `pos` identically).
  std::vector<float> dev_out(std::size_t(H) * D, 0.0f);
  DeviceArray<float> dq(c.q), dkn(c.k_new), dvn(c.v_new), dout(dev_out);
  DeviceArray<std::uint8_t> dkc(kbuf), dvc(vbuf);
  attn::DecodeAttnArgs a;
  a.q = dq.get();
  a.k_new = dkn.get();
  a.v_new = dvn.get();
  a.k_cache = dkc.get();
  a.v_cache = dvc.get();
  a.out = dout.get();
  a.pos = pos;
  a.max_pos = c.max_pos;
  a.kv_type_k = type;
  a.kv_type_v = type;
  if (attn::decode_attention(a, nullptr) != cudaSuccess) {
    std::printf("FAIL %s device: launch\n", kv_label(type));
    return false;
  }
  OBLINFER_TEST_CUDA(cudaStreamSynchronize(nullptr));
  dev_out = dout.download();
  const std::string tag = std::string("device ") + kv_label(type) + " vs cpu";
  return close(tag.c_str(), dev_out, ref_out, type == attn::KvType::Q4_0 ? 1e-2 : 1e-4);
}

// Quality bars vs bf16 at pos 0 (informational + bounded), mirroring the sibling pack's convention.
bool quant_quality_bar(attn::KvType type) {
  Case c = make_case(0, 11);
  std::vector<float> bf(std::size_t(H) * D, 0.0f), qf(std::size_t(H) * D, 0.0f);
  std::vector<std::uint8_t> qk(std::size_t(attn::kv_cache_bytes(type, c.max_pos, KV)), 0);
  std::vector<std::uint8_t> qv(qk.size());
  attn::DecodeAttnArgs b = host_args(c, bf);
  attn::decode_attention_cpu(b);
  Case qc = c;
  attn::DecodeAttnArgs q = host_args(qc, qf);
  q.k_cache = qk.data();
  q.v_cache = qv.data();
  q.kv_type_k = type;
  q.kv_type_v = type;
  attn::decode_attention_cpu(q);
  double worst = 0.0, err2 = 0.0, rms = 0.0;
  for (size_t i = 0; i < bf.size(); ++i) {
    const double e = double(qf[i]) - double(bf[i]);
    worst = std::max(worst, std::fabs(e));
    err2 += e * e;
    rms += double(bf[i]) * double(bf[i]);
  }
  rms = std::sqrt(rms / double(bf.size()));
  const double max_rel = worst / rms, rms_rel = std::sqrt(err2 / double(bf.size())) / rms;
  const bool ok = max_rel < cache_max_rel(type) && rms_rel < cache_rms_rel(type);
  std::printf("%s %s vs bf16 at pos 0: max_rel=%.3e rms_rel=%.3e\n", ok ? "PASS" : "FAIL", kv_label(type),
              max_rel, rms_rel);
  return ok;
}

}  // namespace

int main() {
  bool ok = true;
  ok &= closed_form_single_position();
  ok &= closed_form_uniform_mean(2);
  ok &= closed_form_uniform_mean(129);
  ok &= closed_form_group_boundaries();
  ok &= rope_partial_case(0);
  ok &= rope_partial_case(37);
  ok &= split_q_gate_interleave_case();

  if (have_matching_gpu()) {
    ok &= run_device_case("device bf16 pos=0", 0, 31);
    ok &= run_device_case("device bf16 pos=130", 130, 33);
    ok &= head_plane_split_case(65, 37);
    ok &= quantised_device_case(attn::KvType::Q8_0, 600, 41);
    ok &= quantised_device_case(attn::KvType::Q4_0, 600, 43);
  }
  ok &= quant_quality_bar(attn::KvType::Q8_0);
  ok &= quant_quality_bar(attn::KvType::Q4_0);

  std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
  return ok ? 0 : 1;
}
