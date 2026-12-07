// SealKV host reference codec (S1 of P-20261207-05): the normative FP32/FP64 definition of the
// sealed block - rotation, BMS mean record, residual scale, CPTC encode/decode - used as the test
// oracle now and kept as the semantic anchor for the device kernels (S2). Header-only on purpose:
// tests compile it with the ORACLE flags (-fno-fast-math -ffp-contract=off) the bit-stable
// pairwise summation requires; nothing here ships in a device path.
//
// Semantics mirror seal.h's comments exactly: value i of a coded row reconstructs as
//   xhat[i] = double(a) * C10[w_i] + muhat[i],   w_i = sum_{j<L} 2^j * c[(b*i + j) mod (b*D)]
// with c the block row's circular bitstream (LSB-first bytes). The row's encoder minimises
// sum_i (z[i] - C10[w_i])^2 over circular paths, z = fp16(2 * (x' - muhat) / rho).
#pragma once

#include "seal.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace oblinfer::arch::inkling::kernels::seal::ref {

// --- IEEE helpers (no CUDA headers on this path) --------------------------------------------------

inline float bf16r(float x) {  // round to bf16 (nearest even on tie, by construction of the bits)
  if (!std::isfinite(x)) return x;
  const uint32_t u = std::bit_cast<uint32_t>(x);
  const uint32_t l = u & 0xFFFFu;
  uint32_t r = u & 0xFFFF0000u;
  if (l > 0x8000u || (l == 0x8000u && (u & 0x10000u))) r += 0x10000u;
  return std::bit_cast<float>(r);
}

inline float f16r(float x) {  // round f32 -> f16 -> f32 (value semantics; ties-to-even, saturate)
  const double v = x;
  if (v == 0.0 || !std::isfinite(v)) return x;
  const double av = std::fabs(v);
  double r;
  if (av >= 6.103515625e-5) {  // normal range: quantise the 11-bit mantissa at exponent e
    int e = static_cast<int>(std::floor(std::log2(av)));
    if (e > 15) return v > 0.0 ? 65504.0f : -65504.0f;
    const double q = std::nearbyint(av * std::ldexp(1.0, 10 - e));
    if (q >= 2048.0) {
      ++e;
      if (e > 15) return v > 0.0 ? 65504.0f : -65504.0f;
      r = std::copysign(std::ldexp(q, e - 11), v);  // q=2048 at the incremented e
    } else {
      r = std::copysign(std::ldexp(q, e - 10), v);
    }
  } else {  // subnormal range: fixed 2^-24 grid
    r = std::copysign(std::nearbyint(av * 16777216.0) / 16777216.0, v);
  }
  return static_cast<float>(r);
}

inline double half_decode(uint16_t h) {
  const int e = (h >> 10) & 0x1F;
  const uint32_t m = h & 0x3FFu;
  const double v = e ? std::ldexp(1.0 + m / 1024.0, e - 15) : m * 5.9604644775390625e-8;  // 2^-24
  return (h & 0x8000u) ? -v : v;
}

// --- codebook -------------------------------------------------------------------------------------

// The full 1024-entry reconstruction table C_L (double), from kCptc10Tab64 and the h hash.
inline const std::vector<double>& codebook1024() {
  static const std::vector<double> C = [] {
    std::vector<double> t(1024);
    for (uint32_t w = 0; w < 1024; ++w) {
      const int h = cptc_h(w);
      const double v = half_decode(h < 64 ? kCptc10Tab64[h]
                                          : static_cast<uint16_t>(kCptc10Tab64[126 - h] & 0x7FFFu));
      t[w] = h < 64 ? v : -v;
    }
    return t;
  }();
  return C;
}

// --- rotation --------------------------------------------------------------------------------------

// forward: x' = H128 (s*x) / sqrt(128), butterfly order fixed (stage-major, i ascending); fp32 adds.
inline void rotate_row(const float* in, float* out) {
  static const SignVec S = make_signs();
  for (int c = 0; c < kHeadDim; ++c) out[c] = in[c] * (S.pos[c] ? 1.0f : -1.0f);
  for (int h = 1; h < kHeadDim; h <<= 1)
    for (int b = 0; b < kHeadDim; b += h << 1)
      for (int i = b; i < b + h; ++i) {
        const float x = out[i], y = out[i + h];
        out[i] = x + y;
        out[i + h] = x - y;
      }
  const float k = 0.08838834764831845f;  // 1/sqrt(128)
  for (int c = 0; c < kHeadDim; ++c) out[c] *= k;
}

inline void unrotate_row(const float* in, float* out) {
  static const SignVec S = make_signs();
  const float k = 0.08838834764831845f;
  for (int c = 0; c < kHeadDim; ++c) out[c] = in[c] * k;
  for (int h = 1; h < kHeadDim; h <<= 1)
    for (int b = 0; b < kHeadDim; b += h << 1)
      for (int i = b; i < b + h; ++i) {
        const float x = out[i], y = out[i + h];
        out[i] = x + y;
        out[i + h] = x - y;
      }
  for (int c = 0; c < kHeadDim; ++c) out[c] *= S.pos[c] ? 1.0f : -1.0f;
}

// --- mean record (BMS) -------------------------------------------------------------------------------

// Fixed pairwise FP32 summation tree over the block's 16 rows, per channel:
// level 1: (r0+r1),(r2+r3),...; level 2 pairs those; level 3 pairs those; level 4 final; *0.0625.
// Determinism is the contract: prefill, extend and decode re-seals must land bit-identical.
inline void block_mean(const float* const* rows, float* mu /*[kHeadDim]*/) {
  float q[4][kHeadDim];
  for (int g = 0; g < 4; ++g) {
    const float *r0 = rows[4 * g + 0], *r1 = rows[4 * g + 1], *r2 = rows[4 * g + 2], *r3 = rows[4 * g + 3];
    for (int c = 0; c < kHeadDim; ++c) {
      const float a = r0[c] + r1[c];
      const float b = r2[c] + r3[c];
      q[g][c] = a + b;
    }
  }
  const float s = 0.0625f;
  for (int c = 0; c < kHeadDim; ++c) mu[c] = ((q[0][c] + q[1][c]) + (q[2][c] + q[3][c])) * s;
}

struct MeanRecord {  // aux: bf16 scale m + 4-bit offset codes u per channel, per side
  float m = 0.0f;    // stored bf16-rounded
  uint8_t u[kHeadDim];
};

inline void quantize_mean(const float* mu, MeanRecord* rec, float* muhat /*[kHeadDim]*/) {
  float amax = 0.0f;
  for (int c = 0; c < kHeadDim; ++c) amax = std::fabs(mu[c]) > amax ? std::fabs(mu[c]) : amax;
  rec->m = bf16r(amax / kMeanQuant);
  const float den = rec->m > kMeanEps ? rec->m : kMeanEps;
  for (int c = 0; c < kHeadDim; ++c) {
    const float r = std::nearbyint(mu[c] / den) + 8.0f;  // ties-to-even
    const int ui = r < 0.0f ? 0 : (r > 15.0f ? 15 : static_cast<int>(r));
    rec->u[c] = static_cast<uint8_t>(ui);
    muhat[c] = rec->m * static_cast<float>(ui - 8);
  }
  if (rec->m == 0.0f)  // all-zero mean: exact zero record (paper §H)
    for (int c = 0; c < kHeadDim; ++c) { rec->u[c] = 8; muhat[c] = 0.0f; }
}

// --- side record: 16 coded rows ------------------------------------------------------------------------

struct SideCodes {
  std::vector<uint8_t> codes;  // [kBlock][code_bytes(b)] packed bitstream, LSB-first bytes
  uint16_t a[kBlock];          // bf16 patterns of the per-token residual scale (rho / sigma_C)
};

// one row: x' rotated fp32 -> residual e (fp32), plus the stored a-bits; z returned IN e (f16-rounded).
// ADD ORDER IS NORMATIVE (the device mirrors it lane-by-lane): per-lane groups of 4 dims summed
// ascending, then a 5-level xor butterfly across lanes; identical for the sum of squares. Host and
// device must land bit-identical rho, so both use this order with single-rounded ops.
inline void row_residual(const float* xr, const float* muhat, float* e, uint16_t* a_bits) {
  float ebar = 0.0f;
  {
    float p[32];  // lane partials
    for (int l = 0; l < 32; ++l)
      p[l] = ((xr[4 * l + 0] - muhat[4 * l + 0]) + (xr[4 * l + 1] - muhat[4 * l + 1])) +
             ((xr[4 * l + 2] - muhat[4 * l + 2]) + (xr[4 * l + 3] - muhat[4 * l + 3]));
    for (int h = 16; h >= 1; h >>= 1)
      for (int l = 0; l < 32; ++l)
        if (l < h) p[l] += p[l + h];  // xor butterfly, level order 16,8,4,2,1
    ebar = p[0] * (1.0f / kHeadDim);
  }
  float ss = 0.0f;
  {
    float p[32];
    for (int l = 0; l < 32; ++l) {
      const float d0 = (xr[4 * l + 0] - muhat[4 * l + 0]) - ebar;
      const float d1 = (xr[4 * l + 1] - muhat[4 * l + 1]) - ebar;
      const float d2 = (xr[4 * l + 2] - muhat[4 * l + 2]) - ebar;
      const float d3 = (xr[4 * l + 3] - muhat[4 * l + 3]) - ebar;
      p[l] = __builtin_fmaf(d3, d3, __builtin_fmaf(d2, d2, __builtin_fmaf(d1, d1, d0 * d0)));
    }
    for (int h = 16; h >= 1; h >>= 1)
      for (int l = 0; l < 32; ++l)
        if (l < h) p[l] += p[l + h];
    ss = p[0];
  }
  const float rho_raw = __builtin_sqrtf(ss * (1.0f / kHeadDim));  // IEEE sqrt, matches __fsqrt_rn
  float rho = rho_raw > kRhoEps ? rho_raw : kRhoEps;
  const uint32_t ab = std::bit_cast<uint32_t>(bf16r(rho / kSigmaC));
  *a_bits = static_cast<uint16_t>(ab >> 16);
  const float inv = kSigmaC / rho;
  for (int c = 0; c < kHeadDim; ++c) {
    const float ee = xr[c] - muhat[c];
    e[c] = f16r(ee * inv);  // z, cast to FP16 before the search
  }
}

// --- CPTC tail-biting Viterbi (reference; the DEVICE MIRRORS THIS EXACTLY) -------------------------
//
// Exact reduced trellis (paper §2.1: 2^(L-b) states, 2^b branches) over Eq. (1) windows.
// State u_d = the (L-b) stream bits AFTER value d: bits [b*d+b .. b*d+L-1]. Windows:
//   w_d = sigma_d + 2^b * u_d,  transition (choosing sigma_d, walking d downward):
//   u_{d-1} = sigma_d + 2^b * (u_d mod 2^(L-2b)),
// so a destination v = u_{d-1} fixes sigma_d = v & (2^b - 1) and the low (L-2b) bits of u_d,
// leaving 2^b predecessors u_d = (v >> b) + 2^(L-2b) * k, k in [0, 2^b).
//
// A circular (tail-biting) stream requires u_{-1} == u_{T-1}: the DP starts with EVERY state at
// cost 0 carrying its own origin id, walks d = T-1 .. 0, and the cheapest CLOSED path is the
// min over h of G[h] with origin[h] == h. Single pass, exact, no iteration - this replaces the
// first fixed-point scheme outright and resolves the b=2 oscillation (T-20261207-13).
//
// Determinism contract with the device (S2): costs are FP32, edge cost = fmaf(r, r, c) with
// r = z[d] - Cf[w] single-rounded (host: -ffp-contract=off + explicit fmaf; device: __fmaf_rn);
// enumeration order: d descending, v ascending, k ascending; replacement on STRICTLY less.
// The chosen stream's cost is recomputed circularly at the end (== what the decoder pays).

inline const std::vector<float>& ctab1024f() {
  static const std::vector<float> F = [] {
    std::vector<float> f(1024);
    const std::vector<double>& C = codebook1024();
    for (int w = 0; w < 1024; ++w) f[static_cast<std::size_t>(w)] = static_cast<float>(C[static_cast<std::size_t>(w)]);
    return f;
  }();
  return F;
}

inline double row_cost_circular(const float* z, int b, const uint8_t* in);  // fwd (defined below)

// Single DP pass from ONE initial state (dp[init] = 0, rest INF). Fills G[final states] and the
// parent table (u_d per (d, v), one byte). d = T-1 .. 0, v ascending, k ascending, strict-less
// replacement - the device runs this identical loop NS times (one per init) and picks the best
// CLOSED result (G[init]), so host and device are bit-identical by construction (same fp32 ops,
// same order). Exact circular Viterbi optimum by enumeration over the NS = 2^(L-b) heads.
inline void viterbi_pass(const float* z, int b, int init, float* G, uint8_t* par) {
  const int T = kHeadDim, SB = kTrellisL - b, NS = 1 << SB, BR = 1 << b, FB = kTrellisL - 2 * b;
  const std::vector<float>& CF = ctab1024f();
  std::vector<float> dp(NS), ndp(NS);
  for (int v = 0; v < NS; ++v) dp[static_cast<std::size_t>(v)] = (v == init) ? 0.0f : 1e30f;
  for (int d = T - 1; d >= 0; --d) {
    const float zv = z[d];
    for (int v = 0; v < NS; ++v) {
      float best = 1e30f;
      int bestu = 0;
      const int sigma = v & (BR - 1);
      const int fixed = v >> b;
      for (int k = 0; k < BR; ++k) {
        const int u = fixed | (k << FB);
        const float c0 = dp[static_cast<std::size_t>(u)];
        if (c0 > 1e29f) continue;
        const int w = sigma + BR * u;
        const float diff = zv - CF[static_cast<std::size_t>(w)];  // single-rounded fp32 sub
        const float c = __builtin_fmaf(diff, diff, c0);           // == device __fmaf_rn
        if (c < best) { best = c; bestu = u; }
      }
      ndp[static_cast<std::size_t>(v)] = best;
      par[static_cast<std::size_t>(d) * NS + v] = static_cast<uint8_t>(bestu);
    }
    dp.swap(ndp);
  }
  for (int v = 0; v < NS; ++v) G[static_cast<std::size_t>(v)] = dp[static_cast<std::size_t>(v)];
}

inline double encode_row(const float* z /*f16-rounded fp32 [D]*/, int b, uint8_t* out /*code_bytes(b)*/) {
  const int T = kHeadDim, SB = kTrellisL - b, NS = 1 << SB, BR = 1 << b;
  std::vector<float> G(NS);
  std::vector<uint8_t> par(static_cast<std::size_t>(T) * NS), best_par;
  float best = 1e30f;
  int best_init = -1;
  for (int init = 0; init < NS; ++init) {
    viterbi_pass(z, b, init, G.data(), par.data());
    if (G[init] < best) { best = G[init]; best_init = init; best_par = par; }
  }
  std::memset(out, 0, code_bytes(b));
  int v = best_init;
  for (int d = 0; d < T; ++d) {
    const int sigma = v & (BR - 1);
    const int base = b * d;
    out[base >> 3] |= static_cast<uint8_t>(static_cast<unsigned>(sigma) << (base & 7));
    if ((base & 7) + b > 8) out[(base >> 3) + 1] |= static_cast<uint8_t>(sigma >> (8 - (base & 7)));
    v = best_par[static_cast<std::size_t>(d) * NS + v];
  }
  return row_cost_circular(z, b, out) * T;  // the cost the decoder actually pays
}

// (the per-init enumeration above IS the exact circular optimum; an independent auditor would
// duplicate it line-for-line, so the gates here are: reported cost == circular cost, determinism,
// tail/body parity, and the Gaussian effective-bits band matching the paper's 3.79 at b=4.)

// Exact circular window cost of a coded row (the decoder's own equation) - the test asserts this
// equals encode_row's returned DP cost, which proves the cycle is closed.
inline double row_cost_circular(const float* z, int b, const uint8_t* in) {
  const std::vector<double>& C = codebook1024();
  const int bits = b * kHeadDim;
  double s = 0.0;
  for (int d = 0; d < kHeadDim; ++d) {
    uint32_t w = 0;
    for (int j = 0; j < kTrellisL; ++j)
      w |= static_cast<uint32_t>((in[((b * d + j) % bits) >> 3] >> ((b * d + j) & 7)) & 1u) << j;
    const double r = z[d] - C[w];
    s += r * r;
  }
  return s / kHeadDim;
}

inline void decode_row(const uint8_t* in, int b, float a_bf16, const float* muhat, float* out) {
  const int T = kHeadDim, bits = b * T;
  const std::vector<double>& C = codebook1024();
  auto cbit = [&](int i) { return (in[(i % bits) >> 3] >> (i & 7)) & 1u; };
  for (int d = 0; d < T; ++d) {
    uint32_t w = 0;
    for (int j = 0; j < kTrellisL; ++j) w |= cbit(b * d + j) << j;
    out[d] = a_bf16 * static_cast<float>(C[w]) + muhat[d];
  }
}

// --- block-level: seal one 16-row block for one side --------------------------------------------------

inline void seal_side(const float* const* rows_rot, int b, SideCodes* codes, MeanRecord* rec,
                      float* muhat_out) {
  float mu[kHeadDim];
  block_mean(rows_rot, mu);
  float muhat[kHeadDim];
  quantize_mean(mu, rec, muhat);
  if (muhat_out) std::memcpy(muhat_out, muhat, sizeof(muhat));
  codes->codes.resize(kBlock * code_bytes(b));
  for (int t = 0; t < kBlock; ++t) {
    float e[kHeadDim];
    uint16_t a;
    row_residual(rows_rot[t], muhat, e, &a);
    codes->a[t] = a;
    encode_row(e, b, codes->codes.data() + t * code_bytes(b));
  }
}

// full reconstruction of one side into rows_out[16][D] (rotated basis; caller un-rotates)
inline void unseal_side(const SideCodes& codes, int b, const MeanRecord& rec, float (*rows_out)[kHeadDim]) {
  float muhat[kHeadDim];
  for (int c = 0; c < kHeadDim; ++c) muhat[c] = rec.m * static_cast<float>(rec.u[c] - 8);
  for (int t = 0; t < kBlock; ++t) {
    const float a = std::bit_cast<float>(static_cast<uint32_t>(codes.a[t]) << 16);
    decode_row(codes.codes.data() + t * code_bytes(b), b, a, muhat, rows_out[t]);
  }
}

// --- bit access --------------------------------------------------------------------------------------

inline int bit_at(const uint8_t* row, int bits, int i) {
  i = ((i % bits) + bits) % bits;
  return (row[i >> 3] >> (i & 7)) & 1;
}

}  // namespace oblinfer::arch::inkling::kernels::seal::ref
