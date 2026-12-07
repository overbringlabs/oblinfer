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

// one row: x' rotated fp32 -> (mean-subtracted, row-recentred) residual, fp32, plus rho and scale
inline void row_residual(const float* xr, const float* muhat, float* e, uint16_t* a_bits) {
  double ss = 0.0;
  float ebar = 0.0f;
  for (int c = 0; c < kHeadDim; ++c) {
    e[c] = xr[c] - muhat[c];
    ebar += e[c];
  }
  ebar *= 1.0f / kHeadDim;
  for (int c = 0; c < kHeadDim; ++c) {
    const float d = e[c] - ebar;
    ss += double(d) * double(d);
  }
  float rho = static_cast<float>(std::sqrt(ss / kHeadDim));
  if (!(rho > kRhoEps)) rho = kRhoEps;
  const uint32_t ab = std::bit_cast<uint32_t>(bf16r(rho / kSigmaC));
  *a_bits = static_cast<uint16_t>(ab >> 16);
  const float inv = kSigmaC / rho;
  for (int c = 0; c < kHeadDim; ++c) e[c] = f16r(e[c] * inv);  // z, cast to FP16 before the search
}

// --- CPTC tail-biting Viterbi (reference) ------------------------------------------------------------
//
// Paper Eq. (1) semantics: value d is reconstructed from the forward window w_d = bits
// [b*d .. b*d+L-1] of a circular bT-bit stream (bit b*d at position 0). A forward bit-step DP
// (state = last L-1 bits) costs window d exactly when bit b*d+L-1 is emitted, so the FIRST window
// needs only bits >= 0 and no pre-history: the initial state is irrelevant to forward correctness.
// Tail-biting then closes by iterating a padded pass: bits [bT, bT+L-b) are forced equal to the
// previous pass's HEAD bits (the wrap windows W_{T-ceil((L-b)/b)..T-1} read them), and the head is
// re-derived freely each pass; at a fixed point (head == forced tail) the path is a genuine
// circular Viterbi path and row_cost_circular equals the DP cost exactly - asserted in the test.
// This is the paper's "center-boundary tail-biting with boundary padding" (§H.1: 12 pad steps =
// L-b at each end). The device encoder (S2) implements the same fixed-point search in warp shape.
inline constexpr int kViterbiRounds = 8;

inline double row_cost_circular(const float* z, int b, const uint8_t* in);  // fwd (defined below)

inline double encode_row(const float* z /*f16-rounded fp32 [D]*/, int b, uint8_t* out /*code_bytes(b)*/) {
  const int T = kHeadDim, bits = b * T, NSTATE = 1 << (kTrellisL - 1), PAD = kTrellisL - b;
  static const std::vector<int> REV = [] {  // Eq. (1): bit b*d sits at position 0
    std::vector<int> r(1 << kTrellisL);
    for (int x = 0; x < (1 << kTrellisL); ++x) {
      int y = 0;
      for (int j = 0; j < kTrellisL; ++j) y |= ((x >> j) & 1) << (kTrellisL - 1 - j);
      r[x] = y;
    }
    return r;
  }();
  const std::vector<double>& C = codebook1024();
  std::vector<uint32_t> head_guess(PAD, 0);  // forced wrap bits, re-anchored every round
  std::vector<uint32_t> best_bits(bits);
  double last_fc = 0.0;
  bool fixed_point = false;
  for (int round = 0; round < kViterbiRounds; ++round) {
    const int steps = bits + PAD;
    std::vector<double> dp(NSTATE, 1e300), ndp(NSTATE);
    std::vector<uint16_t> par(steps * NSTATE);
    dp[0] = 0.0;  // zero pre-history; no window reads bits < 0, so it never affects a cost
    for (int j = 0; j < steps; ++j) {
      std::fill(ndp.begin(), ndp.end(), 1e300);
      const bool costed = j >= kTrellisL - 1 && (j - (kTrellisL - 1)) % b == 0;
      const int d = costed ? (j - (kTrellisL - 1)) / b : -1;
      const bool forced = j >= bits;
      for (int s = 0; s < NSTATE; ++s) {
        if (dp[s] > 1e299) continue;
        for (int bit = 0; bit < 2; ++bit) {
          if (forced && bit != static_cast<int>(head_guess[j - bits])) continue;
          const uint32_t ns = ((static_cast<uint32_t>(s) << 1) | static_cast<uint32_t>(bit)) & (NSTATE - 1);
          double c = dp[s];
          if (costed) {
            const uint32_t w = static_cast<uint32_t>(REV[(s << 1) | bit]);
            const double r = z[d] - C[w];
            c += r * r;
          }
          if (c < ndp[ns]) { ndp[ns] = c; par[j * NSTATE + ns] = static_cast<uint16_t>((s << 1) | bit); }
        }
      }
      dp.swap(ndp);
    }
    uint32_t fs = 0;
    double fc = 1e300;
    for (int s = 0; s < NSTATE; ++s)
      if (dp[s] < fc) { fc = dp[s]; fs = static_cast<uint32_t>(s); }
    last_fc = fc;
    std::vector<uint32_t> cur(bits);
    uint32_t s = fs;
    for (int j = steps - 1; j >= 0; --j) {  // the PAD tail steps carry no branch freedom
      const uint16_t p = par[j * NSTATE + s];
      if (j < bits) cur[j] = p & 1u;
      s = p >> 1;
    }
    // Deterministic contract (the device kernel implements EXACTLY this): the latest round always
    // wins; the loop ends at the first round whose produced head equals its forced tail bits
    // (fixed point => the stream is a true circular Viterbi optimum for that head) or at round
    // kViterbiRounds. b=4 converges on every fixture; b=3/b=2 can oscillate (open design point,
    // T-20261207-13) - the test then gates achieved distortion, not optimality.
    best_bits = cur;
    fixed_point = true;
    for (int i = 0; i < PAD; ++i) {
      const uint32_t h = cur[i];
      if (h != head_guess[i]) fixed_point = false;
      head_guess[i] = h;
    }
    if (fixed_point && round > 0) break;
  }
  std::memset(out, 0, code_bytes(b));
  for (int i = 0; i < bits; ++i) out[i >> 3] |= static_cast<uint8_t>(best_bits[i] << (i & 7));
  return fixed_point ? last_fc : -last_fc;  // negative = iteration exhausted without a fixed point
}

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
