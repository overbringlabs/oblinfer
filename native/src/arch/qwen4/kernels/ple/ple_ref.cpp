// Host oracles for the PLE kernels: bit-identical references for dequant and fold, and the FP64
// mixer chain with the rival-reading switch. The mixer oracle keeps FP64 activations by default
// only in the rival reading - the model's contract rounds Kn/Qn/GV/c to BF16, and the default
// reading reproduces that chain (gr.h's pattern, with the switch polarity inverted: here the
// default IS the rounded reading).
#include "arch/qwen4/kernels/ple/ple.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace oblinfer::arch::qwen4::kernels {
namespace {

// Round-to-nearest-even FP32 -> BF16, the same rounding as __float2bfloat16_rn.
inline __nv_bfloat16 to_bf16(float f) {
  std::uint32_t w;
  std::memcpy(&w, &f, 4);
  std::uint16_t bits;
  if ((w & 0x7fffffffu) > 0x7f800000u) {
    bits = std::uint16_t((w >> 16) | 0x40);  // NaN
  } else {
    bits = std::uint16_t((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
  }
  __nv_bfloat16 v;
  std::memcpy(&v, &bits, 2);
  return v;
}

inline float from_bf16(__nv_bfloat16 v) {
  std::uint16_t bits;
  std::memcpy(&bits, &v, 2);
  std::uint32_t w = std::uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

inline float round_bf16(float f) { return from_bf16(to_bf16(f)); }

// Exact E4M3FN decode (matches the device's __nv_fp8x2_e4m3 -> float for every finite code,
// subnormals included).
inline float e4m3_to_float(std::uint8_t code) {
  const int sign = code >> 7, exp = (code >> 3) & 0xF, man = code & 7;
  float v;
  if (exp == 0xF && man == 7) return std::nanf("");
  if (exp == 0) v = std::ldexp(float(man) / 8.0f, -6);
  else v = std::ldexp(1.0f + float(man) / 8.0f, exp - 7);
  return sign ? -v : v;
}

}  // namespace

void ple_dequant_ref(const std::uint8_t* rows, std::int32_t T, float weight_scale,
                     __nv_bfloat16* E) {
  for (std::int32_t t = 0; t < T; ++t) {
    for (int i = 0; i < PLE_EMBED_DIM; ++i) {
      const std::size_t idx = std::size_t(t) * PLE_EMBED_DIM + i;
      E[idx] = to_bf16(e4m3_to_float(rows[idx]) * weight_scale);
    }
  }
}

void ple_fold_ref(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record, int n_commit,
                  int max_commit) {
  int n = n_commit < 0 ? 0 : (n_commit > max_commit ? max_commit : n_commit);
  for (int i = 0; i < PLE_CONV_STATE; ++i) {
    const int j = n + i;
    for (int ch = 0; ch < PLE_STREAM_HIDDEN; ++ch) {
      conv_state[std::size_t(i) * PLE_STREAM_HIDDEN + ch] =
          j < PLE_CONV_STATE
              ? conv_state[std::size_t(j) * PLE_STREAM_HIDDEN + ch]
              : c_record[std::size_t(j - PLE_CONV_STATE) * PLE_STREAM_HIDDEN + ch];
    }
  }
}

void ple_mix_oracle(const PleMixOracleArgs& args, const PleOracleReading& reading) {
  const std::int32_t T = args.T;
  if (T <= 0) return;
  constexpr int S = PLE_STREAMS, D = PLE_EMBED_DIM, CH = PLE_STREAM_HIDDEN;
  const double eps = double(EPS);
  const bool bf16 = reading.bf16_activations;

  // c stays FP64 in the rival reading (the conv taps then read the unrounded c); in the model's
  // reading it is the BF16-rounded value the device records.
  std::vector<double> c_internal(size_t(T) * CH);
  std::vector<float> sig(size_t(T) * S);

  // Phase 1: the per-(stream, token) gate - Kn/Qn norms, the signed-sqrt gate, GV and c.
  for (int t = 0; t < T; ++t) {
    for (int s = 0; s < S; ++s) {
      const std::size_t base = std::size_t(t) * CH + size_t(s) * D;
      const float* nk = args.norm_key + size_t(s) * D;
      const float* nq = args.norm_query + size_t(s) * D;
      const float* nc = args.norm_conv + size_t(s) * D;
      double sk = 0, sx = 0;
      for (int d = 0; d < D; ++d) {
        const double kv = from_bf16(args.K[base + d]);
        const double xv = args.X[base + d];
        sk += kv * kv;
        sx += xv * xv;
      }
      const double rk = 1.0 / std::sqrt(sk / D + eps);
      const double rx = 1.0 / std::sqrt(sx / D + eps);
      double dot = 0;
      for (int d = 0; d < D; ++d) {
        const double kv = from_bf16(args.K[base + d]);
        const double xv = args.X[base + d];
        const double kn = bf16 ? round_bf16(float(kv * rk * nk[d])) : kv * rk * nk[d];
        const double qn = bf16 ? round_bf16(float(xv * rx * nq[d])) : xv * rx * nq[d];
        dot += kn * qn;
      }
      double g = dot / 45.254833995939045;  // sqrt(2048)
      if (g != 0.0) g = std::copysign(std::sqrt(std::max(std::fabs(g), 1e-6)), g);
      const double sg_in = 1.0 / (1.0 + std::exp(-g));
      sig[size_t(t) * S + s] = float(sg_in);
      if (args.gate_sig != nullptr) args.gate_sig[size_t(t) * S + s] = float(sg_in);
      std::vector<double> gv(D);
      double sg = 0;
      for (int d = 0; d < D; ++d) {
        const double v = from_bf16(args.V[size_t(t) * D + d]);
        gv[d] = bf16 ? round_bf16(float(sg_in * v)) : sg_in * v;
        sg += gv[d] * gv[d];
      }
      const double rc = 1.0 / std::sqrt(sg / D + eps);
      for (int d = 0; d < D; ++d) {
        const double c = gv[d] * rc * nc[d];
        c_internal[base + d] = bf16 ? round_bf16(float(c)) : c;
        args.c_out[base + d] = to_bf16(float(c));  // the record is BF16 in both readings
      }
    }
  }

  // Phase 2: the per-(token, channel) conv over c, with GV, added to X. Runs after every phase-1
  // block, like the device's two launches.
  for (int t = 0; t < T; ++t) {
    for (int ch = 0; ch < CH; ++ch) {
      const int s = ch / D;
      const double sig_f = sig[size_t(t) * S + s];  // the FP32 value the device stored
      const double v = from_bf16(args.V[size_t(t) * D + (ch - s * D)]);
      const double gv = bf16 ? round_bf16(float(sig_f * v)) : sig_f * v;
      double acc = 0;
      for (int j = 0; j < PLE_CONV_TAPS; ++j) {
        const int p = t - PLE_CONV_STATE + j * PLE_CONV_DILATION;
        const double tap = p >= 0
                               ? c_internal[std::size_t(p) * CH + ch]
                               : from_bf16(args.conv_state[std::size_t(PLE_CONV_STATE + p) * CH + ch]);
        acc += args.conv_weight[std::size_t(ch) * PLE_CONV_TAPS + j] * tap;
      }
      const double act = acc / (1.0 + std::exp(-acc));
      args.X_out[std::size_t(t) * CH + ch] =
          float(args.X[std::size_t(t) * CH + ch] + gv + act);
    }
  }
}

}  // namespace oblinfer::arch::qwen4::kernels