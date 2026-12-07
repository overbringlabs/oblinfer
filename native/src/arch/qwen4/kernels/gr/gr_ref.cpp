// FP64 host oracles for the gated residual kernels (gr.h): the same chain in double, independent of the
// kernels by construction - no CUDA, no shared helpers, single-threaded double arithmetic - so agreement
// is a tolerance against fp32 reduction-order noise, not a bit-match. The GrOracleReading switches exist
// so the test can compute the rival readings and require them to differ materially from this one.
#include "arch/qwen4/kernels/gr/gr.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace oblinfer::arch::qwen4::kernels {
namespace {

// Round-to-nearest-even FP32 -> BF16 -> FP32. Self-contained bit ops (same as qsa_ref.cpp).
float round_bf16(float f) {
  uint32_t w;
  std::memcpy(&w, &f, 4);
  if ((w & 0x7fffffffu) > 0x7f800000u) return f;  // NaN: preserve
  w += 0x7fffu + ((w >> 16) & 1u);
  uint32_t hi = w & 0xffff0000u;
  float r;
  std::memcpy(&r, &hi, 4);
  return r;
}

double bf16f(__nv_bfloat16 v) { return __bfloat162float(v); }

double silu(double z) { return z / (1.0 + std::exp(-z)); }
double sigmoid(double z) { return 1.0 / (1.0 + std::exp(-z)); }

}  // namespace

void gr_read_oracle(const GrReadArgs& args, const GrOracleReading& reading, float* mixed, float* inject) {
  const long long n = args.shapes.n_embd, hc = args.shapes.hc, lr = args.shapes.hc_lr;
  const long long hn = hc * n;
  std::vector<double> xn(hn), lo(lr), gate(hn);

  // Per-stream (or, on the rival reading, whole-stack) RMSNorm. The stored gamma is the raw delta w;
  // (1 + w) is applied in fp32 exactly like the reference.
  double inv;
  if (reading.per_stream_norm) {
    for (long long c = 0; c < hc; ++c) {
      double sumsq = 0.0;
      for (long long i = 0; i < n; ++i) sumsq += double(args.R[c * n + i]) * double(args.R[c * n + i]);
      inv = 1.0 / std::sqrt(sumsq / double(n) + double(args.eps));
      for (long long i = 0; i < n; ++i)
        xn[c * n + i] = double(args.R[c * n + i]) * inv * (1.0 + double(bf16f(args.w_norm[c * n + i])));
    }
  } else {
    double sumsq = 0.0;
    for (long long i = 0; i < hn; ++i) sumsq += double(args.R[i]) * double(args.R[i]);
    inv = 1.0 / std::sqrt(sumsq / double(hn) + double(args.eps));
    for (long long i = 0; i < hn; ++i)
      xn[i] = double(args.R[i]) * inv * (1.0 + double(bf16f(args.w_norm[i])));
  }
  if (reading.bf16_activations)
    for (long long i = 0; i < hn; ++i) xn[i] = double(round_bf16(float(xn[i])));

  // lo = act(dot(xn, w_down row) [/ hc]); the /hc sits inside the activation on the model's reading.
  const auto act_lo = [&](double dot) {
    const double z = reading.div_inside_silu ? dot / double(hc) : dot;
    return reading.swap_silu_sigmoid ? sigmoid(z) : silu(z);
  };
  for (long long k = 0; k < lr; ++k) {
    double dot = 0.0;
    for (long long i = 0; i < hn; ++i) dot += xn[i] * double(bf16f(args.w_down[k * hn + i]));
    lo[k] = act_lo(dot);
  }
  if (reading.bf16_activations)
    for (long long k = 0; k < lr; ++k) lo[k] = double(round_bf16(float(lo[k])));

  // gate = act(dot(lo, w_up row)); sigmoid on the model's reading, silu on the swapped one.
  const auto act_gate = [&](double dot) {
    return reading.swap_silu_sigmoid ? silu(dot) : sigmoid(dot);
  };
  for (long long i = 0; i < hn; ++i) {
    double dot = 0.0;
    for (long long k = 0; k < lr; ++k) dot += lo[k] * double(bf16f(args.w_up[i * lr + k]));
    gate[i] = act_gate(dot);
  }

  // mixed = (mean, or on the rival reading sum) over streams of xn[c] * gate[c].
  for (long long j = 0; j < n; ++j) {
    double acc = 0.0;
    for (long long c = 0; c < hc; ++c) acc += xn[c * n + j] * gate[c * n + j];
    mixed[j] = float(reading.sum_over_streams ? acc : acc / double(hc));
  }

  // inject = xn . w_inject, linear. Untouched when w_inject is null (the final mixer).
  if (args.w_inject != nullptr && inject != nullptr) {
    for (long long c = 0; c < hc; ++c) {
      double dot = 0.0;
      for (long long i = 0; i < hn; ++i) dot += xn[i] * double(bf16f(args.w_inject[c * hn + i]));
      inject[c] = float(dot);
    }
  }
}

void gr_read_cpu(GrReadArgs args) { gr_read_oracle(args, GrOracleReading{}, args.mixed, args.inject); }

void gr_write_cpu(GrWriteArgs args) {
  const long long n = args.shapes.n_embd, hc = args.shapes.hc;
  for (long long c = 0; c < hc; ++c) {
    const double w = 2.0 * sigmoid(double(args.inject[c]) / double(hc));
    for (long long j = 0; j < n; ++j)
      args.R_out[c * n + j] =
          float(double(args.R[c * n + j]) + double(args.block_out[j]) * w);
  }
}

}  // namespace oblinfer::arch::qwen4::kernels