// Host-only E4M3 codec for the optional FP8 storage of the MTP block (QWEN38_MTP_FP8=1).
//
// uploader.cpp re-encodes the eight big BF16 matrices of the checkpoint's MTP block to e4m3 with one
// per-tensor scale (amax / 448) so the drafter reads half the bytes; decoder.cu/mtp.cu then run
// quant::fp8_gemv on the packed plane. The conversion and the decode share this header with
// tests/model/test_qwen38_mtp_fp8_quality.cpp, which checks both against an independent nearest-code
// reference without a GPU. The decode matches kernels/quant/gemv.cu (e4m3fn: bias 7, subnormal
// mant * 2^-9, 0x7F/0xFF is NaN and decodes to 0), so a converted plane feeds the same kernel.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace oblinfer::arch::qwen38 {

inline float e4m3_code_to_float(std::uint8_t code) {
  const int sign = (code >> 7) & 1;
  const int exp = (code >> 3) & 0xF;
  const int mant = code & 0x7;
  if (exp == 0xF && mant == 0x7) return 0.0f;
  const float value = exp == 0 ? std::ldexp(float(mant), -9) : std::ldexp(1.0f + float(mant) / 8.0f, exp - 7);
  return sign ? -value : value;
}

// safetensors stores BF16 as raw little-endian bits; widening is the top half of the FP32 word.
inline float bf16_bits_to_float(std::uint16_t bits) {
  const std::uint32_t wide = std::uint32_t(bits) << 16;
  float value;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

// Round-to-nearest-even encode into E4M3FN. Ties pick the even mantissa (nearbyint's default mode);
// magnitudes at or past 448 saturate to the format maximum 0x7E (there is no infinity), and NaN keeps
// the NaN code 0x7F, which the decode above maps to 0 — the same behaviour the CUDA kernel's inputs have.
inline std::uint8_t float_to_e4m3_code(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint8_t sign = std::uint8_t((bits >> 24) & 0x80);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return std::uint8_t(sign | 0x7F);  // NaN
  const float a = std::fabs(value);
  if (a >= 448.0f) return std::uint8_t(sign | 0x7E);  // 0x7E = 1.75 * 2^8 = 448
  int code;
  if (a < 0x1p-6f) {
    // Subnormal binade: code = round(a / 2^-9); 8 is the smallest normal (2^-6) and carries across.
    code = int(std::nearbyint(double(a) * 512.0));
  } else {
    int e = 0;
    const double m = std::frexp(double(a), &e);  // a = m * 2^e with m in [0.5, 1)
    // The format stores (1 + mant/8) * 2^(exp - 7); frexp's m in [0.5, 1) halves that significand.
    code = (((e - 1) + 7) << 3) + int(std::nearbyint((2.0 * m - 1.0) * 8.0));
  }
  return std::uint8_t(sign | std::uint8_t(code));
}

}  // namespace oblinfer::arch::qwen38
