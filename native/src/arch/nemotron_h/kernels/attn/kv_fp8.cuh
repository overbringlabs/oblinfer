// E4M3-FN KV storage shared by decode and prefill. Codes match `oblinfer::kernels::quant::fp8_e4m3_to_float`.
#pragma once

#include <cmath>
#include <cstdint>

namespace oblinfer::arch::nemotron_h::kernels::detail {

__device__ __forceinline__ float decode_fp8(std::uint8_t code) {
  const int exp = (code >> 3) & 0xF;
  const int mant = code & 0x7;
  if (exp == 0xF && mant == 0x7) return 0.0f;
  if (exp == 0) return std::ldexp(float(mant), -9);
  const float v = std::ldexp(1.0f + float(mant) / 8.0f, exp - 7);
  return (code & 0x80) ? -v : v;
}

// Only the new token rows take this path, so the scalar encode cost is not in the cache-read loop.
__device__ __forceinline__ std::uint8_t encode_fp8(float value) {
  if (value == 0.0f) return 0;
  const bool sign = std::signbit(value);
  const float a = fabsf(value);
  int exp = int(floorf(log2f(a))) + 7;
  if (exp < 1) {
    const int m = int(rintf(a * 512.0f));
    return std::uint8_t((sign ? 0x80 : 0) | (m < 8 ? m : 7));
  }
  int m = int(rintf(std::ldexp(a, 7 - exp) * 8.0f)) - 8;
  if (m >= 8) { ++exp; m = 0; }
  if (exp > 14) return std::uint8_t((sign ? 0x80 : 0) | 0x7E);
  return std::uint8_t((sign ? 0x80 : 0) | (exp << 3) | std::max(m, 0));
}

}  // namespace oblinfer::arch::nemotron_h::kernels::detail
