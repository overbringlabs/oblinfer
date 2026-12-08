// SealKV read-side decode (P-20261207-05 S3c-1): reconstruct one sealed row's true-frame BF16
// values from its code bytes, row scale, and the block's shared aux mean record.
//   xhat_i = unrotate(a * C_L[w_i] + muhat_i),   muhat_i = m * (u_i - 8)
// The muhat lives in the ROTATED frame (the pack subtracts it from rotated rows - the mean
// commutes with the linear rotation), so it is added BEFORE the unrotate, matching
// seal_ref::reconstruct (rows_out = rotated basis; caller unrotates). w_i is the L=10 circular
// bit window of Eq. (9)/seal.h bit order, C_L the fp32 codebook table (kCptc1024_dev, uploaded
// by upload_codebook), a the row's bf16 scale, u_i the aux INT4 mean nibbles, m the aux bf16
// scale. The unrotate transcribes seal_ref::unrotate_row (scale first, stage-major butterflies,
// signs last) so the host mirror in test_seal is bit-identical.
// RAW-RING ruling (seal.h): every region reaches attention as true-frame bf16 rows; this helper
// is the sealed region's row source. CUDA-only header.
#pragma once

#include <cuda_bf16.h>

#include "seal.h"
#include "seal_rotate.cuh"

namespace oblinfer::arch::inkling::kernels::seal {

__device__ __forceinline__ float seal_f32_bf16_dev(uint16_t h) {
  return __uint_as_float(static_cast<unsigned>(h) << 16);  // bf16 -> fp32 exact
}

// Half-warp variant (M = 1 attention: 16 lanes own one key, lane c dims 8c..8c+7).
// code_row = the row's 64 code bytes; aux_rec = the block's 144 B record; side 0 = K, 1 = V.
// lane = index within the half-warp (dims); phys = lane in the warp (shuffles). Default: equal.
__device__ __forceinline__ void seal_decode_row_halfwarp(const uint8_t* code_row, unsigned lane,
                                                         uint16_t a_bits, const uint8_t* aux_rec, unsigned side,
                                                         const float* cptc1024, uint16_t out[8],
                                                         unsigned phys = 0xFFFFu) {
  if (phys == 0xFFFFu) phys = lane;
  const uint32_t* words = reinterpret_cast<const uint32_t*>(code_row);  // 16 u32 = 512-bit stream
  const uint32_t w0 = __ldg(words + lane);
  const uint32_t w1 = __ldg(words + ((lane + 1u) & 15u));  // circular: bit 4i+9 may cross words
  const uint64_t comb = (static_cast<uint64_t>(w1) << 32) | w0;
  const float a = seal_f32_bf16_dev(a_bits);
  const uint32_t nib = __ldg(reinterpret_cast<const uint32_t*>(aux_rec + (side ? 64u : 0u)) + lane);
  const float m = seal_f32_bf16_dev(reinterpret_cast<const uint16_t*>(aux_rec + 128)[side]);
  float v[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const uint32_t w = static_cast<uint32_t>(comb >> (4 * e)) & 0x3FFu;  // bits [32c+4e, +10)
    const uint32_t u = (nib >> (8 * (e >> 1) + 4 * (e & 1))) & 0xFu;     // dim i/2 byte, (i&1) nibble
    v[e] = __fadd_rn(__fmul_rn(__ldg(cptc1024 + w), a), __fmul_rn(m, static_cast<float>(static_cast<int>(u) - 8)));
  }
  seal_unrotate_halfwarp8(v, lane, phys);  // rotated basis (muhat included) -> true frame
#pragma unroll
  for (int e = 0; e < 8; ++e) out[e] = __bfloat16_as_ushort(__float2bfloat16_rn(v[e]));
}

// Warp variant (M > 1 tile loader: 32 lanes own one row, lane l dims 4l..4l+3).
__device__ __forceinline__ void seal_decode_row_warp(const uint8_t* code_row, unsigned lane, uint16_t a_bits,
                                                     const uint8_t* aux_rec, unsigned side, const float* cptc1024,
                                                     uint16_t out[4]) {
  const uint32_t* words = reinterpret_cast<const uint32_t*>(code_row);
  const uint32_t w0 = __ldg(words + (lane >> 1));
  const uint32_t w1 = __ldg(words + (((lane >> 1) + 1u) & 15u));
  const uint64_t comb = (static_cast<uint64_t>(w1) << 32) | w0;
  const float a = seal_f32_bf16_dev(a_bits);
  const uint16_t nib = __ldg(reinterpret_cast<const uint16_t*>(aux_rec + (side ? 64u : 0u)) + lane);
  const float m = seal_f32_bf16_dev(reinterpret_cast<const uint16_t*>(aux_rec + 128)[side]);
  const unsigned shift0 = 16u * (lane & 1u);  // bits [16l + 4e, +10) within the word pair
  float v[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const uint32_t w = static_cast<uint32_t>(comb >> (shift0 + 4 * e)) & 0x3FFu;
    const uint32_t u = (nib >> (8 * (e >> 1) + 4 * (e & 1))) & 0xFu;  // byte 2l + e/2 of the side
    v[e] = __fadd_rn(__fmul_rn(__ldg(cptc1024 + w), a), __fmul_rn(m, static_cast<float>(static_cast<int>(u) - 8)));
  }
  seal_unrotate_warp4(v, lane);  // rotated basis (muhat included) -> true frame
#pragma unroll
  for (int e = 0; e < 4; ++e) out[e] = __bfloat16_as_ushort(__float2bfloat16_rn(v[e]));
}

}  // namespace oblinfer::arch::inkling::kernels::seal
