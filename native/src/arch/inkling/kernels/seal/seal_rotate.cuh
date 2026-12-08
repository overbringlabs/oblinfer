// Device-side rotation of one 128-dim row into the ring's frame (P-20261207-05 S3b).
// BIT-IDENTITY CONTRACT: this warp transcribes seal_ref::rotate_row - signs, then the stage-major
// Hadamard butterflies h = 1, 2, 4, ..., 64 with __fadd_rn/__fsub_rn (the reference's plain fp32
// +/- under IEEE), then *k with __fmul_rn. Lane l owns dims 4l..4l+3 (the same mapping as
// seal_kernels.cu's row loads), so h = 1, 2 are in-lane pairings and h >= 4 pair lanes by
// xor(h/4). test_seal's device half compares it against the host reference bit for bit.
// CUDA-only header (device intrinsics); included by attn.cu, prefill/attention.cu and seal_kernels.cu.
#pragma once

#include <cuda_bf16.h>

#include "seal.h"

namespace oblinfer::arch::inkling::kernels::seal {

// v[0..3] = fp32 values of dims 4*lane .. 4*lane+3 (already bf16-rounded, like seal_ref's raw rows);
// returns the rotated bf16 bits of the same four dims. Full warp must participate.
__device__ __forceinline__ void seal_rotate_warp_bits(float v[4], unsigned lane, uint16_t out[4]) {
  // signs (multiply by exactly +/-1.0f, as seal_ref::rotate_row does)
#pragma unroll
  for (int e = 0; e < 4; ++e)
    v[e] = __fmul_rn(v[e], seal_sign(4 * static_cast<int>(lane) + e));
  // h = 1: pairs (0,1), (2,3) in-lane
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const float x = v[2 * p], y = v[2 * p + 1];
    v[2 * p] = __fadd_rn(x, y);
    v[2 * p + 1] = __fsub_rn(x, y);
  }
  // h = 2: pairs (0,2), (1,3) in-lane
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const float x = v[p], y = v[p + 2];
    v[p] = __fadd_rn(x, y);
    v[p + 2] = __fsub_rn(x, y);
  }
  // h = 4, 8, 16, 32, 64: partner lane xor(h/4), same e; lower lane computes x+y, upper x-y
#pragma unroll
  for (int s = 2; s < 7; ++s) {
    const unsigned m = 1u << (s - 2);  // h/4 shuffle mask
    const bool lower = (lane & m) == 0u;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float p = __shfl_xor_sync(0xffffffffu, v[e], static_cast<int>(m));
      v[e] = lower ? __fadd_rn(v[e], p) : __fsub_rn(p, v[e]);
    }
  }
  // scale by 1/sqrt(128) and round to bf16 (seal_ref stores bf16r(rot[c]))
  constexpr float k = 0.08838834764831845f;
#pragma unroll
  for (int e = 0; e < 4; ++e)
    out[e] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(v[e], k)));
}

}  // namespace oblinfer::arch::inkling::kernels::seal
