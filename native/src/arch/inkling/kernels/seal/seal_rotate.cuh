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

// Inverse transform, warp-wide: lane owns dims 4l..4l+3 of a ROTATED-frame fp32 vector (a*C);
// returns the true-frame fp32 values. Transcribes seal_ref::unrotate_row statement-for-statement:
// scale by 1/sqrt(128) FIRST, then the same stage-major butterflies (h = 1, 2 in-lane; h >= 4
// pair lanes by xor(h/4), lower lane x+y, upper x-y), then the sign flip LAST. Full warp must
// participate. (S3c-1 RAW-RING: this is the read-side codec step, seal_decode.cuh composes it.)
__device__ __forceinline__ void seal_unrotate_warp4(float v[4], unsigned lane) {
  constexpr float k = 0.08838834764831845f;
#pragma unroll
  for (int e = 0; e < 4; ++e) v[e] = __fmul_rn(v[e], k);
#pragma unroll
  for (int p = 0; p < 2; ++p) {  // h = 1
    const float x = v[2 * p], y = v[2 * p + 1];
    v[2 * p] = __fadd_rn(x, y);
    v[2 * p + 1] = __fsub_rn(x, y);
  }
#pragma unroll
  for (int p = 0; p < 2; ++p) {  // h = 2
    const float x = v[p], y = v[p + 2];
    v[p] = __fadd_rn(x, y);
    v[p + 2] = __fsub_rn(x, y);
  }
#pragma unroll
  for (int s = 2; s < 7; ++s) {  // h = 4 .. 64
    const unsigned m = 1u << (s - 2);
    const bool lower = (lane & m) == 0u;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float p = __shfl_xor_sync(0xffffffffu, v[e], static_cast<int>(m));
      v[e] = lower ? __fadd_rn(v[e], p) : __fsub_rn(p, v[e]);
    }
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) v[e] = __fmul_rn(v[e], seal_sign(4 * static_cast<int>(lane) + e));
}

// Inverse transform, half-warp-wide: lane c in [0,16) owns dims 8c..8c+7 (the M = 1 attention
// lane mapping - a key is owned by 16 lanes x 8 dims). Same transcription as seal_ref::unrotate_row.
// phys = the lane's index in the full warp (shuffles); for a full-warp half-warp pair, lane*16+e...
// callers where the half-warp IS lanes 0..15 pass lane == phys.
__device__ __forceinline__ void seal_unrotate_halfwarp8(float v[8], unsigned lane, unsigned phys) {
  constexpr float k = 0.08838834764831845f;
#pragma unroll
  for (int e = 0; e < 8; ++e) v[e] = __fmul_rn(v[e], k);
#pragma unroll
  for (int p = 0; p < 4; ++p) {  // h = 1
    const float x = v[2 * p], y = v[2 * p + 1];
    v[2 * p] = __fadd_rn(x, y);
    v[2 * p + 1] = __fsub_rn(x, y);
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {  // h = 2: pairs (0,2),(1,3),(4,6),(5,7)
    const int e = (q < 2) ? q : q + 2;
    const float x = v[e], y = v[e + 2];
    v[e] = __fadd_rn(x, y);
    v[e + 2] = __fsub_rn(x, y);
  }
#pragma unroll
  for (int p = 0; p < 4; ++p) {  // h = 4: pairs (0,4),(1,5),(2,6),(3,7)
    const float x = v[p], y = v[p + 4];
    v[p] = __fadd_rn(x, y);
    v[p + 4] = __fsub_rn(x, y);
  }
#pragma unroll
  for (int s = 3; s < 7; ++s) {  // h = 8 .. 64: partner lane xor(h/8) within the half-warp
    const unsigned m = 1u << (s - 3);
    const bool lower = (lane & m) == 0u;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float p = __shfl_xor_sync(0xffffffffu, v[e], static_cast<int>(m));
      v[e] = lower ? __fadd_rn(v[e], p) : __fsub_rn(p, v[e]);
    }
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) v[e] = __fmul_rn(v[e], seal_sign(8 * static_cast<int>(lane) + e));
}

}  // namespace oblinfer::arch::inkling::kernels::seal