// PR-5f jmeans-MXFP6 exact-argmax lm_head. Ported from chenwainuo/qwen4_fast (Apache-2.0);
// see lmhead_jmeans.h (shared home, kernels/lmhead/) for the scheme, the adaptations, and the
// exactness contract.
// The scan + repack are transcribed from the SHIPPED v2 pair (csrc/kernels_w16.cuh: k_quantize_-
// lmhead_bf16_to_mxfp6_v2 + k_tc_lmhead_jmeans_mxfp6_v2), which engine.cu wires at every call site;
// preseed/converters from csrc/kernels_w15.cuh, survivor verify from csrc/kernels_tc.cuh §16. Validated
// against the FP64/dequant host oracle in test_qwen4_lmhead.cpp: real lm_head dump, flat+peaked pools,
// 256/256 bit-exact on both 2x16 GB topologies (2026-12-08) - do not "tidy" it.
#include "kernels/lmhead/lmhead_jmeans.h"

#include "kernels/common/pdl.cuh"

#include <cuda_fp8.h>

namespace oblinfer::kernels::lmhead {

__constant__ const int c_jm_common_ids[kJmSeedCount] = {11,  13,  198, 220, 262, 279, 315, 323,
                                                        369, 374, 389, 25,  284, 304, 311, 90};

namespace {

constexpr int kJmMaxHidden = 2560;  // smem/scratch bound; the real width is runtime (hidden % 256 == 0)
constexpr int kH = 2048;            // the DEFAULT width (qwen4/qwen35moe); layout arithmetic uses `hidden`
static_assert(kJmMaxHidden % 256 == 0 && kH % 256 == 0, "widths must be whole 8-warp block-32 groups");

// --- helpers (qwen4_fast kernels_gemm.cuh / kernels_w15.cuh, verbatim) -------------------------

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
  return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// Order-preserving float <-> int32 for lock-free atomicMax on signed floats.
__device__ __forceinline__ int float_to_ordered_int(float f) {
  const int i = __float_as_int(f);
  return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}
__device__ __forceinline__ float ordered_int_to_float(int i) {
  return __int_as_float((i >= 0) ? i : (i ^ 0x7FFFFFFF));
}

// Exact OCP MXFP6 e2m3 (sign:1, exp:2 bias=1, mant:3, range [-7.5, +7.5]).
__device__ __forceinline__ uint8_t f32_to_e2m3(float x) {
  const uint8_t sgn = (x < 0.0f) ? 0x20u : 0x00u;
  const float a = fabsf(x);
  int mag;
  if (a >= 7.5f)      mag = 31;
  else if (a >= 4.0f) mag = min(31, 24 + __float2int_rn((a - 4.0f) * 2.0f));
  else if (a >= 2.0f) mag = 16 + __float2int_rn((a - 2.0f) * 4.0f);
  else if (a >= 1.0f) mag = 8 + __float2int_rn((a - 1.0f) * 8.0f);
  else                mag = __float2int_rn(a * 8.0f);
  return static_cast<uint8_t>(sgn | (mag & 0x1F));
}

__device__ __forceinline__ float e2m3_to_f32(uint8_t q6) {
  const int mag = q6 & 0x1F;
  const int e = mag >> 3;
  const int m = mag & 7;
  const float v = (e == 0) ? (m * 0.125f) : ((8 + m) * (0.0625f * float(1 << e)));
  return (q6 & 0x20u) ? -v : v;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t q8) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(q8, __NV_E4M3)));
}

// SWAR unpack 4 packed e2m3 codes from lo16 (4 low nibbles) + hi8 (4 high 2-bit pairs) -> 4 bytes [5:0].
__device__ __forceinline__ uint32_t unpack4_e2m3(uint32_t lo16, uint32_t hi8) {
  const uint32_t a = (lo16 & 0x000Fu) | ((lo16 & 0x00F0u) << 4) | ((lo16 & 0x0F00u) << 8) |
                     ((lo16 & 0xF000u) << 12);
  const uint32_t b = ((hi8 & 0x03u) << 4) | ((hi8 & 0x0Cu) << 10) | ((hi8 & 0x30u) << 16) |
                     ((hi8 & 0xC0u) << 22);
  return a | b;
}

// Native Blackwell sm_120a block-scaled MXFP6 (e2m3) x MXFP8 (e4m3) tensor core.
__device__ __forceinline__ void mma_m16n8k32_mxfp6_e2m3_e4m3(float& d0, float& d1, float& d2,
                                                             float& d3, uint32_t a0, uint32_t a1,
                                                             uint32_t a2, uint32_t a3, uint32_t b0,
                                                             uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m3.e4m3.f32."
      "ue8m0 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

// --- 1. one-time build: MXFP6 planar table + exact Cauchy-Schwarz bounds -----------------------
// Grid: (rows), Block: (128 = 4 warps x 16 block-32s). Ported from k_quantize_lmhead_bf16_to_mxfp6_bounds.
__global__ __launch_bounds__(128) void k_mxfp6_quant_bounds(
    const __nv_bfloat16* __restrict__ W, uint8_t* __restrict__ W_lo4, uint8_t* __restrict__ W_hi2,
    uint8_t* __restrict__ W_sc, float* __restrict__ out_w_norm, float* __restrict__ out_fp6_eps, int rows,
    int hidden) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int nblk32 = hidden / 32;   // block-32 groups per row (64 at 2048)
  const int per_warp = nblk32 / 4;  // 16 at 2048

  __shared__ uint8_t s_q[kJmMaxHidden];  // linear e2m3 [5:0]
  float w2 = 0.0f, e2 = 0.0f;

  for (int it = 0; it < per_warp; ++it) {
    const int blk = wid * per_warp + it;
    const int k = blk * 32 + lane;
    const float v = __bfloat162float(W[static_cast<size_t>(r) * hidden + k]);
    w2 = fmaf(v, v, w2);

    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float ratio = fmaxf(amax * (1.0f / 7.5f), 1e-30f);
    const int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
    const float sc = ue8m0_to_f32(static_cast<uint8_t>(e_i));
    const float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
    const uint8_t q6 = f32_to_e2m3(v * inv_sc);
    s_q[k] = q6;
    if (lane == 0) W_sc[static_cast<size_t>(r) * nblk32 + blk] = static_cast<uint8_t>(e_i);

    const float df = v - e2m3_to_f32(q6) * sc;
    e2 = fmaf(df, df, e2);
  }

  w2 = warp_reduce_sum(w2);
  e2 = warp_reduce_sum(e2);
  __shared__ float sw[4], se[4];
  if (lane == 0) {
    sw[wid] = w2;
    se[wid] = e2;
  }
  __syncthreads();
  if (tid == 0) {
    out_w_norm[r] = sqrtf(sw[0] + sw[1] + sw[2] + sw[3]);
    out_fp6_eps[r] = sqrtf(se[0] + se[1] + se[2] + se[3]);
  }

  // Repack (qwen4_fast kernels_w16.cuh v2 layout): hidden/128 chunks of 128 elems, 4 threads per
  // chunk (0..63 at 2048); each thread packs four 8-element windows (chunk offsets +0/+32/+64/+96)
  // into uint4 lo-nibbles + uint2 hi-pairs. This is the layout the shipped v2 scan reads (uint4
  // LDG.128 / uint2 LDG.64 / uint32 LDG.32). The layout is CHUNK-LOCAL, so it generalizes to any
  // hidden % 128 == 0 (2304 = 18 chunks, 72 threads).
  const int nchunk = hidden / 128;
  if (tid < 4 * nchunk) {
    const int c128 = tid >> 2;  // 0..nchunk-1
    const int t4 = tid & 3;     // 0..3
    auto pack8 = [&](const uint8_t* p, uint32_t& lo_out, uint32_t& hi_out, int hi_shift) {
      uint32_t lo = 0, hi = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t a = p[i];
        lo |= (a & 0xFu) << (i * 4);
        hi |= ((a >> 4) & 0x3u) << (i * 2);
      }
      lo_out = lo;
      hi_out |= hi << hi_shift;
    };
    uint32_t lo0 = 0, lo1 = 0, lo2 = 0, lo3 = 0, hi01 = 0, hi23 = 0;
    const uint8_t* base = &s_q[c128 * 128 + t4 * 8];
    pack8(base + 0, lo0, hi01, 0);
    pack8(base + 32, lo1, hi01, 16);
    pack8(base + 64, lo2, hi23, 0);
    pack8(base + 96, lo3, hi23, 16);
    reinterpret_cast<uint4*>(W_lo4 + static_cast<size_t>(r) * (hidden / 2))[tid] =
        make_uint4(lo0, lo1, lo2, lo3);
    reinterpret_cast<uint2*>(W_hi2 + static_cast<size_t>(r) * (hidden / 4))[tid] = make_uint2(hi01, hi23);
  }
}

// --- 2. per-step: FP32 activation -> MXFP8 + exact norms + reference-order seed tau -------------
// Grid: (B), Block: (256 = 8 warps). Ported from k_jm_quant_and_preseed_bf16; X is fp32 here and the
// seed dots run in the dense::gemv_bf16 order so tau_arr/seed values are bit-identical logits.
__global__ __launch_bounds__(256) void k_jm_quant_preseed(
    const float* __restrict__ X, const __nv_bfloat16* __restrict__ W, const int* __restrict__ seed_ids,
    uint8_t* __restrict__ X_fp8, uint8_t* __restrict__ X_sc, float* __restrict__ x_hat_norm,
    float* __restrict__ x_err_norm, int* __restrict__ tau_ord, float* __restrict__ seed_tau,
    int64_t* __restrict__ seed_id, int* __restrict__ surv_cnt, int rows, int B, int hidden,
    uint32_t zero) {
  pdl::trigger();
  pdl::wait_fenced(zero);  // X is the step's final hidden vector: predecessor-written
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int nblk32 = hidden / 32;
  const int per_warp = nblk32 / 8;  // 64/8 = 8 at 2048

  float h2 = 0.0f, e2 = 0.0f;
  for (int it = 0; it < per_warp; ++it) {
    const int blk = wid * per_warp + it;
    const int k = blk * 32 + lane;
    const float v = pdl::coherent_load(X + static_cast<size_t>(b) * hidden + k);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    const int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
    const float sc = ue8m0_to_f32(static_cast<uint8_t>(e_i));
    const float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
    const uint8_t q8 =
        static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
    X_fp8[static_cast<size_t>(b) * hidden + k] = q8;
    if (lane == 0) X_sc[static_cast<size_t>(b) * nblk32 + blk] = static_cast<uint8_t>(e_i);
    const float xh = fp8_e4m3_to_f32(q8) * sc;
    const float df = v - xh;
    h2 = fmaf(xh, xh, h2);
    e2 = fmaf(df, df, e2);
  }
  h2 = warp_reduce_sum(h2);
  e2 = warp_reduce_sum(e2);
  __shared__ float sh[8], se[8];
  if (lane == 0) {
    sh[wid] = h2;
    se[wid] = e2;
  }
  if (tid == 0) surv_cnt[b] = 0;

  // 16 seed candidates, two per warp, exact dots in the gemv_bf16 order; ties -> smaller id.
  const float* x_row = X + static_cast<size_t>(b) * hidden;
  float bv = -1e30f;
  int bi = 0;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int c = wid * 2 + p;
    int cand;
    if (seed_ids != nullptr) {
      cand = seed_ids[b * kJmSeedCount + c];
      if (cand < 0 || cand >= rows) cand = c_jm_common_ids[c];
    } else {
      cand = c_jm_common_ids[c];
    }
    if (cand < 0 || cand >= rows) cand = 0;  // rows < id: the seed is inert, tau stays valid
    const __nv_bfloat16* wrow = W + static_cast<size_t>(cand) * hidden;
    float acc = 0.0f;
    for (int cv = lane; cv < hidden; cv += 32)
      acc += __bfloat162float(wrow[cv]) * pdl::coherent_load(x_row + cv);
    const float s = warp_reduce_sum(acc);
    if (lane == 0 && (s > bv || (s == bv && cand < bi))) {
      bv = s;
      bi = cand;
    }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {
    sv[wid] = bv;
    si[wid] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = sv[0];
    int fi = si[0];
#pragma unroll
    for (int w = 1; w < 8; ++w)
      if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) {
        fv = sv[w];
        fi = si[w];
      }
    x_hat_norm[b] = sqrtf(sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7]);
    x_err_norm[b] = sqrtf(se[0] + se[1] + se[2] + se[3] + se[4] + se[5] + se[6] + se[7]);
    seed_tau[b] = fv;
    seed_id[b] = static_cast<int64_t>(fi);
    tau_ord[b] = float_to_ordered_int(fv);
  }
}

// --- 3. fused single-pass MXFP6 scan: Cauchy-Schwarz prune + online LB tightening --------------
// Grid: (5 x SMs, suggested), Block: (128 = 4 warps). Ported from k_tc_lmhead_jmeans_mxfp6_fused
// (their v2 adds the per-survivor ub write, kept here; the upstream PDL triggers restored
// D-20261208-02 - the invariant table stream stays plain/nc, preseed outputs are coherent).
__global__ __launch_bounds__(128) void k_tc_lmhead_jmeans_mxfp6(
    const uint8_t* __restrict__ X_fp8, const uint8_t* __restrict__ X_sc,
    const uint8_t* __restrict__ W_lo4, const uint8_t* __restrict__ W_hi2, const uint8_t* __restrict__ W_sc,
    const float* __restrict__ w_norm, const float* __restrict__ fp6_eps, const float* __restrict__ x_hat_norm,
    const float* __restrict__ x_err_norm, int* __restrict__ tau_ord, const int64_t* __restrict__ seed_ids,
    int* __restrict__ surv_ids, float* __restrict__ surv_ub, int* __restrict__ surv_cnt, int rows, int B,
    int hidden, uint32_t zero) {
  __shared__ __align__(16) uint8_t s_x[8][kJmMaxHidden];
  __shared__ __align__(16) uint8_t s_xsc[8][kJmMaxHidden / 32];

  pdl::trigger();
  pdl::wait_fenced(zero);  // X_fp8/X_sc/norms/tau/seed come from the preseed kernel
  const int tid = threadIdx.x;
  const int n16 = hidden >> 4;    // uint4 words per token row
  const int n32 = hidden >> 5;    // scale bytes per token row
  for (int i = tid; i < B * n16; i += 128) {
    const int t = i / n16, j = i - t * n16;  // at 2048 this maps i*16 -> the same address as the packed copy
    reinterpret_cast<uint4*>(&s_x[0][0])[static_cast<size_t>(t) * kJmMaxHidden / 16 + j] =
        pdl::coherent_load(reinterpret_cast<const uint4*>(X_fp8) + i);
  }
  for (int i = tid; i < B * n32; i += 128) {
    const int t = i / n32, j = i - t * n32;
    s_xsc[t][j] = pdl::coherent_load(X_sc + i);
  }
  __syncthreads();

  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t4 = lane & 3;
  const int c0 = t4 * 2, c1 = t4 * 2 + 1;
  const int total_warps = gridDim.x * 4;
  const int global_warp = blockIdx.x * 4 + warp_id;

  const float xhn0 = (c0 < B) ? pdl::coherent_load(x_hat_norm + c0) : 0.0f;
  const float xen0 =
      (c0 < B) ? (pdl::coherent_load(x_err_norm + c0) + 2e-5f * pdl::coherent_load(x_hat_norm + c0)) : 0.0f;
  const float xhn1 = (c1 < B) ? pdl::coherent_load(x_hat_norm + c1) : 0.0f;
  const float xen1 =
      (c1 < B) ? (pdl::coherent_load(x_err_norm + c1) + 2e-5f * pdl::coherent_load(x_hat_norm + c1)) : 0.0f;
  const int sd0 = (c0 < B) ? static_cast<int>(pdl::coherent_load(seed_ids + c0)) : -1;
  const int sd1 = (c1 < B) ? static_cast<int>(pdl::coherent_load(seed_ids + c1)) : -1;
  float tau0 = (c0 < B) ? ordered_int_to_float(pdl::coherent_load(tau_ord + c0)) : 1e30f;
  float tau1 = (c1 < B) ? ordered_int_to_float(pdl::coherent_load(tau_ord + c1)) : 1e30f;
  const uint8_t* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

  int tile_it = 0;
  for (int row0 = global_warp * 16; row0 < rows; row0 += total_warps * 16, ++tile_it) {
    // Refresh the globally tightened tau every row tile (v2 skips the first: tau is local-init).
    if (tile_it >= 1) {
      if (c0 < B) tau0 = fmaxf(tau0, ordered_int_to_float(*reinterpret_cast<const volatile int*>(&tau_ord[c0])));
      if (c1 < B) tau1 = fmaxf(tau1, ordered_int_to_float(*reinterpret_cast<const volatile int*>(&tau_ord[c1])));
    }

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const int r_lo_c = min(r_lo, rows - 1);
    const int r_hi_c = min(r_hi, rows - 1);

    // v2 layout: uint4 lo words (4 x 8-elem windows per 128-chunk), uint2 hi words, uint32 scale words.
    const uint4* lo4_l = reinterpret_cast<const uint4*>(W_lo4 + static_cast<size_t>(r_lo_c) * (hidden / 2));
    const uint4* lo4_h = reinterpret_cast<const uint4*>(W_lo4 + static_cast<size_t>(r_hi_c) * (hidden / 2));
    const uint2* hi2_l = reinterpret_cast<const uint2*>(W_hi2 + static_cast<size_t>(r_lo_c) * (hidden / 4));
    const uint2* hi2_h = reinterpret_cast<const uint2*>(W_hi2 + static_cast<size_t>(r_hi_c) * (hidden / 4));
    const uint32_t* sl = reinterpret_cast<const uint32_t*>(W_sc + static_cast<size_t>(r_lo_c) * n32);
    const uint32_t* sh = reinterpret_cast<const uint32_t*>(W_sc + static_cast<size_t>(r_hi_c) * n32);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 4
    for (int c128 = 0; c128 < hidden / 128; ++c128) {
      const int idx = c128 * 4 + t4;
      const uint4 l0 = lo4_l[idx], l1 = lo4_h[idx];
      const uint2 h0 = hi2_l[idx], h1 = hi2_h[idx];
      const uint32_t sc4 = (t4 == 0) ? sl[c128] : ((t4 == 1) ? sh[c128] : 0u);
      const uint32_t xs4 =
          (t4 == 0 && grp < B) ? reinterpret_cast<const uint32_t*>(&s_xsc[grp][0])[c128] : 0x7F7F7F7Fu;
      const uint8_t* xp = x_row + c128 * 128;
      const uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xp)[t4] : make_uint2(0, 0);
      const uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xp + 32)[t4] : make_uint2(0, 0);
      const uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xp + 64)[t4] : make_uint2(0, 0);
      const uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xp + 96)[t4] : make_uint2(0, 0);

      mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3, unpack4_e2m3(l0.x & 0xFFFFu, h0.x & 0xFFu),
                                   unpack4_e2m3(l1.x & 0xFFFFu, h1.x & 0xFFu),
                                   unpack4_e2m3(l0.x >> 16, (h0.x >> 8) & 0xFFu),
                                   unpack4_e2m3(l1.x >> 16, (h1.x >> 8) & 0xFFu), xv0.x, xv0.y,
                                   (sc4 >> 0) & 0xFFu, (xs4 >> 0) & 0xFFu);
      mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3, unpack4_e2m3(l0.y & 0xFFFFu, (h0.x >> 16) & 0xFFu),
                                   unpack4_e2m3(l1.y & 0xFFFFu, (h1.x >> 16) & 0xFFu),
                                   unpack4_e2m3(l0.y >> 16, h0.x >> 24), unpack4_e2m3(l1.y >> 16, h1.x >> 24),
                                   xv1.x, xv1.y, (sc4 >> 8) & 0xFFu, (xs4 >> 8) & 0xFFu);
      mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3, unpack4_e2m3(l0.z & 0xFFFFu, h0.y & 0xFFu),
                                   unpack4_e2m3(l1.z & 0xFFFFu, h1.y & 0xFFu),
                                   unpack4_e2m3(l0.z >> 16, (h0.y >> 8) & 0xFFu),
                                   unpack4_e2m3(l1.z >> 16, (h1.y >> 8) & 0xFFu), xv2.x, xv2.y,
                                   (sc4 >> 16) & 0xFFu, (xs4 >> 16) & 0xFFu);
      mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3, unpack4_e2m3(l0.w & 0xFFFFu, (h0.y >> 16) & 0xFFu),
                                   unpack4_e2m3(l1.w & 0xFFFFu, (h1.y >> 16) & 0xFFu),
                                   unpack4_e2m3(l0.w >> 16, h0.y >> 24), unpack4_e2m3(l1.w >> 16, h1.y >> 24),
                                   xv3.x, xv3.y, (sc4 >> 24) & 0xFFu, (xs4 >> 24) & 0xFFu);
    }

    // v2 bound/keep structure: per-row dm, warp-max LB reduce (single atomic per warp), per-row UB keep.
    // dm carries the fp32 mma accumulation slack the qwen4_fast v2 relies on the DFlash2 seed for:
    // their shipped kernel uses a bare 0.005 floor because in production the true token is seeded (never
    // pruned); an UNSEEDED gate (this pack's raw-decode and our peaked ctest) must bound the fp32
    // accumulation error of d0 (|fp32-sum - exact| ~ eps * ||x_hat|| * ||w||) or the argmax row is
    // under-scored and pruned. Added term 2e-3*xhn*wn is a strictly LOOSER bound -> more survivors,
    // never fewer -> correctness by construction (a row that could be max is always kept), and matches
    // qwen4_fast's own kernels_w15 k_tc_lmhead_jmeans_mxfp6_fused slack.
    const float wn_lo = w_norm[r_lo_c], ep_lo = fp6_eps[r_lo_c];
    const float wn_hi = w_norm[r_hi_c], ep_hi = fp6_eps[r_hi_c];
    const float dm0_lo = fmaf(xhn0, ep_lo, fmaf(xen0, wn_lo, fmaf(2e-3f * xhn0, wn_lo, 0.005f)));
    const float dm0_hi = fmaf(xhn0, ep_hi, fmaf(xen0, wn_hi, fmaf(2e-3f * xhn0, wn_hi, 0.005f)));
    const float dm1_lo = fmaf(xhn1, ep_lo, fmaf(xen1, wn_lo, fmaf(2e-3f * xhn1, wn_lo, 0.005f)));
    const float dm1_hi = fmaf(xhn1, ep_hi, fmaf(xen1, wn_hi, fmaf(2e-3f * xhn1, wn_hi, 0.005f)));

    // Robustness guards (oblinfer hardening, earned in debugging 2026-12-08): a non-finite mma score
    // must never poison the global tau (it is a valid LOWER bound only if finite), and its row is
    // always KEPT (the exact verify re-scores it). With valid table/x̂ memory d is always finite - the
    // first real-world exercise of this path was THIS repo's harness OOB corrupting the side table:
    // without the guard that bug produced silently-WRONG ids; with it, merely slow ones. Silent-wrong
    // in an anchor-gated pack is the failure mode you buy insurance against.
    const bool f_d0 = isfinite(d0), f_d1 = isfinite(d1), f_d2 = isfinite(d2), f_d3 = isfinite(d3);
    float lb0_w = fmaxf((r_lo < rows && c0 < B && f_d0) ? (d0 - dm0_lo) : -1e30f,
                        (r_hi < rows && c0 < B && f_d2) ? (d2 - dm0_hi) : -1e30f);
    lb0_w = fmaxf(lb0_w, __shfl_xor_sync(0xffffffffu, lb0_w, 4));
    lb0_w = fmaxf(lb0_w, __shfl_xor_sync(0xffffffffu, lb0_w, 8));
    lb0_w = fmaxf(lb0_w, __shfl_xor_sync(0xffffffffu, lb0_w, 16));
    float lb1_w = fmaxf((r_lo < rows && c1 < B && f_d1) ? (d1 - dm1_lo) : -1e30f,
                        (r_hi < rows && c1 < B && f_d3) ? (d3 - dm1_hi) : -1e30f);
    lb1_w = fmaxf(lb1_w, __shfl_xor_sync(0xffffffffu, lb1_w, 4));
    lb1_w = fmaxf(lb1_w, __shfl_xor_sync(0xffffffffu, lb1_w, 8));
    lb1_w = fmaxf(lb1_w, __shfl_xor_sync(0xffffffffu, lb1_w, 16));

    if (c0 < B) {
      if (lb0_w > tau0 && isfinite(lb0_w)) {
        tau0 = lb0_w;
        if (grp == 0) atomicMax(&tau_ord[c0], float_to_ordered_int(lb0_w));
      }
      if (r_lo < rows && r_lo != sd0) {
        const float ub = d0 + dm0_lo;
        if (!f_d0 || ub >= tau0) {
          const int pos = atomicAdd(&surv_cnt[c0], 1);
          if (pos < kJmMaxSurv) {
            surv_ids[static_cast<size_t>(c0) * kJmMaxSurv + pos] = r_lo;
            surv_ub[static_cast<size_t>(c0) * kJmMaxSurv + pos] = f_d0 ? ub : INFINITY;
          }
        }
      }
      if (r_hi < rows && r_hi != sd0) {
        const float ub = d2 + dm0_hi;
        if (!f_d2 || ub >= tau0) {
          const int pos = atomicAdd(&surv_cnt[c0], 1);
          if (pos < kJmMaxSurv) {
            surv_ids[static_cast<size_t>(c0) * kJmMaxSurv + pos] = r_hi;
            surv_ub[static_cast<size_t>(c0) * kJmMaxSurv + pos] = f_d2 ? ub : INFINITY;
          }
        }
      }
    }
    if (c1 < B) {
      if (lb1_w > tau1 && isfinite(lb1_w)) {
        tau1 = lb1_w;
        if (grp == 0) atomicMax(&tau_ord[c1], float_to_ordered_int(lb1_w));
      }
      if (r_lo < rows && r_lo != sd1) {
        const float ub = d1 + dm1_lo;
        if (!f_d1 || ub >= tau1) {
          const int pos = atomicAdd(&surv_cnt[c1], 1);
          if (pos < kJmMaxSurv) {
            surv_ids[static_cast<size_t>(c1) * kJmMaxSurv + pos] = r_lo;
            surv_ub[static_cast<size_t>(c1) * kJmMaxSurv + pos] = f_d1 ? ub : INFINITY;
          }
        }
      }
      if (r_hi < rows && r_hi != sd1) {
        const float ub = d3 + dm1_hi;
        if (!f_d3 || ub >= tau1) {
          const int pos = atomicAdd(&surv_cnt[c1], 1);
          if (pos < kJmMaxSurv) {
            surv_ids[static_cast<size_t>(c1) * kJmMaxSurv + pos] = r_hi;
            surv_ub[static_cast<size_t>(c1) * kJmMaxSurv + pos] = f_d3 ? ub : INFINITY;
          }
        }
      }
    }
  }
}

// --- 4. exact BF16 survivor verify in the reference arithmetic, final-tau re-prune --------------
// Grid: (B, 64), Block: (128 = 4 warps, one survivor row per warp). Ported from
// k_jm_lmhead_exact_bf16_verify (surv_ub + tau_ord arms always on here); the dot reproduces
// dense::gemv_bf16's per-lane order + reduce tree so each value IS the reference logit bit-for-bit.
__global__ __launch_bounds__(128) void k_jm_exact_verify(
    const float* __restrict__ X, const __nv_bfloat16* __restrict__ W, const int* __restrict__ surv_ids,
    const float* __restrict__ surv_ub, const int* __restrict__ surv_cnt, const float* __restrict__ tau_arr,
    const int* __restrict__ tau_ord, const int64_t* __restrict__ seed_ids, float* __restrict__ part_val,
    int* __restrict__ part_id, int rows, int hidden, uint32_t zero) {
  pdl::trigger();
  pdl::wait_fenced(zero);  // survivors/tau/seed come from the scan and preseed kernels
  const int b = blockIdx.x;
  const int blk = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int raw_cnt = pdl::coherent_load(surv_cnt + b);
  const bool ovf = (raw_cnt > kJmMaxSurv);
  const int limit = ovf ? rows : raw_cnt;
  const float f_tau = fmaxf(pdl::coherent_load(tau_arr + b),
                             ordered_int_to_float(pdl::coherent_load(tau_ord + b)));

  float best_v = (blk == 0 && warp_id == 0) ? pdl::coherent_load(tau_arr + b) : -1e30f;
  int best_i =
      (blk == 0 && warp_id == 0) ? static_cast<int>(pdl::coherent_load(seed_ids + b)) : 0;

  if (limit > 0) {
    const float* x_row = X + static_cast<size_t>(b) * hidden;
    const int* s_ids = surv_ids + static_cast<size_t>(b) * kJmMaxSurv;
    const float* s_ub = surv_ub + static_cast<size_t>(b) * kJmMaxSurv;
    const int total_w = gridDim.y * 4;
    const int gw = blk * 4 + warp_id;

    for (int idx = gw; idx < limit; idx += total_w) {
      if (!ovf && pdl::coherent_load(s_ub + idx) < f_tau) continue;  // provably cannot win: skip, 1 cycle
      const int row = ovf ? idx : pdl::coherent_load(s_ids + idx);
      const __nv_bfloat16* wrow = W + static_cast<size_t>(row) * hidden;
      float acc = 0.0f;
      for (int cv = lane; cv < hidden; cv += 32)
        acc += __bfloat162float(wrow[cv]) * pdl::coherent_load(x_row + cv);
      const float s = warp_reduce_sum(acc);
      if (lane == 0 && (s > best_v || (s == best_v && row < best_i))) {
        best_v = s;
        best_i = row;
      }
    }
  }

  __shared__ float sv[4];
  __shared__ int si[4];
  if (lane == 0) {
    sv[warp_id] = best_v;
    si[warp_id] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = sv[0];
    int fi = si[0];
#pragma unroll
    for (int w = 1; w < 4; ++w)
      if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) {
        fv = sv[w];
        fi = si[w];
      }
    part_val[b * gridDim.y + blk] = fv;
    part_id[b * gridDim.y + blk] = fi;
  }
}

// --- 5. merge the 64 partials -> token ids (ties -> smaller id, same rule as dense::argmax) ------
__global__ __launch_bounds__(256) void k_jm_merge(const float* __restrict__ part_val,
                                                  const int* __restrict__ part_id, int* __restrict__ out_ids,
                                                  int B, int n_part, uint32_t zero) {
  pdl::trigger();
  pdl::wait_fenced(zero);  // partials come from the verify kernel
  const int b = blockIdx.x;
  if (b >= B) return;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  __shared__ float wv[8];
  __shared__ int wi[8];

  float best = -INFINITY;
  int best_i = 0;
  for (int i = threadIdx.x; i < n_part; i += 256) {
    const float v = pdl::coherent_load(part_val + b * n_part + i);
    const int id = pdl::coherent_load(part_id + b * n_part + i);
    if (v > best || (v == best && id < best_i)) {
      best = v;
      best_i = id;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float other = __shfl_down_sync(0xffffffffu, best, off);
    const int other_i = __shfl_down_sync(0xffffffffu, best_i, off);
    if (other > best || (other == best && other_i < best_i)) {
      best = other;
      best_i = other_i;
    }
  }
  if (lane == 0) {
    wv[warp] = best;
    wi[warp] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float top = wv[0];
    int top_i = wi[0];
    for (int w = 1; w < 8; ++w)
      if (wv[w] > top || (wv[w] == top && wi[w] < top_i)) {
        top = wv[w];
        top_i = wi[w];
      }
    out_ids[b] = top_i;
  }
}

// --- debug: raw mma score vector (fragment bisection), B=1, same pairing as k_tc_lmhead_jmeans_mxfp6.
__global__ __launch_bounds__(128) void k_jm_debug_scores(
    const uint8_t* __restrict__ X_fp8, const uint8_t* __restrict__ X_sc,
    const uint8_t* __restrict__ W_lo4, const uint8_t* __restrict__ W_hi2, const uint8_t* __restrict__ W_sc,
    float* __restrict__ y, int rows, int hidden) {
  __shared__ __align__(16) uint8_t s_x[kJmMaxHidden];
  __shared__ __align__(16) uint8_t s_xsc[kJmMaxHidden / 32];
  const int tid = threadIdx.x;
  const int n32 = hidden >> 5;
  for (int i = tid; i < hidden >> 4; i += 128)
    reinterpret_cast<uint4*>(&s_x[0])[i] = reinterpret_cast<const uint4*>(X_fp8)[i];
  for (int i = tid; i < n32; i += 128) s_xsc[i] = X_sc[i];
  __syncthreads();

  const int warp_id = tid >> 5, lane = tid & 31, grp = lane >> 2, t4 = lane & 3;
  const int total_warps = gridDim.x * 4;
  const int global_warp = blockIdx.x * 4 + warp_id;

  for (int row0 = global_warp * 16; row0 < rows; row0 += total_warps * 16) {
    const int r_lo = row0 + grp, r_hi = row0 + grp + 8;
    const int r_lo_c = min(r_lo, rows - 1), r_hi_c = min(r_hi, rows - 1);
    const uint4* lo4_l = reinterpret_cast<const uint4*>(W_lo4 + static_cast<size_t>(r_lo_c) * (hidden / 2));
    const uint4* lo4_h = reinterpret_cast<const uint4*>(W_lo4 + static_cast<size_t>(r_hi_c) * (hidden / 2));
    const uint2* hi2_l = reinterpret_cast<const uint2*>(W_hi2 + static_cast<size_t>(r_lo_c) * (hidden / 4));
    const uint2* hi2_h = reinterpret_cast<const uint2*>(W_hi2 + static_cast<size_t>(r_hi_c) * (hidden / 4));
    const uint32_t* sl = reinterpret_cast<const uint32_t*>(W_sc + static_cast<size_t>(r_lo_c) * n32);
    const uint32_t* sh = reinterpret_cast<const uint32_t*>(W_sc + static_cast<size_t>(r_hi_c) * n32);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 4
    for (int c128 = 0; c128 < hidden / 128; ++c128) {
      const int idx = c128 * 4 + t4;
      const uint4 l0 = lo4_l[idx], l1 = lo4_h[idx];
      const uint2 h0 = hi2_l[idx], h1 = hi2_h[idx];
      const uint32_t sc4 = (t4 == 0) ? sl[c128] : ((t4 == 1) ? sh[c128] : 0u);
      const uint32_t xs4 = (t4 == 0) ? reinterpret_cast<const uint32_t*>(&s_xsc[0])[c128] : 0x7F7F7F7Fu;
      const uint8_t* xp = &s_x[0] + c128 * 128;
      const uint2 xv0 = reinterpret_cast<const uint2*>(xp)[t4];
      const uint2 xv1 = reinterpret_cast<const uint2*>(xp + 32)[t4];
      const uint2 xv2 = reinterpret_cast<const uint2*>(xp + 64)[t4];
      const uint2 xv3 = reinterpret_cast<const uint2*>(xp + 96)[t4];
      mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3, unpack4_e2m3(l0.x & 0xFFFFu, h0.x & 0xFFu),
                                   unpack4_e2m3(l1.x & 0xFFFFu, h1.x & 0xFFu),
                                   unpack4_e2m3(l0.x >> 16, (h0.x >> 8) & 0xFFu),
                                   unpack4_e2m3(l1.x >> 16, (h1.x >> 8) & 0xFFu), xv0.x, xv0.y,
                                   (sc4 >> 0) & 0xFFu, (xs4 >> 0) & 0xFFu);
      mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3, unpack4_e2m3(l0.y & 0xFFFFu, (h0.x >> 16) & 0xFFu),
                                   unpack4_e2m3(l1.y & 0xFFFFu, (h1.x >> 16) & 0xFFu),
                                   unpack4_e2m3(l0.y >> 16, h0.x >> 24), unpack4_e2m3(l1.y >> 16, h1.x >> 24),
                                   xv1.x, xv1.y, (sc4 >> 8) & 0xFFu, (xs4 >> 8) & 0xFFu);
      mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3, unpack4_e2m3(l0.z & 0xFFFFu, h0.y & 0xFFu),
                                   unpack4_e2m3(l1.z & 0xFFFFu, h1.y & 0xFFu),
                                   unpack4_e2m3(l0.z >> 16, (h0.y >> 8) & 0xFFu),
                                   unpack4_e2m3(l1.z >> 16, (h1.y >> 8) & 0xFFu), xv2.x, xv2.y,
                                   (sc4 >> 16) & 0xFFu, (xs4 >> 16) & 0xFFu);
      mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3, unpack4_e2m3(l0.w & 0xFFFFu, (h0.y >> 16) & 0xFFu),
                                   unpack4_e2m3(l1.w & 0xFFFFu, (h1.y >> 16) & 0xFFu),
                                   unpack4_e2m3(l0.w >> 16, h0.y >> 24), unpack4_e2m3(l1.w >> 16, h1.y >> 24),
                                   xv3.x, xv3.y, (sc4 >> 24) & 0xFFu, (xs4 >> 24) & 0xFFu);
    }
    if (t4 == 0) {  // d0/d2 belong to token column c0 = 2*t4 = 0
      if (r_lo < rows) y[r_lo] = d0;
      if (r_hi < rows) y[r_hi] = d2;
    }
  }
}

}  // namespace

cudaError_t lmhead_get_seed_ids(int out[kJmSeedCount]) {
  return cudaMemcpyFromSymbol(out, c_jm_common_ids, sizeof(int) * kJmSeedCount);
}

cudaError_t lmhead_debug_scores(const LmheadMxfp6& t, const LmheadJmScratch& s, float* y, int grid,
                                cudaStream_t stream) {
  if (t.rows <= 0 || grid < 1 || !y) return cudaErrorInvalidValue;
  k_jm_debug_scores<<<grid, 128, 0, stream>>>(s.x_fp8, s.x_sc, t.lo4, t.hi2, t.sc, y, t.rows, t.hidden);
  return cudaGetLastError();
}

cudaError_t lmhead_mxfp6_alloc(LmheadMxfp6& t, int rows, int hidden) {
  if (rows <= 0 || (rows % 16) != 0) return cudaErrorInvalidValue;
  if (hidden % 256 != 0 || hidden < 256 || hidden > kJmMaxHidden) return cudaErrorInvalidValue;
  if (cudaMalloc(&t.lo4, static_cast<size_t>(rows) * (hidden / 2)) != cudaSuccess) return cudaErrorMemoryAllocation;
  if (cudaMalloc(&t.hi2, static_cast<size_t>(rows) * (hidden / 4)) != cudaSuccess) return cudaErrorMemoryAllocation;
  if (cudaMalloc(&t.sc, static_cast<size_t>(rows) * (hidden / 32)) != cudaSuccess) return cudaErrorMemoryAllocation;
  if (cudaMalloc(&t.w_norm, static_cast<size_t>(rows) * 4) != cudaSuccess) return cudaErrorMemoryAllocation;
  if (cudaMalloc(&t.fp6_eps, static_cast<size_t>(rows) * 4) != cudaSuccess) return cudaErrorMemoryAllocation;
  t.rows = rows;
  t.hidden = hidden;
  return cudaSuccess;
}

void lmhead_mxfp6_free(LmheadMxfp6& t) {
  cudaFree(t.lo4);
  cudaFree(t.hi2);
  cudaFree(t.sc);
  cudaFree(t.w_norm);
  cudaFree(t.fp6_eps);
  t = LmheadMxfp6{};
}

cudaError_t lmhead_mxfp6_build(LmheadMxfp6& t, const __nv_bfloat16* w, cudaStream_t stream) {
  if (!w || t.rows <= 0) return cudaErrorInvalidValue;
  k_mxfp6_quant_bounds<<<t.rows, 128, 0, stream>>>(w, t.lo4, t.hi2, t.sc, t.w_norm, t.fp6_eps, t.rows,
                                                   t.hidden);
  return cudaGetLastError();
}

cudaError_t lmhead_jm_scratch_alloc(LmheadJmScratch& s) {
  size_t off = 0;
  auto take = [&](size_t bytes) {
    const size_t at = off;
    off += (bytes + 255) & ~size_t(255);
    return at;
  };
  const size_t a_x8 = take(8 * kJmMaxHidden), a_xsc = take(8 * (kJmMaxHidden / 32)), a_norms =
      take(8 * 8 * 4), a_surv =
      take(static_cast<size_t>(8) * kJmMaxSurv * 4), a_ub = take(static_cast<size_t>(8) * kJmMaxSurv * 4),
      a_part = take(8 * kJmPartBlocks * 4 * 2);
  void* base = nullptr;
  if (cudaMalloc(&base, off) != cudaSuccess) return cudaErrorMemoryAllocation;
  char* p = static_cast<char*>(base);
  s.x_fp8 = reinterpret_cast<uint8_t*>(p + a_x8);
  s.x_sc = reinterpret_cast<uint8_t*>(p + a_xsc);
  s.x_hat_norm = reinterpret_cast<float*>(p + a_norms);
  s.x_err_norm = s.x_hat_norm + 8;
  s.tau_ord = reinterpret_cast<int*>(p + a_norms + 64);
  s.seed_tau = reinterpret_cast<float*>(p + a_norms + 96);
  s.seed_id = reinterpret_cast<int64_t*>(p + a_norms + 128);
  s.surv_cnt = reinterpret_cast<int*>(p + a_norms + 192);
  s.surv_ids = reinterpret_cast<int*>(p + a_surv);
  s.surv_ub = reinterpret_cast<float*>(p + a_ub);
  s.part_val = reinterpret_cast<float*>(p + a_part);
  s.part_id = reinterpret_cast<int*>(p + a_part + 8 * kJmPartBlocks * 4);
  return cudaSuccess;
}

void lmhead_jm_scratch_free(LmheadJmScratch& s) {
  // One block: x_fp8 is the base of the union-of-arrays allocation.
  void* base = s.x_fp8;
  cudaFree(base);
  s = LmheadJmScratch{};
}

cudaError_t lmhead_exact_argmax(const LmheadMxfp6& t, const __nv_bfloat16* w, const float* x, int B,
                                int* out_ids, LmheadJmScratch& s, int grid, cudaStream_t stream,
                                const int* seed_ids, const char* pdl_env) {
  if (!w || !x || B < 1 || B > 8 || t.rows <= 0 || grid < 1) return cudaErrorInvalidValue;
  if ((t.rows % 16) != 0) return cudaErrorInvalidValue;  // the mma tile takes 16 rows
  const bool pdl = pdl::enabled(pdl_env);
  cudaError_t e = pdl::launch(k_jm_quant_preseed, dim3(B), dim3(256), pdl, stream, x, w, seed_ids,
                              s.x_fp8, s.x_sc, s.x_hat_norm, s.x_err_norm, s.tau_ord, s.seed_tau,
                              s.seed_id, s.surv_cnt, t.rows, B, t.hidden, 0u);
  if (e != cudaSuccess) return e;
  e = pdl::launch(k_tc_lmhead_jmeans_mxfp6, dim3(grid), dim3(128), pdl, stream, s.x_fp8, s.x_sc,
                  t.lo4, t.hi2, t.sc, t.w_norm, t.fp6_eps, s.x_hat_norm, s.x_err_norm, s.tau_ord,
                  s.seed_id, s.surv_ids, s.surv_ub, s.surv_cnt, t.rows, B, t.hidden, 0u);
  if (e != cudaSuccess) return e;
  e = pdl::launch(k_jm_exact_verify, dim3(B, kJmPartBlocks), dim3(128), pdl, stream, x, w, s.surv_ids,
                  s.surv_ub, s.surv_cnt, s.seed_tau, s.tau_ord, s.seed_id, s.part_val, s.part_id,
                  t.rows, t.hidden, 0u);
  if (e != cudaSuccess) return e;
  return pdl::launch(k_jm_merge, dim3(B), dim3(256), pdl, stream, s.part_val, s.part_id, out_ids, B,
                    kJmPartBlocks, 0u);
}

}  // namespace oblinfer::kernels::lmhead
