// Host mirrors for the PR-5f exact-argmax lm_head (lmhead_jmeans.cu): the reference-order logits
// (the exactness contract), a bit-exact transcription of the MXFP6 build kernel, and the bound audit.
// Independent of the device code on purpose - these are what the ctest compares the pipeline against.
#include "arch/qwen4/kernels/head/lmhead_jmeans.h"

#include "arch/qwen4/model/model_data.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstring>
#include <cstdlib>

namespace oblinfer::arch::qwen4::kernels {
namespace {

constexpr int kH = HIDDEN;

float bf2f(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

// dense::gemv_bf16 arithmetic, single-threaded: lane c=0..31 stride chains, then the shfl_down
// tree v[l] += v[l+16]; v[l] += v[l+8]; ... - character-for-character the kernel's order. The
// device contracts acc += a*b to FFMA (nvcc fmad is on), so the host chain spells fmaf explicitly
// and is contraction-flag independent.
float gemv_row_reference(const __nv_bfloat16* wrow, const float* x) {
  float lane[32];
  for (int l = 0; l < 32; ++l) {
    float acc = 0.0f;
    for (int c = l; c < kH; c += 32) acc = std::fmaf(bf2f(wrow[c]), x[c], acc);
    lane[l] = acc;
  }
  for (int off = 16; off > 0; off >>= 1)
    for (int l = 0; l < off; ++l) lane[l] += lane[l + off];
  return lane[0];
}

// --- mirrors of the device helpers (host-side, same arithmetic) ---------------------------------

float ue8m0_to_f32_h(uint8_t e) {
  const uint32_t bits = static_cast<uint32_t>(e) << 23;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

uint32_t as_uint(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

int float2int_rn(float f) {
  return static_cast<int>(std::nearbyintf(f));  // default fesetround = RN, matches __float2int_rn
}

uint8_t f32_to_e2m3_h(float x) {
  const uint8_t sgn = (x < 0.0f) ? 0x20u : 0x00u;
  const float a = std::fabs(x);
  int mag;
  if (a >= 7.5f)      mag = 31;
  else if (a >= 4.0f) mag = std::min(31, 24 + float2int_rn((a - 4.0f) * 2.0f));
  else if (a >= 2.0f) mag = 16 + float2int_rn((a - 2.0f) * 4.0f);
  else if (a >= 1.0f) mag = 8 + float2int_rn((a - 1.0f) * 8.0f);
  else                mag = float2int_rn(a * 8.0f);
  return static_cast<uint8_t>(sgn | (mag & 0x1F));
}

float e2m3_to_f32_h(uint8_t q6) {
  const int mag = q6 & 0x1F;
  const int e = mag >> 3;
  const int m = mag & 7;
  const float v = (e == 0) ? (m * 0.125f) : ((8 + m) * (0.0625f * static_cast<float>(1 << e)));
  return (q6 & 0x20u) ? -v : v;
}

float fp8_to_f32_h(uint8_t q8) {
  // E4M3 -> float, exact; host path of __nv_cvt_float_to_fp8's inverse for finite codes.
  const int s = (q8 >> 7) & 1;
  const int e = (q8 >> 3) & 0xF;
  const int m = q8 & 7;
  const float v = (e == 0) ? static_cast<float>(m) * (1.0f / 512.0f)
                           : (8 + m) * std::ldexp(1.0f, e - 10);
  return s ? -v : v;
}

uint8_t f32_to_e4m3_h(float v) {
  // Matches __nv_cvt_float_to_fp8(SATFINITE, E4M3) for the |v| <= 448 range the quantizer produces.
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

void warp_sum_tree(float* v) {  // 32 floats -> v[0]
  for (int off = 16; off > 0; off >>= 1)
    for (int l = 0; l < off; ++l) v[l] += v[l + off];
}

}  // namespace

void lmhead_reference_argmax_cpu(const __nv_bfloat16* w, const float* x, int B, int rows, int* out_ids) {
  for (int b = 0; b < B; ++b) {
    const float* xb = x + static_cast<size_t>(b) * kH;
    float best = -1e30f;
    int best_i = 0;
    for (int r = 0; r < rows; ++r) {
      const float v = gemv_row_reference(w + static_cast<size_t>(r) * kH, xb);
      if (v > best || (v == best && r < best_i)) {
        best = v;
        best_i = r;
      }
    }
    out_ids[b] = best_i;
  }
}

void lmhead_mxfp6_build_cpu(LmheadMxfp6& t, const __nv_bfloat16* w, int rows) {
  t.rows = rows;
  t.lo4 = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(rows) * 1024));
  t.hi2 = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(rows) * 512));
  t.sc = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(rows) * 64));
  t.w_norm = static_cast<float*>(std::malloc(static_cast<size_t>(rows) * 4));
  t.fp6_eps = static_cast<float*>(std::malloc(static_cast<size_t>(rows) * 4));
  for (int r = 0; r < rows; ++r) {
    const __nv_bfloat16* wrow = w + static_cast<size_t>(r) * kH;
    uint8_t codes[kH];
    float sw[4] = {0, 0, 0, 0}, se[4] = {0, 0, 0, 0};
    for (int blk = 0; blk < 64; ++blk) {
      float a0 = 0.0f;
      for (int lane = 0; lane < 32; ++lane) a0 = std::fmax(a0, std::fabs(bf2f(wrow[blk * 32 + lane])));
      const float ratio = std::fmax(a0 * (1.0f / 7.5f), 1e-30f);
      const int e_i = std::max(1, std::min(253, static_cast<int>((as_uint(ratio) + 0x007FFFFFu) >> 23)));
      const float inv_sc = ue8m0_to_f32_h(static_cast<uint8_t>(254 - e_i));
      t.sc[static_cast<size_t>(r) * 64 + blk] = static_cast<uint8_t>(e_i);
      for (int lane = 0; lane < 32; ++lane)
        codes[blk * 32 + lane] = f32_to_e2m3_h(bf2f(wrow[blk * 32 + lane]) * inv_sc);
    }
    // Exact per-lane chains over the warp's 16 blocks (blk = wid*16 + it, same order).
    for (int wid = 0; wid < 4; ++wid) {
      float lw[32], le[32];
      for (int lane = 0; lane < 32; ++lane) {
        float w2 = 0.0f, e2 = 0.0f;
        for (int it = 0; it < 16; ++it) {
          const int blk = wid * 16 + it;
          const int k = blk * 32 + lane;
          const float v = bf2f(wrow[k]);
          w2 = std::fmaf(v, v, w2);
          const float df = v - e2m3_to_f32_h(codes[k]) *
                           ue8m0_to_f32_h(t.sc[static_cast<size_t>(r) * 64 + blk]);
          e2 = std::fmaf(df, df, e2);
        }
        lw[lane] = w2;
        le[lane] = e2;
      }
      warp_sum_tree(lw);
      warp_sum_tree(le);
      sw[wid] = lw[0];
      se[wid] = le[0];
    }
    t.w_norm[r] = std::sqrt(sw[0] + sw[1] + sw[2] + sw[3]);
    t.fp6_eps[r] = std::sqrt(se[0] + se[1] + se[2] + se[3]);

    // Repack, identical to the device kernel.
    for (int tid = 0; tid < 128; ++tid) {
      const int c64 = tid >> 2;
      const int t4 = tid & 3;
      const uint8_t* p0 = &codes[c64 * 64 + t4 * 8];
      const uint8_t* p1 = &codes[c64 * 64 + 32 + t4 * 8];
      uint32_t lo0 = 0, lo1 = 0, hi = 0;
      for (int i = 0; i < 8; ++i) {
        const uint32_t a = p0[i], b = p1[i];
        lo0 |= (a & 0xFu) << (i * 4);
        lo1 |= (b & 0xFu) << (i * 4);
        hi |= ((a >> 4) & 0x3u) << (i * 2);
        hi |= ((b >> 4) & 0x3u) << (16 + i * 2);
      }
      std::memcpy(t.lo4 + (static_cast<size_t>(r) * 1024) + static_cast<size_t>(tid) * 8, &lo0, 4);
      std::memcpy(t.lo4 + (static_cast<size_t>(r) * 1024) + static_cast<size_t>(tid) * 8 + 4, &lo1, 4);
      std::memcpy(t.hi2 + (static_cast<size_t>(r) * 512) + static_cast<size_t>(tid) * 4, &hi, 4);
    }
  }
}

void lmhead_mxfp6_free_host(LmheadMxfp6& t) {
  std::free(t.lo4);
  std::free(t.hi2);
  std::free(t.sc);
  std::free(t.w_norm);
  std::free(t.fp6_eps);
  t = LmheadMxfp6{};
}

double lmhead_bound_audit_cpu(const LmheadMxfp6& t, const __nv_bfloat16* w, const float* x, int rows) {
  // One token, x[2048]. Emulates the device activation quantizer, then checks for every row that
  // |fp64( dequant(w6) . x ) - reference_logit| <= dm - the empirical bound the scan prunes with.
  uint8_t xq[kH];
  uint8_t xsc[64];
  float lane_h[8], lane_e[8];
  for (int blk = 0; blk < 64; ++blk) {
    float amax = 0.0f;
    for (int lane = 0; lane < 32; ++lane) amax = std::fmax(amax, std::fabs(x[blk * 32 + lane]));
    const float ratio = std::fmax(amax * (1.0f / 448.0f), 1e-30f);
    const int e_i = std::max(1, std::min(253, static_cast<int>((as_uint(ratio) + 0x007FFFFFu) >> 23)));
    const float sc = ue8m0_to_f32_h(static_cast<uint8_t>(e_i));
    const float inv_sc = ue8m0_to_f32_h(static_cast<uint8_t>(254 - e_i));
    xsc[blk] = static_cast<uint8_t>(e_i);
    for (int lane = 0; lane < 32; ++lane) {
      const int k = blk * 32 + lane;
      const uint8_t q8 = f32_to_e4m3_h(x[k] * inv_sc);
      xq[k] = q8;
    }
  }
  // Per-warp chains over the warp's 8 blocks (blk = wid*8 + it), device order.
  float sh[8], se[8];
  for (int wid = 0; wid < 8; ++wid) {
    float lw[32], le[32];
    for (int lane = 0; lane < 32; ++lane) {
      float h2 = 0.0f, e2 = 0.0f;
      for (int it = 0; it < 8; ++it) {
        const int blk = wid * 8 + it;
        const int k = blk * 32 + lane;
        const float xh = fp8_to_f32_h(xq[k]) * ue8m0_to_f32_h(xsc[blk]);
        const float df = x[k] - xh;
        h2 = std::fmaf(xh, xh, h2);
        e2 = std::fmaf(df, df, e2);
      }
      lw[lane] = h2;
      le[lane] = e2;
    }
    warp_sum_tree(lw);
    warp_sum_tree(le);
    sh[wid] = lw[0];
    se[wid] = le[0];
  }
  float th = 0, te = 0;
  for (int wid = 0; wid < 8; ++wid) th += sh[wid];
  for (int wid = 0; wid < 8; ++wid) te += se[wid];
  const float xhn = std::sqrt(th), xen = std::sqrt(te);

  double worst = 0.0;
  for (int r = 0; r < rows; ++r) {
    // Dequantize the planar row back to linear order (inverse of the repack).
    double dot = 0.0;
    const uint8_t* lo4 = t.lo4 + static_cast<size_t>(r) * 1024;
    const uint8_t* hi2 = t.hi2 + static_cast<size_t>(r) * 512;
    const uint8_t* scb = t.sc + static_cast<size_t>(r) * 64;
    for (int c64 = 0; c64 < kH / 64; ++c64) {
      for (int t4 = 0; t4 < 4; ++t4) {
        const int tid = c64 * 4 + t4;
        uint32_t lo0, lo1, hi;
        std::memcpy(&lo0, lo4 + static_cast<size_t>(tid) * 8, 4);
        std::memcpy(&lo1, lo4 + static_cast<size_t>(tid) * 8 + 4, 4);
        std::memcpy(&hi, hi2 + static_cast<size_t>(tid) * 4, 4);
        for (int i = 0; i < 8; ++i) {
          const uint32_t a6 = ((lo0 >> (i * 4)) & 0xFu) | (((hi >> (i * 2)) & 3u) << 4);
          const uint32_t b6 = ((lo1 >> (i * 4)) & 0xFu) | (((hi >> (16 + i * 2)) & 3u) << 4);
          const int k0 = c64 * 64 + t4 * 8 + i;
          dot += static_cast<double>(e2m3_to_f32_h(static_cast<uint8_t>(a6)) *
                                     ue8m0_to_f32_h(scb[k0 >> 5])) *
                 static_cast<double>(fp8_to_f32_h(xq[k0]) * ue8m0_to_f32_h(xsc[k0 >> 5]));
          const int k1 = k0 + 32;
          dot += static_cast<double>(e2m3_to_f32_h(static_cast<uint8_t>(b6)) *
                                     ue8m0_to_f32_h(scb[k1 >> 5])) *
                 static_cast<double>(fp8_to_f32_h(xq[k1]) * ue8m0_to_f32_h(xsc[k1 >> 5]));
        }
      }
    }
    const float ref = gemv_row_reference(w + static_cast<size_t>(r) * kH, x);
    const float dm = xhn * static_cast<double>(t.fp6_eps[r]) +
                     static_cast<double>(xen) * t.w_norm[r] +
                     (2e-3f * xhn) * t.w_norm[r] + 0.05f;
    const double ratio = std::fabs(dot - static_cast<double>(ref)) / static_cast<double>(dm);
    if (ratio > worst) worst = ratio;
  }
  return worst;
}

}  // namespace oblinfer::arch::qwen4::kernels
