// Host mirrors for the exact-argmax lm_head (lmhead_jmeans.cu): the reference-order logits
// (the exactness contract), a bit-exact transcription of the MXFP6 build kernel, and the bound audit.
// Independent of the device code on purpose - these are what the ctest compares the pipeline against.
#include "kernels/lmhead/lmhead_jmeans.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstring>
#include <cstdlib>

namespace oblinfer::kernels::lmhead {
namespace {

constexpr int kH = 2048;   // the DEFAULT width; exported mirrors shadow it with the runtime hidden
constexpr int kMaxH = 2560;  // host-array bound (kJmMaxHidden in the device file)

float bf2f(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

// dense::gemv_bf16 arithmetic, single-threaded: lane c=0..31 stride chains, then the shfl_down
// tree v[l] += v[l+16]; v[l] += v[l+8]; ... - character-for-character the kernel's order. The
// device contracts acc += a*b to FFMA (nvcc fmad is on), so the host chain spells fmaf explicitly
// and is contraction-flag independent.
float gemv_row_reference(const __nv_bfloat16* wrow, const float* x, int hidden) {
  float lane[32];
  for (int l = 0; l < 32; ++l) {
    float acc = 0.0f;
    for (int c = l; c < hidden; c += 32) acc = std::fmaf(bf2f(wrow[c]), x[c], acc);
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

void lmhead_reference_argmax_cpu(const __nv_bfloat16* w, const float* x, int B, int rows, int* out_ids,
                                 int hidden) {
  for (int b = 0; b < B; ++b) {
    const float* xb = x + static_cast<size_t>(b) * hidden;
    float best = -1e30f;
    int best_i = 0;
    for (int r = 0; r < rows; ++r) {
      const float v = gemv_row_reference(w + static_cast<size_t>(r) * hidden, xb, hidden);
      if (v > best || (v == best && r < best_i)) {
        best = v;
        best_i = r;
      }
    }
    out_ids[b] = best_i;
  }
}

void lmhead_mxfp6_build_cpu(LmheadMxfp6& t, const __nv_bfloat16* w, int rows, int hidden) {
  const int kH = hidden;  // shadow: every width site below reads the runtime value
  const int nblk32 = kH / 32, per_warp4 = kH / 128, repack_threads = kH / 32;
  t.rows = rows;
  t.hidden = hidden;
  t.lo4 = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(rows) * (kH / 2)));
  t.hi2 = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(rows) * (kH / 4)));
  t.sc = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(rows) * nblk32));
  t.w_norm = static_cast<float*>(std::malloc(static_cast<size_t>(rows) * 4));
  t.fp6_eps = static_cast<float*>(std::malloc(static_cast<size_t>(rows) * 4));
  for (int r = 0; r < rows; ++r) {
    const __nv_bfloat16* wrow = w + static_cast<size_t>(r) * kH;
    uint8_t codes[kMaxH];
    float sw[4] = {0, 0, 0, 0}, se[4] = {0, 0, 0, 0};
    for (int blk = 0; blk < nblk32; ++blk) {
      float a0 = 0.0f;
      for (int lane = 0; lane < 32; ++lane) a0 = std::fmax(a0, std::fabs(bf2f(wrow[blk * 32 + lane])));
      const float ratio = std::fmax(a0 * (1.0f / 7.5f), 1e-30f);
      const int e_i = std::max(1, std::min(253, static_cast<int>((as_uint(ratio) + 0x007FFFFFu) >> 23)));
      const float inv_sc = ue8m0_to_f32_h(static_cast<uint8_t>(254 - e_i));
      t.sc[static_cast<size_t>(r) * nblk32 + blk] = static_cast<uint8_t>(e_i);
      for (int lane = 0; lane < 32; ++lane)
        codes[blk * 32 + lane] = f32_to_e2m3_h(bf2f(wrow[blk * 32 + lane]) * inv_sc);
    }
    // Exact per-lane chains over the warp's blocks (blk = wid*per_warp4 + it, device order).
    for (int wid = 0; wid < 4; ++wid) {
      float lw[32], le[32];
      for (int lane = 0; lane < 32; ++lane) {
        float w2 = 0.0f, e2 = 0.0f;
        for (int it = 0; it < per_warp4; ++it) {
          const int blk = wid * per_warp4 + it;
          const int k = blk * 32 + lane;
          const float v = bf2f(wrow[k]);
          w2 = std::fmaf(v, v, w2);
          const float df = v - e2m3_to_f32_h(codes[k]) *
                           ue8m0_to_f32_h(t.sc[static_cast<size_t>(r) * nblk32 + blk]);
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

    // Repack (v2 layout, mirrors k_mxfp6_quant_bounds): kH/128 chunks of 128, four threads per
    // chunk, four 8-element windows at chunk offsets +0/+32/+64/+96 -> uint4 lo nibbles + uint2
    // hi pairs.
    for (int tid = 0; tid < repack_threads; ++tid) {
      const int c128 = tid >> 2;
      const int t4 = tid & 3;
      uint32_t lo[4] = {0, 0, 0, 0}, hi01 = 0, hi23 = 0;
      for (int slot = 0; slot < 4; ++slot) {
        const uint8_t* p = &codes[c128 * 128 + slot * 32 + t4 * 8];
        uint32_t lo_out = 0, hi_bits = 0;
        for (int i = 0; i < 8; ++i) {
          const uint32_t a = p[i];
          lo_out |= (a & 0xFu) << (i * 4);
          hi_bits |= ((a >> 4) & 0x3u) << (i * 2);
        }
        lo[slot] = lo_out;
        if (slot == 0) hi01 |= hi_bits << 0;
        if (slot == 1) hi01 |= hi_bits << 16;
        if (slot == 2) hi23 |= hi_bits << 0;
        if (slot == 3) hi23 |= hi_bits << 16;
      }
      std::memcpy(t.lo4 + (static_cast<size_t>(r) * (kH / 2)) + static_cast<size_t>(tid) * 16, lo, 16);
      const uint32_t hiws[2] = {hi01, hi23};
      std::memcpy(t.hi2 + (static_cast<size_t>(r) * (kH / 4)) + static_cast<size_t>(tid) * 8, hiws, 8);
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

// Preseed activation-quantizer mirror (block-32 amax -> UE8M0 -> e4m3), byte-exact contract for the
// ctest; norms follow the device warp-tree order.
void lmhead_quant_act_cpu(const float* x, uint8_t* x_fp8, uint8_t* x_sc, float* x_hat_norm,
                          float* x_err_norm, int hidden) {
  const int per_warp8 = hidden / 256;  // 8 at 2048; device order blk = wid*per_warp8 + it
  float sh[8], se[8];
  for (int wid = 0; wid < 8; ++wid) {
    float h2[32] = {0}, e2[32] = {0};
    for (int it = 0; it < per_warp8; ++it) {
      const int blk = wid * per_warp8 + it;
      float amax = 0.0f;
      for (int lane = 0; lane < 32; ++lane) amax = std::fmax(amax, std::fabs(x[blk * 32 + lane]));
      const float ratio = std::fmax(amax * (1.0f / 448.0f), 1e-30f);
      const int e_i = std::max(1, std::min(253, static_cast<int>((as_uint(ratio) + 0x007FFFFFu) >> 23)));
      const float sc = ue8m0_to_f32_h(static_cast<uint8_t>(e_i));
      const float inv_sc = ue8m0_to_f32_h(static_cast<uint8_t>(254 - e_i));
      if (x_sc) x_sc[blk] = static_cast<uint8_t>(e_i);
      for (int lane = 0; lane < 32; ++lane) {
        const int k = blk * 32 + lane;
        const uint8_t q8 = f32_to_e4m3_h(x[k] * inv_sc);
        if (x_fp8) x_fp8[k] = q8;
        const float xh = fp8_to_f32_h(q8) * sc;
        const float df = x[k] - xh;
        h2[lane] = std::fmaf(xh, xh, h2[lane]);
        e2[lane] = std::fmaf(df, df, e2[lane]);
      }
    }
    warp_sum_tree(h2);
    warp_sum_tree(e2);
    sh[wid] = h2[0];
    se[wid] = e2[0];
  }
  float th = 0, te = 0;
  for (int w = 0; w < 8; ++w) th += sh[w];
  for (int w = 0; w < 8; ++w) te += se[w];
  if (x_hat_norm) *x_hat_norm = std::sqrt(th);
  if (x_err_norm) *x_err_norm = std::sqrt(te);
}

// Ideal dequant dot for one row from the HOST-mirror table: sum_k deq(W6[r,k])*deq(x̂[k]) in fp64.
float ordered_int_to_float_cpu(int i) {
  const int f = (i >= 0) ? i : (i ^ 0x7FFFFFFF);
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}
double gemv_row_reference_cpu(const __nv_bfloat16* wrow, const float* x, int hidden) {
  return double(gemv_row_reference(wrow, x, hidden));
}
double lmhead_ideal_dot_cpu(const LmheadMxfp6& t, int row, const uint8_t* x_fp8, const uint8_t* x_sc) {
  const int kH = t.hidden;
  const uint8_t* lo4 = t.lo4 + static_cast<size_t>(row) * (kH / 2);
  const uint8_t* hi2 = t.hi2 + static_cast<size_t>(row) * (kH / 4);
  const uint8_t* scb = t.sc + static_cast<size_t>(row) * (kH / 32);
  double dot = 0.0;
  for (int e = 0; e < kH; ++e) {
    const int c128 = e >> 7, slot = (e >> 5) & 3, t4 = (e >> 3) & 3, i = e & 7;
    const int tid = c128 * 4 + t4;
    uint32_t lo_word, hi_word;
    std::memcpy(&lo_word, lo4 + static_cast<size_t>(tid) * 16 + slot * 4, 4);
    std::memcpy(&hi_word, hi2 + static_cast<size_t>(tid) * 8 + (slot < 2 ? 0 : 4), 4);
    const int bit_base = (slot & 1) ? 16 : 0;
    const uint32_t a6 = ((lo_word >> (i * 4)) & 0xFu) | (((hi_word >> (bit_base + i * 2)) & 3u) << 4);
    const int xblk = e >> 5;
    const double w6 = static_cast<double>(e2m3_to_f32_h(static_cast<uint8_t>(a6))) *
                      static_cast<double>(ue8m0_to_f32_h(scb[xblk]));
    const double x8 = static_cast<double>(fp8_to_f32_h(x_fp8[e])) *
                      static_cast<double>(ue8m0_to_f32_h(x_sc[xblk]));
    dot += w6 * x8;
  }
  return dot;
}

double lmhead_bound_audit_cpu(const LmheadMxfp6& t, const __nv_bfloat16* w, const float* x, int rows) {
  // One token, x[hidden]. Emulates the device activation quantizer, then checks for every row that
  // |fp64( dequant(w6) . x ) - reference_logit| <= dm - the empirical bound the scan prunes with.
  const int kH = t.hidden;
  const int nblk32 = kH / 32;
  uint8_t xq[kMaxH];
  uint8_t xsc[kMaxH / 32];
  float lane_h[8], lane_e[8];
  for (int blk = 0; blk < nblk32; ++blk) {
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
  // Per-warp chains over the warp's blocks (blk = wid*(nblk32/8) + it), device order.
  float sh[8], se[8];
  const int per_warp8 = nblk32 / 8;
  for (int wid = 0; wid < 8; ++wid) {
    float lw[32], le[32];
    for (int lane = 0; lane < 32; ++lane) {
      float h2 = 0.0f, e2 = 0.0f;
      for (int it = 0; it < per_warp8; ++it) {
        const int blk = wid * per_warp8 + it;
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
    // Dequantize the v2-planar row back to linear order (inverse of the c128 repack).
    double dot = 0.0;
    const uint8_t* lo4 = t.lo4 + static_cast<size_t>(r) * (kH / 2);
    const uint8_t* hi2 = t.hi2 + static_cast<size_t>(r) * (kH / 4);
    const uint8_t* scb = t.sc + static_cast<size_t>(r) * nblk32;
    for (int e = 0; e < kH; ++e) {
      const int c128 = e >> 7;                        // 128-elem chunk
      const int slot = (e >> 5) & 3;                  // 32-elem block window (+0/32/64/96)
      const int t4 = (e >> 3) & 3;                    // 8-elem thread window
      const int i = e & 7;
      const int tid = c128 * 4 + t4;
      uint32_t lo_word;
      std::memcpy(&lo_word, lo4 + static_cast<size_t>(tid) * 16 + slot * 4, 4);
      uint32_t hi_word;
      std::memcpy(&hi_word, hi2 + static_cast<size_t>(tid) * 8 + (slot < 2 ? 0 : 4), 4);
      const int bit_base = (slot & 1) ? 16 : 0;
      const uint32_t a6 = ((lo_word >> (i * 4)) & 0xFu) |
                          (((hi_word >> (bit_base + i * 2)) & 3u) << 4);
      dot += static_cast<double>(e2m3_to_f32_h(static_cast<uint8_t>(a6)) *
                                 ue8m0_to_f32_h(scb[e >> 5])) *
             static_cast<double>(fp8_to_f32_h(xq[e]) * ue8m0_to_f32_h(xsc[e >> 5]));
    }
    const float ref = gemv_row_reference(w + static_cast<size_t>(r) * kH, x, kH);
    const float dm = xhn * static_cast<double>(t.fp6_eps[r]) +
                     static_cast<double>(xen) * t.w_norm[r] +
                     (2e-3f * xhn) * t.w_norm[r] + 0.05f;
    const double ratio = std::fabs(dot - static_cast<double>(ref)) / static_cast<double>(dm);
    if (ratio > worst) worst = ratio;
  }
  return worst;
}

}  // namespace oblinfer::kernels::lmhead
