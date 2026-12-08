// Prefill per-row kernels: attention input post-processing (model._qkv), relative logits, the short
// convolutions over time, message-gate pieces, taps, and the last row's logits. Arithmetic follows the PyTorch
// reference operation by operation (separately rounded products/sums where torch runs separate kernels;
// divisions by Python scalars as multiplications by the FP32 reciprocal, as torch does).
#include "kernels/prefill/common.cuh"
#include "kernels/prefill/prefill.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace oblinfer::kernels::prefill {
namespace {

constexpr int H = kHidden;
constexpr float kEps = 1e-6f;
constexpr int NWARPS = 8, GQA = kHeads / kKvHeads;
constexpr int OFF_Q = 0, OFF_REL = 6144, OFF_SINK = 6528, OFF_K = 6552, OFF_V = 7576,
              OFF_KDYN = 8600, OFF_VDYN = 8632;
static_assert(OFF_V + kKvDim == OFF_KDYN && OFF_SINK + kHeads == OFF_K);

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// model.l2_clip factor: (threshold * reciprocal(norm + 1e-6)).clamp(max=1) (torch scalar / tensor).
__device__ __forceinline__ float clip_factor(float sumsq, float threshold) {
  return fminf((1.f / (sqrtf(sumsq) + kEps)) * threshold, 1.f);
}

__device__ __forceinline__ void load_bf16x4(const uint16_t* p, float (&f)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  f[0] = bf_lo(u.x), f[1] = bf_hi(u.x), f[2] = bf_lo(u.y), f[3] = bf_hi(u.y);
}

__device__ __forceinline__ void store_bf16x4(uint16_t* p, const float (&f)[4]) {
  *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]));
}

// ---- attn_prep: one CTA (8 warps) per token

__global__ void __launch_bounds__(256) attn_prep_kernel(const AttnPrepParams p) {
  const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint16_t* row = reinterpret_cast<const uint16_t*>(p.proj) + size_t(t) * p.ld;
  const int pos = p.pos0 + t;
  // model.log_scale: 1 + 0.1 * log(clamp((p + 1) / 8192, min=1))
  const float tau = 1.f + 0.1f * logf(fmaxf(float(pos + 1) * (1.f / 8192.f), 1.f));
  const float qk_clip = 22.627416997969522f, rel_clip = 8.f;

  // q: this call's query heads (3 per KV head), 4 dims per lane
  const int q_head0 = p.head_begin * GQA, q_heads = p.head_count * GQA;
#pragma unroll 1
  for (int h = q_head0 + warp; h < q_head0 + q_heads; h += NWARPS) {
    const int d = lane * 4;
    float x[4];
    load_bf16x4(row + OFF_Q + h * kHeadDim + d, x);
    const float4 sc = *reinterpret_cast<const float4*>(p.q_scale + h * kHeadDim + d);
    x[0] *= sc.x, x[1] *= sc.y, x[2] *= sc.z, x[3] *= sc.w;
    const float f = clip_factor(warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]), qk_clip);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[j] = round_bf16(x[j] * f);
      if (p.full) x[j] = round_bf16(x[j] * tau);
    }
    store_bf16x4(reinterpret_cast<uint16_t*>(p.q) + (size_t(t) * kHeads + h) * kHeadDim + d, x);
  }
  // rel: the same heads; lanes 0-15 one dim each (16-31 duplicate)
#pragma unroll 1
  for (int h = q_head0 + warp; h < q_head0 + q_heads; h += NWARPS) {
    const int j = lane & 15;
    float x = bf2f(row[OFF_REL + h * kRel + j]) * p.r_scale[h * kRel + j];
    float ss = x * x;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    x = round_bf16(x * clip_factor(ss, rel_clip));
    if (p.full) x = round_bf16(x * tau);
    if (lane < 16) reinterpret_cast<uint16_t*>(p.rel)[(size_t(t) * kHeads + h) * kRel + j] = f2bf_bits(x);
  }
  // keys / values of this device's KV heads: warp w takes head head_begin + w; 4 channels per lane, addressed
  // compactly in the cache / conv-state rows and k_static / k_conv, and absolutely in the proj row
  if (warp >= p.head_count) return;
  const int CC = p.cache_heads * kHeadDim;
  const int c = warp * kHeadDim + lane * 4;
  const int col = (p.head_begin + warp) * kHeadDim + lane * 4;
#pragma unroll
  for (int kv = 0; kv < 2; ++kv) {
    const int off = kv == 0 ? OFF_K : OFF_V;
    const float* state = kv == 0 ? p.conv_k : p.conv_v;
    const float* wt = kv == 0 ? p.k_w : p.v_w;
    // ext[j] = conv input at t - 3 + j (BF16-rounded projections; the state before the chunk)
    float ext[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int src = t - 3 + j;
      if (src >= 0) {
        load_bf16x4(reinterpret_cast<const uint16_t*>(p.proj) + size_t(src) * p.ld + off + col, ext[j]);
      } else {
        const float4 s4 = *reinterpret_cast<const float4*>(state + (3 + src) * CC + c);
        ext[j][0] = s4.x, ext[j][1] = s4.y, ext[j][2] = s4.z, ext[j][3] = s4.w;
      }
    }
    float y[4];
    if (p.full) {  // model.dynamic_conv: w = static_w[lag] + dyn[t, head, lag]; (sum + x) / 3
      const int dyn_off = kv == 0 ? OFF_KDYN : OFF_VDYN;
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int lag = 0; lag < 4; ++lag) {
        const float dyn = bf2f(row[dyn_off + (p.head_begin + warp) * 4 + lag]);
        const float4 sw = *reinterpret_cast<const float4*>(wt + lag * CC + c);
        const float swv[4] = {sw.x, sw.y, sw.z, sw.w};
#pragma unroll
        for (int q = 0; q < 4; ++q)
          acc[q] = __fadd_rn(acc[q], __fmul_rn(__fadd_rn(swv[q], dyn), ext[3 - lag][q]));
      }
      const float inv = 1.f / 3.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) y[q] = round_bf16(__fmul_rn(__fadd_rn(acc[q], ext[3][q]), inv));
    } else {  // model.static_conv: weight [C, 4] conv1d order, (sum + x) / sqrt(5)
      const float inv = 1.f / 2.2360679774997896f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 w4 = *reinterpret_cast<const float4*>(wt + size_t(c + q) * 4);
        float acc = __fmul_rn(w4.x, ext[0][q]);
        acc = __fadd_rn(acc, __fmul_rn(w4.y, ext[1][q]));
        acc = __fadd_rn(acc, __fmul_rn(w4.z, ext[2][q]));
        acc = __fadd_rn(acc, __fmul_rn(w4.w, ext[3][q]));
        y[q] = round_bf16(__fmul_rn(__fadd_rn(acc, ext[3][q]), inv));
      }
    }
    const float ss = warp_sum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]);
    if (kv == 0) {  // keys: l2_clip(QK_CLIP), BF16
      const float f = clip_factor(ss, qk_clip);
#pragma unroll
      for (int q = 0; q < 4; ++q) y[q] = round_bf16(y[q] * f);
    } else {  // values: rms_norm without weight, BF16
      const float r = rsqrtf(ss * (1.f / kHeadDim) + kEps);
#pragma unroll
      for (int q = 0; q < 4; ++q) y[q] = round_bf16(y[q] * r);
    }
    void* dst = kv == 0 ? p.k_out : p.v_out;
    if (dst) {  // SealKV (S3c-3): null when the linear cache is replaced - the scratch store below carries the rows
    if (p.out_fp8) {  // State.full_store: saturate to +-448, E4M3 round to nearest even
      const uint32_t b = uint32_t(f2e4m3(y[0])) | (uint32_t(f2e4m3(y[1])) << 8) | (uint32_t(f2e4m3(y[2])) << 16) |
                         (uint32_t(f2e4m3(y[3])) << 24);
      *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(dst) + size_t(t) * CC + c) = b;
    } else {
      store_bf16x4(static_cast<uint16_t*>(dst) + size_t(t) * CC + c, y);
    }
    }
    if (void* dst2 = kv == 0 ? p.k_bf16 : p.v_bf16)  // SealKV scratch (S3b-b2): the BF16 truth
      store_bf16x4(static_cast<uint16_t*>(dst2) + size_t(t) * CC + c, y);
  }
}

// ---- rel_logits: BF16 MMA [T*heads, 16] x [16, 1024] -> [T*heads, 1024].
// Each CTA (8 warps) holds rel_proj[16, 1024] in registers (128 cols = 16 n8 tiles per warp) and streams
// `rpb` (token, head) rows in 16-row groups through 16 mma.m16n8k16 instructions + coalesced uint4 stores.
__global__ void __launch_bounds__(256, 2) rel_logits_kernel(const uint16_t* __restrict__ rel,
                                                            const float* __restrict__ rel_proj, int T, int head0,
                                                            int heads, int rpb, uint16_t* __restrict__ out) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, c = lane & 3;
  const int d0 = warp * 128;
  // Load this warp's 128 columns of rel_proj[16, 1024] (rounded to BF16) into B fragments once.
  unsigned bf[16][2];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int col = d0 + nt * 8 + g;
    const float r0 = __ldg(rel_proj + (2 * c) * kRelExtent + col);
    const float r1 = __ldg(rel_proj + (2 * c + 1) * kRelExtent + col);
    const float r2 = __ldg(rel_proj + (2 * c + 8) * kRelExtent + col);
    const float r3 = __ldg(rel_proj + (2 * c + 9) * kRelExtent + col);
    bf[nt][0] = pack_bf16x2(r0, r1);
    bf[nt][1] = pack_bf16x2(r2, r3);
  }

  __shared__ uint16_t a_smem[16][16];
  __shared__ uint16_t out_smem[8][16][32];  // 8 KB: 4 nt (32 cols) x 16 rows per warp for coalesced uint4 stores

  const int total = T * heads;
  const int r_begin = blockIdx.x * rpb;
  const int r_end = min(total, r_begin + rpb);
  for (int r0 = r_begin; r0 < r_end; r0 += 16) {
    const int nr = min(16, r_end - r0);
    // 32 threads load 16 rows x 16 bf16 (two uint4 per row = 32 bytes/row)
    if (tid < 32) {
      const int rr = tid >> 1, half = tid & 1;
      const int r = r0 + (rr < nr ? rr : 0);
      const int t = r / heads, h = head0 + r % heads;
      *reinterpret_cast<uint4*>(&a_smem[rr][half * 8]) =
          __ldg(reinterpret_cast<const uint4*>(rel + (size_t(t) * kHeads + h) * kRel + half * 8));
    }
    __syncthreads();
    const unsigned a[4] = {
        *reinterpret_cast<const unsigned*>(&a_smem[g][2 * c]),
        *reinterpret_cast<const unsigned*>(&a_smem[g + 8][2 * c]),
        *reinterpret_cast<const unsigned*>(&a_smem[g][2 * c + 8]),
        *reinterpret_cast<const unsigned*>(&a_smem[g + 8][2 * c + 8]),
    };
#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int nt = grp * 4 + s;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        mma_bf16(acc, a, bf[nt][0], bf[nt][1]);
        *reinterpret_cast<uint32_t*>(&out_smem[warp][g][s * 8 + 2 * c]) = pack_bf16x2(acc[0], acc[1]);
        *reinterpret_cast<uint32_t*>(&out_smem[warp][g + 8][s * 8 + 2 * c]) = pack_bf16x2(acc[2], acc[3]);
      }
      __syncwarp();
      // 32 lanes store 16 rows x 32 bf16 = 64 uint4 (2 uint4 per lane: row = lane>>2 + {0,8}, chunk = lane&3)
      const int col0 = d0 + grp * 32 + (lane & 3) * 8;
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        const int rr = (lane >> 2) + h2 * 8;
        if (rr < nr) {
          const int r = r0 + rr;
          const int t = r / heads, h = head0 + r % heads;
          *reinterpret_cast<uint4*>(out + (size_t(t) * kHeads + h) * kRelExtent + col0) =
              *reinterpret_cast<const uint4*>(&out_smem[warp][rr][(lane & 3) * 8]);
        }
      }
    }
    __syncthreads();
  }
}

// ---- static conv over time: thread = channel, CONV_ROWS consecutive rows

constexpr int CONV_ROWS = 16;

__global__ void static_conv_kernel(const uint16_t* __restrict__ x, int ld, int T, int C, const float* __restrict__ w,
                                   const float* __restrict__ state, float* __restrict__ out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int t0 = blockIdx.y * CONV_ROWS, t1 = min(T, t0 + CONV_ROWS);
  const float4 w4 = *reinterpret_cast<const float4*>(w + size_t(c) * 4);
  auto in = [&](int src) { return src >= 0 ? bf2f(x[size_t(src) * ld + c]) : state[(3 + src) * C + c]; };
  float e0 = in(t0 - 3), e1 = in(t0 - 2), e2 = in(t0 - 1);
  const float inv = 1.f / 2.2360679774997896f;
  for (int t = t0; t < t1; ++t) {
    const float e3 = bf2f(x[size_t(t) * ld + c]);
    float acc = __fmul_rn(w4.x, e0);
    acc = __fadd_rn(acc, __fmul_rn(w4.y, e1));
    acc = __fadd_rn(acc, __fmul_rn(w4.z, e2));
    acc = __fadd_rn(acc, __fmul_rn(w4.w, e3));
    out[size_t(t) * C + c] = __fmul_rn(__fadd_rn(acc, e3), inv);
    e0 = e1, e1 = e2, e2 = e3;
  }
}

__global__ void conv_state_kernel(float* __restrict__ state, const uint16_t* __restrict__ x, int ld, int T, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  for (int i = 0; i < 3; ++i) {  // in order: reads row T + i of the old state before row i is written
    const int src = T - 3 + i;
    state[i * C + c] = src >= 0 ? bf2f(x[size_t(src) * ld + c]) : state[(3 + src) * C + c];
  }
}

// ---- message gates (H / 4 threads per row, float4 each)

constexpr int ROW_T = H / 4;  // 576
constexpr int ROW_W = ROW_T / 32;

template <int N>
__device__ __forceinline__ void block_sum(float (&v)[N]) {
  __shared__ float red[ROW_W][N];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
  if (lane == 0)
#pragma unroll
    for (int i = 0; i < N; ++i) red[warp][i] = v[i];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float s = 0.f;
    for (int w = 0; w < ROW_W; ++w) s += red[w][i];
    v[i] = s;
  }
}

__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

__global__ void __launch_bounds__(ROW_T) gate_inputs_kernel(const GateRows rows, int T, uint16_t* __restrict__ gin) {
  const int t = blockIdx.x, g = blockIdx.y, c = threadIdx.x * 4;
  const float4 h = *reinterpret_cast<const float4*>(rows.h[g] + size_t(t) * H + c);
  const float4 m = *reinterpret_cast<const float4*>(rows.msg[g] + size_t(t) * H + c);
  float ss[2] = {dot4(h, h), dot4(m, m)};
  block_sum(ss);
  const float rh = rsqrtf(ss[0] * (1.f / H) + kEps), rm = rsqrtf(ss[1] * (1.f / H) + kEps);
  uint16_t* o = gin + (size_t(g) * T + t) * 2 * H;
  store_bf16x4(o + c, {h.x * rh, h.y * rh, h.z * rh, h.w * rh});
  store_bf16x4(o + H + c, {m.x * rm, m.y * rm, m.z * rm, m.w * rm});
}

__global__ void __launch_bounds__(ROW_T) gate_apply_kernel(const float* __restrict__ h, const float* __restrict__ msg,
                                                           const float* __restrict__ f, const float* __restrict__ gn,
                                                           const float* __restrict__ norm_w, uint16_t* __restrict__ out) {
  const size_t off = size_t(blockIdx.x) * H + threadIdx.x * 4;
  const float4 h4 = *reinterpret_cast<const float4*>(h + off), m4 = *reinterpret_cast<const float4*>(msg + off);
  const float4 f4 = *reinterpret_cast<const float4*>(f + off), g4 = *reinterpret_cast<const float4*>(gn + off);
  const float hv[4] = {h4.x, h4.y, h4.z, h4.w}, mv[4] = {m4.x, m4.y, m4.z, m4.w};
  const float fv[4] = {f4.x, f4.y, f4.z, f4.w}, gv[4] = {g4.x, g4.y, g4.z, g4.w};
  float y[4];
  float ss[1] = {0.f};
#pragma unroll
  for (int i = 0; i < 4; ++i) {  // (1 - forget) * hidden + gain * message
    y[i] = __fadd_rn(__fmul_rn(__fsub_rn(1.f, tanhf(fv[i])), hv[i]), __fmul_rn(tanhf(gv[i]), mv[i]));
    ss[0] += y[i] * y[i];
  }
  block_sum(ss);
  const float r = rsqrtf(ss[0] * (1.f / H) + kEps);
  const float4 w4 = *reinterpret_cast<const float4*>(norm_w + threadIdx.x * 4);
  store_bf16x4(out + off, {y[0] * r * w4.x, y[1] * r * w4.y, y[2] * r * w4.z, y[3] * r * w4.w});
}

// Fused gate_apply + rank-64 forget/gain projections (8 tokens per CTA, 8 warps x 18 channel tiles = 2304).
// Swaps A/B in mma.m16n8k16: A = 16 weight rows [16, 64] (L2-resident), B = 8 tokens of g16 [8, 64] (1 KB smem).
__global__ void __launch_bounds__(256, 2)
    gate_apply_fused_kernel(const float* __restrict__ h, const float* __restrict__ msg,
                            const uint16_t* __restrict__ g16, const uint16_t* __restrict__ forget16,
                            const uint16_t* __restrict__ gain16, const float* __restrict__ norm_w, int T,
                            uint16_t* __restrict__ out) {
  constexpr int K_RANK = 64;
  constexpr int TILES_PER_WARP = H / (8 * 16);  // 18
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int t0 = blockIdx.x * 8;

  __shared__ uint16_t gs[8][K_RANK];
  __shared__ float red[8][8];
  __shared__ uint16_t out_s[8][8][16];

  // Load g16[t0..t0+7, 0..63]: 64 uint4 loads (8 per token)
  if (tid < 64) {
    const int row = tid >> 3, ch = tid & 7;
    const int tok = min(t0 + row, T - 1);
    *reinterpret_cast<uint4*>(&gs[row][ch * 8]) =
        __ldg(reinterpret_cast<const uint4*>(g16 + size_t(tok) * K_RANK + ch * 8));
  }
  __syncthreads();

  // Load B fragments for the 8 tokens once (shared across all 18 tiles and both forget16 and gain16).
  // Lane (g, t) owns k = 8*t + {0..7} (first 32) and 32 + 8*t + {0..7} (second 32) for token g.
  unsigned bf[4][2];
  const uint4 gb0 = *reinterpret_cast<const uint4*>(&gs[g][8 * t]);
  const uint4 gb1 = *reinterpret_cast<const uint4*>(&gs[g][32 + 8 * t]);
  bf[0][0] = gb0.x; bf[0][1] = gb0.y;
  bf[1][0] = gb0.z; bf[1][1] = gb0.w;
  bf[2][0] = gb1.x; bf[2][1] = gb1.y;
  bf[3][0] = gb1.z; bf[3][1] = gb1.w;

  const int tok0 = min(t0 + 2 * t, T - 1);
  const int tok1 = min(t0 + 2 * t + 1, T - 1);

  float yv[TILES_PER_WARP][4];
  float ss0 = 0.f, ss1 = 0.f;

  auto matmul_tile = [&](const uint16_t* w, int c0, float (&acc)[4]) {
    acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(w + size_t(c0 + g) * K_RANK + 8 * t));
    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(w + size_t(c0 + g) * K_RANK + 32 + 8 * t));
    const uint4 r2 = __ldg(reinterpret_cast<const uint4*>(w + size_t(c0 + g + 8) * K_RANK + 8 * t));
    const uint4 r3 = __ldg(reinterpret_cast<const uint4*>(w + size_t(c0 + g + 8) * K_RANK + 32 + 8 * t));
    const unsigned a0[4] = {r0.x, r2.x, r0.y, r2.y};
    const unsigned a1[4] = {r0.z, r2.z, r0.w, r2.w};
    const unsigned a2[4] = {r1.x, r3.x, r1.y, r3.y};
    const unsigned a3[4] = {r1.z, r3.z, r1.w, r3.w};
    mma_bf16(acc, a0, bf[0][0], bf[0][1]);
    mma_bf16(acc, a1, bf[1][0], bf[1][1]);
    mma_bf16(acc, a2, bf[2][0], bf[2][1]);
    mma_bf16(acc, a3, bf[3][0], bf[3][1]);
  };

#pragma unroll 1
  for (int step = 0; step < TILES_PER_WARP; ++step) {
    const int c0 = (step * 8 + warp) * 16;
    float fv[4], gv[4];
    matmul_tile(forget16, c0, fv);
    matmul_tile(gain16, c0, gv);
    const float h0 = h[size_t(tok0) * H + c0 + g];
    const float h1 = h[size_t(tok1) * H + c0 + g];
    const float h2 = h[size_t(tok0) * H + c0 + g + 8];
    const float h3 = h[size_t(tok1) * H + c0 + g + 8];
    const float m0 = msg[size_t(tok0) * H + c0 + g];
    const float m1 = msg[size_t(tok1) * H + c0 + g];
    const float m2 = msg[size_t(tok0) * H + c0 + g + 8];
    const float m3 = msg[size_t(tok1) * H + c0 + g + 8];
    yv[step][0] = __fadd_rn(__fmul_rn(__fsub_rn(1.f, tanhf(fv[0])), h0), __fmul_rn(tanhf(gv[0]), m0));
    yv[step][1] = __fadd_rn(__fmul_rn(__fsub_rn(1.f, tanhf(fv[1])), h1), __fmul_rn(tanhf(gv[1]), m1));
    yv[step][2] = __fadd_rn(__fmul_rn(__fsub_rn(1.f, tanhf(fv[2])), h2), __fmul_rn(tanhf(gv[2]), m2));
    yv[step][3] = __fadd_rn(__fmul_rn(__fsub_rn(1.f, tanhf(fv[3])), h3), __fmul_rn(tanhf(gv[3]), m3));
    ss0 += yv[step][0] * yv[step][0] + yv[step][2] * yv[step][2];
    ss1 += yv[step][1] * yv[step][1] + yv[step][3] * yv[step][3];
  }

  // Reduce ss0/ss1 across g = 0..7 (same t -> lanes differing by 4, 8, 16)
  ss0 += __shfl_xor_sync(0xffffffffu, ss0, 16);
  ss0 += __shfl_xor_sync(0xffffffffu, ss0, 8);
  ss0 += __shfl_xor_sync(0xffffffffu, ss0, 4);
  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 16);
  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 8);
  ss1 += __shfl_xor_sync(0xffffffffu, ss1, 4);
  if (g == 0) {
    red[warp][2 * t] = ss0;
    red[warp][2 * t + 1] = ss1;
  }
  __syncthreads();
  float tot0 = 0.f, tot1 = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    tot0 += red[w][2 * t];
    tot1 += red[w][2 * t + 1];
  }
  const float r0 = rsqrtf(tot0 * (1.f / H) + kEps);
  const float r1 = rsqrtf(tot1 * (1.f / H) + kEps);

#pragma unroll 1
  for (int step = 0; step < TILES_PER_WARP; ++step) {
    const int c0 = (step * 8 + warp) * 16;
    const float nw0 = __ldg(norm_w + c0 + g);
    const float nw1 = __ldg(norm_w + c0 + g + 8);
    out_s[warp][2 * t][g] = f2bf_bits(yv[step][0] * r0 * nw0);
    out_s[warp][2 * t + 1][g] = f2bf_bits(yv[step][1] * r1 * nw0);
    out_s[warp][2 * t][g + 8] = f2bf_bits(yv[step][2] * r0 * nw1);
    out_s[warp][2 * t + 1][g + 8] = f2bf_bits(yv[step][3] * r1 * nw1);
    __syncwarp();
    // 32 lanes write 8 tokens x 16 bf16 = 32 uint2 (4 lanes per token = 32 contiguous bytes)
    const int row = lane >> 2, ch = (lane & 3) * 4;
    if (t0 + row < T) {
      *reinterpret_cast<uint2*>(out + size_t(t0 + row) * H + c0 + ch) =
          *reinterpret_cast<const uint2*>(&out_s[warp][row][ch]);
    }
    __syncwarp();
  }
}

// ---- misc

__global__ void widen_kernel(const int32_t* __restrict__ in, int T, int64_t* __restrict__ out, int32_t negative_as) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < T) out[i] = in[i] < 0 ? negative_as : in[i];
}

__global__ void __launch_bounds__(ROW_T) put_rows_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst) {
  const size_t off = size_t(blockIdx.x) * H + threadIdx.x * 4;
  const uint16_t* s = src + off;
  *reinterpret_cast<float4*>(dst + off) = make_float4(bf2f(s[0]), bf2f(s[1]), bf2f(s[2]), bf2f(s[3]));
}

__global__ void __launch_bounds__(ROW_T) tap_kernel(const float* __restrict__ x, uint16_t* __restrict__ out,
                                                    int64_t stride) {
  const int t = blockIdx.x, c = threadIdx.x * 4;
  const float4 v = *reinterpret_cast<const float4*>(x + size_t(t) * H + c);
  store_bf16x4(out + size_t(t) * stride + c, {v.x, v.y, v.z, v.w});
}

// Warp per vocabulary row: dot in FP32 of bf16(w) (or bf16(fp8 * scale)) with x, BF16-rounded, softcapped.
template <bool FP8>
__global__ void __launch_bounds__(256) head_kernel(const uint16_t* __restrict__ x, const void* __restrict__ w,
                                                   const float* __restrict__ scale, int V, float* __restrict__ out) {
  __shared__ float xs[H];
  for (int i = threadIdx.x; i < H; i += blockDim.x) xs[i] = bf2f(x[i]);
  __syncthreads();
  const int v = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (v >= V) return;
  float acc = 0.f;
  if constexpr (FP8) {
    const uint8_t* row = static_cast<const uint8_t*>(w) + size_t(v) * H;
    const float s = scale[v];
    for (int k = lane * 8; k < H; k += 256) {
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(row + k));
      const uint32_t ws[2] = {u.x, u.y};
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float2 a = e4m3x2_to_float2(ws[q] & 0xffff), b = e4m3x2_to_float2(ws[q] >> 16);
        acc = fmaf(round_bf16(a.x * s), xs[k + 4 * q], acc);
        acc = fmaf(round_bf16(a.y * s), xs[k + 4 * q + 1], acc);
        acc = fmaf(round_bf16(b.x * s), xs[k + 4 * q + 2], acc);
        acc = fmaf(round_bf16(b.y * s), xs[k + 4 * q + 3], acc);
      }
    }
  } else {
    const uint16_t* row = static_cast<const uint16_t*>(w) + size_t(v) * H;
    for (int k = lane * 8; k < H; k += 256) {
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(row + k));
      const uint32_t ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        acc = fmaf(bf_lo(ws[q]), xs[k + 2 * q], acc);
        acc = fmaf(bf_hi(ws[q]), xs[k + 2 * q + 1], acc);
      }
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) out[v] = tanhf(round_bf16(acc) * (1.f / 30.f)) * 30.f;
}

// Per-row dynamic BF16 -> FP8 E4M3 quantization: one CTA (256 threads) per row, uint4 (8 bf16) per step.
__global__ void __launch_bounds__(256) quant_fp8_rows_kernel(const uint16_t* __restrict__ x, int K,
                                                             uint8_t* __restrict__ xq, float* __restrict__ xscale) {
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint16_t* row = x + size_t(m) * K;
  float amax = 0.f;
  for (int k = tid * 8; k < K; k += 256 * 8) {
    const uint4 u = *reinterpret_cast<const uint4*>(row + k);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      amax = fmaxf(amax, fabsf(bf_lo(w[i])));
      amax = fmaxf(amax, fabsf(bf_hi(w[i])));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  __shared__ float sm[8];
  if (lane == 0) sm[warp] = amax;
  __syncthreads();
  if (warp == 0) {
    amax = lane < 8 ? sm[lane] : 0.f;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) {
      sm[0] = amax > 0.f ? amax * (1.f / 448.f) : 1.f;
      sm[1] = amax > 0.f ? 448.f / amax : 0.f;
      xscale[m] = sm[0];
    }
  }
  __syncthreads();
  const float inv = sm[1];
  uint8_t* dst = xq + size_t(m) * K;
  for (int k = tid * 8; k < K; k += 256 * 8) {
    const uint4 u = *reinterpret_cast<const uint4*>(row + k);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    uint2 q;
    q.x = uint32_t(f2e4m3(bf_lo(w[0]) * inv)) | (uint32_t(f2e4m3(bf_hi(w[0]) * inv)) << 8) |
          (uint32_t(f2e4m3(bf_lo(w[1]) * inv)) << 16) | (uint32_t(f2e4m3(bf_hi(w[1]) * inv)) << 24);
    q.y = uint32_t(f2e4m3(bf_lo(w[2]) * inv)) | (uint32_t(f2e4m3(bf_hi(w[2]) * inv)) << 8) |
          (uint32_t(f2e4m3(bf_lo(w[3]) * inv)) << 16) | (uint32_t(f2e4m3(bf_hi(w[3]) * inv)) << 24);
    *reinterpret_cast<uint2*>(dst + k) = q;
  }
}

// In-place post-scale of FP8 GEMM BF16 output: C[m, n] = bf16(C[m, n] * row_scale[m] * col_scale[n]).
__global__ void __launch_bounds__(256) scale_bf16_rows_cols_kernel(uint16_t* __restrict__ C, int ldc,
                                                                   const float* __restrict__ rs,
                                                                   const float* __restrict__ cs, int M, int N) {
  const int m = blockIdx.y;
  const int n = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (m >= M || n >= N) return;
  const float r = __ldg(rs + m);
  uint16_t* p = C + size_t(m) * ldc + n;
  if (n + 4 <= N) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float4 s = *reinterpret_cast<const float4*>(cs + n);
    *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(bf_lo(u.x) * (r * s.x), bf_hi(u.x) * (r * s.y)),
                                              pack_bf16x2(bf_lo(u.y) * (r * s.z), bf_hi(u.y) * (r * s.w)));
  } else {
    for (int j = 0; j < 4 && n + j < N; ++j) p[j] = f2bf_bits(bf2f(p[j]) * (r * __ldg(cs + n + j)));
  }
}

}  // namespace

void attn_prep(const AttnPrepParams& p, cudaStream_t stream) {
  if (p.T <= 0 || !p.proj || !p.q || !p.rel || (!p.k_out && !p.k_bf16) || (!p.v_out && !p.v_bf16) || !p.conv_k ||
      !p.conv_v)
    throw std::invalid_argument("attn_prep: missing argument");  // seal (S3c-3): k_bf16 alone is enough
  if (p.head_begin < 0 || p.head_count < 1 || p.head_begin + p.head_count > kKvHeads ||
      p.cache_heads < p.head_count)
    throw std::invalid_argument("attn_prep: KV-head range outside the 8 or wider than its cache shard");
  attn_prep_kernel<<<p.T, 256, 0, stream>>>(p);
}

void rel_logits(const __nv_bfloat16* rel, const float* rel_proj, int T, __nv_bfloat16* out, cudaStream_t stream,
                int head0, int heads) {
  if (heads < 1 || head0 < 0 || head0 + heads > kHeads) throw std::invalid_argument("rel_logits: head range");
  const int total = T * heads;
  const int rpb = total >= 4096 ? 128 : (total >= 512 ? 32 : 16);
  rel_logits_kernel<<<(total + rpb - 1) / rpb, 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(rel), rel_proj, T, head0, heads, rpb, reinterpret_cast<uint16_t*>(out));
}

void static_conv(const __nv_bfloat16* x, int ld, int T, int C, const float* w, const float* state, float* out,
                 cudaStream_t stream) {
  const dim3 grid((C + 127) / 128, (T + CONV_ROWS - 1) / CONV_ROWS);
  static_conv_kernel<<<grid, 128, 0, stream>>>(reinterpret_cast<const uint16_t*>(x), ld, T, C, w, state, out);
}

void conv_state_update(float* state, const __nv_bfloat16* x, int ld, int T, int C, cudaStream_t stream) {
  conv_state_kernel<<<(C + 127) / 128, 128, 0, stream>>>(state, reinterpret_cast<const uint16_t*>(x), ld, T, C);
}

void gate_inputs(const GateRows& rows, int G, int T, __nv_bfloat16* gin, cudaStream_t stream) {
  gate_inputs_kernel<<<dim3(T, G), ROW_T, 0, stream>>>(rows, T, reinterpret_cast<uint16_t*>(gin));
}

void gate_apply(const float* h, const float* msg, const float* f, const float* g, const float* norm_w, int T,
                __nv_bfloat16* out, cudaStream_t stream) {
  gate_apply_kernel<<<T, ROW_T, 0, stream>>>(h, msg, f, g, norm_w, reinterpret_cast<uint16_t*>(out));
}

void gate_apply_fused(const float* h, const float* msg, const __nv_bfloat16* g16, const __nv_bfloat16* forget16,
                      const __nv_bfloat16* gain16, const float* norm_w, int T, __nv_bfloat16* out,
                      cudaStream_t stream) {
  gate_apply_fused_kernel<<<(T + 7) / 8, 256, 0, stream>>>(
      h, msg, reinterpret_cast<const uint16_t*>(g16), reinterpret_cast<const uint16_t*>(forget16),
      reinterpret_cast<const uint16_t*>(gain16), norm_w, T, reinterpret_cast<uint16_t*>(out));
}

void widen_ids(const int32_t* in, int T, int64_t* out, int32_t negative_as, cudaStream_t stream) {
  widen_kernel<<<(T + 255) / 256, 256, 0, stream>>>(in, T, out, negative_as);
}

void put_rows(const __nv_bfloat16* src, int count, float* dst, cudaStream_t stream) {
  if (count > 0) put_rows_kernel<<<count, ROW_T, 0, stream>>>(reinterpret_cast<const uint16_t*>(src), dst);
}

void store_tap(const float* x, int T, __nv_bfloat16* out, int64_t out_stride, cudaStream_t stream) {
  tap_kernel<<<T, ROW_T, 0, stream>>>(x, reinterpret_cast<uint16_t*>(out), out_stride);
}

void head_logits(const __nv_bfloat16* x, const void* w, const float* scale, int V, float* out, cudaStream_t stream) {
  const auto* xs = reinterpret_cast<const uint16_t*>(x);
  if (scale) head_kernel<true><<<(V + 7) / 8, 256, 0, stream>>>(xs, w, scale, V, out);
  else head_kernel<false><<<(V + 7) / 8, 256, 0, stream>>>(xs, w, scale, V, out);
}

void quant_fp8_rows(const __nv_bfloat16* x, int M, int K, void* xq, float* xscale, cudaStream_t stream) {
  if (K % 8 != 0) throw std::invalid_argument("quant_fp8_rows: K must be a multiple of 8");
  quant_fp8_rows_kernel<<<M, 256, 0, stream>>>(reinterpret_cast<const uint16_t*>(x), K, static_cast<uint8_t*>(xq),
                                               xscale);
}

void scale_bf16_rows_cols(__nv_bfloat16* C, int ldc, const float* row_scale, const float* col_scale, int M, int N,
                          cudaStream_t stream) {
  const dim3 grid(((N + 3) / 4 + 255) / 256, M);
  scale_bf16_rows_cols_kernel<<<grid, 256, 0, stream>>>(reinterpret_cast<uint16_t*>(C), ldc, row_scale, col_scale, M,
                                                        N);
}

}  // namespace oblinfer::kernels::prefill
