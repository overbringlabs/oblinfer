// Elementwise kernels of the shared Qwen3.5 vision tower; see kernels.h for the contracts, the token
// order and the verified differences from the Inkling tower.
#include "vision/qwen3vl/kernels.h"

#include <cmath>

namespace oblinfer::vision::qwen3vl {

namespace {

constexpr int ROW_T = 288;          // threads of a row kernel: exactly HIDDEN / 4 float4 columns
constexpr int ELEM_T = 256;         // threads of an elementwise kernel
constexpr int PAIRS = HEAD_DIM / 2;  // 36 rotary pairs per head

__device__ __forceinline__ std::uint16_t bf16_bits(float v) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float bf16_f32(std::uint16_t v) { return __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&v)); }

// Sum over the block's ROW_T threads (9 warps); every thread gets the total.
__device__ __forceinline__ float block_sum(float v, float* smem) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < ROW_T / 32; ++w) total += smem[w];
  __syncthreads();
  return total;
}

// Row and column (0-based, in patches) of patch p of an image cols tiles wide (merge-block order).
__device__ __forceinline__ void patch_position(int p, int cols, int& row, int& col) {
  const int tile = p >> 2, in = p & 3;
  row = (tile / cols) * 2 + (in >> 1);
  col = (tile % cols) * 2 + (in & 1);
}

__global__ void patchify_kernel(const std::uint8_t* __restrict__ rgb, int height, int width, int cols, int patches,
                                std::uint16_t* __restrict__ out, std::int64_t total) {
  const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int p = int(i / PATCH_DIM), e = int(i % PATCH_DIM);
  if (p >= patches) {
    out[i] = 0;
    return;
  }
  // e = ((c * 2 + t) * PATCH + py) * PATCH + px: the Conv3d operand order (C, T, P, P) of the file.
  const int ct = e / (PATCH * PATCH);             // c * 2 + t
  const int chan = ct >> 1;                       // c (t is a duplicated frame of a static image)
  const int q = e % (PATCH * PATCH);              // py * PATCH + px within the (c, t) plane
  const int py = q / PATCH, px = q % PATCH;
  int prow, pcol;
  patch_position(p, cols, prow, pcol);
  const int y = prow * PATCH + py, x = pcol * PATCH + px;
  const float v = float(rgb[(std::size_t(y) * width + x) * 3 + chan]);  // multiples of 32: in range
  out[i] = bf16_bits(__fdiv_rn(__fsub_rn(v, 127.5f), 127.5f));
}

// One axis of the bilinear resampling of the 48-entry table to `size` positions with
// align_corners = true: src = index * 47 / (size - 1) (the closed form of linspace(0, 47, size)[index],
// FP32 like the reference's float32 tensor math), taps floor/floor+1 clamped to [0, 47].
__device__ __forceinline__ void axis_taps(int index, int size, int& t0, int& t1, float& w1) {
  const float src = size > 1 ? __fdiv_rn(__fmul_rn(float(index), 47.0f), float(size - 1)) : 0.0f;
  const float low = floorf(src);
  w1 = __fsub_rn(src, low);
  const int l = int(low);
  t0 = min(max(l, 0), POS_GRID - 1);
  t1 = min(max(l + 1, 0), POS_GRID - 1);
}

__global__ void __launch_bounds__(ROW_T) embed_kernel(const float* __restrict__ patches,
                                                     const std::uint16_t* __restrict__ pos_table, int rows, int cols,
                                                     float* __restrict__ h) {
  const int token = blockIdx.x, c = threadIdx.x * 4;
  const int S = 4 * rows * cols;
  float4* out = reinterpret_cast<float4*>(h + std::size_t(token) * HIDDEN + c);
  if (token >= S) {
    *out = make_float4(0.f, 0.f, 0.f, 0.f);
    return;
  }
  int prow, pcol;
  patch_position(token, cols, prow, pcol);
  int r0, r1, c0, c1;
  float wr, wc;
  axis_taps(prow, rows * 2, r0, r1, wr);
  axis_taps(pcol, cols * 2, c0, c1, wc);
  const float w00 = __fmul_rn(1.f - wr, 1.f - wc), w01 = __fmul_rn(1.f - wr, wc);
  const float w10 = __fmul_rn(wr, 1.f - wc), w11 = __fmul_rn(wr, wc);
  // The table is bf16 [2304, 1152]; widen per tap (the reference gathers bf16 rows and blends in float).
  auto entry = [&](int r, int cc, float4& dst) {
    const std::uint16_t* p = pos_table + (std::size_t(r) * POS_GRID + cc) * HIDDEN + c;
    dst = make_float4(bf16_f32(p[0]), bf16_f32(p[1]), bf16_f32(p[2]), bf16_f32(p[3]));
  };
  float4 a, b, d, e;
  entry(r0, c0, a);
  entry(r0, c1, b);
  entry(r1, c0, d);
  entry(r1, c1, e);
  const float4 x = *reinterpret_cast<const float4*>(patches + std::size_t(token) * HIDDEN + c);
  auto blend = [&](float xa, float pa, float pb, float pd, float pe) {
    return xa + (((pa * w00 + pb * w01) + pd * w10) + pe * w11);
  };
  *out = make_float4(blend(x.x, a.x, b.x, d.x, e.x), blend(x.y, a.y, b.y, d.y, e.y), blend(x.z, a.z, b.z, d.z, e.z),
                     blend(x.w, a.w, b.w, d.w, e.w));
}

__global__ void __launch_bounds__(ROW_T) layernorm_kernel(const float* x, const float* __restrict__ w,
                                                          const float* __restrict__ b, void* out, bool out_fp32) {
  __shared__ float smem[ROW_T / 32];
  const int c = threadIdx.x * 4;
  const std::size_t off = std::size_t(blockIdx.x) * HIDDEN + c;
  const float4 v = *reinterpret_cast<const float4*>(x + off);
  const float mean = block_sum((v.x + v.y) + (v.z + v.w), smem) * (1.f / HIDDEN);
  const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
  const float var = block_sum((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3), smem) * (1.f / HIDDEN);
  const float r = 1.f / sqrtf(var + LN_EPS);
  const float4 w4 = *reinterpret_cast<const float4*>(w + c), b4 = *reinterpret_cast<const float4*>(b + c);
  const float y0 = d0 * r * w4.x + b4.x, y1 = d1 * r * w4.y + b4.y, y2 = d2 * r * w4.z + b4.z, y3 = d3 * r * w4.w + b4.w;
  if (out_fp32) {
    *reinterpret_cast<float4*>(static_cast<float*>(out) + off) = make_float4(y0, y1, y2, y3);
  } else {
    std::uint16_t* o = static_cast<std::uint16_t*>(out) + off;
    o[0] = bf16_bits(y0), o[1] = bf16_bits(y1), o[2] = bf16_bits(y2), o[3] = bf16_bits(y3);
  }
}

// One block per patch token; thread j handles rotary pairs j, j + ROW_T, ... of the 16 * 36 = 576 pairs.
// Qwen3.5 rotation is SPLIT-HALF: pair (d, d + 36) of the 72-wide head vector (NOT Inkling's adjacent
// (2j, 2j+1)). Pair index within a head: d < 18 turns with the ROW position, 18 <= d < 36 with the COLUMN.
__global__ void __launch_bounds__(ROW_T) qkv_post_kernel(const float* __restrict__ qkv, const float* __restrict__ bias,
                                                         const float* __restrict__ inv_freq, int cols, int S, int Sp,
                                                         std::uint16_t* __restrict__ q, std::uint16_t* __restrict__ k,
                                                         std::uint16_t* __restrict__ vt) {
  const int token = blockIdx.x;
  const bool valid = token < S;
  float pos_row = 0.f, pos_col = 0.f;
  if (valid) {
    int row, col;
    patch_position(token, cols, row, col);
    pos_row = float(row), pos_col = float(col);
  }
  const float* x = qkv + std::size_t(token) * (3 * HIDDEN);
  for (int pair = threadIdx.x; pair < HEADS * ROPE_HALF; pair += ROW_T) {
    const int head = pair / ROPE_HALF, d = pair % ROPE_HALF;  // rotary pair (d, d + 36) of this head
    const int c = head * HEAD_DIM + d, c2 = c + ROPE_HALF;    // element columns within q, k or v
    const std::size_t qk = (std::size_t(head) * Sp + token) * HEAD_DIM + d;
    const std::size_t v0 = (std::size_t(head) * HEAD_DIM + d) * Sp + token;
    if (!valid) {
      q[qk] = q[qk + ROPE_HALF] = k[qk] = k[qk + ROPE_HALF] = 0;
      vt[v0] = vt[v0 + ROPE_HALF * Sp] = 0;
      continue;
    }
    const float angle = __fmul_rn(d < ROPE_FREQS ? pos_row : pos_col, inv_freq[d % ROPE_FREQS]);
    float sn, cs;
    sincosf(angle, &sn, &cs);
    const float qa = x[c] + bias[c], qb = x[c2] + bias[c2];
    const float ka = x[HIDDEN + c] + bias[HIDDEN + c], kb = x[HIDDEN + c2] + bias[HIDDEN + c2];
    q[qk] = bf16_bits(__fadd_rn(__fmul_rn(qa, cs), __fmul_rn(-qb, sn)));
    q[qk + ROPE_HALF] = bf16_bits(__fadd_rn(__fmul_rn(qb, cs), __fmul_rn(qa, sn)));
    k[qk] = bf16_bits(__fadd_rn(__fmul_rn(ka, cs), __fmul_rn(-kb, sn)));
    k[qk + ROPE_HALF] = bf16_bits(__fadd_rn(__fmul_rn(kb, cs), __fmul_rn(ka, sn)));
    vt[v0] = bf16_bits(x[2 * HIDDEN + c] + bias[2 * HIDDEN + c]);
    vt[v0 + ROPE_HALF * Sp] = bf16_bits(x[2 * HIDDEN + c2] + bias[2 * HIDDEN + c2]);
  }
}

// One block per row of S columns (HIDDEN = 1152 wide rows, ld == Sp).
__global__ void __launch_bounds__(ROW_T) softmax_kernel(const float* __restrict__ scores, int ld, int S, float scale,
                                                        std::uint16_t* __restrict__ p) {
  __shared__ float smem[ROW_T / 32];
  __shared__ float s_max[ROW_T / 32];
  const float* row = scores + std::size_t(blockIdx.x) * ld;
  std::uint16_t* out = p + std::size_t(blockIdx.x) * ld;
  float m = -INFINITY;
  for (int c = threadIdx.x; c < S; c += ROW_T) m = fmaxf(m, row[c] * scale);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = m;
  __syncthreads();
  m = s_max[0];
#pragma unroll
  for (int w = 1; w < ROW_T / 32; ++w) m = fmaxf(m, s_max[w]);
  __syncthreads();
  float sum = 0.f;
  for (int c = threadIdx.x; c < S; c += ROW_T) sum += expf(row[c] * scale - m);
  const float inv = 1.f / block_sum(sum, smem);
  for (int c = threadIdx.x; c < ld; c += ROW_T) out[c] = c < S ? bf16_bits(expf(row[c] * scale - m) * inv) : 0;
}

__global__ void bias_act_kernel(const float* __restrict__ x, const float* __restrict__ bias, std::int64_t total, int N,
                                int act, std::uint16_t* __restrict__ out) {
  const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  float v = x[i];
  if (bias) v += bias[i % N];
  if (act == int(ActKind::GeluTanh))
    v = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
  else if (act == int(ActKind::GeluErf))
    v = 0.5f * v * (1.f + erff(v * 0.70710678118654752440f));
  out[i] = bf16_bits(v);
}

__global__ void __launch_bounds__(ROW_T) residual_kernel(const float* __restrict__ y, const float* __restrict__ bias,
                                                         std::int64_t row_stride, float* __restrict__ h) {
  const int c = threadIdx.x * 4;
  const std::size_t off = std::size_t(blockIdx.x) * HIDDEN + c;
  const float4 v = *reinterpret_cast<const float4*>(y + off);
  const float4 b = *reinterpret_cast<const float4*>(bias + c);
  float4* out = reinterpret_cast<float4*>(h + off);
  const float4 r = *out;
  (void)row_stride;
  *out = make_float4(r.x + v.x + b.x, r.y + v.y + b.y, r.z + v.z + b.z, r.w + v.w + b.w);
}

// merger.norm over 4*rows*cols patch rows, then tile packing: block t (t < N) normalizes the four rows
// 4t .. 4t+3 and writes them side by side as bf16; rows N .. Np are zero.
__global__ void __launch_bounds__(ROW_T) merger_kernel(const float* __restrict__ h, const float* __restrict__ w,
                                                       const float* __restrict__ b, int N, std::uint16_t* __restrict__ out) {
  __shared__ float smem[ROW_T / 32];
  const int t = blockIdx.x, c = threadIdx.x * 4;
  if (t >= N) {
    for (int i = 0; i < 4; ++i) {
      std::uint16_t* dst = out + std::size_t(t) * MERGED + std::size_t(i) * HIDDEN + c;
      dst[0] = dst[1] = dst[2] = dst[3] = 0;
    }
    return;
  }
  const float4 w4 = *reinterpret_cast<const float4*>(w + c), b4 = *reinterpret_cast<const float4*>(b + c);
  for (int i = 0; i < 4; ++i) {
    const float4 v = *reinterpret_cast<const float4*>(h + (std::size_t(4 * t + i) * HIDDEN) + c);
    const float mean = block_sum((v.x + v.y) + (v.z + v.w), smem) * (1.f / HIDDEN);
    const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
    const float var = block_sum((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3), smem) * (1.f / HIDDEN);
    const float r = 1.f / sqrtf(var + LN_EPS);
    std::uint16_t* dst = out + std::size_t(t) * MERGED + std::size_t(i) * HIDDEN + c;
    dst[0] = bf16_bits(d0 * r * w4.x + b4.x);
    dst[1] = bf16_bits(d1 * r * w4.y + b4.y);
    dst[2] = bf16_bits(d2 * r * w4.z + b4.z);
    dst[3] = bf16_bits(d3 * r * w4.w + b4.w);
  }
}

__global__ void put_rows_kernel(const std::uint16_t* __restrict__ rows, std::int64_t total, float* __restrict__ x) {
  const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  x[i] = bf16_f32(rows[i]);
}

unsigned blocks(std::int64_t n) { return unsigned((n + ELEM_T - 1) / ELEM_T); }

}  // namespace

void patchify(const std::uint8_t* rgb, int height, int width, int rows, int cols, __nv_bfloat16* out, int out_rows,
              cudaStream_t stream) {
  const std::int64_t total = std::int64_t(out_rows) * PATCH_DIM;
  patchify_kernel<<<blocks(total), ELEM_T, 0, stream>>>(rgb, height, width, cols, 4 * rows * cols,
                                                        reinterpret_cast<std::uint16_t*>(out), total);
}

void embed_assemble(const float* patches, const __nv_bfloat16* pos_table, int rows, int cols, float* h, int out_rows,
                    cudaStream_t stream) {
  embed_kernel<<<out_rows, ROW_T, 0, stream>>>(patches, reinterpret_cast<const std::uint16_t*>(pos_table), rows, cols,
                                               h);
}

namespace {
__global__ void add_bias_kernel(float* __restrict__ x, const float* __restrict__ bias, std::int64_t total, int N) {
  const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  x[i] += bias[i % N];
}
}  // namespace

void add_bias(float* x, const float* bias, int M, int N, cudaStream_t stream) {
  const std::int64_t total = std::int64_t(M) * N;
  add_bias_kernel<<<blocks(total), ELEM_T, 0, stream>>>(x, bias, total, N);
}

void layernorm(const float* x, const float* w, const float* b, int M, void* out, bool out_fp32, cudaStream_t stream) {
  layernorm_kernel<<<M, ROW_T, 0, stream>>>(x, w, b, out, out_fp32);
}

void qkv_post(const float* qkv, const float* bias, const float* inv_freq, int rows, int cols, int Sp,
              __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* vt, cudaStream_t stream) {
  qkv_post_kernel<<<Sp, ROW_T, 0, stream>>>(qkv, bias, inv_freq, cols, 4 * rows * cols, Sp,
                                            reinterpret_cast<std::uint16_t*>(q), reinterpret_cast<std::uint16_t*>(k),
                                            reinterpret_cast<std::uint16_t*>(vt));
}

void softmax_rows(const float* scores, int M, int ld, int S, float scale, __nv_bfloat16* p, cudaStream_t stream) {
  softmax_kernel<<<M, ROW_T, 0, stream>>>(scores, ld, S, scale, reinterpret_cast<std::uint16_t*>(p));
}

void bias_act(const float* x, const float* bias, std::int64_t M, int N, ActKind act, __nv_bfloat16* out,
              cudaStream_t stream) {
  const std::int64_t total = M * N;
  bias_act_kernel<<<blocks(total), ELEM_T, 0, stream>>>(x, bias, total, N, int(act),
                                                        reinterpret_cast<std::uint16_t*>(out));
}

void bias_residual(const float* y, const float* bias, std::int64_t M, int N, float* h, cudaStream_t stream) {
  residual_kernel<<<unsigned(M), ROW_T, 0, stream>>>(y, bias, N, h);
}

void merger_pre(const float* h, const float* w, const float* b, int N, int out_rows, __nv_bfloat16* out,
                cudaStream_t stream) {
  merger_kernel<<<out_rows, ROW_T, 0, stream>>>(h, w, b, N, reinterpret_cast<std::uint16_t*>(out));
}

void put_vision_rows(const __nv_bfloat16* rows, int n, int hidden, float* x, cudaStream_t stream) {
  const std::int64_t total = std::int64_t(n) * hidden;
  put_rows_kernel<<<blocks(total), ELEM_T, 0, stream>>>(reinterpret_cast<const std::uint16_t*>(rows), total, x);
}

}  // namespace oblinfer::vision::qwen3vl
