#include "kernels/quant/gemv.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <climits>
#include <cmath>
#include <cstddef>

namespace oblinfer::kernels::quant {
namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerBlock = kThreads / 32;

// e4m3fn: bias 7, subnormal mant * 2^-9, 0x7F/0xFF NaN. e2m1: the eight magnitudes of the format.
__host__ __device__ __forceinline__ float e4m3_to_float(std::uint8_t code) {
  const int sign = (code >> 7) & 1;
  const int exp = (code >> 3) & 0xF;
  const int mant = code & 0x7;
  if (exp == 0xF && mant == 0x7) return 0.0f;
  float value;
  if (exp == 0) {
    value = std::ldexp(float(mant), -9);
  } else {
    value = std::ldexp(1.0f + float(mant) / 8.0f, exp - 7);
  }
  return sign ? -value : value;
}

__host__ __device__ __forceinline__ float e2m1_code_to_float(std::uint8_t code) {
  // sign(1) exp(2) mant(1): magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6
  const float mag = code & 0x1 ? (code & 0x4 ? ((code & 0x2) ? 6.0f : 3.0f) : ((code & 0x2) ? 1.5f : 0.5f))
                               : (code & 0x4 ? ((code & 0x2) ? 4.0f : 2.0f) : ((code & 0x2) ? 1.0f : 0.0f));
  return (code & 0x8) ? -mag : mag;
}

// PTX decodes: one 16-bit word holds two e4m3 codes (low byte first); one byte holds two e2m1 codes (even
// column in the low nibble).
__device__ __forceinline__ uint32_t f16x2_from_e4m3x2(std::uint16_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}

__device__ __forceinline__ uint32_t f16x2_from_e2m1x2(std::uint8_t b) {
  uint32_t r;
  const std::uint32_t w = b;  // the byte lands in b0 of the little-endian word
  asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %1;\ncvt.rn.f16x2.e2m1x2 %0, b0;\n}"
      : "=r"(r)
      : "r"(w));
  return r;
}

__device__ __forceinline__ float2 halves(uint32_t h2) {
  const __half2 v = *reinterpret_cast<const __half2*>(&h2);
  return make_float2(__low2float(v), __high2float(v));
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

__global__ __launch_bounds__(kThreads) void fp8_gemv_kernel(Fp8GemvArgs args) {
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= args.rows) return;
  const int lane = threadIdx.x & 31;
  const int pairs = args.cols / 2;
  const std::uint8_t* w = args.w + std::size_t(row) * args.cols;
  float acc = 0.0f;
  for (int j = lane; j < pairs; j += 32) {
    const std::uint16_t code = std::uint16_t(w[2 * j]) | (std::uint16_t(w[2 * j + 1]) << 8);
    const float2 v = halves(f16x2_from_e4m3x2(code));
    acc += v.x * args.x[2 * j] + v.y * args.x[2 * j + 1];
  }
  acc = warp_sum(acc);
  if (lane == 0)
    args.y[row] = acc * (args.row_scales ? __bfloat162float(args.row_scales[row]) : args.scale);
}

__global__ __launch_bounds__(kThreads) void nvfp4_gemv_kernel(Nvfp4GemvArgs args) {
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= args.rows) return;
  const int lane = threadIdx.x & 31;
  const int bytes = args.cols / 2;
  const std::uint8_t* w = args.w + std::size_t(row) * bytes;
  const std::uint8_t* s = args.scales + std::size_t(row) * (args.cols / 16);
  float acc = 0.0f;
  for (int j = lane; j < bytes; j += 32) {
    const float2 v = halves(f16x2_from_e2m1x2(w[j]));
    const float block = e4m3_to_float(s[j / 8]);
    acc += (v.x * args.x[2 * j] + v.y * args.x[2 * j + 1]) * block;
  }
  acc = warp_sum(acc);
  if (lane == 0) args.y[row] = acc * args.scale;
}

// ---- the vocabulary GEMV with a fused argmax ----
//
// Shape of the batch kernels (eight columns a lane, two rows a warp, four warps a block): one weight read
// serves N activation rows and the eight values a lane decodes line up with the four float2 of every row. A
// chunk is a run of rows one block owns; the block keeps a running best per row as it goes, so no logits array
// is written unless the caller asks for one.
constexpr int kArgmaxThreads = 128;
constexpr int kArgmaxWarps = kArgmaxThreads / 32;
constexpr int kArgmaxRowsPerWarp = 2;
constexpr int kArgmaxRowsPerBlock = kArgmaxWarps * kArgmaxRowsPerWarp;
constexpr int kArgmaxColsPerLane = 8;
constexpr int kArgmaxWarpCols = 32 * kArgmaxColsPerLane;
constexpr int kArgmaxChunkRows = 128;
constexpr int kCombineThreads = 256;

__device__ __forceinline__ void take_best(float value, int index, float* best, int* best_i) {
  if (value > *best || (value == *best && index < *best_i)) {
    *best = value;
    *best_i = index;
  }
}

template <int N, bool ALIGNED>
__global__ __launch_bounds__(kArgmaxThreads) void nvfp4_gemv_argmax_kernel(Nvfp4ArgmaxArgs args) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int cols = args.cols;
  const int xs = args.x_stride ? args.x_stride : cols;
  const int c0 = lane * kArgmaxColsPerLane;
  const int chunk_begin = blockIdx.x * args.chunk_rows;
  const int chunk_end = min(args.rows, chunk_begin + args.chunk_rows);

  float best[N];
  int best_i[N];
#pragma unroll
  for (int t = 0; t < N; ++t) {
    best[t] = -INFINITY;
    best_i[t] = args.rows;
  }

  for (int base = chunk_begin; base < chunk_end; base += kArgmaxRowsPerBlock) {
    const int row0 = base + warp * kArgmaxRowsPerWarp;
    const std::uint8_t* w[kArgmaxRowsPerWarp];
    const std::uint8_t* s[kArgmaxRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kArgmaxRowsPerWarp; ++r) {
      w[r] = args.w + std::size_t(row0 + r) * (cols / 2);
      s[r] = args.scales + std::size_t(row0 + r) * (cols / 16);
    }
    float acc[kArgmaxRowsPerWarp][N];
#pragma unroll
    for (int r = 0; r < kArgmaxRowsPerWarp; ++r)
#pragma unroll
      for (int t = 0; t < N; ++t) acc[r][t] = 0.0f;

    for (int step = 0; step < cols / kArgmaxWarpCols; ++step) {
      const int c = c0 + step * kArgmaxWarpCols;
      float2 xv[N][kArgmaxColsPerLane / 2];
#pragma unroll
      for (int t = 0; t < N; ++t) {
        const float2* xp = reinterpret_cast<const float2*>(args.x + std::size_t(t) * xs + c);
#pragma unroll
        for (int p = 0; p < kArgmaxColsPerLane / 2; ++p) xv[t][p] = xp[p];
      }
#pragma unroll
      for (int r = 0; r < kArgmaxRowsPerWarp; ++r) {
        std::uint32_t word;
        if constexpr (ALIGNED) {
          word = *reinterpret_cast<const std::uint32_t*>(w[r] + c / 2);
        } else {
          const std::uint8_t* wb = w[r] + c / 2;
          word = std::uint32_t(wb[0]) | (std::uint32_t(wb[1]) << 8) | (std::uint32_t(wb[2]) << 16) |
                 (std::uint32_t(wb[3]) << 24);
        }
        // Eight columns never straddle a 16-column block, so one block scale covers the lane's whole step.
        const float block = e4m3_to_float(s[r][c / 16]);
        float part[N];
#pragma unroll
        for (int t = 0; t < N; ++t) part[t] = 0.0f;
#pragma unroll
        for (int p = 0; p < kArgmaxColsPerLane / 2; ++p) {
          const float2 wv = halves(f16x2_from_e2m1x2(std::uint8_t(word >> (8 * p))));
#pragma unroll
          for (int t = 0; t < N; ++t) part[t] += wv.x * xv[t][p].x + wv.y * xv[t][p].y;
        }
#pragma unroll
        for (int t = 0; t < N; ++t) acc[r][t] += block * part[t];
      }
    }
#pragma unroll
    for (int r = 0; r < kArgmaxRowsPerWarp; ++r) {
#pragma unroll
      for (int t = 0; t < N; ++t) {
        const float total = warp_sum(acc[r][t]) * args.scale;
        if (lane == 0) {
          if (args.logits) args.logits[std::size_t(t) * args.rows + row0 + r] = total;
          take_best(total, row0 + r, &best[t], &best_i[t]);
        }
      }
    }
  }

  __shared__ float warp_best[N][kArgmaxWarps];
  __shared__ int warp_index[N][kArgmaxWarps];
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < N; ++t) {
      warp_best[t][warp] = best[t];
      warp_index[t][warp] = best_i[t];
    }
  }
  __syncthreads();
  if (threadIdx.x < unsigned(N)) {
    const int t = threadIdx.x;
    float top = warp_best[t][0];
    int top_i = warp_index[t][0];
    for (int w = 1; w < kArgmaxWarps; ++w) take_best(warp_best[t][w], warp_index[t][w], &top, &top_i);
    args.part_val[std::size_t(blockIdx.x) * args.n + t] = top;
    args.part_idx[std::size_t(blockIdx.x) * args.n + t] = top_i;
  }
}

// One block a row over the chunks' candidates: the block is the grid's x and `chunks` is under 2k, so this is
// a few microseconds against the weight pass.
__global__ __launch_bounds__(kCombineThreads) void nvfp4_argmax_combine_kernel(const float* val, const int* idx,
                                                                              int chunks, int n, int* tokens,
                                                                              float* token_vals) {
  const int t = blockIdx.x;
  const int lane = threadIdx.x & 31;
  __shared__ float warp_values[kCombineThreads / 32];
  __shared__ int warp_indices[kCombineThreads / 32];

  float best = -INFINITY;
  int best_i = INT_MAX;
  for (int c = threadIdx.x; c < chunks; c += kCombineThreads) {
    take_best(val[std::size_t(c) * n + t], idx[std::size_t(c) * n + t], &best, &best_i);
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float other = __shfl_down_sync(0xffffffffu, best, off);
    const int other_i = __shfl_down_sync(0xffffffffu, best_i, off);
    take_best(other, other_i, &best, &best_i);
  }
  if (lane == 0) {
    warp_values[threadIdx.x >> 5] = best;
    warp_indices[threadIdx.x >> 5] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float top = warp_values[0];
    int top_i = warp_indices[0];
    for (int w = 1; w < kCombineThreads / 32; ++w) take_best(warp_values[w], warp_indices[w], &top, &top_i);
    tokens[t] = top_i;
    if (token_vals) token_vals[t] = top;
  }
}

}  // namespace

int nvfp4_argmax_chunks(int rows, int chunk_rows) {
  const int chunk = chunk_rows > 0 ? chunk_rows : kArgmaxChunkRows;
  if (rows <= 0 || chunk % kArgmaxRowsPerBlock != 0 || rows % chunk != 0) return 0;
  return rows / chunk;
}

float fp8_e4m3_to_float(std::uint8_t code) { return e4m3_to_float(code); }
float e2m1_to_float(std::uint8_t code) { return e2m1_code_to_float(code); }

cudaError_t fp8_gemv(const Fp8GemvArgs& args, cudaStream_t stream) {
  if (!args.w || !args.x || !args.y || args.rows <= 0 || args.cols <= 0 || args.cols % 2) {
    return cudaErrorInvalidValue;
  }
  fp8_gemv_kernel<<<(args.rows + kRowsPerBlock - 1) / kRowsPerBlock, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

void fp8_gemv_cpu(const Fp8GemvArgs& args) {
  for (int r = 0; r < args.rows; ++r) {
    double acc = 0.0;
    const std::uint8_t* w = args.w + std::size_t(r) * args.cols;
    for (int c = 0; c < args.cols; ++c) acc += double(e4m3_to_float(w[c])) * double(args.x[c]);
    const double s = args.row_scales ? double(__bfloat162float(args.row_scales[r])) : double(args.scale);
    args.y[r] = float(acc * s);
  }
}

namespace {
// One warp per weight row: reduce the row's amax, fold it into the per-row scale, and encode each element to
// e4m3 by the reciprocal of the STORED (BF16) scale so the encoder and fp8_gemv's decoder use the same factor.
__global__ void quantize_bf16_to_fp8_rows_kernel(const __nv_bfloat16* w, std::uint8_t* codes,
                                                 __nv_bfloat16* row_scales, int rows, int cols) {
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const __nv_bfloat16* wrow = w + std::size_t(row) * cols;
  float amax = 0.f;
  for (int c = lane; c < cols; c += 32) amax = fmaxf(amax, fabsf(__bfloat162float(wrow[c])));
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float scale = amax > 0.f ? amax / 448.f : 1.f;
  const __nv_bfloat16 sb = __float2bfloat16(scale);
  if (lane == 0) row_scales[row] = sb;
  const float inv = 1.f / __bfloat162float(sb);
  std::uint8_t* crow = codes + std::size_t(row) * cols;
  for (int c = lane; c < cols; c += 32) {
    const float v = __bfloat162float(wrow[c]) * inv;
    crow[c] = std::uint8_t(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
  }
}
}  // namespace

cudaError_t quantize_bf16_to_fp8_rows(const __nv_bfloat16* w, std::uint8_t* codes, __nv_bfloat16* row_scales,
                                      int rows, int cols, cudaStream_t stream) {
  if (!w || !codes || !row_scales || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
  quantize_bf16_to_fp8_rows_kernel<<<(rows + kRowsPerBlock - 1) / kRowsPerBlock, kThreads, 0, stream>>>(
      w, codes, row_scales, rows, cols);
  return cudaGetLastError();
}

// ---- MXFP6 (OCP e2m3 + block-32 UE8M0) --------------------------------------------------------
// The e2m3 codec is the exact OCP MXFP6 format (sign:1, exp:2 bias 1, mant:3, range +-7.5), matching the
// PR-5f lm_head table so both tiers decode identically. Device copies live in the anonymous namespace.
namespace {
__device__ __forceinline__ std::uint8_t f32_to_e2m3(float x) {
  const std::uint8_t sgn = (x < 0.0f) ? 0x20u : 0x00u;
  const float a = fabsf(x);
  int mag;
  if (a >= 7.5f)      mag = 31;
  else if (a >= 4.0f) mag = min(31, 24 + __float2int_rn((a - 4.0f) * 2.0f));
  else if (a >= 2.0f) mag = 16 + __float2int_rn((a - 2.0f) * 4.0f);
  else if (a >= 1.0f) mag = 8 + __float2int_rn((a - 1.0f) * 8.0f);
  else                mag = __float2int_rn(a * 8.0f);
  return static_cast<std::uint8_t>(sgn | (mag & 0x1F));
}
__device__ __forceinline__ float e2m3_to_f32(std::uint8_t q6) {
  const int mag = q6 & 0x1F;
  const int e = mag >> 3;
  const int m = mag & 7;
  const float v = (e == 0) ? (m * 0.125f) : ((8 + m) * (0.0625f * float(1 << e)));
  return (q6 & 0x20u) ? -v : v;
}
// UE8M0 code -> 2^(code-127) as a float (code 0 -> 0, which only ever multiplies all-zero blocks).
__device__ __forceinline__ float ue8m0_to_f32(std::uint8_t code) {
  return code ? __int_as_float(std::uint32_t(code) << 23) : 0.0f;
}

__global__ __launch_bounds__(kThreads) void mxfp6_gemv_kernel(Mxfp6GemvArgs args) {
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= args.rows) return;
  const int lane = threadIdx.x & 31;
  const std::uint8_t* wrow = args.w + std::size_t(row) * args.cols;
  const std::uint8_t* srow = args.scales + std::size_t(row) * (args.cols >> 5);
  float acc = 0.0f;
  for (int c = lane; c < args.cols; c += 32) {
    acc += e2m3_to_f32(wrow[c]) * ue8m0_to_f32(srow[c >> 5]) * args.x[c];
  }
  acc = warp_sum(acc);
  if (lane == 0) args.y[row] = acc;
}

// One warp per row, walking its block-32s: a lane owns one element of the current block, the block amax is a
// warp reduce, the exponent e = ceil(log2(amax/7.5)) so the block maps into +-7.5, and each element is encoded
// as v / 2^e. cols is a multiple of 32 (asserted by the host wrapper).
__global__ __launch_bounds__(kThreads) void quantize_bf16_to_mxfp6_rows_kernel(
    const __nv_bfloat16* w, std::uint8_t* codes, std::uint8_t* scales, int rows, int cols) {
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const __nv_bfloat16* wrow = w + std::size_t(row) * cols;
  std::uint8_t* crow = codes + std::size_t(row) * cols;
  std::uint8_t* srow = scales + std::size_t(row) * (cols >> 5);
  for (int b = 0; b < (cols >> 5); ++b) {
    const int c = (b << 5) + lane;
    const float v = __bfloat162float(wrow[c]);
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    int e = (amax > 0.0f) ? (int)ceilf(log2f(amax / 7.5f)) : 0;
    if (e < -126) e = -126;
    if (e > 126) e = 126;
    const float inv = __int_as_float(std::uint32_t(127 - e) << 23);  // 2^-e
    crow[c] = f32_to_e2m3(v * inv);
    if (lane == 0) srow[b] = static_cast<std::uint8_t>(e + 127);
  }
}
}  // namespace

float e2m3_to_float(std::uint8_t q6) {
  const int mag = q6 & 0x1F;
  const int e = mag >> 3;
  const int m = mag & 7;
  const float v = (e == 0) ? (m * 0.125f) : ((8 + m) * (0.0625f * float(1 << e)));
  return (q6 & 0x20u) ? -v : v;
}
std::uint8_t float_to_e2m3(float x) {
  const std::uint8_t sgn = (x < 0.0f) ? 0x20u : 0x00u;
  const float a = fabsf(x);
  int mag;
  if (a >= 7.5f)      mag = 31;
  else if (a >= 4.0f) mag = std::min(31, 24 + (int)std::lrintf((a - 4.0f) * 2.0f));
  else if (a >= 2.0f) mag = 16 + (int)std::lrintf((a - 2.0f) * 4.0f);
  else if (a >= 1.0f) mag = 8 + (int)std::lrintf((a - 1.0f) * 8.0f);
  else                mag = (int)std::lrintf(a * 8.0f);
  return static_cast<std::uint8_t>(sgn | (mag & 0x1F));
}

cudaError_t mxfp6_gemv(const Mxfp6GemvArgs& args, cudaStream_t stream) {
  if (!args.w || !args.scales || !args.x || !args.y || args.rows <= 0 || args.cols <= 0 || args.cols % 32) {
    return cudaErrorInvalidValue;
  }
  mxfp6_gemv_kernel<<<(args.rows + kRowsPerBlock - 1) / kRowsPerBlock, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

void mxfp6_gemv_cpu(const Mxfp6GemvArgs& args) {
  for (int r = 0; r < args.rows; ++r) {
    double acc = 0.0;
    const std::uint8_t* w = args.w + std::size_t(r) * args.cols;
    const std::uint8_t* s = args.scales + std::size_t(r) * (args.cols / 32);
    for (int c = 0; c < args.cols; ++c) {
      const double sc = s[c / 32] ? std::ldexp(1.0, int(s[c / 32]) - 127) : 0.0;
      acc += double(e2m3_to_float(w[c])) * sc * double(args.x[c]);
    }
    args.y[r] = float(acc);
  }
}

cudaError_t quantize_bf16_to_mxfp6_rows(const __nv_bfloat16* w, std::uint8_t* codes, std::uint8_t* scales,
                                        int rows, int cols, cudaStream_t stream) {
  if (!w || !codes || !scales || rows <= 0 || cols <= 0 || cols % 32) return cudaErrorInvalidValue;
  quantize_bf16_to_mxfp6_rows_kernel<<<(rows + kRowsPerBlock - 1) / kRowsPerBlock, kThreads, 0, stream>>>(
      w, codes, scales, rows, cols);
  return cudaGetLastError();
}

// ---- MXFP8 (OCP e4m3 + block-32 UE8M0) --------------------------------------------------------
namespace {
__global__ __launch_bounds__(kThreads) void mxfp8_gemv_kernel(Mxfp8GemvArgs args) {
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= args.rows) return;
  const int lane = threadIdx.x & 31;
  const std::uint8_t* wrow = args.w + std::size_t(row) * args.cols;
  const std::uint8_t* srow = args.scales + std::size_t(row) * (args.cols >> 5);
  float acc = 0.0f;
  for (int c = lane; c < args.cols; c += 32) {
    acc += e4m3_to_float(wrow[c]) * ue8m0_to_f32(srow[c >> 5]) * args.x[c];
  }
  acc = warp_sum(acc);
  if (lane == 0) args.y[row] = acc;
}

__global__ __launch_bounds__(kThreads) void quantize_bf16_to_mxfp8_rows_kernel(
    const __nv_bfloat16* w, std::uint8_t* codes, std::uint8_t* scales, int rows, int cols) {
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  const __nv_bfloat16* wrow = w + std::size_t(row) * cols;
  std::uint8_t* crow = codes + std::size_t(row) * cols;
  std::uint8_t* srow = scales + std::size_t(row) * (cols >> 5);
  for (int b = 0; b < (cols >> 5); ++b) {
    const int c = (b << 5) + lane;
    const float v = __bfloat162float(wrow[c]);
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    int e = (amax > 0.0f) ? (int)ceilf(log2f(amax / 448.0f)) : 0;
    if (e < -126) e = -126;
    if (e > 126) e = 126;
    const float inv = __int_as_float(std::uint32_t(127 - e) << 23);  // 2^-e
    crow[c] = std::uint8_t(__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) srow[b] = static_cast<std::uint8_t>(e + 127);
  }
}
}  // namespace

cudaError_t mxfp8_gemv(const Mxfp8GemvArgs& args, cudaStream_t stream) {
  if (!args.w || !args.scales || !args.x || !args.y || args.rows <= 0 || args.cols <= 0 || args.cols % 32) {
    return cudaErrorInvalidValue;
  }
  mxfp8_gemv_kernel<<<(args.rows + kRowsPerBlock - 1) / kRowsPerBlock, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

void mxfp8_gemv_cpu(const Mxfp8GemvArgs& args) {
  for (int r = 0; r < args.rows; ++r) {
    double acc = 0.0;
    const std::uint8_t* w = args.w + std::size_t(r) * args.cols;
    const std::uint8_t* s = args.scales + std::size_t(r) * (args.cols / 32);
    for (int c = 0; c < args.cols; ++c) {
      const double sc = s[c / 32] ? std::ldexp(1.0, int(s[c / 32]) - 127) : 0.0;
      acc += double(e4m3_to_float(w[c])) * sc * double(args.x[c]);
    }
    args.y[r] = float(acc);
  }
}

cudaError_t quantize_bf16_to_mxfp8_rows(const __nv_bfloat16* w, std::uint8_t* codes, std::uint8_t* scales,
                                        int rows, int cols, cudaStream_t stream) {
  if (!w || !codes || !scales || rows <= 0 || cols <= 0 || cols % 32) return cudaErrorInvalidValue;
  quantize_bf16_to_mxfp8_rows_kernel<<<(rows + kRowsPerBlock - 1) / kRowsPerBlock, kThreads, 0, stream>>>(
      w, codes, scales, rows, cols);
  return cudaGetLastError();
}

cudaError_t nvfp4_gemv(const Nvfp4GemvArgs& args, cudaStream_t stream) {
  if (!args.w || !args.scales || !args.x || !args.y || args.rows <= 0 || args.cols <= 0 || args.cols % 16) {
    return cudaErrorInvalidValue;
  }
  nvfp4_gemv_kernel<<<(args.rows + kRowsPerBlock - 1) / kRowsPerBlock, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

void nvfp4_gemv_cpu(const Nvfp4GemvArgs& args) {
  for (int r = 0; r < args.rows; ++r) {
    const std::uint8_t* w = args.w + std::size_t(r) * (args.cols / 2);
    const std::uint8_t* s = args.scales + std::size_t(r) * (args.cols / 16);
    double acc = 0.0;
    for (int c = 0; c < args.cols; ++c) {
      const std::uint8_t byte = w[c / 2];
      const std::uint8_t code = (c % 2) ? std::uint8_t(byte >> 4) : std::uint8_t(byte & 0xF);
      acc += double(e2m1_code_to_float(code)) * double(e4m3_to_float(s[c / 16])) * double(args.x[c]);
    }
    args.y[r] = float(acc * double(args.scale));
  }
}

cudaError_t nvfp4_gemv_argmax(const Nvfp4ArgmaxArgs& args, cudaStream_t stream) {
  if (!args.w || !args.scales || !args.x || !args.part_val || !args.part_idx || !args.tokens) {
    return cudaErrorInvalidValue;
  }
  if (args.n < 1 || args.n > 8 || args.cols <= 0 || args.cols % kArgmaxWarpCols) return cudaErrorInvalidValue;
  const int chunks = nvfp4_argmax_chunks(args.rows, args.chunk_rows);
  if (chunks == 0 || args.chunks != chunks) return cudaErrorInvalidValue;
  // The kernels read the width, not the 0 a caller may leave there; the resolved values go in one copy.
  Nvfp4ArgmaxArgs kernel_args = args;
  kernel_args.chunk_rows = args.chunk_rows > 0 ? args.chunk_rows : kArgmaxChunkRows;
  kernel_args.chunks = chunks;
  const bool aligned = (reinterpret_cast<std::uintptr_t>(args.w) & 3u) == 0;
  // Every width is its own instantiation: a wider one would read activation rows the caller does not own.
#define OBLINFER_ARGMAX_CASE(k, flag) \
  case k:                           \
    nvfp4_gemv_argmax_kernel<k, flag><<<chunks, kArgmaxThreads, 0, stream>>>(kernel_args); \
    break;
  if (aligned) {
    switch (args.n) {
      OBLINFER_ARGMAX_CASE(1, true)
      OBLINFER_ARGMAX_CASE(2, true)
      OBLINFER_ARGMAX_CASE(3, true)
      OBLINFER_ARGMAX_CASE(4, true)
      OBLINFER_ARGMAX_CASE(5, true)
      OBLINFER_ARGMAX_CASE(6, true)
      OBLINFER_ARGMAX_CASE(7, true)
      default: OBLINFER_ARGMAX_CASE(8, true)
    }
  } else {
    switch (args.n) {
      OBLINFER_ARGMAX_CASE(1, false)
      OBLINFER_ARGMAX_CASE(2, false)
      OBLINFER_ARGMAX_CASE(3, false)
      OBLINFER_ARGMAX_CASE(4, false)
      OBLINFER_ARGMAX_CASE(5, false)
      OBLINFER_ARGMAX_CASE(6, false)
      OBLINFER_ARGMAX_CASE(7, false)
      default: OBLINFER_ARGMAX_CASE(8, false)
    }
  }
#undef OBLINFER_ARGMAX_CASE
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  nvfp4_argmax_combine_kernel<<<args.n, kCombineThreads, 0, stream>>>(args.part_val, args.part_idx, chunks, args.n,
                                                                    args.tokens, args.token_vals);
  return cudaGetLastError();
}

}  // namespace oblinfer::kernels::quant
