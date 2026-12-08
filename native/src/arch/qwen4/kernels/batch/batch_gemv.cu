#include "arch/qwen4/kernels/batch/batch_gemv.h"

#include <cmath>
#include <cstddef>

#include "arch/qwen4/kernels/batch/batch_dequant.cuh"
#include "kernels/quant/gemv.h"

namespace oblinfer::arch::qwen4::kernels {
namespace {

namespace bd = batch::detail;
namespace quant = oblinfer::kernels::quant;

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
// Two weight rows per warp: the n activation windows of a step are staged once and feed both rows, which
// halves the load-instruction count of the inner loop.
constexpr int kRowsPerWarp = 2;
constexpr int kRowsPerBlock = kWarps * kRowsPerWarp;
constexpr int kLanePairs = bd::kColsPerLane / 2;  // four float2 of activations per lane

// A lane owns eight consecutive columns: 8 bytes of e4m3, 4 bytes of packed e2m1 (one block scale), 16
// bytes of bf16. One warp step therefore covers 256 columns and the eight decoded weight values line up
// with the four staged float2 of each activation row. The weight row is read once for all n rows.
// The checkpoint's dense tensors are placed by size, so a weight base is not guaranteed to be vector
// aligned (kernels/quant/gemv.cu reads bytes for exactly this reason). ALIGNED picks the 8-byte load when
// the base allows it and byte pairs otherwise; the launcher tests the pointer.
template <int N, bool ALIGNED>
__global__ __launch_bounds__(kThreads) void fp8_gemv_batch_kernel(const Fp8GemvBatchArgs args) {
  const int row0 = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5) * kRowsPerWarp;
  const int lane = threadIdx.x & 31;
  const int c0 = lane * bd::kColsPerLane;
  const int cols = args.cols;
  const int xs = args.x_stride ? args.x_stride : cols;
  const int ys = args.y_stride ? args.y_stride : args.rows;
  const std::uint8_t* w[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) w[r] = args.w + std::size_t(row0 + r) * cols;

  float acc[kRowsPerWarp][N];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
    for (int t = 0; t < N; ++t) acc[r][t] = 0.0f;

  for (int step = 0; step < cols / bd::kWarpCols; ++step) {
    const int c = c0 + step * bd::kWarpCols;
    float2 xv[N][kLanePairs];
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float2* xp = reinterpret_cast<const float2*>(args.x + std::size_t(t) * xs + c);
#pragma unroll
      for (int p = 0; p < kLanePairs; ++p) xv[t][p] = xp[p];
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      std::uint16_t pair[kLanePairs];
      if constexpr (ALIGNED) {
        const uint2 word = *reinterpret_cast<const uint2*>(w[r] + c);
        const std::uint32_t raw[2] = {word.x, word.y};
        const std::uint16_t* p16 = reinterpret_cast<const std::uint16_t*>(raw);
#pragma unroll
        for (int q = 0; q < kLanePairs; ++q) pair[q] = p16[q];
      } else {
#pragma unroll
        for (int q = 0; q < kLanePairs; ++q)
          pair[q] = std::uint16_t(w[r][c + 2 * q]) | std::uint16_t(std::uint16_t(w[r][c + 2 * q + 1]) << 8);
      }
#pragma unroll
      for (int p = 0; p < kLanePairs; ++p) {
        const float2 wv = bd::e4m3x2_decode(pair[p]);  // columns c+2p (low byte) and c+2p+1
#pragma unroll
        for (int t = 0; t < N; ++t) acc[r][t] += wv.x * xv[t][p].x + wv.y * xv[t][p].y;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float total = bd::warp_sum(acc[r][t]);
      if (lane == 0) args.y[std::size_t(t) * ys + row0 + r] = total * args.scale;
    }
  }
}

template <int N, bool ALIGNED>
__global__ __launch_bounds__(kThreads) void nvfp4_gemv_batch_kernel(const Nvfp4GemvBatchArgs args) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, kThreads);
  const int row0 = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5) * kRowsPerWarp;
  const int lane = threadIdx.x & 31;
  const int c0 = lane * bd::kColsPerLane;
  const int cols = args.cols;
  const int xs = args.x_stride ? args.x_stride : cols;
  const int ys = args.y_stride ? args.y_stride : args.rows;
  const std::uint8_t* w[kRowsPerWarp];
  const std::uint8_t* s[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    w[r] = args.w + std::size_t(row0 + r) * (cols / 2);
    s[r] = args.scales + std::size_t(row0 + r) * (cols / 16);
  }

  float acc[kRowsPerWarp][N];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
    for (int t = 0; t < N; ++t) acc[r][t] = 0.0f;

  for (int step = 0; step < cols / bd::kWarpCols; ++step) {
    const int c = c0 + step * bd::kWarpCols;
    float2 xv[N][kLanePairs];
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float2* xp = reinterpret_cast<const float2*>(args.x + std::size_t(t) * xs + c);
#pragma unroll
      for (int p = 0; p < kLanePairs; ++p) xv[t][p] = xp[p];
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      std::uint32_t word;
      if constexpr (ALIGNED) {
        word = *reinterpret_cast<const std::uint32_t*>(w[r] + c / 2);
      } else {
        const std::uint8_t* wb = w[r] + c / 2;
        word = std::uint32_t(wb[0]) | (std::uint32_t(wb[1]) << 8) | (std::uint32_t(wb[2]) << 16) |
               (std::uint32_t(wb[3]) << 24);
      }
      // Eight columns never straddle a 16-column block, so one block scale covers this lane's whole step.
      const float block = bd::e4m3_decode(s[r][c / 16]);
      std::uint32_t dec[4];
      bd::deq4w(word, lut, dec);
      float part[N];
#pragma unroll
      for (int t = 0; t < N; ++t) part[t] = 0.0f;
#pragma unroll
      for (int p = 0; p < kLanePairs; ++p) {
        const float2 wv = bd::halves(dec[p]);  // byte p holds columns c+2p (low nibble) and c+2p+1
#pragma unroll
        for (int t = 0; t < N; ++t) part[t] += wv.x * xv[t][p].x + wv.y * xv[t][p].y;
      }
#pragma unroll
      for (int t = 0; t < N; ++t) acc[r][t] += block * part[t];
    }
  }
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float total = bd::warp_sum(acc[r][t]);
      if (lane == 0) args.y[std::size_t(t) * ys + row0 + r] = total * args.scale;
    }
  }
}

template <int N, bool ALIGNED>
__global__ __launch_bounds__(kThreads) void bf16_gemv_batch_kernel(const Bf16GemvBatchArgs args) {
  const int row0 = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5) * kRowsPerWarp;
  const int lane = threadIdx.x & 31;
  const int c0 = lane * bd::kColsPerLane;
  const int cols = args.cols;
  const int xs = args.x_stride ? args.x_stride : cols;
  const int ys = args.y_stride ? args.y_stride : args.rows;
  const __nv_bfloat16* w[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) w[r] = args.w + std::size_t(row0 + r) * cols;

  float acc[kRowsPerWarp][N];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
    for (int t = 0; t < N; ++t) acc[r][t] = 0.0f;

  for (int step = 0; step < cols / bd::kWarpCols; ++step) {
    const int c = c0 + step * bd::kWarpCols;
    float2 xv[N][kLanePairs];
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float2* xp = reinterpret_cast<const float2*>(args.x + std::size_t(t) * xs + c);
#pragma unroll
      for (int p = 0; p < kLanePairs; ++p) xv[t][p] = xp[p];
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      std::uint32_t raw[kLanePairs];
      if constexpr (ALIGNED) {
        const uint4 word = *reinterpret_cast<const uint4*>(w[r] + c);
        raw[0] = word.x;
        raw[1] = word.y;
        raw[2] = word.z;
        raw[3] = word.w;
      } else {
        const std::uint8_t* wb = reinterpret_cast<const std::uint8_t*>(w[r] + c);
#pragma unroll
        for (int q = 0; q < kLanePairs; ++q)
          raw[q] = std::uint32_t(wb[4 * q]) | (std::uint32_t(wb[4 * q + 1]) << 8) |
                   (std::uint32_t(wb[4 * q + 2]) << 16) | (std::uint32_t(wb[4 * q + 3]) << 24);
      }
#pragma unroll
      for (int p = 0; p < kLanePairs; ++p) {
        const float2 wv = bd::bfloats(raw[p]);  // one uint32 = two bf16 = columns c+2p, c+2p+1
#pragma unroll
        for (int t = 0; t < N; ++t) acc[r][t] += wv.x * xv[t][p].x + wv.y * xv[t][p].y;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float total = bd::warp_sum(acc[r][t]);
      if (lane == 0) args.y[std::size_t(t) * ys + row0 + r] = total;
    }
  }
}

// Fast vectorized NVFP4 GEMV (16 cols/lane = 512 cols/warp step, uint2 weight + uint16_t e4m3x2 scale + float4 x).
// 4 warps/block, RPW rows/warp (4 at n=1, 2 at n=2..8).
template <int N, int RPW>
__global__ __launch_bounds__(kThreads) void nvfp4_gemv_vec16_kernel(const Nvfp4GemvBatchArgs args) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, kThreads);
  const int row0 = blockIdx.x * (kWarps * RPW) + (threadIdx.x >> 5) * RPW;
  const int lane = threadIdx.x & 31;
  const int c0 = lane * 16;
  const int cols = args.cols;
  const int xs = args.x_stride ? args.x_stride : cols;
  const int ys = args.y_stride ? args.y_stride : args.rows;
  const std::uint8_t* w[RPW];
  const std::uint8_t* s[RPW];
#pragma unroll
  for (int r = 0; r < RPW; ++r) {
    w[r] = args.w + std::size_t(row0 + r) * (cols >> 1);
    s[r] = args.scales + std::size_t(row0 + r) * (cols >> 4);
  }
  float acc[RPW][N];
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int t = 0; t < N; ++t) acc[r][t] = 0.0f;

  for (int c = c0; c < cols; c += 512) {
    float4 x0[N], x1[N], x2[N], x3[N];
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float4* xp = reinterpret_cast<const float4*>(args.x + std::size_t(t) * xs + c);
      x0[t] = xp[0];
      x1[t] = xp[1];
      x2[t] = xp[2];
      x3[t] = xp[3];
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      const uint2 wd = *reinterpret_cast<const uint2*>(w[r] + (c >> 1));
      const float block = bd::e4m3_decode(s[r][c >> 4]);
      std::uint32_t d0[4], d1[4];
      bd::deq4w(wd.x, lut, d0);
      bd::deq4w(wd.y, lut, d1);
      const float2 w0 = bd::halves(d0[0]), w1 = bd::halves(d0[1]), w2 = bd::halves(d0[2]), w3 = bd::halves(d0[3]);
      const float2 w4 = bd::halves(d1[0]), w5 = bd::halves(d1[1]), w6 = bd::halves(d1[2]), w7 = bd::halves(d1[3]);
#pragma unroll
      for (int t = 0; t < N; ++t) {
        float part = w0.x * x0[t].x + w0.y * x0[t].y + w1.x * x0[t].z + w1.y * x0[t].w;
        part += w2.x * x1[t].x + w2.y * x1[t].y + w3.x * x1[t].z + w3.y * x1[t].w;
        part += w4.x * x2[t].x + w4.y * x2[t].y + w5.x * x2[t].z + w5.y * x2[t].w;
        part += w6.x * x3[t].x + w6.y * x3[t].y + w7.x * x3[t].z + w7.y * x3[t].w;
        acc[r][t] = fmaf(block, part, acc[r][t]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RPW; ++r) {
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float total = bd::warp_sum(acc[r][t]);
      if (lane == 0) args.y[std::size_t(t) * ys + row0 + r] = total * args.scale;
    }
  }
}

// Fast vectorized FP8 GEMV (16 cols/lane = 512 cols/warp step, uint4 weight + float4 x).
template <int N, int RPW>
__global__ __launch_bounds__(kThreads) void fp8_gemv_vec16_kernel(const Fp8GemvBatchArgs args) {
  const int row0 = blockIdx.x * (kWarps * RPW) + (threadIdx.x >> 5) * RPW;
  const int lane = threadIdx.x & 31;
  const int c0 = lane * 16;
  const int cols = args.cols;
  const int xs = args.x_stride ? args.x_stride : cols;
  const int ys = args.y_stride ? args.y_stride : args.rows;
  const std::uint8_t* w[RPW];
#pragma unroll
  for (int r = 0; r < RPW; ++r) w[r] = args.w + std::size_t(row0 + r) * cols;

  float acc[RPW][N];
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int t = 0; t < N; ++t) acc[r][t] = 0.0f;

  for (int c = c0; c < cols; c += 512) {
    float4 x0[N], x1[N], x2[N], x3[N];
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float4* xp = reinterpret_cast<const float4*>(args.x + std::size_t(t) * xs + c);
      x0[t] = xp[0];
      x1[t] = xp[1];
      x2[t] = xp[2];
      x3[t] = xp[3];
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      const uint4 wd = *reinterpret_cast<const uint4*>(w[r] + c);
      const float2 w0 = bd::e4m3x2_decode(static_cast<std::uint16_t>(wd.x & 0xffffu));
      const float2 w1 = bd::e4m3x2_decode(static_cast<std::uint16_t>(wd.x >> 16));
      const float2 w2 = bd::e4m3x2_decode(static_cast<std::uint16_t>(wd.y & 0xffffu));
      const float2 w3 = bd::e4m3x2_decode(static_cast<std::uint16_t>(wd.y >> 16));
      const float2 w4 = bd::e4m3x2_decode(static_cast<std::uint16_t>(wd.z & 0xffffu));
      const float2 w5 = bd::e4m3x2_decode(static_cast<std::uint16_t>(wd.z >> 16));
      const float2 w6 = bd::e4m3x2_decode(static_cast<std::uint16_t>(wd.w & 0xffffu));
      const float2 w7 = bd::e4m3x2_decode(static_cast<std::uint16_t>(wd.w >> 16));
#pragma unroll
      for (int t = 0; t < N; ++t) {
        acc[r][t] += w0.x * x0[t].x + w0.y * x0[t].y + w1.x * x0[t].z + w1.y * x0[t].w;
        acc[r][t] += w2.x * x1[t].x + w2.y * x1[t].y + w3.x * x1[t].z + w3.y * x1[t].w;
        acc[r][t] += w4.x * x2[t].x + w4.y * x2[t].y + w5.x * x2[t].z + w5.y * x2[t].w;
        acc[r][t] += w6.x * x3[t].x + w6.y * x3[t].y + w7.x * x3[t].z + w7.y * x3[t].w;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RPW; ++r) {
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float total = bd::warp_sum(acc[r][t]);
      if (lane == 0) args.y[std::size_t(t) * ys + row0 + r] = total * args.scale;
    }
  }
}

// Fused NVFP4 gate + up + SiLU(gate)*up: 16 cols/lane, 4 warps/block, 1 row/warp (both gate & up per warp).
template <int N>
__global__ __launch_bounds__(kThreads) void nvfp4_gate_up_silu_kernel(const Nvfp4GateUpSiluBatchArgs args) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, kThreads);
  const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (row >= args.rows) return;
  const int lane = threadIdx.x & 31;
  const int c0 = lane * 16;
  const int cols = args.cols;
  const int xs = args.x_stride ? args.x_stride : cols;
  const int ys = args.y_stride ? args.y_stride : args.rows;
  const std::uint8_t* gw = args.gw + std::size_t(row) * (cols >> 1);
  const std::uint8_t* gs = args.gs + std::size_t(row) * (cols >> 4);
  const std::uint8_t* uw = args.uw + std::size_t(row) * (cols >> 1);
  const std::uint8_t* us = args.us + std::size_t(row) * (cols >> 4);

  float ag[N], au[N];
#pragma unroll
  for (int t = 0; t < N; ++t) ag[t] = au[t] = 0.0f;

  for (int c = c0; c < cols; c += 512) {
    const uint2 gwd = *reinterpret_cast<const uint2*>(gw + (c >> 1));
    const uint2 uwd = *reinterpret_cast<const uint2*>(uw + (c >> 1));
    const float gblk = bd::e4m3_decode(gs[c >> 4]);
    const float ublk = bd::e4m3_decode(us[c >> 4]);
    std::uint32_t gd0[4], gd1[4], ud0[4], ud1[4];
    bd::deq4w(gwd.x, lut, gd0);
    bd::deq4w(gwd.y, lut, gd1);
    bd::deq4w(uwd.x, lut, ud0);
    bd::deq4w(uwd.y, lut, ud1);
    const float2 gw0 = bd::halves(gd0[0]), gw1 = bd::halves(gd0[1]), gw2 = bd::halves(gd0[2]), gw3 = bd::halves(gd0[3]);
    const float2 gw4 = bd::halves(gd1[0]), gw5 = bd::halves(gd1[1]), gw6 = bd::halves(gd1[2]), gw7 = bd::halves(gd1[3]);
    const float2 uw0 = bd::halves(ud0[0]), uw1 = bd::halves(ud0[1]), uw2 = bd::halves(ud0[2]), uw3 = bd::halves(ud0[3]);
    const float2 uw4 = bd::halves(ud1[0]), uw5 = bd::halves(ud1[1]), uw6 = bd::halves(ud1[2]), uw7 = bd::halves(ud1[3]);
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float4* xp = reinterpret_cast<const float4*>(args.x + std::size_t(t) * xs + c);
      const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      float pg = gw0.x * x0.x + gw0.y * x0.y + gw1.x * x0.z + gw1.y * x0.w;
      pg += gw2.x * x1.x + gw2.y * x1.y + gw3.x * x1.z + gw3.y * x1.w;
      pg += gw4.x * x2.x + gw4.y * x2.y + gw5.x * x2.z + gw5.y * x2.w;
      pg += gw6.x * x3.x + gw6.y * x3.y + gw7.x * x3.z + gw7.y * x3.w;
      float pu = uw0.x * x0.x + uw0.y * x0.y + uw1.x * x0.z + uw1.y * x0.w;
      pu += uw2.x * x1.x + uw2.y * x1.y + uw3.x * x1.z + uw3.y * x1.w;
      pu += uw4.x * x2.x + uw4.y * x2.y + uw5.x * x2.z + uw5.y * x2.w;
      pu += uw6.x * x3.x + uw6.y * x3.y + uw7.x * x3.z + uw7.y * x3.w;
      ag[t] = fmaf(gblk, pg, ag[t]);
      au[t] = fmaf(ublk, pu, au[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < N; ++t) {
    const float g = bd::warp_sum(ag[t]) * args.gscale;
    const float u = bd::warp_sum(au[t]) * args.uscale;
    if (lane == 0) args.y[std::size_t(t) * ys + row] = (g / (1.0f + __expf(-g))) * u;
  }
}

__global__ __launch_bounds__(kThreads) void silu_mul_batch_kernel(float* g, const float* u, int total) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= total) return;
  const float v = g[i];
  g[i] = (v / (1.0f + __expf(-v))) * u[i];
}
// ---- row-wise passes ---- one block per row, the single-row kernel's arithmetic verbatim.

__global__ __launch_bounds__(kThreads) void rms_norm_rows_kernel(const float* x, const float* weight, float* y,
                                                                int width, float eps) {
  const float* xr = x + std::size_t(blockIdx.x) * width;
  float* yr = y + std::size_t(blockIdx.x) * width;
  __shared__ float warp_sums[kThreads / 32];
  __shared__ float inv;
  const int lane = threadIdx.x & 31;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < width; i += kThreads) sum += xr[i] * xr[i];
  sum = bd::warp_sum(sum);
  if (lane == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < kThreads / 32; ++w) total += warp_sums[w];
    inv = rsqrtf(total / float(width) + eps);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < width; i += kThreads) yr[i] = xr[i] * inv * weight[i];
}

__global__ __launch_bounds__(kThreads) void embedding_rows_kernel(const __nv_bfloat16* table, const int* row_ids,
                                                                 float* x, int width) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= width) return;
  x[std::size_t(t) * width + i] = __bfloat162float(table[std::size_t(row_ids[t]) * width + i]);
}

// Vocab-parallel table (T-20261204-10 step 1): the span owns rows [base, base+rows). An id outside
// that range emits exact zeros, so one all-reduce of the pair reproduces the replicated row bitwise
// (x + 0.0f == x). The branch is uniform per row, so it costs nothing on the owned path.
__global__ __launch_bounds__(kThreads) void embedding_rows_vocab_kernel(const __nv_bfloat16* table, int base,
                                                                       int rows, const int* row_ids, float* x,
                                                                       int width) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= width) return;
  const int row = row_ids[t] - base;
  x[std::size_t(t) * width + i] =
      row >= 0 && row < rows ? __bfloat162float(table[std::size_t(row) * width + i]) : 0.0f;
}

// e4m3fn decode, the same arithmetic kernels/quant/gemv.cu uses for the fp8 planes.
__device__ __forceinline__ float embed_e4m3_to_float(std::uint8_t code) {
  const int sign = (code >> 7) & 1;
  const int exp = (code >> 3) & 0xF;
  const int mant = code & 0x7;
  if (exp == 0xF && mant == 0x7) return 0.0f;
  const float value = exp == 0 ? ldexpf(float(mant), -9) : ldexpf(1.0f + float(mant) / 8.0f, exp - 7);
  return sign ? -value : value;
}

__global__ __launch_bounds__(kThreads) void embedding_rows_vocab_fp8_kernel(const std::uint8_t* table, float scale,
                                                                          int base, int rows, const int* row_ids,
                                                                          float* x, int width) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= width) return;
  const int row = row_ids[t] - base;
  x[std::size_t(t) * width + i] =
      row >= 0 && row < rows ? scale * embed_e4m3_to_float(table[std::size_t(row) * width + i]) : 0.0f;
}

__global__ __launch_bounds__(kThreads) void embedding_rows_fp8_kernel(const std::uint8_t* table, float scale,
                                                                      const int* row_ids, float* x, int width) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= width) return;
  x[std::size_t(t) * width + i] = scale * embed_e4m3_to_float(table[std::size_t(row_ids[t]) * width + i]);
}

__global__ __launch_bounds__(kThreads) void argmax_rows_kernel(const float* x, int width, int* index,
                                                               float* val) {
  const int t = blockIdx.x;
  const float* xr = x + std::size_t(t) * width;
  __shared__ float warp_values[kThreads / 32];
  __shared__ int warp_indices[kThreads / 32];
  const int lane = threadIdx.x & 31;

  float best = -INFINITY;
  int best_i = 0;
  for (int i = threadIdx.x; i < width; i += kThreads) {
    if (xr[i] > best) {
      best = xr[i];
      best_i = i;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float other = __shfl_down_sync(0xffffffffu, best, off);
    const int other_i = __shfl_down_sync(0xffffffffu, best_i, off);
    if (other > best || (other == best && other_i < best_i)) {
      best = other;
      best_i = other_i;
    }
  }
  if (lane == 0) {
    warp_values[threadIdx.x >> 5] = best;
    warp_indices[threadIdx.x >> 5] = best_i;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float top = warp_values[0];
    int top_i = warp_indices[0];
    for (int w = 1; w < kThreads / 32; ++w) {
      if (warp_values[w] > top || (warp_values[w] == top && warp_indices[w] < top_i)) {
        top = warp_values[w];
        top_i = warp_indices[w];
      }
    }
    index[t] = top_i;
    if (val) val[t] = top;
  }
}

#define OBLINFER_BATCH_DISPATCH(kernel, n, aligned)                                       \
  if (aligned) {                                                                        \
    switch (n) {                                                                        \
      case 1: kernel<1, true><<<blocks, kThreads, 0, stream>>>(args); break;             \
      case 2: kernel<2, true><<<blocks, kThreads, 0, stream>>>(args); break;             \
      case 3: kernel<3, true><<<blocks, kThreads, 0, stream>>>(args); break;             \
      case 4: kernel<4, true><<<blocks, kThreads, 0, stream>>>(args); break;             \
      case 5: kernel<5, true><<<blocks, kThreads, 0, stream>>>(args); break;             \
      case 6: kernel<6, true><<<blocks, kThreads, 0, stream>>>(args); break;             \
      case 7: kernel<7, true><<<blocks, kThreads, 0, stream>>>(args); break;             \
      default: kernel<8, true><<<blocks, kThreads, 0, stream>>>(args); break;            \
    }                                                                                   \
  } else {                                                                              \
    switch (n) {                                                                        \
      case 1: kernel<1, false><<<blocks, kThreads, 0, stream>>>(args); break;             \
      case 2: kernel<2, false><<<blocks, kThreads, 0, stream>>>(args); break;             \
      case 3: kernel<3, false><<<blocks, kThreads, 0, stream>>>(args); break;             \
      case 4: kernel<4, false><<<blocks, kThreads, 0, stream>>>(args); break;             \
      case 5: kernel<5, false><<<blocks, kThreads, 0, stream>>>(args); break;             \
      case 6: kernel<6, false><<<blocks, kThreads, 0, stream>>>(args); break;             \
      case 7: kernel<7, false><<<blocks, kThreads, 0, stream>>>(args); break;             \
      default: kernel<8, false><<<blocks, kThreads, 0, stream>>>(args); break;            \
    }                                                                                   \
  }

}  // namespace

cudaError_t fp8_gemv_batch(const Fp8GemvBatchArgs& args, cudaStream_t stream) {
  if (!args.w || !args.x || !args.y) return cudaErrorInvalidValue;
  if (args.rows <= 0 || args.n < 1 || args.n > BATCH_MAX) return cudaErrorInvalidValue;
  if (args.rows % kRowsPerBlock || args.cols % bd::kWarpCols) return cudaErrorInvalidValue;
  const bool vec16 = (args.cols % 512 == 0) && ((reinterpret_cast<std::uintptr_t>(args.w) & 15u) == 0) &&
                     ((reinterpret_cast<std::uintptr_t>(args.x) & 15u) == 0) &&
                     ((args.x_stride ? args.x_stride : args.cols) % 4 == 0);
  if (vec16) {
    if (args.n == 1 && (args.rows % 16 == 0)) {
      fp8_gemv_vec16_kernel<1, 4><<<args.rows / 16, kThreads, 0, stream>>>(args);
      return cudaGetLastError();
    }
    const int blocks = args.rows / 8;
    switch (args.n) {
      case 1: fp8_gemv_vec16_kernel<1, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      case 2: fp8_gemv_vec16_kernel<2, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      case 3: fp8_gemv_vec16_kernel<3, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      case 4: fp8_gemv_vec16_kernel<4, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      case 5: fp8_gemv_vec16_kernel<5, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      case 6: fp8_gemv_vec16_kernel<6, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      case 7: fp8_gemv_vec16_kernel<7, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      default: fp8_gemv_vec16_kernel<8, 2><<<blocks, kThreads, 0, stream>>>(args); break;
    }
    return cudaGetLastError();
  }
  const int blocks = args.rows / kRowsPerBlock;
  OBLINFER_BATCH_DISPATCH(fp8_gemv_batch_kernel, args.n, (reinterpret_cast<std::uintptr_t>(args.w) & 7u) == 0)
  return cudaGetLastError();
}

cudaError_t nvfp4_gemv_batch(const Nvfp4GemvBatchArgs& args, cudaStream_t stream) {
  if (!args.w || !args.scales || !args.x || !args.y) return cudaErrorInvalidValue;
  if (args.rows <= 0 || args.n < 1 || args.n > BATCH_MAX) return cudaErrorInvalidValue;
  if (args.rows % kRowsPerBlock || args.cols % bd::kWarpCols) return cudaErrorInvalidValue;
  const bool vec16 = (args.cols % 512 == 0) && ((reinterpret_cast<std::uintptr_t>(args.w) & 7u) == 0) &&
                     ((reinterpret_cast<std::uintptr_t>(args.x) & 15u) == 0) &&
                     ((args.x_stride ? args.x_stride : args.cols) % 4 == 0);
  if (vec16) {
    if (args.n == 1 && (args.rows % 16 == 0)) {
      nvfp4_gemv_vec16_kernel<1, 4><<<args.rows / 16, kThreads, 0, stream>>>(args);
      return cudaGetLastError();
    }
    const int blocks = args.rows / 8;
    switch (args.n) {
      case 1: nvfp4_gemv_vec16_kernel<1, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      case 2: nvfp4_gemv_vec16_kernel<2, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      case 3: nvfp4_gemv_vec16_kernel<3, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      case 4: nvfp4_gemv_vec16_kernel<4, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      case 5: nvfp4_gemv_vec16_kernel<5, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      case 6: nvfp4_gemv_vec16_kernel<6, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      case 7: nvfp4_gemv_vec16_kernel<7, 2><<<blocks, kThreads, 0, stream>>>(args); break;
      default: nvfp4_gemv_vec16_kernel<8, 2><<<blocks, kThreads, 0, stream>>>(args); break;
    }
    return cudaGetLastError();
  }
  const int blocks = args.rows / kRowsPerBlock;
  OBLINFER_BATCH_DISPATCH(nvfp4_gemv_batch_kernel, args.n, (reinterpret_cast<std::uintptr_t>(args.w) & 3u) == 0)
  return cudaGetLastError();
}

cudaError_t nvfp4_gate_up_silu_batch(const Nvfp4GateUpSiluBatchArgs& args, cudaStream_t stream) {
  if (!args.gw || !args.gs || !args.uw || !args.us || !args.x || !args.y) return cudaErrorInvalidValue;
  if (args.rows <= 0 || args.n < 1 || args.n > BATCH_MAX || (args.cols % 512) != 0) return cudaErrorInvalidValue;
  const int blocks = (args.rows + kWarps - 1) / kWarps;
  switch (args.n) {
    case 1: nvfp4_gate_up_silu_kernel<1><<<blocks, kThreads, 0, stream>>>(args); break;
    case 2: nvfp4_gate_up_silu_kernel<2><<<blocks, kThreads, 0, stream>>>(args); break;
    case 3: nvfp4_gate_up_silu_kernel<3><<<blocks, kThreads, 0, stream>>>(args); break;
    case 4: nvfp4_gate_up_silu_kernel<4><<<blocks, kThreads, 0, stream>>>(args); break;
    case 5: nvfp4_gate_up_silu_kernel<5><<<blocks, kThreads, 0, stream>>>(args); break;
    case 6: nvfp4_gate_up_silu_kernel<6><<<blocks, kThreads, 0, stream>>>(args); break;
    case 7: nvfp4_gate_up_silu_kernel<7><<<blocks, kThreads, 0, stream>>>(args); break;
    default: nvfp4_gate_up_silu_kernel<8><<<blocks, kThreads, 0, stream>>>(args); break;
  }
  return cudaGetLastError();
}

cudaError_t bf16_gemv_batch(const Bf16GemvBatchArgs& args, cudaStream_t stream) {
  if (!args.w || !args.x || !args.y) return cudaErrorInvalidValue;
  if (args.rows <= 0 || args.n < 1 || args.n > BATCH_MAX) return cudaErrorInvalidValue;
  if (args.rows % kRowsPerBlock || args.cols % bd::kWarpCols) return cudaErrorInvalidValue;
  const int blocks = args.rows / kRowsPerBlock;
  OBLINFER_BATCH_DISPATCH(bf16_gemv_batch_kernel, args.n,
                        (reinterpret_cast<std::uintptr_t>(args.w) & 15u) == 0)
  return cudaGetLastError();
}

cudaError_t silu_mul_batch(float* g, const float* u, int count, cudaStream_t stream) {
  if (!g || !u || count <= 0) return cudaErrorInvalidValue;
  silu_mul_batch_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(g, u, count);
  return cudaGetLastError();
}

cudaError_t rms_norm_rows(const float* x, const float* weight, float* y, int rows, int width, float eps,
                          cudaStream_t stream) {
  if (!x || !weight || !y || rows < 1 || rows > 512 || width <= 0) return cudaErrorInvalidValue;
  rms_norm_rows_kernel<<<rows, kThreads, 0, stream>>>(x, weight, y, width, eps);
  return cudaGetLastError();
}

cudaError_t embedding_rows(const __nv_bfloat16* table, const int* row_ids, float* x, int rows, int width,
                           cudaStream_t stream) {
  if (!table || !row_ids || !x || rows < 1 || rows > 512 || width <= 0) return cudaErrorInvalidValue;
  const dim3 grid((width + kThreads - 1) / kThreads, rows);
  embedding_rows_kernel<<<grid, kThreads, 0, stream>>>(table, row_ids, x, width);
  return cudaGetLastError();
}

cudaError_t embedding_rows_vocab(const __nv_bfloat16* table, int base, int rows, const int* row_ids, float* x,
                                 int n, int width, cudaStream_t stream) {
  if (!table || !row_ids || !x || rows < 1 || n < 1 || n > 512 || width <= 0) return cudaErrorInvalidValue;
  const dim3 grid((width + kThreads - 1) / kThreads, n);
  embedding_rows_vocab_kernel<<<grid, kThreads, 0, stream>>>(table, base, rows, row_ids, x, width);
  return cudaGetLastError();
}

cudaError_t embedding_rows_vocab_fp8(const std::uint8_t* table, float scale, int base, int rows, const int* row_ids,
                                     float* x, int n, int width, cudaStream_t stream) {
  if (!table || !row_ids || !x || rows < 1 || n < 1 || n > 512 || width <= 0) return cudaErrorInvalidValue;
  const dim3 grid((width + kThreads - 1) / kThreads, n);
  embedding_rows_vocab_fp8_kernel<<<grid, kThreads, 0, stream>>>(table, scale, base, rows, row_ids, x, width);
  return cudaGetLastError();
}

cudaError_t embedding_rows_fp8(const std::uint8_t* table, float scale, const int* row_ids, float* x, int rows,
                               int width, cudaStream_t stream) {
  if (!table || !row_ids || !x || rows < 1 || rows > 512 || width <= 0) return cudaErrorInvalidValue;
  const dim3 grid((width + kThreads - 1) / kThreads, rows);
  embedding_rows_fp8_kernel<<<grid, kThreads, 0, stream>>>(table, scale, row_ids, x, width);
  return cudaGetLastError();
}

cudaError_t argmax_rows(const float* x, int rows, int width, int* index, float* val, cudaStream_t stream) {
  if (!x || !index || rows < 1 || rows > BATCH_MAX || width <= 0) return cudaErrorInvalidValue;
  argmax_rows_kernel<<<rows, kThreads, 0, stream>>>(x, width, index, val);
  return cudaGetLastError();
}

void fp8_gemv_batch_cpu(const Fp8GemvBatchArgs& args) {
  const int xs = args.x_stride ? args.x_stride : args.cols;
  const int ys = args.y_stride ? args.y_stride : args.rows;
  for (int t = 0; t < args.n; ++t) {
    const float* x = args.x + std::size_t(t) * xs;
    for (int r = 0; r < args.rows; ++r) {
      const std::uint8_t* w = args.w + std::size_t(r) * args.cols;
      double acc = 0.0;
      for (int c = 0; c < args.cols; ++c) acc += double(quant::fp8_e4m3_to_float(w[c])) * double(x[c]);
      args.y[std::size_t(t) * ys + r] = float(acc * double(args.scale));
    }
  }
}

void nvfp4_gemv_batch_cpu(const Nvfp4GemvBatchArgs& args) {
  const int xs = args.x_stride ? args.x_stride : args.cols;
  const int ys = args.y_stride ? args.y_stride : args.rows;
  for (int t = 0; t < args.n; ++t) {
    const float* x = args.x + std::size_t(t) * xs;
    for (int r = 0; r < args.rows; ++r) {
      const std::uint8_t* w = args.w + std::size_t(r) * (args.cols / 2);
      const std::uint8_t* s = args.scales + std::size_t(r) * (args.cols / 16);
      double acc = 0.0;
      for (int c = 0; c < args.cols; ++c) {
        const std::uint8_t byte = w[c / 2];
        const std::uint8_t code = (c % 2) ? std::uint8_t(byte >> 4) : std::uint8_t(byte & 0xF);
        acc += double(quant::e2m1_to_float(code)) * double(quant::fp8_e4m3_to_float(s[c / 16])) * double(x[c]);
      }
      args.y[std::size_t(t) * ys + r] = float(acc * double(args.scale));
    }
  }
}

void bf16_gemv_batch_cpu(const Bf16GemvBatchArgs& args) {
  const int xs = args.x_stride ? args.x_stride : args.cols;
  const int ys = args.y_stride ? args.y_stride : args.rows;
  for (int t = 0; t < args.n; ++t) {
    const float* x = args.x + std::size_t(t) * xs;
    for (int r = 0; r < args.rows; ++r) {
      const __nv_bfloat16* w = args.w + std::size_t(r) * args.cols;
      double acc = 0.0;
      for (int c = 0; c < args.cols; ++c) acc += double(__bfloat162float(w[c])) * double(x[c]);
      args.y[std::size_t(t) * ys + r] = float(acc);
    }
  }
}

}  // namespace oblinfer::arch::qwen4::kernels
