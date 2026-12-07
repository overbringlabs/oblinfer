#include "arch/qwen35moe/kernels/batch/batch_gemv.h"

#include <cmath>
#include <cstddef>

#include "arch/qwen35moe/kernels/batch/batch_dequant.cuh"
#include "kernels/quant/gemv.h"

namespace oblinfer::arch::qwen35moe::kernels {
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
// batch_gemv.h publishes the same number to callers, who need it to lay out group entries; the grouped
// launcher's straddle-free block split depends on it, so a change here has to be a change there.
static_assert(kRowsPerBlock == kGemvRowsPerBlock, "kGemvRowsPerBlock must track kRowsPerBlock");

// A lane owns eight columns: 8 bytes of e4m3, 4 bytes of packed e2m1 (one block scale), 16
// bytes of bf16. One warp step therefore covers 256 columns and the eight decoded weight values line up
// with the four staged float2 of each activation row. The weight row is read once for all n rows.
// The checkpoint's dense tensors are placed by size, so a weight base is not guaranteed to be vector
// aligned (kernels/quant/gemv.cu reads bytes for exactly this reason). ALIGNED picks the 8-byte load when
// the base allows it and byte pairs otherwise; the launcher tests the pointer.
//
// This is one block's whole share of an FP8 GEMV — `kRowsPerBlock` rows of one weight matrix, two per warp,
// starting at row `row0` of the matrix `wbase` points into — factored out of `fp8_gemv_batch_kernel` so the
// grouped kernel can run it over a per-entry row range. It is a shared body rather than a restated one on
// purpose: the bitwise gate on the grouped path is only credible if a row goes through this lane->column
// assignment, this step loop, this fp32 butterfly and this final `* scale` in both callers, and a second copy
// of the arithmetic would be a second thing to keep in step. Nothing here knows about entries, groups or grids;
// the row, column and stride arithmetic is passed in fully resolved.
template <int N, bool ALIGNED>
__device__ __forceinline__ void fp8_gemv_block_rows(const float* x, float* y, const std::uint8_t* wbase,
                                                    float scale, const __nv_bfloat16* row_scales, int cols,
                                                    int xs, int ys, int row0) {
  const int lane = threadIdx.x & 31;
  const int c0 = lane * bd::kColsPerLane;
  const std::uint8_t* w[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) w[r] = wbase + std::size_t(row0 + r) * cols;

  float acc[kRowsPerWarp][N];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r)
#pragma unroll
    for (int t = 0; t < N; ++t) acc[r][t] = 0.0f;

#pragma unroll 4
  for (int step = 0; step < cols / bd::kWarpCols; ++step) {
    const int c = c0 + step * bd::kWarpCols;
    float2 xv[N][kLanePairs];
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float2* xp = reinterpret_cast<const float2*>(x + std::size_t(t) * xs + c);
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
    const float s = row_scales ? __bfloat162float(row_scales[row0 + r]) : scale;
#pragma unroll
    for (int t = 0; t < N; ++t) {
      const float total = bd::warp_sum(acc[r][t]);
      if (lane == 0) y[std::size_t(t) * ys + row0 + r] = total * s;
    }
  }
}

template <int N, bool ALIGNED>
__global__ __launch_bounds__(kThreads) void fp8_gemv_batch_kernel(const Fp8GemvBatchArgs args) {
  fp8_gemv_block_rows<N, ALIGNED>(args.x, args.y, args.w, args.scale, args.row_scales, args.cols,
                                  args.x_stride ? args.x_stride : args.cols,
                                  args.y_stride ? args.y_stride : args.rows,
                                  blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5) * kRowsPerWarp);
}

// `count` independent GEMVs over one shared activation in a single launch, grid sized to the sum of their
// block counts. Blocks are handed out in entry order: block b owns the rows of the first entry whose
// cumulative row range covers `b * kRowsPerBlock`, which is a scan over at most four row counts and needs no
// shared memory. The launcher's requirement that every `rows` be a multiple of kRowsPerBlock is what makes the
// walk exact — an entry's range then both begins and ends on a block boundary, so no block can straddle two
// entries and each entry is partitioned into rows exactly as its own standalone launch would have partitioned
// it. `row0` is therefore taken relative to the entry, not to the grid, and the two ranges are the same range.
//
// ALIGNED is chosen here rather than at launch time, per block, from this block's own entry pointer: a group
// that mixes a vector-aligned tensor with a tensor placed one byte off (both happen in the packed checkpoint
// layout) then puts each entry on the instantiation its own standalone call would have picked. Both branches
// depend only on blockIdx and the argument struct, so every thread of a warp takes the same one and the
// butterfly in the shared body stays divergence-free.
template <int N>
__global__ __launch_bounds__(kThreads) void fp8_gemv_group_kernel(const Fp8GemvGroupArgs args) {
  const int row_lo = int(blockIdx.x) * kRowsPerBlock;
  const std::uint8_t* w = nullptr;
  float* y = nullptr;
  float scale = 1.0f;
  const __nv_bfloat16* row_scales = nullptr;
  int ys = 0;
  int covered = 0;  // rows of the entries ahead of the selected one
#pragma unroll
  for (int i = 0; i < kGemvGroupMax; ++i) {
    if (i >= args.count || w) break;  // entries at index >= count are not part of the group
    const Fp8GemvGroupEntry& en = args.e[i];
    if (row_lo < covered + en.rows) {
      w = en.w;
      y = en.y;
      scale = en.scale;
      row_scales = en.row_scales;
      ys = en.y_stride ? en.y_stride : en.rows;
      break;
    }
    covered += en.rows;
  }
  if (!w) return;  // unreachable while the grid is the sum of the entries' rows
  const int xs = args.x_stride ? args.x_stride : args.cols;
  const int row0 = row_lo - covered + (threadIdx.x >> 5) * kRowsPerWarp;
  if ((reinterpret_cast<std::uintptr_t>(w) & 7u) == 0)
    fp8_gemv_block_rows<N, true>(args.x, y, w, scale, row_scales, args.cols, xs, ys, row0);
  else
    fp8_gemv_block_rows<N, false>(args.x, y, w, scale, row_scales, args.cols, xs, ys, row0);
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

#pragma unroll 4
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

#pragma unroll 4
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

__global__ __launch_bounds__(kThreads) void argmax_rows_kernel(const float* x, int width, int* index) {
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

// The grouped kernel carries its own alignment test (it has to, the answer differs per block), so it is
// instantiated on the verify width alone.
#define OBLINFER_GROUP_DISPATCH(kernel, n)                                      \
  switch (n) {                                                                \
    case 1: kernel<1><<<blocks, kThreads, 0, stream>>>(args); break;            \
    case 2: kernel<2><<<blocks, kThreads, 0, stream>>>(args); break;            \
    case 3: kernel<3><<<blocks, kThreads, 0, stream>>>(args); break;            \
    case 4: kernel<4><<<blocks, kThreads, 0, stream>>>(args); break;            \
    case 5: kernel<5><<<blocks, kThreads, 0, stream>>>(args); break;            \
    case 6: kernel<6><<<blocks, kThreads, 0, stream>>>(args); break;            \
    case 7: kernel<7><<<blocks, kThreads, 0, stream>>>(args); break;            \
    default: kernel<8><<<blocks, kThreads, 0, stream>>>(args); break;           \
  }

}  // namespace

cudaError_t fp8_gemv_batch(const Fp8GemvBatchArgs& args, cudaStream_t stream) {
  if (!args.w || !args.x || !args.y) return cudaErrorInvalidValue;
  if (args.rows <= 0 || args.n < 1 || args.n > BATCH_MAX) return cudaErrorInvalidValue;
  if (args.rows % kRowsPerBlock || args.cols % bd::kWarpCols) return cudaErrorInvalidValue;
  const int blocks = args.rows / kRowsPerBlock;
  OBLINFER_BATCH_DISPATCH(fp8_gemv_batch_kernel, args.n, (reinterpret_cast<std::uintptr_t>(args.w) & 7u) == 0)
  return cudaGetLastError();
}

cudaError_t fp8_gemv_group(const Fp8GemvGroupArgs& args, cudaStream_t stream) {
  if (args.count < 1 || args.count > kGemvGroupMax) return cudaErrorInvalidValue;
  if (!args.x || args.n < 1 || args.n > BATCH_MAX || args.cols % bd::kWarpCols) return cudaErrorInvalidValue;
  int blocks = 0;
  for (int i = 0; i < args.count; ++i) {
    const Fp8GemvGroupEntry& en = args.e[i];
    if (!en.w || !en.y || en.rows <= 0) return cudaErrorInvalidValue;
    // Rejecting a non-multiple of kRowsPerBlock is the whole safety argument, not a convenience check: it puts
    // every entry's range on block boundaries, so a block belongs to exactly one entry and each entry's rows
    // are split the way its own standalone launch would have split them. A row count that merely rounded up
    // would let a block read past one entry's weights and write into the next entry's output.
    if (en.rows % kRowsPerBlock) return cudaErrorInvalidValue;
    blocks += en.rows / kRowsPerBlock;
  }
  OBLINFER_GROUP_DISPATCH(fp8_gemv_group_kernel, args.n)
  return cudaGetLastError();
}

cudaError_t nvfp4_gemv_batch(const Nvfp4GemvBatchArgs& args, cudaStream_t stream) {
  if (!args.w || !args.scales || !args.x || !args.y) return cudaErrorInvalidValue;
  if (args.rows <= 0 || args.n < 1 || args.n > BATCH_MAX) return cudaErrorInvalidValue;
  if (args.rows % kRowsPerBlock || args.cols % bd::kWarpCols) return cudaErrorInvalidValue;
  const int blocks = args.rows / kRowsPerBlock;
  OBLINFER_BATCH_DISPATCH(nvfp4_gemv_batch_kernel, args.n, (reinterpret_cast<std::uintptr_t>(args.w) & 3u) == 0)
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
  if (!x || !weight || !y || rows < 1 || rows > BATCH_MAX || width <= 0) return cudaErrorInvalidValue;
  rms_norm_rows_kernel<<<rows, kThreads, 0, stream>>>(x, weight, y, width, eps);
  return cudaGetLastError();
}

cudaError_t embedding_rows(const __nv_bfloat16* table, const int* row_ids, float* x, int rows, int width,
                           cudaStream_t stream) {
  if (!table || !row_ids || !x || rows < 1 || rows > BATCH_MAX || width <= 0) return cudaErrorInvalidValue;
  const dim3 grid((width + kThreads - 1) / kThreads, rows);
  embedding_rows_kernel<<<grid, kThreads, 0, stream>>>(table, row_ids, x, width);
  return cudaGetLastError();
}

// Vocab-split lookup: `lo`/`hi` are this span's row range in the *stored* table. A row outside it
// is the peer's, and is written as exact zeros so the round that follows can add the peer's copy in
// without changing a bit of the row that is local (x + 0.0f == x).
__global__ __launch_bounds__(kThreads) void embedding_rows_vocab_kernel(const __nv_bfloat16* table,
                                                                       const int* row_ids, float* x, int width,
                                                                       int lo, int hi) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= width) return;
  const int row = row_ids[t];
  const std::size_t at = std::size_t(t) * width + i;
  x[at] = row >= lo && row < hi ? __bfloat162float(table[std::size_t(row - lo) * width + i]) : 0.0f;
}

__global__ __launch_bounds__(kThreads) void embedding_row_vocab_dev_kernel(const __nv_bfloat16* table,
                                                                          const int* row_dev, float* x, int width,
                                                                          int lo, int hi) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= width) return;
  const int row = *row_dev;
  x[i] = row >= lo && row < hi ? __bfloat162float(table[std::size_t(row - lo) * width + i]) : 0.0f;
}

cudaError_t embedding_rows_vocab(const __nv_bfloat16* table, const int* row_ids, float* x, int rows, int width,
                                 int lo, int hi, cudaStream_t stream) {
  if (!table || !row_ids || !x || rows < 1 || rows > BATCH_MAX || width <= 0) return cudaErrorInvalidValue;
  if (lo < 0 || hi < lo) return cudaErrorInvalidValue;
  const dim3 grid((width + kThreads - 1) / kThreads, rows);
  embedding_rows_vocab_kernel<<<grid, kThreads, 0, stream>>>(table, row_ids, x, width, lo, hi);
  return cudaGetLastError();
}

cudaError_t embedding_row_vocab_dev(const __nv_bfloat16* table, const int* row_dev, float* x, int width, int lo,
                                    int hi, cudaStream_t stream) {
  if (!table || !row_dev || !x || width <= 0) return cudaErrorInvalidValue;
  if (lo < 0 || hi < lo) return cudaErrorInvalidValue;
  embedding_row_vocab_dev_kernel<<<(width + kThreads - 1) / kThreads, kThreads, 0, stream>>>(table, row_dev, x,
                                                                                          width, lo, hi);
  return cudaGetLastError();
}

__global__ __launch_bounds__(kThreads) void embedding_row_vocab_kernel(const __nv_bfloat16* table, int row,
                                                                      float* x, int width, int lo, int hi) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= width) return;
  x[i] = row >= lo && row < hi ? __bfloat162float(table[std::size_t(row - lo) * width + i]) : 0.0f;
}

cudaError_t embedding_row_vocab(const __nv_bfloat16* table, int row, float* x, int width, int lo, int hi,
                                cudaStream_t stream) {
  if (!table || !x || row < 0 || width <= 0) return cudaErrorInvalidValue;
  if (lo < 0 || hi < lo) return cudaErrorInvalidValue;
  embedding_row_vocab_kernel<<<(width + kThreads - 1) / kThreads, kThreads, 0, stream>>>(table, row, x, width, lo,
                                                                                      hi);
  return cudaGetLastError();
}

cudaError_t argmax_rows(const float* x, int rows, int width, int* index, cudaStream_t stream) {
  if (!x || !index || rows < 1 || rows > BATCH_MAX || width <= 0) return cudaErrorInvalidValue;
  argmax_rows_kernel<<<rows, kThreads, 0, stream>>>(x, width, index);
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
      const double s = args.row_scales ? double(__bfloat162float(args.row_scales[r])) : double(args.scale);
      args.y[std::size_t(t) * ys + r] = float(acc * s);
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

}  // namespace oblinfer::arch::qwen35moe::kernels
