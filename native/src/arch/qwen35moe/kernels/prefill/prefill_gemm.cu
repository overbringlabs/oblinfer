#include "arch/qwen35moe/kernels/prefill/prefill_gemm.h"

#include <algorithm>

#include "arch/qwen35moe/kernels/prefill/prefill_tile.cuh"

namespace oblinfer::arch::qwen35moe::kernels {
namespace {

namespace pf = prefill;

// Token tile: the 32-row tail, else 64. A 128-token tile fits at 128 output rows for the fp16 and FP4 forms (36
// KB: 18 KB of weight tile and 18 KB of activation tile) and was measured on supra at 16k: it leaves the wide
// projections unchanged (linear-in 9.21 -> 9.26 ms a chunk) and costs the narrow ones (linear-out 4.27 -> 4.69,
// full-proj 2.82 -> 3.23, shared 4.76 -> 7.16) because it halves the block count at a 256-row chunk. 64 tokens is
// the largest tile that both fits and keeps a wave of blocks, so that is the tile.
constexpr int dense_mt(int m) { return m <= 32 ? 32 : 64; }

// Split-K scratch for the narrow projections. A shape of at most kNT output rows launches ceil(m / MT) blocks,
// which at the 32-row `in_proj_a` / `in_proj_b` is four; the reduction range is split until the grid is a wave
// and a fixup pass adds the partials in split order. The slice of split z is [m, y_stride] like the output and
// lives in one device block: the module's contract is launch-only (stream-capturable, no allocation, no
// synchronisation), and every call on a device is ordered on one stream.
constexpr int kSplitMax = 16;   // deepest split this launcher takes
constexpr int kSplitWave = 64;  // blocks worth aiming for: one wave of the 70-SM cards, a little under
__device__ float g_split_partial[kSplitMax][PREFILL_MAX_M][pf::kNT];

// One block owns NT output rows and MT tokens. blockIdx.x is the token tile so that the token blocks of one
// row tile are scheduled back to back and every one after the first hits the same weight tile in L2.
// blockIdx.z is the split of the reduction range: at more than one, the tile writes its partial sums to the
// split-K scratch and `split_fixup_kernel` adds them.
template <int WT, int MT, bool MMA, int NT, bool FP4 = false, int CP = 0, bool FP8 = false>
__global__ __launch_bounds__(pf::kThreads) void dense_kernel(const std::uint8_t* __restrict__ w,
                                                            const std::uint8_t* __restrict__ s, float scale,
                                                            int n_rows, int k, const float* __restrict__ x,
                                                            float* __restrict__ y, int x_stride, int y_stride,
                                                            int m, float act_scale, int partial_stride,
                                                            int k_per_split) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, pf::kThreads);
  __shared__ __align__(16) char smem[pf::smem_bytes<WT, MT, MMA, pf::kKT, NT, FP4, CP, FP8>()];
  const int n0 = blockIdx.y * NT;
  const int kc = int(blockIdx.z) * k_per_split;  // first column of this split
  const int kspan = min(k_per_split, k - kc);
  // A split writes its own slice of the scratch; the symbol is taken on the device, so the launcher never has
  // to resolve it.
  float* const out = partial_stride > 0
                         ? &g_split_partial[0][0][0] + std::size_t(blockIdx.z) * std::size_t(partial_stride)
                         : y;
  const std::uint8_t* const wc = w + pf::weight_col_byte(WT, kc);
  const std::uint8_t* const sc = s ? s + kc / 16 : nullptr;
  const pf::DenseRows rows{x + kc, out, x_stride, y_stride, m, int(blockIdx.x) * MT};
  pf::tile_gemm<WT, MT, MMA, pf::DenseRows, pf::kKT, 0, 0, NT, false, FP4, CP, FP8>(
      smem, wc, sc, scale, n_rows, kspan, n0, rows, lut, act_scale, k);
}

// y = sum of the split partials, in split order (so the reduction is deterministic).
__global__ __launch_bounds__(pf::kThreads) void split_fixup_kernel(float* __restrict__ y, int m, int rows,
                                                                  int stride, int splits) {
  const int i = blockIdx.x * pf::kThreads + threadIdx.x;
  if (i >= m * rows) return;
  const int t = i / rows, r = i - t * rows;
  const std::size_t off = std::size_t(t) * std::size_t(stride) + r;
  const float* const partial = &g_split_partial[0][0][0];
  float sum = partial[off];
  for (int z = 1; z < splits; ++z)
    sum += partial[std::size_t(z) * std::size_t(m) * std::size_t(stride) + off];
  y[off] = sum;
}

template <int WT, int MT, int NT>
cudaError_t launch_type(const PrefillGemmArgs& args, const dim3& grid, int n_rows, int k, int x_stride,
                        int y_stride, int partial_stride, int k_per, cudaStream_t stream) {
  const auto* w = static_cast<const std::uint8_t*>(args.w);
  const bool fp4 = args.mode == PrefillGemm::Fp4Mma;
  if constexpr (WT == pf::kTypeFp8) {
    // The e4m3 form stages its own tile, so it takes the cp.async ring when the plane base can carry a 16-byte
    // copy: the expert-parallel placement now aligns its dense slots to 16 (placement.cpp, kDenseSlotAlign) and
    // the tensor-parallel and layer planes were always kPlaneAlign-aligned. A base that is not 16-byte aligned
    // runs the same instruction through the synchronous staging instead of faulting, so the mode never depends
    // on the layout cure to be safe. `prefill_gemm` rejects the mode on any other weight type.
    if (args.mode == PrefillGemm::Fp8Mma) {
#define OBLINFER_DENSE_FP8(CPD)                                                                      \
  dense_kernel<WT, MT, true, NT, false, CPD, true><<<grid, pf::kThreads, 0, stream>>>(               \
      w, nullptr, args.scale, n_rows, k, args.x, args.y, x_stride, y_stride, args.m, 1.0f,             \
      partial_stride, k_per)
      if ((reinterpret_cast<std::uintptr_t>(w) & 15u) == 0) {
        OBLINFER_DENSE_FP8(pf::kCpStages);
      } else {
        OBLINFER_DENSE_FP8(0);
      }
#undef OBLINFER_DENSE_FP8
      return cudaGetLastError();
    }
  }
  if (args.mode != PrefillGemm::Ffma) {
    if constexpr (WT == pf::kTypeNvfp4) {
      if (fp4) {
        dense_kernel<WT, MT, true, NT, true><<<grid, pf::kThreads, 0, stream>>>(
            w, args.scales, args.scale, n_rows, k, args.x, args.y, x_stride, y_stride, args.m,
            args.input_scale, partial_stride, k_per);
        return cudaGetLastError();
      }
    }
    dense_kernel<WT, MT, true, NT><<<grid, pf::kThreads, 0, stream>>>(
        w, WT == pf::kTypeNvfp4 ? args.scales : nullptr, args.scale, n_rows, k, args.x, args.y, x_stride,
        y_stride, args.m, 1.0f, partial_stride, k_per);
    return cudaGetLastError();
  }
  static_assert(MT <= pf::kMTFfma, "the fp32 form's activation tile does not fit beside a 128-row weight tile");
  dense_kernel<WT, MT, false, NT><<<grid, pf::kThreads, 0, stream>>>(
      w, WT == pf::kTypeNvfp4 ? args.scales : nullptr, args.scale, n_rows, k, args.x, args.y, x_stride,
      y_stride, args.m, 1.0f, partial_stride, k_per);
  return cudaGetLastError();
}

template <int MT, int NT>
cudaError_t launch_mt(const PrefillGemmArgs& args, int x_stride, int y_stride, int split, cudaStream_t stream) {
  const int n_rows = args.rows;
  const int k = args.cols;
  const int m = args.m;
  // A split is a whole number of K tiles, and the count is recomputed after the rounding so the last split is
  // never empty.
  const int k_per = split > 1 ? ((k + split - 1) / split + pf::kKT - 1) / pf::kKT * pf::kKT : k;
  split = (k + k_per - 1) / k_per;
  const dim3 grid((m + MT - 1) / MT, (n_rows + NT - 1) / NT, split);
  const int partial_stride = split > 1 ? m * y_stride : 0;
  cudaError_t err = cudaErrorInvalidValue;
  switch (args.type) {
    case PrefillWeight::Fp8:
      err = launch_type<pf::kTypeFp8, MT, NT>(args, grid, n_rows, k, x_stride, y_stride, partial_stride, k_per,
                                              stream);
      break;
    case PrefillWeight::Nvfp4:
      err = launch_type<pf::kTypeNvfp4, MT, NT>(args, grid, n_rows, k, x_stride, y_stride, partial_stride,
                                                k_per, stream);
      break;
    default:
      err = launch_type<pf::kTypeBf16, MT, NT>(args, grid, n_rows, k, x_stride, y_stride, partial_stride, k_per,
                                               stream);
      break;
  }
  if (err != cudaSuccess || split == 1) return err;
  const int count = m * y_stride;
  split_fixup_kernel<<<(count + pf::kThreads - 1) / pf::kThreads, pf::kThreads, 0, stream>>>(
      args.y, m, n_rows, y_stride, split);
  return cudaGetLastError();
}

// Rows per block. The 128-row tile halves the weight staging per token against the 64-row one, but it halves
// the block count too, and a 256-row chunk of a narrow matrix (the shared expert at [512, 2048], out_proj at
// [2048, 4096]) then stops filling the card: measured on supra at 16k, the pair costs the shared stage 4.76 ->
// 6.93 ms a chunk together with the 128-row tile's win on the wide ones. So the row tile is 128 only when its
// grid still has a wave in it.
constexpr int kNTWave = 72;  // blocks a 70-SM card runs at one block an SM, plus a little
int choose_nt(const PrefillGemmArgs& args) {
  const int mt = dense_mt(args.m);
  const int token_tiles = (args.m + mt - 1) / mt;
  const int row_tiles = (args.rows + pf::kNT - 1) / pf::kNT;
  return row_tiles * token_tiles >= kNTWave ? pf::kNT : pf::kKT;
}

// Splits of the reduction range for a shape that cannot fill the device along its row and token axes. Only a
// shape inside one row tile is split (the scratch is sized for that), and `args.split_k` pins the choice:
// 0 picks it, a positive value forces it, a negative value switches it off.
int choose_split(const PrefillGemmArgs& args, int y_stride) {
  if (args.split_k < 0) return 1;
  if (args.rows > pf::kNT || y_stride > pf::kNT) return 1;
  const int mt = dense_mt(args.m);
  const int blocks = (args.m + mt - 1) / mt;
  const int cap = std::min(kSplitMax, std::max(1, args.cols / pf::kKT));
  if (args.split_k > 0) return std::min(args.split_k, cap);
  if (blocks >= kSplitWave) return 1;
  return std::min((kSplitWave + blocks - 1) / blocks, cap);
}

}  // namespace

cudaError_t prefill_gemm(const PrefillGemmArgs& args, cudaStream_t stream) {
  if (!args.w || !args.x || !args.y) return cudaErrorInvalidValue;
  if (args.rows <= 0 || args.cols <= 0 || args.m <= 0) return cudaErrorInvalidValue;
  if (args.m > PREFILL_MAX_M) return cudaErrorInvalidValue;
  // Every tensor of this pack has a multiple-of-64 input width; the tile has no tail path for K.
  if (args.cols % pf::kKT) return cudaErrorInvalidValue;
  if (args.type == PrefillWeight::Nvfp4 && !args.scales) return cudaErrorInvalidValue;
  // The block-scaled FP4 instruction takes e2m1 on both sides, so an FP8 or BF16 weight tile has no Fp4Mma
  // form; the mode is rejected rather than silently running another arithmetic.
  if (args.mode == PrefillGemm::Fp4Mma && args.type != PrefillWeight::Nvfp4) return cudaErrorInvalidValue;
  // The e4m3 instruction takes e4m3 on both sides, so an NVFP4 or BF16 weight tile has no Fp8Mma form.
  if (args.mode == PrefillGemm::Fp8Mma && args.type != PrefillWeight::Fp8) return cudaErrorInvalidValue;
  if (args.x_stride && args.x_stride < args.cols) return cudaErrorInvalidValue;
  if (args.y_stride && args.y_stride < args.rows) return cudaErrorInvalidValue;
  const int x_stride = args.x_stride ? args.x_stride : args.cols;
  const int y_stride = args.y_stride ? args.y_stride : args.rows;
  const int split = choose_split(args, y_stride);
  const bool wide = choose_nt(args) == pf::kNT;
  // A tail chunk of at most 32 rows runs the half tile: a 64-token tile would compute the other half to
  // nowhere, which at M = 8 is 8x the arithmetic of the chunk.
  if (args.m <= 32) {
    return wide ? launch_mt<32, pf::kNT>(args, x_stride, y_stride, split, stream)
                : launch_mt<32, 64>(args, x_stride, y_stride, split, stream);
  }
  return wide ? launch_mt<64, pf::kNT>(args, x_stride, y_stride, split, stream)
              : launch_mt<64, 64>(args, x_stride, y_stride, split, stream);
}

}  // namespace oblinfer::arch::qwen35moe::kernels
