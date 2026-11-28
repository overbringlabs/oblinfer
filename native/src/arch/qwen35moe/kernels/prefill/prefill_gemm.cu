#include "arch/qwen35moe/kernels/prefill/prefill_gemm.h"

#include "arch/qwen35moe/kernels/prefill/prefill_tile.cuh"

namespace ingine::arch::qwen35moe::kernels {
namespace {

namespace pf = prefill;

// One block owns 64 output rows and MT tokens. blockIdx.x is the token tile so that the token blocks of one
// row tile are scheduled back to back and every one after the first hits the same weight tile in L2.
template <int WT, int MT, bool MMA, bool FP4 = false>
__global__ __launch_bounds__(pf::kThreads) void dense_kernel(const std::uint8_t* __restrict__ w,
                                                            const std::uint8_t* __restrict__ s, float scale,
                                                            int n_rows, int k, const float* __restrict__ x,
                                                            float* __restrict__ y, int x_stride, int y_stride,
                                                            int m, float act_scale) {
  INGINE_BATCH_E2M1_TABLE(s_lut, pf::kThreads);
  __shared__ __align__(16) char smem[pf::smem_bytes<WT, MT, MMA, pf::kKT, pf::kNT, FP4>()];
  const int n0 = blockIdx.y * pf::kNT;
  const pf::DenseRows rows{x, y, x_stride, y_stride, m, int(blockIdx.x) * MT};
  pf::tile_gemm<WT, MT, MMA, pf::DenseRows, pf::kKT, 0, 0, pf::kNT, false, FP4>(smem, w, s, scale, n_rows, k, n0,
                                                                               rows, lut, act_scale);
}

template <int MT>
cudaError_t launch_mt(const PrefillGemmArgs& args, int x_stride, int y_stride, cudaStream_t stream) {
  const int n_rows = args.rows;
  const int k = args.cols;
  const int m = args.m;
  const dim3 grid((m + MT - 1) / MT, (n_rows + pf::kNT - 1) / pf::kNT);
  const auto* w = static_cast<const std::uint8_t*>(args.w);
  const bool mma = args.mode != PrefillGemm::Ffma;
  const bool fp4 = args.mode == PrefillGemm::Fp4Mma;

  switch (args.type) {
    case PrefillWeight::Fp8:
      if (mma) {
        dense_kernel<pf::kTypeFp8, MT, true><<<grid, pf::kThreads, 0, stream>>>(
            w, nullptr, args.scale, n_rows, k, args.x, args.y, x_stride, y_stride, m, 1.0f);
      } else {
        dense_kernel<pf::kTypeFp8, MT, false><<<grid, pf::kThreads, 0, stream>>>(
            w, nullptr, args.scale, n_rows, k, args.x, args.y, x_stride, y_stride, m, 1.0f);
      }
      break;
    case PrefillWeight::Nvfp4:
      if (fp4) {
        dense_kernel<pf::kTypeNvfp4, MT, true, true><<<grid, pf::kThreads, 0, stream>>>(
            w, args.scales, args.scale, n_rows, k, args.x, args.y, x_stride, y_stride, m, args.input_scale);
      } else if (mma) {
        dense_kernel<pf::kTypeNvfp4, MT, true><<<grid, pf::kThreads, 0, stream>>>(
            w, args.scales, args.scale, n_rows, k, args.x, args.y, x_stride, y_stride, m, 1.0f);
      } else {
        dense_kernel<pf::kTypeNvfp4, MT, false><<<grid, pf::kThreads, 0, stream>>>(
            w, args.scales, args.scale, n_rows, k, args.x, args.y, x_stride, y_stride, m, 1.0f);
      }
      break;
    default:
      if (mma) {
        dense_kernel<pf::kTypeBf16, MT, true><<<grid, pf::kThreads, 0, stream>>>(
            w, nullptr, args.scale, n_rows, k, args.x, args.y, x_stride, y_stride, m, 1.0f);
      } else {
        dense_kernel<pf::kTypeBf16, MT, false><<<grid, pf::kThreads, 0, stream>>>(
            w, nullptr, args.scale, n_rows, k, args.x, args.y, x_stride, y_stride, m, 1.0f);
      }
      break;
  }
  return cudaGetLastError();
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
  if (args.x_stride && args.x_stride < args.cols) return cudaErrorInvalidValue;
  if (args.y_stride && args.y_stride < args.rows) return cudaErrorInvalidValue;
  const int x_stride = args.x_stride ? args.x_stride : args.cols;
  const int y_stride = args.y_stride ? args.y_stride : args.rows;
  // A tail chunk of at most 32 rows runs the half tile: a 64-token tile would compute the other half to
  // nowhere, which at M = 8 is 8x the arithmetic of the chunk.
  if (args.m <= 32) return launch_mt<32>(args, x_stride, y_stride, stream);
  return launch_mt<64>(args, x_stride, y_stride, stream);
}

}  // namespace ingine::arch::qwen35moe::kernels
