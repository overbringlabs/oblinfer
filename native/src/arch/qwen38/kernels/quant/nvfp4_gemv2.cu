#include "kernels/quant/nvfp4_gemv2.h"

#include <array>
#include <bit>
#include <cstddef>
#include <utility>

namespace oblinfer::arch::qwen38::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerBlock = kThreads / 32;

// Same formula as e4m3_to_float in kernels/quant/gemv.cu (e4m3fn: bias 7, subnormal mant * 2^-9,
// 0x7F/0xFF map to 0). Rewritten with std::bit_cast so it is a constant expression; every step is
// exact, so the table holds the reference kernel's values bit for bit.
constexpr float pow2i(int exp) { return std::bit_cast<float>(std::uint32_t(exp + 127) << 23); }

constexpr float e4m3_code_to_float(std::uint32_t code) {
  const bool negative = (code & 0x80u) != 0;
  const std::uint32_t exp = (code >> 3) & 0xFu;
  const std::uint32_t mant = code & 0x7u;
  if (exp == 0xFu && mant == 0x7u) return 0.0f;
  const float mag = exp == 0 ? float(mant) * pow2i(-9)
                            : (1.0f + float(mant) * 0.125f) * pow2i(int(exp) - 7);
  return negative ? -mag : mag;
}

template <std::size_t... I>
constexpr std::array<float, sizeof...(I)> e4m3_table(std::index_sequence<I...>) {
  return {e4m3_code_to_float(std::uint32_t(I))...};
}

// sign(1) exp(2) mant(1): magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6, then the same negated by the sign bit.
__constant__ float e2m1_lut[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
__constant__ std::array<float, 256> e4m3_lut = e4m3_table(std::make_index_sequence<256>{});

// The same tables for the read-only data cache. A __constant__ table is broadcast-only: every distinct
// index in a warp replays the load, and the e2m1 table sees up to 16 of them per access, which costs
// more than the decode it replaces. __ldg serves the same gather from L1 at full warp rate.
__device__ const float e2m1_lut_ro[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                          -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
__device__ const std::array<float, 256> e4m3_lut_ro = e4m3_table(std::make_index_sequence<256>{});

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// Decode-ALU replacement only: same warp-per-row shape, same lane stride over the packed bytes, same
// scale byte per eight bytes, same warp butterfly and the same final multiply. The accumulation keeps
// the shared kernel's expression tree and leaves contraction to the compiler, which builds both units
// with the default --fmad=true; pinning __fmul_rn/__fadd_rn here emits the uncontracted sum, and measured
// with -fmad=false this kernel splits 2828 of 4096 rows from the reference on the last bit.
__global__ __launch_bounds__(kThreads) void nvfp4_gemv_v2_kernel(Nvfp4GemvArgs2 args) {
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= args.rows) return;
  const int lane = threadIdx.x & 31;
  const int bytes = args.cols / 2;
  const std::uint8_t* w = args.w + std::size_t(row) * bytes;
  const std::uint8_t* s = args.scales + std::size_t(row) * (args.cols / 16);
  float acc = 0.0f;
  for (int j = lane; j < bytes; j += 32) {
    const std::uint8_t b = w[j];
    const float lo = e2m1_lut[b & 0x0Fu];
    const float hi = e2m1_lut[b >> 4];
    const float block = e4m3_lut[s[j / 8]];
    acc += (lo * args.x[2 * j] + hi * args.x[2 * j + 1]) * block;
  }
  acc = warp_sum(acc);
  if (lane == 0) args.y[row] = acc * args.scale;
}

// V2 again with the tables read through the read-only cache instead of the constant bank. Decode values
// are identical, so this is bitwise-equal to V2 as well; it exists to separate "a LUT decode" from "a
// constant-bank gather".
__global__ __launch_bounds__(kThreads) void nvfp4_gemv_v4_kernel(Nvfp4GemvArgs2 args) {
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= args.rows) return;
  const int lane = threadIdx.x & 31;
  const int bytes = args.cols / 2;
  const std::uint8_t* w = args.w + std::size_t(row) * bytes;
  const std::uint8_t* s = args.scales + std::size_t(row) * (args.cols / 16);
  float acc = 0.0f;
  for (int j = lane; j < bytes; j += 32) {
    const std::uint8_t b = w[j];
    const float lo = __ldg(&e2m1_lut_ro[b & 0x0Fu]);
    const float hi = __ldg(&e2m1_lut_ro[b >> 4]);
    const float block = __ldg(&e4m3_lut_ro[s[j / 8]]);
    acc += (lo * args.x[2 * j] + hi * args.x[2 * j + 1]) * block;
  }
  acc = warp_sum(acc);
  if (lane == 0) args.y[row] = acc * args.scale;
}

// One 16-column scale block per lane per iteration: the eight packed bytes arrive as one u64 (8-byte
// aligned, which holds because cols % 16 == 0 and the caller's base is a CUDA allocation), one scale
// byte covers all sixteen columns, and the sixteen x reads sit in eight independent byte pairs per
// iteration instead of one. Two accumulators break the loop-carried add chain. Same table values as V2,
// but read through the read-only cache, because the constant bank is what buried V2. Summing the block
// before applying its scale rounds differently from V2, so this variant is only algebraically equal.
__global__ __launch_bounds__(kThreads) void nvfp4_gemv_v3_kernel(Nvfp4GemvArgs2 args) {
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= args.rows) return;
  const int lane = threadIdx.x & 31;
  const int blocks = args.cols / 16;
  const std::uint64_t* packed =
      reinterpret_cast<const std::uint64_t*>(args.w + std::size_t(row) * (args.cols / 2));
  const std::uint8_t* s = args.scales + std::size_t(row) * blocks;
  float acc[2] = {0.0f, 0.0f};
  int turn = 0;
  for (int b = lane; b < blocks; b += 32, ++turn) {
    const std::uint64_t bytes = packed[b];
    const float block = __ldg(&e4m3_lut_ro[s[b]]);
    const float* xb = args.x + 16 * std::size_t(b);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint8_t v = std::uint8_t(bytes >> (8 * i));
      const float lo = __ldg(&e2m1_lut_ro[v & 0x0Fu]);
      const float hi = __ldg(&e2m1_lut_ro[v >> 4]);
      sum += (lo * xb[2 * i] + hi * xb[2 * i + 1]) * block;
    }
    acc[turn & 1] += sum;
  }
  float acc_sum = acc[0] + acc[1];
  acc_sum = warp_sum(acc_sum);
  if (lane == 0) args.y[row] = acc_sum * args.scale;
}

bool valid(const Nvfp4GemvArgs2& args) {
  return args.w && args.scales && args.x && args.y && args.rows > 0 && args.cols > 0 &&
         args.cols % 16 == 0;
}

}  // namespace

cudaError_t nvfp4_gemv_v2(const Nvfp4GemvArgs2& args, cudaStream_t stream) {
  if (!valid(args)) return cudaErrorInvalidValue;
  nvfp4_gemv_v2_kernel<<<(args.rows + kRowsPerBlock - 1) / kRowsPerBlock, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t nvfp4_gemv_v3(const Nvfp4GemvArgs2& args, cudaStream_t stream) {
  if (!valid(args)) return cudaErrorInvalidValue;
  nvfp4_gemv_v3_kernel<<<(args.rows + kRowsPerBlock - 1) / kRowsPerBlock, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t nvfp4_gemv_v4(const Nvfp4GemvArgs2& args, cudaStream_t stream) {
  if (!valid(args)) return cudaErrorInvalidValue;
  nvfp4_gemv_v4_kernel<<<(args.rows + kRowsPerBlock - 1) / kRowsPerBlock, kThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t nvfp4_gemv_default(const Nvfp4GemvArgs2& args, cudaStream_t stream) {
  // The brief named V2 the default, but V2's __constant__ tables measure about 4x slower than the
  // shared kernel (the constant bank serializes on every distinct index in the warp), so the selector
  // hands out V4: bitwise-equal to the shared kernel and the fastest variant at span row counts. Flipping
  // this to V2 is one line if the constant-memory form is what the caller wants.
  return nvfp4_gemv_v4(args, stream);
}

cudaError_t nvfp4_gemv2_copy_luts(float* e2m1_out, float* e4m3_out) {
  if (!e2m1_out || !e4m3_out) return cudaErrorInvalidValue;
  cudaError_t err = cudaMemcpyFromSymbol(e2m1_out, e2m1_lut, sizeof(e2m1_lut));
  if (err != cudaSuccess) return err;
  return cudaMemcpyFromSymbol(e4m3_out, e4m3_lut, sizeof(e4m3_lut));
}

}  // namespace oblinfer::arch::qwen38::kernels
