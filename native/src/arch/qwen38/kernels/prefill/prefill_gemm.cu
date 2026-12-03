#include "arch/qwen38/kernels/prefill/prefill_gemm.h"

#include <algorithm>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "arch/qwen38/kernels/prefill/prefill_tile.cuh"

namespace oblinfer::arch::qwen38::kernels {
namespace {

namespace pf = prefill;

constexpr int dense_mt(int m) { return m <= 32 ? 32 : 64; }

constexpr int kSplitMax = 16;
constexpr int kSplitWave = 64;
__device__ float g_split_partial[kSplitMax][PREFILL_MAX_M][pf::kNT];

// ============================================================================
// Fast Occ-2 Tensor-Core Prefill Kernels (sm_120a)
//   1. fast_nvfp4_f16_kernel: W4A16 HMMA.16816.F32.F16, hw cvt.rn.f16x2.e2m1x2,
//      cp.async.cg/ca pipelined, XOR-swizzled A + ldmatrix.x4, 2 CTAs/SM.
//   2. fast_fp8_f16_kernel:   W8A16 HMMA.16816.F32.F16, hw cvt.rn.f16x2.e4m3x2,
//      cp.async.cg pipelined, XOR-swizzled A + ldmatrix.x4, 2 CTAs/SM.
//   3. fast_fp8_qmma_kernel:  W8A8 QMMA.16832.F32.E4M3.E4M3, cp.async.cg
//      pipelined, XOR-swizzled A & W + ldmatrix.x4 (both A and B!), 2 CTAs/SM.
//   4. fast_nvfp4_tc_kernel:  W4A4 mxf4nvf4.block_scale.m16n8k64.e2m1, cp.async
//      pipelined, XOR-swizzled A & W + ldmatrix.x4 (both A and B!), 2 CTAs/SM.
// ============================================================================

__device__ __forceinline__ std::uint32_t fast_smem_u32(const void* p) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void fast_cp16(std::uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void fast_cp8(std::uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void fast_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void fast_cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void fast_ldmatrix_x4(std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2,
                                                 std::uint32_t& r3, std::uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void fast_mma_f16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                             std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void fast_e2m1x2_pair(std::uint32_t b0, std::uint32_t b1, std::uint32_t& h0,
                                                 std::uint32_t& h1) {
  const std::uint16_t packed = static_cast<std::uint16_t>((b0 & 0xffu) | ((b1 & 0xffu) << 8));
  asm("{\n"
      ".reg .b8 x0, x1;\n"
      "mov.b16 {x0, x1}, %2;\n"
      "cvt.rn.f16x2.e2m1x2 %0, x0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, x1;\n"
      "}"
      : "=r"(h0), "=r"(h1)
      : "h"(packed));
}

__device__ __forceinline__ std::uint32_t fast_e4m3x2_f16(std::uint16_t pair) {
  std::uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(pair));
  return r;
}

// XOR swizzle for 16-byte chunks: KCH chunks per row (power of 2: 4 or 8).
template <int KCH>
__device__ __forceinline__ std::uint32_t swz16_byte(int r, int c) {
  return std::uint32_t((r * KCH + (c ^ (r & (KCH - 1)))) << 4);
}

// ---- Pre-staging kernels (1 pass over x) ------------------------------------

__global__ __launch_bounds__(256) void stage_f16_kernel(const float* __restrict__ x, __half* __restrict__ dst,
                                                        int m, int cols, int x_stride) {
  const int tid = blockIdx.x * 256 + threadIdx.x;
  const int total = m * (cols >> 3);  // 8 floats per thread
  if (tid >= total) return;
  const int c8 = cols >> 3;
  const int row = tid / c8;
  const int col = (tid - row * c8) << 3;
  const float* src = x + std::size_t(row) * x_stride + col;
  const float4 a = *reinterpret_cast<const float4*>(src);
  const float4 b = *reinterpret_cast<const float4*>(src + 4);
  const __half2 h0 = __floats2half2_rn(a.x, a.y);
  const __half2 h1 = __floats2half2_rn(a.z, a.w);
  const __half2 h2 = __floats2half2_rn(b.x, b.y);
  const __half2 h3 = __floats2half2_rn(b.z, b.w);
  *reinterpret_cast<uint4*>(dst + std::size_t(row) * cols + col) =
      make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                 *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
}

__global__ __launch_bounds__(256) void stage_fp8_kernel(const float* __restrict__ x, std::uint8_t* __restrict__ dst,
                                                        int m, int cols, int x_stride, float inv_scale) {
  const int tid = blockIdx.x * 256 + threadIdx.x;
  const int total = m * (cols >> 4);  // 16 floats -> 16 e4m3 bytes per thread
  if (tid >= total) return;
  const int c16 = cols >> 4;
  const int row = tid / c16;
  const int col = (tid - row * c16) << 4;
  const float* src = x + std::size_t(row) * x_stride + col;
  std::uint32_t out[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float4 v = *reinterpret_cast<const float4*>(src + q * 4);
    std::uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v.y * inv_scale), "f"(v.x * inv_scale));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v.w * inv_scale), "f"(v.z * inv_scale));
    out[q] = std::uint32_t(lo) | (std::uint32_t(hi) << 16);
  }
  *reinterpret_cast<uint4*>(dst + std::size_t(row) * cols + col) = make_uint4(out[0], out[1], out[2], out[3]);
}

__global__ __launch_bounds__(256) void stage_fp4_kernel(const float* __restrict__ x, std::uint8_t* __restrict__ dst_q,
                                                        std::uint8_t* __restrict__ dst_s, int m, int cols,
                                                        int x_stride, float inv_scale) {
  const int tid = blockIdx.x * 256 + threadIdx.x;
  const int c16 = cols >> 4;  // 16-col blocks
  const int total = m * c16;
  if (tid >= total) return;
  const int row = tid / c16;
  const int grp = tid - row * c16;
  const float* src = x + std::size_t(row) * x_stride + (grp << 4);
  std::uint32_t qwords[2];
  std::uint8_t sc = 0;
  pf::x16_fp4(src, inv_scale, qwords, &sc);
  *reinterpret_cast<uint2*>(dst_q + std::size_t(row) * (cols >> 1) + (grp << 3)) = make_uint2(qwords[0], qwords[1]);
  dst_s[std::size_t(row) * c16 + grp] = sc;
}

// ---- Kernel 1: Fast W4A16 (NVFP4 weights x FP16 activations -> FP32) --------
// TM = 32 or 64, TN = 128, BK = 64, WK = 128 (R = 2), AS = 3, WS = 2.
// Smem: 3*(64*128) + 2*(128*80) + 2*(128*8) = 24576 + 20480 + 2048 = 47104 B <= 50688 B (2 CTAs/SM).
template <int TM, bool HAS_A_F16>
__global__ __launch_bounds__(256, 2) void fast_nvfp4_f16_kernel(
    const std::uint8_t* __restrict__ w, const std::uint8_t* __restrict__ s, float scale, int n_rows, int k,
    const float* __restrict__ x_f32, const __half* __restrict__ a_f16, float* __restrict__ y, int x_stride,
    int y_stride, int m) {
  constexpr int TN = 128;
  constexpr int BK = 64;
  constexpr int WK = 128;
  constexpr int KCH = BK / 8;  // 8 (16-byte chunks per A row)
  constexpr int AS = HAS_A_F16 ? 3 : 2;
  constexpr int WS = 2;
  constexpr int WCODE = WK / 2;   // 64 bytes
  constexpr int WSTRIDE = WCODE + 16;  // 80 bytes
  constexpr int A_BYTES = TM * BK * 2;
  constexpr int W_BYTES = TN * WSTRIDE;
  constexpr int SC_BYTES = TN * 8;
  constexpr int MT_TILES = TM / 16;

  __shared__ __align__(128) unsigned char smem[AS * A_BYTES + WS * W_BYTES + WS * SC_BYTES];
  unsigned char* const a_smem = smem;
  unsigned char* const w_smem = a_smem + AS * A_BYTES;
  unsigned char* const sc_smem = w_smem + WS * W_BYTES;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int m0 = int(blockIdx.x) * TM;
  const int n0 = int(blockIdx.y) * TN;
  const int w_row_bytes = k >> 1;
  const int s_row_bytes = k >> 4;
  const int ks_total = k / BK;

  const std::uint32_t a_base_u32 = fast_smem_u32(a_smem);
  const std::uint32_t w_base_u32 = fast_smem_u32(w_smem);
  const std::uint32_t sc_base_u32 = fast_smem_u32(sc_smem);

  auto load_a = [&](int ks) {
    const int slot = ks % AS;
    const int k0 = ks * BK;
    if constexpr (HAS_A_F16) {
      const std::uint32_t dst_slot = a_base_u32 + slot * A_BYTES;
#pragma unroll
      for (int i = 0; i < (TM * KCH) / 256; ++i) {
        const int id = tid + i * 256;
        const int r = id >> 3;
        const int ch = id & 7;
        const int gr = m0 + r;
        const __half* src = a_f16 + std::size_t(gr < m ? gr : (m - 1)) * k + k0 + (ch << 3);
        fast_cp16(dst_slot + swz16_byte<KCH>(r, ch), src);
      }
    } else {
      unsigned char* const dst_slot = a_smem + slot * A_BYTES;
#pragma unroll
      for (int i = 0; i < (TM * KCH) / 256; ++i) {
        const int id = tid + i * 256;
        const int r = id >> 3;
        const int ch = id & 7;
        const int gr = m0 + r;
        uint4 pkt = make_uint4(0, 0, 0, 0);
        if (gr < m) {
          const float* src = x_f32 + std::size_t(gr) * x_stride + k0 + (ch << 3);
          const float4 f0 = *reinterpret_cast<const float4*>(src);
          const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
          const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
          const __half2 h1 = __floats2half2_rn(f0.z, f0.w);
          const __half2 h2 = __floats2half2_rn(f1.x, f1.y);
          const __half2 h3 = __floats2half2_rn(f1.z, f1.w);
          pkt = make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                           *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
        }
        *reinterpret_cast<uint4*>(dst_slot + swz16_byte<KCH>(r, ch)) = pkt;
      }
    }
  };

  auto load_w = [&](int chunk) {
    const int slot = chunk % WS;
    const std::uint32_t ws_u32 = w_base_u32 + slot * W_BYTES;
    const int w_off = chunk * WCODE;
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // 128 rows * 4 chunks / 256 threads = 2
      const int id = tid + i * 256;
      const int r = id >> 2;
      const int ch = id & 3;
      const int gr = n0 + r;
      if (gr < n_rows) {
        fast_cp16(ws_u32 + r * WSTRIDE + (ch << 4), w + std::size_t(gr) * w_row_bytes + w_off + (ch << 4));
      }
    }
    if (tid < TN && n0 + tid < n_rows) {
      fast_cp8(sc_base_u32 + slot * SC_BYTES + tid * 8, s + std::size_t(n0 + tid) * s_row_bytes + chunk * 8);
    }
  };

  auto issue = [&](int j) {
    if (j < ks_total) {
      if ((j & 1) == 0) load_w(j >> 1);
      if constexpr (HAS_A_F16) load_a(j);
    }
    fast_cp_commit();
  };

  if constexpr (HAS_A_F16) {
#pragma unroll
    for (int j = 0; j < AS - 1; ++j) issue(j);
  } else {
    load_w(0);
    fast_cp_commit();
  }

  float acc[MT_TILES][2][4];
#pragma unroll
  for (int mt = 0; mt < MT_TILES; ++mt)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

#pragma unroll 1
  for (int ks = 0; ks < ks_total; ++ks) {
    if constexpr (HAS_A_F16) {
      fast_cp_wait<AS - 2>();
      __syncthreads();
      issue(ks + AS - 1);
    } else {
      load_a(ks);
      if ((ks & 1) == 0) {
        fast_cp_wait<0>();
        __syncthreads();
        if (ks + 2 < ks_total) {
          load_w((ks >> 1) + 1);
          fast_cp_commit();
        }
      } else {
        __syncthreads();
      }
    }

    const std::uint32_t a_slot = a_base_u32 + (ks % AS) * A_BYTES;
    const int w_slot = (ks >> 1) % WS;
    const int sub = ks & 1;
    const unsigned char* const ws = w_smem + w_slot * W_BYTES;
    const unsigned char* const scs = sc_smem + w_slot * SC_BYTES;

    // Pre-decode this step's 4 k16 block scales per N-tile to f16x2
    std::uint32_t sc_h2[2][2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int row = warp * 16 + nt * 8 + g;
      const std::uint32_t s4 = *reinterpret_cast<const std::uint32_t*>(scs + row * 8 + sub * 4);
      sc_h2[nt][0] = fast_e4m3x2_f16(static_cast<std::uint16_t>(s4 & 0xffffu));
      sc_h2[nt][1] = fast_e4m3x2_f16(static_cast<std::uint16_t>(s4 >> 16));
    }

    const int kbase = sub * BK;
    auto decode_kk = [&](int kk, std::uint32_t (&b)[2][2]) {
      const int kc = kbase + kk * 16;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int row = warp * 16 + nt * 8 + g;
        const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * WSTRIDE + (kc >> 1));
        const std::uint32_t b0 = (wd.x >> (8 * c)) & 0xffu;
        const std::uint32_t b1 = (wd.y >> (8 * c)) & 0xffu;
        std::uint32_t h0, h1;
        fast_e2m1x2_pair(b0, b1, h0, h1);
        const __half2 sp = *reinterpret_cast<const __half2*>(&sc_h2[nt][kk >> 1]);
        const __half2 sh = (kk & 1) ? __high2half2(sp) : __low2half2(sp);
        const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sh);
        const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sh);
        b[nt][0] = *reinterpret_cast<const std::uint32_t*>(&p0);
        b[nt][1] = *reinterpret_cast<const std::uint32_t*>(&p1);
      }
    };

    std::uint32_t b[2][2];
    decode_kk(0, b);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      std::uint32_t a[MT_TILES][4];
#pragma unroll
      for (int mt = 0; mt < MT_TILES; ++mt) {
        fast_ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                         a_slot + swz16_byte<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
      }
#pragma unroll
      for (int mt = 0; mt < MT_TILES; ++mt) {
        fast_mma_f16(acc[mt][0], a[mt], b[0][0], b[0][1]);
        fast_mma_f16(acc[mt][1], a[mt], b[1][0], b[1][1]);
      }
      if (kk + 1 < 4) decode_kk(kk + 1, b);
    }
    if constexpr (!HAS_A_F16) {
      if ((ks & 1) == 1) __syncthreads();  // ensure ws read done before next load_w overwrites slot
    }
  }
  fast_cp_wait<0>();

  // Epilogue: vectorized float2 stores where aligned
  const int row_base = n0 + warp * 16;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int r_out = row_base + nt * 8 + 2 * c;
    if (r_out >= n_rows) continue;
    const bool pair_ok = (r_out + 1 < n_rows) && ((y_stride & 1) == 0);
#pragma unroll
    for (int mt = 0; mt < MT_TILES; ++mt) {
      const int t_lo = m0 + mt * 16 + g;
      if (t_lo < m) {
        float* const yo = y + std::size_t(t_lo) * y_stride + r_out;
        if (pair_ok) {
          *reinterpret_cast<float2*>(yo) = make_float2(acc[mt][nt][0] * scale, acc[mt][nt][1] * scale);
        } else {
          yo[0] = acc[mt][nt][0] * scale;
          if (r_out + 1 < n_rows) yo[1] = acc[mt][nt][1] * scale;
        }
      }
      const int t_hi = t_lo + 8;
      if (t_hi < m) {
        float* const yh = y + std::size_t(t_hi) * y_stride + r_out;
        if (pair_ok) {
          *reinterpret_cast<float2*>(yh) = make_float2(acc[mt][nt][2] * scale, acc[mt][nt][3] * scale);
        } else {
          yh[0] = acc[mt][nt][2] * scale;
          if (r_out + 1 < n_rows) yh[1] = acc[mt][nt][3] * scale;
        }
      }
    }
  }
}

// ---- Kernel 2: Fast W8A16 (FP8 e4m3 weights x FP16 activations -> FP32) -----
// TM = 32 or 64, TN = 128, BK = 64, AS = 2, WS = 2.
// Smem: 2*(64*128) + 2*(128*80) = 16384 + 20480 = 36864 B <= 50688 B (2 CTAs/SM).
template <int TM, bool HAS_A_F16>
__global__ __launch_bounds__(256, 2) void fast_fp8_f16_kernel(
    const std::uint8_t* __restrict__ w, float scale, int n_rows, int k, const float* __restrict__ x_f32,
    const __half* __restrict__ a_f16, float* __restrict__ y, int x_stride, int y_stride, int m) {
  constexpr int TN = 128;
  constexpr int BK = 64;
  constexpr int KCH = BK / 8;     // 8
  constexpr int AS = 2;
  constexpr int WS = 2;
  constexpr int WSTRIDE = BK + 16;  // 80 bytes
  constexpr int A_BYTES = TM * BK * 2;
  constexpr int W_BYTES = TN * WSTRIDE;
  constexpr int MT_TILES = TM / 16;

  __shared__ __align__(128) unsigned char smem[AS * A_BYTES + WS * W_BYTES];
  unsigned char* const a_smem = smem;
  unsigned char* const w_smem = a_smem + AS * A_BYTES;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int m0 = int(blockIdx.x) * TM;
  const int n0 = int(blockIdx.y) * TN;
  const int ks_total = k / BK;

  const std::uint32_t a_base_u32 = fast_smem_u32(a_smem);
  const std::uint32_t w_base_u32 = fast_smem_u32(w_smem);

  auto load_a = [&](int ks) {
    const int slot = ks % AS;
    const int k0 = ks * BK;
    if constexpr (HAS_A_F16) {
      const std::uint32_t dst_slot = a_base_u32 + slot * A_BYTES;
#pragma unroll
      for (int i = 0; i < (TM * KCH) / 256; ++i) {
        const int id = tid + i * 256;
        const int r = id >> 3;
        const int ch = id & 7;
        const int gr = m0 + r;
        const __half* src = a_f16 + std::size_t(gr < m ? gr : (m - 1)) * k + k0 + (ch << 3);
        fast_cp16(dst_slot + swz16_byte<KCH>(r, ch), src);
      }
    } else {
      unsigned char* const dst_slot = a_smem + slot * A_BYTES;
#pragma unroll
      for (int i = 0; i < (TM * KCH) / 256; ++i) {
        const int id = tid + i * 256;
        const int r = id >> 3;
        const int ch = id & 7;
        const int gr = m0 + r;
        uint4 pkt = make_uint4(0, 0, 0, 0);
        if (gr < m) {
          const float* src = x_f32 + std::size_t(gr) * x_stride + k0 + (ch << 3);
          const float4 f0 = *reinterpret_cast<const float4*>(src);
          const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
          const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
          const __half2 h1 = __floats2half2_rn(f0.z, f0.w);
          const __half2 h2 = __floats2half2_rn(f1.x, f1.y);
          const __half2 h3 = __floats2half2_rn(f1.z, f1.w);
          pkt = make_uint4(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1),
                           *reinterpret_cast<const unsigned*>(&h2), *reinterpret_cast<const unsigned*>(&h3));
        }
        *reinterpret_cast<uint4*>(dst_slot + swz16_byte<KCH>(r, ch)) = pkt;
      }
    }
  };

  auto load_w = [&](int ks) {
    const int slot = ks % WS;
    const std::uint32_t ws_u32 = w_base_u32 + slot * W_BYTES;
    const int k0 = ks * BK;
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // 128 rows * 4 chunks of 16B / 256 threads = 2
      const int id = tid + i * 256;
      const int r = id >> 2;
      const int ch = id & 3;
      const int gr = n0 + r;
      if (gr < n_rows) {
        fast_cp16(ws_u32 + r * WSTRIDE + (ch << 4), w + std::size_t(gr) * k + k0 + (ch << 4));
      }
    }
  };

  auto issue = [&](int j) {
    if (j < ks_total) {
      load_w(j);
      if constexpr (HAS_A_F16) load_a(j);
    }
    fast_cp_commit();
  };

  issue(0);

  float acc[MT_TILES][2][4];
#pragma unroll
  for (int mt = 0; mt < MT_TILES; ++mt)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

#pragma unroll 1
  for (int ks = 0; ks < ks_total; ++ks) {
    if constexpr (!HAS_A_F16) load_a(ks);
    fast_cp_wait<0>();
    __syncthreads();
    if (ks + 1 < ks_total) issue(ks + 1);

    const std::uint32_t a_slot = a_base_u32 + (ks % AS) * A_BYTES;
    const unsigned char* const ws = w_smem + (ks % WS) * W_BYTES;

    auto decode_kk = [&](int kk, std::uint32_t (&b)[2][2]) {
      const int kc = kk * 16;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int row = warp * 16 + nt * 8 + g;
        const uint4 q = *reinterpret_cast<const uint4*>(ws + row * WSTRIDE + kc);
        const std::uint32_t w0 = (c >> 1) ? q.y : q.x;
        const std::uint32_t w1 = (c >> 1) ? q.w : q.z;
        b[nt][0] = fast_e4m3x2_f16(static_cast<std::uint16_t>(w0 >> (16 * (c & 1))));
        b[nt][1] = fast_e4m3x2_f16(static_cast<std::uint16_t>(w1 >> (16 * (c & 1))));
      }
    };

    std::uint32_t b[2][2];
    decode_kk(0, b);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      std::uint32_t a[MT_TILES][4];
#pragma unroll
      for (int mt = 0; mt < MT_TILES; ++mt) {
        fast_ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                         a_slot + swz16_byte<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
      }
#pragma unroll
      for (int mt = 0; mt < MT_TILES; ++mt) {
        fast_mma_f16(acc[mt][0], a[mt], b[0][0], b[0][1]);
        fast_mma_f16(acc[mt][1], a[mt], b[1][0], b[1][1]);
      }
      if (kk + 1 < 4) decode_kk(kk + 1, b);
    }
    __syncthreads();
  }
  fast_cp_wait<0>();

  const int row_base = n0 + warp * 16;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int r_out = row_base + nt * 8 + 2 * c;
    if (r_out >= n_rows) continue;
    const bool pair_ok = (r_out + 1 < n_rows) && ((y_stride & 1) == 0);
#pragma unroll
    for (int mt = 0; mt < MT_TILES; ++mt) {
      const int t_lo = m0 + mt * 16 + g;
      if (t_lo < m) {
        float* const yo = y + std::size_t(t_lo) * y_stride + r_out;
        if (pair_ok) {
          *reinterpret_cast<float2*>(yo) = make_float2(acc[mt][nt][0] * scale, acc[mt][nt][1] * scale);
        } else {
          yo[0] = acc[mt][nt][0] * scale;
          if (r_out + 1 < n_rows) yo[1] = acc[mt][nt][1] * scale;
        }
      }
      const int t_hi = t_lo + 8;
      if (t_hi < m) {
        float* const yh = y + std::size_t(t_hi) * y_stride + r_out;
        if (pair_ok) {
          *reinterpret_cast<float2*>(yh) = make_float2(acc[mt][nt][2] * scale, acc[mt][nt][3] * scale);
        } else {
          yh[0] = acc[mt][nt][2] * scale;
          if (r_out + 1 < n_rows) yh[1] = acc[mt][nt][3] * scale;
        }
      }
    }
  }
}

// ---- Kernel 3: Fast Native FP8 QMMA (m16n8k32.e4m3.e4m3, 2x opcode rate) ----
// TM = 32 or 64, TN = 128, BK = 64 (4 x 16B chunks/row), AS = 3, WS = 3.
// Smem: 3*(64*64) + 3*(128*64) = 12288 + 24576 = 36864 B <= 50688 B (2 CTAs/SM).
// Both A and B use XOR-swizzled ldmatrix.x4 — ZERO weight decode, 1 ldmatrix for both N-tiles!
template <int TM, bool HAS_A_FP8>
__global__ __launch_bounds__(256, 2) void fast_fp8_qmma_kernel(
    const std::uint8_t* __restrict__ w, float out_scale, int n_rows, int k, const float* __restrict__ x_f32,
    const std::uint8_t* __restrict__ a_fp8, float inv_act_scale, float* __restrict__ y, int x_stride,
    int y_stride, int m) {
  constexpr int TN = 128;
  constexpr int BK = 64;
  constexpr int KCH = BK / 16;  // 4 chunks of 16 bytes per row
  constexpr int AS = HAS_A_FP8 ? 3 : 2;
  constexpr int WS = 3;
  constexpr int A_BYTES = TM * BK;
  constexpr int W_BYTES = TN * BK;
  constexpr int MT_TILES = TM / 16;

  __shared__ __align__(128) unsigned char smem[AS * A_BYTES + WS * W_BYTES];
  unsigned char* const a_smem = smem;
  unsigned char* const w_smem = a_smem + AS * A_BYTES;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int m0 = int(blockIdx.x) * TM;
  const int n0 = int(blockIdx.y) * TN;
  const int ks_total = k / BK;

  const std::uint32_t a_base_u32 = fast_smem_u32(a_smem);
  const std::uint32_t w_base_u32 = fast_smem_u32(w_smem);

  auto load_a = [&](int ks) {
    const int slot = ks % AS;
    const int k0 = ks * BK;
    if constexpr (HAS_A_FP8) {
      const std::uint32_t dst_slot = a_base_u32 + slot * A_BYTES;
      if (tid < TM * KCH) {  // TM=64 -> 256 chunks = 1 per thread; TM=32 -> 128 chunks
        const int r = tid >> 2;
        const int ch = tid & 3;
        const int gr = m0 + r;
        const std::uint8_t* src = a_fp8 + std::size_t(gr < m ? gr : (m - 1)) * k + k0 + (ch << 4);
        fast_cp16(dst_slot + swz16_byte<KCH>(r, ch), src);
      }
    } else {
      unsigned char* const dst_slot = a_smem + slot * A_BYTES;
      if (tid < TM * KCH) {
        const int r = tid >> 2;
        const int ch = tid & 3;
        const int gr = m0 + r;
        std::uint32_t out[4] = {0, 0, 0, 0};
        if (gr < m) {
          const float* src = x_f32 + std::size_t(gr) * x_stride + k0 + (ch << 4);
          pf::x16_e4m3(src, inv_act_scale, out);
        }
        *reinterpret_cast<uint4*>(dst_slot + swz16_byte<KCH>(r, ch)) = make_uint4(out[0], out[1], out[2], out[3]);
      }
    }
  };

  auto load_w = [&](int ks) {
    const int slot = ks % WS;
    const std::uint32_t ws_u32 = w_base_u32 + slot * W_BYTES;
    const int k0 = ks * BK;
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // 128 * 4 / 256 = 2
      const int id = tid + i * 256;
      const int r = id >> 2;
      const int ch = id & 3;
      const int gr = n0 + r;
      if (gr < n_rows) {
        fast_cp16(ws_u32 + swz16_byte<KCH>(r, ch), w + std::size_t(gr) * k + k0 + (ch << 4));
      }
    }
  };

  auto issue = [&](int j) {
    if (j < ks_total) {
      load_w(j);
      if constexpr (HAS_A_FP8) load_a(j);
    }
    fast_cp_commit();
  };

  if constexpr (HAS_A_FP8) {
#pragma unroll
    for (int j = 0; j < AS - 1; ++j) issue(j);
  } else {
#pragma unroll
    for (int j = 0; j < WS - 1; ++j) issue(j);
  }

  float acc[MT_TILES][2][4];
#pragma unroll
  for (int mt = 0; mt < MT_TILES; ++mt)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  // Lane mapping for B ldmatrix.x4 (loads nt=0 and nt=1 in one instruction):
  // m0: rows 0..7 bytes 0..15; m1: rows 0..7 bytes 16..31; m2: rows 8..15 bytes 0..15; m3: rows 8..15 bytes 16..31
  const int b_row = warp * 16 + ((lane >> 4) << 3) + (lane & 7);
  const int b_ch_off = (lane >> 3) & 1;

#pragma unroll 1
  for (int ks = 0; ks < ks_total; ++ks) {
    if constexpr (HAS_A_FP8) {
      fast_cp_wait<AS - 2>();
      __syncthreads();
      issue(ks + AS - 1);
    } else {
      load_a(ks);
      fast_cp_wait<WS - 2>();
      __syncthreads();
      issue(ks + WS - 1);
    }

    const std::uint32_t a_slot = a_base_u32 + (ks % AS) * A_BYTES;
    const std::uint32_t w_slot = w_base_u32 + (ks % WS) * W_BYTES;

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {  // 2 x k32 = 64
      std::uint32_t b0[2], b1[2];
      fast_ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], w_slot + swz16_byte<KCH>(b_row, kk * 2 + b_ch_off));
#pragma unroll
      for (int mt = 0; mt < MT_TILES; ++mt) {
        std::uint32_t a[4];
        fast_ldmatrix_x4(a[0], a[1], a[2], a[3],
                         a_slot + swz16_byte<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
        pf::mma_fp8(acc[mt][0], a, b0);
        pf::mma_fp8(acc[mt][1], a, b1);
      }
    }
    if constexpr (!HAS_A_FP8) __syncthreads();
  }
  fast_cp_wait<0>();

  const int row_base = n0 + warp * 16;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int r_out = row_base + nt * 8 + 2 * c;
    if (r_out >= n_rows) continue;
    const bool pair_ok = (r_out + 1 < n_rows) && ((y_stride & 1) == 0);
#pragma unroll
    for (int mt = 0; mt < MT_TILES; ++mt) {
      const int t_lo = m0 + mt * 16 + g;
      if (t_lo < m) {
        float* const yo = y + std::size_t(t_lo) * y_stride + r_out;
        if (pair_ok) {
          *reinterpret_cast<float2*>(yo) = make_float2(acc[mt][nt][0] * out_scale, acc[mt][nt][1] * out_scale);
        } else {
          yo[0] = acc[mt][nt][0] * out_scale;
          if (r_out + 1 < n_rows) yo[1] = acc[mt][nt][1] * out_scale;
        }
      }
      const int t_hi = t_lo + 8;
      if (t_hi < m) {
        float* const yh = y + std::size_t(t_hi) * y_stride + r_out;
        if (pair_ok) {
          *reinterpret_cast<float2*>(yh) = make_float2(acc[mt][nt][2] * out_scale, acc[mt][nt][3] * out_scale);
        } else {
          yh[0] = acc[mt][nt][2] * out_scale;
          if (r_out + 1 < n_rows) yh[1] = acc[mt][nt][3] * out_scale;
        }
      }
    }
  }
}

// ---- Kernel 4: Fast Native NVFP4 Block-Scaled TC (m16n8k64.e2m1, 4x rate) ---
// TM = 32 or 64, TN = 128, BK = 128 (64 bytes = 4 x 16B chunks/row; 8 scale bytes/row).
// AS = 3, WS = 3. Smem: 3*(4096+512) + 3*(8192+1024) = 13824 + 27648 = 41472 B <= 50688 B (2 CTAs/SM).
template <int TM, bool HAS_A_FP4>
__global__ __launch_bounds__(256, 2) void fast_nvfp4_tc_kernel(
    const std::uint8_t* __restrict__ w, const std::uint8_t* __restrict__ ws_glob, float out_scale, int n_rows, int k,
    const float* __restrict__ x_f32, const std::uint8_t* __restrict__ a_fp4,
    const std::uint8_t* __restrict__ as_glob, float inv_act_scale, float* __restrict__ y, int x_stride,
    int y_stride, int m) {
  constexpr int TN = 128;
  constexpr int BK = 128;
  constexpr int KCH = (BK / 2) / 16;  // 4 chunks of 16 bytes per row
  constexpr int AS = HAS_A_FP4 ? 3 : 2;
  constexpr int WS = 3;
  constexpr int AQ_BYTES = TM * (BK / 2);
  constexpr int AS_BYTES = TM * (BK / 16);
  constexpr int WQ_BYTES = TN * (BK / 2);
  constexpr int WS_BYTES = TN * (BK / 16);
  constexpr int MT_TILES = TM / 16;

  __shared__ __align__(128) unsigned char smem[AS * (AQ_BYTES + AS_BYTES) + WS * (WQ_BYTES + WS_BYTES)];
  unsigned char* const aq_smem = smem;
  unsigned char* const as_smem = aq_smem + AS * AQ_BYTES;
  unsigned char* const wq_smem = as_smem + AS * AS_BYTES;
  unsigned char* const ws_smem = wq_smem + WS * WQ_BYTES;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int m0 = int(blockIdx.x) * TM;
  const int n0 = int(blockIdx.y) * TN;
  const int w_row_bytes = k >> 1;
  const int s_row_bytes = k >> 4;
  const int ks_total = k / BK;

  const std::uint32_t aq_base = fast_smem_u32(aq_smem);
  const std::uint32_t as_base = fast_smem_u32(as_smem);
  const std::uint32_t wq_base = fast_smem_u32(wq_smem);
  const std::uint32_t ws_base = fast_smem_u32(ws_smem);

  auto load_a = [&](int ks) {
    const int slot = ks % AS;
    const int k0 = ks * BK;
    if constexpr (HAS_A_FP4) {
      const std::uint32_t dst_q = aq_base + slot * AQ_BYTES;
      const std::uint32_t dst_s = as_base + slot * AS_BYTES;
      if (tid < TM * KCH) {
        const int r = tid >> 2;
        const int ch = tid & 3;
        const int gr = m0 + r;
        const std::uint8_t* src = a_fp4 + std::size_t(gr < m ? gr : (m - 1)) * w_row_bytes + (k0 >> 1) + (ch << 4);
        fast_cp16(dst_q + swz16_byte<KCH>(r, ch), src);
      }
      if (tid < TM) {
        const int gr = m0 + tid;
        const std::uint8_t* src_s = as_glob + std::size_t(gr < m ? gr : (m - 1)) * s_row_bytes + (k0 >> 4);
        fast_cp8(dst_s + tid * 8, src_s);
      }
    } else {
      unsigned char* const dst_q = aq_smem + slot * AQ_BYTES;
      unsigned char* const dst_s = as_smem + slot * AS_BYTES;
      // TM * 8 groups of 16 elements: for TM=64 that's 512 groups (2/thread), TM=32 is 256 groups (1/thread)
      for (int task = tid; task < TM * 8; task += 256) {
        const int r = task >> 3;
        const int grp = task & 7;
        const int gr = m0 + r;
        std::uint32_t qw[2] = {0, 0};
        std::uint8_t sc = 0;
        if (gr < m) {
          pf::x16_fp4(x_f32 + std::size_t(gr) * x_stride + k0 + (grp << 4), inv_act_scale, qw, &sc);
        }
        const int ch = grp >> 1;
        const int half_ch = grp & 1;
        *reinterpret_cast<uint2*>(dst_q + swz16_byte<KCH>(r, ch) + (half_ch << 3)) = make_uint2(qw[0], qw[1]);
        dst_s[r * 8 + grp] = sc;
      }
    }
  };

  auto load_w = [&](int ks) {
    const int slot = ks % WS;
    const std::uint32_t dst_q = wq_base + slot * WQ_BYTES;
    const std::uint32_t dst_s = ws_base + slot * WS_BYTES;
    const int k0 = ks * BK;
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // 128 * 4 / 256 = 2
      const int id = tid + i * 256;
      const int r = id >> 2;
      const int ch = id & 3;
      const int gr = n0 + r;
      if (gr < n_rows) {
        fast_cp16(dst_q + swz16_byte<KCH>(r, ch), w + std::size_t(gr) * w_row_bytes + (k0 >> 1) + (ch << 4));
      }
    }
    if (tid < TN && n0 + tid < n_rows) {
      fast_cp8(dst_s + tid * 8, ws_glob + std::size_t(n0 + tid) * s_row_bytes + (k0 >> 4));
    }
  };

  auto issue = [&](int j) {
    if (j < ks_total) {
      load_w(j);
      if constexpr (HAS_A_FP4) load_a(j);
    }
    fast_cp_commit();
  };

  if constexpr (HAS_A_FP4) {
#pragma unroll
    for (int j = 0; j < AS - 1; ++j) issue(j);
  } else {
#pragma unroll
    for (int j = 0; j < WS - 1; ++j) issue(j);
  }

  float acc[MT_TILES][2][4];
#pragma unroll
  for (int mt = 0; mt < MT_TILES; ++mt)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  const int b_row = warp * 16 + ((lane >> 4) << 3) + (lane & 7);
  const int b_ch_off = (lane >> 3) & 1;

#pragma unroll 1
  for (int ks = 0; ks < ks_total; ++ks) {
    if constexpr (HAS_A_FP4) {
      fast_cp_wait<AS - 2>();
      __syncthreads();
      issue(ks + AS - 1);
    } else {
      load_a(ks);
      fast_cp_wait<WS - 2>();
      __syncthreads();
      issue(ks + WS - 1);
    }

    const std::uint32_t aq_slot = aq_base + (ks % AS) * AQ_BYTES;
    const unsigned char* const as_slot = as_smem + (ks % AS) * AS_BYTES;
    const std::uint32_t wq_slot = wq_base + (ks % WS) * WQ_BYTES;
    const unsigned char* const ws_slot = ws_smem + (ks % WS) * WS_BYTES;

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {  // 2 x k64 = 128
      std::uint32_t b0[2], b1[2];
      fast_ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], wq_slot + swz16_byte<KCH>(b_row, kk * 2 + b_ch_off));
      const std::uint32_t bs0 = *reinterpret_cast<const std::uint32_t*>(ws_slot + (warp * 16 + g) * 8 + kk * 4);
      const std::uint32_t bs1 = *reinterpret_cast<const std::uint32_t*>(ws_slot + (warp * 16 + 8 + g) * 8 + kk * 4);
#pragma unroll
      for (int mt = 0; mt < MT_TILES; ++mt) {
        std::uint32_t a[4];
        fast_ldmatrix_x4(a[0], a[1], a[2], a[3],
                         aq_slot + swz16_byte<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
        const int s_row = (c & 1) ? (mt * 16 + g + 8) : (mt * 16 + g);
        const std::uint32_t asc = *reinterpret_cast<const std::uint32_t*>(as_slot + s_row * 8 + kk * 4);
        pf::mma_fp4(acc[mt][0], a, b0, asc, bs0);
        pf::mma_fp4(acc[mt][1], a, b1, asc, bs1);
      }
    }
    if constexpr (!HAS_A_FP4) __syncthreads();
  }
  fast_cp_wait<0>();

  const int row_base = n0 + warp * 16;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int r_out = row_base + nt * 8 + 2 * c;
    if (r_out >= n_rows) continue;
    const bool pair_ok = (r_out + 1 < n_rows) && ((y_stride & 1) == 0);
#pragma unroll
    for (int mt = 0; mt < MT_TILES; ++mt) {
      const int t_lo = m0 + mt * 16 + g;
      if (t_lo < m) {
        float* const yo = y + std::size_t(t_lo) * y_stride + r_out;
        if (pair_ok) {
          *reinterpret_cast<float2*>(yo) = make_float2(acc[mt][nt][0] * out_scale, acc[mt][nt][1] * out_scale);
        } else {
          yo[0] = acc[mt][nt][0] * out_scale;
          if (r_out + 1 < n_rows) yo[1] = acc[mt][nt][1] * out_scale;
        }
      }
      const int t_hi = t_lo + 8;
      if (t_hi < m) {
        float* const yh = y + std::size_t(t_hi) * y_stride + r_out;
        if (pair_ok) {
          *reinterpret_cast<float2*>(yh) = make_float2(acc[mt][nt][2] * out_scale, acc[mt][nt][3] * out_scale);
        } else {
          yh[0] = acc[mt][nt][2] * out_scale;
          if (r_out + 1 < n_rows) yh[1] = acc[mt][nt][3] * out_scale;
        }
      }
    }
  }
}

// ============================================================================
// Reference / Fallback tile_gemm (FFMA, BF16, unaligned/small shapes, split-K)
// ============================================================================

template <int WT, int MT, bool MMA, int NT, bool FP4 = false, bool F8 = false>
__global__ __launch_bounds__(pf::kThreads) void dense_kernel(const std::uint8_t* __restrict__ w,
                                                            const std::uint8_t* __restrict__ s, float scale,
                                                            int n_rows, int k, const float* __restrict__ x,
                                                            float* __restrict__ y, int x_stride, int y_stride,
                                                            int m, float act_scale, int partial_stride,
                                                            int k_per_split) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, pf::kThreads);
  __shared__ __align__(16) char smem[pf::smem_bytes<WT, MT, MMA, pf::kKT, NT, FP4, 0, F8>()];
  const int n0 = blockIdx.y * NT;
  const int kc = int(blockIdx.z) * k_per_split;
  const int kspan = min(k_per_split, k - kc);
  float* const out = partial_stride > 0
                         ? &g_split_partial[0][0][0] + std::size_t(blockIdx.z) * std::size_t(partial_stride)
                         : y;
  const std::uint8_t* const wc = w + pf::weight_col_byte(WT, kc);
  const std::uint8_t* const sc = s ? s + kc / 16 : nullptr;
  const pf::DenseRows rows{x + kc, out, x_stride, y_stride, m, int(blockIdx.x) * MT};
  pf::tile_gemm<WT, MT, MMA, pf::DenseRows, pf::kKT, 0, 0, NT, false, FP4, 0, F8>(
      smem, wc, sc, scale, n_rows, kspan, n0, rows, lut, act_scale, k);
}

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
  const bool fp8 = args.mode == PrefillGemm::Fp8Mma;
  if (args.mode != PrefillGemm::Ffma) {
    if constexpr (WT == pf::kTypeFp8) {
      if (fp8) {
        dense_kernel<WT, MT, true, NT, false, true><<<grid, pf::kThreads, 0, stream>>>(
            w, nullptr, args.scale, n_rows, k, args.x, args.y, x_stride, y_stride, args.m,
            args.input_scale, partial_stride, k_per);
        return cudaGetLastError();
      }
    }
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
      err = launch_type<pf::kTypeNvfp4, MT, NT>(args, grid, n_rows, k, x_stride, y_stride, partial_stride, k_per,
                                                stream);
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

constexpr int kNTWave = 72;
int choose_nt(const PrefillGemmArgs& args) {
  const int mt = dense_mt(args.m);
  const int token_tiles = (args.m + mt - 1) / mt;
  const int row_tiles = (args.rows + pf::kNT - 1) / pf::kNT;
  return row_tiles * token_tiles >= kNTWave ? pf::kNT : pf::kKT;
}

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

// Dispatch fast occ-2 tensor-core paths when alignment and dimensions permit (every real qwen38 projection).
bool try_launch_fast(const PrefillGemmArgs& args, int x_stride, int y_stride, int split, cudaStream_t stream,
                     cudaError_t* out_err) {
  if (split != 1 || args.mode == PrefillGemm::Ffma || args.type == PrefillWeight::Bf16) return false;
  const int n_rows = args.rows;
  const int k = args.cols;
  const int m = args.m;
  const auto* w = static_cast<const std::uint8_t*>(args.w);
  const bool w16 = (reinterpret_cast<std::uintptr_t>(w) & 15u) == 0;
  const bool x16 = (reinterpret_cast<std::uintptr_t>(args.x) & 15u) == 0 && (x_stride & 3) == 0;
  const bool a16 = args.a_staged != nullptr && (reinterpret_cast<std::uintptr_t>(args.a_staged) & 15u) == 0;
  if (!w16 || (!a16 && !x16)) return false;

  const int mt = m <= 32 ? 32 : 64;
  const dim3 grid((m + mt - 1) / mt, (n_rows + 127) / 128, 1);

  if (args.type == PrefillWeight::Nvfp4) {
    const bool s8 = args.scales != nullptr && (reinterpret_cast<std::uintptr_t>(args.scales) & 7u) == 0;
    if ((k & 127) != 0 || !s8) return false;
    if (args.mode == PrefillGemm::MmaF16) {
      const auto* af = static_cast<const __half*>(args.a_staged);
      if (mt == 32) {
        if (a16)
          fast_nvfp4_f16_kernel<32, true><<<grid, 256, 0, stream>>>(
              w, args.scales, args.scale, n_rows, k, args.x, af, args.y, x_stride, y_stride, m);
        else
          fast_nvfp4_f16_kernel<32, false><<<grid, 256, 0, stream>>>(
              w, args.scales, args.scale, n_rows, k, args.x, nullptr, args.y, x_stride, y_stride, m);
      } else {
        if (a16)
          fast_nvfp4_f16_kernel<64, true><<<grid, 256, 0, stream>>>(
              w, args.scales, args.scale, n_rows, k, args.x, af, args.y, x_stride, y_stride, m);
        else
          fast_nvfp4_f16_kernel<64, false><<<grid, 256, 0, stream>>>(
              w, args.scales, args.scale, n_rows, k, args.x, nullptr, args.y, x_stride, y_stride, m);
      }
      *out_err = cudaGetLastError();
      return true;
    }
    if (args.mode == PrefillGemm::Fp4Mma) {
      const bool scale_ok = args.input_scale > 0.0f && args.input_scale < 1e30f;
      const float inv_in = scale_ok ? 1.0f / args.input_scale : 1.0f;
      const float out_sc = args.scale * (scale_ok ? args.input_scale : 1.0f);
      const bool has_a4 = a16 && args.a_scales != nullptr &&
                          (reinterpret_cast<std::uintptr_t>(args.a_scales) & 7u) == 0;
      const auto* a4 = static_cast<const std::uint8_t*>(args.a_staged);
      if (mt == 32) {
        if (has_a4)
          fast_nvfp4_tc_kernel<32, true><<<grid, 256, 0, stream>>>(
              w, args.scales, out_sc, n_rows, k, args.x, a4, args.a_scales, inv_in, args.y, x_stride, y_stride, m);
        else
          fast_nvfp4_tc_kernel<32, false><<<grid, 256, 0, stream>>>(
              w, args.scales, out_sc, n_rows, k, args.x, nullptr, nullptr, inv_in, args.y, x_stride, y_stride, m);
      } else {
        if (has_a4)
          fast_nvfp4_tc_kernel<64, true><<<grid, 256, 0, stream>>>(
              w, args.scales, out_sc, n_rows, k, args.x, a4, args.a_scales, inv_in, args.y, x_stride, y_stride, m);
        else
          fast_nvfp4_tc_kernel<64, false><<<grid, 256, 0, stream>>>(
              w, args.scales, out_sc, n_rows, k, args.x, nullptr, nullptr, inv_in, args.y, x_stride, y_stride, m);
      }
      *out_err = cudaGetLastError();
      return true;
    }
    return false;
  }

  if (args.type == PrefillWeight::Fp8) {
    if ((k & 63) != 0) return false;
    if (args.mode == PrefillGemm::MmaF16) {
      const auto* af = static_cast<const __half*>(args.a_staged);
      if (mt == 32) {
        if (a16)
          fast_fp8_f16_kernel<32, true><<<grid, 256, 0, stream>>>(
              w, args.scale, n_rows, k, args.x, af, args.y, x_stride, y_stride, m);
        else
          fast_fp8_f16_kernel<32, false><<<grid, 256, 0, stream>>>(
              w, args.scale, n_rows, k, args.x, nullptr, args.y, x_stride, y_stride, m);
      } else {
        if (a16)
          fast_fp8_f16_kernel<64, true><<<grid, 256, 0, stream>>>(
              w, args.scale, n_rows, k, args.x, af, args.y, x_stride, y_stride, m);
        else
          fast_fp8_f16_kernel<64, false><<<grid, 256, 0, stream>>>(
              w, args.scale, n_rows, k, args.x, nullptr, args.y, x_stride, y_stride, m);
      }
      *out_err = cudaGetLastError();
      return true;
    }
    if (args.mode == PrefillGemm::Fp8Mma) {
      const bool scale_ok = args.input_scale > 0.0f && args.input_scale < 1e30f;
      const float inv_in = scale_ok ? 1.0f / args.input_scale : 1.0f;
      const float out_sc = args.scale * (scale_ok ? args.input_scale : 1.0f);
      const auto* a8 = static_cast<const std::uint8_t*>(args.a_staged);
      if (mt == 32) {
        if (a16)
          fast_fp8_qmma_kernel<32, true><<<grid, 256, 0, stream>>>(
              w, out_sc, n_rows, k, args.x, a8, inv_in, args.y, x_stride, y_stride, m);
        else
          fast_fp8_qmma_kernel<32, false><<<grid, 256, 0, stream>>>(
              w, out_sc, n_rows, k, args.x, nullptr, inv_in, args.y, x_stride, y_stride, m);
      } else {
        if (a16)
          fast_fp8_qmma_kernel<64, true><<<grid, 256, 0, stream>>>(
              w, out_sc, n_rows, k, args.x, a8, inv_in, args.y, x_stride, y_stride, m);
        else
          fast_fp8_qmma_kernel<64, false><<<grid, 256, 0, stream>>>(
              w, out_sc, n_rows, k, args.x, nullptr, inv_in, args.y, x_stride, y_stride, m);
      }
      *out_err = cudaGetLastError();
      return true;
    }
  }
  return false;
}

}  // namespace

cudaError_t prefill_stage_f16(const float* x, void* dst_f16, int m, int cols, int x_stride, cudaStream_t stream) {
  if (!x || !dst_f16 || m <= 0 || cols <= 0 || (cols & 7) != 0) return cudaErrorInvalidValue;
  const int xs = x_stride ? x_stride : cols;
  const int total = m * (cols >> 3);
  stage_f16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x, static_cast<__half*>(dst_f16), m, cols, xs);
  return cudaGetLastError();
}

cudaError_t prefill_stage_fp8(const float* x, std::uint8_t* dst_fp8, int m, int cols, int x_stride, float inv_scale,
                              cudaStream_t stream) {
  if (!x || !dst_fp8 || m <= 0 || cols <= 0 || (cols & 15) != 0) return cudaErrorInvalidValue;
  const int xs = x_stride ? x_stride : cols;
  const int total = m * (cols >> 4);
  stage_fp8_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x, dst_fp8, m, cols, xs, inv_scale);
  return cudaGetLastError();
}

cudaError_t prefill_stage_fp4(const float* x, std::uint8_t* dst_fp4, std::uint8_t* dst_scales, int m, int cols,
                              int x_stride, float inv_scale, cudaStream_t stream) {
  if (!x || !dst_fp4 || !dst_scales || m <= 0 || cols <= 0 || (cols & 15) != 0) return cudaErrorInvalidValue;
  const int xs = x_stride ? x_stride : cols;
  const int total = m * (cols >> 4);
  stage_fp4_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x, dst_fp4, dst_scales, m, cols, xs, inv_scale);
  return cudaGetLastError();
}

cudaError_t prefill_gemm(const PrefillGemmArgs& args, cudaStream_t stream) {
  if (!args.w || (!args.x && !args.a_staged) || !args.y) return cudaErrorInvalidValue;
  if (args.rows <= 0 || args.cols <= 0 || args.m <= 0) return cudaErrorInvalidValue;
  if (args.m > PREFILL_MAX_M) return cudaErrorInvalidValue;
  if (args.cols % pf::kKT) return cudaErrorInvalidValue;
  if (args.type == PrefillWeight::Nvfp4 && !args.scales) return cudaErrorInvalidValue;
  if (args.mode == PrefillGemm::Fp4Mma && args.type != PrefillWeight::Nvfp4) return cudaErrorInvalidValue;
  if (args.mode == PrefillGemm::Fp8Mma && args.type != PrefillWeight::Fp8) return cudaErrorInvalidValue;
  if (args.x_stride && args.x_stride < args.cols) return cudaErrorInvalidValue;
  if (args.y_stride && args.y_stride < args.rows) return cudaErrorInvalidValue;
  const int x_stride = args.x_stride ? args.x_stride : args.cols;
  const int y_stride = args.y_stride ? args.y_stride : args.rows;
  const int split = choose_split(args, y_stride);

  cudaError_t fast_err = cudaSuccess;
  if (try_launch_fast(args, x_stride, y_stride, split, stream, &fast_err)) return fast_err;

  const bool wide = choose_nt(args) == pf::kNT;
  if (args.m <= 32) {
    return wide ? launch_mt<32, pf::kNT>(args, x_stride, y_stride, split, stream)
                : launch_mt<32, 64>(args, x_stride, y_stride, split, stream);
  }
  return wide ? launch_mt<64, pf::kNT>(args, x_stride, y_stride, split, stream)
              : launch_mt<64, 64>(args, x_stride, y_stride, split, stream);
}

}  // namespace oblinfer::arch::qwen38::kernels
