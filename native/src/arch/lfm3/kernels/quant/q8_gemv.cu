#include "kernels/quant/q8_gemv.h"

#include <cuda_fp16.h>

#include <cstdlib>
#include <cstring>
#include <utility>

namespace oblinfer::arch::lfm3 {
namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerBlock = kThreads / 32;
constexpr int kW4Warps = 4;

__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

// One q8_1 block of 32 activations: q packed as 8 int32 words, dx = f32(f16(amax/127)).
__device__ __forceinline__ void quant_x_block(const float* __restrict__ x32, int q[8], float& dx) {
  const float4* x4 = reinterpret_cast<const float4*>(x32);
  float xv[32];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float4 v = x4[i];
    xv[4 * i + 0] = v.x;
    xv[4 * i + 1] = v.y;
    xv[4 * i + 2] = v.z;
    xv[4 * i + 3] = v.w;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
  const float d32 = amax / 127.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int q0 = amax == 0.f ? 0 : (int)roundf(xv[4 * i + 0] / d32);
    const int q1 = amax == 0.f ? 0 : (int)roundf(xv[4 * i + 1] / d32);
    const int q2 = amax == 0.f ? 0 : (int)roundf(xv[4 * i + 2] / d32);
    const int q3 = amax == 0.f ? 0 : (int)roundf(xv[4 * i + 3] / d32);
    q[i] = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
  }
  dx = __half2float(__float2half_rn(d32));
}

// Two 16 B loads instead of eight 4 B loads: the weight block is 32 B and 32-byte aligned, so
// this halves the memory instructions against the cold stream (decode is 87% this loop).
__device__ __forceinline__ float dot_q8_block(const int* __restrict__ wb, const int q[8], float dw,
                                              float dx) {
  const int4 a = *reinterpret_cast<const int4*>(wb);
  const int4 b = *reinterpret_cast<const int4*>(wb + 4);
  int sumi = __dp4a(a.x, q[0], 0);
  sumi = __dp4a(a.y, q[1], sumi);
  sumi = __dp4a(a.z, q[2], sumi);
  sumi = __dp4a(a.w, q[3], sumi);
  sumi = __dp4a(b.x, q[4], sumi);
  sumi = __dp4a(b.y, q[5], sumi);
  sumi = __dp4a(b.z, q[6], sumi);
  sumi = __dp4a(b.w, q[7], sumi);
  return (dw * dx) * (float)sumi;
}

__global__ void q8_gemv_kernel(const std::int8_t* __restrict__ w, const std::uint16_t* __restrict__ sc,
                               const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
  if (row >= rows) return;

  const std::int8_t* wr = w + std::size_t(row) * cols;
  const std::uint16_t* sr = sc + std::size_t(row) * (cols / 32);

  float acc = 0.f;
  for (int b = lane; b < cols / 32; b += 32) {
    int q[8];
    float dx;
    quant_x_block(x + b * 32, q, dx);
    const float dw = __half2float(*reinterpret_cast<const __half*>(&sr[b]));
    acc += dot_q8_block(reinterpret_cast<const int*>(wr + b * 32), q, dw, dx);
  }
  acc = warp_sum(acc);
  if (lane == 0) y[row] = acc;
}

// 4 warps cooperate on one row (llama GENERIC mmvq occupancy). K-loop strided by 128 blocks.
__global__ void q8_gemv_kernel_w4(const std::int8_t* __restrict__ w, const std::uint16_t* __restrict__ sc,
                                  const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int row = blockIdx.x;
  if (row >= rows) return;

  const std::int8_t* wr = w + std::size_t(row) * cols;
  const std::uint16_t* sr = sc + std::size_t(row) * (cols / 32);

  float acc = 0.f;
  for (int b = warp * 32 + lane; b < cols / 32; b += 32 * kW4Warps) {
    int q[8];
    float dx;
    quant_x_block(x + b * 32, q, dx);
    const float dw = __half2float(*reinterpret_cast<const __half*>(&sr[b]));
    acc += dot_q8_block(reinterpret_cast<const int*>(wr + b * 32), q, dw, dx);
  }
  acc = warp_sum(acc);
  __shared__ float wsum[kW4Warps];
  if (lane == 0) wsum[warp] = acc;
  __syncthreads();
  if (warp == 0 && lane == 0) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < kW4Warps; ++i) s += wsum[i];
    y[row] = s;
  }
}

// Quantize x once into smem; 8 rows/block then dp4a against that. Same 256-thread occupancy as baseline.
__global__ void q8_gemv_kernel_qonce(const std::int8_t* __restrict__ w, const std::uint16_t* __restrict__ sc,
                                     const float* __restrict__ x, float* __restrict__ y, int rows, int cols,
                                     const float* __restrict__ rms_w, float rms_eps) {
  pdl_trigger();
  extern __shared__ char sm[];
  float* xr = reinterpret_cast<float*>(sm);
  int* qwords = reinterpret_cast<int*>(sm + (rms_w ? std::size_t(cols) * sizeof(float) : 0));
  float* dxs = reinterpret_cast<float*>(qwords + cols / 4);

  const int tid = threadIdx.x;
  const int nblk = cols / 32;
  pdl_wait();
  if (rms_w) {
    __shared__ float warp_sums[8];
    __shared__ float inv;
    float sum = 0.f;
    for (int i = tid; i < cols; i += blockDim.x) sum += x[i] * x[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
      float total = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) total += warp_sums[w];
      inv = rsqrtf(total / float(cols) + rms_eps);
    }
    __syncthreads();
    for (int i = tid; i < cols; i += blockDim.x) xr[i] = x[i] * inv * rms_w[i];
    __syncthreads();
    x = xr;
  }
  for (int b = tid; b < nblk; b += blockDim.x) {
    int q[8];
    float dx;
    quant_x_block(x + b * 32, q, dx);
#pragma unroll
    for (int i = 0; i < 8; ++i) qwords[b * 8 + i] = q[i];
    dxs[b] = dx;
  }
  __syncthreads();

  const int lane = tid & 31;
  const int row = blockIdx.x * kRowsPerBlock + (tid >> 5);
  if (row >= rows) return;

  const std::int8_t* wr = w + std::size_t(row) * cols;
  const std::uint16_t* sr = sc + std::size_t(row) * nblk;

  float acc = 0.f;
  for (int b = lane; b < nblk; b += 32) {
    int q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = qwords[b * 8 + i];
    const float dw = __half2float(*reinterpret_cast<const __half*>(&sr[b]));
    acc += dot_q8_block(reinterpret_cast<const int*>(wr + b * 32), q, dw, dxs[b]);
  }
  acc = warp_sum(acc);
  if (lane == 0) y[row] = acc;
}

int gemv_mode() {
  const char* e = std::getenv("LFM3_Q8_GEMV_MODE");
  // qonce won the 2026-12-03 cold-stream A/B (353 vs 262 GB/s on 250 MB; e2e 121 vs 93 tok/s).
  if (!e || !e[0] || std::strcmp(e, "qonce") == 0) return 2;
  if (std::strcmp(e, "baseline") == 0) return 0;
  if (std::strcmp(e, "w4") == 0) return 1;
  return 2;
}

bool pdl_on() {
  const char* e = std::getenv("LFM3_PDL");
  return e && e[0] == '1';
}

template <class Kernel, class... Args>
cudaError_t launch_k(Kernel k, dim3 grid, dim3 block, std::size_t smem, cudaStream_t stream, Args&&... args) {
  if (pdl_on()) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, k, std::forward<Args>(args)...);
  }
  k<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
  return cudaGetLastError();
}

// y[m, row] = W[row] · x[m]. Quantize all M x-rows into smem once (one syncthreads), then stream W.
template <int M>
__global__ void q8_gemm_kernel(const std::int8_t* __restrict__ w, const std::uint16_t* __restrict__ sc,
                               const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
  extern __shared__ char sm[];
  const int nblk = cols / 32;
  int* qwords = reinterpret_cast<int*>(sm);                      // [M][cols/4]
  float* dxs = reinterpret_cast<float*>(qwords + M * (cols / 4));  // [M][nblk]

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int row = blockIdx.x * kRowsPerBlock + (tid >> 5);

  for (int i = tid; i < M * nblk; i += blockDim.x) {
    const int m = i / nblk;
    const int b = i - m * nblk;
    int q[8];
    float dx;
    quant_x_block(x + std::size_t(m) * cols + b * 32, q, dx);
#pragma unroll
    for (int j = 0; j < 8; ++j) qwords[(m * nblk + b) * 8 + j] = q[j];
    dxs[m * nblk + b] = dx;
  }
  __syncthreads();

  if (row >= rows) return;
  const std::int8_t* wr = w + std::size_t(row) * cols;
  const std::uint16_t* sr = sc + std::size_t(row) * nblk;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
  for (int b = lane; b < nblk; b += 32) {
    const int* wb = reinterpret_cast<const int*>(wr + b * 32);
    const float dw = __half2float(*reinterpret_cast<const __half*>(&sr[b]));
#pragma unroll
    for (int m = 0; m < M; ++m) {
      int q[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) q[j] = qwords[(m * nblk + b) * 8 + j];
      acc[m] += dot_q8_block(wb, q, dw, dxs[m * nblk + b]);
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    acc[m] = warp_sum(acc[m]);
    if (lane == 0) y[std::size_t(m) * rows + row] = acc[m];
  }
}

// s8 tensor-core GEMM. Fragment map is the BITWISE-verified m16n8k32 layout from
// tests/kernels/bench_prefill_gemm.cu fp8_mma_selftest (g=lane>>2, t=lane&3):
//   A a0=row g K 4t.., a1=row g+8, a2=row g K 16+4t, a3=row g+8
//   B b0=row g K 4t.., b1=row g K 16+4t   (B stored [n][k] row-major)
//   D d0=C[g][2t], d1=C[g][2t+1], d2=C[g+8][2t], d3=C[g+8][2t+1]
// Tile kMmaBX tokens x 64 rows, K staged 128. Double-buffered cp.async W.
// BX=64 halves W amplification but costs occupancy: measured worse (M=64 174k vs 217k
// tok-equiv), so the inner loop is issue-bound, not DRAM-bound.
constexpr int kMmaBX = 128;
constexpr int kMmaBY = 64;
constexpr int kMmaK32 = 4;
constexpr int kMmaMt = kMmaBX / 16;  // 16-token M tiles per block (one ldmatrix.x4 A each)

__device__ __forceinline__ void mma_s8k32(int& d0, int& d1, int& d2, int& d3, unsigned a0, unsigned a1,
                                          unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  // NOT volatile: a volatile asm block forbids the compiler from interleaving these,
  // which serializes each MMA behind its ldmatrix + epilogue (measured 61 SM-cycles/MMA).
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp16(void* sm, const void* gm) {
  const unsigned smp = static_cast<unsigned>(__cvta_generic_to_shared(sm));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smp), "l"(gm));
}

// A operand (16 tokens x 32 K) in ONE instruction: ldmatrix.x4.b16 returns exactly
// a0=rows 0..7 K0..15, a1=rows 8..15 K0..15, a2=rows 0..7 K16..31, a3=rows 8..15 K16..31
// (tile order 0-7 / 8-15 / 0-7+16B / 8-15+16B), which is the fragment map verified above.
__device__ __forceinline__ void ldm_a(unsigned (&r)[4], const void* tile) {
  const int8_t* p = static_cast<const int8_t*>(tile);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "l"(p));
}

// B operand (8 rows x 32 K): x2 gives b0=K0..15, b1=K16..31.
__device__ __forceinline__ void ldm_b(unsigned (&r)[2], const void* tile) {
  const int8_t* p = static_cast<const int8_t*>(tile);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "l"(p));
}

// One thread per 32-column block: q8_1(x) into qx/dx. llama's quantize_q8_1 equivalent.
__global__ void q8_quantize_rows_kernel(const float* __restrict__ x, std::int8_t* __restrict__ qx,
                                        float* __restrict__ qdx, int total, int nblk) {
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= total) return;
  const int m = gid / nblk;
  const int b = gid - m * nblk;
  int q[8];
  float dx = 0.f;
  quant_x_block(x + std::size_t(m) * nblk * 32 + b * 32, q, dx);
  int* dst = reinterpret_cast<int*>(qx + (std::size_t(m) * nblk + b) * 32);
#pragma unroll
  for (int k = 0; k < 8; ++k) dst[k] = q[k];
  qdx[gid] = dx;
}

// PREQ: activations already quantized in global (qx/qdx); no divide-heavy work per row tile.
template <bool PREQ>
__global__ void q8_gemm_mma(const std::int8_t* __restrict__ w, const std::uint16_t* __restrict__ sc,
                            const float* __restrict__ x, const std::int8_t* __restrict__ gqx,
                            const float* __restrict__ gdx, float* __restrict__ y, int rows, int cols, int M) {
  constexpr int kK = kMmaK32 * 32;
  // Row pitch kK+16: unpadded, every row of a fragment lands on the same 4 bank groups
  // (row stride 128 B = 32 banks) → 8-way conflicts. +16 B rotates by 4 banks per row.
  constexpr int kPitch = kK + 16;
  constexpr int kXq = kMmaBX * kPitch;
  constexpr int kDxs = kMmaK32 * kMmaBX;
  constexpr int kWq = kMmaBY * kPitch;
  constexpr int kDws = kMmaK32 * kMmaBY;
  extern __shared__ char sm[];
  std::int8_t* xq0 = reinterpret_cast<std::int8_t*>(sm);
  float* dxs0 = reinterpret_cast<float*>(xq0 + 2 * kXq);
  std::int8_t* wq0 = reinterpret_cast<std::int8_t*>(dxs0 + 2 * kDxs);
  float* dws0 = reinterpret_cast<float*>(wq0 + 2 * kWq);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  // x = M tile (fastest), y = row tile: the M tiles of one row tile launch back to back, so
  // their W reads hit L2 instead of DRAM. With x = row tile they were 240 blocks apart.
  const int m0 = blockIdx.x * kMmaBX;
  const int row0 = blockIdx.y * kMmaBY;
  const int nblk = cols / 32;

  float acc[kMmaMt * 4];
#pragma unroll
  for (int i = 0; i < kMmaMt * 4; ++i) acc[i] = 0.f;

  auto load_stage = [&](int buf, int c0) {
    std::int8_t* xq = xq0 + buf * kXq;
    float* dxs = dxs0 + buf * kDxs;
    std::int8_t* wq = wq0 + buf * kWq;
    float* dws = dws0 + buf * kDws;
    const int ns = (nblk - c0 < kMmaK32) ? (nblk - c0) : kMmaK32;
    for (int i = tid; i < kMmaBX * ns; i += blockDim.x) {
      const int m = i / ns;
      const int s = i - m * ns;
      if (m0 + m < M) {
        if constexpr (PREQ) {
          const std::int8_t* src = gqx + std::size_t(m0 + m) * cols + (c0 + s) * 32;
          cp16(xq + m * kPitch + s * 32, src);
          cp16(xq + m * kPitch + s * 32 + 16, src + 16);
          dxs[s * kMmaBX + m] = gdx[std::size_t(m0 + m) * nblk + c0 + s];
        } else {
          int q[8];
          float dx = 0.f;
          quant_x_block(x + std::size_t(m0 + m) * cols + (c0 + s) * 32, q, dx);
          dxs[s * kMmaBX + m] = dx;
#pragma unroll
          for (int k = 0; k < 8; ++k) reinterpret_cast<int*>(xq + m * kPitch + s * 32)[k] = q[k];
        }
      } else {
        int* z = reinterpret_cast<int*>(xq + m * kPitch + s * 32);
#pragma unroll
        for (int k = 0; k < 8; ++k) z[k] = 0;
        dxs[s * kMmaBX + m] = 0.f;
      }
    }
    const int r = tid % kMmaBY;
    const int s = tid / kMmaBY;
    if (s < ns) {
      std::int8_t* dst = wq + r * kPitch + s * 32;
      const int gr = row0 + r;
      if (gr < rows) {
        const std::int8_t* src = w + std::size_t(gr) * cols + (c0 + s) * 32;
        cp16(dst, src);
        cp16(dst + 16, src + 16);
        dws[s * kMmaBY + r] = __half2float(*reinterpret_cast<const __half*>(&sc[std::size_t(gr) * nblk + c0 + s]));
      } else {
        int* z = reinterpret_cast<int*>(dst);
#pragma unroll
        for (int k = 0; k < 8; ++k) z[k] = 0;
        dws[s * kMmaBY + r] = 0.f;
      }
    }
    asm volatile("cp.async.commit_group;");
  };

  auto mma_stage = [&](int buf, int c0) {
    std::int8_t* xq = xq0 + buf * kXq;
    float* dxs = dxs0 + buf * kDxs;
    std::int8_t* wq = wq0 + buf * kWq;
    float* dws = dws0 + buf * kDws;
    const int ns = (nblk - c0 < kMmaK32) ? (nblk - c0) : kMmaK32;
#pragma unroll
    for (int s = 0; s < kMmaK32; ++s) {
      if (s >= ns) break;
      // B fragment and weight scales do not depend on the M tile: load once per (s, warp).
      unsigned b[2];
      ldm_b(b, wq + (warp * 8 + (lane % 8)) * kPitch + s * 32 + ((lane / 8) & 1) * 16);
      const float dw0 = dws[s * kMmaBY + warp * 8 + 2 * t];
      const float dw1 = dws[s * kMmaBY + warp * 8 + 2 * t + 1];
#pragma unroll
      for (int mt = 0; mt < kMmaMt; ++mt) {
        const int toff = mt * 16;
        unsigned a[4];
        ldm_a(a, xq + (toff + (lane % 16)) * kPitch + s * 32 + (lane / 16) * 16);
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        mma_s8k32(d0, d1, d2, d3, a[0], a[1], a[2], a[3], b[0], b[1]);
        const float dx0 = dxs[s * kMmaBX + toff + g];
        const float dx1 = dxs[s * kMmaBX + toff + g + 8];
        acc[mt * 4 + 0] += float(d0) * dw0 * dx0;
        acc[mt * 4 + 1] += float(d1) * dw1 * dx0;
        acc[mt * 4 + 2] += float(d2) * dw0 * dx1;
        acc[mt * 4 + 3] += float(d3) * dw1 * dx1;
      }
    }
  };

  load_stage(0, 0);
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();
  int buf = 0;
  for (int c0 = 0; c0 < nblk; c0 += kMmaK32) {
    const int c1 = c0 + kMmaK32;
    if (c1 < nblk) load_stage(buf ^ 1, c1);
    mma_stage(buf, c0);
    if (c1 < nblk) {
      asm volatile("cp.async.wait_group 0;");
      __syncthreads();
    }
    buf ^= 1;
  }

  const int row_a = row0 + warp * 8 + 2 * t;
  const int row_b = row_a + 1;
#pragma unroll
  for (int mt = 0; mt < kMmaMt; ++mt) {
    const int tok_a = m0 + mt * 16 + g;
    const int tok_b = tok_a + 8;
    if (tok_a < M && row_a < rows) y[std::size_t(tok_a) * rows + row_a] = acc[mt * 4 + 0];
    if (tok_a < M && row_b < rows) y[std::size_t(tok_a) * rows + row_b] = acc[mt * 4 + 1];
    if (tok_b < M && row_a < rows) y[std::size_t(tok_b) * rows + row_a] = acc[mt * 4 + 2];
    if (tok_b < M && row_b < rows) y[std::size_t(tok_b) * rows + row_b] = acc[mt * 4 + 3];
  }
}

cudaError_t launch_gemm_mma(const Q8GemmArgs& args, cudaStream_t stream) {
  constexpr int kPitch = kMmaK32 * 32 + 16;
  constexpr int kXq = kMmaBX * kPitch;
  constexpr int kDxs = kMmaK32 * kMmaBX;
  constexpr int kWq = kMmaBY * kPitch;
  constexpr int kDws = kMmaK32 * kMmaBY;
  const std::size_t smem = 2 * (kXq + kDxs * sizeof(float) + kWq + kDws * sizeof(float));
  auto opt_in = [smem](const void* k) -> cudaError_t {
    if (smem <= 48 * 1024) return cudaSuccess;
    return cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
  };
  const int tiles_n = (args.rows + kMmaBY - 1) / kMmaBY;
  const int tiles_m = (args.M + kMmaBX - 1) / kMmaBX;
  const dim3 grid(tiles_m, tiles_n), block(kThreads);
  if (args.qx && args.qdx) {
    constexpr int kQThreads = 256;
    const int nblk_ = args.cols / 32;
    const int total = args.M * nblk_;
    q8_quantize_rows_kernel<<<(total + kQThreads - 1) / kQThreads, kQThreads, 0, stream>>>(
        args.x, args.qx, args.qdx, total, nblk_);
    const cudaError_t q = cudaGetLastError();
    if (q != cudaSuccess) return q;
    const cudaError_t a = opt_in(reinterpret_cast<const void*>(q8_gemm_mma<true>));
    if (a != cudaSuccess) return a;
    return launch_k(q8_gemm_mma<true>, grid, block, smem, stream, args.w, args.sc, args.x, args.qx, args.qdx,
                    args.y, args.rows, args.cols, args.M);
  }
  const cudaError_t a = opt_in(reinterpret_cast<const void*>(q8_gemm_mma<false>));
  if (a != cudaSuccess) return a;
  return launch_k(q8_gemm_mma<false>, grid, block, smem, stream, args.w, args.sc, args.x, nullptr, nullptr,
                  args.y, args.rows, args.cols, args.M);
}



}  // namespace

cudaError_t q8_gemv(const Q8GemvArgs& args, cudaStream_t stream) {
  if (!args.w || !args.sc || !args.x || !args.y || args.rows <= 0 || args.cols <= 0 || args.cols % 32) {
    return cudaErrorInvalidValue;
  }
  const int mode = gemv_mode();
  if (mode == 1) {
    dim3 block(32, kW4Warps);
    return launch_k(q8_gemv_kernel_w4, dim3(args.rows), block, 0, stream, args.w, args.sc, args.x, args.y,
                    args.rows, args.cols);
  }
  if (mode == 2) {
    const int nblk = args.cols / 32;
    std::size_t smem = std::size_t(args.cols) + std::size_t(nblk) * sizeof(float);
    if (args.rms_w) smem += std::size_t(args.cols) * sizeof(float);
    const int blocks = (args.rows + kRowsPerBlock - 1) / kRowsPerBlock;
    return launch_k(q8_gemv_kernel_qonce, dim3(blocks), dim3(kThreads), smem, stream, args.w, args.sc, args.x,
                    args.y, args.rows, args.cols, args.rms_w, args.rms_eps);
  }
  const int blocks = (args.rows + kRowsPerBlock - 1) / kRowsPerBlock;
  return launch_k(q8_gemv_kernel, dim3(blocks), dim3(kThreads), 0, stream, args.w, args.sc, args.x, args.y,
                  args.rows, args.cols);
}

cudaError_t q8_gemm(const Q8GemmArgs& args, cudaStream_t stream) {
  if (!args.w || !args.sc || !args.x || !args.y || args.rows <= 0 || args.cols <= 0 || args.cols % 32 ||
      args.M <= 0 || args.M > 512) {
    return cudaErrorInvalidValue;
  }
  // M>8: s8 MMA. M=4/8 stay the full-x-smem kernels (e2e default kPrefillM=8).
  if (args.M != 4 && args.M != 8) return launch_gemm_mma(args, stream);
  const int nblk = args.cols / 32;
  const std::size_t smem =
      std::size_t(args.M) * (std::size_t(args.cols) + std::size_t(nblk) * sizeof(float));
  // 5060 Ti opt-in cap is ~99 KB; 160 KB setAttribute fails silent and the 69 KB FfnDown launch then IA.
  const int want = int((smem + 1023) & ~std::size_t(1023));
  auto opt_in = [want, smem](const void* k) -> cudaError_t {
    if (smem <= 48 * 1024) return cudaSuccess;
    return cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
  };
  const int blocks = (args.rows + kRowsPerBlock - 1) / kRowsPerBlock;
  const dim3 grid(blocks), block(kThreads);
  if (args.M == 4) {
    const cudaError_t a = opt_in(reinterpret_cast<const void*>(q8_gemm_kernel<4>));
    if (a != cudaSuccess) return a;
    return launch_k(q8_gemm_kernel<4>, grid, block, smem, stream, args.w, args.sc, args.x, args.y, args.rows,
                    args.cols);
  }
  if (args.M == 8) {
    const cudaError_t a = opt_in(reinterpret_cast<const void*>(q8_gemm_kernel<8>));
    if (a != cudaSuccess) return a;
    return launch_k(q8_gemm_kernel<8>, grid, block, smem, stream, args.w, args.sc, args.x, args.y, args.rows,
                    args.cols);
  }
  return cudaErrorInvalidValue;
}

void q8_gemv_cpu(const Q8GemvArgs& args) {
  for (int r = 0; r < args.rows; ++r) {
    double acc = 0.0;
    for (int b = 0; b < args.cols / 32; ++b) {
      const std::size_t base = std::size_t(r) * args.cols + b * 32;
      float amax = 0.f;
      for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(args.x[b * 32 + j]));
      const float d32 = amax / 127.0f;
      int sumi = 0;
      for (int j = 0; j < 32; ++j) {
        const int q = amax == 0.f ? 0 : (int)roundf(args.x[b * 32 + j] / d32);
        sumi += (int)args.w[base + j] * q;
      }
      const float dx = __half2float(__float2half_rn(d32));
      const float dw = __half2float(*reinterpret_cast<const __half*>(&args.sc[std::size_t(r) * (args.cols / 32) + b]));
      acc += double((dw * dx)) * double(sumi);
    }
    args.y[r] = float(acc);
  }
}

void q8_gemm_cpu(const Q8GemmArgs& args) {
  for (int m = 0; m < args.M; ++m) {
    Q8GemvArgs v;
    v.w = args.w;
    v.sc = args.sc;
    v.x = args.x + std::size_t(m) * args.cols;
    v.y = args.y + std::size_t(m) * args.rows;
    v.rows = args.rows;
    v.cols = args.cols;
    q8_gemv_cpu(v);
  }
}

}  // namespace oblinfer::arch::lfm3
