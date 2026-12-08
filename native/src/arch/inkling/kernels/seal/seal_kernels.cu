// Device side of the seal area: the codebook constant, the geometry mirror, and the S2 codec
// kernels (seal_pack_blocks / seal_step) - P-20261207-05 S2-spec.
//
// BIT-IDENTITY CONTRACT: every loop here transcribes seal_ref.h statement-for-statement -
// explicit single-rounded intrinsics (__fadd_rn/__fmul_rn/__fmaf_rn/__fdiv_rn, __float2half_rn,
// __float2bfloat16_rn, rintf), d descending, v ascending, k ascending, strict-less replacement,
// init ascending. The host compiles the reference under -ffp-contract=off so its plain
// expressions carry the same single-rounded semantics. test_seal memcmps the outputs on sm_120.
#include "kernels/seal/seal.h"
#include "kernels/seal/seal_kernels.h"
#include "kernels/seal/seal_rotate.cuh"
#include "kernels/seal/seal_decode.cuh"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace oblinfer::arch::inkling::kernels::seal {

__constant__ double kCptcTab64_dev[kTab64N];
__device__ SealDeviceConsts g_consts_dev;
__device__ float kCptc1024_dev[1024];  // full-window codebook (read side, __ldg; S3c-1)

namespace {

__global__ void device_consts_kernel() {
  // compile-time constants crossing the device boundary (geometry asserts from the header)
  g_consts_dev.block = kBlock;
  g_consts_dev.sink = kSink;
  g_consts_dev.ring = kRing;
  g_consts_dev.tail = kTail;
  g_consts_dev.delta = kDelta;
  g_consts_dev.head_dim = kHeadDim;
  g_consts_dev.aux_bytes = kAuxBytes;
  g_consts_dev.sigma_c = kSigmaC;
  g_consts_dev.a0 = kCptcA0;
  g_consts_dev.a1 = kCptcA1;
}

__device__ __forceinline__ float f32_bf16(uint16_t h) {
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h));
}
__device__ __forceinline__ uint16_t bf16_f32(float x) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

// shared-memory carve (per block): [Cf 1024 floats][8 x warp arena]
// per warp arena (BB): [dpA NS | dpB NS][par T*NS bytes][zrow 128 floats][words 16 u32]
__device__ __forceinline__ float* smem_base() {
  extern __shared__ char smem[];
  return reinterpret_cast<float*>(smem);
}
constexpr int kCfFloats = 1024;
template <int BB>
constexpr int ns() { return 1 << (kTrellisL - BB); }
template <int BB>
constexpr int warp_arena_floats() {
  // dp 2*NS + par T*NS/4 + z 128 + words 16
  return 2 * ns<BB>() + kHeadDim * ns<BB>() / 4 + kHeadDim + 16;
}
template <int BB>
constexpr int smem_bytes() {
  return kCfFloats * 4 + 8 * (warp_arena_floats<BB>() * 4);
}

__device__ void fill_ctab(unsigned tid, unsigned nthr) {
  float* Cf = smem_base();
  for (int w = static_cast<int>(tid); w < kCfFloats; w += static_cast<int>(nthr)) {
    const int h = cptc_h(static_cast<uint32_t>(w));
    const double v = kCptcTab64_dev[h < 64 ? h : 126 - h];
    Cf[w] = static_cast<float>(h < 64 ? v : -v);
  }
}

// ---- warp-local exact tail-biting encoder (seal_ref::encode_row transcribed) ----------------------
template <int BB>
__device__ void encode_row_warp(const float* zr, uint8_t* code_out, float* arena, unsigned lane) {
  constexpr int T = kHeadDim;
  constexpr int NS = ns<BB>();
  constexpr int BR = 1 << BB;
  constexpr int FB = kTrellisL - 2 * BB;
  constexpr int DESTS = NS / 32;
  constexpr int WORDS = (BB * T) / 32;

  float* dpA = arena;
  float* dpB = arena + NS;
  uint8_t* par = reinterpret_cast<uint8_t*>(arena + 2 * NS);
  float* zrow = reinterpret_cast<float*>(par + T * NS);
  uint32_t* words = reinterpret_cast<uint32_t*>(zrow + T);
  (void)zrow;  // the caller fills zrow before invoking; encode reads zr == zrow
  const float* Cf = smem_base();

  float best_closed = 1e30f;
  int best_init = 0;
  for (int init = 0; init < NS; ++init) {
#pragma unroll
    for (int i = 0; i < DESTS; ++i)
      dpA[lane + 32 * i] = (static_cast<int>(lane) + 32 * i == init) ? 0.0f : 1e30f;
    float* src = dpA;
    float* dst = dpB;
    for (int d = T - 1; d >= 0; --d) {
      const float zv = zr[d];
#pragma unroll
      for (int i = 0; i < DESTS; ++i) {
        const int v = static_cast<int>(lane) + 32 * i;
        const int sigma = v & (BR - 1);
        const int fixed = v >> BB;
        float best = 1e30f;
        int bestu = 0;
#pragma unroll
        for (int k = 0; k < BR; ++k) {
          const int u = fixed | (k << FB);
          const float c0 = src[u];
          if (c0 > 1e29f) continue;
          const int w = sigma + BR * u;
          const float diff = __fadd_rn(zv, -Cf[w]);
          const float c = __fmaf_rn(diff, diff, c0);
          if (c < best) { best = c; bestu = u; }
        }
        dst[v] = best;
      }
      __syncwarp();
      float* t = src; src = dst; dst = t;
    }
    if (src[init] < best_closed) { best_closed = src[init]; best_init = init; }
  }

  // winning pass with parents (same loop, same tie rules; == the host's best_par state)
  {
    const int init = best_init;
#pragma unroll
    for (int i = 0; i < DESTS; ++i)
      dpA[lane + 32 * i] = (static_cast<int>(lane) + 32 * i == init) ? 0.0f : 1e30f;
    float* src = dpA;
    float* dst = dpB;
    for (int d = T - 1; d >= 0; --d) {
      const float zv = zr[d];
#pragma unroll
      for (int i = 0; i < DESTS; ++i) {
        const int v = static_cast<int>(lane) + 32 * i;
        const int sigma = v & (BR - 1);
        const int fixed = v >> BB;
        float best = 1e30f;
        int bestu = 0;
#pragma unroll
        for (int k = 0; k < BR; ++k) {
          const int u = fixed | (k << FB);
          const float c0 = src[u];
          if (c0 > 1e29f) continue;
          const int w = sigma + BR * u;
          const float diff = __fadd_rn(zv, -Cf[w]);
          const float c = __fmaf_rn(diff, diff, c0);
          if (c < best) { best = c; bestu = u; }
        }
        dst[v] = best;
        par[d * NS + v] = static_cast<uint8_t>(bestu);
      }
      __syncwarp();
      float* t = src; src = dst; dst = t;
    }
  }

  for (int wi = static_cast<int>(lane); wi < WORDS; wi += 32) words[wi] = 0u;
  __syncwarp();
  if (lane == 0) {
    int v = best_init;
    for (int d = 0; d < T; ++d) {
      const int sigma = v & (BR - 1);
      const int bitpos = BB * d;
      words[bitpos >> 5] |= static_cast<uint32_t>(sigma) << (bitpos & 31);
      v = par[d * NS + v];
    }
  }
  __syncwarp();
  for (int wi = static_cast<int>(lane); wi < WORDS; wi += 32) {
    const uint32_t x = words[wi];
    code_out[4 * wi + 0] = static_cast<uint8_t>(x);
    code_out[4 * wi + 1] = static_cast<uint8_t>(x >> 8);
    code_out[4 * wi + 2] = static_cast<uint8_t>(x >> 16);
    code_out[4 * wi + 3] = static_cast<uint8_t>(x >> 24);
  }
  __syncwarp();
}

// ---- the pack/step kernel --------------------------------------------------------------------------

template <int BB, bool STEP_MODE>
__global__ void __launch_bounds__(256, 1) seal_pack_kernel(const __grid_constant__ SealPackArgs a) {
  // grid (nblk, heads, 2 sides); 8 warps; each warp codes rows 2*warp and 2*warp+1 of the block
  const int g = static_cast<int>(blockIdx.y);
  const int side = static_cast<int>(blockIdx.z);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const unsigned lane = threadIdx.x & 31u;

  int bi = static_cast<int>(blockIdx.x) + a.blk_first;
  int n_loop = 1, target = 0;
  if (STEP_MODE) {
    // counter-driven: seal [ctr, sealed_blocks_at(frontier)). A verify round advances the
    // frontier by 1..8 and may roll it back; an exact-match trigger could skip a boundary -
    // this cannot (rollback: target <= ctr -> silent; recovery re-fires only the missing ones).
    const int64_t n = *a.pos_dev + a.step_m;  // rows in the cache after this call
    target = sealed_blocks_at(static_cast<int>(n));
    const int c = a.ctr[g * 2 + side];        // this block owns its cell: no cross-block race
    if (c >= target) return;
    bi = c;
    n_loop = target - c;                      // accepted advance <= 8 < kBlock: at most 2
  }

  fill_ctab(threadIdx.x, blockDim.x);
  __syncthreads();

  const uint16_t* ring = side == 0 ? a.ring_k : a.ring_v;
  // one row's 4 lane-dims as fp32, from the ring or (rotate_src) a contiguous scratch rotated
  // in-register to the ring's bf16 truth (warp-uniform rows; all lanes participate)
  auto row_vals = [&](int64_t row, float v[4]) {
    const int slot = static_cast<int>((row - a.slot_base) & a.slot_mask);
    const uint2 raw = *reinterpret_cast<const uint2*>(
        ring + (static_cast<int64_t>(slot) * a.heads + g) * kHeadDim + 4 * static_cast<int>(lane));
    v[0] = f32_bf16(static_cast<uint16_t>(raw.x & 0xFFFFu));
    v[1] = f32_bf16(static_cast<uint16_t>(raw.x >> 16));
    v[2] = f32_bf16(static_cast<uint16_t>(raw.y & 0xFFFFu));
    v[3] = f32_bf16(static_cast<uint16_t>(raw.y >> 16));
    if (a.rotate_src) {
      uint16_t bits[4];
      seal_rotate_warp_bits(v, lane, bits);
      v[0] = f32_bf16(bits[0]);
      v[1] = f32_bf16(bits[1]);
      v[2] = f32_bf16(bits[2]);
      v[3] = f32_bf16(bits[3]);
    }
  };
  for (int it = 0; it < n_loop; ++it, ++bi) {  // STEP_MODE: blocks [ctr, target); pack: one block
  const int64_t row_base = static_cast<int64_t>(bi) * kBlock;  // ring slot of block row t: (row_base+t)&255

  // ---- block mean + aux record (seal_ref::block_mean / quantize_mean) ----
  float q0[4], q1[4], q2[4], q3[4];
  float* qq[4] = {q0, q1, q2, q3};
  for (int grp = 0; grp < 4; ++grp) {
    float vals[4][4];
    for (int r = 0; r < 4; ++r) row_vals(row_base + 4 * grp + r, vals[r]);
    for (int e = 0; e < 4; ++e)
      qq[grp][e] = __fadd_rn(__fadd_rn(vals[0][e], vals[1][e]), __fadd_rn(vals[2][e], vals[3][e]));
  }
  float mu[4], muhat[4];
  for (int e = 0; e < 4; ++e)
    mu[e] = __fmul_rn(__fadd_rn(__fadd_rn(q0[e], q1[e]), __fadd_rn(q2[e], q3[e])), 0.0625f);

  float am = 0.0f;
  for (int e = 0; e < 4; ++e) am = fmaxf(am, fabsf(mu[e]));
  for (int h = 16; h >= 1; h >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, h));
  const uint16_t m_bits = bf16_f32(__fdiv_rn(am, kMeanQuant));
  const float m_f = f32_bf16(m_bits);
  const float den = m_f > kMeanEps ? m_f : kMeanEps;
  uint8_t u[4];
  for (int e = 0; e < 4; ++e) {
    const int ui0 = static_cast<int>(rintf(__fdiv_rn(mu[e], den))) + 8;
    int ui = ui0 < 0 ? 0 : (ui0 > 15 ? 15 : ui0);
    if (m_bits == 0) ui = 8;
    u[e] = static_cast<uint8_t>(ui);
    muhat[e] = __fmul_rn(m_f, static_cast<float>(ui - 8));
  }
  {
    uint8_t* rec = a.aux + (static_cast<int64_t>(bi) * a.heads + g) * kAuxBytes;
    uint8_t* nib = rec + (side == 0 ? 0 : 64) + 2 * static_cast<int>(lane);
    nib[0] = static_cast<uint8_t>(u[0] | (u[1] << 4));
    nib[1] = static_cast<uint8_t>(u[2] | (u[3] << 4));
    if (lane == 0) reinterpret_cast<uint16_t*>(rec + 128)[side] = m_bits;
  }

  // ---- per-row residual + encode (normative add orders, seal_ref::row_residual) ----
  uint8_t* obase = (side == 0 ? a.k_blk : a.v_blk) +
                   (static_cast<int64_t>(bi) * a.heads + g) * spec(BB, BB).k_bytes;
  constexpr int CR = kHeadDim * BB / 8;
  float* my = smem_base() + kCfFloats + warp * warp_arena_floats<BB>();
  float* zrow = my + 2 * ns<BB>() + kHeadDim * ns<BB>() / 4;
  for (int rr = 0; rr < 2; ++rr) {
    const int t = warp * 2 + rr;
    float v[4];
    row_vals(row_base + t, v);
    const float d0 = __fadd_rn(v[0], -muhat[0]);
    const float d1 = __fadd_rn(v[1], -muhat[1]);
    const float d2 = __fadd_rn(v[2], -muhat[2]);
    const float d3 = __fadd_rn(v[3], -muhat[3]);

    float p = __fadd_rn(__fadd_rn(d0, d1), __fadd_rn(d2, d3));  // pairwise, as seal_ref
    for (int h = 16; h >= 1; h >>= 1) p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, h));
    const float ebar = __fmul_rn(p, 0.0078125f);

    const float c0 = __fadd_rn(d0, -ebar), c1 = __fadd_rn(d1, -ebar);
    const float c2 = __fadd_rn(d2, -ebar), c3 = __fadd_rn(d3, -ebar);
    float s = __fmaf_rn(c3, c3, __fmaf_rn(c2, c2, __fmaf_rn(c1, c1, __fmul_rn(c0, c0))));
    for (int h = 16; h >= 1; h >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, h));
    float rho = __fsqrt_rn(__fmul_rn(s, 0.0078125f));  // explicit IEEE sqrt (flag-proof)
    if (!(rho > kRhoEps)) rho = kRhoEps;
    const uint16_t a_bits = bf16_f32(__fdiv_rn(rho, kSigmaC));
    const float inv = __fdiv_rn(kSigmaC, rho);
    zrow[4 * static_cast<int>(lane) + 0] = __half2float(__float2half_rn(__fmul_rn(d0, inv)));
    zrow[4 * static_cast<int>(lane) + 1] = __half2float(__float2half_rn(__fmul_rn(d1, inv)));
    zrow[4 * static_cast<int>(lane) + 2] = __half2float(__float2half_rn(__fmul_rn(d2, inv)));
    zrow[4 * static_cast<int>(lane) + 3] = __half2float(__float2half_rn(__fmul_rn(d3, inv)));
    __syncwarp();
    encode_row_warp<BB>(zrow, obase + t * CR, my, lane);
    if (lane == 0) reinterpret_cast<uint16_t*>(obase + kBlock * CR)[t] = a_bits;
    __syncwarp();
  }
  }  // for it (sealed blocks of this launch)
  if (STEP_MODE && threadIdx.x == 0) a.ctr[g * 2 + side] = target;  // stream-ordered after stores
}

}  // namespace

void upload_codebook(cudaStream_t stream) {
  cudaMemcpyToSymbolAsync(kCptcTab64_dev, kCptcTab64.data(), kTab64N * sizeof(double), 0,
                          cudaMemcpyHostToDevice, stream);
  static float host_c1024[1024];
  for (uint32_t w = 0; w < 1024; ++w) {
    const int h = cptc_h(w);
    const float v = static_cast<float>(kCptcTab64[h < 64 ? static_cast<std::size_t>(h)
                                                        : static_cast<std::size_t>(126 - h)]);
    host_c1024[w] = h < 64 ? v : -v;  // seal_ref::codebook1024's sign rule, fp16-exact in fp32
  }
  cudaMemcpyToSymbolAsync(kCptc1024_dev, host_c1024, sizeof host_c1024, 0, cudaMemcpyHostToDevice, stream);
  // synchronous (init path): the static host_c1024 must stay alive until the copy retires even if
  // the caller's stream is non-blocking and never synced, and the read arm's first __ldg must see
  // the table - the Decoder fetches the symbol pointer right after this call
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

const float* cptc1024_dev() {
  void* p = nullptr;
  cudaGetSymbolAddress(&p, kCptc1024_dev);
  return static_cast<const float*>(p);
}

bool verify_codebook(double* host_back, cudaStream_t stream) {
  (void)stream;
  return cudaMemcpyFromSymbol(host_back, kCptcTab64_dev, kTab64N * sizeof(double)) == cudaSuccess;
}

void fill_device_consts(SealDeviceConsts* host_out, cudaStream_t stream) {
  device_consts_kernel<<<1, 1, 0, stream>>>();
  (void)cudaStreamSynchronize(stream);
  cudaMemcpyFromSymbol(host_out, g_consts_dev, sizeof *host_out);
}

namespace {
// dynamic-smem attribute per (kernel, device): constant memory and func attrs are per-device state;
// the KV-head split runs the same launcher on both cards, and a graph capture can precede any bulk pack
template <bool STEP>
inline void ensure_pack_attr() {
  static unsigned done = 0;
  int dev = 0;
  cudaGetDevice(&dev);
  if (done & (1u << unsigned(dev))) return;
  cudaFuncSetAttribute(seal_pack_kernel<4, STEP>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<4>());
  done |= 1u << unsigned(dev);
}
}  // namespace

void seal_pack_blocks(cudaStream_t stream, const SealPackArgs& a) {
  ensure_pack_attr<false>();
  const dim3 grid(static_cast<unsigned>(a.nblk), static_cast<unsigned>(a.heads), 2);
  seal_pack_kernel<4, false><<<grid, 256, smem_bytes<4>(), stream>>>(a);
}

void seal_step(cudaStream_t stream, const SealPackArgs& a) {
  // fixed launch: one block per (head, side); STEP_MODE derives the frontier from device pos
  ensure_pack_attr<true>();
  const dim3 grid(1, static_cast<unsigned>(a.heads), 2);
  seal_pack_kernel<4, true><<<grid, 256, smem_bytes<4>(), stream>>>(a);
}

namespace {
__global__ void seal_rotate_kernel(const float* raw, uint16_t* out, int n_rows) {
  const int row = static_cast<int>(blockIdx.x) * blockDim.y + static_cast<int>(threadIdx.y);
  if (row >= n_rows) return;
  const unsigned lane = threadIdx.x;
  float v[4];
  uint16_t bits[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) v[e] = raw[static_cast<std::size_t>(row) * kHeadDim + 4 * lane + e];
  seal_rotate_warp_bits(v, lane, bits);
#pragma unroll
  for (int e = 0; e < 4; ++e) out[static_cast<std::size_t>(row) * kHeadDim + 4 * lane + e] = bits[e];
}
}  // namespace

void seal_rotate_rows(cudaStream_t stream, const float* raw, uint16_t* out, int n_rows) {
  const dim3 block(32, 8);
  seal_rotate_kernel<<<(n_rows + 7) / 8, block, 0, stream>>>(raw, out, n_rows);
}

namespace {
// prefill mirror (S3b-b2, RAW-RING since S3c-1): chunk rows [pos0, pos0+nrows) of bf16 scratch
// [nrows][heads][128] -> sink (positions < kSink) and ring slot ((pos-kSink)&(kRing-1)). Plain
// bf16 scatter - the rotation is codec-internal (pack's rotate_src). One warp per (row, head, side).
__global__ void seal_mirror_kernel(const uint16_t* src_k, const uint16_t* src_v, int pos0, int nrows,
                                   uint16_t* sink_k, uint16_t* sink_v, uint16_t* ring_k, uint16_t* ring_v,
                                   int heads) {
  const int t = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.y);
  if (t >= nrows) return;
  const int g = static_cast<int>(blockIdx.y), side = static_cast<int>(blockIdx.z);
  const unsigned lane = threadIdx.x;
  const int pos = pos0 + t;
  const uint2 raw = *reinterpret_cast<const uint2*>(
      (side ? src_v : src_k) + (static_cast<int64_t>(t) * heads + g) * kHeadDim + 4 * lane);
  uint16_t* dst;
  if (pos < kSink)
    dst = (side ? sink_v : sink_k) + (static_cast<int64_t>(pos) * heads + g) * kHeadDim + 4 * lane;
  else
    dst = (side ? ring_v : ring_k) + (static_cast<int64_t>((pos - kSink) & (kRing - 1)) * heads + g) * kHeadDim +
          4 * lane;
  *reinterpret_cast<uint2*>(dst) = raw;
}
}  // namespace

void seal_mirror_rows(cudaStream_t stream, const uint16_t* src_k, const uint16_t* src_v, int pos0, int nrows,
                      uint16_t* sink_k, uint16_t* sink_v, uint16_t* ring_k, uint16_t* ring_v, int heads) {
  if (nrows <= 0) return;
  const dim3 block(32, 8);
  const dim3 grid((nrows + 7) / 8, heads, 2);
  seal_mirror_kernel<<<grid, block, 0, stream>>>(src_k, src_v, pos0, nrows, sink_k, sink_v, ring_k, ring_v, heads);
}

namespace {
// gate helper (S3c-1): half-warp decode of every stored row, out[bi][side][head][16][128]
__global__ void seal_decode_test_kernel(const uint8_t* k_blk, const uint8_t* v_blk, const uint8_t* aux,
                                        uint16_t* out, int heads, const float* cptc1024) {
  const int bi = static_cast<int>(blockIdx.x) >> 1;
  const int t = (static_cast<int>(blockIdx.x) & 1) * 8 + static_cast<int>(threadIdx.x >> 4);
  const int g = static_cast<int>(blockIdx.y), side = static_cast<int>(blockIdx.z);
  const unsigned lane = threadIdx.x & 15u;   // dims 8*lane (logical, within the half-warp)
  const unsigned phys = threadIdx.x & 31u;   // physical lane - the helper's shuffles need it
  const uint8_t* obase = (side ? v_blk : k_blk) + (static_cast<int64_t>(bi) * heads + g) * spec(4, 4).k_bytes;
  const uint16_t a_bits = reinterpret_cast<const uint16_t*>(obase + kBlock * code_bytes(4))[t];
  uint16_t bits[8];
  seal_decode_row_halfwarp(obase + t * code_bytes(4), lane, a_bits,
                           aux + (static_cast<int64_t>(bi) * heads + g) * kAuxBytes, static_cast<unsigned>(side),
                           cptc1024, bits, phys);
  uint16_t* dst =
      out + ((((static_cast<int64_t>(bi) * 2 + side) * heads + g) * kBlock) + t) * kHeadDim + 8 * static_cast<int>(lane);
  reinterpret_cast<uint4*>(dst)[0] = make_uint4(unsigned(bits[0]) | (unsigned(bits[1]) << 16),
                                                unsigned(bits[2]) | (unsigned(bits[3]) << 16),
                                                unsigned(bits[4]) | (unsigned(bits[5]) << 16),
                                                unsigned(bits[6]) | (unsigned(bits[7]) << 16));
}
}  // namespace

void seal_decode_test(cudaStream_t stream, const uint8_t* k_blk, const uint8_t* v_blk, const uint8_t* aux,
                      uint16_t* out, int heads, int nblk) {
  const dim3 grid(nblk * 2, heads, 2);
  seal_decode_test_kernel<<<grid, 128, 0, stream>>>(k_blk, v_blk, aux, out, heads, cptc1024_dev());
}

}  // namespace oblinfer::arch::inkling::kernels::seal
