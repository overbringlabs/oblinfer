// Prefill attention (flex.attend + model._visit's output gate) as a flash-attention kernel for 24 query /
// 8 KV heads, head dim 128. One launch covers `head_count` of the KV heads against this device's cache shard
// (a KV-head split runs one launch per device); q, rel, proj and out are addressed by absolute head.
//
// Design. A CTA owns one KV head and BR query rows of the chunk (BR = NW*16, default NW=8 -> 128;
// OBLINFER_PREFILL_ATTN_BR), rows ordered (token, head of the GQA group):
// row R is token R / 3, head 3 g + R % 3, so all of them read the same keys and values and every key/value
// tile in shared memory serves BR rows. NW warps of 16 rows. Q (BF16) stays in registers as m16n8k16 A
// fragments. Per 64-key tile: S = Q K^T with BF16 MMA and FP32 accumulation (BF16 values are exact, as in
// flex's TF32 dots), scale 1/sqrt(128), relative bias rel_logits[t, h, d] for distances d < 1024, mask
// (causal, window, empty slots), online softmax in FP32 (base 2), P = FP16(p * 2^15) (an FP16 / TF32 10-bit
// mantissa without FP16's underflow below 2^-14), O += P V with FP16 MMA (values converted BF16/E4M3 -> FP16
// when staged: exact for the model's RMS-normed values), FP32 accumulation. The row sum uses the FP32 p.
// Epilogue: o = O 2^-15 / l, lse = ln(sum e^s), o * sigmoid(lse - sink) rounded to BF16, times
// sigmoid(gate), rounded to BF16.
// Keys/values are staged through registers into double-buffered swizzled shared memory: tile i + 1 is loaded
// from global memory at the start of tile i and stored to the other buffer right after tile i's Q.K^T (one
// barrier per tile); fragment loads of a k16 group are issued before its MMAs. Keys are either implicit (key j at
// position j: the full-attention cache prefix) or explicit (kpos, the sliding ring + chunk rows) with per-tile
// position bounds deciding which tiles are skipped, need no mask, or need the bias. CTAs run heaviest row tiles
// (latest tokens) first.
#include "kernels/prefill/common.cuh"
#include "kernels/prefill/prefill.h"

#include "kernels/seal/seal.h"
#include "kernels/seal/seal_decode.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
namespace oblinfer::kernels::prefill {
namespace {

constexpr int D = kHeadDim;   // 128
constexpr int DCH = D / 8;    // 16-byte chunks per 16-bit row
constexpr int BK = kAttnKeyTile;
constexpr int GQA = kHeads / kKvHeads;

// Query tile: NW warps of 16 rows -> NT threads, BR query rows per CTA. OBLINFER_PREFILL_ATTN_BR picks the
// arm from {128, 160, 192}; __launch_bounds__(NT, 1) caps registers at 65536/NT (256/204/170), so BR=256
// (NW=16, cap 128) cannot hold the persistent qf+o+sc arrays without spilling and is not implemented.
// Smem is BR-independent (the key tile BK, not the query tile, sizes it).
// DESIGN GATE (20261204, nvcc 13.5 sm_120a -O3 -Xptxas -v): NW=8 is spill-free (242-255 regs, identical
// allocation to the pre-template kernel). NW=10 and NW=12 SPILL in every {BF16,FP8}x{full,sliding} arm
// (ptxas pins 168 regs and spills 100-392 B stores / 80-476 B loads per thread) — the live peak exceeds
// even the NW=10 cap. Both rungs therefore ship unflipped: the default stays 128, and 160/192 are
// experimental env-only arms (WS-P1 kill condition; an o-accumulator restructure would be needed to fit).
constexpr int kAttnBrDefault = 128;
constexpr int GATE_COL = kHeads * kHeadDim;                       // 3072
constexpr int SINK_COL = 2 * kHeads * kHeadDim + kHeads * kRel;   // 6528
constexpr float kScale = 0.08838834764831845f;                    // 128 ** -0.5
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kScaleLog2e = kScale * kLog2e;
constexpr float kLn2 = 0.6931471805599453f;
constexpr float kPScale = 32768.f, kPUnscale = 1.f / 32768.f;

struct Smem {
  uint16_t k[2][BK * D];  // FP16 keys, swizzled [64][16 chunks]
  uint16_t v[2][BK * D];  // FP16 values
  int kpos[2][BK];
  int4 bounds[kAttnMaxTiles];
  int list[kAttnMaxTiles];
  int nlist;
};

template <bool FP8, int NW>
struct KvRegs {
  static constexpr int NT = NW * 32;
  static constexpr int NVEC = BK * D / (FP8 ? 16 : 8);  // 16-byte vectors of K (and V) per tile
  static constexpr int N = (NVEC + NT - 1) / NT;        // 16-byte loads per thread per matrix
  // NT need not divide NVEC; the load/store loops guard the ragged tail.
  uint4 k[N], v[N];
  int kp;
};

template <bool FP8, bool EXPLICIT, int NW>
__device__ __forceinline__ void load_tile(const AttnParams& p, int g, int j0, KvRegs<FP8, NW>& r) {
  constexpr int NT = NW * 32;
  const int tid = threadIdx.x;
  const int CC = p.cache_heads * D;  // channels of a key / value row on this device
  if constexpr (FP8) {
    const uint8_t* K = static_cast<const uint8_t*>(p.k);
    const uint8_t* V = static_cast<const uint8_t*>(p.v);
#pragma unroll
    for (int i = 0; i < r.N; ++i) {
      const int id = tid + i * NT, row = id >> 3, c = id & 7;
      if constexpr (r.N * NT > r.NVEC)
        if (id >= r.NVEC) continue;
      const int j = j0 + row;
      if (j < p.L) {
        const size_t off = size_t(j) * CC + g * D + c * 16;
        r.k[i] = __ldg(reinterpret_cast<const uint4*>(K + off));
        r.v[i] = __ldg(reinterpret_cast<const uint4*>(V + off));
      } else {
        r.k[i] = r.v[i] = make_uint4(0, 0, 0, 0);
      }
    }
  } else {
    const uint16_t* K = static_cast<const uint16_t*>(p.k);
    const uint16_t* V = static_cast<const uint16_t*>(p.v);
    const bool seal_on = p.seal_k_blk != nullptr;  // SealKV read arm (S3c-3): rows resolve from regions
    namespace sl = oblinfer::arch::inkling::kernels::seal;
    const int bnd = seal_on ? sl::seal_boundary(p.L) : 0;
#pragma unroll
    for (int i = 0; i < r.N; ++i) {
      const int id = tid + i * NT, row = id >> 4, c = id & 15;
      if constexpr (r.N * NT > r.NVEC)
        if (id >= r.NVEC) continue;
      const int j = j0 + row;
      if (!seal_on) {
        if (j < p.L) {
          const size_t off = size_t(j) * CC + g * D + c * 8;
          r.k[i] = __ldg(reinterpret_cast<const uint4*>(K + off));
          r.v[i] = __ldg(reinterpret_cast<const uint4*>(V + off));
        } else {
          r.k[i] = r.v[i] = make_uint4(0, 0, 0, 0);
        }
        continue;
      }
      // uniform shuffle participation: past-the-end rows decode the last valid row, zeroed below
      const int jj = j < p.L ? j : p.L - 1;
      uint4 kr, vr;
      if (jj >= bnd) {  // ring: true-frame bf16 at slot (jj-kSink) mod kRing
        const size_t ro = size_t(sl::ring_slot(jj)) * CC + g * D + c * 8;
        kr = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(p.seal_ring_k) + ro));
        vr = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(p.seal_ring_v) + ro));
      } else if (jj >= sl::kSink) {  // sealed: half-warp decode (16 threads x 8 dims = this mapping)
        const int bi = sl::sealed_block(jj), t = (jj - sl::kSink) & (sl::kBlock - 1);
        const size_t krec = (size_t(bi) * p.cache_heads + g) * sl::spec(4, 4).k_bytes;
        const uint8_t* ok = p.seal_k_blk + krec;
        const uint8_t* ov = p.seal_v_blk + krec;
        const uint8_t* rec = p.seal_aux + (size_t(bi) * p.cache_heads + g) * sl::kAuxBytes;
        uint16_t kb[8], vb[8];
        sl::seal_decode_row_halfwarp(ok + t * sl::code_bytes(4), c,
                                     reinterpret_cast<const uint16_t*>(ok + sl::kBlock * sl::code_bytes(4))[t],
                                     rec, 0u, p.seal_cptc, kb, (row & 1) * 16 + c);
        sl::seal_decode_row_halfwarp(ov + t * sl::code_bytes(4), c,
                                     reinterpret_cast<const uint16_t*>(ov + sl::kBlock * sl::code_bytes(4))[t],
                                     rec, 1u, p.seal_cptc, vb, (row & 1) * 16 + c);
        kr = make_uint4(unsigned(kb[0]) | (unsigned(kb[1]) << 16), unsigned(kb[2]) | (unsigned(kb[3]) << 16),
                        unsigned(kb[4]) | (unsigned(kb[5]) << 16), unsigned(kb[6]) | (unsigned(kb[7]) << 16));
        vr = make_uint4(unsigned(vb[0]) | (unsigned(vb[1]) << 16), unsigned(vb[2]) | (unsigned(vb[3]) << 16),
                        unsigned(vb[4]) | (unsigned(vb[5]) << 16), unsigned(vb[6]) | (unsigned(vb[7]) << 16));
      } else {  // sink: true-frame bf16 at the linear position
        const size_t so = size_t(jj) * CC + g * D + c * 8;
        kr = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(p.seal_sink_k) + so));
        vr = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(p.seal_sink_v) + so));
      }
      if (j >= p.L) kr = vr = make_uint4(0, 0, 0, 0);
      r.k[i] = kr;
      r.v[i] = vr;
    }
  }
  if constexpr (EXPLICIT) {
    if (tid < BK) r.kp = __ldg(p.kpos + j0 + tid);
  }
}

__device__ __forceinline__ uint32_t bf16x2_to_half2(uint32_t u) { return pack_half2(bf_lo(u), bf_hi(u)); }

template <bool FP8, bool EXPLICIT, int NW>
__device__ __forceinline__ void store_tile(Smem& s, int buf, const KvRegs<FP8, NW>& r) {
  constexpr int NT = NW * 32;
  const int tid = threadIdx.x;
  if constexpr (FP8) {
#pragma unroll
    for (int i = 0; i < r.N; ++i) {
      const int id = tid + i * NT, row = id >> 3, c = id & 7;
      if constexpr (r.N * NT > r.NVEC)
        if (id >= r.NVEC) continue;
      const uint32_t kw[4] = {r.k[i].x, r.k[i].y, r.k[i].z, r.k[i].w};
      const uint32_t vw[4] = {r.v[i].x, r.v[i].y, r.v[i].z, r.v[i].w};
      uint4 k0, k1, v0, v1;
      k0.x = e4m3x2_to_half2(kw[0] & 0xffff); k0.y = e4m3x2_to_half2(kw[0] >> 16);
      k0.z = e4m3x2_to_half2(kw[1] & 0xffff); k0.w = e4m3x2_to_half2(kw[1] >> 16);
      k1.x = e4m3x2_to_half2(kw[2] & 0xffff); k1.y = e4m3x2_to_half2(kw[2] >> 16);
      k1.z = e4m3x2_to_half2(kw[3] & 0xffff); k1.w = e4m3x2_to_half2(kw[3] >> 16);
      v0.x = e4m3x2_to_half2(vw[0] & 0xffff); v0.y = e4m3x2_to_half2(vw[0] >> 16);
      v0.z = e4m3x2_to_half2(vw[1] & 0xffff); v0.w = e4m3x2_to_half2(vw[1] >> 16);
      v1.x = e4m3x2_to_half2(vw[2] & 0xffff); v1.y = e4m3x2_to_half2(vw[2] >> 16);
      v1.z = e4m3x2_to_half2(vw[3] & 0xffff); v1.w = e4m3x2_to_half2(vw[3] >> 16);
      *reinterpret_cast<uint4*>(&s.k[buf][swz<DCH>(row, 2 * c)]) = k0;
      *reinterpret_cast<uint4*>(&s.k[buf][swz<DCH>(row, 2 * c + 1)]) = k1;
      *reinterpret_cast<uint4*>(&s.v[buf][swz<DCH>(row, 2 * c)]) = v0;
      *reinterpret_cast<uint4*>(&s.v[buf][swz<DCH>(row, 2 * c + 1)]) = v1;
    }
  } else {
#pragma unroll
    for (int i = 0; i < r.N; ++i) {
      const int id = tid + i * NT, row = id >> 4, c = id & 15;
      if constexpr (r.N * NT > r.NVEC)
        if (id >= r.NVEC) continue;
      uint4 k, v;
      k.x = bf16x2_to_half2(r.k[i].x); k.y = bf16x2_to_half2(r.k[i].y);
      k.z = bf16x2_to_half2(r.k[i].z); k.w = bf16x2_to_half2(r.k[i].w);
      v.x = bf16x2_to_half2(r.v[i].x); v.y = bf16x2_to_half2(r.v[i].y);
      v.z = bf16x2_to_half2(r.v[i].z); v.w = bf16x2_to_half2(r.v[i].w);
      *reinterpret_cast<uint4*>(&s.k[buf][swz<DCH>(row, c)]) = k;
      *reinterpret_cast<uint4*>(&s.v[buf][swz<DCH>(row, c)]) = v;
    }
  }
  if constexpr (EXPLICIT) {
    if (tid < BK) s.kpos[buf][tid] = r.kp;
  }
}

template <bool FP8, bool EXPLICIT, int NW>
__global__ void __launch_bounds__(NW * 32, 1) attn_kernel(const AttnParams p) {
  constexpr int NT = NW * 32, BR = NW * 16;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  Smem& s = *reinterpret_cast<Smem*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // blockIdx.y is this launch's KV head (g_local); g is its head in the model (q / rel / out indexing)
  const int g_local = blockIdx.y, g = p.head_begin + g_local;
  const int rows = GQA * p.T;
  const int R0 = (gridDim.x - 1 - blockIdx.x) * BR;  // heaviest (latest) rows first

  // ---- Q tile -> registers (staged through the key buffers)
  {
    uint16_t* stage = &s.k[0][0];
#pragma unroll
    for (int i = 0; i < (BR * DCH) / NT; ++i) {
      const int id = tid + i * NT, r = id >> 4, c = id & 15;
      const int R = min(R0 + r, rows - 1);
      const int t = R / GQA, h = g * GQA + R % GQA;
      cp_async16(stage + swz<DCH>(r, c), p.q + (size_t(t) * kHeads + h) * D + c * 8);
    }
    cp_commit();
  }
  // per-thread rows: lane / 4 and lane / 4 + 8 of the warp's 16
  int qpos[2];
  const uint16_t* relp[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int R = min(R0 + warp * 16 + (lane >> 2) + r * 8, rows - 1);
    const int t = R / GQA, h = g * GQA + R % GQA;
    qpos[r] = p.pos0 + t;
    relp[r] = reinterpret_cast<const uint16_t*>(p.rel) + (size_t(t) * kHeads + h) * kRelExtent;
  }
  const int qmin = p.pos0 + R0 / GQA;
  const int qmax = p.pos0 + min(R0 + BR - 1, rows - 1) / GQA;

  // ---- key tiles to visit
  int first = 0, ntiles = 0;
  if constexpr (EXPLICIT) {
    const int total = (p.L + BK - 1) / BK;
    if (tid < total) s.bounds[tid] = p.bounds[tid];
    __syncthreads();
    if (tid == 0) {
      int n = 0;
      for (int i = 0; i < total; ++i) {
        const int4 b = s.bounds[i];
        const bool reach = b.w && qmax - b.x >= 0 && (p.window == 0 || qmin - b.y < p.window);
        if (reach) s.list[n++] = i;
      }
      s.nlist = n;
    }
  } else {
    const int lo = p.window ? max(0, qmin - p.window + 1) : 0;
    const int hi = min(qmax, p.L - 1);
    first = lo / BK;
    ntiles = hi >= lo ? hi / BK - first + 1 : 0;
  }
  cp_wait<0>();
  __syncthreads();
  if constexpr (EXPLICIT) ntiles = s.nlist;

  unsigned qf[DCH / 2][4];
#pragma unroll
  for (int kk = 0; kk < DCH / 2; ++kk) {
    ldmatrix_x4(qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3],
                smem_addr(&s.k[0][0] + swz<DCH>(warp * 16 + (lane & 15), kk * 2 + (lane >> 4))));
    // Convert BF16 Q fragments -> FP16 once for HMMA.F16 Q.K^T (exact for L2-clipped Q).
#pragma unroll
    for (int f = 0; f < 4; ++f) qf[kk][f] = bf16x2_to_half2(qf[kk][f]);
  }
  __syncthreads();  // Q staging is overwritten by the first key tile

  auto tile_at = [&](int i) { return EXPLICIT ? s.list[i] : first + i; };

  float o[D / 8][4];
#pragma unroll
  for (int i = 0; i < D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

  KvRegs<FP8, NW> regs;
  if (ntiles > 0) {
    load_tile<FP8, EXPLICIT, NW>(p, g_local, tile_at(0) * BK, regs);
    store_tile<FP8, EXPLICIT, NW>(s, 0, regs);
  }
  __syncthreads();

#pragma unroll 1
  for (int i = 0; i < ntiles; ++i) {
    const int kt = tile_at(i), buf = i & 1;
    if (i + 1 < ntiles) load_tile<FP8, EXPLICIT, NW>(p, g_local, tile_at(i + 1) * BK, regs);

    // tile class (uniform over the CTA)
    int kmin, kmax;
    bool allv;
    if constexpr (EXPLICIT) {
      const int4 b = s.bounds[kt];
      kmin = b.x, kmax = b.y, allv = b.z != 0;
    } else {
      kmin = kt * BK;
      kmax = min(kt * BK + BK - 1, p.L - 1);
      allv = kt * BK + BK <= p.L;
    }
    const int dmin = qmin - kmax, dmax = qmax - kmin;
    const bool need_mask = !(allv && dmin >= 0 && (p.window == 0 || dmax < p.window));
    const bool need_bias = dmin < kRelExtent;

    // ---- S = Q K^T via FP16->FP32 MMA (exact for BF16/E4M3 inputs, FP32 scores for softmax accuracy)
    float sc[BK / 8][4];
#pragma unroll
    for (int nt = 0; nt < BK / 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
    const uint16_t* Ks = s.k[buf];
#pragma unroll
    for (int kk = 0; kk < DCH / 2; ++kk) {
      unsigned b[BK / 16][4];
#pragma unroll
      for (int np = 0; np < BK / 16; ++np)
        ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3],
                    smem_addr(Ks + swz<DCH>(np * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1))));
#pragma unroll
      for (int np = 0; np < BK / 16; ++np) {
        mma_f16(sc[2 * np], qf[kk], b[np][0], b[np][1]);
        mma_f16(sc[2 * np + 1], qf[kk], b[np][2], b[np][3]);
      }
    }
    if (i + 1 < ntiles) store_tile<FP8, EXPLICIT, NW>(s, buf ^ 1, regs);

    // ---- scores (log2 units), bias, mask
    float rmax[2] = {m[0], m[1]};
#pragma unroll
    for (int nt = 0; nt < BK / 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int r = e >> 1, jl = nt * 8 + (lane & 3) * 2 + (e & 1);
        float x;
        if (need_mask || need_bias) {
          x = sc[nt][e] * kScale;
          const int kp = EXPLICIT ? s.kpos[buf][jl] : kt * BK + jl;
          const int d = qpos[r] - kp;
          const bool ok = kp >= 0 && d >= 0 && (p.window == 0 || d < p.window) && (EXPLICIT || kp < p.L);
          if (need_bias && ok && d < kRelExtent) x += bf2f(__ldg(relp[r] + d));
          x = ok ? x * kLog2e : -INFINITY;
        } else {
          x = sc[nt][e] * kScaleLog2e;
        }
        sc[nt][e] = x;
        rmax[r] = fmaxf(rmax[r], x);
      }
    }
    float mref[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
      mref[r] = rmax[r] == -INFINITY ? 0.f : rmax[r];
      const float alpha = exp2f(m[r] - mref[r]);
      m[r] = rmax[r];
      if (__any_sync(0xffffffffu, alpha != 1.f)) {
        l[r] *= alpha;
#pragma unroll
        for (int dt = 0; dt < D / 8; ++dt) {
          o[dt][2 * r] *= alpha;
          o[dt][2 * r + 1] *= alpha;
        }
      }
    }
#pragma unroll
    for (int nt = 0; nt < BK / 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float pv = exp2f(sc[nt][e] - mref[e >> 1]);
        l[e >> 1] += pv;
        sc[nt][e] = pv * kPScale;
      }
    }

    // ---- O += P V (FP16 inputs, FP32 accumulation)
    const uint16_t* Vs = s.v[buf];
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      const unsigned a[4] = {pack_half2(sc[2 * kk][0], sc[2 * kk][1]), pack_half2(sc[2 * kk][2], sc[2 * kk][3]),
                             pack_half2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]),
                             pack_half2(sc[2 * kk + 1][2], sc[2 * kk + 1][3])};
#pragma unroll
      for (int dq = 0; dq < D / 32; ++dq) {
        unsigned b[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h)
          ldmatrix_x4_t(b[h][0], b[h][1], b[h][2], b[h][3],
                        smem_addr(Vs + swz<DCH>(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                                (2 * dq + h) * 2 + (lane >> 4))));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          mma_f16(o[2 * (2 * dq + h)], a, b[h][0], b[h][1]);
          mma_f16(o[2 * (2 * dq + h) + 1], a, b[h][2], b[h][3]);
        }
      }
    }

    __syncthreads();
  }

  // ---- epilogue
  const uint16_t* proj = reinterpret_cast<const uint16_t*>(p.proj);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float lr = l[r];
    lr += __shfl_xor_sync(0xffffffffu, lr, 1);
    lr += __shfl_xor_sync(0xffffffffu, lr, 2);
    const int R = R0 + warp * 16 + (lane >> 2) + r * 8;
    if (R >= rows) continue;
    const int t = R / GQA, h = g * GQA + R % GQA;
    const uint16_t* prow = proj + size_t(t) * p.ld;
    const float lse = (m[r] + log2f(lr)) * kLn2;
    const float factor = 1.f / (1.f + expf(-(lse - bf2f(prow[SINK_COL + h]))));
    uint16_t* out = reinterpret_cast<uint16_t*>(p.out) + (size_t(t) * kHeads + h) * D;
#pragma unroll
    for (int dt = 0; dt < D / 8; ++dt) {
      const int col = dt * 8 + (lane & 3) * 2;
      const uint32_t gw = *reinterpret_cast<const uint32_t*>(prow + GATE_COL + h * D + col);
      const float g0 = bf_lo(gw), g1 = bf_hi(gw);
      const float a0 = round_bf16(o[dt][2 * r] * kPUnscale / lr * factor);
      const float a1 = round_bf16(o[dt][2 * r + 1] * kPUnscale / lr * factor);
      const float s0 = 1.f / (1.f + expf(-g0)), s1 = 1.f / (1.f + expf(-g1));
      *reinterpret_cast<uint32_t*>(out + col) = pack_bf16x2(a0 * s0, a1 * s1);
    }
  }
}

template <bool FP8, bool EXPLICIT, int NW>
void launch(const AttnParams& p, cudaStream_t stream) {
  constexpr int NT = NW * 32, BR = NW * 16;
  const cudaError_t attr = cudaFuncSetAttribute(attn_kernel<FP8, EXPLICIT, NW>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Smem)));
  if (attr != cudaSuccess) throw std::runtime_error("prefill attention: shared memory attribute failed");
  const dim3 grid((GQA * p.T + BR - 1) / BR, p.head_count);
  attn_kernel<FP8, EXPLICIT, NW><<<grid, NT, sizeof(Smem), stream>>>(p);
}

// ---- sliding-visit key rows

constexpr int kRowVecs = kKvDim * 2 / 16;  // 16-byte vectors per key row (128)

__global__ void ring_gather_kernel(const uint4* __restrict__ k_ring, const uint4* __restrict__ v_ring,
                                   const int64_t* __restrict__ ring_pos, int pos0, int T, uint4* __restrict__ k_rows,
                                   uint4* __restrict__ v_rows, int* __restrict__ kpos, int kpos_rows) {
  const int i = blockIdx.x, slot = (pos0 + i) & (kRelExtent - 1);
  k_rows[size_t(i) * kRowVecs + threadIdx.x] = k_ring[size_t(slot) * kRowVecs + threadIdx.x];
  v_rows[size_t(i) * kRowVecs + threadIdx.x] = v_ring[size_t(slot) * kRowVecs + threadIdx.x];
  if (threadIdx.x == 0) kpos[i] = int(ring_pos[slot]);
  for (int r = kRelExtent + i * kRowVecs + threadIdx.x; r < kpos_rows; r += gridDim.x * kRowVecs)
    kpos[r] = r - kRelExtent < T ? pos0 + r - kRelExtent : -1;
}

__global__ void ring_update_kernel(const uint4* __restrict__ k_rows, const uint4* __restrict__ v_rows, int pos0, int T,
                                   uint4* __restrict__ k_ring, uint4* __restrict__ v_ring, int64_t* __restrict__ ring_pos) {
  const int n = min(T, kRelExtent);
  const int c = T - n + blockIdx.x;  // chunk row
  const int pos = pos0 + c, slot = pos & (kRelExtent - 1);
  k_ring[size_t(slot) * kRowVecs + threadIdx.x] = k_rows[size_t(kRelExtent + c) * kRowVecs + threadIdx.x];
  v_ring[size_t(slot) * kRowVecs + threadIdx.x] = v_rows[size_t(kRelExtent + c) * kRowVecs + threadIdx.x];
  if (threadIdx.x == 0) ring_pos[slot] = pos;
}

__global__ void bounds_kernel(const int* __restrict__ kpos, int L, int4* __restrict__ bounds) {
  const int tile = blockIdx.x, lane = threadIdx.x;
  int lo = INT_MAX, hi = INT_MIN, valid = 0;
#pragma unroll
  for (int i = 0; i < BK / 32; ++i) {
    const int j = tile * BK + i * 32 + lane;
    const int kp = j < L ? kpos[j] : -1;
    if (kp >= 0) {
      lo = min(lo, kp);
      hi = max(hi, kp);
      ++valid;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
    hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    valid += __shfl_xor_sync(0xffffffffu, valid, o);
  }
  if (lane == 0) bounds[tile] = make_int4(lo, hi, valid == BK ? 1 : 0, valid > 0 ? 1 : 0);
}

// OBLINFER_PREFILL_ATTN_BR ∈ {128, 160, 192} picks the query tile; unset or invalid uses kAttnBrDefault.
// 160/192 spill (see the gate note on kAttnBrDefault): correct but unproven arms for A/B, not defaults.
// Logged once per process — the arm changes the grid shape and the KV re-read traffic, so it belongs in
// the receipt next to the other run knobs.
int prefill_attn_br() {
  static const int br = [] {
    const char* e = std::getenv("OBLINFER_PREFILL_ATTN_BR");
    int v = e ? std::atoi(e) : 0;
    if (v != 128 && v != 160 && v != 192) v = kAttnBrDefault;
    std::fprintf(stderr, "[inkling] INFO prefill attention query tile: BR=%d%s\n", v,
                 e ? "" : " (default; OBLINFER_PREFILL_ATTN_BR=128|160|192)");
    std::fflush(stderr);
    return v;
  }();
  return br;
}

template <bool FP8>
void dispatch(const AttnParams& p, bool expl, cudaStream_t stream) {
  switch (prefill_attn_br()) {
    case 192:
      if (expl) launch<FP8, true, 12>(p, stream);
      else launch<FP8, false, 12>(p, stream);
      break;
    case 160:
      if (expl) launch<FP8, true, 10>(p, stream);
      else launch<FP8, false, 10>(p, stream);
      break;
    default:
      if (expl) launch<FP8, true, 8>(p, stream);
      else launch<FP8, false, 8>(p, stream);
      break;
  }
}

}  // namespace

void attention(const AttnParams& p, cudaStream_t stream) {
  if (p.T <= 0 || p.L <= 0 || !p.q || (!p.seal_k_blk && (!p.k || !p.v)) || !p.rel || !p.proj || !p.out)
    throw std::invalid_argument("prefill attention: missing argument");
  if (p.head_begin < 0 || p.head_count < 1 || p.head_begin + p.head_count > kKvHeads ||
      p.cache_heads < p.head_count)
    throw std::invalid_argument("prefill attention: KV-head range outside the 8 or wider than its cache shard");
  const bool expl = p.kpos != nullptr;
  if (expl && (!p.bounds || (p.L + BK - 1) / BK > kAttnMaxTiles))
    throw std::invalid_argument("prefill attention: explicit keys need bounds and at most 64 tiles");
  if (p.kv_fp8) dispatch<true>(p, expl, stream);
  else dispatch<false>(p, expl, stream);
}

void ring_gather(const __nv_bfloat16* k_ring, const __nv_bfloat16* v_ring, const int64_t* ring_pos, int pos0, int T,
                 __nv_bfloat16* k_rows, __nv_bfloat16* v_rows, int* kpos, int kpos_rows, cudaStream_t stream) {
  ring_gather_kernel<<<kRelExtent, kRowVecs, 0, stream>>>(
      reinterpret_cast<const uint4*>(k_ring), reinterpret_cast<const uint4*>(v_ring), ring_pos, pos0, T,
      reinterpret_cast<uint4*>(k_rows), reinterpret_cast<uint4*>(v_rows), kpos, kpos_rows);
}

void ring_update(const __nv_bfloat16* k_rows, const __nv_bfloat16* v_rows, int pos0, int T, __nv_bfloat16* k_ring,
                 __nv_bfloat16* v_ring, int64_t* ring_pos, cudaStream_t stream) {
  ring_update_kernel<<<std::min(T, kRelExtent), kRowVecs, 0, stream>>>(
      reinterpret_cast<const uint4*>(k_rows), reinterpret_cast<const uint4*>(v_rows), pos0, T,
      reinterpret_cast<uint4*>(k_ring), reinterpret_cast<uint4*>(v_ring), ring_pos);
}

void key_tile_bounds(const int* kpos, int L, int4* bounds, cudaStream_t stream) {
  bounds_kernel<<<(L + BK - 1) / BK, 32, 0, stream>>>(kpos, L, bounds);
}

}  // namespace oblinfer::kernels::prefill
