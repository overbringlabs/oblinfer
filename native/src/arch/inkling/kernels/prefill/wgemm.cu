// Grouped expert GEMMs of the prefill (model._moe_grouped) over NVFP4 / MXFP8 experts decoded on the fly.
//
// Design. A CTA computes up to 128 activation rows x 128 weight rows, K in steps of 64, mma.m16n8k16 BF16 with
// FP32 accumulation. The 8 warps split the weight rows (16 each) and every warp covers all of the tile's
// activation rows, so each weight element is decoded exactly once per CTA, straight from the staged checkpoint
// codes into the MMA B fragments in registers (no BF16 weight tile in shared memory):
//   NVFP4: bf16((e2m1 * e4m3 block scale) * factor)      (model.decode_experts)
//   MXFP8: bf16(e4m3 * 2^(e8m0 - 127))                    (model.decode_experts)
// Activation rows (gathered by pair for the experts) and the weight codes stream in through 16-byte cp.async:
// activations in 3 stages of 64 elements, the codes in 2 slots of 128-byte (64-byte for the NVFP4 down
// projection) row pieces, so DRAM reads whole lines and small chunks, which are bound by the weight bytes, keep
// enough loads in flight. One barrier per step. Code rows are padded in shared memory so the 8 rows of a fragment
// load hit distinct banks. m16 row blocks past the tile's row count skip their MMAs (zero-filled copies).
// The per-element products and the k order of the FP32 sums are those of the BF16 MMA over decoded rows.
// Epilogues: gate/up (w13 rows interleaved, 2i gate and 2i + 1 up, so each thread holds gate and up of the same
// i): act = bf16(softcap(bf16 g, 4) * sigmoid(bf16 g) * softcap(bf16 u, 25)); down: bf16 per pair placed at
// t * 8 + slot (moe_combine sums the slots in order: deterministic).
#include "kernels/prefill/common.cuh"
#include "kernels/prefill/prefill.h"

#include <cmath>
#include <stdexcept>

namespace ingine::kernels::prefill {
namespace {

enum class Mode { Up, Down };
constexpr int FMT_NVFP4 = 0, FMT_MXFP8 = 1;

constexpr int TN = 128, BK = 64;
constexpr int NT = 256;
constexpr int KCH = BK / 8;  // 16-byte chunks per activation tile row

template <int FMT, int K, int TM>
struct Cfg {
  static constexpr int CODE_ROW = FMT == FMT_NVFP4 ? K / 2 : K;  // checkpoint bytes per weight row
  static constexpr int SCALE_ROW = FMT == FMT_NVFP4 ? K / 16 : K / 32;
  // weight chunk: 64 code bytes per row (NVFP4 128 elements, MXFP8 64)
  static constexpr int WK = FMT == FMT_NVFP4 ? 128 : 64;
  static constexpr int R = WK / BK;  // activation steps per weight chunk (NVFP4: 2, MXFP8: 1)
  // Occ-2 target for TM <= 64 (SMEM <= 50688 B on sm_120a -> 2 CTAs/SM).
  // Invariant: load_w(c) is committed with issue(c * R), so R * (WS - 1) >= AS - 1.
  static constexpr int AS = (TM <= 64 && FMT == FMT_MXFP8) ? 2 : 3;
  static constexpr int WS = (TM == 32 && FMT == FMT_NVFP4) ? 3 : (TM <= 64 ? 2 : (FMT == FMT_NVFP4 ? 3 : 4));
  static_assert(R * (WS - 1) >= AS - 1);
  static constexpr int MIN_CTA = TM <= 64 ? 2 : 1;
  static constexpr int WCODE = FMT == FMT_NVFP4 ? WK / 2 : WK;  // code bytes per row per chunk (64)
  static constexpr int WSTRIDE = WCODE + 16;                    // padded: fragment loads on distinct banks (80)
  static constexpr int W_BYTES = TN * WSTRIDE;                  // 10240
  static constexpr int A_BYTES = TM * BK * 2;
  // NVFP4 streams 8-byte scale slices per weight chunk (1024 B/slot); MXFP8 stages whole-K scales (<= 9216 B).
  static constexpr bool STREAM_SC = (FMT == FMT_NVFP4);
  static constexpr int SC_CHUNK = TN * 8;                       // 1024 B per NVFP4 chunk
  static constexpr int SC_BYTES = STREAM_SC ? WS * SC_CHUNK : TN * SCALE_ROW;
  static constexpr int OFF_W = AS * A_BYTES;
  static constexpr int OFF_SC = OFF_W + WS * W_BYTES;
  static constexpr int SMEM = OFF_SC + SC_BYTES;
  static_assert(K % WK == 0 && SMEM <= 101376);
  static_assert(MIN_CTA < 2 || SMEM <= 50688);
};

struct GemmArgs {
  const uint8_t* codes = nullptr;   // NVFP4 / MXFP8 expert codes [ecount, N, ..]
  const uint8_t* scales = nullptr;  // block scales
  const float* factors = nullptr;   // NVFP4 per-expert factor
  const uint16_t* a = nullptr;      // activations (bf16)
  MoeWork w;                        // tiles and pair lists
  uint16_t* out = nullptr;
  int ebase = 0, ecount = kExperts;  // the expert shard `codes` holds; other tiles skip
  int rank_base = -1;                // down only: write pair p at p - rank_base (compact shard return)
};

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(smem_dst)), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(smem_dst)), "l"(gmem_src));
}

__device__ __forceinline__ float softcap(float x, float cap) { return tanhf(x * (1.f / cap)) * cap; }

// One activation step of MMAs for the first MT 16-row blocks: decode kk=0 first, then per k16 group
// load A fragments via ldmatrix, issue the MT*2 MMAs, and decode kk+1 under the issued MMAs (4 regs for B).
template <int MT, int TM, class DecodeKk>
__device__ __forceinline__ void mma_step(float (&acc)[TM / 16][2][4], const uint16_t* A, int lane,
                                         DecodeKk&& decode_kk) {
  unsigned b[2][2];
  decode_kk(0, b);
#pragma unroll
  for (int kk = 0; kk < BK / 16; ++kk) {
    unsigned a[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
      ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                  smem_addr(A + swz<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mma_bf16(acc[mt][0], a[mt], b[0][0], b[0][1]);
      mma_bf16(acc[mt][1], a[mt], b[1][0], b[1][1]);
    }
    if (kk + 1 < BK / 16) decode_kk(kk + 1, b);
  }
}

// Up: A = x rows of the pairs' tokens (K = H), W = w13 (N = 2I), out act [pairs, I].
// Down: A = act rows (K = I), W = w2 (N = H), out down [T * 8, H] at pair_dst.
template <int FMT, Mode MODE, int K, int TM>
__global__ void __launch_bounds__(NT, Cfg<FMT, K, TM>::MIN_CTA) wgemm_kernel(const GemmArgs g) {
  constexpr int KS = K / BK;
  constexpr int NE = MODE == Mode::Up ? 2 * kInter : kHidden;  // expert weight rows
  using C = Cfg<FMT, K, TM>;
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* a_smem = smem;
  unsigned char* w_smem = smem + C::OFF_W;
  uint8_t* sc_smem = smem + C::OFF_SC;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  // ---- tile: n pair rows (from pb) of expert e x weight rows n0..n0+127
  constexpr int NTILES_N = NE / TN;
  const int tile_idx = blockIdx.x / NTILES_N;
  if (tile_idx >= *g.w.tiles_n) return;
  const int4 tile = g.w.tiles[tile_idx];
  const int e = tile.x - g.ebase, pb = tile.y, n = tile.z;
  if (e < 0 || e >= g.ecount) return;  // this expert lives in another device's shard
  const int n0 = (blockIdx.x % NTILES_N) * TN;
  const uint8_t* code_tile = g.codes + (int64_t(e) * NE + n0) * C::CODE_ROW;
  const uint8_t* scale_tile = g.scales + (int64_t(e) * NE + n0) * C::SCALE_ROW;

  // activation rows of this thread's cp.async chunks: rows tid / 8 + 32 i, chunk tid % 8
  const uint16_t* arow[TM / 32];
#pragma unroll
  for (int i = 0; i < TM / 32; ++i) {
    const int r = (tid >> 3) + 32 * i;
    const int rr = r < n ? r : 0;
    if constexpr (MODE == Mode::Up) arow[i] = g.a + size_t(g.w.pair_token[pb + rr]) * K;
    else arow[i] = g.a + size_t(pb + rr) * K;
  }

  auto load_a = [&](int ks) {
    uint16_t* A = reinterpret_cast<uint16_t*>(a_smem + (ks % C::AS) * C::A_BYTES);
#pragma unroll
    for (int i = 0; i < TM / 32; ++i) {
      const int r = (tid >> 3) + 32 * i, c = tid & 7;
      cp_async16(A + swz<KCH>(r, c), arow[i] + ks * BK + c * 8, r < n ? 16 : 0);
    }
  };
  auto load_w = [&](int chunk) {
    const int slot = chunk % C::WS;
    unsigned char* ws = w_smem + slot * C::W_BYTES;
    constexpr int CPR = C::WCODE / 16;  // 16-byte pieces per row (4)
#pragma unroll
    for (int i = 0; i < TN * CPR / NT; ++i) {
      const int id = tid + i * NT, row = id / CPR, ch = id % CPR;
      cp_async16(ws + row * C::WSTRIDE + ch * 16, code_tile + int64_t(row) * C::CODE_ROW + chunk * C::WCODE + ch * 16);
    }
    if constexpr (C::STREAM_SC) {
      if (tid < TN) {
        cp_async8(sc_smem + slot * C::SC_CHUNK + tid * 8, scale_tile + int64_t(tid) * C::SCALE_ROW + chunk * 8);
      }
    }
  };
  // group j: activation step j plus its weight chunk when j is the chunk's first step
  auto issue = [&](int j) {
    if (j < KS) {
      if (j % C::R == 0) load_w(j / C::R);
      load_a(j);
    }
    cp_commit();
  };

  // MXFP8 stages all block scales once with the first group; NVFP4 streams them per chunk in load_w.
  if constexpr (!C::STREAM_SC) {
    for (int id = tid; id < C::SC_BYTES / 4; id += NT)
      cp_async4(sc_smem + id * 4, scale_tile + (id * 4 / C::SCALE_ROW) * int64_t(C::SCALE_ROW) + (id * 4) % C::SCALE_ROW);
  }
#pragma unroll
  for (int j = 0; j < C::AS - 1; ++j) issue(j);

  const int c = lane & 3;
  const float factor = FMT == FMT_NVFP4 ? __ldg(g.factors + e) : 1.f;
  const int mact = min((n + 15) / 16, TM / 16);  // active m16 row blocks (same for every warp)
  float acc[TM / 16][2][4];
#pragma unroll
  for (int a = 0; a < TM / 16; ++a)
#pragma unroll
    for (int b = 0; b < 2; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

  // Pre-compute step ks's 4 k16 scales per nt (for NVFP4: E4M3 -> f16x2; for MXFP8: E8M0 -> fp32)
  auto scales_of = [&](int ks, uint32_t (&sc_h2)[2][2], float (&sc_f)[2][4]) {
    const int slot = (ks / C::R) % C::WS;
    const int sub = ks % C::R;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int row = warp * 16 + nt * 8 + (lane >> 2);
      if constexpr (FMT == FMT_NVFP4) {
        const uint32_t s4 = *reinterpret_cast<const uint32_t*>(sc_smem + slot * C::SC_CHUNK + row * 8 + sub * 4);
        sc_h2[nt][0] = e4m3x2_to_half2(static_cast<uint16_t>(s4 & 0xffffu));
        sc_h2[nt][1] = e4m3x2_to_half2(static_cast<uint16_t>(s4 >> 16));
      } else {
        const uint8_t* ms = sc_smem + row * C::SCALE_ROW + ks * 2;
        const float s0 = ms[0] ? __uint_as_float(uint32_t(ms[0]) << 23) : 5.87747175e-39f;
        const float s1 = ms[1] ? __uint_as_float(uint32_t(ms[1]) << 23) : 5.87747175e-39f;
        sc_f[nt][0] = sc_f[nt][1] = s0;
        sc_f[nt][2] = sc_f[nt][3] = s1;
      }
    }
  };

  // Software pipeline: group ks lands at cp_wait<AS - 2>(), issue(ks + AS - 1) prefetches ahead;
  // weight decoding for k16 group kk+1 runs under the MMAs of group kk.
#pragma unroll 1
  for (int ks = 0; ks < KS; ++ks) {
    cp_wait<C::AS - 2>();
    __syncthreads();
    issue(ks + C::AS - 1);
    const uint16_t* A = reinterpret_cast<const uint16_t*>(a_smem + (ks % C::AS) * C::A_BYTES);
    const unsigned char* ws = w_smem + ((ks / C::R) % C::WS) * C::W_BYTES;
    const int kbase = (ks % C::R) * BK;
    uint32_t sc_h2[2][2];
    float sc_f[2][4];
    scales_of(ks, sc_h2, sc_f);

    auto decode_kk = [&](int kk, unsigned (&b)[2][2]) {
      const int kc = kbase + kk * 16;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int row = warp * 16 + nt * 8 + (lane >> 2);
        if constexpr (FMT == FMT_NVFP4) {
          // Exact NVFP4 decode: code * scale is exact in FP16, then * factor in FP32, then round to BF16.
          const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::WSTRIDE + kc / 2);
          const uint32_t b0 = (wd.x >> (8 * c)) & 0xffu, b1 = (wd.y >> (8 * c)) & 0xffu;
          uint32_t h0, h1;
          e2m1x2_to_half2_pair(b0, b1, h0, h1);
          const __half2 sp = *reinterpret_cast<const __half2*>(&sc_h2[nt][kk >> 1]);
          const __half2 sh = (kk & 1) ? __high2half2(sp) : __low2half2(sp);
          const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sh);
          const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sh);
          const float2 f0 = __half22float2(p0), f1 = __half22float2(p1);
          b[nt][0] = pack_bf16x2(f0.x * factor, f0.y * factor);
          b[nt][1] = pack_bf16x2(f1.x * factor, f1.y * factor);
        } else {
          const float s = sc_f[nt][kk];
          const uint4 q = *reinterpret_cast<const uint4*>(ws + row * C::WSTRIDE + kc);
          const uint32_t w0 = (c >> 1) ? q.y : q.x, w1 = (c >> 1) ? q.w : q.z;
          const float2 f0 = e4m3x2_to_float2(static_cast<uint16_t>(w0 >> (16 * (c & 1))));
          const float2 f1 = e4m3x2_to_float2(static_cast<uint16_t>(w1 >> (16 * (c & 1))));
          b[nt][0] = pack_bf16x2(f0.x * s, f0.y * s);
          b[nt][1] = pack_bf16x2(f1.x * s, f1.y * s);
        }
      }
    };
    switch (mact) {
      case 1: if constexpr (1 <= TM / 16) mma_step<1, TM>(acc, A, lane, decode_kk); break;
      case 2: if constexpr (2 <= TM / 16) mma_step<2, TM>(acc, A, lane, decode_kk); break;
      case 3: if constexpr (3 <= TM / 16) mma_step<3, TM>(acc, A, lane, decode_kk); break;
      case 4: if constexpr (4 <= TM / 16) mma_step<4, TM>(acc, A, lane, decode_kk); break;
      case 5: if constexpr (5 <= TM / 16) mma_step<5, TM>(acc, A, lane, decode_kk); break;
      case 6: if constexpr (6 <= TM / 16) mma_step<6, TM>(acc, A, lane, decode_kk); break;
      case 7: if constexpr (7 <= TM / 16) mma_step<7, TM>(acc, A, lane, decode_kk); break;
      default: mma_step<TM / 16, TM>(acc, A, lane, decode_kk); break;
    }
  }
  cp_wait<0>();

#pragma unroll
  for (int mt = 0; mt < TM / 16; ++mt) {
    if (mt >= mact) continue;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = mt * 16 + (lane >> 2) + half * 8;
      if (row >= n) continue;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int cl = warp * 16 + nt * 8 + c * 2;  // column inside the tile
        const float c0 = acc[mt][nt][2 * half], c1 = acc[mt][nt][2 * half + 1];
        if constexpr (MODE == Mode::Up) {
          const float gt = round_bf16(c0), u = round_bf16(c1);
          const float sig = 1.f / (1.f + expf(-gt));
          const float v = __fmul_rn(__fmul_rn(softcap(gt, 4.f), sig), softcap(u, 25.f));
          g.out[size_t(pb + row) * kInter + (n0 + cl) / 2] = f2bf_bits(v);
        } else {
          const int p = pb + row;
          const int dst = g.rank_base >= 0 ? p - g.rank_base : g.w.pair_dst[p];
          *reinterpret_cast<uint32_t*>(g.out + size_t(dst) * kHidden + n0 + cl) = pack_bf16x2(c0, c1);
        }
      }
    }
  }
}

template <int FMT, Mode MODE, int K, int TM>
void launch(const GemmArgs& g, int grid, cudaStream_t stream) {
  constexpr int SMEM = Cfg<FMT, K, TM>::SMEM;
  // The dynamic shared memory opt-in is a per-device attribute of the function: the expert hop runs these
  // GEMMs on the second device too, so it is set on every launch, not once per process (dense::launch_ex).
  const cudaError_t attr =
      cudaFuncSetAttribute(wgemm_kernel<FMT, MODE, K, TM>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  if (attr != cudaSuccess) throw std::runtime_error("prefill wgemm: shared memory attribute failed");
  wgemm_kernel<FMT, MODE, K, TM><<<grid, NT, SMEM, stream>>>(g);
}

template <int FMT, Mode MODE, int K>
void launch_rows(const GemmArgs& g, int tm, int grid_per_row_tile, int row_tiles, cudaStream_t stream) {
  if (tm == 32) launch<FMT, MODE, K, 32>(g, grid_per_row_tile * row_tiles, stream);
  else if (tm == 64) launch<FMT, MODE, K, 64>(g, grid_per_row_tile * row_tiles, stream);
  else launch<FMT, MODE, K, 128>(g, grid_per_row_tile * row_tiles, stream);
}

GemmArgs expert_args(const MoeExperts& e, const __nv_bfloat16* a, const MoeWork& w, __nv_bfloat16* out) {
  return GemmArgs{static_cast<const uint8_t*>(e.w13), static_cast<const uint8_t*>(e.w13_scale), e.w13_factor,
                  reinterpret_cast<const uint16_t*>(a), w, reinterpret_cast<uint16_t*>(out), e.ebase, e.ecount};
}

GemmArgs down_args(const MoeExperts& e, const __nv_bfloat16* a, const MoeWork& w, __nv_bfloat16* out,
                   int rank_base) {
  return GemmArgs{static_cast<const uint8_t*>(e.w2), static_cast<const uint8_t*>(e.w2_scale), e.w2_factor,
                  reinterpret_cast<const uint16_t*>(a), w, reinterpret_cast<uint16_t*>(out), e.ebase, e.ecount,
                  rank_base};
}

}  // namespace

void moe_gate_up(const MoeExperts& e, const __nv_bfloat16* x, int T, const MoeWork& w, __nv_bfloat16* act,
                 cudaStream_t stream) {
  const GemmArgs g = expert_args(e, x, w, act);
  if (e.fmt == 0) launch_rows<FMT_NVFP4, Mode::Up, kHidden>(g, moe_tile_rows(T), 2 * kInter / TN, moe_max_tiles(T), stream);
  else launch_rows<FMT_MXFP8, Mode::Up, kHidden>(g, moe_tile_rows(T), 2 * kInter / TN, moe_max_tiles(T), stream);
}

void moe_down(const MoeExperts& e, const __nv_bfloat16* act, int T, const MoeWork& w, __nv_bfloat16* down,
              cudaStream_t stream, int rank_base) {
  const GemmArgs g = down_args(e, act, w, down, rank_base);
  if (e.fmt == 0) launch_rows<FMT_NVFP4, Mode::Down, kInter>(g, moe_tile_rows(T), kHidden / TN, moe_max_tiles(T), stream);
  else launch_rows<FMT_MXFP8, Mode::Down, kInter>(g, moe_tile_rows(T), kHidden / TN, moe_max_tiles(T), stream);
}

}  // namespace ingine::kernels::prefill
