#include "arch/qwen35moe/kernels/prefill/prefill_moe.h"

#include "arch/qwen35moe/kernels/batch/batch_gemv.h"
#include "arch/qwen35moe/kernels/prefill/prefill_tile.cuh"

namespace oblinfer::arch::qwen35moe::kernels {
namespace {

namespace pf = prefill;

// ---- plan: counts, prefix, scatter, tile list ---------------------------------------------------------------
//
// One block. The union of a chunk's experts is at most 256 and the pairs at most 4096, so a single block
// builds the whole plan without an intermediate launch. The intra-expert order that the global atomics leave
// unspecified does not reach a result: every slot writes only its own pair's scratch row.
__global__ __launch_bounds__(pf::kThreads) void plan_kernel(const int* __restrict__ ids, int pairs, int tile_rows,
                                                           PrefillMoePlan plan) {
  __shared__ int hist[PREFILL_EXPERTS];
  for (int e = threadIdx.x; e < PREFILL_EXPERTS; e += pf::kThreads) hist[e] = 0;
  __syncthreads();
  for (int p = threadIdx.x; p < pairs; p += pf::kThreads) atomicAdd(&hist[ids[p]], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int offset = 0;
    for (int e = 0; e < PREFILL_EXPERTS; ++e) {
      plan.counts[e] = hist[e];
      plan.offsets[e] = offset;
      plan.cursor[e] = offset;
      offset += hist[e];
    }
    plan.offsets[PREFILL_EXPERTS] = offset;
  }
  __syncthreads();
  for (int p = threadIdx.x; p < pairs; p += pf::kThreads) {
    const int e = ids[p];
    const int slot = atomicAdd(&plan.cursor[e], 1);
    plan.slot_expert[slot] = e;
    plan.slot_pair[slot] = p;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int tiles = 0;
    for (int e = 0; e < PREFILL_EXPERTS; ++e) {
      const int rows = plan.counts[e];
      for (int r = 0; r < rows; r += tile_rows) {
        const int take = rows - r < tile_rows ? rows - r : tile_rows;
        plan.tiles[tiles++] = make_int4(e, plan.offsets[e] + r, take, 0);
      }
    }
    *plan.tile_count = tiles;
  }
}

// One block of one projection of one tile. gate/up read the pair's token row and store unweighted; down reads
// the pair's own scratch row and folds the router weight into the store.
enum Proj { kGate = 0, kUp = 1, kDown = 2 };

template <int MT, int PROJ, bool MMA, bool FP4 = false, int INTER = MOE_INTER, bool FP8W = false>
__global__ __launch_bounds__(pf::kThreads) void expert_kernel(const BatchExpertBlock* __restrict__ layers,
                                                             const int4* __restrict__ tiles,
                                                             const int* __restrict__ tile_count,
                                                             const int* __restrict__ slot_pair,
                                                             const float* __restrict__ x,
                                                             const float* __restrict__ pair_weight,
                                                             float* __restrict__ y,
                                                             const float* __restrict__ input_scale) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, pf::kThreads);
  if (blockIdx.x >= *tile_count) return;
  const int4 td = tiles[blockIdx.x];
  const int n0 = blockIdx.y * pf::kNT;
  constexpr bool kIsDown = PROJ == kDown;
  constexpr int kRows = kIsDown ? MOE_HIDDEN : INTER;
  constexpr int kCols = kIsDown ? INTER : MOE_HIDDEN;
  constexpr int kXStride = kIsDown ? INTER : MOE_HIDDEN;
  // from its ring, which at 128 output rows is 44 KB of shared memory; the fp16 mma and the two-byte
  // fp32-accumulate tiles both stage 64 columns, because at 128 rows a 128-column fp16 tile plus its two
  // compressed stages would pass the static budget.
  constexpr int kKT = FP4 ? 256 : pf::kKT;
  constexpr int kCP = MT <= 16 ? pf::kCpStages : 2;
  const int nrows_tile = min(pf::kNT, kRows - n0);
  const BatchExpertBlock& L = layers[td.x];

  if (L.stride_bytes == 0) {  // expert hosted on the other card: zeros for its rows
    for (int i = threadIdx.x; i < td.z * nrows_tile; i += pf::kThreads) {
      const int j = i / nrows_tile;
      const int r = i - j * nrows_tile;
      y[std::size_t(slot_pair[td.y + j]) * kRows + n0 + r] = 0.0f;
    }
    return;
  }

  const std::int64_t w_off = PROJ == kGate ? L.gate_w : (PROJ == kUp ? L.up_w : L.down_w);
  const std::int64_t s_off = PROJ == kGate ? L.gate_s : (PROJ == kUp ? L.up_s : L.down_s);
  const float scale2 = PROJ == kGate ? L.gate_scale2 : (PROJ == kUp ? L.up_scale2 : L.down_scale2);
  const std::uint8_t* we = L.w_base + std::size_t(td.x) * std::size_t(L.stride_bytes) + w_off;
  const std::uint8_t* se = L.s_base + std::size_t(td.x) * std::size_t(L.scale_stride_bytes) + s_off;
  pf::MoeRows rows{x, y, slot_pair, kIsDown ? pair_weight : nullptr, kXStride, kRows, td.y, td.z,
                   kIsDown ? 1 : MOE_TOP_K};
  if constexpr (FP8W) {
    // The unsloth dialect: e4m3 weight bytes with one BF16 scale per output row. `se` addresses that row
    // vector (the plan slots place WeightScale artifacts by the weight's axis, exactly as the SIMT arms
    // read them), the tile runs QMMA over the bytes verbatim, and the epilogue folds the row factor in.
    // The ring's 16-byte copies ride the same plane alignment the NVFP4 grouped tiles already require.
    rows.scales = reinterpret_cast<const __nv_bfloat16*>(se);
    __shared__ __align__(16) char smem[pf::smem_bytes<pf::kTypeFp8, MT, true, pf::kKT, pf::kNT, false, kCP, true>()];
    pf::tile_gemm<pf::kTypeFp8, MT, true, pf::MoeRows, pf::kKT, 0, 0, pf::kNT, false, false, kCP, true>(
        smem, we, nullptr, 1.0f, kRows, kCols, n0, rows, lut);
    return;
  }
  __shared__ __align__(16) char smem[pf::smem_bytes<pf::kTypeNvfp4, MT, MMA, kKT, pf::kNT, FP4, kCP>()];
  // Per-tensor activation scale of this projection of this expert (W4A4 only; 1 elsewhere).
  const float act_scale = input_scale ? input_scale[std::size_t(td.x) * 3 + PROJ] : 1.0f;
  // All three forms stage through the cp.async ring: the compressed stages are in flight while the current tile
  // is expanded (or, on the native FP4 path, consumed as the weight tile itself).
  pf::tile_gemm<pf::kTypeNvfp4, MT, MMA, pf::MoeRows, kKT, 0, MMA ? 0 : 1, pf::kNT, false, FP4, kCP>(
      smem, we, se, scale2, kRows, kCols, n0, rows, lut, act_scale);
}

__global__ __launch_bounds__(256) void reduce_kernel(const float* __restrict__ down, float* __restrict__ y,
                                                    int m) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= m * MOE_HIDDEN) return;
  const int t = i / MOE_HIDDEN;
  const int d = i - t * MOE_HIDDEN;
  const float* base = down + std::size_t(t * MOE_TOP_K) * MOE_HIDDEN + d;
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < MOE_TOP_K; ++k) sum += base[std::size_t(k) * MOE_HIDDEN];
  y[i] = sum;
}

// One launch of a projection: grid.x is the worst-case tile count (blocks past `tile_count` return), grid.y
// the row tiles of the projection.
template <int MT, bool MMA, bool FP4 = false, int INTER = MOE_INTER, bool FP8W = false>
cudaError_t launch_proj(const PrefillMoeArgs& args, int max_tiles, int proj, cudaStream_t stream) {
  const BatchExpertBlock* layers = args.layers;
  const int4* tiles = args.plan.tiles;
  const int* tile_count = args.plan.tile_count;
  const int* slot_pair = args.plan.slot_pair;
  if (proj == kDown) {
    const dim3 grid(max_tiles, MOE_HIDDEN / pf::kNT);
    // The down projection reads the post-silu activation of the pair's own scratch row, not the token row.
    expert_kernel<MT, kDown, MMA, FP4, INTER, FP8W><<<grid, pf::kThreads, 0, stream>>>(
        layers, tiles, tile_count, slot_pair, args.scratch_gate, args.weights, args.scratch_down,
        args.input_scale);
  } else {
    const dim3 grid(max_tiles, INTER / pf::kNT);
    float* dst = proj == kGate ? args.scratch_gate : args.scratch_up;
    if (proj == kGate) {
      expert_kernel<MT, kGate, MMA, FP4, INTER, FP8W><<<grid, pf::kThreads, 0, stream>>>(
          layers, tiles, tile_count, slot_pair, args.x, nullptr, dst, args.input_scale);
    } else {
      expert_kernel<MT, kUp, MMA, FP4, INTER, FP8W><<<grid, pf::kThreads, 0, stream>>>(
          layers, tiles, tile_count, slot_pair, args.x, nullptr, dst, args.input_scale);
    }
  }
  return cudaGetLastError();
}

// gate, up, silu and down of one chunk: the six-launch sequence's four expert launches.
template <int MT, bool MMA, bool FP4 = false, int INTER = MOE_INTER, bool FP8W = false>
cudaError_t apply_stages(const PrefillMoeArgs& args, int max_tiles, int pairs, cudaStream_t stream) {
  cudaError_t err = launch_proj<MT, MMA, FP4, INTER, FP8W>(args, max_tiles, kGate, stream);
  if (err == cudaSuccess) err = launch_proj<MT, MMA, FP4, INTER, FP8W>(args, max_tiles, kUp, stream);
  if (err == cudaSuccess)
    err = silu_mul_batch(args.scratch_gate, args.scratch_up, pairs * INTER, stream);
  if (err == cudaSuccess) err = launch_proj<MT, MMA, FP4, INTER, FP8W>(args, max_tiles, kDown, stream);
  return err;
}
template <int INTER>
cudaError_t dispatch_inter(const PrefillMoeArgs& args, int max_tiles, int pairs, bool mma, bool fp4, bool fp8w,
                           int mt, cudaStream_t stream) {
  if (fp8w) {
    // The FP8 expert tile is the QMMA form; mt was already raised to >= 16 by the caller.
    return mt == 16 ? apply_stages<16, true, false, INTER, true>(args, max_tiles, pairs, stream)
                   : apply_stages<32, true, false, INTER, true>(args, max_tiles, pairs, stream);
  }
  if (mma) {
    if (mt == 16) {
      return fp4 ? apply_stages<16, true, true, INTER>(args, max_tiles, pairs, stream)
                 : apply_stages<16, true, false, INTER>(args, max_tiles, pairs, stream);
    }
    return fp4 ? apply_stages<32, true, true, INTER>(args, max_tiles, pairs, stream)
               : apply_stages<32, true, false, INTER>(args, max_tiles, pairs, stream);
  }
  if (mt == 8) return apply_stages<8, false, false, INTER>(args, max_tiles, pairs, stream);
  if (mt == 16) return apply_stages<16, false, false, INTER>(args, max_tiles, pairs, stream);
  return apply_stages<32, false, false, INTER>(args, max_tiles, pairs, stream);
}
}  // namespace

std::size_t prefill_moe_plan_bytes() {
  struct Layout {
    int counts[PREFILL_EXPERTS];
    int offsets[PREFILL_EXPERTS + 1];
    int cursor[PREFILL_EXPERTS];
    int slot_expert[PREFILL_PAIRS];
    int slot_pair[PREFILL_PAIRS];
    int tile_count;
    int4 tiles[PREFILL_MOE_MAX_TILES];
  };
  return sizeof(Layout);
}

bool prefill_moe_plan_attach(void* device_block, PrefillMoePlan* plan) {
  if (!device_block || !plan) return false;
  auto* base = static_cast<std::uint8_t*>(device_block);
  auto take = [&base](std::size_t bytes) {
    std::uint8_t* p = base;
    base += (bytes + 15) & ~std::size_t(15);
    return p;
  };
  auto as_int = [&take](int n) { return reinterpret_cast<int*>(take(std::size_t(n) * sizeof(int))); };
  plan->counts = as_int(PREFILL_EXPERTS);
  plan->offsets = as_int(PREFILL_EXPERTS + 1);
  plan->cursor = as_int(PREFILL_EXPERTS);
  plan->slot_expert = as_int(PREFILL_PAIRS);
  plan->slot_pair = as_int(PREFILL_PAIRS);
  plan->tile_count = as_int(1);
  plan->tiles = reinterpret_cast<int4*>(take(PREFILL_MOE_MAX_TILES * sizeof(int4)));
  return true;
}

int prefill_moe_tile_rows(int m) {
  if (m <= 0 || m > PREFILL_MAX_M) return 0;
  const int avg = (m * MOE_TOP_K + PREFILL_EXPERTS - 1) / PREFILL_EXPERTS;
  return avg <= 8 ? 8 : (avg <= 16 ? 16 : 32);
}

cudaError_t prefill_moe_apply(const PrefillMoeArgs& args, cudaStream_t stream) {
  if (!args.layers || !args.x || !args.ids || !args.weights || !args.y) return cudaErrorInvalidValue;
  if (!args.scratch_gate || !args.scratch_up || !args.scratch_down) return cudaErrorInvalidValue;
  if (!args.plan.counts || !args.plan.offsets || !args.plan.cursor || !args.plan.slot_expert ||
      !args.plan.slot_pair || !args.plan.tile_count || !args.plan.tiles) {
    return cudaErrorInvalidValue;
  }
  if (args.m < 1 || args.m > PREFILL_MAX_M) return cudaErrorInvalidValue;
  const bool fp4 = args.gemm == PrefillGemm::Fp4Mma;
  const bool fp8w = args.gemm == PrefillGemm::Fp8Mma;
  const bool mma = args.gemm != PrefillGemm::Ffma;
  int mt = args.tile_rows ? args.tile_rows : prefill_moe_tile_rows(args.m);
  // The mma tile walks the tokens in 16-row fragments, so its narrowest tile is 16.
  if (mma && mt < 16) mt = 16;
  if (mt != 8 && mt != 16 && mt != 32) return cudaErrorInvalidValue;

  const int pairs = args.m * MOE_TOP_K;
  const int max_tiles = pairs / mt + PREFILL_EXPERTS;
  plan_kernel<<<1, pf::kThreads, 0, stream>>>(args.ids, pairs, mt, args.plan);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  const int inter = args.inter_dim > 0 ? args.inter_dim : MOE_INTER;
  if (inter != MOE_INTER && inter != MOE_INTER / 2) return cudaErrorInvalidValue;
  err = (inter == MOE_INTER) ? dispatch_inter<MOE_INTER>(args, max_tiles, pairs, mma, fp4, fp8w, mt, stream)
                             : dispatch_inter<MOE_INTER / 2>(args, max_tiles, pairs, mma, fp4, fp8w, mt, stream);
  if (err != cudaSuccess) return err;
  reduce_kernel<<<(args.m * MOE_HIDDEN + 255) / 256, 256, 0, stream>>>(args.scratch_down, args.y, args.m);
  return cudaGetLastError();
}

}  // namespace oblinfer::arch::qwen35moe::kernels
