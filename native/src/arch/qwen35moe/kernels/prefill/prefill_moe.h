// Grouped expert GEMM for a prompt chunk: the routed half of a prefill layer at M up to 512 tokens.
//
// The verify-width path (`kernels/batch/batch_moe.*`) plans 8 tokens x top-8 = 64 pairs and gives each
// (token, expert) pair its own row group, which is right for a draft chain (most tokens keep most of their
// experts) and hopeless at prefill width: 512 tokens x top-8 is 4096 pairs over 256 experts, so an expert
// carries ~16 rows and nothing amortises. This path keeps the same three stages and changes two things:
//
//   1. the compaction is a counting sort over all 4096 pairs, not a first-seen list of 64 — one block builds
//      the per-expert row ranges (counts, prefix, scatter) and, in the same kernel, the tile list: one
//      descriptor {expert, first slot, rows} per (expert, row tile). Row counts are data dependent (0..all),
//      so nothing about the plan reaches the host: the grid is sized to the worst case and blocks past
//      `tile_count` return.
//   2. each tile runs the shared 128-row x MT-token block body (`prefill_tile.cuh`) once per expert, so an
//      expert's weights are read from DRAM once for the whole chunk instead of once per token that asked for
//      it. MT is 8, 16 or 32 by the chunk width, chosen on the host from m alone.
//
// Stages, all enqueue-only and in the same shapes as the shipped fused path:
//   gate/up  two grouped GEMMs, [MOE_INTER, MOE_HIDDEN] each, into pair-major scratch
//   silu     h = silu(gate) * up, the shipped batch kernel (`silu_mul_batch`), in place in scratch_gate
//   down     one grouped GEMM [MOE_HIDDEN, MOE_INTER], the router weight folded into the store
//   reduce   y[t] = sum_k scratch_down[t * top_k + k]
//
// Two cards: an expert whose `stride_bytes` is 0 lives on the other card and contributes zeros, exactly as in
// the shipped path, so both cards run the same plan and the caller sums their `y`.
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "arch/qwen35moe/kernels/batch/batch_moe.h"
#include "arch/qwen35moe/kernels/moe/router.h"
#include "arch/qwen35moe/kernels/prefill/prefill_gemm.h"

namespace oblinfer::arch::qwen35moe::kernels {

inline constexpr int PREFILL_EXPERTS = ROUTER_EXPERTS;
inline constexpr int PREFILL_PAIRS = PREFILL_MAX_M * MOE_TOP_K;  // 4096
// Worst case of the tile list at the narrowest tile: every expert used, plus the extra tile an expert gets
// for a partial remainder.
inline constexpr int PREFILL_MOE_MAX_TILES = PREFILL_PAIRS / 8 + PREFILL_EXPERTS;

// Device scratch of the grouped path, sized for PREFILL_MAX_M tokens.
struct PrefillMoePlan {
  int* counts = nullptr;       // [PREFILL_EXPERTS] rows held by each expert
  int* offsets = nullptr;      // [PREFILL_EXPERTS + 1] the compaction's row ranges
  int* cursor = nullptr;       // [PREFILL_EXPERTS] scatter cursors, rebuilt by every plan
  int* slot_expert = nullptr;  // [pairs] expert of a slot
  int* slot_pair = nullptr;    // [pairs] pair index of a slot
  int* tile_count = nullptr;   // one int: descriptors written by the last plan build
  int4* tiles = nullptr;       // [PREFILL_MOE_MAX_TILES] {expert, first slot, slots, 0}
};

// Bytes one plan needs. One cuMalloc of this and `prefill_moe_plan_attach` slices it.
std::size_t prefill_moe_plan_bytes();

bool prefill_moe_plan_attach(void* device_block, PrefillMoePlan* plan);

// Row tile the grouped GEMM uses for a chunk of `m` tokens: the rows an expert carries if all 256 are hit,
// rounded up to 8/16/32. 512 tokens give 16.
int prefill_moe_tile_rows(int m);

struct PrefillMoeArgs {
  const BatchExpertBlock* layers = nullptr;  // [PREFILL_EXPERTS], indexed by expert id
  const float* x = nullptr;                  // [m, MOE_HIDDEN]
  const int* ids = nullptr;                  // [m, MOE_TOP_K], device
  const float* weights = nullptr;            // [m, MOE_TOP_K], normalized, device
  float* y = nullptr;                        // [m, MOE_HIDDEN], overwritten
  float* scratch_gate = nullptr;             // [pairs, MOE_INTER], holds h after the silu step
  float* scratch_up = nullptr;               // [pairs, MOE_INTER]
  float* scratch_down = nullptr;             // [pairs, MOE_HIDDEN]
  PrefillMoePlan plan;
  int m = 0;
  int tile_rows = 0;  // 0 picks from `m` (prefill_moe_tile_rows); 8, 16 and 32 are the instantiations
  // Arithmetic of the grouped tile. Ffma is the fp32 accumulate path and is what the parity test holds to 1e-5;
  // MmaF16 stages the weights and activations as fp16 and runs mma.sync.m16n8k16 (fp32 accumulate), which is
  // lossy: the test bounds it at 2e-3 of the output scale. Fp4Mma keeps the NVFP4 weights packed and runs the
  // native block-scaled FP4 tensor-core instruction over quantized activations, with its own bound (see the
  // parity test). MmaF16 and Fp4Mma run a 16-slot token tile at minimum. Fp8Mma is the unsloth dialect: the
  // expert planes are e4m3 bytes with one BF16 scale per output row (the table's *_s offsets address that row
  // vector), run on the native e4m3 m16n8k32 instruction with the row factor folded into the store. It is the
  // only form valid when the layer's experts are FP8; the others read those bytes as nibble-packed garbage.
  PrefillGemm gemm = PrefillGemm::Ffma;
  // The checkpoint's per-tensor activation scale, [EXPERTS][3] with gate, up and down in that order (the layout
  // of BatchExpertBlock's gate_scale2/up_scale2/down_scale2). Read by Fp4Mma only; null means 1 for every
  // projection. The activation quantizer divides by it and the store multiplies it back with the weight scale.
  const float* input_scale = nullptr;
  // Intermediate width of each expert plane on this card (MOE_INTER = 512 whole, or MOE_INTER / 2 = 256 under
  // Megatron column+row TP). 0 defaults to MOE_INTER.
  int inter_dim = MOE_INTER;
};

// Six launches: plan, gate, up, silu, down, reduce. Gate and up are separate launches because each writes its
// own scratch; they share the tile list.
cudaError_t prefill_moe_apply(const PrefillMoeArgs& args, cudaStream_t stream);

}  // namespace oblinfer::arch::qwen35moe::kernels
