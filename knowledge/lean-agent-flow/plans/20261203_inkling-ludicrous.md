# Inkling-2-Mini Ludicrous Speed Plan (supra + turbo) — 2026-12-03

Goal: maximize single-stream prefill (`pp`) and decode (`tg`) throughput for Inkling-2-Mini (NVFP4 experts L0-19, MXFP8 L20-23, DSpark spec, 262k ctx) on both hosts while respecting their PCIe & VRAM topology:
- **supra**: 2× RTX 5070 Ti 16 GB (70 SMs, 896 GB/s each), PCIe 5.0 x8 / x8, no P2P, 16 GB RAM.
- **turbo**: 2× RTX 5060 Ti 16 GB (36 SMs, 448 GB/s each), GPU0 = PCIe 4.0 x4 (~6 GB/s, ~2 GB desktop VRAM), GPU1 = PCIe 4.0 x8 (~14 GB/s, clean 16 GB), no P2P, 62 GB RAM.

## Status table

| Step | Scope / Write-set | Deps | Status | Evidence / Delta |
|---|---|---|---|---|
| 0 | Baseline & real-text corpus on turbo (`CUDA_VISIBLE_DEVICES=1,0`) & supra (`ob-ink-ep`) | — | DONE | turbo 8k: 1852 pp / 72.9 plain / 125.3 spec; 32k: 1854 pp |
| 1 | `native/src/arch/inkling/kernels/prefill/{common.cuh,wgemm.cu,moe.cu}` | 0 | DONE (`b00e65b`) | hw `cvt.rn.f16x2.e2m1x2`, streamed NVFP4 scales, `TM=64` occ-2 (96-104 regs, 0 spills, 2 CTAs/SM, 82% BF16 peak). `prefill_moe` PASS; turbo 8k 1852->1957 pp, 32/32 ids bit-exact |
| 2 | `native/src/arch/inkling/model/prefill.{h,cpp}`, `kernels/prefill/{moe.cu,prefill.h}`, `tests/prefill/test_moe.cpp` | 1 | DONE (`22660ff`) | async `hop_copy_stream_` `xm_` overlap + GPU1 partial-combine `[T, H]` (`INGINE_HOP_RETURN=f16\|f32\|exact`, default `f16` 4x less wire). `prefill_moe` PASS; turbo 8k 1957->2641 pp |
| 3 | `native/src/arch/inkling/model/prefill.cpp`, `kernels/prefill/{rows.cu,prefill.h}`, `tests/prefill/test_rows.cpp` | 2 | DONE (`74776e6`) | MMA `rel_logits` (27.2->16.2 ms turbo) + `gate_apply_fused` (kills 192 Kernel2 GEMMs + 10.7 GB DRAM, 40->19.6 ms) + kv_split GPU0 rel_logits head fix. `prefill_rows` PASS; turbo 8k 2641->2698 pp |
| 4 | `native/src/arch/inkling/kernels/prefill/{attention.cu,common.cuh}` | 3 | DONE | Direct FP8->FP16 K staging (`e4m3x2_to_half2`) + `kScaleLog2e` + warp-skip rescale (`__any_sync(alpha != 1.f)`). `prefill_attention` PASS (bit-identical err/limit). Note: HMMA.F16 QK/PV killed after overflowing to NaN at 250k on supra |
| 5 | `native/src/arch/inkling/model/{decoder.cpp,weights.cpp,runtime.{h,cpp}}`, `kernels/moe/moe.{h,cu}`, `include/ingine/generator.h`, `apps/{bench,serve}/main.cpp` | 2 | DONE (`b3e4538`) | `moe_down_partial` + `moe_sum_add` (4x less decode wire: 73.7 vs 295 KB @M=8, full FP32, PDL on both GPUs, 0 `moe_rows_merge`) + `--device` + arbitrary `--expert-split 1..127`. `kernels_moe` PASS |
| 6 | Cross-host supra + turbo gates & benchmarks (8k/32k/250k real text), ledgers | 1-5 | DONE | All 4 unit gates PASS on both hosts; supra 250k pp 3306->4137 (+25%), 32k pp 4390->5839 (+33%), 250k spec tg 93.7->138.1; turbo 250k fits w/ `--device 1 --second-gpu 0 --expert-split 72` (pp 2041, tg 53.5 plain / 64.0 spec) |

## Recommended run commands

- **supra** (2× RTX 5070 Ti, PCIe 5.0 x8/x8):
  `--device 0 --second-gpu 1 --expert-split 64 --kv-split --dense-fp8 --kv-fp8 --spec --max-ctx 262144`
- **turbo** (2× RTX 5060 Ti, GPU1 = clean PCIe 4.0 x8, GPU0 = desktop PCIe 4.0 x4):
  `--device 1 --second-gpu 0 --expert-split 72 --kv-split --dense-fp8 --kv-fp8 --spec --max-ctx 262144`

## Next levers (if pushing past BF16 TC peak)

All BF16/FP32-accum kernels are now at 82–96% of hardware peak (`wgemm` 82%, `wproj/wo` 96%, `attn_kernel` 87%, `rel_logits` DRAM-write-bound). Pushing pp beyond ~6k (supra) / ~3k (turbo) requires lower-precision tensor cores (quantized activations):
1. Native `sm_120a` FP8 (`e4m3 x e4m3 -> fp32`, 2× BF16 rate) cuBLASLt for `--dense-fp8` `wproj` + `wo` (eliminates `dequant_rows` + ~2× dense GEMM).
2. Native `sm_120a` NVFP4 (`m16n8k64.kind::mxf4nvf4`, 4× BF16 rate) or FP8 MMA in `wgemm.cu` for NVFP4 experts L0–19 (requires activation quantization + quality/perplexity gate).
