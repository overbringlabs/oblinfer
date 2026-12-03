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

## Wave 2: Next-Tier Blackwell (`sm_120a`) Prefill + LoopCD (2026-12-03 — DONE)

| Step | Scope / Write-set | Status | Evidence / Delta |
|---|---|---|---|
| W2-1 | `kernels/prefill/{gemm.cpp,rows.cu,prefill.h}`, `model/prefill.{h,cpp}`, `tests/prefill/test_rows.cpp` | DONE (`5498b8c`) | Native `sm_120a` cuBLASLt FP8 E4M3 dense GEMM (`wproj`/`wo`, per-row dynamic scale, `T>=64 && T%16==0`, eliminates `dequant_rows`). `prefill_rows` PASS (`rel_rms=0.0267`). Supra 32k pp 5746->6493 (+13.0%); turbo 8k pp 2726->2926 (+7.3%). |
| W2-2 | `kernels/prefill/{wgemm.cu,moe.cu,prefill.h}`, `model/prefill.{h,cpp}`, `tests/prefill/test_moe.cpp` | DONE (`fa9cde5`) | Native `sm_120a` NVFP4 (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4`) MoE `wgemm` + pre-quantized `cp.async` + 3.55× smaller `xm` PCIe hop (1.57 vs 5.56 MB/chunk). `prefill_moe` PASS. Supra 32k pp 5746->6892 (+19.9%); combined w/ FP8 dense: **7833 tok/s** @32k (+36.3% / +78.4% vs 4390), **5045 tok/s** @250k (+22.3% / +52.6% vs 3306); turbo 8k **3621 tok/s** (+32.8% / +95.5% vs 1852). |
| W2-3 | `include/ingine/generator.h`, `model/{model_data.h,model_kernels.{h,cu},state.cpp,runtime.{h,cpp},decoder.cpp,prefill.{h,cpp},generator.cpp}`, `apps/{bench,serve}/main.cpp`, `tests/model/test_loopcd.cpp` | DONE | Full LoopCD (`--loopcd off\|hidden\|logits\|recommended`, `--loopcd-omega`, `--loopcd-ref-pass`, `--loopcd-plausibility`) matching `caveman-so/caveling-2-mini`. Both dual-GPU EP+KV-split and CUDA-graph captured. `model_loopcd` ALL PASS (7 FP64 kernel oracles + full-model thinking-zero / answer-active / prefill-vs-decode parity). `hidden --spec`: 0% pp overhead (7828 pp / 197.2 tg @32k supra). `recommended`: 6958 pp / 114.3 tg @32k supra. |
| W2-4 | `tests/prefill/test_prefill_quality.cpp`, `model/prefill.cpp` (default flip) | DONE | 1,024-token multi-slice real-model quality gate on `Inkling-2-Mini` (`ctx117k_same.txt`, 2 slices × 512 decode + 16×512 prefill): `BOTH` PPL **-1.01%** (zero degradation), mean KL **3.21e-2** (< half Python FP32-vs-TF32 8e-2), **96.7%** top-1 / **99.9%** top-5, DSpark acceptance identical (1.87 vs 1.87 @32k supra, 3.12 vs 3.12 @8k turbo). `compute-sanitizer` 0 errors at `T=256`. Both `FP8_DENSE` and `NVFP4_MOE` flipped **default ON** (`=0` opt-out). |
