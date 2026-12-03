---
id: P-20261203-02
date: 2026-12-03
status: active
areas: [qwen38, serving, gpu, perf]
question: How do we achieve ludicrous pp and tg on Qwen3.8-27B / Qwen3.6-27B vs llama.cpp on both supra (2x 5070 Ti) and turbo (2x 5060 Ti)?
---

# qwen38 Ludicrous PP & TG Plan (supra + turbo)

Target: Qwen3.8-27B / Qwen3.6-27B (`Shape27`, NVFP4 MLP + FP8 GDN/Attn + BF16 MTP; DaisyRose-27B-NVFP4 safetensors).
Hosts:
- **supra.local**: 2× RTX 5070 Ti 16 GB (70 SMs, 896 GB/s/card, PCIe 5.0 x8/x8, no P2P, 16 GB RAM).
- **turbo.local**: 2× RTX 5060 Ti 16 GB (36 SMs, 448 GB/s/card, PCIe 4.0 x8 GPU1 clean / x4 GPU0 desktop ~13.8 GB free).

Baseline on supra (real 116,984-id session):
- llama.cpp: pp **1,760 tok/s**, tg **49.90 tok/s** (spec on).
- qwen38 now: pp **398 tok/s** (default) / **~450** (GDN split), tg **55.61** (default) / **61.40** (GDN split), raw greedy **45.8 tok/s**.

## Root causes identified from code + profile
1. **Prefill GEMM (101.5 s mlp + 50.9 s qkv @117k = 12–20 TF/s)**: `prefill_tile.cuh` runs `CP=0` (zero `cp.async`), scalar `ld.shared.u32` (no `ldmatrix`), re-converts FP32 activations in every `blockIdx.y` CTA (68× redundant), uses `kChunkRows=128`, and uses slow F16-staged path instead of occ-2 hw `cvt.rn.f16x2.e2m1x2` / native FP4 (`m16n8k64`) & FP8 (`m16n8k32`) tensor cores.
2. **Prefill Attention (79.4 s @117k = 34 TF/s)**: v1 `prefill_flash_mma_kernel` re-dequantizes KV cache inside every query block, splits 256 dims across 2 warps with smem sync every 16 pos, uses scalar V loads, occ 1. Porting v2 (pre-dequant f16 scratch + Q-in-reg + `cp.async` + `ldmatrix.x4/.trans` + 16-tok×1-head/warp for group=6, occ 2–3) targets **100–130+ TF/s** (~22–26 s).
3. **GDN + Exchange Wire (67.8 s @117k + 44 s wire)**: `gdn_chunk_kernel` runs serial recurrence with redundant per-segment norm; 4,600+ tiny 8-row helper launches per chunk; 16 full layers still allreduce `[n, 14336]` `qgate` (201 MB/chunk); FP32 wire at 9.4 GB/s. Fixes: QGate head split (deletes 16 rounds/tok in pp & tg), `post_sum_bf16` + fast ring blocks, wide-chunk elementwise, chunkwise WY Tensor-Core GDN.
4. **Decode & Verify (`tg`: 45.8 raw / 61.4 spec @117k vs ~87 raw DRAM floor)**: `step_batch` (including `n=1` default) runs EAGER with zero CUDA graphs; `batch_gemv` hits 410 GB/s (45% DRAM); 288–384 exchange rounds/tok (can drop to 256 = 128 logical); 256 separate `axpy`+`rms_norm` launches; unfused `gate`+`up`+`silu` and `in_a`+`in_b`+`gates`; 24-block `gdn_step` underfills 70 SMs.

## Steps, Write-Sets, and Status

| Step | Description | Write-Set | Deps | Status |
|---|---|---|---|---|
| 0 | Sync DaisyRose-27B-NVFP4 to turbo `/mnt/nvme/llm/` + build clean qwen38 test binaries on turbo & supra | (external disk + build dirs) | — | DONE |
| 1 | Fast pre-staged `cp.async`+`ldmatrix` Prefill GEMM (W4A16 occ-2 + W4A4 NVFP4 TC + W8A16/FP8 QMMA) + `kChunkRows=512` + trim wasted chunk scratch | `native/src/arch/qwen38/kernels/prefill/*`, `model/chunk.cu`, `model/decoder.h`, `tests/kernels/test_qwen38_prefill_gemm.cpp` | 0 | DONE (`a2e87fcf`) |
| 2 | `prefill_flash_v2` (group=6, 16-tok×1-head/warp, pre-dequant f16 scratch, `cp.async` + `ldmatrix.x4/.trans`, f32 & f16 acc) | `native/src/arch/qwen38/kernels/attn/prefill_flash.*`, `decode_attn.h`, `model/chunk.cu`, `model/decoder.*`, `tests/kernels/test_qwen38_prefill_flash.cpp` | 1 | DONE (`a2e87fcf`) |
| 3 | QGate head split (`q/k/v` Output split, deletes 16 rounds/tok + MTP 5->3) + `post_sum_bf16` + 4-chunk pipelined DMA BF16 wire + `arrived_pub/rel` fix + wide-chunk elementwise + Chunkwise WY Tensor-Core GDN (`312 µs`, 1.50×) | `model/placement.*`, `model/uploader.cpp`, `model/collective.*`, `model/decoder.*`, `model/chunk.cu`, `model/mtp.cu`, `kernels/batch/batch_gdn.*`, `tests/model/test_qwen38_placement.cpp`, `tests/kernels/test_qwen38_gdn_chunk_bits.cpp` | 2 | DONE (W1+W2) |
| 4 | Fast `batch_gemv` + `post_sum_add_rmsnorm` + fused `gdn_ab_gates` + 96-block `gdn_step_24` + dual-card CUDA graphs on `step_batch` (`n=1..8`, 64+64 pos-patched nodes) + `Decoder::init` `dev0` fix | `kernels/batch/batch_gemv.*`, `kernels/batch/batch_attn.*`, `kernels/gdn/gdn.cu`, `model/collective.*`, `model/decoder.*`, `model/decode_graph.*`, `model/mtp.*` | 3 | DONE (W1+W2) |
| 5 | Supra + turbo benchmarks (8k/117k pp & tg plain/spec) + fix serving stop-on-token-1 / multi-turn / thinking-ON bugs + live 4-turn `ingine-serve` verification + update ledgers | `model/generator.cpp`, `src/text/chat.cpp`, `knowledge/lean-agent-flow/{PROGRESS.md,IN_FLIGHT.md}` | 4 | DONE (W2) |

## Gates (every wave)
1. `model_qwen38_placement` (host, 2s)
2. Kernel parity units (`kernels_qwen38_prefill_gemm`, `kernels_qwen38_prefill_flash`, `kernels_qwen38_batch_gemv_bits`, `kernels_qwen38_gdn_split`, `kernels_qwen38_gdn_chunk_bits`, `kernels_qwen38_batch_attn4`)
3. `model_qwen38_load` (exact ids + determinism)
4. `model_qwen38_spec_depth` (short + 32k + 117k real-session ids, streamhash & margins)
5. Head-to-head vs llama.cpp on supra and turbo
