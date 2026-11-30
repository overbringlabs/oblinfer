# Qwen3.6-35B-A3B on ingine — session handoff, 2026-11-30

## State

- Engine: `/home/tisaak/github/oblinfer`, C++/CUDA, OpenAI-compatible server.
- Model: Qwen3.6-35B-A3B — 40 layers (30 GDN + 10 full attention), 16 Q / 2 KV heads, head_dim 256, 256 experts top-8 NVFP4, MTP drafter.
- Targets: supra = 2× RTX 5070 Ti (PCIe 5.0 x8/x8, no P2P); turbo = 2× RTX 5060 Ti (PCIe 4.0 x16 + x4, 32 GB total, ~2 GB desktop tax on card 0).
- Default split mode is **ExpertParallel** (ruling A, 2026-11-30); `tp` / `tp-in` / `tp-output` still reachable by name.
- No single-GPU load: weights exceed one card and host RAM cannot take the spill.
- Gates green: `model_qwen35moe_decoder` (anchor ids, 73–87 tok/s, ALL PASS), `model_qwen35moe_placement`, `model_qwen35moe_capacity`, `kernels_qwen35moe_prefill_attn` (FP64, ALL PASS).

## Measured baselines

vs llama.cpp (Q8mix GGUF, spec decode on):

| measurement | ours | llama.cpp | ratio |
|---|---|---|---|
| supra prefill, 251k | 2,359 tok/s | 3,126 | 0.75 |
| supra decode, 251k, spec | 133.4 (α 0.86) / 151.5 (α 0.99) | 137.4 | — |
| supra decode, 32k | 233.3 | 279.4 | — |
| turbo prefill, 32k | 1,946 tok/s | 3,768 (at 48.7k) | ~0.5 |
| turbo decode, 32k, spec | 112.2 | 113.7 | — |

Decode anatomy at 251k:

- Plain decode: ours 114.9 tok/s (8.70 ms/token) vs llama.cpp ~71 (13.94 ms) → 1.6× faster raw.
- Spec gain: ours 1.16× vs theirs 1.93×.
- Verify round: ours 39.99 ms for 5.33 tokens = 4.60 plain steps; theirs 19.8 ms for 2.72 = 1.42.
- Marginal drafted row: ours 0.72 steps, theirs 0.21.
- Fixed-k sweep at 251k: verify 14.8 ms at 2 rows, 32.5 at 6, 41.3 at 8; best 147.8 tok/s at k=5.

Prefill stage profile (turbo, ep, 256-row chunk): attn 62 ms, routed experts 19.5, in-projection 17.1, exchange 21.1 (merge 14.5 + hop 6.6), rest 37; block 126.5 ms. A reviewer confirmed the profiler does not double count (events recorded on one stream, printed per chunk); the earlier "159.8 vs 107.1" compared a deep block against a run mean and was wrong. Dense stages are card-0 wall — only attention is head-split across cards — so do not halve them.

Chunk attention: `kernels/attn/prefill_flash.cu` `prefill_flash_mma_kernel`, 16 rows × 8 heads, 512 threads, one block/SM, 16-position KV tile, 128 registers (cuobjdump), ~53% of fp16 peak at 251k.

## What landed

- Capacity ladder: `model/capacity.{h,cpp}` resolves KV format/context once for the fit and the allocation; degrades K8V8 → K8V4 → halved context; honours `QWEN35MOE_RESERVE_MIB[_0|_1]`. Test `model_qwen35moe_capacity` (host only).
- ExpertParallel default (ruling A).
- Layer split (pipeline): placement and upload work. Per-span weights 10,285 + 11,198 MiB; fits where tp OOMs on turbo (tp OOMs at decoder init on 32 GB).
- Layer-split executor: per-layer owner table (`layer_span_`), logical span map (`span_of_`), per-card activation sets (`ba_`/`ba_alt_`), per-card flash split states, one 8-byte-per-token residual handoff through pinned memory, role swap in `activate_layer`. Wired into `body()` (decode) and `batch_trunk()`; `chunk_trunk` throws for layer mode.
- Fixed on the way: expert stride was 1,769,496 bytes (8 mod 16) and is now aligned to 16 with both block sizes (`placement.cpp`); `placed_` prefers a tensor's real plane over the zero-byte plane the layer split emits for the non-owning span; `QWEN35MOE_PLAN_CHECK=1` asserts every plane ends inside its span (it had been iterating an empty vector).

## What is blocked and why

- Layer-mode prefill faults at layer 0 on card 0, and the executor is OFF (`QWEN35MOE_LAYER_NOEXEC=1`). `QWEN35MOE_LAYERDBG` showed the conv kernel's arguments all valid; the per-layer tag says layer 0, span 0. So it is the layer-mode arena vs a kernel assumption, not the split logic. The last audit at layer `LAYERS/2` did not print, so the fault is before any card switch. Decode is wired; `chunk_trunk` throws for layer mode until prefill is fixed.

## Retired plans

Adversarial review verdicts (two reviewers, deepseek-flash):

- Move A (verify round to 2.5 steps, 240 tok/s): overstated 1.5–2.5×. The 2-query attention cap is a measured register limit; the batch-MoE dedup already exists and is worth 0; with attention deleted the floor is 3.1 steps.
- Move B (attention to 80%): needs 84% of peak for the claimed 85 s; the 32-position / 2-block shape needs 135 KB of shared memory, which does not fit at f16 without raw-byte staging.
- Move C (layer split for prefill): cannot help chunk prefill until `chunk_trunk` is wired; the merge half of the exchange is wait+convert+axpy, not wire; the decode exchange it would remove is ~1.1 ms/token.

Falsified by measurement this session:

- attention split count 8 instead of 35 → plain decode 115 → 66 tok/s
- `ldmatrix.trans` value operand → −2%
- one warp per head with no shared score → neutral at 32k, noise at 131k, 255 registers
- two blocks/SM via half a group → 107.00 vs 107.14 ms/block
- chunk 512 → 106.5 vs 104.6 s at 251k
- K8V4 → 1.2%
- bf16 KV staging → 2.4%
- tensor-parallel dense balance → prefill 283.2 vs ep 106.4 ms/block at 251k

## Next actions

1. Finish the layer-0 audit with `QWEN35MOE_LAYER_NOEXEC=1`: print `x_`, `h2_`, `qkv_`, `conv_state_` plus `span_of_` at layer 0 to find the layer-mode arena assumption.
2. The fixed per-round cost (~6 ms of 40) and the per-layer hop, both measured as real.
3. Attention re-shape only after raw-byte staging — that is what makes two blocks/SM fit.

## Commits

This session: `181cefa` (capacity accounting), `6406a21` (capacity ladder), `880d811` (ep default), `1ac7981` (mixed layout + tp init fix), `691f499` (layer placement), `e22334b` (executor), `406f881`, `8035b14`, `a6faef3`, `99f9df9`, `1f2445c`, `6818011`, `a5525bf`.
