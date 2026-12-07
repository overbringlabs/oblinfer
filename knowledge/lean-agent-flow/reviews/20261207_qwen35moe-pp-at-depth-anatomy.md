---
id: R-20261207-01
date: 2026-12-07
status: standing
areas: [qwen35moe, serving, gpu]
source: P-20261207-02 PR-0 (Isaak "go"). nsys 26.5.2 on turbo (`/tmp/q35nsys.nsys-rep`, bench
  DEPTHS=105472 PREFILL=batch GEN=8, unsloth checkpoint, megatron TP, K8V8, 206 chunk blocks);
  [tp-chunk] stage marks (same binary, /tmp/mm-anat.log); startup config line (both hosts' logs).
  Supra's anatomy row queued behind an owner llama-swap seat at record time — the stage structure
  is host-independent, the shares are turbo's.
question: Where does the chunked prefill actually spend its time on the unsloth arm, and which
  levers does that kill or fund?
---

# qwen35moe pp-at-depth anatomy (PR-0)

## 0. Startup config line (the arm question, answered)

`[qwen35moe] prefill config: chunk=512 rows/card=256 dense=fp8-QMMA experts=nvfp4 attn=flash
+mma-v2(kv-f16 scratch 51 MiB/side) gdn=WY`

No silent fallback: the v2 flash arm with f16 KV scratch IS allocated at max_pos 105k (51 MiB/side —
sized to max_pos, so at 262144 it would need ~134 MiB/side and may fall; the line now says so loudly
when it does — the ladder's `enough` gate is the one open arm question at full ctx).

## 1. Per-card per-block ms (206 blocks, turbo 2x5060 Ti; wall 273 ms/block)

| share | ms/block | kernel | what it is |
|---|---:|---|---|
| **40%** | **104** | `split_gate_up_rows_kernel` + `split_down_rows_kernel` (211k launches) | the FP8 experts (layers 32-39) in the SIMT verify-width form, 8-row sub-blocks |
| **20%** | **52** | `exchange_sum_bf16_kernel` (33k, avg 652 us) | the chunk's 4 ring rounds/layer — spin-waiting the peer, no staged path |
| 17% | 46 | `prefill_flash_v2_kernel` | full-attention mixer (10 layers), tensor-core v2 |
| 9% | 24 | `expert_kernel<16,...>` x3 | the NVFP4 grouped tiles (32 layers) |
| 8% | 20 | `dense_kernel<0/1,64,...>` | dense FP8 QMMA GEMMs |
| **1.8%** | **4.6** | `gdn_wy_kernel` | the GDN chunked WY solve |
| 5% | ~12 | router/conv/silu/row-scale/axpy/dequant | glue |

## 2. Verdicts

- **KILL (P-20261207-02 PR-1 as scoped): GDN occupancy slicing.** The WY kernel is 1.8% of the block.
  llama.cpp's adaptive V-slicing cannot be worth more than ~3 ms/block here. The "1.83-wave tail"
  thesis measured dead before any code was written — the stage it targeted is nearly free. This is
  L-20261204-06 again: ablate before extrapolating from the competitor's schedule.
- **FUND PR-1': FP8 grouped expert tiles (the 104 ms).** Root cause is structural, in-code:
  `tp_chunk_moe`'s `experts_fp8` branch (decoder.cu:6270-6313) runs the verify-width SIMT kernels in
  8-row sub-blocks — each sub-block streams its ~60 unique experts' bytes again, so expert weights
  cross DRAM ~32x per chunk (≈23 GiB/card/block against the grouped tile's ~1.2). The fix is the
  same plan-driven grouped form the NVFP4 layers already use (`prefill_moe_apply`, 24 ms for 4x the
  layers at half the bytes), extended to the e4m3+row-scale dialect — QMMA e4m3 tiles (the dense
  stage proves the tile at ~700 GB/s class) or qwengine's bf16-HMMA recipe (`moe_prefill.cu`,
  Apache-2.0, "Adapted from ingine"). Expected: 104 → ~15 ms → block 273 → ~185 on turbo (+~45% pp),
  supra ~175 → ~120 (pp 3,431 → ~5,000, past llama's 4,645).
- **FUND PR-2': staged bf16 exchange (the 52 ms).** `post_sum_bf16` (collective.cu:814-822) is the
  only round form without the staged path (`stage_produce` + `stage_copy_in` + `sum_staged_kernel`
  exist for the f32 form). The 652 us average is peer-wait, not wire: PCIe5 x8 moves the 2 MB round
  in ~60 us. Port the staging to the bf16 form; expected ~25-40 ms/block back.
- **HOLD: flash v2's 46 ms** — it is tensor-core and depth-shaped; compare against llama's fattn
  share only after PR-1' lands (it changes the overlap balance).
- The nvidia-export byte-identity argument: PR-1'/2' touch arms the nvidia export never enters
  (`experts_fp8 == false`, bf16 rounds exist only for the row-scaled planes' partial widths — verify
  per PR before shipping; the ids gates stay the ref).

## 3. What the gap actually was

llama.cpp @105k: 110 ms/block-equivalent (pp 4,645, ub 512, TP2). Ours: 273 (turbo) / ~175 (supra).
The deficit was never the schedules we copied from them (GDN WY, flash MMA — both shipped and both
cheap). It is the two arms the unsloth dialect ADDED to the chunk path: the FP8 expert SIMT fallback
and the bf16 spin rounds. Fixing them is worth more than every lever in the original plan combined.
