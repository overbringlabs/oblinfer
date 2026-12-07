---
id: R-20261207-02
date: 2026-12-07
status: standing
areas: [qwen35moe, serving, gpu, perf]
source: Isaak 2026-12-07 "what levers have we not pulled for LUDICROUS speed — and go for PR-2'".
  PR-2' investigated (collective.cu read in full, the wire paths and the nsys rows of R-20261207-01)
  and closed as a no-op — the argument is §1. Everything else is sized from banked measurements,
  marked INFERRED where it isn't.
question: What is left for LUDICROUS speed on qwen35moe after PR-1' closed pp-at-depth?
---

# LUDICROUS lever map (post tile-default)

Current (post-#1, chunk 1024): supra pp 7,779 @32k / 6,310 @105k / 4,479 @258k; turbo pp 3,824 /
3,109 / 2,221, tg plain 122.3 @105k / 93.6 @258k (turbo, the 1024 binary), tg spec 218.7 @262144
short-prompt (turbo) / 338.2 (supra). The pre-#1 supra tg rows (200.5 @105k / 157.7 @258k) and the
supra spec row (214.5) were 512-row blocks; supra's 1024 tg rows are pending. llama.cpp on supra:
pp 4,645 @105k spec-loaded (4,039 plain @251k-era), tg 207.3 acceptance-inflated / ~90 prose. The
engine leads pp at depth on both hosts. The round cost at the true 1024-row block (turbo @105k):
329.23 ms with rounds vs 225.63 without — 103.6 ms (31.5%) is the round total (wire time + peer
wait; the probe cannot separate them, and the wire is real bytes — the SM-idle share, which is what
the window-capped pipeline recovers, is the part below the wire floor and needs one more probe:
the staged form at the same schedule). The earlier "the rest is the peer's wait" claim was wrong.
Decode @258k: ~3.2 GB/card/token against 630 GB/s — 80% of DRAM, mostly KV (1.32 GB) + experts.

## 1. PR-2' staged bf16 exchange — CLOSED as a standalone lever; it is PR-2a of the pipeline plan instead

Standalone, staging is a no-op: the wire is already half-width bf16 (`exchange_sum_bf16_kernel`
__stwt uint4 writes, `__ldcv` uint4 reads), a staged mirror moves the same bytes through two extra
copies, and the 652 µs kernel average is the peer-wait at a lockstep rendezvous — staging cannot
shorten a wait that is the other card's compute. That argument stands and killed the standalone
funding. What changes the verdict's SHAPE, not its substance: the copy engine is a prerequisite for
overlapping rounds with compute (P-20261207-03 PR-2a) — the staged form is dead alone, alive as the
first half of the pipeline. (The original "must beat 89.56 ms/block" bar was a mislabel: that was
162 ms/block on supra divided by the wrong block count. The honest bars: 162 ms supra / 329 ms turbo
per 1024-row block @105k.)

## 2. Chunk pipelining (double-buffered blocks) — the balance lever, +8-13% pp REALISTIC (measured ceiling 31.5%, window-capped)

The NOCOLL probe at the true 1024-row block (ssh-turbo-32): 329.23 ms with rounds vs 225.63 without
— **rounds cost 103.6 ms of every 329 ms block (31.5%)**. That is the ceiling, not the prize: the
GDN/conv state carry and the KV window make blocks strictly sequential, so only block k+1's
pre-recurrence stages (embed + input norms + in_proj, ~15-20% of compute) can overlap block k's
rounds. Realistic recovery 25-40 ms/block -> +8-13% pp. Full design + PR breakdown:
P-20261207-03 (chunk-pipeline plan). PR-2a (staged bf16 rounds, the enabling piece) is a measurable
no-op until PR-2b (the half-overlap schedule) exists — fund as a pair or not at all.

## 3. Chunk width 1024 (the ceiling bump) — **LANDED (f9a7127 + the kPrefillChunk flip), +7-8% pp measured both hosts**

> Measured (one binary, QWEN35MOE_PREFILL_CHUNK 512 vs 1024, GEN=256, tile default): turbo
> +7.8/+7.3/+6.7% @32k/105k/258k; supra +11.7/+10.0/+8.0% -> **7,779 / 6,310 / 4,479**, i.e.
> **1.11x llama's plain pp at 258k** (the campaign started at 0.73x). Capacity boots at 262144
> with spec on both hosts (tg 218.7 turbo / 338.2 supra, coherent). The remtest "M=1024 invalid
> argument" was purely the launcher validation; the real work was the GDN WY state-carry split
> (launches of GDN_CHUNK_MAX rows, stream-ordered) and the flip-class check (unchanged — one
> near-tie per arm, 1024's at 10x the margin).
>
> Two label traps, both caught the same day, neither touching the numbers: (1) the bench's
> `in %d blocks` counter divided by the compile-time kPrefillChunk while the driver reads
> QWEN35MOE_PREFILL_CHUNK at runtime — so the 1024 column printed "206 blocks" (the 512 count).
> That mislabel caused a same-day retraction of the A/B; the retraction was itself wrong and is
> reverted here — the re-run reproduced the original numbers to within 0.1% (3,546.5/2,896.8/
> 2,082.6 vs 3,543.2/2,894.1/2,081.9), and the pp figures are depth/total-time, never the
> counter. The counter now reads the runtime chunk. (2) the SERVING default: generator.cpp clamps
> options.prefill_chunk (3072) to kPrefillRows and exports QWEN35MOE_PREFILL_CHUNK, so serve ran
> 1024 from f9a7127 onward; the bench's envless default was the stale kPrefillChunk=512, now
> flipped to 1024 in prefill.h so all three paths (serve, bench default, bench env) agree.

## 4. NVFP4 main KV — PROHIBITED (owner ruling 2026-12-07)

Main KV NEVER goes to 4 bits for this model. The +20-25% tg estimate stands arithmetically but the
ruling closes it; the sanctioned variant is the drafter cache (§5').

## 5. DFlash2 drafter — RETIRED for qwen35moe (owner ruling + fact, 2026-12-07)

No DFlash2 checkpoint exists for Qwen3.6-35B-A3B on either host (RadixArk's Dflash2 is Qwen4-only;
the syvai W4A16 one is Qwen3.8-27B). And every past trial of MTP vs Dflash on this model and agentic
coding showed MTP delivers better speedups. The qwen4 pack keeps its own DFlash2 item (T-20261206-01)
— this retires only the qwen35moe line.

## 5'. NVFP4 DRAFTER KV — the owner-blessed variant of #3

Main KV NEVER goes to 4 bits for this model (owner ruling 2026-12-07, DECISIONS D-20261207-01). The
MTP drafter's own cache is the 4-bit candidate — honest sizing: it is 1 layer × 2 kv heads × 256 ×
1 byte = 512 B/position at q8_0 (~134 MB at 262144, ~67 MB/card under the split), so the DIRECT read
saving is ~0.2 ms/token at full depth (single-digit % of tg). The real value is the freed ~67 MB/card
feeding lever #1's workspace and #2's double-buffering, and the precedent that draft-side loss is
absorbed by verify (a worse drafter costs acceptance, never output — ids-safe by construction).
Cost S; fund as a companion to #1/#2, not as a headline.

## 6. PDL chain (qwengine's whole-chain pattern) — decode launch tax, small but free-ish

Programmatic dependent launch across the step's kernel chain (weights load before pdl_wait,
activations after). qwengine's decode graph step is 3.08 ms T=1 on a 5090; ours is 4.99 ms @105k on
5070 Ti cards — part is bytes, part is launch tails the graphs already mostly hide. Worth a probe
row, not a plan.

## 7. Concurrency (batching serve) — the OTHER LUDICROUS

Single-stream decode leaves ~30 SMs idle at 258k (attention splits cap at kMaxSplits and the rounds
serialize the pair). Two conversations sharing the cards roughly double aggregate tg; QEngine's
stream-priority rows (decode gap 23-30 ms during prefill vs 76) are the serve-shape version. This is
a scheduler feature, not a kernel — parked behind the pack's serve integration.

## Explicitly dead / already shipped

- GDN WY 3-term form, TC flash arms, grouped NVFP4+FP8 tiles, staged f32 rounds, vocab-split embed,
  K8V8 banded KV, spec/MTP graph — all shipped (this is what the 5,717 is made of).
- bf16 staged exchange (§1). Chunk width C delta vs llama (both at 16). D3 two-card prefill (16 GB
  cards). Expert host-offload (W-20261204-02 rejection).
- Wire-round reduction as a lever: 80 rounds = 0.36-0.43 ms of the decode step (R-20261204-02 §0) —
  decode-side it is already ~7%; the chunk-side wait is imbalance (§2), not round cost.

## Ranked for funding

| # | lever | size | cost | risk |
|---|---|---|---|---|
| 3 | chunk 1024 ceiling | +6-19% pp (measured, stale arm) | S | capacity call |
| 2 | chunk pipelining | ~1.5x pp (INFERRED from 50 ms wait) | L | numerics (state carry) |
| 4 | NVFP4 KV | +20-25% tg @258k (INFERRED) | M | quality gate |
| 5 | DFlash2 drafter | +28% tg code / ~0 prose | M | none (ids-safe) |
| 6 | PDL probe | ≤5% decode | S | none |
| 7 | concurrency | ~2x aggregate | L | serve rewrite |
