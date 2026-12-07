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

Current: supra pp 5,717 @105k / 4,146 @258k; tg plain 200.5 @105k / 157.7 @258k; tg spec 214.5 @105k.
llama.cpp on the same cards: pp 4,645 / tg 207.3-inflated / ~90 prose. The budget per 512-token block
@105k (supra): 89.6 ms wall, of which card-0's kernels are ~35-40 ms — **the rest is the peer's wait
at the 4 rounds/layer** (§1). Decode @258k: ~3.2 GB/card/token against 630 GB/s — 80% of DRAM, mostly
KV (1.32 GB) + experts.

## 1. PR-2' staged bf16 exchange — CLOSED NO-OP (the argument, so nobody re-funds it)

- The wire is already half-width: `exchange_sum_bf16_kernel` __stwt's uint4-packed bf16 (16 B writes)
  to mapped host memory and consumes with `__ldcv` **uint4** vector reads — not 2-byte pokes. A staged
  mirror (pack kernel, D2H, H2D, unpack-add) moves the SAME bytes through two extra copies and a
  kernel pair, and its consumer-side wait is the identical flag poll.
- The 652 µs average of the bf16 kernel IS the peer-wait: rounds are lockstep rendezvous, so the wait
  equals the other card's compute imbalance. Staging cannot shorten it; only overlap can (§2).
- The f32 rounds (decode step, embed) keep their staged path because it was measured there; the
  chunk's big rounds chose zero-copy bf16 deliberately (`tp_bf16_wire_` default ON, decoder.cu:2487,
  for rounds >= 32 rows — the wire bytes halve, which is the same win staging was supposed to
  deliver, already banked).
- If anyone re-funds this: the experiment is a staged `post_sum_bf16` behind an env, one pp row @105k,
  and it must beat 89.56 ms/block to live. The prior says it won't.

## 2. Chunk pipelining (double-buffered blocks) — the balance lever, ~1.4x pp INFERRED (re-sized post-#1)

Issue block k+1's embedding+dense stages while block k's rounds are still waiting. After the #1
ceiling bump the supra block is 65.6 ms @105k (1,024-token blocks at 6,310 pp) against a kernel sum
of ~45-50 ms — the wait is ~15-20 ms/block, and it lands mostly on the SECOND card's stream (card 0
posts its round, card 1's compute arrives late, card 0's next stage stalls). A pipelined schedule
(one chunk block in rounds while the next block's embed+dense-proj stages are issued) converts the
wait into overlap. Needs: per-block double-buffering of the chunk state (ca_ activations, cm scratch,
plan, pinned slots — ~1.1 GB/card of extra device memory at 1024 rows: does NOT fit the 16 GB pair at
262144 with the tile default — the pipeline must share the scratch between blocks where the state
carry allows, or run at 1024-row blocks with 512-row scratch rings), and the GDN/conv state carry +
KV window sequencing across blocks (the numerics risk: the contract is per-block; overlap must not
reorder the carry).
Cost: L (decoder.cu's chunk engine). Gate: parity + ids + pp x3 both hosts. Re-measure the wait with
the [tp-chunk] marks on the 1024 binary before writing code — the 50 ms figure was pre-#1.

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
