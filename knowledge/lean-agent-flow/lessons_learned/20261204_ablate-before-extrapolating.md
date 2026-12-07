---
id: L-20261204-06
date: 2026-12-04
areas: [qwen35moe, gpu, perf, process, benchmarking]
touches: ["native/src/arch/qwen35moe/**", "knowledge/lean-agent-flow/reviews/**"]
rule: Ablate before you extrapolate — the stage-skip knobs give a real budget in minutes, and a model built by inverting one recorded ratio will be wrong by more than the lever is worth.
---

# Ablate before extrapolating: the stage-skip knobs are the cheap oracle

`reviews/20261204_qwen35moe-pp-tg-headroom.md` §2 predicted **+17-22% raw tg @258k** from making the n=1
trunk decode attention use MMA at the verify path's column count. The sweep returned **−4.6%**. Three
existing knobs — `QWEN35MOE_SKIP_ATTN`, `QWEN35MOE_SKIP_MOE`, `QWEN35MOE_TP_NOCOLL` (`decoder.cu:2135`,
`:8120-8121`) — would have given the true budget in **279 s of GPU**, before a single paragraph was written.

## The reasoning error

The projection was built by **inverting one recorded ratio**. A code comment said MMA at n=1 measured
*"0.92x … because an mma block serves a whole KV group and gets half the blocks"* (`decoder.cu:4250-56`).
I solved `2 × 0.92 = 1.84` for a per-block MMA advantage, then extrapolated that advantage to a higher
column count and got 1.68×. The model reproduced the 0.92× exactly — which felt like validation and was
not: **the inversion assumed the deficit was purely block count, which is the very thing under test.** A
one-parameter model fitted to one datapoint always reproduces that datapoint.

The ablation says what the term actually is: attention is **2.37 ms of 6.33** at 258k, reading
1426 MB/card at **657 GB/s = 73% of the 896 GB/s spec**. It is near the DRAM roofline. MMA changes the dot
product downstream of the read; Q4_0 trades bytes for ALU (measured +1.1% for half the bytes); more columns
add combine work (48 → −13.4%). **Nothing that touches the math can move a read already at 73% of peak.**

## The same error, twice, in two packs, on one day

`lessons_learned/20261204_a-kernel-measurement-does-not-transfer-across-shapes.md` (L-20261204-05) records
the identical failure in **qwen38**, found independently hours earlier: a splits sweep measured on the n=4
MMA *verify* shape ("0.912 ms at 70 vs 1.336 at 23") was transplanted to the n=1 decode path, projected
"51.8 → ~68 tok/s @117k", and measured **−1.2% / −2.6% / −3.7%** at 117k/32k/8k. Same signature: slower at
every depth, worse as depth shrinks, because the combine pass dominates once there is less KV to partition.

Two packs, two agents, one day, one failure mode. That makes it systemic, and the shared root is narrower
than "shape transfer": **in both cases a number recorded about one dispatch arm was read as a property of
the kernel.** The verify arm and the n=1 arm are different shapes with different optima, and both were
already at their own.

## Rules extracted

1. **Ablate first, model second.** If the pack has stage-skip knobs, the budget is a 5-run measurement, not
   a derivation. Spend it before writing the lever up. Here the ablation cost 279 s and retired three
   proposed levers while promoting two real ones.
2. **A model fitted to one datapoint proves nothing about that datapoint.** Reproducing the number you
   inverted is not corroboration. Fit to two or more, or measure.
3. **A code comment's stated cause is a hypothesis.** "gains nothing … because it gets half the blocks"
   was an author's attribution, never tested by varying the block count. Vary it — that is a one-env-var run.
4. **Establish the noise floor before believing a delta.** base @32k measured 4.13 and 4.39 ms across two
   sweeps of the *same* configuration: **±5%**. Any lever claiming less needs repeats. The kills here were
   "no change" or ≥13% negative, so they survive; a −4.6% row alone would not.
5. **Check the roofline before proposing a math change.** 73% of DRAM peak leaves ≤27% on the table for
   *any* instruction-mix lever. That single number bounds the whole family, and it came from the ablation
   plus a byte count, not from a kernel read.
6. **An A/B is only as fresh as every artifact it runs.** 2026-12-07, PR-1' (R-20261207-01 §2): the first
   "equal wall time" pair was produced because the bench binary had not been relinked with the new arm —
   both columns silently ran the old form, and the honest conclusion drawn from it ("the lever is a
   concurrency artifact, no win") was wrong until the default-vs-pin rows ran on the rebuilt binary
   (+55% pp). Relink the library, the server AND the bench before any gate; one grep on the build log is
   cheaper than one misfiled verdict.

## What the ablation bought that static analysis missed

| term | static guess | measured | verdict |
|---|---|---|---|
| wire (80 ring rounds) | 1.78 ms (from qwen38's 22.3 µs/round) | **0.36-0.43 ms** (5 µs/round) | guessed 4× high; round-count is NOT a lever here |
| attention @258k | 2.607 ms (comment × 10 layers) | **2.37 ms** | close, but for the wrong reason |
| dense/GDN/dispatch | not separately modelled | **2.25-2.52 ms (40-51%)** | the largest bucket, depth-flat, and the real #1 lever |
| MoE | not modelled | **1.08-1.17 ms at ~308 GB/s** | 40% of achievable; a real #3 |

The two largest measured buckets were the two static analysis never priced.

## Related

`20261204_a-kernel-measurement-does-not-transfer-across-shapes.md` (same day, same failure, other pack) ·
`20261128_reference-mechanism-attribution.md` (toggle the mechanism and measure before crediting a rate to
it) · `20261126_self-consistent-oracles.md` (a model validated against its own input is not validated) ·
`20261129_bandwidth-claim-discipline.md` (state kernel-bytes ÷ kernel-time ÷ one card).
