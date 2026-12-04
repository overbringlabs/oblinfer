---
id: L-20261204-03
date: 2026-12-04
areas: [gates, numerics, benchmarking]
touches: ["native/tests/**"]
rule: Before treating a ~1% quality delta as a verdict, measure the metric's own resolution floor with a control arm (same dtype, different rig/run) — a change that passes speed and "fails" top-1 by 0.8% may be inside the metric's noise, in which case the gate outcome is NOT-ESTABLISHED, not pass or fail.
---

# Quality metrics have a resolution floor — run the control before the verdict

## Symptom

The FP8 hop-return gate (P-20261204-02 PR-3) measured top-1 95.9%/96.8% vs the 96.7% class — a
"fail" — on both rigs. The rig control nobody planned first: comparing the UNCHANGED f16 arm's
N=1024 top-1 between the two rigs moved it by 0.8–1.2% (96.0/97.2 vs the 95.9/96.8 candidate
figures). The metric's cross-configuration jitter is the same size as the delta being judged.

## Cause

Top-1 over ~1k decode tokens has binomial σ ≈ 0.6% at p≈0.96 before adding engine-side variance
(near-tie flips, per-rig algo/codegen differences — CUDA 13.3 vs 13.5 flip `OBLINFER_L2_HINTS`
between the rigs at all). A threshold set at a class boundary (96.7%) without a resolution floor
turns sampling noise into a design verdict.

## Rule next time

1. Run the control arm (identical numerics, different rig/process) BEFORE the candidate arm, and
   quote the floor with every delta: `top-1 X% (metric floor ±Y%)`.
2. Gate outcomes are three-valued: pass, fail, **not-established** (delta ≤ floor). "Not-established"
   on the load-bearing clause blocks a default flip exactly like fail — but the record must say so,
   because it changes what re-measurement could decide (tighter bound via N=2048+ or paired-flip
   counting, not another rerun at the same N).
3. For acceptance-class metrics (spec tok/verify), the same class bit: PR-4's served KS regression
   (-2.7% @8k) could not be attributed while cross-process ids instability (RC1.5) lives — record
   un-attributable clauses as open, and gate the flip on the attribution, not on reruns.

## Evidence

`reviews/20261204_inkling-wave3-sweep-rows.md` §hop quality tables (candidate + rig-control rows),
commits 5f9d0c0 / 425bbdc / 39a7521; PR-3 review (build-hop vs build-ks re-measurement, I-3 clause).
