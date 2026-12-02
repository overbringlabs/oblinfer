---
id: L-20261203-01
date: 2026-12-03
status: standing
areas: [qwen35moe, numerics, spec-decode, testing]
rule: An "ids equal" gate between two implementations is a claim about bitwise arithmetic, not about the model. If the fast path's kernels reduce differently, the two sequences part at the first logit near-tie, and where that tie sits is a property of the text, not of the code. Prove cross-path parity with a kernel-scale unit, or measure the flip distance; never let one short green run stand for equivalence.
---

# The spec arm broke its ids at a near-tie, not in the accept loop

## Symptom

`model_qwen35moe_mtp_accept` `MODE=spec SPEC_GEN=256 SPEC_PROMPT=prose_weather`: the loop's tokens differ
from the plain decode's at output token 32 (loop 26957, plain 11592), re-run identical. The k-sweep framing
("fixed k=1 breaks") was an artifact: the sweep aborts at its first arm, and here the *whole* loop arm failed
before any sweep line printed.

## What made it look like loop bookkeeping

Three loop arms, three very different round counts — adaptive (152 rounds, mostly k=1), fixed k=3
(120 rounds), rerun-rollback (20 rounds, 220 plain steps) — and all three broke at **the same token 32 with
the same pair of ids**. A drift that accumulates per round cannot land on one position in three different
round schedules. The divergence is position-determined, so `spec_generate`'s seed / first-round / accept /
replay paths were not it.

## Cause

The verify path is a different arithmetic than the sequential path. The harness control added with this
finding (`QWEN35MOE_SPEC_ORACLE=k`: walk the plain decode's own tokens through `step_batch` blocks of k+1
rows, no drafter, no checkpoint, no replay, no recorded inputs) breaks at token 32 for k=1 **and** k=3.
So the batch path alone does not reproduce a sequential decode over 256 tokens.

Measured at the break (`QWEN35MOE_TOPDUMP=1`, prose_weather, position 164):

| path | winner | runner-up | gap |
|---|---|---|---|
| `step()` | 11592: 16.8945599 | 26957: 16.8931465 | 1.4e-3 = 8e-5 rel |
| verify row | 26957: 16.9007778 | 11592: 16.8872643 | 1.4e-2 |

The two paths disagree by ~4e-4 relative on that logit pair, and the sequential run's own top-2 gap there is
8e-5 relative: a near-tie, flipped. Per-position the batch row is off by ~5e-6 relative in the trunk residual
(same incoming state, same token) and leaves the recurrent state with outliers of 6e-5 (GDN) and 1.5e-4
(conv history); that is fp32/fp8 reduction order, not a wrong value. Turning off either batch stage —
`QWEN35MOE_SKIP_MOE=1` or `QWEN35MOE_SKIP_ATTN=1` — makes the batch-only arm id-equal to the sequential
decode for all 255 tokens, so the drift is carried by the verify-width MoE and attention kernels
(`kernels/batch/batch_gdn.h:15-17` says the same for the recurrence: "results agree to fp32 rounding, not
bitwise").

## Why the gates missed it

`model_qwen35moe_step_batch` gates one block and its own comment already records 2.3e-7..3.5e-4 relative
logit differences across n and placements, with "ids identical" as the actual gate — one block never walks
the drift. `mtp_accept` defaults to gen=32, which ends before the first near-tie on those prompts. Same
family as L-20261129-04 (qwen38: "batched GEMVs were never bitwise", 1.2e-4 maxabs).

## Lesson, generalized

- Over a long enough run, a non-bitwise fast path *is* a different model output. The bar "spec on == spec
  off, id for id" is either paid for with bitwise-equal kernels or restated as a tolerance plus a measured
  flip distance — decided by the owner, not discovered mid-implementation.
- When two arms of the same code break at the same index despite different schedules, stop looking at the
  schedule and look at the position.
- Bisect the suspect machinery with a control that runs only the path under suspicion (here: an oracle arm
  that feeds the reference tokens to the batch path), before reading a hundred lines of bookkeeping.
