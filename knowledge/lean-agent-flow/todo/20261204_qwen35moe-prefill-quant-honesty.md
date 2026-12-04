---
id: T-20261204-06
date: 2026-12-04
status: open
trigger: Ruled by D-20261204-02 (Isaak, 2026-12-04). Both items are ready; neither needs a GPU window longer than one bench run plus one quality-gate run.
areas: [qwen35moe, gates, numerics, prefill]
question: Make the default-ON prefill FP8MMA/FP4 honest — bound the contract line, then quality-gate the default.
---

# qwen35moe prefill quant honesty

`D-20261204-02` ruled that `QWEN35MOE_PREFILL_FP8MMA` and `QWEN35MOE_PREFILL_FP4` stay default-ON, and
that the chunked-vs-per-token contract stops pretending to be lossless. Two items, in order.

Found by `reviews/20261204_qwen35moe-pp-tg-headroom.md` §7 C1: code and record disagreed for a day, with no
`decisions/` entry either way, and the historical baseline for the "broken" contract line had been taken
with the lossy arm **explicitly pinned off**
(`reviews/20261201_qwen35moe-lever-exec-gates.md:178-180`, `QWEN35MOE_PREFILL_FP4=0`, "All M5 rows were
taken with P5a reverted").

## Item 1 — bound the contract line (cost S, no GPU beyond one bench run)

`test_qwen35moe_bench.cpp:358` already branches `fp4_rows ? "fp4 experts" : "lossless"` and compares
against `rows_bound` instead of byte equality. Extend that to the FP8MMA arm:

- Give the e4m3 dense arm its own printed bound, derived from the measured FP64 oracle rather than chosen
  to pass. P5a measured **1.54e-2 … 2.74e-2 of the output scale** for `in_proj_qkv` at M = 1…512, against
  mma-f16's 1.28e-4 on the same rows, with a self-declared bound of 5e-2.
- Print the bound in the row so a future reader can see which contract the row is asserting. A line reading
  "lossless" over an e4m3 activation path is what caused this.
- Confirm the `OUT OF CONTRACT` relative-logit-delta line (P5a recorded 3.8e-01 at 4096, 5.0e-02 at 16384)
  is emitted against the new bound, and that the zero-flag run prints the arm it is actually on.

Gate: `model_qwen35moe_bench` at 4096 and 16384, zero flags, printing the arm and the bound.

## Item 2 — quality-gate the default (cost M, one GPU window)

The protocol from `lessons_learned/20261204_quality-gate-before-default-flip.md`, which was written for
exactly this situation on the inkling pack: **direct-prefill AND post-prefill-decode checks over ≥2 text
slices** — PPL, mean KL, top-1/top-5 agreement, and spec acceptance — plus direct prefill checkpoints.

Arms: zero-flag (FP8MMA + FP4 on) against `QWEN35MOE_PREFILL_FP4=0 QWEN35MOE_PREFILL_FP8MMA=0`
(the lossless mma-f16 reference). The inkling precedent that justifies the bound: BOTH arms landed at
PPL −1.01%, KL 3.21e-2, 96.7% top-1, 99.9% top-5, and a single-slice check had hidden a 3.3% near-tie
flip class — which is why the second slice is mandatory and not optional.

Two text slices minimum, and they must be different in kind (the ledger's spec work shows acceptance is a
property of the text: prose alpha 0.416 vs code 1.45× on the same engine).

## Explicitly not in scope

- **Do not re-bank the ids anchors against an FP8MMA-produced reference.** Rejected in D-20261204-02:
  a self-consistent oracle passes forever and catches nothing (`L-20261126`).
- **Do not touch decode numerics.** `L-20261203-01` / `D-20261203-01` govern the spec verify path and are
  not reopened here.
- Item 3's alignment half of `todo/20261202_lever-exec-open-defects.md` (`kDenseSlotAlign`, `ffebebc`) is
  already closed; this entry closes only its ruling half.

## Coordination

`vision-impl` holds a live claim on `native/src/arch/qwen35moe/**`. Item 1 touches
`native/tests/model/test_qwen35moe_bench.cpp` (not in its write-set) but the bound constant may want to live
beside the flags in `decoder.cu` — check the board before editing there.
