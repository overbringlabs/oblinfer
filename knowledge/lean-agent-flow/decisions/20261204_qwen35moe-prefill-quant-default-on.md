---
id: D-20261204-02
date: 2026-12-04
status: standing
areas: [qwen35moe, gates, numerics, serving, prefill]
question: Are QWEN35MOE_PREFILL_FP8MMA and QWEN35MOE_PREFILL_FP4 authorized as shipped defaults, given P5a's recorded "ship default-OFF" verdict and its 4096 ids break?
---

# Prefill FP8MMA + FP4 stay default-ON; the lossless chunk contract becomes a stated tolerance

Isaak ruled **record-and-tolerance** on 2026-12-04, on the finding in
`reviews/20261204_qwen35moe-pp-tg-headroom.md` §7 C1.

## The contradiction this settles

Code and record disagreed, and no ruling existed:

- **Code**: `decoder.cu:4235` `chunk_fp4_ = chunk_mma_ && !(fp4_env && …=="0")` and `:4241` the same for
  `chunk_fp8mma_`, with `chunk_mma_` itself default-on (`:4227`). Both are ON unless explicitly `"0"`.
- **Record**: `reviews/20261201_qwen35moe-pp-tg-lever-map.md` (P5a) rules *"ship default-OFF, hold the
  default"*, because e4m3 activations (FP64 oracle 1.54e-2…2.74e-2 of output scale vs mma-f16's 1.28e-4)
  break the lossless chunked-prefill ids at 4096 — *"ids match at 16384 and differ at 4096, generated
  token 31 of 32, on a near-tie (per-token top1-top2 margin 4.06e-01, chunked 5.91e-02)"*. The
  `qwen35moe-p5a` IN_FLIGHT release and `plans/20261203_qwen35moe-session-handoff.md:39-40` both repeat
  "default-OFF".
- Meanwhile PROGRESS records the zero-flag bench @4096 as "PASS identical 64/64".

**No `decisions/` entry authorized the flip.** The only P5a-adjacent ruling is
`decisions/20261201_pp-first-go.md`, which orders work and says nothing about defaults.

## The ruling

1. **`PREFILL_FP8MMA` and `PREFILL_FP4` stay default-ON.** The +7.1% pp @32768 / +3.9% @258048 stands.
2. **The chunked-vs-per-token contract is re-expressed as a tolerance gate with a stated bound**, the way
   FP4 already has one: `test_qwen35moe_bench.cpp:358` already branches
   `fp4_rows ? "fp4 experts" : "lossless"` against `rows_bound` rather than byte equality. The FP8MMA arm
   joins that class with its own printed bound, derived from the FP64 oracle (e4m3 activation rung) instead
   of an implied 0.
3. **Run the multi-slice real-model quality gate once** before treating the default as settled —
   the `lessons_learned/20261204_quality-gate-before-default-flip.md` protocol: PPL, mean KL, top-1/top-5
   and spec acceptance over ≥2 text slices plus direct-prefill checkpoints. The default currently rests on
   assertion; this makes it rest on evidence.

## Why

- **The coarser rung already ships.** FP4 (e2m1 activations, ~1e-1 per matmul) is default-ON with a 3e-1
  bound. FP8MMA (e4m3, oracle 1.5-2.7e-2) is strictly *less* lossy. Refusing the finer rung while shipping
  the coarser one is not a defensible line — the inconsistency was procedural (FP4 got a ruling, FP8MMA
  did not), not numerical.
- **The historical baseline never measured the shipped configuration.**
  `reviews/20261201_qwen35moe-lever-exec-gates.md:178-180`: *"K8V8, `QWEN35MOE_PREFILL=both`,
  `QWEN35MOE_PREFILL_FP4=0`, 3 repeats each … All M5 rows were taken with P5a reverted."* The contract line
  that "went red" was pinned to the lossless arm. Comparing a zero-flag run against it is not like-for-like
  — this is `lessons_learned/20261202_pinned-env-hides-shipped-default.md` in the other direction.
- **A near-tie flip at 4096 is the same class already accepted elsewhere.** `D-20261203-01`
  (spec gate tolerance-based) ruled that ids may flip at near-ties with flip-distance and rate tracked as
  metrics, and that bitwise parity was rejected because "no engine ships it, and it taxes verify forever".
  Prefill chunk-vs-token is the same shape of question and gets the same shape of answer.

## Rejected

- **Re-bank the ids anchors at the new defaults.** Cheapest option, and the wrong one: re-anchoring against
  an FP8MMA-produced reference makes the gate self-consistent and blind
  (`lessons_learned/20261126_self-consistent-oracles.md`). It would pass forever and catch nothing.
- **Revert to default-OFF.** Honours P5a's verdict as written but costs −7.1% / −3.9% pp to protect a
  contract line whose own baseline was pinned off, and leaves FP4 — the coarser rung — still shipping.

## Consequences

- **Supersedes** the P5a verdict "ship default-OFF, hold the default" in
  `reviews/20261201_qwen35moe-pp-tg-lever-map.md`. That text stays (reviews are not rewritten); this entry
  is the live ruling.
- **Closes** `todo/20261202_lever-exec-open-defects.md` item 3 (the FP8MMA default ruling).
- **Opens** the two work items in `todo/20261204_qwen35moe-prefill-quant-honesty.md`: bound the contract
  line, and run the quality gate.
- Item 3's alignment half (`kDenseSlotAlign`, `ffebebc`) was already closed and is unaffected.

## Not covered here

`L-20261203-01` (spec verify is not a bitwise decode) has its own standing ruling in `D-20261203-01` and is
not reopened by this one. This entry governs the **prefill** chunk-vs-token contract only.
