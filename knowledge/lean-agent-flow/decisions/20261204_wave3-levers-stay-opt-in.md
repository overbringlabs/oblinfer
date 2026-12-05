---
id: D-20261204-05
date: 2026-12-04
status: standing
areas: [inkling, gpu, serving, spec]
question: Do Wave-3's three env levers — decode key-split (T1), flash-prefill query tile (P1), FP8 hop
  return (P5) — flip their defaults on the measured both-rig rows?
---

# Wave-3 levers stay opt-in

> **Amended 2026-12-04:** §4's KS "default 1" is superseded **at depth** by D-20261204-06
> (`504002e` + KsEnvFix): auto KS=2 ≥128k, +18.70% served @250k, short depth bit-identical.
> "Nothing here moved a default" held at filing; it no longer holds above 131k. The served
> round at 250k (70-SM pair) is ~17.9 ms / tv 5.50 on the deep arm, not 21.4 ms — PR-6's
> pricing rebases to that baseline.

**Ruling (at filing):** KS=1, BR=128, hop=f16

All three gates were run to the plan's letter on both rigs (rows and per-process receipts in
`reviews/20261204_inkling-wave3-sweep-rows.md`, R-20261204-05). None flips.

- **T1 `OBLINFER_ATTN_KS` — default 1.** The plan's own bar is *cleared* (+13.34% plain tg @250k on the
  70-SM rig against a ≥+5% bar; KS=4 lands on KS=2, so the KS=4 rung is dead), and the flip distance is
  in the noise class (rider M-sweep: worst 4 of 24 576 outputs). But the served profile moves the wrong
  way at the depths a default cannot dodge: −2.69% tg @8k and −0.88% @32k on the 70-SM rig, with
  `tokens/verify` 4.14 → 3.86 and 4.90 → 4.31 — the ids-class trajectory term, which L-20261203-01
  forbids resolving by bit-comparison and which no in-tree instrument can attribute to the arm today
  (RC1.5 open). The 36-SM rig contributes nothing either way: the head-slice ceiling is 1 at every
  verify width M ≥ 2, so KS>1 is inert there. **A depth-gated auto rule (KS=2 above ~128k) is the
  follow-up worth owning** — that is a change to the auto rule, not a flip of this gate.
- **P1 `OBLINFER_PREFILL_ATTN_BR` — default 128.** The ptxas design gate fails by construction (spill
  in every NW=10/NW=12 arm) and the 36-SM rig shows no gain (−0.85%). The 70-SM reproduction of the
  +5.4% claim (+5.54% here) is recorded as **fuel for the N6 o-accumulator restructure**, not a licence.
- **P5 `OBLINFER_HOP_RETURN` — default f16.** Speed is there on both rigs (+3.36% / +5.29% pp @250k,
  +5.45% / +8.89% @32k) and KL sits inside the band (2.1e-2 / 2.9e-2), but the lossy-rung gate is
  top-1 ≥ the f16 96.7% class: the 70-SM leg reads **95.9%** (slice 0) / 96.8% (slice 20000), i.e. the
  36-SM miss reproduces rather than being rig variance. The control row is the reason the metric is
  fragile: switching rigs with the f16 arm *unchanged* moves top-1 to 96.0% / 97.2%, so at N=1024 the
  instrument cannot resolve a 0.8% class. Opt-in stays; NVFP4 is not attempted.

Consequence for the portfolio: **no Wave-3 default is banked**, so the served round is still the one
PR-6 was priced against (21.4 ms at 250k / 5.54 tok-per-verify on the 70-SM rig) and PR-6's own
~+1.7–2.1% served stands unamortised against its ≥1% owner threshold (R-20261204-05 §5). Rollback of
each lever remains an env change, not a revert — nothing here moved a default.
