---
id: D-20261204-06
date: 2026-12-04
status: standing
areas: [inkling, gpu, serving]
question: Ship the KS depth-gate as default behavior (the first default flip of Wave-3)?
---

# KS default-at-depth (504002e, supersedes D-20261204-05 §4's "default 1")

Ruling (owner go for Wave-3b 2026-12-04; mechanism approved by adversarial review
`KsGateReview`): **decode FULL-attention launches take KS=2 automatically at host depth
≥ 131,072** (`OBLINFER_ATTN_KS_MIN_CTX`, 0 = off); below, KS=1 — bit-identical to the
pre-gate path. KS=4 stays dead (§1b/§1d evidence). Env tri-state after the review fix:
unset = gate, `=1` = forced control pin, `=2/4` = forced arm.

## Why

- Measured (R-20261204-05 §1a, then the gate's own auto rows): **+18.70% tg @250k served**
  (307.0 vs 258.7, raws ±0.2) and +12.65% plain on the 70-SM pair; 36-SM M=1 +4.6–4.9%.
- The served short-depth regressions that blocked a global flip (−2.7% @8k, −0.9% @32k,
  tokver 4.14→3.86) were measured under FORCED KS=2 at all depths; the depth gate removes
  those exposures by construction — 8k/32k run the identical graph, proven by *identical*
  round/accept counts (124/389, 105/410), not just equal timing.
- The unattributable term (RC1.5 cross-process ids instability) only needed to stay
  un-exposed below the threshold; above it, both arms are the same documented
  FP32-reorder class the oracle already bounds.

## Consequences

- Served round at 250k on the 70-SM pair is ~17.9 ms, not 21.4 ms — PR-6's ≥1% threshold
  and any deep-context pricing rebase to this baseline (its HOLD posture unchanged;
  reopen input now reads T1 banked ≈ +18.7% at depth, 0% below).
- Every A/B harness control must use `OBLINFER_ATTN_KS=1` (post KsEnvFix) or
  `OBLINFER_ATTN_KS_MIN_CTX=0`; mid-gate-period `=1` meant "auto" and mislabeled controls.
- Boot cost: gated rigs capture a second step graph per eligible width (+10.3 s measured,
  +1 exec/width; 36-SM adds only the width-1 graph). Arm-capture failure degrades to
  gate-off (width) / eager (arm-0) — fallbacks now covered by a test after KsEnvFix.
- Reopen trigger for the ~128k threshold or the KS=4 rung: new timing tables, or RC1.5
  closing with attribution power on the hop path (≥24 GB window).
