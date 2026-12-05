---
id: D-20261205-02
date: 2026-12-05
status: standing
areas: [inkling, serving, spec, gpu]
question: Keep DSpark at depth, or fall back to plain decode when ctx > 128k?
---

# Decode verdict re-ruled from the T1 row: DSpark stays on at every depth

Ruling (owner, 2026-12-05, from R-20261204-05 §1a/§1b and D-20261204-06): **DSpark stays the
serving default at every context depth — there is no ctx > 128k switch to plain.** The depth gate
decides the *attention arm* (KS = 2 at ≥ 128k), never the spec/plain choice.
R-20261203-03's "deep decode is at the memory wall, ≤ 12% left" is **retired**.

## Why the old premise fails

- The ~106 tok/s floor counted **8.3 GB of expert bytes per token over two cards**. That is the
  M = 8 *verify* unique-expert figure; plain M = 1 moves **1.84 GB over two cards** (0.92/card) —
  R-20261204-03 §0/§5-C.
- Corrected primary budget @250k ≈ **5.04 GB/token** → 5.62 ms → **178 tok/s ceiling** on the 70-SM
  pair (896 GB/s). Measured plain 93.7 → 10.67 ms → 472 GB/s = **53% of peak**, not at the wall.
- The "0% at 250k" row was one low-acceptance corpus (tv 1.41). Acceptance is **text-dependent, not
  depth-dependent** (1.4–3.0 across 8k–250k on the same probe; 116,932 tokens read 2.38). A
  depth-triggered plain switch would forfeit spec on exactly the deep, high-acceptance text the
  xhigh token budget exists for.

## What the T1 row adds

- Served @250k on `ctx250k_same` (tv 5.54): KS = 1 **258.7** → KS = 2 **307.2 tok/s (+18.75%)**,
  round 21.4 → 17.9 ms; tv 5.50 (ids-class, quoted per arm).
- Plain M = 1 @250k: 95.2 → 107.9 (**+13.34%**).
- Forced KS = 2 at short depth costs −2.69% @8k / −0.88% @32k, so the arm is depth-gated
  (D-20261204-06) — shipped and gated by `model_ks_gate`.
- The deep decode deficit was therefore never a spec/plain problem: it was an occupancy/arm problem,
  and the arm is now fixed at depth.

## Consequences

- `reviews/20261203_inkling-decode-acceptance.md` §Physics and the 🟡 TODO row are superseded by this
  ruling; the row closes ✅.
- Spec ids remain **not** a correctness reference (the verify path is not bitwise plain; RC1.5 open) —
  gate on plain. Unchanged.
- The remaining decode headroom is kernel efficiency/occupancy (53% of peak), not a mode switch: the
  next levers are N6 (o-accumulator / BR = 256 prefill) and PR-6 (served head split), not DSpark.
- Reopen: a corpus where spec measures *slower* than plain at the same depth on the shipped
  (gated) path. None exists today.