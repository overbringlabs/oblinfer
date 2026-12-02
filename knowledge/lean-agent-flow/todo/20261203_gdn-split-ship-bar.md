---
id: T-20261203-01
date: 2026-12-03
status: open
trigger: Isaak's ship call on QWEN38_GDN_SPLIT (default-flip vs opt-in vs margin-quant-first)
areas: [qwen38, serving, gpu, spec]
question: Ship the GDN head split as the serving default, and on what evidence bar?
---

# GDN split ship bar — the plan's "bitwise battery" condition is unreachable as written

The plan (2026-12-02) set: "Ship as default only on bitwise battery." Half-3 sweep result:
the flag path IS bitwise-equal at b-load (16 ids), mtp (65-token greedy stream identical to
default), and every GDN kernel card-vs-full (44/44 parity). But the deep-row gate
`spec_depth` @117k fails `spec == plain` at the known w-ses4 family-gap slot (idx5, near-EOS
cycle): margins 0.12/0.56 flagged vs 0.23/1.13 default — the slot is luck-bounded in BOTH
configs (the batch-vs-single-row GDN scan contract is "within fp32 rounding, not bitwise";
and splitting qkv to full-row dots re-rolls the tie dice at every slot, ~ulp, unavoidably —
that IS the speed win: 384 -> 288 rounds/token, +10.4% spec tg, +13.1% pp).

## Options (for the operator)

- A: keep opt-in, serve unchanged; half 4 (buffer trims, VRAM) proceeds either way.
- B: flip default, keep opt-out for bisection; accepts the documented razor-slot re-roll
  (same risk class the current default already carries per w-ses4).
- C: quantify first: margin floors across the k-window battery + a few sessions, then decide;
  ~1 GPU-hour of spec_depth rows.

Evidence bar if B/C: re-anchor the banked h-rows + b-m3 wire rows either way (rounds changed).
Details: plans/20261202_gdn-head-split.md STATE 2026-12-03.
