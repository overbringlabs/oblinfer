---
id: T-20261207-14
date: 2026-12-07
status: closed
resolved: ruled by D-20261207-11 the same day — C2 funded as PR-5f (plan block, agent
  qwen4fast-study); C1+C5 folded into PR-5e rows, C3+C4 into PR-5c-ii rows, C6 into PR-5d rows.
  The funding question is answered; the work lives in plans/20261207_qwen4-slice5-engine.md.
areas: [qwen4, gpu, serving]
question: Fund which qwen4_fast copyables — C1 per-plane FP8/MXFP dense budget, C2 jmeans-MXFP6 exact
  lm_head (proposed PR-5f), C3 wave-fit grids + STACK:0 audit, C4 TC QSA scorer + head-major KV,
  C5 profile-driven EP split, C6 drafter df_vocab + TC split-KV draft attention?
---

# qwen4_fast copyables (R-20261207-05)

Awaiting the owner/slice decision on funding; the full map with numbers, source citations and the
already-have tally is `reviews/20261207_qwen4fast-copy-map.md` (R-20261207-05). Short form:

- **C1** is the decode lever for turbo's `gemv_bf16` 61.7% wall: qwen4_fast measured, on this exact
  model, which dense planes go FP8/MXFP6 with 0.00% HumanEval/GSM8K loss (GR/HC yes; GDN/QSA proj
  yes at MXFP6; shared expert NO at per-row FP8; lm_head NO at NVFP4). Prior for our own PR-5e ablation.
- **C2** is the only new *mechanism* worth a slice: Cauchy-Schwarz pruned lm_head scan in MXFP6 with
  exact-BF16 survivor re-check — bit-exact argmax at ~1.1x the bytes instead of 2.6x (bf16).
  Anchor-safe by construction. Needs the first e2m3 MMA in our tree; portable Apache-2.0 source.
- **C3** costs nothing: size grids to wave multiples of the card's SM count (supra 70, turbo 45),
  gate `STACK: 0` in the build.
- **C4/C5/C6** fold into PR-5c-ii / PR-5e / PR-5d respectively; none is a new slice.

Recommendation: C3 immediately (discipline, any in-flight kernel benefits), C1 scheduled with
PR-5e's quality battery, C2 as PR-5f right after PR-5d's acceptance gate proves draft width.
Reversible: all arms are upload-time conversions or new kernels behind flags, ids-gated.
