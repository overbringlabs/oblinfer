---
id: D-20261206-01
date: 2026-12-06
status: standing
areas: [scope, serving, gpu, checkpoints]
question: Does the arch/qwen4 pack take RadixArk/Qwen4-35B-A3B-Dflash2 as well as the NVFP4 target's bundled MTP head?
decision: Yes — Isaak green-lit 2026-12-06 ("worth a try"). DFlash2 becomes the qwen4 pack's first
  post-slice drafter (R-20261206-01 §3.5 verdict COPY): `RadixArk/Qwen4-35B-A3B-Dflash2`, 0.23 GB,
  81 BF16 tensors, 395,158,784 params (`DFlash2DraftModel`: 5 causal GQA layers, hidden 2048,
  16Q/2KV, sliding window 2048, selector rank 256 top-k 16, auxiliary taps from target layers
  [19, 23, 27, 31, 35], draft KV 5120 B/token BF16, verify width 8 = anchor + 7 proposals).
  Measured AL pooled 4.664 greedy / 4.354 at T=1.0 (GSM8K 5.80, HumanEval 4.93 greedy); QEngine on
  2×3090 with the same target: code 474.7 → 607.7 tok/s (+28%), narrative flat. The NVFP4 target's
  bundled MTP head (2 drafts, ships inside `RadixArk/Qwen4-35B-A3B-NVFP4`, already pinned in
  `model_data.h`) STAYS: it is the auto-switch fallback (prose stays on MTP on measured acceptance),
  the spec_depth gate needs it, and it costs no extra download. Implementation slice: T-20261206-01,
  pattern = qwen35moe's DFlash drafter (its loader, synthetic-checkpoint test and FP64 reference
  transfer; the draft head's tap gathering is new).
---

# Qwen4 drafter: bundled MTP baseline, DFlash2 first post-slice

## The ruling

Isaak asked 2026-12-06 whether `RadixArk/Qwen4-35B-A3B-Dflash2` is needed or whether the pack goes
with MTP, and said "I think it's worth a try". Ruling: both, in sequence — MTP (bundled in the
NVFP4 target checkpoint) is the baseline that the spec gates use; DFlash2 is adopted as the first
post-slice drafter, per R-20261206-01 §3.5, with per-conversation auto-switching on measured
acceptance (QEngine's reference behaviour: code-like text rides DFlash2, prose stays on MTP).

## Why DFlash2 wins where it wins

- 7 proposals per verify step vs the MTP head's 2; pooled AL 4.66 greedy over 2,430 calls.
- +28% code tok/s measured on the same target (QEngine, 2×3090); narrative flat — the switch is
  measured-acceptance-gated, so prose does not regress.
- 0.23 GB per card BF16: no VRAM pressure on the 2×16 GB pair (draft KV 5120 B/token is trivial).
- RadixArk's file drops into the pack's spec machinery, which already has MTP + DSpark patterns
  (qwen35moe's DFlash drafter is the porting precedent, incl. its borrowed-head test shape).

## What this leaves standing

- D-20261205-01 (NVFP4 first target, PLE host-resident): untouched; DFlash2 is additive.
- The MTP head stays pinned (`model_data.h`: MTP_LAYERS 1) and gates (`model_qwen4_spec_depth`)
  keep using it until DFlash2's acceptance counters land (T-20261206-01).

## Reopen trigger

Reopen the drafter choice if DFlash2's measured acceptance on the pack's own greedy streams does not
beat MTP's on code-like text (the +28% was measured on QEngine/3090, not on oblinfer's pair), or if
RadixArk ships a larger/longer-context draft that changes the KV budget.