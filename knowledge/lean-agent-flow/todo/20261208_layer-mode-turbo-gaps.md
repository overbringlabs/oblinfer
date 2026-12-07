---
id: T-20261208-01
date: 2026-12-08
status: open
trigger: funded by D-20261208-01 (turbo must run layer mode; this is the path)
areas: [qwen35moe, serving, hardware]
question: Make the unsloth NVFP4+FP8 checkpoint servable in layer mode on turbo, then beat llama
  there - the three gaps the ruling exposed.
---

# Layer mode on turbo: the three gaps between the ruling and the machine

Measured 2026-12-08 against the live tree (turbo, unsloth arm, bench):

1. **FP8 experts refuse layer mode.** `FAIL decoder init: qwen35moe: FP8 experts (the unsloth
   export's layers 32+) are supported only in the tp-megatron layout` - explicit guard. The PR-1'
   grouped Fp8Mma tile and the fp8 decode gemv readers exist; they are fed TP half-planes today.
   Work: feed them full expert planes in layer mode (placement + offsets + the chunk/decode branch
   guards), gate vs the tp-megatron arm bitwise.
2. **Layer mode does not fit 262144 by 238 MiB.** `needs 15992 MiB, the card has 15754 free
   (weights 14120, cache 1360, workspace 512)` - replicated dense planes cost ~1.6 GB/card more
   than TP splits. Options: the capacity ladder must degrade KV before refusing (it currently
   hard-fails at the fit check), or trim the 512 MiB workspace, or accept 196608 ctx on layer.
   Decide with measurements, not hope.
3. **Spec/MTP on layer mode never landed** (Phase 4 step 5: "spec rollback's span-keyed recording;
   MTP tables on layer; graphs refused until role-snapshot is capture-safe"). Without it, layer
   mode tg is hop-latency-bound like llama's (~135 @25k) and the product story ("ludicrous") dies.
   WITH it, the MTP chain drafts across one hop per verify - the tg target is llama's pp-equal
   curve times the spec factor (~1.8-2.5 tok/round measured), i.e. 200+ @25k on turbo.

Order: (1) then (3) then (2) - (1) makes it run, (3) makes it fast, (2) makes it fit max ctx.
Re-baseline R-20261207-03's turbo table in layer mode when all three land.
