---
id: T-20261202-01
date: 2026-12-02
status: open
areas: [qwen35moe, serving, gpu]
question: What are the open defects the lever-exec panel exposed, and in what order do they gate further work?
---

# Open defects after lever execution (2026-12-02)

Four named items from the lever-exec panel (`reviews/20261201_qwen35moe-lever-exec-gates.md`,
`reviews/20261201_qwen35moe-pp-tg-lever-map.md`). Order matters: 1 gates all spec work,
2 gates step 5 and any pipeline idea, 3 gates the last pp lever, 4 is a test-design debt.

1. **CLOSED (1b59c49) — mtp_accept depth-1024 "anchor save state: invalid argument" was MY regression**,
   not pre-existing: the 3b-era anchor generalization (`6298e1f`) read `acts_[0].gdn_state`
   unconditionally, but ep never calls `alloc_span_acts`, so `save/restore_anchor_gdn` issued a
   nullptr-source memcpy. The panel's HEAD-control swap only covered the three batch kernels, so it
   mislabeled the failure as older. mtp_accept ALL PASS after the fix; the k-sweep (#7) and step-5
   spec gates are unblocked. Lesson for controls: a pre-existing verdict must control every file the
   error label lives in, not just the session's latest diff.
2. **chunk_trunk layer-mode row-0 flake — DOWNGRADED to unreproduced (2026-12-02)**: parent repro panel
   ran 6x lossless layer bench at 4096 and 4x at 131072 — 10/10 clean, `row 0 0.0e+00`, rows bit-identical
   across all runs (`/tmp/flake[1-6].log`, `/tmp/fl131_[1-4].log` on supra). Caveat keeping this open:
   the repro used PREFILL=batch while the panel's flaking runs used PREFILL=both — the per-token arm at
   131k (~15 min/run) was skipped for cost, so the flaking condition is not byte-for-byte covered.
   If adoption of layer-serial prefill proceeds, run a soak with the panel's exact command (both arms)
   before trusting it in serve; the panel observed ~1/3, ten misses put the odds of a same-condition
   false-alarm reading high but not proven.
3. **P5a alignment**: the CP ring plumbing is fine but `cp_async8` (`prefill_tile.cuh:207`) needs an
   8-byte global source and e4m3 dense tensor bases are 4-aligned (chain harness prints
   `ALIGN ... align=4`). Two cures, decision needed when someone takes the pp work: (a) align e4m3
   dense planes to 8 in `placement.cpp` (shifts arena offsets — re-gate capacity + upload), or
   (b) a 4-byte cp.async variant for these stages (half the pipeline benefit, no layout change).
4. **bench first-block contract line is uncalibrated for PREFILL_FP4 default-on**: at 4096 with fp4
   experts enabled the line fails structurally (verify-block vs per-token caches differ by fp4
   expert numerics, "4960 of 5120 rows differ"); lossless (`PREFILL_FP4=0`) passes. Either express
   the bound in the comparison's own units or split the row; today it reads like a regression.

Measured headlines, for context: case-3 verify step -16.6%; verify-pair grid -1.5..-4.8% (shipped,
2d3dce3); batch-at-1 lever DEAD (0.80x, self-killed by its own honest test); drafter head settled
at 0.380 ms (vectorized, kill #4); layer-serial prefill 1.88x ep at 32k, 1.55x at 131k — the
pipeline lever is superseded by adopting serial layer prefill, which defect 2 gates.
