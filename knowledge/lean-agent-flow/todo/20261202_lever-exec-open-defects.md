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

1. **mtp_accept fails at depth 1024 with "anchor save state: invalid argument" (`decoder.cu:2646`)** —
   reproduced identically with all three batch kernels at HEAD, so NOT caused by the lever subset.
   Attribution open: it may be older, or a side effect of the 3b-era `save_anchor_gdn` span edits
   (static analysis says ep paths are untouched: `layer_split_` false collapses every ternary to the
   old expression). Decisive isolate: build `model_qwen35moe_mtp_accept` from a clean HEAD-tree copy
   (`/home/tisaak/work/ob-lay-head` needs re-syncing to current HEAD) and run depth 1024 once.
   Blocks: the k-sweep measurement (#7 of the lever map) and all spec gates in layer mode (step 5).
2. **chunk_trunk layer-mode row-0 flake, ~1-in-3 runs** (M5, supra): `requested rows` row 0 reads
   2.0e-01 vs 0.0e+00 with identical KV hash — same shape as the class closed by L-20261201-02,
   one path shorter (chunk, not step). Must be gated before step 5 or any pipelining: repro
   `QWEN35MOE_SPLIT_MODE=layer QWEN35MOE_DEPTHS=4096 model_qwen35moe_bench` x6, then instrument
   the first chunk block's hop/bridge ordering with the proven `[stage]`/`hash` knobs.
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
