---
id: T-20261202-01
date: 2026-12-02
status: in-progress
trigger: D-20261202-02 pack GO (2026-12-02, Isaak ruling A) — executing plans/20261202_lfm3-pack.md
areas: [lfm3, serving]
question: Build the arch/lfm3 pack (single-card fused decode of LFM3-1.7B NVFP4)?
---

# LFM3-1.7B pack build — awaiting the gap verdict

Deferred by D-20261125-01 ("later, not now") and pre-ranked "small win" in docs/checkpoints.md:88.
D-20261202-01 un-defers the MEASUREMENT only. The pack becomes real work only if the eval shows
llama.cpp efficiency is far enough under the DRAM floor that fusion + graphs buys the Inkling-style
margin; expected honest ceiling on 5070 Ti ~600-700 tok/s, on 5060 Ti ~300-340, and no spec
multiplier (no drafter exists). If GO: it is the cheapest pack in the tree (no MoE/GDN/multi-card;
one new shortconv kernel), qwen38-scale effort.
