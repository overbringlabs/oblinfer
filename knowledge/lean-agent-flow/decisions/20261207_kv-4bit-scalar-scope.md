---
id: D-20261207-10
date: 2026-12-07
status: standing
areas: [qwen35moe, serving, quality]
question: Does the "main KV never 4-bit" boundary (2026-12-07, qwen35moe) cover trellis-coded KV?
supersedes: the general reading of the qwen35moe KV 4-bit boundary row (reviews/20261207_qwen35moe-ludicrous-lever-map.md §4/§5); narrows W-20261204-01's class argument
---

# 4-bit KV boundary RE-SCOPED to scalar quantizers

Isaak 2026-12-07: "re-scope the 4-bit ruling to scalar". The boundary now reads: **scalar** 4-bit
KV formats (NVFP4/KIVI/single-grid INT4) stay forbidden for main caches; **trellis-coded** formats
(CPTC-class, i.e. SealKV's seal4/seal42/...) are a distinct quantizer class admitted to *proposal*
— admission per pack still requires the standing quality battery (multi-slice PPL/KL/top1,
ids tolerance per D-20261203-01, spec-violation count) because the published evidence
(R-20261207-04 §4: seal K4V4 within ±0.7 pts of BF16, beats 8-bit FP8 on GPT-OSS KL/AIME) is
Qwen3-family, not qwen35moe-family, evidence.

W-20261204-01 (no NVFP4 on qwen38 attention planes) keeps its force for scalar requantization of
weights/projections; its softmax-amplification concern is precisely what rotation+BMS+trellis and
the BF16 sink region are designed around, but the "reopen only on a real-model PPL/KL gate" clause
stands unchanged — the gate, not this ruling, is the arbiter.
