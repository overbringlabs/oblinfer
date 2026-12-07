---
id: D-20261207-09
date: 2026-12-07
status: standing
areas: [inkling, serving, gpu, capacity, scope]
question: Fund the SealKV port wave, and with what scope?
---

# SealKV wave FUNDED — inkling first, seal4 (K4V4) first

Isaak 2026-12-07: "Fund the seal wave, and re-scope the 4-bit ruling to scalar, but go for seal4
for now. Do it on the inkling arch first."

Decoded scope:
- **Pack order:** inkling -> (later, each needing its own gate) qwen4, qwen38, nemotron_h, lfm3,
  qwen35moe. Inkling's `kernels/attn/attn.cu` is structurally the kernel seppia extended
  (R-20261207-04 §5), so wave 1 doubles as the design proof for the rest.
- **Format:** ship `seal4` (K4V4, b_K=b_V=4, 141 B/tok/head at D=128, 4.41 bits/value) first — the
  effectively-lossless rung (paper: within ±0.7 pts of BF16; seppia's Inkling table: 4K-mean-KL
  1.06e-3, top-1 100%, zero spec violations). The codec must still be built **b-parameterized**
  (`B_K, B_V in {2,3,4}` as template axes per seppia/paper) so seal42/seal2/seal3 are instantiation
  + packing work later, never a redesign — the 1M-context endgame (4.8 KiB/tok) needs seal2, and
  the qwen-pack rows need b_K=4/b_V=2.
- **Cutover policy:** default stays fp8; seal4 ships flag-gated (`--kv seal4` / OBLINFER_KV) until
  the quality battery (PPL/KL envelope, ids tolerance, spec-violation count, EP 4+4 A/B, graph
  capture, park round-trip) is green on both hosts; then a follow-up ruling flips the default.
  No fp8 path is deleted (the ladder keeps working for rigs that prefer it).
- Plan: `plans/20261207_inkling-sealkv.md`. License posture per D-20261207-09 + R-20261207-04 §2:
  reimplementation from arXiv 2612.02036 (CC-BY) with seppia as a read-only design map; no vendored
  or transcribed BUSL code; a codebook rebuilt from the paper's published construction, not seppia's
  table bytes.
