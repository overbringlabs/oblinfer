---
id: T-20261207-09
date: 2026-12-07
status: closed (ruled by D-20261207-10 the same day: re-scoped to scalar; trellis admitted to proposal, battery arbitrates)
trigger: Isaak's call on the scalar-vs-trellis distinction (R-20261207-04 §8.1).
areas: [qwen35moe, serving, quality]
question: Does D-20261207 "main KV never 4-bit (qwen35moe)" also forbid TRELLIS-coded 4-bit
  (SealKV K4V2/K4V4), or only scalar 4-bit quantizers?
---

# Re-ruling scope: 4-bit KV boundary is a SCALAR finding

D-20261207 and W-20261204-01 rest on scalar-quantizer evidence (NVFP4/KIVI-class: GPT-OSS-120B
AIME 70.0 @4.5 bits; naive INT4 = 0.00 everywhere). The SealKV paper measures a different class at
matched rate: CPTC L=10 + RHT + BMS + sink gives K4V4 4.41 bits WITHIN ±0.7 pts of BF16 (6-task,
3 Qwen3 sizes), KL 1.5e-3 vs NVFP4's 1.34e-2 (9x better at +0.1 bits), and **beats 8-bit FP8** on
GPT-OSS KL (0.047 vs 0.068) and AIME (90.8 vs 85.0). The mechanism (trellis coding recovers
rate-distortion that scalar grids forfeit; block means remove the cross-token offset rotation
cannot) is exactly what W-20261204-01's premise ("softmax amplifies q/k error") did not price.

Decision shape: (a) keep ruling as-is, scope it "scalar formats" in an amendment, seal only other
packs; (b) allow trellis-coded KV where OUR quality gate (PPL/KL/top1 + ids tolerance) clears —
gate decides per pack, not the paper. Recommendation (b): qwen35moe's depth-VRAM win (11.5 ->
3.1 KB/pos, ~1M-class) is currently unreachable any other way, and the gate battery exists.
Reversible either way (per-pack format flag).
