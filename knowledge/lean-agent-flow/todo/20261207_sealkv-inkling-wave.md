---
id: T-20261207-08
date: 2026-12-07
status: open
trigger: Isaak funds the seal wave (R-20261207-04 §8.2); the plan file is written on go.
areas: [inkling, serving, gpu, capacity, quality]
question: Build SealKV (trellis-coded KV, from the CC-BY paper arXiv 2612.02036 — NOT seppia code,
  BUSL) as `seal2`/`seal42` KV formats on inkling first?
---

# SealKV wave on inkling (W0-W2 of R-20261207-04 §9)

Payoff (all from R-20261207-04): 262k KV 2.0 -> 0.61 GiB/card; 1M context FITS the 2x16 GB pair
(seppia proves the model+format at 1M on one 24 GiB card); tg-at-depth via the byte cut; park
finally fits host RAM; the format then extends to qwen4 (fit clamp), qwen38 (ceiling), nemotron_h
(the 1.91 us/pos depth slope), lfm3 (13x, fp32 today).

Scope wave 1: codec kernels (fwht, INT4 mean-record, warp Viterbi b=2/3/4, packed-pair 64 KiB LUT
+ 2 KiB fallback) -> inkling state (sink 128 / ring 256 W_eff 240 Delta 208 / sealed blocks 16) ->
attn.cu template arm (the kernel is structurally the same design seppia extended) -> batched
graph-safe seal_step -> park spans. ~4 k LOC, 3-4 steps.

Gates: bitwise seal idempotence (prefill==extend==decode recompute), MSE-vs-FP64 effective-bits
fixture, `test_prefill_quality` envelope, ids anchors re-baselined under D-20261203-01 tolerance,
spec-violation counter (seppia bar 0 at m=8), EP 4+4 vs single-card A/B, 1M boot + park on supra.

License posture: reimplement from paper + docs; seppia `decode_seal.cuh`/`seal_codec.cuh` may be
READ as a design map (file map in R-20261207-04 §10 log) — no vendoring, no transcribed constants
beyond the paper's published ones (a0/a1, L=10, sigma_C=2, seed-0 sign vector).
