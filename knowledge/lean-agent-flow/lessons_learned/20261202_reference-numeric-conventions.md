---
id: L-20261202-02
date: 2026-12-02
status: standing
areas: [lfm3, numerics, serving, testing]
rule: When an engine gates "equal to reference", the reference's numeric CONVENTIONS (activation quantization, scale round-trips, factor-vs-frequency tensors) are part of the contract — replicate them, or your more-accurate kernel fails the identity test it was built to pass.
---

# Correct math, wrong convention, failed gate

The lfm3 pack passed every per-unit gate (raw-block fp64 oracles, <=3e-7) and still failed the
greedy-ids anchor at pos-0. Two convention mismatches, each invisible to self-built oracles:

1. llama.cpp's q8_0 GEMV (mmvq decode AND mmq prefill) quantizes the fp32 ACTIVATION to q8_1
   (`d = amax/127`, `q = roundf(x/d)`, dp4a int dot, product scale = the F16-rounded store of d
   while q was rounded with the F32 d). My exact-dequant W8A16 is mathematically BETTER and
   argmax-DIFFERENT (0.17 rms hidden drift at pos-0, flipped ids).
2. The GGUF `rope_freqs` tensor is a FACTOR (divisor) tensor: 32x1.0 + 32x1e30 — HF
   partial_rotary_factor is baked as a pass-through mask, not as frequencies. Treating it as
   frequencies (the name says so!) rotated the wrong pairs; identity at pos-0 hid it.

Corollary on the gate itself: llama's own CPU vs GPU backends disagree on argmax of this model
(311 vs 442 at pos-0, mean |d| 0.19) — so strict id equality at 31k depth tests accumulation
ORDER, not the model. Gate now encodes three modes: strict (short), soft deep (late + near-tie
required), report-only (cross-quant quality profile).

Procedure for the next reference-anchored pack: BEFORE writing kernels, read the reference's
dispatch path for each op at the exact shapes you run (n=1 vs batched pick different kernels),
and pin the numeric convention in the kernel header comment with file:line evidence.

Evidence: q8_gemv.h (convention block), attn.cu (factor math), plan 20261202_lfm3-pack.md step 7
findings; short ids 64/64 after both fixes; 32k flip verified as reference near-tie
(llama top2 at flip: 1893/-0.60, 334/-1.15).
