---
id: L-20261204-01
date: 2026-12-04
areas: [inkling, gates, numerics, quantization]
touches: ["native/src/arch/inkling/model/prefill.cpp", "native/tests/prefill/**"]
rule: Quality-gate a quantization default flip on the real model, multi-slice and multi-length (direct prefill plus post-prefill decode: PPL, mean KL, top-1/top-5, spec acceptance); a single slice showing 100% top-1 is a property of that text, not of the kernel.
---

# Multi-slice real-model gate before any quantization default flip

## Symptom

The 8k single-config check for the new native prefill paths (FP8 E4M3 dense GEMM, NVFP4 `mxf4nvf4` expert
GEMM) showed top-1 = 100% and top-5 = 256/256 against the BF16 path. Tempting verdict: exact in practice,
flip the default immediately.

## Cause

Near-tie argmax flips are a property of the text, not of the code (see
`20261203_spec-verify-is-not-bitwise-decode.md` for the same mechanism on the spec path). One prompt hits
no ties that the two paths straddle differently; a longer, varied corpus will. A gate that measures one
slice cannot bound the flip rate, and a default ships to every slice.

## Rule next time

Gate on the real weights, multiple slices, both halves of the pipeline:

- `native/tests/prefill/test_prefill_quality.cpp`: N direct `T=512` prefill checkpoints per slice (NLL/PPL,
  mean KL, top-1/top-5 against BF16, DSpark tap `rel_rms`) **plus** `--dec-steps` teacher-forced decode
  after a production chunked prefill, with `--offset` picking slices. Decode-after-prefill matters: a
  prefill-path error is amplified through KV/conv state into every later token.
- Compare KL against the engine's own tolerance band, not zero: the Python FP32-vs-TF32 reference spread
  for this model reaches 8e-2, so 3.2e-2 combined is inside the model's own noise class.
- Re-measure spec acceptance on both Blackwell profiles (2× RTX 5070 Ti PCIe 5.0 x8/x8 and 2× RTX 5060 Ti
  PCIe 4.0 x8+x4) — acceptance ratio is the user-visible decode contract; it must not move.
- Only then flip the default, and ship the env opt-out (`INGINE_PREFILL_FP8_DENSE=0`,
  `INGINE_PREFILL_NVFP4_MOE=0`).

## Evidence (2026-12-04, Inkling-2-Mini)

Single 8k slice said 100%/100%. The multi-slice gate over 2,048 decode + 1,024-token multi-slice
(2 slices × 32 checkpoints × both lengths) measured: FP8 dense −1.05% PPL, KL 1.86e-2, 96.7% top-1;
NVFP4 MoE −1.28% PPL, KL 2.31e-2, 96.2% top-1; both together −1.01% PPL, KL 3.21e-2, 96.7% top-1,
99.9% top-5, identical DSpark acceptance (1.87 @32k on the 5070 Ti pair, 3.12 @8k on the 5060 Ti pair).
PPL slightly *better* than BF16 — the quantized path is not lossy end-to-end, but it is not identical
either, and only the multi-slice gate showed the 3.3% flip class.
