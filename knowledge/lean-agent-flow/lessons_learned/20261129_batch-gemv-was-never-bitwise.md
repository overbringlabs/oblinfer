---
id: L-20261129-04
date: 2026-11-29
status: standing
areas: [qwen38, gpu, testing]
rule: Before a gate asserts bit-parity between two kernel implementations of the same math, prove it with a kernel-scale unit; the pack's batched GEMVs were never bitwise-equal to their scalar twins (maxabs 1.2e-4).
---

# The batched GEMVs are not bit-identical to the scalar ones; a parity gate assumed they were

## Symptom

Phase 5 P1 (fill_cache_batch through the batched bf16/fp8 GEMVs) failed a draft-parity gate against the
warm chain (scalar GEMVs) at probe row 0, twice. First attribution (position-0 row skip) was real but not
the cause; the gate kept failing.

## Measurement, not opinion

New unit `kernels_qwen38_batch_gemv_bits` (48 cases, n = 1..8, three shapes): batched vs scalar outputs
are NEVER bit-identical — max absolute delta 1.2e-4, consistent with the documented two-rows-per-warp
float2 accumulation order. The header's bit-identical claim covers only the row-wise passes (rms_norm_rows
etc.), not the GEMVs; nothing in the repo claimed batch==scalar bits, and P1's gate silently assumed it.
Relative figures up to 2.5e-3 in the first cut were cancellation at near-zero dots, not bigger deltas —
gate on absolute.

## Rule

A parity gate across two implementations of one math needs a kernel-scale bits/absolute-delta unit BEFORE
it is written. Where the pair is only fp32-reassociation close (1e-4 class), the right gate is
downstream-behaviour parity (acceptance, ids after accept/reject), not bit-parity of intermediates.

## Addendum, same investigation (2026-11-30): the fill's second defect was a FORMAT bug, not bits

prefill7's LSB probe: 2062/2062 rows bad, worst 255 — every filled row garbage, both cards. Cause: the
fill ran the MTP q/k/v planes through the trunk's `gb()` helper, which branches nvfp4-vs-fp8 (the trunk's
formats); with QWEN38_MTP_FP8=0 the MTP matrices are BF16, so bf16 bytes were read through the fp8 path.
The chain's `mtp_gemv` has a three-way branch precisely for this; the batched call must mirror IT, not
gb(). Fix: format-aware batched lambda in fill_cache_batch. Rule kept from this: when a batched twin is
built for a scalar kernel, copy the SCALAR kernel's full dispatch, not a nearby helper's.

## Addendum 2 (prefill8): raw-byte LSB is the wrong unit for quantized planes

After the format fix, drafts matched 8/8 (both hidden0 variants) while the raw-LSB gate still showed
1938 "bad" rows, worst 255: at near-zero elements a sign-level input delta flips int8 -128 <-> +127 —
byte distance explodes exactly where VALUE distance is smallest. The plane gate now compares DEQUANTIZED
values (int8/nibble x block scale) and flags rows beyond ~6 block steps, where input rounding cannot go.

## Addendum 3 (prefill14): the plane gate is disqualified, not recalibrated

The 2%-of-scale retally produced impossible physics: |delta| 15.1 on a V plane whose read maximums cap
|v| at ~0.6 (and the V block loop only walks BYTES/32 = half the real blocks). Three iterations of a
comparison whose readings cannot exist = the instrument is broken. The behavioral P1 gates stand
(8/8 matched-hidden drafts, 0/8 serving-flow drafts, P0 id identity); the plane scan is now
report-only until it carries a real per-plane dossier. Rule: when a diagnostic contradicts physics,
retire the diagnostic — do not iterate its threshold a fourth time.
