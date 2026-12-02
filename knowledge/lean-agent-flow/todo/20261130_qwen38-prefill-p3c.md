---
id: T-20261130-01
date: 2026-11-30
status: open
trigger: P3b gates (scratch-fix rerun p3b-fix-c64 / -c64gb); this is the pp deliverable row of the gap plan
areas: [gpu, qwen38, prefill]
question: How does qwen38 chunked prefill go from 206 tok/s (Ffma tile) to past llama.cpp's 1760 (measured at 117k)?
---

# qwen38 Phase 5 P3c: MmaF16 spans + flash attention

## Where P3b left the numbers (all measured, this checkout)

| path | 1k-ish | 117k | ids |
|---|---|---|---|
| step_batch width 8 (P0) | 121 tok/s | 102 tok/s | EXACT |
| step_chunk width 64, Ffma cg | 206 tok/s | 158-160 tok/s | re-gate = p3b-fix-c64 |
| step_chunk, SPANS_GB (bit-equal engine) | 137 tok/s | — | diagnostic only |
| llama.cpp reference | — | pp 1760, tg 49.90 | — |

The trunk is bit-equal to the batch chain under the same GEMM spans (a6-w8gb / a6-w64gb, 5236f42); the
one numeric variable of the wide path is the prefill tile class. Physics (T-20261129-02): dense 27B
~27 GFLOP/card/token; one 5070 Ti mma-f16 measured 39 TFLOP/s -> ~715 tok/s/card -> TP2 ~1.4k. Ffma
caps near 24.5 TFMA/s: a hard ~2x under the bar. MmaF16 is the only route.

## Steps (each gateable)

1. **MmaF16 spans behind a knob**: QWEN38_CHUNK_MODE=MMA makes cg() set a.mode = PrefillGemm::MmaF16
   (engine ported in P3a; unit parity pinned at the ~2e-3 class on synthetic planes). Gate: chunk_audit
   res drift vs step_batch recorded at the f16 class (L-20261129-04: measure before asserting), then the
   p3b ids gate at {512,1003,1024,4096} decides. If ids flip: root-cause, never widen the gate.
2. **Fp4Mma probe (report-only)**: same knob, FP4 — needs the per-tensor input_scale plumbing (P3a
   note). Only after row 1 lands; measure the 790 TFLOP/s claim on real spans.
3. **Flash attention port**: qwen35moe/kernels/attn/prefill_flash.{h,cu} (945 lines, head-dim 256 —
   same geometry as Shape27, transferability already proven by attn_mma) replaces step_chunk's 8-row
   batch_attention sub-block loop: prefill_attention_store + one tile pass per (head, tile, split) +
   combine. Cache types match the manifest (q8_0 K / q4_0 V). Gate: non-attention stages unchanged;
   attention stage delta recorded vs the verify path; ids gate decides.
4. **Width ladder**: retune kChunkRows (64 -> 128/256) once rows 1+3 land; scratch scales with
   kChunkRows; memdiag + compute-sanitizer per L-20261129-03.
5. **Official rows**: spec_depth 117k rerun at chunk-64 (identity + honest pp ingest time), then the
   A/B line vs 1760 in the gap plan table.

## Do not

- Do not touch step_batch or the decode graph paths except the inert dump hook (already env-gated).
- Do not ship a numeric class without the ids gate at all four lengths and the 117k SAMEPASS row.
- One lock acquisition per run on supra (IN_FLIGHT note, 2026-11-30).

## Route B first strike 2026-12-02: prefill 179 -> 335 tok/s @117k (1.87x), defaults flipped

Order per D-20261201-02 (B->A->C, operator GO). Landed tonight:
1. QWEN38_CHUNK_MODE=MMA everywhere in chunk (fp16-staged tiles): 654 -> 496 s (f09c0d7 w/ defaults).
   The knob worked all along; every "MMA bug" sighting was the CHUNK_TIME event-init bug
   (events created under the wrong current device at deep ingest; fixed 871775d).
2. QWEN38_CHUNK_FLASH_MMA (L4 flip, kAttnMma — blocks per KV head/split/16-row tile):
   496 -> 349.5 s; attn stage 223.7 -> 79.4 s (-65%); the FFMA scan was elementwise-bound,
   ~200x the one-pass KV bytes (1d97ebb).
3. Stage table @117k now: mlp 29 pct, attn 23, qkv 24, gdn 22 (496 s baseline; 349 s with tiles).
   llama.cpp 1760 remains 5.3x ahead — next candidates: chunk-row widening (weight + KV amortization
   over >64 rows; prefill_gemm already supports PREFILL_MAX_M=512; kChunkRows plumbing is the work),
   KV-traffic reduction (q4_0 V is already half), bf16 wire re-price, Fp4Mma probe for the nvfp4
   weights (skips fp16 staging; parity test bounds it).
4. Rows: ses 56.40 tg (llama 49.90, +13%) ALL PASS; mid 70.77 tg ALL PASS; margins 0.037/0.055.
   Defaults flipped (MMA + flash + flash-mma ON, opt-outs preserved); full battery + k-rows
   chained as e-ses4f/e-k4midf -> FLIP-DONE.
5. WIDTH STRIKE + PRODUCT BUG (3293a42): kChunkRows 128 (mlp -20/qkv -11/attn -23 pct, bitwise
   invariant holds at 128, breaks at 256 = diverge@5 + 3x slower, pinned as the cap). CRITICAL:
   prefill.cu's DEFAULT ingest was kBatchMax=8 (step_batch chain) and NO serving launcher injects
   env — the shipped server had always run the 8-row path, which w-ses4 proved violates spec-vs-plain
   identity at 117k (diverge@5, deep A-vs-B family-tie class) and never got the tile gains.
   Default now = wide chunk (kChunkRows) with 8 pinned only as escape/bisection. Battery re-verdict:
   all 8 pinned rows green at the flipped defaults (b-gate/gate64/audit/depth64/gate64gb/rate +
   e-ses4f 342 s pp / 56.34 tg / ALL PASS; e-k4midf 159.9 s pp / 72.11 tg). Production-default rows
   (zero pins: f-ses4/f-k4mid) chained -> FINAL-DONE. pp @117k progress: 179 -> 389 tok/s (2.17x);
   llama.cpp 1760 remains 4.5x ahead; next B candidates: Fp4Mma probe (nvfp4 direct, skips fp16
   staging), bf16 wire re-price (post-gateup), gdn recurrence (76 s, width-flat, now top non-mlp).
6. PRODUCTION VERDICT (2026-12-02, zero-env, exactly what the server executes): f-ses4 294.2 s =
   **pp 398 tok/s @117k**, tg 55.50, identity -1, margins 0.23 spec / 1.09 plain (10x the family
   delta); f-k4mid 138.9 s = **pp 432 @60k**, tg 72.47 E2.75, ALL PASS. Cumulative tonight: pp
   179 -> 398 (2.22x) with the ids contract FIXED on the shipped path. Remaining B queue: Fp4Mma
   probe (mode-2 env extension in prefill.cu + b-audit awareness it breaks chunk-vs-batch bitwise),
   bf16 wire re-price on the 3-rounds/token exchange, gdn recurrence next.

## Flash verdict 2026-12-01: PARKED for pp (net -4.6%)

Same-window A/B under absolute bands (ids-session, chunk 64, spec_depth path): ffma prefill+fill
654.2 s vs flash 684.2 s. Stage-lap share of the ffma chunked prefill: attn = 1854.7/29777 ms = 6.2%
(embed 4.8, qkv 8117.8, gdn 5862-5866, mlp 13867-13874, head 58.9) — flash's prize stage was only ever
~6% of pp; with kFlashSplits=8 partials it lands ~1.7x slower per row than the batched ffma scan on
long rows. The unit-bench "660 vs 135 GB/s" priced flash against the per-token DECODE scan, not the
batched prefill trunk — wrong baseline. Flash stays in-tree (89 unit arms green, env QWEN38_CHUNK_FLASH)
as a tool; not a serving default. The pp budget speaks: the climb lives in mlp (46.6%) + qkv (27.2%) +
gdn (19.7%) — the FP4 tile spans and e4m3-k32 probes from the ranked route, not attention. NOTE the
stage-lap attempt via model_qwen38_prefill measured ffma twice (that test path never reads
QWEN38_CHUNK_FLASH — wiring lives in chunk.cu); the decisive numbers above came from the spec_depth pair.
