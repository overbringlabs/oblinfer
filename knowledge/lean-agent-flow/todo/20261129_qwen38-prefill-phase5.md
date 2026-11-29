---
id: T-20261129-02
date: 2026-11-29
status: open
trigger: after the attn4 gate rows and the MMA verify brief take their turns; Phase 5 is the pp deliverable
areas: [gpu, qwen38, prefill]
question: How to take qwen38 prefill from per-token step() to past llama.cpp's 779 tok/s, honestly?
---

# qwen38 Phase 5: real batched prefill (pp parity + honest depth alpha)

## Why

- pp today: the prompt path calls `step()` per token; every prompt token re-reads its share of
  2.2 GB weights (~150 tok/s measured). llama.cpp dense-27B prefill on supra is 779 tok/s and is
  compute-bound, not bandwidth-bound (handoff plan §4, §Phase 5 line). A 3k prompt is ~20 s vs
  their ~4 s — visible to any user and the reason all depth numbers so far are fake-fill.
- tg depends on it too: every 258k claim on our side is `QWEN38_FAKE_DEPTH` with uniform-softmax
  filler dragging alpha 0.82 -> 0.58 (gap plan §1). Parity at depth is only claimable after real
  prompts land in the cache.

## House precedent (same repo, sibling pack — do not re-derive)

- qwen35moe `70d1145`: chunked ingestion at 8 rows (`BATCH_MAX`) through the existing batched
  kernels, head/readback only for requested rows; 166.9 -> 432.1 tok/s at 1024. The gate that
  failed there was a routing flip, not a defect — for DENSE qwen38 there is no router, so the
  same gate (first cache block byte-identical + strict ids) should pass outright; any flip found
  is real.
- qwen35moe `6570722` `kernels/prefill/`: `prefill_tile.cuh` (64-row output tile, 64-token M
  tile, 64-col K stage, fp32 accum, FFMA + mma-f16 over FP8/NVFP4/BF16 — dequant into a shared
  tile once per (K,N) tile) and `prefill_gemm.cu` for dense spans; the grouped-expert half is
  MoE-only and drops. M=512 measured: in_proj 39.2 TFLOP/s mma, lm_head 11.65 ms vs 296 for the
  GEMV chain.
- `kernels/attn/prefill_flash.cu` (945 lines): tensor-core flash attention over the same
  staged-f16 KV — the attention half of chunked prefill.
- Physics for dense 27B TP2: ~54 GFLOP/token total, 27 per card. One card's mma-f16 at the
  measured 39 TFLOP/s is ~715 tok/s alone; TP2 ~1.4k. Beating 779 is arithmetic, not luck; the
  fp4 block-scale mma probe (790 TFLOP/s, `todo/20261128_prefill-gemm.md`) is the later headroom.

## Steps (numbered, each gateable)

1. **P0 chunked ingest at 8 rows**: drive `step_batch`-shaped kernels over prompt spans in
   `model/decoder.cu` (qwen38), chunk 8, heads/readback per requested row; greedy ids from the
   first token of each chunk must match the per-token path exactly after P0 (no GEMM yet — the
   batched kernels already exist from Phase 4; this is the driver + position/store plumbing).
2. **P1 drafter fill**: `MtpDrafter::fill_cache_batch` port (the qwen35moe pattern: drafter
   planes filled in the same pass), so spec decode works after a real prompt; ids gate: anchor
   prompt continuation at real depth, plus `QWEN38_MTP_DEPTH` retired for 1k rows.
3. **P2 honest depth measurement**: rerun the spec ladder at 32k/128k/258k with REAL prefill;
   replaces every fake-fill alpha row; expected E 2.0 -> 2.9 at 258k (gap plan §3 row 5).
4. **P3 GEMM widths**: port the dense half of `prefill_tile.cuh`/`prefill_gemm.cu` shapes to the
   qwen38 spans (NVFP4 planes are the same encodings — the shared `kernels/quant` decode already
   matches); chunk 64 rows; parity gate vs the P0 path on real weights, then rate gate vs the
   779 bar. flash-attention port for the attention term at chunk width.
5. **P4 (optional, big)**: 512-row chunks + `kind::mxf4nvf4` — only if P3 lands under ~2x of the
   bar; not before.

## Write-set sketch (per step, for the board)

P0/P1: `native/src/arch/qwen38/model/decoder.*`, `native/src/arch/qwen38/model/prefill.*` (new),
`native/tests/model/test_qwen38_load.cpp` + a new bench row set. P3: new
`native/src/arch/qwen38/kernels/prefill/*` (copy-first from qwen35moe, extract-shared later only
with owner OK).

## Do not

- Do not port the MoE/grouped-expert half — qwen38 dense has no routing term.
- Do not relax the ids gate on the assumption of routing-like flips: dense should be exact, a
  diff is a defect to root-cause (the qwen35moe audit method — first-differing position dump —
  is the tool).
- Do not touch the decode-path graph capture while P0 lands: `decode_graph.cu` stays byte-stable
  across prefill changes (regate ids after each step).
