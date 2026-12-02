---
id: P-20261202-03
date: 2026-12-02
status: active
areas: [lfm3, serving, gpu, kernels]
question: Which llama.cpp levers can still close the LFM3-1.7B pp/tg gap, and which are cargo-cult?
---

# LFM3-1.7B speed levers vs llama.cpp

Mission: beat llama.cpp on **pp and tg** for LFM3-1.7B in oblinfer. Pack slice
closed 2026-12-02 (P-20261202-02 step 8): engine Q8 tg 92/80 vs llama 155/224 on
the same 5060 Ti. Correct, depth-flat, slower.

This plan is research-only. Write-set is knowledge files. No `native/src/arch/lfm3/**`.

## Starting facts (already in-tree)

| fact | source |
|---|---|
| Q8 ids 64/64 vs llama GPU short; 32k soft-pass | pack step 7 |
| Graph == eager bitwise; graph bought ~0 over eager | pack step 8 |
| Isolated q8_gemv 238-271 GB/s; in-chain loss is ramp/tail + ~250 kernels/step | pack step 8 |
| NVFP4 W4A16 +4.6 % PPL, ids collapse; llama NVFP4 224 is W4A4 | pack step 0 |
| Claimed leftover levers: PDL, mega-step fusion, q8-KV | pack step 8 findings |
| llama.cpp tree for this study: `~/build/llama.cpp` HEAD `f6d944f6d` | this plan |

## Steps

| # | Step | Write-set | Depends | Status |
|---|---|---|---|---|
| 1 | Mechanical extract from llama.cpp (4× turbo Nemotron-3.5-Lightning-30B-A3B-vision-x4; Spark-x4 aborted — 23k ctx) | this plan + reviews | — | DONE |
| 2 | Parent re-derives every load-bearing row against the files | reviews | 1 | DONE |
| 3 | grok-4.6 adversarial on each named lever | reviews | 2 | DONE |
| 4 | Collate + next-steps for Isaak | this plan, PROGRESS, R-20261202-01 | 3 | DONE |

## Status / findings

Collation: `reviews/20261202_lfm3-llamacpp-levers.md`. Measurements parked as T-20261202-04.

| lever | llama.cpp does | pack today | claimed delta | adversarial |
|---|---|---|---|---|
| PDL | sm_120 PDL on mmvq + ssm_conv | none in lfm3 | recover 170→271 GB/s | MEASURE-FIRST; KILL as 92→155 closer (~108 tok/s ceiling) |
| mega-step | not used; llama hit 155 without it | none | one kernel/layer | KILL |
| q8-KV | fattn-vec Q8_0/Q8_0 | f32 split-K | leftover #3 | KILL at measured row (25 µs); 262k is fit |
| quantize-once mmvq | q8_1 once then gemv | per-row quant in q8_gemv | most of 92→155 | KILL (isolated 271 already includes quant) |
| fused SwiGLU GEMV | YES (ggml_swiglu_split) | group GEMV + separate silu | the rest | KILL (~2 tok/s) |
| mmq prefill | n_tokens>8, Turing+ always | `prefill` = step loop | 13–15k pp | KILL as drop-in; T-row driver is a new slice |
| fattn vec vs split-K | VEC at decode head 128 | split-K ATTN_CHUNK=1024 | copy llama attn | KILL as 155 explanation |
| shortconv fusion | matcher does not fire on LFM3 | already fused decode | — | N/A; engine already ahead here |
