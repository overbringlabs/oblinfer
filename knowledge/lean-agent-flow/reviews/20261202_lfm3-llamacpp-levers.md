---
id: R-20261202-01
date: 2026-12-02
status: standing
areas: [lfm3, serving, gpu, kernels]
question: Which llama.cpp levers can still close the LFM3-1.7B pp/tg gap?
---

# LFM3-1.7B vs llama.cpp — lever map after adversarial review

Source trees: pack `plans/20261202_lfm3-pack.md`; llama.cpp `~/build/llama.cpp` HEAD `f6d944f6d`.
Extract: 4× `turbo/Nemotron-3.5-Lightning-30B-A3B-vision-x4` (Spark-x4 aborted, 23k ctx).
Adversary: 4× grok-4.6. Parent re-derived every load-bearing row against the files.

## Scoreboard (re-derived)

| axis | engine (5060 Ti GPU0) | llama.cpp same card | gap |
|---|---:|---:|---|
| Q8 tg @~400 | 92.1 | 154.7 (tg128, n_depth=0) | 10.86 vs 6.46 ms = **4.40 ms** |
| Q8 tg @32k | 80.6 | UNKNOWN (not banked) | engine +14% vs 400 |
| Q8 pp2048 | ~tg (decode loop) | 15.1k | ~160× |
| isolated q8_gemv | 238–271 GB/s | e2e 287 GB/s at 155 tok/s | kernel 6% |

`prefill` is `for (t : ids) step(t)` (`decoder.h:34`). CUDA graph == eager, +0 tok/s.

## Llama.cpp (what it actually does)

| mechanism | fires on LFM3-1.7B Q8? | evidence |
|---|---|---|
| mmvq decode, quantize-once q8_1 | YES | `mmvq.cu:1640` then `block_q8_1` vy |
| sm_120 mmvq table | GENERIC (nwarps=4, 1 row/block) | `mmvq.cu:104-123`; GB10=1210 is DGX Spark |
| fused gate+up+SWIGLU mmvq | YES | `build_ffn` → `ggml_swiglu_split` = `GGML_OP_GLU` (`llama-graph.cpp:2219`, `ggml.c:3087`) |
| mmq prefill + fused GLU | YES, n_tokens>8 | `mmq.cu:447-448` Turing+ always mmq; fusion allows ncols>1 |
| PDL on sm_120 | YES | `common.cuh:147` arch≥Hopper; `ptxVersion>=90` |
| fattn-vec decode head 128 | YES, F16 and Q8_0 KV | `fattn.cu:721-728` (not the indexed-bias branch) |
| `try_fuse_short_conv` | NO | matcher wants ADD+SCALE; LFM3 is MUL(c)+out_proj (`lfm-base.cpp:57-63`) |
| mega-step kernel | NO | llama hit 155 without one |

Nemotron graph scout claimed SWIGLU fusion does not fire (SILU+MUL). **Wrong.** Parent re-read `ggml_swiglu_split`.

## Adversary verdicts (parent-accepted)

| lever | claim | verdict | why |
|---|---|---|---|
| copy mmq into today's decoder | beat 15.1k pp | **KILL** | mmq at T=1 is mmvq; FFN-only tiled GEMM ceilings ~400 tok/s |
| T-row prefill driver | leave decode-pp | **PURSUE if pp is the mission** | necessary; matching 15.1k still unearned (house Q8 GEMM does not exist) |
| quantize-once mmvq layout | most of 92→155 | **KILL** | isolated 271 already includes per-row quant; 87% of the gap is the 4.08 ms chain |
| fuse SwiGLU into GEMV | the rest of 92→155 | **KILL** | ~0.24 ms / ~2 tok/s; gate\|up group already shipped |
| PDL on the 315-launch step | recover isolated rate | **MEASURE-FIRST**; **KILL as 92→155 closer** | optimistic drain ~1.6 ms → ~108 tok/s, not 155 |
| per-layer mega-step | the real answer | **KILL** | llama posted 155 without it; inkling is a PDL chain, not one kernel/layer |
| q8-KV explains 155 vs 92 | leftover #3 | **KILL** | 15.07 MB KV vs 1.84 GB W at depth 400 = 25 µs vs 4.40 ms |
| q8-KV at 32k | required to beat llama | **KILL** (32k) | even the full 1.33 ms save → ~90 tok/s |
| q8-KV at 262k | serve without drowning | **MEASURE-FIRST** as fit, not a crush | 6.45 GB f32/token on 6 full layers |
| fattn-vec vs split-K | beats 92 at f32 | **KILL** as the 155 explanation | 15 MB walk cannot eat 4.4 ms; split-K is the depth-flat win |

## Kernel mix (parent count of `launch_step`)

315 launches/step: **97 GEMVs** (all the bytes) + **218 tiny** (rms/add/swiglu/conv/attn/argmax). Pack's "~250" was low.

## Next measurements (no implementation)

1. llama `GGML_CUDA_PDL=0` vs default, same Q8 GGUF, tg128 — falsifies leftover #1.
2. nsys one engine graph step @400, readback off: `sum(q8_gemv)` vs wall. If gemv≈wall, the hole is inside the kernel under L2; if wall−gemv≈4 ms, it is tails.
3. llama `--cache-type-k/v f16` vs `q8_0` same flags — prediction tg128 Δ≈0.

Do not implement PDL, mega-step, q8-KV, or mmvq-clone to answer those.
