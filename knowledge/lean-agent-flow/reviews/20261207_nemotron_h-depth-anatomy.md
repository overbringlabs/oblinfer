---
id: R-20261207-03
date: 2026-12-07
status: standing
areas: [nemotron_h, serving, gpu, attention, moe]
source: nsys 2026.1.3 on supra (2x RTX 5070 Ti, 70-SM, PCIe 5.0 x8/x8, no P2P), build-nh at
  `2e60b13`; profiles `/tmp/nhprof.nsys-rep` (512-token prompt, 16 generated, mixed) and
  `/tmp/dec.nsys-rep` (1000-token prompt, 64 generated, decode-dominant); bench rows at
  256/1024/4096. Read alongside
  P-20261204-02 (lever map) and the 2026-12-05 baseline section of
  `plans/20261204_nemotron_h-pp-tg-levers.md`.
question: At serving depth, where does nemotron_h actually spend its time, how far behind llama.cpp
  is it there, and what is physically available to close it?
---

# nemotron_h at depth: the two attention kernels are the wall

## 0. Why this document exists

The 2026-12-05 baseline (1024 ctx) reads pp 162.4 / tg 82.4 against llama.cpp's 961.8 / 188.5, and
the lever map ranked MoE GEMM work (N2) as the biggest number on the board. Both of those were
true statements about **1024 context**. They are not true statements about depth, and depth is the
serving profile (`runtime-manifest.json`: 262144). This document measures depth and re-ranks.

**Host scope:** every number here is **supra** (2x RTX 5070 Ti, 70 SM, PCIe 5.0 x8/x8, 1.79 TB/s
pair aggregate). **turbo** is a different machine — 2x RTX 5060 Ti, 60 SM, 0.90 TB/s aggregate, and
Gen4 **x4 + x8** with GPU0 behind the X570 chipset (C-20261207-01) — so its floors are twice as high
in time and its affordable topology is narrower. Bars and topology are per host in P-20261207-04
§1b-§1c; no supra row is a turbo bar.

## 1. The 1024-context table hides a cliff [M]

Two decode points on the current tree at 8192 max-ctx, 24 generated, bench:

| prompt | decode tok/s | ms/token |
|---|---|---|
| 256 | 93.2 | 10.7 |
| 1024 | 82.5 | 12.1 |
| 4096 | 56.0 | 17.9 |
| 8192 | 38.9 | 25.7 |

The slope is **1.91 us per context position** and it is exactly linear across 1k/4k/8k (a second run
at 8192, 33 generated, reproduced 38.93 tok/s). The only input-dependent terms in the step are the
attention cache read and the position loop. Extrapolate to the 258048 serving depth:

    25.7 ms + 1.91 us/pos x (258048 - 8192) = 503 ms/token  ->  2.0 tok/s

llama.cpp on the same pair at 524288 context (before that, at 1024) reads:

| row | pp tok/s | tg tok/s | source |
|---|---|---|---|
| llama light 1024 spec0 | 961.8 | 188.5 | `reports/llama-light-1024-spec0.json` |
| llama light 1024 spec1 | 1126.4 | 287.5 | `reports/llama-light-1024-spec1.json` |
| llama light 524288 spec0 | 1944.0 | **48.0** | `reports/llama-light-524288-spec0.json` |

llama.cpp *gains* decode efficiency with depth and only loses ~4x from 1k to 524k. So at depth the
honest gap is **~24x on decode and unbounded on prefill**, not the 2.3x the 1024 table suggests.
(The 524288 row is a different context; P-20261207-04 task T0 measures both engines at 258048 to
replace this extrapolation with a row.)

## 2. Both attention kernels are the same naive structure [M]

`kernels/attn/decode_attn.cu` before `aa0c1a3` and `kernels/attn/prefill_attn.cu` today:

- decode: **one block per head**, all 128 threads, the position loop serial on the block's
  single timeline, with a `__syncthreads()` for the q.k reduction *per position* and seven more for
  the tree reduction. 8k barriers per head per layer at 1k context. Measured 957 us a launch.
- prefill: **one block per (query row, head)**, same loop, same barriers, `count = prior + row + 1`
  positions, grid `(heads, n)`. Measured 20.0 ms a launch at n=1000; at 8192 the bench's 3-chunk
  split gives 444 ms per launch over ~2731 rows, i.e. the expected `rows x prior` growth (2.7x rows
  x 4.1x mean prior = 11x, measured 22x — the per-position barrier cost rises with the block count
  too). At 258048 rows a single launch would carry ~1.1e12 position-steps per layer (n^2/2 x 32 heads).

Neither kernel reuses a staged K/V row across anything, and neither tiles the KV range across
blocks. The consequence is not "slower than optimal", it is *barrier-bound by a factor of hundreds*:

| quantity | value |
|---|---|
| prefill attention traffic at n=1000, one layer | 1000 rows x 32 heads x 500 avg pos x 256 B (K+V, fp8) = **4.1 GB** |
| same at 896 GB/s | **4.6 ms** |
| measured | **20.0 ms** |
| ratio to its own traffic floor | **4.3x** |
| traffic a query-tiled kernel needs for the same chunk | 8 tiles x 500 pos x 2 kv-heads x 128 dims x 2 (K,V) x 1 B = **2 MB**, i.e. `BR x 16` = **2000x less** |

So the kernel is simultaneously barrier-bound (4.3x over its own traffic) *and* reading GQA-shared
data 16 times over. Once tiled, the chunk is pure math: 1000 x 32 x 500 x 128 x 2 = 4.1 GFLOP per
layer, which is 0.5 ms on FFMA at the pair's measured 7.8 TFMA/s and 0.04 ms on tensor cores. A tiled
kernel should therefore land **~0.5 ms per layer at n=1000 against today's 20 ms**.

`aa0c1a3` (warp-striped decode) removed the barriers from the decode kernel and bought +30% (63.3 ->
82.5 tok/s at 1024) — but it still uses one block per head, so its cost still grows linearly with
259k positions serially per block. **The decode fix was a constant-factor win; depth needs
split-K (many blocks per head, one log-sum-exp combine).**

## 3. Where the rest of a decode token goes [M]

nsys kernel summary at 1000 ctx, 64 generated, both cards summed, 6.89 s of GPU kernel time. Instance
counts decompose exactly onto the model, which is how the per-token budget below is attributed:

| kernel | instances | share | per decode token |
|---|---|---|---|
| `nvfp4_gemv` (MoE experts, shared expert, lm_head) | 342,350 | 53.8% | 323 launches |
| `fp8_gemv` (mamba in/out projections) | 48,898 | 21.5% | 46 launches |
| `scan_kernel` (selective SSM) | 24,449 | 7.1% | 23 |
| `decode_kernel` (attention, pre-`aa0c1a3`) | 384 | 5.3% | 6, 957 us each |
| `gemv_bf16` (attention q/k/v) | 25,512 | 2.6% | 18 |
| `rms_norm` + `norm_kernel` + `conv_kernel` | 55,340 / 24,449 / 24,449 | 3.1% | ~101 |
| `topk_kernel` + `gate_scores_kernel` (router) | 1,495 / 1,495 | 2.0% | 46 |
| `axpy` + `relu2` (expert combination) | 171,143 each | 2.9% | 276 |
| `prefill_kernel` / `embedding_row` | 6 / 1,063 | — | — |

Instance arithmetic checks against the model: `axpy`/`relu2` = 23 layers x (6 routed + 1 shared) x
(1000 + 64) tokens = 171,304 predicted vs 171,143 measured; `fp8_gemv` = 23 x 2 x 1064 = 48,944 vs
48,898; `topk` = 23 x 65 batched calls = 1,495 vs 1,495. So:

**A decode token is ~850 kernel launches.** At 12.1 ms/token with ~7 ms of kernel time, roughly
**5 ms of the token is launch and host gap**, plus 23 `cudaStreamSynchronize` calls in `moe_step`
(one per MoE layer, to read the 6 routed ids) and one 993 KB logits D2H + full sync per token in
`step()` (`VOCAB = 248320` floats, `decoder.cu:561-564`) even though greedy sampling needs only the
argmax.

That is the shallow-context problem, and it is *not* a bandwidth problem: the weights a token must
read are 1.05 GB, which at 1.79 TB/s both cards costs **0.59 ms**. We are 20x off the floor.

## 3b. A mid-depth prefill is GEMM-bound, and that flips direction at ~40k rows [M]

Same profile, 8192-token prompt, 1 generated (prefill only: 141.9 tok/s, 57.7 s wall, 55.9 s of GPU
kernel time):

| kernel | share | time |
|---|---|---|
| `nvfp4_gemv` (MoE experts, shared, lm_head) | **50.6%** | 28.31 s |
| `fp8_gemv` (mamba projections) | **20.3%** | 11.33 s |
| `prefill_kernel` (attention) | **14.3%** | 7.99 s (18 launches = 3 chunks x 6 layers, 444 ms each) |
| `scan_kernel` | 6.3% | 3.50 s |
| `rms_norm` / `gemv_bf16` / `axpy` / `relu2` | 7.7% | 4.29 s |

So at 8192 rows the two GEMM families are **71%** and attention is 14%. Both scale differently:
attention is `n^2`, the projections `n`. Attention equals the GEMMs at `n = 8192 x 39.6/8.0` =
**~40k rows**, and above that it wins by the ratio of `n`. For the 258048 serving prompt that is
7.99 s x 30.5^2 = 7400 s of FFMA attention against 1210 s of GEMM — which is exactly why B3
(tensor cores) is the item that makes depth prefill "far surpass", while C1/C2 is what pays off for
every prompt shorter than ~40k and is measured here rather than argued.

## 4. What is physically available at 258048 [D]

Decode. Per token: weights 1.05 GB + KV 6 layers x 258048 x 2 kv-heads x 128 B = 396 MB, total
1.45 GB over 1.79 TB/s = **0.81 ms -> ~1200 tok/s**. Interpretation: a correctly tiled engine cannot
be slower than ~1200 tok/s at depth on this pair; llama.cpp is at 48. Even at 30% of the floor we are
at 360 tok/s, **7.5x llama**.

Prefill. Two costs, both tensor-core:
- attention: causal sum is n^2/2 x 32 heads x 128 dims x 2 FLOP x 6 layers = **1.5 PFLOP** for 258048
  rows. At BF16 MMA (~100 TFLOP/s both cards) -> 15 s; on FP8 MMA (~200 TFLOP/s) -> 7.5 s.
  Energy check: the same work on FFMA at qwen35moe's measured 3.9 TFMA/s/card is 192 s, which is why
  an FFMA flash kernel alone reaches llama parity and no further.
- MoE + mamba projections: ~3B active parameters x 258048 rows x 2 = **1.5 PFLOP**, same order. On
  NVFP4 tensor cores (the format already in the checkpoint) at 20-30% MFU -> 10-20 s.
So a tensor-core prefill is **~25-40 s for 258048 rows (~6000-10000 tok/s)** against llama's ~1900 at
that depth. Derated hard for the wire, the mamba scan and the router, **2-4x llama pp is the honest
target**, not parity.

## 5. The in-tree kernels this should be built from [M]

Every piece exists somewhere in `native/src/arch/`, which changes the plan from "write a flash
attention" to "retarget a measured one":

| need | closest in-tree implementation | geometry gap to nemotron_h |
|---|---|---|
| prefill attention, MMA | `inkling/kernels/prefill/attention.cu` (BF16 `m16n8k16`, k-tile 64, double-buffered smem, 128-dim) | inkling is 24 heads / 8 kv (GQA 3) **and carries a relative-position bias** (`kRel = 16`); nemotron is 32 / 2 (GQA 16) with no rope and no bias. Bias path is deletable, GQA 16 is wider reuse. |
| prefill attention, FFMA | `qwen35moe|qwen38/kernels/attn/prefill_flash.cu` (query-tile, K/V staged, split-K, combine kernel) | 256-dim head (two 128 chunks); retarget to 128 is a lane-mapping change, and their own doc measures 3.9 TFMA/s — instruction-bound, so parity-only at depth |
| split-K decode + combine | `qwen35moe/kernels/attn/decode_attn.cu` (1121 lines) + `kv_bands.cu`; both packs already run a `prefill_attention_combine` | per-block scale KV (q8_0/q4_0) vs our per-tensor fp8 scale; ours is simpler |
| NVFP4 tensor-core GEMM | `qwen38/kernels/prefill/prefill_gemm.cu` `fast_nvfp4_tc_kernel` — `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`, i.e. the *same* ue4m3-per-16 block scales our experts carry; also `fast_fp8_qmma_kernel` for mamba | qwen38's is a dense-M GEMM; ours needs grouped-by-expert. **Constraint check: porting this file collides with "do not port qwen38's A-resident tile rewrite" — see the open question in P-20261207-04.** |
| MoE prefill, NVFP4 | `inkling/kernels/prefill/moe.cu` + `wgemm.cu` native `mxf4nvf4` path | inkling is 128 experts top-8 inter 1152; nemotron 128 top-6 inter 1856 + shared 3712. Closer than qwen38, and not on any forbidden list |
| CUDA graphs | `qwen35moe/model/decode_graph.cu` | none — but nemotron's `moe_step` host sync must go first |

## 6. Speculative decoding is serial by construction [M]

`model/spec_round.h` verifies draft `i` only if draft `i-1` matched, so an 8-wide round costs up to 8
full single-token trunk steps (each with its own lm_head and D2H). llama.cpp at 1024 turns the same
drafting into **1.53x** decode (188.5 -> 287.5 tok/s); we turn it into **-12%** (82.4 -> 72.3). The
only way spec becomes a multiplier is a batched verify: one chunked forward over the block plus
per-row logits, which is the grouped-MoE work of C plus a per-row head. **N8 stays blocked on N2.**

## 7. Re-ranking (this supersedes the ordering in P-20261204-02 §4)

| rank | lever | why it moved |
|---|---|---|
| 1 | flash prefill attention (MMA) | prefill at depth is unbounded today; llama 1944 pp at 524k |
| 2 | split-K flash decode | the depth slope is 100% attention; without it 250k decode is ~2 tok/s |
| 3 | MoE/mamba batched projections + grouped expert GEMM (N2) | the pp lever for every prompt under ~40k rows (§3b), and 46% of decode kernel time; it cannot help at 250k depth |
| 4 | device-side dispatch + CUDA graphs | ~5 ms of a 12.1 ms token at 1k is launch/host gap |
| 5 | batched spec verify | needs 3; then spec flips from -12% to a llama-like 1.5x |
| 6 | both-cards-busy prefill (B6) and EP at decode (B7) | not kernels at all — topology. A span cut runs one card per layer, so pp is capped at 50% of the pair and depth tg at 1.17 ms instead of 0.81; llama cannot leave the span cut, which is the one place we can. Priced per host by B0, and turbo's x4 says no. |

The two items the map called "not to port" stay not-to-port (qwen38's A-resident tile residency,
inkling's hop-byte compaction). Retargeting *attention* and *MoE prefill* kernels is a different
thing and is what this ranking is built on. Ranks 1-5 are supra numbers; the host scope note in §0
applies to every row.
