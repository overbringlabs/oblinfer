---
id: R-20261204-02
date: 2026-12-04
status: filed
areas: [qwen35moe, serving, gpu, perf]
question: After the ludicrous wave + serving cutover, where does the remaining pp and tg headroom live in the qwen35moe pack?
---

# qwen35moe pp/tg headroom — read-only investigation

Method: source reads of `native/src/arch/qwen35moe/**` plus the ledger. **Nothing was built, run, or
measured for this document. No GPU was touched** — both hosts' cards were occupied by live serving
processes for the whole investigation. Every number is tagged `[M]` measured-and-recorded in the ledger
or in a code comment, `[D]` derived here from recorded numbers plus the `model_data.h` constants, or
`[S]` stale (recorded before a landed change; must be re-measured before use).

Five read-only scouts ran in parallel; **three returned load-bearing errors and are corrected in §6/§7
rather than quoted.** Their useful residue is folded in and attributed. Every claim below that matters
was re-derived from source by the parent.

Anchor state: `888bb7b`, supra 2× RTX 5070 Ti (70 SM, 896 GB/s, PCIe 5.0 x8/x8, no P2P), turbo 2× RTX
5060 Ti (36 SM). Shipped zero-flag config: `tp-megatron`, trunk KV Q8_0 (auto-degrade Q4_0),
`kPrefillChunk=512`, `PREFILL_FP8MMA` on, `PREFILL_FP4` on, `ATTN_V2` on, dual-card Megatron graphs.

Baselines `[M]`: pp 7,369 @4096 / 7,087 @32768 / 4,199 @258048. raw tg 249.1 @32k (4.01 ms) and
168.7 @258k (5.93 ms) from wave 3, with a second family at 192.14 @32k (5.20 ms) and 140.53 @258k
(7.12 ms) post-flip — see C3, they are not one series. spec tg 399.6 @32k (k=6), 255.3 @258k (k=5).
llama.cpp bar @251k `[M]`: pp plain 4,039 / spec-loaded 3,131; tg code spec 130.8 / prose spec 89.9.
**Both bars are already cleared.** This is a headroom document, not a catch-up document.

## 0. MEASURED (2026-12-04, supra, clean `git archive HEAD` tree) — §2 is FALSIFIED, read this first

§2 below was written from static analysis and **predicted +17-22% raw tg @258k. The sweep returned
−4.6%.** It is kept unedited as the audit trail, with the mechanism of the failure. Everything in this
section supersedes it.

Substrate: `/home/tisaak/work/ob-headroom` = `git archive HEAD` (`d697ac7`), built
`-DOBLINFER_ARCH_PACK=qwen35moe -DOBLINFER_BUILD_TESTS=ON`, CUDA 13.3.73, sm_120a. Harness:
`model_qwen35moe_bench` with `QWEN35MOE_FAKE_DEPTH` (decode at depth against a zeroed cache — KV read
cost is identical, no 61 s prefill), `MAXPOS=262144`, `GEN=128`. Logs `supra:/home/tisaak/keep/headroom-attn-mma/`.
Each run took the flock separately via `/tmp/gpu-run.sh`. Confirmed from the logs: trunk K/V = q8_0,
**KV-head split, 1426 MB per card, 8 heads each, 35 columns**, `megatron dual-card graph captured
(30+30 pos-patched nodes)` — so the graph was engaged and every arm is comparable.

| arm @258048 | tok/s | ms/tok | vs base |
|---|---|---|---|
| **base FFMA@35 (shipped)** | **165.20** | **6.05** | — |
| MMA@35 | 165.59 | 6.04 | +0.2% |
| MMA@48 | 143.07 | 6.99 | **−13.4%** |
| MMA@64 | 157.59 | 6.35 | −4.6% |
| FFMA@64 | 157.53 | 6.35 | −4.6% |
| base + K4V4 (755 MB/card) | 166.99 | 5.99 | +1.1% |

| arm @32768 | tok/s | ms/tok | vs base |
|---|---|---|---|
| **base FFMA@35 (shipped)** | **242.06** | **4.13** | — |
| MMA@35 | 241.30 | 4.14 | −0.3% |
| MMA@64 | 234.39 | 4.27 | −3.2% |

**Kill 1 — trunk MMA decode attention: no gain, any column count.** `MMA@64` (157.59) and `FFMA@64`
(157.53) are identical to 0.04%; `MMA@35` = base to 0.2%. At n=1 the impl does not matter. Mechanism:
`row8_f16` (`attn_mma.cuh:62-79`) shows both impls pay the same per-position KV dequant — Q8_0 is
8× `int8→float` + 8× scale-multiply + 4× `__floats2half2_rn` ≈ **3 ALU ops per byte** — and MMA changes
only the *dot product* downstream of it. The bottleneck is the read/dequant pipeline, which MMA leaves
untouched. My §2 model inferred a 1.84× per-block MMA advantage by inverting the recorded 0.92×; that
inference was **circular** — it assumed the deficit was purely block count, which is the thing under test.
The drafter *does* gain from `kAttnMma` (1.403→0.863 ms) because it runs all 16 query heads on one card
and fills the m16 tile; the trunk under a KV-head split has only 8 heads per card, so its A-fragment is
half-empty. **Structural, not tunable.**

**Kill 2 — raising the column count above 35: actively harmful.** 48 columns is −13.4%, 64 is −4.6%, for
both impls. The shipped `sm_count_/(split_plan?2:4)` = 35 (`decoder.cu:6328`) is **already optimal**; the
verify path's `min(kMaxSplits, sm_count)` = 64 (`decoder.cu:9516`) is right for *verify* because NT=2 packs
`n` rows per block, and wrong to transplant to n=1. §2's core premise — that the n=1 path was left behind by
an oversight — is **false**; the two sites differ because their block shapes genuinely differ.

**Kill 3 — Q4_0 trunk KV as a speed lever: +1.1% for half the bytes.** 1426→755 MB/card bought 0.06 ms.
Mechanism: Q4_0's `row8_f16` branch does 8 nibble extracts + 8 int→float + 8 subtracts + 8 mults + 8
converts per **4** bytes ≈ **10 ALU ops/byte** vs Q8_0's 3 — so halving the bytes halves the effective
rate (≈648 → ≈353 GB/s) and the two cancel. Confirms §1's K2 receipt (K8V4 = 1.2%) with a mechanism.

### The corrected decode model (fits both depths exactly)

Two parameters, from the 32k/258k pair: **depth-independent floor 3.85 ms/token** + **KV read at
~648 GB/s effective (72% of the 896 GB/s spec)**.

| | KV read/card | KV term @648 GB/s | floor | total | measured |
|---|---|---|---|---|---|
| 32768 | 181 MB | 0.28 ms | 3.85 | 4.13 | **4.13** ✓ |
| 258048 | 1426 MB | 2.20 ms | 3.85 | 6.05 | **6.05** ✓ |

So the real split at 258k is **64% floor / 36% attention**, and at 32k it is **93% floor**. §1's
"attention = 2.607 ms = 44%" was wrong — it multiplied a recorded per-layer *whole-pass* figure by 10
without checking it against the depth delta. **The prize is the 3.85 ms floor, and it is depth-flat**, so
it is worth most exactly where serving lives (32k), not at 258k.

Of that floor, weight traffic is ~1.05 GB/card ≈ **1.35 ms** `[D]`, leaving **~2.5 ms** in the 80 fused
ring rounds (one PCIe fence + one flag poll each) and the **624-node** per-card launch chain — the §4
fusion lever, now ranked #1 and still the only one with no numerics cost.

### C3 resolved

The clean-HEAD baseline is **165.20 @258k / 242.06 @32k**, within 2-3% of wave 3's recorded
168.7 / 249.1. **There is no post-default-flip tg regression** — the 140.53 (7.12 ms) / 192.14 (5.20 ms)
family is a different harness, not a slower build. Any lever must be quoted against 6.05 / 4.13 ms.

### Sweep cost

9 configurations, 177 s total, zero code changes. `FAKE_DEPTH` is the right instrument for decode-at-depth
work and should be the standing harness for it.

## 0b. MEASURED — the decode step attributed (ablation, 10 runs, 279 s)

`QWEN35MOE_SKIP_ATTN` / `SKIP_MOE` / `TP_NOCOLL` are existing knobs (`decoder.cu:2135`, `:8120-8121`).
`TP_NOCOLL=1` drops the cross-card ring entirely and substitutes a local `axpy`+`rms_norm`, so
`base − nocoll` slightly *understates* the wire. Logs `supra:/home/tisaak/keep/headroom-attrib/`.

| arm | @32768 ms | @258048 ms |
|---|---|---|
| base | 4.39 | 6.33 |
| `TP_NOCOLL=1` | 3.96 | 5.97 |
| `SKIP_ATTN=1` | 3.85 | 3.96 |
| `SKIP_MOE=1` | 3.22 | 5.25 |
| `TP_NOCOLL=1 SKIP_ATTN=1` | 3.23 | 3.26 |

**The budget, by subtraction:**

| term | @32k | share | @258k | share | depth |
|---|---|---|---|---|---|
| attention (KV read) | 0.54 ms | 12% | **2.37 ms** | 37% | scales |
| MoE (router + routed + shared) | **1.17 ms** | 27% | **1.08 ms** | 17% | flat ✓ |
| wire (80 ring rounds) | 0.43 ms | 10% | 0.36 ms | 6% | flat ✓ |
| dense GEMV + GDN + norms + lm_head + dispatch | **2.25 ms** | **51%** | **2.52 ms** | **40%** | flat ✓ |
| **total** | 4.39 | | 6.33 | | |

Cross-checks that make this trustworthy: MoE, wire and the residual bucket are each depth-independent to
within 8%, exactly as they must be; only attention scales. `TP_NOCOLL+SKIP_ATTN` lands at **3.23 ms @32k and
3.26 ms @258k** — the same number at both depths, which is the depth-flat floor with attention and wire
removed, measured twice independently.

**Attention effective bandwidth:** 1426 MB/card ÷ (2.37 − 0.2 fixed) ms = **657 GB/s = 73% of the 896 GB/s
spec.** It is close to the DRAM roofline. That is *why* every math-path change failed: MMA changes the dot
product, Q4_0 trades bytes for ALU, and more columns adds combine work — none of them moves a read that is
already at 73% of peak.

**Wire is 5 µs/round, not 22.** 0.36-0.43 ms ÷ 80 rounds. For comparison `D-20261203-02` records qwen38's
`bench_exchange` at 22.3 µs standalone and ~10 µs in-graph — but qwen38's `HIDDEN` is 5120 vs 2048 here, and
qwen35moe's round is fused with residual+RMSNorm. **Round-count reduction is therefore NOT a qwen35moe
lever**: 80 is the Megatron minimum (2/layer) and the whole term is 6-10% of the step. My §0 speculation of
1.78 ms was 4× too high; measuring cost 10 runs.

**Noise floor: ±5%.** base @32k measured 4.13 and 4.39 ms across two sweeps; @258k 6.05 and 6.33. Single
`GEN=128` runs cannot resolve differences below ~5%. Every kill above is "no change" or ≥13% negative, so
they hold; any future lever claiming <5% needs repeats.

## 0c. Corrected lever ranking (measured, not modelled)

| # | lever | target | measured size | est. gain | cost | gate |
|---|---|---|---|---|---|---|
| **1** | **Fuse the dense/GDN/dispatch chain** (§4) | 2.25-2.52 ms bucket, **40-51% of the step, depth-flat** | ~1.5 ms of it is overhead beyond dense+head bandwidth (~0.94 ms `[D]`) | +10-20% tg at **all** depths | M | **none** — concatenation and elementwise fusion preserve reduction order |
| **2** | **NVFP4 KV with hardware `cvt.rn.f16x2.e2m1x2`** | attention 2.37 ms @258k | 1426→713 MB/card at the *same* ALU cost, unlike Q4_0's software unpack | +20% @258k, +4% @32k | M | quality gate — 4-bit KV is aggressive |
| **3** | **MoE decode GEMV efficiency** | 1.08-1.17 ms at ~308 GB/s (360 MB/card/token `[D]`) | 40% of achievable; scattered 8-expert gathers | +8-10% tg, depth-flat | M | none if reduction order is kept |
| — | ~~MMA trunk attention~~ | — | **KILLED**: MMA@64 ≡ FFMA@64 to 0.04% | — | — | — |
| — | ~~raise column count~~ | — | **KILLED**: 48 → −13.4%, 64 → −4.6%; shipped 35 is optimal | — | — | — |
| — | ~~Q4_0 trunk KV~~ | — | **KILLED**: +1.1% for half the bytes; 327 GB/s, ALU-bound | — | — | — |
| — | ~~cut wire rounds~~ | — | **KILLED**: already 5 µs/round, 6-10% of the step, 80 is the minimum | — | — | — |

**Lever 2 is a cross-pack transfer, and the code already exists.** inkling ships both directions of the
hardware convert: `cvt.rn.f16x2.e2m1x2` for reads (`inkling/kernels/moe/moe.cu:172-175`,
`prefill/common.cuh:77-83`, `wgemm.cu:236`) and `cvt.rn.satfinite.e2m1x2.f32` for writes
(`wgemm.cu:298-300,354`). qwen35moe's `KvType` is `{Bf16, Q8_0, Q4_0}` (`decode_attn.h:38`) — the work is a
fourth enum member plus a `row8_f16` branch, not a new kernel technique. This is the one lever that attacks
attention by removing bytes **without** adding ALU, which is precisely what Q4_0 failed to do.

## 0d. MEASURED — wave 1 shipped and measured: +1.1%, and three of my derived numbers were wrong

Implemented 2026-12-04 from §0c lever 1, as two additive kernel changes plus the `decoder.cu` wiring:
`fp8_gemv_group` (`kernels/batch/batch_gemv.{cu,h}`, one launch for up to 4 FP8 projections sharing an
activation) and `qk_norm_rope_gated` (`kernels/attn/rope_norm.{cu,h}`, `split_q_gate` folded into the
norm+rope). Applied in `meg_enqueue_card` only: attention layers 5 launches → 2, GDN layers 2 → 1.
**60 of 624 launches per card per token removed.** Wiring falls back to `tp_gemv_local` per entry when any
tensor is NVFP4, fails the `rows % 8 / cols % 256` gate, or has a differing `span_cols`.

| depth | baseline (median of 3) | fusion (median of 3) | gain | spread |
|---|---|---|---|---|
| 32768 | 242.81 tok/s (4.119 ms) | **245.61 tok/s (4.070 ms)** | **+1.15%** | 0.3% |
| 258048 | 165.97 tok/s (6.026 ms) | **167.30 tok/s (5.980 ms)** | **+0.80%** | 0.0% |

`GEN=512`, `FAKE_DEPTH`, 3 repeats per arm, per-run `flock`. **Bitwise-clean**: `model_qwen35moe_decoder`
`ALL PASS`, `PASS determinism`, generated ids `1879 314 3377 13 271 71093 3237 198` — byte-identical to the
recorded anchor. Kernel gates `kernels_qwen35moe_gemv_group` ALL PASS (140 checks), `kernels_qwen35moe_rope_gated`
ALL PASS (101), `kernels_qwen35moe_rope_norm` ALL PASS (regression). `kernels_qwen35moe_batch` returns an
identical 211 FAIL / 793 PASS with and without the fusion — pre-existing, see `todo/20261204_qwen35moe-batch-attn-mma-oracle-red.md`.

**Keep it** — it is free (no numerics cost, no gate re-anchor) and depth-flat. But it is an order of
magnitude below the +7-9% projected in §0c, and the reason matters more than the number:

### Three derived predictions falsified by measurement in one session

| claim | derived | measured | error |
|---|---|---|---|
| §2 trunk MMA attention | +17-22% @258k | **−4.6%** | inverted a single recorded ratio to infer the mechanism under test |
| §0c small-kernel dispatch | 1.5-2 µs/node → 1.0-1.5 ms of the bucket | **0.9 µs/node** (54 µs ÷ 60 launches) → ~0.56 ms total | ~2× high |
| MoE occupancy-starved grid | `k_proj`-style starvation | grids are 256 (`TOP_K × 32`) and 512 blocks — **not starved** | hypothesis wrong, untested |

Consequence for §0c's ranking: with dispatch at only ~0.56 ms of the 2.25-2.52 ms bucket, **further launch
fusion has a low ceiling** (~0.9 µs each; the remaining ~80 fusable launches are worth ~0.07 ms ≈ +1.7%).
The bucket is dominated by real GEMV/GDN work whose efficiency I have now failed to predict three times
from static reasoning. The MoE bucket moves ~360 MB/card/token yet costs 1.08-1.17 ms (~327 GB/s of 896),
and its grids are not the reason.

**Recommendation: stop deriving, profile.** An `nsys` run over the captured decode graph (`--cuda-graph-trace=node`,
noting the inkling finding that it can break graph upload) would replace the 2.25 ms "remainder" with a real
per-kernel distribution. `ncu` is permission-blocked on these hosts (`ERR_NVGPUCTRPERM`, recorded in the
lfm3 claim block), so nsys timings are the available instrument. Rank nothing further in this bucket until
that exists. See `lessons_learned/20261204_ablate-before-extrapolating.md`.

### Also found while gating (not caused by this work)

1. **`rope_delta` was dropped on every megatron graph replay.** `meg_graph_run` and `meg_batch_graph_run`
   patched raw `pos` into all position-bearing nodes, ignoring `node.is_rope`, while `patch_positions`
   (`decode_graph.cu:265`) — used by the EP/layer paths — does it correctly and its callers thread
   `rope_delta_` through (`decoder.cu:6929`, `:6391`). `tp-megatron` is the shipped default, so this was the
   production path; text-only is unaffected (`rope_delta_ == 0`), and any image/video decode would take its
   rotary angle at the raw KV slot. Landed in `8850f5a`, invisible to every text gate. **Fixed** in both
   functions as part of this wave, since the fusion adds a second rope node to the same path.
2. **`kernels_qwen35moe_batch` has been red at HEAD since `43583af`** — 211 FP64-oracle failures, all
   `batch_attention n=2..8`, all gone with `QWEN35MOE_BATCH_ATTN_FFMA=1`. The tensor-core verify path is
   default-on for exactly those widths (`batch_attn.cu:961`) and the oracle bound was never split by impl the
   way `attn_mma.cuh:10-13` says the decode path's was. Recorded 0 FAIL / 1003 checks on 2026-12-02
   (`reviews/20261201_qwen35moe-lever-exec-gates.md:26`). → `todo/20261204_qwen35moe-batch-attn-mma-oracle-red.md`.
3. **`qk_norm_rope_cpu` ignores `args.q_heads`/`args.kv_heads`**, looping over the `NORM_HEADS`/`NORM_KV_HEADS`
   constants instead — it would overrun on the per-card 8/1 shape. Pre-existing, latent (the current test
   only exercises 16/2), left untouched; the new `qk_norm_rope_gated_cpu` drives its loops from `args`.

## 0e. MEASURED — nsys per-kernel attribution (this supersedes every derived budget above)

`nsys profile --cuda-graph-trace=node` **works with the dual-card graphs on** (supra, Nsight Systems
2026.1.3, CUDA 13.3.73) — the inkling finding that node tracing breaks graph upload did **not** reproduce
here; the graph captured normally (`splits=35 pos=32769, 30+30 pos-patched nodes`). `GEN=64`,
`FAKE_DEPTH=32768`, `MAXPOS=262144`. Reports `supra:/tmp/nsys-A.{nsys-rep,sqlite}`.

Total kernel time 494.7 ms over 63 tokens × 2 cards = **3.926 ms/token/card** against an unprofiled wall of
4.070 ms → **96.5% GPU-busy**. There is almost no gap to reclaim; the step is kernel time.

| bucket | ms/tok/card | share | bytes/tok/card | achieved | % of 896 GB/s |
|---|---|---|---|---|---|
| **MoE** (routed gate/up + down, shared, router) | **1.133** | **28.9%** | ~360 MB | **318 GB/s** | **35%** |
| Dense projections (grouped + o/out_proj) | 0.917 | 23.4% | ~640 MB | 698 GB/s | **78%** |
| Ring / allreduce (80 rounds) | 0.739 | 18.8% | 0.64 MB | n/a — latency | 9.07 µs/round, min 8.06 |
| GDN recurrent + conv + norms | 0.497 | 12.7% | ~120 MB (state r+w ×2) | **305 GB/s** | **34%** |
| Attention (split + combine + store + rope + gate) | 0.437 | 11.1% | ~181 MB @32k | 414 GB/s | 46% |
| Head / misc (lm_head, argmax, embedding) | 0.204 | 5.2% | ~143 MB | — | — |
| **total** | **3.926** | 100% | | | |

Largest single kernels: `exchange_sum_add_rmsnorm` 0.726 ms (18.5%, 80 inst), `fp8_gemv_group<1>` 0.659 ms
(16.8%, 40 inst @ 16.48 µs), `gdn_step_16_kernel` 0.394 ms (10.0%, 30 inst @ 12.91 µs),
`split_gate_up_kernel` 0.375 ms (9.6%), `decode_split_kernel` 0.346 ms (8.8%, 10 inst @ 34.10 µs).

### Fusion is exhausted

**Every remaining small elementwise kernel in the step totals 0.141 ms = 3.6%.** `output_gate` 0.70 µs,
`kv_store_q8` 0.74, `gated_norm` 0.98, `conv_silu` 1.01, `norm_rope_gated` 1.21, `meg_gdn_ab_gates` 1.40,
`axpy` 0.60, `silu_mul_batch` 0.74. Wave 1 already took the two largest groups of them. Eliminating *all*
of the rest — including the `output_gate`/`gated_norm` folds §0c still listed as survivors — is worth at
most 3.6%, and realistically under 2% once the fused kernels still have to do the work. **Close this
direction.** The §0c estimate of "~1.5 ms of dispatch overhead" was wrong by more than 10×: dispatch is not
a separate cost at 96.5% GPU-busy, it is inside these kernel times.

Also measured: **graphs are worth 15.7%** — arm B (`QWEN35MOE_GRAPH=0`, which falls back to the non-fused
eager megatron path) ran 5.22 ms/token vs 4.51 ms under the same profiler.

### The real levers, re-ranked from measurement

| # | target | now | ceiling | prize | why it is slow |
|---|---|---|---|---|---|
| **1** | **`meg_shared_gate_up_kernel`** | 0.216 ms @ **109 GB/s** | ~500 GB/s | **+4.2%** | launched at **65 blocks** — a tenth of a 70-SM card. Grid is `<<<65,128>>>` in `meg_enqueue_card`. Pure occupancy |
| **2** | **`router_select_kernel`** | 0.089 ms for a top-8-of-256 | ~0 | **+2.2%** | 2.20 µs to select 8 of 256 floats (1 KB). Pure latency; fold into `router_logits_kernel`, which already has the logits in registers |
| **3** | **`gdn_step_16_kernel`** | 0.394 ms @ **305 GB/s** | ~700 GB/s | **+5.4%** | `dim3(16,4)` = 64 blocks × **32 threads** = 2048 threads/card; memory-level parallelism is the limit, not bytes. **Shared code** (`native/src/kernels/gdn/gdn.cu`), so it needs cross-pack care |
| **4** | `split_gate_up` / `split_down` | 0.620 ms @ 511/392 GB/s | ~700 GB/s | **+3-4%** | NVFP4 dequant through a 256-entry shared LUT, `kExpertThreads = 128` |
| — | dense projections | 0.917 ms @ **698 GB/s (78%)** | — | **none** | at the roofline. **Do not touch** |
| — | ring rounds | 0.739 ms, min 8.06 µs/round | — | small | 80 is the Megatron minimum and the handshake floor is PCIe, not payload (flat in size). Removing the wire entirely is only worth 0.43 ms (§0b) and is not available in TP |

Levers 1+2 are **pack-local, cheap, and bitwise-safe** (grid widening that only partitions rows, and folding
a select into the kernel that produced the logits). Together ~**+6.4%**, roughly 6× wave 1, for less work.
Lever 3 is the biggest single item but lives in shared code.

**Method note:** every ranking in §0c was derived; this one is measured, and it inverts the order. The
bucket I called "dense GEMV + GDN + norms + lm_head + **dispatch**" (2.25-2.52 ms) was really
dense 0.917 + GDN 0.497 + head 0.204 + small elementwise 0.141 ≈ 1.76 ms, with the difference being
attribution error in the ablation (SKIP_ATTN also removes the qkv projections, which live in the dense
bucket). Ablation localises a bucket; only a profiler splits it.

## 0f. MEASURED — where the 1.37 GB/card of placement excess goes (answered)

`QWEN35MOE_PLAN_ACCOUNT=1` (added this session, `uploader.cpp`) reports file bytes vs placed bytes per
tensor class. `placed` sums both spans exactly as `placed_bytes` does, so a `Replicated` tensor is charged
twice against one set of file bytes. Run on supra at `MAXPOS=262144`, text-only load:

| class | tensors | file GB | placed GB | ratio | axes |
|---|---|---|---|---|---|
| routed-expert | 122,882 | 19.730 | 21.341 | **1.082** | repl=61442 input=20480 output=40960 |
| shared-expert | 524 | 0.077 | 0.084 | 1.084 | repl=284 input=80 output=160 |
| lm_head | 4 | 0.286 | 0.286 | **1.000** | repl=2 output=2 |
| **embedding** | 1 | 1.017 | **2.034** | **2.000** | repl=1 |
| norm | 138 | 0.000 | 0.001 | 2.000 | repl=138 |
| dense/other | 586 | 1.403 | 1.518 | 1.081 | repl=306 input=40 output=180 outhead=60 |
| **TOTAL** | 124,135 | **22.514** | **25.264** | **1.122** | per card 12.632 GB, excess **2.749 GB** |

The 2.749 GB excess decomposes exactly — no residual:

| cause | GB total | **MiB/card** | share |
|---|---|---|---|
| **MTP drafter experts, BF16, replicated** | 1.611 | **806** | 58.6% |
| **Embedding, BF16, replicated** | 1.017 | **508** | 37.0% |
| norms + routers + per-expert F32 scalars, replicated | 0.116 | 58 | 4.2% |
| lm_head | 0.000 | 0 | correctly vocab-split |

**Attribution is exact, not inferred.** The routed-expert excess is 21.341 − 19.730 = **1.611 GB**, and the
file's BF16 routed-expert bytes are **1.611 GB** — the same number. Those two tensors are
`mtp.layers.0.mlp.experts.gate_up_proj` `(256, 1024, 2048)` = 1.074 GB and
`mtp.layers.0.mlp.experts.down_proj` `(256, 2048, 512)` = 0.537 GB. The tensor count closes it too:
122,880 trunk-expert tensors (40 layers × 256 experts × 12) + 2 MTP tensors = **122,882** ✓, and the
`repl=61442` bucket is 61,440 per-expert F32 scalars (40 × 256 × 6, negligible bytes) **+ those same 2 MTP
tensors** ✓. So the trunk's NVFP4 experts are split correctly and the entire routed-expert excess is the
MTP drafter's experts sitting whole on both cards in BF16 — while the trunk's identical-shaped experts are
NVFP4 at 0.5625 B/param.

**This is the answer to "why is max ctx far below 262144 on turbo", and it is not physics.** Recoverable
without touching the trunk: **~1,314 MiB/card** (806 MTP + 508 embedding). Turbo's shortfall at 262144 was
~769 MiB/card on real usage (~957 against the preflight's reservation). Fixing *either* one nearly closes
it; both close it with room to spare; the K8V4 rung (§0g) adds another 320 MiB/card.

Options, cheapest first:
1. **Do not place the MTP experts when spec is off.** `include_mtp` already gates the MTP layer's upload
   (`uploader.cpp`: `if (lp.layer == LAYERS && !include_mtp) continue;`) — the win is 806 MiB/card for any
   non-spec deployment, at zero quality cost. Serving with `--spec` still pays it.
2. **Quantize the MTP experts to NVFP4** like the trunk's: 1.611 GB → ~0.45 GB, and split them: → ~0.23 GB
   placed per card. Saves ~1.15 GiB/card total. Needs a quality gate — the drafter's acceptance is the
   product, and `mtp.layers.0` is one layer, so the blast radius is bounded and measurable via E/accept rate.
3. **Split or narrow the embedding.** `lm_head` is the same 248320×2048 shape, stored NVFP4 and vocab-split
   at ratio 1.000, while the embedding is BF16 and replicated at 2.000. **Correction: the asymmetry is not
   unexplained — it is deliberate and documented.** `placement.cpp:80-84`: *"the embedding table and the head
   -> whole: one table row and one argmax are single-value dependencies per token, so a split buys a
   cross-card merge per token (a row broadcast, an argmax merge) that costs more than the ~1.2 GB of
   duplication it saves, and no primitive here does either. Vocab splitting them is a follow-up that brings
   its own primitive."* The head was later vocab-split in the megatron wave (`Role::Head → SplitAxis::Output`);
   the embedding was not, because the row-broadcast primitive still does not exist. So this option is not a
   one-line placement flip — it needs a new per-token primitive. Two notes on pricing it: the round it costs
   is now measured at ~9 µs (0.22% of a 4.07 ms step), and a *cheaper* variant exists that needs no new
   primitive — place the table on span 0 only (`bytes[1] = 0`, the LayerParallel shape) and let span 1
   contribute zeros to one existing `exchange_sum` round, which yields card 0's row on both cards. That saves
   the full 1,017 MiB on span 1 rather than 508 MiB on each, at the cost of one round per token and a memset.
   Narrowing to Q8_0 instead saves ~477 MiB/card with no round, but spends precision on the *input* side,
   which is the worse place to spend it.

## 0g. SHIPPED — the K8V4 rung the megatron preflight was missing

`upload_tensor_parallel` degraded the trunk cache `Q8_0/Q8_0 → Q4_0/Q4_0` and then **failed outright** — it
had no intermediate rung, so a card that missed 262144 by a few hundred MiB lost the whole context instead of
the value cache's precision. `resolve_capacity` (the expert-parallel path) has had the right ladder all along
(`capacity.cpp:104`): *"K stays at the requested precision: keys carry the score, values only carry the
sum."* That is also exactly what the operator ruled for llama.cpp on this checkpoint (K8V4, "forced by
+3.8 GiB file").

Added as the first degrade step in the megatron preflight: `Q8_0/Q8_0 → Q8_0/Q4_0 → Q4_0/Q4_0 → fail`,
publishing `QWEN35MOE_CT_V=q4_0` so the decoder allocates what was priced. Saves **320 MiB/card at 262144**
and is strictly higher quality than the K4V4 it now precedes. Guarded by `!explicit_kv` and
`fit_k == Q8_0 && fit_v == Q8_0`, so an operator-pinned cache and a non-Q8_0 request are untouched; on
supra, where Q8V8 fits, the run still reports `trunk K=q8_0 V=q8_0` — no behaviour change on the path that
already worked.

**Verified by forcing the fit failure with `QWEN35MOE_RESERVE_MIB`** (supra, 262144, one run per row). The
preflight failure message pins the free figure at **15685 MiB** (15933 total less ~248 MiB of CUDA context)
and `need = weights 12059 + workspace 512 + cache + reserve`, which reconciles exactly. That makes the rung
boundaries arithmetic, and the sweep hit all four:

| reserve MiB | predicted | observed |
|---|---|---|
| 0, 1500, 1600, 1700 | Q8V8, no degrade (R ≤ 1754) | `trunk K=q8_0 V=q8_0` ✓ |
| **1800, 1900** | **K8V4 (1755 ≤ R ≤ 2074)** | **`degraded … (K8V4, keys stay q8_0)`, `trunk K=q8_0 V=q4_0`** ✓ |
| 2100 | K4V4 (2075 ≤ R ≤ 2394) | `degraded … KV to q4_0`, `trunk K=q4_0 V=q4_0` ✓ |
| 2500, 3200 | hard fail (R > 2394) | `FAIL upload: … needs 15791 MiB, the card has 15685 MiB free` ✓ |

The first probe of this change used reserve 2100 and landed in the K4V4 band — **26 MiB past the K8V4
window** — which read at first glance as the new rung not firing. It was firing; the probe was mis-aimed.
The window is only as wide as the K8V4 saving itself (320 MiB), so testing it needs the boundary computed,
not guessed.

Two further notes from the same investigation, both cheap and both unactioned:
- **The 512 MiB/card `kCapacityWorkspaceBytes` reservation is ~1.6× the real figure.** Supra uses 13,743 MiB
  with weights 12,059 + KV 1,360 = 13,419, so actual activation/scratch is **~324 MiB**. The preflight is
  what decides fit, so 188 MiB/card of that is pure pessimism.
- **The ladder only halves** (`capacity.cpp:111`, `pos = max_pos_want/2; pos /= 2`), so reachable contexts
  are 262144/131072/65536/… A miss of 5% costs 50% of the context. Solving for the exact maximum `P` from
  the free bytes would recover most of that, and the arithmetic is already in `capacity_kv_bytes`.

## 1. The decode step, decomposed

> **Superseded by §0.** The two-parameter model in §0 (3.85 ms floor + KV at 648 GB/s) fits both measured
> depths exactly; the attention term below (2.607 ms) does not and is wrong. Retained for the launch
> inventory, which is still valid and is what §4 works from.

Architecture constants, all from `model/model_data.h` (verified, not from the handoff doc): `HIDDEN`
2048, `LAYERS` 40 = 30 linear + 10 full at `FULL_ATTENTION_INTERVAL` 4 (layers 3,7,…,39), `HEADS` 16,
`KV_HEADS` 2, `HEAD_DIM` 256, `Q_PROJ_ROWS` 8192 (attn_output_gate: query then gate), `EXPERTS` 256,
`TOP_K` 8, `MOE_INTER` 512, `SHARED_INTER` 512, `LIN_CONV_DIM` 8192, `LIN_VALUE_HEADS` 32,
`LIN_KEY_DIM`/`LIN_VALUE_DIM` 128, `VOCAB` 248320, `MTP_LAYERS` 1.

Active parameters per token `[D]`: 10×27.3 M attn dense + 30×~27 M GDN dense + 40×(8×3×2048×512 routed
+ 3×2048×512 shared + router) + 248320×2048 lm_head ≈ **2.74 B** — which is the "A3B" in the model
name, so the constant set is self-consistent.

KV cache `[D]`: `values_per_side = NUM_FULL_LAYERS × KV_HEADS × HEAD_DIM × max_pos`
(`capacity.cpp:13-15`) = 5120 values/position; Q8_0 `per_value = 1.0625 + 1.0625 = 2.125 B`
(`capacity.cpp:52-58`). At 258048 → **2.81 GB total, 1.40 GB per card** under the KV-head split. This
matches `kv_bands.h:3`'s "a decode token at 262k reads 2.72 GB of q8_0 cache" `[M]` within rounding.

**Launch inventory `[M]`, counted from `meg_enqueue_card` (`decoder.cu:8117-8320`)** — the authoritative
per-token path in the shipped mode:

| stage group | launches/layer | layers | total |
|---|---|---|---|
| full-attention layer (q/k/v gemv, split_q_gate, qk_norm_rope, kv_store, split, combine, output_gate, o_proj, ring, router, gate_up, down, shared×2, ring) | 17 | 10 | 170 |
| GDN layer (in_qkv, in_z, ab_gates, conv_silu, [gather_qkv], gdn_step, gated_norm, out_proj, ring, router, gate_up, down, shared×2, ring) | 15 | 30 | 450 |
| embedding_row_dev, input rms_norm, lm_head, argmax | — | — | 4 |
| **per card per token** | | | **624** |

`gather_qkv` is opt-in (`grouped_qkv_`, `decoder.cu:1815`), so 15 not 16 by default. All 624 are inside
two per-card CUDA graphs (`meg_graphs_`, one per device, each position-patched per replay), so host
launch cost is gone — but GPU-side node dispatch and the small-kernel floor are not.

**The budget `[D]`:**

| term | @258k | @32k | basis |
|---|---|---|---|
| attention (10 full layers) | **2.607 ms** | **0.622 ms** | `[M]` 260.7 / 62.2 µs per layer, `decoder.cu:6317-6323` |
| everything else | 3.32 ms | 3.39 ms | measured step − attention |
| **measured step** | **5.93 ms** | **4.01 ms** | `[M]` wave-3 family |

The non-attention residual is **3.32 ms at 258k and 3.39 ms at 32k — depth-independent to within 2%**.
That is the single most useful structural fact in this document: it means depth only enters through
attention, and ~3.35 ms/token is a fixed floor of weight traffic + wire + node dispatch. Of that floor,
weight reads are ~1.05 GB/card `[D]` ≈ 1.35 ms at 780 GB/s; the 80 fused ring rounds are ~0.3-0.6 ms
(`ring_blocks(2048)` = 1 block, and "a block is the unit that pays the system fence and the flag poll,
and both are PCIe round trips", `collective.cu:194-201`); the remainder, **~1.0-1.5 ms, is the 624-node
small-kernel chain**.

Attention runs at 140 MB/layer ÷ 260.7 µs = **537 GB/s of 896 = 60%** `[D]`. It is nevertheless *not*
bandwidth-bound: halving the V cache (K8V4) bought **1.2%** `[M]`, where a bandwidth-bound term would
have returned ~25% of 44% ≈ 11%. `attn_mma.cuh:4` states the mechanism outright — *"at depth the
attention arithmetic, not the cache traffic, is what the loops spend … the FFMA form needs 128
instructions plus ~64 int8-to-float conversions"* where one `m16n8k16` does the work. **Instruction mix,
not bytes, is the tg lever at depth.**

## 2. ~~Lever 1~~ — FALSIFIED BY MEASUREMENT, see §0

> **KILLED 2026-12-04.** Predicted +17-22% raw tg @258k; measured **−4.6%**. `MMA@64` and `FFMA@64` are
> identical to 0.04%, so at n=1 the attention impl is irrelevant — both pay the same KV dequant. Raising
> the column count above the shipped 35 is actively harmful (48 → −13.4%). The reasoning below is preserved
> because its *method* is the lesson: it inverted a single recorded ratio (0.92×) to infer a per-block
> advantage, then extrapolated that inference. The inversion assumed the cause it was trying to test.

### (original static analysis, uncorrected)

The trunk decode attention is MMA-capable and parked at the wrong column count

This is the headline. Three facts, all in code:

1. **n=1 trunk attention defaults to FFMA.** `decoder.cu:4257`:
   `attn_step_mma_ = !ffma_pinned && std::getenv("QWEN35MOE_ATTN_MMA") != nullptr;` — opt-*in*.
2. **The recorded reason is a block-count deficit, not a kernel deficit.** `decoder.cu:4250-56`:
   *"The single-token path gains nothing at depth (measured **0.92x** on the shipped per-card shape,
   because an mma block serves a whole KV group and **gets half the blocks**)."*
3. **The column rule is hard-coded to the FFMA block shape.** `decoder.cu:6328`:
   `columns = sm_count_ / (split_plan ? 2 : 4)` → **35** on supra. FFMA gets 2 blocks/column
   (`decode_attn.cu:971`, `split_pairing`=4 over 8 per-card heads) = 70 blocks = **1.00 wave**. MMA gets
   **1** block/column (`mma_group_count` = 1 for one KV group, `decode_attn.cu:934`; `kMmaHeads` = 16/2 = 8,
   `:683`) = 35 blocks = **0.50 wave — half the card idle.**

**Both other MMA call sites in the pack already use the right rule:**

| call site | column rule | value on supra |
|---|---|---|
| verify/batch graph, `decoder.cu:9516` | `min(kMaxSplits, max(1, sm_count_))`, applied when `n <= 4 && pos >= 4096` | **64** |
| MTP drafter, `mtp.cu:935-936` | `min(kMaxSplits, max(1, sm_count_))`, with a `(pos+256)/256` ramp below 2048 | **64** |
| **n=1 trunk, `decoder.cu:6328`** | `sm_count_ / (split_plan ? 2 : 4)` | **35** ← the outlier |

Why `n <= 4` on the verify side: `batch_attn.cu:931` launches NT=2 as `dim3(groups, splits)` with
`groups = head_count/kMmaHeads = 1` → 1 block/column, so it needs ~`sm_count` columns; NT=3/4 (`:934,:937`)
multiply by `q_tiles` and do not. The rule is *already* impl-aware — it was just never propagated to n=1.

**The model reproduces the recorded 0.92× exactly, which is what makes the extrapolation credible `[D]`.**
With `t ∝ 1/(columns × blocks_per_col × rate)`, the measured 0.92× at equal columns implies an MMA
per-block advantage of `2 × 0.92 = 1.84×`; then `(35 × 1 × 1.84)/(35 × 2 × 1.0) = 0.92` ✓

| MMA columns | blocks/card | wave | µs/layer @258k | vs FFMA@35 |
|---|---|---|---|---|
| 35 (what was measured) | 35 | 0.50 | 283 | 0.92× |
| 48 | 48 | 0.69 | 207 | 1.26× |
| **64 (`kMaxSplits` cap)** | 64 | 0.91 | **155** | **1.68×** |
| 70 (needs `kMaxSplits` raised) | 70 | 1.00 | 142 | 1.84× |

End-to-end `[D]`, against **both** recorded baselines because they disagree (C3):

| depth | baseline | attention | → at MMA@64 | raw tg |
|---|---|---|---|---|
| 258048 | 5.93 ms / 168.7 | 2.607 → 1.550 ms | 4.87 ms | **205.2 (+21.7%)** |
| 258048 | 7.12 ms / 140.5 | 2.607 → 1.550 ms | 6.06 ms | **164.9 (+17.4%)** |
| 32768 | 4.01 ms / 249.1 | 0.622 → 0.370 ms | 3.76 ms | **266.1 (+6.8%)** |

**Testable today with zero code changes** — both knobs already exist and compose:
```
QWEN35MOE_ATTN_MMA=1 QWEN35MOE_ATTN_SPLITS=64      # vs zero-flag, at 32k and 258k
```
`attn_splits_pin_` is honoured by `splits_at` (`decoder.cu:6312`) and therefore by `meg_enqueue_card:8129`.
Sweep 35/48/56/64 to find the real optimum rather than trusting the table.

- **Cost S**: make the `splits_at` divisor impl-aware (1 for MMA vs 2 for FFMA on a split plan, mirroring
  `decoder.cu:9516`), and adopt the drafter's shallow-depth ramp so 32k does not over-split. Optionally
  raise `kMaxSplits` 64→70: the scratch is `HEADS × kMaxSplits × sizeof(SplitState)` (`decoder.cu:1974`),
  and the band mirror is `max(2048, ceil(max_pos/kMaxSplits))` = 4032 rows at 258k, which **does not grow
  until `kMaxSplits` exceeds 126** (`kv_bands.h:80`). Cheap.
- **Gate**: MMA stages KV to f16, 2.4e-4 relative against the FFMA path's 1e-5 oracle bound
  (`attn_mma.cuh:10-13`) → re-anchor the decode ids and run the multi-slice quality gate
  (`lessons_learned/20261204_quality-gate-before-default-flip.md`, id `L-20261204-01`).
  *Correction, same session:* an earlier draft of this review reported a collision on `L-20261204-01`/`-02`.
  That was real when written and is **already fixed** — agent `qwen38-headroom-docs` renumbered the 2026-12-04
  lesson bodies live (`-01`…`-05` are now unique) while this investigation was running. Cited by filename
  regardless, which is collision-proof.
  **This is not a new numerics class**: chunked prefill already runs the tensor-core
  mixer by default (`attn_mma_ = !ffma_pinned`, `decoder.cu:4256`) and the drafter already runs `kAttnMma`
  by default (`mtp.cu:933`). f16-staged attention is already in the shipped zero-flag path twice over.
- **Risk**: `combine_splits_kernel` loops `s < args.splits` serially (`decode_attn.cu:884`), so the
  combine tail grows 35→64. The recorded FFMA non-monotonicity (64 cols = 305.5 µs vs 35 = 260.7) is
  **not** a counter-example — that is FFMA at 128 blocks = 1.83 waves, a quantization loss MMA at 64
  blocks does not pay. But the sweep must include the combine, not just the split kernel.
- **Who benefits**: mostly the paths spec does *not* cover. Sampled requests (temp > 0) get no spec
  (`model/generator.cpp`), and prose collapses adaptive spec to plain (DEFECT B). Greedy spec at depth is
  already MMA via the verify path, so its gain is smaller.
- **Confidence**: HIGH on mechanism (three in-tree precedents + a model that reproduces the recorded
  0.92× to 3 digits), MEDIUM on magnitude until swept.

## 3. Lever 2 — the drafter over-splits (small, nearly free)

`mtp.cu:935` gives the drafter `min(kMaxSplits, sm_count)` = 64 columns, and `mtp.cu:102-103` documents
the intent: *"at 262144 positions the drafter runs 64 columns over 16 query heads."* But the drafter runs
all 16 heads on one card, so `mma_group_count` = 2 and the grid is `2 × 64 = 128` blocks = **1.83 waves**
on 70 SMs. The wave-optimal count is `sm_count / mma_group_count = 35` columns → 70 blocks → 1.00 wave.

Modelled `[D]` at ~1.09× on the drafter attention term (128 blocks costs 2 wave-times for 1.83 waves of
work; 70 blocks costs 1 wave-time for 1.0). Modest, and it is a fraction of the 0.863 ms/draft, but the
rule is simply written against the head count instead of the block count and the same one-line fix as
Lever 1 covers it. Gate: changing `splits` changes the flash reduction grouping, and `kv_bands.h:14-18`
promises bit-identity only *"at the same splits"* — so this needs an ids check, not a free pass.
Confidence MEDIUM.

## 4. Lever 3 — the depth-flat 3.35 ms: fuse the 624-node chain

This is the only tg lever with **no numerics cost**, because every candidate below is a concatenation or
an elementwise fusion, not a re-association. ~1.0-1.5 ms/token `[D]` sits in small-kernel dispatch, and it
is depth-flat, so it pays at 4k exactly as much as at 258k — and proportionally **more on turbo**, where
36 SMs make each node's fixed cost a larger share.

Concrete candidates, all inside `meg_enqueue_card`:

| fusion | launches saved | note |
|---|---|---|
| `in_qkv` + `in_z` | 30 | both read `a.h`; a concatenated `[12288, 2048]` still satisfies the `rows%8==0 && cols%256==0` fast path (`decoder.cu:7317-7340`) |
| `q_proj` + `k_proj` + `v_proj` | 20 | all three read `a.h`; per-card `[8704, 2048]`, still fast-path eligible |
| `split_q_gate` + `qk_norm_rope` | 10 | adjacent elementwise over the same buffer |
| `output_gate` + `o_proj` | 10 | gate output is the GEMV input |
| `decode_kv_store` + `decode_split` | 10 | the store writes the row the last column reads |
| `meg_gdn_ab_gates` + `conv_silu_step` | 30 | adjacent, both tiny |
| **total** | **~110 of 624** | ~18% of nodes |

At ~1.5-2 µs of GPU-side floor per tiny node that is **~0.2-0.4 ms/token = +5-9% raw tg** `[D]`, and the
two GEMV concatenations additionally improve GEMV efficiency by widening the grid. Cost M. Confidence
MEDIUM on mechanism, **LOW on magnitude** — this lever cannot be sized properly until §5's
instrumentation exists, and it should not be started before it does.

Killed variant: fusing to reduce the **80 ring rounds** is not available. Two allreduces per layer
(one after the attention/GDN row-parallel projection, one after the MoE down projection) is the Megatron
minimum, and the round is already 1 block with the residual add and RMSNorm fused into it
(`post_sum_add_rmsnorm`). Replicating the dense weights to remove the dense allreduce costs +0.75 ms of
extra weight traffic `[D]` to save ~0.3 ms of rounds — a net loss.

## 5. pp — this investigation could not rank it, and says why

**Honest result: the pp story is not rankable from what exists.** The prior map's conclusion still stands
— *"no single lever closes 0.75x … order them by the two cheap benches before writing kernels"* — and the
reason it could not be closed is that the attribution was never done under the current defaults.

The only stage profile on record is `[S]`: ep mode, **256-row chunk, turbo** — attn 62 ms, routed experts
19.5, in-projection 17.1, exchange 21.1 (merge 14.5 + hop 6.6), **rest 37**; block 126.5 ms
(`plans/20261130_qwen35moe-handoff.md`). Every one of those conditions has since changed: the mode is
`tp-megatron` (different round structure, no hop), the chunk is 512, and FP4 + FP8MMA + `prefill_flash_v2`
all landed. A `[D]` roofline for pp @258k (61.4 s total at 4,199 tok/s) puts attention FLOPs at ~21 s
(~34%) and dense+MoE at ~9-12 s, leaving **~28 s unattributed** — the same "rest" bucket the prior map
named and never opened, now larger because the compute terms got faster and it did not.

**The blocker is instrumentation, not ideas.** The MTP drafter publishes a full per-stage breakdown —
`timing->dense_ms / attn_ms / routed_ms / shared_ms / head_ms`, `forward_ms` = their sum
(`mtp.cu:1047-1050`, `1321-1325`) — and the trunk chunk path publishes nothing equivalent. Two
independent reads of the tree agree there is no per-stage timing knob for `chunk_trunk`/`tp_chunk_trunk`.

**Recommendation (cost S, no numerics risk, prerequisite for everything else in pp):** port the drafter's
event-bucket pattern to the trunk chunk path behind an env knob, then re-run the stage profile under
zero flags at 32k and 258k on supra. Until that row exists, any pp lever ranking is speculation.

Meanwhile two attribution runs need **no new code**: `QWEN35MOE_SKIP_ATTN` and `QWEN35MOE_SKIP_MOE`
already exist and are wired into both the graph and eager paths (`decoder.cu:8120-8121`), and
`QWEN35MOE_PREFILL_FFMA` / `PREFILL_FP4=0` / `PREFILL_FP8MMA=0` / `ATTN_V2=0` / `GDN_WY` / `GDN_CHUNK`
pin every prefill stage individually. A subtractive matrix over those is a same-day measurement.

## 6. Kills (with receipts)

- **K1 — "qwen38's wide-chunk `fill_cache_batch` is missing; 10× lever."** A scout's headline. **False.**
  `mtp.cu:1375-1450` implements it, and better than the qwen38 form: 32-row tiles (`kFillTokens=32`,
  `mtp.h:91`) with row-batched embed / norm / GEMV / rope / store, **and it prunes the work to K/V-only** —
  *"Everything after the store — q_proj, the attention, the gate, o_proj, the router, the experts, the
  shared expert and mtp.norm — changes h' and neither the row's K nor its V, so the fill does not run it."*
  It is on the default path: `kMtpKvDefault = MtpKvType::Q4_0` (`mtp.h:56`) is exactly what the batched
  store requires (`mtp.cu:1388`), and `prefill.cu:104-108` calls it. It is bitwise with the per-row
  reference (`mtp.h:180`). The slow per-token `fill_cache` (`mtp.cu:1337`) is the fallback, not the path.
  Only residue: the batched store is **Q4_0-only**, so a Q8_0 drafter cache would silently fall back — worth
  an assertion or a Q8_0 store if that configuration is ever selected.
- **K2 — KV quant reduction as a tg lever.** K8V4 measured **1.2%** `[M]` against a bandwidth-bound
  expectation of ~11% (§1). Attention is instruction-bound; bytes are not the constraint. Q4_0 KV remains
  a *capacity* lever (it is what lets 262k fit on tight cards, `uploader.cpp:216`), not a speed one.
- **K3 — layer-split (pipeline) instead of Megatron TP for decode.** Same total weight bytes but read
  serially rather than in parallel: +~0.58 ms on the GDN dense term alone `[D]`, against ~0.3 ms saved by
  dropping 60 of the 80 ring rounds — a wash at best, and strictly worse at depth where the KV read also
  serialises. Consistent with tp-megatron having won. The prior map's finding that layer-serial beats ep
  **for prefill** (1.55-1.88×) is a different regime and is not contradicted.
- **K4 — prefill-attention re-shaping.** Closed NULL: six variants measured down, Q-as-B MMA2
  **1.06-1.13× SLOWER** on all 33 paired rows and confirmed e2e (`reviews/20261201_…`, P1 remnant). Do not
  reopen without a mechanism that is not a re-shape.
- **K5 — "0.863 ms/draft is a dense H×2H GEMM floor; 0.35 ms is unattainable."** A scout claim, rejected on
  arithmetic: H×2H = 2048×4096 = 8.4 M MACs = 16.8 MFLOP → **~0.2 µs** at the measured 92 TFLOP/s e4m3 rate
  `[D]`, three orders of magnitude short of 0.863 ms. The drafter's cost is its attention over a 258k Q4_0
  cache plus its head, and it **already publishes the breakdown** (`mtp.cu:1321-1325`). Whether 0.35 ms is
  reachable is one instrumented run away; do not accept an unmeasured floor in either direction. Note the
  prior map's 0.35 ms target predates `kAttnMma` landing (1.403 → 0.863) and should be re-derived, not
  inherited.

## 7. Corrections to the record

- **C1 — `PREFILL_FP8MMA` and `PREFILL_FP4` are default-ON in code, contradicting P5a's own recorded
  verdict.** `decoder.cu:4235` `chunk_fp4_ = chunk_mma_ && !(fp4_env && std::string(fp4_env) == "0")` and
  `:4241` `chunk_fp8mma_ = chunk_mma_ && !(fp8_env && std::string(fp8_env) == "0")` — both ON unless
  explicitly `"0"`, with `chunk_mma_` itself ON by default (`:4227`). But the P5a section of
  `reviews/20261201_…` rules *"**ship default-OFF, hold the default**"* because e4m3 activations (oracle
  1.54e-2..2.74e-2 vs mma-f16's 1.28e-4) break the lossless chunked-prefill ids at 4096 — *"ids match at
  16384 and differ at 4096, generated token 31 of 32, on a near-tie"* — and the `qwen35moe-p5a` IN_FLIGHT
  release repeats "shipped default-OFF … ruling in todo/20261202 item 3". PROGRESS simultaneously records
  `model_qwen35moe_bench` @4096 "PASS identical 64/64" at the flipped defaults. **All three cannot hold.**
  Either the @4096 anchor was re-banked against an FP8MMA-contaminated reference (the self-consistent-oracle
  failure, L-20261126), or the "identical 64/64" comparison is not the lossless-contract line P5a measured.
  **No `decisions/` entry authorizes the flip** — the only P5a-adjacent decision is `decisions/20261201_pp-first-go.md`,
  which orders the work and says nothing about defaults; `plans/20261203_qwen35moe-session-handoff.md:39-40`
  still records "default-OFF `QWEN35MOE_PREFILL_FP8MMA=1`". Sharpening receipt: the historical bench rows were
  taken with the lossy arm **explicitly pinned off** — `reviews/20261201_qwen35moe-lever-exec-gates.md:178-180`,
  *"`model_qwen35moe_bench`, K8V8, `QWEN35MOE_PREFILL=both`, `QWEN35MOE_PREFILL_FP4=0`, 3 repeats each … All M5
  rows were taken with P5a reverted."* A later zero-flag run therefore does not compare like with like: the pin
  that made the earlier ids rows lossless is now absent by default. This is exactly the failure mode in
  `lessons_learned/20261202_pinned-env-hides-shipped-default.md` (no L-id; that body has no front-matter):
  a code default plus an env override is two configs, and days of green pinned rows hid an ids-contract
  violation on the production path.
  A scout assigned to resolve this instead re-asserted the stale document's "default OFF" — precisely the
  L-20261203-03 failure mode (documents claiming what code does not). **Settle with one zero-flag run of the
  bench's lossless-contract line before flipping any further quant default.** This is a correctness-of-record
  issue, not a perf issue, and it is the highest-priority item in this document.
- **C2 — the 0.92× that parks trunk MMA was measured at a column count that is wrong for the MMA block
  shape.** The recorded reason ("gains nothing at depth") is true of the configuration measured and false of
  the configuration the pack's other two MMA call sites actually use (§2). The comment should be amended when
  the lever is swept, or the next reader will park it again.
- **C3 — the four raw-tg numbers at ~32k are not one series, and the "regression" is wrong-signed.**
  249.1 (4.01 ms) and 238.2 both claim ~32k; 168.7 (5.93 ms) and 140.53 (7.12 ms) both claim 258k. The
  post-flip family is 17-23% slower, yet the flip took trunk KV **BF16 → Q8_0**, which *halves* KV bytes
  and cannot cost 1.19 ms/token on a bandwidth argument. `[UNVERIFIED]` — most likely different harnesses
  (`model_qwen35moe_bench` vs `model_qwen35moe_decoder` vs `ingine-serve`), different depths, or spec vs
  plain. **Identify the harness behind each number before using any of them as a baseline.** §2 states its
  gains against both families for exactly this reason.

## 8. Rulings needed (not settleable by measurement)

1. **C1** — is the FP8MMA/FP4 default authorized? (a) re-bank the lossless chunk ids at the new defaults and
   record the trade; (b) revert to default-OFF and take −7.1% pp @32k / −3.9% @258k; (c) keep ON and
   downgrade the lossless-contract line to a tolerance gate with a stated bound.
2. **L-20261203-01** verify-parity — tolerance gate vs bitwise-parity pass. Blocks all spec numerics work,
   including any re-anchor that Lever 1 requires.
3. **Is Lever 1 worth an ids re-anchor for +17-22% raw tg @258k?** It mainly benefits sampled (temp>0)
   requests, which get no spec, and prose, where adaptive spec collapses to plain.
4. **DEFECT B** prose starvation — give `choose_drafts` a prior / a k-floor, or accept that prose should run
   plain. llama.cpp's own MTP earns nothing on prose (alpha 0.416, spec 0.996× plain) `[M]`, so "spec off on
   prose" is a defensible product answer rather than a defect.

## 9. Ranked next measurements — all on the existing binary, no code changes

| # | run | knobs | answers | cost |
|---|---|---|---|---|
| 1 | raw tg @32k + @258k | `QWEN35MOE_ATTN_MMA=1` × `QWEN35MOE_ATTN_SPLITS=35,48,56,64` vs zero-flag | Lever 1 magnitude | 8 runs |
| 2 | bench lossless-contract line, zero flags | none | **C1** | 1 run |
| 3 | subtractive attribution @258k | `SKIP_ATTN`, `SKIP_MOE` | the 3.35 ms floor's split | 4 runs |
| 4 | drafter stage print @258k | existing `timing->*` | K5, the 0.863 ms composition | 1 run |
| 5 | identify each raw-tg number's harness | read the two bench sources | **C3** | no GPU |

GPU discipline per the IN_FLIGHT coordination note: `/tmp/gpu-run.sh <one binary, one configuration>`
**per run**, never a `flock` around a whole sweep; llama-swap outranks everything and must never be killed.
`vision-impl` holds a **live claim on `native/src/arch/qwen35moe/**`** — any code change from this document
must coordinate with it first.

## 10. What this document does not claim

No lever here was measured. §2's 1.68× is a model that reproduces one recorded datapoint exactly and is
consistent with two shipped call sites — it is not a result. §4's magnitude is explicitly low-confidence.
§5 declines to rank pp at all rather than manufacture percentages. The prior map's habit of correcting
reviewer claims against measurement is the standard this document expects to be held to; run #1 first and
kill §2 if it does not reproduce.
