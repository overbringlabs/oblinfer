# Gap analysis against llama.cpp, and what only we can take

Written 2026-11-28 after three days of experiment-first work. The method was wrong: a diff against a working
implementation should have come first. This document is that diff, done on paper, from `~/build/llama.cpp` at
`ca123ba76` plus the numbers we already own.

## 1. Where the two engines actually differ, mechanism by mechanism

| mechanism | llama.cpp | ours | who is ahead, measured |
|---|---|---|---|
| whole-forward capture | one `cudaGraphExec` per cgraph, re-keyed by `cudaGraphExecUpdate` (`ggml-cuda.cu:2980-3174`) | captured for the single-token path and n ≤ 8; TP is eager | them, but measured worth only **1-3%** here |
| cross-GPU split | `--split-mode {none,layer,row,tensor}`; **tensor with allreduce per matmul** (nccl / internal / butterfly, `:1364-1484`). **No expert-parallel mode exists.** | EP (experts by id) and TP (rows), switchable, plus a zero-copy ring | **us** on the exchange: 4.2-5.4 µs a round against their **8.23 µs ncclAllReduce** measured in our own bench, and EP is a mode they cannot express |
| MoE | `mul_mat_id` with device-side compaction of (token, expert) pairs (`mmid.cu:74-243`) | same idea; TP path **does not** dedup (8n planes per layer) | them inside TP; we have the dedup in the EP and chunk paths |
| decode matmul | MMVQ — quantised vector dot, no dequant to f32 | FP8/NVFP4 GEMV, 97% of DRAM at production size | parity |
| prefill matmul | MMQ: int8/FP4 tensor cores with a fused activation quantiser, ~37 TFLOP/s effective | FFMA fp32 tiled, 8-15 TFLOP/s; an mma-f16 path measured at 2.1× and **not yet selected** | them, 2-4× |
| attention | `fattn-mma-f16` with GQA packing, PDL, dequant inside the kernel | warp-per-position FFMA with a 4-step pipeline, paired heads; a chunked causal kernel landed today | them at depth, we have not measured their kernel against ours directly |
| KV cache | `-ctk q8_0 -ctv q4_0` selectable per side | same, plus a measured +10% at depth for K8V4 | parity, both leave the same option unclaimed |
| speculation | MTP n=2 (`--spec-draft-n-max 2`), a separate context with its own cache, acceptance 0.97 on Ornith | drafter built and verified, alpha measured (0.758 pooled, 0.85-0.88 on code), **accept loop not wired** | them, and this is the whole decode gap |
| prefill batching | ubatch 512, batch 2048 | chunk 128 through a tiled GEMM | them on width (expert row reuse 4 vs 16) |
| PDL | used in `fattn` and `mmq` kernels (`ggml_cuda_pdl_sync`) | unused | them, unquantified but small |

## 2. The decode arithmetic, which decides everything

Their 293 tok/s at 32k decomposes as **~154 raw × 1.9 from MTP n=2**. Our raw is 158.8 — **at parity, slightly
ahead**. So the gap is one number: what a 4-token verify costs.

| verify cost | E(n=4) at alpha 0.85 (code) | effective tok/s at 32k |
|---|---|---|
| 2.2× (our TP today) | 2.40 | 176 |
| 1.8× (our EP today) | 2.40 | 212 |
| **1.3×** | 2.40 | **293 — parity** |
| 1.15× | 2.40 | 331 |

So parity needs a verify step at **1.3× one token**, and beating them clearly needs 1.15×. Today it is 1.8-2.2×, and
the three things that set it are now named and measured: the exchange payload (n× the token's, 3.9 ms of a 13.9 ms
n=4 step under TP), the TP path's missing expert dedup (8n planes per layer), and the batch attention amortising one
row decode over a *pair* of queries rather than over n.

## 3. Where llama.cpp leaves performance on the table for THIS hardware

These are the openings, and they are specific to dual consumer Blackwell with no P2P.

1. **They have no expert-parallel mode.** Every matmul, including the routed experts, pays a per-matmul allreduce.
   On this box a round costs 8.2 µs through NCCL and a 128-row prefill chunk has ~340 of them. We measured the
   consequence directly: **EP prefill 1115 tok/s against TP's 747** on identical weights, because EP moves ids and a
   partial only for the MoE stage, not the output of every matmul. That is a 49% advantage they cannot reach without
   adding a mode.
2. **Their exchange is slower than ours.** 8.23 µs a round for NCCL against 4.2-5.4 for our mapped ring, and 18.4
   GB/s per card sustained, which is 90-93% of the pair's own DMA ceiling. On a two-card box with no P2P this is a
   structural 2× on every collective.
3. **Their draft count is capped at 2** by their own config, on a model where our measured alpha keeps rising with
   depth (0.758 → 0.900 by the eighth draft, 0.85-0.88 on code). At alpha 0.85 a fourth draft is worth 1.25 tokens
   per step at the same verify cost. An adaptive count is available to us and not to them.
4. **Their prefill at short prompts is weak**: 241 tok/s at a 17-token prompt against 6,288 at 3.3k, i.e. launch-bound
   where a request actually starts. Our chunked path has no such cliff.
5. **Their NVFP4 path is not MMQ.** Their tensor-core prefill is built for Q4_0/Q8_0 int8 and MXFP4; NVFP4 experts
   take a slower route. We have `mma.sync.aligned.kind::mxf4nvf4.block_scale` proven to assemble and sustain 790
   TFLOP/s on sm_120a. Nobody in this house has used it yet, and it is the one path that removes the dequant from the
   weight side entirely.

## 4. What I would do next, in order, and what it is worth

| step | change | expected | risk |
|---|---|---|---|
| 1 | select the mma-f16 expert GEMM (already measured, one field) and raise the chunk to 256 | prefill 1115 → **~1,500** | low |
| 2 | flash into the mixer + a chunk-width GDN scan (in flight now) | −10 ms of the block, lifts the chunk ceiling | low |
| 3 | accept loop at n=4 with the verify cost attacked: dedup over split planes, one round per layer group, attention over n rather than pairs | decode 158.8 → **250-290** at 32k | medium |
| 4 | EP for prefill, TP for decode — impossible in one arena, so instead: make TP's expert stage EP-shaped for large n (each card owns whole experts for its token half) | removes the 49% prefill penalty from TP | high |
| 5 | native FP4 mma in the expert GEMM | prefill toward 2,500 | high |
| 6 | PDL between the per-layer nodes | 5-10% | low |

Steps 1-2 are nearly free and are half in the tree already. Step 3 is the decode bar. Steps 4-6 are what would put us
clearly ahead rather than level.

## 5. The honest position

- Raw decode: **at parity today**, and it has been since tensor parallel landed.
- With steps 1-3: prefill ~1,500 (+135% from where the day started at 432, and 4× from 150), decode ~250-290 — parity
  at 32k, and ahead of their 172 at 192k, where our depth behaviour is already better.
- Clearly beating 293 needs step 3 to land at 1.15× and one of 4-6.
- Time: three rounds at the current cadence, roughly 6-8 hours of session time and 2-3 hours of GPU time, assuming
  nothing new is discovered.
- The whole tree is committed and green at `fa0f120`. If this is parked, nothing is lost, and this document plus the
  TODO ledger is the resume state.

## 6. Where the opportunities actually are, sized

Two facts from their source settle the ranking:

1. **Their NVFP4 prefill is native block-scaled FP4 mma.** `mmq.cu:127` gates `can_use_q4 = (type == NVFP4 ||
   MXFP4) && blackwell_mma_available(cc)`, and `mma.cuh:1295` is the *same* instruction we proved runs at 790
   TFLOP/s on sm_120a. So their 6,288 tok/s prefill is tensor cores on FP4 weights; ours is FFMA at 6.7 TFLOP/s.
2. **Both engines are compute-bound in prefill, not bandwidth-bound.** Theirs: 6,288 tok/s x 6 GFLOP a token = 37.7
   TFLOP/s. Ours: 1,115 x 6 = 6.7 TFLOP/s. The ratio 5.6x *is* the tensor-core gap, and no amount of chunk tuning
   moves it.

| # | opportunity | evidence | expected | cost |
|---|---|---|---|---|
| 1 | **turn on mma-f16 in the prefill driver, chunk 256** | measured 2.11x on the grouped block, 2.28x on the dense tile; the field exists (`PrefillMoeArgs::gemm`) | prefill 1,115 -> **2,500-3,000** | one flag, one chunk constant |
| 2 | **native FP4 mma on the weight side** | their kernel uses it; our probe sustains 790 TFLOP/s; our fp16 ceiling is 427 GB/s of a 950 floor | prefill -> **4,000-5,000**, i.e. parity with their 6,288 | quantiser + A-fragment scale layout |
| 3 | **verify step at <=1.3x** | their n=2 verify is ~1.1x (one graph, weights once, device dedup); ours is 1.68x ep / 2.2x tp | decode **250-290** at 32k with alpha 0.85 | accept loop + dedup over split planes + attention over n |
| 4 | attention at depth with MMA + PDL | ours 2.95 ms at 258k; their 172 tok/s at 192k implies ~1.8 ms | 258k 118.7 -> ~150 | kernel work |
| 5 | adaptive draft count | our alpha rises 0.758 -> 0.900 by the eighth draft; **their own config caps n at 2** | +25% on top of 3 at code-like acceptance | small |
| 6 | **fuse the GDN step** | they have ONE `GGML_OP_GATED_DELTA_NET` with a dedicated kernel *and* an MMA variant (`gated_delta_net.cu`, `gated-delta-net-mma.cu`), fused into neighbouring ops at `fusion.cu:2033`; we issue 5-6 launches per layer | our GDN term 10.0 ms of the 109 ms block, plus a slice of decode's 3.1-3.5 ms "rest" | one kernel + fusion |

**Their own slack, quantified**: even with FP4 mma they reach 37.7 TFLOP/s where the instruction sustains 790
TFLOP/s of opcode rate on this part — the same 2x headroom our FP4 path would target. They also lose at short
prompts (241 tok/s at 17 tokens) and they cap drafts at 2.

**Where the time should go, in order**: 1 (cheap, 2.5x prefill), 3 (the decode bar), 2 (parity-to-ahead on prefill),
then 4 and 5. Opportunity 1 is measured, built, and switched off — that is the one to take first, and it needs only
the driver, which the running agent holds.

## Opportinity 1 taken, and what it measured (2026-11-28 late)

`c720fae`: the chunk's dense and routed-expert call sites now select the module's mma-f16 mode, on by default
(`QWEN35MOE_PREFILL_FFMA=1` pins fp32 for an A/B). ep, K8V8:

| depth | fp32 tile | mma-f16 | llama.cpp |
|---|---|---|---|
| 1024 | 1270 | **2138** | — |
| 4096 | 1276 | **2159** | 6,288 |
| 16384 | 1095 | **1716** | 6,693 |

tp gains less (807 -> 877, 814 -> 887, 765 -> 831) because it is exchange-bound. Decode untouched: 156.1 / 143.3 at
1k / 32k under ep, 162.7 / 156.0 under tp; anchor ids unchanged in both.

`d32308f` then landed native FP4 tensor cores as a third mode, correctness-first: 80 checks, a checkpoint-free layout
pin that is bit-exact (four distinct power-of-two block scales per k64 step, an activation the quantiser reproduces
exactly, compared against a host product from the same bytes), and a SASS diff showing 12/12 dense and 17/17 grouped
kernels instruction-for-instruction unchanged.

`14d3822` reached it from the decoder and **switched it off**, on a measurement rather than an opinion: with e2m1
activations the state gate fails — requested rows go 0.0 / 5.1e-2 / 1.0e-1 where mma-f16 keeps the first cache block
byte-identical — and the module's per-tensor error is 8.1e-2..1.3e-1. Two mantissa bits on the activation side is too
coarse, and the block-scaled instruction admits no eight-bit-activation variant.

So prefill stands at **2,138 / 2,159 / 1,716 tok/s** (ep) against llama.cpp's 6,288 / 6,693: 34% of them, from 2% this
morning. The remaining 2.9x is a 128-row block of 59.9 ms whose expert term is ~20 ms at 458 GB/s of a 950 GB/s
floor, plus dense and serial-stage work that scales with chunk width. The two levers left are chunk 256 (an expert
sees eight rows instead of four) and the expert tile's staging, which the ablation already identified as 61% of that
kernel.

## End-of-day table, including real 258k (2026-11-28)

With 256-row chunks committed and the cards quiet, measured on supra, K8V8:

| axis | ep | tp | llama.cpp |
|---|---|---|---|
| prefill 1024 | **2695** | 924 | — |
| prefill 4096 | **2724** | 932 | 6,288 |
| prefill 16384 | **2057** | 893 | 6,693 |
| prefill real 258048 | 595 | 419 | not measured at depth |
| decode 1024 | 156.4 | **163.6** | — |
| decode 32768 | 143.0 | **156.3** | 293 (with MTP n=2) |
| decode real 258048 | 110.1 | **118.3** | 172 @192k |

Prefill at 258,048 costs 434 s (ep) / 616 s (tp) for the full prompt because a chunk attends to every earlier
position — the work is quadratic in depth and the same is true of llama.cpp's path. Decode at real depth matches the
synthetic figure (118.3 against 118.7), so the depth column was never inflated.

**Two defects found, both in measurement paths rather than the engine:**
1. `QWEN35MOE_FAKE_DEPTH` no longer runs: at any depth, bands on or off, it fails with `attention: invalid argument`.
   Real-depth decode is fine, so this is the bench's synthetic path. It was the only affordable way to test 258k until
   today; now prefill is fast enough to use a real prompt, and `QWEN35MOE_PREFILL=batch` skips the per-token
   comparison leg (which alone costs 27 minutes at that depth).
2. The attention-mma chunk path produces no result at a 16384-token prompt on this tree, though it passes its state
   gate and runs at 2768 tok/s at 1024, and the agent that built it measured 2420 at 16384. Unresolved: either a
   depth-specific bug or a resource limit.
