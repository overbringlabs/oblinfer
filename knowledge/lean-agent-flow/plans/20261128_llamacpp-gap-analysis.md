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
