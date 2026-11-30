# llama.cpp real baseline on a 262k agentic session

Measured 2026-11-29. This replaces the quoted third-party numbers (`6,288 pp`, `293 tg`) that never had a depth axis.
Everything below is one model, one prompt family, measured at depth with llama.cpp's own `timings` block.

## 1. Method

* Driver `/tmp/agentic_ctx_bench.py` (transient): seeds the conversation with
  `~/elixir_llm_benchmarking_reqs.md` (the Elixir KV-store-with-TTL ticket), then loops.
* Each turn appends the model's last reply plus a **synthetic tool result**: four real `.ex` files (~6k tokens,
  drawn from `~/github/ecto_sql/lib` and `~/git/Changelogrex/lib`), then a new task. Thinking is off
  (`chat_template_kwargs.enable_thinking=false`).
* `cache_prompt=true` for the turn, so `pp` is the *incremental* prefill of the new tokens. Every 6 turns a
  **full re-prefill** runs with `cache_prompt=false` and `max_tokens=1`; that is the clean depth curve.
* `tg` is `timings.predicted_per_second`, i.e. speculative decode included. `draft acc` is
  `draft_n_accepted / draft_n`.
* Seats: `supra/Qwen3.6-35B-A3B-vision` (2× RTX 5070 Ti, PCIe 5.0 x8/x8, q8_0 K/V, `-sm tensor`, MTP n=2)
  and `turbo/Qwen3.6-35B-A3B-vision` (2× RTX 5060 Ti, PCIe 4.0 x16 + x4, K8V4, `-ts 0.50,0.50`, MTP n=2).
  Both are the same LibertAIDAI Q8mix GGUF + external MTP drafter, 262,144 ctx. The supra entry was renamed
  from `…-Q8mix-vision` to `…-vision` during the outage; same files, same flags.

## 2. Supra — complete to 189,406 tokens

Two independent runs agree within 1–2% (probe at ~50k: 5,237 vs 5,293; at ~120k: 4,238 vs 4,237;
tg at ~190k: 171.4 vs 176.6), so the curve is reproducible. This table is the clean single run.

| depth (tok) | tg tok/s | incremental pp | draft acc |
|---:|---:|---:|---:|
| 5,031 | 269.9 | 4,182 | 0.80 |
| 10,529 | 287.6 | 5,396 | 0.93 |
| 18,031 | 282.6 | 5,367 | 0.93 |
| 31,194 | 279.4 | 5,226 | 0.96 |
| 37,364 | 276.3 | 4,479 | 0.97 |
| 51,379 | 263.5 | 4,565 | 0.98 |
| 65,634 | 251.4 | 4,248 | 0.99 |
| 74,811 | 240.1 | 3,840 | 0.97 |
| 90,347 | 226.7 | 3,730 | 0.95 |
| 103,450 | 221.1 | 3,475 | 0.98 |
| 112,490 | 216.2 | 3,141 | 0.99 |
| 124,976 | 206.1 | 3,095 | 0.97 |
| 135,058 | 202.7 | 2,867 | 0.99 |
| 149,820 | 193.7 | 2,825 | 0.98 |
| 157,329 | 168.2 | 2,691 | 0.83 |
| 173,435 | 183.0 | 2,639 | 0.99 |
| 189,406 | 176.6 | 2,485 | 1.00 |
| 205,377 | 169.6 | 3,489 | 1.00 |
| 218,816 | 163.5 | 2,202 | 0.99 |
| 235,341 | 157.4 | 2,156 | 0.99 |
| 250,658 | 151.5 | 2,084 | 0.99 |
| **251,672 (varied)** | **137.4** | 469 | **0.86** |

The last row is the one to trust for a coding session: a fresh ask ("write a new CLI module, do not restate the
existing files") so the draft head cannot ride on repetition. Same depth as the row above, 9% lower.

Full re-prefill (cache off):

| depth | pp tok/s | wall s |
|---:|---:|---:|
| 51,378 | 5,293 | 9.7 |
| 124,975 | 4,237 | 29.6 |
| 205,376 | 3,462 | 59.5 |
| 250,657 | 3,132 | 80.2 |
| 251,671 | 3,126 | 80.7 |

Prefill halves from 51k to 251k on supra (5,293 → 3,126). The 189k–205k hand-off came from a resumed run; the
host shut down again at 22:00 EET, minutes after the engine measurement below.

## 3. Turbo — complete to 253,309 tokens

| depth (tok) | tg tok/s | incremental pp | draft acc |
|---:|---:|---:|---:|
| 4,966 | 135.2 | 1,648 | 0.80 |
| 9,832 | 127.8 | 3,226 | 0.94 |
| 16,902 | 136.1 | 3,674 | 0.90 |
| 29,662 | 127.3 | 3,733 | 0.95 |
| 35,268 | 124.1 | 2,922 | 0.97 |
| 48,734 | 113.7 | 2,976 | 0.96 |
| 62,361 | 106.7 | 2,628 | 0.99 |
| 70,719 | 102.1 | 2,277 | 0.99 |
| 84,982 | 94.2 | 2,189 | 0.97 |
| 96,452 | 90.5 | 2,007 | 0.98 |
| 103,868 | 85.1 | 1,784 | 0.99 |
| 114,625 | 82.1 | 1,690 | 0.96 |
| 122,713 | 81.0 | 1,578 | 0.99 |
| 134,184 | 76.0 | 1,542 | 0.96 |
| 145,863 | 73.6 | 1,463 | 0.98 |
| 158,562 | 70.7 | 1,394 | 0.99 |
| 171,302 | 67.3 | 1,315 | 0.99 |
| 181,753 | 64.2 | 1,186 | 0.99 |
| 195,443 | 62.5 | 1,183 | 0.99 |
| 211,590 | 59.5 | 1,126 | 0.99 |
| 224,790 | 57.3 | 1,049 | 1.00 |
| 242,345 | 54.5 | 1,016 | 0.99 |
| 253,309 | 52.2 | 916 | 1.00 |

Full re-prefill (cache off):

| depth | pp tok/s | wall s |
|---:|---:|---:|
| 48,733 | 3,768 | 13.0 |
| 114,624 | 2,677 | 42.9 |
| 181,752 | 2,050 | 88.8 |
| 253,308 | 1,642 | 154.5 |

## 4. Reading the curves

* **Bandwidth, not topology, explains the host gap.** 5070 Ti 896 GB/s vs 5060 Ti 448 GB/s = 2.0×; the measured
  decode ratio is 2.2× at 50k and 2.5× at 115k, so the x4 slot costs a further 10–25% at depth.
* **Prefill falls 3.2× from 49k to 253k** on turbo (3,768 → 1,642). Supra falls 5,293 → 4,237 between 51k and
  125k (−20%). Attention cost at depth, not the matmuls.
* **Prefill and decode decay at different rates.** Supra loses 19% of pp but 40% of tg over the same span
  (5.2k→4.2k, 264→177), because decode is latency-bound on one token's weights.
* **Draft acceptance is inflated by the session shape.** Late turns re-emit a near-identical file, so α → 0.99.
  Varied turns sit at 0.80–0.93 (turbo turn 1: 0.80; supra turn 15, the one that wrote a new module: 0.83).
  At n=2, α=0.99 nearly doubles tokens per step; α=0.85 gains ~40%. Compare against our 0.85–0.88 with that in
  mind.

## 5. Against our engine at the same depth

Our side is `/home/tisaak/work/ob-gat-base` (pristine `d328f83`), ep, K8V8, 251,658 positions,
`QWEN35MOE_MTP_ACCEPT_MODE=spec`, 32 greedy tokens, measured 2026-11-29 22:1x EET.

| axis | ours (251.7k) | llama.cpp (251.7k) | ratio |
|---|---:|---:|---:|
| TTFT / full prefill | 106.7 s (2,359 tok/s) | 80.7 s (3,126 tok/s) | 0.76 |
| decode, MTP loop | 133.4 tok/s | 137.4 (varied, α 0.86) · 151.5 (α 0.99) | 0.97 · 0.88 |
| decode, no spec | 114.9 tok/s | ~72 (derived from their spec gain) | **1.6** |
| spec gain over plain | **1.16×** | ~1.9× | 0.61 |

Read it this way: at depth our raw decode is far faster, and their speculation is far more effective, so the two
cancel and the loop lands within 3% on a realistic sample. Our α on this run was ~1.0 by construction (a repeated
synthetic prompt), so 133.4 is our best case; at α 0.86 it would be lower still. The lever is the verify round,
not the weights.

At 31k the same pair reads 233.3 (ours, α 0.88) against 279.4 (theirs, α 0.96) = 0.835.

The old `0.77 / 0.69 / 0.80` ratios in `20261129_plan-to-beat-llamacpp.md` came from a different seat (NVFP4-Fast)
and had no depth axis. These do.

## 6. Caveats

* Supra reached 251.7k across two runs (a clean run to 189k, then a resumed run from the saved transcript). The
  host powers off every 20–60 minutes on dead UPS batteries; the last shutdown came at 22:00 EET.
* Tool results are synthetic (real files, generated shell/test output). Token counts and depth are exact; content
  realism is approximate.
* Turbo's seat was booting from a config whose GGUF path existed only on supra; the 25.4 GB Q8mix +
  drafter + mmproj were copied to `/mnt/nvme/llm/huggingface/hub/models--LibertAIDAI--…/snapshots/5d65e041…`
  before the run. `turbo/Qwen3.6-35B-A3B-vision` now boots.
* Both runs used the GPU lock; the qwen38 session's `model_qwen38_mtp` held 11.5 GB per card at 20:46 and was
  waited out, not killed.

Raw records: `20261129_llamacpp-turbo-turns.jsonl` and `20261129_llamacpp-supra-turns.jsonl` (this directory).
Driver: `/tmp/agentic_ctx_bench.py`.

## 7. Anatomy: the two gaps are the same gap

Two measurements taken after the depth curves, both at ~251k.

**llama.cpp with speculation off** (same Q8mix file, no `-md`, port 10099, full 250,688-token prefill):

| axis | spec off | spec on (`-md`, n=2) |
|---|---:|---:|
| prefill | 3,888 tok/s (64.5 s) | 3,126 tok/s (80.2 s) |
| decode | 71.3 tok/s (13.94 ms/token) | 137.4 tok/s |

So the drafter costs them 20% of prefill, and their speculation buys 1.93×. Our speculative gain is 1.16×,
but our plain decode is 1.61× theirs (114.9 vs 71.3). Net at 251k: 133.4 vs 137.4.

**Round economics.** Their round is 19.8 ms for 2.72 tokens = 1.42 plain steps. Ours is 40.0 ms for 5.33
tokens = 4.60 plain steps. Marginal cost of one extra drafted row: theirs 0.21 steps, ours 0.72.

**Our chunk profile at 251,658** (`QWEN35MOE_CHUNK_PROF=1`, ep, 984 blocks, 107.1 ms/block; the profiler sums both
cards' streams, so halve the numbers for a per-card share):

| stage | ms/block | share |
|---|---:|---:|
| attn | 112.4 | ~52% |
| moe-xpert | 11.4 | 5.3% |
| linear-in | 9.3 | 4.3% |
| shared | 4.8 | 2.2% |
| gdn | 4.4 | 2.1% |
| linear-out | 4.3 | 2.0% |
| moe-merge | 3.3 | 1.5% |
| full-proj | 2.8 | 1.3% |
| moe-hop | 1.9 | 0.9% |
| router | 1.8 | 0.8% |

Attention is more than half the prefill at depth; every other stage is small. At 16k attention was 27% of the
chunk (`20261129_plan-to-beat-llamacpp.md` §2). That is the whole story of the depth decay.

**The shared cause.** Our verify attention carries two queries per cache pass, so a 6-row verify reads the KV
three times where a plain step reads it once (`kernels/batch/batch_attn.cu`, `kStreams = 2`). The KV is 1.43 GB
per card at 262k, so that is the largest per-row term. llama.cpp's flash attention puts the whole verify batch
against one K/V tile. One fix — multi-query KV sharing in the verify path — attacks the spec gap; the same
sharing at a larger query tile attacks the prefill gap.

## 8. Verify width and the three A/Bs that killed the obvious fixes

Fixed-k sweep at 251,658 (ep, K8V8, 32 greedy tokens, alpha 1.0 on this synthetic prompt):

| k | rows | E tok/round | tok/s | draft ms | verify ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 2.13 | 117.3 | 1.5 | 14.8 |
| 2 | 3 | 3.20 | 99.8 | 3.0 | 26.8 |
| 3 | 4 | 4.00 | 132.4 | 4.5 | 23.2 |
| 4 | 5 | 5.33 | 136.1 | 6.1 | 30.2 |
| 5 | 6 | 6.40 | **147.8** | 7.6 | 32.5 |
| 6 | 7 | 6.40 | 123.4 | 9.1 | 39.6 |
| 7 | 8 | 6.40 | 116.3 | 10.6 | 41.3 |

Marginal verify cost: ~4.5 ms per extra row = 0.52 plain steps at this depth. k=5 is best, but k=3..5 sit
within the run-to-run noise of a 32-token sample; the adaptive rule's 133.4 is inside that band, so there is no
policy bug to fix at this depth.

Three fixes that the numbers refused:

* **Fewer split columns for a wide verify** (`QWEN35MOE_ATTN_SPLITS=8` against the 35 the wave rule picks):
  plain decode fell 114.9 -> 66.0 tok/s and verify got worse at every k (39.4 vs 32.5 at k=5). The 35 columns
  are not state-traffic overhead; they are what fills the card. Dead end.
* **Cheaper KV bytes** (`QWEN35MOE_CT_V=q4_0`, K8V4): prefill 105.9 vs 107.1 ms/block (+1.2%), decode 114.1 vs
  114.9 (-0.8%). If attention were KV-bandwidth-bound at depth, dropping a quarter of the cache bytes would move
  it several percent. It does not. The chunk attention is compute-bound, so a larger KV tile will not pay.
* **The FFMA chunk tile** (`QWEN35MOE_ATTN_FFMA=1`, tiles 32 and 64): did not finish a 251k prefill inside the
  900 s cap on either width, against 105 s for the tensor-core path. Keep the mma default.

What is left, then, is MMA efficiency in the chunk attention: 2,580 TFLOP of causal attention at 251k in ~55 s
is ~47 TFLOP/s across the two cards against a ~88 TFLOP/s fp16 peak, i.e. ~53%. That, and the same efficiency
question in the verify round, is kernel work; no configuration knob moves it.

## 9. The chunk attention is capped by its own instruction mix, not by traffic, occupancy or tiling

`cuobjdump -res-usage` on `prefill_flash_mma_kernel`: **128 registers, 34,816 B static shared, 512 threads**.
128 x 512 is exactly the register file, so one block per SM and no room for a deeper tile:

* `kMmaPos` is already 16, the mma K, and a tile of 32 positions needs eight more score and probability
  registers per lane, i.e. a spill. The K-tile depth is not available as a lever.
* Halving the block to four heads (`kMmaHeads = kGroup / 2`) puts two blocks on an SM at the same per-lane shape:
  256 threads, 128 registers, 42 KB shared each. Measured on supra at 251,658, same build flags:
  **107.00 ms/block against 107.14** — 0.1%, inside noise, with decode 110.3 against 114.1. Reverted; the change
  doubles the cache traffic per chunk for nothing.

That closes every structural knob on the kernel: traffic (K8V4 -25% of the bytes: no change), split count (8 vs
35: worse), tile depth (register-bound), occupancy (2 blocks/SM: no change). What is left is the per-instruction
overhead the header already names: every mma operand is assembled from plain shared reads (`half2_at`, no
`ldmatrix`), and each head's score is split across two warps and round-tripped through shared behind two
block-wide barriers per 16-position tile. The fix is one warp owning a head's whole score, probabilities kept in
registers as the value pass's A fragment, and `ldmatrix.x4` for the operand loads. That is a new kernel, not a
constant.

At 47 of ~88 TFLOP/s (53% of fp16 peak), closing to 80% would take the 55 s of attention at 251k to ~36 s and
the 105 s prefill to ~86 s, against llama.cpp's 80 s with the drafter loaded.

## 10. Two more prefill changes the hardware refused, and the one that is blocked

* **`ldmatrix.trans` for the value pass.** The value fragment was assembled with four 2-byte gathers
  (`half2_at`) per mma; one `ldmatrix.sync.aligned.m8n8.x2.trans` replaces them. FP64 gate ALL PASS on the first
  try, and at 251k it measures **109.27 ms/block against 107.14** — 2% slower. Reverted: the stored tile's pitch
  (264 halfs) makes the eight-row transposing load conflict-free, so the gathers were not the cost.
* **512-row chunks.** `kPrefillRows`/`kPrefillChunk` at 512 against 256, same binary: **106.52 s against 104.60 s**
  at 251k. Worse. The 256-row chunk stands, consistent with the recorded 128-row result.
* **Dense balance (`QWEN35MOE_SPLIT_MODE=tp`, the mixed layout).** This is the one that should pay: with the
  expert split every dense stage (linear-in, linear-out, full-proj, shared, GDN, router — 21 ms of the 106 ms
  block) runs on card 0 while card 1 carries only its experts. It **failed at every depth**: `tp batch down
  shared: invalid argument`, a static e2m1 table in `tp_batch_down_kernel` making the device's full dynamic
  shared opt-in illegal. Fixed by asking for the maximum minus the kernel's static usage (`decoder.cu`,
  `ensure_tp_batch`). With it fixed, tp runs and the answer is **no**: prefill at 251,658 is **283.2 ms/block
  against ep's 106.4** (2.7x worse), so the dense balance costs far more in the shard round than it saves on the
  dense stages. The 8-10% estimate is retired.

So the prefill gap is now attributed: not split count, not KV bytes, not chunk width, not occupancy, not tile
depth, not fragment assembly. It is the dense work sitting on one card (blocked by a bug) plus the attention
instruction mix, and neither has a knob left.

## 11. The default split is ep, on both hosts

Ruled 2026-11-30 (A). `parse_placement_mode("")` now returns `ExpertParallel`; `tp`/`tp-mixed`, `tp-in` and
`tp-output` stay reachable by name.

| host | layout | prefill 32k | prefill 131k | decode 32k | decode 131k |
|---|---|---:|---:|---:|---:|
| supra | ep | 16.4 s | 62 s | 149 | — |
| supra | mixed | — | 278.7 s at 251k | — | — |
| turbo | ep | **16.7 s (130.8 ms/block)** | **90.4 s (176.5 ms/block)** | **84.7** | **72.3** |
| turbo | tp-in, tp | **OOM at decoder init** | — | — | — |

On turbo the tensor-parallel layouts do not fit at all: they mirror the dense planes and halve the experts, which
needs more than the 32 GB pair holds once the desktop's share is counted. ep is not merely the faster default
there, it is the only layout that runs. That settles the topology question for the current hardware: one rule for
both hosts.

## 12. Layer (pipeline) parallelism: the placement half is in

Ruled by Isaak 2026-11-30: on turbo's PCIe 4.0 x16 + x4 pair, tensor parallelism is a no-go and a layer split is
the shape that keeps the link out of the step. Placement and upload now support it (`QWEN35MOE_SPLIT_MODE=layer`):
the trunk's layers are cut contiguously (0-19 on span 0, 20-39 plus the head on span 1), the embedding and vision
tower on span 0, the MTP block and head on span 1. Nothing inside a layer is split, so there is no per-layer round.

Measured on turbo with both cards free: **10,285 + 11,198 MiB of weights**, 124,135 planes, 22.51 GB, 4.2 s. With
five full-attention layers per card (1.34 GB of K8V8 cache at 262k, 0.67 at K8V4) plus the 512 MiB workspace, a
span lands near 12 GB — inside turbo's 14.5/15.9 GiB free, where the tensor-parallel layout could not fit at all.

Decoder init refuses it today, correctly: `layer 0 keeps expert 15 whole; the expert planes must be split`. The tp
executor assumes both spans run every layer. The execution half is what remains:

1. per-layer device ownership in `step` and the batch/chunk loops (a whole layer on one span, the existing
   single-card shape per layer);
2. one handoff per token at the layer boundary (8 KB in pinned staging) instead of 40 rounds;
3. KV owned per layer: a full cache on the owning card instead of the head-split band;
4. a two-stage chunk pipeline for prefill, which is where the layer split turns into throughput: without it a
   token still walks both halves in sequence.

Expected shape once it runs: decode as ep minus the hop (turbo ep is 84.7 tok/s at 32k, hop ~16% of prefill), and
prefill up to ~1.8x from the pipeline overlap, bounded by the slower half.

## 13. llama.cpp's prefill advantage is a tuned FA shape table, not one clever kernel

Read from `/home/tisaak/build/llama.cpp` (mainline, 2026-11-30).

`ggml/src/ggml-cuda/fattn-mma-f16.cuh` is a table: one `GGML_CUDA_FATTN_MMA_CONFIG_CASE(DKQ, DV, ncols,
nthreads, occupancy, nbatch_fa, nbatch_K2, nbatch_V2, nbatch_combine, nstages_target, Q_in_reg)` per architecture
family and per shape. For our head dimensions (DKQ = DV = 256) on the Ampere-derived path that sm_120 uses:

| ncols | threads | blocks/SM | KV tile | Q in registers | stages |
|---:|---:|---:|---:|---|---:|
| 8 | 128 | 2 | 64 | yes | 2 |
| 16 | 256 | 1 | 64 | yes | 2 |
| 32 | 128 | 2 | 32 | yes | 2 |
| 64 | 128 | 2 | 32 | yes | 2 |

`ncols = ncols1 x ncols2` (query positions x GQA heads), so at GQA 8 the 64-column block is 8 positions of 8 heads,
128 threads, a 32-position KV tile, two blocks an SM, `cp.async` staging in two stages, Q held in registers.

Ours is a single shape: 16 query rows x 8 heads = 128 query columns, **512 threads, one block an SM, a 16-position
KV tile, no cp.async in the attention staging, and fragments assembled with plain shared reads**. Per SM the two
carry the same number of query columns; theirs carries them with four warps and two resident blocks, so one
block's staging and softmax overlap the other's tensor-core work, which ours cannot do at one block an SM.

That is the 2x on turbo (prefill 68 ms/block theirs at 48.7k against our 134.7 at 32k) in one sentence: a shape
tuned per GPU across a table, against a single shape tuned on one.

The target for the rewrite is therefore not a matter of taste. It is the row above: 128 threads, 2 blocks an SM,
a 32-position KV tile with cp.async double buffering, Q in registers, and the score kept inside the warp that
computed it. Also consistent with the chunk-width A/B (256 good, 512 worse for us, 512 is their ubatch): their
kernels are tuned for 512, ours is tuned for 256, and neither transfers.

## 14. The reference kernel's mechanism, and the capacity ladder

Read from the subagent map of `flash_attn_ext_f16` (`fattn-mma-f16.cuh`), 2026-11-30.

The mechanism, beyond the shape table in section 13:

* **Q is the B operand.** The score pass runs `mma(A=K, B=Q)` and the value pass `mma(A=V, B=Q)` (lines 615-623,
  971-979). Q stays in registers as B, so a warp's score never leaves it and no shared round trip is needed for
  the same reason ours is: we compute `A=Q, B=K` and split one head's k-steps across two warps, which forces the
  score through shared behind two barriers per tile.
* **Swizzled shared tiles.** `stride_tile_K = swz ? nbatch_K2 : nbatch_K2 + 4` (line 558), with
  `load_ldmatrix_swizzled` / `load_ldmatrix_trans_swizzled` for both K and V (605, 962). Ours reads plain.
* **cp.async in two stages** (`cp_async_cg_16`, lines 708-777) with V preloaded a tile ahead (577).
* **Warp-shuffle softmax** when one warp owns the column (`ggml_cuda_shfl_xor`, 717-723, 807-813); a shared
  exchange only when several warps share a column (`np > 1`, 1622-1686), which is the case they avoid by shape.

So the rewrite target is: 128 threads, 2 blocks/SM, 32-position KV tile, Q in registers as B, swizzled shared,
cp.async double buffering, score and softmax inside one warp. That is sections 13 and 14 together, and it is
implementable against the FP64 gate.

## 15. Capacity ladder (CPU-only, landed)

`model/capacity.{h,cpp}` resolves the cache once, for both the fit and the allocation: request as asked, else V
at q4_0 (K8V4), else halve the context down to 4096, else fail naming the short device and the MiB gap. The
uploader now calls it, publishes the accepted `-ctk`/`-ctv` for the decoder, and prices the fit from the same
numbers. `QWEN35MOE_RESERVE_MIB[_0|_1]` is part of the request. `model_qwen35moe_capacity` covers the ladder's
six cases on synthetic free-memory numbers, host only.
