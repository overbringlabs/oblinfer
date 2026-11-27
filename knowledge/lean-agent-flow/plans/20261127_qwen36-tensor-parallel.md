# Qwen3.6-35B-A3B — from expert-parallel to tensor-parallel decode

Owner's bar: match or clearly beat llama.cpp at every depth. Measured on supra, 2× RTX 5070 Ti, decode only:

| depth | ours (EP, no spec) | llama.cpp Ornith (TP, MTP n=2) | ratio |
|---|---|---|---|
| 12k | 142.0 tok/s | 292.6 | 2.06× |
| 32k | 136.9 | 293.0 | 2.14× |
| 192k | ~107 | 172.1 | ~1.6× |
| prefill | 150 | 6,300–6,900 | ~42× |

## Why tuning cannot close it

At 12k a token is 7.3 ms for 2.1 GB of weights and 0.15 GB of KV. That is **344 GB/s of effective read**, against 1700 GB/s of combined ceiling. llama.cpp moves the same bytes in 3.4 ms — 617 GB/s effective.

The cause is not the kernels. It is expert parallelism on two cards with no P2P:

- Each card owns a disjoint expert set, so the pair reads 2.1 GB *between* them but the step waits for the slower one.
- Because the router runs on card 0, every layer needs the ids and weights to reach card 1 and the partial back. Four host-visible steps per layer, 160 per token.
- Measured: **1.7 ms/token of pure wait** at 1k, and card 1 is busy **11.9%** of the token (nsys: 3,840 launches, 0.82 ms of a 6.9 ms token).
- The batch path cannot be captured as a graph, so the hop is host-visible in the verify path too — which is why a 2-token verify costs 1.64× a token and speculation buys 1.07× instead of llama.cpp's 1.89×.

llama.cpp gets both cards reading useful bytes at the same time, with the only cross-card traffic being an activation-sized collective inside a captured graph (`ggml-cuda.cu:1364-1484`; graph at `:2980-3174`).

## The change: split every weight tensor across the two cards

Tensor parallel, single stream, activations replicated. Per weight tensor pick the split dimension by what feeds it:

| tensor class | split dim | cross-card operation |
|---|---|---|
| GDN `in_proj_qkv`, `in_proj_z`, `out_proj`, attention `q/k/v/o`, `gate_up`, `down`, `shared_expert`, `lm_head` | **output rows** (`ne[1]`): card 0 owns rows 0..N/2, card 1 the rest | or **input rows** (`ne[0]`): each card computes a partial over its half, then one sum |
| norms, residuals, elementwise | replicated, no traffic | none |
| embeddings | vocab split (rows) with an all-gather of the row block, or replicated if VRAM allows | 4 KB per token |

Two viable layouts, and the choice is decided by measurement, not taste:

1. **Output-row split.** No reduction after the matmul; each card owns half the output vector. The next op that needs the full vector (the following matmul's input) requires an **all-gather** of 8 KB.
2. **Input-row split.** Each card computes a partial over its half of the input; requires an **all-reduce** of the 2048-float output, 8 KB, once per matmul.

Per layer a Qwen3.6 block has 6–8 such matmuls (GDN: in_proj_qkv, in_proj_z, out_proj; attention layers: q, k, v, o; MoE: gate/up, down, shared), so **~240–320 collectives per token**, each 8 KB. Total traffic 2–2.5 MB/token, which at PCIe 5.0 x8 is 0.1 ms of bandwidth — the problem is latency, not bytes: 300 collectives at 5 µs is 1.5 ms if serialised. That is why the collectives must be **graph nodes with PDL**, not host-issued copies: overlap is the whole trick, and it is also what llama.cpp does.

Also: with the tensor split, the router runs on both cards over its own half of the 256 experts and the logits are all-gathered once per layer (1 KB), which removes the "ids and weights to card 1" exchange entirely. The MoE becomes: both cards hold every expert's half-rows, each card reads ~0.28 GB/token, and the selected experts' partials are summed like any other matmul.

## Predicted numbers, and what they assume

Per token at 12k, if the two cards read their halves concurrently at 60–70% of the pair ceiling (1000–1200 GB/s effective):

| term | today | after |
|---|---|---|
| weights (2.1 GB) | 6.1 ms (MoE + dense) | 1.8–2.1 ms |
| KV (0.15 GB at 12k) | 1.4 ms | 1.4 ms (attention work follows in round 2) |
| collectives | 1.7 ms (hop) | 0.3–0.5 ms (graph-internal, overlapped) |
| **token** | **7.3 ms** | **3.5–4.0 ms → 250–285 tok/s** |

That is parity with llama.cpp's 293 without speculation. Speculation on top (verify step 1.05–1.15× at n=2, α 0.76) is 1.6–1.7×, which is where beating them comes from. Round 2's tensor-core attention then attacks the depth column, where 172 is the bar.

## VRAM

Unchanged in total (23.41 GB of weights), but now split per tensor rather than per expert, so the distribution is even by construction: 11.7 GB per card for weights, plus KV bands (1:1, ~1.4 GB each at 262k) and ~0.9 GB of workspace. 14.0 GB per card against 15.9 available.

## Order of work

1. **Placement + collectives.** Split every tensor by the chosen dim in `uploader/placement`, expose a per-tensor layout so the kernels know their row range and whether their output is partial, add one pinned collective primitive (sum or gather of 2048 floats) and the tests that prove a split matmul equals the unsplit one. No decoder changes.
2. **Capture-legal launches.** Make the banded single-token path capturable (no host device switch inside the launch path; reuse the existing child-graph splice), then capture the n-token batch path for n = 1..4 and 8.
3. **Integrate in `decoder.cu`:** the layer loop with the tensor split, the router on both cards, one collective per matmul inside the graph.
4. Round 2, attention: f16 MMA over the q8 cache with GQA packing and PDL, replacing the FFMA path at depth.
5. Round 3, prefill: ubatch GEMMs, 150 → 3,000+ tok/s.

Keep the expert-parallel path behind `QWEN35MOE_SPLIT_MODE=ep` for A/B; the default becomes `tp`. The scoreboard script (`/home/tisaak/work/cmp.py`) runs both engines at the same depths, so every step is judged against 293 at 32k and 172 at 192k.

## Split mode is a function of topology, not a preference

Neither scheme is the answer in general. The choice is derived at init from what the box actually has, and the
first implementation must therefore keep both behind a switch and log which it picked and why.

Inputs the policy may use, all available before the first token: per-card DRAM bandwidth (memory clock x bus
width), per-card VRAM, the PCIe generation and width each card negotiated, whether the two cards share a root
complex or sit behind a PCH, and the card count.

The crossover, as best we can state it before measuring both on this model:

| condition | mode | why |
|---|---|---|
| matching cards, x8 Gen5 or better, model split fits evenly | **TP** | both cards read useful bytes concurrently, and the collectives are 8 KB graph nodes |
| a card behind a PCH or at x4 | **EP** | the collective count (240-320/token) is what a narrow link punishes; EP pays 40 exchanges instead |
| VRAM too asymmetric to halve every tensor (one card cannot hold its half) | **EP** | expert granularity is the only placement that fits |
| three or more cards | **EP**, or TP within a pair and EP across pairs | EP's communication does not grow with card count; TP's does |
| many sequences batched (serving, not single stream) | **TP** | per-matmul collectives amortise over the batch, per-layer staging does not |

Two boxes in this house exercise different rows: supra is matching cards at x8 Gen5 with symmetric VRAM, so **TP**;
turbo is two 5060 Ti with one card behind the X570 PCH at x4, where the 240-320 collectives a token are the risk and
EP may win. That is the second data point, and it is the reason the switch exists rather than a rewrite.

The hybrid case is also open and was ranked highest in the earlier topology work
(`todo/20261124_split-topology.md`: hybrid 111 / EP 91 / PP 61): TP for the dense, attention and head tensors where
the activations are small and hot, EP for the routed experts where the join can be hidden behind the next layer's
dense work. Measure it after both pure modes exist; do not assume it.

## Verdict on pure tensor parallelism, measured (2026-11-27)

Implemented and correct — ids identical to expert parallelism, sanitizer clean — and **1.19–1.30× slower at every
depth**, so it never becomes the default:

| depth | EP tok/s | TP tok/s |
|---|---|---|
| 4096 | 155.8 | 120.6 |
| 12288 | 140.3 | 113.5 |
| 32768 | 133.0 | 108.6 |
| 258048 | 97.8 | 74.1 |

The decomposition is the useful part. With the 170 collectives switched off, TP runs a token in **4.35 ms** against
EP's 6.29 (229.7 tok/s): the split weights are worth **−1.94 ms** and the exchange costs **+3.79 ms**. A pinned round
trip measures 16.24 µs eager and 25.47 µs captured — capture is *worse*, because the child node serialises the four
transfers where the eager path posts both halves together. Second, independent defect: a half-width row is half a
warp's outstanding bytes, so split kernels read 285 GB/s per card against EP's 366.

So the exchange is not bandwidth (4.46 MB of partials is 0.2 ms of PCIe) but four transfers, two add kernels and an
event chain per round. **The architecture question is therefore: can one round cost 4–6 µs instead of 16–25?** A
round that cheap would put TP at ~5.2 ms against EP's 6.29 (+21%), and with the output-axis layout — full-width
reads, one concat per matmul instead of a sum — more than that.

Being measured now, in `bench_exchange.cu`: today's four-transfer round; a D2H-only ring with the peer half read
inline by the consumer kernel; the same with the wait done device-side on a pin flag; a mapped-zero-copy variant;
and 2–3 ring slots to test whether depth amortises the cost. Gate: the winning variant must pass a max-|diff| check
against a host reference — speed does not rescue a wrong round.

If 4–6 µs is reachable: finish tensor parallelism with the output-axis layout and cheap rounds, then the accept loop.
If it is not: EP stays, and the remaining path is attention on tensor cores, batched prefill, and speculation, which
lands near 200 at 32k against llama.cpp's 293 — a real gap that no amount of tuning inside EP closes, because EP's
dense path uses one card's bandwidth where llama.cpp uses both.

## Round state after the ring and the head split (2026-11-27)

Both landed and are committed. What they change in this plan:

- The exchange is no longer the reason tensor parallelism loses: **5.4 µs a round at 8 KB with three slots**
  (11.7 for the four-transfer form), exact to 0.0, capture-legal per card, and a gather form for the output-axis
  layout. At the production shape the marginal cost is 2.5 µs at 2048 floats, 7.6 at 12288. The epilogue form is a
  measured dead end (200–1000 µs), so a matmul writes to device memory and `post_sum` moves it.
- The attention premise in this document was wrong: the kernel reads q8_0 at **555 GB/s** and bf16 at the 849 rope,
  so it is compute-bound, not bandwidth-bound, and the 1.75 ms tail was the peer's SplitStates crossing host memory
  at link speed. Splitting **KV heads** instead of positions removes it and is worth **+7.6% at 258048**
  (97.38 → 104.69 tok/s) and **+9.5% at 98304**, bit-identical.

So the remaining order is unchanged but the numbers moved: the ring integration into the decoder (three slots on
three streams — 9.2 µs at today's single-stream shape, which is 1.56 ms a token, still above the 1 ms gate), then the
output-axis layout, then the accept loop.

## Tensor parallel is the default (2026-11-28, `ed9c56e`)

The head partition turned out to be cleaner than this document assumed: the pack is **16 query heads over 2 KV
heads**, 8 per KV head, not 24/4 — so card d owns query heads [8d, 8d+8) and KV head d, one each, no remainder. The
cache splits one head per card with **nothing crossing the link**: no q, no new row, no state, no output half, and
the per-layer `kTpMid` broadcast is deleted rather than moved, because `o_proj`'s input plane is already exactly one
KV head's query heads.

| depth | ep tok/s | tp tok/s | tp attention term | ep attention term |
|---|---|---|---|---|
| 1024 | 158.5 | **166.2** | 0.78 ms | 0.71-1.56 |
| 32768 | 144.7 | **158.8** | 1.03 | 1.27 |
| 98304 | 126.8 | **141.2** | 1.60 | 1.96 |
| 258048 | 104.4-108.0 | **118.7** | 2.95 | 3.28 |

Direct A/B at 258048 on one binary: bands off 92.7 → head plan 118.5 (+28%), attention 5.60 → 2.95. VRAM is now
symmetric as well: 2.87 GiB free per card at 258048, against 1.44 / 5.70 under ep. The default follows the topology
rule, with `QWEN35MOE_SPLIT_MODE=ep` kept for an unequal pair, a card behind a PCH at x4, or VRAM too asymmetric to
halve every tensor.

## Why prefill is two orders of magnitude behind, in one line

Prefill is the decode path. A prompt is ingested by calling `step()` once per token, so each prompt token re-reads
all 2.2 GB of weights: at 1k, 6.0 ms per token, i.e. ~167 tok/s and 1 TFLOP/s of useful work. llama.cpp packs 512
tokens into one ubatch, reads the weights once per ubatch and runs GEMMs on tensor cores: 7,100 tokens in 1.06 s is
~40 TFLOP/s. The 40x is the ratio of those two numbers, and it is a batching difference, not a kernel-quality one.
An investigation is running for the ranked hypotheses and the achievable target.
