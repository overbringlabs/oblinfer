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
