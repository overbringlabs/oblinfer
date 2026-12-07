---
id: P-20261207-03
date: 2026-12-07
status: proposed
areas: [qwen35moe, serving, gpu]
question: How to recover the 103.6 ms of rounds per 1024-row chunk block (31.5% of wall) given that
  the GDN/conv state carry and the KV window make chunk blocks strictly sequential?
---

# Chunk pipelining: the half-overlap schedule

## The measured ground (R-20261207-02 §2, ssh-turbo-32)

@105k, chunk 1024, tile default, turbo: 329.23 ms/block with rounds, 225.63 without (NOCOLL) —
rounds cost 103.6 ms (31.5%). The rounds are bf16 zero-copy: pack+publish+wait+add in one kernel,
per card, on the card's own stream. The wire bytes are real work; what is wasted is the SM sitting
in the spin while the link carries.

## The constraint that shapes the design

Blocks are sequential through: (a) the GDN WY state (registers-per-launch, carried by stream order),
(b) the conv1d history window, (c) the KV cache window (block k+1's attention reads k's rows),
(d) the residual stream x. So block k+1 cannot START its recurrence stages early. What it CAN do
before block k finishes: embedding, input norm, and the in_proj qkv/z GEMMs (they consume only
k+1's own ids and k+1's input-normed rows — no cross-block dependency). That is the overlap window:

```
block k:   [A: embed+norm+in_proj] [round A] [B: conv+GDN+out_proj+attn] [round B] [C: MoE] [round C]
block k+1:                          ^^^^^^^^^ can issue during k's B/C rounds ^^^^^^^^^
```

Stage A is ~15-20% of the 225 ms compute (embed + 2 norms + 2 GEMMs over 1024 rows) — the overlap
window is bounded by A's cost, not by the 103.6 ms. Realistic recovery: min(A, rounds-idle) ≈
25-40 ms/block → +8-13% pp. The map's "+20-30%" assumed full pipelining; the state carry caps it.

## The schedule

Two streams per card already exist (s_, s1_). Add a third role per card: the ROUND wire moves to
the copy engine via the staged path (pack kernel -> D2H memcpyAsync -> publish aux; wait aux ->
H2D memcpyAsync -> staged add). Then:

1. Host loop over blocks issues: A(k+1) on (s_, s1_) AFTER posting k's round-C partials and BEFORE
   consuming them — the staged H2D runs on the copy engine while A(k+1)'s GEMMs run on the SMs.
2. The state carry (gdn_state, conv_hist, kv window) stays stream-ordered: B(k+1) is enqueued only
   after k's chain completes on the same stream — no event games, CUDA's stream order IS the carry.
3. The pinned slot ring widens from parity-2 to depth-3 (A/B/C partials in flight at once).

## PRs

- **PR-2a (S, enabling, zero behavior change):** staged bf16 rounds — pack/unpack kernels +
  memcpyAsync halves, mirroring the f32 staged path (collective.cu:717-746). Bitwise identical by
  construction (same bf16 rounding at the same point, same add order). Gate: ids bitwise vs the
  poked arm + parity + one pp row (expect NEUTRAL alone — this buys the copy engine, nothing else).
- **PR-2b (L, the schedule):** split tp_chunk_trunk's per-layer loop at the A/B boundary; issue
  A(k+1) between k's round-C post and consume; ring depth 3. Gate: ids bitwise (the schedule moves
  no arithmetic), pp x3 both hosts, capacity boot at 262144.
- **PR-2c (S, only if 2b lands):** extend the window to the shared-expert GEMMs (also input-free
  w.r.t. the carry).

## The honest ask

+8-13% pp for an L-scale refactor of the chunk engine plus a new stream topology — after the
session that measured the map. This is the biggest remaining pp item and the most invasive.
Alternative uses of the same effort (from the map): NVFP4 drafter KV (S, tg-side), PDL probe (S,
decode-side). Recommendation: fund PR-2a only if 2b is going to be funded — 2a alone is a
measurable no-op; decide on the 8-13% number, not the 31.5% ceiling.
