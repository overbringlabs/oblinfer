---
id: T-20261128-02
date: 2026-11-28
status: parked
trigger: Ruled 2026-11-29 (D-20261129-01, delegation): park behind the MMA verify row. Unparks when
  T-20261129-01 lands and the exchange term is still the biggest non-weight cost in the round; then
  flag + flip-rate report, decide on data.
areas: [gpu, qwen38]
question: >
  Should the exchange wire move from fp32 to bf16? It halves the byte-bound exchange term (~4.3 → ~2.2
  ms/token, est. 41.6 → ~45–46 at n=1) at the cost of exact parity: bf16 partials + fp32 accumulate do not
  reproduce the fp32 single-sum bit-for-bit, so ids can flip at argmax ties and the Phase-1/3 id gates
  (16/16 byte-identical) would need relaxing to a Hamming/rate criterion.
---

# bf16 exchange wire: half the round bytes, at a parity cost

The nsys table prices the exchange at 4.3 ms/token and proves it byte-bound (~31.7 MB/card/step at
~15 GB/s), not spin-bound. Wire dtype is the direct byte lever: fp32 → bf16 halves it. Plan §3 pinned
"fp32 wire, fp32 math" **for exactness** — that was a deliberate Phase-1 choice, not an oversight.

The trade: serving parity vs llama.cpp ids is the contract this whole engine was gated on (C-20261127-01
"the point is faster on the same product"). A wire change makes divergence probability ~1e-3/token at
argmax near-ties (measurable: count flips over the 16/16 anchor suite + a long sample). Owner decides
whether that's acceptable for ~+8–10% n=1 — noting Phase 4's batching divides the exchange cost by ~n
anyway (same rounds, ~4× payload → per accepted token it falls to ~1.5 ms), which may make this moot.
First cheap path unchanged: port the committed qwen35moe `staged_ring` (DMA, 4× faster at 20–139 KB) —
no parity cost, ~+2.3 ms — and re-measure before asking for the dtype call.

## Annotation 2026-12-04 (R-20261204-01 Finding 5) — the premise is measured false

This row's opening claim is that the nsys table "proves it byte-bound (~31.7 MB/card/step at
~15 GB/s), not spin-bound". Two problems:

1. It is internally inconsistent: 31.7 MB at 15 GB/s is 2.1 ms, not the 4.3 ms the row prices.
2. `bench_exchange` on the v12 ring `post_sum` measures **22.3 µs @3,072 B → 22.9 µs @16 KB — flat in
   payload** (`plans/20261203_beat-llamacpp_lever-portfolio.md`, probe slice Q2). Flat-in-payload is
   the definition of latency-bound. 176 rounds × ~22.5 µs = 3.96 ms/token, which reproduces the
   4.3 ms without invoking bandwidth at all.

So fp32 → bf16 halves bytes on a term that does not depend on bytes. The expected ~+8-10% n=1 does
not follow from this mechanism, and the parity cost (a ~1e-3/token flip probability against the
ids-exact contract) would be paid for nothing.

The lever that does move a latency-bound term is **round count**: `kRoundsPerToken = 352` vs
`kRoundsPerTokenSplit = 256` (`model/decoder.h:441-444`), i.e. 176 → 128 logical rounds under
`QWEN38_GDN_SPLIT=1`, worth ~1.08 ms/token (~+8% greedy tg derived) and already measured at +3.6%
eager / +10.4% spec tg. That is D-20261203-02, and it is accuracy-free on greedy (bitwise-equal
across configs at every window).

Also note this row's "port the qwen35moe `staged_ring`" first-cheap-path has been overtaken: the
bf16 DMA pipeline (`post_sum_bf16_dma`, 4-chunk D2H/H2D, 26-28 GB/s) landed in Wave 2 for the
chunk-pair path, and decode rounds still go through fp32 `post_sum` (`decoder.cu:519-525`) because
`round_bf16` gates on `n >= 32 * HIDDEN`. Recommendation: re-price against D-20261203-02 or close;
do not execute as written.
