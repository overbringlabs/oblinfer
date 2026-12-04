---
id: T-20261129-01
date: 2026-11-29
status: closed
trigger: Closed 2026-12-04 — MMA port landed 2026-12-01, and the remaining splits hypothesis was
  refuted by measurement (see the Result section). Reopen only with a new n=1-shape measurement.
areas: [gpu, qwen38, spec-decode]
question: How to cut the verify attention's arithmetic term so 258k spec passes llama.cpp's 79-82?
---

# MMA verify attention for the qwen38 dense pack

## Why (measured, not inferred)

- The FFMA four-query shape landed `375cc4c` at 0.926x of pair at 262144 rows — the byte-sharing
  term only. D's local numbers plus the supra table decompose the launch: n=1 (pure load pass)
  0.53 ms, n=4 pair 1.81 ms, so ~1.3 ms/layer/card is per-(query, head, row) FMA arithmetic that
  no lane remapping amortizes (512 FMAs per (row, head) — `batch_attn.cu` notes; llama.cpp wins
  this term with `fattn-mma-f16`, `fattn.cu:192-194`).
- At 258k the verify round is attention-dominated (~87 ms of 48-layer stream against a ~74 ms
  round at 28.24 tok/s fake-fill). Cutting arithmetic 8-64x is the only term big enough to pass
  80 at depth: target n=4 launch <= 0.9 ms at 262144 (pair 1.81), realistic 0.6-0.9.

## What exists to port (house precedent, same geometry)

- `src/arch/qwen35moe/kernels/attn/attn_mma.cuh` — 119 lines, **head-dim 256, identical to
  qwen38**. Dequant-to-f16 staging (`pack2`, `dequant_row`), m16n8k16 f16 asm
  (`mma_m16n8k16`), fragment layouts pinned to PTX 9.7.14 in the header comment, shared-tile
  pitch kDim+8, kTileK=16 positions. No ldmatrix — plain shared reads, so no transpose trap.
- `src/arch/qwen35moe/kernels/attn/decode_attn.cu` `decode_split_mma_kernel` (:671-730) — the
  working shape: one decoded KV row feeds 8 GQA heads through the M dim; score pass stages
  s_k[2][16][264] halfs, value pass gathers V^T via `half2_at`. Accuracy gate convention: mma
  paths are gated against the fp64 oracle at 2.4e-4-class bounds (f16 operand rounding), FFMA
  paths keep 1e-5 (`attn_mma.cuh` header).
- qwen38 side stays: split-K grid, `BatchSplitState`, `batch_attention_combine`, band windows,
  the q8_0-K/q4_0-V cache formats (`batch_attn.h`). Replace only the verify kernel (n=3..4).

## Design sketch (the implementer picks the final mapping)

- New `batch_verify_mma_kernel` in `kernels/batch/batch_attn.cu` (or `batch_attn_mma.cuh` beside
  it — prefer mirroring qwen35moe's split so both packs can share the primitives later; a
  cross-arch extraction needs the owner's OK, keep a copy first — YAGNI until two users exist).
- M dim = (head, query) rows of the pair+block: qwen38 GQA group is 3 (24 Q / 8 KV), PAIR=2 heads
  x n=4 queries = 8 rows; two KV-head groups per block = 16 rows — fully populated m16. Dead
  rows (n=3 -> 6 of 16 empty in that group) follow D's dead-stream rule: load a live row, mask
  in the merge.
- Staging loop: 16-position tiles from the cache (one `load_kv`-style pass per tile now serves
  all 16 rows), per-warp online softmax merge exactly as `decode_split_mma_kernel` does.
- Causal tail: rows past `pos0 + t` zero the score fragment lane pre-softmax (the value pass is
  masked by p=0, same as the FFMA kernel's `live` predicate).
- Dispatch ladder replaces the current boolean: mma when available, else four-query
  (`pos0+n >= 131072`), else pair. Keep `kVerify4Min/Max` shape; add `kVerifyMmaDepth` from the
  first rate table (mma should also be a loss at tiny widths — n=1 stays the FFMA decode path).

## Gates (non-negotiable, house standard)

1. fp64 oracle at the f16 bound (2.4e-4 class, cf. `attn_mma.cuh` comment), all KV combos,
   splits {1, 23}, n {3,4}, at 8192 whole-prefix and 262144 zero-padded-exact — extend
   `test_qwen38_batch_attn4.cpp` with an `mma` arm (it already drives pair and four).
2. flip-risk vs the four shape (max |diff| / rms) — must land at the same 1e-5 class; then the
   model-level ids gate at depth (`QWEN38_MTP_DEPTH=131072`, row pattern already in the queue
   script) must be spec-stream-identical to greedy, 0 row flips.
3. Rate on supra at 262144: n=4 <= 0.9 ms/launch (0.5x of pair); record n=1 regression check —
   the load floor must not move.
4. CUDA-graph compatibility: kernel swap is inside the captured stream (decode_graph), verify the
   ids gate twice (the b096ed6 pattern: eager = graph).

## Do not

- Do not chase the `kind::mxf4nvf4` block-scale mma (790 TFLOP/s probe, prefill todo) for the
  verify path first: f16 staging already kills the arithmetic term; fp4 operands would need the
  activation quantizer and change the accuracy gate for no needed gain.
- Do not touch the n=1 decode attention for this lever (it is the load floor, already ~1.2 TB/s
  asked-for at 262144).

## Annotation 2026-12-04 (R-20261204-01 Finding 8) — the port LANDED; the remainder is the splits rule

Filed by the headroom investigation. The brief above is kept as written; this records what actually
happened and what is left.

**Landed and default ON since 2026-12-01.** `kernels/batch/attn_mma.cuh` is the local copy of the
qwen35moe primitives (its header records why it stays a copy rather than a shared extraction: the two
packs have different softmax state shapes — one query per head there, n queries per head here).
`batch_verify_mma_kernel` is at `kernels/batch/batch_attn.cu:910`; the dispatch predicate is
`mma_shape()` / `batch_verify_wants_mma()` (`:1356-1370`), opt-out `QWEN38_MMA_OFF`. Measured mma/pair
at 23 splits: **0.652 @16384, 0.675 @32768, 0.774 @65536, 0.762 @131072, 0.762 @262144** — the win
holds at every depth, so `kVerifyMmaDepth = 16384` sits at the lowest measured row. Note the target
in the brief above ("<= 0.5x pair at 262144") was **not** met; 0.762 is what shipped, and it shipped
because it passed the spec-vs-plain identity gate in both banked windows while the pair-walk rows
flipped a tie at mid-idx35.

The sibling four-query shape stays **off** by default (`QWEN38_VERIFY_SHAPES`) — it breaks
width-bitwise identity, which the mma shape does not. Correctly parked; not a lever.

**What remains, and it is the bigger depth lever.** `model/decoder.h:414`:

```cpp
int splits_at(int /*pos*/) const { return attn_splits_; }
```

The depth argument is discarded. `attn_splits_` = `min(sm_count_/3, kMaxSplits)` = **23** on a 70-SM
card (`decoder.cu:386-391`), while `attn_splits_deep_` = `sm_count_` = 70 and is used only on the
verify path (`decoder.cu:1566`, `:1660`). So the **n=1 decode attention** (`decoder.cu:722`) and the
**MTP drafter's attention** (`mtp.cu:205`) both run 23 splits at every depth. The kernel-side comment
at `batch_attn.cu:1352-1355` already measured the cost of that and says the model side never caught
up: *"The splits sweep (0.912 ms at 70 vs 1.336 at 23) says the model-side wave rule should follow
the SM count once the ids-at-depth gate can run again (A/B via `QWEN38_SPLITS`, then bake into
`attn_splits_`)."*

**A contradiction to settle by measurement, not argument.** The "Do not" bullet above calls the n=1
decode attention "the load floor, already ~1.2 TB/s asked-for at 262144". R-20261204-01 derives
something different from the shipped numbers: greedy is 74.4 @1k vs 51.8 @117k `[M]`, i.e. +5.9
ms/token, while the KV bytes at 117k (16 full layers × 2 KV heads/card × 256 × 117,000 × ~1.59 B for
q8_0 K + q4_0 V) are ~1.52 GB/card, which is only 1.7-2.0 ms at 762-896 GB/s. That implies the deep
n=1 attention achieves ~258 GB/s, about **29% of DRAM peak** — not a load floor. The two claims can
be reconciled ("asked-for" counts requested bytes including L2 hits and over-fetch, and 1.2 TB/s
exceeds the 896 GB/s DRAM peak, so it cannot be DRAM-achieved), but only a measurement says which
reading is right. `QWEN38_SPLITS=70` is that measurement and needs no code.

Gate before baking in: split count changes the reduction order, so near-ties can flip. Under
D-20261203-01 that is a flip-distance/flip-rate measurement rather than a hard blocker, but per
L-20261204-01 it must cover more than one slice. Also note the partial-state buffer is sized by
`max(attn_splits_, attn_splits_deep_)` (`decoder.cu:1085`) and a `QWEN38_SPLITS` pin escapes the wave
cap, so VRAM grows with the pin.

## Result 2026-12-04 — the splits remainder is REFUTED, row closed

A/B run on supra, `model_qwen38_bench`, gen 64, greedy n=1, flock per run, 11 runs, logs in
`/home/tisaak/qwen38-par/splits-ab/`. Run-to-run variance <0.1% (20.30/20.30 ms, 20.53/20.55 ms).

| depth | splits 23 (wave rule) | splits 70 | delta |
|---|---|---|---|
| 117,000 | 49.3 tok/s (20.30 ms) | 48.7 (20.53) | **−1.2%** |
| 32,768 | 62.6 (15.97) | 61.0 (16.40) | **−2.6%** |
| 8,192 | 67.9 (14.74) | 65.4 (15.28) | **−3.7%** |

70 is slower at every depth and the loss grows as depth shrinks — the signature of combine-pass
overhead dominating once there is less KV work to partition. An explicit `QWEN38_SPLITS=23` pin
reproduced the wave-rule default (49.2 vs 49.3), confirming `min(sm_count_/3, kMaxSplits)` = 23 is
what ships.

The hypothesis in the annotation above was wrong because it transferred an **n=4 MMA verify**
measurement (0.912 vs 1.336 ms) to the **n=1 FFMA decode** path — and the verify path already
receives 70 through `attn_splits_deep_`. `splits_at()` discarding `pos` is therefore a dead
parameter, not a defect: both paths already sit at their separately-measured optima. **Do not retry
this without a new measurement on the n=1 shape.** See L-20261204-05.

Same run, positive result: `QWEN38_GDN_SPLIT=1` gives **51.7 tok/s @117k vs 49.3 default (+4.9%)**,
rounds/token **352 → 256** exactly as `decoder.h:441-444` says (retiring the "384→288" in
`todo/20261203_gdn-split-ship-bar.md`). In-situ round cost ≈ 10 µs inside a captured graph
(0.97 ms / 96 rounds), not the 22.3 µs the standalone `bench_exchange` reports — the graph amortizes
the launch. Also measured: weights are **11,226 MiB/card** (`23.54 GB crossed, 1861 tensors,
333 vision skipped`), putting greedy decode at **90% of the DRAM roofline @8k** and 73% @117k, so the
whole remaining depth prize is 1.37× and no config knob reaches it. Details in
`reviews/20261204_qwen38-pp-tg-headroom.md` Findings 6, 8, 11; host guidance in `/BUILD.md`.
