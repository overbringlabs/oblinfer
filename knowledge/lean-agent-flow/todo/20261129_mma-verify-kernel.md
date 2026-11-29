---
id: T-20261129-01
date: 2026-11-29
status: open
trigger: next qwen38 speed step after the attn4 gate rows land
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
