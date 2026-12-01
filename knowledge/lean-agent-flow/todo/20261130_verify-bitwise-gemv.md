---
id: T-20261130-02
date: 2026-11-30
status: open
trigger: D-20261130-01 — the MMA 117k depth row flipped at the EOS-cluster tie; the identity gate rides logit
  margins because step_batch (verify) is not bitwise vs step() (greedy) by construction
areas: [gpu, qwen38, correctness]
question: What does it take for spec verify to reproduce the step chain byte-for-byte, so prefill/round
  engine classes stop mattering for served ids?
---

# Verify-vs-step bitwise: the structural fix under the identity contract

## 2026-12-01 UPDATE — mb-M5 inverted the design (reviews/20261201_gap-collation-adversarial-ranking.md)

Batch GEMVs are **bitwise width-invariant** (row0 at n=8 == n=1: bf16/fp8/nvfp4 all PASS); every
scalar-vs-batch pair fails bits (L-20261129-04 stands). The route is therefore NOT "make batch twins
match the scalar kernels" (option a, expensive, forever-two-implementations) but **option b: plain
decode adopts the batch kernels** — `step()` runs `step_batch`-family primitives at n=1 so verify rows
and decode rows share one accumulation order by construction. Gate first: measure batch-vs-scalar SPEED
at n=1 (T-20261126-02 parked exactly this: the batch HEAD was 0.238 ms slower at n=1); the width-invariance
arm in test_qwen38_batch_gemv_bits now locks the property. Attention merge trees still differ n=1 vs n>1
(batch_attn.cu:402-425 vs :429-471) — the verify side must run the n=1 branch per query, or an n=1 mma
fragment must be built FIRST so the shape choice costs nothing (R4 correction). Graph path: capture
refuses step_batch (decoder.cu:1142) — decide graph-vs-rewrite explicitly.

## Why this is on the critical path, not a perf nicety

Every "ids exact" row we bank this week (P0, P2, p3b-fix-c64, c64gb, flash depth) passes because no
near-tie happened to land inside the perturbation gap. The gap is real and measured: batch GEMVs delta
the scalar chain at 1.2e-4 maxabs on logits (L-20261129-04), and the attention pair/mma verify shapes
reduce in different orders than the n=1 decode split too. Consequences queued behind this:

- MMA prefill (+38% short, +26% at 117k) — blocked: its f16 staging flipped an EOS-cluster tie at idx5.
- bf16 exchange wire (the next tg lever, 45 -> 72-class) — will perturb MORE than MMA did; shipping it
  on today's structure is a guaranteed dice game.
- flash mma-tiles — same class of exposure.

## Plan (inventory -> canary -> fix the top terms, in order of delta size)

1. **Inventory** (no GPU): list every kernel pair step()-path vs step_batch-path at Shape27:
   fp8_gemv vs fp8_gemv_batch; bf16_gemv vs bf16_gemv_batch; nvfp4_gemv vs nvfp4_gemv_batch (head);
   decode_attn vs batch_attention_pair (splits 23 vs the decode split-K, partial combine order);
   rms_norm_rows vs norm_rows_any vs scalar norm; rope; conv/gdn steps (already bitwise: gdnbit unit);
   silu/gated-norm elementwise (expect bitwise). Record the reduction structure of each side.
2. **Canary** (extends kernels_qwen38_batch_gemv_bits): same weights/rows through BOTH forms, bitwise
   compare per row, print delta per op on real packed spans — the ranked fix list falls out of it.
3. **Fix, biggest first**: batch kernels replicate the scalar accumulation ORDER per row (same warp split,
   same FMA chain direction). Weight traffic is unchanged (the x-staging win survives); only per-row
   lane mapping must match. Attention: align the verify splits to the decode split schedule OR make
   decode adopt the pair combine order — measure which direction costs no rate before rewriting.
4. **Re-gate**: depth rows rerun (Ffma, MMA, flash, flash+MMA). When ALL are bitwise-stable against the
   greedy chain, the prefill engine becomes a free perf choice and D-20261130-01 unlocks.

## Slice 2 LANDED 2026-12-01 (c27af75) — kernel side green, battery running

Absolute bands in all four sites (batch pair/four/mma, decode_attn :543/:747, prefill_flash :309/:445);
n=1 routes through the pair walk (stream 1 dead) — the legacy decode-shape else-walk + `if (n==1)` tail
shuffle merge deleted from batch_verify_kernel, merge loop unconditional kStreams rounds. four-query and
mma shapes env-off by default (`QWEN38_VERIFY_SHAPES` gate at batch_attn.cu:1373/1394). attn4 unit gains
`width_identity()`: 84 checks all PASS incl. row0 bitwise n=1 vs n=4 at {4096, 11390, 11400, 131072}
(band edge 11399 at 23 splits, depth 262144) — pre-fix those arms diffed 5.9e-7..1.4e-6 at first element.
fp64 accuracy arms unchanged; rate tables stable (pair n=1..4 same GB/s as before at 16k-131k rows).
Remaining for slice 2 close: model battery (b-* on supra, re-anchor: bands move the token stream once),
unify probe (scalar decode vs batch n=1 — now SAME band grid, shape twins, expect near-zero DIVERGE),
compute-sanitizer memcheck on the attn4 unit (geometry change, L-20261129-03). Then slice 3 = MTP chain
family unification (batch1 ships when P1 probe goes green).

## Slice 2 design (2026-12-01, from d-k4 follow-up): ABSOLUTE-BLOCK attention splits

Width-uniform m[] without R4's per-query tax. Today both sides derive split width from a count that
includes the window: batch_attn.cu `count = args.pos0 + args.n; per_split = ceil(count/splits)`
(pair ~400, four-query ~836, flash alike), decode_attn.cu equivalently from `pos+1`. Fix: one shared
schedule `B = ceil(max_pos/splits)`, blocks `[b*B, min((b+1)*B, horizon))`, horizon = pos0+t+1 for
row t in batch, pos+1 in decode. Then row t's partial set + combine order == a single step at that
position, FOR ANY n: identity becomes structural along axis B (unify5's 11/600), E becomes comparable
across k, and graph-for-batch1 loses its last numerics objection. Block-uniform staging is preserved
(the partition is still block-constant); cost is partial-state bookkeeping only. Work list: decode
pair/four/mma schedules + batch twins + prefill flash splits aligned + full re-anchor (one-time stream
change) + all gates rerun. Ship after slice 1's graph decision.

## Non-negotiables

- No gate weakening: the identity rows stay ids-exact; we fix numerics, not assertions.
- Rate check after every kernel touch (the batch kernels exist FOR speed — a bitwise-but-slow verify
  loses to llama.cpp; measure tg rows before/after, keep >=95% per L-20261128-05 discipline).
- compute-sanitizer on any geometry change (L-20261129-03), one lock acquisition per supra run.
