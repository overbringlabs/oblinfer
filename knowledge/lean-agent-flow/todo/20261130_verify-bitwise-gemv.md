---
id: T-20261130-02
date: 2026-11-30
status: slice 2 CLOSED — battery 9/9, unify B-vs-C 0 (hidden-bits 0/600 too), sanitizer 0 errors;
mma default-ON shipped (088c6c6); residual mid-idx35 pair flip narrowed to snap-rewind, e-nr-mid
probe + ship-config battery running on supra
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

## Slice 2 VERIFIED 2026-12-01 (post-crash session)

Battery: ALL 9 runs RC=0, zero fail lines — b-load, b-gate, b-gate64, b-gate64gb, b-rate ALL PASS
(ids-exact short rows stable ~140.9 tok/s chunk-8; batch 103.5 / chunk 154.6 tok/s ingest), b-audit
clean, b-depth64 at 117k: **spec stream identical to greedy (first diverge -1)**, spec 45.67 tok/s
E=2.20, greedy 38.81, a-tally 22/14/0 (turn-boundary tie window, known regime). b-bits: width-invariance
PASS x3 (bf16/fp8/nvfp4), scalar-vs-batch FAIL x3 = documented standing property (L-20261129-04), not
regression. unify probe (600 positions): **B-vs-C = 0 — batch n=1 is BITWISE vs batch n=4 at model
level** (the structural contract, confirmed end to end); A-vs-B 17 = the scalar family delta stands as
expected; rates A 42.9 / B 56.0 / C 130.1 tok/s → batch1-as-plain-decode is the slice-3 route.
Queued: sanitizer re-chained (first attempt died: `compute-sanitizer` not on bare-ssh PATH — run by
absolute path from /usr/local/cuda*/bin, marker SAN2-DONE), mid-window k-curve re-anchor running now
(e-k4mid/e-k3mid/e-k3ses, marker REANCHOR-DONE; e-k3mid 05:21 and FLASH-DONE 23:15 were STALE pre-crash
files that fooled the first monitor — lesson: rm the marker in the writer before launching, never trust
a marker older than the chain), flash depth re-anchor (e-flash64, marker FLASH-DONE recreated today).
Serve-k decision re-checks against banked k=4 73.81 > k=3 72.03.

## Re-anchor update 2026-12-01 ~16:3x: mid-window identity FLIPS under new bands (k=4mid RC=1)

e-k4mid (fresh bands, ids-mid, chain=4, default scalar greedy): 66.52 tok/s E=2.75 (24 rounds),
**FAIL spec-stream-identical-to-greedy, first diverge idx35** (spec=279 vs greedy=449 — common tokens,
near-tie profile). Banked pre-slice-2 row was 73.81/E2.87/ALL PASS on the OLD stream. This is the
documented scalar-vs-batch family gap (1.2e-4 logits, L-20261129-04) finally landing inside argmax —
exactly the exposure D-20261130-01 was raised to kill; the banked PASS rows were tie-lucky, not
structural. b1anchor queued (e-k4midb1/e-k3midb1, QWEN38_DECODE_BATCH1=1): if identity goes green there,
the flip is proven scalar-family and slice-3 (batch1 as plain decode) ships the fix. NOTE: a monitor
event quoting "e-k3mid 72.03 diverge:52 RC=1" was an ARTIFACT (no such lines on disk; that was the
banked old-band row shape leaking through whitespace-tokenized dedup) — k3mid still running; trust the
files. My watch scripts now use line-safe comm-based dedup.

## b1 RETRACTS the scalar-family story — gap is spec-machinery vs sequential (2026-12-01 ~17:2x)

e-k4midb1 + e-k3midb1 (QWEN38_DECODE_BATCH1=1, identity should be family-clean): **still FAIL at the
exact same idx35, same pair 279-vs-449, spec stream byte-identical to the scalar-plain runs.** Both
plain families agree with each other; spec is deterministic across all four runs. => the ~1e-6 input
difference lives in the SPEC STATE MACHINERY (round reseed via batch_hidden stash / snap-window
restore_rows / draft-chain handoff), NOT in attention shape families. Unify's B≡C (token-level) never
tested it: arm C runs clean windows, no restore/stash/replay. Rates confirm batch1 ships anyway
(greedy 48.23 vs 40.96 = +18%; spec unchanged 66.44). k3ses ALL PASS shows the gap is tie-luck-
exposed on the mid window only — a sub-token-flip-class delta, not a large error.
Instruments running/queued: e-k4mid-dump (DUMPW rounds<100 — which row-a m[] emitted 279), slice2-
unify-bits (QWEN38_UNIFY_BITS: memcmp hB[t] vs hC[t] at EVERY position — does window-row output hidden
differ bitwise from sequential step hidden where tokens agree), e-k3ses-shapes / e-k4mid-shapes
(mma-shape rows: does the old-band PASS behavior + 73.81-class rate return), e-stage-{FFMA,FLASH}
(why flash pp is -4.6%), sanitizer --error-limit=0 retry.

## Margin audit 2026-12-01: identity is tie-luck-bounded in EVERY shape config — now measured

QWEN38_SPEC_MARGINS (top1-top2 logit gap per verify row + per plain step; getters decoder.h
batch_logits/step_logits; the first merge_gap read DEVICE pointers on host -> segfault, fixed with
993KB copy-first scratch). Mid window, family A(plain)-vs-B(pair verify) at the flip slot L+35:
**spec margin 0.0046, plain 0.0233** — both arms' global minimum margin is exactly there (typical
M32=10.8). Deep scalar-vs-batch logit delta is ~1e-2 class (boundary hidden deltas measured 0.4-3.0
via SPEC_BITS scalar run; the b1-mode SPEC_BITS run was an artifact — acts_.x is stale under
step_batch routing, do not trust that log) — larger than the margins -> argmax flip. e-k4mid pair and
e-k4midb1 pair both flip at 35 by this mechanism; the pair-vs-pair bitwise unify result (0/44) does
NOT cover the spec harness's restored/stale-row asymmetries.
SHIPPING config (mma-ON + scalar plain): same audit gives spec min **0.0325 @L+35**, plain 0.0226,
ALL PASS 73.12 — the same famous tie, cleared by ~1.6x the family delta. Verdict for the record: the
ids-exact gate passes on margin-luck everywhere; the risk instrument from now on is min-margin-per-
corpus vs per-config family delta (both printed by one run). Structural (luck-free) identity would
need plain==verify same-chain bitwise INCLUDING the spec harness asymmetries — parked as mechanism
curiosity; no shipped config depends on it. Batch1 ship decision (slice 3) must run THIS audit on
b1xmma before defaulting.

## Route A CLOSED 2026-12-02: batch1 is the serving default, grid fully re-banked

Clean-rebuild rerun (h-k4mid, timeout-wrapped) reproduced the pre-hang values EXACTLY
(72.37 / 48.32 / 138.6 s / ALL PASS) => the 13h spin was stale-object ABI skew from incremental
rebuild after the Decoder member add, NOT an engine defect (lesson addendum updated). Final grid:
battery all green incl. P1 rows post step_residual(); pp 398 @117k / 432 @60k; tg 55.5 @117k /
72.4 @60k; margins 0.23/1.13 (~10x the family delta). Slice 3 remainder = P1 chain-family stats
audit (drafter seed provenance only, non-blocking). Route C (inkling EP baseline) in flight.

### Gate evidence (kept for the record)

b1-margins (production defaults, zero pins beyond ids, QWEN38_DECODE_BATCH1=1, mid): ALL PASS
identity -1; spec min margin 0.0369 / plain 0.0547 at L+35 (2-3x the ~0.02 deep family delta);
eager greedy 47.82 tok/s (+18% vs scalar 40.96), spec 70.91 unchanged. Graph-vs-eager decided
(eager wins, prior leg); the P1 mixed-family flag is drafter-stats bookkeeping only — verify stays
exact. Fp4Mma probe rejected in between (f563970: no rate win, e2m1 act-quant collapses margins to
0.0026) — act-quant is the poison, tile-rate is not. Batch1 flips to default on the decode path;
battery + k-rows re-anchor after; then C (EP/KV-split per D-20261201-02).

Probe-bug ledger for this leg (all mine, all caught by data): shapes-mixed unify depth runs (mma
default poisoned the instrument), stale acts_ capture under b1, device-pointer host scan segfault,
samepass boundary-checkpoint clobber (arm reordering fixed), and the pkill self-kill x2 — recorded
once each, patterns added to watch-script habits.

## VERDICT: mma rows clear the flip — serving default flips to shapes-ON (reseed theory retracted)

e-k4mid-shapes (mid, chain=4, SHAPES=1, abs bands): ALL PASS, diverge -1, 74.39 tok/s E2.87/23r —
matches banked 73.81/E2.87/23. Grid: mma-verify passes identity in 2 windows x 2 chains x both band
regimes; pair-verify fails only mid-idx35. So the tie at 60083 falls inside the pair-vs-mma row delta,
and my reseed/state-path theory is RETRACTED — the spec stash/restore machinery is exonerated. The
width-bitwise property slice-2 built is still the determinism substrate (n=1 pair walk + band
anchoring stand, unify B-vs-C=0 unchanged), but it is not what the identity gate needs; mma's own
width behavior can be measured directly (n=3 vs n=4 rows on same prefix).

Plan: default mma-shapes ON at n>=2 (flip the gate polarity in code: pair remains the n=1 shape —
b1 ships under a dedicated identity run b1xshapes, not before); four-query stays off (it never fired
at serve depths; keep as bench-only). Re-run full gate battery on the new default, re-bank headline
rows (mid k4 74.39 > k3 — serve k=4 holds), then continue ranked route (bf16 wire, R4 n=1-mma as
enabling work only if b1xshapes demands).

## Ship-config grid re-banked 2026-12-01 ~18:0x (mma default, absolute bands)

Battery 9/9 RC=0 ALL PASS on the rebuilt binaries (b-load/gate/gate64/audit/depth64/gate64gb/rate +
m3/m3b wire). k grid, ids-exact gates all green: mid k=4 **74.39** (E2.87) > mid k=3 **72.76** (E2.24)
> ses k=4 **52.47** (E2.20, 30 rounds; banked 53.82 pre-slice-2 = same stream, ~2.5% regime noise).
llama.cpp tg bar 49.90 @117k: LEAD PRESERVED (+5.2%), mid-window 74.4 vs its ~49.9-slope. Serve-k=4
stands. Slice-3 gate: **e-k4midb1x (batch1 plain + mma verify, mid) ALL PASS 74.59** — batch1 ships
pending the P1 chain-family probe (drafter stats, not identity). Session window never flipped in any
shape config; mid-idx35 belongs to pair-n>=2-verify rows only (NR probe adjudicating snap-rewind vs
row-delta). Remaining: e-nr-mid, fence A/B (v4 vs v4b).

## Slice 2 CLOSED — sanitizer + bits

compute-sanitizer memcheck on the attn4 unit (pair-default binary): **84/84 checks, ERROR SUMMARY 0**
— slice-2 geometry sound (L-20261129-03 satisfied). Unify hidden-bits: **0/600** — window-row trunk
hiddens bitwise vs sequential steps; the pair walk is STATE-level width-invariant, stash/snap WRITE
paths exonerated. Residual suspect for mid-idx35 (pair-verify flip, dump: round 12 m[3]=279 after
round 11 a=2 commit): the restore READ path (restore_gdn_row snapshot rewind) — the one step the
clean-window unify arm never exercises. Probe: QWEN38_MTP_NORESTORE (per-round checkpoint + live
replay, inert by default) queued as e-nr-mid after shipcheck.

## NR adjudication: snap-rewind EXONERATED too — and my bits probe was in the WRONG REGIME

e-nr-mid2 (mid, pair rows, checkpoint+replay bypassing restore_gdn_row): SAME flip at idx35, pair
279-vs-449 => the snapshot READ path is not the delta source. Two probe bugs found en route: (a) the
forced per-round checkpoint_gdn() clobbered the samepass boundary snapshot, corrupting the GREEDY arm
(diverge@1 red herring, fixed by arm reordering 44df326); (b) the engine fallback path is sound (2k
control ALL PASS). THE BIGGER CORRECTION: unify's hidden-bits 0/600 ran at init cap n+8=608 with NO
prefill — bands 27, positions 0..600. The serving grid is max_pos 262144 => bands 11398 at depth
60048+, i.e. a totally different (block,split) partition. Width-bitwise was NEVER proven in the deep
regime at model level; the attn4 unit proves it for attention rows with synthetic cache content, but
60k-token real GDN/conv state was only ever probed shallow. splits_at == attn_splits_ always
(decoder.h:372) so pair-verify and scalar decode DO share grids (23) and mma uses 70 — tie-luck
analysis stands (mma clears the tie by differing less, or differently, from 23-band sequential — the
depth bits probe decides which). Now running: unify PRE=60000, MAXPOS=262144, BITS=1, N=64 in band 5
— if B-vs-C shows deep-regime bit divergence at pair rows, slice-2's deep-grid invariance has a hole
to hunt (conv-scan or partial-combine under wide bands); if 0, the 279-vs-449 gap lives in the
verify-vs-step non-attention paths and the hunt moves there.

Two depth runs (two-instance and single-instance) printed 44/44 differ @maxabs 1.88 — BOTH were shape-
mixed: the ship rebuild made mma the default and unify's C arm ran n=4 windows on MMA rows (70-split
grid) vs B's pair n=1 (23) — a designed delta, not a finding; my own default change poisoned the
instrument. With QWEN38_MMA_OFF=1, single-instance (one prefill, boundary restore, 44 positions at
the band-5 deep regime): **hidden-bits 0/44, tokens A-B 0, B-C 0** — pair n=1 == pair n=4 window rows
bitwise at depth with real 60k-token state. Slice-2 invariance CONFIRMED in the serving grid.
Residual contradiction to hunt next: e-k4mid's round-12 m[3]=279 vs scalar 449 at idx35, given row
answers are width-bitwise — but NOTE the unify arms feed ids-FILE continuation while spec_depth feeds
model-GENERATED continuation: the streams past 60000 differ, so the invariance test above does not
cover the flipped round's exact token path. Next instrument: spec_depth-internal bits (memcmp spec
stash-row vs plain step-chain hidden per commit boundary at the SAME positions, MMA_OFF) — either
localizes the first state/bit divergence or proves state equality and pins it to the row math.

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
