---
id: P-20261203-01
date: 2026-12-03
status: active
areas: [qwen38, inkling, serving, gpu]
question: What is the full ranked set of levers to exceed llama.cpp on BOTH pp and tg for the workhorse family?
---

# Beat llama.cpp — lever portfolio (paper phase; adversarial review before any code)

GO (Isaak 2026-12-03): "explore all possible options of exceeding llama.cpp in terms of pp AND tg —
this family of models is my workhorse. Use deepseek/deepseek-flash subagents to adversarially review
levers and ideas before investing into writing code."

## Ground rules for the review phase
- NO engine code until a lever survives adversarial review with a priced first experiment.
- Every lever row must cite its ledger evidence (file:line or row id); new claims need a falsifier.
- Do NOT revisit the kill-pools (end of §C and reviews/20261201 rows) without naming new data.

## Bars and current rows (measured, this rig: supra 2×5070Ti, PCIe x8/x8 no P2P)

| family | metric | llama.cpp | engine now | source |
|---|---|---|---|---|
| qwen38-27B | tg @117k real session, spec | **49.90** | **61.40** flag / 55.61 default | GDN battery logs + b-rows |
| qwen38-27B | pp @117k cold, TP2 | **1760** (M1-validated server log) | **~389-440** (mma+flash+k128; +13.1% flag) | R2 addendum + STATE head |
| qwen38-27B | tg short (k2/1k) spec | ~49.9 class (shallow 79-82 was real-prefill artifact) | 110.33 (k2 flag) | M-rows |
| inkling-2-mini | tg @250k spec | **NO BASELINE ON RECORD** | 316.3 (7.33 tok/verify) | R-20261203-01 |
| inkling-2-mini | pp @3072 / @250k | **NO BASELINE ON RECORD** | 3190 / 2722 (hop parts=8 shipped) | R-20261203-01 |

## A. qwen38 tg levers (spec user-visible tok/s; bar 49.90 beaten — extend + make structural)

| # | lever | est. | status / evidence | first action |
|---|---|---|---|---|
| T1 | **Path unification batch-family** (item 5): batch1-plain adopted (measured +28.6% raw, b-b1-depth), axis-A dies; axis-B = attention width-uniformity (unify4: 2.3%/1.8% flip base rates, unify5: ties not corruption); MTP chain-family unification pending (b-b1-gate slice 3 FAIL recorded); batch-gemv n=1 lag 410 vs 556 GB/s = geometry rework | the STRUCTURAL unlock: spec==plain bitwise by construction; retires the tie-luck class for BOTH configs; unlocks T7 + engine-class invisibility (mma/fp4 prefill without ids tax) | reviews/20261201 (item 5, unify4/5, b-b1 rows); ~L effort | decide graph-vs-eager for batch1 (M8 killed prefill graphs; eager +30% already wins); then n=1-mma-first verify shape |
| T2 | **GDN-split default flip** | +10.4% spec tg, +13.1% pp measured (this plan 20261202) | DONE+verified, opt-in by D-20261203-01 — flip gated on T1 (tie re-roll was the blocker) | flip env + re-anchor battery rows AFTER T1 lands |
| T3 | **bf16 exchange wire** | pp ~+3-8% (re-priced post-gateup, remaining wire ~43% of old) | T-20261128-02 park; ~9.4 GB/s slope, 68% fence of the 244KB round | with L13 survivor: fold 4× membar.sys/thread -> one fence pair (~1 ms/step ceiling) |
| T4 | **x-staged / multi-row GEMV** (row 4) | tg ceiling ~0.6 ms/token | NOT STARTED; policy D-20261129-01; dummy-LDG cost-add probe is the discriminator | 40-min ncu/kernel probe on supra |
| T5 | **dp4a integer-dot GEMV** (L11b) | tg, to DRAM floor ~−5.4 ms/token verify share | NEW QUALITY CLASS (e2m1x2 exactness argument on record); kernel probe only | small standalone bench vs shared nvfp4_gemv 556.8 GB/s |
| T6 | **Device argmax→embed remnant** | +0.2-0.4 ms/round | round-2 remnant; last host round-trips | fold into T1 graph work |
| T7 | **Adaptive-k (window-aware)** | +5-10% at depth REGIMES (k=3 wins turn-boundary windows, k=4 mid) | revival sanctioned by d-k4 ("both instruments now exist"); per-depth tally + fixed w=3 dispatch exist | run the two-regime curve with the tally; cost = a trigger, no new kernel |

## B. qwen38 pp levers (bar 1760; honest destination was 450-560 — review must say if that's the last word)

| # | lever | est. | status | first action |
|---|---|---|---|---|
| P1 | **MmaF16 in-situ utilization** (bench tiles DO 48.6-62.8 TF/s; engine rows do not) | the whole distance 450->1760 is here or nowhere | round-2 conclusion "no missing opcode class after fp4 kill" — UNVERIFIED claim, review target #1 | per-stage nsys post-flip vs bench rows: staging? waves? K-order? x-residency? |
| P2 | **Width ladder UNDER mma** (n2-m1a/b was NULL on Ffma; +25% ceiling re-opens under mma) | +8-25% pp | explicitly re-opened by n2-m1 verdict note | kChunkRows 128->192/256 CHUNK_TIME rows @16k post-flip |
| P3 | **flash-mma completion** (partial landed; 2-card 512-row bench defect; window-alignment trap) | −22..−27% of depth row modeled; landed share unknown | L4 re-priced UP in round-3; STATE head counts "flash-mma L4 flip (335)" as one of the three strikes | fix bench defect, sweep @98304, measure residual stage share |
| P4 | **Attention re-layout (the qgate round analog of the GDN split)** | tg+pp wire, deletes a round/layer on 16 attn layers | plan 20261202 "Explicitly NOT in scope... applies LATER, one layer class at a time" | M+ ; reuse the 3a-3d pattern incl. the head-run gather |
| P5 | **axpy collapse + n-row elementwise** | +2-5% pp, bitwise, 2-line M6 canary | Tier A2 never run (M6 batch partial?) | swap axpy only, rerun prefill-only row |
| P6 | **Full Output re-layout + gather collective** (item 6) | removes ~493 tok/s wire ceiling; 6.09x bytes | REWORK verdict; L effort; partly realized by GDN split | re-derive the REMAINING bytes (qgate rounds, o_proj, down) before any build |
| P7 | **e4m3-k32 fp8 spans** (L9 shrunk) | span −5%..−9% | probe-first; no scale plumbing needed; new A-operand class | bench row vs current e4m3 per-tensor at dense shapes |

## C. inkling levers (no llama.cpp bar exists — that is itself the top finding)

| # | lever | est. | status | first action |
|---|---|---|---|---|
| I0 | **MEASURE THE BAR**: llama.cpp inkling-2-mini rows (tg @250k + pp @3072/@250k, TP2, cold) on the same harness as ab-llama3 | the mission is unverifiable without it | NOT ON RECORD anywhere in the ledger | one box session, house cookbook, no engine code |
| I1 | Hop-return depth: parts=8 shipped (+5.8% pp); next = overlap hop with NEXT visit's compute (double-buffer) | pp; 113.246 MB × 48 visits still serial-ish | scout #1 residual; sub-batch landed | nsys re-lap: what fraction of the 376 ms hop chain is now hidden? |
| I2 | attn second grid axis (CS=16 InvalidClusterSize) | +8-15% tg modelled | scout #2; = new kernel work | only after I0 says tg needs it |
| I3 | KV split 3/8 -> 4/8 | +~10% both, 262k fit risk | scout #3 | fit calc + model row |
| I4 | PDL edges post-capture | unpriced | scout #4; L13 says qwen38 pdl dead — inkling helper no-op in capture | price with one capture trace |
| I5 | Draft bytes off shared stream | +2-3% | scout #5 | price draft_ms on greedy |
| I6 | EP visit-schedule: 64/64 means every token touches BOTH cards' expert slabs — expert-pair affinity / LRU residency over the 283B... (hybrid MoE) | unknown; THE structural one | unexplored — no ledger rows | reviewer brief: is there a residency policy that cuts hop bytes? |

## Kill-pools carried (do NOT re-propose without new data)
qwen38: fill overlap, prefill graphs, w=5/48-row mma, 16-col gemv widening, copy-engine carrier,
f16 x-planes, staged-ring exchange, tree drafts (near-term), adaptive-k-as-shipped-kill (SUPERSEDED —
now T7), FP4-W4A4 dense (0.97x — killed round-3; inkling W4A4 also killed), wide-M-on-Ffma.
inkling: EP capture_switch, spec_threshold sweep, verify width>8, drafter onto GPU1, prefill graphs,
CS=16-as-env.

## Sequencing proposal (pre-review, to be torn apart)
1. I0 (bar measurement) + T1 decision (graph-vs-eager batch1) — both zero-code.
2. T1 unification completion (axis B + MTP family) — the unlock for T2 flip + P1/P3 classes.
3. P1/P2/P5 measurement batch (M-batch style, one box session).
4. Cheapest-priced survivors: T3/T5/T7, P3 completion, I1 follow-on.
5. P4/P6 (re-layout family) only if P1's in-situ gap analysis says wire/staging is the blocker.

## Reviewer deliverable format (all three passes)
Per lever: verdict SURVIVE/KILL/REWORK + one-line reason citing a file you OPENED (not this doc) +
first experiment with its runtime + expected delta. Then: (a) levers MISSING from this map,
(b) the top-3 sequencing corrections, (c) any claim above that contradicts the ledger — quote it.
