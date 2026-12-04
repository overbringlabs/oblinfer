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
| T2 | **GDN-split default flip** | +10.4% spec tg, +13.1% pp measured (this plan 20261202) | DONE+verified, opt-in by D-20261203-02 — flip gated on T1 (tie re-roll was the blocker) | flip env + re-anchor battery rows AFTER T1 lands |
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

---

# ADDENDUM 2026-12-03 ~08:3x — three adversarial reviews IN (deepseek/deepseek-flash, sequential)

Reviewers: 01a23ba3-d (qwen38 tg), 01a23ba4-7 (qwen38 pp), 01a23ba9-f (inkling + fleet). Load-bearing
rows re-derived against the files by the parent (batch_attn.cu:351-354 bitwise-slice-2, p3c 398-row +
k256-break, chunk.cu:590 axpy-landed, make_generator inkling-only, prefill.cpp:608 rowb=TOP_K*H*2
8-slot copy, attn.cu:1237 grid(cs,heads), llama.cpp LLM_ARCH_INKLING2 + llama-moe-cache.h + DSpark
export, prefill_gemm.cu block topology) — ALL HELD. Verdicts below SUPERSEDE the tables above.

## Corrected bars (pinned, no generation mixing)
| metric | llama.cpp | engine SHIPPED default | engine flag-opt-in |
|---|---|---|---|
| qwen38 tg @117k real, spec | 49.90 | **55.61 (+11.4%)** | 61.40 (+23%, opt-in) |
| qwen38 pp @117k cold TP2 | 1760 | **398** (f-ses4 prod row) | ~455 projected (flag +13.1% NOT re-measured on prod base) |
| qwen38 tg short (k2 2k) | no mid/short llama row on record | 110.33 flag / (mid 72.47 default) | — |
| inkling tg @250k / pp @250k | **NONE — llama.cpp SUPPORTS the arch** (LLM_ARCH_INKLING2 + DSpark export + moe-cache) — the bar is one CPU-side convert+run away | 316.3 / 2722 | — |
| STRUCTURAL FINDING | qwen38 has NO serving generator (make_generator = inkling only; apps/serve never mentions qwen38; spec loop lives in the test binary). "user-visible" for qwen38 is a BENCHMARK claim today. | | |

## qwen38 tg — corrected verdicts
- **T1 REWORKed**: slice-2 SHIPPED (n=1==n>1 pair bitwise, axis B pair-family CLOSED); graph-vs-eager
  DECIDED (eager wins); MTP slice-3 = drafter-stats bookkeeping, non-blocking. Remaining T1 =
  **n=1 mma fragment ONLY** (shipped default runs mma n>=3, pair n=1 — the unnamed shape-family delta);
  it directly gates T2. M, not L.
- **T2 gate re-worded**: flip blocked by measured THINNER tail (0.003 vs 0.037 at mid L+35 = ~12x
  higher flip rate, NOT "same class"). Gate = n=1-mma sub-item, or explicit operator acceptance.
- **T3 fence-scope fold** (~1 ms/step, +5%) separated from bf16 (+2-3% pp/~+5-6% tg); bench_exchange
  A/B first (15-30 min).
- **T4 RE-PRICED as the TOP tg item**: batch gemv n=1 = 410 vs scalar 556.8 GB/s — batch1 made it the
  default decode path; closing the gap = +8%, to 766 = +14% (−3.3..−5.9 ms/token). 40-min rows-per-warp
  A/B, no new arch. (Portfolio's "0.6 ms x-slice" understated ~5x.)
- **T5 dp4a**: demoted behind T4 (kernel NOT ALU-bound: fp8-vs-nvfp4 per-element parity 95%).
- **T6 KILL** (host needs the token anyway; eager path). New T8: **batch1 CUDA-graph capture** is the
  real remnant (+2-4%); new T9: **drafter cache-family parity** (fill-scalar vs warm-batch, b-b1-gate
  P1 FAIL) — changes acceptance silently; S/M. New T10: **exchange floor as tg term**: 288-384 rounds
  x 3-19 us = 4.6-6.1 ms/token (~25% of the token) — the round-count levers (qgate split +1.5%,
  out_proj +4%) are tg items, not just pp. New T11: **qwen38 serving generator** = prereq for the
  mission claim (M). New T12: **mid-window llama.cpp head-to-head** (S) — the 117k window degrades
  llama's own acceptance (E 1.97); "dominating" needs the mid row.
- **T7 adaptive-k**: +0-2% served (corpus artifact framing corrected; offline oracle on W/m dumps first).

## qwen38 pp — the physics ruling
- 1760 @117k needs **63.1 TF/s/card SUSTAINED** (the ledger's "45" omitted attention = 43% of FLOPs
  at depth — 1.47x error, correct every downstream claim). Engine in-situ: 14.3 TF/s/card. Best
  microbench tile: 62.8. **1760 = 100% of the best tile with every other term FREE.**
- Root cause found in code: **A (activations) re-read per row-block by every class** — one reason
  fp4==mma==ffma-class at ~0.24 ms and width-ladder NULL. The real lever = **A-resident tile rewrite**
  (+ warp-owned softmax attention, no score round-trip through smem barriers) — a NAMED KERNEL
  PROJECT (3-6 wks), not a lever row. Perfect P1+P2+P3+P4 tops ~700-900, NOT 1760.
- Verdicts: P1 REWORK (+40-70%, bench-first A-resident variant 60-90 min), P2 REWORK-scope (+5-10%,
  kChunkRows 256 = measured ids-break — bench-tile knobs only), P3 KILL-banked (already in 398),
  P4 SURVIVE-best-wire (qgate = 25.9% of wire, ~+4-6%), P5 SURVIVE-stale (+1-2%, axpy landed),
  P6 KILL (residual 5-7% for L + identity risk), P7 KILL (Fp8Mma wired, measured pp-flat).
- Missing rows: 2-chunk pipelining to hide the exchange (only fit for a 72.7 ms budget, M/L),
  wire TRANSPORT 9.4->~29 GB/s (fences outside tid==0, S), **post-flip CHUNK_TIME profile — the
  single biggest instrumentation hole (no current-gen stage shares exist)**.

## inkling — corrected verdicts (highest-EV section on the board)
- **I3 PROMOTED #1**: KV_SPLIT_SECOND_HEADS 3->4 = ONE CONSTANT; GPU0 shrinks 0.54 GB (fit risk was
  WRONG-SIGNED — re-derived: 4/4 = 2.15/2.15 GB), GPU0 is the attn pacer; +5-12% pp, +2-4% tg. 1 h.
- **I1 REWORK+PROMOTE**: hop returns ALL 8 slots (rowb=TOP_K*H*2) though only ~half are GPU1-owned
  (moe.h shard comment) — **2x waste verified in code**; compaction = bitwise +11-20% pp (~3050 at
  250k); per-token partial sums +18-28% (needs numerics ruling); next-visit double-buffer impossible
  (moe_sum->y2_ data chain). 1-day patch + 20-min nsys re-lap.
- **I2 KILL** (depth delta of the whole round 2.6 ms ~= KV DRAM floor 2.8 ms — attn is AT the wall;
  the +8-15% model was arithmetically impossible). **I4 KILL** (unpriceable under graph trace; <=2%).
  **I5 KILL** (serial by data dependency, not streams). **I6 KILL as posed** — experts are ALL
  resident VRAM (6.9 GB/card, 4.48 MB/expert verified vs model_data shapes), no cache to manage;
  llama.cpp's moe-cache is THEIR host-RAM fallback, not an advantage. Byte SHAPE is the lever -> I1.
- **NEW inkling tg top lever** (was missing): context-independent ~20.6 ms/round runs expert GEMV at
  **~32% of DRAM** (4.3 GB/round vs 4.8 ms floor) — moe.cu grouped tiles with ~1.5 pairs/expert;
  that is where inkling tg lives, not attention. "316 near its own ceiling" = framing error (retire
  the PROGRESS phrase).
- **I0 = CPU gate first**: convert BF16 thinkingmachines/Inkling-2-Mini (NOT the NVFP4 pack — u8
  planes are not weights) -> Q4_K_M + DSpark GGUF (~49 GB download + conversion, half-day, no lock),
  then one 3-h GPU window for the full cell matrix (cold/incremental x pp/tg x spec on/off, -sm both,
  n_cpu_moe recorded). Pre-registered thresholds in reviewer report: tg>=316 => behind; pp>=2722 =>
  behind; n_cpu_moe>0 rows = footnote, re-run 131k.

## Fleet strategy (all three reviewers converge)
1. qwen38 tg: WON at default; finish n=1-mma (T1') to make it STRUCTURAL (ids-exactness) and unlock
   the T2 flip; fund T4 first (40-min probe, +8-14%).
2. qwen38 pp: NOT a lever list — one decision: fund the A-resident-tile + fattn kernel project
   (3-6 wks, ceiling ~700-900, STILL short of 1760) or concede cold-pp explicitly and re-anchor the
   mission on inkling + tg. (Ruling asked below.)
3. inkling: where this quarter's pp win lives (I3 1 h + I1 1 day = ~+18-32% pp modeled) and where the
   BAR IS UNMEASURED — I0 first, its CPU gate needs no lock.
4. Shared-investment claim AUDITED: near-zero transfer (A-resident=none, wire transport=none — inkling
   already 29 GB/s, fences=none); ONE dividend: x-staged GEMV in kernels/dense ~ +3% inkling tg.
5. Kill-pool audit: all holds except (a) staged-ring -> SPLIT (fence-fold survives), (b) "k=4 optimal"
   is UNPROVEN (k=5 row = w=6 replay artifact), (c) "w=5/48-row mma" kill rests on contaminated bench
   rows, (d) adaptive-k stays dead-but-retestable via the offline oracle.

## EXECUTION LOG 2026-12-03 ~09:3x — A/yes/yes IN, three pre-run corrections (parent-verified)

1. **I3 IS ALREADY SHIPPED**: KV_SPLIT_SECOND_HEADS = 4 since 0b4804a (11-25); both reviewers read a
   stale value (scout said 3/8, pp-reviewer 5/3). kVkHere/kVkThere = 4/4 in prefill.cpp:38-39.
   The 316.3/2722 rows ALREADY RUN 4/4. I3 closes as no-op; its "+5-12%" was spent months ago.
   (Review-value stands on GPU0-pacer mechanics — future 5/3 vs 4/4 A/B only if hop math changes.)
2. **R2 = NO DOWNLOAD**: the llama.cpp bar is LIVE ON SUPRA ALREADY — /DATA/llm/Inkling-2-Mini-UD-
   IQ4_XS.gguf + /DATA/llm/dspark-Inkling-2-Mini-Q8_0.gguf + /DATA/llm/llama-server_unsloth, exact
   serving flags in /DATA/llm/config.yaml inkling-2-mini-dspark (draft-dspark n-max 3, q8_0 KV,
   q4_0 draft KV, -b 1024 -ub 512 -sm layer, fa on, cache-ram 0, 262k ctx). The config description
   claims "pp 29/tg 59" — I0 measures whether that shorthand is 2.9k/59. Maya entry claims pp ~3000
   / tg ~90-100 — a second live prior worth a row. BF16 conversion stays descoped (not needed for
   the bar; IQ4_XS is the served quant).
3. **I1 premise CONFIRMED in code** (prefill.cpp:595-600 comments: both GDDR buses stream routed
   pairs, 113 MB row-return = T x TOP_K x H x 2 = ALL 8 slots, merge maps via pair_dst lists).
   Compaction design note pending the exposure lap.
Tmpfs constraint banked (C-20261203-01): turbo ~/.cache+/tmp AND supra /tmp are RAM — bar artifacts
go to /home/tisaak/inkling-bar/ on disk.

## Rulings REQUESTED (Isaak) — ANSWERED 2026-12-03 ~09:2x: R1=A, R2=yes (moot — see correction 2), R3=yes

### I0 BAR MEASURED (2026-12-03 ~18:0x, supra, llama-server_unsloth 0.12.042/b12588, exact
### inkling-2-mini-dspark flags, UD-IQ4_XS + draft-dspark n=3, layer split, q8_0 KV, medians of 3)

| cell | llama.cpp inkling | engine (banked, synthetic-fill) | engine/bar |
|---|---|---|---|
| cold pp @8k | 1938 | ~3190 @3k | (1.6x) |
| cold pp @117k | 1384 | — | pending same-text row |
| cold pp @250k | 1038 (1065 spec-off) | **2722** | **2.6x** |
| tg @250k spec ON (shipped profile) | **17.75** | **316.3** | **17.8x** |
| tg @250k spec OFF (their best) | **41.0** | 316.3 | **7.7x** |
| tg @8k spec ON | 61.6 | ~355 @4k | ~5.8x |
| incremental turn (250k cache + 1.5k delta, cache-ram 8192) | pp-delta 686, tg 15.2 | — | pending |

Headline findings: (1) their DSpark draft is NET-NEGATIVE at 250k (17.75 vs 41.0 raw) — the served
config.yaml profile ships the slower arm; the server log explains why (set_token_state 2304-vs-6912
mismatch against the dspark state). (2) Their incremental path (cache hit) is SLOWER per token than
cold pp (686 vs 1038) — cache+kv-offload+layer-split overhead dominates. (3) The engine beats the
bar on EVERY measured cell by 1.6x-17.8x on banked synthetic rows; same-text engine rows in flight.
(4) Maya entry prior (pp ~3000/tg 90-100) still unmeasured — one lock unit away.
Pre-registered thresholds: tg bar >=316 = behind -> actual 41 best: PASS. pp bar >=2722 = behind ->
actual 1038: PASS. **INKLING EXCEEDS LLAMA.CPP ON BOTH METRICS AT DEPTH, measured, first pass.**
Artifacts: /home/tisaak/inkling-bar/*.json + run.log + server logs (disk).

### ENGINE SAME-TEXT ROWS + hop exposure measured (2026-12-03 ~19:3x, build-h4 = head incl. b64ed49)

Identical calibrated text through each engine's tokenizer (id counts EQUAL both sides):
| prompt | engine pp | engine tg (tok/verify) | llama bar pp / tg-on / tg-off | lead |
|---|---|---|---|---|
| 8,174 | 4181 | 225.4 (2.7) | 1938 / 61.6 / — | 2.2x pp, 3.7x tg |
| 116,823 | 3914 | 238.7 (3.8) | 1384 / — / — | 2.8x pp |
| 251,578 | **3305.9** | **117.4 (1.6!)** | 1038 / 17.75 / **41.0** | **3.2x pp, 2.9x tg-best, 6.6x tg-served** |

1. **Banked 316.3 @250k tg was a corpus artifact** (main.cpp-repeat fill lets the drafter ace
   self-repeating text: 6.1 vs 1.6 tok/verify real). Honest inkling tg ~= 117 at 250k on real code
   text - STILL beats llama 2.9x (their best) / 6.6x (their served profile). PASS stands, multiplier
   corrected. No other pack affected (qwen38 rows use real-session ids).
2. Hop exposure post-compaction MEASURED from the hop8 trace (size-signature filtered): returns
   14.16 MB/visit at 28.7 GB/s (wire saturated), DtoH ~24 ms + return-side HtoD ~47 ms over ~850 ms
   prefill wall -> ~8% residual. Further overlap work worth <=8% -> I1-FOLLOW PRICE CLOSED,
   deprioritized (was modeled +20%).
3. NEW inkling tg top lever (now #1, replaces MoE-GEMV): DSpark ACCEPTANCE DEGRADES WITH CONTEXT on
   real text (2.7 -> 3.8 -> 1.6 tok/verify at 8k/117k/250k). First probes, zero kernel work:
   draft-n-max sweep at fixed corpus, accept histogram by depth, --reasoning interference check.
4. pp uplift of b64ed49 confirmed in situ: 3306/3914/4181 (was 2722/3190 banked, +13..22%).
NEXT: qwen38 probe slice (GEMV geometry A/B 40 min; bench_exchange fence A/B 20 min; n=1-mma decision
rows) then inkling acceptance probes - all inside the R3 window's remaining budget.
Harness caveat recorded: inc cell delta was chars-vs-tokens mixup (1496 tok delta, not 4096) — the
conclusion (inc slower than cold) is directionally safe at either size; fix = unit-correct slice.

### I0 field notes (chain v1 abort -> v2 redesign, 2026-12-03 ~14:4x)
llama-server_unsloth (0.12.042 / b12588) rejects token-array prompts on /completion (HTTP 400 at
every vocab ceiling) and its reached `set_token_state` path logs `state size mismatch, got 1x2304,
expected 6912` against the dspark draft (block_size=8, n_extract=4) — the server-side token-injection
route is BROKEN on this build with draft-dspark, not merely unsupported. v2 cells = REAL TEXT:
corpus assembled from on-disk docs/code, calibrated to exact token counts via the server's own
/tokenize (cached calib.json), same corpus feeds the engine-side rows later. Also banked: the
config.yaml descriptions carry informal priors (dspark entry "pp 29/tg 59", maya "pp ~3000/tg ~90")
— v2 measures the real cells; priors stay footnotes until measured.

### I1 compaction design (pre-implementation; sources read: prefill.cpp:565-602, moe.cu:645-651, moe.h:52-58)
**SUPERSEDED 2026-12-03 ~17:0x — ALREADY SHIPPED BY COLLEAGUE COMMIT b64ed49** ("inkling: KV 4/8
split; compact 64/64 hop return", 13:58, i.e. while the reviews ran): hop_compact() default ON
(INGINE_HOP_COMPACT=0 keeps the full return for A/B), moe_rows_scatter returns only the owned-pair
SUFFIX (rank_base = offs_split from the router's prefix sums; rowb = H*2 per pair). My design note
re-derived existing code — grep-before-build lesson banked (L-20261203-03, together with the
mirror-tree build-provenance trap: ob-ink-ep/native/build actually compiles /home/tisaak/work/
ob-ingine; the engine rows now run from a FRESH build-h4 configured from ob-ink-ep itself).
Consequence for the table above: the banked 2722/316.3 rows are PRE-b64ed49 (3/8 kv, full return);
the re-run chain (eng_forced/free/synth + nsys lap, queued, idle-gated) measures the SAME TEXT on
current head - expected to beat the banked figures; I1's modeled +11-18% and I3's +5-12% become
measurable uplift against the same bar cells, not open work.

### (archived design note)
The hop returns the FULL rows1 slab (rowb = TOP_K*H*2 = 8 slots/token) D2H->H2D, but GPU1 only fills
slots whose expert >= split (merge skips the rest via ebase; rows are laid out in EXPERT-SORTED pair
order) -> owned pairs form a contiguous SUFFIX of the sorted run. Plan (bitwise by construction:
same values, same merge math, fewer bytes): (1) GPU1 computes n_owned device-side from tiles1/counts
(carried in the existing 4-byte prefix slot pattern, no host sync); (2) GPU1 emits a compact idx
remap (T*TOP_K ints = 98 KB at T=3072, already a transferred tensor class); (3) the return hop
copies only n_owned*H*2 (tail slice) + the remap; (4) moe_rows_merge reads through the remap, H->sum
order untouched -> bitwise gate stands. Bytes @T=3072: 113.2 -> ~56.6 MB + 0.1 -> +11-18% pp modeled;
nsys exposure lap (parts=8) first.
- **R1 fleet priority**: A (Recommended) inkling-first (I3->I0-CPU->I0-GPU->I1) + qwen38 pp gets a
  named fund-or-concede decision after the post-flip profile; B qwen38-pp-rewrite-first (3-6 wks,
  tops ~700-900, inkling waste stays).  -> todo/20261203_beat-llamacpp_priority.md
- **R2 download approval**: ~49 GB BF16 Inkling-2-Mini + CPU conversion (operator infra, no lock).
- **R3 GPU window**: one 3-h fragmented supra window this week for I0 rows + qwen38 probes (per-run
  flock, yield to owner llama-server and defectclose).

## qwen38 probe slice RESULTS (2026-12-03 ~22:1x, ob-38 build, current head)
Q1 stage profile @117k (QWEN38_CHUNK_TIME, whole-process ms, 3656 chunks):
| stage | default | flagged | reading |
| mlp | 202,618 | 202,919 | untouched; ~10 TF/s effective vs 48-63 bench tiles -> the A-resident headroom is REAL and LOCATED (mlp+attn ~= 80% of budget at ~20% of demonstrated tile rate) |
| qkv | 170,464 | 101,778 | **-40.3%** (round deletion + row halving confirmed in situ) |
| attn | 158,486 | 158,892 | untouched |
| gdn | 148,747 | 135,572 | -8.9% |
Q2 bench_exchange (v12 ring post_sum): 22.3 us @3072B -> 22.9 @16k -> flat in payload => rounds are
LATENCY-bound: COUNT is the currency. qgate split = 32 fewer round calls/token ~= 0.7 ms ~= +1.5-2%
tg plus pp share; same bitwise-safe class as the landed GDN split; M+.
Q3 unify_probe re-run: scalar==batch1==chain one stream BITWISE PASS in BOTH configs - unification
survives the entire half-3/4 stack. Remaining flip blocker is ONLY the operator tie-acceptance
(D-20261203-02); n=1-MMA is a speed change, not a correctness gate.
Process fixes: bench_exchange = tests/kernels target; no b1gate binary exists (unify_probe IS the
gate); "$sz_RC" bash-variable bug mislabeled RC lines (rows fine).

