---
id: R-20261201-01
date: 2026-12-01
status: standing
areas: [qwen38, serving, process]
source: two-round deepseek/deepseek-flash fan-out (6 investigators, 11 adversarial reviewers), 2026-11-30 night
question: Ranked, verdict-corrected route map for closing the llama.cpp gap (tg 45.41 vs 49.90 on the shared 116,984-id prompt; pp 1760 confirmed real)
---

# Gap collation + adversarial ranking (round-1 x6, round-2 x11)

Method: six parallel investigators (tg economics, pp physics, identity routes, bytes/token, acceptance
economics, llama.cpp forensics) -> 47 raw findings deduplicated to 11 proposals -> one adversarial
reviewer per proposal, instructed to reopen every file:line and re-derive every number.

## Meta-corrections that change our own recorded numbers

1. **The pp bar is disputed.** "llama.cpp pp=1760 @117k" has no cold-117k record in the repo: no
   prompt_n, cold/warm, or split-mode line exists (R10). The same rig's method text describes
   cache_prompt=true INCREMENTAL pp; scaling llama.cpp's published pp512 by fp4-pipe AND SM-count
   ratios both land on ~1760 independently - artifact reading ~70% likely. Engineering bar until the
   server-log falsifier runs: ~1.15k @117k / ~1.4k short (TP2 mma-f16 physics), not 1760. Every
   future A/B row must record `prompt eval time = X ms / N tokens`, n_past, split_mode.
2. **Our "158.6 tok/s pp@117k" was contaminated**: that row is prefill+FILL; the drafter fill is
   ~172.7 s of the 737.8 s (R11 re-derivation: 1.476 ms/token is fill-shaped to three digits).
   Derived prefill-only @117k ~= 207 tok/s - depth barely costs us, pending the per-stage profile.
   Consequences: the honest pp gap class shrinks, AND fill becomes a newly-visible lever (~23% of the
   depth wall; fill_cache_batch runs batch-8 GEMVs today).
3. **The k-sweep is internally impossible** (R7+R8 independently): E(k=3)=2.64 > E(k=4)=2.20 violates
   accept-monotonicity for identical streams; the harness charges the truncated last round
   (test_qwen38_spec_depth.cpp:216-225 adds a+1). "k=4 optimal by sweep" must be re-derived; only the
   tok/s ordering survives.
4. **Acceptance is NOT depth-broken** (R8): measured conditionals are flat/rising (0.596/0.613/0.646
   -> E=2.197, plans/20261126_qwen36-spec-decode.md:120) - E=2.20 at 117k is the shallow profile
   itself. Accept side closed; budget moves to round cost. Per-depth tally = regression guard only.
5. **bf16 wire was never a verify-vs-step risk** (R5): step(), step_batch, step_chunk and MTP fill all
   call the SAME round()/post_sum - the wire is common-mode between the two contract arms today. It
   changes the absolute stream once (re-anchor), never the pair gap. ~2.05 ms of the 4.3 ms n=1 wire
   is payload; ~2.3 ms is fixed per-round protocol that no dtype halves.
6. **NVFP4 GEMV 410 GB/s dispute resolved** (R9): 410 = 766 x 0.5625 x 0.95 - encoding width + 5%
   per-element parity (the 7:1 x-ratio was a units artifact). But x-staging is NOT dead (V4 was a
   different variant; staged-x "not started" per ledger) with a defensible ceiling ~0.6 ms/token.
   Discriminator: dummy-LDG cost-add probe, 40 min, kernel scale.

## Final ranking (verdict-corrected)

### Tier 0 - zero/low-cost measurements that price everything below (one box session, ~25 min)
- M1: server-log capture (N, X ms, n_past, split_mode) rerun of the llama.cpp pp row -> the bar.
- M2: QWEN38_NOCOLL=1 chunk-64 @117k, timing-only -> wire share of pp (R3 model: 6.30->~4.3 ms/token).
- M3: bench_exchange 244000/122000 (+61000/30500) v11 -> bf16 payload share at verify width.
- M4: per-stage chunk wall-clock (timers exist in step_chunk), fill measured separately -> the split.
- M5: 20-line canary: batch n=1 row-0 == batch n=8 row-0 bits (bf16/fp8/nvfp4) -> R4's premise.
- M6: k=3 rerun vs k=4 with fixed E accounting -> the sweep artifact.
- M7: existing bench F2-fp4 vs M3-mma-f16 at BENCH_M=64 -> FP4 in-situ rate (R6 go/no-go).

### Tier A - bank next (real, cheap, low risk)
1. **Gate/up Output-axis split** (R2 SHIP-AS-DESIGNED): gateup = 57.14% of wire bytes (confirmed to
   the byte); 15.6->6.68 MB/card/token; 256->192 rounds/card; down-span alignment confirmed
   (decoder.cu:99-100); MTP block flips too (mtp.cu:518-519, down_card local_input). Corrected:
   tg +4-5%, pp low single-digit %; do BEFORE bf16 (it deletes the majority of bf16's target bytes).
   Effort M+ (TpMatmul row-offset form + 4 drivers + graph recount). Ids: fp32-reassociation, full gates.
2. **axpy collapse + n-row elementwise** (R1 REWORK->cleanup): the two residual axpy loops = 57% of
   row-loop launches, collapse to ONE call, provably bitwise (S). Full fusion corrected: tg +0.6-2.0,
   pp +3-9%; sequence after M4. Precondition for any width change (R11).
3. **case 3: in INGINE_BATCH_DISPATCH** (R7): one line (batch_gemv.cu:300-321 verified); un-contaminates
   the k=3 ledger row (M6 decides); no shipped-path change.

### Tier B - structural, after Tier 0 settles sizes
4. **bf16 wire** (R5 KILL-as-next): +8% at 117k only on the PRE-R2 wire; post-R2 worth ~+3-4%. Zero
   call-site edits if post_sum keeps float in/out. Re-anchor once; never a pair-gap risk. Strike the
   staged-ring fallback (bench: costs +1.7 ms) from T-20261128-02.
5. **Path unification, corrected design** (R4 REWORK): direction stands as THE contract fix, but n=1 vs
   n>1 attention merges DIFFERENT stream trees (batch_attn.cu:402-425 vs :429-471) - equality requires
   running the n=1 branch per query. Build the n=1 mma-fragment verify shape FIRST (row outputs
   independent of M) so equality costs ~0; then unify; retire four/mma verify without the -11% tax.
   Graph path: capture refuses step_batch (decoder.cu:1142); the "3 position nodes" seam claim is
   REFUTED - decide graph rewrite vs retirement explicitly. After unification, MMA prefill
   (+38%/+26%) and every future engine class are identity-invisible -> D-20261130-01 closes.
6. **Full Output-axis re-layout + gather collective** (R3 REWORK): 6.09x wire cut (2.56 MB/token,
   2 HIDDEN rounds/layer); removes the ~493 tok/s wire ceiling; with mma+flash stacks ~595-750 tok/s,
   NOT 1760. Effort L (gather port from qwen35moe collective.cu:637-721 - qwen38 ring has only
   post_sum; GDN head-split; uploader multi-range). Start only if M1/M2/M4 demand >600 pp.
7. **Fill-path optimization** (new, meta-correction 2): profile via M4; candidates: chunk-engine fill,
   overlap with next chunk, on-demand fill. Un-ranked until measured; ~23% of the depth wall.

### Tier C - optional / gated headroom
8. **FP4 W4A4** (R6 REWORK): kernel real + SASS-proven (d32308f) but dead in qwen38 (no input_scale in
   TpMatmul; chunk never selects it). Measured fp4-vs-oracle error 8.1e-2..1.1e-1 = 300-450x mma-f16
   class; ship gate = after item 5. In-situ rate unmeasured (790 was register-only); M7 decides.
   Corrected +0-60% short chunks, zero on failing depth rows; HEADROOM under the artifact reading.
9. **flash-mma tile flip** (R11): one field (fa.impl=kAttnMma, window group-aligned), ceiling +3-4%
   (attention ~184 us/row, not 1.47 ms) - ride it inside item 5/6's re-gates.

### Killed by review (recorded so nobody re-spends)
- Batched draft_chain(n=3) "same math": REFUTED (row i+1's token = row i's argmax post-sync,
  mtp.cu:547-551 + test:196-205). Device-side argmax->embed (~0.2-0.4 ms) is the only remnant.
- Adaptive-k revival on dispatch grounds: theory refutes (E monotone, k=4 dominates).
- Wide-M as an independent lever (3-3.6% bound; split-K gate misread; underfill refuted).
- Tree drafts as near-wins (needs top-k sampling + non-linear verify layout, L+).
- L2 persistence hints (-2% measured next door); KV row-split q (doubles KV reads; head split banked).
- Staged-ring exchange fallback (+1.7 ms per bench).
- "Depth acceptance drop" framing; "k=4 optimal by sweep" pending M6.

## Sequenced route (proposed)
M1-M7 one box session -> Tier A (R2 first) -> item 5 (n=1-mma-first unification) -> flip MMA prefill +
re-priced bf16 -> only if the M1 bar demands >600 pp: item 6 + item 8.
tg forecast: 45.41 -> +2 (R2) -> +1 (fusion) -> +1.5 (post-unify wire) -> +3-4 (verify n=1 mma)
=> ~52-54, past 49.90, structurally identified. pp: honest depth row = prefill-only ~207 + fill fix;
bar ~1.15k needs item 5+6 at mma class (~595-750 projected); 1760 only if M1 vindicates it AND FP4 +
4-bit attention land.

## Addendum 2026-12-01 — M1 verdict: THE BAR IS REAL

The surviving server log (/home/tisaak/qwen38-par/ab-server.log, Nov 30 12:32) carries the exact
falsification line R10 asked for:
`prompt eval time = 66452.30 ms / 116984 tokens (0.57 ms per token, 1760.42 tokens per second)`
N = 116,984 full cold prefill (the harness ran `--cache-ram 0`, so cache_prompt=true is inert), and
`--split-mode tensor` — both cards, not layer-split. R10's one-card premise is dead; 1760 @117k TP2
stands as measured. Consequences per R10's own decision rule: the FP4/W4A4 class (llama.cpp's
demonstrated mmq path) moves from "headroom" back to PREREQUISITE for pp parity; their -b 2048 /
-ub 256 + fa-on shape-table mechanisms stay on the ledger. The mb-* chain now running prices the
rest: M4 = honest prefill-only/fill split + stage shares, M2 = wire share, M7 = in-situ fp4 tile
rate deciding item 8.

## M-batch COMPLETE (2026-12-01) — mb-M6 rewrites the tg line

### mb-REG / mb-M5 / mb-M3

`case 3:` landed -> k=3 at 117k REAL: **67.57 tok/s, E=2.64, 25 rounds, ALL PASS identity**, prefill+fill
741.1 s (control for M2's 542.3 nocoll). The recorded 40.85 k=3 row was the dispatch artifact R7 flagged:
width-3 GEMVs ran the width-8 template. Monotonicity resolved (E(3)>E(4) with FEWER rounds = shorter chain
cost dominates). Chain-round economics now: R(k=3) = 741.1s-prefill-fill + spec loop -> ~44 ms/round vs
k=4's 48.5; the marginal draft row costs ~+4 ms and buys ~-0.4 tokens of speculation net POSITIVE at
alpha~0.6. k=2 untested -> M8 run. **Consequence for the plan: tg parity vs llama.cpp's 49.90 is ACHIEVED
at 117k (1.35x) with a one-line dispatch fix; the "k=4 optimal" ledger row is superseded (addendum to
D-20261130-01: the k-window sweep rows ran contaminated dispatch at widths without a case).**

- **mb-REG ALL PASS**: `case 3:` in the batch dispatch is safe on the shipped gates.
- **mb-M5 (verdict-inverting)**: batch GEMVs are **width-invariant to the bit** — row 0 of n=8 == n=1
  for bf16, fp8 AND nvfp4; every scalar-vs-batch pair fails bits (L-04 stands). Consequence: the
  unification target (R4) is ADOPT-BATCH-FOR-PLAIN, not scalar-matching twins — `step()` should run
  the batch kernels so verify rows share one order by construction. Caveat: n=1 batch may be slower
  than the scalar kernel (T-20261126-02 parked exactly that: batch head 0.238 ms slower at n=1) —
  measure the raw row before committing plain decode to it.
- **mb-M3**: v11 ring post_sum at verify-width payloads: 244,000 B -> 41.0 us/round, 122,000 B ->
  22.6 us => slope ~9.4 GB/s one-way at these sizes (worse than the todo's "~15 GB/s" claim) with
  ~3-19 us fixed floor. 256 rounds x 41 us = 10.5 ms of the 48.5 ms round at FP32: R2 (drop gateup:
  244K -> 61K bytes/round) should recover ~7 ms of it. Smaller payloads (61000/30500 floats) need
  the block-shape arg variant — rerun with the bench's fp8/nvfp4 modes for the n=1 row.
- **mb-M7**: bench ran; fp4/tile rows pending parse (log has the full table).

### mb-M7 parsed (2026-12-01) — the fp4 in-situ datum R6 asked for
Grouped NVFP4 shapes, M=64: ffma 1.669 | mma-f16 1.161 | **fp4-mma 0.603 ms** — fp4 is 1.93x mma-f16,
2.77x current FFMA. M-scaling mild (0.169 at M=8 -> 0.784 at M=512: already 77% of M=512 rate at 64)
-> wide-M is NOT the gate for the fp4 class (R11's kill of the wide-M leg stands; the fp4 path does
not need M=256 to pay off). Per-shape rows (o_proj 506k tok/s C vs 334k B; lm_head 254 MB plane
read-floor 0.302 ms) confirm the dense spans move with engine class, not tile width.
Extrapolation for the ladder: GEMM-class-only pp at short chunks could reach ~207 x 2.77 = 573 minus
non-GEMM terms — wire+fill+attention (M2/M4) decide the real number; 1760 needs fp4 GEMMs (item 8)
+ re-layout (item 6) + fill fix (item 7) + flash — all four, per M1's bar surviving.
Ship gate unchanged: fp4 error class (8.1e-2..1.1e-1 measured, d32308f) -> ONLY after the identity
unification (item 5) makes prefill/verify engine class structurally invisible to the ids contract.

## 2026-12-01 — Tier A item 1 (gateup Output-axis split) SHIPPED, battery green

Post-split battery (same harnesses, same ids): b-gate ALL PASS 137.3 (was 121, +13.5%); b-gate64
ALL PASS 247 (was 207, +19.5%); b-audit seeds MATCH; b-gate64gb ALL PASS; **b-depth64 ALL PASS —
117k identity (first diverge none) with spec 53.82 tok/s at k=4, E=2.28 — llama.cpp's 49.90 bar is
BEATEN (1.08x) on tg at depth, from the wire cut alone; prefill+fill 649.8 s vs 737.8 (-12%, the
M2-model predicted -14% on gateup share: holds).** Derived prefill-only @117k ~ 515 s = ~227 tok/s
(was 155.6, +46%). The mb-M6 k=3 row (67.57, pre-split) re-measures at b-k3; k=2 curve at b-k2.
The split also moved the SPANS_GB control rate (285->154.5 short: gb spans kept their old shape —
irrelevant arm, correctness control only). Next in the ranked queue: item 5 (unification, now also
the k=3/k=4 round-cost story's enabler), bf16 wire re-priced on the REMAINING wire (~43% of old),
fill-path (M4), then re-layout/FP4 for the pp bar.

### Post-split k-curve (117k, same binary generation, all identity ALL PASS internally)
k=2: 53.22 (E 1.51, 43 rounds) | k=3: **75.85** (E 2.64, 25 rounds; pre-split 67.57) | k=4: 53.82
(E 2.28, 29 rounds). **RED FLAG: E(3) > E(4) violates accept-monotonicity for one shared stream**
(same anomaly pre-split: E(3)=2.64/E(4)=2.20 — and E(3) is bit-identical across the two binaries).
Rows are self-consistent (spec==greedy within each run) but cross-k incomparable until explained:
next instrument = per-depth accept tally in test_qwen38_spec_depth (R8 design, ~15 lines) plus a
same-binary k=3/k=4 interleaved re-run. The tg champion claim (1.52x bar) stands on the k=3 row
either way; the curve's SHAPE decides whether per-width state continuation (verify n=3 vs n=4
snapshot semantics, kSnapWin=4) is the culprit.

### unify4 (full N=600, post-split) — the fragility, quantified
A-vs-B (scalar step vs batch n=1): **14/600 = 2.3%** per-position argmax divergence.
B-vs-C (batch n=1 vs batch n=4 answers): **11/600 = 1.8%** verify-WIDTH dependence (count=pos0+n).
Reading: (a) spec-vs-plain identity today rides a ~2%/token flip base rate — every ALL PASS row is
margin luck on this corpus (tie clusters at code-block/EOS boundaries); the structural fix is
required, putting numbers on D-20261130-01's direction. (b) The E(3)>E(4) anomaly is explained:
verify answers are width-dependent at 1e-4, so cross-k E was never comparable. (c) Adopting batch
for plain decode deletes axis A by construction AND measured +30% raw decode rate (56.2 vs 43.0
ungrephed) — item 5 pays twice. Axis B needs attention width-uniformity (per-query verify cuts /
n=1-mma-first per R4).

### unify5 — the divergences are ties, not corruption
12 printed triples: every id a plausible vocab token; no uninitialized-int signatures. The set splits
exactly along the two axes: A-vs-B-only rows (t=171,224,230,324,409,452: scalar step vs batch —
B==C, both widths agree) and B-vs-C-only rows (t=264,290,318,319,406,432: A==B, width n=4 answer
differs). Families are canonical near-ties for this corpus (whitespace variants 1817/391, 6472/2374;
special-vs-letter at session edges 248068/16, 61586/31). Counts match base rates (14/600=2.3%,
11/600=1.8%). Verdict: two independent 1e-4-class perturbation sources flipping margins at turn
boundaries — NOT pointer/aliasing bugs. Confirms the item-5 decomposition: axis A dies by adopting
batch for plain decode (+30% rate dividend); axis B dies by attention width-uniformity. Definitive
margin-top2 readout optional (the bimodal split already isolates the mechanisms).
k=4 tally running (lock-held) to close the E(3)>E(4) story: prediction is alpha_1(k4) != 22/25
(stream branches early via width flips); equal alpha_1 would mean a round-accounting bug instead.

### E(3)>E(4): the real cause is a3=0, and E(4) is arithmetically consistent
The genuine k=4 tally (b-tally-k4, ALL PASS, prefill+fill 649.6 s): **a1=22/29, a2=15/29, a3=0/28**,
e_hits=66 over 29 rounds -> E=(29+22+15+0)/29=2.28, matching the printed E exactly. The earlier rows
I quoted as 23 rounds / 70.77 / E=2.79 / a1=22/23 / a2=19/23 were monitor noise off a mid-rotation
file and are retracted; b-depth64's E=2.28 is NOT impossible (my c8ccd1a claim was wrong on both the
arithmetic and on citing the not-yet-existing c-k4 figure) — that commit's message stands as written
in history, corrected here.
So the real finding is narrower and sharper: **a3 = 0 of 28.** E(4) < E(3) is fully explained by the
third draft never being accepted, not by width-dependent m[]. Monotonicity is not violated: E(4) and
E(3) are computed on different accept sequences because the streams branch at the first round, and a
chain whose last position always misses is a legitimate profile.
Fork under test (d-k4 dumps W/m for the first rounds; mtp-depth gives the P1 harness's per-depth
alphas at 1k):
  (a) drafter depth-3 QUALITY — the third chained MTP token is effectively never the model's answer;
      if so, k=3 is the true optimum and the k-sweep "k=4 optimal" line is retired outright;
  (b) depth-3 WIRING — chain_hidden feedback or the p+2 position at the third draft_chain call;
      a fixable bug that would lift E(4) above E(3) (a3>0) and give a faster k=4 row;
  (c) verify-side m[2] at w=4 — lowest prior, the attn4 unit passes cover it.
Discriminator: if d-k4 shows W[3] plausible-but-different from m[2] in most rounds -> (a)/(b) at the
drafter; if W[3] is frequently equal to m[3] instead of m[2] -> index off-by-one (b), a one-line fix.

### d-k4 VERDICT: indices correct; the 117k window is pathologically tie-choked
Rounds dump W/m triples: round 1 W=[248046,198,248044,248045] m=[198,248045,248045,248046] — W[3]==m[2]
would hit at the NEXT round's offset, but the prefix rule kills the run on a one-special miss at
position 1 (248044 vs 248045). Round 2: W[2]==m[1] AND W[3]==m[2] exactly, lost purely because W[1]=846
missed m[0]=248044. The whole 64-token window lives in the end-of-turn cluster {248044,248045,248046,
198,2} — the prompt ends at a turn boundary and the model's own answers there are 1e-4 ties. a3=0/28
is a prefix-run statistic through tie chaos, NOT dead depth-3 drafts (1k alphas 0.82/0.85/0.74/0.57,
E=3.33). CONSEQUENCE: every k/accept number measured on this window (75.85 "champion" included) is a
turn-boundary artifact. Corrected protocol: re-run the curve at ids-mid.bin (prefix 60,048, verified
plain-token content) — e-k4mid/e-k3mid queued; only after that does the serve-default k get decided.

### shared-window curve FROZEN (c-k3/c-k4, one binary, all identity ALL PASS)
k=2 53.22 (E1.51, ~28 ms/round) | k=3 **75.95** (E2.64, ~34.8) | k=4 53.72 (E2.28, ~42.4).
Mechanics: on this turn-boundary window the 4th draft never lands, so w=4 pays +7.6 ms/round of GEMV
rows for zero accepts. On the 1k harness the same k=4 reaches E=3.33 (alpha[3]=0.74) -> k choice is
REGIME-DEPENDENT, not global; the mid-window rows decide the serving default (window-aware k is the
fallback if regimes stay split).

### mid-window curve -> serving k DECIDED: k=4 stays default
ids-mid (60,048, realistic code content): k=4 **73.81 (E2.87, a1 19/23 a2 13/23 a3 11/23)** > k=3
72.03 (E2.24), both ALL PASS, greedy baseline 40.97 (spec speedup 1.80x). Third draft lands at 0.48
conditional — the a3=0 seen at 117k was purely the turn-boundary tie cluster. Decision:
- serve k=4 (content-dominated sessions; ties to the 1k harness E=3.33 regime),
- the 117k boundary-window rows (k=3 75.95 "champion") remain valid A/B-window results — the
  49.90-beating claims stand on them as measured — but are NOT the k-selection evidence,
- adaptive-k revisited only behind a cheap trigger (prev round committed a special-cluster token ->
  w=3); the old "adaptive-k dead" verdict is void (dispatch-contaminated), but so is the pro-k=3
  sweep — new sweep needs the fixed w=3 path AND per-window tallies, both of which now exist.

### b-b1-depth (item 5 slice 1, verified 75ae97d)
QWEN38_DECODE_BATCH1=1 at 117k: ALL PASS; greedy (batch n=1, eager) 47.28 tok/s vs 36.77 graphed
scalar (+28.6%); spec 53.72/E2.28 with the tally IDENTICAL to scalar-baseline runs (22/29,15/29,0/28)
-> same stream, axis A now structural (shared kernel families), a3=0 reproduced a third time. Open:
graph capture refuses step_batch — decide graph-for-batch1 vs ship-eager (eager already wins).

### mtp-depth + b-b1-gate (04:2x) — the a3 cliff is 117k-specific
1k harness: alpha[1..4] = 0.82 / 0.85 / 0.74 / 0.57, E(n=4)=3.33, verify 0/72 row flips, chains 3.49 ms
— the third and fourth chained MTP drafts DO land at shallow depth. Against 117k's a3=0/28 (expected
~7+ even with heavy decay, p<1e-6), the cliff is depth-specific and systematic. Candidates for d-k4's
W/m dumps to discriminate: (i) W[3] == m[3] pattern -> harness index off-by-one at depth (would have
shown at 1k too — low prior); (ii) W[3] garbage-like -> drafter cache at 117k (fill-written q8/q4 rows
under deep attention at chain positions p+j) misreading; (iii) W[3] plausible-but-different -> real
depth collapse of chained drafts on this corpus region (turn-boundary tokens) — then E(3) optimum is
genuine and k-tuning simplifies.
b-b1-gate: trunk + prefill + continuation gates ALL PASS under batch1; P1 cache-parity probe FAILS at
index 1 — NOT a false alarm: with batch1 on, the drafter cache is written by two numeric families in
one session (fill via mtp_gemv scalar chain vs warm steps now via batch chain). Recorded as item 5
slice 3: the MTP chain families must unify alongside plain-decode adoption before batch1 ships.

### mb-M4 (measured, supersedes the residual fits) — chunk-64 Ffma prefill @117k, 1828 chunks
`prefill-only: 116,984 ids in 751.72 s = 155.6 tok/s` (my prefill-only~207 guess: WRONG, depth costs;
`R11's flash=+3-4%: REFUTED by measurement`). Stage totals (event-pair, serialized run):
mlp 326,931 ms = 43.5% | attention 207,944 = 27.7% | qkv 123,686 = 16.4% | gdn 90,374 = 12.0% |
embed ~0 | head lap unrecorded (single call). Consequences:
- attention at depth is a QUARTER of pp: flash-mma flip (item 9) is a top-tier lever, and the flash
  FFMA row already beat the verify loop at depth (736.7 incl. fill < 751.7 prefill-only).
- mlp+qkv = 60% of pp sits in GEMM+wire: the gateup split removes the mlp-side wire (mb-M3 priced
  ~7 ms/token of it at 117k), and FP4 (1.93x mma-f16) targets the remainder.
- gdn 12% is the chunk scan (bitwise-proven); cheap only via Fp4Mma for in_proj — later.
The battery re-runs this profile per config (pre/post split, flash on/off) so every lever gets a
measured delta instead of a fit.

**Flash re-estimate (correcting my earlier "depth-neutral" read, same data):** the flash depth row
(736.7 s incl. fill) vs the no-flash PREFILL-ONLY row (751.7 s) does NOT mean flash saved nothing —
fill adds ~130-140 s while the measured attention stage (208 s, verify sub-blocks running at
~0.9 TFLOP/s) drops to flash's ~25-30% of that. Implied flash prefill-only ~600 s = ~194 tok/s,
+25% on 155.6. The battery's flash-on profile run settles the exact number; my p3b-era "+2% neutral"
framing was a coincidence of two opposing deltas.

### mb-M2 (measured) — the wire is 26.5% of the 117k row
`QWEN38_NOCOLL=1` chunk-64 Ffma, same spec-depth harness: prefill+fill 542.3 s vs 737.8 s collated
(the subsequent `FAIL spec verify: step_batch not available in nocoll` is the expected guard — the
timing row is valid). **Exchange + spin = 195.5 s = 26.5%** of depth ingest wall, right on R3's
byte-model (2.03 ms/token = 32% of prefill alone, pre-flash). Consequences, now measured:
- gateup split (item 1): kills 57% of round bytes -> expect ~ -100..-115 s of the 737.8 row (~-14%).
- full re-layout (item 6): ~83% of round bytes -> ~-160 s (~-22%) and lifts the depth ceiling.
- bf16 wire (item 4): halves the payload HALF of that term -> ~-60..-80 s, cheaper than either.
The mb-M4 attn stage (27.7%) + wire (26.5%) together say: 117k pp is NOT GEMM-dominated today —
which is exactly why engine-class flips moved it so little (207->285 only short-side). The battery
re-measures all of it post-split.

---

# Round 2 (llama.cpp-anchored): levers L1-L13, adversarially reviewed (2026-12-01, 13 reviewers vs ~/git/llama.cpp)

## Baseline corrections this round forces (read first)
- **prefill-only @117k ~= 645 s = 181 tok/s** (not 515/227): L7 review — fill_cache_batch touches only
  fc+qkv (47.2M params/card, no MLP/no attention, depth-INVARIANT): floor 1.5-2.3 s + launches = 3-8 s.
  The "130-172 s fill" came from subtracting incomparable rows (751.7 pre-split prefill-only vs 736.7
  post-config-mix incl-fill). mb-M4's stage shares are PRE-split; re-measure post-split before pricing
  percentages off them.
- **The 0.603-ms fp4 bench row is GROUPED MoE shapes, not dense** (bench_prefill_gemm prod_moe, synthetic
  weights; PROGRESS:73 mislabeled 'in situ'). Dense fp4 tile IS instantiated (prefill_gemm.cu:32,74-91)
  but never timed -> M2 probe.
- **mb-M4 head=0.0 explained: `return true;` precedes `lap(ct.g[5])`** (chunk.cu:632-633) — unreachable
  head lap. Fix with the ring_cols stale-size one-liner (decoder.cu:417 maxes on the DELETED gateup
  round -> 53 MB pinned; comment says 7.5 MB / 62 GB host, both wrong).

## Final verdict table
| lever | verdict | corrected impact | unlock | falsifier (all cheap) |
|---|---|---|---|---|
| L1 dense Fp4Mma spans | REWORK->probe | -18..-23% of the 645 s row (-115..-150 s) at dense-fp4 ~= 2x FFMA; NOT -27.8% | quality-gated behind item 5; timing rows NOT blocked (mb-M2 precedent) | M2: prod_dense fp4 column, 5 real shapes, M=64; kill bar <1.5x |
| L2 staging rework | REWORK | only ldmatrix-A survives (~5-15 s): the 604-cyc model failed arithmetic; B=512-K is 4 barriers too; kt256 rows EXIST in mb-M7 log | do AS PART of L1 (fp4 branch owns the ring) | M3: parse existing mb-M7 M1-M3/F2/F4/F5 rows |
| L3 width ladder 192 + split-K | REWORK | width: +8-9% real (attention third dies under mma flash); split-K leg STRUCTURALLY DEAD (gate rows>128 + scratch assumes y_stride<=128) | re-gate after engine flips | M1: rebuild kChunkRows=192, CHUNK_TIME at 16k, 5 min |
| L4 flash mma flip | REWORK | +3-20% of pp (bank low half); 47 TFLOP/s was a qwen35moe figure; unit A/B says mma/FFMA ~1.08x | item 5 FULL (1e-3/2e-2 class > the 2.4e-4 that flipped idx5) | M4: prefill_flash --bench --mma at 98304 (fix H/kGroup block-filter trap) |
| L5 wire stack | REWORK(order) | bf16 ~10-33% OF WIRE depending on block policy (blocks pinned in ELEMENTS; 68% of the 244KB round is fence); copy-engine carrier KILL; endgame re-layout 2.38x not 2.55x | slice-2 FIRST (ledger says so), then bf16 | M5: bench_exchange 20480/65536 + 1/3/5-block fit; one nsys post-split |
| L6 launch-tax collapse | REWORK | pp +2-5% (0.63us/node measured floor), tg +0.5-1.2; axpy collapse = 2-line bitwise FIRST | none | M6: swap axpy only, rerun prefill-only; <5 s kills the rest |
| L7 fill overlap/chunk-fill | KILL | fill is 3-8 s; overlap needs ring-counter + hshift redesign for ~0 | - | M9 one event-pair lap as hygiene |
| L8 prefill CUDA graph | KILL | <=1.6% ceiling (10,136 not 18,272/card; enqueue runs ahead); needs *_card refactor costing more than it buys; verify-graph redirect only +2.3%; 'B has no prefill graphs' FALSE (they graph pp too) | - | M8 nsys: sum(kernel)/wall >0.98 kills it |
| L9 e4m3 k32 fp8 spans | REWORK | span -5% now, -9% ceiling after staging; our 'FP8' = plain e4m3 per-tensor (no MX) -> k32 needs NO scale plumbing; A-operand becomes e4m3 = new class; (b)(c) KILLED | cuBLASLt fork exists in-tree (inkling draft gemm plan cache) — probe both | M3 rows + fp8-k32 bench row |
| L10 w=5 verify cliff | KILL | chain=4 verifies n=4 (not 5) — width 5 never happens; mma block is width-INDEPENDENT (fixed 24 rows, q<args.n mask) so k3->k4 gap is GEMV rows, not passes; 24->48 rows would REGRESS n=4 | slice-2 still required for width-uniform m[] | M7 attn4 n=5 row (5 min) as close-out hygiene |
| L11 GEMV 16-col lane | KILL as spec'd | THE KERNEL EXISTS: nvfp4_gemv_v3 = 16-col/8B/one-scale = 0.46x measured (gemv2 harness, on record). Third strike pattern: fp8 16B widening lost too (355 vs 1266 GB/s) | REMNANT = L11b: B's dp4a/q8_1 integer-dot design (~6 ops/32 vals vs our ~80, exactness holds: e2m1x2 ints; ceiling to DRAM floor ~-5.4 ms/token) | M7: run kernels_qwen38_nvfp4_gemv2, v3/shared <1.0 closes |
| L12 dp4a attention | REWORK->shrink | verify at 117k runs MMA shape (f16 staging, dp4a N/A); n=1 split kernel is the only target, ceiling -0.5..-1.5 ms; 135 GB/s provenance broken (real ~240); q8_1 Q BREAKS the 1e-5 fp64-oracle contract (renegotiate, not re-anchor); occupancy claim refuted (238->190 regs, need <=128); half2 V = downgrade | nsys-gated | M8 trace + retargeted attn4 rate() at 117k |
| L13 PDL + ring tokens | REWORK | barriers don't exist (arrival counters, 1-2 blocks); PDL: core/pdl.cuh DEAD code, inkling helper is no-op in capture, gemv interleaves loads (nothing to hoist) -> needs prologue rewrite first; SURVIVOR: 4x membar.sys PER THREAD (collective.cu:54,59,78,83 outside the tid==0 guard, 4096/block!) -> fold to one fence pair, ceiling ~1 ms/step; drop-release idea KILLED (B's safety = host event sync; ours has none -> deadlock) | - | M5 bench_exchange floor rows |

## The ranked route after round 2 (supersedes the round-1 table for pp; tg route unchanged in shape)
MEASUREMENT BATCH (one ~60-min box session, no engine code except 2 one-liners): M1 width-192
CHUNK_TIME row; M2 dense-fp4 bench column; M3 parse mb-M7 existing rows; M4 flash-mma bench sweep;
M5 bench_exchange floor/slope + fence-A/B variants; M6 axpy-collapse prefill-only rerun; M7 gemv2
v3/shared close-out + attn4 n=5 hygiene; M8 one nsys (2 chunks + 1 k4 round); M9 fill lap. Fix the
two dead-code defects (unreachable head lap; stale ring_cols 53 MB) in the same pass.
THEN, in order (REVISED after round-3: fp4 dead, mma+flash are the show): (1) item-5 completion
(slice-2 absolute-block splits; batch1 graph-vs-eager decision now matters because M8 killed the
graph alternative) -- this is the unlock for the TWO surviving class levers; (2) MmaF16 chunk flip
(+38% short / +26% depth, already measured, ships with 1) + flash-mma stage flip (~4x on the 27.7%
attention stage -> -22..-27% of the depth row); (3) width ladder 192/256 (+8-9% pp); (4) axpy+n-row
elementwise collapse (+2-5% pp, bitwise); (5) bf16 wire re-priced on remaining wire (~+3-8% pp);
(6) e4m3-k32 for FP8 spans (shrunk target: dense fp8 mma already 22-49 TF, probe first); (7) L11b
dp4a integer-dot (tg idea, new quality class, kernel probe); (8) fence-scope trim (~1 ms).
DEAD POOL (do not revisit without new data): fill overlap, prefill graphs, w=5/48-row mma, 16-col
gemv widening, copy-engine carrier, A-quant amortize standalone, f16 x-planes, L2 depth leg
(unless M3 kt256 rows surprise), drop-release ring protocol.

---

# Round-3 probes (n2-* batch, 2026-12-01 afternoon)

**L1 KILL — dense fp4 == dense mma-f16.** prod_dense bench, REAL shapes, M=64: mlp_up [17408,5120]:
ffma 0.627 ms (18.2 TFLOP/s) | mma-f16 0.235 (48.6) | **fp4 0.243 (46.9) = 0.97x**; mlp_down:
mma 0.517 (22.1) | fp4 0.602 (18.9) = 0.86x (slower). M=128 up: fp4 0.483 vs mma 0.425. fp4 leads
only at M=8 (floor). rel-vs-gemv: fp4 **1.9e-1**, mma-f16 4e-4. The celebrated 2.77x was a
grouped-MoE-shape artifact; W4A4 buys NOTHING on this pack's dense spans. The mma-f16 flip
(already measured 207->285 short / +26% depth) IS the GEMM lever, gated on item 5 only.
T-20261130-01 step 2 CLOSED dead; L9's k32 upside shrinks accordingly.

**L4 RE-PRICE UP — flash-mma ~4x the attention stage, direct bench.** depth 258k n=128: shipped
verify-style pass 115.7 ms vs mma plan 20.4 ms; mma sustains 660 GB/s demanded (74% DRAM) vs the
pair's documented 135. Scaled to chunk-64 @ mean-58k: stage 207.9 s -> ~45-60 s = **-22..-27% of
the 649.8 s row (pp@117k ~181 -> ~232-246)**. FFMA-flash = 1.08x stays authoritative for the FFMA
arm; the "3.6x implied" died with the mb-M4 fill subtraction (same contaminated derivation L7
killed). Bench-only defect logged: two-card 512-row case errors invalid-argument at flash test
:892 (splits-16 partial sizing or window alignment) — fix before using that arm.

**L11 CONFIRMED DEAD (serving card).** nvfp4_gemv2 rerun: v3/shared **0.356x**, v4 0.824, v2 0.196.
Scalar shared nvfp4 gemv = 556.8 GB/s / 990 Gelem/s at 17408x5120 — note scalar 556 vs the batch
twin's recorded 410: the BATCH kernel is the laggard at n=1; revisit batch-gemv geometry separately
(it feeds step_batch verify too). L11b (dp4a integer-dot) remains a new-quality-class idea only.

Pending: n2-m1a/b (GEMM laps width 64 vs 192), n2-m6full (post-collapse 117k row), n2-m6gate
(ids battery for axpy-collapse + ring_cols change).

**n2-m1a/b — width ladder 64->192 on Ffma: NULL (+0.7%, 243.0->244.7 tok/s @16k, laps identical).**
The staging-bound tile does not profit from wave fill (PP4's 1.30x wave model refuted in situ;
PP2's attention-fill argument refuted too — verify-pass count scales with n). R11's wide-M kill
CONFIRMED with direct A/B. Re-open ONLY under MmaF16 (bench M-scaling 48.6->62.8 TFLOP/s M64->512
suggests +25% ceiling there — measure after the flip, not before).

**n2-m6full — post-split prefill-only @117k = 636.8 s = 183.7 tok/s.** Laps: mlp 211.9 s (33.3%,
-115 s — the gateup wire, byte-model matched a third time), attn 208.6 s (32.8%, NOW CO-#1),
qkv 123.2 (19.3%), gdn 90.4 (14.2%). Revised endgame: MmaF16 (~2.5-2.7x both families per n2-m2*
-> -130 s) + flash-mma (-150 s) -> ~350 s = 334 tok/s; + width-under-mma + wire/re-layout -> honest
destination ~450-560. 1760 needs sustained ~45 TFLOP/s/card mma: our bench tile already does
48.6-62.8 at M>=64 — the distance is in-situ utilization (rounds, staging, waves), no missing
opcode class remains after fp4's kill.
