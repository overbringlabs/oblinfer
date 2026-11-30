# qwen38 vs llama.cpp — gap synthesis and ranked levers (2026-11-29)

Inputs: three deepseek scouts (llama.cpp spec-flow; llama.cpp CUDA economics; qwen38 round audit — their
file:line refs carry through), cross-confirmed by the qwen35moe session's independent synthesis
(`20261129_three-way-gap-synthesis.md`, commit `204361b`). Measured qwen38 today: n=1 graphed 41.6,
spec k=4 64.86 @ 1k ids-exact, 28.24 @ 258k fake-fill. Reference: 31.3 raw / 79-82 spec'd (real
prefills, layer split — see §1).

## 1. The framing corrections (all verified by arithmetic or two independent sources)

- **llama.cpp's numbers are ONE-CARD numbers.** Default `-sm layer`; the scheduler host-syncs between
  splits (`ggml-backend.cpp:2293-2301`). Their 31.3 raw = 21.9 GB through one card = 686 GB/s ≈ 77%
  of that card's floor. Not TP, not 38%. Two sources agree.
- **Our NVFP4 GEMV is NOT at peak — it is the weak kernel.** Recomputed from my own nsys table:
  MLP+head NVFP4 = 5.17 GB/card in 12.6 ms = **410 GB/s (46%)**; the FP8 GEMVs run ~766 (85%). My
  earlier "920 GB/s ≈ peak" was wrong (all weight bytes ÷ NVFP4-kernel-only time). Lesson L-20261129-01.
  Shared kernel (`kernels/quant/nvfp4_gemv.cu`) — the fix lifts the MoE pack too.
- **Our draft round costs 2× what I recorded.** The loop runs 7 drafter rows + 5 head passes per
  k=4 round (3 single drafts + the w-row chain whose output is dead code): ~7.3 ms/round, not 3.5.
  Arithmetic reconciles the measured 44.2 ms round (36.5+7.3+0.4 ≈ 44.2 ✓).
- **Their 79-82 is real-context; our depth rows are fake-fill** (uniform-softmax filler drags α
  0.82→0.58). Part of the "gap" at depth is a measurement regime, not the engine. Phase 5 settles it.

## 1b. FALSIFICATION PASS (2026-11-29, scout A, commit a8c0050) — §1's lever #1 was WRONG

NVFP4's 410 GB/s is not "46% of peak": fp4 carries 0.5625 B/val vs fp8's 1.0, so per ELEMENT the
shared kernel runs 729 G-val/s against fp8's 766 — 95%. Comparing GB/s ACROSS encodings was a units
error stacked on the earlier aggregate error. The decode-ALU hypothesis is dead (LUTs measured
SLOWER: __constant__ replays per lane-index; V4 __ldg +5-13% span-rows only, kept bit-exact).
What the corrected lens shows: per weight byte the kernel streams ~7 bytes of fp32 x re-reads
(20 KB x per 2.9 KB row) — the real GEMV lever is x staging / multi-row warps (new brief; MUST be
ncu-measured before any ms claim). Revised lever order:

| # | lever | est. spec tok/s @1k | status |
|---|---|---|---|
| 1 | draft hygiene (dead chain out, −2.2 ms) | 64.9 -> ~68 | LANDED a8c0050, GPU gate pending |
| 2 | fp8 MTP planes (draft bytes /2) | ~71 | LANDED gated, alpha check pending |
| 3 | shared-row batch attention (n=4: 2->1 KV passes) | +~10-15 at depth | NOT STARTED — now the top real lever |
| 4 | x-staged/multi-row GEMV (true form of old #1) | unknown-until-measured | needs ncu on supra |
| 5 | bf16 exchange wire (owner call) | +5-6 | T-20261128-02 |
| 6 | Phase 5 real prefill | unlocks honest depth α | last unstarted phase |

## 2. Why we are behind on spec, term by term (1k context)

| term | ours (ms/round) | theirs (ms/round, derived) | verdict |
|---|---|---|---|
| verify (4 rows) | 36.5 | ~33 (weights dominate; dp4a reuses the n=1 kernel, 4 accs/row) | close — but ours carries +9-13 ms exchange ×4 bytes |
| draft (3 toks + head) | ~7.3 | ~7-9 (1.57 GB/draft at their rate, +3 host syncs) | wash |
| rollback | 0.4 + 0.7 snap-write | ~0 (rs-snapshot index write / replay-in-next-ubatch) | theirs cheaper at state, we win vs our old replay |
| logits/host | 0.1 (2 pinned floats) | ~2 (4×248k fp32 = 4 MB D2H + 4 CPU samplers) | **we win — keep** |
| base n=1 quality | 24.2 (floor 13.9) | 32.0 (floor 24.4) | our edge is TP, not kernels |

Net: we lose the round on (a) the NVFP4 kernel deficit in every step, (b) exchange bytes ×4 at
verify, (c) draft-row duplication, (d) depth attention ×2 re-read. We win on logits, argmax fusion,
and the raw bandwidth split. Theirs is 79-82 at REAL depth — our honest apples-to-apples at real
1k-ish text is the 64.86, and the levers below close it.

## 3. Ranked levers (expected qwen38 spec tok/s at 1k unless noted)

| # | lever | est. gain | evidence / first experiment |
|---|---|---|---|
| 1 | **NVFP4 GEMV 410→766 GB/s** | 64.9 → **~78** | one ncu run (`dram__bytes_read.sum`, issue/occupancy on nvfp4_gemv_kernel) vs the fp8 kernel's same counts; suspect: block-scale plane read pattern (UE4M3 every 16) and 2× scale ALU per block vs Q4_0 (their note: same penalty exists in their LUT path) |
| 2 | **draft hygiene**: delete dead w-chain (−1.26), one extra single draft; then head-pass fusion or fp8 MTP planes (−2/−1.5) | +3 → **+~85 with #1** | ids gate already covers it; fp8 planes = owner parity call + Phase-2 MTP oracle re-run |
| 3 | **shared-row batch attention** (KV row loaded once for all n rows, not pairs) | +10-12 ms at 258k (28.2 → ~40 fake-fill; parity-class at real depth) | `batch_attn.cu:323-417` grid (pairs, splits, n/2); llama.cpp's MMA path shares 8-32 cols — copy the SHAPE, not the code |
| 4 | **bf16 exchange wire** | n=1 −2.2 ms, verify −4.5 | owner call `T-20261128-02` (parity); staged-ring alternative is DEAD (colleague ceiling numbers) |
| 5 | **real-prefill depth measurement (Phase 5)** | unblocks honest α; expect E 2.0→2.9 at 258k | the fake-fill artifact is documented; Phase 5 unstarted either way |
| 6 | adaptive draft count (they have NONE — fixed n_max) | +5-10% at depth | k=5/6 net-negative TODAY only because of the w≥6 replay fallback; #1+#3 change that math |
| 7 | verify-step graph capture | unknown-small (n=1 lesson: +1.5) — bundle with elementwise fusion (672 row-loop nodes) | seam list in scout-3 Graph-gaps; not before #1 |

Sequence: #1 first (it moves n=1 AND verify AND spec, and it's one profiling run to root-cause);
#2 is a half-day; #3 is the depth unlock; #4/#5 are decisions/dependencies outside kernels.

## Execution status (2026-11-29, session qwen38-parity)

Lever numbering follows the §1b revised table.

| row | what | state | evidence |
|---|---|---|---|
| 1 | draft hygiene | **GATE PASS** (row `mtp`): spec **70.20 tok/s @1k ids-identical**, 0/72 row flips, round 15.5 -> 14.2 ms; +8.5% over the 64.69 baseline, estimate ~68 beaten | /tmp/qwen38-par-mtp.log |
| 2 | fp8 MTP planes | **GATE PASS** (rows `mtpfp8`, `fp8q`): **73.66 tok/s @1k ids-identical**, E 2.91; quality worst relmaxdev 0.035711 = the e4m3 format bound 16/448 = 0.035714 — at floor | /tmp/qwen38-par-mtpfp8.log |
| 3 | shared-row batch attention | **LANDED 375cc4c** — supra unit gate green (24 checks; flip risk 5.5e-6); dispatch depth-gated `kVerify4Depth=131072` from the measured crossover table (1.148@16k / 1.024@65k / 0.967@131k / **0.926@262k**); model ids gate at depth: **teacher-forced 0/64 flips + spec≡greedy 64/64 PASS** (row `mtpdepth`) — the only FAIL was the alpha-precondition gate asserting coherent-text acceptance on the fake-fill regime (root-caused, precondition guard added, rerun queued) | §1b estimate "+10-15" was optimistic — it assumed the 2->1 KV pass converts ~0.5x; measured 0.926x. The FFMA shape cannot take the rest; that is row 3b. verify@131k = 49.73 ms/step vs 36.55 @1k: depth attention confirmed as the dominant term for row 3b |
| 3b | **MMA verify attention** | **LANDED + BAKED 2026-11-29** — unit 76/76 on supra; ids-at-depth 131k ALL PASS (0/64, spec≡greedy); memcheck: zero invalid accesses (34 teardown API errors filed as T-20261129-03, pre-existing, not this code). Wave rule baked: `attn_splits_deep_ = sm_count_` for mma-shaped verifies only (predicate shared with the kernel via `batch_verify_wants_mma`), decode stays sm/3 — the pin A/B proved the global bump regresses 1k by 5%. Model rows (baked, default env): **1k fp8 73.80** ids-exact (new best; 73.66 pre-bake), 1k default 70.59 (vs 70.20), **131k fake-fill 44.66** (vs 39.45 default-wave, +13.2%), verify 43.41 vs 47.38 ms | depth rows now beat the pin-everything numbers at both ends |
| 3d | **Checkpoint availability** | **RESOLVED 2026-11-29**: `RadixArk/DaisyRose-27B-NVFP4` @ d7a48599 re-downloaded to supra (~21 GB, verified 2194 tensors, native MTP 15/15 incl. mtp.fc) after the /DATA HF-cache wipe + two reboots. `nvidia/Qwen3.8-27B-NVFP4` confirmed as the native-MTP drop-in alternative; QAD's MTP is GRAFTED (no fc chain) — unusable for spec decode | `hf download` restored it; lineage anchors re-verified by the green rows |
| 4 | x-staged/multi-row GEMV | policy D-20261129-01: differential A/B design (no counter dependency), ncu confirmation later if infra opens. Not started yet | notes /tmp/nvfp4_gemv2_notes.md |
| — | **nvfp4_gemv2 ruling (supra, 2026-11-29)** | row `nvfp4` RC=0, bitwise all pass; **V4 loses on the serving card**: v4/shared 0.997 at 4096 rows, 0.821 at 17408 (local 5060 Ti showed 1.131 — the gain is card-dependent). Ruling: shared `kernels/quant/nvfp4_gemv.cu` stays the decode kernel; the qwen38_nvfp4_gemv2 unit stays unlinked. The lever remains only the x-traffic axis (row 4). | /tmp/qwen38-par-nvfp4.log |
| — | load re-gate post-scouts | **PASS** (row `load`): anchor ids `2739 1822 363 ...` exact, planes byte-checked, determinism green, `QWEN38_MTP_FP8` default-off unchanged. | /tmp/qwen38-par-load.log |
| 5 | bf16 exchange wire | **PARKED by D-20261129-01** behind row 3b's gates; unpark rule in the todo body | T-20261128-02 |
| 6 | Phase 5 real prefill | **P0 CLOSED** (parity exact at {512,1003,1024,4096}, ingest 40.2->121 tok/s @short, 102 tok/s @117k) • **P1 CLOSED prefill15 ALL PASS 2026-11-30** (fill 119.7 tok/s ~free; drafts 8/8 matched-hidden + 0/8 serving-flow; plane gate retired report-only — L-04 add 3) • **P2 CLOSED ALL PASS 2026-11-30 03:4x**: spec stream IDENTICAL to greedy at 116,984-token real session depth (spec131kb), spec 45.43 vs greedy 36.77 tok/s, E=2.20, 30 rounds/64 tokens; A/B FINAL (ab-llama3 + server log, 12:35): llama.cpp on the identical 117k file — pp=1760, tg=49.90,
   draft acceptance 0.323 / mean len 1.97. THE REFERENCE DEGRADES AT DEPTH: the 79-82 headline was
   shallow-context; at real 117k the target is 50, and we are 45.43 (0.91x) with BETTER acceptance
   (E=2.20 vs 1.97). K-SWEEP CLOSED 2026-11-30 (speck3/5, SAMEPASS, identity ALL PASS each): k=3 ->
   40.85 (E 2.64), k=4 -> 45.43 (E 2.20, BEST), k=5 -> 31.37 (w=6 hits the full-checkpoint fallback,
   ~68 ms/round). Adaptive-k: dead as a lever — the shipped k=4 is the optimum and our acceptance beats
   theirs. The whole depth gap is round cost: bf16 wire UNPARKS (next tg lever), then x-staged GEMV. •
   **P3b 2026-11-30 evening: the audit was the bug (L-20261130-01, 5236f42)** — dump race + fixed-HIDDEN pitch
   manufactured a "chunk-boundary catastrophe". Honest instrument: SPANS_GB chunk = BITWISE vs step_batch at
   width 8 AND 64 (scan<48>, sub-block loops, rounds, boundaries all exact); the wide path's only real delta
   is the cg tile-GEMM class (audit5: 1.6e-5 at L0 -> abs 15 at L56). Old SPANSGB bisection red cells =
   pre-head-copy-fix builds printing uninitialized ids. **P3b CLOSED ec19704**: the real bug was the driver
   reading scratch[63] of an 8-int stack array for the wide-chunk seed — every "got" id was garbage.
   p3b-fix-c64 ALL PASS (ids exact {512,1003,1024,4096} + 16 cont each, 207 tok/s, P1 parity) and
   p3b-fix-c64gb ALL PASS (bit-equal control). **117k identity at width-64 ALL PASS** (p3b-depth-c64FIX2,
   9ced405): spec stream identical to greedy, 45.41 tok/s E=2.20 = the chunk-8 P2 row; prefill+fill
   737.8 s = 158.6 tok/s at 117k. The earlier c64 depth FAIL was the harness reading batch_hidden
   (stale at width 64) for the drafter bootstrap. GDN scan bitwise unit green (85edb37). MMA knob in
   tree; a8b-mma-audit + p3b-mma-c64 queued. |
   depth is the hard regime: raw wins there (41.6 vs 31.3); at 117k real we run 45.43 vs their 49.90 |

Supra queue rows are single `gpu-run.sh` acquisitions with the house gate() loop
(`/tmp/qwen38-parity.sh`, chain pid was 448767); the colleague's runs outrank by yielding.

## 3c. Where the remaining tg gap lives (post-attn4, supra unit numbers)

At 258k the attention launch dominates the depth rows: the unit test's pair-shape n=4 launch is
1.81 ms per card's 12-head range per layer at 262144 rows, against 0.53 ms at n=1 — the +1.3 ms is
per-(query, head, row) FMA arithmetic, not bytes (D's decomposition; the FFMA four-shape removes
only the 0.13 ms duplicate-pass term, measured 0.926x). MMA cuts the arithmetic term itself
8-64x (m16n8k16: 128 MAC/instruction) and one staged KV tile serves 8-32 rows, so the n=1 load
floor also drops. A realistic landing is n=4 at 0.6-0.9 ms vs pair 1.81 — the round-share of that
saving depends on the band plan, and the honest number comes from the rate gate on the model row,
not from this arithmetic. Target gate: `QWEN38_MTP_DEPTH` spec tok/s at 131k+ improves by >15%
under the mma dispatch.

## 4. Big-picture opportunities past parity (where llama.cpp structurally cannot follow)

- **Per-card TP balance**: they have no token axis at all (`ggml-backend.h:404-418`); our split is
  honest 50/50 — prefill and verify both scale, theirs never will (colleague synthesis says the same).
- **Device-side accept**: we merge two host floats; they copy 4 MB full-vocab logits per round and
  CPU-sample (sampling.cpp:698-730). A fully device-resident accept loop (argmax compare kernel +
  in-graph rollback) eliminates the last host round-trips their architecture forces.
- **Draft under the verify graph**: capture chain+verify+argmax as ONE per-card graph pair per n
  bucket (n is template-bound; positions already patch; the seam list exists) — their graph cache is
  2-deep and rebuilds on every draft-length change (llama-context.cpp:453-454).
- **PDL**: live in their decode kernels, zero uses in our tree (`core/pdl.cuh`) — free small-kernel
  latency at the tail of #7's fuse list.
- **The shared-kernel dividend**: #1's fix lands in `kernels/quant/` — both packs get it free.

## 5. Do NOT (inherited + new)

- Do not port their layer split (one-card throughput; colleague §Do-not-1, mine agree).
- Do not chase exchange MECHANISM (staged ring dead at our sizes — measured ceiling 90-93%).
- Do not add continuous batching or speculative k>5 before #1-#3 (measured net-negative today).
- Do not weaken the ids-unchanged gate for any of it.
