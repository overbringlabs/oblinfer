---
id: R-20261201-02
date: 2026-12-01
status: standing
areas: [qwen35moe, serving, gpu]
source: two-wave deepseek/deepseek-flash fan-out (2 investigators, 11 adversarial reviewers), 2026-12-01
question: Ranked, verdict-corrected lever map for qwen35moe — close the pp gap vs llama.cpp (0.75x @251k, ~0.5x @turbo 32k) and raise tg (spec gain 1.16x vs their 1.93x; 233 vs 279 @32k)
---

# qwen35moe pp/tg lever collation (investigate x2, adversarial x11)

Method: two read-only investigators built the lever lists from the handoff anatomy
(`plans/20261130_qwen35moe-handoff.md`) against `/home/tisaak/git/llama.cpp`; eleven adversarial
reviewers then attacked each lever at HEAD (post step-4 wiring `28ec6e5`). One reviewer compiled the
kernels with the project flags to settle a register claim. Every corrected number below carries the
reviewer's arithmetic; file:lines are theirs, spot-verified where load-bearing.

## Now worth doing (cheap, bounded)

| # | lever | verdict | corrected gain | cost | do first |
|---|---|---|---|---|---|
| 1 | **case-3 dispatch port** (T6) | CONFIRMED hole | width-3 row ~-39% round; k=2 currently overpriced by `verify_ema[3]` | 4 lines, 3 sites (`batch_gemv.cu:303-320`, `batch_moe.cu:420-426,:435-441`) | static: `grep -n 'case 3' kernels/batch/*`; then cost(3)≈cost(4) probe |
| 2 | **verify-attention pair-grid reorder** (T1a) | 2-line falsifier | if pair blocks co-reside, L2 may absorb the 4 KV passes and the MMA port shrinks to the arithmetic term only | 2 lines (`batch_attn.cu:350` blockIdx.z->x) | run before any MMA port |
| 3 | **CP=2 ring on the dense mma path** (P5a) | 1 template arg | attacks the barrier-serialized stage P1+P5 reviewers independently identified as the real stall (`prefill_tile.cuh:895`, 46.6<48 KB) | S | attribution bench: stage-only vs compute-only at `in_proj_qkv` |
| 4 | **drafter-head read-shape A/B** (T3a) | settle a disagreement | T3 says `gemv.cu:149` 4B/lane -> 0.608 ms; T5 says the 0.370 vectorized fix already shipped (`decoder.cu:5838`) | 30 s bench vs `head_ms` print | one run decides; split-K variant DEAD (needs +143 MB plane for +0.8%) |

## Real levers, re-priced (M/L)

| # | lever | verdict | corrected gain | cost | gate |
|---|---|---|---|---|---|
| 5 | **batch kernels at n=1 via step() port** (T2) | SHRINK from +30% | **+10-13%** raw (114.9->~127-130 @251k): only 1.56 GB dense+head re-rates 520->773 GB/s | 4-line port + re-anchor every bitwise ids gate (~2.3% tie flips) | fix the rigged bench cost-loop first (`test_qwen35moe_step_batch.cpp:481` unsets the env before timing) |
| 6 | **MMA verify attention** (T1b) | REAL, wrong mechanism | qwen38 analogue measured **-8.4% round, +13.2% tok/s**; band -8..-17% here | 64-row smem shape (~103 vs 60.9 KB) or 32-row caps n<=4; split rule must move 35-cols->sm_count | port `test_qwen38_batch_attn4`; after #2 |
| 7 | **real-alpha k sweep** (T5) | measurement, not policy | `choose_drafts` already re-maximizes — no k change to ship; but the harness cannot rank k>=5 today (E=6.40 printed for BOTH k=5 and 6) | M: ids-file prompt, gen>=128, sweep 1..7 at 1024/32768 | fix E-saturation first; feeds #1's regime |
| 8 | **Q-as-B-operand prefill FA** (P1 remnant) | REJECTED as specified, remnant real | 1.05-1.15x pp (62->48-55 ms attn @turbo 32k) | multi-step (swizzled ldmatrix; occupancy-2 unreachable at the current split policy) | `QWEN35MOE_ATTN_MMA2` behind FP64 gate, splits pinned 2/4, >=3 runs (4% spread) |
| 9 | **layer-split prefill: gate before pipeline** (P2) | ceiling KILLED, test survives | 1.16-1.61x @32k only if bands were off (unresolved); ~1.0x @262k; pipeline = multi-day rework on the L-20261201-03 invariant | measurement S, pipeline L | same binary, saved JSON, ep vs layer-serial @32k+131k, K8V8 FP4=0; reproduces (or kills) the ungated 4737-vs-3170 row |
| 10 | **card-1 idle dense wall** (emergent from P4+P3) | NEW direction | ~17 ms/chunk of dense stages (linear-in 9.3 + gdn 4.4 + linear-out 4.3) run card-0-only while card 1 finishes experts ~2x later; this, not hop slots, is the ep-prefill imbalance | M | CHECK COLLISION FIRST: falsified "tp-dense balance" (283 vs 106 ms) is per-GEMM column split + hop; this is whole-stage offload with row-split input — adjacent, not identical; #9's ep-vs-layer bench partly measures it already |

## Killed (with receipts)

- **T4 N=8 register spill** — ptxas at HEAD: `batch_gate_up_kernel<8>` = 162 regs, **0 spill stores/loads, LOCAL:0**; the two-N=4-pass cure ADDS ~+1 GB/card re-reads (-1.1..-2.3 ms). Slope residue belongs to attention passes (#2/#6) — attribution, not templates.
- **T3 as scoped (split-K drafter head)** — cited lines are the test-only `draft()`; the serving chain already keeps ids device-side with one sync per round.
- **P4 3rd hop slot / deferred axpy** — merge wait is ~98% stall on card 1's expert chain (4.02 MiB slots trivial, wait is real work elsewhere); `x += moe -> norm_{l+1}` edge is not reorderable; "more exchange slots will not help" already in the falsified list — re-confirmed.
- **P3 GDN head split** — stage is 2.1% of the block (3.3 ms/chunk measured), not 12% (that figure was qwen38 arch/width); the 190 MB/chunk wire needs 58 GB/s sustained, PCIe5 x8 gives 31.5 — wire costs 1.8x the work it distributes.
- **P5 as priced (W8A8 QMMA)** — QMMA.16832.F32.E4M3.E4M3 assembles on sm_120a (datacenter-only fear dead), but the stage sits at its own measured tile ceiling (41.6 vs 39.2 TFLOP/s best bench) and FLOPs were half-counted; corrected 1.02-1.05x; absorbed by #3.

## What the panel changes about the gap

- The tg story after corrections: raw +10-13% (#5) and verify-round -8..-17% (#2 then #6) stack to roughly **150-170 tok/s spec-on @251k** vs llama.cpp 137.4 — passing them is plausible without any new physics; the k-policy needs no change (#7 is measurement hygiene).
- The pp story: no single lever closes 0.75x. #3/#8/#9/#10 each address the same measured anatomy (dense-on-card-0 + attention at ~55% roofline + wire 21 ms); order them by the two cheap benches (#3's attribution run, #9's ep-vs-layer row) before writing kernels.
- Cross-reviewer disagreements are named in-line (#4, #9) — each resolves with one existing-binary run; none blocks another.

## Depth-matched truth table vs llama.cpp (supra @251k, 2026-12-03, agent + commit 59109a3)

CORRECTION of earlier claims in this file and the session reports: the "layer pp 1.88x/1.37x/4312"
comparisons were DEPTH-MISMATCHED (4,312 = layer @131k vs llama 3,126 = spec-loaded @251k). The real
depth-matched picture (llama f6d944f6d, LibertAIDAI Q8mix+MTP, draft-n-max 2, greedy, /tmp/soak logs
+ ~/keep/llama-real-spec/):
- pp: llama plain 4,039 (prompt-insensitive) / llama spec-loaded 3,131 (their own 22.5% pp tax
  reproduces). Ours: layer 2,963 @258k, ep 2,160. VERDICT: **-5% vs their spec-loaded pp, -27% vs
  their plain** — pp at depth is LOST and compute-shaped (chunk-attention instruction mix; five
  re-shape variants including P1's MMA2 all measured down — MMA2 1.06-1.13x SLOWER, e2e confirmed,
  m1/s4 row-63 margin trip config-deterministic).
- tg: llama prose spec 89.9 = 0.996x their plain (MTP earns NOTHING on natural prose; alpha 0.416);
  llama code spec 130.8 (1.45x). Ours: ep raw 110.7, layer raw 103.4 — already +14-23% over llama's
  PROSE tg (spec or not), parity-to-ahead on code (our spec@k=3..5 projections 121-137). The tg bar
  to beat is **130.8 (code)**, and it is ACCEPTANCE-shaped (drafter alpha, verify-row cost), not kernels.
- Implication for serve posture: spec-on is a per-content policy for BOTH engines (theirs loses on
  prose too); the open war is pp-at-depth, and the named remaining axes are the dense GEMM stage
  (P5a QMMA/e4m3, parked on the 4-byte arena alignment — now more valuable since the tile path is at
  its own ceiling) and whatever the 37 ms "rest" bucket hides.

## Measured: the real-alpha k-sweep (agent, 2026-12-02, commit 124bd72)

Harness truth found while running it: `SPEC_GEN` exists (gen is not hard-coded — ran 256), but there is
NO ids-file input and `SPEC_PROMPT` ignores `SPEC_DEPTHS` — "real prompt at depth" is a harness FEATURE,
not a knob. Anchor prompt dumps banked to `~/keep/qwen35moe-sweep/` (prose_city/weather/bread/explore)
as future ids-file inputs.

- E-saturation correction VINDICATED: at gen=256, E' tracks theory (k+1 at alpha=1, peaking 6.51/6.68
  at k=6/7 @258k); the old 6.40 plateau was pure window artifact (plans:203-210 corrected).
- Depth cost curves (cyclic prompt, alpha=1): verify slope +2.0 / +2.6 / +3.7 ms/row at 32k/131k/258k;
  draft inflates 0.6 -> 1.5 ms/draft with depth. Recommended fixed k = **3 at every depth**; k>3 buys
  only cost. Real-alpha short runs project spec at 258k as NET-NEGATIVE for prose (0.98x plain) and
  ~1.09-1.24x for code — content decides whether spec helps at product depth.
- NEW DEFECT A (deterministic): fixed-k arm `prose_weather` k=1 breaks ids vs plain decode at token 108
  (256 vs 256; loop 3229 vs plain 18632), re-run identical, adaptive arm of same prompt passes —
  spec-k=1 should be near-trivial; engine untouched, repro = spec_prose2_q256 sequence.
  ROOT-CAUSED 2026-12-03 (agent qwen35moe-defectclose, lesson L-20261203-01): not the accept loop, not
  k-specific. At HEAD (`git diff 124bd72..HEAD -- native/src/arch/qwen35moe` = empty) the loop arm breaks at
  output token 32 = position 164 in EVERY arm — adaptive (152 rounds), fixed k=3 (120), rerun-rollback (20
  rounds + 220 plain steps) — same index, same pair (loop 26957 / plain 11592), so it is position-determined,
  not round-determined. The sweep never ran in these reproductions: it aborts behind the failing loop arm.
  New harness control `QWEN35MOE_SPEC_ORACLE=k` (batch path alone — the plain tokens through `step_batch`
  blocks, no drafter, no checkpoint, no replay, no recorded inputs) breaks at the same token 32 at k=1 and
  k=3 → the verify path's arithmetic, not `spec_generate`. `QWEN35MOE_TOPDUMP=1` gives the mechanism: at
  pos 164 the sequential top-2 gap is 1.4e-3 (8e-5 rel) while the verify row's logits sit 7e-3 (4e-4 rel)
  off the sequential ones — a near-tie crossed by per-position batch-vs-step noise (residual row 0: 5e-6 rel;
  recurrent-state outliers after one batch row: gdn 6e-5, conv 1.5e-4). `SKIP_MOE=1` or `SKIP_ATTN=1` makes
  the batch-only arm id-equal for all 255 tokens, so the noise lives in the verify-width MoE and attention
  kernels (`kernels/batch/batch_gdn.h:15-17` already says the recurrence agrees "to fp32 rounding, not
  bitwise"). Open sub-question for the parity work: the same row-0 residual comparison inside the full loop arm
  measured 1.5e-4 relative against the control's 5.2e-6 — ~30x more, unattributed; the checkpoint, the recorded
  inputs and the drafter's stream are the only things the control leaves out. NOT FIXED: bitwise parity between
  the verify and sequential paths is a numerics-by-design change with a verify-throughput cost — ruling needed
  (todo/20261202_lever-exec-open-defects.md item 1).
- NEW DEFECT B (policy): `choose_drafts` collapses to plain on prose (0/3 accepted in warmup_rounds=2,
  alpha_hat has no prior) — over-drafts-or-never semantics starved; adaptive beat fixed nowhere on
  prose, matched/beat on code (273.6).

## Measured (2026-12-02, agent leverexec + parent) — verdicts against the claims

| lever | claim | measured | disposition |
|---|---|---|---|
| #1 T6 case-3 | width-3 ~-39% | verify step @258048 **25.59 -> 21.34 ms (-16.6%)**, lm_head@n=3 1.364 -> 0.526 ms, n=3<n=4 inversion gone | SHIPPED (2d3dce3) |
| #2 T1a pair-grid | cheap L2 falsifier | verify **-1.6% @32k .. -4.8% @262k**, ids bitwise | SHIPPED (2d3dce3) |
| #3 P5a CP=2 ring | 1 template arg | **fault**: cp_async8 vs 4-aligned e4m3 bases — every chunked prefill traps | REVERTED, parked (T-20261202-01.3) |
| #4 T3a head A/B | settle 0.608-vs-0.370 | **0.380 ms @ 753 GB/s** — vectorized side right | KILLED |
| #5 T2 batch-at-1 | +10-13% | **0.80x** — batch kernels are SLOWER at n=1 once the cost loop stops lying | KILLED by its own test |
| #6 T1b MMA verify attn | -8..-17% | #2 banked the L2 share (-1.5..-4.8%); the remaining FMA-bound share needs the 64-row smem rework | PARKED behind profile evidence |
| #9 P2 layer-prefill pipeline | 1.16-1.61x after rework | **layer-SERIAL already 1.88x ep @32k, 1.55x @131k** (FP4=0, 3x repeats, spread <=0.2%); the recorded 4737 row reproduces at FP4=1 | SUPERSEDED — adopt serial layer prefill, gated by the row-0 flake (T-20261202-01.2) |

Panel side-effects now open: `model_qwen35moe_mtp_accept` FAILS at depth 1024 ("anchor save state:
invalid argument", pre-existing, isolate per T-20261202-01.1 — it gates the k-sweep #7 and step 5),
and the bench's fp4 first-block contract line reads as a regression but is a calibration artifact.
Net to the ranked plan: tg gains banked so far = case-3 + pair-grid; T2/T3/T4 dead; the pp story
inverts — the pipeline was never the prize, serial layer prefill already beats ep 1.55-1.88x.

## Measured correction: the E-saturation claim (#7), static

The T5 reviewer's "harness cannot rank k>=5" is right in conclusion, wrong in mechanism, and there is no
rounds-accounting bug. `spec_generate` emits two tokens before the first verify round — the seed (`mtp.h:484`)
and the forced plain first step (`:513`, `first_round` -> k=0) — while the sweep prints `E = s.tokens / s.rounds`
(`test_qwen35moe_mtp_accept.cpp:739`). With gen=32 that is exactly `32/5 = 6.40` for k=5 AND k=6 (both finish in
5 rounds: 1+1+6x5 vs 1+1+7x4+2), independent of acceptance; the reviewer's "E must equal k+1 at alpha=1.0"
ignores the truncated last round. Fix for the k-measurement step, in priority order:
1. sweep rows print `E' = (s.tokens - 2) / s.rounds` and the run uses gen >= 128 so the window stops dominating;
2. re-read the k=5..7 rows — if E' at k=7 still sits ~6.4 with alpha_7 < 1, the saturation is REAL drafter decay
   and kmax beyond ~6 buys only cost; if E' climbs with k, the original table was pure window artifact;
3. no change to `choose_drafts` (it already re-maximizes E/T from measured widths; over-drafts only).

## P1 remnant — CLOSED NULL (2026-12-03, parent + agent)

Q-as-B MMA2: FP64 oracle green (rms 3.9e-4), ids parity at 4096/16384 — but the isolated kernel is
1.06-1.13x SLOWER on ALL 33 paired rows at equal block counts (32k/98k/258k), and the 12-run e2e
confirms (78.25 -> 79.57 ms/blk at 32k; decode 142.8/142.3 unchanged). The m1/s4 row-63 margin trip is
config-deterministic rounding, another reason never to enable. Flag stays off; the prefill-attention
re-shape family is fully falsified (6 variants: half-group occupancy, ldmatrix.trans, one-warp/head,
K8V4, 4-query packing, Q-as-B). Remaining pp axes: P5a fp8 dense rate (in flight) + the unattributed
"rest" bucket.


## P5a / #5 — native e4m3 dense QMMA (2026-12-03, agent qwen35moe-p5a)

**Un-killed.** The round-2 kill of #5 ("the stage sits at its own measured tile ceiling 41.6 vs 39.2
TFLOP/s") measured a *staging* ceiling, not an opcode one, and the round-3 FP4 row that justified it
(fp4 0.97x of mma-f16) killed FP4, not FP8. Opcode gate first, on supra (`/tmp/fp8mma_probe`, sm_120a,
CUDA 13.3): `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` assembles and emits native
**QMMA.16832.F32.E4M3.E4M3** (cuobjdump; `HMMA.16816.F32` and `OMMA.SF.16864...` beside it), the fragment
probe is exact (lane sum 128 = 4x32, deviation 0), and chained independent accumulators give
**f16 102.0 -> e4m3 204.2 TFLOP/s = 2.00x** (mxf4nvf4 k64 814.1 = 8.0x, which is why the FP4 tile's 0.97x
was staging-bound, not instruction-bound).

Isolated dense GEMM through the shipped module (`bench_prefill_gemm`, real shapes, synthetic weights,
same tile and same global bytes both ways, 5 reps):

| shape | M | FFMA | mma-f16 | e4m3 | e4m3/mma |
|---|---|---|---|---|---|
| in_proj_qkv [8192,2048] | 512 | 18.5 | 50.5 | **92.0** TFLOP/s | **1.82x** |
| attn o_proj [2048,4096] | 512 | 18.3 | 46.1 | **86.3** TFLOP/s | **1.87x** |
| attn o_proj | 128 | 11.3 | 27.4 | 42.3 | 1.54x |
| in_proj_qkv | 64 | 13.0 | 33.0 | 49.0 | 1.48x |

**Alignment (T-20261202-01.3 closed): cure (a) landed.** `placement.cpp` gives the expert-parallel dense
slots a 16-byte start (`kDenseSlotAlign`) and rounds each area so the uploader's summed cursor stays
aligned; `uploader.cpp` rounds the model area. Readout: `[plan] dense slots: worst offset % 16 = 0`, and the
parity test prints `fp8 plane align=0`. The tensor-parallel and layer layouts were already `kPlaneAlign`.
The tile's ring copies 16 bytes, and the launcher falls back to synchronous 4-byte staging for any plane it
cannot prove aligned, so the mode cannot fault the way the parked CP=2 attempt did. placement / capacity /
upload / the 143-check FP64 parity test all green. #3 (CP=2) is absorbed here: the ring now ships inside the
e4m3 path, which is the only dense form that needs it.

End-to-end pp (supra, ep default, `QWEN35MOE_PREFILL_FP4=0`, same binary, 3 runs/arm):

| depth | flag off | flag on | gain | spread | decode off | decode on |
|---|---|---|---|---|---|---|
| 32768 | 3580.2 | **3834.1** | **+7.1%** | <=0.14% | 142.08 | 141.43 (-0.5%) |
| 258048 | 2158.8 | **2243.0** | **+3.9%** | <=0.25% | 110.63 | 110.77 (+0.1%) |

**Numerics: a lossy class, and the ids gate is what stops it.** The FP64 oracle bounds the e4m3 arm at
1.54e-2 .. 2.74e-2 of the output scale (`in_proj_qkv`, M = 1..512) against mma-f16's 1.28e-4 on the same
rows — the weight side is exact (e4m3 is what the pack stores), so the whole error is the 3-bit-mantissa
activation rung, i.e. the same *kind* of loss `Fp4Mma` already carries, one rung finer. Real layer-0
activations reach |x| = 20.3 with none over 448, so the tile quantizes at a tensor scale of 4.0.
But with the lossless arm pinned (`FP4=0`) the chunked path is no longer byte-identical to the per-token
reference: ids match at 16384 and differ at 4096, generated token 31 of 32, on a near-tie (per-token
top1-top2 margin 4.06e-01, chunked 5.91e-02), and the bench's lossless contract line reads OUT OF CONTRACT
(relative logit delta 3.8e-01 at 4096, 5.0e-02 at 16384). Decode and the spec gates are untouched
(`model_qwen35moe_decoder` ALL PASS with the recorded ids, `step_batch` clean) — this is prefill-only.

**Verdict: ship default-OFF, hold the default.** The lever is real (+7% pp at 32k, +4% at depth, 1.8x on the
dense GEMM itself) and costs nothing while `QWEN35MOE_PREFILL_FP8MMA` is unset. Making it the prefill default
is not a kernel question: it trades the lossless chunked-prefill ids contract for ~5-7% pp, and the harness
gate that protects that contract is the one that goes red. Ruling asked in `todo/20261202_lever-exec-open-defects.md` item 3, which this closes for alignment and reopens for numerics.
