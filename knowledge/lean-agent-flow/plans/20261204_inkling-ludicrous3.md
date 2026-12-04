---
id: P-20261204-02
date: 2026-12-04
status: draft
areas: [inkling, serving, gpu, spec]
source: derived from lever map R-20261204-03 (reviews/20261204_inkling-ludicrous3-pp-tg-map.md, commit 94be690) + static read of native/src/arch/inkling/** at HEAD
question: Wave-3 execution plan for the top-3 pp and top-3 tg levers on Inkling-2-Mini — concrete kernel/plumbing changes, gates, gain arithmetic, and an ordered PR plan.
---

# Inkling-2-Mini Wave 3 — ludicrous pp/tg execution plan

> Revision 5 (RV-20261204-02 approved at rev 4; round 3 addressed). **Owner decisions incorporated**
> (OQ2 deprioritize T4, OQ3 KS=4 armed, OQ5 after-T1). T1's KS>1 path is a **two-kernel split+reduce on a
> FLAT grid** `(CS·KS, head_count)` (Issue 20): the cluster was vestigial once the barrier is compiled
> out (no dsmem), and keeping it imposed the GPC granularity that forced 2 waves at M≥2 KS=2. Dropping
> it recovers **single-wave at M≥2 KS=2 on the 70-SM rig (64≤70)**, raising the served-spec floor to
> **+2.8–4.4%** (113-bar corpus); KS=4 is single-wave-feasible at M=1 (128≤140). KS>1 arms are **CS=8
> only** (Issue 21): +48 instantiations on the ~48-kernel attn library → **+~100%** compile, built once.
> The two-kernel design (rev 3) dissolved the spin's residency/reset/register hazards: no co-residency
> deadlock requirement, no counters, A-KS>1 compiles out the epilogue (fits the 128-reg compile cap),
> B is a separate launch_bounds(256,1) kernel, early-trigger B preserves the PDL overlap. PR write-sets
> are whole-file disjoint (PR-2 = attention.cu only; prefill.h comments ride PR-1/PR-3; runtime.cpp +
> pdl.cuh → PR-6). Gains are speedups `Δt/(t−Δt)`; served figures corpus-named. See the review file for
> per-issue responses.

## Overview

Wave 2 shipped the serving profile (`runtime-manifest.json:79-93`: `dense_fp8`, `kv_fp8`, `spec`,
`expert_split 64`, `kv_split`, `second_gpu 1`, `max_ctx 262144`) and the bar: **@32k 7,833 pp / 184 tg;
@250k 5,045 pp / 113 tg; @8k on the 36-SM pair 3,621 pp / 142 tg** (lever map §0). Wave 3 funds six
levers from R-20261204-03 — three prefill, three decode — that the corrected wall analysis shows are
real, plus the arithmetic that bounds each. This document is the implementation contract: every PR names
its files, shapes, occupancy/smem budget, env flag, default-flip rule, gate command, and gain band with
the derivation. It is a **static design pass**: no GPU, no builds, no benches were run to write it; every
unmeasured number is marked **[INFERENCE]** and every measured number cites its ledger.

The corrected wall (lever map §0, §5-C) is the spine: plain M=1 decode moves **1.84 GB of expert bytes
over two cards (0.92/card)**, not the 8.3 GB the retired "~106 tok/s floor" claimed (that figure is M=8
*verify* unique-expert bytes). The primary card's full per-token byte budget is ≈5.04 GB @250k →
**peak-bytes ceiling ≈178 tok/s** on the equal 70-SM pair (896 GB/s) and **≈89 tok/s** on the 36-SM pair
(448 GB/s). Measured plain 93.7 / 53.5 → **53% / 60% of peak**. Decode is at *half* the byte wall, so the
tg headroom is kernel efficiency and occupancy, not bytes. Two levers are explicitly **not funded**:
native `mxf4nvf4` decode MoE (T5 — DRAM bytes are already FP4, bandwidth-neutral at M=1; lever map §2 T5,
§6 "Do not fund") and the EP verify `capture_switch` (T8 — CUDA 13.5 Programming Guide §4.2.4.2 requires
conditional-body nodes on a single device; the EP step graph has cross-device children; lever map §2 T8,
§4). Both are cited, not re-proposed.

**Gain convention.** A time saving Δt on a token/round/chunk time t is quoted as the *speedup*
`t/(t−Δt) − 1 = Δt/(t−Δt)`, not the time fraction Δt/t. Where a lever-map band is quoted alongside a
derived point estimate, the band is the lever map's and the derivation is the upper end. Served-spec
figures are named to their corpus (§5-F); plain and served are priced separately.

## Goals / Non-Goals

**Goals**
- G1. Ship the top-3 pp levers (P1 flash-prefill query-tile growth, P2 MoE tile-rows 64→128, P5 FP8/NVFP4
  hop return) behind env flags, flip defaults only on the gates below, and beat the Wave-2 pp bar at 250k/32k.
- G2. Ship the top-3 tg levers (T1 decode key-split, T2+T3 adaptive lookup drafter + width promotion,
  T4 2-card vocab-split lm_head), ids-safe, and beat the Wave-2 tg bar on the named corpora.
- G3. Every default-affecting numerics change passes the real-model multi-slice gate
  (L-20261204-01) + kernel FP64 oracles + bit locks where they exist; the hop dtype change is its own
  lossy-rung gate; FP32-reorder changes (T1) gate on bounded flip distance, never bit-parity (L-20261203-01).
- G4. Each PR is independently mergeable; parallelizable PRs have **whole-file disjoint** write-sets
  (named files); PRs sharing a file serialize.

**Non-Goals**
- N1. No native `mxf4nvf4` decode MoE as a byte lever (T5, bandwidth-neutral — lever map §6).
- N2. No EP verify switch re-attempt (T8, documented single-device rule; `todo/20261202_inkling-ep-verify-switch.md` ⚪).
- N3. No FP4 KV / attention-plane requantization (T7 / W-20261204-01 mechanism: softmax amplifies q/k
  error; the inkling NVFP4 gate measured MoE expert weights, a different tensor class). Reopen only on a
  real-model KV gate, not in Wave 3.
- N4. No chunk-size upward retune (P6 — OOM at 262k, primary residency 15.16 GB, R-20261203-02), no
  prefill CUDA graphs (killed, eager BindDevice + dynamic T/pos0), no next-visit hop overlap (killed,
  consumer reads `y2_`), no L2 hot-expert pinning (T6, negative prior −2%, `l2.cuh:11-13`).
- N5. No single-GPU load, no P2P, no expert RAM offload (CONSTRAINTS / WONTDO standing). All cross-device
  traffic stays pinned-host staging.
- N6. No A-resident grouped-tile rewrite (the named L-project behind the pp floor, lever map §1/§3), and
  **no BR=256 prefill attention variant** (its register budget requires an o-accumulator restructure —
  a separate kernel project, see WS-P1). P1 ships the largest query tile that fits the register cap.
- N7. **No single-kernel spin cross-z reduce for T1** (rev-2 design, dropped): the cluster-granular
  co-residency cap clamps KS to 1 at M≥2 on consumer GPCs (killing the served-spec gain), the 128-reg
  compile cap applies to every M, and the multi-spinner counter reset is a race surface. The two-kernel
  split+reduce on a **flat grid at KS>1** (WS-T1) has none of these constraints.

## Current State

### Hardware / topology (constraints, not choices)
- **70-SM rig**: 2× RTX 5070 Ti 16 GB, equal 70 SMs, CC 12.0 (sm_120a), 896 GB/s GDDR each,
  48 MB L2, PCIe 5.0 x8/x8, **no P2P**, 16 GB DDR5 host (`constraints/20261128_supra-dual-5070ti.md`,
  C-20261128-01). Host-mapped pinned rings for every hop.
- **36-SM rig**: 2× RTX 5060 Ti 16 GB, 36 SMs, 448 GB/s, 32 MB L2, PCIe 4.0 x8 + desktop x4. The x4 link
  on the second card is the asymmetry; `--device` should pick the clean x8 slot as primary
  (`native/apps/bench/main.cpp:156`).
- GPU lock discipline: `flock` **per run**, never around a sweep; the owner's llama-server outranks all
  (`constraints/20261128_gpu-lock-discipline.md`). tmpfs paths are RAM-backed: 100 MB+ artifacts go to
  disk (`constraints/20261203_tmpfs-paths-are-ram-backed.md`).
- Toolkit nvcc 13.5.37 here; serving manifest pins CUDA 13.4.92 (`runtime-manifest.json:95`). sm_120a
  consumer smem: 101,376 B usable/SM, so 2 CTAs/SM need ≤50,688 B each (`wgemm.cu:398-399`). Register
  file 65,536 32-bit regs/SM. **`__launch_bounds__(NT, minBlocks)` is a compile-time constraint**: ptxas
  caps regs/thread at 65536/(NT·minBlocks) for *every* instantiation of the template, because it cannot
  see the dynamic (`extern __shared__`) smem size — runtime smem-forced occupancy does not relax the
  compile-time register cap.

### Model shapes (authoritative, `model/model_data.h`)
H=2304, HEADS=24, KV_HEADS=8, HEAD_DIM=128, GQA=3, D_REL=16, REL_EXTENT=WINDOW=1024, INTER=1152,
EXPERTS=128, TOP_K=8, LAYERS=24, LOOP_START=6, LOOP_END=18, PASSES=3, UNPADDED_VOCAB=200058
(`model_data.h:27-34`). Visits=48 (layers 0-5, 6-17 ×3, 18-23); full-attention visits=8 (layers
5,11,17,23), sliding=40 (`model_data.h:48,58-60`). KV-split is **4/4** (`KV_SPLIT_SECOND_HEADS=4`,
`model_data.h:68`). Per-expert bytes: NVFP4 4.479 MB (layers 0-19), MXFP8 8.211 MB (layers 20-23)
(`model_data.h:152-167`, lever map §0).

**Stale code comments (lever map §5-G, complete list; each pinned to the PR that owns the file).**
- `prefill.h:41-42` "this device's 5 heads and the second device's 3" and `prefill.cpp:38` "the second
  device's 3 full-attention KV heads" → 4/4. **PR-3** owns both files (comment hunks).
- `prefill.h:164-165` moe_tile_rows "32 … 128 otherwise" (code returns **64**, `moe.cu:131`) **and**
  "OBLINFER_MOE_TILE_ROWS (32 or 128)" (env also accepts **64**, `moe.cu:129`). **PR-1** (its code region).
- `prefill.h:120-122` attention "Q.K in BF16 MMA" — code converts Q to FP16, `mma_f16`
  (`attention.cu:98,206-208`), FP32 accumulation. **PR-3** (prefill.h comment hunk; PR-2 is attention.cu
  only — see Issue 17 / PR Plan).
- `decoder.cpp` "8, or 5 with --kv-split" → 4/4. **PR-6** (owns decoder.cpp).
- `runtime.cpp` "no room for 3/8" → 4/4. **PR-6** (comment-only hunk; PR-6 owns the residency region).
- `pdl.cuh:27-30` `hot_gate_up`/`hot_down`/"CPU tier" — no such inkling kernels (ported fngine comment).
  **PR-6** (comment-only hunk; gemv.cu is the dense PDL user).

### Prefill path
`prefill_chunk = 3072` (`include/oblinfer/generator.h:157`), capped by `kAttnMaxTiles=64 ×
kAttnKeyTile=64 → max_chunk ≤ 3072` (`kernels/prefill/prefill.h:19-20`, `prefill.cpp:181-185`). Prefill
is **eager** (no graphs). Per chunk @250k the wall is 3072/5045 ≈ 609 ms; @32k ≈ 392 ms; @8k ≈ 431 ms
(7128 pp). FP8 dense gated `T>=64 && T%16==0` (`prefill.cpp:497,599`); NVFP4 MoE gated `T>=32`
(`prefill.cpp:630`). The xm forward hop is already NVFP4 (3.98 MB @3072); the **return** is the dominant
wire: default `HopReturn::F16` (`prefill.cpp:96-109`) → GPU1 partial-combines its shard to FP16 [T,H] =
**14.16 MB/visit × 48 = 680 MB/chunk**, sub-batched 8 parts D2H‖H2D (`hop_parts`, `prefill.cpp:82-90`).

### Decode path
Round anatomy is **corpus-pinned** (lever map §5-F): on the R-20261203-03 plain corpus, 93.7 tg @250k →
10.672 ms/token; the spec bar 113 tg @250k is the **1.74-tv corpus** (2.74 tok/round, ~24.2 ms round,
~8.85 ms/token effective), a different text and mode — never compare 93.7 vs 113 as a regression. EP
verify = host width readback + `graphs_[m]` replay (`spec.cpp:252-266`); the step graph holds GPU1 hop
children (`decoder.cpp:617-698`). Decode attention grid = (CS, head_count) = (8, 4) = **32 blocks**
(`attn.cu:1237`); CS=16 invalid on both consumer rigs (`attn.cu:1250-1253`). The head is a 461 MB FP8
GEMV on the primary per step (`decoder.cpp:463`, `gemv.cu:462 head()`, 12,504 blocks at M=1). Lookup
drafter is env-gated default-off (`OBLINFER_LOOKUP=1`, `spec.cpp:163-164`), measured +21% @250k / −20%
@8k (R-20261203-03).

### Corrected decode ceiling (lever map §0, §2, §5-C/E) [INFERENCE, derived]
Primary per-token bytes @250k ≈ 5.04 GB (full-attn KV 2.048 GB + sliding rings 168 MB + routed experts
919 MB + dense wproj 954 MB + wo 340 MB + router/gates/norms ~150 MB + lm_head 461 MB). Peak-bytes
ceiling = bytes ÷ card GDDR rate:
- 70-SM: 5.04 GB / 896 GB/s = 5.625 ms → **178 tok/s**; measured plain 93.7 → 10.672 ms → 472 GB/s = **53%**.
- 36-SM: ≈5.03 GB / 448 GB/s = 11.23 ms → **89 tok/s**; measured plain 53.5 → 18.7 ms → 269 GB/s = **60%**.
- @8k: 3.06 GB → 293 ceiling (70-SM), measured 141.8 → 48%; 146 ceiling (36-SM).

Attention marginal BW (the T1 premise, lever map §5-E): plain depth delta = 1/93.7 − 1/141.8 =
10.672 − 7.052 = **3.620 ms** for ΔKV = 2.048 − 0.067 = **1.981 GB/card → 547 GB/s = 61% of peak**.
This whole-round delta is ≈attention-only because **every other primary term is depth-independent**
(sliding rings window-limited, experts/dense/head/router fixed per token); it is therefore a *lower
bound* on attention marginal BW (any residual depth-dependent latency makes the true BW higher). The
attribution is the L-20261129-01 error class the lever map flags (§5-D) — defensible here only because
the non-attention terms are depth-flat, and the **nsys per-kernel row remains a gate** to confirm it.
Attention is NOT at the wall on the 70-SM rig (grid 32/70 = 46% occupancy); on the 36-SM rig 32/36 ≈ 89%
→ not starved → T1 buys little there. This re-opens portfolio I2 KILL, whose premise used the
invalidated repeat-fill corpus.

**Stale ledger premises this plan corrects (do not reuse):** the "~106 tok/s floor / ≤12% left" framing
(§5-C, overcounts expert bytes); the "zero-idle pp ceiling ~4670 @250k" (§5-B, falsified by shipped
5045); the portfolio "expert GEMV ~32% DRAM, 20.6 ms/round" (§5-D, contaminated by the 316 tg
repeat-fill artifact). The 🟡 decode-verdict ruling ("decode at the memory wall, 93.7 vs ~106 floor";
keep DSpark at depth vs plain when ctx>128k) lives in **R-20261203-03
(`reviews/20261203_inkling-decode-acceptance.md`)** and rests on the invalidated floor; T1's corrected
marginal-BW row supersedes the premise (see Open Questions).

## Proposed Design

Six workstreams. Each names the mechanism (code refs), the implementation (shapes / occupancy / smem /
plumbing), the gate that proves it, the gain band with arithmetic, and the kill condition. Env flags are
`OBLINFER_*`; every default flip ships an opt-out (L-20261204-01).

### WS-P1 — Flash-prefill query-tile growth (BR 128 → 192/160, register-capped)

**Mechanism.** `kernels/prefill/attention.cu:32`: `NWARPS=8, NT=256, BR=NWARPS*16=128` query rows/CTA,
GQA-packed 3 heads → ~42.7 tokens/CTA. Each CTA re-streams its causal key prefix; KV bytes ∝ #row-tiles
× prefix. Grid = `(ceil(GQA*T/BR), head_count)` (`attention.cu:373`). At T=3072, BR=128 → 72 row-tiles
/head; wider BR → fewer tiles → less KV re-read.

**The register budget (load-bearing; this is why BR=256 is dropped).** `__launch_bounds__(NT,1)`
(`attention.cu:142`) caps regs/thread at 65536/NT. Today NT=256 → cap **256**. The persistent register
arrays alone are `qf[DCH/2][4]`=32 + `o[D/8][4]`=64 + `sc[BK/8][4]`=32 = **128**
(`attention.cu:201,214,247`), and peak live adds the QK B-fragments `b[BK/16][4]`=16, `KvRegs<FP8>`=17,
PV fragments, pointers/indices → **≈160–175 regs [INFERENCE, ptxas decides]**. Doubling BR via NW=16 →
NT=512 → cap **128**: the arrays alone consume the entire budget with zero room for fragments →
**spill is the expected case, not a tail risk**, and spill local-memory traffic per tile erodes the byte
saving. BR=256 is therefore **not implementable without an o-accumulator restructure** (e.g. dim-split
with smem staging, or BK=32 + score-phase split — even BK=32 leaves qf32+o64+sc16+b8+KvRegs9 ≈ 129 > 128).
That restructure is a separate kernel project, out of Wave-3 scope (N6).

**Implementation — the largest tile that fits.** Template the kernel/launcher on warp count `NW`
(`attn_kernel<FP8,EXPLICIT,NW>`, `NT=NW*32`, `BR=NW*16`). Per-thread work is NW-invariant (Q staging loop
`(BR*DCH)/NT = 8` iterations/thread; each warp owns 16 rows; `qf/o/sc` arrays unchanged). **Smem
unchanged**: `Smem` (`attention.cu:42-49`) = `k[2][64*128]u16 + v[2][64*128]u16 + kpos[2][64] +
bounds[64]int4 + list[64] + nlist` = **67,332 B**, BR-independent → occ-1 (>50,688). Candidate ladder:

| NW | BR | NT | reg cap 65536/NT | fits ≈175? | row-tiles @T=3072 | grid (×4 heads) |
|---|---|---|---|---|---|---|
| 8 | 128 | 256 | 256 | yes (shipped) | 72 | 288 |
| 10 | 160 | 320 | 204 | yes | 58 | 232 |
| 12 | 192 | 384 | 170 | **borderline — ptxas design gate** | 48 | 192 |
| 16 | 256 | 512 | 128 | **NO (arrays alone = 128)** | 36 | 144 |

Primary candidate **BR=192 (NW=12)**; the **ptxas -v check (regs ≤170, zero spill) is a DESIGN gate run
before implementation commits to the BR**, not merely an exit check. If BR=192 spills, fall back to
**BR=160 (NW=10, cap 204)**. Plumbing: `OBLINFER_PREFILL_ATTN_BR` ∈ {128,160,192}, default 128; flip to
the largest fitting BR iff timed ≥+5% pp @250k with no 32k/8k regression. Opt-out `…=128`.

**Gain arithmetic [INFERENCE, derived; speedup convention].** Full-visit KV re-read per chunk per card =
`Σ_tiles (pos0 + (i+1)·BR/3) · 256 B · 4 heads · 8 visits` (256 B = 128 dims × 1 B FP8 × 2 K+V). At
pos0≈250k, T=3072 the dominant `n·pos0·256·32` term scales with row-tile count n:
- BR=128 (n=72): **148.4 GB → 165.6 ms @896** (lever map §1 P1, confirmed).
- BR=192 (n=48): 48/72 × 148.4 = **98.9 GB → 110.4 ms**; Δt = 55.2 ms of the 609 ms chunk →
  speedup 609/553.8 − 1 = **+10.0% pp @250k**.
- BR=160 (n=58): 58/72 × 148.4 = **119.5 GB → 133.4 ms**; Δt = 32.2 ms → 609/576.8 − 1 = **+5.6%**.
(The intra-chunk term is <1%; the BR=256 halving to 74.2 GB / +15.8% is the *unreachable* upper end.)
**Honest band: +5–10% pp @250k** (BR=160→192), shrunk from the lever map's +8–15% which assumed BR=256.

**Sliding-visit term — L2-resident, repriced (not DRAM).** The 40 sliding visits read the ring+chunk
scratch (`krows_/vrows_`, ~16.8 MB/visit) which **fits the 48 MB L2** (lever map §1 P4: "attention
re-reads are mostly L2 hits"). Halving row-tiles cuts L2 re-read traffic, whose time value is far below
the DRAM-rate estimate; the earlier "12.6→6.5 GB @896 = 6.8 ms" was an **upper bound priced at the wrong
bandwidth**. Reprice as compute/L2-bound, unpriced: the small-depth contribution is **~0–2% @8k/32k
[INFERENCE]**, consistent with the lever map's "~0 @8k" prior. The timed A/B resolves it; the default
flip is @250k-driven (full visits, DRAM-bound), so this does not gate the lever.

**Kill condition.** ptxas spill at the chosen NW (design gate fails → step down the ladder); or the
multi-wave tail (192 CTAs = 2×70+52; 232 = 3×70+22) eats the byte saving (timed ≤+0%). If neither
BR=192 nor BR=160 fits without spill, P1 ships as the env-gated variant only and no default flips.

### WS-P2 — MoE grouped-GEMM tile-rows TR 64→128 (A/B, env exists)

**Mechanism.** `kernels/prefill/moe.cu:125-132`: `moe_tile_rows(T)` returns `forced ? forced : T<=512 ?
32 : 64`; env `OBLINFER_MOE_TILE_ROWS` (32|64|128) already exists. `launch_rows(g, tm=moe_tile_rows(T),
…)` maps TR directly to the kernel M-tile TM (`wgemm.cu:583-587,617,624`). Tiles/expert =
`ceil(count_e/TR)`.

**The occupancy trade-off (confirmed in code).** `Fp4Cfg<TM>` (`wgemm.cu:386-400`):
`W_STAGE = TN·88 = 11264 B` (TN=128), `A_STAGE = TM·88`, `SMEM = 3·11264 + 2·TM·88`.
- TM=64: SMEM = **45,056 B ≤ 50,688 → MIN_CTA=2** (occ-2).
- TM=128: SMEM = **56,320 B > 50,688 → MIN_CTA=1** (occ-1). The MXFP8 path `Cfg<1,K,128>` is also
  MIN_CTA=1 (`wgemm.cu:46`). So TR=128 **halves occupancy**; partial-tile fill drops to ~75%.

**Gain arithmetic [INFERENCE; mean-field + variance bracket].** Mean-field count ≈ T·TOP_K/EXPERTS =
3072·8/128 = 192 → TR=64: 3 tiles, TR=128: 2 tiles. Weight bytes/card/chunk: TR=64 NVFP4
44×64×3×4.479 MB = 37.8 GB + MXFP8 4×64×3×8.211 MB = 6.3 GB ≈ **44 GB → 49 ms @896**; TR=128 ×2/3 ≈
**29 GB → 33 ms**; Δt ≈ 16 ms → speedup 609/593 − 1 ≈ **+2.7% pp @250k** *if occ-1 does not eat it*.
Compute is not the bound (9.36 TFLOP/chunk ÷ 814 TF/s = 11.5 ms ideal). **Two uncertainties bracket this
mean-field estimate:**
- *Routing variance (cuts toward a larger saving):* count_e ~ Binomial(24576, 1/128), mean 192,
  sd ≈ 13.8. `ceil` is convex → E[ceil(c/64)] ≈ 3.5 (P(c>192)≈0.5), so TR=64 traffic ≈ **51 GB** not 44,
  while E[ceil(c/128)] ≈ 2.0 → TR=128 ≈ 29 GB. The real saving is **larger than 2/3**; the mean-field
  +2.7% is conservative.
- *L2 reuse (cuts toward a smaller saving):* adjacent row-tiles of the same expert re-read its 4.479 MB
  weights, which fit the 48 MB L2 → the 3rd tile's read may hit L2, cutting DRAM traffic and the saving.
The timed A/B on real routing (already the PR's core) resolves both; keep **+2–4% pp** as the inference band.

**Implementation.** A **measured A/B with the existing flag**, not a rewrite. Run
`OBLINFER_MOE_TILE_ROWS=128` vs default 64 at 32k/250k ×3 with the `prefill_moe` oracle. Flip the default
(`moe.cu:131` `… : 64` → `… : 128`) **only if** the timed arm wins ≥+2% with no regression and occ-1 does
not reverse it. Fix **both** stale clauses in `prefill.h:164-165` ("128 otherwise" → 64; "(32 or 128)" →
32/64/128). Opt-out `OBLINFER_MOE_TILE_ROWS=64`.

**Kill condition.** occ-1 loses more than the byte saving, or the 75% partial-tile fill nulls it. If the
128 arm is ≤ default, the flag stays opt-in and no default flips.

### WS-P5 — Hop-return FP8 E4M3 / NVFP4 [T,H] wire (its own lossy-rung gate)

**Mechanism.** `prefill.cpp:96-109` `HopReturn{F16,F32,Exact}`, default F16. GPU1
`moe_combine_shard_f16` (`moe.cu:227-231`, `combine_shard_kernel<true>` `moe.cu:176-200`) is
**block-per-row**: `blockIdx.x=t`, `__launch_bounds__(kHidden/4)` = **576 threads (18 warps)**, thread c
folds 4 channels over kTopK into `acc[4]`, no `__syncthreads`. Output FP16 [T,H] = 14.16 MB @3072;
8-part D2H‖H2D (`prefill.cpp:1046-1054`); GPU0 `moe_combine_add_f16` (`combine_add_kernel<true>`,
`moe.cu:202-219`) adds sum0 + dequantized sum1 → bf16. At ~29 GB/s link (R-20261203-01) 680 MB/chunk →
~0.5–1 ms exposed/visit → 24–48 ms/chunk; hop exposure ~8% post-compaction (handoff §7.2).

**Implementation — FP8 E4M3 rung with a block-wide amax (the cited pattern corrected).** The earlier
"reuse `fp8_rows_kernel`" was wrong: `fp8_rows_kernel` (`gemv.cu:403-418`) is **warp-per-row** (32 lanes
stride K). The combine kernel is block-per-row over 576 threads, so the per-row amax needs a **cross-warp
block reduction + a barrier the kernel currently lacks**, then a pack pass. The correct in-tree pattern
is **`quant_fp8_rows_kernel` (`rows.cu:499-542`)**: one CTA per row, per-warp xor-shuffle amax →
`sm[warp]` → `__syncthreads()` → warp 0 reduces the partials → broadcast scale/inv via sm →
`__syncthreads()` → pack. Adapt to 18 warps:
- `combine_shard_kernel<OUT_FP8>`: after the FP32 shard fold, each thread's local amax over its `acc[4]`;
  per-warp xor-shuffle (`rows.cu:514-515` pattern) → `__shared__ float sm[18]`; `if(lane==0) sm[warp]=amax`;
  `__syncthreads()`; warp 0 reduces 18 partials (`lane<18 ? sm[lane] : 0`, shuffle over 16/8/4/2/1) →
  `scale = amax>0 ? amax/448 : 1`, `inv = amax>0 ? 448/amax : 0`; write `scale[t]`, broadcast `inv` via
  sm; `__syncthreads()`; pack `e4m3(acc·inv)` into [T,H] u8. Two-pass structure (amax pass → pack pass),
  output layout **[T,H] u8 codes + [T] fp32 scale**.
- `combine_add_kernel<IN_FP8>`: read u8 codes + `scale[i/(kHidden/4)]` (i is the float4-word index, row =
  i/(H/4)), `e4m3x2_to_half2`→fp32 (exact), ×scale, add to sum0, round bf16. Add order unchanged
  (sum0 + sum1); the only new error is the FP8 quantization of sum1.
- Wrappers `moe_combine_shard_fp8` / `moe_combine_add_fp8` (`moe.cu`, decls `prefill.h:222-230`).
- `HopReturn::FP8` + `OBLINFER_HOP_RETURN=fp8` (`prefill.cpp:97-109`); `rowb = H·1` codes + `T·4` scale;
  the 8-part sub-batch transfers codes and scales (`prefill.cpp:1003-1088`). GPU1 shard buffer
  `hop_hi_.buffers[8]` holds `C·H + C·4` bytes. **`hop_sum_` is already `C·H·4` (`prefill.cpp:237`) — no
  resize needed** (FP8 codes+scale < C·H·4); the earlier "resized likewise" was unnecessary.
- NVFP4 rung (3.55× less wire: 3.98 MB) is a **stretch**, its own gate: block-16 ue4m3 scale on the
  combine partial sum; partial-sum values are small/signed and FP4 block-scale error may flip near-ties.
  Ship FP8 first; NVFP4 only if FP8 passes and a second multi-slice gate clears.

**Gain arithmetic [INFERENCE; speedup convention].** FP8 halves the return wire 680→340 MB/chunk.
Exposed return ~24–48 ms → ~12–24 ms; Δt ≈ 12–24 ms of 609 ms → speedup 609/(609−12) − 1 = **+2.0%** to
609/(609−24) − 1 = **+4.1% pp @250k**. Bounded by the ~8% hop exposure ceiling. At 32k/8k the per-chunk
hop bytes are the same (T=3072) but the chunk wall is smaller (392/431 ms) → +3–6% [INFERENCE]. NVFP4
(3.98 MB) cuts a further ~1.8× → up to +5% @250k.

**Gate (its own lossy rung, L-20261204-01).** f16→fp8 is a NEW quantization of the combine partial sum,
a different tensor class from the MoE expert weights the NVFP4 gate measured. Requires `prefill_moe`
combine oracle (FP64 shard-fold + bounded FP8 error, the new block-amax reduction included), then
`prefill_quality` multi-slice real-model PPL/KL/top-1/top-5 + decode-after-prefill + DSpark acceptance on
BOTH rigs. Keep f16 default if the gate flips near-ties beyond the model's noise class (KL band ~8e-2).

**Kill condition.** FP8 row-scale error on the small signed partial sums flips near-ties →
`prefill_quality` top-1 below the f16 96.7% class or KL outside the band. FP8 stays opt-in, f16 default.

### WS-T1 — Full-attention decode key-split: two-kernel split + reduce (re-opens portfolio I2)

**Mechanism.** `attn.cu:1237` grid = (CS=8, head_count=4) = 32 blocks. The M=1 path streams 16–32 KB
/block in flight (`attn.cu:41-44,405-426`); `attn.cu:44` states this is "enough for DRAM bandwidth with
**128 blocks**" — the kernel was sized for CS=16×8 heads (5090), but CS=16 is invalid on consumer GPCs
(`attn.cu:1250-1253`), leaving 32. Marginal BW 547 GB/s = 61% of peak (§5-E). T1 is an **efficiency**
lever (more blocks in flight → higher achieved GB/s on the *same* KV bytes), not a byte lever.

**Why two-kernel, not the rev-2 single-kernel spin (N7).** The spin required all CS·KS·head_count blocks
co-resident. Occupancy is smem-bound, not the `launch_bounds(256,2)` hint:

| M | Smem<M,F8,8> | binding limit | blocks/SM | resident 70-SM | resident 36-SM |
|---|---|---|---|---|---|
| 1 | ≈17.0 KB | regs 128 → 2 | 2 | 140 | 72 |
| 2 | ≈59.4 KB | smem > 50,688 → 1 | 1 | 70 | 36 |
| 4 | ≈73.5 KB | smem → 1 | 1 | 70 | 36 |
| 8 | ≈96.7 KB | smem → 1 | 1 | 70 | 36 |

(Bytes from the Smem template, `attn.cu:127-172`; ±100 B does not change the class. **The compile-time
register cap is 128 for EVERY M** — `__launch_bounds__(256,2)`, `attn.cu:365` — because ptxas cannot see
dynamic smem; the occ-1 at M≥2 is smem-binding at *runtime*, but the compiled code is still ≤128 regs.
The rev-2 "M≥2 cap is 256" claim was false.) At M≥2 occ-1, a consumer GPC (~10–12 SMs) holds **one**
8-block cluster → ~6–7 clusters resident < the **8** a KS=2 spin needs co-resident → KS_eff would clamp
to **1** at every verify width → the served-spec gain (the 113 bar) would be **zero**. The cluster-granular
cap is not statically knowable per rig, and the existing `max_active_clusters(M,window)` helper queries
the wrong config (grid (CS, **HKV=8**, z=1) = 8 clusters, **BF16** variant, `attn.cu:1306-1317`) so it
cannot establish the KS=4 operating point either. **The two-kernel split+reduce on a flat grid at KS>1
removes the residency requirement entirely**: A's blocks are independent (no cluster barrier, no dsmem),
launched as a flat grid `(CS·KS,head_count)` with no cluster attribute, so blocks that exceed resident
slots simply queue (no spin, no deadlock) and there is no GPC cluster-granularity bound — KS>1 works at
every M on every rig, single-wave when `CS·KS·head_count ≤ occ·SMs`, and the served-spec gain is reachable.

**Implementation — kernel A (stream partials) + kernel B (reduce).**
- **A = `attn_decode_kernel<M, FULL, F8, CS, KS>`** — add a `KS` template parameter (default 1 = the
  shipped kernel, bit-identical, bitlock-gated). For KS>1 (FULL only):
  - **Flat grid `(CS·KS, head_count)`, NO cluster attribute at KS>1** (the cluster is vestigial once the
    barrier is compiled out — no dsmem, `attn.cu:26`); blocks schedule freely, so single-wave iff
    `CS·KS·head_count ≤ occ·SMs` (no GPC cluster bound). `blockIdx.x` is the flat split index
    `b ∈ [0,CS·KS)` (`z = b/CS`, `rank = b%CS`). Key round-robin: `STRIDE = CS·KS·TILE`, `c0 = b·TILE`
    (the existing `attn.cu:405-406` formula with CS→CS·KS, rank→b), spreading the rel-bias tail over all
    CS·KS blocks. KS=1 keeps the shipped cluster grid `(CS,head_count)` + barrier (bit-identical).
  - Each block writes its raw partial `(o[D], max, sum)` as today (`attn.cu:811-828` M=1, `:1098-1114`
    M>1) at flat slot **`g·(CS·KS) + b`** (≡ `(g·KS+z)·CS+rank`; today `g·CS+rank`).
  - **`if constexpr (KS==1)` guards the cluster barrier + combine + epilogue** (`attn.cu:1116,1126-1151`):
    KS>1 instantiations compile them OUT → no `ml[CS]/o[CS]` arrays, no sink/gate smem reads →
    **register pressure LOWER than the shipped KS=1 kernel** (which fits 128 today); the only additions
    are the z index and the slot offset (~2–3 regs) → fits ≤128 with margin. **No cluster barrier and no
    cluster attribute at KS>1** (B reads the partials after A completes, stream-ordered); the only
    cluster intrinsic in the kernel is the barrier at `attn.cu:1116`, compiled out at KS>1, and there is
    no dsmem (`attn.cu:26` measured slower).
  - Owner = `blockIdx.x==0` (rank0,z0): conv states + new cache rows (`attn.cu:1155-1175`). FULL new rows at
    `p0+m` are never read by other blocks this call (they read `[0,p0)`), so M>1 FULL is safe; the
    sliding-M>1 kpos counter (`attn.cu:1117-1123`) is `!FULL`-only and untouched (sliding forces KS=1).
  - Keeps the early `griddepcontrol.launch_dependents` (after first KV load, `attn.cu:556`) → releases B.
- **B = `attn_split_reduce_kernel<M, KSTOT=CS·KS>`** (new): grid `(head_count)`, 256 threads,
  **`__launch_bounds__(256,1)` → reg cap 65536/256 = 256**. It is the existing combine pass
  (`attn.cu:1126-1151`) generalized from CS to **KSTOT ≤ 32** partials: per item (row,dim) read the KSTOT
  `(o, max, sum)` slots via `__ldcg`, flat online-softmax merge with the sink folded in, gate, bf16 out.
  Sink/gate are re-read from `p.proj` (global, L2-hot — A just staged them); B has no A smem. Register
  budget: `ml[KSTOT]` float2 (64) + `o[KSTOT]` (32) + misc ≈ **130 ≤ 256** → fits (or a two-pass
  max/accumulate form with running scalars, ~40 regs, if KSTOT=32 arrays pressure ptxas). B is 4 blocks
  total; occupancy is irrelevant.
- **PDL chain preserved.** B is launched with the programmatic attr (so A's trigger releases it early);
  B **immediately issues `launch_dependents`** (releasing `proj_conv`, which streams its wo weights during
  A's tail exactly as today), then a **fenced `griddepcontrol.wait`** (returns at A's grid completion)
  before reading any partial. B writes nothing pre-wait (only the trigger) → safe. `proj_conv`'s wait now
  returns at B's completion; B completes after A, so every pre-A writer is done → the `attn.cu:34-40`
  pre-wait-read correctness argument holds with B inserted. Cost: B's 4 blocks occupy 4 SM slots during
  A's tail (M=1 KS=4: 128+4=132 ≤ 140; M≥2 KS=2: 64+4=68 ≤ 70; 36-SM M=1 KS=2: 64+4=68 ≤ 72). The extra
  launch is ~2–3 µs/visit × 8 = 16–24 µs/token (~0.2%), priced below.
- **KS choice (perf, not correctness).** `OBLINFER_ATTN_KS` ∈ **{1,2,4}**, default 1. Powers of two:
  keeps the flat slot stride `g·(CS·KS)+b` and `STRIDE=CS·KS·TILE` aligned with the existing CS=8
  structure and the workspace shift math; the reduce works for any integer KS, but {1,2,4} spans the
  useful occupancy range without a third oracle/timed arm (KS=3's marginal gain over 2 does not justify
  another gate). Init-time **perf probe** (tuning/logging, NOT a correctness gate): `resident_blocks =
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(A_fn, 256, Smem<M,F8,CS>::BYTES) ×
  devProp.multiProcessorCount`; single-wave iff `CS·KS·head_count ≤ resident_blocks`. **At KS>1 the grid
  is flat (no cluster), so this block budget is authoritative — there is no GPC cluster-granularity
  bound** (the `cudaOccupancyMaxActiveClusters` query applies only to the KS=1 shipped cluster path).
  These pick the default KS per (M,rig); **multi-wave is legal** (B waits for all of A regardless), so a
  KS=4 grid exceeding resident slots still runs correctly, just less BW-efficiently — the timed sweep
  prices it.

**Single-wave block budget (KS>1 flat grid — no cluster bound; multi-wave legal):**

| M | blocks/SM | slots 70-SM / 36-SM | KS=2 (64 blk) | KS=4 (128 blk) |
|---|---|---|---|---|
| 1 | 2 | 140 / 72 | single-wave both rigs | 70-SM single-wave (128≤140); 36-SM 2 waves (128>72) |
| 2/4/8 | 1 | 70 / 36 | **70-SM single-wave (64≤70)**; 36-SM 2 waves (64>36) | 2 waves both (128>70/36) |

**Workspace (Issue 18).** `workspace_bytes(max_m)` sizes for **KS_MAX=4** (the env ceiling),
device-independent CS=MAX_CS=16: `ws_bytes(M) = WS_PART + HKV·MAX_CS·KS_MAX·GQA·M·PSTR·4`. At M=8:
256 + 8·16·4·24·132·4 ≈ **6.49 MB** (today 1.62 MB). Allocated **once at construction**
(`decoder.cpp:85` `attn_ws_(attn::workspace_bytes(8))`, and the second card's `kv_.ws_bytes`, `:100`);
`require(a.workspace_size >= ws_bytes(M))` (`attn.cu:1334`) uses the same KS_MAX layout, so every launch
passes while A indexes by its per-launch `KS ≤ 4`. **No per-launch realloc** (graph-capture safe). No
combined region (B reads raw partials directly). **Counter layout:** the sliding-M>1 kpos counter is
workspace word 0 (`p.counter`, `attn.cu:1357`); raw partials start at offset **WS_PART=256**
(`p.part`, `:1358`). KS>1 is FULL-only and never touches word 0; sliding (KS=1) never touches slots
beyond `HKV·CS`. Separate regions 256 B apart (different cache lines) → **no aliasing, no false
sharing**. The rev-2 arrival/depart counters are **gone** (two-kernel needs none). Visits are serial in
the step graph, so each visit's partials are consumed by its B before the next visit's A overwrites the
shared workspace.

**Compile cost (Issues 15/21 accounting).** KS>1 arms are **CS=8 only** (CS=16 is invalid on both
consumer rigs, `attn.cu:1250-1253`; on a CS=16-capable device the shipped KS=1 grid already gives 128
blocks at M=1, so key-split is unnecessary there). A adds M(8)×F8(2)×KS(2) = **32** FULL CS=8
instantiations (sliding KS=1 unchanged); B adds M(8)×KSTOT(2: 16,32) = **16**. The shipped attn library
is CS∈{8,16}×{FULL-F8, FULL-BF16, sliding-BF16}×M(8) = **~48** (sliding-F8 is invalid,
`static_assert FULL||!F8`), so +48 new → **+~100% attn-library compile time / cubin size**, built once.
Acceptable; named.

**Gain arithmetic [INFERENCE; speedup convention; BW model; plain vs served separated].** KV bytes are
unchanged; the gain is achieved BW on the 1.981 GB depth delta. Measured 32 blocks → 547 GB/s (61%);
design point 128 blocks (`attn.cu:44`). Interpolate [INFERENCE]: 64 blocks → ~75–85% (672–762 GB/s),
128 → ~95–100% (851–896).
- *Plain M=1 @250k 70-SM:* **KS=2** → attn 1.981/672…762 = 2.60–2.95 ms vs 3.62 → Δt 0.67–1.02 ms →
  10.672/(10.672−Δt) − 1 = **+6.7–10.6%**; minus B cost ~16–24 µs → **+6–10%**. **KS=4** (flat grid,
  128≤140 → single-wave at M=1 on 70-SM) → attn 2.20–2.33 ms → Δt 1.29–1.42 → **+13.8–15.4%**, capped at
  the lever-map top → **+12–15%** (timed-gated). Headline plain band **+6–15%** (KS=2 +6–10% committed
  floor; KS=4 +12–15% single-wave-feasible at M=1, timed-confirmed).
- *Served-spec (verify M=2..8), 113-bar corpus (2.74 tok/round, ~24.2 ms round):* **KS=2 single-wave on
  70-SM (64≤70, flat grid)** → verify-attn depth share ~3.62 → 2.60–2.95 ms → Δround 0.67–1.02 ms →
  24.2/(24.2−Δround) − 1 ≈ **+2.8–4.4%**; minus B cost. On the 93.7 corpus (25.7 ms round) ≈ +2.7–4.1%.
  (The flat grid recovers single-wave here — the rev-3 cluster grid forced 2 waves and understated this.)
- *36-SM rig:* M=1 KS=2 single-wave (64≤72) but 32/36 ≈ 89% occupied already → **+0–3%**; M≥2 KS=2
  2-wave (64>36) → **~0–3%** (measure). The lever is 70-SM-dominant.

**Flip rule (adjusted).** Default KS>1 iff timed **≥+5% plain tg @250k on the 70-SM rig (KS=2 arm)**, no
36-SM regression, bounded flip distance. (Was ≥+8% in rev 2 at the unreachable KS=4 point; +5% is
attainable at KS=2's conservative end +6.7%.) Rig-aware default allowed (e.g. KS=2 at M≥2, KS=4 at M=1
on 70-SM only if the probe confirms single-wave, else 2; KS=1 on 36-SM if null).

**Ids class — SAFE-not-IDENTICAL (L-20261203-01).** B's flat merge over CS·KS partials in slot order is a
different FP32 association than the shipped KS=1 CS-order merge (`attn.cu:1133-1146`); FP32 addition is
non-associative and the online-softmax rescaling grouping changes → **KS>1 output is NOT bitwise-identical
to KS=1**. Attention output feeds the residual stream, so near-tie flips can change downstream argmax.
Gate = `kernels_attn` FP64 oracle (A partials + B merge) + **measured bounded flip distance** vs KS=1/plain
+ acceptance/tok/s, **never bit-parity**. `kernels_bitlock` gates the **KS=1 default path only**.

**Kill condition.** (a) ptxas spill in any shipping (M,F8,KS) A instantiation (>128 regs) or B (>256);
(b) the timed step regresses despite faster attention (B's 4-slot occupancy cost or lost proj_conv
overlap outweighs the BW gain) → fall back to KS=1; (c) the nsys per-kernel row shows the depth delta is
hop/latency, not attention (then I2's kill stands on the corrected arithmetic too).

**Rejected alternative — single-kernel spin (rev 2).** Rejected (N7): the cluster-granular co-residency
cap clamps KS to 1 at M≥2 on consumer GPCs (served-spec gain 0); `launch_bounds(256,2)` caps every M at
128 regs so the cross-z additions risk spill; the multi-spinner counter reset is a race surface; and the
`max_active_clusters` helper queries the wrong grid/variant. The two-kernel path costs one extra launch
(~0.2%) and 4 SM slots during A's tail, and removes all four hazards.

### WS-T2/T3 — Adaptive lookup drafter + width promotion (host-side, ids-safe)

**Mechanism.** `spec.cpp:229-249`: when `OBLINFER_LOOKUP=1` (greedy, not forced), a 3-gram suffix match
proposes `nprop` context-copy tokens via `drafter_.override_draft(prop, conf, GAMMA)`; **all conf are 0**
(`spec.cpp:236` `conf{}` zero-init, `:247` padding). `override_draft` copies conf verbatim
(`drafter.cpp:349-352`). `verify_width_of` (`model_kernels.cu:195-202`) picks the smallest width ≥
`lead+1`, `lead = #leading conf > spec_threshold` (0.8). conf=0 → lead=0 → **width 2**.

**T3 — width promotion.** Set `conf[j] = 1.f` for `j < nprop` (real proposals; padding stays 0). Then
`lead = nprop` → width = smallest of {2,4,8} ≥ nprop+1: nprop≥4 → **width 8**. Acceptance is still by
equality (`greedy_accept`, `spec.cpp:113`), so a wrong copy costs the round, never correctness.

**T2 — adaptive policy, width-aware proxy (corrected).** The host has the previous round's
`VerifyRecord r` (`r.m`, `r.accepted`, `spec.cpp:274-280`) with **zero extra sync** (reading the current
DSpark conf would need a D2H + event sync on draft completion, serializing the host on the ~1–2 ms draft
that today overlaps emit, `spec.h:12-15`, ~4–8% of a round). The earlier raw `r.accepted >= 2` proxy was
**wrong**: `r.accepted ≤ r.m−1` (greedy_accept over n=m−1 drafts), so a *perfect* width-2 DSpark round
(acc=1, 100%) was classified "not good" → lookup overrode it → at 8k prose (where DSpark often runs
width 2) the policy degenerated to unconditional lookup and the −20% regression persisted.
**Corrected width-aware rule:** DSpark-good iff
`2·r.accepted >= r.m − 1` (acceptance **ratio ≥ 50%**, integer arithmetic). Perfect width-2: 2·1=2 ≥ 1 ✓
good. Width-8 acc=2: 4 ≥ 7 ✗ bad. Width-4 acc=2: 4 ≥ 3 ✓ good. Override with lookup iff
`nprop >= kLookupMinSpan` (default 4) **AND NOT** (previous round was DSpark AND DSpark-good). Track a
host bool `last_was_lookup`; hysteresis keeps lookup on a correct-copy streak. `kLookupMinSpan` and the
50% ratio are tunable; **the A/B must record the DSpark width/acceptance histogram at 8k prose to
justify the defaults** (the threshold is load-bearing for the lever's main claim). New mode
`OBLINFER_LOOKUP=2` (adaptive); `=1` keeps the old unconditional override for A/B; default off until gated.

**Gain arithmetic [INFERENCE].** T2 keeps +21% @250k and removes −20% @8k. T3 on a correct long copy:
width 8 emits up to 8 tok/round at ~15 ms vs width 2's 2 tok/~11 ms → ~2.9× on those rounds; band **up to
+50–100% tg @250k on repeat-heavy code** (high variance — only long-correct-copy rounds promote), ~0 on
prose (no match → promotion never fires). Wrong-copy rounds cost ~+4 ms (width-8 verify) vs width 2.

**Ids-safety (L-20261203-01).** Lookup is **ids-SAFE**: equality acceptance guarantees no incorrect token
(a wrong proposal is rejected; the bonus is the verify path's argmax). It is **NOT ids-IDENTICAL** to old
spec or plain: width 2→8 runs a different verify-width kernel with a different reduction order →
near-tie flips. **Never gate new spec ids against old spec ids or plain bitwise.** Gate = acceptance/tok/s
on mixed corpora + measured bounded flip distance + `spec_forced` (bookkeeping) + `spec_accept` (FP64
accept oracle) + `spec_sampling_fidelity` (sampled path; lookup is greedy-only).

**Kill condition.** Mixed-corpus acceptance below DSpark-only (the width-aware policy still fails to
remove the 8k regression), or the width-8 flip distance exceeds the model's noise class on prose.
Adaptive stays opt-in, default off.

### WS-T4 — 2-card vocab-split lm_head (row-parallel, bitwise logits)

**Mechanism.** `decoder.cpp:463` `dense::head(bf16m(b.xf), m, matrix(w.unembed), f32m(b.logits), pdl,
stream)` — 461 MB FP8 GEMV (200058×2304), 12,504 blocks at M=1 (`gemv.cu:462-469`, grid
`(rows·16+255)/256` M=1 / `(rows+15)/16` M≥2, HEAD_SPLITK=6). GPU1 is idle during the head. Row-parallel
split keeps each row's reduction order → **bitwise-identical logits**.

**Implementation (copy variant — chosen).** Keep the primary's full `w.unembed` **unchanged** (the
drafter's `head_`/`gather_head_rows` reads it, `drafter.cpp:63-64,338-340`); add a **copy of rows
[V/2,V)** on GPU1 (`unembed_hi`, 230 MB FP8 + scales).
- New `dense::head_shard(x, M, Matrix w_half, float* out, int out_stride, bool pdl, stream)`
  (`gemv.cu`, decl `dense.h:36`): `w_half.rows` = half count, `w_half.w/scale` point at the shard's first
  row; `HeadEpi.V = out_stride` (decouple row count from out stride — today `head()` derives both from
  `w.rows`, `gemv.cu:464-467`). `store1` writes `out[m·out_stride + local_row]`; the per-row K-split
  (6 warps, fixed-order smem sum, `gemv.cu:320-330`) and softcap epilogue (`gemv.cu:93-95`) unchanged.
- Primary: `head_shard(xf, m, {unembed.w, unembed.scale, V/2}, b.logits, V, …)` → rows [0,V/2).
- GPU1: `head_shard(xf1, m, {unembed_hi.w, unembed_hi.scale, V−V/2}, out1, V−V/2, …)` → compact [m,V/2].
- New `Decoder::head_split(b, m, stream)` following `expert_split_hop`'s capture pattern
  (`decoder.cpp:617-698`): xf [m,H] bf16 (36.9 kB @m=8) → pinned → H2D GPU1; fork_child(GPU1 head_shard);
  primary head_shard concurrent; join_child; out1 ([m,V/2] fp32 = 400 kB @m=1, 3.2 MB @m=8) D2H → H2D →
  strided D2D copy into `b.logits[:, V/2:V]`. Captured in `graphs_[m]`; the accept graph reads the merged
  full [m,V] logits before argmax (`spec.cpp:109-112`).
- `unembed_hi` loaded once at init onto `second_` via pinned staging (no P2P; 230 MB ~8 ms one-time).
  Add `Dense unembed_hi` to `Weights` (`model_data.h:254`), populate in `weights.cpp` (:490-503).

**Gain arithmetic [INFERENCE; speedup convention; corpus-named].** Primary head reads 230 MB instead of
461 MB. At the decode-wide ~53% efficiency the head takes ~0.8–1.0 ms (461 MB/896 = 0.515 ms ideal ÷
0.53); halving saves **Δhead ≈ 0.4–0.5 ms**; return hop ~14 µs @m=1.
- *Plain decode (M=1, head per token):* @250k 10.672 ms → 10.672/(10.672−0.39) − 1 = **+3.8%**;
  @8k 7.052 ms → 7.052/(7.052−0.39) − 1 = **+5.9%**. (Lever map band +3–5% / +5–7%.)
- *Served-spec, head per round amortized over tok/round:* on the **113-bar corpus** (1.74 tv → 2.74
  tok/round, ~24.2 ms round): Δround ≈ 0.4–0.5 ms → 24.2/(24.2−0.45) − 1 ≈ **+1.9%** (range +1.7–2.1%).
  On the **93.7 plain-spec corpus** (1.41 tv → 2.41 tok/round, 25.7 ms round): 25.7/(25.7−0.45) − 1 ≈
  **+1.8%**. The lever map's +3–5% is the plain-decode figure; the served gain is ~+1.7–2.1%, named to
  its corpus.

**VRAM.** Copy variant: primary unchanged (15.16 GB @262k), GPU1 **+230 MB**. GPU1 holds its expert half
(~7.8 GB) + KV shard (~2.15 GB) + activations → ~10–11 GB; +230 MB fits under 16 GB. Gate:
`model_residency` fit re-derive + peak VRAM at 262k on both cards.

**Rejected alternative — residency split (move half off the primary).** Saves primary VRAM but forces
the drafter's `gather_head_rows` (`drafter.cpp:338-340`, incremental shortlist gather of arbitrary new
token rows) to reach both shards — a cross-device gather per `note_tokens`. The VRAM saving is **not the
lever's mechanism** (halving the primary's head DRAM traffic, which the copy variant achieves while only
*reading* half). The copy variant captures the full bandwidth gain with zero drafter risk. Reopen the
residency split only if a future chunk retune (P6) needs primary headroom.

**Kill condition.** Logits not bitwise (a row's reduction order changed) → `kernels_head` oracle /
bitwise gate fails; or GPU1 +230 MB OOMs at 262k; or the head hop's added latency exceeds the saved GEMV
time on the served path (timed). The drafter shortlist gather still reaches every row (primary keeps the
full copy).

## Testing & Quality Gates

Gate discipline (L-20261204-01): every default-affecting numerics change needs the **real-model
multi-slice gate** (direct prefill + post-prefill decode: PPL, mean KL, top-1/top-5, DSpark acceptance)
**plus kernel FP64 oracles plus bit locks where they exist**. A single slice at 100% top-1 is a property
of that text, not the kernel. KL is compared against the engine's tolerance band (~8e-2 FP32-vs-TF32
spread), not zero. Acceptance is re-measured on BOTH rigs. **Gate class by change type:**
- *New quantization rung* (P5 hop FP8/NVFP4): its own multi-slice lossy-rung gate + combine FP64 oracle.
- *FP32 reduction reorder* (T1 cross-z merge): **NOT bit-parity** — FP64 oracle bound + measured bounded
  flip distance vs the KS=1/plain reference + acceptance/tok/s (L-20261203-01). Bitlock only for KS=1.
- *Spec draft/width change* (T2/T3): ids-SAFE-not-IDENTICAL — acceptance/tok/s + bounded flip distance,
  never new-spec==old-spec.
- *Bitwise-preserving change* (T4 row-parallel head, P2 tile retune): bit-parity gate IS correct
  (each row's reduction order unchanged; P2's per-pair rows are independent).

### Gate inventory (exact targets, `native/tests/*/CMakeLists.txt`)
| gate | target | proves | used by |
|---|---|---|---|
| prefill attention FP64 oracle | `prefill_attention` | BR variant scores/softmax/epilogue vs FP64 `_attend` (BF16+FP8, sliding, head-split) | P1 |
| prefill MoE oracle | `prefill_moe` | grouped GEMM + combine vs FP64; TR arm parity; FP8 block-amax | P2, P5 |
| prefill model consistency | `prefill_model_kvfp8`, `prefill_model_kvbf16` | Prefiller vs chunking + vs decode step | P1,P2,P5 |
| real-model multi-slice quality | `prefill_quality` | PPL/KL/top-1/top-5 + decode-after-prefill + taps rel_rms + acceptance | P5, any quant default flip |
| decode attention FP64 oracle | `kernels_attn` | A partials + B reduce vs FP64 at KS>1; **A→B graph-capture/replay case** | T1 |
| every output bit (KS=1 default only) | `kernels_bitlock` | bit locks on the shipped decode path | T1 (KS=1), T4 |
| head GEMV FP64 oracle | `kernels_head` | head_shard rows vs FP64; split-vs-unsplit logits **bitwise** | T4 |
| dense ops oracle | `kernels_dense` | head_shard GEMV | T4 |
| spec accept FP64 oracle | `spec_accept` | greedy/sampled accept | T2/T3 |
| teacher-forced replay | `spec_forced` | accept/rollback/publish bookkeeping (full model) | T2/T3 |
| sampling fidelity | `spec_sampling_fidelity` | full-vocab accept+residual vs exact tail mass | T2/T3 |
| EP spec depth | `model_ep_spec` | two-device verify ids/acceptance at depth | T1,T2/T3,T4 |
| residency / fit | `model_residency` | split table + shard bytes + VRAM fit | T4 |
| runtime graphs | `model_runtime` | graph capture/replay incl. A→B chain + head hop child | T1,T4 |
| pp/tg bar harness | `oblinfer-bench --long-file` | real-corpus tok/s per rig | all |

### Measurement protocol (A/B rows per gate, per rig)
Bar harness (`native/apps/bench/main.cpp:187-190`): `oblinfer-bench --long-prompt N --long-file CORPUS
--tokens T --runs 3 --max-ctx M --dense-fp8 --kv-fp8 --kv-split --expert-split 64 --spec --second-gpu 1
--device 0` (the serving profile). `--long-file` encodes a real TEXT corpus; **always name the corpus and
mode (plain vs spec) when quoting tg** (§5-F). Run on **both rigs**, per-run `flock`, loop outside the
lock; artifacts to disk. Oracle exit checks must **name the env arm and shape sweep** (a default-env run
proves nothing about the new arm).

Per lever, ≥3 timed runs per arm per depth, A/B against the current default on the SAME binary/corpus:
- **P1**: `OBLINFER_PREFILL_ATTN_BR=128` vs `192` (vs `160` fallback) at 8k/32k/250k ×3, both rigs.
  Oracle: `prefill_attention` swept over **BR∈{128,160,192} × {BF16,FP8} × {full,sliding,head-split} ×
  T/pos0 shapes** (env per arm). ptxas -v design gate first. Flip iff ≥+5% @250k, no 32k/8k regression.
- **P2**: `OBLINFER_MOE_TILE_ROWS=64` vs `128` at 32k/250k ×3. Oracle: `prefill_moe` over **TR∈{64,128}
  with expert counts spanning tile boundaries** (non-multiple-of-128, partial fill ~75%). Flip iff ≥+2%,
  occ-1 does not reverse it.
- **P5**: `OBLINFER_HOP_RETURN=f16` vs `fp8` (then `nvfp4`) at 250k/32k ×3. `prefill_moe` combine oracle
  (FP8 block-amax) + `prefill_quality --corpus C --dec-steps 256 --offset O --save f16.bin` /
  `OBLINFER_HOP_RETURN=fp8 … --compare f16.bin` (≥2 slices × both lengths, both rigs). Flip iff KL inside
  band + top-1 ≥ f16 class + acceptance unchanged.
- **T1**: `OBLINFER_ATTN_KS=1` vs `2` vs `4` at 8k/250k ×3, both rigs, **plain (`--spec` off) for the
  marginal-BW row and spec on for the served bar**. Oracle: `kernels_attn` over **M∈{1..8} ×
  {FULL,sliding} × {FP8,BF16} × depth × KS∈{1,2,4}** (A partials + B reduce), plus an **A→B
  graph-capture/replay case**. **ptxas -v on EVERY shipping (M,F8,KS) A instantiation (≤128 regs, zero
  spill) and every B (M,KSTOT) (≤256)**. **Not** `kernels_bitlock` at KS>1 (FP32 reorder); measure
  bounded flip distance vs KS=1/plain + acceptance. `model_ep_spec` ids-at-depth. One nsys per-kernel row
  (attention vs hop attribution). Flip iff ≥+5% plain @250k on 70-SM (KS=2 arm), no 36-SM regression,
  flip distance in the noise class.
- **T2/T3**: `OBLINFER_LOOKUP=0` vs `1` vs `2` on repeat-heavy code AND prose at 8k/32k/250k ×3, both
  rigs. `spec_forced` + `spec_accept` + `spec_sampling_fidelity` + `model_ep_spec`; record the **DSpark
  width/acceptance histogram at 8k prose**; acceptance + tok/s + bounded flip distance vs plain (NOT
  bitwise). Flip adaptive ON iff it keeps the 250k win, removes the 8k regression, flip distance in the
  noise class.
- **T4**: head split OFF vs ON at 8k/250k ×3, both rigs, plain AND spec. `kernels_head` +
  `kernels_bitlock` (split-vs-unsplit logits **bitwise**) + `model_residency` (262k fit) + `model_ep_spec`
  + `model_runtime` (head hop child capture). Flip iff logits bitwise + fit holds + timed served gain.

## Risks & Rollback

| risk | lever | mitigation | rollback |
|---|---|---|---|
| Register cap halves at NT=512; arrays alone = 128 | P1 | BR=256 dropped; BR=192/160 ladder; **ptxas -v design gate before implementation** | `OBLINFER_PREFILL_ATTN_BR=128` |
| Multi-wave tail imbalance | P1 | timed @250k; ship only if the tail does not reverse the saving | `…=128` |
| occ-1 eats the byte saving; routing variance / L2 reuse bracket | P2 | one bench decides; mean-field conservative; TR=128 opt-in until proven | `OBLINFER_MOE_TILE_ROWS=64` |
| FP8 combine flips near-ties; block-amax reduction new | P5 | own multi-slice lossy-rung gate; `quant_fp8_rows_kernel` pattern + combine oracle | `OBLINFER_HOP_RETURN=f16` |
| **128-reg compile cap on every M; cross-z additions spill** | T1 | **A-KS>1 compiles OUT the epilogue (lower pressure than shipped); B separate kernel launch_bounds(256,1)→256; ptxas gate on EVERY (M,F8,KS) arm** | `OBLINFER_ATTN_KS=1` |
| **Multi-wave at M≥2 KS=4 / 36-SM (flat grid, no cluster bound)** | T1 | **two-kernel flat grid: no co-residency deadlock requirement; M≥2 KS=2 single-wave on 70-SM (64≤70); multi-wave legal elsewhere; perf probe picks KS; timed sweep prices 2-wave arms** | `OBLINFER_ATTN_KS=1` |
| Cross-z FP32 reorder flips near-ties | T1 | ids-SAFE-not-IDENTICAL; FP64 oracle + bounded flip distance + acceptance, NOT bitlock | `OBLINFER_ATTN_KS=1` |
| B's 4 slots / extra launch cost outweigh BW gain | T1 | B early-triggers proj_conv (overlap preserved); ~0.2% launch cost priced; timed step gate | `OBLINFER_ATTN_KS=1` |
| Width-2 perfect rounds misclassified | T2 | **width-aware ratio `2·acc ≥ m−1`**; histogram-justified defaults | `OBLINFER_LOOKUP=0` |
| Width-8 flip distance exceeds noise class | T3 | bounded flip-distance gate, never bitwise; promotion only on long matches | `OBLINFER_LOOKUP=0/1` |
| Head logits not bitwise | T4 | row-parallel keeps reduction order; `kernels_head` + bitlock split-vs-unsplit | head split OFF (env) |
| GPU1 +230 MB OOM at 262k | T4 | `model_residency` fit + peak VRAM gate before flip | head split OFF; unembed_hi freed |
| Corpus-pinned tg misread as regression | all | name corpus + mode (§5-F); A/B same binary/corpus; served vs plain priced separately | n/a |

Every lever ships behind an env flag with the current behavior as default; a failed gate leaves the flag
opt-in and **no default flips**, so rollback is an env change, not a code revert. The hop dtype (P5) and
any quant default flip additionally require the multi-slice gate before the flag default changes
(L-20261204-01). No PR touches another pack's files; vision-impl's live claim on
`native/src/arch/inkling/model/vision.*`, `generator.cpp` is respected (read-only here).

## Open Questions

1. **P1 sliding-term L2 repricing.** The sliding-visit re-reads are L2-resident (lever map §1 P4), so the
   earlier DRAM-rate "+1.6% @8k" was an upper bound; the honest small-depth band is ~0–2% pending the
   timed A/B. Not load-bearing (the flip is @250k full-visit-driven). Resolved toward the lever map's
   "~0 @8k" prior; the timed row confirms.
2. **T4 served-spec worth (~+1.7–2.1% on the bar corpus).** **Resolved-owner: deprioritized behind
   T1/T2.** PR-6 leaves the initial parallel dispatch group and becomes a follow-on, sequenced **after the
   PR-4/PR-5 measure**, with an explicit go/no-go: build PR-6 only if the measured T1+T2 combined served
   gain leaves the head-split's ~+1.7–2.1% served still worth its write-set — owner threshold **≥1%
   served**; below that, park it here with a WONTDO-style note (no WONTDO row). PR-6's files stay
   whole-file disjoint from every other PR, so this is ordering, not conflict. Gain figures unchanged.
3. **T1 default KS per rig, and the KS=4 arm.** The two-kernel flat grid makes any KS legal and
   single-wave-feasible at M=1 KS=4 on 70-SM (128≤140); the perf probe + timed sweep pick the default
   (likely KS=2 at M≥2, KS=2 or 4 at M=1 on 70-SM, KS=1 on 36-SM if null). **Resolved-owner: the KS=4
   timed arm is included in PR-4's gate** — its +12–15% plain upper end is priced by the timed sweep
   (the BW model is [INFERENCE]; the timed run confirms). The default KS remains probe-chosen per
   (M, rig); the KS=2 arm (+6–10% plain, +2.8–4.4% served) remains the committed floor.
4. **P5 NVFP4 stretch.** Whether FP4 block-scale on small signed combine partials survives the
   multi-slice gate is unknown until measured; FP8 is the committed rung, NVFP4 conditional.
5. **🟡 decode-verdict re-ruling.** The ruling in R-20261203-03
   (`reviews/20261203_inkling-decode-acceptance.md`; keep DSpark at depth vs plain when ctx>128k) rests
   on the invalidated ~106 floor. T1's corrected marginal-BW row (547 GB/s = 61%, not at the wall)
   supersedes the premise. **Resolved-owner:** the 🟡 row in TODO.md stays as-is; the owner will re-rule
   from T1's measured served row once it lands — no design change follows from this item. Not a blocker.

## PR Plan

Ordered, independently reviewable PRs. **Orthogonality criterion: whole-file write-set disjointness**
(the conservative parallel-dispatch gate; lean-agent-flow's bytes criterion is moment-only, but two PRs
sharing a file are serialized here to keep the parallel group conflict-free). Each PR lists its exact
git-name file set. PRs sharing a file serialize. No PR commits engine code until its gate is green; the
orchestrator handles commits after review. All paths relative to repo root.

**File sets (whole-file):**
- PR-1: `kernels/prefill/moe.cu`, `kernels/prefill/prefill.h`
- PR-2: `kernels/prefill/attention.cu`
- PR-3: `kernels/prefill/moe.cu`, `kernels/prefill/prefill.h`, `model/prefill.cpp`
- PR-4: `kernels/attn/attn.cu`, `kernels/attn/attn.h`
- PR-5: `model/spec.cpp`
- PR-6: `kernels/dense/gemv.cu`, `kernels/dense/dense.h`, `model/decoder.cpp`, `model/model_data.h`,
  `model/weights.cpp`, `model/runtime.cpp` (comment-only), `kernels/common/pdl.cuh` (comment-only)

(All under `native/src/arch/inkling/`.) Disjointness: PR-1∩PR-2=∅, PR-1∩PR-4=∅, PR-1∩PR-5=∅, PR-1∩PR-6=∅,
PR-2∩{PR-4,PR-5,PR-6}=∅, PR-4∩PR-5=∅, PR-4∩PR-6=∅ (attn.h ≠ dense.h), PR-5∩PR-6=∅. **PR-3∩PR-1 =
{moe.cu, prefill.h} → PR-3 sequences after PR-1.** PR-3∩PR-2=∅ (attention.cu vs moe.cu/prefill.h/prefill.cpp).
**PR-6's files are disjoint from all others** — its follow-on sequencing (OQ2 owner decision, gated on the
PR-4/PR-5 measure) is an ordering decision, not a write-set conflict.

### PR-1 — `perf(inkling): MoE grouped-GEMM tile-rows 128 A/B + conditional default flip`
- **Files**: `kernels/prefill/moe.cu` (`moe_tile_rows`, :125-132), `kernels/prefill/prefill.h` (both
  stale clauses :164-165).
- **Depends on**: none. **Parallel with** PR-2, PR-4, PR-5 (whole-file disjoint; PR-6 follows on — OQ2).
- **Change**: A/B the existing `OBLINFER_MOE_TILE_ROWS=128` arm vs default 64; fix both header clauses;
  flip `moe.cu:131` default 64→128 **only if** the timed gate wins.
- **Exit check**: `OBLINFER_MOE_TILE_ROWS=128 ctest -R prefill_moe` (FP64 oracle, **TR∈{64,128} with
  expert counts spanning tile boundaries / partial fill ~75%**) **AND**
  `OBLINFER_MOE_TILE_ROWS=128 oblinfer-bench --long-prompt 250000 --long-file CORPUS --tokens 512 --runs 3
  --dense-fp8 --kv-fp8 --kv-split --expert-split 64 --second-gpu 1` ≥ +2% pp vs the 64 arm at 250k/32k,
  no regression. If the arm loses, ship the comment fix + opt-in flag only.

### PR-2 — `perf(inkling): flash-prefill query-tile growth (BR=192/160) behind OBLINFER_PREFILL_ATTN_BR`
- **Files**: `kernels/prefill/attention.cu` **only** (template `attn_kernel`/`launch` on NW; env
  dispatch). The `prefill.h:120-122` comment fix moved to PR-3 (Issue 17 — keeps PR-2 whole-file disjoint
  from PR-1/PR-3).
- **Depends on**: none. **Parallel with** PR-1, PR-4, PR-5 (PR-6 follows on — OQ2).
- **Change**: add NW=12 (BR=192, NT=384) and NW=10 (BR=160, NT=320) variants; smem unchanged (67,332 B,
  occ-1); **ptxas -v design gate (regs ≤ 65536/NT, zero spill) before committing the BR**; BR=256 NOT
  implemented (N6); default 128; flip to the largest fitting BR on the timed gate.
- **Exit check**: ptxas -v no spill at the chosen NW **AND**
  `OBLINFER_PREFILL_ATTN_BR=192 ctest -R prefill_attention` (FP64 oracle over **BR∈{128,160,192} ×
  {BF16,FP8} × {full,sliding,head-split} × T/pos0**) **AND** `ctest -R prefill_model_kvfp8` (ids parity)
  **AND** `OBLINFER_PREFILL_ATTN_BR=192 oblinfer-bench --long-prompt 250000 … --runs 3` ≥ +5% pp @250k
  with no 32k/8k regression.

### PR-3 — `perf(inkling): FP8 E4M3 hop-return rung (lossy-rung gated)`
- **Files**: `kernels/prefill/moe.cu` (`combine_shard_kernel<OUT_FP8>` block-wide amax,
  `combine_add_kernel<IN_FP8>`, wrappers), `kernels/prefill/prefill.h` (combine decls + comment hunks
  :41-42, :120-122), `model/prefill.cpp` (`HopReturn::FP8`, `hop_return_mode`, transfer :96-109,
  1003-1088; comment :38; `hop_sum_` no resize).
- **Depends on**: **PR-1** (shares `moe.cu` + `prefill.h`; sequence after PR-1). Not parallel with PR-1.
  Parallel with PR-2/PR-4/PR-5 (disjoint; PR-6 follows on — OQ2).
- **Change**: FP8 per-row-scaled partial-combine return rung using the `quant_fp8_rows_kernel` block-amax
  pattern (18 warps); `OBLINFER_HOP_RETURN=fp8`; f16 stays default until the multi-slice gate. NVFP4
  stretch a follow-up only if FP8 passes + a second gate clears.
- **Exit check**: `ctest -R prefill_moe` (combine FP64 + bounded FP8 error + block-amax) **AND**
  `prefill_quality --model-dir DIR --corpus C --dec-steps 256 --offset 0 --save f16.bin` then
  `OBLINFER_HOP_RETURN=fp8 prefill_quality … --compare f16.bin` (≥2 slices × both lengths, both rigs):
  KL inside ~8e-2 band, top-1 ≥ f16 96.7% class, acceptance unchanged **AND**
  `OBLINFER_HOP_RETURN=fp8 oblinfer-bench --long-prompt 250000 … --runs 3` ≥ +2% pp @250k.

### PR-4 — `perf(inkling): decode full-attn two-kernel key-split (OBLINFER_ATTN_KS)`
- **Files**: `kernels/attn/attn.cu` (A `KS` template param, **flat grid `(CS·KS,head_count)` at KS>1**,
  flat slot `g·(CS·KS)+b`, `if constexpr KS==1` cluster-barrier/epilogue guard, B
  `attn_split_reduce_kernel`, PDL chain, `workspace_bytes` KS_MAX=4 sizing, perf probe),
  `kernels/attn/attn.h` (if `DecodeArgs`/workspace signature changes). **No `decoder.cpp` edit** —
  `attn_ws_` allocates via `workspace_bytes(8)` (`decoder.cpp:85`); A→B launched inside `attn_decode`.
- **Depends on**: none. **Parallel with** PR-1, PR-2, PR-5 (PR-6 follows on this PR's measure — OQ2).
- **Change**: two-kernel split+reduce for FULL layers, KS∈{1,2,4} (default 1 = shipped cluster path,
  bit-identical); A streams partials on a **flat grid at KS>1** (epilogue + cluster compiled out), B
  reduces with launch_bounds(256,1); early-trigger B preserves the proj_conv PDL overlap; workspace sized
  for KS_MAX=4 at construction; perf probe picks the default KS per (M,rig); flip on the timed gate.
- **Exit check**: `OBLINFER_ATTN_KS=2 ctest -R kernels_attn` (FP64 oracle over **M∈{1..8} × {FULL,sliding}
  × {FP8,BF16} × depth × KS∈{1,2,4}** — KS=1 cluster path, KS>1 flat-grid path — A partials + B reduce,
  plus an **A→B graph-capture/replay case**)
  **AND** **ptxas -v on EVERY shipping (M,F8,KS) A instantiation (≤128 regs, zero spill) and every B
  (M,KSTOT) (≤256)** **AND** `ctest -R model_ep_spec` (ids/acceptance at depth) **AND** measured **bounded
  flip distance vs KS=1/plain + acceptance** (NOT `kernels_bitlock` at KS>1; bitlock only KS=1) **AND**
  `OBLINFER_ATTN_KS=2 oblinfer-bench --long-prompt 250000 … --runs 3` (plain and spec, both rigs) ≥ +5%
  plain tg @250k on 70-SM, no 36-SM regression; **plus the KS=4 timed arm (`OBLINFER_ATTN_KS=4`, same
  bench shapes) — included in this gate per the OQ3 owner decision; the default KS stays probe-chosen per
  (M, rig)** **AND** one nsys per-kernel row confirming the depth delta
  is attention.

### PR-5 — `perf(inkling): adaptive lookup drafter + width promotion (OBLINFER_LOOKUP=2)`
- **Files**: `model/spec.cpp` (:229-249 conf promotion + width-aware adaptive policy).
- **Depends on**: none. **Parallel with** PR-1, PR-2, PR-4 (PR-6 follows on this PR's measure — OQ2).
- **Change**: T3 conf=1 for real proposals (width 2→8 on long copies); T2 adaptive override using the
  previous round's VerifyRecord with the **width-aware ratio `2·r.accepted ≥ r.m−1`** (zero extra sync);
  `OBLINFER_LOOKUP=2`; `=1` preserved for A/B; default off until gated.
- **Exit check**: `ctest -R spec_accept` **AND** `ctest -R spec_forced` **AND**
  `ctest -R spec_sampling_fidelity` **AND** `ctest -R model_ep_spec` **AND**
  `OBLINFER_LOOKUP=2 oblinfer-bench --long-file REPEAT_CORPUS …` and `--long-file PROSE_CORPUS` at
  8k/32k/250k ×3 both rigs: keeps the +21% @250k repeat win, removes the −20% @8k prose regression,
  acceptance ≥ DSpark-only on mixed corpora, **DSpark width/acceptance histogram recorded**, flip distance
  vs plain bounded in the noise class (NOT a bitwise ids gate).

### PR-6 — `perf(inkling): 2-card vocab-split lm_head (row-parallel, bitwise logits)`
- **Files**: `kernels/dense/gemv.cu` (`head_shard`), `kernels/dense/dense.h` (decl),
  `model/decoder.cpp` (`head_split` hop child + merge, :463 call site; stale "8 or 5" comment),
  `model/model_data.h` (`Weights::unembed_hi`), `model/weights.cpp` (load unembed_hi, :490-503),
  `model/runtime.cpp` (comment-only "no room for 3/8" → 4/4, Issue 19),
  `kernels/common/pdl.cuh` (comment-only :27-30 fngine remnant).
- **Depends on**: the **PR-4/PR-5 measure** (OQ2 owner decision — deprioritized behind T1/T2: out of the
  initial parallel dispatch group, a follow-on only). Files stay whole-file disjoint from PR-1..5
  (`decoder.cpp`/`runtime.cpp`/`pdl.cuh` are PR-6's alone), so this is ordering, not conflict.
  **Go/no-go**: build PR-6 only if the measured T1+T2 combined served gain leaves the head-split's
  ~+1.7–2.1% served still worth the write-set — proceed at **≥1% served**, else park with a WONTDO-style
  note in Open Questions (no WONTDO row). Largest review surface — review last.
- **Change**: copy variant — primary keeps full unembed (drafter unchanged); GPU1 holds rows [V/2,V);
  `head_shard` decouples row count from out stride; `head_split` follows `expert_split_hop` capture;
  merge before argmax; env flag, default off until bitwise + fit + timed gates. Comment-only hunks for
  the stale decoder.cpp/runtime.cpp/pdl.cuh lines.
- **Exit check**: `ctest -R kernels_head` (FP64 oracle) **AND** `ctest -R kernels_bitlock` +
  split-vs-unsplit full-logits **bitwise** equality **AND** `ctest -R model_residency` (262k fit, GPU1
  +230 MB) **AND** `ctest -R model_ep_spec` **AND** `ctest -R model_runtime` (head hop child capture)
  **AND** `oblinfer-bench --long-prompt 250000/8000 … --runs 3` (plain and spec, both rigs, corpus named)
  timed gain with no regression.

**Ordering summary.** Topological: **PR-1 → PR-3** (shared moe.cu/prefill.h). **Initial parallel dispatch
group {PR-1, PR-2, PR-4, PR-5}** — whole-file disjoint (verified above); PR-3 follows PR-1 and is parallel
with PR-2/PR-4/PR-5. **PR-6 follows on after the PR-4/PR-5 measure** (OQ2 owner decision) behind its
go/no-go — build only if the head-split's ~+1.7–2.1% served still clears **≥1%** once T1+T2 are measured,
else park with a WONTDO-style note in Open Questions; its files stay disjoint, so this is ordering, not
conflict. Suggested merge order for review focus: PR-1 (cheapest, env exists), PR-5
(host-side, ids-safe), PR-2 (register-gated kernel variant), PR-4 (two-kernel, re-opens I2), PR-3 (lossy
rung), then PR-6 (most invasive) on the gate above. Each independently revertable via its env flag.

## Key Decisions

1. **Fund six levers, skip T5/T8 explicitly.** Rationale: the corrected wall (1.84 GB expert bytes over
   two cards, 178/89 ceilings, 53–60% efficiency) shows decode headroom is occupancy/efficiency, not
   bytes; T5 is bandwidth-neutral at M=1 (DRAM already FP4) and T8 is barred by the CUDA 13.5
   single-device conditional-body rule — cited from lever map §6/§4, not re-proposed.
2. **P1 grows the query tile only as far as the register cap allows (BR=192/160), NOT BR=256.**
   Rationale: `__launch_bounds__(NT,1)` caps regs/thread at 65536/NT; NW=16 → NT=512 → cap 128, while the
   persistent arrays `qf32+o64+sc32` alone = 128 with zero room for the QK/PV fragments and KvRegs (peak
   ≈160–175) → spill expected, eroding the byte saving. The cap *halves* even though per-thread array
   sizes are NW-invariant. BR=192 (cap 170) borderline, BR=160 (cap 204) fits, decided by a **ptxas -v
   design gate before implementation**; BR=256 needs an o-accumulator restructure (N6). Band shrinks to
   **+5–10% pp @250k**. Alternative (separate BR=256 body) rejected: duplicates 460 lines, still >128 regs.
3. **P2 is a measured A/B with the existing flag; default flips only if occ-1 wins.** Rationale: TR→TM
   maps directly; `Fp4Cfg<128>::SMEM=56320 > 50688` forces occ-1. The mean-field saving (44→29 GB) is
   bracketed by routing variance (E[ceil(c/64)]≈3.5 → ≈51 GB, saving larger) and L2 reuse (smaller); the
   timed A/B resolves both. Ships both comment-clause fixes + opt-in flag unconditionally, flip conditional.
4. **P5 adds FP8 E4M3 with a block-wide per-row amax (the `quant_fp8_rows_kernel` pattern), its own
   lossy rung.** Rationale: the combine kernel is block-per-row over 576 threads (18 warps), so the
   warp-per-row `fp8_rows_kernel` does NOT transfer; `quant_fp8_rows_kernel` (`rows.cu:499-542`) is the
   correct in-tree block-amax (shuffle→sm[18]→barrier→warp-0 reduce→broadcast→barrier→pack). Per-row
   scale bounds error to the E4M3 mantissa; f16→fp8 is a different tensor class → full multi-slice gate.
   `hop_sum_` (C·H·4) needs no resize. NVFP4-first rejected: block-scale error on small signed partials.
5. **T1 is a TWO-KERNEL split+reduce on a FLAT grid at KS>1 (A streams partials, B reduces), not a
   single-kernel spin.** Rationale: the spin's co-residency invariant is unachievable at M≥2 on consumer
   GPCs (occ-1 → ~6–7 clusters < the 8 KS=2 needs), which would zero the served-spec gain;
   `launch_bounds(256,2)` caps every M at 128 regs (ptxas can't see dynamic smem), so the rev-2 "256-reg
   headroom" was false; and the multi-spinner reset is a race surface. The two-kernel path has **no
   co-residency deadlock requirement** (no spin; multi-wave legal), **no counters/reset**, A-KS>1
   compiles out the epilogue (fits ≤128 with margin), B is a separate `launch_bounds(256,1)` kernel
   (cap 256, budget ~130), and an early-trigger B preserves the proj_conv PDL overlap. **At KS>1 the
   cluster is vestigial (barrier compiled out, no dsmem) so A launches a FLAT grid `(CS·KS,head_count)`**
   — removing the GPC cluster-granularity bound and recovering single-wave at M≥2 KS=2 on 70-SM (64≤70),
   which raises the served floor. Cost: one extra launch (~0.2%) + 4 SM slots during A's tail + ~48
   CS=8-only instantiations (+~100% on the ~48-kernel attn library). KS∈{1,2,4} (powers of two for
   stride/workspace alignment); the perf probe (`cudaOccupancyMaxActiveBlocksPerMultiprocessor×SMs`,
   authoritative for the flat grid) picks the default, not a correctness gate. Band: **+6–10% plain /
   +2.8–4.4% served (113-bar corpus) at KS=2** (committed floor); KS=4 +12–15% plain, single-wave-feasible
   at M=1 on 70-SM, timed-confirmed; flip ≥+5% plain. Single-kernel spin rejected (N7).
6. **T2 uses a WIDTH-AWARE acceptance ratio (`2·r.accepted ≥ r.m−1`) as the DSpark-quality proxy, zero
   extra sync.** Rationale: raw `acc≥2` misclassifies a perfect width-2 round (acc=1, 100%) as bad,
   degenerating to unconditional lookup at 8k prose and keeping the −20% regression; the ratio counts it
   good. The previous round's VerifyRecord is already on the host (reading the current conf would sync on
   the ~1–2 ms draft, ~4–8% of a round). Defaults tunable, justified from a measured 8k-prose histogram.
   Depth-gate (ctx>128k) rejected as primary: blunt, loses the 32k repeat win.
7. **T3 promotes lookup conf to 1.f; ids-SAFE but not ids-IDENTICAL.** Rationale: equality acceptance
   guarantees a wrong copy costs the round, never correctness; width 2→8 follows from `verify_width_of`.
   Gate = acceptance/tok/s + bounded flip distance, never new-spec==old-spec (L-20261203-01).
8. **T4 uses the copy variant (GPU1 holds rows [V/2,V); primary keeps the full unembed).** Rationale:
   the mechanism is halving the primary's head DRAM traffic, achieved while only reading half; the
   drafter's `gather_head_rows` reaches every row with zero cross-device complexity. Residency split
   rejected: forces a cross-device drafter gather for a VRAM saving that is not the mechanism.
   Row-parallel keeps each row's reduction order → bitwise logits; the merge is a copy.
9. **T1 and T4 served-spec gains are priced separately from plain, on the named bar corpus.**
   Rationale: T1's plain band is M=1; served-spec (verify M≥2) gains ~+2.8–4.4% on the 113-bar corpus
   (2.74 tok/round) via the two-kernel KS=2 arm, ~0–3% on 36-SM. T4's head amortizes over tok/round:
   +3–5% plain but ~+1.7–2.1% served on the 113-bar corpus. Quoting only plain bands would overstate the
   bar impact (§5-F corpus-pinning).
10. **Gate class follows the change type; whole-file disjoint PR write-sets; every lever behind an env
    flag (rollback = env change).** Rationale: bitwise-preserving (T4, P2) → bit-parity; FP32-reorder (T1)
    and spec draft/width (T2/T3) → FP64-oracle bound + bounded flip distance + acceptance (L-20261203-01);
    new quant rung (P5) → multi-slice real-model gate (L-20261204-01). PR-2 is attention.cu only; all
    prefill.h comment hunks ride PR-1 (:164-165) / PR-3 (:41-42, :120-122); runtime.cpp + pdl.cuh comment
    fixes ride PR-6 → the initial dispatch group {PR-1,PR-2,PR-4,PR-5} is whole-file disjoint, PR-3 after
    PR-1, and PR-6 follows on after the PR-4/PR-5 measure (OQ2 owner decision) with its files still
    disjoint — ordering, not conflict.
    A failed gate leaves the flag opt-in, no default flips → each PR independently mergeable/revertable.
