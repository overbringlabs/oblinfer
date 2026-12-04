# Summary — Inkling-2-Mini Wave 3 design doc (P-20261204-02, rev 5)

**Produced**: `knowledge/lean-agent-flow/plans/20261204_inkling-ludicrous3.md` — the implementation
contract for the six funded levers from lever map R-20261204-03 (commit 94be690). Static design pass:
no GPU, no builds, no benches; unmeasured numbers marked [INFERENCE], measured numbers cite ledgers.
**Rev 4 addresses both round-3 issues of RV-20261204-02** (1 minor, 1 nit; no correctness risks);
round-1/2 fixes (14 + 5 issues) verified held. Responses + round-4 Revision Summary are in the review
file. The reviewer's round-3 verdict: "address them and the plan is approvable."
**Rev 5 folds in the three owner decisions from the approval (no redesign, no gain-figure changes):
OQ2 deprioritize T4 (PR-6 out of the initial dispatch group, follow-on with a ≥1%-served go/no-go),
OQ3 KS=4 timed arm armed in PR-4's gate, OQ5 decode-verdict re-rule after T1's measured served row.**

**Sections** (all present): Overview, Goals/Non-Goals, Current State, Proposed Design (six workstreams),
Testing & Quality Gates, Risks & Rollback, Open Questions, and — at the very bottom — **PR Plan** then
**Key Decisions** (10 numbered, each with rationale + rejected alternatives).

**Six workstreams:**
- **WS-P1** flash-prefill query-tile growth (`attention.cu:32`): **BR=256 dropped** (register cap halves
  to 128 at NT=512; qf32+o64+sc32 alone = 128, peak ≈160–175 → spill). **BR=192 (cap 170) / BR=160
  (cap 204) ladder** with a **ptxas -v DESIGN gate before implementation**. KV re-read 148→98.9/119.5 GB
  @250k → **+5–10% pp**. Sliding term L2-resident (~0–2% small-depth).
- **WS-P2** MoE tile-rows 64→128 (`moe.cu:131`, env exists): `Fp4Cfg<128>::SMEM 56320 > 50688` → occ-1.
  Mean-field 44→29 GB (+2–4%) bracketed by routing variance (E[ceil(c/64)]≈3.5 → ≈51 GB) and L2 reuse;
  timed A/B decides. Both stale `prefill.h:164-165` clauses fixed.
- **WS-P5** FP8 hop return: block-wide per-row amax via the in-tree **`quant_fp8_rows_kernel`** pattern
  (`rows.cu:499-542`, 18 warps, two-pass amax→pack). 680→340 MB/chunk, +2–4% pp @250k; own lossy-rung
  multi-slice gate; `hop_sum_` no resize; NVFP4 conditional stretch.
- **WS-T1** decode key-split — **TWO-KERNEL split+reduce on a FLAT grid at KS>1** (`attn.cu`):
  **A** = `attn_decode_kernel<M,FULL,F8,CS,KS>` streams raw partials at flat slot `g·(CS·KS)+b`
  (`b=blockIdx.x`), **flat grid `(CS·KS, head_count)`, no cluster attribute at KS>1** (the cluster is
  vestigial — barrier compiled out via `if constexpr KS==1`, no dsmem); **B** = new
  `attn_split_reduce_kernel` (`launch_bounds(256,1)` → cap 256, budget ~130) flat-merges CS·KS partials
  + sink/gate epilogue. **No co-residency deadlock requirement, no spin, no counters/reset**; flat grid
  → no GPC cluster-granularity bound, so **single-wave at M≥2 KS=2 on 70-SM (64≤70)** and M=1 KS=4
  (128≤140); multi-wave legal elsewhere (B waits for all of A). B early-triggers `proj_conv` to preserve
  the PDL overlap; cost ~0.2% launch + 4 SM slots. **KS>1 arms CS=8-only** → +48 instantiations on the
  ~48-kernel attn library = **+~100% compile** (built once). KS∈{1,2,4}; perf probe
  (`OccupancyMaxActiveBlocksPerMultiprocessor×SMs`, authoritative for the flat grid) picks the default.
  Workspace sized KS_MAX=4 at construction; kpos word 0 vs partials at offset 256 → no aliasing.
  **Gain: plain +6–15% (KS=2 +6–10% committed floor; KS=4 +12–15% single-wave-feasible at M=1,
  timed-gated); served-spec +2.8–4.4% on the 113-bar corpus (KS=2 single-wave); flip ≥+5% plain.**
  ids class SAFE-not-IDENTICAL (FP32 reorder → FP64 oracle + bounded flip distance + acceptance, NOT
  bitlock; bitlock only KS=1). Re-opens I2.
- **WS-T2/T3** adaptive lookup + width promotion (`spec.cpp:229-249`): conf 0→1 promotes width 2→8;
  adaptive policy uses the previous round's VerifyRecord with a **width-aware ratio `2·acc ≥ m−1`**
  (perfect width-2 rounds count good; zero extra sync); defaults justified from a measured 8k-prose
  histogram. ids-SAFE (equality accept) but NOT ids-IDENTICAL → acceptance + bounded flip distance gate.
- **WS-T4** 2-card vocab-split lm_head (`gemv.cu:462`, `decoder.cpp:463`): copy variant (GPU1 holds rows
  [V/2,V), primary keeps full unembed → drafter unchanged), row-parallel = bitwise logits. **+3–5% plain
  @250k / +5–7% @8k; served ~+1.7–2.1% on the 113-bar corpus** (2.74 tok/round), corpus-named.

**Corrected wall**: 1.84 GB expert bytes over two cards (0.92/card), ceilings ≈178 (70-SM) / ≈89 (36-SM),
measured 93.7/53.5 = 53%/60%. Attention marginal BW **3.620 ms / 1.981 GB = 547 GB/s (61%)**, attributed
≈attention-only (all other primary terms depth-independent) → lower bound; nsys gate confirms. T5
skipped bandwidth-neutral; T8 dead (CUDA 13.5 §4.2.4.2). Stale premises flagged; decode-verdict ruling
cited to the real path `reviews/20261203_inkling-decode-acceptance.md`. **Compile-cap fact**:
`__launch_bounds__(NT,minBlocks)` caps regs at 65536/(NT·minBlocks) for EVERY instantiation (ptxas can't
see dynamic smem) — all M ship ≤128; A-KS>1 fits by compiling out the epilogue, B is separate (cap 256).

**Conventions**: gains are speedups `Δt/(t−Δt)`; served figures corpus-named (§5-F); gate class follows
change type (bitwise-preserving → bit-parity; FP32-reorder/spec → bounded flip distance; new quant rung →
multi-slice gate). Constraints respected (no P2P/single-GPU/FP4-KV/chunk-up; pinned-host hops; per-run
flock; tmpfs→disk). No hostnames (only the allowed constraint-filename path).

**PR Plan**: 6 git-conventional PRs, **whole-file disjoint write-sets** (criterion stated + per-PR
git-name file list + pairwise verification), exit checks with env arm + shape sweep named.
**Initial parallel dispatch group {PR-1, PR-2, PR-4, PR-5}**; **PR-3 after PR-1** (shares moe.cu/prefill.h);
**PR-6 follows on after the PR-4/PR-5 measure** (OQ2 go/no-go — ≥1% served else parked; files stay
disjoint, so ordering, not conflict).
- PR-1: moe.cu, prefill.h (:164-165 comments)
- PR-2: **attention.cu only** (prefill.h:120-122 comment → PR-3)
- PR-3: moe.cu, prefill.h (decls + :41-42,:120-122 comments), prefill.cpp
- PR-4: attn.cu, attn.h (flat-grid KS>1; no decoder.cpp edit — workspace auto-sizes)
- PR-5: spec.cpp
- PR-6: gemv.cu, dense.h, decoder.cpp, model_data.h, weights.cpp, **runtime.cpp + pdl.cuh (comment-only)**
Every lever behind an env flag, current behavior default → rollback is an env change.

**Open Questions — three owner decisions incorporated at rev 5**:
**OQ2 resolved** — T4 served-spec worth: deprioritized behind T1/T2; PR-6 leaves the initial dispatch
group, follows on after the PR-4/PR-5 measure with an explicit go/no-go (build only if the head-split's
~+1.7–2.1% served still clears **≥1%** against the measured T1+T2 combined gain; else park with a
WONTDO-style note in Open Questions — no WONTDO row); all gain figures untouched.
**OQ3 resolved** — the KS=4 timed arm is included in PR-4's gate; the default KS remains probe-chosen per
(M, rig), KS=2 stays the committed floor.
**OQ5 resolved** — the 🟡 decode-verdict row in TODO.md stays; the owner re-rules from T1's measured
served row once it lands; no design change.
Still open (measurement, not owner): P1 sliding L2 repricing (OQ1) and P5 NVFP4 stretch gate (OQ4).

**Repo discipline**: write-set limited to the two plan files + the review file (responses) + my own
IN_FLIGHT block; no engine code touched (vision-impl's live claim respected); no commit (orchestrator
commits after the loop).
