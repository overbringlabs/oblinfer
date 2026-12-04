# DET2 — real-model cross-instance nondeterminism: static pass + probe plan

Follow-on to `20261204_decode-nondeterminism-fix.md` (RC1 closed). Investigated 2026-12-04 on
`main` at `6ea56c5`, static-first (no engine edits), plus four GPU runs of the existing
`model_ep_spec` canary in a locally free window (2× 36-SM cards, ~13.5/15.7 GB). All
claims are file:line, measured receipts (§3), or `[INFERENCE]`.

## 0. Headline

FIX-A/B/C closed the synthetic surfaces, but the real-checkpoint two-device plain arm is
confirmed unstable **beyond the reach of `CUDA_LAUNCH_BLOCKING` and beyond the reach of the
per-process algo cache**: two fresh plain generators in one process diverge from token 2, AND
two *identical fresh processes* diverge from each other at the same point, AND the divergence
pattern itself changes run to run (r1 vs r1b vs r1c, §3). The token streams collapse into
fixed-point attractors (`197001 197001 …`, `68051 × 15`) — the defect report's §3.2
"index/ring-state hazard, not floating-point" signature — so the mechanism corrupts
**state positions/cache rows**, not just 1-ULP logit jitter.

What survives from the suspect list after reading + measuring:

- **H1 (top)**: a schedule-dependent ordering hole in the captured two-device step path that
  API-level launch blocking cannot close (graph child-node concurrency, CUDA-graph
  programmatic-edge semantics with PDL launches, or copy-engine overlap). Real-model-only
  because the synthetic canary never opens a second device (no hop child graphs) — file:line
  anchors in §2.1.
- **H2**: uninitialized/stale-value reads in the second-device planes (dirty `cudaMalloc`
  reuse across generator instances). Every plane I fully audited is guarded; initcheck was
  attempted but the sanitizer shadow OOMed the 16 GB cards (§3.4) — unresolved, needs a
  bigger window (P4).
- **H3**: per-process cuBLASLt heuristic drift — explains cross-process movement ONLY
  (cache is process-static, `prefill/gemm.cpp:36-56`), not the in-process plain-vs-plain fail.
- **H4 (refuted as the surface, confirmed as hygiene)**: the CS probe anomaly is a red
  herring; and the ep_spec spec arm is additionally confounded by an **unseeded RNG** (§2.5).

## 1. What the failing configuration actually is (bounds the search)

`native/tests/model/test_ep_spec.cpp:56-67`: `max_ctx=4096`, `dense_fp8=true`, `kv_fp8=true`,
`second_gpu` set, residency split[19..23]=0 (whole layers remote). **`kv_split` is false**
(`generator.h:184`) — so `Decoder::kv_split_` is off (decoder.cpp:99) and the device-1
`full_attn_split` child (packet→shard_attn, the PSS-after-memcpy case I first suspected,
`attn.cu:415` reads `p.pos` before `griddepcontrol.wait` at `:533`, `launch_config` always sets
`programmaticStreamSerializationAllowed=1` at `attn.cu:1347-1348`, `decoder.cpp:776-777`)
**does not run in the failing test.** It remains a live surface for the serving profile
(`--kv-split`, the commit-message pp rows) — P9.

Prompt = 39-40 tokens, one chunk (`prefill_chunk=3072`, T<64): `gemm.cpp:183` `run_fp8` is
never called; prefill GEMMs are the BF16 `Gemm::run` shapes (M=40) — still per-process
heuristic queries (`prefill/gemm.cpp:128`) sharing the static cache. `nvfp4_moe_prefill()`
(prefill.cpp:127-133, default ON, T≥32) and the whole-layer `expert_hop` (prefill.cpp:965-1002
eager events; decode decoder.cpp:572-618 kStep child graph) DO run. Plain arm: no `Drafter`,
no `Bf16Gemm` (generator.cpp:75-79) → `draft/gemm.cpp:54`'s per-instance plan cache is
**not touched by the failing line** — it only affects spec arms (§2.4).

Static audits that came back clean (so probes must target what is left):

- fork/join wiring: `fork_child` parents the child on the live capture frontier
  (decoder.cpp:228-236), `join_child` adds it to the frontier (`:612`, `:695-699`,
  `:838-843`) — packet/staging rewrites order after the child's reads, both in-graph and
  across replays (whole-graph stream barrier).
- prefill split-hop pinned `work` ring: the next visit's D2H (`hop_copy_stream_`) transitively
  waits the previous visit's device-1 work-list H2D through `hop_work_ready_ → hop_part_ →
  combine_add → mix(N+1) → hop_ready_(N+1)` (prefill.cpp:1003-1086) — no gap found.
- prefill `moe_route` cursor atomics are intra-CTA and the combine re-reads slots by fixed
  (t, k) index, so slot permutation cannot reorder FP adds (kernels/prefill/moe.cu:63-92,
  100-119).
- decode workspace: every CS slot's partial is published by its own block before the cluster
  barrier even for zero-key blocks (attn.cu:826-843 M=1, ~:1035-1050 M>1; combine reads
  `g*CS + q` q∈[0,CS) `:1146-1157`); the int counter is only used at M>1 && sliding
  (`:1142-1148`) — plain M=1 never touches it.
- load-time numerics: `to_fp8`/`fp8_rows_kernel` (weights.cpp:247-251, gemv.cu:403) and host
  factor math (weights.cpp:418-429) are fixed-order; `cudaMalloc` gives ≥256 B alignment so
  per-instance addresses cannot differ in alignment (§2 suspect 2 alignment variant — refuted).
- greedy sampling does not consume the RNG: `sample()` returns `argmax` for `temperature ≤ 0`
  before any `rng` use (head.cu:844-853, :811-819) — the unseeded `rng.seed` at
  generator.cpp:148-149 cannot move plain ids (it does move the spec arm:
  `drafter_->set_seed(rng.seed)` :172).

## 2. Ranked causes

### H1 — ordering hole in the captured two-device step (graph/PDL/copy-engine class)
Evidence:
- In-process cross-instance FAIL *and* identical-process streams differ (r1 vs r1b vs r1c,
  §3) → schedule-dependent, not allocator-history-dependent.
- `CUDA_LAUNCH_BLOCKING=1` does not fix it (§3.2) — rules out nothing on GPU side: graph
  replay is one API call whose child-node concurrency and programmatic edges are untouched by
  launch blocking, and copy engines on `hop_stream_`/`hop_copy_stream_` stay async.
- Both decode arms are red: KS=1 cluster path (r0/r1) and KS=2 flat grid+reduce (r4) → the
  hazard is not inside the cluster barrier/DSMEM machinery.
- Synthetic single-device fresh-instance/process canaries are green ⇒ the mechanism lives in
  code the synthetic never runs: the second-device child graphs in the step
  (`decoder.cpp:572-618`, instantiated `runtime.cpp:235-290`, `capture_child`
  `decoder.cpp:213-227`) or the prefill hop with T=40.
- State-collapse attractors (§3 receipts) fit *stale position/cache-row reads*, exactly the
  class the attn kernel's documented contract enables when a precondition is wrong:
  `pos`/`kpos`/cache rows `< p0` are read **before** `griddepcontrol.wait`
  (attn.cu:33-44 comment, `:415`, wait at `:533`) on the strength of "writers ran ≥2 kernels
  back", which the plan's §3.6 induction proved only for the pure kernel chain. Two gaps the
  induction never covered: (a) programmatic edges when a PSS launch is captured **into a
  graph** (child-node join edges, `decoder.cpp:228-237` + `:611-613`), (b) PSS launches whose
  predecessor is a `cudaMemcpy2DAsync` D2D/H2D node (device-0: the post-hop `attn_out`/conv
  restore copies `decoder.cpp:859-866` precede `proj_conv`, which loads its inputs
  **before its wait**: `gemv.cu:181`). `[INFERENCE]` — that specific adjacency reads
  `b.attn_out` after `proj_conv`'s wait? (it reads activations after the wait, `cluster.cuh:28-30`)
  — the open question is whether graph-captured programmatic edges honor predecessor
  completion identically to stream mode. P2/P3 resolve in minutes of GPU time.
- Secondary H1 anchor (serving profile only, NOT the failing test): device-1 `shard_attn`
  runs a PSS launch whose whole input packet was just written by H2D memcpys
  (`decoder.cpp:773-857`), including the 8-byte `pos` the kernel reads pre-wait
  (`attn.cu:415`). Same patch (P3) tests both.

### H2 — uninitialized/stale-content reads in second-device planes (dirty cudaMalloc reuse)
Evidence: the generator blocks destroy before the next construct (`test_ep_spec.cpp:96-113`),
so instance N+1's planes alias instance N's dirty bytes (`core/arena.cu:92-115` raw
`cudaMalloc`, no zeroing; `MappedHostBuffer` is zero-filled `host_memory.cpp:129` — host side
clean). My audit found full write-before-read for every device-1 plane
(`decoder.cpp:109-115` + `fill(0)` `:123`; hop planes rewritten per visit `:599-605`),
so H2 survives only where the audit is incomplete — initcheck on the real binary was
**attempted and blocked by sanitizer shadow OOM** (§3.4). P4 settles it.

### H3 — per-process cuBLASLt heuristic drift (cross-process component only)
`prefill/gemm.cpp:36-56` pins the choice *within* a process; each fresh process re-queries
`results[0]` (`:128`, `:183`). If co-tenant load changes the library's ranking (clocks/SM
availability under MPS-style contention), prefill bits differ across processes → different
greedy trajectory from the first decoded token while the confident prompt keeps token 1
(`test_ep_spec.cpp:31-33` says the prompt was chosen argmax-robust). Cannot explain the
in-process plain-vs-plain fail. P5 dumps algo IDs across processes — zero-risk, log-only
(`CUBLASLT_LOG_LEVEL=2`).

### H4 — per-instance `draft::Bf16Gemm` plans (`draft/gemm.cpp:19`, `:36-65`: per-object
`plans_`, per-object handle + workspace, no reduction-mask pin, `:44-54` vs
`prefill/gemm.cpp:131-137`) — real per-instance surface, **spec arms only**; FIX-A's own
hunk-sketch (plan §4) named `draft/gemm.cpp plan(...)` for the same static cache but it did
not land. Not the failing line's cause; fold into the PR that touches spec.

### H5 (refuted) — the OBLINFER_ATTN_CS anomaly
`attn_cluster_size()` caches per device, static-once (`attn.cu:1389-1406`); on these 36-SM
cards `probe_cluster_size()` returns 8 (`:1355-1357` documents 16-block rejection), so
`OBLINFER_ATTN_CS=8` **is the default** and cannot move token 1 relative to it — the observed
move was the H1/H3-class run-to-run instability (r0 vs r4 shows exactly that: token 1 stable,
everything after unstable). `=16` aborts because the env override skips the capability guard
(`:1359-1362` returns 16 unconditionally → invalid cluster size at `:1601` → `CUDA_CHECK`
throw) — hygiene: clamp the env to the probed maximum. The "Same numbers either way" comment
(`:1354-1355`) is true only in the accuracy sense: CS changes which keys each block groups
into its online softmax partial (`:1146-1157` combine over CS slots), so CS-8 vs CS-16 streams
are **not bitwise equal** — the cross-rig hash caveat in the FIX commit is load-bearing.

### H6 (refuted) — per-generator load/allocation order affecting VALUES
Alignment-identical allocations (`cudaMalloc` ≥ 256 B, fixed intra-buffer offsets), fixed-order
quantization, host-side factor math, memoized pointer tables per Decoder
(`decoder.cpp:198-206`). No mechanism found that makes an allocation order change a *value*
without an H2-class hole.

## 3. Measured receipts (this session; 2× 36-SM cards, llama-swap unloaded, `native/build-det`
binaries @ `6ea56c5` — binary predates the in-flight `attn.cu` edits; profile line: "device 1
(15751 MiB free) + second_gpu 0 (13585 MiB free)")

1. **r0 baseline** (`OBLINFER_RESIDENCY_TEST=1 ./model_ep_spec`, /tmp/det2-r0b.log):
   `plain: 165179 197 149860 …` vs `plain2: 165179 196993 152020 …` — FAIL from token 2;
   spec `165179 71082 …`; positions-equal 1/16. Reproduces the commit's residual exactly.
2. **r1/r1b/r1c** (`CUDA_LAUNCH_BLOCKING=1`, ×3 fresh processes): plain-vs-plain FAILs every
   run; the three processes disagree with each other (plain: `…197 220 68020` / `…166415
   68586 324` / `…220 197017 220`); plain2 collapses to `197001`-cycles in r1/r1b.
   ⇒ survives launch blocking; ⇒ cross-process nondeterminism; ⇒ state-index signature.
3. **r4** (`OBLINFER_ATTN_KS=2`): FAILs, spec arm constant-loops (`68051 ×15`); plain streams
   match neither r0 nor r1. ⇒ KS=1 cluster path is not the only arm affected.
4. **r2 initcheck** (`compute-sanitizer --tool initcheck`): the test skipped with
   "no VRAM … cudaMalloc failed … device=1 bytes=150994944" — sanitizer shadow + 16.5 GB
   model exceeds the 16 GB pair. ERROR SUMMARY 0 (nothing was inspected). initcheck on the
   real model needs ≥ ~24 GB free per card (P4).
5. No remote run: the 70-SM pair held ~2.6 GB free/card behind the per-run lock
   (verified, not fought).

## 4. Probe plan (falsifiable, ordered by information/cost)

All GPU commands assume the two-GPU profile picks itself; add
`OBLINFER_TEST_DEV/OBLINFER_TEST_DEV2` pins for cross-run comparability. Local window is
transient (the serving stack reloads its models within seconds of an unload); remote runs go
through `/tmp/gpu-run.sh` **per binary invocation**, never around a script. Build dirs: use a
fresh `native/build-det2` — do NOT rebuild `build-det` (another agent's in-flight `attn.cu`).

**P1 — intra-instance repeat (race vs content). Test-side only, ~15 min GPU.**
Copy `test_ep_spec.cpp` → `test_det2_probe.cpp`: construct ONE plain generator, generate 16
twice (each `generate()` on the same prompt takes the `Reuse::None` path, generator.cpp:325+),
plus a second fresh generator; print all three streams; register as `model_det2_probe`.
- run2 ≠ run1 (same generator) ⇒ live schedule race (H1) — content can be eliminated.
- run1 = run2 but fresh ≠ first ⇒ H2 content contamination (or the reuse machinery
  diverges — cross-check against `model_reuse`'s equalities).

**P2 — eager fallback (graph-specific vs ordering-class in general). Engine probe patch,
2 lines, scratch tree.**
`runtime.cpp:262` → `decoder_->decode(b, pos(), history, stream_, Decoder::Capture::kNone)`
(disable the kStep graph while keeping the hop event pairs; `run_step` then falls to
`run_step_eager`). Rerun P1's binary + `model_ep_spec`'s plain blocks ×3 processes.
- green under eager, red under graph ⇒ the hole is graph-edge/child-node/programmatic-edge
  capture semantics (H1a) — take the receipts + this diff to NVIDIA repro or avoid graphs for
  two-device steps as a hotfix.
- still red ⇒ ordering is wrong in the eager event protocol too (H1b) or content (H2) —
  go P3/P4.

**P3 — PDL off. Engine probe patch, 3 lines, scratch tree.**
`attn.cu:1348` `…Allowed = 0;`, plus `OBLINFER_DENSE_PDL=0` short-circuit at the `launch_ex`
/`pdl_launch` call sites (or flip the literal), rebuild, rerun P1 ×3.
- green ⇒ programmatic edges (kernel→kernel and memcpy→kernel) are the mechanism; the
  `attn.cu:33-44` pre-wait-read contract is unsound under graph capture and/or with memcpy
  predecessors — fix = move `pos`/`kpos` reads after the wait on device-1 launches, or drop
  PSS for split/child launches (cost: ~µs per visit, measure).
- red ⇒ back to P2/P4.

**P4 — sanitizer window (content, final arbiter). Needs ~24 GB free per GPU** (bigger cards,
or idle both cards with the serving stack stopped — coordinate with the owner; NEVER kill it).
`OBLINFER_RESIDENCY_TEST=1 compute-sanitizer --tool initcheck ./model_ep_spec` and
`--tool memcheck`; a run that only must survive is the two-plain-generator half.
- any `Uninitialized __global__ memory read of size …` names device+allocation → the §1
  table reopens with a named buffer (the design doc's §5.2 spirit); 0 errors + P1 intra-stable
  ⇒ H2 dead, H1 confirmed class.

**P5 — cuBLASLt algo receipt (cross-process component). Zero-risk, log-only.**
`CUBLASLT_LOG_LEVEL=2 CUBLASLT_LOG_FILE=/tmp/lt.$i.log OBLINFER_RESIDENCY_TEST=1
./model_ep_spec` ×4 fresh processes (idle cards, then ×4 with a co-tenant decoder on the
other card). Diff the per-shape `algo=` / config-ids from the heuristic lines for the M=40
BF16 shapes.
- ids differ across processes ⇒ H3 real — the fix is a checked-in pinned-algo table (plan §4
  item 3, already designed), not just a process cache.

**P6 — contention matrix.** Run P1's binary ×2 with (a) both cards quiet, (b) a bandwidth hog
on the *second* card (e.g. `model_runtime` synthetic on the other device), (c) the same on the
primary. Divergence rate vs load quantifies the schedule-sensitivity and can make a PDL/graph
race fire on demand (also feeds P3/P4 interpretation).

**P7 — arm matrix on the real model (cheap, env-only, each ×2 processes, one command each):**
`OBLINFER_ATTN_KS=1|2` (done: both red), `OBLINFER_PREFILL_ATTN_BR=160` (Pr-2 ladder — expect
different-but-self-stable streams: opt-in arm), `OBLINFER_HOP_RETURN=f32|exact` +
`OBLINFER_HOP_COMPACT=0` + `OBLINFER_DEC_HOP_EXACT=1` (hop return paths — note these only
bite on 64/64 splits, i.e. the reuse/serving profile: run `model_reuse` alongside),
`OBLINFER_PREFILL_NVFP4_MOE=0`, `OBLINFER_PREFILL_FP8_DENSE=0` (no-op at T=40 — control).
Any arm that goes stably green across processes isolates the subsystem.

**P8 — spec-line deconfounding (test-side). ~0 GPU extra.**
In `test_det2_probe.cpp` (and later ep_spec) set `greedy.seed = 7`: the spec arm currently
re-seeds from `std::random_device` per generate (generator.cpp:148-149 → :172
`drafter_->set_seed(rng.seed)`), so "spec vs plain" and "positions equal" rows are seed noise,
NOT evidence of an engine defect. r1/r1b/r1c spec streams differing is fully explained.

**P9 — serving-profile kv-split race (H1 anchor (b)).** On a window with ≥2×16 GB free:
bench `--kv-split --second-gpu` twice per config; compare P3 (PDL-off) builds vs stock.
The `packet_h2d → shard_attn` memcpy-predecessor/PSS adjacency (`decoder.cpp:773-857`,
`attn.cu:415/:533/:1347-1348`) is a concrete, named, *untested* hazard even if the failing
test (kv_split=false) doesn't exercise it.

**Follow-up fixes this plan licenses once localized** (not mine to write): static-cache mirror
in `draft/gemm.cpp` (H4); clamp `OBLINFER_ATTN_CS` to the probed capability (H5); move
`pos`/`kpos` staging reads after the wait or drop PSS for child launches (H1); pinned-algo
table (H3); seed the canary's spec arm (H4/test).

## 5. What ran vs designed

Ran (local, quiet window): r0 baseline (red, reproduces), CUDA_LAUNCH_BLOCKING ×3
(red, cross-process unstable — the session's key result), `OBLINFER_ATTN_KS=2` (red),
initcheck attempt (skip: sanitizer OOM), remote rig inspected (locked out by serving memory —
not queued). Designed-only: P1–P9 (P1/P5/P6/P7/P8 need ≤ the existing binaries + test-side
files and one normal two-GPU window; P2/P3 one scratch build; P4 needs the big card).

## Probe results (executed 2026-12-04)

Det3Probes session, on `0275396` (post PR-4/PR-0; KS code present). Sources frozen to a scratch
snapshot (inkling trees verified sha-equal vs HEAD; the live checkout was never built from), two
scratch build trees: stock (`build`) and the 2-line P3-patch (`build-p3`, patch saved as
`p3-pdl-off.patch`). Binaries (sha256/16): stock ep_spec `e33cdced424da573`, probe `64e964cddbf740c3`,
determinism `0f395a2ab9587726`; p3 ep_spec `592060dd633270af`, probe `da70a527f374c9f5`.
Profile pinned `OBLINFER_TEST_DEV=1` + `OBLINFER_TEST_DEV2=0` (device 1 ~15.7 GiB + device 0 ~13.3 GiB
free; identical profile across all runs), residency env set, per-run whole-box flock (box lock then
both card locks, queue outside). 13 GPU invocations, no run blocked-by-window. Receipts:
`/home/tisaak/work/det3/logs/` (disk).

### P1 — same-generator repeats: **RACE, not contamination**

Throwaway driver `model_det2_probe` (scratch tree only, never lands in the repo): ONE plain generator
in one process → A = fresh full prefill+decode (Reuse::None); B = same generator, same prompt again
— **lands on Reuse::Checkpoint** (generator.cpp:297-298 + :375: the prompt==checkpoint prefix match; the
§4-P1 assumption "each generate takes Reuse::None" is wrong for the 2nd call, corrected here), so B
replays only the 16 captured step-graphs from the restored state; C = decoy short-prompt round, then
kPrompt again → Reuse::None forced (full re-prefill, same object, same buffers, same plan/algo caches);
D = fresh generator after destroying the first (the ep_spec cross-instance line). ×2 fresh processes:
**A≠B, A≠C, A≠D in both (6/6 FAIL lines), token 1 stable (165179), divergence from token 2** — e.g.
r-A `165179 156233 982 …` vs r-B `165179 196993 68014 …` vs r-C `165179 196993 198 123268 68051 68619
×10` (attractor, as §3). Fresh-process re-confirm at HEAD: model_ep_spec ×4 all FAIL the plain-vs-plain
line (4/4, streams mutually different) — Det2Surface's finding stands on the current tree.

Why this is a race: A vs C hold the generator object, every device buffer, the per-process cuBLASLt
static cache and the instantiated graphs fixed — only the stream schedule can differ, and they differ
anyway. B vs A additionally localizes a pure-decode divergence (no prefill re-run between them). A
content story (H2 dirty reuse) also predicts per-process reproducibility (same alloc/free sequence ⇒
same dirty bytes ⇒ same wrong stream): six processes produced six different streams instead.

### P3 — PDL off: **still red; the programmatic-edge class is NOT the mechanism**

Patch (verified against the current tree; PR-4 moved the *other* PSS site to attn.cu:1579 — KS>1-only,
dead in the default config): (1) attn.cu:1348 `…Allowed = 0;` (kills PSS on the shipped cluster launch);
(2) runtime.cpp:142 Decoder ctor `pdl true→false` (kills PSS on every dense/hop `launch_ex` — the
decoder.cpp:265 chain AND the direct `pdl_` sites at :654/:657/:681/:684). With KS=1 the default plain
two-device arm now has **zero programmatic edges**; draft-side `launch_pdl` is spec-arm only, untouched.
Results: model_ep_spec ×2 fresh processes both FAIL plain-vs-plain (2/2); model_det2_probe ×2 both FAIL
6/6 lines — identical to stock. Control: model_determinism PASSes on both builds with the *same* stream
hash (`24505ab4d34b…`) — the patch is numerically neutral and broke nothing.

Falsified: §2-H1's PSS-specific mechanism ("graph-captured programmatic edges and/or memcpy-predecessor
PSS edges corrupt the pre-wait reads") — the race survives PDL fully off AND CUDA_LAUNCH_BLOCKING (§3.2)
AND same-object repeats. The remaining schedule surfaces of the captured kStep are: the hop child-graph
fork/join structure itself (decoder.cpp:213-256; expert_hop branch :644-688 — single-slot pinned ring
`hop_x_/hop_idx_/hop_wts_` D2H→child-H2D→child-D2H `hop_rows_`→parent-H2D, one slot reused every replay,
ordered across replays only by the join edge) and the device-write→host-poll token chain
(`chain_host_`/`chain_token`/`chain_advance` — a stale-seq read feeds step N+1 the wrong input token,
which matches the state-collapse attractor signature). P2 (eager fallback — one line at the current-tree
anchor **runtime.cpp:264** `… ep_ ? Capture::kStep : Capture::kNone`; force kNone for ep_ too) is now
the top-priority next probe and was not in this assignment's scope; run it before writing any PDL-shaped
fix.

### P5 — cuBLASLt algo receipt: **100 % stable across processes; H3 fully refuted**

`CUBLASLT_LOG_LEVEL=2` ×4 fresh processes of the failing stock binary. Per-process normalized Matmul
traces (939 calls each; pointers/pids/timestamps stripped) are byte-identical — all four hash
`cff1d130…`. Chosen-algo table (all calls M=40 BF16, computeType=32F, transa=T; identical in 4/4):

| B-shape (K×M) | calls | algoId | tile | stages | extra |
|---|---|---|---|---|---|
| 2304×40 | 312 | 67 | TILE_64x24 | STAGES_128xAUTO | REDUCTION_SCHEME_COMPUTE_TYPE numSplitsK=8 |
| 4608×40 | 288 | 67 | TILE_32x16 | STAGES_128xAUTO | |
| 3072×40 | 144 | 21 | TILE_64x64 | STAGES_32x10 | |
| 2304×40 | 84 | 67 | TILE_256x48 | STAGES_64xAUTO | |
| 2304×40 | 60 | 67 | TILE_320x48 | STAGES_64xAUTO | (the N=8600 lm_head-class) |
| 2304×40 | 48 | 67 | TILE_32x16 | STAGES_128xAUTO | |
| 2304×40 | 3 | 67 | TILE_128x32 | STAGES_64xAUTO | |

Note the decode step itself issues **zero** cuBLASLt calls (939/939 are M=40 — the prefill/load-time
GEMMs; the chain is custom gemv/mma kernels), so H3 could not move a decoded token even if it drifted.
Cross-process drift is excluded outright by the identical sequences; the pinned-algo-table idea keeps
value only as serving-side insurance, not as this defect's fix.

### Recommended fix shape (design only, NOT implemented)

The §4 follow-up list's PDL-shaped fixes ("move pos/kpos reads after the wait", "drop PSS for child
launches") are now **moot for the failing line** — P3 shows the corruption survives every PDL edge being
off. Evidence-ranked shape: (1) run P2 first (`native/src/arch/inkling/model/runtime.cpp:264`, force
`Decoder::Capture::kNone` for the ep_ arm so the two-device step runs the eager event protocol
`hop_ready_/hop_back_`, decoder.cpp:668-673/:685-688); if eager is green, hot-fix the two-device step
as eager (or as `kHopChildren` + events) and root-cause the child-graph hop/join capture
(`native/src/arch/inkling/model/decoder.cpp:644-690`) as the hole — concrete shape: double-buffer the
pinned hop ring by visit slot (the `hop_x_/hop_idx_/hop_wts_/hop_rows_` single-slot MappedHostBuffers,
declared ~decoder.cpp:109-123) so replay N+1's D2H can never alias a replay-N read still in flight even
if any join edge is weak; if eager is ALSO red, instrument the chain-token host-poll
(`chain_host_`/`chain_token`, runtime.cpp — the wrong-input-token injection fits the attractor
signature, the single-device canary being green only means the race window needs the hop's timing
skew). P4 (initcheck, ≥24 GB cards) stays the independent content arbiter for the serving profile.

### Test-side note for the next session (P8, still open)

The ep_spec receipts above still carry the H4 spec-arm seed confound: `FAIL greedy speculative decoding
walks the plain decode's tokens` is expected noise against a moving plain baseline (no `greedy.seed` set;
generator.cpp:148-149). P8 deconfounds it; it is test-side only; it should land before anyone re-reads
spec-vs-plain lines as engine evidence.

## P2 results (executed 2026-12-04, second probe round)

Same discipline, same snapshot. Three further scratch trees: `native-p2` (one-line
`p2-eager.patch`: the ep_ arm of the init capture loop throws instead of calling `capture()`, so the
existing catch erases the graph and `run_step` takes `run_step_eager` — the eager hop event pair
decoder.cpp:668-673/:685-688 runs for every width, spec included: the EP spec arm never touches the
switch graph, spec.cpp:65-73), and `native-p2h` = p2 + three THROWAWAY drain knobs (`OBLINFER_P2P_SYNC`:
`cudaStreamSynchronize` after the prefill whole-layer hop join prefill.cpp:964; `OBLINFER_P2H_SYNC`:
same after the decode hop join decoder.cpp:614-615; `OBLINFER_P2T_SYNC`: same after every token read
in the plain decode loop generator.cpp:254/258/274) + the P3 PDL-off pair (attn.cu:1348, runtime.cpp:142).
`build-p2h` binaries carry ALL of it. Runs (logs `p2-*`, `p2h-*`, `p2pth-*`, `combo-*`, `ks*`, `nofp4-*`):
ep_spec ×2 + probe ×2 (p2), probe ×1 + probe ×1 (p2h: hop+token drains), ep_spec ×1 (all three drains),
probe ×2 + ep_spec ×1 (combo = drains ×1, no-drains ×1, launch-blocking ×1), probe ×3 (KS=2,
PREFILL_NVFP4_MOE=0, both). All cells idle cards, no co-tenant inside any run window.

### Verdict: EAGER STILL RED — and red under maximal serialization

Every configuration is red, token 1 stable, collapse after, exactly the §3 signature:

| cell (binary, knobs, env) | ep_spec plain-vs-plain | probe lines |
|---|---|---|
| build-p2: eager, PDL on, graph off | FAIL ×2 procs | FAIL 6/6 ×2 procs |
| build-p2h, P2H only (per-decode-hop drain) | — | FAIL 3/3 |
| build-p2h, P2H+P2T | FAIL | FAIL 3/3 |
| build-p2h, P2P+P2H+P2T (all three drains, PDL on) | FAIL ×1 | FAIL 3/3 |
| build-p2h + PDL off, all three drains | FAIL | FAIL 3/3 — **B[0] anomaly** |
| build-p2h + PDL off, NO drains | — | FAIL 3/3 ×2 procs (A≠C≠D, streams mutually different) |
| build-p2h + PDL off + drains + `CUDA_LAUNCH_BLOCKING=1` | — | FAIL 3/3 |
| build-p2h + PDL off, `OBLINFER_ATTN_KS=2` (no decode-attn cluster) | — | FAIL |
| build-p2h + PDL off, `OBLINFER_PREFILL_NVFP4_MOE=0` | — | FAIL |
| build-p2h + PDL off, KS=2 + NVFP4=0 | — | FAIL — **B[0] anomaly** |

(In this profile layers 0-18 keep all experts local and 19-23 whole-layer remote, so `expert_split_hop`
and `full_attn_split` never run; the whole-layer `expert_hop` + prefill hop are the only cross-device
arms — exactly what the knobs covered. The P2H/P2P knobs sit at the whole-layer joins; a serving-profile
rerun would need the split-hop joins (decoder.cpp:673/:689) covered too.)

Read: **H1 is dead as a class.** Neither the graph-captured step (child nodes, join edges), nor
programmatic edges, nor host-side pipelining (launch-blocking + three nested drain layers on top of the
eager event protocol) can make two identical serialized executions of the same code over the same pinned
and device buffers agree — same object, same process, same cudaMalloc reuse. §4-P3's "green ⇒ programmatic
edges" did not happen; "red ⇒ back to P2/P4" now reads: P2 also red. The host-visible schedule is not
the mechanism — every surface that an ordering fix could touch was pinned, and A ≠ C anyway.

What survives with evidence, in order:

1. **Intra-kernel nondeterminism on the ep path.** With the host schedule pinned, the run-to-run degrees
   of freedom are inside a kernel launch. The audit this round *cleared* every order-sensitive site it
   could reach statically: gemv split-K combines are fixed-order smem loops (`for k in SPLITK: s += cs[k]`
   — gemv.cu:323, no atomics anywhere in the file; PROJ/CONV/HEAD splitK = 6/8/6 at :386-400), the wgemm
   file has no split-K and its own comment states the combine sums slots in order (wgemm.cu:17), the
   prefill route atomics are the §1-verified value-invariant scatter (prefill/moe.cu:57/:89), the attn
   counter atomic is guarded `!FULL && M > 1` so plain M=1 never touches it (attn.cu:1142-1148), the
   head argmax is fully fenced + fixed-order + lowest-index tie-break (head.cu:78, finish_part
   :371-380, select_kernel :405-443 — also verified sound for the B[0] reasoning below), and the decode
   attn cluster joins with `barrier.cluster.arrive.release / wait.acquire` (attn.cu:1141-1142). The
   remaining suspects are the cp.async/prefetch pipelines and PDL-era early reads inside the device-1
   hop kernels (kernels/moe/moe.cu cluster/DSMEM variants, attn.cu:320-344 cp.async family) — things
   only a sanitizer/racecheck or a kernel-bisect can name, not grep.
2. **The B[0] anomaly — new and the sharpest lead.** A checkpoint-restore arm B emitted a DIFFERENT
   FIRST token than the live run A (200001 / 220 vs 165179) in exactly two cells — (all three drains +
   PDL off) and (KS=2 + NVFP4=0) — i.e. **2 of the 8 probe processes that ran with PDL off (this round
   and round 1's p3 cells), 0 of the 7 that ran with PDL on.** B[0] is `argmax` of the D2D-restored
   `logits_` copy (generator.cpp save/restore, runtime.cpp:355-357 checkpoint tensors), and argmax is
   deterministic given its input (item 1), so the anomaly means: **with PSS edges removed, the saved
   logits bytes sometimes no longer reproduce the live sample's argmax** — the checkpoint copy and the
   sampled logits straddle a window where the logits producer's writes settle differently across the two
   topologies. [INFERENCE] This inverts the plan's direction of suspicion: PDL (PSS) is not the *cause*
   of the nondeterminism (PDL-on is just as red), but PSS launch timing appears to *mask* a second,
   write-settling hazard that the eager+PDL-off topology exposes at the prompt's own logits. That makes
   the `pdl.cuh` residency contract ("dependents become resident after the trigger grid's last CTA
   started"; kernels whose dependents read pre-wait trigger after their own wait — pdl.cuh:31-40) part
   of the reading: some kernel's notion of "settled" depends on residency timing, and when PDL goes off
   the launch serialization changes which reads see which generation of data.
3. **H2 (stale/uninitialized reads) survives in a narrowed form.** The whole-layer decode hop planes are
   fully rewritten per visit for m ≤ kHopMaxM = 8 (idx/xm: exact H2D byte counts; act/rows: moe_up/
   moe_down_rows write exactly m*TOP_K rows and moe_sum reads exactly those — decoder.cpp:585-597), and
   prefill's `tiles_n1` count H2D is event-ordered after GPU0's kernel (prefill.cpp:935/:944). What
   remains uncovered: `hop_hi_.buffers[0..4]` are never settled at construction (decoder.cpp:169-173),
   unlike the split planes which explicitly `fill(0)` citing L-20261203-02 (decoder.cpp:118-120) — a
   consistency gap worth a line even if the per-visit rewrite argument holds.

### Recommended fix shape v2 (design only, NOT implemented)

The serialization matrix rules out every *host-side ordering-protocol* fix: no launch ordering makes the
two executions agree, so P2's hotfix candidate (eager steps) and the §4-P3 candidates (PSS off,
pos-reads-after-wait, event-ified memcpy edges) are dead as THE fix (they remain valid perf-surface
choices). Ordered next steps:

1. **Kernel bisect, env-only** (the p2h tree already exists): `OBLINFER_MOE_TILE_ROWS=32|64`,
   `OBLINFER_HOP_COMPACT=0`, `OBLINFER_DEC_HOP_EXACT=1`, `OBLINFER_PREFILL_ATTN_BR=160|192` on the probe
   — any cell that reaches A==C==D green names the kernel family at ~15 s/run with a warm cache.
2. **Exploit the B[0] anomaly as the minimal repro**: eager + PDL-off + one prompt — B[0] flip vs A[0]
   is a ONE-token receipt (no 16-step streams needed), turning every future experiment into a
   seconds-scale loop. Discriminate write-settling (item 2: logits D2D straddling a late write) from
   checkpoint aliasing (a later visit writing through `checkpoint_`): rerun the probe with B right after
   A (already so) vs after 1 step vs 16 steps; a step-count dependence is a smoking gun for a stray
   decode write landing inside `save_checkpoint`'s region — memcheck (P4) is the arbiter and the B[0]
   cell above is the repro config to run it on.
3. **P4 elevated**: initcheck + memcheck + **racecheck** (racecheck is the intra-kernel-smem instrument —
   item 1's class) on the eager+PDL-off build; fits under a sanitizer on a ≥24 GB rig; the anomaly cells
   above define the config.
4. The `pdl.cuh` residency contract (the "writers ran ≥2 kernels back" / trigger-after-wait reasoning,
   pdl.cuh:31-40, attn.cu:33-44) should be re-derived for the eager+PDL-off topology before anyone
   re-enables PSS as a "fix": the anomaly says the two topologies disagree about WHEN logits/state
   settle, which means at least one of the contracts is load-bearing in a way the induction never
   formalized (graph children, copy-engine edges, and now residency-timing-sensitive reads).

### Receipts

`/home/tisaak/work/det3/logs/`: p2-ep-{1,2}.log, p2-probe-{1,2}.log, p2h-probe-1.log, p2ht-probe-1.log,
p2ht-ep-1.log, p2pth-probe-1.log, p2pth-ep-1.log, combo-probe-{1,2}.log, combo-ep-1.log, combo-lb.log,
ks2-1.log, nofp4-1.log, ks2nofp4-1.log (+ lt.{1..4}.log from round 1). Every run's GPU-START line records
device free memory (13.2-13.4 GiB + 15.9 GiB — the pair idle at each start; a sibling bench process was
seen holding both cards immediately before batch D and my wrapper's box+card flock excluded it from
every run window). Patches: `p2-eager.patch` (1 line); the p2h tree additionally carries the 3 drain
knobs + the P3 PDL-off pair inline. Binary sha256/16: build-p2 ep_spec `0a0e4a987845f82a`, probe
`0b9c66201564fa82`; build-p2h probe `91bd3be47a262334`. No engine source in the main checkout was
modified; nothing from foreign dirty files is compiled into any binary (snapshot verified sha-equal vs
HEAD at copy time).

## Round-4 results (executed 2026-12-04, third probe round)

### Correction to the round-3 "B[0] anomaly" label — it is A's live first token

Re-reading the batch-f raw streams: the flip cells are `A (none, reused 0): 220 ...` with `B (checkpoint
reused 40): 165179 ...` — the LIVE fresh-prefill run (A) emits the wrong first token; the checkpoint
restore (B) is the *correct* one. Round 3 had this backwards. The anomaly is therefore: **the first
decode token of a fresh prefill is occasionally wrong (220 = the " " space token, a fixed-point attractor
of the collapsed argmax), while the prefill logits themselves settle to the correct argmax afterwards.**
This is a read-before-settle of the prompt logits by the first `head::sample`, not a checkpoint bug.

Strongest single receipt — `r4/pdloff-base-3.log`, the FIRST request of a fresh process: A's whole 16-token
stream is off-the-rails starting `220 68040 10 …`, while B/C/D in the SAME process all begin with the
correct `165179`. The saved checkpoint copy (D2D enqueued between the prefill `head_logits` producer and
the live `head::sample`) holds the CORRECT logits (B argmaxes to 165179), yet the live select, enqueued
AFTER that copy on the same stream, returned `220` — and the device chain then cascades the wrong token
through the rest of the stream (one corrupt bit-birth, 16 wrong ids). No prior request exists in this
process, so state carry-over and generation-overwrite explanations are dead for this cell: two consumers
of `logits_`, enqueued in stream order, disagree with each other. That is either a cross-kernel
visibility failure (the select's `const __restrict__` path compiling to `ld.global.nc`/L1 texture reads —
the exact hazard pdl.cuh:18-27/:56-63 documents for PSS residency, appearing under *plain* launches) or an
internal race in the select join on this silicon — and the R4 hook's second select always agreeing with
the host read narrows it toward the first-residency window specifically.

### Task 1 — env-kernel bisect of the A[0] flip rate (12 procs/arm)

Metric: `A[0] != 165179` over N processes (idle cards, warm cache, ~15 s/proc). The R4 provenance hook
(`build-r4on`/`build-p2h`, env `OBLINFER_R4=1`) additionally drains and re-argmaxes the prefill logits.

| arm (eager build; PDL state noted) | procs | A[0] flips | R4: emitted≠settled-argmax |
|---|---|---|---|
| PDL-**on** base (`build-p2`) | 8 | 4 | — |
| PDL-**off** base (`build-p2h`) | 12 | 1 | 0/12 A-line emitted≠argmax |
| PDL-on + R4 hook (`build-r4on`) | 12 | (3) | **3/12** A emitted=220/197018/198139 vs host=dev=165179 |
| PDL-off + R4 hook (`build-p2h`) | 12 | 0 | **0/12** |
| NVFP4=0 | 8 | 2 | — |
| KS=2 (no decode-attn cluster) | 8 | 2 | — |
| KS=2 + NVFP4=0 | 8 | 3 | — |
| MOE_TILE_ROWS=64 | 4 | 0 | — |
| PREFILL_ATTN_BR=160 | 4 | 0 | — |
| ctrl DEC_HOP_EXACT=1 / HOP_COMPACT=0 / FP8_DENSE=0 (dead in this profile) | 3 each | 0/1/1 | — |

No arm drives the flip to 0 and the PDL-off base is the *lowest* (1/12) — so PDL is an amplifier, not the
source; every kernel-family toggle stays in the same ~0–40 % band. At this n the differences are marginal
(fisher p>0.2 across arms) — the bisect does NOT localize a single culprit family. It does confirm the
rate is high enough and cheap enough (15 s/proc) to run 50–100/arm for real resolution, but no env arm is
a lever. **Honest caveat on the R4 hook:** it inserts an extra `argmax` launch + two `cudaStreamSynchronize`
after `chain_token(n)` and after `launch(n)` has already enqueued a decode step that overwrites `logits_`;
the "settled argmax=165179" re-read is therefore of the pipeline's logits *after* step n advanced — which
is why host==dev_side always (same buffer, same plain `select_kernel`) but need not equal the live A[0]
that was sampled one step earlier. The 3/12 PDL-on vs 0/12 PDL-off asymmetry is a genuine hint that PDL
timing changes what the first sample sees; the absolute "settled" value needs a cleaner instrument (hash
logits_ into a separate buffer before any further launch, or a device-side snapshot in the head producer).

### Task 2 — sanitizers on the anomaly build (eager, full real model)

| tool | result |
|---|---|
| **memcheck** | **clean** — full A/B/C/D flow ran, ERROR SUMMARY: 0 errors. No OOB read/write anywhere (prefill hop, decode hop, checkpoints, head). |
| **racecheck** | **not clean, not conclusive**: default build (KS=1 clusters) reached the internal hazard cap with "1 hazard displayed (0 errors, 1 warning)" but the record wasn't emitted before termination; the raise-cap rerun and the KS=2 (no-cluster) rerun both terminated the app ("didn't terminate successfully", exit 15) with 0 records. Racecheck appears to abort on the DSMEM/cluster kernels — the KS=2 abort is itself a finding (it should not touch clusters). Needs the named-hazard capture on a non-cluster build under a bigger window. |
| **initcheck** | exit 77 — the app OOM-skipped under the sanitizer shadow (matches round-1 §3.4; the ~14 GB model + shadow does not fit the 16 GB pair). Still **blocked-by-window** on ≥24 GB cards. |

So the only clean result is memcheck: no illegal *addressing*. That is consistent with a
read-before-**settle** (legal address, wrong timing) rather than an OOB — pointing back at residency, not
at a stray-write corruption model. The checkpoint-aliasing branch (round-3 §2.2) is now disfavoured: B is
the *correct* arm.

### Task 3 — residency contract table (early reads × producer × required wait)

Re-derivation of pdl.cuh:28-30 ("every dense kernel loads only weights/constants before pdl_wait(), and
every activation/state input, and every write, after it"). Audit of the ep decode chain against actual
producers (current tree):

| kernel (launch site) | early read before its `pdl_wait` | producer of that value | is the wait sufficient? |
|---|---|---|---|
| `embed_kernel` mix.cu:388 | `token[m]` plane | `chain_advance_kernel` (model_kernels, **plain `<<<>>>`** :271) — normal stream order, no PSS | yes — but see note |
| `proj` gemv `gemv.cu:181` | weight rows (immutable) | weights load (settled) | yes |
| `moe` `router.cu:79`, `mix.cu:149`, `gates.cu:145` | weights/bias/constants | settled | yes |
| **`select_kernel` / head argmax `head.cu:405`** | **logits (`in`)** | **`dense::head` gemv (PDL-on) at end of the step** | the argmax is a **plain `<<<>>>`** launch (head.cu:763, `argmax_kernel`/`select_kernel`, no launch attributes) → normal stream order waits for the head producer; **safe under stream ordering.** |
| **`head_kernel` prefill `rows.cu:622`** | x, weights | last prefill `mix`/norm | **plain launch**, normal order. |

Key structural finding: **`argmax`/`select_kernel` (head.cu:405,763) and the prefill `head_logits`
(rows.cu:622) are launched with plain `<<<grid,block,0,stream>>>`, NOT via `launch_ex`/`pdl_launch`.** A
plain launch is still serialized against preceding stream work, so the *first decode sample* reading the
prompt logits cannot, by CUDA stream semantics alone, beat the prefill `head_kernel` that produced them.
Therefore a genuine A[0] read-before-settle would require the producer to be on a **different,
non-joined stream** (the hop/prefill-copy streams) or the logits buffer to be reused before the consumer
runs — not a missing in-stream wait. That is where the next session should instrument: prove whether the
prefill `head_kernel` and the first `head::sample` are on the same stream with a completed producer, or
whether `logits_` is a double-buffered slot that step n overwrites (the R4 caveat above). The residency
contract in the dense kernels themselves (embed/gemv/mix/router/gates) is intact against their producers.

### Revised fix shape (design only, NOT implemented)

1. Round-3's "PSS masks a write-settling hazard at the prompt logits" stands as the leading class, but the
   mechanism is **not** a missing `griddepcontrol.wait` in the dense kernels (they are correct, table
   above), and it is **not** a handoff-event gap either: in the decisive cell the producer, the
   checkpoint D2D, and the live select are three stream-ordered ops, yet the two consumers disagree —
   under PDL-off, eager, plain launches throughout. That leaves a **cross-kernel visibility failure of
   the L1/`.nc` read path on this stack** (select's `const float* __restrict__ in` compiles to
   `ld.global.nc`; pdl.cuh:18-27/:56-63 already documents that L1 may still hold lines from an earlier
   kernel on this hardware family — the settled-load idiom `ld.relaxed.gpu` exists precisely for it) or a
   genuine driver/HW ordering defect worth an NVIDIA repro. Design-only fix: make the argmax consumers
   read through the coherent path — `pdl_load_settled`-style `ld.relaxed.gpu` (or `__ldcg`) for
   `select_kernel`'s `in[]` reads (head.cu:416-428) and the `sampled` read in
   `chain_advance_kernel` (model_kernels.cu:64-70) — and gate with the 100-process flip-rate table.
2. **Clean instrument first** (before trusting the 3/12): snapshot `logits_` into a private buffer the
   instant prefill returns (no extra launches), then compare the live `chain_token` to that snapshot's
   argmax. Confirms/denies the generation-overwrite hypothesis without the R4 hook's own perturbation.
3. **memcheck-clean** means no sanitizer will show this as an error — the hunt is a *timing* hazard, not
   a *fault*. Prioritise a 100-process/env-arm flip-rate table (15 s/proc, one normal two-GPU window)
   over more sanitizers; the flip rate under a candidate fix going to 0/N is the acceptance gate.
4. racecheck on the cluster kernels aborted (KS=2 too) — file as a **known-tooling gap** on sm_120a with
   these DSMEM kernels; do not treat its silence as a pass. initcheck still blocked-by-window (≥24 GB).
5. Retract round-3 §2.2 (checkpoint-aliasing corruption): B is the *correct* arm, so a late visit writing
   through `checkpoint_` is not the model. The attractor `220` is an argmax of a *transient* logits state,
   consistent with a benign read-too-early of a buffer that later holds the right values.

### Receipts (round 4)

`/home/tisaak/work/det3/logs/r4/`: bisect cells `r4/batch-f.out` (aggregated), provenance
`r4on-{1..12}.log` / `r4off-{1..12}.log`, sanitizers `san-memcheck.log` (0 errors), `san-racecheck.log`
(hazard cap), `san-racecheck2.log`, `san-race-ks2.log` (aborts), `san-initcheck.log` (exit 77 OOM skip).
Trees: `native-r4on` (eager+PDL-on+R4 hook), `native-p2h` (eager+PDL-off+drains+R4 hook). Binaries:
`build-r4on` / `build-p2h` probe. No engine edits in the main checkout; no hostnames in artifacts.
Blocked-by-window: initcheck (needs ≥24 GB/card), racecheck named-hazard capture (aborts on this rig).

## Round-5 results (executed 2026-12-04, fix attempt — REJECTED by its own battery)

Implementation authority was granted for a fix PR per §fix-shape-v2. The candidate fix was built,
batteried, and **failed acceptance; the main-checkout edits were reverted (tree verified diff-clean vs
HEAD) and nothing engine-side was committed.** Record, because the negatives are the discovery:

### Instrument (gate step 1, real-tree code in scratch snapshots only)

`OBLINFER_DET5_SNAP=1` (scratch `native-r5*` trees): a CE-only D2D witness copy of `logits_` enqueued
as the very next stream op after prefill's `head_logits`, host-argmaxed after the pipeline drains,
printed per Reuse::None request against the live `chain_token` value. Trees: stock (graph+PDL-on) and
eager+PDL-on (`native-r5eag`), 12–24 procs each, warm cache (~10 s/proc, per-run flock).

Census (line = one request):

| build | first-token lines of kPrompt (A/C/D) ok/flip | kDecoy request lines ok/flip | probe PASS lines |
|---|---|---|---|
| r5-stk (no fix) | 34/2 | 0/12 | 0/12 |
| r5-eag (no fix) | 72/0 | 1/23 | 0/24 |
| **r5fix-stk (`__ldcg` select+chain)** | **33/3** | 0/12 | **0/12** |
| r5fix-eag | 34/2 | 2/10 | 0/12 |
| ab-stk (+ single-block argmax dispatch) | 33/3 | 0/12 | 0/12 |
| ab-eag | 34/2 | 1/11 | 0/12 |

Three findings, all unwelcome to the round-4 story:

1. **The coherent-read fix does not clear the bar.** `__ldcg` on `select_kernel`'s logits/thr reads
   (SASS-verified `LDG.E.STRONG.GPU`, head.cu:416-428) and on `chain_advance_kernel`'s `*sampled`
   (model_kernels.cu:64-70) changed NOTHING measurable: same ~7 % prompt-line flip rate, same
   PASS=0/12 streams divergence. A further A/B that bypassed the `g_select` partials pool entirely
   (single-block `argmax_kernel` for all rows) also changed nothing — so the round-4 prime suspect
   (cross-block join staleness) is rejected too, though that arm is confounded: `argmax_kernel`'s own
   `__restrict__` logits read is un-patched.
2. **The CE-witness oracle is only trustworthy for the first request of a process.** The kDecoy
   line (second Reuse::None request) disagrees live-vs-snap ~100 % in EVERY build (fixed or not),
   while its snap value is bit-stable (`220 @ 23.1568584`) across all 48 processes — a systematic
   effect at the second-request boundary, not a race. Either `logits_` at decode() entry of a
   follow-on request is not what its own prefill produced (generation skew inside the same stream —
   which would be a MUCH bigger ordering finding than the first-token flips), or the instrument's
   assumptions about `chain_token(n)` freshness are wrong for reused chain state. Untangled: no.
3. **The headline defect was never in the sampled-token path at all.** PASS lines (A==B==C==D, same
   object, fully serialized configs in round 3, coherent reads in round 5) stay 0/12 through every
   intervention. The first-token flip and the stream divergence are separable, and five rounds of
   probes have now eliminated, for the divergence: graph capture (P2), PSS/PDL (P3), launch order
   entirely (drains + launch-blocking, round 3), cuBLASLt (P5), content carry-over (round 1), the
   sample/argmax consumer chain (this round), and the partials pool (this round, weakly).

### What this licenses as the next (and probably only) localization

- **The hop is the last un-inspected value producer.** All eliminated sites are device-0 consumer
  plumbing; nothing inside the device-1 round trip (`moe_gate_up`/`moe_down` fp8/MXFP8/NVFP4 kernels,
  their pinned `hop_hi_` planes, and the prefill flash pipeline) has ever been instrumented or
  sanitized successfully. On the ≥24 GB rig, in priority order: (a) **run the same prompt with
  layers 19-23 made local** (split=128 — fits only on 24 GB cards) — if ep-disabled determinism
  returns on the big rig, the hop path is NAMED without reading a single kernel; (b) racecheck
  named-hazard capture on the anomaly build; (c) initcheck. The round-4 racecheck aborts on this rig
  make (a) the cheapest decisive test.
- Battery harness survives: `batch-f/g` + the DET5 gate in `/home/tisaak/work/det3/` (flip-rate
  counting ~10 s/proc) is ready as the acceptance gate for any future candidate. The gate prints one
  line per Reuse::None request (so it already snapshots at BOTH request boundaries); to classify the
  ~100% second-request live-vs-snap disagreement, enqueue a SECOND CE witness (`D2H` of `logits_`
  right after `chain_token` instead of only before `sample_for`): two CE witnesses agreeing with each
  other but not with the live token = consumer/oracle-side staleness; CE witnesses disagreeing with
  each other = logits_ genuinely mutates between request-boundary ops = producer/stream-side, which
  would reopen the between-requests dirty-state route the round-3/4 eliminations assumed closed.
- Record self-correction: commit `75de8cc`'s MESSAGE contained one imprecision (called the embed
  token read a contract discrepancy); the committed file body was already correct (embed waits at
  mix.cu:388 before reading `token[m]`). Noted here once, as agreed, since the message is unamendable
  in the shared checkout.

No plan-section changes to prior rounds: their receipts stand. Status of the fix: **not landed, no
candidate left inside the eliminated classes; next move belongs to the big-rig window (P4a).**
