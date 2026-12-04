# LESSONS_LEARNED — generated index of re-diagnosis preventers

Built from the front-matter of each body in `lessons_learned/`, beside this index. Do not hand-edit
a row: amend the body and regenerate.

One lesson per body: symptom, cause, rule next time. If it only lives in one
agent's memory it is not a lesson. **The row is the rule, not the story** — the
body carries the evidence. A row that retells the defect turns the index into a
second copy of the corpus, and the cold start pays for both.

## Row shape

```
| **Title** (YYYY-MM-DD) | areas | Rule: the guard, in one sentence. | `lessons_learned/YYYYMMDD_slug.md` |
```

## Body front-matter

```yaml
---
id: L-YYYYMMDD-NN
date: YYYY-MM-DD
areas: [ecto, tests]
touches: ["lib/**", "test/**"]
rule: The guard, in one sentence, in the imperative.
---
```

## Rows

| **Cross-device event nodes do not pair across graph launches** (2026-11-25) | cuda, graphs, ep | Rule: order two devices inside one step with cross-device child graph nodes, never with an event pair split across two graph launches. | `lessons_learned/20261125_cross-device-graph-events.md` |
| **Self-consistent references prove nothing** (2026-11-26) | testing, numerics | An oracle from the same reading as the kernel only proves agreement; anchor interpretations to an external implementation. | `lessons_learned/20261126_self-consistent-oracles.md` |
| **Reference attribution** (2026-11-28) | methodology, benchmarking | Rule: toggle the mechanism and measure before crediting a reference engine's rate to it; a floor match fits both stories. | `lessons_learned/20261128_reference-mechanism-attribution.md` |
| **Round pairing is call order** (2026-11-28) | gpu, qwen38 | Exchange rounds must alternate cards consecutively; a whole-body-per-card module deadlocks the ring silently (4-A drafter, timeout-KILL was the only signal). | `lessons_learned/20261128_round-pairing-call-order.md` |
| **Trunk-seed every draft round** (2026-11-28) | gpu, spec-decode | Chaining the drafter's own h' across commit boundaries compounds drift (0.82 -> 1/60 hits); seed from the trunk residual of the last accepted token. Harness alpha is an UPPER bound, not a live rate. | `lessons_learned/20261128_drafter-trunk-seeding.md` |
| **Lazy module load deadlocks behind a spin round** (2026-11-28) | qwen38, collective, cuda-runtime | Rule: set CUDA_MODULE_LOADING=EAGER before the first CUDA call in any spin-exchange binary; a lazy first-launch behind an unpaired round deadlocks the host. | `lessons_learned/20261128_lazy-module-load-behind-spin-round.md` |
| **Bandwidth-claim discipline** (2026-11-29) | gpu, benchmarking | State kernel-bytes ÷ kernel-time ÷ ONE card; never whole-model bytes over one kernel, never aggregate over per-card. Caught a "46% kernel called peak" that hid the pack's biggest lever. | `lessons_learned/20261129_bandwidth-claim-discipline.md` |
| **RC=0 is not a pass** (2026-11-29) | gpu, testing, coordination | Rule: queue-row verdicts come from the ALL PASS marker plus the INFO lines proving the model loaded; the model tests skip with exit 0. | `lessons_learned/20261129_rc0-is-not-a-pass-the-tests-skip-green.md` |
| **Pinned splits strayed past bpartial** (2026-11-29) | qwen38, gpu, cuda-runtime | Rule: size allocations by the runtime value that indexes them, never a separate ceiling; geometry-changing A/Bs need a memcheck row. | `lessons_learned/20261129_pinned-splits-strayed-past-bpartial.md` |
| **Batched GEMVs were never bitwise** (2026-11-29) | qwen38, gpu, testing | Rule: prove cross-implementation parity with a kernel-scale unit before gating on it; the batch GEMVs delta at 1.2e-4 maxabs. | `lessons_learned/20261129_batch-gemv-was-never-bitwise.md` |
| **The dumper raced the streams** (2026-11-30) | qwen38, gpu, instrumentation | Rule: a debug dumper needs the buffer's real row pitch in its record header and a device-sync before a null-stream copy (compute streams are non-blocking); gate the instrument before believing its WHERE. The chunk trunk was bitwise all along. | `lessons_learned/20261130_dumper-raced-the-streams.md` |
| **The current device is state** (2026-12-01) | qwen35moe, gpu, multi-gpu, init | Rule: `cudaMalloc` follows the current device — restore it after any init loop that switches, index per-card buffers by the running card, and print pointer OWNERSHIP (`cudaPointerGetAttributes`) when args are valid but the kernel faults. Layer-mode's layer-0 conv faulted on a d1 `conv_state_`. | `lessons_learned/20261201_current-device-is-state.md` |
| **Legacy-stream aliasing across role swaps** (2026-12-01) | qwen35moe, gpu, multi-gpu, streams | Rule: in card-swapping modes, one private stream per card used consistently — the legacy default stream is a per-device alias and silently loses ordering against non-blocking streams; partial migration is worse than none. Layer eager flipped ids from step 0; fix made layer == ep bitwise. | `lessons_learned/20261201_legacy-stream-aliasing.md` |
| **A collapsed role pair is state** (2026-12-01) | qwen35moe, gpu, multi-gpu, state | Rule: when a mode disables a feature by making two role fields equal, every write of either field must keep them equal, and each `a != b` gate must be re-checked at a new consumer's call site. Layer mode's reseed moved `dev0_` only, re-armed the MoE hop, and the chunk copied into a slot the split never allocates. | `lessons_learned/20261201_collapsed-role-pair-is-state.md` |
| **Stale markers fake out chains** (2026-12-01) | coordination, gpu, scripting | Rule: a chained-run writer `rm -f`s its own marker BEFORE its wait loop, re-runs get fresh names, a leg without an `RC=` line is a crash not a slow run, and ssh-launched scripts resolve CUDA tools by absolute path. Yesterday's `FLASH-DONE` + a PATH-missing `compute-sanitizer` declared a dead chain complete in 0.1 s. | `lessons_learned/20261201_stale-markers-fake-out-chains.md` |
| **Pinned env hides the shipped default** (2026-12-02) | qwen38, gates, serving | Rule: a code default plus an env override is TWO configs; validate the DEFAULT (zero-pin) at least once per milestone, and grep the deploy surface for what actually sets the env. Days of green pinned battery rows hid an ids-contract violation (diverge@5 @117k) on the server's real 8-row path. | `lessons_learned/20261202_pinned-env-hides-shipped-default.md` |
| **Wire constants need a real file** (2026-12-02) | gguf, testing, process | Rule: ship a container parser with a real production file pinned from an independent tool the same day — a synthetic fixture built from the same assumed spec is self-consistent with its own errors. GGUF `STRING=4` from memory vs spec 8: synthetic passed, LFM3 gguf threw at the first KV. | `lessons_learned/20261202_wire-format-constants-need-a-real-file.md` |
| **Conventions beat correctness** (2026-12-02) | lfm3, numerics, testing | Rule: reference-anchored gates require the reference's numeric conventions (activation-quantized GEMV, factor-vs-frequency tensors) — read the dispatch path per shape before writing kernels; unit-test the anchor, not just your math. lfm3 ids: all unit gates passed while pos-0 argmax flipped. | `lessons_learned/20261202_reference-numeric-conventions.md` |
| **EP verify switch instantiate SIGSEGV** (2026-12-02) | inkling, cuda, graphs | Rule: do not put a two-device step graph inside a cudaGraphCondTypeSwitch body — instantiate SIGSEGVs on CUDA 13.3. | `lessons_learned/20261202_ep-verify-switch-instantiate.md` |
| **Spec is not bitwise-plain** (2026-12-03) | inkling, spec, testing | Rule: never use spec greedy ids as the correctness reference; accepted rows flip vs plain at 8k/250k. | `lessons_learned/20261203_spec-not-bitwise-plain.md` |
| **A committed-unrun test is a stale claim** (2026-12-02) | qwen38, testing, coordination | Rule: default-path invariant changes run the host-only assertion tests in the same wave (placement is 2 s); a new split-axis assignment gets an assertion the same commit; "compiled + b-load green" says nothing about an inert flag path. Reductions sat at 408 (true 278) for a day; GdnNorm got an Output split that halves a 128-value shared vector. | `lessons_learned/20261202_a-committed-unrun-test-is-a-stale-claim.md` |
| **Spec verify is not a bitwise decode** (2026-12-03) | qwen35moe, numerics, spec-decode, testing | Rule: an "ids equal" gate between two kernel paths is a bitwise claim — the fast path's noise flips the first logit near-tie, and where that tie sits is a property of the text, not of the code; prove parity at kernel scale or measure the flip distance. The spec loop broke at token 32 of 256 with three different round schedules agreeing on the position. | `lessons_learned/20261203_spec-verify-is-not-bitwise-decode.md` |
| **The lazy weight view outran the private stream** (2026-12-03) | qwen35moe, gpu, multi-gpu, streams, init | Rule: a synchronous cudaMemcpy/cudaMemset rides the legacy stream, which orders nothing against a non-blocking one — every buffer filled that way and read later by a private stream needs a handoff (copy on the consuming stream and wait, or one device sync before that stream's first use), and lazy first-use fills are the ones no steady-state test catches. Layer mode's "row-0 race at max ctx" was the FP32 norm views landing after the step read them: 8 of 221 views raced, only on a process's first ingest. | `lessons_learned/20261203_lazy-view-copy-outran-the-private-stream.md` |
| **A mirror tree builds from another tree; grep before building a shipped lever** (2026-12-03) | inkling, tooling, coordination | Rules: check build-dir CMAKE_HOME_DIRECTORY before trusting any mirrored binary (ob-ink-ep/build compiled stale ob-ingine - a passing re-run of old code nearly became a lever verdict); re-derivation must start from current sources: both reviewer-promoted inkling levers (kv 4/4, hop compaction) had already shipped in b64ed49 while the reviews ran. | `lessons_learned/20261203_a-mirror-tree-builds-from-another-tree.md` |
| **Quality-gate a quant flip multi-slice on the real model** (2026-12-04) | inkling, gates, numerics, quantization | Rule: default flips need direct-prefill AND post-prefill-decode checks over multiple slices (PPL, mean KL, top-1/top-5, spec acceptance) — one slice showing 100% top-1 is a property of its text; the 2-slice gate exposed the 3.3% near-tie flip class the single check missed. | `lessons_learned/20261204_quality-gate-before-default-flip.md` |
| **Mode-combination contracts are enforced at init** (2026-12-04) | inkling, spec-decode, api | Rule: when a new generation mode cannot keep its contract against an existing flag (logits-mode guidance verifies drafts drafted against unguided targets), throw at init with the reason and measure each allowed mode against its own off-baseline; silent mid-generation degradation is worse than a refused flag pair. | `lessons_learned/20261204_loopcd-spec-contract-at-init.md` |
| **Ablate before extrapolating** (2026-12-04) | qwen35moe, gpu, perf, benchmarking | Rule: run the stage-skip ablation for a real budget before modelling a lever — inverting one recorded ratio to infer a mechanism assumes the cause under test, and the projected +17-22% tg measured −4.6%. Same failure as L-20261204-05, two packs, one day. | `lessons_learned/20261204_ablate-before-extrapolating.md` |
