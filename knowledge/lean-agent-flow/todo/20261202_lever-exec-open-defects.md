---
id: T-20261202-01
date: 2026-12-02
status: open
areas: [qwen35moe, serving, gpu]
question: What are the open defects the lever-exec panel exposed, and in what order do they gate further work?
---

# Open defects after lever execution (2026-12-02)

Four named items from the lever-exec panel (`reviews/20261201_qwen35moe-lever-exec-gates.md`,
`reviews/20261201_qwen35moe-pp-tg-lever-map.md`). Order matters: 1 gates all spec work,
2 gates step 5 and any pipeline idea, 3 gates the last pp lever, 4 is a test-design debt.

1. **CLOSED (1b59c49) — mtp_accept depth-1024 "anchor save state: invalid argument" was MY regression**,
   not pre-existing: the 3b-era anchor generalization (`6298e1f`) read `acts_[0].gdn_state`
   unconditionally, but ep never calls `alloc_span_acts`, so `save/restore_anchor_gdn` issued a
   nullptr-source memcpy. The panel's HEAD-control swap only covered the three batch kernels, so it
   mislabeled the failure as older. mtp_accept ALL PASS after the fix; the k-sweep (#7) and step-5
   spec gates are unblocked. Lesson for controls: a pre-existing verdict must control every file the
   error label lives in, not just the session's latest diff.
   DEFECT A (the k-sweep's NEW DEFECT A, reviews/20261201_qwen35moe-pp-tg-lever-map.md) ROOT-CAUSED
   2026-12-03 (agent qwen35moe-defectclose, lesson L-20261203-01): it is the verify path's arithmetic, not the
   accept loop's bookkeeping. Every loop arm (adaptive, fixed k=3, rerun-rollback) breaks at the same output
   token 32 = position 164 on prose_weather, and so does the new batch-path-only control arm
   (`QWEN35MOE_SPEC_ORACLE=k`, no drafter/checkpoint/replay/record) at k=1 and k=3. Cause: batch-vs-sequential
   logit noise ~4e-4 relative at that row against a top-2 gap of 8e-5 — a near-tie flip, carried by the
   verify-width MoE and attention kernels (with `SKIP_MOE` or `SKIP_ATTN` the control arm is id-equal for all
   255 tokens). NOT FIXED: no numeric change was made, none is small. RULING NEEDED, two ways:
   (a) restate the spec gate as tolerance-based (ids equal until the first near-tie; report the flip distance
   per prompt) and keep verify fast; (b) a parity pass that makes the verify-width stages bitwise-equal to
   the single-token ones, stage by stage from the biggest contributor, paid in verify throughput. The house
   stance is that the verify path is not a second decode implementation (LESSONS_LEARNED, 2026-12-01, qwen38
   row — its body file is missing), so (b) is what keeps spec-on byte-identical to spec-off. Recommendation:
   (a) now plus spec left off by default — the same
   k-sweep measured spec at 258k as net-NEGATIVE for prose (0.98x) and only 1.09-1.24x for code, so nothing
   ships that parity is blocking; take (b) up only when a product surface wants spec on at product depth.
2. **chunk_trunk layer-mode row-0 flake — CONFIRMED RACE at max context (2026-12-02, later same day)**:
   the "unreproduced" downgrade below was wrong at its depth sample. The panel's failure REPRODUCED at
   DEPTHS=258048 (ldec_layer_258048: `row 0 1.1e-01`, FAIL first-cache-block), while 3 further 258k
   repeats + 6 @4096 + 4 @131072 came back clean — ~2 hits in 8 full-condition runs, i.e. intermittent,
   depth-correlated (only at 258048 so far). Same family as L-20261201-02 (read-visibility, not
   arithmetic — deterministic configs pass identically). Instrumented hunt queued: 8x 258k layer bench
   with HASH+LAYERDBG armed, self-stopping on FAIL (`/tmp/hunt_*.log` on supra); the captured stage
   trace localizes the block. Serve-config flip stays gated on this.
   (Prior downgrade note kept for history: 6x4096 + 4x131072 clean, PREFILL=batch caveat.)
   Blind tally final: 2 fails / ~31 full-condition runs; armed (HASH+LAYERDBG) 0/8 — probe syncs close
   the window, so next session should instrument WITHOUT adding stream-ordering syncs (device-sync the
   driver's readback point only, or capture post-hoc via a ring buffer written but never awaited).
   Audit entry points, in priority order: (1) the block-boundary role-collapse invariant of
   L-20261201-03 — `dev1_/dev0_` alternately re-collapsed by `reseed_span0` vs `activate_layer`, with
   `ensure_batch`'s and `prepare_batch_graph`'s pair checks evaluated at different moments than the
   chunk path's; (2) the 258048-specific layout: capacity ladder bands/splits differ only at max ctx —
   the two observed fails were both first-block row 0, i.e. the chunk bridge's first crossing at
   layer 20 on a cold allocator; (3) `chunk x out`-adjacent copies gated on `dev1_ != dev0_` that
   allocate-or-skip depending on collapse state (the exact class the lesson names).
   PARTIAL AUDIT (2026-12-02, parent): suspect (3)'s two `balanced`-path bridges (`decoder.cu:4671-4676`
   and `:4770-4778`) are event-ordered correctly and do NOT run in layer mode — eliminated. Remaining
   surface: the layer-mode chunk bridge itself, added in `git show 28ec6e5` (not yet read), plus the
   first-block stage/scratch allocation timing at max ctx. k-sweep agent runs concurrently (result will
   land in reviews via its report).
   CAPTURED + LOCALISED TO A FIRST-USE WINDOW (2026-12-03, agent qwen35moe-defectclose). Repro does not need
   the 87-second prefill: the same max_pos is what matters. Config: SPLIT_MODE=layer PREFILL=batch DEPTHS=64
   MAXPOS=258064 GEN=8, ~15 s a process. 147 fresh-process trials → 3 hits: row 0 = 1.1e-01 (the recorded
   value; rows 8/63 near-normal at 4.6e-03/4.0e-02), 1.6e-02, 5.2e-03 — ~2%, so the ~2/8 figure was a
   small-sample read. Two classes eliminated, both with non-ordering instruments only: (i) `QWEN35MOE_BUSYCHECK`
   (new: cudaStreamQuery at step entry and after `restore_gdn`, prints only when a stream is in flight) logged
   **0 busy lines, including in the two probed hits** → no unwaited tail on `streams_[0/1]`/`s_`/`s1_` at those
   checkpoints, so the L-20261201-02 legacy-aliasing class does not explain this one; (ii) ~400 in-process
   repetitions of the identical ingest are byte-identical (`first block within contract`, same ids) while only
   the FIRST ingest per process is ever wrong → the window is in first-use initialization (a cold allocator),
   not in the block loop, and not a steady-state race. `layer_stage_` itself (decoder.cu:2357-2390) is
   D2H-sync then H2D-sync on the owner's stream, so a crossing cannot reorder. NOT FIXED. Differential arms,
   25 fresh processes each: plain 1 hit, `DRAIN=3` 0, `SKIP_MOE=1` 0, `TOPDUMP=1` 0 — every perturbation closed
   the window, and none of it is significant at n=25 against a ~2% base rate. Next steps, in order: (a) 60+60
   plain-vs-DRAIN to make the differential real; (b) on a hit, diff the two arms' state post-hoc (one
   device-sync, then `read_linear_state`/`read_kv_rows` per span) — a bench-side addition, since the engine's
   own dumps add ordering; (c) initcheck for a read of never-written memory, capped small: at max_pos 258064
   and 99000 the sanitizer had not reached the first step after 12 minutes.
   RESOLVED (2026-12-03, same agent): never the chunk bridge, never a state leak, never numerics — a
   legacy-stream copy that the private streams do not order against. `f32()`/`f32_on()` fill a freshly
   cudaMalloc'd FP32 weight view with a SYNCHRONOUS `cudaMemcpy` (legacy default stream), while the layer-mode
   step launches on `streams_[owner]` — non-blocking, so the legacy stream orders nothing there. When the DMA
   lost, the stage that had just asked for `post_attention_layernorm.weight#1` read the fresh allocation
   (zeros): `(1 + 0)` is the identity gate, the residual moves, the argmax moves. Only the FIRST ingest of a
   process converts views — that is the whole signature: first ingest, ~2% of processes, memcheck-clean,
   streams idle at step entry, hidden by any perturbation. Audit suspects (1) and (3) were both wrong: the
   collapsed pair is correct and `layer_stage_` is D2H-sync then H2D-sync.
   Fix (`decoder.cu`): `stream_write()` — enqueue the fill on the stream that reads it and wait (skipped inside
   a capture, where the copy node carries the order) — for `f32`, `f32_on` and `ensure_batch`'s expert table,
   plus a per-card `cudaDeviceSynchronize()` handoff at the end of `Decoder::init` and in `ensure_layer_roles`
   for what init zeroed before those streams existed. Same shape the drafter's init already used
   (`mtp.cu:770-773`).
   Proof: `QWEN35MOE_F32PROOF=1` (new) samples each lazy view with a witness copy on the consuming stream —
   221 views, **8 RACE before** (all `seen 0`), **0 after**. Behaviour: **0 hits in 110 fast-repro processes**
   against the 3/147 (~2%) baseline, and the **12-run `DEPTHS=258048` soak clean**. Gates unchanged, numerics
   identical: decoder ep+layer `ALL PASS` with ids `1879 314 3377 13 271 71093 3237 198`, step_batch ep
   2.179e-06 / layer 3.128e-07 worst rel (to the digit the pre-fix figures), chunk parity 4096+16384
   `PASS identical`, mtp_accept spec `ALL PASS accept loop`. Lesson L-20261203-02.
   Consequence: the serve-config flip this item gated is no longer blocked by nondeterminism; decide it on
   throughput.
3. **P5a alignment**: the CP ring plumbing is fine but `cp_async8` (`prefill_tile.cuh:207`) needs an
   8-byte global source and e4m3 dense tensor bases are 4-aligned (chain harness prints
   `ALIGN ... align=4`). Two cures, decision needed when someone takes the pp work: (a) align e4m3
   dense planes to 8 in `placement.cpp` (shifts arena offsets — re-gate capacity + upload), or
   (b) a 4-byte cp.async variant for these stages (half the pipeline benefit, no layout change).
4. **bench first-block contract line is uncalibrated for PREFILL_FP4 default-on**: at 4096 with fp4
   experts enabled the line fails structurally (verify-block vs per-token caches differ by fp4
   expert numerics, "4960 of 5120 rows differ"); lossless (`PREFILL_FP4=0`) passes. Either express
   the bound in the comparison's own units or split the row; today it reads like a regression.

Measured headlines, for context: case-3 verify step -16.6%; verify-pair grid -1.5..-4.8% (shipped,
2d3dce3); batch-at-1 lever DEAD (0.80x, self-killed by its own honest test); drafter head settled
at 0.380 ms (vectorized, kill #4); layer-serial prefill 1.88x ep at 32k, 1.55x at 131k — the
pipeline lever is superseded by adopting serial layer prefill, which defect 2 gates.
