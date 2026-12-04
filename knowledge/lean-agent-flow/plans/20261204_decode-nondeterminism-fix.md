# Inkling greedy decode non-determinism — static root-cause pass + minimal fix design

Plan `P-20261204-02` follow-on. Investigated 2026-12-04 on `main` at `ae018b7`.
**STATIC ONLY: no engine code changed, no GPU run, no build.** Every claim below is a code fact
(file:line) or an explicit `[INFERENCE]`; the confirmation measurements are designed in §4/§5 for
the fix PR to run. Target defect: `reviews/20261204_head-ep-spec-defect.md` §3.1/§3.2/Failure
surface — fresh *processes* of one binary emit different greedy token **streams** from the first
decoded token (prefill argmax stable), red at `db42955a6b`, at the wave-2 baseline `91dcf5c82e`,
and on the single-device synthetic `model_runtime` gate. Rigs are named by shape only (70-SM pair,
36-SM pair).

## 0. Headline

The two named suspects in the defect report do not survive reading the code:

- **`kv_.pos` "never initialized" (report candidate 1) is inert, not a hazard.** The buffer is
  written before every read on every path (§1.3).
- **The `record_` publish path (report candidate 2) is correctly ordered** — every writer of the
  `VerifyRecord` completes before the `done_` event the host waits on, and the round after it is
  launched only after the host memcpy (§1.4). It cannot explain `model_runtime` anyway (no spec).

What the full read-before-write sweep does find, in rank order:

1. **A timing-based cuBLASLt algorithm autotuner on the default prefill path.**
   `kernels/prefill/gemm.cpp:147-170` (`Gemm::run_fp8`) benchmarks up to 16 heuristic algorithms
   with `cudaEventElapsedTime` **per `Gemm` instance** ("Pick fastest valid heuristic once per
   shape", line 147) and keeps the wall-time winner. Different winners ⇒ different GEMM
   decomposition ⇒ **bit-different prefill activations** ⇒ a different greedy trajectory from the
   first decoded position onward. This is the only found mechanism that explains **all** observed
   properties, including the single-device `model_runtime` FAIL-set movement (§2, RC1).
   It entered as opt-in in `5498b8c` (2026-12-03) and **its gate flipped to default-ON in
   `91dcf5c` — the wave-2 baseline itself** (`fp8_dense_prefill()` returns true unless explicitly
   `=0`, `model/prefill.cpp:114-120`; verified in the baseline tree with
   `git show 91dcf5c82e:native/src/arch/inkling/model/prefill.cpp`). So the earliest point proven
   bad by the report *is exactly* the commit that made the lottery default.
2. **A real L-20261203-02-class ordering hole: `cudaMemset` on the legacy stream, never settled,
   consumed by non-blocking streams on the second device** — `decoder.cpp:117` zeroes the device-1
   attention workspace counter `kv_.ws` with a bare `cudaMemset` under `BindDevice`, and
   `state.cpp:11-17` `zeros()` (used for every state buffer incl. the device-1 shards at
   `state.cpp:102-107`) does the same. The repo's own `DeviceBuffer::fill` documents why that is
   unsafe (`core/arena.cu:139-146`: "cudaMemset runs on the legacy default stream, which
   non-blocking streams do not wait for. Settle it so consumers on those streams never race the
   fill."). On device 0 the window happens to be *closed by accident* (later `fill()` calls
   settle the legacy stream before any `stream_` launch — §1.1); **on device 1 nothing ever
   settles it** (§2 RC2). This compounds the two-device gates and is a live landmine on the
   single-device path (any reorder of `Runtime::init` reopens it).
3. The same class smaller: per-instance cuBLASLt **BF16** heuristic re-queries
   (`gemm.cpp:76-89`, `kernels/draft/gemm.h` "plans cached per shape", per-`Bf16Gemm` object) —
   no timing, but a re-query under different memory pressure can in principle return a different
   list.

Everything else in the decode-step's read set is either written before first read in stream order,
or zeroed through a *settled* path (§1 table). No PDL contract violation was found (§3.6).

## 1. The enumeration: every device buffer a decode step reads, and its first-touch story

### 1.1 Allocations at generator construction (`model/runtime.cpp:138-177`, `model/state.cpp`,
`model/decoder.cpp:84-171`, `model/generator.cpp:66-118`)

| Buffer | alloc:zero site | zeroed? | first reader | ordered? | verdict |
|---|---|---|---|---|---|
| `st.k_ring/v_ring`, `st.k_full/v_full`, `conv_*` (dev 0) | `state.cpp:70-79` via `zeros()` = bare `cudaMemset` (`state.cpp:15`) | yes (legacy stream) | first prefill visit, on `stream_` (non-blocking) | **only by accident**: `loopcd_answer_.fill(0)` `runtime.cpp:141`, `attn_ws_.fill(0)` `decoder.cpp:91`, `pos_/token_.fill(0)` `runtime.cpp:145/147` each end in `cudaStreamSynchronize(nullptr)` (`arena.cu:144-147,160-165`) which drains the legacy stream *ahead of them in issue order* | correct today, contract invisible → RC2-latent |
| `st.ring_pos`, `ref_ring_pos` (−1 sentinel) | `state.cpp:72-73,83-84` (`zeros` + `cudaMemset 0xff`) | yes (legacy stream) | attn kernels read `kpos` **before their PDL wait** (`kernels/attn/attn.cu:37-39`) | same accidental settle chain; decode-side ordering argument (`attn.cu:33-44`) needs the writer *complete*, which the settle provides | same as above; an unsettled −1 memset is a real first-step kpos-garbage hazard (§2 RC2 mechanics) |
| `ref_*` conv/rings (LoopCD-Logits, dev 0) | `state.cpp:81-90` | yes (same pattern) | coda visits | same | same |
| `st.k_full_hi/v_full_hi`, `ref_*_hi` (**device 1**) | `state.cpp:102-107`, `zeros()` under `bind_to_current_thread()` | yes — **on device 1's legacy stream, never settled** | `Prefiller::full_attn_split` / `Decoder::full_attn_split` via `second_->stream`/`kv_.stream` (non-blocking) | **no** — no event/fence/device-sync ever touches device 1's legacy stream between the memset and those streams' first kernel | **RC2 live** (value-harm potential §2; per-row writes precede per-row reads, so it bites only through late-memset land-after-write) |
| `kv_.ws` — device-1 attn workspace (counter + split partials) | `decoder.cpp:117` bare `cudaMemset` under `BindDevice` | yes — **never settled on device 1** | first eager split visit: `attn::attn_decode` on `kv_.stream` (`decoder.cpp:860-890` region: `packet_h2d(); shard_attn()`), then every kStep child-graph replay | **no** | **RC2 live.** This is *semantically zero-required* (the M>1 "last head writes kpos" protocol and the split-partial combine read the counter/partials; `attn.cu:24,68` "counter in the workspace, reset by itself", `attn.h:44-46` "zeroed once at allocation") — a garbage counter is a *value* bug, first round, width>1 |
| `kv_.proj/conv/pos/out/weights` (dev 1) | `decoder.cpp:109-114` — **no memset at all** | no | see §1.3 | per-use H2D, same stream/graph | harmless (report candidate 1 refuted) |
| `attn_ws_` (dev 0, same counter protocol) | `decoder.cpp:91` `.fill(0)` | yes, settled | first visit, `stream_` | yes (fill's own sync) | safe |
| `segments_`, `full_segments_` | `decoder.cpp:92-94` `upload_ints` → `copy_from_host` | written fully | proj kernels | settled (`arena.cu:152-166`) | safe |
| `tables_` block-pointer tables | `decoder.cpp:177-184`, built on first use in the eager warm-up | written fully | mix kernels | settled per insert | safe (memoized per Decoder; no cross-instance aliasing) |
| `pos_`, `token_` | `runtime.cpp:144-147` `.fill(0)` | yes, settled | embed / chain kernels | later rewritten stream-ordered per step (`set_step_inputs_kernel`, `model_kernels.cu:59-64`; `chain_advance_kernel` `:66-91`) | safe |
| `undo_storage_[0..1]` | `runtime.cpp:151-158` — **no zeroing** | no | `chain_undo` (reads the record) | `chain_advance(position)` writes slot `position&1` before the step; `chain_undo(position)` runs before the next `chain_advance` reuses that parity (`generator.cpp:288-323`, `runtime.cpp:283-296`) | safe |
| `backup_storage_` (spec rollback slots) | `runtime.cpp:168-173` — **no zeroing** | no | `verify_rollback` | `verify_save` precedes rollback per round, both inside the switch graph for the *selected* width (`runtime.cpp:349-357`, `spec.cpp:127-141,294-297`) | safe; all-or-nothing on `commit >= m` early-out (`model_kernels.cu:146`) |
| `buffers_` (`make_buffers`, all widths) | `state.cpp:116-160` via `zeros()` — **after the last settling `fill()`** | yes (legacy stream, never settled) | `Runtime::capture(1)` warm-up decodes (`runtime.cpp:180-191 → 207+`) | **not settled** — but every buffer is *semantically* written before read in the first step (embed→B0; mix→part/hid; router→idx/wts; proj→xin/…; head→logits; taps/hist written before their rollback reads) | value-safe, contract-fragile (§2 RC2 note) |
| `chain_host_`, `record_`, `width_host_`, `forced_window_`, `hop_*`, `kv_.in/out_host/w_host`, `host_token_` | `MappedHostBuffer` — **zero-filled by the constructor** (`core/host_memory.h:52-56`) | yes (host-side) | host/device both | event-ordered (§1.4) | safe |
| `logits_`, `checkpoint_`, `chunk_tokens_`, `token_` (Generator), `taps_` | `generator.cpp:71-74,81` — `DeviceBuffer`, **no zeroing** | no | `logits_`: written by `pk::head_logits` on the final chunk before the anchor sample (`prefill.cpp:~719`), restored by `restore_checkpoint` before reuse; `checkpoint_`: written by `save_checkpoint` before any `restore_checkpoint` (`generator.cpp:505-527`), gated by `checkpoint_ids_` non-empty | stream-ordered | safe |
| `Prefiller` scratch (`B0_..moe_sum_, kpos_, bounds_, counts_, tiles_n_`) | `prefill.cpp:270` `for (auto& b : storage_) b.fill(0)` | yes, settled | first chunk | counts_/tiles_n_ additionally re-zeroed per visit (`prefill.cpp:~772` `cudaMemsetAsync(counts_,0,...,s)`); `kpos_` fully rewritten per chunk by `ring_gather_kernel` (`kernels/prefill/attention.cu:409-418`), padding = −1 | safe |
| DSpark drafter state (`res_, q_, base_, topk_ws_, L.k_ctx/v_ctx, ctx_pos, params_, f_rnn_, state_, prev_cand_, draft_logits_`) | `drafter.cpp:65-121`: `memsetAsync` **on `stream_`** + `kd::fill(−inf)` + ctor-end `reset(); cudaStreamSynchronize(stream_)` (`drafter.cpp:172-174`); `capture()` warm-up scratch is re-`reset()` after capture (`drafter.cpp:566-594`) | yes | draft/commit/advance graphs, all `stream_` | stream-ordered on the consuming stream — the correct pattern | safe |
| `Ablation` tensors | `weights.cpp:596-600` synchronous `cudaMemcpy` | fully written (zero-padded `[96,H]`, `[48,4]`) | mix | settled by construction | safe; `Ablation.none()` = all-zero rows → `w=0` ⇒ exact no-op, no NaN path |
| weights / mtp tensors | `weights.cpp` uploaders on the consuming streams + end `cudaStreamSynchronize(stream)` (`weights.cpp:~516-520`); `Drafter::load` ends synced (`drafter.cpp:245`) | fully written | first visit | yes | safe (synthetic test weights too: `test_runtime.cpp:84-186` — `Gen::up` = settled `copy_from_host`, final `cudaStreamSynchronize` line 183) |
| head-kernel statics `g_select/g_softmax/g_trunc` | `head.cu:346-351` module globals (`done`/`hist`/`mass` start zero; every pass resets what it uses: `head.cu:454,516,587,617,647`; `trunc_init_kernel` resets the rest per call `head.cu:526-533`) | — | argmax/sample | one entry-point set each, single stream, self-restoring | safe within the "one stream" contract |

### 1.2 Direct answer: what reads `kv_.pos` on the first step, and can a garbage position word
select a garbage KV row?

No. `kv_.pos` (`decoder.cpp:111,121`) has exactly one reader: the device-1 `attn::attn_decode`
launched by `Decoder::full_attn_split`'s `shard_attn` lambda (`a1.pos = kv_.pos`), and in **all
three capture modes** the 8-byte H2D `cudaMemcpyAsync(kv_.pos, pos_host, …, kv_.stream)`
(`packet_h2d`) is enqueued before it on the same stream / inside the same captured child graph
(`kHopChildren` captures `packet_h2d(); shard_attn(); rows_back();` together, kStep replays that
graph; the eager kNone path is `packet_h2d → loaded → shard_attn` in order). Its host source
`pos_host` (inside pinned `kv_.in`) is a D2H of `a0.pos = st_`-level `pos_`, stream-ordered behind
`chain_advance`/`set_step_inputs` via the `kv_.ready` event. The never-written 8 bytes are never
observed. The report's "exactly the constant-run signature from one garbage position word"
scenario cannot occur; an optional `fill(0xff)` is hygiene only (§4 FIX-B note).
**Report candidate 1: refuted.**

### 1.3 kpos rings, conv states, history/taps, ref state

Covered in the table: rings are gated by `kpos` with the −1 sentinel end-to-end
(`state.cpp:72-73`, `attn.cu` "used iff 0 <= kpos < p0"; prefill `ring_gather_kernel`), `b.hist_*`
(rollback inputs) are written by the same call's `proj_conv`/`moe_*` conv-hist stores before any
`verify_rollback` reads them (`decoder.cpp:~390,435`, `model_kernels.cu:143-171`), taps are written
by the mix `new_bf16`/`out_copy` at their visits before the drafter reads them (`decoder.cpp:305-309`,
`drafter.cpp` `commit(taps,…)`), and `ref_*` is zeroed + written by the prefill coda before the
decode coda reads it. No single-device plain-read hazard found.

### 1.4 `record_` / pinned publish ordering (report candidate 2)

`verify_publish_kernel` runs inside the accept graph (`spec.cpp:127-141`); `sample_from_probs`
into `record_dev->next` is enqueued after `accept_` and **before** `cudaEventRecord(done_)`
(`spec.cpp:293-297`); the host then `cudaEventSynchronize(done_)` and memcpy's
(`spec.cpp:301-304`). `drafter_.advance(P)` — launched between the event record and the sync —
*reads* `round.next_sampled` (`block.cu:204` via `draft.h:66`, `spec.cpp:88`) and never writes
record, `rt_.tokens()` or `width_`; the next round's `verify_select`/`verify_publish` overwrite of
`tokens()`/record happens only after this round's memcpy. Pinned `MappedHostBuffer` is zero-filled
at construction. **Ordering is sound; refuted as a defect** — and it cannot touch `model_runtime`
(no spec). One hygiene note for the spec.cpp owner: `done_` being recorded before `advance()`
starts means *event-timing* (`spec_trace`) excludes draft time by design, not a correctness issue.

## 2. Ranked root causes

**RC1 — per-instance, timing-selected cuBLASLt FP8 prefill GEMM algorithm
(`gemm.cpp:126-175`, default-ON `fp8_dense_prefill()` `prefill.cpp:114-120`, first hit at the
T=64 chunk of every prompt ≥ 64 tokens whose wproj/wo are FP8 rows).** Evidence, one line each:

- Winner = min of `cudaEventElapsedTime` over up to 16 heuristics × 3 reps
  (`gemm.cpp:153-170`) — wall-time, so clocks, PCIe/DRAM co-residents and launch alignment pick
  differently run-to-run; different FP8 algos ≠ bitwise-equal C (different tiling/split-k, FP32
  add order).
- Cache is per `Gemm` object (`gemm.cpp:23-26`, non-static) and the object is per `Prefiller` per
  generator → **every fresh generator re-runs the lottery** — exactly the observed "fresh
  generator per configuration, cross-instance equality moves" (`test_runtime.cpp:736` builds one
  generator per config; `test_runtime.cpp:555` builds one for the intra-instance block).
- Explains stability *within* an instance (cached; "a repeated request generates the same tokens"
  and the graph-vs-eager block all pass, §Failure surface of the defect report).
- Explains first-token stability: perturbation is a few ULPs of logits; the argmax of the prompt's
  last row keeps its margin, while the *following* greedy trajectory is chaotic (random-weight
  synthetic model, or real model on random token ids — both have repetition/cycle attractors) →
  streams fork at the first decoded position, matching §3.1's "only 165179 stable".
- Explains baseline redness: `91dcf5c` (wave-2 baseline) is the commit that flipped FP8-dense ON by
  default, and it is the earliest point proven bad. `5498b8c` is its parent's neighbour (opt-in;
  gates unset → BF16 path → stable), consistent with the report's finding that nothing earlier in
  the bisect range matters.
- Explains rig-dependence of the FAIL *set* (70-SM vs 36-SM heuristic lists differ — the code
  comment even notes algo[0] is often 2× slower on sm_120a, i.e. multiple algos are within noise
  of each other at these shapes) and cross-binary movement (different builds, same lottery).
- `[INFERENCE]` the long constant runs: RC1 gives *different trajectories*, not *stale rows*. The
  report's "index/ring-state hazard, not floating-point" reading (§3.2) is **not required**: a
  greedy walk from a different seed token in a random-weight model (or a real model fed random
  ids) lands in different attractors, including fixed-point runs. A 1-ULP knife-edge tie-break
  would look different (single flips scattered); that is what is *absent*.

**RC2 — settled-less `cudaMemset` fills consumed by non-blocking streams (`state.cpp:11-17,73,84`
`zeros()`/sentinels; `decoder.cpp:117` device-1 `kv_.ws`).** Evidence:

- `arena.cu:141-146` states the rule in its own words: bare `cudaMemset` rides the legacy stream
  and non-blocking streams do not wait for it — the reason `DeviceBuffer::fill` exists;
  `zeros()`/the two sentinel memsets bypass it. This is L-20261203-02 verbatim, third instance.
- Device 0: currently masked by the incidental `fill()`-sync chain (§1.1 row 1) — a *contract*
  violation with no observed effect **as long as no allocation order changes**; the width-1
  `make_buffers` memsets (`runtime.cpp:160`) are after the last sync but semantically redundant
  (§1.1) — so single-device `model_runtime` cannot be explained by RC2.
- Device 1: nothing settles `k_full_hi/v_full_hi/ref_*_hi` (`state.cpp:102-107`) or the
  **value-critical** `kv_.ws` counter (`decoder.cpp:117`); their consumers run on
  `second_->stream` / `kv_.stream` (`cudaStreamNonBlocking`, `core/device.cu` `DeviceContext`).
  If a memset lands late, it (a) zeroes device-1 cache rows after their prefill writes and before
  a decode read — a *silent stale-row re-read* (constant-run signature), or (b) leaves the M>1
  kpos-ordering counter garbage on the first verify rounds — the ring rows of accepted drafts
  keep wrong `kpos` → "re-reading the same position". Both fit §3.1's spec-arm movement and can
  compound RC1 on `model_ep_spec`. `[INFERENCE]` magnitude on the ep gates unmeasured.
- `model_residency`'s *deterministic* 133 MiB attribution failure (§3.4) is the sibling defect
  (L-20261201-01 class) — separate owner, not this canary's problem.

**RC3 — per-instance BF16 heuristic re-query (`gemm.cpp:76-89` `Gemm::run`,
`kernels/draft/gemm.{h,cpp}` `Bf16Gemm::plans_`).** Same instability *class* as RC1 without the
timing loop: the returned list can in principle depend on query-time context state. Lower rank
`[INFERENCE]`; the fix for RC1 makes it moot (shared static cache + pinned selection).

**RC4 — everything else in the decode read set: clean** (§1 table). Notably PDL: every kernel in
the single-device step chain that has readers-before-its-own-wait triggers *after* its own wait
(`mix.cu:149-150`, `gemv.cu:181-182,269-270`, `gates.cu:145-146`, `router.cu:79-80`,
`moe.cu:307-308`), which is precisely the induction the early `pos`/`kpos`/sub-p0 reads require
(`attn.cu:33-44`); the draft chain's trigger-first kernels are never predecessors of a read-before
wait kernel (`spec.cpp` verify graph root is the ordinary `verify_select`; graph edges re-serialize
normally). No violation found.

## 3. Why the canary is the load-bearing part

Every gate that "validated" this path compared **within one instance** (graph vs eager, checkpoint
restore, repeated request) or **between instances that happened to agree**; nothing ever asserted
*fresh-generator* or *fresh-process* equality, and the two gates that did (`model_ep_spec`, the
`model_runtime` ablation equalities) were skippable/unparsable and were never honestly run
(lesson L-20261204-07 third instance). The fix without a canary regrows the hole on the next
lazy/algo lottery; §4 FIX-C is therefore mandatory, §5 lists what it must prove.

## 4. Minimal fix design

**FIX-A — deterministic GEMM selection** (`kernels/prefill/gemm.cpp`; mechanical mirror in
`kernels/draft/gemm.{h,cpp}`):

1. Move `Gemm::Impl::algos` / `fp8_algos` (and `Bf16Gemm::plans_`' algorithm choice) into a
   **process-static, mutex-guarded cache keyed `(device, M, N, K, lda, ldb, ldc, out_kind)`** —
   the objects keep descriptors/workspace; selection becomes once-per-process-per-device.
   Removes cross-*instance* drift even if a re-query were nondeterministic.
2. Replace the timing loop (`gemm.cpp:147-170`) with a **deterministic default**: the first
   usable heuristic (`results[0]`), i.e. the library's own ranked choice, not a measurement.
   `run()` already does exactly this (requests 1 result) — the FP8 path becomes symmetric.
3. Keep the measured selection behind `OBLINFER_PREFILL_FP8_AUTOTUNE=1` (bench/serving only;
   never honoured in tests — the canary asserts the default path). If the autotune result must
   ever be a product default, follow up with a **checked-in per-shape algo table**
   (`CUBLASLT_ALGO_CONFIG_ID` + capability match against the heuristic list, fallback
   `results[0]`): deterministic *and* fast. (Out of this PR's scope; ~+0.5 d.)

Hunk sketch: `gemm.cpp:20-27` (Impl maps → file-scope `std::map<AlgoKey, cublasLtMatmulAlgo_t>`
+`std::mutex`, per-device submap), `:131-175` (`#if`-less env gate around the timing loop;
default `best = 0`), `draft/gemm.cpp plan(...)` (same static cache). No header/ABI changes;
`Gemm` stays move-deletable as today.

**FIX-B — settle every init fill on its own device, before any non-blocking consumer** (2 files):

- `state.cpp:11-17`: `zeros()` → allocate + `storage.back().fill(v)` (the fill settles the legacy
  stream on the *current* device — correct on both devices since `make_state` binds device 1 for
  the `_hi` block, `state.cpp:92-108` — honouring L-20261201-01);
  `state.cpp:73,84` sentinels → `storage.back().fill(0xff)` (and drop the redundant `zeros()`
  0-memset before them).
- `decoder.cpp:117`: `CUDA_CHECK(cudaMemset(kv_hi_.buffers[4].p, 0, …))` →
  `kv_hi_.buffers[4].fill(0)` (inside the existing `BindDevice` scope).
- Optional hygiene (not load-bearing, §1.2): `decoder.cpp:111` `kv_hi_.buffers.emplace_back(
  sizeof(std::int64_t))` — add `.fill(0)` **or** a comment "`packet_h2d` writes before
  `shard_attn` reads on `kv_.stream`; never observed uninitialized" so nobody re-litigates it.
- Cost: a handful of host syncs at construction (µs-ms, off the token path), zero numerics change.

**FIX-C — the determinism canary (test-only, two additions):**

1. *In-process, cross-instance* — `native/tests/model/test_runtime.cpp`: new
   `run_fresh_instances()` beside `run_ablation_layouts()`: build **two** generators
   (`synthetic_weights` twice, same fixed `Rng(9)/Rng(5)` seeds — the same weights and prompt,
   `max_ctx 2048`, one arm `kv_fp8=false`, one `true`), greedy 32 tokens each →
   `report(a == b, "two fresh generators on the same weights emit the same ids")`; third generator
   equal too (kills "first-instance-warm" bias). ~+40 s.
2. *Cross-process* — new `native/tests/model/test_process_determinism.cpp` registered as
   `model_determinism` (no env pin; `skip_without_gpu` exit 77 only): parent mode re-executes
   `<argv[0]> --child` twice via `popen`, child builds one fresh synthetic generator, generates the
   fixed 100×32 greedy stream and prints `IDS <sha256>`; parent PASSes iff hashes are equal and
   child exit 0. This is the *exact* defect assertion (fresh processes agree), self-contained,
   ~2× one `tokens()` call ≈ <60 s, and immune to the skip-masking shape because it fails in the
   default `ctest` run. CMake: one `oblinfer_add_test(model_determinism …)` line.
3. *Gate hardening* — `model_ep_spec`: once the plain arm is deterministic, add
   plain-vs-plain equality of **two fresh plain generators** inside the test (the report's
   mitigation 3), so the ids line can never again be un-falsifiable.

**FIX-D — provenance comment** in `gemm.cpp`/`prefill.cpp`: prefill GEMM algos are a
*determinism surface*, gates run with the default selection only. Docs in the fix PR commit
message; no separate file.

Explicitly **not** in this PR: the `model_residency` allocation-accounting defect (§3.4 of the
defect report — deterministic, different owner), test-config one-liners (already landed in
`9dfef64`), the lookup policy (PR-5, `spec.cpp` is Pr5LookupAdapt's), LoopCD ref-path changes.
My file set — `gemm.cpp`, `draft/gemm.{h,cpp}`, `state.cpp`, `decoder.cpp`,
`test_runtime.cpp`, new `test_process_determinism.cpp`, its `CMakeLists.txt`, this plan doc — is
disjoint from Pr2 (`kernels/prefill/attention.cu`) and Pr5 (`model/spec.cpp`).

## 5. Confirmation plan for the fix PR (what must run, in order)

1. 36-SM pair: `ctest -R "model_determinism|model_runtime"` ×3 fresh invocations — expect
   deterministic PASS/FAIL and the FAIL set to freeze; `model_runtime` must go 79/79 or every
   remaining failure must be an odd-one-out that initcheck (below) can name.
2. `compute-sanitizer --tool initcheck ./model_runtime` and `--tool memcheck` (the defect report's
   unfinished step) — expected **clean**; any hit there re-opens §1's table with a named buffer.
3. `OBLINFER_RESIDENCY_TEST=1 ctest -R model_ep_spec` ×3 per-run-flock on the 70-SM pair — plain
   arm must now be byte-stable across processes (`diff` of the three `IDS` md5s); spec-vs-plain
   equality line re-scored; the `rounds+accepted+1 == tokens` invariant (fixed by `9dfef64`) holds.
4. Same-binary two-process control on the 36-SM pair (`rt_ph1/rt_ph2`-style) — the exact control
   that exposed the defect.
5. Perf cost of `results[0]`: timed `prefill 64-chunk` pp on both rigs, autotune off vs
   `OBLINFER_PREFILL_FP8_AUTOTUNE=1`; if regression > ~10% pp250k, the pinned-algo-table follow-up
   gets prioritized (and the numbers recorded in PROGRESS).
6. Re-runs of every gate whose receipt quotes ids (next section), both rigs.

## 6. Blast radius — which existing claims are suspect

Suspect until re-validated (inkling, at `>= 91dcf5c`, FP8-dense default, **cross-generator or
cross-process** comparisons):

- `model_ep_spec` receipts: all four §3.1 run rows, the `1 of 16` / `3 of 16` position-equality
  numbers, `spec_rounds/spec_accepted` spreads (`13/2 vs 14/1`), the "positions equal to plain"
  baseline — measured across instances; the *conclusion* (never green) stands, the *numbers* don't.
- Any PROGRESS/bench line quoting inkling **ids or streams across separate processes/generators**
  — the "64/64 serving profile" anchors, `spec_drafter`/`spec_forced` acceptance rows,
  serve-smoke reuse-id equalities measured between a boot's two requests only if those used
  distinct generators; `model_path` / `model_parity_generate` / `spec_depth` ids lines **if** they
  compare across instances (their in-process parts stay valid).
- The lookup report's `OBLINFER_LOOKUP=2` acceptance histograms: throughput rows fine; per-run
  ids/acceptance *values* were drawn from the lottery (its "identical DSpark acceptance" claim is
  an agreement *within* runs).

Still valid (single-instance, same cached algorithm ⇒ bitwise stable, RC1-neutral):

- `model_runtime`'s graph-vs-eager, width-m-vs-consecutive-width-1, taps/logits finiteness,
  "a repeated request … same tokens", "restores its checkpoint … same tokens", "after a failed
  request … same tokens" (`run_generator`'s one-instance block); qwen35moe/qwen38 anchors (their
  prefill does not use this Gemm); prefill_rows/prefill_moe oracle comparisons; PPL/KL/top-k
  *statistical* receipts (means stand; their run-to-run spread was underestimated).
- The first-token stability itself (§3.2 table row 1) — consistent with RC1, keeps standing.

Cross-rig caveat unchanged: ids legitimately differ between the two rigs (CS cluster-size probe
`attn.cu:1284-1299`, toolchain codegen); gates and canaries are per-rig, never cross-rig constants.
After FIX-A+C, "greedy reproducibility" becomes a tested product property *within a rig*.

## 7. Effort estimate (fix PR)

- FIX-A: ~60–80 LOC across `gemm.cpp` + `draft/gemm.{h,cpp}` — half a day including build.
- FIX-B: ~10–15 LOC (`state.cpp`, `decoder.cpp`) — minutes, plus a build.
- FIX-C: `test_runtime.cpp` +~30 LOC, new `test_process_determinism.cpp` ~120 LOC + CMake 1–2
  lines — half a day.
- §5 validation incl. GPU queue: ~1 wall-clock day (both rigs, per-run flock).
- Total: **~1–2 days**; no interface changes, no numerics changes except the (intended)
  deterministic prefill bit pattern, and a measurable pp-throughput cost until the pinned-table
  follow-up lands.
