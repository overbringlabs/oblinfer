# HEAD `model_ep_spec` red + non-reproducible greedy ids — root-cause report

Investigated 2026-12-04 on `main`; the defect was reported against `db42955a6b`. Mid-investigation the
PR-5 work landed as `51e141c` (`perf(inkling): adaptive lookup drafter + width promotion
(OBLINFER_LOOKUP=2 opt-in-only)`), which is exactly the working-tree delta this report's "tree C" was
built from — so all findings below apply to current HEAD unchanged.
Read-mostly: **no engine code was changed.** Rigs are named by shape only:
**70-SM pair** (2x RTX 5070 Ti, PCIe 5.0 x8/x8) and **36-SM pair** (2x RTX 5060 Ti, PCIe 4.0 x8+x4).

## Verdict

**Neither reported symptom is a regression from `91dcf5c82e..HEAD`.** Measured, not argued:

1. `model_ep_spec` produces **different token ids on every fresh process at `db42955a6b` and also at the
   wave-2 baseline `91dcf5c82e`**, on the same rig, same checkpoint, same back-to-back protocol. Four
   runs of the HEAD binary gave four distinct results (`1 of 16`, `1 of 16`, `1 of 16`, `3 of 16`). The
   non-determinism predates the entire suspect range, so **there is no first-bad-commit in that range**
   and the earliest point proven bad is the baseline itself, `91dcf5c82e`.
2. The gate has **never been green**. Its only two recorded results anywhere in the ledger are red
   (see "The gate was never actually run").
3. The `spec_forced` OOM is not a regression either: `spec_forced` and `model_reuse` leave
   `RuntimeOptions::second_gpu` at its default (`-1`) and load the whole model on **one** card, and
   `Inkling-2-Mini` does not fit a 16 GB card. They OOM at the same byte count on a **fully idle** rig.

Four separate things were reported as one. Inventory, with owner per line:

| # | defect | deterministic? | class | owner |
|---|---|---|---|---|
| 1 | greedy decode ids differ between processes (§3.1, §3.2) and the `model_runtime` FAIL set moves with **one binary, one rig, two runs** (§Failure surface) | no | **engine** | inkling engine |
| 2 | `model_residency` "primary device lost its own allocations (12616 of 12483 MiB)" (§3.4) | **yes**, byte-identical | **engine** | inkling engine |
| 3 | `test_ep_spec.cpp:106` invariant is unsatisfiable (`rounds + accepted == tokens - 1`, always) | yes | **test bug** | inkling gate |
| 4 | `test_forced.cpp` / `test_reuse.cpp` set no `second_gpu`; `test_ep_spec.cpp:54` pins the primary to device 0, which is the desktop card on the 36-SM pair | yes | **test config** | inkling gate |

Plus one process finding: the gate everyone believed was green **was skipped** — nothing in the repo
sets `OBLINFER_RESIDENCY_TEST`, so `ctest` reports `Skipped` (exit 77) in 0.12 s.

## Reproduction

Trees built for this (detached worktrees, only the test target, `120a`, tests ON, apps OFF):

| tree | commit | built where | proof it is that commit |
|---|---|---|---|
| A | `db42955a6b` | clean worktree, both rigs | `OBLINFER_RESIDENCY_TEST` in `.text`, `OBLINFER_TEST_MODEL_DIR` baked |
| B | `91dcf5c82e` | clean worktree, both rigs | `INGINE_RESIDENCY_TEST` in `.text` (pre-rebrand brand) |
| C | `fda9e05` + the then-dirty `native/src/arch/inkling/model/spec.cpp` (= committed as `51e141c`) | reused `native/build-inkling`, binaries snapshotted to `/tmp/ep-repro/bin` | mtime 09:34 |

C's PR-5 delta is provably inert for these runs: `OBLINFER_LOOKUP` unset → `lookup_mode == 0` →
`lookup_on == false` → the whole lookup block is skipped, identical to `db42955`'s `env[0] == '1'` parse.
All three binaries are distinct (md5 `9ba6e03a`, `4b190b94`, `a507fc91`).

### 3.1 Non-deterministic greedy ids — 70-SM pair, idle cards (15933 MiB free on both)

`OBLINFER_RESIDENCY_TEST=1 model_ep_spec`, three fresh processes, per-run `flock` (tree A):

```
run 1  spec:  165179 149860 149862 196993 68014 149860 220 220 65281 6 82 149859 196993 198 149860 220
         plain: 165179 149859 197001 197001 197001 197001 197001 197001 ... 197001
run 2  spec:  165179 196993 150220 198716 145954 197002 198 12 165179 196993 150220 198716 145954 197002 198 200008
         plain: 165179 197002 68014 220 196993 198 220 196993 60 68014 220 196993 60 198 60 68014
run 3  spec:  165179 220 17 151635 155413 68798 150231 196977 155413 68798 150231 149859 150133 220 151807 862
         plain: 165179 68014 2 154675 153890 149859 220 148983 68014 2 154675 153890 153890 ... 153890
```

Full-output md5s differ (`f4ca758b`, `7f7bd86e`, `71f33be9`). **The `plain` arm — a single-device-width
greedy decode with temperature 0 — differs in 15 of 16 positions across processes.** Only the first
emitted token (`165179`, the prompt's argmax, produced by the prefill) is stable.

Same protocol on the wave-2 baseline (tree B) — also three fresh processes:

```
w2 run 1  spec: 165179 196993 149880 150110 8 196976 ...   plain: 165179 197002 92 59 77 1 11 196980 ...
w2 run 2  spec: 165179 196993 196976 196993 68014 200008 ...  plain: 165179 181081 220 77512 149859 ...
w2 run 3  spec: 165179 150835 59 150166 150046 909 ...      plain: 165179 198 149860 220 197001 197001 ...
```

Three more distinct md5s (`6cf0e014`, `b4d6365c`, `cb88817d`). **Identical defect class, identical
magnitude, at the commit the pipeline believes was green.** `91dcf5c82e` is therefore *known-bad* for
this gate, and the regression hypothesis is dead.

`positions equal to plain decode: 1 of 16` at both commits is a *consequence*: when both arms
non-deterministically diverge from their own first token, the two streams cannot agree.

### 3.2 What is stable and what is not

A fourth run of the same tree-A binary (cards idle, same lock) differs from runs 1-3 again —
`spec: 14 rounds, 1 accepted`, `positions equal to plain decode: 3 of 16`,
`plain: 165179 198 149860 220 196993 198 149860 220 196993 ...` (md5 `392d30fb`, distinct):

| quantity | across fresh processes |
|---|---|
| first emitted token (`165179`, the prompt argmax from the prefill) | stable, 4/4 |
| `spec.spec_rounds` / `spec.spec_accepted` | **not invariant**: 13/2, 13/2, 13/2, then 14/1 |
| `rounds + accepted + 1 == tokens emitted` | stable, 4/4 (see the assertion defect below) |
| token ids after the first | different in every run |
| `spec_out.size()` = `plain_out.size()` = 16 | stable (that assertion passes) |
| the assertion set of `model_runtime` | stable within a rig, **different between the two rigs** |

Note what the plain arms actually look like: run 1 `... 197001 197001 197001 ...` (fourteen identical
ids), run 3 `... 153890 153890 153890 153890`, run 4 a clean `198 149860 220 196993` cycle. Long
constant runs and short repeating cycles are not what tie-breaking noise looks like — that is the
signature of a decode step **re-reading the same row or the same position** more often than it
advances, i.e. an index/ring-state hazard, not a floating-point knife-edge. Combined with the first
token always being right, the corruption begins at the first *decoded* position.

Because the control values (`m`, `accepted`) move together with the payload in run 4, the
non-determinism is **upstream of the host record** — in the decode step's own values — not only in the
readback copy. See §Mechanism.

### 3.3 36-SM pair: the gate cannot run at all, and it is deterministic about it

Tree A, tree B and tree C, three runs each, cards idlest observed (13.7 GB free on device 0 /
15.9 GB on device 1): **9/9 runs abort identically** —

```
terminate called after throwing an instance of 'std::runtime_error'
  what():  cudaMalloc failed: cudaErrorMemoryAllocation: out of memory device=0 bytes=460933632
```

Zero variance. `native/tests/model/test_ep_spec.cpp:54` sets `o.second_gpu = 1` but never sets
`o.device`, so the whole-model primary lands on **device 0**, which on this rig is the desktop card
behind a PCIe switch at x4 sharing the card with the window manager (~13.7 GB free, measured
2570 MiB in use before the test starts). The primary shard needs more than that. `BUILD.md` already
mandates `--device 1 --second-gpu 0` on this rig for exactly this reason; the test has no such option.

**Consequence for the report this came from: the "three runs of the identical HEAD binary produced
different PLAIN ids on the 36-SM pair" observation cannot have come from this configuration on this
rig** — these runs never reach generation. The non-determinism is real (§3.1), but it was measured on
the 70-SM pair. Either way it reproduces; the attribution in the pipeline's notes should be corrected.

### 3.4 `model_residency`: a *deterministic* allocation-accounting defect on the same load path

Two fresh processes on the 70-SM pair, same binary, `OBLINFER_RESIDENCY_TEST=1` — **byte-identical
output** (both md5 `0a1d0dbb`):

```
FAIL the primary device lost its own allocations (12616 of 12483 MiB)
FAIL expert residency across two devices
```

This is a different defect from §3.1 and it is worth separating because it is *reproducible*: after the
residency load and its expected release, the primary device still holds **12,616 MiB where the test
expects 12,483 MiB** — 133 MiB of the primary's own allocations are attributed elsewhere (or not freed).
It also pins the size of the problem for §3.3: the primary shard alone is ~12.6 GB, and with two CUDA
contexts, graph pools and the KV/activation buffers on top, the residency gates need more of the
primary card than the 36-SM pair's desktop-shackled device 0 can give.

Deterministic on this gate, non-deterministic on `model_ep_spec`, both on the same two-device load —
so the trigger is in the **decode/spec loop that runs after the load**, not in the load itself. Same
defect family as **L-20261201-01** (current-device-is-state): a device-scoped quantity measured or
released against the wrong current device.

## Failure surface

| gate | 70-SM pair | 36-SM pair | needs env pin | cause class |
|---|---|---|---|---|
| `model_ep_spec` | RUNS, red, **non-deterministic ids** (4/4 runs differ) | **cannot load** (deterministic OOM, 9/9) | `OBLINFER_RESIDENCY_TEST=1` | engine defect + test pins the wrong primary + unsatisfiable assertion |
| `spec_forced` | **OOM** at `bytes=339738624` with 15933 MiB free on both cards | OOM at the same site | no | test sets no `second_gpu`; model > 16 GB/card |
| `model_reuse` | **OOM** at the same `bytes=339738624` | (not run) | no | same |
| `model_runtime` | red: 76 PASS / **3 FAIL** | red: **FAIL count moves 4 → 3 between two runs of one binary** | no | same non-determinism, cheapest reproducer |
| `model_residency` | red: **deterministic** "primary device lost its own allocations (12616 of 12483 MiB)", 2/2 runs byte-identical | **OOM** | `OBLINFER_RESIDENCY_TEST=1` | separate engine defect + wrong primary |

`model_runtime` is the important one: **synthetic weights, one device, `max_ctx 2048`, peak ~1.6 GB, no
env pin, ~3 min.** Its failing lines are all of the shape "an inert configuration must equal its
reference", and they live in `run_ablation_layouts()` (`native/tests/model/test_runtime.cpp:685-762`),
which builds **one fresh generator per configuration** (`:736`) and compares them.

Six runs across three binaries, one rig, per-run `flock` — which of the four equality assertions fails
**changes between processes of the same binary**:

| run | binary | rig | result | equality assertions that failed |
|---|---|---|---|---|
| `rt_head1` | `build-inkling` (tree C) | 36-SM pair | 75 PASS / 4 FAIL | zero-offsets, never-reached, det-always, det-never |
| `rt_head2` | same binary, fresh process | 36-SM pair | 75 / 4 | zero-offsets, never-reached, det-always, det-never |
| `rt_w21` | `91dcf5c82e` (tree B) | 36-SM pair | 75 / 4 | zero-offsets, never-reached, det-always, det-never |
| `rt_w22` | **same binary as `rt_w21`**, fresh process | 36-SM pair | **76 / 3** | never-reached, det-always, det-never |
| `rt_ph1` | `db42955a6b` (tree A) | 36-SM pair | **76 / 3** | zero-offsets, det-always, det-never |
| `rt_ph2` | **same binary as `rt_ph1`**, fresh process | 36-SM pair | **75 / 4** | zero-offsets, never-reached, det-always, det-never |
| (remote) | tree A | 70-SM pair | 76 / 3 | zero-offsets, det-always, det-never |

`rt_w21`→`rt_w22` (zero-offsets flipped to PASS) and `rt_ph1`→`rt_ph2` (never-reached flipped to FAIL)
are the controls that matter: **one binary, one rig, two processes, different outcome**, twice.
Every "must *differ*" assertion (`an ablation changes the greedy tokens`, `a gate at offset 0
differs from both`, `detectors at threshold 0 differ from both`) passes in every run; every "must be
*equal*" assertion fails in some runs and passes in others. Small, randomly-sized disagreement between
two generator instances is precisely that pattern.

So the non-determinism reproduces on a path with **no expert parallelism, no second device, no PCIe
wire, no full checkpoint and no env pin** — the cheapest possible reproducer for the owner, ~3 min:

```
ctest -R model_runtime          # repeat it; the FAIL list moves
```

and it removes the "the EP hop paths (`decoder.cpp expert_split_hop`, `prefill.cpp` hops) are the
suspects" framing: they are not required to trigger the defect.

## The gate was never actually run (why "wave-2 was green" is false)

- `ctest -R model_ep_spec` with the default env at HEAD:
  `56 - model_ep_spec (Skipped)` in 0.12 s — `SKIP_RETURN_CODE 77` is set by `oblinfer_add_test`
  (`native/tests/CMakeLists.txt:60`), so a skipped gate is *not a failure* in a battery summary.
- `native/tests/model/test_ep_spec.cpp:69` returns 77 unless `OBLINFER_RESIDENCY_TEST` is set.
- `plans/20261203_inkling-ludicrous.md` — the wave-2 plan — **does not contain the string
  `model_ep_spec` at all**. Its six receipt rows name `prefill_moe`, `prefill_rows`,
  `prefill_attention`, `kernels_moe`, `model_loopcd`, `test_prefill_quality`. "All 4 unit gates PASS on
  both hosts" is those four, not the EP spec gate.
- The only recorded `model_ep_spec` results anywhere in the ledger:
  - `PROGRESS.md:497` (2026-12-02) — "`model_ep_spec` FAIL 1/16 vs plain (remote-layers 19-23, not the
    64/64 serving profile)"; same text in `todo/20261202_inkling-ep-verify-switch.md:15`.
  - `plans/20261203_inkling-2-mini-handoff.md:105` — "`model_ep_spec` (whole-layer branch is currently
    1/16 vs plain — **known red**)".
  - `plans/20261204_vision-support.md:703` — fixing it listed under "Do NOT".
- `spec_forced` / `spec_drafter` / `model_reuse` have **zero receipts** in `PROGRESS.md`,
  `IN_FLIGHT.md`, `progress/` and `reviews/`. They were added 2026-11-21 (`966fca4`) and, on the
  evidence, never run to green on either 16 GB rig.

This is the mechanism of lesson **L-20261204-07** ("a correctness gate that only ever runs under an env
pin validates the pin, not the product"), third instance in this pack, and it is the reason the pipeline
believed the gate was green. `1 of 16` today equals `1 of 16` on 2026-12-02: nothing moved.

## Suspect audit (why each named commit is exonerated)

`e7833e5` (rebrand, ~463 files) was audited hunk-by-hunk, not by eye: the diff
`91dcf5c82e..e7833e5` restricted to `native/src/arch/inkling`, `native/src/core`, `native/tests`,
`native/include` was 933 hunks; each hunk's removed and added lines were compared after collapsing
whitespace and mapping `oblinfer`→`ingine`. 403 hunks differ only because the rename changes line
wrapping; re-comparing with whitespace removed leaves **26 hunks in inkling/core** whose text differs
after undoing the rename, and every one of them is an env-name or namespace change:

- `model/decoder.cpp:620` `INGINE_DEC_HOP_EXACT` → `OBLINFER_DEC_HOP_EXACT`
- `model/prefill.cpp` `INGINE_HOP_PARTS`, `_HOP_COMPACT`, `_HOP_RETURN`, `_PREFILL_FP8_DENSE`,
  `_PREFILL_NVFP4_MOE` → `OBLINFER_*`
- `model/spec.cpp` `INGINE_LOOKUP`, `INGINE_SPEC_TRACE` → `OBLINFER_*`
- `kernels/attn/attn.cu:1250` `INGINE_ATTN_CS` → `OBLINFER_ATTN_CS`
- `kernels/prefill/moe.cu:124` `INGINE_MOE_TILE_ROWS` → `OBLINFER_MOE_TILE_ROWS`
- `kernels/common/l2.cuh` `INGINE_L2_HINTS` → `OBLINFER_L2_HINTS` (see below)

No changed literal, no reordered condition, no flipped comparison. The only surviving `INGINE_`
token in the whole of `native/` is inside the frozen golden `tests/golden/text/tokenizer.json` (a text
fixture), and the only `ingine` hits in inkling sources are plan filenames in comments.

**`OBLINFER_L2_HINTS` was the strongest rename hypothesis and it is refuted twice over.** `l2.cuh:29`
gates kernel codegen — with hints on, `ld.global.nc.L1::no_allocate.L2::cache_hint`,
`createpolicy.fractional.*` and `discard.global.L2` are emitted; with them off, plain accesses are:

```c
#ifndef OBLINFER_L2_HINTS
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4)
#define OBLINFER_L2_HINTS 1
#else
#define OBLINFER_L2_HINTS 0
#endif
#endif
```

(a) Nothing in the repository ever passed `-DINGINE_L2_HINTS` / `-DOBLINFER_L2_HINTS` (only `l2.cuh`
mentions the name), so the rename could not orphan a build flag. (b) `discard_line()` — the one
hint-gated construct that could genuinely corrupt data — has **no call sites** in `native/src`. The
macro is still worth noting for a different reason, see "Cross-rig caveat".

Other suspects:

- `db42955a6b` — **comment-only** in `kernels/prefill/prefill.h:162-166` (the `moe_tile_rows` doc block);
  `moe.cu` untouched, default stays 64. Cannot change behaviour.
- `40da3e1` — `include/oblinfer/generator.h` adds `ImageSpec`, `ImageResizeMode`,
  `PromptImage::grid_rows/cols` (defaulted 0) and `virtual Generator::image_spec()`. Purely additive;
  `test_ep_spec.cpp` calls the `std::span<const int32_t>` overload with no images. Its own message says
  "inkling paths unchanged".
- `8850f5a` — does touch inkling, but every hunk is inside `if (options.vision)` or the `VisionEncoder`
  (`model/generator.cpp:88-107`, `model/vision.cpp`, `model/vision.h`, plus a `Runtime::device()`
  accessor). The residency test never sets `options.vision`. Inert here.
- `34da8d9` — binary rename; touches no inkling source (`native/src/arch/inkling/**` absent from its
  file list; only `tests/model/CMakeLists.txt` target-name plumbing).
- `ab11339` — adds `tests/vision/test_qwen3vl_*` only; no engine change.
- `13c6c36` — in range for `native/tests`, but its only inkling/core/test-relevant file is
  `tests/kernels/test_qwen38_gdn_chunk_bits.cpp`.

## Mechanism (candidates, ranked; not proven)

The defect is in **plain greedy decode**, not in the speculative loop: `model_runtime`'s failing block
calls `gen->generate(prompt, 32, greedy, ...)` on a **plain** generator (`o.spec` unset, one device,
synthetic weights, `max_ctx 2048`), and it is the *cross-instance* comparisons of that plain decode that
move between processes. Two properties pin the shape:

- **Within one generator, repeat is stable.** `model_runtime`'s own
  "a repeated request generates the same tokens (greedy)" and "the same prompt again restores its
  checkpoint and generates the same tokens" PASS in every run — but `run_generator()` builds **one**
  generator (`test_runtime.cpp:555`) and reuses it, so those assertions only prove intra-instance
  stability.
- **Across generator instances, the result moves.** `run_ablation_layouts()` builds a fresh generator
  per configuration (`:736`) and the equality assertions between them flip pass/fail run to run.

Together: something initialized **per generator construction** feeds the logits and is not deterministic
across instances. That is the classic signature of a device buffer **read before it is written**, whose
content is whatever the allocator handed back — which is why it is stable inside a process's allocator
layout and moves between processes and between builds.

Places to look first, in order:

1. **Uninitialized per-instance decode state.** `Decoder`'s KV workspace block allocates six buffers
   (`native/src/arch/inkling/model/decoder.cpp:109-118`) and zeroes **one** of them:

   ```cpp
   kv_hi_.buffers.emplace_back(kVkProj);            // -> kv_.proj
   kv_hi_.buffers.emplace_back(kVkConv);            // -> kv_.conv
   kv_hi_.buffers.emplace_back(sizeof(std::int64_t));  // -> kv_.pos   <-- never initialized here
   kv_hi_.buffers.emplace_back(kVkOut);             // -> kv_.out
   kv_hi_.buffers.emplace_back(kv_.ws_bytes);       // -> kv_.ws
   ...
   CUDA_CHECK(cudaMemset(kv_hi_.buffers[4].p, 0, kv_.ws_bytes));  // counters: the kernel resets its own
   ```

   The zeroing line's own comment states the contract — some buffers are correct only because a kernel
   wrote them first. `kv_.pos` (the packed position, an `int64`) has no memset, and a stale or recycled
   value there produces exactly the observed symptom: a decode that keeps landing on the same id because
   it keeps asking for the same position. Start the audit at every read of `kv_.pos` / `kv_.conv` /
   `kv_.weights` that can be reached before their first write, and at the **first visit** in particular
   (`165179`, the prefill argmax, is stable in 4/4 runs; the corruption begins at the first decoded
   position).
2. **The emitted ids of the speculative loop** (`spec.cpp:149` `record_.data()`,
   `:302` `cudaEventSynchronize(done_)`, `:303-304` `std::memcpy` of the `MappedHostBuffer`
   `VerifyRecord`, `:332-333` `out.assign(r.drafts, …); out.push_back(r.next)`). The loop's **next**
   draft is deliberately enqueued to "run while the host emits" (`spec.cpp:200-201`), so if the draft
   or accept graph touches `record_` or a buffer aliasing it, the host read races the next round. This
   is the same class as **L-20261203-02** (lazy-view-copy stream race). It cannot explain
   `model_runtime`, but it may compound `model_ep_spec`.
3. **Device attribution**, given §3.4's deterministic "the primary device lost its own allocations
   (12616 of 12483 MiB)": an allocation or free attributed to the wrong current device
   (**L-20261201-01**) is consistent with both the residency failure and a load whose buffers differ
   between processes.

What the token streams themselves say: run 1 emitted fourteen copies of `197001`, run 3 fourteen copies
of `153890`, run 4 a clean `198 149860 220 196993` cycle. Constant runs and short cycles are not
tie-breaking noise — a greedy argmax that keeps landing on the same id is reading a **stale or
never-written logit row**, not a slightly perturbed one.

Ruled out, with evidence:

- **The EP hop / wire** (`decoder.cpp:620 expert_split_hop`, `prefill.cpp` hops, the pinned bounce
  buffers): `model_runtime` never opens a second device (`second_gpu` default `-1`) and still fails.
- **L2 hints / ptxas 13.4 boundary**: the 70-SM pair builds with CUDA 13.3 → `OBLINFER_L2_HINTS == 0`
  → hints compiled out, and §3.1's non-determinism reproduces there anyway.
- **`discard.global.L2`**: no call sites.
- **The PR-5 `OBLINFER_LOOKUP` change**: inert with the env unset (§Reproduction).
- **Prefix/reuse state across the two arms**: the test builds two *separate* generators in two separate
  scopes (`test_ep_spec.cpp:79-90`), so the divergence is not cross-talk between the arms; each arm
  alone disagrees with its own previous process.

## Second, independent defect: an unsatisfiable assertion

`test_ep_spec.cpp:106` requires `spec.spec_rounds + spec.spec_accepted >= tokens` (16). Every observed
run of every tree reports **exactly 15** while `spec_out.size() == 16` passes in the same run — and the
split varies while the sum never does: `13 + 2` (tree A runs 1-3), `14 + 1` (tree A run 4),
`12 + 3` (tree B), `9 + 6` (the PR-5 report).

That is structural, and exact. In `SpecLoop::generate` the emit/consume block sits at the **top** of the
loop and `++rounds` / `accepted += acc` at the **bottom** (`spec.cpp:206-218` vs `spec.cpp:330-331`), and
`out` is seeded with the anchor itself (`std::vector<std::int32_t> out{token};`, `spec.cpp:154`). So the
round whose tokens reach the budget exits through `break` **before** being counted, and the token total is

```
emitted = 1 (the seed anchor) + sum_{counted rounds}(acc_i + 1) = 1 + accepted + rounds
```

i.e. **`rounds + accepted == tokens - 1`, always.** Observed: 13+2 = 15, 12+3 = 15, 9+6 = 15 with
`tokens = 16` — the identity holds to the token in all four runs, on three different binaries and two
rigs. `rounds + accepted >= tokens` is therefore unsatisfiable for any budget-sized greedy run: it can
only pass if a stop token truncates a round mid-`out`.

`FAIL the speculative loop ran its rounds on the two-device verify step` is a **test bug**, not an
engine signal, and it will keep failing after the non-determinism is fixed. The invariant should read
`rounds + accepted + 1 >= tokens` (or count the breaking round).

## Severity

**Blocks the pipeline as designed.** `plans/20261204_inkling-ludicrous3.md` names `ctest -R
model_ep_spec` as an exit check at lines 598, 636, 769, 784 and 808 (PR-1/2/4/5 arms), and
`spec_forced` at 596/783. With the current tests:

- `model_ep_spec` is **undecidable** — non-reproducible by construction, since the reference arm
  (`plain`) moves every run, so no change can ever be shown to fix or break it.
- On the 36-SM pair it is **unrunnable** — 9/9 deterministic OOMs.
- `spec_forced` / `model_reuse` are **unrunnable on both rigs** — single-device load of a model that
  does not fit one 16 GB card.
- The non-determinism itself is a **product defect, not a test defect**: a temperature-0 decode that
  cannot reproduce its own token stream between processes makes every ids gate in the pack
  (`model_parity_generate`, `model_path`, `spec_depth`, the DSpark acceptance rows) unfalsifiable, and
  it invalidates the "ids bitwise" claims that several landed commits were gated on until re-run.

Recommended owner: **inkling engine owner** (pack `native/src/arch/inkling/**`, files
`model/spec.{h,cpp}`, `model/decoder.cpp`) for the record/publish ordering; **inkling gate owner**
for the two test-configuration fixes, which are one-liners and unblock the pipeline immediately.

## Mitigation options

1. **Fix the two test configurations first (cheap, unblocks the gates, no engine risk).**
   - `test_forced.cpp` and `test_reuse.cpp`: set `o.second_gpu` (and on the 36-SM pair `o.device = 1`,
     `o.second_gpu = 0`) — they cannot run single-device on 16 GB cards.
   - `test_ep_spec.cpp:54` `options()`: same device choice, or the gate is 36-SM-rig-only-fail.
   - `test_ep_spec.cpp:106`: correct the off-by-one in the round/accept invariant.
2. **Stop gating on an undecidable check.** Until the non-determinism is fixed, `model_ep_spec`'s
   token-match line is noise: it fails whatever the code does. Land it as a 🟡 TODO row with this
   report, and let the pipeline gate on the *deterministic* parts (`spec_out.size()`,
   rounds>0 after the off-by-one fix, and `model_runtime`'s PASS/FAIL counts as a canary).
3. **Determinism guard in the gate itself.** `model_runtime` already contains "the same prompt again
   restores its checkpoint and generates the same tokens" and it PASSES — but only *within* one
   generator. Add the missing assertion: **two fresh generators on the same weights must emit the same
   ids.** That converts the current silent, occasionally-failing equality checks into one unambiguous
   red line, and it runs in ~3 min on synthetic weights with no env pin.
4. **Pin the env, not the hope.** If the residency gates must stay in the battery, set
   `OBLINFER_RESIDENCY_TEST=1` in `native/tests/model/CMakeLists.txt` via
   `set_tests_properties(... ENVIRONMENT ...)` — today nothing in the repo sets it, so the gate is
   silently skipped in every default `ctest` run. Skipping must be visible, not green.
5. **Not recommended:** reverting `e7833e5`. The audit above shows it changed no behaviour in inkling;
   reverting would lose the rebrand and change nothing about this defect.

## Cross-rig caveat for whoever continues

The two rigs do not build the same kernels. `l2.cuh:29` enables L2 eviction hints iff
`__CUDACC_VER_MINOR__ >= 4`; the 70-SM pair has CUDA **13.3.73** (hints compiled **out**), the 36-SM
pair has **13.5.37** (hints compiled **in**). `BUILD.md`'s nvcc search order prefers a
`../.cuda-toolkit` that does not exist on either box, and in a non-login shell the search misses
entirely — every build here had to pass `-DCMAKE_CUDA_COMPILER` explicitly. Any A/B that compares an
ids or margin figure across the two rigs is comparing two different codegen paths; keep such
comparisons within a rig. (This is also why the `model_runtime` FAIL *set* differs between rigs while
staying stable within one.)

Also configure-time, not commit-time: `OBLINFER_MODEL_DIR` is baked into each test binary from the
**environment at configure time** (`native/tests/CMakeLists.txt:13-22`), and the `-DOBLINFER_XTEST_MODEL_DIR`
the comment advertises is a dead rename artefact that nothing reads — a tree configured without the env
silently points at the repo's `models/Inkling-2-Mini` (jinja + tokenizer only, no weights), so every
model gate **skips** instead of failing. Verified on a fresh tree: cache said
`OBLINFER_TEST_MODEL_DIR=<repo>/models/Inkling-2-Mini` until the env was exported. Same gate-masking
shape as above.

## Sanitizer

**Not completed — deliberately stopped.** `compute-sanitizer --tool initcheck` on `model_runtime` (the
only failing gate small enough to sanitize: 1.6 GB, no checkpoint) was started at 10:41 and killed at
10:47 after ~6 min without producing output: under initcheck the run costs many times its ~3 min, and it
holds the single GPU lock that the *decisive* experiment needed — the same-binary / fresh-process repeat
of `model_runtime`, which is what converted "the rigs disagree" into "one binary, two processes,
different result" (§Failure surface). Serializing the cheaper, higher-information experiment first was
the right trade. The owner should run, in order:

```
compute-sanitizer --tool initcheck  ./model_runtime   # reads of never-written device memory
compute-sanitizer --tool memcheck   ./model_runtime   # invalid accesses
compute-sanitizer --tool racecheck  ./model_runtime   # (no shared-memory races expected; cheap to exclude)
```

on the 36-SM pair, where `model_runtime` fits alongside the desktop. `initcheck` is the one that should
name the buffer directly if §Mechanism candidate 1 is right.

## Reproduction artifacts

Local (36-SM pair): `/tmp/ep-repro/{head,wave2,pristine}_{1,2,3}.log` (9/9 identical OOM),
`/tmp/ep-repro/rt_{head1,head2,w21,w22,ph1}.log` (the same-binary determinism control),
`/tmp/ep-repro/bin/` (three `model_ep_spec` + three `model_runtime` binaries, md5-distinct),
detached worktrees `/home/tisaak/github/oblinfer-bisect-{wave2,head}` (**removed** after the runs:
`git worktree remove --force`; every number quoted here was taken from them while they existed).
70-SM pair: `/tmp/inkspec/ep_{1,2,3,4}.log` (four distinct md5s), `/tmp/inkspec/w2_{1,2,3}.log`
(three distinct md5s), `/tmp/inkspec/runtime.log`, `/tmp/inkspec/res_{1,2}.log` (identical md5),
trees `/home/tisaak/work/ob-inkspec` (`db42955a6b`) and `/home/tisaak/work/ob-inkwave2`
(`91dcf5c82e`) — both plain `git worktree` exports, no engine edits.
GPU discipline: every run took a per-run `flock` (locally `/tmp/tisaak-gpu-investigate.lock`, on the
70-SM pair its existing `/tmp/gpu-run.sh` wrapper), loop outside the lock, cards released between
runs, nothing foreign killed.
