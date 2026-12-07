---
id: P-20261207-04
date: 2026-12-07
status: open — awaiting the operator's funding call and the two open questions in §7
areas: [nemotron_h, serving, gpu, attention, moe, spec]
question: How do we get pp AND tg at 258048 past llama.cpp instead of behind it, given that the
  depth wall is attention and the shallow wall is launch/host overhead rather than bandwidth?
---

# Ludicrous at depth: B and C

## 0. What this implements

The two scopes named on 2026-12-07, "B" and "C" of the depth conversation, ordered by the ranking in
**R-20261207-03 §7**. A (the tiled attention) is not separable from B in practice — it is B1-B3 here —
so this plan also carries it.

Ground: **R-20261207-03** (`reviews/20261207_nemotron_h-depth-anatomy.md`). Every number below that
is marked [M] is measured there; [D] is derived and the derivation is shown. This plan supersedes the
ordering in P-20261204-02 §4, not its contents.

## 1. The two walls, in one paragraph each

**Depth (pp and tg both).** The prefill and decode attention kernels are the same naive structure:
one block, one query, the KV loop serial with a `__syncthreads()` per position, no K/V staging, no
query tiling, no split-K. Decode grows at a measured **1.89 us per context position**, which puts
258048 at **~2 tok/s** against llama.cpp's **48** [M/D]. Prefill attention at n=1000 costs 20.0 ms a
layer against a 4.6 ms traffic floor [M] and needs 2000x less traffic if tiled [D]. Nothing else in
the model depends on context, so this is the entire depth problem.

**Shallow context.** A decode token is **~850 kernel launches**, 23 host `cudaStreamSynchronize`
calls in `moe_step` to read routed ids, and one 993 KB logits D2H plus a full sync in `step()` [M].
At 1024 ctx that is ~5 ms of a 12.1 ms token with only ~7 ms of kernel time, against a weight floor
of 0.59 ms [M/D]. It is a launch-latency problem, not a bandwidth problem.

## 2. Bars

Measured by T0 before anything is built; until then these are derived and must not be claimed.

| row | llama.cpp @258048 | target | what must be true |
|---|---|---|---|
| tg spec0 | ~48 [M @524288] | **>= 2.0x llama, and >= 6x today** | split-K decode (B1) + grouped expert GEMV (C2) |
| tg spec1 | ~? (T0) | **>= 2.0x llama** | batched verify (C4), which needs C2 |
| pp | ~1900 [M @524288] | **>= 1.5x llama** | MMA prefill attention (B3) + batched projections (C1/C2) |
| no regression | — | shallow 1024 tg and pp both up | device dispatch (C3) + graphs (B4) |

Gates that must stay green at every task, without exception: `kernels_nemotron_h_{attn,moe,mamba}`,
`model_nemotron_h_spec_round`, `model_nemotron_h_prefill` (chunked == step logits), the fp32
per-layer reference (`tools/nemotron_h/ref_layer.py`) at l=1/5/12/19/26, and `parity.sh` rows
byte-comparable ids at 1024.

## 3. Order, and why

    T0 (bar)
     |-- B1 split-K decode ........................ independent, fixes the worst number
     |-- B2 tiled prefill (FFMA) -> B3 (MMA) ...... depth pp
     |-- C1 batched mamba/MoE projections -> C2 grouped expert GEMM
     |                                        \\-> C4 batched verify (N8)
     \\-- C3 device dispatch -> B4 CUDA graphs
                              \\-> B5 device argmax (independent, do it opportunistically)

Dependencies that are real, and are the reason this is not five parallel lanes:
- **C4 needs C2.** Batched verify needs a chunked forward that emits per-row logits, which is C2's
  grouped MoE plus a per-row head. `spec_round.h` is serial *by contract* (early rejection), so no
  amount of host cleverness replaces it.
- **B4 needs C3.** A CUDA graph cannot capture `moe_step`'s host sync. Capturing per-layer segments
  around it was considered and rejected: 23 graphs per token with 23 syncs between them is what we
  already have.
- **B3 needs B2.** Same tiling, different inner loop; B2 is the numerics anchor that lets B3 be
  judged on tolerance instead of on a rewrite.

## 4. Files

| file | responsibility |
|---|---|
| `kernels/attn/decode_split.cu/.h` (new) | split-K decode: `SplitState` partials + combine; reuses `kv_fp8.cuh` |
| `kernels/attn/decode_attn.cu` (modify) | keep the single-pass kernel as the `splits == 1` path and the oracle |
| `kernels/attn/prefill_flash.cu/.h` (new) | query-tiled causal prefill; FFMA and BF16-MMA inner loops |
| `kernels/attn/prefill_attn.cu` (modify) | keep the naive kernel, used below a row threshold and as the test oracle |
| `kernels/moe/experts.cu/.h` (modify) | grouped path: one launch per layer per chunk, per-token batched GEMV for decode |
| `kernels/moe/grouped.cu/.h` (new) | NVFP4 grouped expert GEMM over `[rows, expert-sorted]` and its decode sibling |
| `kernels/mamba/mamba.cu` (modify) | batched projections for a chunk; the scan stays serial |
| `kernels/quant/gemv.cu/.h` (modify) | `nvfp4_gemv_argmax` gets a per-row-logits sibling for C4 |
| `model/decoder.cu/.h` (modify) | device ids (C3), graph capture (B4), argmax-only step (B5) |
| `model/prefill.cu` (modify) | emit per-row logits when asked (C4) |
| `model/spec_round.h` (modify) | batched verify entry point beside the serial one |
| `tests/kernels/test_nemotron_h_attn.cpp` (modify) | split-K and tiled-prefill oracles |
| `tests/kernels/test_nemotron_h_moe.cpp` (modify) | grouped-path oracle at E=128/304/496 |
| `tests/model/test_nemotron_h_prefill.cpp` (modify) | chunk == step under every new path |
| `tests/model/test_nemotron_h_spec_round.cpp` (modify) | batched verify equals the serial contract |

## 5. Global constraints (from AGENTS.md and the checkpoint record)

- Two GPUs, no P2P, 16 GB each. No single-GPU load, no CPU expert offload, no P2P assumption.
- Keep native NVFP4 experts and MXFP8/FP8 dense weights. No re-quantisation of the checkpoint.
- `sm_120a` only. Position arithmetic is `int64_t` end to end.
- Never stage foreign paths. `git add` by explicit path only.
- Do not port qwen38's A-resident tile residency or inkling's hop-byte compaction.
- llama-swap outranks every run; the only sanctioned unload is `curl -s http://localhost:8935/unload`.
- One GPU window per run, `flock /tmp/supra-gpu.lock`, free-VRAM wait before each.

## 6. Review focus

The failure modes this work is most likely to produce, most likely first. Each gets a test in the
task that owns the code.

1. **A cache row is read under a different scale than it was written with.** fp8 KV has one scale per
   tensor, and the split-K partials are combined after scaling; a split that scales twice is silently
   ~1% wrong.
2. **Causal boundary drift.** The naive kernel stops at `prior + row + 1`; a tile must mask the
   in-chunk positions above the diagonal and nothing else. Off-by-one here costs a single token of
   context and no test would notice unless the oracle is exact.
3. **Log-sum-exp merge with a partial that saw no positions**, or with `m` at `-1e30`, producing a
   NaN that only appears at split boundaries that are not multiples of the tile.
4. **An expert's grouped slot running out of order**, so a token's routed contribution is applied with
   another expert's weight. The existing kernel test catches this at E=128/304/496 and must keep
   catching it in the grouped path.
5. **The graph capture swallowing a host-side buffer that changes per token**, giving a replay that
   reads the previous token's ids. `model_nemotron_h_prefill` and the ids anchor are the guard.

## 7. Two open questions (block the tasks named, nothing else)

**Q1 — the qwen38 collision.** `qwen38/kernels/prefill/prefill_gemm.cu` already contains a native
Blackwell NVFP4 tensor-core prefill GEMM (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`)
whose block-scale layout is *exactly* the one our experts carry, plus an FP8 QMMA sibling for the
mamba projections. The standing constraint says "do not port qwen38's A-resident tile rewrite". Read
strictly, that forbids reusing this file too. Two readings:

- **Q1a (recommended):** the ban is on the A-resident *dense* residency scheme
  (`prefill_tile.cuh` and the GEMM that consumes it); this is a separate prefill kernel file and
  retargeting it is in the spirit of "retarget a measured kernel, do not invent one".
- **Q1b:** the ban is on the pack, in which case C1/C2 build from `inkling/kernels/prefill/wgemm.cu`
  + `moe.cu` instead (also native `mxf4nvf4`, other geometry, ~20% more retuning).

Both are ~equal work; Q1a is cheaper by the tuning already done on our exact block-scale layout.
**Nothing in C1/C2 starts until this is answered.**

**Q2 — is the flag-day acceptable for `moe_step`?** C3 removes the host id read, which changes
`moe_step`'s signature (no `cudaStreamSynchronize`, ids no longer read back). The kernel test calls it
today with host-visible ids. Options: keep both entry points (a device path beside the host path,
2x the maintenance for one release), or one entry point and rewrite the test's oracle to read ids
from device memory. **Recommended: one entry point**, because a second path is how the grouped GEMM
ends up gated on the wrong one.

## 8. Tasks

Each task ends in a commit with its gate output in the message. Times are agent-hours on supra with
the checkout already synced; they exclude waiting for a GPU window.

---

### T0 — Measure the bar at 258048

**Files:** `tools/nemotron_h/parity.sh` (no change expected), `tools/nemotron_h/reports/*.json`,
`knowledge/lean-agent-flow/plans/20261207_nemotron_h-depth-bars.md` (new, the four rows).

- [ ] Run the four rows with `tools/nemotron_h/parity.sh`: `llama light 258048 0`, `llama light 258048 1`,
      `oblinfer light 258048 0`, `oblinfer light 258048 1`.
      Expect the oblinfer spec0 decode row to land near 2 tok/s; a value above 10 invalidates §2 of
      R-20261207-03 and must be investigated before any task starts.
- [ ] Record the four rows plus peak VRAM in `plans/20261207_nemotron_h-depth-bars.md`; link it from
      P-20261207-04 §2 and from `PROGRESS.md`.
- [ ] Commit.

**Gate:** four printed rows; `prompt_comparable: false` noted for the oblinfer rows.

---

### B1 — Split-K decode attention

**Files:** create `kernels/attn/decode_split.cu/.h`; modify `kernels/attn/decode_attn.cu`,
`kernels/attn/decode_attn.h`, `model/decoder.cu`, `CMakeLists.txt`,
`tests/kernels/test_nemotron_h_attn.cpp`.

**Interfaces:**
- Consumes: `AttnArgs` as it stands (`decode_attn.h`), `detail::decode_fp8`, `encode_fp8`.
- Produces:
  ```cpp
  struct DecodeSplitState { float m, l; float acc[NH_HEAD_DIM]; };  // one per (head, split)
  bool decode_attn_split(const AttnArgs& args, DecodeSplitState* partial, int splits, cudaStream_t stream);
  bool decode_attn_combine(const AttnArgs& args, const DecodeSplitState* partial, int splits, cudaStream_t stream);
  ```
  `decode_attn()` keeps its signature and internally routes to 1 split when `args.pos_count` is below
  the threshold the bench picks, so callers do not change in this task.

- [ ] **Step 1:** extend `test_nemotron_h_attn.cpp` with `split_matches_single`: build a cache of
      `rows = 1, 2, 63, 64, 65, 127, 1000, 4096` positions, `heads=32, kv_heads=2, head_dim=128`,
      fp8 and fp32 arms; run `decode_attn` and `decode_attn_split` + `decode_attn_combine` with
      `splits = 1, 3, 7, 16`; assert max abs difference `< 2e-3 * max|out|` for fp8 and `< 1e-5`
      for fp32, and that `splits` values that do not divide `count` also pass.
- [ ] **Step 2:** run it. Expect FAIL: `decode_attn_split` undefined.
- [ ] **Step 3:** implement. One block per `(head, split)` over `ceil(count/splits)` positions with
      the warp-striped body `aa0c1a3` already uses, writing the online-softmax triple; combine is one
      block per head merging `splits` states by max-shifted sum. Keep `split_begin/split_end` clamped
      so an empty split writes `m = -1e30, l = 0` and the combine's `exp(m - top)` sends it to zero.
- [ ] **Step 4:** run Step 1. Expect PASS.
- [ ] **Step 5:** pick the threshold and split count by bench: at `--long-prompt 8192/32768` and
      `--tokens 24`, sweep `splits in {1, 4, 8, 16}` and set `splits = min(16, pos_count / 4096)`
      clamped to `>= 1`. Record the four rows in the commit message.
- [ ] **Step 6:** verify no regression at depth and at 1024: bench 1024 (must stay `>= 82 tok/s`) and
      32768 (expect `>= 3x` the pre-task row).
- [ ] **Step 7:** gate: `kernels_nemotron_h_attn` PASS, `model_nemotron_h_prefill` PASS, ref_layer
      l=5 unchanged. Commit.

**Expected:** 258048 decode from ~2 to 150-300 tok/s [D: KV read 396 MB + weights 1.05 GB = 0.81 ms
floor]. **Risk:** the combine kernel is a second launch per layer, adding 6 launches/token — measured
before/after, not assumed.

---

### B2 — Query-tiled prefill attention (FFMA)

**Files:** create `kernels/attn/prefill_flash.cu/.h`; modify `kernels/attn/prefill_attn.cu` (route
below threshold), `model/decoder.cu`, `CMakeLists.txt`, `tests/kernels/test_nemotron_h_attn.cpp`.

**Interfaces:**
- Consumes: `AttnPrefillArgs` (`prefill_attn.h`), `kv_fp8.cuh`.
- Produces: `bool prefill_attn_flash(const AttnPrefillArgs& args, int tile_rows, cudaStream_t stream);`
  `prefill_attn()` keeps its signature and picks `flash` when `n >= 64`.

- [ ] **Step 1:** add `flash_matches_naive` to the attention test: `n in {1, 7, 8, 63, 64, 65, 256,
      1000}`, `prior in {0, 1, 999, 4096}`, fp8 and fp32, causal staircase, compare
      `prefill_attn_flash` against `prefill_attn` elementwise with the same tolerance as B1.
- [ ] **Step 2:** run; expect FAIL.
- [ ] **Step 3:** implement: one block per `(query head, query tile)`; the tile's rows share one
      4-warp group; K/V rows staged to shared in tiles of 64 covering `[0, prior + tile_last + 1)`,
      masked to the diagonal; online-softmax per row in registers. 128-dim lane mapping
      (`NH_HEAD_DIM / 32 = 4` dims per lane, all 4 lanes-worth in one float4).
- [ ] **Step 4:** run Step 1; expect PASS.
- [ ] **Step 5:** bench `n = 512, 1024` at `--long-prompt 1000/4096`; expect the attention stage from
      `NEMOTRON_H_CHUNK_TIME=1` to drop from 277 ms to `<= 20 ms` per 1000-row chunk.
- [ ] **Step 6:** gate as T0's list. Commit with the stage-timer before/after.

**Expected:** 20.0 -> ~0.5 ms per layer at n=1000 [D]. **Risk:** register pressure at tile_rows 128
with 4 dims/lane; drop to tile 64 if occupancy collapses (the qwen packs measured exactly this).

---

### B3 — Tensor-core prefill attention

**Files:** `kernels/attn/prefill_flash.cu` (second inner loop), `CMakeLists.txt`,
`tests/kernels/test_nemotron_h_attn.cpp`.

- [ ] **Step 1:** add `flash_mma_matches_flash`: same grid as B2's test, FP32 output compared to the
      FFMA arm with `rel <= 2e-3` (BF16 MMA on fp8-dequantised K, fp32 accumulate).
- [ ] **Step 2:** run; expect FAIL.
- [ ] **Step 3:** implement `m16n8k16` BF16 MMA for `S = Q K^T` and `O += P V`, K dequantised
      fp8->bf16 once per staged tile (the scale is per tensor, so it folds into the tile load), Q
      re-laid into A fragments once per query tile. Follow `inkling/kernels/prefill/attention.cu`'s
      double-buffered staging, minus its relative-position bias.
- [ ] **Step 4:** run Step 1; expect PASS.
- [ ] **Step 5:** bench n=1024 and n=8192 in a 258048 window; expect the attention stage `>= 4x`
      better than B2's.
- [ ] **Step 6:** gate: `model_nemotron_h_prefill` chunked == step (logits within the pre-existing
      tolerance), ids anchor at 1024 unchanged, ref_layer l=5 unchanged. Commit.

**Expected:** FFMA 3.9 TFMA/s -> MMA ~50 TFLOP/s effective, so the 1.5 PFLOP of 258048 attention
goes 192 s -> ~15-30 s [D]. This is the task that makes pp "far surpass".

---

### C1 — Batched projections in prefill (mamba + MoE up/down + q/k/v)

**Files:** modify `kernels/mamba/mamba.cu` (+`.h`), `kernels/moe/experts.cu`, `model/decoder.cu`,
`CMakeLists.txt`, `tests/kernels/test_nemotron_h_mamba.cpp`.

**Interfaces:**
- Consumes: the GEMM chosen by Q1 (`qwen38::kernels::prefill::fast_fp8_qmma_kernel` shape or
  inkling's `Gemm::run_fp8`).
- Produces: `mamba_prefill_batched(args, rows, stream)`, which projects all `rows` tokens in one call
  and then runs the existing serial scan over the result. Signature mirrors `mamba_prefill`.

- [ ] **Step 1:** add `mamba_prefill_batched_matches_serial`: rows 1/8/64/256/1024, compare outputs
      to `mamba_prefill`, `rel <= 1e-4`.
- [ ] **Step 2:** run; expect FAIL.
- [ ] **Step 3:** implement: the four projections become one GEMM each over `rows`; `conv_kernel` and
      `scan_kernel` stay per row for now (they are 5% of the stage, R-20261207-03 §3).
- [ ] **Step 4:** run Step 1; expect PASS.
- [ ] **Step 5:** same for the MoE's non-expert weights (the shared expert) and the attention q/k/v,
      which are `gemv_bf16` per row today (18 launches/token, 6 layers).
- [ ] **Step 6:** gate: `kernels_nemotron_h_mamba`, `model_nemotron_h_prefill` PASS. Commit.

**Expected:** the mamba stage 1893 ms -> 400-700 ms per 1000 tokens [D: 2 fp8 GEMVs per row per layer
re-read 16.8 MB of weights per row; batching amortises the weight read over `rows`].

---

### C2 — Grouped expert GEMM (the N2 kernel)

**Files:** create `kernels/moe/grouped.cu/.h`; modify `kernels/moe/experts.cu`, `model/decoder.cu`,
`model/uploader.cpp` (expert-major permutation at load), `CMakeLists.txt`,
`tests/kernels/test_nemotron_h_moe.cpp`.

**Interfaces:**
- Consumes: `PackedWeights`, `MoeBlockConfig`, `route_moe`'s device `ids`/`weights`.
- Produces:
  ```cpp
  // Prefill: one launch for all rows' experts. `slot_offsets[e]` is the row range expert e owns,
  // produced on device by the router. Weights are expert-major (uploader permutation).
  bool moe_grouped_prefill(const MoeGroupedArgs& args, cudaStream_t stream);
  // Decode: one launch for a token's top_k experts plus the shared expert.
  bool moe_grouped_step(const MoeStepArgs& args, cudaStream_t stream);
  ```

- [ ] **Step 1:** extend the MoE test with `grouped_matches_step`: E in {128, 304, 496}, top_k 6,
      tokens 1/8/64/256, random routing including duplicate experts across tokens; assert the grouped
      output equals today's per-token loop to `rel <= 1e-5`.
- [ ] **Step 2:** run; expect FAIL.
- [ ] **Step 3:** implement the prefill kernel over the `[rows, intermediate]` tile with the NVFP4
      block-scale MMA (per Q1), reading `slot_offsets` from device memory.
- [ ] **Step 4:** run Step 1; expect PASS.
- [ ] **Step 5:** implement `moe_grouped_step` as a single launch that fetches the `top_k` ids on
      device and runs the six expert GEMVs in one grid.
- [ ] **Step 6:** bench: MoE stage per 1000 tokens must fall from 3809 ms to `<= 800 ms`; decode
      launches per token must fall by ~276.
- [ ] **Step 7:** gate the full list in §2. Commit.

**Expected:** MoE is 62% of prefill and ~46% of decode kernel time [M]. **This is the largest single
task in the plan.**

---

### C3 — Device-side MoE dispatch (no host id read)

**Files:** modify `kernels/moe/experts.cu/.h`, `model/decoder.cu`, `tests/kernels/test_nemotron_h_moe.cpp`.

- [ ] **Step 1:** per Q2, write the oracle change first: the test reads `ids`/`weights` through
      `cudaMemcpy` after the step and compares against its FP64 reference.
- [ ] **Step 2:** delete the `cudaMemcpyAsync` + `cudaStreamSynchronize` pair from `moe_step` and the
      host loop that consumes it (C2 replaced that loop).
- [ ] **Step 3:** run `kernels_nemotron_h_moe`, `model_nemotron_h_spec_round`, `model_nemotron_h_prefill`.
- [ ] **Step 4:** bench 1024 decode; assert the 23 syncs are gone by counting
      `cudaStreamSynchronize` calls under `NEMOTRON_H_TRACE_SYNC=1` (add the counter in this task).
- [ ] **Step 5:** commit.

**Expected:** removes the last host dependency in the token step, which is B4's precondition.

---

### B4 — CUDA graphs for the token step

**Files:** create `model/decode_graph.cu/.h`; modify `model/decoder.cu/.h`, `model/generator.cpp`,
`CMakeLists.txt`.

- [ ] **Step 1:** assert capture is exact: with `NEMOTRON_H_GRAPH=1`, a 32-token greedy run must
      produce ids identical to `NEMOTRON_H_GRAPH=0` (add to `test_nemotron_h_decode.cpp` against the
      snapshot, and to `parity.sh` as an ids comparison).
- [ ] **Step 2:** capture the whole `step()` per position modulo the KV cache slot; two graphs if the
      cache pointer is fixed per request (it is) and one if not. Replay, compare, remeasure.
- [ ] **Step 3:** bench 1024/4096; expect the ~5 ms launch gap [M] to fall to `< 1 ms`.
- [ ] **Step 4:** commit with the ids-identical evidence.

**Risk:** the logits D2H in `step()` must move out of the graph (B5) or the capture is invalid.

---

### B5 — Argmax on device

**Files:** modify `model/decoder.cu`, `kernels/quant/gemv.cu` (reuse `nvfp4_gemv_argmax`).

- [ ] **Step 1:** add a `step_greedy(token, pos) -> int32_t` that runs the head through
      `nvfp4_gemv_argmax` and returns the argmax, with no VOCAB-sized copy and no host sync.
- [ ] **Step 2:** assert equality with the existing `step()` argmax over 64 tokens on the real
      checkpoint (this is the ids anchor).
- [ ] **Step 3:** bench; delete the 993 KB D2H + sync from the greedy path.
- [ ] **Step 4:** commit.

**Note:** C4 needs per-row logits, not argmax, so this is not a substitute for it.

---

### C4 — Batched speculative verify (N8)

**Files:** modify `model/spec_round.h`, `model/prefill.cu`, `model/decoder.cu`, `model/generator.cpp`,
`kernels/quant/gemv.cu`, `tests/model/test_nemotron_h_spec_round.cpp`.

**Interfaces:**
- Consumes: C2's grouped forward, `prefill_chunk`'s chunked path.
- Produces:
  ```cpp
  // Steps the whole draft block at once and returns one sampled token per row; acceptance is then a
  // host-side prefix match, which is what makes it a win (llama.cpp's layout).
  struct VerifyBatch { std::vector<int32_t> samples; };
  void verify_draft_batch(std::span<const int32_t> block, int64_t pos0, VerifyBatch* out);
  ```

- [ ] **Step 1:** `batched_verify_equals_serial`: for 200 random draft blocks with random first
      rejection points, assert `verify_draft_batch` produces the same `emitted`, `accepted`,
      `rejected_at` and `next` as `verify_draft_round`.
- [ ] **Step 2:** run; expect FAIL.
- [ ] **Step 3:** implement: one `prefill_chunk` over the block with `emit_rows_logits = true`, then
      greedy-argmax each row on device, then the same prefix-match loop on host.
- [ ] **Step 4:** run Step 1; expect PASS.
- [ ] **Step 5:** bench `parity.sh oblinfer light 1024 1` and at 258048; expect spec tg above the
      spec0 row (`>= 1.3x`), i.e. the sign of the spec multiplier flips.
- [ ] **Step 6:** commit.

**Expected:** llama's 1.53x at 1024 is the reference; ours is 0.88x today [M].

---

## 9. Sequence and what lands when

| wave | tasks | lands | unblocks |
|---|---|---|---|
| 1 | T0, B1 | depth tg 2 -> 150+, bars measured | every claim |
| 2 | B2, B3 | depth pp parity -> far past | the pp bar |
| 3 | C1, C2, C3 | shallow pp/tg, MoE 62% -> digestible | C4, B4 |
| 4 | B4, B5, C4 | launch gap gone, spec flips positive | the spec bar |

Waves 1 and 2 are the answer to "far surpass llama at depth". Waves 3 and 4 are the answer to "do
not regress, and beat it shallow too". If only one wave is funded, fund wave 1+2: it is the only one
that changes the depth verdict.

## 10. Anti-goals

- Do not chase the 1024-context number first. It is the least load-bearing row in the table.
- Do not write a GEMM. Two native NVFP4 tensor-core prefill GEMMs already exist in-tree (§Q1).
- Do not add a second `moe_step` entry point to avoid rewriting one test oracle.
- Do not port the A-resident residency scheme or hop-byte compaction.
- Do not claim a bar before T0 prints it.
