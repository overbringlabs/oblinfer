---
id: R-20261204-01
date: 2026-12-04
status: filed
areas: [qwen38, serving, gpu, perf]
question: After waves 1-3 (af4103280d), where does the remaining pp and tg headroom live in the qwen38 pack?
---

# qwen38 pp/tg headroom — read-only investigation

Method: source reads of `native/src/arch/qwen38/**` plus the ledger. **Nothing was built, run, or
measured for this document.** Every number is tagged `[M]` measured-and-recorded, `[D]` derived
from recorded numbers + the Shape27 constants, or `[S]` stale (recorded before a landed change,
must be re-measured before use). No GPU was touched.

Anchor state: commit `af4103280d`, supra 2× RTX 5070 Ti, turbo 2× RTX 5060 Ti.
supra `[M]`: 8k pure pp 2,814 tok/s (2,731 with MTP fill); greedy 74.4 @1k / 73.0 @8k / 51.8 @117k;
spec k=4 @8k 125.10 tok/s at E=3.51. llama.cpp bar @117k `[M]`: pp 1,760, tg 49.90 spec-on.

---

## Finding 1 — the shipped default is not the benchmarked configuration

**This is the largest pp lever and it needs no kernel work.**

`model/chunk.cu:259-267`:

```cpp
static const int gemm_mode = [] {
  const char* e = std::getenv("QWEN38_CHUNK_MODE");
  ... FFMA->0, FP4->2, FP8->3, FAST->4 ...
  return 1;                      // <- F16 (W4A16 + W8A16) when unset
}();
```

`mode_for()` (`chunk.cu:290-296`) maps mode 1 to `PrefillGemm::MmaF16` for **every** weight type, so
with no env set the NVFP4 tensor-core path (`Fp4Mma`) and the FP8 QMMA path (`Fp8Mma`) are never
selected. Repo-wide grep: `QWEN38_CHUNK_MODE` occurs only in `chunk.cu` and in `knowledge/` prose.
`runtime-manifest.json` contains **no qwen38 entry at all** — there is no deploy surface pinning it.

| arm | 8k pp | 117k pp | tag |
|---|---|---|---|
| F16 = the shipped default | ~1,950 tok/s `[D]` (2,814 ÷ 1.44) | 1,270 tok/s `[M]` | wave 1 |
| FAST = env-pinned | 2,814 tok/s `[M]` | 1,657 tok/s `[M]` | waves 1-3 |

Every headline pp figure in `PROGRESS.md` — "3.2s (2,560 tok/s **FAST**+WY, 2,777 pure pp)",
"3.0 s (2,731 w/ fill; 2,814 pure pp)" — is the FAST arm. The product runs the F16 arm. Flip value:
**+30% pp @117k, +44-54% @8k** `[M]`, both arms already measured.

This is the defect class of `lessons_learned/20261202_pinned-env-hides-shipped-default.md`, which
already cost one broken shipped path (`w-ses4` diverge@5) before `3293a42` fixed the chunk width.
That lesson's rule 3 — "launcher audit: grep the deploy surface for what actually sets env" — has
not been run for `QWEN38_CHUNK_MODE`.

### What blocks it, and why the blocker is stale

`decisions/20261130_mma-experimental-verify-bitwise-prereq.md` (D-20261130-01, status *standing*):
"No — MMA stays behind `QWEN38_CHUNK_MODE` as experimental; **Ffma** ships as the default chunk
engine." Both legs have drifted:

1. **The stated default is false.** The default is `MmaF16` (mode 1), not `Ffma` (mode 0). The
   decision was already half-executed, silently, when mode 1 became the fallback.
2. **The blocking contract was retired.** The rationale was "the identity contract (spec decode
   output == plain-decode output, ids-exact) outranks the pp gain." `decisions/20261203_spec-gate-tolerance-based.md`
   (D-20261203-01) explicitly retired that contract three days later: spec-arm ids may differ at
   near-ties; flip-distance and flip-rate became tracked metrics; only margin breaks FAIL. Its own
   follow-up prereq ("verify-vs-step bitwise GEMVs") was resolved by relaxing the gate rather than by
   making verify bitwise.

Parity evidence for FAST already on file `[M]`: 129-token streamhash `bc1d3fb33de2282b` exact vs the
F16 scalar reference (`first diverge: -1`); `kernels_qwen38_prefill_gemm` 55/55; turbo 65-token
streamhash `ac24b41eacc5a6b3` exact.

**What is genuinely missing** is the inkling-style quality gate — `prefill_quality`'s 1,024-token
multi-slice PPL / mean-KL / top-1 / top-5 battery on real weights (`LESSONS_LEARNED.md` item 4),
which is what justified the inkling default flip in D-20261204-01. Filed as
`todo/20261204_qwen38-fast-default-gate.md`.

**Named risk, measure first:** `chunk.cu:270-271` uses **static** activation scales —
`kFp8ActInvScale = 4.0f` ("lifts typical activations into e4m3 mid-range") and
`kFp4ActInvScale = 1.0f` — not per-tensor amax. That is the most likely failure mode of a FAST
quality gate, and the first thing to instrument.

---

## Finding 2 — GDN head split off by default costs 37.5% of the exchange rounds

`model/decoder.h:441-444`:

```cpp
kRoundsPerToken      = 2 * (NUM_LINEAR_LAYERS*3 + NUM_FULL_LAYERS*2);  // 352 -> 176 logical
kRoundsPerTokenSplit = 2 * LAYERS * 2;                                  // 256 -> 128 logical
```

128 logical rounds is the Megatron TP2 minimum (one reduce after attention/GDN, one after MLP).
The default path runs 176: each of the 48 linear layers pays an extra `qkvz` reduce of
`n * WQKV` = 16,384 floats (`decoder.cu:1346`, guarded `if (!gs)`), 3× wider than a HIDDEN round.
`model/placement.h:61-67` — `QWEN38_GDN_SPLIT` requires `== '1'`, default off; it is read by both
the uploader and the body so placement and math cannot disagree.

Measured with split ON `[M]` (PROGRESS:238): **spec tg @117k +10.4%, pp +13.1%, eager +3.6%**, plus
~460-490 MiB/card freed.

Blocked by D-20261203-02 (*renumbered from -01 this turn, see Finding 9*). That ruling records that
greedy streams are **bitwise-equal across configs at every window** and that only spec-vs-plain
re-rolls at two deep razor slots (margins 0.003 / 0.12, where the default itself sits at 0.037 /
0.23). Under D-20261203-01's tolerance gate that is the permitted flip class. The two rulings were
issued the same day against different bars (ids-exact for a config flip vs tolerance for spec);
whether the tolerance bar also covers a config flip is an owner call, not mine. Recorded, not
relitigated.

**Ledger drift found here:** `todo/20261203_gdn-split-ship-bar.md` and
`plans/20261203_beat-llamacpp_lever-portfolio.md` both quote "rounds/token 384→288". The code
constants are **352→256**. 384 = 2×192 and 288 = 2×144 predate the Wave-1 QGate head split (which
removed 16 rounds/token and is now unconditional — `chunk.cu:404` "ZERO exchange round here!"). Use
the constants; the doc numbers are `[S]`.

---

## Finding 3 — the GDN chunk recurrence runs at 8-17% occupancy

`kernels/batch/batch_gdn.cu:802`:

```cpp
const dim3 grid(args.v_heads, kColGroups);        // kColGroups = kV/32 = 4   (:22-23)
gdn_chunk_wy_kernel<24, 8><<<grid, kThreads, 0, stream>>>(args);   // kThreads = 128  (:19)
```

With split on (`v_heads = 24`): **96 blocks × 128 threads = 4 warps/block** on a 70-SM card, with
`__launch_bounds__(kThreads, 2)` (`:259`). Consequences:

- 1.37 blocks/SM → 4-8 resident warps against ~48/SM = **8-17% occupancy**, so nothing hides the
  5 barriers per 32-token chunk.
- 26 SMs receive 2 blocks, 44 receive 1 → the critical path is set by the 1-block SMs.
- The grid has **no chunk-axis dimension**: all `n = 512` rows (16 × `C = 32` chunks, `:262`) are
  walked serially inside one block. `GDN_CHUNK_MAX = 512` (`batch_gdn.h:53`) caps `n`.

`gdn` bucket at 8k `[M]` = 1,020 ms of the 2,911 ms pure-pp budget (35%). Decomposition `[D]`:

| gdn bucket component | derived | basis |
|---|---|---|
| out_proj GEMM | ~74 ms | 12.4 TFLOP ÷ 48 layers at FP8 ~166 TF/s |
| elementwise (ab_gates, conv_silu, gather, gated_norm) | ~91 ms | ~5 passes × 21 MB × 16 chunks × 48 layers ÷ 896 GB/s |
| exchange (16 chunks × ~0.19 ms × 48 layers) | ~144 ms | 5.2 MB bf16 at 26-28 GB/s DMA |
| **WY recurrence (residual)** | **~700 ms = 24% of pp** | 1,020 − the above |

Cross-check and caveat: the micro-bench `[M]` reports 284.2 µs/layer at `vh=24, n=512`, which is
13.6 ms across 48 layers — 50× below the 700 ms residual. The bench runs the kernel in isolation
with a warm L2 and no co-resident traffic; the bucket runs it 16× per layer interleaved with GEMMs,
elementwise and the wire. **That gap is itself a finding** and is the reason the first step below is
a profiler run, not a kernel rewrite.

**Free hypothesis test (no code):** `kernels_qwen38_gdn_chunk_bits --bench` already instantiates
`v_heads ∈ {24, 32, 48}`. Compare **per-head** cost at `vh=48` (192 blocks) vs `vh=24` (96 blocks).
If per-head cost falls materially with more blocks, the kernel is occupancy-limited and the scan
below pays; if it is flat, the 700 ms residual is elsewhere in the bucket and the rewrite is waste.

**Lever if confirmed:** chunkwise-parallel two-pass scan. The only cross-chunk dependency is the
`[128 × 128]` state per (key head, value head). Pass 1 computes per-chunk local deltas in parallel
**over the chunk axis** (96 → 1,536 blocks), a serial prefix scan over 16 chunk-states, pass 3 emits
outputs in parallel. Also note `gdn_recurrent_chunk:797-801` gates WY on `n >= 128`, so a prompt
whose final chunk is < 128 rows silently falls back to the scalar `gdn_chunk_kernel` (468 vs 284
µs/layer `[M]`).

---

## Finding 4 — the bucket split is depth-dependent, and the driven GEMM rate is ~5× below the tile rate

Measured 117k stage profile `[M]` (`QWEN38_CHUNK_TIME`, whole-process ms, 3,656 chunks; portfolio
probe slice Q1, 2026-12-03). **Stale** — pre-`af4103280d`, and the "default" column is the
non-GDN-split arm — but structurally load-bearing:

| stage | default | GDN-split | note |
|---|---|---|---|
| mlp | 202,618 | 202,919 | untouched by the split |
| qkv | 170,464 | 101,778 | **−40.3%** — round deletion + row halving confirmed in situ |
| attn | 158,486 | 158,892 | untouched |
| gdn | 148,747 | 135,572 | −8.9% |
| **total** | **~680 s** | **~599 s** | → ~172 tok/s default @117k, consistent with the 1,270/1,657 rows being a later build |

The profile's own reading: **mlp + attn ≈ 80% of the budget, at ~10 TF/s effective against the 48-63
TF/s the bench tiles demonstrate** — ~20% of the isolated rate. That gap, not the FLOP count, is
where the pp headroom lives.

**Correction to this review's own earlier derivation.** A first draft priced the GEMMs at their
*bench* rates (NVFP4 TC ~296 TF/s, FP8 QMMA ~166 TF/s, scaled from the measured single-5060-Ti
numbers by the 70/36 SM ratio) and concluded "66% of 8k prefill is non-GEMM." The measurement
contradicts the premise: the driven rate is ~10 TF/s, not the tile rate. Both statements can hold —
the bench times a tile in isolation, the engine times tiles interleaved with re-staged activations,
wire round-trips and elementwise — but the actionable conclusion flips. **The first-order pp lever is
closing the driven-vs-tile gap**, which is what Finding 1's mode flip and the portfolio's
A-resident tile rewrite (P1, +40-70% pp) both attack from different ends.

Two named causes of that gap, both visible in `chunk.cu`:

- `stage_a` is invoked **per projection** (3× on full layers, 2× on linear, 2× on the MLP pair),
  re-reading `c.h` / `c.h2` and re-writing `a_stage` each time. A is not resident across the
  output-tile blocks — the mechanism behind the portfolio's "A-resident" framing.
- The default mode is `MmaF16` (Finding 1), whose tile rate is 44.8-45.0 TF/s `[M]` against NVFP4's
  152.4 and FP8 QMMA's 85.4. Even a perfect drive of the default mode caps ~3× below the FAST ceiling.

**Depth changes the answer.** At 8k the `gdn` bucket is 1,020 ms of 2,911 (35%) because attention is
O(n²) and still cheap; at 117k `attn` (158.5 s) overtakes `gdn` (135.6 s). Finding 3's GDN scan is an
8k-and-mid-depth lever; Finding 8's MMA verify attention is the deep lever. Price any pp lever at
the depth it will actually be used at, and re-take this profile at `af4103280d` before funding
anything — it is three waves old.

---

## Finding 5 — the wire: prefill is DMA-byte-bound, decode is fp32 and latency-bound

**Prefill** `round_chunk_pair` (`decoder.cu:542-559`) takes the 4-chunk pipelined bf16 DMA path when
`n >= 64 * S::HIDDEN`; at `kChunkRows = 512` that is satisfied. ~128 rounds/chunk × ~0.19 ms × 16
chunks ≈ **390 ms = 13% of 8k pp** `[D]`. An fp8 wire would halve it (~6.7% pp) at a parity cost —
and note that Finding 1's static-scale problem applies doubly to an fp8 wire, whose payload is the
residual stream itself.

**Decode** `round()` (`decoder.cu:519-525`) calls `ring_.post_sum` — plain fp32, unconditionally.
`round_bf16` (`:526-541`) gates bf16 on `n >= 32 * S::HIDDEN` = 163,840, while decode passes
`n = S::HIDDEN` = 5,120 (`:652, 736, 760`). **Decode never uses the bf16 wire.**

But decode's wire is **latency-bound, not byte-bound**, and this is measured, not derived:
`bench_exchange` on the v12 ring `post_sum` gives **22.3 µs @3,072 B → 22.9 µs @16 KB — flat in
payload** `[M]` (`plans/20261203_beat-llamacpp_lever-portfolio.md`, probe slice Q2, 2026-12-03).
So 176 rounds × ~22.5 µs ≈ **3.96 ms/token**, which reproduces the recorded 4.3 ms almost exactly,
and the ~6.6 MB of payload is irrelevant — at 15 GB/s it would cost only 0.44 ms. **Round count is
the currency; halving bytes does not halve a latency-bound term.**

That kills the bf16-wire lever for decode on physics, and `todo/20261128_bf16-wire-decision.md`
should be closed against this measurement rather than executed: its premise ("byte-bound at
~15 GB/s, ~31.7 MB/card/step") is `[S]` and internally inconsistent (31.7 MB at 15 GB/s is 2.1 ms,
not the 4.3 ms it prices). The portfolio already re-priced it to "pp ~+3-8%, remaining wire ~43% of
old" (row T3) — still framed as a byte lever. The correct decode lever is **round-count reduction =
Finding 2**: 176 → 128 rounds × 22.5 µs = ~1.08 ms/token saved, ~+8% greedy tg `[D]`, which matches
the measured +3.6% eager / +10.4% spec tg.

**Fusion left on the table (prefill):** `post_sum_add_rmsnorm_rows` is called only at
`decoder.cu:1271` and `:1588` — the step/batch paths. `chunk.cu` instead does `round_chunk_pair` →
`attn::axpy` → `rms_norm_rows` as three passes over `[512, 5120]` (`chunk.cu:519-527`, `:597-604`).
Worth ~36 ms of 2,911 (1.2%) `[D]` — small, but nearly free and it removes 192 kernel launches per
8k prompt. Related: `stage_a` is invoked per projection (3× on full layers, 2× on linear, 2× on the
MLP pair), re-reading `c.h` / `c.h2` each time; one staging pass per layer input would remove the
redundant activation reads.

---

## Finding 6 — greedy tg is at the DRAM wall; there is no headroom left in it

73.0 tok/s @8k `[M]` = 13.70 ms/token. The nsys decomposition recorded in
`todo/20261128_graph-undershoot-host-sync.md` prices the weight stream at nvfp4_gemv 12.6 +
fp8_gemv 4.7 = 17.3 ms at 410 GB/s (45% of 896) `[S]` — pre-Wave-1, before the vectorized
16-col/lane `batch_gemv`. Re-priced at 762 GB/s (85% of DRAM) the floor is **9.3-12.3 ms/token**,
so greedy is at **1.11-1.47× of its own bandwidth floor**.

Conclusion: **greedy tg is close to its bandwidth wall, but not at it.** The lever portfolio carries
a measured anchor: `batch_gemv` at n=1 runs **410 GB/s against 556 GB/s** for the same kernels at
higher n `[M]` (row T1, "batch-gemv n=1 lag … geometry rework"). Closing that geometry lag alone is
worth ~1.35× on the weight term → ~10.1-13.4 ms/token. Row T4 ("x-staged / multi-row GEMV") prices
the remaining ceiling at **~0.6 ms/token** and is NOT STARTED; its discriminator is a dummy-LDG
cost-add probe, a 40-minute ncu/kernel probe on supra. Both are accuracy-free.

### Retracted sub-lever: NVFP4 for the FP8 attention/GDN planes

An earlier draft of this investigation proposed requantizing the FP8 planes (`fp8_gemv`, 4.7 of
17.3 ms = 27% of weight time) to NVFP4 for +12-20% greedy tg. **The owner rejected the premise and
the mechanism supports the rejection.** Recorded as `wontdo/20261204_nvfp4-attention-gdn-planes.md`:

- The inkling precedent that made NVFP4 look safe measured a **different tensor class**: the MoE
  `wgemm` / `xm` hop, where 128 experts × top-8 routing means any one expert's error touches ~6% of
  tokens and averages out across the ensemble.
- qwen38's FP8 planes are the **attention and GDN projections** — q/k/v/o, in_qkv/in_z/out_proj. They
  sit on the residual-stream critical path, fire on every token, and have no ensemble to hide in.
- **Softmax amplifies.** A relative error δ in q or k enters the score as a dot product over 256
  dims and then exponentiates: attention weights scale as `exp(δ·‖q‖‖k‖/√d)`. Error that is
  negligible in an MLP residual becomes a re-ranked attention distribution.
- **The GDN recurrence accumulates.** The state is a running sum over positions with a decay gate;
  per-step quantization error compounds across 117k positions rather than averaging. This is the
  one place in the model where error has a memory.
- Head_dim 256 with only 4 KV heads and partial rotary (64 of 256 dims) leaves less redundancy per
  head than a wide MLP plane.

The tg byte-reduction story does **not** depend on this lever — Findings 2, 7 and 8 are all
accuracy-free, and they are ranked above it.

---

## Finding 7 — spec: 33% of the round is unattributed, and k is a compile-time constant

125.10 tok/s at E=3.51, k=4 `[M]` → **round = 28.06 ms**. Greedy step = 13.70 ms, so a k=4 round
costs 2.05× a greedy step and returns 3.51 tokens (1.71× net).

| component | derived |
|---|---|
| verify weight stream (n=5; weights read once — `batch_gemv` is templated `kernel<N,…>`, N=1..8) | ~12.3 ms |
| exchange (latency-bound; round count does not grow with n) | ~2.6-4.3 ms |
| 4 drafter steps (one MTP layer ≈ 422 MB/card BF16 each) | ~2.2 ms |
| **unattributed** | **~9.3 ms = 33% of the round** |

Suspects, cheapest to eliminate first:

1. **GEMV arm switch at n ≥ 2.** `kernels/batch/batch_gemv.cu:515` dispatches
   `fp8_gemv_vec16_kernel<1, 4><<<args.rows/16, …>>>` for N=1 but `<N, 2><<<rows/kRowsPerBlock, …>>>`
   for N=2..8 (`:520-527`, and the NVFP4 pair at `:545-552`). Different vector width **and**
   different block count. If the N≥2 arm is less bandwidth-efficient, spec pays it every round while
   greedy does not. One A/B on the existing `kernels_qwen38_batch_gemv_bits` bench settles it.
2. **GDN snapshot/restore per round** (`generator.cpp:225` `dr.snapshot_rows(p, k)`, `:327`
   `restore_rows`). State = 48 × 24 × 128 × 128 f32 ≈ 75 MB/card; k=4 snapshots ≈ 300 MB of D2D per
   round ≈ 0.8 ms `[D]`. Real, not the whole gap.
3. **Per-round host syncs** in the generator loop (`cudaDeviceSynchronize` after prefill and after
   `restore_gdn`, `generator.cpp:114, 106`).

**k is hardcoded:** `generator.cpp:36` `constexpr int kSpecChain = 4;  // serving profile: mid k4 > k3`.
`QWEN38_MTP_CHAIN` exists **only** in `tests/model/test_qwen38_spec_depth.cpp:96`. k=5..8 has never
been swept through the serving path. E=3.51 of a possible 4 is **88% marginal acceptance** — very
high, so k=6 plausibly reaches E≈4.8 for ~+1.1 ms of drafter cost → ~150 tok/s `[D]`.
`todo/20261126_accept-loop.md` already says the count should be adaptive (`alpha_i > 0.15`). This is
the cheapest tg experiment available: thread the env through the generator, sweep, no kernel work.
VRAM cost is bounded by `kStash = 16` (`generator.cpp:37`, commit distance ≤ k + margin) — at k=8
the stash ring still fits, so k is not VRAM-limited at 8k; re-check at 117k where the KV cache takes
~3.4 GB/card.

---

## Finding 8 — the −30% tg at depth is not KV bandwidth

greedy 74.4 @1k → 73.0 @8k → **51.8 @117k** `[M]`. KV read at 117k with the shipped cache types
(`decoder.cu:210-211`: K `q8_0`, V `q4_0`) = 16 full layers × 2 KV heads/card × 256 × 117,000 ×
1.5 B ≈ 1.44 GB/card → **1.6-1.9 ms** at 762-896 GB/s, against a 19.3 ms/token budget `[D]`. KV
streaming explains ~10% of the token, not the 30% loss.

The residual depth term is attention-kernel efficiency at depth. That is precisely the open
`todo/20261129_mma-verify-kernel.md` (T-20261129-01): at 262,144 the verify round is
attention-dominated (~87 ms `[M]` at 28.24 tok/s fake-fill), and
`src/arch/qwen35moe/kernels/attn/attn_mma.cuh` is 119 lines at **head-dim 256 — identical geometry
to qwen38**, with fragment layouts pinned to PTX 9.7.14 and a working reference shape in
`decode_split_mma_kernel`. Target n=4 ≤ 0.9 ms/launch vs pair 1.81 ms. Brief, gates and "do not"
list are already written; it needs an implementer, not more analysis.

Caveat to carry: that TODO's numbers were taken under `QWEN38_FAKE_DEPTH` uniform-softmax filler,
which the gap synthesis says drags alpha 0.82 → 0.58. Re-anchor on a real prompt before trusting the
87 ms.

---

## Finding 9 — ledger discrepancies found and fixed this turn

| # | discrepancy | action |
|---|---|---|
| 1 | `decisions/20261203_gdn-split-stays-opt-in.md` and `decisions/20261203_spec-gate-tolerance-based.md` **both carried `id: D-20261203-01`**, and six live references resolved ambiguously | GDN-split renumbered to **D-20261203-02**. The spec-gate ruling keeps -01 because it is commit-tied (`9ad97b9`) and git history is immutable. Live inbound refs updated: handover plan §4 flag table + §8 queue, lever portfolio T2 row + Q3 unify_probe row, ship-bar todo `resolved_by`. `PROGRESS.md` ~line 246 and the **closed** `plans/20261202_gdn-head-split.md` STATE line deliberately keep the old id — the journal is never rewritten; the renumber note in the body lists them. |
| 2 | D-20261130-01 status *standing* while its stated default (Ffma) is false and its blocking contract is retired | Dated annotation appended; ruling text untouched (a reversal is a new decision and belongs to the owner). Re-filed as `todo/20261204_qwen38-fast-default-gate.md` 🟡 + `TODO.md` row. Lesson L-20261204-02. |
| 3 | D-20261130-01 front-matter had **no terminating `---`** — the index generator parses it as YAML, so `decision:` and `follow-up:` were being read out of an unterminated block | Closed by the same annotation edit. |
| 4 | "rounds/token 384→288" in `todo/20261203_gdn-split-ship-bar.md` and the lever portfolio vs the code constants 352→256 | Corrected here (Finding 2) and in the D-20261203-02 renumber note. The doc numbers predate the Wave-1 QGate head split, which is now unconditional. |
| 5 | `todo/20261128_bf16-wire-decision.md` prices the decode wire as byte-bound at 4.3 ms / 31.7 MB per step — internally inconsistent (31.7 MB at 15 GB/s is 2.1 ms) and contradicted by `bench_exchange` (flat in payload) | Dated annotation appended to the body: the term is latency-bound, dtype cannot halve it, and the round-count lever (D-20261203-02) is the live one. `TODO.md` row amended with a "re-price first" note. Ruling/park status left to its owner. |
| 6 | `native/src/arch/qwen38/README.md` declared "Scaffolding only" and listed GDN kernels, full-attention kernels, dense MLP, MTP head, tokenizer, residency and the `model/`+`kernels/` CMake targets as **"Not implemented yet"**; its Build wiring claimed `oblinfer` builds `--fake` only and `oblinfer-validate` does not build | Rewritten from the actual tree (Finding 10). |
| 7 | Same README's build commands used `-DOBLINFER_XARCH_PACK` / `-DOBLINFER_XQWEN38_SHAPE` — **neither variable exists**; the real ones are `OBLINFER_ARCH_PACK` (`native/CMakeLists.txt:83`) and `OBLINFER_QWEN38_SHAPE` (`src/arch/qwen38/CMakeLists.txt:5`). Passing the artefact name configures silently and builds Inkling. | README corrected, with the trap spelled out. **Not fixed:** the same artefact survives in the comment at `native/CMakeLists.txt:81` — that file is dirty under the `vision-impl` claim, so it is flagged here rather than edited. |

---

## Finding 10 — arch doc housekeeping

`native/src/arch/qwen38/README.md` was accurate for the header-only scaffolding commit and had not
been touched since. It claimed not-implemented: linear-attention (GDN) kernels, full-attention
kernels with head_dim 256 / partial rotary / output gate, dense MLP + weight loading, the MTP head
and speculative decode, tokenizer + chat template, two-card residency, and the `model/` + `kernels/`
CMake targets. All of those exist: `model/` has 20 files including `decoder.cu` (84.5 KB),
`chunk.cu`, `mtp.cu`, `collective.cu`, `decode_graph.cu`, `generator.cpp`, `placement.cpp`,
`prefill.cu`, `uploader.cpp`; `kernels/` has `attn/`, `batch/`, `prefill/`, `quant/`; the Qwen3 BPE
family landed in the shared text layer (`ec64ef8`, goldens 15/15). Its "Build wiring" section also
still said `oblinfer` builds `--fake` only and `oblinfer-validate` does not build — both false, and
`ingine-serve` has since been smoked live 4/4 on turbo.

Rewritten: Status now describes the shipped pack and its gates; "Not implemented yet" is reduced to
what is genuinely absent (**vision tower** — `plans/20261204_vision-support.md`, in flight under the
`vision-impl` claim — and the 9B/4B shapes, which compile but have no checkpoint); Build wiring
reflects the real targets and adds the env surface, with the shipped default called out per
L-20261202 rule 1 so the next reader cannot mistake the FAST arm for the product.

The recipe/constant tables (Shape27/9/4, layer kinds, shared constants, derived widths) were
verified against `model/model_data.h` usage in the sources read and left unchanged.

---

## Ranked recommendation

| # | lever | metric | gain | cost | blocker |
|---|---|---|---|---|---|
| 1 | Flip `QWEN38_CHUNK_MODE` default → FAST, behind an inkling-style quality gate | pp | **+30% @117k, +44-54% @8k** `[M]` arms | gate only, no kernels | stale D-20261130-01 → `todo/20261204_qwen38-fast-default-gate.md` |
| 2 | Flip `QWEN38_GDN_SPLIT` default → on | pp+tg | **+13.1% pp, +10.4% spec tg** `[M]` | one env line + re-anchor battery | owner call, D-20261203-02 |
| 3 | Sweep k in serving (thread `QWEN38_MTP_CHAIN` into `generator.cpp`) | tg | ~+20% `[D]` at k=6 | ~1 h | none |
| 4 | Attribute the 9.3 ms spec-round gap; A/B `vec16<1,4>` vs `<N,2>` gemv arms | tg | up to +30% if gemv-bound `[D]` | bench only | none |
| 5 | Close the driven-vs-tile GEMM gap: A-resident staging (one `stage_a` per layer input, not per projection) | pp | **+40-70%** `[M]` portfolio P1 estimate; the 117k profile shows ~10 TF/s driven vs 48-63 tile | funded kernel project | none |
| 6 | Profile the gdn bucket at `af4103280d`, then chunkwise-parallel GDN scan | pp | ~+15-24% `[D]` at 8k; less at depth | real kernel work | free `vh=48` vs `vh=24` bench test first |
| 7 | MMA verify attention at depth (T-20261129-01) | tg @depth | recovers most of −30% @117k | port, brief + gates written | re-anchor off fake-depth |
| 8 | `kChunkRows` / `GDN_CHUNK_MAX` 512 → 1024 | pp | ~+7% `[D]` (halves rounds + per-chunk overhead) | +~216 MB/card scratch `[D]` from `ChunkActs` | tight at 262,144 ctx; the qwen35moe sibling hit a GEMM `invalid argument` at M=1024, so the cap may be a kernel limit, not VRAM |
| 9 | Fuse `axpy`+`rms_norm` into `round_chunk_pair` | pp | ~1.2% `[D]`, −192 launches per 8k prompt | small | none |
| — | ~~NVFP4 for the FP8 attention/GDN planes~~ | ~~tg~~ | retracted | — | `wontdo/20261204_nvfp4-attention-gdn-planes.md` |

Sequencing note: 1 and 2 are both default flips gated on rulings, and **2 changes the placement**,
so a flip of 2 invalidates the anchor rows for 1. Run 1's quality gate at the split setting that
will ship, not at today's default, or the gate is measuring a configuration nobody will run.

Cheap-first ordering if only one thing gets done this week: **3 then 4** — both are measurement,
neither needs a ruling, and 4 tells us whether the 33% spec gap is a kernel or a bookkeeping cost
before anyone writes a kernel.
