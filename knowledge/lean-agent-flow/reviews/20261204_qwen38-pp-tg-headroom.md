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

**What is genuinely missing is a quality gate — and qwen38 has no instrument for one.** This turned
out to be a bigger gap than the investigation expected:

- `native/tests/prefill/test_prefill_quality.cpp` is the harness that justified the inkling flip
  (D-20261204-01): 16 direct `T=512` prefill checkpoints at positions 512..8192, plus a 256-token
  teacher-forced decode after a production chunked prefill, measuring NLL/PPL, mean KL, top-1/top-5
  and the DSpark tap `rel_rms`. But it includes `model/prefill.h` and `model/runtime.h` — **inkling's**
  headers, not `arch/qwen38/model/...`. It cannot be pointed at this pack; it is a recipe to port,
  not a binary to run.
- Every existing qwen38 gate is either **bitwise/ids** (`model_qwen38_load`,
  `model_qwen38_spec_depth`, `kernels_qwen38_gdn_chunk_bits`, the streamhash rows) or **host-side
  codec error** (`test_qwen38_mtp_fp8_quality.cpp` — explicitly "Host only — no CUDA, no model
  files", exercising the e4m3 encoder against a nearest-code reference). **None of them measures
  perplexity or KL on real weights.**

So the honest cost of lever 1 is *port the quality harness, then run it*, not "gate only". That also
means `QWEN38_MTP_FP8` (Finding 7's drafter-quantization idea) is currently un-gateable end-to-end
for the same reason, and any future quantization flip on this pack inherits the gap.

`lessons_learned/20261204_quality-gate-before-default-flip.md` (**L-20261204-01**) is the canonical
statement of why the port is worth it: a single 8k slice showing 100% top-1 / 256-of-256 top-5 still
hid a 3.3% near-tie flip class that only the multi-slice, decode-after-prefill gate exposed. The
decode half is the part that matters most for FAST — a prefill-path error is amplified through the KV
cache and the GDN conv state into every later token. Filed as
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
removed 16 rounds/token and is now unconditional — `chunk.cu:396` "ZERO exchange round here!"). Use
the constants; the doc numbers are `[S]`.

**OUTCOME 2026-12-04: flipped to default ON** (Isaak's ruling; D-20261204-03 supersedes
D-20261203-02, commit `aecc7a3391`). Gated on head and re-measured — see Finding 11 for the numbers
and `decisions/20261204_gdn-split-default-on.md` for the battery. The headline is that the gate
run **inverted the ruling's premise**: on head it is the *unsplit* config whose spec stream diverges
from greedy at 117k (`first diverge: 5`, reproduced twice), while the split config is clean at all
four windows and greedy is bitwise-identical across both. The flip therefore fixed a live ids-contract
failure on the shipped default rather than trading ties for speed. Lesson L-20261204-07.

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

**Hypothesis test — cheap but not zero-code.** I checked the harness rather than assuming it:
`test_qwen38_gdn_chunk_bits.cpp` has a `--bench` arm (`:185`) that prints µs/layer **and** an
`48L*229` projection to 117k, but it **hardcodes `vh = 24`** (`:114`). The `vh = 48` instantiation
(`S::LIN_VALUE_HEADS`, `:197`) exists only in the *bitwise* arm, which does not time anything. So the
96-block vs 192-block comparison needs a timing arm added for `vh = 48` — roughly ten lines beside
`run_bench`, not a config flag. Still the cheapest discriminator available, and it must come first:
if per-head cost is flat between 96 and 192 blocks, the kernel is dependency-bound rather than
occupancy-bound and the scan rewrite below is waste.

**Lever if confirmed:** chunkwise-parallel two-pass scan. The only cross-chunk dependency is the
`[128 × 128]` state per (key head, value head). Pass 1 computes per-chunk local deltas in parallel
**over the chunk axis** (96 → 1,536 blocks), a serial prefix scan over 16 chunk-states, pass 3 emits
outputs in parallel. Also note `gdn_recurrent_chunk:797-801` gates WY on `n >= 128`, so a prompt
whose final chunk is < 128 rows silently falls back to the scalar `gdn_chunk_kernel` (468 vs 284
µs/layer `[M]`).

---

## Finding 4 — the bucket split is depth-dependent, and the driven GEMM rate is ~5× below the tile rate

Measured 117k stage profile `[M]` (`QWEN38_CHUNK_TIME`, whole-process ms, 3,656 chunks; portfolio
probe slice Q1, 2026-12-03):

**Read the chunk count before reading the table.** 3,656 chunks over ~117k tokens is **32 rows per
chunk**. Today's default is `kChunkRows = 512` (`decoder.h:84`), which would be ~229 chunks — the
number the GDN bench itself projects (`48L*229`, `test_qwen38_gdn_chunk_bits.cpp:171`). And at
n = 32 the WY tensor-core scan is **not even selected**: `gdn_recurrent_chunk` gates it on
`n >= 128` (`batch_gdn.cu:797-801`), so this profile's `gdn` bucket is the *scalar*
`gdn_chunk_kernel` at 32-row width with per-launch overhead on every one of 3,656 calls.

So this table describes a **narrow-chunk, scalar-GDN, F16-GEMM build** — three waves and two
chunking regimes behind `af4103280d`. It is `[S]` in the strongest sense: the buckets are not
comparable to today's engine, only the *shape* of the argument survives.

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

**Measured update (2026-12-04 A/B, `/home/tisaak/qwen38-par/splits-ab/`).** The bench load line gives
the weight bytes directly — `11226 + 11226 MiB arenas, 1861 tensors placed, 23.54 GB crossed,
333 vision skipped` — so the roofline no longer has to be estimated from a parameter count:
**11,226 MiB = 11.77 GB/card**, i.e. 13.13 ms/token at 896 GB/s before any KV. Against the measured
default arm:

| depth | measured ms/tok | weights-only floor | % of peak |
|---|---|---|---|
| 8,192 | 14.74 | 13.13 | **89%** |
| 32,768 | 15.97 | 13.13 | 82% |
| 117,000 | 20.30 | 13.13 | 65% |

Including KV (Finding 8) lifts 8k to 90% and 117k to 73%. **So greedy n=1 decode is within 10% of the
DRAM roofline at 8k** — the header claim holds, and the earlier "1.11-1.47×" range was too generous
at the shallow end. Everything above 8k is the KV term, which is Finding 8's subject and is worth at
most 1.37×.

Conclusion: **greedy tg is close to its bandwidth wall at serving depths.** The lever portfolio carries
a measured anchor: `batch_gemv` at n=1 runs **410 GB/s against 556 GB/s** for the same kernels at
higher n `[M]` (row T1, "batch-gemv n=1 lag … geometry rework") — but at 89-90% of roofline there is
little room for that lag to cost, so **re-price T1/T4 against this table before funding either**; the
410/556 figures are `[S]` and predate the vectorized 16-col/lane GEMV. Row T4's "~0.6 ms/token
ceiling" is consistent with the 1.4 ms of slack at 8k, not with a large win. Both remain
accuracy-free, and both are now small.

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
2. **GDN snapshot/restore per round** (`generator.cpp:223` `dr.snapshot_rows(p, k)`, `:255`
   `dr.restore_rows(p, w)`; the bodies are `mtp.cu:540` and `:561`). State = 48 layers × 24 heads ×
   128 × 128 f32 ≈ 75 MB/card; k=4 snapshots ≈ 300 MB of D2D per round ≈ 0.8 ms `[D]`. Real, not the
   whole gap.
3. **Device-wide syncs inside the spec loop.** `cudaDeviceSynchronize()` appears at
   `generator.cpp:237`, `:258` ("drain the verify window before the replay (slot pairing)") and
   `:273` — i.e. up to three full device drains per round, each idling both cards until the slowest
   stream lands. On a two-card TP step where the exchange ring already serialises the pair, a
   device-wide drain is strictly worse than the per-stream wait it replaces. Cheapest of the three
   suspects to settle — but note the obvious instrument is a trap: `QWEN38_STEP_TRACE` itself
   disables the batch graphs (`decoder.cu:216`), so it times a different path than the one that
   ships. Use nsys, or add timestamps around the three syncs.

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

## Finding 8 — the −30% tg at depth is not KV bandwidth; the live lever is a split count that ignores depth

greedy 74.4 @1k → 73.0 @8k → **51.8 @117k** `[M]`, i.e. 13.44 → 19.30 ms/token, **+5.9 ms**.

KV read at 117k with the shipped cache types (`decoder.cu:210-211`: K `q8_0`, V `q4_0`) = 16 full
layers × 2 KV heads/card × 256 dim × 117,000 positions × ~1.59 B ≈ **1.52 GB/card** → **1.7-2.0 ms**
at 762-896 GB/s `[D]`. So the deep decode attention runs at roughly **1.52 GB / 5.9 ms ≈ 258 GB/s =
29% of achievable DRAM bandwidth**. KV streaming does not explain the depth loss; the kernel's
efficiency at depth does.

### The MMA verify lever already landed — T-20261129-01 is stale at 🔴

`todo/20261129_mma-verify-kernel.md` asks for a port of qwen35moe's `attn_mma.cuh`. **That port
exists and ships default-ON.** `kernels/batch/attn_mma.cuh` is the local copy (its header records
why it stays a copy: the two packs have different softmax state shapes, so a shared extraction is a
third abstraction nobody has paid for), `batch_verify_mma_kernel` is at
`kernels/batch/batch_attn.cu:910`, and `mma_shape()` (`:1356-1366`) carries the verdict:

> `2026-12-01 re-anchor verdict: mma ON by DEFAULT (opt-out QWEN38_MMA_OFF)` … measured mma/pair at
> 23 splits: **0.652 @16384, 0.675 @32768, 0.774 @65536, 0.762 @131072, 0.762 @262144** — the win
> holds at every depth, L2-resident included.

It applies to `n ∈ [3,4]` with `pos0 + n >= kVerifyMmaDepth` (16384). The four-query shape beside it
stays **off** by default (`QWEN38_VERIFY_SHAPES`) because it breaks width-bitwise identity — correctly,
and it is not a lever. An earlier draft of this review proposed the MMA port as open work; that was
wrong, and this section is the correction.

### The splits lever: MEASURED AND REFUTED (2026-12-04, supra)

An earlier draft of this review claimed `splits_at()` discarding its `pos` argument
(`model/decoder.h:414`: `int splits_at(int /*pos*/) const { return attn_splits_; }`) was leaving
1.47× on the table for n=1 decode and the drafter, worth "51.8 → ~68 tok/s". **That was wrong, and
the A/B refutes it.** Run on supra, `model_qwen38_bench`, gen 64, greedy n=1, both cards, flock per
run; logs in `/home/tisaak/qwen38-par/splits-ab/`:

| depth | splits | GDN_SPLIT | tok/s | ms/tok | rounds/tok |
|---|---|---|---|---|---|
| 117,000 | 23 (wave rule) | off | **49.3** | 20.30 | 352 |
| 117,000 | 23 (repeat) | off | 49.3 | 20.30 | 352 |
| 117,000 | 23 (explicit pin) | off | 49.2 | 20.32 | 352 |
| 117,000 | **70** | off | 48.7 | 20.53 | 352 |
| 117,000 | **70** (repeat) | off | 48.7 | 20.55 | 352 |
| 117,000 | 23 | **on** | **51.7** | 19.33 | **256** |
| 117,000 | 70 | **on** | 51.1 | 19.58 | 256 |
| 32,768 | 23 | off | 62.6 | 15.97 | 352 |
| 32,768 | **70** | off | 61.0 | 16.40 | 352 |
| 8,192 | 23 | off | 67.9 | 14.74 | 352 |
| 8,192 | **70** | off | 65.4 | 15.28 | 352 |

Run-to-run variance is under 0.1% (20.30/20.30, 20.53/20.55), so these deltas are signal.

**`QWEN38_SPLITS=70` is slower at every depth, and the loss grows as depth shrinks:** −1.2% @117k,
−2.6% @32k, −3.7% @8k. That is the signature of combine-pass overhead dominating once there is less
KV work to partition. The explicit-23 pin reproducing the wave-rule default (49.2 vs 49.3) confirms
`min(sm_count_/3, kMaxSplits)` = 23 is what ships.

**Why the review got it wrong:** the 0.912 ms @70 vs 1.336 ms @23 sweep quoted in
`batch_attn.cu:1352-1355` was measured on the **n=4 MMA verify** shape — and that path *already*
receives 70 through `attn_splits_deep_` (`decoder.cu:1566`, `:1660`). Applying an n=4 MMA measurement
to the n=1 FFMA decode path was the error. The two paths are routed to their own separately-measured
optima, so `splits_at()` ignoring `pos` is **not a defect** — it is dead parameter, not a bug. The
lever is closed; do not retry it without a new measurement on the n=1 shape.

**What the depth ladder does establish.** Weights are **11,226 MiB/card** (measured, from the load
line: `11226 + 11226 MiB arenas, 1861 tensors placed, 23.54 GB crossed, 333 vision skipped`). With
KV at ~1.52 GB/card @117k and ~0.10 GB/card @8k, the roofline is:

| depth | measured | (weights+KV)/896 GB/s | % of DRAM peak |
|---|---|---|---|
| 8,192 | 14.74 ms | 13.25 ms | **90%** |
| 117,000 | 20.30 ms | 14.83 ms | **73%** |

So greedy n=1 decode is at 90% of the DRAM roofline at 8k — essentially done — and 73% at 117k. The
whole remaining depth prize is **5.5 ms/token, i.e. at most 1.37×**, not the ~1.5× previously
claimed, and splits do not touch it. It is the deep attention inner loop (per-element q8_0/q4_0
dequant, band windows, combine) running at ~255 GB/s effective. Finding that needs an ncu profile of
the n=1 decode attention at depth, not another config sweep.

**Caveat on deep numbers generally:** the ~87 ms verify-round figure in T-20261129-01 was taken under
`QWEN38_FAKE_DEPTH` uniform-softmax filler, which the gap synthesis says drags alpha 0.82 → 0.58.
This A/B is also fake-depth — sound for *timing* a work-partitioning change (the kernels touch the
same bytes regardless of cache content, and the GDN-split arm's 51.7 lands within 0.2% of the
real-session 51.8 recorded in `PROGRESS.md`), but **not** valid for spec acceptance, which needs the
real 116,984-id session.

---

## Finding 9 — ledger discrepancies found and fixed this turn

| # | discrepancy | action |
|---|---|---|
| 1 | `decisions/20261203_gdn-split-stays-opt-in.md` and `decisions/20261203_spec-gate-tolerance-based.md` **both carried `id: D-20261203-01`**, and six live references resolved ambiguously | GDN-split renumbered to **D-20261203-02**. The spec-gate ruling keeps -01 because it is commit-tied (`9ad97b9`) and git history is immutable. Live inbound refs updated: handover plan §4 flag table + §8 queue, lever portfolio T2 row + Q3 unify_probe row, ship-bar todo `resolved_by`. `PROGRESS.md` ~line 246 and the **closed** `plans/20261202_gdn-head-split.md` STATE line deliberately keep the old id — the journal is never rewritten; the renumber note in the body lists them. |
| 2 | D-20261130-01 status *standing* while its stated default (Ffma) is false and its blocking contract is retired | Dated annotation appended; ruling text untouched (a reversal is a new decision and belongs to the owner). Re-filed as `todo/20261204_qwen38-fast-default-gate.md` 🟡 (T-20261204-04) + `TODO.md` row. Lesson L-20261204-04. |
| 3 | D-20261130-01 front-matter had **no terminating `---`** — the index generator parses it as YAML, so `decision:` and `follow-up:` were being read out of an unterminated block | Closed by the same annotation edit. |
| 4 | "rounds/token 384→288" in `todo/20261203_gdn-split-ship-bar.md` and the lever portfolio vs the code constants 352→256 | Corrected here (Finding 2) and in the D-20261203-02 renumber note. The doc numbers predate the Wave-1 QGate head split, which is now unconditional. |
| 5 | `todo/20261128_bf16-wire-decision.md` prices the decode wire as byte-bound at 4.3 ms / 31.7 MB per step — internally inconsistent (31.7 MB at 15 GB/s is 2.1 ms) and contradicted by `bench_exchange` (flat in payload) | Dated annotation appended to the body: the term is latency-bound, dtype cannot halve it, and the round-count lever (D-20261203-02) is the live one. `TODO.md` row amended with a "re-price first" note. Ruling/park status left to its owner. |
| 6 | `native/src/arch/qwen38/README.md` declared "Scaffolding only" and listed GDN kernels, full-attention kernels, dense MLP, MTP head, tokenizer, residency and the `model/`+`kernels/` CMake targets as **"Not implemented yet"**; its Build wiring claimed `oblinfer` builds `--fake` only and `oblinfer-validate` does not build | Rewritten from the actual tree (Finding 10). |
| 7 | Same README's build commands used `-DOBLINFER_XARCH_PACK` / `-DOBLINFER_XQWEN38_SHAPE` — **neither variable exists**; the real ones are `OBLINFER_ARCH_PACK` (`native/CMakeLists.txt:83`) and `OBLINFER_QWEN38_SHAPE` (`src/arch/qwen38/CMakeLists.txt:5`). Passing the artefact name configures silently and builds Inkling. | README corrected, with the trap spelled out. **Not fixed:** the same artefact survives in the comment at `native/CMakeLists.txt:81` — that file is dirty under the `vision-impl` claim, so it is flagged here rather than edited. |
| 8 | Three of this turn's own new ids collided with concurrently-filed ones: `L-20261204-01` (vs `20261204_quality-gate-before-default-flip.md`, which D-20261204-01 cites by id), `L-20261204-02` (vs `20261204_loopcd-spec-contract-at-init.md`), `T-20261204-01` (vs `20261204_rebrand-config-env-migration.md`) | **Mine renumbered**, theirs kept: wave-3 lesson → `L-20261204-03`, stale-premise lesson → `L-20261204-04`, FAST-gate todo → `T-20261204-04`. Inbound refs updated in `PROGRESS.md` and this review. Resolves the ambiguity that `reviews/20261204_qwen35moe-pp-tg-headroom.md:145-148` independently flagged. |
| 9 | Two older collisions with **no ambiguous citations**: `L-20261128-01` (`lazy-module-load-behind-spin-round` vs `reference-mechanism-attribution`) and `T-20261128-01` (`graph-undershoot-host-sync` vs `prefill-gemm`) | Fixed. Both `L-20261128-01` citations (`PROGRESS.md:473`, `plans/20261127_qwen38-27b-handoff.md:26`) mean "toggle the mechanism and measure", i.e. `reference-mechanism-attribution` keeps it; `lazy-module-load-behind-spin-round` → **L-20261128-04**. Neither T- file is id-cited; `graph-undershoot-host-sync` keeps -01, `prefill-gemm` → **T-20261128-04**. |
| 10 | Four further collisions **left untouched on purpose**: `P-20261202-03` (inkling-ep-verify-switch vs lfm3-speed-levers), `P-20261203-01` (beat-llamacpp_lever-portfolio vs lfm3-beat-llamacpp), `P-20261204-01` (nemotron_h-pp-tg-levers vs vision-support), `R-20261203-01` (inkling-perf-scouts vs llama-pp-race-audit) | **Reported, not fixed.** Every one has live inbound references, including an active `IN_FLIGHT.md` claim block (`vision-impl` cites `P-20261204-01`) and released blocks citing `P-20261203-01` / `R-20261203-01`. Renumbering would require rewriting other agents' claim blocks, which the coordination kernel forbids. Needs an owner-pass over the id allocator — the root cause is that ids are hand-assigned per file with no registry, so concurrent agents collide by construction. |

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

## Finding 11 — the tg @117k headlines were also a pinned arm (RESOLVED for tg, 2026-12-04)

Finding 1 established that every **pp** headline is the env-pinned `FAST` arm. The 2026-12-04 A/B
shows the same on the **tg** side. Measured, default config, greedy n=1 @117k: **49.3 tok/s**. With
`QWEN38_GDN_SPLIT=1`: **51.7 tok/s**. `PROGRESS.md` records greedy @117k as "51.1 → 51.8 tok/s" —
and Wave 1's entry labels that whole block `QWEN38_GDN_SPLIT=1`. **The recorded 51.8 is the flagged
arm; the product is 49.3.**

That matters because the bar is 49.90: `PROGRESS.md` and the handover both claim qwen38 tg @117k
beats llama.cpp's spec-on 49.90 *raw* ("raw greedy 43.4 → 51.2 tok/s (+18%, beats llama.cpp spec-on
49.90 raw!)"). At the shipped default the comparison inverts — **49.3 vs 49.90 is 1.2% behind**. The
claim holds only with the env pinned. `spec k=4 125.10 tok/s` is unaffected in kind (spec still wins
comfortably) but was likewise measured flagged.

Comparability caveat, stated plainly: my numbers are `QWEN38_FAKE_DEPTH` on a pre-rebrand supra tree
(`ob-38`, built 2026-12-03 23:42), while 51.8 is the real 116,984-id session on head. Two things make
the comparison fair anyway — greedy decode *timing* does not depend on cache content (the kernels
touch the same bytes), and my flagged arm (51.7) lands within 0.2% of the recorded real-session
51.8. The A/B ratio is the finding; the absolute default figure should be re-confirmed on head
before it goes in front of anyone.

This is the third instance of the same class in this pack (`L-20261202` chunk width, Finding 1 GEMM
mode, this). The pattern is that **benchmark rows record the best arm and the ledger prose drops the
pin**, so the reported engine and the shipped engine drift apart silently. `runtime-manifest.json`
having no qwen38 entry at all is what lets it happen — there is no deploy surface where the intended
configuration is written down.

**Cheapest structural fix, independent of any ruling:** make the bench and serve paths *print* the
effective configuration (GEMM mode, GDN split, rounds/token, splits) on startup, and require every
ledger row to carry it. The bench already prints `splits` and `rounds/token` — which is exactly how
this was caught. Extending that to `QWEN38_CHUNK_MODE` and `QWEN38_GDN_SPLIT` would have surfaced
Findings 1 and 11 without any investigation.

**RESOLVED for tg the same day.** Isaak ruled the `QWEN38_GDN_SPLIT` flip; it is committed
(`aecc7a3391`, D-20261204-03) and gated on head. The honest 117k rows are now the default's own
numbers, measured on the real 116,984-id session at chain 4, gen 64:

| metric | new default | old default | llama.cpp bar | vs bar |
|---|---|---|---|---|
| **pp @117k** (real session, prefill+fill) | **1,531 tok/s** (76.4 s) | 1,163 (100.6 s) | 1,760 | **−13.0%** |
| greedy tg @117k | **51.65 tok/s** | **49.27** (measured, not derived) | 49.90 (spec on) | **+3.5%** |
| spec tg @117k | **62.73 tok/s**, E=2.20 | 62.45, E=2.36 — **stream diverges at index 5** | 49.90 | **+25.7%** |

The old default's 49.27 greedy confirms this finding's prediction to within 0.1% (it derived ~49.2
from the fake-depth ratio). The flip puts greedy above the bar and makes spec correct.

The **pp** half of this finding is now measured rather than inferred, and it is still open: the
shipped default is **1,531 tok/s at 117k, 13.0% behind llama.cpp's 1,760**, purely because
`QWEN38_CHUNK_MODE` still defaults to F16. 1,531 × the measured ~1.30 FAST/F16 ratio ≈ 1,990, which
clears the bar — so T-20261204-04 (port the PPL/KL harness, then flip) is now **the** remaining large
pp lever, and it is gated on missing test infrastructure rather than on anyone's ruling.

Acceptance decays with depth (E 3.67 @2k, 3.14 @2.1k, 2.87 @60k, 2.20 @117k), so the spec advantage
narrows at depth but never inverts. Fake-depth bench on the same build: 8k 72.6 vs 67.9 (+6.9%),
117k 51.7 vs 49.3 (+4.9%) — head reproduces the pre-rebrand A/B within 0.1% on all four arms.

The pp side of this finding is **still open**: `QWEN38_CHUNK_MODE` still defaults to F16, so the
2,814 tok/s @8k and 1,657 @117k pp figures remain the pinned arm (T-20261204-04, blocked on a
PPL/KL harness this pack does not have).

One further correction this surfaced: the banked mid-window greedy anchor `af5b3b64f791e945` was
**stale** — both configs now produce `bfc61d62dfe3f38c`. Re-anchored in the handover §5, along with a
new ses anchor `1b950e93a46cbbf2`. Anchors drift when kernels change and nothing re-checks them.

---

## Ranked recommendation

| # | lever | metric | gain | cost | blocker |
|---|---|---|---|---|---|
| 1 | Flip `QWEN38_CHUNK_MODE` default → FAST, behind a real-model quality gate | pp | **+30% @117k, +44-54% @8k** `[M]` arms | **port the quality harness first** — qwen38 has no PPL/KL instrument | stale D-20261130-01 → `todo/20261204_qwen38-fast-default-gate.md` |
| 2 | ~~Flip `QWEN38_GDN_SPLIT` default → on~~ **DONE 2026-12-04** (`aecc7a3391`, D-20261204-03) | pp+tg | **+4.9% greedy tg @117k, +6.9% @8k** `[M]` on head; rounds 352→256; **and it fixed a live spec-vs-greedy `diverge@5` at 117k that the unsplit default carried** | landed, gated | — |
| 3 | Sweep k in serving (thread `QWEN38_MTP_CHAIN` into `generator.cpp`) | tg | ~+20% `[D]` at k=6 | ~1 h | none |
| 4 | Attribute the 9.3 ms spec-round gap; A/B `vec16<1,4>` vs `<N,2>` gemv arms; check the three in-loop `cudaDeviceSynchronize` calls | tg | up to +30% if gemv- or sync-bound `[D]` | bench + nsys | none |
| 5 | Close the driven-vs-tile GEMM gap: A-resident staging (one `stage_a` per layer input, not per projection) | pp | **+40-70%** `[M]` portfolio P1 estimate; the 117k profile shows ~10 TF/s driven vs 48-63 tile | funded kernel project | re-take the profile at head first |
| 6 | Add a `vh=48` timing arm to the GDN bench, then chunkwise-parallel GDN scan | pp | ~+15-24% `[D]` at 8k; less at depth | ~10-line bench change, then real kernel work | occupancy-vs-dependency must be settled first |
| 7 | `kChunkRows` / `GDN_CHUNK_MAX` 512 → 1024 | pp | ~+7% `[D]` (halves rounds + per-chunk overhead) | +~216 MB/card scratch `[D]` from `ChunkActs` | tight at 262,144 ctx; the qwen35moe sibling hit a GEMM `invalid argument` at M=1024, so the cap may be a kernel limit, not VRAM |
| 8 | Fuse `axpy`+`rms_norm` into `round_chunk_pair` | pp | ~1.2% `[D]`, −192 launches per 8k prompt | small | none |
| 9 | Print the effective config (GEMM mode, GDN split, rounds/token, splits) at startup in bench and serve | correctness of the record | prevents the next Finding 1 / Finding 11 | small | none |
| — | ~~`QWEN38_SPLITS=70` / depth-aware `splits_at()`~~ | ~~tg~~ | **MEASURED AND REFUTED 2026-12-04**: slower at every depth (−1.2% @117k, −2.6% @32k, −3.7% @8k), <0.1% run variance. The 1.47× it was based on is an n=4 MMA-verify measurement, and that path already gets 70. `splits_at()` ignoring `pos` is dead parameter, not a bug | — | Finding 8 |
| — | ~~MMA verify attention at depth~~ | — | **already landed, default ON since 2026-12-01** (0.652-0.774× of pair at every depth). T-20261129-01 was stale at 🔴 | — | Finding 8 |
| — | ~~NVFP4 for the FP8 attention/GDN planes~~ | ~~tg~~ | retracted — softmax amplification + GDN error accumulation | — | `wontdo/20261204_nvfp4-attention-gdn-planes.md` |

Sequencing note: 1 and 2 are both default flips gated on rulings, and **2 changes the placement**,
so a flip of 2 invalidates the anchor rows for 1. Run 1's quality gate at the split setting that
will ship, not at today's default, or the gate is measuring a configuration nobody will run.

Cheap-first ordering if only one thing gets done this week: **3, then 4** — both are measurement,
neither needs a ruling, and neither needs the quality harness that lever 1 is waiting on. Lever 9 is
cheaper still and is the one that stops this class of finding recurring.

**Ceiling check, so nobody over-plans:** greedy n=1 decode is at 90% of the DRAM roofline at 8k and
73% at 117k (Finding 6/8, from the measured 11,226 MiB/card arena). The entire remaining
single-token decode prize at depth is **1.37×**, and at 8k it is ~1.1×. Real tg growth has to come
from amortization — spec depth (lever 3) and the spec-round gap (lever 4) — not from a faster n=1
step.
