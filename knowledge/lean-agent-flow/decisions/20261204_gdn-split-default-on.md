---
id: D-20261204-03
date: 2026-12-04
status: standing
supersedes: D-20261203-02
areas: [qwen38, serving, gpu, spec]
question: Does the GDN head split ship as the qwen38 default?
decision: Yes — QWEN38_GDN_SPLIT defaults ON, `=0` opts out. Isaak ruled the flip 2026-12-04 after the
  2026-12-04 A/B, accepting the deep spec near-tie re-roll for the measured throughput. This is
  D-20261203-02's own reopen trigger ("an explicit operator acceptance of the re-rolled ties for the
  +10%"), so it supersedes that ruling rather than contradicting it.
---

# GDN head split ships as the qwen38 default

## The ruling

`placement.h:gdn_split_enabled()` flips from `return e && e[0] == '1'` to
`return !(e && e[0] == '0')` — unset now means ON, matching the house opt-out convention already used
by `QWEN38_GDN_WY`, `QWEN38_BF16_WIRE`, `QWEN38_DMA_WIRE` and `QWEN38_BATCH_GRAPH`. One reader serves
both the uploader's placement and the decoder's body math, so the two cannot disagree.

## Evidence

Measured 2026-12-04 on supra (2× RTX 5070 Ti), `model_qwen38_bench`, greedy n=1, gen 64, depth
117,000, flock per run, logs `/home/tisaak/qwen38-par/splits-ab/`, run-to-run variance <0.1%:

| config | tok/s | ms/tok | rounds/token |
|---|---|---|---|
| split off (the old default) | 49.3 | 20.30 | 352 |
| **split on (the new default)** | **51.7** | **19.33** | **256** |

**+4.9% greedy tg.** rounds/token moves 352 → 256, exactly `kRoundsPerToken` →
`kRoundsPerTokenSplit` (`decoder.h:441-444`), which retires the "384 → 288" quoted in
`todo/20261203_gdn-split-ship-bar.md` and `plans/20261203_beat-llamacpp_lever-portfolio.md` — those
predate the Wave-1 QGate head split, now unconditional. Earlier battery rows carry **+13.1% pp** and
**+10.4% spec tg**, and ~460-490 MiB/card freed when spec buffers are live.

Derived in-situ round cost: 0.97 ms over 96 deleted rounds ≈ **10 µs/round inside a captured graph**,
against the 22.3 µs the standalone `bench_exchange` reports. The graph amortizes the launch, so the
wire is count-bound and cheaper in place than the microbenchmark suggests — which is why round
*count*, not wire dtype, is the lever (`todo/20261128_bf16-wire-decision.md`).

## Accepted cost

D-20261203-02 quantified the exposure and it is unchanged: greedy/plain streams are **bitwise-equal
across both configs at every measured window**; the two deep spec razor slots re-roll (mid-60k L+35
margin 0.003, ses-117k L+5 margin 0.12), at slots where the old default itself sits sub-0.1 (0.037 /
0.23). That is the documented near-EOS / family-gap tie class, and D-20261203-01's tolerance gate
permits it — flip-distance and flip-rate are tracked metrics; only a margin break is a hard FAIL.

Isaak accepted that re-roll for the throughput. The spec streamhash anchors therefore get
**re-anchored** as part of this flip, which is what D-20261203-02 meant by "the b-m3 ship battery
re-anchor rides with that decision".

## Result of the flip gate battery (2026-12-04, head `aecc7a3391`, supra)

Built from a clean `git archive` of HEAD into `/home/tisaak/work/ob-gdnsplit` (provenance verified:
`OBLINFER_ARCH_PACK=qwen38`, `CMAKE_HOME_DIRECTORY=/home/tisaak/work/ob-gdnsplit/native`), 7 targets,
11.3 s, rc=0. Logs `/home/tisaak/qwen38-par/gdnsplit-flip/`.

| gate | result |
|---|---|
| 1 `model_qwen38_placement` | **PASS both configs** (default ON and `=0` pinned). 19.558 GB whole, 10.988 GB/span, 227 reductions |
| 2 `kernels_qwen38_gdn_chunk_bits` | **ALL PASS** (bitwise) |
| 2 `kernels_qwen38_gdn_split` | **40 PASS / 4 FAIL — PRE-EXISTING, not caused by this flip.** See below |
| 3 `model_qwen38_load` | **PASS**, split arm active (head-plane gathers), spans 11226 MiB equal, memfree 4146 MiB/span, greedy ids anchor **exact**: `2739 1822 363 313 198 262 737 307 514 198 262 8611 53029 2031 77 8` |
| 4 `model_qwen38_spec_depth` ×4 windows | **ALL PASS**, spec identical to greedy, `first diverge: -1` at every window |
| 5 `model_qwen38_chunk_audit` | **rc=0**, `seeds: batch=70243 chunk=70243 MATCH` |

### The flip fixes a live correctness failure — the premise of D-20261203-02 is inverted

`model_qwen38_spec_depth` run on **both** configs of the same build, real ids, gen 64, chain 4:

| window | depth | greedy hash (ON) | greedy hash (OFF) | spec hash (ON) | spec hash (OFF) |
|---|---|---|---|---|---|
| 2k | 2,048 | `e91d700c090ad803` | same | = greedy | = greedy |
| tail | 2,104 | `eec29f86c214d266` | same | = greedy | = greedy |
| mid | 60,048 | `bfc61d62dfe3f38c` | same | = greedy | = greedy |
| **ses** | **116,984** | `1b950e93a46cbbf2` | **same** | **= greedy PASS** | **`5101adfe7ff3259` FAIL, `first diverge: 5`** (reproduced twice) |

Greedy is **bitwise-identical across configs at all four windows**, so D-20261203-02's greedy claim
holds. Its spec claim does not, and it is now backwards: on head it is the **unsplit** config — the
one that shipped until this commit — whose spec stream diverges from greedy at 117k, at index 5. That
is the same `w-ses4 diverge@5` signature recorded in L-20261202 and believed fixed by `3293a42`. It
was fixed *for the split configuration*, which is what every Wave 1-3 gate row ran under; the shipped
default kept carrying it.

So this flip is not a speed-for-ties trade. It removes **+4.9% tg** *and* an ids-contract violation on
the production path. The "accepted cost" framing in the ruling above was written before this
measurement and is void: there was no re-roll to accept.

### Honest 117k numbers on head (real 116,984-id session, chain 4, gen 64)

`model_qwen38_spec_depth` prefills the whole real session before decoding, so the same runs give an
honest real-corpus pp row — no fake depth, no pinned GEMM mode, shipped defaults throughout:

| metric | new default (split ON) | old default (split OFF) | flip gain | llama.cpp bar | vs bar |
|---|---|---|---|---|---|
| **pp** (prefill + MTP fill, 116,984 ids) | **1,531 tok/s** (76.4 s) | 1,163 (100.6 s) | **+31.6%** | 1,760 | **−13.0%** |
| pp @60k (60,048 ids) | **1,677 tok/s** (35.8 s) | 1,246 (48.2 s) | **+34.6%** | — | — |
| **greedy tg @117k** | **51.65 tok/s** | **49.27** | +4.8% | 49.90 (spec on) | **+3.5%** |
| **spec tg @117k** | **62.73 tok/s**, E=2.20 | 62.45, E=2.36 — **but the stream is wrong** | — | 49.90 | **+25.7%** |
| rounds/token | 256 | 352 | −27% | — | — |

Three things worth stating plainly:

1. **The pp gain from this flip is far larger than the +13.1% in the old battery** — +31.6% at 117k,
   +34.6% at 60k. The old figure was taken at a different chunk width and build; this is head,
   real corpus, shipped defaults.
2. **The old default's greedy tg was 49.27 tok/s — below the 49.90 bar**, exactly as R-20261204-01
   Finding 11 predicted from the fake-depth A/B. The flip puts it above (+3.5%).
3. **pp is still 13% behind llama.cpp at the shipped default**, because `QWEN38_CHUNK_MODE` is still
   F16 (Finding 1 / T-20261204-04). 1,531 × the measured FAST/F16 ratio of ~1.30 lands near 1,990,
   which would clear the 1,760 bar — but that flip needs the PPL/KL harness this pack does not have.
   This is now the only large pp lever left, and it is gated on infrastructure, not on a ruling.

Spec throughput is essentially unchanged by the flip (62.73 vs 62.45); the split-OFF arm's higher
nominal E (2.36 vs 2.20) is not a win — it is measured against a stream that has already diverged from
greedy at index 5.

Fake-depth bench on the same build, for cross-checking against the pre-flip A/B: 8k **72.6** vs 67.9
split-off (+6.9%), 117k **51.7** vs 49.3 (+4.9%). Head reproduces the pre-rebrand `ob-38` A/B to
within 0.1% on all four arms, so that A/B was sound.


**Anchor maintenance:** the banked mid greedy anchor `af5b3b64f791e945` is **stale** — both configs
now produce `bfc61d62dfe3f38c`. Re-anchored in `plans/20261203_qwen38-architecture-handover.md` §5,
which also gains the ses anchor `1b950e93a46cbbf2`. The 2k and tail anchors were unchanged.

### Gate 2's four failures: pre-existing, structural, and not blocking

`kernels_qwen38_gdn_split` fails `eager step out/state card 0/1 bitwise` (40 PASS / 4 FAIL). It fails
**identically with `QWEN38_GDN_SPLIT=0`**, deterministically across three runs, so this flip is not the
cause. Root cause: the test asserts that `gdn_recurrent_step(v_heads=48)` and
`gdn_recurrent_step(v_heads=24)` agree bitwise (`test_qwen38_gdn_split.cpp:229-233`), but
`src/kernels/gdn/gdn.cu:190-194` routes those widths to **two different kernels** —
`gdn_step_kernel<48><<<48, kBlock>>>` and the Wave-1 `gdn_step_24_kernel<<<dim3(24,4), 32>>>` (96
blocks, warp-per-32-V-dims). Different thread mapping means different reduction order, so bitwise
equality became unsatisfiable the moment the high-occupancy variant landed.

The kernel is not wrong: the same test's FP64-oracle checks pass at rel **2.544e-06 / 6.239e-07**
(tol 1e-05), and the `steps` and `chunk` bitwise checks — which share one templated kernel across
widths — still pass. Filed as `todo/20261204_gdn-split-eager-step-bitwise-gate.md`; not fixed here
because `src/kernels/gdn/` is shared with other packs and the fix is a policy choice (relax these two
checks to the oracle bound, or make the 24-head kernel reproduce the 48-head reduction order and give
up its occupancy).

## Gate order for the flip (house discipline, `plans/20261203_qwen38-architecture-handover.md` §5)

1. `model_qwen38_placement` — host, no GPU. Both configs are covered explicitly (the test passes
   `true`/`false` to `plan_placement` rather than reading the env), so the flip cannot hide a
   placement regression.
2. `kernels_qwen38_gdn_split` parity + the gdn siblings (`gdn_chunk_bits`).
3. b-load: ids `2739 1822 363 313 198 262 737 307 514 198 262 8611 53029 2031 77 8`, determinism,
   plane provenance. `test_qwen38_load.cpp:422` branches on `gdn_split_enabled()`, so the flip moves
   it to the head-plane arm — that arm must now pass by default, not only under a pin.
4. `model_qwen38_spec_depth` at the banked windows. The test **prints** `INFO streamhash: greedy=…
   spec=…` rather than asserting, so a re-roll surfaces as a changed hash to re-anchor, not a red
   gate. Greedy hashes must be unchanged; spec hashes at the two razor slots may move.
5. `model_qwen38_chunk_audit` (seed 30653) and the 117k bench rows for **both** arms.

## Do not

- Do not read `QWEN38_GDN_SPLIT` anywhere except `placement.h`. Two readers that can disagree produce
  a model that computes garbage silently — that is why the function lives in the placement header.
- Do not report a tg or pp row without stating the arm. This flip exists partly because the recorded
  @117k figure of 51.8 tok/s was the flagged arm while the shipped default produced 49.3 — below the
  llama.cpp bar of 49.90 (R-20261204-01 Finding 11).
- Do not extend the same reasoning to `QWEN38_CHUNK_MODE=FAST`: that flip is still blocked, on a
  missing real-model PPL/KL harness rather than on a tie class (T-20261204-04).
