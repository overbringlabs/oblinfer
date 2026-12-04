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
