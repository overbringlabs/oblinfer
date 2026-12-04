---
id: L-20261204-07
date: 2026-12-04
areas: [qwen38, gates, process, correctness]
rule: A correctness gate that only ever runs under an env pin validates the pin, not the product. Run the ids gates on the shipped default, and re-run them when the kernels underneath change — a margin measurement is a snapshot of the build that produced it.
---

# The shipped default was carrying the ids failure the gates were run to prevent

`QWEN38_GDN_SPLIT` was opt-in from 2026-12-02 until 2026-12-04. Every Wave 1-3 gate row in
`PROGRESS.md` — the streamhashes, the margins, the `ALL PASS` / `first diverge: -1` lines, the
51.8 tok/s @117k — was measured **with the flag pinned on**. The product ran with it off.

On 2026-12-04, gating the flip, `model_qwen38_spec_depth` was run on **both** configs of one build
(head `aecc7a3391`, real 116,984-id session, gen 64, chain 4):

| window | greedy ON vs OFF | spec vs greedy, split ON | spec vs greedy, split OFF |
|---|---|---|---|
| 2k / tail / mid | identical | identical, `first diverge: -1` | identical |
| **ses 116,984** | **identical** | **identical, PASS** | **FAIL, `first diverge: 5`** (reproduced twice) |

The **unsplit** configuration — the one every user was running — diverges from its own greedy
reference at 117k. Index 5 is the same `w-ses4 diverge@5` signature that
`lessons_learned/20261202_pinned-env-hides-shipped-default.md` recorded and that commit `3293a42`
was believed to have fixed. It *was* fixed — for the split configuration, which is what the gate
battery ran. The default kept the bug for two more days of green gates.

## The second half: the blocking decision's premise had silently inverted

`decisions/20261203_gdn-split-stays-opt-in.md` held the split opt-in *specifically because* the
flagged config was measured to flip spec-vs-plain at two deep razor slots (mid-60k L+35 margin 0.003,
ses-117k L+5 margin 0.12) while the default sat clean. On head that is **backwards**: mid is clean in
both configs, and the ses divergence is on the unsplit side.

Nothing was mis-measured in December's battery. Waves 1-3 then changed the split path's numerics
underneath the ruling — the 96-block `gdn_step_24_kernel`, chunkwise WY GDN, wide-chunk
`fill_cache_batch`, the bf16 DMA wire — and nobody re-ran the margin battery, because the ruling was
already filed and the flag was still opt-in. **A margin measurement is a snapshot of the build that
produced it.** A decision whose evidence is a numeric margin decays every time the kernels move, and
nothing in the ledger signals the decay.

The flip was ruled on a speed argument (+4.9% tg) and then turned out to be a correctness fix. Had the
battery been re-run before the ruling, the decision would have been trivial and two days earlier.

## Rules extracted

1. **Run the ids gates unpinned at least once per milestone.** L-20261202 rule 2 already says this for
   default flips; this is the same rule with a correctness consequence instead of a speed one. A green
   battery that only ever ran under a pin is not evidence about the product.
2. **When a flag changes the placement or the numerics, both arms are configurations.** Gate both, or
   state explicitly which arm the gate covered. `model_qwen38_spec_depth` costs ~4 min at 117k; running
   it twice is cheaper than shipping a divergence.
3. **Attach a re-verification trigger to any decision whose evidence is a margin.** "Reopen if the
   kernels under this change" is a real trigger and belongs in the decision body next to the numbers.
   D-20261203-02 had two reopen triggers, both about *new information arriving*; neither covered
   *existing information going stale*.
4. **A red gate nobody reads is worse than no gate.** `kernels_qwen38_gdn_split` had been 40/4 since
   Wave 1 (T-20261204-07). Because it was red for an unrelated structural reason, its output was easy
   to discount — and it sat in the same battery that was silently not covering the default.

## Related

Third instance of the pinned-env class in this pack, and the only one that was a correctness failure
rather than a mislabelled speed number: `20261202_pinned-env-hides-shipped-default.md` (chunk width),
R-20261204-01 Finding 1 (`QWEN38_CHUNK_MODE=FAST` pp headlines), Finding 11 (tg @117k headlines).
See also `20261204_a-standing-decision-can-outlive-its-premise.md` (L-20261204-04) — same decay
mechanism, different object: there a decision's description of the code went stale, here its
measurement did.

The structural fix is cheap and is now lever 9 of R-20261204-01: have bench and serve **print the
effective configuration at startup** (GEMM mode, GDN split, rounds/token, splits). The bench already
prints `splits` and `rounds/token`, which is how the 352-vs-256 discrepancy got caught; extending it
to the other two flags would have surfaced all three findings without an investigation.
