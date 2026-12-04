---
id: D-20261203-02
date: 2026-12-03
status: superseded-by:D-20261204-03
areas: [qwen38, gpu, spec]
question: After the C margin battery, does the GDN head split ship as the qwen38 serving default?
---

# GDN head split stays OPT-IN (QWEN38_GDN_SPLIT=1); default path unchanged

Isaak ruled A on 2026-12-03 after the quantified battery (plans/20261202_gdn-head-split.md STATE
03:1x + 06:0x): greedy streams bitwise-equal across configs at every window; the flagged config
flips spec-vs-plain at the two deep razor slots (mid-60k L+35 margin 0.003, ses-117k L+5 margin
0.12) which the default also sits sub-0.1 at (0.037 — the documented 2026-12-01 slot). The flips
are a re-roll of the existing near-EOS tie class — the same ulp reassociation that buys
+7.6..10.4% spec tg — not a defect; ids-exact ships, so no flip.

Half 4 (buffer trims) landed on top of the opt-in path: ~460-490 MiB/card freed when spec buffers
are live (100 MiB eager-live measured at b-load; snap/ckpt/scratch classes by exact alloc math).
Plan estimate of 1.3 GB/card was high — reported as measured.

Reopen trigger: a same-family plain/verify pairing (batch1 n=1 scan == verify scan reduction,
bitwise by construction) that kills the tie-class for BOTH configs, or an explicit operator
acceptance of the re-rolled ties for the +10%. The b-m3 ship battery re-anchor rides with that
decision, not with this one.

---

## Superseded 2026-12-04 by D-20261204-03 — and the premise measured backwards

Isaak ruled the flip on 2026-12-04, which is this ruling's own second reopen trigger ("an explicit
operator acceptance of the re-rolled ties for the +10%"). The gate battery that followed then showed
**there were no re-rolled ties to accept** — and that the exposure this ruling attributed to the
flagged config actually lives in the config this ruling kept shipping.

`model_qwen38_spec_depth` run on both configs of one build (head `aecc7a3391`), real ids, gen 64,
chain 4:

| window | greedy ON vs OFF | spec vs greedy, split ON | spec vs greedy, split OFF |
|---|---|---|---|
| 2k / tail / mid | identical | identical (`first diverge: -1`) | identical |
| **ses 116,984** | **identical** (`1b950e93a46cbbf2`) | **identical, PASS** | **`5101adfe7ff3259`, FAIL at `first diverge: 5`**, reproduced twice |

So the "flagged config flips spec-vs-plain at the two deep razor slots (mid-60k L+35, ses-117k L+5)"
finding no longer holds on head: mid is clean in both configs, and the ses divergence is on the
**unsplit** side — the shipped default. The `diverge@5` index is the same `w-ses4` signature that
L-20261202 recorded and `3293a42` was believed to have fixed; it was fixed for the split config,
which is what every Wave 1-3 gate row ran under.

The likely cause of the inversion is that Waves 1-3 changed the split path's numerics underneath this
ruling (96-block `gdn_step_24_kernel`, chunkwise WY GDN, wide-chunk `fill_cache_batch`, bf16 DMA wire)
without the battery being re-run. A margin measurement is a snapshot of the build that produced it.

Greedy bitwise-equality across configs — the part of this ruling that the flip depended on for safety
— **does** still hold, at all four windows.

---

## Renumber note 2026-12-04 (R-20261204-01)

This ruling was filed as `D-20261203-01`, colliding with
`decisions/20261203_spec-gate-tolerance-based.md` (the qwen35moe spec tolerance gate), which carries
the same id. **This one becomes `D-20261203-02`**; the spec-gate ruling keeps `-01` because it is
commit-tied (`9ad97b9`) and git history is immutable. Ruling text above is untouched.

Live inbound references updated to `-02`: `plans/20261203_qwen38-architecture-handover.md` (§5 env
list, §8 queue), `plans/20261203_beat-llamacpp_lever-portfolio.md` (T2 row, Q3 unify_probe row),
`todo/20261203_gdn-split-ship-bar.md` (`resolved_by`).

Deliberately **left on the old id** (history is not rewritten): `PROGRESS.md` line ~246 and the
closed `plans/20261202_gdn-head-split.md` STATE line. Both are unambiguous in context — they are
qwen38 GDN-split rows.

Substantive note carried by R-20261204-01: the code constants for this lever are
`kRoundsPerToken = 352` / `kRoundsPerTokenSplit = 256` (`model/decoder.h:441-444`), i.e. **176 → 128
logical rounds**, not the "384 → 288" quoted in this file's own todo and in the lever portfolio.
Those numbers predate the Wave-1 QGate head split, which is now unconditional. `bench_exchange`
measures a round at **22.3 µs @3 KB → 22.9 µs @16 KB, flat in payload** — the wire is latency-bound
and round *count* is the currency, so the 48-round saving is worth ~1.08 ms/token (~+8% greedy tg),
consistent with the measured +3.6% eager / +10.4% spec tg.
