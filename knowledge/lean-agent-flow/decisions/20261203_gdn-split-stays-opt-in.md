---
id: D-20261203-01
date: 2026-12-03
status: standing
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
