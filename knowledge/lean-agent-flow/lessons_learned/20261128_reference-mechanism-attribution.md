---
id: L-20261128-01
date: 2026-11-28
status: standing
areas: [methodology, benchmarking]
rule: "Before crediting a reference engine's rate to a mechanism, toggle the mechanism and measure. A near-miss against a floor is not proof of a mechanism's contribution."
---

# Attributing a reference's throughput without measuring its on/off ratio

The handoff (§1, 2026-11-27) reasoned: llama.cpp decodes at ~80 ≈ the raw weight-pass floor (78–85),
MTP accept is 0.77, therefore speculation buys llama.cpp almost nothing, and beating it is a
kernel-side job. Priority was set on that paper argument for ~a day.

Measured 2026-11-28 (`/tmp/qwen38-ab.log`): same entry, same args, only `--spec-type draft-mtp`
toggled: 72.6 tok/s ON vs 31.3 OFF. Their 80 IS the speculation multiplier (2.3× ≈ E(n=3) at
α 0.77); their raw n=1 engine sits at ~31, below ours at 41.6 graphed.

The arithmetic flaw: 80 ≈ floor was consistent with BOTH "n=1≈80 with useless speculation" AND
"n=1≈35 with a working 2.3×" — the data the discriminator was always available for ~10 minutes of
the single inference box: toggle the feature and re-measure. Cost of the wrong branch: priority
inverted between substrate work and the verify step for a day, on a box the owner wanted back.

Rule: any claim of the form "reference X's rate comes from mechanism M" is a hypothesis, priced by
the M-off run, before it steers the plan. Write the ratio in the row next to the number.
