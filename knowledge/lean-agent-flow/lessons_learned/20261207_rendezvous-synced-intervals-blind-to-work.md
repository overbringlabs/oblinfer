---
id: L-20261207-01
date: 2026-12-07
areas: [qwen35moe, measurement]
---

# A rendezvous-synced interval cannot attribute work

The per-card stage marks said the mixer walls were EQUAL (283.5 vs 284.2 ms/block) and I wrote the
verdict: "no placement asymmetry, the skew is a protocol artifact." Wrong. The stage interval ENDS
at the allreduce round, and the round is a rendezvous: both cards' kernels complete within ~us of
each other by construction, so the interval ends are pinned together no matter how the WORK was
split. Equal walls were structurally forced and carried ZERO information. The work asymmetry was
already in the spin data the same morning (card1 waits 25.9 ms at the mixer close = card0's mixer
work is ~0.6 ms/layer longer); the wall marks could only re-derive it after subtracting the wait,
which I forgot to do until the post-fix re-probe (wait unchanged) forced the re-read.

Rules this lesson leaves behind:

1. When an interval ends at a synchronization point, its length measures the SYNC, not the work.
   Attribute work by SUBTRACTING the measured wait, or mark sub-stages that are not sync-delimited.
2. A new measurement that "contradicts" an earlier one of the same quantity is more often a
   misreading of the new one than a refutation of the old. Re-derive both before rewriting the
   verdict (the correction went into the map and PROGRESS the same day it was caught).
3. The protocol bug found in the same hunt (shared arrived counter across publish+release) was real,
   was fixed, and was NOT the skew's source. Two findings, one investigation - do not let the
   dramatic one swallow the boring one: the ~50 ms/block wait survived both.
