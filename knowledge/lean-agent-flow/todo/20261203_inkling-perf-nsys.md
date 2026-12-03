---
id: T-20261203-01
date: 2026-12-03
status: parked
trigger: operator GO to code hop-return sub-batch (nsys confirmed 113 MB copies exposed)
areas: [inkling, serving, gpu]
question: Does the 113 MB/visit hop return sit on the prefill critical path, and does CS=16 run on the 70-SM pair?
---

# inkling leftover measurements

Measured 2026-12-03. Hop return IS on the critical path (48×113 MB D2H then H2D, 1% compute
overlap). CS=16 InvalidClusterSize. Graph-node trace breaks upload. Next code: sub-batch the
return so the two x8 links overlap. Needs an explicit GO.
