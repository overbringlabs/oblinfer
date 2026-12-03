---
id: T-20261203-01
date: 2026-12-03
status: parked
trigger: none — hop-return sub-batch shipped 2026-12-03 (default 8, +5.8% pp @250k)
areas: [inkling, serving, gpu]
question: Does the 113 MB/visit hop return sit on the prefill critical path, and does CS=16 run on the 70-SM pair?
---

# inkling leftover measurements

Shipped 2026-12-03: `INGINE_HOP_PARTS` default 8. 3072 median 2979→3190; 250k 2572→2722
(+5.8% pp). Decode flat. CS=16 still InvalidClusterSize.
