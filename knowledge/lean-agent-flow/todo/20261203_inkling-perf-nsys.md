---
id: T-20261203-01
date: 2026-12-03
status: done
trigger: none — shipped 2026-12-03: hop sub-batch + compact return + KV 4/8 (2722 → 3336 pp @250k)
areas: [inkling, serving, gpu]
question: Does the 113 MB/visit hop return sit on the prefill critical path, and does CS=16 run on the 70-SM pair?
---

# inkling leftover measurements

Shipped 2026-12-03: `INGINE_HOP_PARTS` default 8. 3072 median 2979→3190; 250k 2572→2722
(+5.8% pp). Decode flat. CS=16 still InvalidClusterSize.
