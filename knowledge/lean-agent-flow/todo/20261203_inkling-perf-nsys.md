---
id: T-20261203-01
date: 2026-12-03
status: parked
trigger: supra GPUs free; one nsys of a 3072-token EP64 prefill chunk, then INGINE_ATTN_CS=16 decode
areas: [inkling, serving, gpu]
question: Does the 113 MB/visit hop return sit on the prefill critical path, and does CS=16 run on the 70-SM pair?
---

# inkling leftover measurements

From R-20261203-01. Per-run flock. Isolated tree `/home/tisaak/work/ob-ink-ep` still has the
manifest-profile bench. Do not start hop-return sub-batch code until nsys says the copy is exposed.
