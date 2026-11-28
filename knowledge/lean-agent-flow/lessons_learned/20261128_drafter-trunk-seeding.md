---
id: L-20261128-03
date: 2026-11-28
status: standing
areas: [gpu, spec-decode]
rule: "A speculative drafter's per-round seed hidden must be the TRUNK residual of the last accepted token. Chaining the drafter's own h' across commit boundaries compounds drift and collapses acceptance (measured: 0.82 -> 1/60)."
---

# Never chain MTP h' across a commit boundary

The qwen38 spec loop measured draft1 = 1/60 live while the SAME binary's teacher-forced harness
scored the same pair form at 0.836/0.869. Cause: each round seeded its drafts from the previous
round's CHAIN hrows[a] — an approximation of the trunk state — so round N's hidden was N chained
approximations deep; only the first trunk-hopped round survived (spec5 R1 hit 4/4, then everything
after R2 died). Trunk-rooted per-round seeds (batch row a, the model's own residual after the last
accepted token) restored draft1 to 18/22 and speed 16.5 -> 46.7 tok/s with ids still exact.

Why the harness missed it: every teacher-forced chain is one hop from trunk truth by construction.
Acceptance-rate harnesses must therefore be treated as UPPER bounds; the live loop needs its own
hit-rate counter (d1n/d1hit in test_qwen38_mtp) before any speed claim. Same trap will greet any
drafter (MoE pack included) that carries hidden between verify rounds.
