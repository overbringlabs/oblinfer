---
id: L-20261202-04
date: 2026-12-02
status: standing
areas: [qwen38, testing, coordination]
rule: "A committed test that no gate list runs goes stale within days and stays green in nobody's memory: every decision that changes a default-path invariant must land with re-running the host-only assertion tests (minutes), or their expected values rot into false claims about the design."
---

# The placement test lied about the round count for a day and nobody noticed (qwen38, 2026-12-02)

## What happened

`model_qwen38_placement` asserted `reductions == 408/407` — the Phase-1 arithmetic written before
R2 moved gate/up to the Output split. R2 shipped (2026-12-01, gates "green") because the gate
battery for a model wave = b-load + spec + bench rows, and the placement test was in none of them.
Two days later the half-3 sweep ran it for the first time (it being the natural home for the new
flag-path checks) and found a committed-red test — bisected clean: red already at `aca552d`,
predating the GDN plan, unrelated to it. True values: 278/277 (R2), 182/181 (GDN split).

The same read-through caught a second, worse one: half-1 had assigned `GdnNorm → Output` **beyond
its plan's touch list**, and the assignment was dead-wrong for the tensor's shape ([v_dim=128]
shared by all heads — an Output split hands each card 64 values and gated_norm reads 128). It sat
harmless for exactly one reason: the flag path was documented INERT, so nothing ran it. A flag-path
placement decision with zero assertions is a bug with a timer on it.

## The rule

1. When a change moves a default-path invariant (split axes, reduction counts, byte totals), the
   cheap host-only test that pins it runs in the SAME wave, before the expensive model gates.
   `model_qwen38_placement` is 2 seconds and no GPU: it belongs in every wave's gate list.
2. A new axis assignment gets an assertion the same commit that adds it (half 3a added the
   flag-path axis checks for exactly the set half-1 made blind).
3. "Compiled + b-load green" does not mean a path is VERIFIED — it means the inert path was not
   exercised. State which gate touched which path; a gate list is a claim about coverage.
