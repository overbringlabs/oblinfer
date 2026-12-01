---
id: L-20261201-03
date: 2026-12-01
status: standing
areas: [qwen35moe, gpu, multi-gpu, state]
rule: When a mode switches a feature off by making two role fields equal, every code path that moves one of them must move both — a role gate tested as `a != b` re-opens silently the moment a reseed updates only `a`. Re-grep the `!=` gates after wiring any new consumer of a collapsed pair.
---

# The layer split's peer hop came back because a reseed moved one role, not both

## Symptom

`chunk_trunk` in layer mode died at the first chunk: `chunk x out: invalid argument`.
The copy it tried was inside `if (hop)`, and the layer split is documented to keep the
hop off for every layer ("The hop stays off for every layer of this run",
`ensure_layer_roles`). The hop was on anyway.

## Cause

The hop is gated on `dev1_ != dev0_`. `ensure_layer_roles` collapses the pair
(`dev1_ = dev0_`), `activate_layer` re-collapses it on every card switch, and
`reseed_span0` — the helper that moves the roles back to the embedding's card at the
start of each step/chunk — assigned only `dev0_ = phys_[0]`. So from the second block
on, `dev1_` still held the previous owner: the pair was un-collapsed for every span-0
layer of every following step/chunk, and `hop` read true.

The decode path survived it by accident: `fused_[1]`'s table for a layer that span 1
does not own describes no experts, so the hop's merged partial was zero and the ids
stayed right. The chunk had no such cushion — the layer split never allocates
`chunk_pinned_` (its allocation is also gated on `dev1_ != dev0_`, evaluated with the
pair collapsed), so the hop copied into a null host slot.

Two consumers of the same collapsed pair, one correct by luck and one crashing, from a
single missing assignment.

## Fix

`reseed_span0` sets `dev1_ = phys_[0]` with `dev0_`, and the comment at
`ensure_layer_roles` now names the invariant. Gate 5 re-ran with the fix: layer ids
unchanged (`1879 314 3377 13 271 71093 3237 198`), so the decode path was not relying
on the hop for its values, only wasting a round trip per span-0 layer.

## Lesson, generalized

- "Off" that is encoded as an equality between two mutable fields must be re-established
  at every write of either field. Prefer a helper that sets the pair over an assignment
  to one half.
- Before trusting such a gate in a newly wired path, grep the `!=`/`==` comparisons and
  check each one against the *current* state of the fields at that call site, not at the
  place that set them last.
- A crashing consumer is cheaper than a silently-correct one: the crash named the defect
  that the decode path had been absorbing as a zero contribution.
