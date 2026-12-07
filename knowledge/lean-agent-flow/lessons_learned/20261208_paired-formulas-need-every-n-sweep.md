---
id: L-20261208-02
date: 2026-12-08
status: standing
areas: [testing, seal, geometry]
rule: When two constexpr formulas describe one quantity (boundary vs sealable), the consistency
  sweep must test EVERY N and BOTH predicate directions - sampled stage-points hid a 1-block
  disagreement for two days; and any device trigger that exact-matches a moving frontier is
  wrong under variable step widths - use a per-owner counter over [last, floor(target)].
---

# L-20261208-02: paired geometry formulas need an every-N, both-directions sweep

Evidence (P-20261207-05 S3b design pass, pre-integration):

1. `seal_boundary` (stage - kTail) and `block_sealable` (end <= N - kDelta) disagreed for every
   N that was not a kBlock multiple - the boundary undercounted sealed blocks by up to 1. The
   S1 sweep ran N = 1..4000 but only asserted `boundary -> sealable` (one direction) and pinned
   values at stage points (368, 383, 400, 1000), where the two formulas happen to agree or the
   assertion was guarded off. Caught when the counter-driven step trigger needed one truth.
2. `seal_step`'s exact-match trigger (`(pos - kDelta - kSink) % 16 == 0`) cannot fire when a
   verify round advances the frontier by 1..8 and rolls back between checks - boundaries get
   skipped and the read arm would consume never-sealed bytes. Fixed with per-(head, side)
   counters sealing `[ctr, sealed_blocks_at(frontier))` - monotone, idempotent, graph-safe.

Rules:
- A pair of formulas defining one region boundary must be swept against each other at every N
  in the domain, asserting BOTH `inside -> predicate` and `outside -> !predicate` (maximality).
- A device-side trigger on a frontier that moves by a variable width must be state-driven
  (counter -> floor), never equality-driven.
