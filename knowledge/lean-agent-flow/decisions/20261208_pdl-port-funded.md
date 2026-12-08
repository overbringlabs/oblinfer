---
id: D-20261208-02
date: 2026-12-08
status: active
areas: [qwen4, qwen35moe, qwen38, nemotron_h, gpu, serving]
question: Fund the cross-pack PDL port (R-20261208-01 §2A / T-20261208-02 A) - scope, ordering, safety?
---

## Ruling

**Funded by Isaak 2026-12-08** ("go ahead, fund the PDL port first"). The port runs as plan
`plans/20261208_pdl-port.md`, qwen4 first, then the packs whose decode is a serial small-kernel chain
(qwen35moe, nemotron_h, qwen38). inkling and lfm3 already have it.

## Why PDL, on OUR topologies

- Decode at serving depth is a dependency-serialized chain of small kernels (qwen4 graph result: the GPU
  chain, not CPU launch, is the wall once the graph is in). PDL is the only lever that overlaps a chain's
  **weight fetches across the serial edges**: the dependent launches PSS, becomes resident while its
  predecessor still runs, streams its own weights from DRAM, and waits only before touching predecessor
  data. Measured in-tree: inkling gemv 13.7 -> 11.8 us from pre-wait weight loads alone.
- det2's P3 probe **cleared the determinism objection**: PDL-under-graph-capture was eliminated as the
  nondeterminism mechanism there (plan §P3 verdict, `plans/20261204_det2-probe-plan.md:295` - "PDL off:
  still red; the programmatic-edge class is NOT the mechanism"). PDL changes WHEN loads issue, never
  the values or reduction orders - existing determinism/bit-identity gates are the contract.

## Scope and ordering (the trade-off made explicit)

1. **qwen4 gr+qsa first** (increment 1, this decision): pack-local kernels, self-contained wrappers -
   the PDL logic lives inside `kernels/gr` + `kernels/qsa` launch wrappers, so `decoder.cu`,
   `kernels/dense`, `kernels/quant` (all live in qwen4-mtp's claim) are NOT touched. Smallest collision
   surface, real chain (5 serial launches x 80+ sub-layers with MB-scale mixers between reads).
2. Then qwen4 ple/router hop chain, then the shared gemv variants (additive functions in
   `kernels/dense`/`kernels/quant` - a cross-pack contract change, so it serializes behind qwen4-mtp's
   PR-5e release and needs their ack), then decoder glue, then qwen35moe / nemotron_h / qwen38 adoption
   with each pack owner's ack before touching their decoder.
3. **Default OFF, env-gated**: `QWEN4_PDL=1` sets the PSS launch attribute; unset = plain launches =
   byte-identical pre-PDL call graph. Device-side trigger/wait are no-ops without the attribute, so
   kernels carry them unconditionally and the gate stays in the launcher.

## Safety rules the port inherits from inkling (not reinvented)

- Trigger FIRST in every chain kernel; read predecessor-written data only AFTER the wait, via
  non-`nc` loads (a `const __restrict__` pointer earns `ld.global.nc`, which ptxas schedules ABOVE
  `griddepcontrol.wait` - the exact stale-read trap inkling documented).
- Weights/constants (invariant within a step) prefetch BEFORE the wait; the wait is FENCED
  (`pdl_wait_fenced(zero)`) because ptxas otherwise sinks the prefetch below it, silently cancelling
  the win.
- Non-chain consumers are unaffected: a PSS launch against a non-triggering predecessor degrades to
  plain stream order; a plain launch after a triggering predecessor degrades to plain stream order.
  Incremental per-kernel adoption is therefore safe - the whole chain need not flip at once.
- PSS launches capture as programmatic graph edges (CUDA >= 12.3); inkling's captured decode graph
  with PDL is the in-tree proof.
