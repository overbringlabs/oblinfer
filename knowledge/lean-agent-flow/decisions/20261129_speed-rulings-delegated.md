---
id: D-20261129-01
date: 2026-11-29
status: standing
areas: [qwen38, serving, process]
question: Who decides the remaining speed-vs-parity calls on the llama.cpp gap?
---

# Performance rulings delegated to the agent; correctness is the invariant

## Ruling

Isaak (2026-11-29): "You are the expert here. My goal is correctness (as a given) and
speed speed speed above llama.cpp." The open owner-calls on the qwen38 speed roadmap are
delegated. Correctness is not tradeable: the ids-identity discipline and the gates stay
byte-for-byte unless the operator says otherwise.

## Applied to the two pending calls, same turn

1. **bf16 exchange wire (T-20261128-02): parked behind the MMA verify.** It buys ~+5-6
   tok/s by loosening the numeric contract every downstream sum relies on; the MMA term
   is 3-5x larger and changes which term dominates. Revisit after `todo/20261129_mma-verify-kernel.md`
   lands: if the exchange term is still the biggest non-weight cost, run it behind a flag
   with a flip-rate report and decide on data.
2. **GPU counters (plan row 4): differential measurement first, ncu opportunistically.**
   Build the x-staged GEMV variant and A/B its rate at kernel scale on the local card;
   confirm the mechanism on supra if/when ncu is available there. No ms claim enters a
   ledger ahead of a measured A/B.

## Boundary

Delegation covers performance trade-offs inside existing constraints (CONSTRAINTS.md,
WONTDO.md, gates). Anything irreversible, shared-infra, or gate-weakening still asks.
