---
id: L-20261203-04
date: 2026-12-03
areas: [inkling, spec, testing]
rule: Greedy speculative decode is not bitwise with plain decoding; never use spec ids as the correctness reference.
---

# inkling spec ids diverge from plain greedy

Same prompt, temperature 0, 250k: plain decode gives `… 146008 25 199380 …`; spec gives
`… 146008 154743 …` at token 17. At 8k they agree for 47 tokens, then diverge. Forcing proposals
that can never be accepted (anchor repeated) reproduces the plain sequence, so the flip comes from
accepted draft rows in the verify step, whose numerics differ from the single-row step.

Gate specification: a kernel or layout change is gated on **plain** greedy ids (spec off), and spec
is gated on "plain ids of the same changed build" only if the change is spec-specific.
