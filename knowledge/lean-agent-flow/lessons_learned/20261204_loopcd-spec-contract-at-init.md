---
id: L-20261204-02
date: 2026-12-04
areas: [inkling, spec-decode, api]
touches: ["native/src/arch/inkling/model/runtime.cpp", "native/apps/**"]
rule: When a new decode-time mode cannot keep its correctness contract against an existing flag, reject the combination at init with a named reason; never let it run and degrade silently mid-generation.
---

# Mode-combination contracts are enforced at init (LoopCD x DSpark)

## Symptom / risk

LoopCD contrasts the model's guided and unguided distributions during generation. DSpark verifies drafts
against the target distribution. `--loopcd logits`/`recommended` guide only the final logit distribution, so
with `--spec` the drafter would draft against *unguided* targets while acceptance compares *guided* ones:
acceptance collapses or mis-calibrates depending on margin, and the output is neither loop-CD nor plain —
the worst kind of silent degradation.

## Rule next time

- Encode the combination matrix in code at construction: `runtime.cpp` throws on
  `mode ∈ {Logits, recommended} && spec` with the reason. A CLI that fails in 100 ms teaches; a server that
  drifts in token 4,000 does not.
- Where a mode *is* compatible, say why: `--loopcd hidden` guides the hidden-state entry to the loop's
  second pass — every visit after it, prefill and decode alike, so the drafter sees the same guided state
  the target does, and the pair keeps working (and stays inside the CUDA-graph path).
- Measure the cost of each mode against its own `off` baseline on both Blackwell profiles; publish both:
  hidden costs 0% prefill and keeps spec decode (7,828 tok/s pp / 197 tok/s tg @32k, 2× RTX 5070 Ti);
  logits/recommended pay a reference coda (~11% pp, ~38% tg without spec: 6,958 / 114).

## Evidence

`native/src/arch/inkling/model/runtime.cpp:134-135` (throw), `native/tests/model/test_loopcd.cpp` (mode
parity + KL inside thinking vs answer spans), bench rows above (2026-12-03/04).
