---
id: R-20261203-03
date: 2026-12-03
status: standing
areas: [inkling, serving, spec, gpu]
question: Where does inkling single-stream decode lose speed on real agentic text, and is DSpark still paying at depth?
---

# inkling decode at depth: acceptance is text, spec is not bitwise
> **Superseded in part 2026-12-05 (D-20261205-02):** §Physics and the "memory wall / ≤12% left"
> framing are retired — the 8.3 GB expert term is the M = 8 verify figure; plain M = 1 moves
> 1.84 GB over the pair (R-20261204-03 §0), giving a 178 tok/s ceiling at 53% measured. The
> ruling on DSpark is unchanged in direction (on at every depth) but no longer rests on a wall.

Same-suffix probe (identical 4 KB tail, different prefix), supra, EP 64/64 + KV 4/8 + compact hop.

## Acceptance is text-dependent, not depth-degrading

| prompt tokens | tokens/verify |
|---:|---:|
| 8,174 | 3.00 |
| 33,886 | 1.45 |
| 65,533 | 1.55 |
| 71,228 | 1.68 |
| 116,932 | 2.38 |
| 251,609 | 1.41–1.59 |

Non-monotone, so the portfolio's "acceptance degrades with context" (2.7 → 3.8 → 1.6) was a
text/corpus effect. The 6–7 banked earlier was repeat-fill. On real code the DSpark range is 1.4–3.0.

## DSpark is worth +77% at 8k and ~0% at 250k

| depth | spec | plain | gain |
|---:|---:|---:|---:|
| 8,174 | 251.1 tok/s (3.00 tv) | 141.8 | +77% |
| 251,609 | 93.7 tok/s (1.41 tv) | 93.7 | 0% |

Round cost at depth ~15 ms; plain token ~10.7 ms. A 1.4-acceptance round emits 2.4 tokens per
15 ms = 10.7 ms/token, exactly the plain rate.

## Spec decode is not bitwise with plain greedy

Greedy ids diverge: 250k at token 17 (plain `25 …`, spec `154743 …`), 8k at token 47. Always-wrong
proposals (accepted none) reproduce the **plain** ids, so the cause is the verify path's numerics
(batch rows vs the single-row step), not the drafter. Class matches the standing "verify path is not
a bitwise decode" note. Implication: spec ids are not a correctness reference; gate on plain.

## Physics

Per token at 250k: KV 4.1 GB (FP8, 8 full visits) + experts 8.3 GB over two cards ≈ 6.9 ms at the
measured streams, plus dense/head/conv → ~9.4 ms floor = ~106 tok/s. Measured 93.7. Decode has
≤12% left on this hardware.

## Lookup drafter (environment-gated, default off)

Host 3-gram suffix match proposing earlier continuations: **+21% at 250k** (113.2 vs 93.6 tok/s),
**−20% at 8k** (it displaces DSpark's better drafts). `INGINE_LOOKUP=1`. Not enabled by default.

## Consequence for the workhorse

Deep single-stream decode is at the memory wall; the remaining agentic pain is TTFT (75 s cold fill
at 250k). Prefill still has ~30–40% headroom to the ~4.7k kernel-bound ceiling, and prefix reuse is
the lever that removes repeated fill.
