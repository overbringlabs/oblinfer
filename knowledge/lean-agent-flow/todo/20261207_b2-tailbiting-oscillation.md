---
id: T-20261207-13
date: 2026-12-07
status: parked
trigger: funding of a seal2/seal3 rung (D-20261207-09 deferred them; seal4 is the funded rung).
areas: [inkling, numerics, quality]
question: What is the right tail-biting encoder for b in {2, 3}, where the window spans >= 4
  symbols and the head-anchored iteration can oscillate?
resolution: the reference now uses the EXACT per-init enumeration over the reduced symbol
  trellis (seal_ref.h, S2-spec) - no iteration at any b; b=2 measures 1.865 eff-bits with
  tail/body parity. The only remaining question is device cost at b=2 (x4 passes, ~+8% prefill
  TTFT), not correctness.
---

# b=2/3 tail-biting: iteration converges for b>=3 on fixtures, b=2 oscillates ~4% of rows

Measured (S1 contract test, 24 Gaussian rows each): b=4 fixed point 24/24, b=3 24/24, b=2 23/24;
b=2 tail/value distortion runs ~4.9x the body when the boundary path is not closed (b=4: <1.5x).
The paper's served frame ships b in {2,4} fused kernels with bit-identical whole-block results, so
a deterministic exact scheme exists for b=2 - candidates, in cost order:
1. more rounds (8 -> 16): may just oscillate longer;
2. head enumeration with early exit (2^(L-b) = 256 passes for b=2): exact, ~5x the current cost,
   acceptable for pack-at-prefill volume, NOT for per-step seal;
3. two-sided centered padding (paper App. H.1 "12-step boundary padding"): pad BOTH stream ends
   from a provisional coding, one DP, then re-anchor - probably what the reference kernel does.
The encode_row contract (seal_ref.h) returns a negative cost when no fixed point was reached, so
the gate and any future device-vs-reference diff see it immediately. seal4 (the funded rung) is
unaffected - it converges every row.
