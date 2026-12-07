---
id: D-20261207-08
date: 2026-12-07
status: standing
areas: [nemotron_h, testing, gates]
question: How does a whole-model contract test distinguish fp32 drift from a defect?
---

# Whole-model contract tests gate on the distribution and the next token, not on max-abs

`model_nemotron_h_prefill` compared chunked prefill against per-token `step()` and asserted
`max |Δlogit| <= 5e-2`. It read 0.10-0.18 and looked like a defect for the sole reason that nobody
had run it. Decomposed (2026-12-07):

- Kernel seed: `prefill_attn` vs `decode_attn` on the same cache and q differ by 1.6e-6 relative at
  n=128, 4.8e-6 at n=1024 - pure fp32 reassociation. New `prefill_matches_decode` in
  `kernels_nemotron_h_attn` pins it at a 1e-5 bar.
- Amplification: branch taps show layers 0-11 bit-identical, first drift at the second attention
  layer (l=12), then hidden relrms 2.2e-4 (l=19) -> 1.1e-3 (l=29) -> 2.3e-3 (l=51), smooth, ~x10 per
  attention layer, no O(1) jumps at MoE layers.

Max-abs over a 131072-entry vocab is a tail statistic several sigma above that bulk: it reported
0.18 while the bulk was 2e-3. So the gate now asserts the bulk (`logits relrms`), the ranking
(top-8 set overlap, next-token argmax) and keeps max-abs as a printed diagnostic.

## Ruling

- A cross-implementation, whole-model test gates on `relrms` of the output distribution plus the
  user-visible argmax/top-k anchor. `max-abs` on a large vocab is a diagnostic, never the bar.
- Before trusting any whole-model delta, bound each side at the kernel level: a subsystem with its
  own oracle (as attention now has) removes it from the suspect list in one measurement.
- Thresholds are derived from a measured seed and its measured amplification, never guessed; the
  comment in the test carries the numbers so the next reader does not re-litigate them.
