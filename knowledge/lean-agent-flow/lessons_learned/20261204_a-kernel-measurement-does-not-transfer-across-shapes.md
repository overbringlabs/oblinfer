---
id: L-20261204-05
date: 2026-12-04
areas: [gpu, qwen38, perf, process]
rule: A measured number belongs to the shape it was measured on. Never apply a kernel micro-benchmark to a different n, dtype path or dispatch arm without re-measuring — and when quoting one, carry the shape in the same sentence.
---

# A kernel measurement does not transfer across shapes

`batch_attn.cu:1352-1355` records a splits sweep: *"0.912 ms at 70 vs 1.336 at 23"*, i.e. 1.47×,
with a note that the model-side wave rule should follow the SM count. Read on its own, that looks
like free throughput sitting behind `decoder.h:414`
(`int splits_at(int /*pos*/) const { return attn_splits_; }`) — the n=1 decode path and the MTP
drafter both get 23 splits while the verify path escalates to 70.

R-20261204-01 promoted that to the top cheap lever, projected "51.8 → ~68 tok/s greedy @117k", and
was **wrong**. The A/B (supra, `model_qwen38_bench`, gen 64, 11 runs, <0.1% run-to-run variance):

| depth | splits 23 | splits 70 | delta |
|---|---|---|---|
| 117,000 | 49.3 tok/s | 48.7 | −1.2% |
| 32,768 | 62.6 | 61.0 | −2.6% |
| 8,192 | 67.9 | 65.4 | −3.7% |

Slower at every depth, and monotonically worse as depth shrinks — the signature of combine-pass
overhead dominating once there is less KV work to partition.

**The error was shape transfer, in two directions at once:**

1. The 0.912/1.336 sweep was taken on the **n=4 MMA verify** shape. Applying it to the **n=1 FFMA
   decode** path assumed the partitioning behaviour carries across query count *and* across the
   MMA/FFMA dispatch arms. It does not: at n=1 there is one query row per head, so 70 splits means
   70 partial states to combine for work that 23 splits already saturated.
2. The verify path **already receives 70** through `attn_splits_deep_` (`decoder.cu:1566`, `:1660`).
   So the measured win was already banked where it was measured, and the "unadopted" remainder was
   the arm the measurement never covered.

`splits_at()` discarding `pos` is consequently a **dead parameter, not a defect** — both paths sit at
their own separately-measured optima. The code was right and the reading of the comment was wrong.

## Rules extracted

1. **Carry the shape with the number.** "0.912 ms at 70 vs 1.336 at 23" is meaningless without
   "n=4, MMA arm, 23 splits baseline, 5070 Ti". Write it as one sentence or don't write it.
2. **Check whether the win is already banked before proposing to adopt it.** One grep of the call
   sites (`attn_splits_deep_`) would have shown the verify path already gets 70, leaving only the
   n=1 path — which was never measured.
3. **A code comment's TODO is a hypothesis, not a measurement.** The comment said the model side
   "should follow the SM count … once the ids-at-depth gate can run again". The gate never ran, and
   the hypothesis was never tested on the arm it would have changed.
4. **Cheap A/B before writing the lever up.** This one cost 11 runs and 292 s of GPU, needed no code,
   and killed a projected +30% tg. The projection had already been written into a review and a
   recommendation table before it was tested.

## Related

Same class as `20261202_pinned-env-hides-shipped-default.md` (a number quoted outside the
configuration it was measured in) and `20261204_a-standing-decision-can-outlive-its-premise.md`
(a conclusion quoted outside the code it described). All three are the same failure: **evidence
detached from its context travels further than the context does.**

The same A/B also produced the positive results banked in `todo/20261129_mma-verify-kernel.md`:
`QWEN38_GDN_SPLIT=1` +4.9% greedy tg @117k (rounds/token 352→256, matching `decoder.h:441-444` and
retiring the stale "384→288"), in-situ round cost ~10 µs inside a captured graph vs the 22.3 µs
`bench_exchange` reports standalone, and weights at 11,226 MiB/card putting greedy decode at 90% of
the DRAM roofline @8k. Host guidance in `/BUILD.md`.
