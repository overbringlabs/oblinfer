---
id: D-20261208-01
date: 2026-12-08
status: ruling
areas: [serving, hardware, qwen35moe, scope]
question: Which parallelism mode is allowed on which fleet topology?
---

# No tensor parallelism on non-bifurcated topologies - turbo runs layer mode, full stop

Isaak ruled 2026-12-08 (verbatim force: "never, ever, ever"): a machine whose second slot hangs off
the chipset at x4 (the turbo class - mainstream consumer AM4/X570, no x8/x8 CPU bifurcation) must
NEVER run allreduce-based tensor parallelism. The x4 link is a permanent hardware property; TP's
per-layer wire (640 MB per 1024-row block over a x4 link) is pure cost that no schedule fully hides,
and the measured evidence agrees: TP-on-turbo LOSES pp to llama's layer split below ~45k ctx
(3,834 vs 4,147 @~27k) and its whole ~50 ms/block round-wait tax is TP-specific.

Consequences:
1. Turbo's serving profile = LAYER MODE (QWEN35MOE_SPLIT_MODE=layer, Phase 4) - one activation
   hop per block at prefill, one small hop per token at decode; no per-layer allreduce.
2. The 2b-4 deferred-consume schedule is DEMOTED: on the only topology where TP is allowed
   (supra-class x8/x8 Gen5), the rounds already wait ~4 ms/block - the schedule is worth ~1% there
   and nothing on turbo. It stays specced in P-20261207-03, unfunded, until some future
   supra-class machine shows a wire tax worth hiding.
3. The ludicrous-speedup target moves to where it always was on turbo: beat llama AT ITS OWN GAME -
   same layer-split topology, better decode (MTP spec on layer mode = Phase 4 step 5, never
   landed: "spec rollback's span-keyed recording; MTP tables on layer; graphs refused until
   role-snapshot is capture-safe") and better pp at matched wire.
4. The campaign's turbo TP rows (R-20261207-03) become the record of what NOT to ship there;
   the engine-vs-llama turbo table must be re-measured in layer mode.
