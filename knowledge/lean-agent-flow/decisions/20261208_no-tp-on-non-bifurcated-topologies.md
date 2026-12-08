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

Same day, two amendments, one of which the measurements then rejected - recorded so nobody re-runs
it: (a) the guard blocking the unsloth export in ep/layer was an ENGINE coverage gap, not a
checkpoint property (Isaak: "it's just data in a file") - fixed, 728c5aa + 7c9480d, gated bitwise
against the tp-megatron arm; (b) inkling's EP expert-residency precedent was taken as the turbo
shape - WRONG for qwen35moe: measured at 105k (batch prefill) EP pp 2377 vs TP 3126, and at 2k
decode EP 98.5 vs TP 159 tok/s. The EP step loop reads the FULL dense (~4.5 GB) on the primary per
token while the hop only overlaps the secondary's experts; inkling's dense is small, so its shape
does not transfer. The ruling's original prescription stands:

1. Turbo's serving profile = LAYER MODE (QWEN35MOE_SPLIT_MODE=layer) with the primary PINNED to
   the CPU-direct card (QWEN35MOE_DEVICES=1,0 - GPU1=x16, GPU0=chipset x4; headless now, both
   cards 16311 MiB, so the old free-VRAM-delta auto rule is a no-op). It halves per-card bytes
   without any allreduce (~5.6 GB/card at 262k), hops once per token like llama, and now runs the
   unsloth export (fp8 arms landed). The two open gaps: the 238 MiB fit miss at 262144 (measured
   again tonight: 579 MiB free after init, the 105k run OOMs at MAXPOS=262408 - the 512 MiB
   workspace is the soft target), and spec/MTP on layer mode (Phase 4 step 5, never landed) -
   without which layer-mode tg is hop-bound like llama's (~135 @25k) and there is no product.
   EP stays supported (correct, gated) but is NOT the turbo profile; it remains supra-adjacent
   only where a model's dense is small.
2. The 2b-4 deferred-consume schedule is DEMOTED: on the only topology where TP is allowed
   (supra-class x8/x8 Gen5), the rounds already wait ~4 ms/block - the schedule is worth ~1% there
   and nothing on turbo. It stays specced in P-20261207-03, unfunded, until some future
   supra-class machine shows a wire tax worth hiding.
3. The ludicrous-speedup target on turbo: LAYER MODE + fp8 experts + spec, beating llama at its
   own game (same hop-once-per-token shape, better acceptance). Measured 2026-12-08 at 105k,
   unsloth arm, batch prefill: EP pp 2377 / decode 98.5 @2k; TP pp 3126 / decode 159 @2k. EP
   loses BOTH rates on this box - the dense replication makes the primary read the whole ~4.5 GB
   of dense per token (10.2 ms) while TP halves it (6.3 ms); the inkling EP precedent does not
   transfer (inkling's dense is small and its profile is 48 layers of NVFP4 experts). Layer mode
   is the only shape that halves per-card bytes without an allreduce: ~5.6 GB/card at 262k vs
   the 15.75 GiB usable - it misses by ~238 MiB, and that gap is the turbo work. The spec lever
   (Phase 4 step 5) lands ON LAYER MODE, not on EP.
4. The campaign's turbo TP rows (R-20261207-03) become the record of what NOT to ship there;
   the engine-vs-llama turbo table must be re-measured in layer mode.
