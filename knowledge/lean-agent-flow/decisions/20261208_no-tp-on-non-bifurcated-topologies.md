---
id: D-20261208-01
date: 2026-12-08
status: ruling
areas: [serving, hardware, qwen35moe, scope]
question: Which parallelism mode is allowed on which fleet topology?
---

# No tensor parallelism on non-bifurcated topologies - turbo runs EP expert-residency, full stop

Isaak ruled 2026-12-08 (verbatim force: "never, ever, ever"): a machine whose second slot hangs off
the chipset at x4 (the turbo class - mainstream consumer AM4/X570, no x8/x8 CPU bifurcation) must
NEVER run allreduce-based tensor parallelism. The x4 link is a permanent hardware property; TP's
per-layer wire (640 MB per 1024-row block over a x4 link) is pure cost that no schedule fully hides,
and the measured evidence agrees: TP-on-turbo LOSES pp to llama's layer split below ~45k ctx
(3,834 vs 4,147 @~27k) and its whole ~50 ms/block round-wait tax is TP-specific.

AMENDED same day (Isaak: "look at what we do with the inkling architecture on turbo's topology";
AGENTS.md re-confirmed: both topologies are first-class, both hosts headless). This ruling's first
consequence read "turbo runs LAYER MODE, full stop" - wrong prescription. The ban is on TP's
per-layer ALLREDUCE. Inkling, the flagship, ships on turbo as EP expert-residency (decoder.cpp
expert_split_hop: experts split across the cards, the wire carries only x+ids+wts out and one FP32
partial [m,H] back - ~18 KB/token/layer at decode, overlapped behind attention as a captured child
graph; runtime.cpp: kv_split rides on EP; no allreduce anywhere). Trade-off restated:

1. Turbo's serving profile = EP (QWEN35MOE_SPLIT_MODE=ep) with the primary PINNED to the CPU-direct
   card (QWEN35MOE_DEVICES=1,0 - GPU1=x16, GPU0=chipset x4; headless now, both cards 16311 MiB, so
   the old free-VRAM-delta auto rule is a no-op). EP splits the expert bulk (22.5 GB total, ~9
   GB/card at 64/64) and replicates only dense planes (~2.2 GB/card) - fits 262k with room where
   layer mode missed by 238 MiB - and spec/MTP already ships on EP (supra's profile), the thing
   layer mode never landed (Phase 4 step 5). Layer mode stays supported and correct (now with fp8
   experts too) but is not the turbo target.
2. The 2b-4 deferred-consume schedule is DEMOTED: on the only topology where TP is allowed
   (supra-class x8/x8 Gen5), the rounds already wait ~4 ms/block - the schedule is worth ~1% there
   and nothing on turbo. It stays specced in P-20261207-03, unfunded, until some future
   supra-class machine shows a wire tax worth hiding.
3. The ludicrous-speedup target on turbo: EP + fp8 experts + spec beating llama at matched depth.
   The per-layer EP hop is ~30x smaller than TP's allreduce round and overlaps; the inkling
   precedent on this exact box is 3621 pp / 125.3 spec tg @8k. If EP decode loses to TP decode at
   shallow depth (it does: 98.5 vs 159 @2k - dense replication on the primary), the lever is the
   inkling asymmetric split (more experts on the x16 card) and spec, not a mode change.
4. The campaign's turbo TP rows (R-20261207-03) become the record of what NOT to ship there;
   the engine-vs-llama turbo table must be re-measured in EP mode.
