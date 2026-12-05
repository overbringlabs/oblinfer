---
id: D-20261204-04
date: 2026-12-04
status: standing
areas: [vision, serving, gpu, capacity]
question: Where does the vision tower live — VRAM resident, or host RAM?
---

# Vision tower: host RAM by default; KV never degrades for it

Ruling (operator, verbatim: "NEVER K4V4. NEVER. ALWAYS put the vision tower in RAM by default!"):
the vision tower's weights MUST NOT cost the language model any KV capacity, ever.

FINAL STATE (same day, after the follow-up build): the ruling is fully honored at 262k — no KV
degradation, no context cap, no vision latency tax. What made it close:

1. **cuBLASLt removed from the shared tower** (`vision/qwen3vl/gemm.cu` rewritten as a hand-written
   bf16 `mma.sync.m16n8k16` tile GEMM, 64x64x32, fp32 chain). The Lt handle's per-process context
   init (~146 MiB on card 0, which runs no Lt code at all) was the true blocker, not the graph pool
   (~139/388 MiB). The tower's stage outputs vs the torch goldens are identical to the Lt numbers to
   3 significant figures on every fixture and checkpoint; the kernels gate is unchanged.
2. **Host-RAM weights, plain malloc** (not cudaHostAlloc — pinned mappings cost ~38% of their size
   in DEVICE memory on every visible GPU).
3. **Per-request borrow from a dedicated cudaMemPool** (threshold 0), released synchronously before
   the prefill; workspace score_bytes re-priced at borrow time and capped at 96 MiB so a 2916-token
   image's workspace (was 739 MiB at the old 256 MiB cap) fits beside the arena.
4. **Boot warmup on vision-enabled q35moe boots** (`warmup_paths()`): dummy chunked prefill (chunk
   scratch + MTP fill), dummy encode + MRoPE/inject chunk path, decode + verify graphs n=2/4/8 at a
   non-zero rope_delta, then state reset. Request order is now irrelevant and the first-request
   cliff (2.2 s ttft) is gone. `QWEN35MOE_NO_WARMUP=1` A/Bs it off for gates.
5. **kVisionMaxCtx removed** — image input is advertised and served at every context.

Per-pack truth after the full audit (order matrices measured on supra):

| Pack | RAM tower | Lazy build | cuBLASLt | Boot warmup | Vision ceiling |
|---|---|---|---|---|---|
| qwen35moe | yes | yes | **gone** (hand tile GEMM) | yes (`warmup_paths`) | 262k/Q8_0, both orders green |
| qwen38 | yes | yes | **gone** (shared lib) | not needed — measured | **131k measured green on supra (serve smoke 19/19); the old "65536 ceiling" was a turbo artifact** — Chrome holds ~1.9 GB of card0 there. 262k is a footprint project, see below |
| inkling | yes | yes | stays — its **trunk's** Prefiller creates the Lt handle at boot regardless of vision, so the tower's second handle adds ~0; the rent is a trunk fact, not a vision tax | not needed — measured | 262k/Q8_0 + EP64/KV-split/DSpark, both orders green |
| nemotron_h, lfm3 | n/a — text-only architectures, no vision tower | | | | |

The order matrix: boot, one >512-token text request (forces chunk scratch + graph capture), then
colour/OCR/2916-token-image requests. q38: '20', 'Red', 'INKLING42', big described. inkling: '20',
'Red', 'INKLING 42', big described. q35moe ran the same matrix earlier (both orders). Warmup is
therefore a q35moe-specific necessity (its 421 MiB card0 slack left no room for mid-request lazy
allocs), not a general requirement — documented so nobody ports it "for symmetry".

One tolerance event, tracked per D-20261203-01: the 32k test binary's OCR fixture re-rolled from
"inkling42" to "inkle42" (a greedy near-tie downstream of the GEMM K-order change; the serve smoke
at 262k reads it exactly). The test now asserts "42" present + "inkl" prefix, with the reasoning
in-place; the serve gate keeps the exact check.

## q38 past depth: the measured plan (2026-12-04, answering "is 2x16 GB enough?")

Yes — and q38 already serves 131072 with vision on supra (serve smoke 19/19, decoder-init free
2,723 MiB/card). The "65536 ceiling" recorded earlier was measured on turbo, where the desktop
browser holds ~1.9 GB of card0; it was never an engine property. 262144 IS a footprint project,
measured: KV costs 832 MiB/card per 65k positions, so 262k leaves ~1,059 MiB/card after init
against ~1.5-2 GB of scratch + graphs + vision arena. The gap is weight placement, not physics —
llama.cpp's repack is 17.9 GiB vs this checkpoint's 20.4 GiB, and the difference is ours to reclaim:

- L1: port the real-model PPL/KL harness to q38 (filed prerequisite — q38 has no quality gate, so
  nothing quantized may flip defaults without it). **DONE 2026-12-04** (965ca65):
  `model_qwen38_prefill_quality`; zero-delta vs saved golden = KL 0.0, top1 100% both sections.
  Finding: self-generated ids slices score nll~0 everywhere — the gate runs on prose text through
  the snapshot tokenizer (`QWEN38_QUAL_TEXT`), not corpus ids.
- L2: embed_tokens BF16 -> FP8 storage: +1.0 GiB/card at 262k. It is a replicated input lookup
  table (1.94 GiB on BOTH spans — the 23.54 GB "crossed" vs 19.55 GiB text bytes is almost exactly
  the embed replication), NOT an attention/GDN plane; W-20261204-01 does not apply. Gated by L1.
  **CORRECTED 2026-12-04 (measured): the +1.0 GiB/card was wrong.** The implemented conversion
  (QWEN38_EMBED_FP8=1, 965ca65) keeps the slot's BF16 footprint — packed plane in the first half,
  rest zeroed — exactly the documented MTP technical debt, so arenas stay 11226+11226 MiB and the
  capacity win is ZERO until placement sizes the slot to the packed bytes (or embed goes
  vocab-split first — T-20261204-10 step 1, -621 MiB/card bitwise-identical, claimed by
  qwen38-ctx-step01; the two compose to ~-1.83 GiB/card if FP8 follows the split). What this
  commit delivers: conversion + dequantizing gather kernels + the gate, all opt-in.
  **RULED 2026-12-05 (measured, supra): L2 stays opt-in and is NOT a default candidate.**
  `QWEN38_EMBED_FP8=1` fails the L1 envelope at the prefill checkpoints: PPL 3.6674 -> 3.8015
  (+3.657%), mean_KL 1.54e-02, max_KL 1.15e-01, while top1 stays 100% and the post-prefill decode
  *improves* (-0.292%). So the embedding plane is the one place a ~3.5% relative weight error is
  visible at depth 0 and washes out once the trunk runs — exactly the class of change this gate was
  built to catch. Revisit only after a placement slot-shrink (or the vocab split) makes it a real
  capacity win, and then re-gate.
- L3: QWEN38_MTP_FP8=1 default-on: +0.19 GiB/card. Flag exists, off, gated by L1.
  **CORRECTED 2026-12-04: the flag could never boot** — the uploader converted only Input-split
  planes (fc/o/down) while q/k/v/gate/up are Output-split (fixed in 965ca65, axis-agnostic
  dispatch). And like L2, the footprint stays BF16-sized: no capacity win; the real payoff is
  halved drafter gemv reads (speed), to be measured with spec_depth before any default flip.
  **RULED 2026-12-05 (measured, supra): L3 stays opt-in, not default-on.** Quality is clean —
  PPL 3.6674 -> 3.6674, mean_KL 0.0000e+00, top1/top5 100%, all eight matrices converting at
  relmaxdev 0.030-0.036 — but with the BF16-sized slot there is no capacity win to bank, and the
  drafter-bandwidth payoff is still unmeasured (`spec_depth` A/B queued). Flip only on a measured
  speed gain with the quality row above on record.
- L4 (vision-at-262k only): per-layer streaming window for the arena (880 -> ~150 MiB transient) or
  a chunk-scratch diet; closes the last ~0.5-1 GB so the borrowed arena coexists with scratch+pool.

After L2+L3 with the placement slot-shrink (the missing piece, see corrections above): 262k text
boots with ~2.2 GiB/card free — scratch + graphs fit with margin. Note llama.cpp's own turbo profile
says "G1 slack 758 MiB - thin; drop to 229376 on OOM": 262k on 2x16 is at the edge for everyone;
supra is the roomy host. No KV-format compromise anywhere in the plan.

- Default residency: **host RAM** (one plain malloc block; NOT cudaHostAlloc — pinned mappings cost
  device memory on every visible GPU, measured). A vision request borrows a device arena from a
  dedicated stream-ordered pool (one cudaMallocAsync + one H2D upload, ~90-140 ms pageable at PCIe5
  x8) and hands it back, synchronously trimmed, before the prefill. Text-only requests touch zero VRAM
  for the tower, at boot and at run time; the tower object itself is built lazily on the first request
  that carries images.
- The capacity ladder prices **no vision reserve**: qwen35moe at 262k keeps **Q8_0** KV. Degrading
  KV to Q4_0 to make room for a resident tower is forbidden.
- `--vision-vram` opts into device residency for profiles with proven room; it is not the default
  anywhere.
- Boot must not touch device memory for the tower at all. Two discarded intermediates: (1) load to
  device then D2H-pack and free — the 333-buffer malloc/free cycle fragments the VA range the CUDA
  graph pool reserves, and the first request dies in graph instantiation "out of memory" with
  gigabytes free; (2) a cudaHostAlloc block — pinned mappings cost ~38% of their size in device
  memory on BOTH cards (852 MiB block → 146+178 MiB), breaking even text capture at 262k. The Loader
  therefore writes tensors straight into the host block (two-pass: count, fill), and the tower object
  is built lazily on the first image request.

## Why

Measured trade (supra, 2026-12-04): at 262k/Q8_0 the tower card boots with ~2,189 MiB free; the
borrowed arena (893 MiB Qwen / 636 MiB inkling) + cuBLASLt context (~176 MiB) + chunk prefill fit
transiently — but the dual-card CUDA-graph capture pool (~1.7-2.0 GiB, taken by the first text
decode) and the arena do not coexist. Under the old VRAM-resident design the only way to fit both
was the Q4_0 KV degradation, which the operator rejected outright.

Cost of the ruling: ~90-140 ms pageable upload + arena churn per vision request (paid only by
multimodal requests), and ~0.9 GB of host RAM per booted vision profile that actually sees an image
(supra host: 16 GB — llama-swap runs one profile at a time; the block is not pinned, so it is
reclaimable under pressure).

## Consequences

- `vision_reserve_bytes` in the qwen35moe ladder is 0; the KV format is decided by the profile alone.
- `Encoder`/`VisionEncoder` gain `Residency`/`TowerResidency` + `release_arena()`; generators build the
  tower LAZILY on the first request that carries images and hold the device arena only across the
  image-encode phase (RAII, with a synchronous pool trim before the prefill and any graph capture).
- Measured on supra at 262k/Q8_0 (final, interposer-attributed): card0 boots with 421 MiB free, card1 with
  2,189 MiB. Text costs card0 ~319 MiB (chunk scratch ~180, lazy on first >8-row prefill, + verify-graph
  pool ~139) and card1 ~568 MiB (chunk ~180 + pool ~388) — the pool is NOT the giant. The giant is
  cuBLASLt: the tower's Lt handle costs ~146 MiB on card 0 (module/context init the trunk never pays,
  because the trunk's prefill GEMMs are hand-written cp.async kernels, not Lt) plus ~176 MiB on card 1.
  An interim design gated image input at `--max-ctx <= 131072` (kVisionMaxCtx); the FINAL build removed
  Lt from the tower entirely (hand bf16 mma.sync tile GEMM) and added the boot warmup, so the cap is
  gone and 262k serves vision with Q8_0 — see FINAL STATE above.
  Vision at 131k/Q8_0 and 262k/Q8_0 are both measured green (supra).
  inkling (GPU1 ~5.9 GB free at 262k) and qwen38 (serve ceiling 65536, text-side) keep vision at their
  full profiles.
- The path to 262k vision (follow-up project, no KV compromise): drop cuBLASLt from the tower (a bf16 tile
  GEMM in the pack's own hand-written style, gated bitwise against the current Lt results) and warm the
  lazy allocations at boot (tower build, chunk scratch, verify graphs) so every request sees a stable
  memory state. Without the Lt card0 hit the budget closes: 421 - 180 - 139 - ~60 vision staging ≈ 40 MiB
  spare.
- The vision gates and serve smokes run the RAM path by default.
