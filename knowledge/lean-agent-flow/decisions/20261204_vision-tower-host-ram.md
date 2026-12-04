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
  because the trunk's prefill GEMMs are hand-written cp.async kernels, not Lt) plus ~176 MiB on card 1,
  and the lazy tower build takes it mid-request. card0's arithmetic fails in every order:
  421 - 146(Lt) - 180(chunk) - 139(pool) < 0. So qwen35moe advertises image input only at
  `--max-ctx <= 131072` (`kVisionMaxCtx`); at 262144 the server is text and image requests get a 400
  stating the reason. KV is never the currency. Vision at 131k/Q8_0 is measured green (supra).
  inkling (GPU1 ~5.9 GB free at 262k) and qwen38 (serve ceiling 65536, text-side) keep vision at their
  full profiles.
- The path to 262k vision (follow-up project, no KV compromise): drop cuBLASLt from the tower (a bf16 tile
  GEMM in the pack's own hand-written style, gated bitwise against the current Lt results) and warm the
  lazy allocations at boot (tower build, chunk scratch, verify graphs) so every request sees a stable
  memory state. Without the Lt card0 hit the budget closes: 421 - 180 - 139 - ~60 vision staging ≈ 40 MiB
  spare.
- The vision gates and serve smokes run the RAM path by default.
