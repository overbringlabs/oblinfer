---
id: D-20261208-03
date: 2026-12-08
status: active
areas: [qwen35moe, inkling, qwen4, serving, gpu]
question: Fund the jmeans-MXFP6 exact-argmax head port (T-20261208-02 half B) - targets, ordering, contracts?
---

## Ruling

**Funded by Isaak 2026-12-08** ("go ahead, fund the jmeans head port too"). The port runs as plan
`plans/20261208_jmeans-head-port.md`. Order: **qwen35moe first, inkling second, qwen38/nemotron_h
conditional** (their heads already pass their quality gates approximate - port only if a pinned
anchor ever flips).

## Why these packs

- qwen35moe: V=151,936, BF16 head = 622 MB read per token at decode - the same memory wall qwen4 had.
  The jmeans scan reads ~240 MB of MXFP6 codes + ~20-500 survivor rows instead; exact by
  construction, so the ids anchors cannot move. HIDDEN=2048 matches the kernel's baked layout:
  **byte-portable, zero kernel change**.
- inkling: V=201,024, FP8 head default - jmeans gives EXACT at ~equal bytes and strengthens the
  repo's tightest ids anchor. But HIDDEN=2304 breaks the chunk-64 interleaved layout (the
  static_assert) and the exactness contract is per-pack: the seed dots and survivor re-score must
  reproduce INKLING's reference head order (its fp8 gemv), not qwen4's bf16 one. That is real
  kernel work + a semantics decision with the inkling owner - step 4, not step 1.

## Contracts the port must keep

1. **Exactness is defined against the adopting pack's reference head arithmetic.** The machinery
   (Cauchy-Schwarz prune + online tau + mma scan) is pack-neutral; the re-score order is not.
2. **Default OFF per pack** (`QWEN35MOE_LM_JMEANS`, inkling's own name later), quality battery +
   serving canary as the adoption gate - same bar PR-5f passed for qwen4.
3. **Shared home, single source**: `native/src/kernels/lmhead/` (namespace `oblinfer::kernels::lmhead`),
   qwen4 keeps working through the forwarding header at its old path (using-directive) - zero
   decoder.cu edits, verified by the bit-exact `kernels_qwen4_lmhead` gate OFF+ON after the move.
   The PDL helper moved with it to `kernels/common/pdl.cuh`; the qwen4 alias lives at
   `arch/qwen4/kernels/common/pdl.h` (distinct filename - identical names self-resolved through
   the pack include root; lesson recorded).
