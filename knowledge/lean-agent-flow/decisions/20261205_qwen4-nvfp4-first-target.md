---
id: D-20261205-01
date: 2026-12-05
status: standing
areas: [scope, serving, gpu, checkpoints]
question: Does RadixArk/Qwen4-35B-A3B-NVFP4 become a first target for a new arch/qwen4 pack, and where does the PLE n-gram table live?
decision: Yes — Isaak ruled 2026-12-05. Add `RadixArk/Qwen4-35B-A3B-NVFP4` (rev `7d83fac3c8f0`) as a
  **first target** for a new `arch/qwen4` pack (model_type `qwen4_moe`, `Qwen4MoeForConditionalGeneration`).
  The pack is a qwen35moe derivative: reuse GDN/MoE/MTP/placement/collective; new kernels are QSA
  (block-sparse attention + indexer), GR (gated residual, 4 streams, lowrank 256), and PLE (layer 2
  hashed n-gram table). The 20.48 GB FP8 PLE table is **host-resident on turbo (64 GiB RAM) and
  NVMe-mmap on supra (16 GiB RAM)** — never VRAM-resident, per the vision-tower host-RAM precedent
  (D-20261204-04) and the tmpfs constraint (C-20261203). Expert offload to host RAM stays rejected
  (W-20261124-02); the RadixArk NVFP4 experts fit VRAM (~26.4 GB of the 46.91 GB repo across 2×16 GB).
---

# Qwen4-35B-A3B NVFP4 as a first target; PLE on host/NVMe

## The ruling

`docs/checkpoints.md` gains a new pack row, `arch/qwen4`, with `RadixArk/Qwen4-35B-A3B-NVFP4` as a
**first target** (verified: `config.json`, `hf_quant_config.json` and index `weight_map` read
2026-12-05). The pack reuses the qwen35moe engine (GDN, MoE router/top-8, MTP, two-card placement,
collective ring, capacity ladder) and adds three kernel families that have no analog in the tree:
QSA, GR, PLE.

## Evidence (verified from the live repo, `sha 7d83fac3c8f0`)

| Class | Params | Bytes | Placement |
|---|---|---|---|
| U8 (NVFP4 experts + FP8 PLE table) | 32.21 B | 32.21 GB | experts → VRAM; PLE → host/NVMe |
| F8_E4M3 (PLE n-gram table, `layers.1.ple.ple_embedding.ngram_embedding`) | 20.48 B | 20.48 GB | host RAM (turbo) / NVMe mmap (supra) |
| BF16 (embed, lm_head, GDN/attn, GR, shared expert, MTP, vision) | 4.13 B | 4.13 GB | VRAM |
| **Total** | 56.82 B | **46.91 GB** | ~26.4 GB VRAM-bound + 20.48 GB host |

Host RAM measured 2026-12-05: turbo `MemTotal 65,772,444 kB` (~64 GiB, ~30 GiB available);
supra `MemTotal 15,946,336 kB` (~16 GiB, ~13 GiB available — too low for the table, as Isaak stated).

## Why the PLE table is host-resident, not VRAM-resident

Each token reads only a few hashed n-gram rows (vLLM keeps the table in pinned host RAM and gathers
over a side stream; the RadixArk export even quantizes it to FP8 to halve the host footprint). The
table is a **cache tier**, not a spill: mmap the FP8 table from NVMe, let turbo's page cache hold it,
and on supra fault it in per access. No new machinery beyond the host-RAM arena pattern already used
for the vision tower (D-20261204-04).

## What this supersedes / leaves standing

- Supersedes nothing. It narrows the "no NVFP4 export" blocker recorded in the 2026-12-05 chat
  answer (the RadixArk repo is the missing W4A4 export).
- Leaves W-20261124-02 (no expert offload) standing: the experts fit VRAM; host RAM is for PLE only.
- Leaves D-20261125-01's target-checkpoint list extended, not replaced: this adds a new pack row.

## Reopen trigger

Reopen if a future Qwen4 checkpoint ships the PLE table in a form that fits VRAM (e.g. a smaller
`ngram_vocab_size_base`), or if supra's RAM is upgraded past 32 GiB.