---
id: W-20261205-01
date: 2026-12-05
status: standing
areas: [serving, gpu]
rule: "Do not offload experts to host RAM. The RadixArk NVFP4 experts fit VRAM; the decode step is
  ~96.5% GPU-busy with no slack to hide a PCIe round-trip; turbo's GPU0 link is Gen4 x4."
supersedes: W-20261124-02
---

# No expert offload to host RAM — amended

## What changed

W-20261124-02 rejected expert offload because "Supra has 16 GB DDR5-6000." That premise is stale:
turbo now has 64 GiB, and the question was re-raised against the Qwen4-35B-A3B NVFP4 checkpoint.
The rejection stands, but for current reasons, not the 2026-11-24 one.

## The ruling

Do not add a `--n-cpu-moe`-style host-resident expert path. Three reasons, in order:

1. **Fit does not need it.** The RadixArk NVFP4 experts are ~26.4 GB of the 46.91 GB repo
   (32.21 GB U8 experts + 4.13 GB BF16 glue) and fit 2×16 GB with the existing placement/EP/capacity
   machinery. Offload buys VRAM we already have. The PLE table (20.48 GB FP8) is the one class that
   genuinely does not fit and is host/NVMe-resident per D-20261205-01 — that is a cache tier, not
   expert spill.
2. **No slack to hide the transfer.** Decode is ~96.5% GPU-busy (R-20261204-02 §0e); the remaining
   small elementwise kernels total 0.141 ms = 3.6%. A CPU-resident expert layer serializes a
   host→device copy per token per layer that touches it into a step that currently has none.
3. **The link is asymmetric and slow on the binding card.** supra is PCIe Gen5 x8/x8; turbo's GPU0
   (`04:00.0`) is Gen4 **x4** behind a switch (`/BUILD.md`, 2026-12-04). An expert layer on turbo's
   GPU0 costs ~3× the PCIe latency of supra for the same copy.

## Reopen trigger

Reopen only if a future checkpoint's experts no longer fit 2×16 GB **and** a host with ≥64 GiB RAM
and a Gen5 x8 link to both cards is the serving target — i.e. the fit problem returns and the
interconnect can hide the copy. A RAM upgrade alone does not reopen this.