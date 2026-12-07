---
id: C-20261207-01
date: 2026-12-07
status: given
areas: [qwen4, serving, hardware]
question: Turbo's GPU0 (PCI 04:00.0) sits behind the X570 Promontory-21 chipset bridge at Gen4 x4;
  GPU1 (09:00.0) is direct-to-CPU at Gen4 x8.
---

# Turbo GPU0 is behind the chipset at x4 - a given boundary until the operator moves the card

Measured 2026-12-07 (phase probe + `nvidia-smi pcie.link.*` under load): GPU0 trains **Gen4 x4**
(~8 GB/s), GPU1 **Gen4 x8** (~16 GB/s); both cards report width.max 16. `lspci`: GPU0 hangs under
`02:00.0 1022:57ad` (AMD Promontory 21, the X570 chipset - upstream shared with M.2/USB), GPU1
under the CPU's own GPP bridge `00:03.1`. AGENTS.md's "PCIe 5.0 x8/x8" describes SUPRA, not turbo.

Consequences that are now facts, not hypotheses:
- The qwen35moe TP round's card0 pack runs 2.1x slower than card1's (0.70 vs 0.33 ms per 4 MB);
  the ~50 ms/block one-sided wait in `P-20261207-03` is this, not skew, not placement, not clocks.
- Any TP-wire lever (PR-2b schedule, staged rounds) must be evaluated against a 2:1 asymmetric
  link - and a physical fix (reseat/move GPU0 to a CPU-direct slot) would capture the same ~50 ms
  with zero code. Verify with `QWEN35MOE_TP_SPIN=1` pack columns after any hardware change.
- Re-verify on supra before generalizing: the same engine there runs x8/x8 (AGENTS.md) and its
  rounds should show symmetric pack - if they do not, this constraint is turbo-only and the
  serving-profile numbers stay host-specific.
