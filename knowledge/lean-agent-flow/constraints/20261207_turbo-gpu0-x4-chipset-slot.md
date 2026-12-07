---
id: C-20261207-01
date: 2026-12-07
status: given
areas: [qwen35moe, serving, hardware, fleet]
question: The fleet's two PCIe topologies and what each costs the TP wire.
---

# The fleet has two PCIe topology classes; both are first-class targets (D-20261207-03)

**Turbo class (AM4 / X570 chipset):** one CPU-direct slot (Gen4, full card width) + one slot
behind the Promontory-21 chipset bridge at Gen4 x4. Measured under load: GPU0 (04:00.0, under
`1022:57ad`) trains **x4**, GPU1 (09:00.0, CPU GPP `00:03.1`) **x8**. Both 5060 Ti are x8-parts,
so the chipset card runs at HALF width by motherboard law - consumer AM4 boards essentially never
do x8/x8 CPU bifurcation (Isaak, 2026-12-07). Reseating/swapping changes nothing: the topology is
the machine.

**Supra class (AM5 / X870E):** PCIe Gen5 with CPU **x8/x8 bifurcation** across both slots - two
identical 5070 Ti at full width, symmetric wire. AGENTS.md's "PCIe 5.0 x8/x8" describes this box.

Engine consequence (measured on turbo, `QWEN35MOE_TP_SPIN=1` phase probe, @105k per 1024-row
block, mixer-y 40 rounds): card0 pack **0.70 ms/round** vs card1 **0.33**; card1 waits 25.5 ms,
card0 1.9 ms; the read side mirrors. The wait is the x4 link, not skew, clocks, placement, or the
(now-fixed) ring bug.

Rules that follow:
- Wire-hiding mechanisms (PR-2b staged rounds + overlap) must WIN on the asymmetric class and
  must not REGRESS the symmetric one - verify the probe on both hosts before and after.
- Speed claims carry llama.cpp rows from BOTH hosts with the topology named (D-20261207-03).
- Supra's symmetric prediction (to verify): pack ~equal both cards, wait small both sides; if
  not, the x8/x8 bifurcation claim itself gets re-checked on that board.
