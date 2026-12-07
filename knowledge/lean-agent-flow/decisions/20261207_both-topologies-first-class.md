---
id: D-20261207-03
date: 2026-12-07
status: ruling
areas: [serving, hardware, qwen35moe, qwen4, qwen38]
question: Which PCIe topologies is the engine REQUIRED to support well?
---

# Both fleet topologies are first-class targets; speed is verified against llama.cpp on both

Isaak ruled 2026-12-07 (verbatim substance): consumer AM4 boards essentially never do x8/x8 CPU
bifurcation - the X570/turbo class (one CPU-direct slot + one chipset x4) IS the mainstream
dual-GPU topology, and the X870E/supra class (Gen5 x8/x8 CPU bifurcation) is the other equally
important one. Both cards in a machine are identical parts (supra 2x5070 Ti 16 GB, turbo
2x5060 Ti 16 GB), and both are x8-interface GPUs, so on turbo the chipset card runs at HALF
width by motherboard law. Swapping/reseating changes nothing - the topology is the machine.

Consequences:
1. The wire-asymmetry the phase probe measured (card0 pack 0.70 vs card1 0.33 ms/round on turbo)
   is NOT a defect to route around with a screwdriver; hiding it is a PRODUCT FEATURE for the
   majority of consumer dual-GPU boxes. C-20261207-01 is amended to "supported topology", not
   "fixable slot".
2. PR-2b (staged rounds + overlap) is re-motivated: it must win on the ASYMMETRIC link (turbo
   class) and must not regress the symmetric one (supra class). Design target updated in
   P-20261207-03.
3. Every speed claim for the serving archs must carry llama.cpp comparison rows from BOTH hosts
   (supra seat: llama.cpp NVFP4/Q8mix GGUF; turbo: llama.cpp against the same GGUF repos), not
   just one. Rows land in the review docs with the host + topology named.
