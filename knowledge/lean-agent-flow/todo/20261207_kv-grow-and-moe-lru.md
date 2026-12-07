---
id: T-20261207-12
date: 2026-12-07
status: parked
trigger: any pack hits its fit clamp again (qwen4 slice-6 tok/s bar, qwen35moe 262k on turbo,
  qwen38 past 262k), or a 12 GiB-card target appears; X2 probe can run any idle window.
areas: [serving, gpu, capacity]
question: Port seppia's elastic CUDA-VMM KV growth (--kv-grow) and price their per-expert GPU LRU
  MoE cache on our host RAM + x4 slot?
---

# kv-grow (build-ready) + MoE-LRU (probe-first)

Both maps in R-20261207-04 §6.1/§6.2.

- **X1 VMM growth**: reserve full-context VA, map 16k tokens physically, grow 8k slabs at runtime,
  VA stable so captured graphs replay; freed reservations fund experts/scratch. Directly answers
  the qwen35moe-ctx-fit findings (TP path has no context ladder; hard-fail instead of degrade;
  512 MiB capacity-workspace waste). ~200-400 LOC, no numerics. Reversible per pack.
- **X2 MoE expert LRU**: device-side slot pool, all-experts in pinned hugepage host RAM, in-graph
  admission/evict/miss-fill (seppia: 95.3-99.9% hit, bit-exact, 281-470 tok/s at 12-16 GiB caps).
  PROBE FIRST, no engine code: host RAM per rig (supra 16 GB cannot hold qwen4's ~20 GB expert
  set; turbo RAM to measure), x4-slot miss cost (~3 MB/expert NVFP4 -> 0.5-0.9 ms/token at 83%
  hit, worse on turbo GPU0), B0-style measured table decides build-vs-drop. Note W-20261205-01
  (expert RAM offload rejected) already covers the SPILL case — X2 differs by keeping hot experts
  resident and is graph-native; if the probe says no, extend W-20261205-01 instead of a new row.
