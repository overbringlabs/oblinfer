---
id: T-20261207-05
date: 2026-12-07
status: open
trigger: the next qwen4 build or gate run (either host)
areas: [qwen4, multi-gpu, tests]
question: Verify the landed qwen4 ring fix (shared arrived counter split) against the qwen4 gates -
  the change is compile-verified only; no qwen4 TP round has executed it yet.
---

# qwen4 ring fix landed compile-verified - needs the qwen4 gates

Isaak ruled 2026-12-07: apply the qwen35moe ring fix (f9b1eb8) to the qwen4 copy before slice-5 GPU
work starts producing mystery deadlocks. `native/src/arch/qwen4/model/collective.{h,cu}` now carry
separate `arrived_pub`/`arrived_rel` counters (the same form as qwen38 shipped and qwen35moe landed);
the shared-counter race could steal a publish firing when a fast block's release increment landed
before a slow block's publish - qwen35moe measured ~1/26 deep-prefill deadlocks and ~2/26 silent
rows flips from exactly that.

Verification done by the fixer (qwen35moe-chunkpipe): `nvcc -c -std=c++20 -arch=sm_120a` clean on
turbo; the arrived usage is fully contained in the two files (audited); files were clean, committed,
and outside every live claim at edit time (board-checked).

Verification owed by the qwen4 agents:
1. Rebuild ARCH_PACK=qwen4 on turbo (ob-q4 or a fresh tree) - the struct grew two fields; every
   ExchangeSlot consumer compiles from the header, so a clean build is most of the risk.
2. Determinism green (both hosts, per the slice-5 invariant) + the 5/5 qwen4 test battery.
3. When qwen4's TP rounds first go multi-card, the deadlock hunt tools are ready: the same
   QWEN35MOE_TP_FLAGS-style base-address print exists in qwen35moe's collective.cu (f9b1eb8) if
   qwen4 needs it.
