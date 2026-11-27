---
id: L-20261128-01
date: 2026-11-28
status: standing
areas: [qwen38, qwen35moe, collective, cuda-runtime]
touches: ["native/src/arch/**/model/collective.*", "native/src/arch/**/model/decoder.*", "native/tests/**"]
rule: Any binary whose streams carry spin-waiting exchange rounds must set CUDA_MODULE_LOADING=EAGER before the first CUDA call; a lazy first-launch of any kernel module behind an unpaired round deadlocks the host.
---

# Lazy module loading deadlocks behind a spinning exchange round

## Symptom

The qwen38 tensor-parallel decode step hung on the FIRST round pair that the test did not
drain: card 0's `post_sum` was enqueued, the host printed its launch-return trace, and then the
main thread sat in R state (userspace spin, no syscall) with GPU0 at 100% and GPU1 idle.
`timeout 300` fired; the same structure passed a dedicated microtest of 800+ launches queued
behind spin-rounds, and passed identically on the 5060 Ti pair (turbo) while failing on the
5070 Ti pair (supra). Clean exclusive GPU, no orphans, lock held — not contention.

## Cause

CUDA 12+ defaults to `CUDA_MODULE_LOADING=LAZY`: the first launch of a kernel in a module runs
that module's loader through the stream's channel. The next launch after the first round was
`axpy` — the first-ever use of the `qwen38_attn` module. Its loader submits channel work and
waits for the acknowledgment to land. The channel head was the spinning `post_sum`, which only
exits when the PEER card publishes its matching round — and the host thread that must enqueue
that peer round was the one stuck inside the loader. Three-way cycle: loader → channel → spin →
peer round → host → loader.

Every earlier kernel in the step (dense, quant, gdn) survived the same spin because their
modules had already been touched by a first launch before any round existed. The lazy-load
hazard only fires for a module whose first use happens behind an unresolved round, which made
it look shape-dependent and layer-dependent — it hung at "layer 0 d 0 axpy" every single run.

## Rule next time

- Any binary whose streams carry spin-waiting exchange rounds (both TP packs, the future
  ingine-serve) calls `setenv("CUDA_MODULE_LOADING", "EAGER", 1)` at `main()` entry, before the
  first CUDA call. Tests do it (test_qwen38_load.cpp carries the comment). Serving must not
  forget it — it belongs in the pack's binary entry, not the environment.
- `dlopen`-style module warmup via `cudaFuncGetAttributes` is the fallback if EAGER ever costs
  too much start-up time; it forces the load without launching.
- Diagnostic ladder that found it in this order: `ps -o wchan` per thread (R vs sleep separates
  userspace-spin from ioctl-wait), `nvidia-smi` utilization split (one card 100%, one 0% = the
  pair never met, the host is the third party), then a microtest that keeps the stream pattern
  and drops the module boundary — the microtest passing while the real step hangs ISOLATES the
  difference to what the microtest lacked, which here was a first-loaded module.
- Same class as `lessons_learned/20261125_cross-device-graph-events.md`: the ring is capture-
  legal and stream-legal by design, but the CUDA RUNTIME around it (loading, capture, context
  teardown) has ordering obligations the kernel-level protocol does not see.
