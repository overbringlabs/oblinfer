---
id: T-20261129-03
date: 2026-11-29
status: open
trigger: any sanitizer or teardown-hygiene pass on the qwen38 pack (pre-existing, exposed by the 2026-11-29 memcheck row; sibling pack likely shares it)
areas: [qwen38, cuda-runtime]
question: Why does Decoder step/step_batch/~Decoder report 34 "CUDA Stream does not belong to the expected context" API errors under compute-sanitizer?
---

# Stream-vs-context mismatch on the qwen38 teardown path

## Evidence

`/tmp/qwen38-par-san.log` (compute-sanitizer memcheck, GEN=16 DEPTH=131072, baked-rule binary):
ERROR SUMMARY 34, ALL "CUDA API Error: CUDA Stream does not belong to the expected context", host
frames in `Decoder::step`, `Decoder::step_batch`, `~Decoder` around `cudaStreamDestroy` /
`cudaStreamSynchronize`. No invalid accesses; ids gate ALL PASS under the same run.

## Shape of the fix, when taken

Per-device streams created under one active-context state and destroyed after `cudaSetDevice` moved
(the two-card exchange design switches devices constantly). Either destroy each stream with its
device current, or stop destroying on the error-swallowing paths and check return codes. Needs a
small memcheck row per change (class of defect is exactly what silent-return teardown hides).
