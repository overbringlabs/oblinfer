---
id: T-20261202-04
date: 2026-12-02
status: resolved
trigger: closed 2026-12-03 — PDL A/B + nsys both landed in plans/20261203_lfm3-beat-llamacpp.md
areas: [lfm3, serving, gpu]
question: Cheap measurements that falsify the leftover LFM3 speed levers before any kernel work
---

# LFM3 leftover-lever measurements

Parked behind GPU0 (llama-swap outranks). Bodies in `reviews/20261202_lfm3-llamacpp-levers.md`.

1. llama-bench Q8, `GGML_CUDA_PDL=0` vs default, tg128.
2. nsys one engine graph step @depth 400, readback off: sum(q8_gemv) vs wall.
3. llama-bench `--cache-type-k/v f16` vs `q8_0`, same flags as the banked 154.7 row.

No `native/src/arch/lfm3/**` until those three exist.
