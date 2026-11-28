---
id: T-20261128-01
date: 2026-11-28
status: parked
trigger: After Phase 4 ships and the n=1 substrate is the remaining gap, or if a fresh run shows
  the eager launch cost reappear at verify width n=4.
areas: [gpu, qwen38]
question: >
  The CUDA-graph step bought only ~+1.5 tok/s (40.1→41.6 at 1k), far under the plan's expectation that
  killing ~800 launches + host syncs would be the big lever. Is there residual host-launch serialization
  at n=4 verify width that graphs alone won't fix?
---

# Graph step undershot — is per-token host sync still a term at verify width?

The nsys node table (graphed, 1k, 24.2 ms wall/card/step) decomposes as nvfp4_gemv 12.6 + fp8_gemv 4.7 +
exchange_sum 4.3 + rms/bf16/latency ~4: **the GPU is ~99% busy** (17.3 ms weight at ~920 GB/s peak, ~6.9 ms
genuine work+wait), so eager host launch was never the bottleneck at n=1 — the step was already GPU-bound and
graphs only removed the gap. That's why they added ~1.5 tok/s, not the 8–15 the plan hoped.

Open question for the batched-verify pass: a n=4 step issues ~4× the elementwise and ~4× the exchange bytes
(20–139 KB per round already byte-bound at ~15 GB/s), but **one** set of position patches and one sync. If the
per-token `cudaStreamSynchronize` + `set_step_token` launch still serialize anything at n=4, device-side token
feedback (keep the graphed step self-looping across rows) is the follow-on. Park until verify exists to measure.
