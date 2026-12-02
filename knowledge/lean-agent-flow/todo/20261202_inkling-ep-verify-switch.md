---
id: T-20261202-03
date: 2026-12-02
status: parked
trigger: a CUDA graph recipe that instantiates a switch whose bodies contain cross-device child graphs (L-20261202-03)
areas: [inkling, serving, gpu, spec]
question: Does the EP verify switch beat the width-readback path and hold 311.5 tok/s @250k?
---

# inkling EP verify switch — GPU gate

GPU ran 2026-12-02. Switch FAIL: `cudaGraphInstantiate` SIGSEGV after successful
AddChildGraphNode of the two-device step graph into each switch body (CUDA 13.3.73).
Reverted to width-readback. Depth **316.3 tok/s @250k** (banked 311.5), 4k 355.5.
`model_ep_spec` FAIL 1/16 vs plain on remote-layers 19-23 (not the serving 64/64 profile).
