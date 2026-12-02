---
id: T-20261202-03
date: 2026-12-02
status: parked
trigger: supra GPUs free; run tools/inkling/ep_verify_sweep.sh under per-run /tmp/gpu-run.sh
areas: [inkling, serving, gpu, spec]
question: Does the EP verify switch beat the width-readback path and hold 311.5 tok/s @250k?
---

# inkling EP verify switch — GPU gate

Code landed (P-20261202-03 steps 1–3). Cards are with qwen35moe. Unpark: run the sweep, one
binary per flock. Pass: switch captured, `model_ep_spec` token-match, switch ≥ readback,
depth not below the banked 311.5 @250k.
