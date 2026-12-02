---
id: P-20261202-03
date: 2026-12-02
status: active
areas: [inkling, serving, gpu, spec]
question: Close the EP DSpark extra host-sync without touching shared collectives or qwen38 wire?
---

# inkling EP verify switch

qwen38's "inkling knob sweep + wire fusion" does not port. `--expert-split` is 64-or-omit;
`--kv-split` is a fit prerequisite at 262k (EP64 without it OOMs); `spec_threshold` 0.8 already
yields 7.08 tok/verify (near the 8-wide cap). The 192-round / 5.5 µs wire is qwen38's TP ring.
Inkling hops 24 visits/step through pinned staging (27 µs/hop measured 2026-11-24).

The remaining inkling-local hole: EP spec still read the verify width back every round
(`spec.cpp` extra `cudaEventSynchronize`) even though init already captures each width's step
graph with the hop as a child node (`Decoder::Capture::kStep`, L-20261125). One-device spec
already uses `capture_switch`. EP did not, because `record_step` enqueued the eager event-pair
hop, which cannot be captured.

## Steps

| # | Step | Write-set | Depends | Status |
|---|---|---|---|---|
| 1 | `record_step` uses `kStep` under EP | `runtime.cpp` / `runtime.h` (`has_decode_graph`) | — | DONE 2026-12-02 |
| 2 | EP `SpecLoop` captures the same verify switch; `INGINE_EP_VERIFY_READBACK=1` keeps the old path | `spec.cpp` / `spec.h` | 1 | DONE 2026-12-02 |
| 3 | Per-run flock sweep script (short A/B + `model_ep_spec` + 250k confirm) | `tools/inkling/ep_verify_sweep.sh` | 2 | DONE 2026-12-02 |
| 4 | GPU gate on supra when cards free | run script; no code | 3 | FAIL 2026-12-02: instantiate SIGSEGV; reverted; depth 316.3 held |

## GPU gate (step 4)

Per-run lock, never around the script (C-20261128-02).

- `switch` log contains `EP verify switch captured` and no `decode capture failed`.
- `model_ep_spec` (`INGINE_RESIDENCY_TEST=1`) still walks plain decode (existing `>= tokens-1`).
- Short A/B: switch tok/s ≥ readback (kill if switch is slower). Ceiling is small (one 4-byte
  DtoH + host sync per round vs ~23 ms/round at 311 tok/s / 7.08 tok/verify).
- Depth row vs banked **311.5 tok/s @250k** (bar 100–120): no regression.

## Killed this pass

- Porting qwen38 MMA / Fp8Mma / 192-round wire fusion (wrong pack, shared `collective`).
- Sweeping `spec_threshold` (7.08 tok/verify already at the cap).
- New `--expert-split` values (loader only accepts 0 / 64 / 128 per layer).
