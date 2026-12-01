---
id: L-20261201-01
date: 2026-12-01
status: standing
areas: [qwen35moe, gpu, multi-gpu, init]
rule: The CUDA current-device is mutable process state, and `cudaMalloc` follows it. Any init path that switches device inside a loop must restore before the next allocation block, and any per-card buffer set must be indexed by the *running* card, not a hardcoded 0. One leaked `cudaSetDevice` made layer-mode prefill fault at layer 0 on a pointer that was "valid" on the other card.
---

# The layer-0 conv fault was a device leak, not the split logic

## Symptom

`QWEN35MOE_SPLIT_MODE=layer` prefill faulted `conv: an illegal memory access` at layer 0
on card 0 — before any card switch. The handoff concluded "layer-mode arena vs a kernel
assumption" and pointed the audit at arena offsets.

## Actual causes (three, all found by printing ownership, not values)

An instrumented rerun (`pdev()` = `cudaPointerGetAttributes` per conv arg) showed every
argument on d0 except `conv_state_` = **d1**:

1. **Device leak in `Decoder::init`**: the layer-mode KV-band loop calls
   `kv_bands_init(owner, owner)` for the span-1 layers and leaves the *current device* on
   card 1; the member allocations that follow (`kv_partial_`, `gdn_state_`,
   `conv_state_`) `cudaMalloc` on card 1. Ep/tp never hit this because their band loop
   ends on card 0. The pointers were real, mapped, zeroed — and unreachable from the
   kernel that used them (no P2P).
2. **Arena-layout mixup in the fused/batch expert tables**: `tp_` is false in layer mode,
   so the ep table builder ran, reading the unsuffixed plan fields (`slot.offset`,
   `lp.experts.stride` — raw sums, 4/8 mod 16) while the layer uploader wrote at the
   kPlaneAlign-padded `slot.span_offset[d]` / `stride_span[d]`. Symptom was the NOEXEC
   A/B: `fused moe dev0: misaligned address` at layer 0. The table must match the ARENA,
   not the executor — the fix keys on `arena.mode`, so the diagnostic knob keeps working.
3. **Hardcoded card-0 singletons in the wired executor**: `fused_[0]`/`batch_[0]`/
   `fscratch_[0]` read while card 1 ran; `logits_`/`argmax_dev_` allocated card-0 only;
   GDN checkpoint/restore saved only the member-bound pair (the other card rolled back to
   stale state); `ensure_batch` gated the peer activation set on the collapsed role pair;
   and the embedding — a span-0 tensor — seeded on card 1 after every step whose last
   layer ended there. Symptom after fixes 1–2: ids survived, logits drifted 2.8e-01.

## Fixes (same commit)

- `cudaSetDevice(dev0_)` restore after the layer band loop;
- `span_experts` selects `stride_span[d]`/`span_offset[d]` for LayerParallel arenas, and
  `stride_span` is 16-aligned in the planner like the ep stride;
- `logits`/`argmax` into `Acts` (per-span, rebound by `rebind_acts`); span-selected
  tables/scratch in `moe_block`/`batch_moe`; `ensure_layer_roles()` + `reseed_span0()`
  (a step re-seeds the residual on the embedding's card, nothing crosses); span-aware
  `tp_gdn_copies`/anchors.

## Gate

`model_qwen35moe_step_batch` SPLIT_MODE=layer ALL PASS on supra: n=1 batch vs step
logits byte-identical, worst relative logit diff 2.8e-07 (n=5), ids identical n=2/4/8.

## Lesson, generalized

- **Print ownership, not just values.** "Arguments all valid" (non-null, sane addresses)
  hid a correct pointer on the wrong card. `cudaPointerGetAttributes` in one debug line
  ended a hours-long hunt; keep `pdev()` in the LAYERDBG prints.
- **Every device switch in init must have a matching restore at the scope exit**, or the
  next allocator silently follows it. A loop that ends on a different card than it
  started is the trap; a helper that says "leaves the host card current" is a contract —
  check it at every call site when a new caller appears.
- **A plan struct with two layouts (suffixed/unsuffixed) is two APIs.** Consumers must
  pick by the ARENA's mode; "executor off" diagnostics still need arena-true tables.
