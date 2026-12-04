---
id: T-20261204-07
date: 2026-12-04
status: open
trigger: Any wave that touches src/kernels/gdn/gdn.cu or the qwen38 gate battery — gate 2 has been
  red since the Wave-1 96-block gdn_step_24_kernel landed, and a red gate nobody reads is worse than
  no gate.
areas: [qwen38, gpu, gates, correctness]
question: kernels_qwen38_gdn_split asserts bitwise equality between two different kernels. Relax the two checks to the oracle bound, or make the 24-head kernel reproduce the 48-head reduction order?
---

# `kernels_qwen38_gdn_split` eager-step bitwise gate is unsatisfiable as written

Found while gating the `QWEN38_GDN_SPLIT` default flip (D-20261204-03). **Pre-existing and
flag-independent** — it fails identically with `QWEN38_GDN_SPLIT=0`, deterministically, across three
runs on a clean `git archive` of head `aecc7a3391`. Logs: `/home/tisaak/qwen38-par/gdnsplit-flip/g2-gdn-split{,-off,-r2}.log`.

## What fails

40 PASS / 4 FAIL, rc=1. The four failures are exactly:

```
FAIL eager step out  card 0 bitwise
FAIL eager step state card 0 bitwise
FAIL eager step out  card 1 bitwise
FAIL eager step state card 1 bitwise
```

Everything else passes, including the checks that matter most for correctness:

```
PASS oracle24 state card 0 bitwise
PASS oracle24 out    card 0 bitwise
PASS step24 out   card 0 vs oracle rel=2.544e-06 (tol 1e-05)
PASS step24 state card 0 vs oracle rel=6.239e-07 (tol 1e-05)
PASS steps out/state/snaps card 0+1 bitwise      <- gdn_recurrent_steps (verify scan)
PASS chunk out/state card 0+1 bitwise            <- gdn_recurrent_chunk
PASS conv/gather/gnorm  all bitwise
```

## Root cause

`test_qwen38_gdn_split.cpp:229-233` asserts that the per-card half-width step is **bitwise** equal to
the corresponding rows of the full-width step:

```cpp
check(gdnk::gdn_recurrent_step(a, nullptr) ...);   // a.v_heads = kVH  (48)
check(gdnk::gdn_recurrent_step(c, nullptr) ...);   // c.v_heads = kCVH (24)
bitwise_rows("eager step out  card " + ..., out_full, ..., get(out_card, ...), ...);
bitwise_rows("eager step state card " + ..., st_full, ..., get(st_card, ...), ...);
```

But `src/kernels/gdn/gdn.cu:190-194` dispatches those two widths to **different kernels**:

```cpp
case 48: gdn_step_kernel<48><<<48, kBlock, 0, stream>>>(args); break;
case 32: gdn_step_kernel<32><<<32, kBlock, 0, stream>>>(args); break;
case 24: gdn_step_24_kernel<<<dim3(24, 4), 32, 0, stream>>>(args); break;
case 16: gdn_step_16_kernel<<<dim3(16, 4), 32, 0, stream>>>(args); break;
```

`gdn_step_24_kernel` is the Wave-1 high-occupancy variant — 96 blocks of 32 threads, each warp owning
32 of the 128 V-dims, added specifically because 24 blocks idle a 70-SM GPU. Different block shape,
different thread→data mapping, therefore a different floating-point reduction order. Bitwise equality
against `gdn_step_kernel<48>` became **structurally impossible** the day that variant landed.

The test's own header says "tolerance is never the answer here" — that policy is correct for the
`steps` and `chunk` checks, which share one templated kernel across widths and so *can* be bitwise,
and both still pass. It is unmeetable only for the eager single-step pair, because only that pair
crosses a kernel boundary.

## Why it is not a correctness problem

- The 24-head path matches an independent FP64 oracle at rel **2.5e-06 / 6.2e-07**, well inside the
  1e-05 tolerance the same test applies to the other arms.
- The model-level gates are green on the new default: `model_qwen38_load` reproduces the banked
  greedy ids anchor exactly, and `model_qwen38_spec_depth` reports `spec stream identical to greedy,
  first diverge: -1` at all four windows (2k, tail, 60k, 117k).
- `kernels_qwen38_gdn_chunk_bits` is ALL PASS bitwise.

So the numerics are fine and the *assertion* is stale. That is the opposite of the usual reading of a
red gate, which is why it needs an explicit decision rather than a drive-by edit.

## The two options

1. **Relax these two checks to the oracle bound.** Change `bitwise_rows` to the tolerance form already
   used three lines later for `step24`, at the 1e-05 bound (measured 2.5e-06). Cheapest, honest about
   what the kernel guarantees, and keeps the check meaningful — it would still catch a real regression.
   Cost: the split-vs-unsplit eager step is no longer *proven* bitwise, which matters for any future
   claim of the form "greedy ids are identical across configs". Note that claim currently holds
   empirically at four windows but is now resting on measurement, not construction.
2. **Make `gdn_step_24_kernel` reproduce `gdn_step_kernel<48>`'s reduction order.** Restores bitwise
   by construction. Cost: the whole point of the 24-head variant is a different block/thread mapping
   for occupancy, so this likely gives the perf win back. Needs a measurement of what it costs before
   anyone agrees to it.

Option 1 is the recommendation unless someone wants the cross-config bitwise guarantee as an
invariant. Either way, **do not leave it red** — a gate that always fails trains everyone to ignore
the gate output, which is how the `diverge@5` in D-20261203-02's supersede note survived unnoticed on
the shipped default.

## Scope note

`src/kernels/gdn/` is **shared** (`native/CMakeLists.txt` adds it as a pack-independent component, and
qwen35moe uses the same GDN step). Changing `gdn.cu` is not a qwen38-local edit; option 1 (test-only)
is. That asymmetry is a reason to prefer it.
