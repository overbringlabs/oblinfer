---
id: L-20261208-01
date: 2026-12-08
status: standing
areas: [qwen4, testing, gates, gpu]
rule: When a gate fails only in the phase that runs AFTER another phase's batched-timing block, and the
  first bad row/index differs between runs, audit allocation extents against MAX-write arithmetic before
  believing any kernel theory - an in-harness OOB write masquerades as a kernel data bug perfectly.
---

# PR-5f peaked-x "kernel failures" were a test-harness OOB: gemv_bf16_batch writes [8,rows], d_logits was [rows]

## Symptom

`kernels_qwen4_lmhead` on the real lm_head dump: flat-x pool 256/256 exact, peaked-x pool 46/256,
**identical counts on supra and turbo**, so it looked data-dependent and deterministic. The internals
contradicted every theory though: the first non-finite raw score moved between runs (row 5 -> row 11),
the device side-table bytes mismatched the host mirror only for rows >8k, `nonfinite` appeared only in
the SECOND phase of the binary, and the ideal-math numpy sim on the same data kept 256/256 with margin.
Two wrong theories were written into comments and IRC messages before the truth: "v1 fused variant
mis-pairs fragments", then "qwen4_fast's bound relies on drafter seeding". Neither was true.

## Root cause

`real_weights_arm` allocated `d_logits` as `rows*4` floats but its B=8 timing arm calls
`dense::gemv_bf16_batch(..., 8, ...)` which writes `y[t*rows+row]` for t<8 -> 8*rows floats. The 7 MB
overflow corrupted the next device allocation - the jmeans side table - during EVERY phase's timing
block. The flat phase still passed because its match loop runs BEFORE its own timing block; the peaked
phase then ran on the trampled table. The kernel and the port were correct the whole time.

## Rule

1. **Order-of-phases is evidence.** A later phase failing while an earlier one passes, with no shared
   input change except side effects, means the earlier phase CORRUPTED STATE. Check what runs between
   them - here, the batched timing arm.
2. **Non-determinism in the "deterministic" details** (which row is first non-finite moving across runs,
   table bytes diverging only in the tail) = memory corruption, not numerics. Exact numerical bugs are
   bit-stable; heap layout is not.
3. **Audit every buffer's allocation against the widest index arithmetic of its writers**, not its
   nominal use. `gemv_bf16_batch` documents "y[t*rows+row]" in its source comment - the harness ignored
   it. A one-line `// [8, rows]` at the alloc would have prevented the hour.
4. Keep the cheap invariant probes in the gate (build-mirror bytes, token0 nonfinite count): they were
   the instruments that localized this to memory instead of math.

## Blast radius

Comments and IRC claims based on the wrong theories were corrected in-tree the same session (the v2 port
itself stays - it is the kernel their engine actually ships). The jmeans isfinite guards were KEPT, not
as defense against mma math (impossible with valid memory) but because this bug is the exact scenario
they insure against: with the guards, a corrupted table yields merely-slow-but-right ids; without them,
silently-wrong ones. Survivors exploding is the alarm; wrong argmax is not.
