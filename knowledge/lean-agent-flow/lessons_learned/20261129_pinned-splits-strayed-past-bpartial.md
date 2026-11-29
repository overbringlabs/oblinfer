---
id: L-20261129-03
date: 2026-11-29
status: standing
areas: [qwen38, gpu, testing, cuda-runtime]
rule: Size allocations by the runtime value that indexes them, never by a separate ceiling; a geometry-changing A/B needs one memcheck row before its numbers enter a roadmap.
---

# A pinned splits value walked past a kMaxSplits-sized allocation and every ids gate passed

## Defect (found 2026-11-29, fixed same session)

`ensure_batch_scratch` allocated `bpartial` at `(HEADS/2) * kMaxSplits` (12x64 states) while
`QWEN38_SPLITS` deliberately "escapes the wave rule entirely" (decoder.cu's own comment) and the
kernels index `partial[h_local * splits + split]`. The 2026-11-29 splits A/B pinned 70: max index
839 >= 768 — ~590 KB of BatchSplitState writes past the allocation, absorbed silently by adjacent
cudaMalloc slack. teacher-forced 0/64 flips, spec-identical-to-greedy, ALL PASS — all green. The
window's numbers stayed reportable (the straddle wrote unused scratch), but nothing guaranteed it.

## Cause

Two constants for one grid: an allocator sized by a capability ceiling, an index driven by a runtime
value the pin path legitimately exceeds. The sibling alloc (decode SplitState, sized by attn_splits_)
already shows the correct pattern; the batch side diverged from it.

## Rule

Size allocations by the runtime value that indexes them. And an A/B that changes launch geometry
(splits, tiles, bands) gets one compute-sanitizer memcheck row at the changed geometry before its
numbers enter a roadmap — ids gates verify arithmetic, not memory.
