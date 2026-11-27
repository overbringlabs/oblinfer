# In flight

Live claims only. Rewrite or delete **your own block**; never another agent's.
A claim older than ~15 minutes with no matching fresh write is stale — delete it.

This file is a whiteboard, not a ledger.

```
## agent: qwen38-handoff   since: 2026-11-27T21:50Z
writing: native/src/arch/qwen38/**  native/tests/model/test_qwen38_loader.cpp
         native/src/arch/qwen38/CMakeLists.txt  native/tests/model/CMakeLists.txt (append-only)
next:    Phase 1 of plans/20261127_qwen38-27b-handoff.md: DaisyRose download (supra), loader, TP decode step, parity ids
released: Phase 0 green (classifier + placement, d57ed17, ledger 68a2603)
```

```
## agent: prefill-p0   since: 2026-11-27T23:16Z
writing: native/src/arch/qwen35moe/model/prefill.{h,cu}  native/src/arch/qwen35moe/model/decoder.{h,cu}
         native/tests/model/test_qwen35moe_bench.cpp  native/src/arch/qwen35moe/CMakeLists.txt (append-only)
next:    P0 of the prefill plan: a chunked prefill driver over the batch block (head only on request), prefill
         tok/s at 1024/4096/16384 against the per-token loop, under tp and ep
```
