# In flight

Live claims only. Rewrite or delete **your own block**; never another agent's.
A claim older than ~15 minutes with no matching fresh write is stale — delete it.

This file is a whiteboard, not a ledger.

```
## agent: tp-kv-heads   since: 2026-11-27T23:00Z
writing: native/src/arch/qwen35moe/model/decoder.{h,cu}
next:    tensor-parallel decode with a KV-head cache (card d owns KV head d, its 8 query heads, its own o_proj
         plane): gates decoder + step_batch under ep and tp, memcheck, ep/tp depth table
## agent: qwen38-handoff   since: 2026-11-27T21:50Z
writing: native/src/arch/qwen38/**  native/tests/model/test_qwen38_loader.cpp
         native/src/arch/qwen38/CMakeLists.txt  native/tests/model/CMakeLists.txt (append-only)
next:    Phase 1 of plans/20261127_qwen38-27b-handoff.md: DaisyRose download (supra), loader, TP decode step, parity ids
released: Phase 0 green (classifier + placement, d57ed17, ledger 68a2603)
```
