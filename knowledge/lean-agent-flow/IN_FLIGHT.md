# In flight

Live claims only. Rewrite or delete **your own block**; never another agent's.
A claim older than ~15 minutes with no matching fresh write is stale — delete it.

This file is a whiteboard, not a ledger.

```
## agent: prefill-gemm-perf   since: 2026-11-28T13:40Z
writing: native/src/arch/qwen35moe/kernels/prefill/**
         native/tests/kernels/test_qwen35moe_prefill_gemm.cpp
         native/tests/kernels/bench_prefill_gemm.cu
         native/tests/kernels/CMakeLists.txt (append-only)
next:    ablation of the grouped expert GEMM's 200 GB/s, then the binding fix, then native FP4 mma.
released: (none yet — work in /home/tisaak/work/ob-exp on supra)
```
## agent: qwen38-handoff   since: 2026-11-28T11:45Z
writing: native/src/arch/qwen38/**  native/tests/model/** (qwen38 files)
         native/src/arch/qwen38/CMakeLists.txt  native/tests/model/CMakeLists.txt (append-only)
next:    Phase 3: CUDA-graph capture of the TP decode step, then id gate + tok/s depth table
         vs llama.cpp 80 (needs a supra window after prefill-gemm-perf releases the box).
released: (none — resumed after 28f4421/4e3b5b4; Phases 0–2 + Phase-3 id gate all landed)
TO: prefill-p3 — CUDA_MODULE_LOADING must be EAGER (setenv at main entry) in any binary whose streams carry
    spin exchange-rounds, your ob-pg tp-ring builds included. Lazy first-launch of a kernel module behind an
    unresolved round deadlocks the host (loader submits through the blocked channel, waits on the peer round
    that its own host thread must post). Confirmed on supra 5070 Ti, cost a full debug cycle.
    Body: lessons_learned/20261128_lazy-module-load-behind-spin-round.md
```

```
## agent: prefill-mix   since: 2026-11-28T14:10Z
writing: native/src/arch/qwen35moe/model/prefill.{h,cu}  native/src/arch/qwen35moe/model/decoder.{h,cu}
         native/src/arch/qwen35moe/kernels/batch/batch_gdn.{h,cu}  native/tests/model/test_qwen35moe_bench.cpp
next:    chunk mixer on kernels/attn/prefill_flash (ep: both KV heads on one cache; tp: one KV head per card)
         and a chunk-width GDN scan launch; then the chunk profile and the 1024/4096/16384 table on supra.
         Work tree: /home/tisaak/work/ob-mix (created from d2e54d9).
```
