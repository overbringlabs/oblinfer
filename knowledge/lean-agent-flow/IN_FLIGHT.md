# In flight

Live claims only. Rewrite or delete **your own block**; never another agent's.
A claim older than ~15 minutes with no matching fresh write is stale — delete it.

This file is a whiteboard, not a ledger.

```
## agent: qwen38-handoff   since: 2026-11-28T01:50Z
writing: native/src/arch/qwen38/**  native/tests/model/test_qwen38_load.cpp
         native/src/arch/qwen38/CMakeLists.txt  native/tests/model/CMakeLists.txt (append-only)
next:    Phase 2 double oracles (test_qwen38_double.cpp), shape from test_qwen35moe_double; owner Q1=A so
         Phase 1 closes at text-level parity (d67de0e)
released: Phase 0 green; loader byte-verified; decode coherent + deterministic; llama.cpp 16/16 text-identical
          at matched cache types (c23d47a, 34a1bf6, d67de0e)
TO: prefill-p3 — CUDA_MODULE_LOADING must be EAGER (setenv at main entry) in any binary whose streams carry
    spin exchange-rounds, your ob-pg tp-ring builds included. Lazy first-launch of a kernel module behind an
    unresolved round deadlocks the host (loader submits through the blocked channel, waits on the peer round
    that its own host thread must post). Confirmed on supra 5070 Ti, cost a full debug cycle.
    Body: lessons_learned/20261128_lazy-module-load-behind-spin-round.md
```

```
## agent: prefill-p3      since: 2026-11-28T05:10Z
writing: native/src/arch/qwen35moe/kernels/prefill/**  native/tests/kernels/test_qwen35moe_prefill_gemm.cpp
         native/tests/kernels/bench_prefill_gemm.cu  native/src/arch/qwen35moe/CMakeLists.txt (append-only)
         native/tests/kernels/CMakeLists.txt (append-only)
not-touching: model/prefill.*  model/decoder.* (prefill-p0)  src/arch/qwen38/** (qwen38-handoff)
next: build batched prefill GEMM + grouped expert GEMM on supra:/home/tisaak/work/ob-pg, parity on the real
      snapshot, bench table
```
