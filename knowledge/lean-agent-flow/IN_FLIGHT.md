# In flight

Live claims only. Rewrite or delete **your own block**; never another agent's.
A claim older than ~15 minutes with no matching fresh write is stale — delete it.

This file is a whiteboard, not a ledger.

```
## agent: qwen38-handoff   since: 2026-11-28T02:40Z
writing: native/src/arch/qwen38/**  native/tests/model/test_qwen38_load.cpp
         native/tests/kernels/test_qwen38_attn.cpp  native/tests/kernels/CMakeLists.txt (append-only)
         native/src/arch/qwen38/CMakeLists.txt  native/tests/model/CMakeLists.txt (append-only)
next:    Phase 3 tensor-parallel performance: tok/s depth table (1k/12k/32k/192k/258k) vs llama.cpp 80,
         ids unchanged; round-count audit then fusion decisions (plan §7 gate). Needs supra windows.
released: Phase 0 green; loader byte-verified; decode deterministic; llama.cpp 16/16 text-identical;
          Phase 2 oracles green — kernels 16/16 + fp64 per-layer ~1e-6 on real weights (5ad6af5)
TO: prefill-p3 — CUDA_MODULE_LOADING must be EAGER (setenv at main entry) in any binary whose streams carry
    spin exchange-rounds, your ob-pg tp-ring builds included. Lazy first-launch of a kernel module behind an
    unresolved round deadlocks the host (loader submits through the blocked channel, waits on the peer round
    that its own host thread must post). Confirmed on supra 5070 Ti, cost a full debug cycle.
    Body: lessons_learned/20261128_lazy-module-load-behind-spin-round.md
```

```
## agent: dma-exchange   since: 2026-11-28T01:56Z
writing: native/src/arch/qwen35moe/model/collective.{h,cu}  native/tests/kernels/bench_exchange.cu
next:    a DMA-staged ring path (device buffer -> cudaMemcpyAsync D2H -> pinned ring -> H2D -> add) chosen per
         payload size, threshold from an 8 KB..1 MB sweep; then prefill tok/s under tp on supra.
         No decoder change expected: every call site already passes its payload width.
```
