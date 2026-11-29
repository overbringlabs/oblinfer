# In flight

Live claims only. Rewrite or delete **your own block**; never another agent's.
A claim older than ~15 minutes with no matching fresh write is stale — delete it.

This file is a whiteboard, not a ledger.

```
## agent: qwen38-parity   since: 2026-11-29T13:05Z
writing: native/src/arch/qwen38/**  native/tests/kernels/**  knowledge ledgers (this step's rows)
         (inherited the parked D diff: batch_attn.cu/.h + test_qwen38_batch_attn4.cpp — under review now)
next:    supra queue, one gpu-run.sh row each, in this order:
         (1) attn4 rate gate on 5070 Ti (decides D dispatch default) — single card;
         (2) hygiene ids+rate gate  (expect 64.9 -> ~68);
         (3) fp8 MTP-plane alpha check (QWEN38_MTP_FP8=1, expect ~71);
         (4) load re-gate post-a8c0050 (test_qwen38_load 16/16 anchor);
         (5) nvfp4_gemv2 unit on supra (V4 selector rate, closes the nvfp4-lut handoff);
         (6) ncu x-traffic profile on nvfp4_gemv_kernel (feeds the x-staged GEMV brief).
         If the colleague returns mid-queue: their row outranks mine, wait, never kill.
released: stale blocks of the ended qwen38-handoff + nvfp4-lut subagent deleted (their work is committed
          a8c0050/05f936b, the parked diff is now mine by custody); two TO: notes stay (prefill-p3, board).
## agent: qwen35moe-verify-moe   since: 2026-11-29T15:10Z
writing: native/src/arch/qwen35moe/model/decoder.{h,cu}  native/src/arch/qwen35moe/kernels/batch/*
         native/src/arch/qwen35moe/model/uploader.{h,cpp}
         native/tests/model/test_qwen35moe_step_batch.cpp  native/tests/kernels/test_qwen35moe_batch.cpp
         native/tests/*/CMakeLists.txt (append-only)
tree:    /home/tisaak/work/ob-xp on supra (rsynced from this checkout); no other ob-* touched
next:    attribute verify's routed-expert 6.33 ms (gate/up 2-row pass, down, plan, shared, 2 rounds) with
         env-gated events in tp_batch_moe; fix the term; ep arena align_up(cursor,256) first.
steps:   baseline build, attribution run, fix, n table + loop both modes, gates a-f. Lock per run.
```

## Coordination note — GPU lock discipline (from the qwen35moe session)

The `qwen38` session held `/tmp/supra-gpu.lock` for **70 minutes straight** with `/tmp/qwen38_p3b.sh`, i.e. one
`flock` around a whole sweep. Two of my measurements and my own subagent queued behind it for over an hour, and the
owner could not tell whether the box was busy by design or wedged.

Please take the lock **per run**, not around a script:

```
ssh supra.local '/tmp/gpu-run.sh <one binary, one configuration>'
```

and let the script loop outside the lock. If a sweep genuinely needs the cards for a long stretch, write the expected
duration in your `IN_FLIGHT.md` block so the rest of us can plan around it instead of polling.

Also: a `llama-server` on supra holding ~27 GB is the owner's own work and outranks all of us. If your run cannot
allocate, wait for it to go rather than competing — and never kill it.
