# In flight

Live claims only. Rewrite or delete **your own block**; never another agent's.
A claim older than ~15 minutes with no matching fresh write is stale — delete it.

This file is a whiteboard, not a ledger.

```
## agent: qwen35moe-defectclose   since: 2026-12-03T02:58Z (re-claimed for defect B)
writing: native/tests/model/test_qwen35moe_bench.cpp (post-hoc state diag, env-gated)
         native/src/arch/qwen35moe/** (only if the diag names the buffer)
         knowledge/lean-agent-flow/todo/20261202_lever-exec-open-defects.md (+ lesson if the class is new)
NOT touching: this file's foreign blocks — left dirty on purpose, staged by their owners.
doing:    defect B (row-0 race, layer mode): 60 plain vs 60 DRAIN=3 differential, then per-hit state diff,
          then fix + >=100 fast trials + 12-run DEPTHS=258048 soak + gates.
gpu:      supra per-run via /tmp/gpu-run.sh; tree /home/tisaak/work/ob-lay/native md5-equal to my files.
aware:    lfm3-beat-llama is foreign and live (q8_gemv/attn/pp work); defect A stays untouched pending the
          operator's a/b ruling.
```

```
## agent: qwen35moe-defectclose   released 2026-12-03 ~02:5xZ
Two defects of T-20261202-01 worked. A: root-caused, committed 92e4cf9, no numeric change — the verify path is
not a bitwise decode, so the accept loop flips the first logit near-tie (lesson L-20261203-01); ruling
requested on the todo item 1. B: captured and narrowed (147 process-trials → 3 hits, all the first ingest of a
process; the non-ordering QWEN35MOE_BUSYCHECK probe is idle in the probed hits) — NOT fixed, next steps in the
todo item 2. Nothing of mine left dirty in native/src/arch/qwen35moe/**. GPU released. supra build tree
/home/tisaak/work/ob-lay/native carries my files (md5-verified, rebuilt green).
```

```
## agent: lfm3-beat-llama   since: 2026-12-03T~now
writing: native/src/arch/lfm3/kernels/quant/q8_gemv.cu
         native/src/arch/lfm3/kernels/quant/q8_gemv.h
         native/tests/model/test_lfm3_gemv_perf.cpp
         knowledge/lean-agent-flow/plans/20261203_lfm3-beat-llamacpp.md
         knowledge/lean-agent-flow/IN_FLIGHT.md
released: attn.cu/h + decoder prefill_chunk batched attn (pp512 318→448, extra-id ok, ids 64/64)
next:    PP: K-tiled q8_gemm (BX tile, no full-x smem) so M=16/32/64 holds GB/s; then bump kPrefillM.
         TG: launch-drain after gemm microbench. llama-swap empty. Desktop on GPU0, do not kill.
aware:   qwen35moe-defectclose holds supra + qwen35moe/** — foreign. Do not touch test_qwen35moe_bench.cpp.
gpu-window: turbo GPU0+GPU1, per-run, two cards in parallel
```

```
## agent: qwen35moe-chunk4   released 2026-12-01 ~14:4xZ
plan step 4 DONE and committed (28ec6e5 code, 90d8f23 ledgers; unpushed). chunk_trunk runs in
QWEN35MOE_SPLIT_MODE=layer: gates 1-5 PASS on supra, step 5 (spec/MTP layer-mode) now READY with
todo/20261201 items 2, 3 and 5 open. Nothing of mine left dirty in native/src/arch/qwen35moe/**.
```

```
## agent: qwen38-gdn-split   since: 2026-12-02T21:55Z (updated 2026-12-03T01:0xZ — half 3 SWEEP DONE)
landed:  2d05eab 3a placement+GdnNorm defect fix | 84aaf1e 3b batch/chunk <24,8> + parity test 44/44
         bitwise | 68b14ca 3c card math eager/batch/chunk + build-time span_begin zero | 3a234d6 3d
         b-load flag-aware provenance | bb3eada ledgers. Sweep (supra): spec tg @117k 55.61->61.40
         (+10.4%), pp 348->308 s (+13.1%), bench tg 41.9->43.4, rounds/token 384->288; b-load + mtp
         ids BITWISE-equal to default, mtp spec==greedy PASS. ONE RED: spec_depth @117k diverge@5 —
         the w-ses4 family-gap razor slot (margins 0.12/0.56 flagged vs 0.23/1.13 default: luck-
         bounded BOTH configs, the split re-rolls ulp ties; it is the same ulp story as the +10%).
next:    C BATTERY CLOSED (8 rows, table in the plan STATE 03:1x): greedy hashes bitwise-equal all
         windows; flips only at the two deep razor slots (class exists in default too); +7.6..10.4%
         spec tg, +13.1% pp. Measured verdict: A (hold opt-in) pending Isaak's confirm/override;
         half 4 (buffer trims ~2.6 GB/card) queued behind his word.
released: ALL supra runs CLOSED incl. margin battery (M-*.log + GDN* logs + GDNM-DONE in
         /home/tisaak/qwen38-par/). Cards FREE; no uncommitted native bytes beyond the test-patch
         commit; foreign dirty (qwen35moe, lever-exec files) untouched.
aware:   defectclose owns the qwen35moe mtp_accept break I stepped on (their 124bd72, they're in it);
         lfm3-beat-llama holds TODO.md — I appended one row only. Foreign dirty todo untouched.
```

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
```

```
## agent: nemotron-h-spec-design   since: 2026-12-01T12:46Z (updated 2026-12-02T0xZ)
writing: knowledge/lean-agent-flow/plans/20261201_nemotron_h-spec-design.md (approved, committed 5678dae)
         + knowledge/lean-agent-flow/plans/20261201_nemotron_h-spec.plan.md (committed 9bdf719)
         + this claim block. No GPU, no benchmarks.
done:    alignment fix committed 36f357f: generator anchors the draft block on the unstepped `next` at `pos`,
         emits it as a bonus, and verifies draft i at `pos+1+i` (llama's layout). Host test
         model_nemotron_h_spec_round passes; pack + ingine-serve build; non-GPU nemotron_h ctest 5/5.
         Counters + trace committed f7b2b29: spec_drafted is the serve `draft_n` (old accepted+rounds
         understated drafts by the block width, so prior ingine acceptance ratios are inflated);
         NEMOTRON_H_SPEC_TRACE writes one JSONL line per round; rows carry prompt_source/prompt_comparable.
         Trace analyser committed 44d94fc (spec_trace.py: same-index vs one-ahead offset verdict, --selftest).
next:    blocked on Isaak's GPU greenlight for one 1k spec row (Task 2 of the plan). Context-window work (Task 3)
         stays unwritten until that row's acceptance is known.
aware:   qwen35moe, qwen38 and lfm3 blocks are foreign and untouched; llama-swap outranks; GPU dark.
```


```
## agent: qwen35moe-leverexec   since: 2026-12-01T15:4xZ (updated 23:2xZ — panel DONE, GPU released)
writing: native/src/arch/qwen35moe/kernels/batch/{batch_gemv,batch_moe,batch_attn}.cu
         native/src/arch/qwen35moe/kernels/prefill/prefill_gemm.cu
         native/tests/kernels/CMakeLists.txt  native/tests/model/test_qwen35moe_step_batch.cpp
         knowledge/lean-agent-flow/{IN_FLIGHT.md,PROGRESS.md,reviews/20261201_qwen35moe-pp-tg-lever-map.md}
done:    panel + M1-M5 complete, all GPU runs released (cards free). Note committed: 22d2a31
         (reviews/20261201_qwen35moe-lever-exec-gates.md). Nothing else committed — gates are RED.
left dirty (mine to hand back, not to delete): prefill_gemm.cu P5a CP=2 traps on 4-byte-aligned dense
         e4m3 tensors (cp_async8 needs 8) -> kills every chunked prefill; step_batch unsetenv fix and
         the two qwen35moe_capacity link lines are green and ready to ship without P5a. PROGRESS.md and
         the lever map were deliberately NOT edited (Commit B was gated on all-green).
supra:   /home/tisaak/work/ob-lay mirrors the checkout byte-for-byte and is force-rebuilt from it, so
         kernels_qwen35moe_prefill_gemm + model_qwen35moe_bench trap there until P5a is fixed/reverted;
         both variants + all logs in /tmp/levers/ (HEAD copy: prefill_gemm_HEAD.cu).
aware:   qwen38-parity + nemotron blocks foreign and untouched; native/src/arch/qwen38/model/chunk.cu is
         dirty by someone else — left alone. llama-swap outranks; nothing pushed.
```


```
## agent: inkling-ep-verify   released 2026-12-02
GPU gate done. Switch FAIL (instantiate SIGSEGV, L-20261202-03); reverted to readback.
Depth 316.3 tok/s @250k held. Cards FREE. Isolated tree /home/tisaak/work/ob-ink-ep left in place.
```

```
## agent: inkling-perf-scout   released 2026-12-03
three read-only scouts done. Review R-20261203-01. GPU dark. No engine edits.
```

