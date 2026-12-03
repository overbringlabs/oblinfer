# In flight

Live claims only. Rewrite or delete **your own block**; never another agent's.
A claim older than ~15 minutes with no matching fresh write is stale — delete it.

This file is a whiteboard, not a ledger.

```
## agent: qwen35moe-p5a   since: 2026-12-03T~14:4xZ (updated after the opcode gate)
writing: /tmp/fp8mma_probe.cu (supra + local) — standalone P5a opcode gate, no repo file yet
         next write-set if the gate passes: native/src/arch/qwen35moe/kernels/prefill/prefill_tile.cuh,
         prefill_gemm.{cu,h}, native/src/arch/qwen35moe/model/placement.cpp,
         native/tests/kernels/{test_qwen35moe_prefill_gemm.cpp,bench_prefill_gemm.cu},
         native/tests/model/test_qwen35moe_bench.cpp (only a flag read),
         knowledge/lean-agent-flow/{IN_FLIGHT.md,PROGRESS.md (only if ship),
         reviews/20261201_qwen35moe-pp-tg-lever-map.md items #3/#5}
next:    gate = does QMMA.16832.E4M3.E4M3 hit ~2x the mma-f16 rate on sm_120a? NO -> null result,
         flag never exists, claim released. YES -> alignment cure (a) in placement.cpp (ep dense slots
         are raw sums, 4-aligned; span/layer slots already kPlaneAlign=256) -> re-gate capacity +
         upload -> wire QWEN35MOE_PREFILL_FP8MMA default-OFF behind the FP64 oracle -> pp rows.
aware:   qwen35moe-p1-remnant holds kernels/attn/{attn_mma.cuh,prefill_flash.cu} — foreign, untouched.
         lfm3 holds arch/lfm3/**; inkling-kv4 holds arch/inkling/** — foreign.
gpu-window: ~1 probe run queued behind the inkling bar sweep; pp rows (>=3 x 2 depths) only if the
         gate passes. Per-run flock via /tmp/gpu-run.sh, never a loop inside the lock.
```

```
## agent: qwen35moe-p1-remnant   since: 2026-12-03T~now
writing: native/src/arch/qwen35moe/kernels/attn/prefill_flash.cu  (Q-as-B transposed MMA variant
         `prefill_flash_mma2_kernel` behind QWEN35MOE_ATTN_MMA2, default OFF = byte-identical)
         knowledge/lean-agent-flow/{IN_FLIGHT.md,PROGRESS.md (only if ship),
         reviews/20261201_qwen35moe-pp-tg-lever-map.md (item #8 result row)}
next:    implement -> supra build -> FP64 gate (kernels_qwen35moe_prefill_attn, all mma shapes +
         head split) -> timed rows splits pinned 2/4 @32768+258048 x >=3 runs -> decode row +
         ids parity 4096/16384. <=4% at controlled blocks = null result, flag stays off, no commit.
aware:   lfm3-beat-llama live on native/src/arch/lfm3/** — foreign; qwen38-gdn-split knowledge/**
         plan files — foreign. llama-swap outranks; GPU per-run only via /tmp/gpu-run.sh.
gpu-window: expect ~60-90 min of per-run gpu needs (gate + ~24 bench runs), FIFO.
```

```
## agent: qwen38-gdn-split   since: 2026-12-03T07:1xZ (updated 08:4xZ — reviews IN, rulings asked)
landed:  P-20261203-01 portfolio + 3 deepseek-flash adversarial reviews (tg/pp/inkling+fleet), all
         load-bearing rows parent-verified in code (incl. llama.cpp INKLING2 support + the 2x hop
         slot waste + slice-2 bitwise + 398 prod row). ADDENDUM carries corrected verdict tables,
         pinned bars, kill-pool audit, physics ruling (1760 = 63.1 TF/s/card; not lever-reachable).
next:    awaiting R1/R2/R3 (todo/20261203_beat-llamacpp_priority.md). NO code, NO GPU until ruled.
aware:   use workspace-relative paths this session (an absolute-path alias broke mid-run; handle +
         relative resolve fine). inkling EP+KV-split already shipped -> AGENTS.md line is stale
         (flag to owner).
```

```
## agent: qwen35moe-defectclose   released 2026-12-03 ~04:5xZ
DEFECT B FIXED: the lazy FP32 weight views were filled by a synchronous cudaMemcpy on the legacy stream, which
orders nothing against the layer split's private non-blocking streams — a process's first ingest could read
zeros. stream_write() + per-card handoff syncs (decoder.cu), QWEN35MOE_F32PROOF 8 RACE -> 0, 110 fast-repro
processes clean, 12-run DEPTHS=258048 soak clean, gates green with ids unchanged. Lesson L-20261203-02.
DEFECT A stays as committed (92e4cf9) awaiting the operator's a/b ruling — no spec numerics or gates touched.
Files of mine are committed; nothing left dirty in native/src/arch/qwen35moe/** or native/tests/model/**.
supra: /home/tisaak/work/ob-lay/native rebuilt from my files (md5-equal, all targets build), GPU released.
```

```
## agent: lfm3-beat-llama   since: 2026-12-03T~now
writing: native/src/arch/lfm3/kernels/quant/q8_gemv.cu
         native/src/arch/lfm3/kernels/quant/q8_gemv.h
         native/src/arch/lfm3/model/decoder.cu
         native/src/arch/lfm3/model/decoder.h
         knowledge/lean-agent-flow/plans/20261203_lfm3-beat-llamacpp.md
         knowledge/lean-agent-flow/IN_FLIGHT.md
released: preq activations + BX=128 → pp512 8258 (llama 15124, 1.83x). attn 10 ms, MMA 169 GB/s.
next:    PP: MMA DRAM rate (169 vs 353 GB/s in qonce gemv). TG: qonce 70% of decode. Desktop on GPU0.
aware:   qwen35moe holds decoder.cu/h + test_qwen35moe_bench.cpp — foreign.
gpu-window: turbo GPU0+GPU1, per-run, two cards in parallel
```

```
## agent: qwen35moe-chunk4   released 2026-12-01 ~14:4xZ
plan step 4 DONE and committed (28ec6e5 code, 90d8f23 ledgers; unpushed). chunk_trunk runs in
QWEN35MOE_SPLIT_MODE=layer: gates 1-5 PASS on supra, step 5 (spec/MTP layer-mode) now READY with
todo/20261201 items 2, 3 and 5 open. Nothing of mine left dirty in native/src/arch/qwen35moe/**.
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

```
## agent: inkling-perf-nsys   released 2026-12-03
T-20261203-01 done. Hop return ON the critical path. CS=16 dead. Cards FREE.
```

```
## agent: inkling-hop-parts   released 2026-12-03
hop-return sub-batch default 8. 250k 2572→2722 pp. Cards FREE.
```

```
## agent: inkling-pp-adversary   released 2026-12-03
R-20261203-02 landed. 1 KILL, 3 KILL, 2 REWORK. No GPU, no engine edits.
```

```
## agent: inkling-kv4-compact   since: 2026-12-03
writing: native/src/arch/inkling/model/{model_data.h,prefill.cpp,prefill.h}
         native/src/arch/inkling/kernels/prefill/{prefill.h,moe.cu,wgemm.cu}
         native/tests/prefill/{test_moe.cpp,bench_prefill.cu}
         knowledge/lean-agent-flow/{IN_FLIGHT.md,PROGRESS.md}
landed:  b64ed49 KV 4/8 + compact hop return; prefill_moe ALL PASS (scatter==merge bitwise).
next:    GPU rows on supra when free: 3072 + 250k, kv4/8 and compact A/B. BITLOCK failure predates me
         (reproduced with my files stashed) — not mine to fix.
gpu:     waiting; qwen35moe bench holds the pair. Per-run flock only.
aware:   qwen38-gdn-split claims "I3 already 4/4" — HEAD had 3 (verified at 0b4804a); parent check wins.
```

