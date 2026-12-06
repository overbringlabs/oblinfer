# In flight

Live claims only. Rewrite or delete **your own block**; never another agent's.
A claim older than ~15 minutes with no matching fresh write is stale — delete it.

This file is a whiteboard, not a ledger.


```
## agent: vision-impl   since: 2026-12-04T~now (plan P-20261204-01, order: qwen35moe -> qwen38 -> inkling)
landed:  40da3e1 phase 0+2 (oracle tool + shared image/serve layer, CPU gates green, bicubic bitwise=torch)
         ab11339 phase 3 (oblinfer_qwen3vl_vision: kernels ALL PASS, model gate PASS vs BOTH checkpoints)
in flight: qwen35moe phase 4 (turbo + supra build-q35srv): mrope/chunk rope/mtp fill/graph is_rope/rope_delta
           wired; generator Prompt path done; 2 host-crash bugs found by gate + fixed (host pos arrays now
           staged device-side; pinned off element-vs-byte). Re-running gates: q38 on turbo (/tmp/q38v2.log),
           q35moe sanitizer still on supra (/tmp/vs2.log, pre-fix binary — will rerun after).
writing: native/src/arch/{qwen35moe,qwen38,inkling}/** (files above), native/tests/{model,vision,image,vision}/**,
         tools/{qwen3vl_vision_oracle.py,vision_smoke.py}, runtime-manifest.json (only after inkling gate),
         knowledge/lean-agent-flow/{IN_FLIGHT.md,PROGRESS.md,plans/20261204_vision-support.md (amendments)}
done also: inkling phase-1 CODE (vision.h/cpp device+encode_to_device, generator GPU-choice, runtime.h
           device(); build-inkling + targets compile) — supra gate + manifest flip PENDING.
gpu-window: supra per-run via /tmp/gpu-run.sh; turbo free after gates; llama-swap outranks everywhere.
```

```
## agent: qwen35moe-chunk512-remtest   released 2026-12-03 ~18:30Z
DONE. Audit item (B) = REAL GAIN. Layer mode: chunk 512 vs 256 -> pp +6.4% @258048 / +16% @32768 (f16),
+7.4% / +19% (fp8); 512+fp8 = 3264 tok/s @258048 (+10.2% over today's 2962 control). Decode unchanged
(103/173). ids "PASS identical" vs token arm @4096/16384 (512 f16 & fp8). Chunk 1024 NOT reachable:
prefill GEMM "invalid argument" at M=1024 (kernel cap, not VRAM). Ceiling bump kPrefillRows 256->1024 was
MEASUREMENT-ONLY, REVERTED (workspace + supra, bench rebuilt at 256); no engine commit — a ship needs the
owner to raise the ceiling to 512 + flip default chunk (serving-profile + capacity decision). Logs:
supra ~/keep/chunk512/ (timing+parity, RESULTS.md). GPU released, tree clean.
```

```
## agent: qwen35moe-p5a   released 2026-12-03 ~16:3xZ
P5a DONE, shipped default-OFF (ffebebc alignment, this commit e4m3 path + flag + rows). QMMA e4m3 is 2.00x the
f16 opcode rate on sm_120a; dense GEMM 1.5-1.9x; pp +7.1% @32768 / +3.9% @258048, decode unchanged, oracle
143/143 green, e4m3 arm 1.5-2.7e-2 (own bound 5e-2). NOT default: it breaks the lossless chunk-vs-token ids at
4096 (one flip, near-tie) — ruling in todo/20261202 item 3. NOTE for the attn agent: the placement cure moved
every expert-parallel dense plane to a 16-byte base (numerics identical, addresses shifted) in ob-lay's build.
```

```

```
## agent: qwen38-gdn-split   since: 2026-12-03T07:1xZ (updated 08:4xZ — reviews IN, rulings asked)
landed:  P-20261203-01 portfolio + 3 deepseek-flash adversarial reviews (tg/pp/inkling+fleet), all
         load-bearing rows parent-verified in code (incl. llama.cpp INKLING2 support + the 2x hop
         slot waste + slice-2 bitwise + 398 prod row). ADDENDUM carries corrected verdict tables,
         pinned bars, kill-pool audit, physics ruling (1760 = 63.1 TF/s/card; not lever-reachable).
landed2: A/yes/yes IN. I0 BAR + SAME-TEXT ROWS ALL MEASURED: engine 3305.9 pp / 117.4 tg @251,578
         real-corpus ids vs llama 1038 / 17.75-on-41.0-off -> 3.2x pp, 2.9x tg-best, 6.6x tg-served.
         KEY CORRECTIONS: banked 316.3 tg was a repeat-fill artifact (drafter aces self-similar
         text; real acceptance 1.6 tok/verify @250k); hop exposure post-b64ed49 measured ~8% ->
         I1-follow CLOSED; NEW inkling tg #1 = context-degrading DSpark acceptance (probes, no
         kernels). All artifacts /home/tisaak/inkling-bar/ (disk). Bench --long-file landed (e8d6faa
         +1 fix). b64ed49 shipped I1+I3 mid-review (L-20261203-03).
landed3: GENERATOR PORT COMPILES (ab77057): model/generator.cpp (greedy v1, Extend/Checkpoint/None
         reuse, spec driver = depth-test loop transcribed), Decoder::reset_states, ingine_model
         gated on PACK=qwen38 - ingine-serve BUILDS on ob-38 build-q38srv (fresh pack configure;
         ob-38 default tree stays inkling). Serve smoke QUEUED (tools/qwen38_serve_smoke.sh): two
         boots (default + GDN-split), 3 chat calls each (cold/extend/divergent), server HOLDS the
         gpu lock for its lifecycle <=11 min/boot - other agents' runs queue ahead in flock.
landed4: serving smoke deepened - Qwen3 BPE family in shared text layer (ec64ef8, goldens 15/15, inkling suite unbroken), serve boots+renders+200-OK at 131k ctx (262k OOMs, KV differs from inkling); OPEN bug: stop-on-token-1 (ordered suspects in handover SS6). ARCHITECTURE HANDOVER written: plans/20261203_qwen38-architecture-handover.md - incl. the Qwen3.6-27B answer (Shape27 IS 3.6-27B, model_data.h:136; safetensors export is the only condition).
released: bar chains all closed; no GPU held now.
gpu-window: ~2h remaining of the R3 allowance, per-run flock, idle-gated chains only.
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
released: pp512 8258→9226-9538 (kPrefillM=512, tiles_m share W via L2). GEMM now ~50 TFLOP/s
         vs llama's ~52 → GEMM parity. Remaining gap: attn 7.8 ms + ~5 ms tails/gaps.
next:    BLOCKED on a ruling: fp16 tensor-core flash attention would move attn 7.8→~2 ms but
         changes QK numerics and so risks the 64/64 ids gate. No lfm3 code dirty.
aware:   qwen35moe holds decoder.cu/h + test_qwen35moe_bench.cpp — foreign. ncu is
         permission-blocked on this host (ERR_NVGPUCTRPERM) — no counter profiles available.
gpu-window: turbo GPU0 (official, desktop) + GPU1 (clean, ~10% faster), per-run, two cards in parallel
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
## agent: nemotron-h-spec-design   since: 2026-12-01T12:46Z (updated 2026-12-04T01:2xZ)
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
next:    GPU row attempted 2026-12-04 on turbo: llama-swap reloaded inkling within seconds of an unload, so the
         1k spec row OOMs (no fault in our code). Needs a real window. Landed instead: NEMOTRON_H_CHUNK_TIME stage
         timer (eab005f) and plans/20261204_nemotron_h-pp-tg-levers.md (port map from the three Neon packs;
         MoE prefill = host-loop per-token GEMV, Mamba prefill = serial per token -> batching buys nothing).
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
## agent: inkling-decode-accept   released 2026-12-03
R-20261203-03 + L-20261203-04. Acceptance is text (not depth); spec not bitwise-plain; decode at
the memory wall. Lookup drafter landed env-gated, default off. Cards FREE.
```

```
## agent: qwen4-qsa   since: 2026-12-06T01:2xZ
writing: native/src/arch/qwen4/kernels/qsa/** (NEW: qsa_ref.{h,cpp} CPU reference, qsa_indexer.cu|.h,
         qsa_attn.cu|.h decode kernels), native/src/arch/qwen4/kernels/CMakeLists.txt
         native/tests/{kernels/test_qwen4_qsa.cpp, model/test_qwen4_qsa_ref.cpp} + tests CMakeLists
         native/src/arch/qwen4/CMakeLists.txt + README.md
         knowledge/lean-agent-flow/{IN_FLIGHT,PROGRESS,TODO}.md + todo/20261205_qwen4-pack.md
why:     Isaak "go ahead" on T-20261205-01 slice 2 (QSA kernels). Numerical semantics from the local
         transformers 5.20.2 qwen4_exp module (ground truth); decomposition + tie-break rules from
         basalt (~/build/basalt src/models/qwen4exp/kernels/qsa*.cu, parity suite, oracle vectors);
         llama.cpp ggml-cuda/lightning-indexer.cu as the second reference. Decode path first;
         prefill indexer (chunked topk, prefill/decode selection consistency) = sub-slice 2b.
refs:    ~/build/basalt qwen4exp pack (kernels, tests/models/qwen4exp/kernels/*_parity.cpp,
         tools/qwen4_golden.py, docs/precision/qwen4-35b-a3b.md); ~/build/llama.cpp qwen4exp.cpp.
gpu:     local GPU0 (turbo, bus 04:00.0, 16.4 GB free per cudaMemGetInfo, CC 12.0) PER-RUN only.
         GPU1 = strata-q4-lite (owner, do not touch). supra DARK: owner llama-server on both 5070 Ti.
aware:   qwen38/nemotron_h/qwen35moe dirty files foreign, untouched; qwen4 scaffold (53263c2) is mine.
## agent: qwen4-pack   released 2026-12-06
R-20261206-01 landed: `reviews/20261206_qwengine-qwen4-optimizations.md` — qwengine + QEngine map
for the qwen4 pack (slice 4 PLE design input + post-slice backlog); design-input pointer added to
`todo/20261205_qwen4-pack.md`. Turbo gates re-run green on sm_120 (qsa 10.99 s + gr 1.03 s, 2/2,
/tmp/q4-ctest-turbo.log); record corrected: the lancer re-run was host-oracle only. No engine code,
no GPU held. Cards FREE.
```

```
## agent: qwen35moe-unsloth-native   since: 2026-12-06T~now (was: mmangkad-canonical)
writing: tools/qwen35moe/mk_canonical.py (DELETING — operator re-ruled: no conversion, native compat)
         knowledge/lean-agent-flow/{IN_FLIGHT,PROGRESS}.md
         next (this step's write-set): native/src/kernels/quant/gemv.{h,cu} (Fp8GemvArgs.row_scales,
         fp8_gemv per-row + cpu ref), native/src/arch/qwen35moe/model/{decoder.cu,decoder.h} (init format
         probe: weight_scale [rows,1] BF16 -> row mode; head format select), batch/chunk/tp call sites,
         exchange post_sum scale fold; native/tests/kernels/test_qwen35moe_* + new row-scale cases.
why:     Operator ruling: oblinfer must natively load unsloth/Qwen3.6-35B-A3B-NVFP4 (safetensors, on
         /DATA/llm/huggingface/hub on both supra and turbo) — Q8-class lm_head is a requirement, so the
         nvidia NVFP4-head export is out as the target. Also must support Ornith-1.5-35B-A3B-NVFP4
         (safetensors not on either box yet — GGUF ignored). Gaps: per-row BF16 FP8 scales everywhere
         + FP8 head path (fp8_gemv + existing dense::argmax wiring). TP: scale after partial sum.
gates:   host: gemv row-scale oracle vs cpu ref; names/placement for weight_scale [rows,1]. GPU: boot
         unsloth on turbo at 262144 K8V8 + spec + MTP drafter, coherent greedy completion; nvidia arm
         stays byte-identical (per-tensor path untouched when row_scales==nullptr).
aware:   qwen4-ple-slice4 is LIVE on qwen4 files + ledgers — path-selective commits. kernels/quant/gemv
         is shared by other packs: additive field only, default null = today's behavior.
gpu-window: turbo per-run boots (~1 min load at 262144); no lock held.
```
