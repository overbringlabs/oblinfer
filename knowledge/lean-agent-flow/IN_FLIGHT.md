# In flight

Live claims only. Rewrite or delete **your own block**; never another agent's.
A claim older than ~15 minutes with no matching fresh write is stale — delete it.

This file is a whiteboard, not a ledger.

```
## agent: qwen4fast-study   since: 2026-12-08T~now (PDL port wave, funded by Isaak; increment 1 = qwen4 gr+qsa)
writing: native/src/arch/qwen4/kernels/{gr/gr.cu,qsa/qsa_indexer.cu} + NEW kernels/common/pdl.cuh (qwen4-local
         copy, Attribution: inkling common/pdl.cuh <- fngine Apache-2.0), native/tests/kernels/{test_qwen4_gr.cpp,
         test_qwen4_qsa.cpp} ONLY if gates need env additions, ledger files (IN_FLIGHT,PROGRESS,TODO,DECISIONS.md,
         decisions/20261208_pdl-port-funded.md, plans/20261208_pdl-port.md).
NOT touched: decoder.{h,cu}, kernels/dense/, kernels/quant/, gdn/ (qwen4-mtp live), qwen35moe/**, qwen38/**,
         inkling/**, nemotron_h/**. Default OFF = plain launches (QWEN4_PDL unset) - byte-identical call graphs.
next:    increment 1 gates: kernels_qwen4_{gr,qsa} device-green on supra (per-run flock), then tg ON-vs-OFF ids
         row (needs qwen4-mtp's current HEAD baseline - asking). Then increments: ple+router chain; decoder
         call-site adoption AFTER qwen4-mtp releases; then qwen35moe/nemotron_h/qwen38 per plan ordering.
coord:   messages sent to 3817469 (qwen4 territory + tg baseline), 856836 (qwen35moe queue), 3891152 (NEMO queue).
```

```
## agent: qwen4-mtp   since: 2026-12-08T~now (PR-5e FP8 dense - increment 5b: lm_head/packing)
writing: native/src/kernels/quant/gemv.{h,cu} (MXFP8 tool), native/src/arch/qwen4/model/decoder.{h,cu}
         (build_mxfp8_planes, dense_gemv MXFP8 dispatch), native/tests/kernels/test_quant_gemv.cpp,
         native/tests/model/test_qwen4_decoder.cpp (quality gate both formats); ledger.
landed:  increment 1 FP8 quantizer (0a58940); increment 3 MXFP6 codec+gemv (9269b9f); increment 4 GDN/QSA MXFP6
         wiring + gate - top-1 96.9%, ~9% tg (59.6->64.8); increment 5a MXFP8 shared_expert tool+wiring -
         quality-safe (98.4% top-1, KL 5e-03) but tg-NEUTRAL (64.5 vs 64.8): shared_expert [512,2048] is
         latency-bound, not bandwidth-bound; frees ~126MB VRAM. Default path byte-identical throughout.
next:    the real tg levers are the BIG bandwidth-bound blocks - (b) 6-bit-pack the MXFP6 GDN codes (2x->2.67x,
         applies to the +9% block, biggest remaining win I own), (c) q/k/v/o tier. lm_head (1GB) is PR-5f
         (agent 3859771) - do NOT touch :573/:590/:1324. Honest ceiling on turbo (0.9 TB/s, dual-card no-P2P):
         ~65-75 tok/s decode after my levers; multi-hundreds is a single-5090 thing.
coord:   PR-5f = jmeans-MXFP6 exact-argmax lm_head (agent 3859771); I flag decoder.cu release when done.
pr5d:    drafter gate RED (f86f6db); DFlash2 priors avg_accept 3.2-7.2 (agent 3859771 §C6).
gpu-window: turbo per-run; honor /tmp/turbo-gpu.lock; never touch foreign llama-swap seats or sibling benches.
aware:   94e527c decode-graph + 28f7e47 batched GEMV committed. I am the active decoder.cu + dense_ops editor.
```

```
## agent: inkling-sealkv   since: 2026-12-08T~now (P-20261207-05 S4)
writing: (S4) native/tests/model/test_inkling_seal_quality.cpp (+ CMake), gate scripts in
         supra/turbo /tmp/ (tree files only); S5 docs after. S3 is CLOSED (this commit).
landed:  S3a 64f3b7c8, b0 7b9fdc6158 (L-20261208-02), b1 55093c070a, b2 baaeab03c9,
         S3c-1+2 839cc158e, S3c-3+S3d (this commit): capacity shrink + prefill resolver +
         park/restore + --kv-seal CLI. ALL gated on supra sm_120: kernels_seal/state PASS,
         model_inkling_seal_runtime 5/5 bit-exact (incl. park after overwrite), kernels_attn
         + model_runtime flag-off byte-identical. Crash loop convicted 3 bugs (cast, unsynced
         upload, Tensor-default 2-byte trap) - all code-commented.
next:    S4 quality battery on REAL weights, BOTH hosts: PPL/KL/top-1 envelope vs fp8, ids
         re-baseline (tolerance regime), spec-violation 0 at m<=8, EP 4+4 bit-identity, graph
         replay with growing pos, park/restore byte-exact at 250k. Needs long GPU windows -
         llama-swap seats outrank, per-run flock, turbo lock honored.
released: runtime.cpp/head.cu to the jmeans wave for step 4b (they ack'd; rulings delivered with
         citations - see PROGRESS S3d entry).
gpu-window: none held.
```

```
## agent: qwen35moe-chunkpipe   since: 2026-12-08T~now (gap 1: fp8 experts in ep/layer - landed, gating)
writing: native/src/arch/qwen35moe/kernels/moe/fused_experts.{h,cu}, kernels/batch/batch_moe.{h,cu},
         model/decoder.cu (guard out, tables carry the format flag, shared-expert fp8 arms x3),
         knowledge/lean-agent-flow/{IN_FLIGHT,PROGRESS}.md + todo/20261208_layer-mode-turbo-gaps.md
next:    2k gate PASSED + 105k rows in (EP pp 2377 vs TP 3126; EP REJECTED as turbo profile - ruling
         restored to LAYER MODE, which now boots the unsloth arm but OOMs at 262k, 579 MiB free on
         the primary). FIT LANDED (0c6f418 + this step): byte-balance over EFFECTIVE per-card bytes
         (model bases, drafter footprint charged to span 0, head + MTP block homed on the primary
         where the drafter borrows them), tail hop at all three trunk exits, owner-card state/record/
         replay in the verify path, harness device-pair fixes. Gate now: FULL rebuild on turbo (the
         garbled-text serve run used a stale binary), then serve layer text+acc vs tp-megatron.
         QWEN35MOE_DEVICES=1,0 pinned throughout.
why:     the "gated" framing was wrong (Isaak): engine coverage gap, not a checkpoint thing - the
         unsloth bytes run PP in llama.cpp on this box. The inkling EP precedent was then measured
         for qwen35moe and REJECTED (full dense on the primary per token); the ruling's layer-mode
         prescription stands, unblocked by the fp8 arms. Released the chunk-pipeline claim; this is
         its successor step.
gpu-window: none held; honor /tmp/turbo-gpu.lock; turbo runs are ssh turbo.local only (this box is NOT
         turbo - single 4070 SUPER, owner's work on it).
aware:   qwen4-mtp + qwen4-slice5-engine active on qwen4; nemotron_h active; inkling-sealkv active;
         qwen38 files dirty in the tree are the crashed qwen38-ctx-step01 session's parked work - not mine.
```

```
## agent: qwen4-mtp   since: 2026-12-08T~now (batched verify / step_batch - PR-5c-ii CLOSED, this is the PR-5d lever)
landed:  increment 1 committed `2a4a14a` (step_batch: looped causal body + batched lm_head_ids B<=8 + the
         QWEN4_STEPBATCH gate) + the GDN gate_sigmoid fix `85ea0c1` (the conv.h field was never committed so
         HEAD's qwen4 pack did not build). enqueue_body split into enqueue_body_layers + head (behavior-preserving).
next:    GATE GREEN on supra (QWEN4_STEPBATCH=8, jmeans ON): batched ids == serial greedy bit-for-bit n=1..8 +
         deterministic. Increment 2 next: batch the per-layer GEMVs (bf16/fp8/nvfp4_gemv_batch) over multi-row
         activations - the actual amortization win (61.7% dense-GEMV cost falls ~N-fold). The parked batch/ copy
         (qwen38 batch_gemv) is the candidate machinery; may link qwen35moe_batch instead.
writing: native/src/arch/qwen4/model/decoder.{h,cu}, native/tests/model/test_qwen4_decoder.cpp,
         native/src/kernels/gdn/conv.{cu,h} (mine, committed), + parked untracked native/src/arch/qwen4/kernels/batch/
why:     qwen4 ~60-72 tok/s non-spec; llama.cpp 131-206 on the same supra WITH speculative decoding (inkling
         SpecLoop: drafter + batched verify + accept). step_batch is the batched-verify foundation.
coord:   PR-5f lm_head DONE (agent 3859771, 6bc9b38); decoder.{h,cu} mine. mtp.cu drafter fix -> agent 4043137
         (blocked on my gate result). batch/ copy (qwen38 batch_gemv) parked untracked for increment 2.
gpu-window: supra build-sb (compile, no lock); the gate run needs /tmp/supra-gpu.lock. Never touch foreign seats.
aware:   PR-5c-ii graph capture is only ~5% (GPU-bound) - CLOSED as a finding. Batched verify is the real lever.
```

```
## agent: nemotron-depth   RELEASED 2026-12-08 (T0a/T0b handoff; no live claim, no held GPU)
landed:  B1 split-K decode `a9455ff`; G0 `d5f14fa`; B0 `7009a1f` +
         correction `5dad2a7` (EP = +10 % on supra (1.06 vs 1.17 ms),
         NOT enabled; B7 first step is the ring round measurement).
         T0a partial `plans/20261207_nemotron_h-depth-bars.md`: llama 258048 supra
         146.92 spec0 / 212.50 spec1 (acceptance 0.958), prefill 6138.58 / 5040.37.
blocker: the oblinfer 258048 rows cannot run yet - prefill was still going after 85 min and the
         driver hit its 90 min ceiling with no report. Shallow prefill is 162.4 tok/s at 1024
         tokens vs llama 6139, and prefill_attn is the naive per-(row,head) loop (quadratic).
         **B2/B3 are prerequisites for a depth row, not follow-ups.** Order to resume:
         B2 tiled prefill attention (`kernels/attn/prefill_attn.cu`, oracle = the naive path in
         `tests/kernels/test_nemotron_h_attn.cpp`) -> B3 MMA -> then the two oblinfer rows.
T0b:    turbo tree `/home/tisaak/work/ob-nh` built green (oblinfer + oblinfer-bench, 2026-12-08);
         HF data at `/TANK/nh-data/hf` (22.76 GB). Two gaps: `/TANK/nh-data/gguf` holds broken
         symlinks (re-copy with `rsync -aL`, ~19.7 GB) and llama-server needs libnccl.so.2
         (344 MB, `/lib/x86_64-linux-gnu/` on supra) or a no-NCCL build.
next:    nobody. Whoever takes this: the plan (P-20261207-04 §8) is the task table; the bars doc
         says exactly which rows are missing and why.
released: all native/ paths. Nothing of mine is uncommitted in code.
gpu-window: none held (supra 2/2 MiB, turbo idle).
```

```
## agent: Pr3HopFp8   since: 2026-12-04T~09:2xZ
writing: native/src/arch/inkling/model/spec.cpp   (OBLINFER_LOOKUP=2 adaptive + conf promotion; :229-249
         lookup block, the round-trace line, the mode parse)
         knowledge/lean-agent-flow/IN_FLIGHT.md (this block, deleted in the commit)
goal:    P-20261204-02 PR-5 (WS-T2/T3 gate): width promotion (conf 0->1 on real proposals) +
         width-aware adaptive override (2*acc >= m-1), measured on repeat vs prose corpora at
         8k/32k/250k, both rigs; flip default iff every criterion holds, else ship opt-in.
invariant: greedy-only, equality acceptance unchanged -> ids-safe, never ids-identical. Default off
         (OBLINFER_LOOKUP unset/0) byte-identical to today; =1 keeps the unconditional override.
aware:   HEAD db42955. PR-1 landed opt-in-only; its file set is disjoint. Whole-file mine.
gpu-window: per-run flock only, both rigs. ~36 timed bench processes (3 per cell) + 4 GPU ctest arms;
         expect the 250k rows to hold a card ~2-4 min each. Queued, never held across the session.
next:    edit -> build native/build-inkling -> ctest spec_* + model_ep_spec arms -> timed matrix
         (local 36-SM + supra 70-SM, tree verified fresh) -> histogram -> commit + ruling.
```

```
## agent: InklingLudicrous3   since: 2026-12-04T~now
writing: knowledge/lean-agent-flow/reviews/20261204_inkling-ludicrous3-pp-tg-map.md (new, read-only investigation)
         this claim block
next:    no engine code, no GPU, no builds, no benches. Source reads + arithmetic only.
aware:   vision-impl holds a LIVE claim covering native/src/arch/inkling/** (model/vision.*, generator.cpp) —
         I touch nothing there. qwen35moe-headroom-docs took R-20261204-02, qwen38-headroom-docs R-20261204-01;
         this is R-20261204-03. qwen35moe/** dirty = foreign, untouched.
gpu-window: none.
```

```
## agent: vision-impl   since: 2026-12-04T~22:1xZ (new step: D-20261204-04 L1/L2)
writing: native/tests/model/test_qwen38_prefill_quality.cpp (NEW, registered in CMakeLists) —
         real-model PPL/KL/top1/top5 gate ported from inkling's test_prefill_quality.cpp
         native/src/arch/qwen38/model/uploader.cpp   (MTP-FP8 conversion moved to axis-agnostic
         dispatch — BUG: it only ran for Input-split planes, q/k/v/gate/up are Output-split, so
         QWEN38_MTP_FP8=1 could never boot; + NEW embed_fp8 conversion for QWEN38_EMBED_FP8=1)
         native/src/arch/qwen38/model/decoder.cu|.h  (embed_row/embed_row_dev/embed_rows wrappers,
         embed8_/embed_scale_/embed_fp8_, init reads the scale scalar)
         native/src/arch/qwen38/model/chunk.cu, mtp.cu (embed call sites routed through wrappers)
         native/src/arch/qwen38/model/decode_graph.cu|.h, kernels/batch/batch_gemv.cu|.h
         (embedding_row_fp8 / _dev_fp8 / embedding_rows_fp8 device kernels)
         supra /home/tisaak/work/ob-vision (synced tree, build-q38srv), ~/keep/q38-quality/ goldens
         knowledge/lean-agent-flow/{IN_FLIGHT,PROGRESS}.md + decision D-20261204-04 follow-up
why:     Isaak "go ahead" on the L1->L2->L3 ladder (harness -> embed FP8 -> MTP FP8 default).
gates:   supra zero-delta compare vs ref-default-prose-off0.bin (bit-identical bf16 path proof),
         MTP_FP8=1 + EMBED_FP8=1 arm compares vs the same ref (envelope |dPPL|<=1.5%,
         meanKL<=3.2e-2, top1>=96%, top5>=99.5%), then q38 ctest battery at the join.
gpu-window: NONE HELD. Q38GateWaiter (/tmp/q38-gate-waiter.sh) polls for idle cards and runs each
         supra arm THROUGH /tmp/gpu-run.sh (supra-gpu.lock). Cards currently: user llama-swap
         seats on both hosts.
aware:   qwen38-ctx-step01 claims the same q38 files in ITS OWN tree /home/tisaak/work/ob-ctx —
         semantic collision logged below. My embed-FP8 REQUIRES the Replicated embed plane; if step
         1 (vocab-split embed) lands first, my conversion's Replicated check fails loudly (safe)
         and the two need reconciliation (fp8 per vocab half). I do NOT touch placement.cpp or
         test_qwen38_placement/load. kernels/dense untouched (q38-local kernels only).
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
## agent: qwen4-slice5-engine   since: 2026-12-07T~now (updated after anchor bring-up)
done:    PR-5a (bbf0585) + PR-5b (0ec75de) + gamma fixes (8b7424c, 9a48b5c) + PR-5c-i eager step
         (a73f148) + anchor harness + router fix (b99d49e, c2f02bd). Determinism green on BOTH
         hosts; basalt anchor live (packs on turbo+supra); engine RED: anchor "Paris" at our rank
         17808 (margin 2.83) after bug #1 (router renorm) - wiring bug #2 open.
writing: next: bisection tooling - QWEN4_DUMP per-layer activation dumps in model/decoder.cu +
         tools/qwen4/ref_layers.py (numpy FP64 reference for layers 0-2 on the real safetensors,
         NVFP4 + PLE dequant) + the anchor golden banked under native/tests/model/data/.
trees:   turbo:/home/tisaak/work/ob-q4 (git main c2f02bd) + supra:/home/tisaak/work/ob-q4 (mirror).
         basalt: ~/build/basalt + /DATA/llm/Qwen4-35B-A3B-NVFP4.basalt on both hosts.
gpu:     turbo cards free at last check (sibling ob-mm serve ended; llama-swap outranks, per-run).
         supra used per the both-topology instruction.
aware:   sticky gr_read invalid-argument after a second Decoder init/destroy - logged in the
         c2f02bd message, root-cause alongside the bisection. Foreign untracked native/kernels/,
         native/model/, native/README.md appeared in the turbo tree - NOT mine, left alone.
```

