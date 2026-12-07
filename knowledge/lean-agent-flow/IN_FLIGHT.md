# In flight

Live claims only. Rewrite or delete **your own block**; never another agent's.
A claim older than ~15 minutes with no matching fresh write is stale — delete it.

This file is a whiteboard, not a ledger.

```
## agent: qwen4-mtp   since: 2026-12-07T~now (Phase B - capture)
writing: native/src/arch/qwen4/model/decode_graph.{h,cu} (new), native/src/arch/qwen4/model/decoder.{h,cu}
         (enqueue_graph + graph integration), native/src/arch/qwen4/CMakeLists.txt,
         knowledge/lean-agent-flow/{IN_FLIGHT,PROGRESS}.md + plans/20261207_qwen4-slice5-engine.md (status)
next:    build the capture machinery; build+verify on turbo (sm_120); commit ONLY a hash-identical graph.
gpu-window: turbo per-run (QWEN4_TG / spec_depth); honor /tmp/turbo-gpu.lock; never touch foreign seats.
aware:   Phase A landed (9908285 etc., +20.4% tg, step fully capturable). "qwen4-slice5-engine holds
         decoder.cu" (noted elsewhere) is STALE - that trunk is committed; I am the active decoder.cu editor.
```

```
## agent: nemotron-depth   since: 2026-12-07T~now
writing: native/src/arch/nemotron_h/kernels/attn/{decode_split.cu|.h (new),decode_attn.cu|.h}
         native/src/arch/nemotron_h/model/decoder.cu
         native/src/arch/nemotron_h/CMakeLists.txt
         native/tests/kernels/test_nemotron_h_attn.cpp
         tools/nemotron_h/fabric_probe.cu|.sh (new)
         knowledge/lean-agent-flow/{IN_FLIGHT,PROGRESS}.md + plans/20261207_nemotron_h-ludicrous-b-c.md
why:     P-20261207-04 wave 0-1. B1 = split-K decode attention (the depth slope is 100% attention:
         1.91 us/position -> ~2 tok/s at 258048). B0 = fabric probe, written now, run when a free
         window exists. C2/B6/B7 not started.
gates:   kernels_nemotron_h_attn (split_matches_single: splits 1/3/7/16 x rows 1..4096, fp8+fp32),
         model_nemotron_h_prefill, ref_layer l=5, bench 1024 (>=82 tok/s) and 32768.
gpu-window: supra only, flock /tmp/supra-gpu.lock, unload llama-swap + free-VRAM wait per run.
```

```
## agent: qwen35moe-chunkpipe   since: 2026-12-07T~now
landed:  PR-0b ring fix f9b1eb8 + 232204f. Qwen4 ring fix b0a5412 (T-20261207-05 owes gates).
         PR-0c marks 188c4bd (work EQUAL). PHASE PROBE (this commit): the wait is card0's x4-slot
         PCIe writes - C-20261207-01; pack 0.70 vs 0.33 ms/round, width measured Gen4 x4 vs x8
         under load; GPU0 sits behind the X570 Promontory-21 chipset bridge.
next:    PR-2b design pass against the asymmetric-link reality; AND one operator question: moving
         GPU0 to a CPU-direct slot may capture the ~50 ms/block with zero code (verify with the
         same probe). Awaiting Isaak: hardware first or schedule first.
gpu-window: none held. turbo ob-mm tree = this checkout's files, built. Lock /tmp/turbo-gpu.lock
            honored per-run (foreign seats seen).
released: native/src/arch/qwen4/model/collective.{h,cu} (committed b0a5412).
aware:   qwen4-mtp ACTIVE on turbo cards (PR-5c-ii landed 3a6db6e +20.4% tg); qwen4-slice5-engine
         holds qwen4/model/decoder.cu.
```








```
## agent: qwen38-ctx-step01   since: 2026-12-05T19:0xZ (resumed after interruption)
writing: native/src/arch/qwen38/model/{placement.cpp,decoder.cu|.h,chunk.cu,mtp.cu,uploader.cpp,decode_graph.cu|.h}
         native/src/arch/qwen38/kernels/batch/batch_gemv.cu|.h
         native/tests/model/{test_qwen38_placement.cpp,test_qwen38_load.cpp}
         knowledge/lean-agent-flow/{IN_FLIGHT,PROGRESS,TODO}.md + todo/20261204_qwen38-ctx-262k-plan.md
         supra:/home/tisaak/work/ob-ctx (synced from the local checkout; build-q38 = ARCH_PACK=qwen38, tests ON)
why:     Isaak: "go ahead with step 0 and step 1" of T-20261204-10. Step 0 (loud kv_f16 v2->v1 fallback +
         startup config line) was already in the tree and is kept. Step 1 = vocab-parallel embed_tokens:
         placement.cpp axis_of(EmbedTokens) -> Output, the lookup zero-fills ids outside the span's half
         (embedding_rows_vocab / embedding_row_vocab[_dev] + fp8 twins), and ONE exchange round restores
         the whole row. Values are bitwise-identical (fp32 x + 0.0f == x), so the ids gates must pass
         UNCHANGED - any flip is a defect, not a re-roll. MTP fill/enter paths pair the same round.
gates:   model_qwen38_placement (host, PASS: 9.804 GB/span, was 10.4) -> model_qwen38_load (ids anchor
         2739 1822 363 313 198 262 737 307 514 198 262 8611 53029 2031 77 8, per-span bytes -621 MiB) ->
         spec_depth 2k/mid/ses streamhashes e91d700c090ad803 / d8353bf9b4341940 / 4504c839c6d008c2
         UNCHANGED -> serve boot at --max-ctx 262144 with a real request.
gpu-window: NOT HELD. /tmp/q38ctx/gate.sh waits for real free VRAM (the container's nvidia-smi view is
         wrong: 15.7 GB "free" while cudaMemGetInfo says 2.4 GB - foreign seats) then runs each arm
         through a per-run flock on /tmp/q38ctx/supra.lock. Logs /tmp/q38ctx/*.log.
aware:   vision-impl's embed-FP8 (QWEN38_EMBED_FP8=1) is preserved: the uploader now converts either
         axis with ONE whole-table scale, so the flag still boots after the split. kernels/dense
         untouched (q38-local kernels only). kernels_qwen38_gdn_split stays 40/4 RED pre-existing
         (T-20261204-07) - not mine, not a gate for this change.
```

```
## agent: qwen35moe-ctx-fit   since: 2026-12-04T~06:0xZ
DONE. Cards RELEASED. Landed: QWEN35MOE_PLAN_ACCOUNT=1 per-class placement accounting + the K8V4 rung in
the tp-megatron preflight (uploader.cpp), R-20261204-02 §0e/§0f/§0g, T-20261204-09, PROGRESS + TODO rows.
ANSWERED "why not 262144 on turbo": not physics. File text payload 22.514 GB, we PLACE 25.264 GB
(12059 MiB/card). Excess 2.749 GB decomposes with NO residual:
  - MTP drafter experts, BF16, REPLICATED on both cards: 1.611 GB = 806 MiB/card
    (mtp.layers.0.mlp.experts.gate_up_proj (256,1024,2048) 1.074 GB + down_proj (256,2048,512) 0.537 GB;
     the trunk's same-shaped experts are NVFP4 and split correctly)
  - embedding, BF16, REPLICATED: 1.017 GB = 508 MiB/card (lm_head, same shape, is NVFP4 and vocab-split
    at ratio 1.000 - the asymmetry is unexplained and is the cheap win)
  - norms + routers + 61,440 per-expert F32 scalars: 0.116 GB
Turbo's binding card (GPU0, desktop) has ~12726 MiB usable and needs 13291 even at K4V4 -> HARD FAIL at
262144 on every rung today. Remove both replications (-1314 MiB/card) and Q8V8 FITS at 12617 of 12726.
K8V4 rung verified by forcing the failure with QWEN35MOE_RESERVE_MIB: all four bands hit predicted
boundaries (Q8V8 <=1754, K8V4 1755-2074 seen at 1800/1900, K4V4 2075-2394 seen at 2100, fail >2394 seen at
2500/3200); need = 12059 + 512 + cache + reserve against the reported 15685 MiB free reconciles exactly.
Zero-reserve supra still reports trunk K=q8_0 V=q8_0, so the working path is unchanged.
nsys (§0e): 96.5% GPU-busy, NO launch gap left. Fusion is EXHAUSTED - all remaining small elementwise
kernels total 0.141 ms = 3.6%. Real levers: meg_shared_gate_up 109 GB/s from 65 blocks (+4.2%),
router_select 0.089 ms for a top-8-of-256 (+2.2%), gdn_step_16 305 GB/s from 64x32 threads (+5.4%, SHARED
code). Dense projections are at 698 GB/s = 78% of spec: do not touch. Graphs are worth 15.7%.
ALSO FOUND (not fixed): read_bytes in the placement log is not a file total (SplitAxis::Input branch only,
uploader.cpp:336) - it read 6.40 GB against 25.26 placed and misled me; kCapacityWorkspaceBytes reserves
512 MiB/card vs ~324 actually used; the EP ladder only halves so a 5% overshoot costs 50% of context;
upload_tensor_parallel has NO context ladder at all, it degrades KV then hard-fails.
trees:   supra:/home/tisaak/work/ob-headroom = my tree, current + built. ob-base = pristine HEAD.
         ob-lay remains STALE. 5 of turbo's 6 build dirs holding model_qwen35moe_bench are configured
         ARCH_PACK=inkling -> orphan binaries, same trap; only build-q35srv is qwen35moe and it has no bench.
aware:   foreign dirty, untouched and unstaged: inkling/kernels/prefill/prefill.h,
         nemotron_h/model/{decoder.cu,feature_window.h}, qwen35moe/model/generator.cpp.
gpu-window: none held.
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
## agent: qwen35moe-fusion   released 2026-12-04 ~05:0xZ
DONE. Wave 1 landed, measured, bitwise-clean. Cards RELEASED.
result:  @32k 242.81 -> 245.61 tok/s (+1.15%), @258k 165.97 -> 167.30 (+0.80%), spread <=0.3%, GEN=512 x3.
         ids anchor IDENTICAL (1879 314 3377 13 271 71093 3237 198), model_qwen35moe_decoder ALL PASS +
         PASS determinism. gemv_group ALL PASS (140), rope_gated ALL PASS (101), rope_norm ALL PASS.
         60 of 624 launches/card/token removed. Additive only: no existing launcher or signature changed.
files:   kernels/batch/batch_gemv.{cu,h}, kernels/attn/rope_norm.{cu,h}, model/decoder.{cu,h}
         (meg_enqueue_card wiring + the rope_delta fix in meg_graph_run/meg_batch_graph_run),
         tests/kernels/{test_qwen35moe_gemv_group,test_qwen35moe_rope_gated}.cpp + CMakeLists,
         knowledge/lean-agent-flow/{reviews/20261204_qwen35moe-pp-tg-headroom.md §0d, PROGRESS, TODO,
         IN_FLIGHT, todo/20261204_qwen35moe-batch-attn-mma-oracle-red.md,
         lessons_learned/20261204_ablate-before-extrapolating.md}
honest:  +1.1% not the +7-9% projected. Per-node dispatch is 0.9 us, not 1.5-2 us, so total dispatch is
         ~0.56 ms of the 2.25 ms bucket -> further fusion ceiling is ~+1.7%. Recommend nsys on the decode
         graph before ranking anything else there. Three of my derived numbers were falsified by measurement
         this session (L-20261204-06).
found:   (a) FIXED rope_delta dropped on every megatron graph replay (landed 8850f5a; text-only unaffected,
         multimodal under tp-megatron would take the raw KV slot as its rope angle).
         (b) FILED NOT FIXED: kernels_qwen35moe_batch is RED AT HEAD - 211 FAIL, all batch_attention n=2..8
         vs FP64, 0 FAIL with QWEN35MOE_BATCH_ATTN_FFMA=1; green on 2026-12-02 so it landed with 43583af.
         Identical with and without my fusion. T-20261204-08 (renumbered off -07: collision with
         gdn-split-eager-step-bitwise-gate, which was referenced from a landed PROGRESS entry first).
         (c) latent: qk_norm_rope_cpu ignores args.q_heads/kv_heads (loops the NORM_* constants) - would
         overrun on the per-card 8/1 shape. Left alone, pre-existing.
trees:   supra:/home/tisaak/work/ob-headroom = my working tree (full native/ mirror, clean build).
         supra:/home/tisaak/work/ob-base = pristine git-archive HEAD, for attribution. Both reusable.
         ob-lay is STALE (inkling-configured cache, orphan qwen35moe bench) - do not measure from it.
aware:   foreign dirty files in the checkout I did NOT touch or stage: inkling/kernels/prefill/prefill.h,
         nemotron_h/model/decoder.cu, nemotron_h/model/feature_window.h (untracked).
gpu-window: none held.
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
## agent: qwen35moe-headroom-docs   released 2026-12-04 ~03:3xZ
DONE, read-only investigation + two measured sweeps. No engine code touched. Cards RELEASED.
Landed: reviews/20261204_qwen35moe-pp-tg-headroom.md (R-20261204-02, §0/§0b/§0c are the measured truth,
§1-§9 are the static pass with §2 marked FALSIFIED and kept as the audit trail);
decisions/20261204_qwen35moe-prefill-quant-default-on.md (D-20261204-02, Isaak ruled record-and-tolerance);
todo/20261204_qwen35moe-prefill-quant-honesty.md (T-20261204-06); lessons_learned/20261204_ablate-
before-extrapolating.md (L-20261204-06); index rows in DECISIONS/TODO/LESSONS_LEARNED.
MEASURED (supra, clean `git archive HEAD` tree at /home/tisaak/work/ob-headroom, ARCH_PACK=qwen35moe,
FAKE_DEPTH harness, logs ~/keep/headroom-attn-mma/ + ~/keep/headroom-attrib/):
  - KILLED my own headline lever: trunk MMA decode attention is -4.6% @258k, not +17-22%. MMA@64 == FFMA@64
    to 0.04%. Attention is at 657 GB/s = 73% of DRAM peak, so no math-path change can move it.
  - KILLED raising the column count (48 -> -13.4%); shipped 35 is optimal. Same failure as qwen38's
    L-20261204-05, found independently the same day.
  - KILLED Q4_0 trunk KV as a speed lever (+1.1% for half the bytes; 327 GB/s, nibble-unpack ALU-bound).
  - KILLED wire-round reduction (80 rounds = 0.36-0.43 ms = 5 us/round, not the 22.3 us qwen38 standalone).
  - REAL budget @258k (6.33 ms): attention 2.37 / dense+GDN+dispatch 2.52 / MoE 1.08 / wire 0.36.
    @32k (4.39 ms): dense+GDN+dispatch 2.25 (51%) / MoE 1.17 / attn 0.54 / wire 0.43.
  - Survivors ranked: (1) fuse the dense/GDN/dispatch chain - biggest, depth-flat, NO numerics cost;
    (2) NVFP4 KV via inkling's existing hw cvt.rn.f16x2.e2m1x2 - the only lever that cuts attention bytes
    without adding ALU, needs a quality gate; (3) MoE decode GEMV at ~308 GB/s.
  - C3 RESOLVED: no post-default-flip tg regression. Clean HEAD = 165.20 @258k / 242.06 @32k, within 2-3%
    of wave 3's 168.7 / 249.1. The 140.53 / 192.14 family is a different harness.
  - NOISE FLOOR +/-5% on single GEN=128 FAKE_DEPTH runs (base @32k measured 4.13 and 4.39).
ALSO FOUND (not mine to fix): ob-lay/native/build's cache says ARCH_PACK=inkling while a
model_qwen35moe_bench sits in its tests/model/ - an ORPHAN binary, and 16 min older than its own
decoder.cu. Do not measure from it (L-20261203-03). ob-lay also carries a dead `movmatrix_trans` in
attn_mma.cuh that is in no git tree; defined, never called, harmless.
aware:   vision-impl still holds native/src/arch/qwen35moe/** - I never edited it, and both survivors that
         touch code (fusion, NVFP4 KV) must coordinate with it. qwen38-headroom-docs was renumbering
         2026-12-04 lesson ids live while I worked; I re-checked and my citations are collision-free.
gpu-window: none held.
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
## agent: qwen4-pack   released 2026-12-06
R-20261206-01 landed: `reviews/20261206_qwengine-qwen4-optimizations.md` — qwengine + QEngine map
for the qwen4 pack (slice 4 PLE design input + post-slice backlog); design-input pointer added to
`todo/20261205_qwen4-pack.md`. Turbo gates re-run green on sm_120 (qsa 10.99 s + gr 1.03 s, 2/2,
/tmp/q4-ctest-turbo.log); record corrected: the lancer re-run was host-oracle only. No engine code,
no GPU held. Cards FREE.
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


