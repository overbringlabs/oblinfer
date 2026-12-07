# TODO — generated index of pending and parked work

Built from the front-matter of each body in `todo/`, beside this index. Do not hand-edit a row:
amend the body and regenerate.

A decision log, not a task board. Status per row: 🟡 awaiting a decision (design
not free to assume) · ⚪ parked with a named revisit trigger · 🔴 in progress.
A finished item leaves this index the same turn; its record goes to
`PROGRESS.md`. Do not revive a parked item without a new decision entry.

Read at cold start: the 🔴 and 🟡 rows, one line each. Parked rows are read on
demand — they are the answer to "is anything already waiting on this?".

## Row shape

```
| **Title** | 🟡 | What decides it; the trigger that unparks it | `todo/YYYYMMDD_slug.md` |
```

## Body front-matter

```yaml
---
id: T-YYYYMMDD-NN
date: YYYY-MM-DD
status: parked          # open | parked | in-progress
trigger: The event that unparks this
areas: [money]
question: What is pending
---
```

## Active

| **Split topology** | ⚪ | Ranked hybrid shipped; 311.5 tok/s @250k (2026-12-02) closed the bar. Remaining: T-20261202-03 EP verify switch A/B. | `todo/20261124_split-topology.md` |
| **Layer-mode remainder (qwen35moe)** | ⚪ | Four triggers: packed export on a layer arena; spec rollback's span-keyed recording; MTP tables on layer; graphs refused until role-snapshot is capture-safe. | `todo/20261201_qwen35moe-layer-mode-remaining.md` |
| **qwen35moe lever execution picks** | 🟡 | Ranked verdict-corrected map exists (4 cheap now, 6 re-priced levers, 5 kills). Isaak picks the execution subset/order; the two settle-runs (#4 head A/B, #9 ep-vs-layer) need one gated bench each. | `reviews/20261201_qwen35moe-pp-tg-lever-map.md` |
| **Lever-exec open defects** | 🔴 | mtp_accept depth-1024 anchor FAIL (isolate first; gates k-sweep + step 5); chunk layer row-0 flake FIXED (L-20261203-02); P5a alignment CLOSED (kDenseSlotAlign); **item 3's ruling half closed by D-20261204-02** → todo/20261204_qwen35moe-prefill-quant-honesty.md; bench fp4 contract calibration folded into the same. | `todo/20261202_lever-exec-open-defects.md` |
| **qwen35moe prefill quant honesty** | 🔴 | Ruled (D-20261204-02), both items ready and unblocked: give the FP8MMA arm a printed tolerance bound like FP4's, then run the multi-slice quality gate on the default. One bench run + one quality-gate run. | `todo/20261204_qwen35moe-prefill-quant-honesty.md` |
| **qwen35moe placement de-dup (1.31 GiB/card)** | 🔴 | Fix 1 (6de8bcc) + Fix 2 (1d41347) + Fix 4 (vocab-split embedding, this commit) **VERIFIED on turbo at 262144**: weights 9,979/9,963 MiB/card (−485), 1,426 MB KV/card, GPU0 ~12.7 GB free, 142 tok/s decode, 64-token answer byte-identical to the replicated table. Remaining: Fix 3 (`init_from_arena`) only. Spec untested: nvidia repo has no MTP, unsloth export is a foreign dialect (`weight_packed`/`input_global_scale`). **CORRECTED 2026-12-06:** the `/DATA/llm` nvidia copy DOES carry MTP inline (19 tensors, packed names) — spec VERIFIED on turbo at HEAD 9f7ab4a: drafter ready, coherent completion, 211.1 tok/s shallow, 45 accepted / 18 rounds. The unsloth arm stays untested: its `weight_packed` naming is accepted (e37e123) but its lm_head is FP8 [248320,2048] + BF16 [248320,1] weight_scale vs the NVFP4 head path. | `todo/20261204_qwen35moe-placement-dedup.md` |
| **qwen35moe batch-attn MMA oracle RED** | 🔴 | Pre-existing, not the fusion's: `kernels_qwen35moe_batch` 211 FAIL at HEAD (all `batch_attention n=2..8` vs FP64), 0 FAIL with `QWEN35MOE_BATCH_ATTN_FFMA=1`. Green on 2026-12-02, so it landed with `43583af`. Bound the oracle per impl (derived, not fitted) or fix the kernel. | `todo/20261204_qwen35moe-batch-attn-mma-oracle-red.md` |
| **qwen35moe moe_paths fused dialect** | ⚪ | Test written for per-expert names, aborts "not placed" on the unsloth fused export; unrelated to the ring fix that found it. Trigger: next agent needing the battery green on unsloth. | `todo/20261207_qwen35moe-moe-paths-fused-dialect.md` |
| **qwen4 ring fix needs its gates** | ⚪ | arrived_pub/arrived_rel split landed compile-verified (Isaak-ruled, this commit); qwen4 agents owe the ARCH_PACK=qwen4 rebuild + determinism + 5/5 battery. Trigger: next qwen4 build/gate run. | `todo/20261207_qwen4-ring-fix-verify.md` |
| **qwen35moe tg headroom (measured)** | 🟡 | R-20261204-02 §0b/§0c ablated the decode step: dense/GDN/dispatch 2.25-2.52 ms (40-51%, depth-flat) > attention 2.37 ms @258k (73% of DRAM peak) > MoE 1.08-1.17 ms (~308 GB/s) > wire 0.36-0.43 ms. Four levers KILLED by measurement. Isaak picks which of the three survivors to fund; lever 2 (NVFP4 KV, inkling's hw cvt) needs a quality-gate ruling. | `reviews/20261204_qwen35moe-pp-tg-headroom.md` |
| **qwen35moe pp-at-depth (unsloth arm)** | ✅ | CLOSED 2026-12-07: PR-0 anatomy (GDN lever killed at 1.8%) + PR-1' grouped QMMA tile (06d9167). Supra measured: pp @105k 5,717 / tg spec 214.5; pp @258k 4,146 / tg plain 157.7; RC=0 parity both hosts. Engine BEATS llama at depth on both metrics (4,645 / 207.3 inflated). PR-2' CLOSED NO-OP (wire already bf16-vector; wait is imbalance). | `plans/20261207_qwen35moe-pp-at-depth.md` |
| **qwen35moe LUDICROUS lever map** | 🟡 | Opened 2026-12-07 (R-20261207-02), ruled same day: FUNDING #1 chunk-1024 ceiling then #2 chunk pipelining. #4 DFlash2 RETIRED for this model (no Qwen3.6 DFlash2 checkpoint exists on either host — RadixArk's is Qwen4-only; and MTP has beaten Dflash on this model + agentic coding in every past trial). #3 re-scoped by owner ruling: NVFP4 KV for the DRAFTER cache only — main KV stays q8_0, never 4-bit for this model. | `reviews/20261207_qwen35moe-ludicrous-lever-map.md` |
| **nemotron_h LUDICROUS at depth** | 🟡 | Opened 2026-12-07 (R-20261207-03, P-20261207-04). Depth wall located: 1.91 us of decode per context position (measured 93.2/82.5/56.0/38.9 tok/s at 256/1024/4096/8192), so 258048 extrapolates to ~2 tok/s vs llama's 48. **Both hosts are bars:** supra 2x5070 Ti PCIe5 x8/x8 (0.81 ms/token floor) vs turbo 2x5060 Ti Gen4 x4+x8 (1.61 ms floor); llama has only `-sm layer`, we may afford EP on supra's 23 MoE layers (B0 prices the round) but never TP/EP on turbo's x4. Waves: T0a/T0b + B0 bars -> B1 split-K decode -> B2/B3/B6 tiled+MMA+pipelined prefill -> B7 EP. Needs Isaak's numeric "far surpass" bar + funding. | `todo/20261207_nemotron_h-depth-attn.md` |
| **nemotron_h below 40k rows** | ⚪ | Parked behind Q1 + wave 1-2. At 8192-row prefill the GEMMs are 71% and attention 14% (they cross at ~40k rows); decode is ~850 launches, 23 host syncs and a 993 KB logits D2H per token against a 0.59 ms weight floor. C1/C2 (grouped experts) -> C4 (batched spec verify: today -12%, llama +53%). | `todo/20261207_nemotron_h-shallow-gemm.md` |
| **arch/qwen4 pack (Qwen4-35B-A3B NVFP4)** | 🔴 | In progress 2026-12-07: slices 1-4 landed (53263c2, b081566, 8b8bbf7, acfb70d) + slice 5 PR-5a placement (bbf0585) + PR-5b loading layer (0ec75de) — `model_qwen4_upload` green on turbo against the real RadixArk checkpoint (25.49 GB arenas, 20.48 GB host PLE, byte-compares exact; fit-clamp 71/185 found, PR-5e tunes). 7/7 qwen4 gates. Next PR-5c decoder per `plans/20261207_qwen4-slice5-engine.md`. | `todo/20261205_qwen4-pack.md` |
| **arch/qwen4 DFlash2 drafter** | ⚪ | Parked (D-20261206-01, Isaak green-lit): width-8 verify (anchor + 7 proposals), 5-layer SWA-2048 draft head reading target taps [19,23,27,31,35], 0.23 GB; per-conversation MTP/DFlash2 auto-switch on measured acceptance. Needs slice 5 + `RadixArk/Qwen4-35B-A3B-Dflash2` on both hosts. | `todo/20261206_qwen4-dflash2.md` |

| **HEAD model_ep_spec nondeterminism — blocks PR-4/5 gates** | 🟡 | Gate hygiene **LANDED** (test-config only): `model_ep_spec`/`spec_forced`/`model_reuse` take the two-GPU device profile (`OBLINFER_TEST_DEV`/`OBLINFER_TEST_DEV2`, default = freest card primary), SKIP with loud receipts on OOM or missing model dir, the unsatisfiable `rounds+accepted>=tokens` invariant is fixed to `rounds+accepted+1>=emitted`, and `-DOBLINFER_TEST_MODEL_DIR` (dead `XTEST` comment fixed) announces a no-weights dir at configure. The ENGINE defect remains: greedy ids vary per process at `db42955a6b` **and** at the wave-2 baseline, measured on the 70-SM pair (3 runs each); `model_residency`'s deterministic "primary device lost its own allocations" (12616 of 12483 MiB) stays unfixed. Unpark when inkling owner takes the `MappedHostBuffer record_` publish-order question in §Mechanism. | `reviews/20261204_head-ep-spec-defect.md` |
| **inkling EP verify switch** | ⚪ | FAIL: switch instantiate SIGSEGV (L-20261202-03). Depth 316.3 @250k held. Reopen only with a CUDA graph recipe that instantiates. | `todo/20261202_inkling-ep-verify-switch.md` |
| **inkling leftover nsys** | ⚪ | CLOSED: hop-return sub-batch default 8, +5.8% pp @250k (2572→2722). CS=16 still dead. | `todo/20261203_inkling-perf-nsys.md` |
| **inkling decode verdict** | ✅ | RE-RULED 2026-12-05 (D-20261205-02) from the T1 row: DSpark stays on at every depth, no ctx>128k plain switch — the depth gate picks the KS arm only. The ~106 tok/s "memory wall" counted M=8 verify expert bytes; plain M=1 is 1.84 GB over the pair → 178 tok/s ceiling, measured 53% of peak. Spec ids still not a correctness reference. | `decisions/20261205_decode-verdict-re-rule.md` |
| **inkling pp strikes** | ✅ | Executed 2026-12-03: compact return +17.4% pp @250k, KV 4/8 +5.6%, combined 2722→3336. ids bitwise for compaction. llama bar 2354 @3072 (engine 1.6×). | `reviews/20261203_inkling-pp-strikes-adversarial.md` |
| **KS depth-gate (Wave-3b #1)** | ✅ | LANDED 2026-12-04: auto KS=2 ≥128k (`504002e` + env tri-state fix), +18.70% served @250k measured on the auto arm, short depth bit-identical (identical round/accept counts). Ruling D-20261204-06. KsEnvFix gated 2026-12-05 by the new `model_ks_gate` (10 env configs + the arm-0 fallback). | `decisions/20261204_ks-default-at-depth.md` |
| **PR-6 vocab-split lm_head** | ⚪ | Owner HOLD 2026-12-04. Baseline rebased by D-20261204-06: served @250k round is now ~17.9 ms (deep KS=2), so PR-6's ~1.5–2% must clear against the FASTER round; alternative unpark: RC1.5 closes on a ≥24 GB window. Bitwise-safe math, most invasive write-set of the wave. | `plans/20261204_inkling-ludicrous3.md` §PR-6 |

| **Prompt-progress seam (logging)** | ⚪ | Needs a `Generator` prefill callback (5 implementors, 8 files); cost nil — one throttled host callback per chunk, no CUDA sync. Unpark when no IN_FLIGHT claim names any pack `model/generator.cpp` and all four are clean. | `todo/20261204_llama-pp-progress-seam.md` |

## Rebrand migration (e7833e5, 2026-12-04)

| **Config + env rename per box** | ⚪ | At next serve start: `~/.config/ingine` → `oblinfer`, `INGINE_*` exports → `OBLINFER_*`, `~/.local/bin/ingine` symlink, systemd unit `inkling-ingine`, stale `50-ingine` NVIDIA profile file. | `todo/20261204_rebrand-config-env-migration.md` |
| **Build caches + llama-swap paths** | ⚪ | Before any bench/serve from an old tree: reconfigure every `native/build-*` (incl. supra mirrors), repoint llama-swap launch paths `ingine-serve` → `oblinfer`, delete stale old-name binaries. | `todo/20261204_rebrand-build-cache-llamaswap.md` |
| **qwen3vl WIP still old-brand** | 🟡 | vision-impl's untracked `src/vision/qwen3vl/**` sources say `ingine::`/`ingine_*` targets; will not compile against the renamed libs — theirs to fix at next commit (collision discipline). | `todo/20261204_qwen3vl-old-brand.md` |

## Phase B of the speed push (2026-11-26)

Ordered. Each row names its prerequisite; none is free to start out of order.

| **Batched verify under TP** | 🔴 | TP is the default and its verify loops n single steps, so speculation earns nothing in the shipped mode. Target n=4 at 32k within 1.6x one token. | `todo/20261126_batch-attention-shape.md` |
| **Prefill as batched GEMM** | 🟡 | 150 tok/s against llama.cpp's 6,300-6,900. Prefill is the decode path today: one token at a time, 2.2 GB of weights re-read per prompt token. Investigation running. | `todo/20261128_prefill-gemm.md` |
| **Accept loop and draft count** | ⚪ | T-20261126-01 closes. GDN checkpoint and batched chain are landed; alpha to 8 is measured; the count should be adaptive (alpha_i > 0.15). | `todo/20261126_accept-loop.md` |
| **Attention staging gap** | ⚪ | Exchange or band plan touched anyway. 1.7 ms/token, 27% of the attention term, diagnosed only by subtraction. | `todo/20261126_attn-staging-gap.md` |
| **Card 1 idle 88%** | ⚪ | After the retune, if card 1's duty is under 50%. Pipeline layers first, route-on-card-1 second, dense move third. | `todo/20261126_card1-idle.md` |
| **DFlash as second draft type** | ⚪ | Accept loop landed. Block-16 drafter, 0.772 GB; measure against MTP on code before choosing. | `todo/20261126_dflash-drafter.md` |
| **Kernel micro-wins** | ⚪ | Any of those files open for another reason. Six measured items with numbers attached. | `todo/20261126_kernel-polish.md` |
| **Ornith on real weights** | ⚪ | Checkpoint on a local disk. Index verified (94,393 names, 0 rejected); loading and the llama.cpp anchor are not. | `todo/20261126_ornith-real-weights.md` |
| **bf16 exchange wire (qwen38)** | 🟡 | Owner parity-vs-speed call; unpark after Phase 4 + the staged-ring port, if the 4.3 ms term still hurts. **Re-price first**: `bench_exchange` measures a round at 22.3→22.9 µs flat in payload, so the term is latency-bound and dtype cannot halve it (R-20261204-01 F5). | `todo/20261128_bf16-wire-decision.md` |
| **qwen38 262k servable context** | 🔴 | Servable ceiling 196,608 OK / 262,144 OOMs by ~229 MiB/card (the failing alloc is `b.gsnaps`, 288 MiB). **Step 0 (loud v2→v1 fallback + config line) DONE; Step 1 (vocab-parallel `embed_tokens`, −621 MiB/card, bitwise-identical) CODE LANDED 2026-12-05** — host gate 9.804 GB/span; GPU gates (load ids anchor, spec_depth 2k/mid/ses hashes, 262k serve boot) queued behind foreign seats. Then Step 2 depth-conditional `kSnapWin`, Step 3 banded `kv_f16`. | `todo/20261204_qwen38-ctx-262k-plan.md` |
| **qwen38 serve 500s without `temperature: 0`** | 🔴 | `generation_config.json` publishes `temperature: 1.0`, `main.cpp:49-53` adopts it as the default for requests that omit it, and the qwen38 generator is greedy-only → every stock OpenAI client gets HTTP 500. Reproduced live at `--max-ctx 262144`. Workaround now: `--temperature 0`. Proper fix: a `greedy_only()` capability on `Generator` so serve defaults to 0 and returns 400 (not 500) on explicit sampling — touches shared `generator.h` + `src/serve/**`, needs all packs rebuilt. (T-20261204-12) | `todo/20261204_qwen38-serve-temperature-500.md` |
| **qwen38 prefill quality harness** | 🟡 | **PORTED, BATTERY MEASURED, L2/L3 RULED 2026-12-05** (965ca65): `model_qwen38_prefill_quality`, prose-text mode (`QWEN38_QUAL_TEXT`; self-generated ids slices are insensitive, nll~0). Supra arms vs `~/keep/q38-quality/ref-default-prose-off0.bin`: default PASS (KL 0.0, top1 100% — the wrapper refactor is bit-exact), `QWEN38_MTP_FP8=1` PASS (8/8 matrices, relmaxdev 0.030-0.036), `QWEN38_EMBED_FP8=1` FAIL (PPL +3.657%, mean_KL 1.54e-02; top1 100%, decode -0.292%). Rulings in D-20261204-04: both flags stay opt-in — L2 is not a default candidate until a placement slot-shrink/vocab-split makes it a capacity win, L3 flips only on a measured `spec_depth` speed gain. Remaining: q38 ctest battery + `spec_depth` MTP-FP8 A/B on free cards, then the activation-amax dump against `kFp8ActInvScale=4.0f` / `kFp4ActInvScale=1.0f`. (`model_qwen38_load`, `model_qwen38_chunk_audit` and all four streamhash windows have since been re-run under FAST and are green.) | `todo/20261204_qwen38-fast-default-gate.md` |
| **Host sync at verify width (qwen38)** | ⚪ | Measure when the n=4 verify step exists; graphs alone proved the n=1 step ~99% GPU-busy. | `todo/20261128_graph-undershoot-host-sync.md` |
| **Spec draft collapse (qwen38 4-C speed)** | ✅ | Resolved: trunk-rooted round seeds, live draft1 18/22, spec 46.7 tok/s ids-exact; replay tax → 4-D. | `todo/20261128_spec-draft-collapse.md` |
| **LFM3-1.7B pack build** | ✅ | Built + gated (Q8 ids 64/64 vs llama GPU, split-K depth-flat), but tg 92/80 vs llama 155/224 — speed thesis failed at this size class; pack kept as validated GGUF-consumer groundwork, serve integration parked. | `todo/20261202_lfm3-pack-build.md` |
| **LFM3 leftover-lever measurements** | ✅ | Closed 2026-12-03: llama 162.7, PDL=0 is 159.6, engine eager 92.8; nsys says q8_gemv is the hole. Next: plan 20261203 step 4. | `todo/20261202_lfm3-speed-measurements.md` |
| **Verify-attention splits depth rule (qwen38)** | ✅ | CLOSED 2026-12-04 by measurement. MMA verify port had already landed (default ON since 2026-12-01, 0.652-0.774× of pair at every depth). The remaining `splits_at()`-ignores-`pos` hypothesis was **refuted**: `QWEN38_SPLITS=70` is slower at every depth (−1.2% @117k, −2.6% @32k, −3.7% @8k, <0.1% run variance) because the 1.47× it was based on is an n=4 MMA-verify number and that path already gets 70. Same A/B confirmed `QWEN38_GDN_SPLIT=1` at +4.9% greedy tg @117k (49.3→51.7, rounds 352→256). | `todo/20261129_mma-verify-kernel.md` |
| **gdn_split eager-step bitwise gate (qwen38)** | 🔴 | `kernels_qwen38_gdn_split` is 40 PASS / 4 FAIL and has been since Wave 1: the test asserts bitwise equality between `gdn_step_kernel<48>` and `gdn_step_24_kernel`, two different kernels with different reduction orders. Pre-existing and flag-independent; the FP64-oracle checks pass at 2.5e-06 and every model-level gate is green. Decide: relax the two checks to the oracle bound (test-only, `src/kernels/gdn/` is shared) or restore order-equivalence and give up the occupancy win. Do not leave it red. | `todo/20261204_gdn-split-eager-step-bitwise-gate.md` |
| **qwen38 Phase 5 real prefill** | 🔴 | pp parity (779 bar) + the honest depth alpha every 258k claim waits on; routes settled by house precedent (70d1145/6570722). | `todo/20261129_qwen38-prefill-phase5.md` |
| **Stream/context teardown errors (qwen38)** | 🟡 | 34 memcheck API errors in step/step_batch/~Decoder teardown; no invalid accesses; fix when a teardown-hygiene pass runs. | `todo/20261129_stream-context-teardown-errors.md` |
