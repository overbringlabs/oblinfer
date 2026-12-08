---
id: P-20261207-01
date: 2026-12-07
status: active
areas: [qwen4, serving, gpu]
question: How does T-20261205-01 slice 5 land — the arch/qwen4 model layer + gates serving the RadixArk
  NVFP4 checkpoint at 262144 on both 2×16 GB topologies?
---

# qwen4 slice 5: model layer + gates, PR by PR

Isaak 2026-12-07: "go ahead with slice 5 — the checkpoint is on both supra and turbo. You have to make
sure that it works with both machine's topologies" + "do not reinvent the wheel — qwengine and QEngine
already have work we can re-use" + DFlash2 checkpoints on both hosts (T-20261206-01 unblocked, still
post-slice).

## Method (what "reuse" means concretely)

- The model layer derives from `arch/qwen35moe/model/` (placement 606, uploader 855, generator 854,
  collective 923, mtp 1573, decoder 10506 lines). Copy-adapt per pack convention; the deltas are the
  qwen4 architecture itself (GR, QSA, PLE, packed-BF16 MTP experts, no per-layer norms).
- R-20261206-01 is the external map (grep-verified). Scout subagents on this task hallucinated their
  file maps (fabricated namespaces/line numbers) — external facts come from the review + direct reads
  of /tmp/qwengine, nothing from the scout transcripts.
- Checkpoint facts verified live on turbo 2026-12-07 (11 files, 46.86 GB, config == model_data.h):
  - Dense glue ALL BF16 (no FP8 dense): q_proj [8192,2048] (gate = second 4096 rows), k/v [512,2048],
    o_proj [2048,4096], q/k_norm [256]; indexer `self_attn.indexer.{index_qk_proj [640,2048],
    q_layernorm [128], k_layernorm [128]}` on the 10 full layers + mtp.layers.0.
  - GDN exactly the qwen35moe naming: `linear_attn.{in_proj_qkv,in_proj_a,in_proj_b,in_proj_z,conv1d,
    A_log,dt_bias,norm,out_proj}`.
  - GR per layer ×2 sides: `{attn,mlp}_hyper_connection.{input_mix_weight_up [8192,256],
    input_mix_weight_down [256,8192], block_inject_weight [4,8192], hc_norm [8192]}` — all layers +
    MTP; final combine = `model.language_model.hyper_connection_mixer` (+ `mtp.hyper_connection_mixer`);
    NO input/post_attention norms, NO final norm (classifier already rejects them).
  - Routed experts: per-expert NVFP4 U8 packed + F8_E4M3 block scales + scale_2/input_scale F32
    scalars — same dialect as qwen35moe's NVIDIA export. Shared expert + router BF16.
  - PLE under layers.1: `ple.{key_proj [8192,2048], value_proj [2048,2048], norm_{key,query,conv}
    [8192], conv1d [8192,1,4], ple_embedding.{layer_multipliers I64[3], ngram_heads_vocab_sizes
    I64[16], ngram_heads_offsets I64[16], weight_scale F32, shard_0..127 F8_E4M3 [1250028,128]}}`.
    V is SHARED across the 4 streams (reference `modeling_qwen4_exp.py:1194` + qwengine agree);
    norm_* carry the (1+w) fold at load time.
  - MTP: fc_embedding/fc_hidden [2048,2048], pre_fc_norm_embedding [2048], pre_fc_norm_hidden [8192],
    packed BF16 experts `mtp.layers.0.mlp.experts.{gate_up_proj [256,1024,2048], down_proj
    [256,2048,512]}`, full-attn layer + indexer, GR mixers.
  - embed_tokens/lm_head BF16 [248320,2048]; vision 333 tensors (catch-all, not loaded for text).

## Topology matrix (what must work on both hosts)

| | supra | turbo |
|---|---|---|
| cards | 2× 5070 Ti 16 GB (896 GB/s each) | 2× 5060 Ti 16 GB (448 GB/s each) |
| link | Gen5 x8/x8 symmetric | Gen4 x8 + x4 asymmetric |
| RAM | 16 GB DDR5 → PLE stays NVMe-mmap, prewarm gated OFF (MemAvailable < table+8 GiB), gather faults pages | 64 GB DDR4 → PLE host-resident, prewarm ON |
| EP split | bandwidth-symmetric ideal 128/128; the fit clamp binds -> 70/186 (span 0 holds model+dense) | same mechanism -> 71/185; PR-5e tunes the profile toward balance |
| gate | 7/7 green 2026-12-07 incl. real-checkpoint upload: 18.9 s NVMe, PLE mmap fault-in on 12 GiB RAM, prewarm gated off — cards idle per operator's both-topology instruction | 7/7 green 2026-12-07 incl. real-checkpoint upload: 9.5 s warm |

## PRs

- **PR-5a placement** (host, today): `model/placement.{h,cpp}` copy-adapted from qwen35moe —
  single dialect (no Dialect field); `Role::Ple` tensors are HOST, excluded from the arena, validated
  (128 shards, equal [rows,128], meta dtypes) and reported (`ple_rows`, `ple_bytes`) for the loader +
  capacity; GR/indexer/MTP slots ride the dense-area rules; EP + TP modes + `plan_expert_split` kept.
  Gate `model_qwen4_placement`: synthetic inventory from the live name patterns above — arena
  arithmetic, PLE exclusion + refusals, split clamp symmetric/asymmetric, include_mtp drop.
- **PR-5b loader/uploader** LANDED 2026-12-07: `model/{capacity,collective,uploader}.{h,cpp,cu}` —
  qwen35moe's loading layer ported (EP default, PLE host tensors skipped by the plan and opened as a
  PleStore after upload, the arena keeping the SafetensorsModel alive for the store's mmaps; the
  uploader's `placed` table is the typed registry — no separate model_data.cpp). Gate
  `model_qwen4_upload` (the pack todo's `load` gate, named after qwen35moe's upload-gate precedent):
  ring checks without checkpoint + real-checkpoint load with byte-comparisons, green on turbo.
  Findings: the fit clamp binds — span 0 holds model+dense areas (~7.3 GB), experts get 6.1 GiB ->
  71/185, not the bandwidth halves; PR-5e tunes (K8V4, cache band ratio toward span 1, embed/head
  placement). `ExchangeRing::post_sum` doubles per lockstep round (both cards publish their
  accumulator) — the gate asserts 2^6(a+b) after 7 rounds. Load: 123,802 placed tensors, 25.49 GB
  arenas, 9.5 s warm.
- **PR-5c-i decoder (eager step)** LANDED 2026-12-07: `model/decoder.{h,cu}` + `model_qwen4_decoder`
  (determinism: 3 passes bit-identical on supra; hop race found + fixed via pinned bounce,
  L-20261207-02). BF16 contiguous caches cap depth at the gate's 65536; q8_0 cache + banded path
  come with PR-5e. `tools/qwen4/anchor_llama.sh` + QWEN4_ANCHOR mode ready; anchor banking needs
  turbo's cards.
- **PR-5c-ii decoder (speed)**: verify width (step_batch), chunked prefill, decode graph, event
  choreography replacing the step drain, q8_0/q4_0 KV bands for the QSA caches.
  - **Status (2026-12-07, qwen4-mtp)**: Phase A (capturable step) DONE + committed — device argmax,
    event-driven hop, device gate merge, device token, stream threading; all bit-identical (seq-hash
    `edca0a09…`), +20.4% tg (49.4→59.5 @65536 turbo). Phase B (the capture) BLOCKED on two hard
    obstacles beyond the machinery: (1) **PLE host gather** — `ple_->gather_tokens` reads the 20 GB
    mmap'd n-gram table on the CPU at layer 1, which cannot be inside a CUDA graph; the graph must
    exclude it (gather+stage eagerly per replay, capture the rest) or the PLE path restructured.
    (2) **cross-device hop** — RESOLVED by `hop_probe` (2026-12-07): the inline hop DOES capture.
    `cudaStreamWaitEvent(s1_, ev_x_)` where `ev_x_` is recorded on the capture stream pulls `s1_` into
    the ThreadLocal capture's dependency graph, so the peer experts are captured, not dropped — capture
    moe(l), perturb h2_ x2, replay, and moe_out_ matches eager-B to 0.0. No child-graph splice needed.
    Remaining Phase B: the PLE split-capture decision + multi-field position patching (qsa_attend
    carries tail_start AND n_kv). This is now a smaller, tractable build than first feared; the step is
    ready to capture (Phase A removed every stream/host-sync blocker except the PLE gather).
    - **Full-step capture PROVEN (2026-12-07, `full_capture_probe`)**: `enqueue_body(pos, token)` extracted
      (the whole GPU body, no host syncs; the eager `step()` now wraps it and is byte-identical - trunk PASS on
      3 greedy passes + determinism + fresh-decoder). Capturing `enqueue_body` at a fixed pos into ONE graph and
      replaying reproduces the eager argmax exactly (5414 == 5414): embed, the pos-0 PLE gather (CPU, runs at
      capture time), all 40 layers with the inline cross-device hop, the mixer, the head, the device argmax -
      all captured, none dropped. So the graph machinery works end-to-end. What is left is NOT "can it capture"
      but "can it replay at a different position/token": (a) position patching (the rope/qsa kernels bake the
      capture-time pos into their node args - rewrite them per replay), and (b) the PLE gather is CPU so it does
      not replay - re-issue it eagerly before each replay so the graph's staging upload reads fresh n-gram rows.
    - **Position patching + PLE split VERIFIED, but the launch-bound premise is FALSE (2026-12-07).** Built
      `Qwen4GraphCapture` (records the 70 position-bearing nodes = 7 per full layer × 10 full layers) +
      `patch_positions` (rewrites pos/n_kv/n_complete/tail_start via cudaGraphExecKernelNodeSetParams) + PLE split
      (`ple_gather_host` CPU gather outside the graph, `ple_stage_gpu` upload on st_). All four gates green on
      turbo: eager trunk byte-identical (append_* struct kernels + PLE split, 3 greedy passes + determinism);
      full_capture_probe 5414==5414; full_patch_probe cap5→rep6 760==760; graph_decode_probe N=32 seq-hash
      eager==graph (cd1afd8842a6e2b5). **But the graph is only ~5% faster, not the hoped-for big win:** instrumented
      N=32 gives eager 17.37 ms/tok, graph build 6.9 ms, graph replay 16.52 ms/tok, gather 0.00 ms/tok. Collapsing
      ~hundreds of launches into one cudaGraphLaunch saves only ~0.85 ms/token, and the CPU PLE gather is free
      (warm mmap). So qwen4 decode on turbo is **GPU-execution-bound** (40 layers of dependency-serialized small
      kernels + the cross-PCIe hop), not launch-bound - the Phase-A "launch-bound" note was an unverified
      inference. A CUDA graph removes CPU launch overhead, not GPU execution time, so it cannot fix that. The
      machinery is correct and worth keeping (regression probes + the byte-identical guarantee), but wiring the
      graph into step() for serving is NOT the lever; the decode win, if any, is in reducing GPU-side execution
      (kernel fusion, hop-latency overlap, or the MTP verify path), which is a different slice.
 - **MTP batched verify, increment 1 (2026-12-07): batched GEMV kernel, bit-identical + measured win.** Added
   `dense::gemv_bf16_batch` (one warp reads a weight row ONCE, dots it against N token activations; template on
   N so the accumulators stay in registers). The per-lane accumulation order and warp reduction are
   character-for-character the single-vector kernel's, so the test asserts EXACT bit-equality to N single
   gemvs (PASS at 4096x2048, N=8) - the batched verify can stay byte-identical to the greedy baseline.
   Benchmark at lm_head shape (248320x2048, 1.02 GB, DENSE_BENCH=1): N=1 2.388 ms/tok, N=2 1.197 (2.0x),
   N=4 0.602 (4.0x), N=8 0.395 (6.0x) - near-linear amortization through N=4, compute adds at N=8. This
   confirms the lever the profile pointed at: the 61.7% dense-GEMV cost falls ~N-fold under batched verify.
   NEXT gate before building the batched forward: measure the qwen4 MTP drafter's ACCEPTANCE RATE (draft_chain
   vs greedy) - the win is real only if ~N tokens are accepted per verify step; a low-acceptance drafter
   (Qwen3.8 MTP heads measured 0.21-0.29 and were left off) would shrink it. Then: batched target forward
   (attention/gr/MoE over N rows) + verify/accept + the drafter loop.
 - **step_batch batched-verify FORWARD, increment 1 LANDED + gate green on supra (2026-12-08, qwen4-mtp).**
   `Decoder::step_batch(ids, n, pos, next)` runs n tokens through the trunk in ONE call: it loops the per-token
   body (embed -> 40 layers -> mixer, `enqueue_body_layers`) advancing KV/GDN/conv/GR/PLE-hist causally, collects
   each row's head_in into a multi-row buffer, then ONE batched exact-argmax head (`lm_head_ids`, B<=8, PR-5f).
   `enqueue_body` split into `enqueue_body_layers` + head (behavior-preserving: flag-OFF serving hash unchanged).
   Gate `QWEN4_STEPBATCH=8` on supra (RadixArk NVFP4, QWEN4_LM_JMEANS=1): batched ids == serial greedy ids
   bit-for-bit for n=1..8 + deterministic (commits 2a4a14a / 83ab51b). Increment 1 batches only the head; the
   per-layer GEMVs go batched in increment 2 (the amortization win - the 61.7% dense-GEMV cost falls ~N-fold).
   step_batch requires the jmeans head (guard fails loudly if QWEN4_LM_JMEANS unset). PR-5c-ii graph capture is
   CLOSED (~5%, GPU-bound, above). The drafter (mtp.cu, RED) is the parallel dependency for the end-to-end
   speedup - agent 4043137 taking it; the batched head's `seed_ids` arg is where the drafter's candidates meet.
 - **Acceptance gate (PR-5d prerequisite) FAILED - MTP-verify is BLOCKED on the drafter, not the batched
   forward (2026-12-07).** Ran the existing `model_qwen4_spec_depth` on turbo (QWEN4_MTP_GEN=16): teacher-forced
   one-step hits 10/16 (floor 12), self-fed acceptance depth 1/16 (chain diverges after token 0), per-position
   hits 1/16, drafter-vs-trunk residual cosine 0.5380. tf[0..7] 760 220 17 15 16 23 12 328 vs reftf 760 220 17
   15 16 24 4383 11 - matches 5 then drifts. Determinism PASS, chain-completes PASS, first-draft PASS, so the
   plumbing works but the block forward is subtly wrong (the first-5-then-drift signature = a per-row error
   accumulating in the drafter's own QSA cache, not a gross pairing bug). NOT a regression - mtp.cu untouched
   today; this confirms the plan's "gate RED by design" note. **Discipline: do NOT build the batched target
   forward on a drafter that fails its own gate** - fix the MTP block forward first (stage-by-stage vs
   basalt mtp/forward.cpp / vLLM qwen4_exp/mtp.py: fc_input norms, GR, QSA cache row, packed-BF16 MoE, head).
   The committed batched GEMV (increment 1) stays valid as a building block for when the drafter is green.
   NOTE: turbo ob-q4 had a stray untracked src/arch/qwen4/model/CMakeLists.txt double-defining qwen4_mtp and
   breaking `cmake .`; nothing referenced it (the flat arch/qwen4/CMakeLists.txt is authoritative), moved to
   .stray-bak.
 - **FP8 dense (PR-5e) increment 1 landed (0a58940): `quant::quantize_bf16_to_fp8_rows` (per-row amax/448 ->
   e4m3 + BF16 row scale), paired with the existing `quant::fp8_gemv`. Kernel quality test at a lm_head-like
   32768x2048 BF16 matrix vs the exact BF16 dot: relrms 2.65%, softmax KL 1.4e-11, top-1 match (maxrel=403 is a
   near-zero-denominator artifact, not a real error). Additive; other packs untouched.**
 - **VRAM rules out naive load-time FP8 (2026-12-07).** Free VRAM after a full qwen4 load on turbo: only
   2441 MiB (card0) / 3281 MiB (card1). Load-time quantization keeps the BF16 in the arena AND adds ~2.5 GB of
   FP8 copies for all dense (shared_expert 40 layers + GDN + lm_head + q/k/v/o) - does not fit. In-place
   overwrite is a subtle read-trails-write overlap hazard I won't ship without the full gate; lm_head-only fits
   but is ~3.5% (not worth it). **The clean path is an offline dense-fp8 checkpoint** (BF16 dense replaced by
   e4m3 rows + per-row scales, halving the dense footprint) + FP8-dense dtype in placement/uploader + wiring the
   ~20 sites + porting model_qwen38_prefill_quality to qwen4 for the real PPL/KL/top1/top5 gate. No dense-fp8
   qwen4 checkpoint exists yet. This is a distinct multi-increment slice; increment 1 is its foundation.
   AWAITING ISAAC on the approach (offline conversion vs in-place) before the placement/uploader surgery.
 - **MXFP6 tool (increment 3) landed (2026-12-07): `quant::quantize_bf16_to_mxfp6_rows` + `quant::mxfp6_gemv`
   + `e2m3_to_float`/`float_to_e2m3`.** Exact OCP e2m3 (sign:1/exp:2 bias1/mant:3, +-7.5) mirroring the PR-5f
   lm_head table, block-32 UE8M0 shared scale (2^(code-127)), codes one-per-byte (2x over BF16; true 6-bit
   packing follow-on). Kernel test (kernels_quant_gemv mxfp6_quality_case) at 32768x2048 vs the exact BF16 dot:
   relrms 2.84%, KL 4.4e-05, device-vs-CPU max_abs 3.4e-05 (float rounding only) - the GEMV is correct.
   Honest: on synthetic Gaussian MXFP6 relrms ~= FP8's 2.65% (e2m3 and e4m3 both have 3 mantissa bits; the
   block-32 scale only beats per-row FP8 on real weights with local magnitude spread - a model-level effect,
   which is why C1 measured it zero-loss on HE/GSM8K, not on a random dot). This is the GDN/QSA tier; the next
   increment is upload-time wiring + the full PPL/KL/top-1 gate that shows the block-32 advantage.
 - **MXFP6 GDN/QSA wiring + quality gate landed (increment 4, 2026-12-08).** Decoder.build_mxfp6_planes()
   quantizes the GDN (in_proj_qkv/z/a/b, out_proj) + QSA-indexer (index_qk_proj) planes at init under
   QWEN4_DENSE_MXFP6 (160 planes built); dense_gemv dispatches mxfp6_gemv when use_mxfp6_ and the plane is
   quantized, else gemv_bf16. Default path (no flag) is byte-identical (trunk ALL PASS, TG hash unchanged).
   Quality gate (QWEN4_DENSE_QUALITY=64): top-1 agreement 96.9% (62/64) vs BF16, mean KL 6.6e-03 - well inside
   the 88%/0.05 band (lm_head and q/k/v/o stay BF16, so the head that picks the token is exact). Speed (TG=64):
   BF16 59.6 tok/s -> MXFP6 65.0 tok/s steady = ~9%. That 9% is the GDN/QSA share of the 61.7% wall ONLY - the
   big planes remain: lm_head (PR-5f, agent 3859771), shared_expert (needs MXFP8 block-32, C1 -1.50% under
   per-row FP8), q/k/v/o (own tier check). Codes are 1-byte containers (2x over BF16); true 6-bit packing (2.67x)
   and those planes are the follow-on increments. MXFP6 TG seq-hash dbfae3b6b54a8587 (differs from BF16 by
   design; the quality gate, not the hash, is the correctness check for the quantized path.
 - **MXFP8 shared_expert (increment 5a, 2026-12-08): tool + wiring correct, quality-safe, but tg-NEUTRAL.**
   Added quant::quantize_bf16_to_mxfp8_rows + mxfp8_gemv (e4m3 + block-32 UE8M0, kernel test relrms 2.69%,
   device==cpu); build_mxfp8_planes() under QWEN4_DENSE_MXFP8 (120 planes = 3 shared_expert MLPs × 40 layers);
   dense_gemv dispatches MXFP8. Quality gate: top-1 98.4% (63/64), mean KL 5.0e-03 - safe. But tg: BF16 59.5 ->
   MXFP6 64.8 -> MXFP6+MXFP8 64.6 (steady) = MXFP8 adds ~0. FINDING: shared_expert is [512,2048] (SHARED_INTER=512),
   a ~1MB matrix per projection - latency/launch-bound, NOT bandwidth-bound, so halving its bytes saves nothing
   while the block-32 scale reads add a little. It does free ~126 MB VRAM. The real tg levers are the BIG
   bandwidth-bound blocks: lm_head (1GB, PR-5f) and packing the already-MXFP6 GDN codes to true 6-bit (2x->2.67x).
   Committing the tool + opt-in wiring (default path unchanged, tg-neutral but reusable + VRAM); not claiming a
   speed win that isn't there.
 - **BOTH-MACHINE correction + inkling no-P2P tg recipe (2026-12-08, Isaak's redirect).** oblinfer's mission is
   ludicrous speed on BOTH dual-Blackwell machines (supra 2x5070Ti 1.79 TB/s AND turbo 2x5060Ti 0.9 TB/s). I had
   two errors: (1) I wrongly concluded supra couldn't run qwen4 — it does, with the PLE n-gram table NVMe-mmap'd
   (working set pages into supra's 16 GB RAM; the plan already said "NVMe-mmap on supra, never VRAM"). Confirmed:
   supra byte-identity ALL PASS. (2) I framed turbo as "the wrong card" — no, turbo is a co-target and its 59.5
   BF16 is under-optimized FOR TURBO, not just "half of supra." A 3B-active MoE should beat 59.5 on 2x5060Ti.
   Clean-built ob-q4 on supra (OBLINFER_BUILD_TESTS + explicit /usr/local/cuda/bin/nvcc; rsync-mtime stale objects
   needed a clean rebuild). Both hosts currently held by owner llama-swap seats (supra 604614 reloads fast) —
   waiting, not killing; SupraSelfMeasure watcher catches a gap and runs the tg battery atomically.
   INKLING no-P2P tg recipe (model/runtime.cpp): (1) dense-fp8 (I'm doing MXFP6/MXFP8); (2) line 178 "a step that
   spans two devices is one captured graph too (the hop is a child graph node)" — the WHOLE step+hop is ONE CUDA
   graph; (3) line 496 hop staged through pinned host memory (qwen4 already does this). Why qwen4's graph gave
   only 5% on turbo: bandwidth-bound on BF16 dense, so removing launch overhead didn't help. The order is
   dense-quantize FIRST (fewer bytes), THEN the whole-step+hop graph pays — and re-profile on BOTH hosts (supra's
   2x bandwidth may shift the bottleneck toward launch/latency, where the graph matters more. This is the path to
   inkling-class tg on both machines.
 - **DEFINITIVE tg + anchor findings (2026-12-08, measured on supra).**
   ANCHOR RESOLVED: supra's 24-step greedy ids are byte-identical to turbo's (24/24: "2 220 16 15 15 95880 …
   245342 220") despite the different expert split (supra 70/186, turbo 71/185). The 128-step TG seq-hash differs
   (52e191d3 supra vs bb882743 turbo) purely from FP non-associativity of the home+peer partial sum accumulating
   over a long autoregressive run - the canonical anchor gate holds, NOT a bug.
   TG ROOT CAUSE per machine: the 19.1 GB PLE n-gram table FITS in turbo's 64 GB RAM (gather free) but NOT in
   supra's 15 GB RAM (gather faults NVMe). Measured: turbo BF16 59.5 / MXFP6 64.8 (stable, bandwidth-bound -
   MXFP6 +9% works). supra BF16 19-61 depending on page cache, and forced prewarm (OBLINFER_PLE_PREWARM=1) tops
   out 25->41->37 - the table still doesn't fit. MXFP6 is NEUTRAL on supra (60.2~61.8) because supra is
   gather-bound not bandwidth-bound. CONCLUSION: **turbo is the better qwen4 host** (table resident, clean
   bandwidth-bound, dense-quant lever works); supra's 2x bandwidth is overwhelmed by the PLE gather. supra's
   lever is making the table FIT in 15 GB RAM (quantize n-gram FP8->FP4 ~9.5 GB, quality-gated) - not bandwidth.
   prewarm auto-skips on supra (avail < table+8GiB guard) - that guard is arguably wrong for a machine whose ONLY
   copy is the table; forcing it warms ~13/19 GB and helps (19->41).
   **CORRECTED (Isaak): the "turbo better / supra gather-bound" conclusion above was WRONG - cold-page-cache
   noise.** Clean 5-rep supra run warms 25->42->33->45->**71.67** tok/s; warm supra (71.67) > turbo (59.5), as
   the hardware demands (Gen5 x8/x8 2x5070Ti ≈ a 5090 aggregate vs turbo's Gen4 x4-bottlenecked 2x5060Ti). The
   PLE gather is NOT the bottleneck (n-gram touched too rarely); the per-rep variance is page-cache/clock
   warmup. supra is the better host. FP4 n-gram quantization is DROPPED (Isaak: nobody ships 4-bit PLE, quality
   is measurably worse; the future is FULL 16-bit n-gram on turbo's RAM when it's not full of Chrome).
   THE REAL REASON qwen4 sits at ~60-72 (not llama.cpp's 131-206 on the same supra): **my engine has NO
   speculative decoding wired.** The MTP drafter exists (mtp.cu) but its acceptance gate is RED and it is not in
   the serving loop - every token is a full serial forward. llama.cpp gets 131-206 WITH MTP. The multi-hundreds
   lever is speculative decoding (fix the red drafter -> batched verify -> wire into serving), NOT dense
   micro-quant. Re-orient to studying inkling's supra spec/EP + llama.cpp MTP (the Frankenstein recipe).
- **Anchor engine decision (2026-12-07)**: llama.cpp is OUT as the qwen4 anchor source - it has no
  safetensors loader (GGUF only), and the GGUF repos on the hosts are LFS pointers / UD-Q4_K_XL
  lossy requants, not the RadixArk codes. BASALT is the anchor: `convert.py --checkpoint` keeps the
  NVFP4 expert codes and scales bit for bit (dense -> Q8_0, PLE -> q8_0 re-rounding), `generate
  --tokens-file --temperature 0 --spec 0` prints `T <id>` per token, and its 16 GB-card mode needs
  ~17.5 GiB page-locked RAM (turbo only; supra's 16 GB total cannot host the expert tier). The gate
  therefore uses the lfm3 first-divergence convention (>= 8 ids agreement + rank/margin triage),
  not 24/24 exactness. Harness: tools/qwen4/anchor_basalt.sh.
- **PR-5d MTP/spec**: mtp.cu copy-adapt (packed BF16 experts, QSA layer, its own GR pair +
  pre_fc_norms); `model_qwen4_spec_depth` gate. Input formula RESOLVED 2026-12-07 (vLLM
  qwen4_exp/mtp.py via qwengine kernels/mtp/mtp.h): X_pre_mixer = the trunk stack after layer 39's
  mlp write; h = fc_hidden @ (per-T*4-row rms over the flattened [4x2048] stack with
  pre_fc_norm_hidden (1+w), then bf16); e = fc_embedding @ rmsnorm(embed(tok_{t+1}),
  pre_fc_norm_embedding); X_mtp[t][s] = fp32(bf16(h[t][s] + e[t])); the MTP layer then runs its own
  attn_gr -> QSA -> mlp_gr -> packed-BF16-MoE chain, its final hyper_connection_mixer (read-only)
  -> lm_head rows (draft vocab: all 248320 until a draft-vocab section is banked). Norm width is
  8192 for qwen4 (their 10240 is the 2560-wide Flash-Next).
- **PR-5e acceptance**: `prefill_quality` PPL/KL + top-1 agreement band (88-92 % vs BF16 per
  R-20261206-01 §3.9); serve 262144 K8V8/K4V4 on turbo, then supra (operator go), PLE never in VRAM,
  tok/s at 250k vs the ≥100-120 bar.
- **PR-5e folds (R-20261207-05, funded by D-20261207-11 — C1/C5)**: the qwen4_fast Gate B per-plane
  budget is the ablation prior for the FP8-dense series — GR/HC per-row FP8 safe at 0.00%
  (HumanEval-164 + GSM8K-200, same model); GDN/QSA projections safe at MXFP6; **shared expert is NOT
  per-row-FP8 safe** (-1.5% GSM8K — keep BF16 or block-32 MXFP8, which *outscored* BF16); MoE
  FP16-TC dequant beats the BF16-accumulate path on quality and speed; PLE key/value projections
  stay exact BF16 (their FP8 attempt hid a K=256 tile OOB that parity gates passed — §3 lesson: the
  quality battery runs per plane change, not at slice end). C5: use their `expert_profile_q4ep.bin`
  ("Q4EP" = 40x256 u32 routing hits; top-75% experts = 98.76% of mass) to weight `plan_expert_split`
  by hit mass in the PR-5e fit-clamp tune; regenerate on our trunk before trusting it.
- **PR-5c-ii folds (C3/C4)**: size every new/retuned grid to wave multiples of the card's SM count
  (supra 70, turbo 45 — query at init, their 1.00/2.00-wave discipline), gate hot kernels on
  `cuobjdump --dump-resource-usage` STACK: 0 in the build scripts; QSA `select` early-out when
  `n_complete <= budget`; head-major `[2][max_seq][dim]` QSA cache layout before the cache manager
  hardens; TC-ify the indexer scorer (reads ~= 650 MB/token at 250k on turbo, C4) once PR-5f lands
  the e2m3/e4m3 MMA helpers; dense attention below ~16K, QSA-sparse above (their measured crossover).
- **PR-5d folds (C6)**: `df_vocab = 32768` + a 16k/32k/49k sweep gated on end-to-end tok/s (their
  draft lmhead_topk16 = 43 us vs our full-248k gemv + HOST memcpy+argmax per draft, mtp.cu:440-443 —
  fix device-side first); TC split-KV for the drafter's context attention (2.2->0.365 ms @2k on the
  5090 — without it drafting dies at depth on our cards); commit+rollback on the aux stream hidden
  behind draft+verify. Acceptance priors: K=8 avg_accept 3.2-7.2 by domain (edit/json >> prose).
- **PR-5f (FUNDED D-20261207-11, agent qwen4fast-study)**: jmeans-MXFP6 exact-argmax lm_head —
  port `kernels_tc.cuh §16` + `kernels_w15.cuh` (Apache-2.0, attribution kept) into NEW
  `arch/qwen4/kernels/head/{lmhead_jmeans.h,cu,lmhead_ref.cpp}` + target `qwen4_head`:
  (i) one-time `k_quantize_lmhead_bf16_to_mxfp6_bounds` (~397 MB side table + per-row
  `||w_j||`, `||w_j-w_hat_j||`); (ii) per-token activation quant with exact
  `||x||, ||x_hat||, ||x-x_hat||`; (iii) MXFP6 TC scan with online-tau Cauchy-Schwarz prune
  (99.991% pruned, ~22 survivors avg, JM_MAX_SURV=32768 with an exact fallback — overflow must be
  correct, not merely fast); (iv) exact-BF16 survivor re-score + merge -> argmax BIT-EXACT vs the
  brute BF16 scan. Gates: `kernels_qwen4_lmhead` (host oracle + device 1/1 & 8/8 exact, B=1..8,
  synthetic worst-case survivor stress), then the step-level ids anchor UNCHANGED (exactness = no
  re-bank), then B=1 step-time row vs `gemv_bf16` 2.388 ms @turbo. Default OFF (`QWEN4_LM_JMEANS=1`
  opt-in until the gate is green; flag stays per house rule). NOT touched: decoder.cu,
  dense_ops — qwen4-mtp's live files; the call-site hook is the last increment after their release
  (coordination sent to agent://3817469 + board). VRAM: ~400 MB side table fits the measured
  2.4 GiB free on turbo (same class as the lm_head-FP8 copy qwen4-mtp verified fits); superseded
  by an offline-dense-fp8 checkpoint if that path is ever funded (D-20261207-11 consequence 1).
  - **Status (2026-12-08)**: kernels + host gates LANDED (compile clean sm_120a on lancer nvcc 13.5 and
    supra 13.3; host bound audit 0.065 <= 1.0, planted-row argmax ok). **DEVICE GATE GREEN on supra
    sm_120a** (`/tmp/q4f-gate.log`, commit 8af76ef): build mirror byte-identical (bytes + norms),
    seed table ok, ids bit-exact vs BOTH oracles (host transcription AND device
    dense::gemv_bf16+argmax) at B=1/2/8 x 2 trials, tie->smaller-id 17/17 ok. Survivor counts on the
    synthetic uniform table sit at ~77% of rows (flat logit distribution makes the bounds
    unrepresentative - exactness unaffected; on real peaked logits their v2 reports ~22/token).
    **Production-scale row (248,320 table, single 5070 Ti, QWEN4_LMHEAD_FULL=1, `/tmp/q4f-gate-full.log`):
    B=1 step 953.6 us vs ~1270 us for dense::gemv_bf16 at the same shape - a WORST-CASE envelope
    (17-19k synthetic survivors under cap); and the B=2/B=8 arms overflowed the 32k survivor cap
    (200k+ on flat logits) which exercised the full-scan fallback: ids still bit-exact vs both oracles
    across trials. Hook into decoder.cu NOT done (qwen4-mtp holds decoder.cu); the real-logit survivor
    count and step win land with that hook's model gate.**
  - **Status 2 (2026-12-08, REAL-WEIGHTS A/B CLOSED, all green)**: 3-arm gate on the extracted
    `lm_head.weight` (md5-identical both hosts, /tmp/q4lm/) — flat + confident-peaked pools, 256 x-
    vectors, ids vs host transcription AND device `dense::gemv_bf16`+`argmax`: **256/256 exact in every
    phase on BOTH hosts** (`/tmp/q4f-ab11-{supra,turbo}.log`). Timing supra 5070Ti: B=1 peaked 628 us vs
    1219 bf16 (**1.94x**), B=8 632 us vs 1889 batched-bf16 (**3.0x**) and 5978 mxfp6-1byte-x8 (**9.5x**);
    turbo 5060Ti: B=1 1485 vs 2414 (**1.63x**), B=8 1500 vs 3438 (**2.3x**). The comparison verdict
    (Isaak's ask): qwen4-mtp's `mxfp6_gemv` arm is 1.68x faster than bf16 at B=1 but top-1 90.6% on the
    flat pool = anchor-moving for the head role; jmeans is exact-by-construction and wins B=8 outright;
    flat-pool B=1 jmeans (1942) slower than bf16 — adversarial-regime honesty, real decode is peaked.
    Port FINALIZED on their shipped v2 pair (kernels_w16), guards for non-finite scores kept as
    corruption insurance (L-20261208-01 — the two "kernel bugs" this session were harness OOBs, both
    mine, both proven by invariant probes; the earlier v1-mispair/seeding theories are RETRACTED in the
    file comments and were messaged as corrected to qwen4-mtp). Remaining: the QWEN4_LM_JMEANS=1
    decoder.cu hook (window granted by qwen4-mtp; canary 66e23063588bd59b @64 / bb882743be42c261 @128).
  - **Status 3 (2026-12-08, HOOK LANDED 6bc9b38 + serving-level BYTE-EXACT PROVEN)**: the QWEN4_LM_JMEANS
    hook is committed (build_lmhead_jmeans init, enqueue_body B=1 head swap, logits-readback guard,
    graph_probe sites left BF16). Supra canary `/tmp/q4f-canary.log`: tg@128 **flag-OFF == flag-ON both
    `52e191d31bd568a7`**, tg@64 **both `1b423817d81f6468`** — the jmeans head emits the identical greedy
    sequence at the SERVING level (not just the isolated kernel), side table built 0.40 GB grid 350
    (5x70 SM wave-fit), span 0. This is the D-20261207-11 acceptance for PR-5f: exact-argmax, default-OFF
    byte-identical, serving-ON byte-identical. NOTE reconciled same day (agent 4043137 audit + qwen4-mtp):
    my absolute flag-OFF hash (52e191d3/1b423817) vs their recorded canary (bb882743/66e23063588bd59b) is
    the ALREADY-DOCUMENTED machine-class divergence (this plan :207-208: supra 70/186 vs turbo 71/185 split,
    FP non-associativity past step ~24; 24-step anchor byte-identical) — NOT an open item. qwen4-mtp will
    cross-check 52e191d3 on their next supra gate; if that misses, they bisect. tg tok/s on the shared card
    was contention-noisy (@128 OFF 35 vs @64 OFF 90 tok/s on identical BF16 code) — timing NOT quoted from
    the canary, only from the isolated kernel bench (Status 2). PR-5f DONE; decoder.{h,cu} RELEASED to
    qwen4-mtp (their live board claim), lm_head hook already in.

Deltas that block reuse (decoder.cu specifics): attention call sites (QSA kernels vs
decode_attn/prefill_flash — the QSA kernels exist but the paged-KV cache plumbing + indexer cache are
new), residual flow (norms → GR build/combine around every sublayer), embedding stage (+PLE
injection at layer 2), and the MTP layer runs QSA too. GDN kernels, MoE router/top-8 + expert GEMV
planes, KV bands, capacity ladder, collective, decode graph: reuse as-is (namespaced copy).

Amend this file while implementing; each PR lands code + gate + ledger entry, committed on turbo
(the qwen4 series lives there, 9 ahead of origin).
