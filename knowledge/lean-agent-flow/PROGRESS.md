# Progress

Updated in the same turn as code. This file is the **status head**: the STATE
block below plus the last two dated entries. When an entry ages out of the head,
it moves to `progress/{YYYY-MM}.md` beside this file, unchanged — the journal is the
archive of why, and it is never read at cold start.

Cap: the STATE block stays at or under ~80 lines. If it grows, the oldest
bullets move into the journal; the head answers "where are we", not "how did we
get here".

## In flight
- `qwen4` **PDL port wave (D-20261208-02, P-20261208-01): increment 1 LANDED (gr+qsa chains, gates green
  OFF+ON on supra); steps 2-8 queued behind qwen4-mtp / qwen35moe-chunkpipe releases, all owners acked.**
- `nemotron_h` **depth plan written and awaiting the bar + funding** (2026-12-07, R-20261207-03 +
  P-20261207-04, T-20261207-06/07). Re-ranked the lever map against depth instead of 1024 ctx:
  decode costs a measured **1.91 us per context position** (93.2 / 82.5 / 56.0 / 38.9 tok/s at
  256 / 1024 / 4096 / 8192), so 258048 extrapolates to **~2 tok/s vs llama's 48** — a ~24x depth gap,
  not the 2.3x the shallow table suggests. Cause is structural: both attention kernels are one block
  per query with a `__syncthreads()` per position and no K/V tiling; prefill attention reads
  GQA-shared K/V 16x more than a query tile needs. At 8192-row prefill the GEMMs are still 71% and
  attention 14% (cross-over ~40k rows), so C1/C2 is the sub-40k lever and B3 (tensor-core attention)
  is the depth one. Waves: T0a/T0b (bars on **both hosts**) + B0 (fabric probe -> topology ruling) ->
  B1 split-K decode (**LANDED** `a9455ff`) -> G0 (fix the chunked==step gate) -> B2/B3 tiled+MMA
  prefill -> B6 chunk pipelining; then C1/C2/C3 -> B4/B5/C4 -> B7 EP. Spec stays **-12%** until verify
  is batched (N8 blocked on N2).
  **Hosts differ, so bars are per host:** supra 2x5070 Ti, 1.79 TB/s pair, PCIe5 x8/x8, 0.81 ms/token
  depth floor; turbo 2x5060 Ti, 0.90 TB/s, Gen4 **x4 + x8** with GPU0 behind the X570 chipset
  (C-20261207-01), 1.61 ms floor. llama has only `-sm layer` (one card computes at a time); EP on the
  23 MoE layers is the one topology edge we can take and B0 prices it, while **TP/EP stay off on
  turbo** until a 32 KB round measures <= 10 us. B6 (overlap the spans on a long prompt) is the pp
  half of the same argument and needs no per-layer round.
  AWAITING: the numeric "far surpass" bar + funding call; Q1 (reuse qwen38's NVFP4 prefill GEMM or
  build from inkling's) gates only C1/C2.
- `qwen4` **PR-5c-ii speed: +20.4% tg so far, all bit-identical; capture (Phase B) machinery BUILT, verifying**
  (agent qwen4-mtp, 2026-12-07). Three verified increments on turbo @65536 (`QWEN4_TG` bench, FNV-1a seq-hash
  over the greedy sequence, baseline `edca0a09…` unchanged by every step): (1) MoE-hop choreography - shared-
  expert projections before the `s1_` join, fold order preserved, 49.4→51.0; (2) device argmax - greedy index
  from a device kernel, no 248k host scan, 51.0→56.0; (3) event-driven hop - the hop memcpys are async and
  ordered by per-slot `ev_x_/ev_y_`, no host stalls, 56.0→59.5, race-free across 10×150-step runs. The eager
  path is **launch-bound** (~17 ms/token for a 46 GB model), so the capture is the win. Phase B findings, in
  order: **hop_probe (53e09ac)** overturned the qwen35moe child-graph assumption - the inline cross-device hop
  DOES capture (the `cudaStreamWaitEvent(s1_, ev_x_)` links `s1_` into the ThreadLocal graph), no splice needed.
  **full_capture_probe (10cd25d)** extracted `enqueue_body(pos)` (whole GPU body, no host syncs; eager byte-
  identical) and proved the WHOLE step captures into one graph and replays at a fixed position (argmax 5414==
  5414). **Position-patch + PLE-split machinery now BUILT, VERIFIED, and committed.** All four gates green on
  turbo: eager trunk byte-identical after the append_* struct kernels + PLE split (3 greedy passes + determinism
  + fresh-decoder); full_capture_probe 5414==5414; full_patch_probe cap5→rep6 760==760 (70 pos nodes = 7 per
  full layer × 10); graph_decode_probe N=32 seq-hash eager==graph (cd1afd8842a6e2b5). **KEY FINDING: the graph
  is only ~5% faster, not the hoped-for big win** — instrumented N=32: eager 17.37 ms/tok, build 6.9 ms, replay
  16.52 ms/tok, gather 0.00 ms/tok. qwen4 decode on turbo is **GPU-execution-bound** (40 layers of
  dependency-serialized small kernels + the cross-PCIe hop), NOT launch-bound — the Phase-A "launch-bound" note
  was an unverified inference, and a CUDA graph removes CPU launch overhead, not GPU execution time. The
  machinery is correct and kept (regression probes + byte-identical guarantee), but wiring the graph into step()
  for serving is the wrong lever; the real decode win is reducing GPU-side execution (kernel fusion, hop-latency
  overlap, or the MTP verify path) — a different slice. **Pivoted to MTP batched verify (PR-5d) after an nsys
  profile** showed dense `gemv_bf16` is 61.7% of GPU time, `gr_proj` 18.4%, MoE experts+hop only 11.2% — so the
  hop is not the lever; amortizing the memory-bound GEMV across draft tokens is. **Increment 1 landed:**
  `dense::gemv_bf16_batch` (one warp, one weight row, N token dots; template on N) is EXACTLY bit-identical to N
  single gemvs (test PASS), and at lm_head shape gives 2.0×/4.0×/6.0× at N=2/4/8. **Acceptance gate ran and
  FAILED:** `model_qwen4_spec_depth` gives teacher-forced 10/16 (floor 12), self-fed depth 1/16, residual cosine
  0.54 — the MTP block forward is subtly wrong (matches 5 tokens then drifts = per-row error accumulating in the
  drafter's QSA cache), NOT a regression (mtp.cu untouched). **MTP-verify is blocked on fixing the drafter, not
  the batched forward** — do not build the batched target forward on a drafter that fails its own gate. Fix the
  block forward first (stage-by-stage vs basalt/vLLM), then the batched path. **Pivoted to FP8/MXFP6 dense
  (PR-5e) per ISAAK** — C1's measured budget says which planes take which precision. Landed: increment 1
  `quant::quantize_bf16_to_fp8_rows` (relrms 2.65%); increment 3 MXFP6 e2m3 codec + `mxfp6_gemv` (device==cpu);
  increment 4 wired GDN/QSA MXFP6 at init behind `QWEN4_DENSE_MXFP6` (160 planes) + a quality gate
  (`QWEN4_DENSE_QUALITY`): **top-1 96.9% vs BF16, mean KL 6.6e-03, ~9% tg (59.6→65.0 tok/s)** — that 9% is the
  GDN/QSA share only; lm_head is PR-5f (agent 3859771, MXFP6 exact-argmax since FP8 lm_head is −1.22% HE),
  shared_expert needs MXFP8 block-32, q/k/v/o need their own tier. Default path byte-identical (no flag).
  **Increment 5a (MXFP8 shared_expert): tool + wiring correct + quality-safe (98.4% top-1, KL 5e-03) but
  tg-NEUTRAL** (64.6 vs MXFP6-only 64.8) — shared_expert is [512,2048], latency-bound not bandwidth-bound, so
  halving its bytes saves nothing; it frees ~126 MB VRAM. Honest tg ceiling on turbo: BF16 59.5 → MXFP6 64.8;
  the big remaining lever is lm_head (1GB, PR-5f) + 6-bit-packing the GDN MXFP6 codes. `qwen4-on-lancer` is the trunk.
  **step_batch batched-verify FORWARD increment 1 LANDED + gate green on supra (2026-12-08):** `Decoder::step_batch`
  runs n<=8 tokens through the trunk in one call (looped causal body advancing KV/GDN/conv/GR/PLE-hist + one batched
  `lm_head_ids` exact head); `enqueue_body` split into `enqueue_body_layers` + head (flag-OFF serving hash unchanged).
  `QWEN4_STEPBATCH=8` with `QWEN4_LM_JMEANS=1`: batched ids == serial greedy bit-for-bit n=1..8 + deterministic
  (2a4a14a / 83ab51b). PR-5f lm_head DONE (6bc9b38, byte-exact canary). Increment 2 (batch the per-layer GEMVs = the
  61.7% win) next; the drafter mtp.cu RED is the parallel dependency (agent 4043137). Also fixed a real HEAD defect:
  the committed qwen4 pack did NOT build — `conv.h` `gate_sigmoid` field was never committed (6ffe9a9 added the
  decoder.cu reference only); landed as `85ea0c1`.
- `qwen4` **qwen4_fast studied — copy map R-20261207-05, tally done, 6 copyables + a banked
  graveyard** (agent qwen4fast-study, 2026-12-07). Third external engine for our exact model/checkpoint
  (Apache-2.0, RTX 5090 single-card, one-day agent-built). Already-have: QSA decode chain incl. the same
  radix/tie rule, DFlash drafter machinery, PDL + pre-wait prefetch, chunked WY GDN, zero-atomic
  deterministic split-K, batched-verify amortization, full-step graph capture, host-PLE, adaptive-width
  4-gram drafting, ids/PPL/KL gating, sm_120a build rules. New: **C1** measured per-plane quality budget
  for the dense stack (GR/HC FP8 + GDN/QSA MXFP6 = 0.00% HE/GSM8K loss on this model; shared expert NOT
  per-row FP8; MoE FP16-TC beats BF16 accumulate) — the prior for PR-5e against our 61.7% gemv wall;
  **C2** jmeans-MXFP6 exact-argmax lm_head (Cauchy-Schwarz prunes 99.991% of 248,320 rows, ~22 exact
  survivors; source-verified in kernels_tc.cuh §16) — proposed PR-5f, anchor-safe B=1 lever;
  **C3** wave-fit grids (1.00/2.00-wave CTAs; supra 70 / turbo 45 SMs) + STACK:0 spill audits — free;
  **C4** TC QSA scorer + head-major KV + select early-out; **C5** their shipped routing-profile bin
  ("Q4EP" = 40x256 u32 hits, top-75% = 98.76%) for PR-5e EP split balance; **C6** df_vocab 32768, TC
  split-KV draft-context attention (2.2->0.365 ms @2k — long-ctx spec's make-or-break), commit+rb hidden
  on aux stream. §3 lesson: their Gate A (0-diff) PASSED a silent OOB both arms shared — Gate B caught
  it; our ids anchor has the same blind spot, quality battery per quantization change, not slice end.
  banked to skip experiments. Funded the same day: **D-20261207-11 — C2 = PR-5f (agent
  qwen4fast-study); C1/C5->PR-5e, C3/C4->PR-5c-ii, C6->PR-5d folds in the plan; T-20261207-14 closed.**
  **PR-5f device gate GREEN 2026-12-08** (`8af76ef`, ctest `kernels_qwen4_lmhead` on supra sm_120a:
  build mirror byte-identical, ids bit-exact vs host transcription AND the device dense::gemv_bf16
  +argmax at B=1/2/8 x2 trials, tie->smaller-id ok; bound audit 0.065). Production-scale B=1 step
  953.6 us vs ~1270 us dense gemv_bf16 (synthetic worst case; survivor-cap overflow path proven exact
  at B=2/8). **Real-weights A/B CLOSED all-green both hosts: jmeans 256/256 exact everywhere; B=1 1.94x
  (supra 628 vs 1219 us) / B=8 3.0x (632 vs 1889) — mxfp6_gemv arm faster at B=1 but top-1 90.6% flat,
  fails the head's exactness bar.** Two phantom kernel bugs closed as harness OOBs (L-20261208-01).
  **HOOK LANDED (6bc9b38) + SERVING-LEVEL BYTE-EXACT PROVEN (supra canary): tg seq-hash flag-OFF ==
  flag-ON @64 (1b423817d81f6468) and @128 (52e191d31bd568a7).** PR-5f DONE; decoder.{h,cu} released to
  qwen4-mtp for step_batch (contract: lm_head_ids N<=8, ids-only, capture-safe). Canary item CLOSED same
  day: hash delta vs their canary = the documented SUPRA-vs-TURBO class divergence (plan :207-208), not
  an open risk; qwen4-mtp cross-checks 52e191d3 on their next supra gate.
- `qwen35moe` **TURBO PROFILE RULING (D-20261208-01, EP experiment measured and rejected): no TP on
  non-bifurcated topologies - turbo runs LAYER MODE** (agent qwen35moe-chunkpipe). The 50 ms/block
  wire tax was TP-on-x4 - a topology we must never ship that way. Tonight's rows (turbo, unsloth
  arm): EP pp 2377 / tg 98.5 @2k vs TP 3126 / 159 - EP loses because the step reads the FULL dense
  on the primary per token; the inkling EP precedent does not transfer to this much dense. Layer
  mode now BOOTS the unsloth export (guard was an engine coverage gap - fp8 arms landed
  728c5aa/7c9480d, bitwise-gated vs the tp-megatron arm) and misses the 262k fit by 238 MiB
  (579 MiB free after init). The turbo work is exactly two items: the FIT (workspace trim / KV
  ladder / 196608) and SPEC ON LAYER (Phase 4 step 5) - without spec, layer tg is hop-bound like
  llama's (~135 @25k) and there is no product. Primary pinned QWEN35MOE_DEVICES=1,0 (GPU1=x16 CPU
  direct, GPU0=chipset x4, headless, auto rule a no-op). All landed pipeline work stays (ring
  fixes f9b1eb8/6d8ff59, trunk split, role-slots); 2b-4 deferred-consume unfunded (~1% on the only
  TP-allowed class). Campaign table re-baselines in layer mode when it runs.
- `qwen4` **slice 5 anchor live; bug #1 (router) fixed; engine still red** (agent qwen4-slice5-engine,
  2026-12-07). Anchor engine: llama.cpp is OUT (no safetensors loader; the GGUF repos are LFS pointers
  or lossy UD-Q4_K_XL requants) - BASALT converts the RadixArk checkpoint bit-exactly for the experts
  (`convert.py --checkpoint`, 42.26 GiB pack on turbo AND supra in ~2 min) and `basalt --model ...
  --tokens-file ... --spec 8 --prefill 2048 --kv fp16 --temperature 0` prints `output : <ids>`
  (greedy is bitwise drafting-invariant per its docs; `--spec 0` is refused by this pack shape;
  `generate` is not a subcommand). Harness: tools/qwen4/anchor_basalt.sh; gate mode: QWEN4_ANCHOR
  with the lfm3 first-divergence convention (>= 8 ids; basalt's dense Q8_0 + re-rounded PLE make
  24/24 the wrong bar). First finding: the anchor's "Paris" sat at OUR rank 30363 - a wiring bug,
  not quant noise. Bug #1: qwen35moe's router renormalizes the top-8 weights (norm_topk_prob=true
  there); this export leaves norm_topk_prob unset and the reference uses raw full-softmax
  probabilities bf16-rounded (modeling_qwen4_exp.py:961-968) - fixed with the pack's own
  kernels/moe/router.{h,cu} (same selection order/ties, full-softmax denominator, bf16 rounding,
  FP64 oracle). After the fix: rank 17808, margin 2.83 - improved, still wrong. Next: per-layer
  activation dumps + a numpy FP64 reference for layers 0-2 on the real weights to bisect the
  remaining wiring error. The gate is RED by design until then; determinism stays green.
- `qwen4` **T-20261205-01 slice 4 LANDED — PLE host path** (agent qwen4-ple-slice4, resumed after a crash).
  `model/ple_store.{h,cpp}`: parses the 128 FP8-E4M3 n-gram shards + metadata from the RadixArk dialect,
  mmaps each shard **file** once (tensor offsets are not page-aligned — per-shard mmap is EINVAL; the
  gather indexes base+shard-offset+row*128), a MemAvailable-gated sequential page-cache prewarm thread,
  a threaded gather for T>=64, and `read_shard()` for the VRAM-upload deployment variant.
  `kernels/ple/`: `ple_dequant` (bitwise FP8->bf16), `ple_gather_dequant` (fused device-side hash + gather,
  bitwise against `ngram_row_ids`), `ple_mix` (gated value / dilated conv, X += in place) and `ple_fold`
  (conv-state commit for speculative rollback) with FP64/bit oracles. Gates: `model_qwen4_ple_store`
  (synthetic two-file checkpoint; an independent transformers-formula hash transcription cross-checks
  the gather bitwise; loader refusals) and `kernels_qwen4_ple` (host oracle everywhere, CUDA half on
  device) — **5/5 qwen4 tests green on turbo sm_120** (`/tmp/q4-ctest-ple3.log`), host half green on
  the workstation. Gate-design finding: the bf16 c-record comparison is a flip-budget metric (worst
  <= 2 ulp, <= 1024 flips) — the fp32 device chain vs the FP64 oracle flips ~316/524288 values at
  T=64 (expf/sqrtf and the block-sum order are not IEEE-identical; a 1-ulp gv flip cascades through
  rc into 2), while the rival reading flips a large fraction, so the budget still discriminates
  (L-20261129-04 discipline). Oracle bug caught by the device gate: `ple_mix_oracle` computed the gate
  sig but never wrote `args.gate_sig`. Next: slice 5 (placement/load/spec_depth gates, real-model PPL/KL).
- `qwen4` **slice 5 PR-5a landed — placement planner** (agent qwen4-slice5-engine, 2026-12-07).
  `model/placement.{h,cpp}`: the qwen35moe planner copy-adapted - dense slots + expert blocks + EP/TP/LP
  modes + bandwidth expert split (halves on both equal-card hosts; the Gen5-vs-Gen4 link asymmetry prices
  collective rounds, not this split), with the pack's own rules: the PLE n-gram table is validated as a
  HOST block (128 equal [R,128] shards + 3 meta + 1 scale, all-or-nothing) and never gets arena bytes;
  no dialect detection (one exporter); `index_qk_proj` [640,2048] stays whole because 320 would cut the
  4Q+1K row boundary. Checkpoint facts verified live on turbo (11 files, 46.86 GB, config ==
  model_data.h; `value_proj` is [2048,2048] shared-V - matches the transformers reference :1194 and
  qwengine; packed MTP experts publish WITHOUT artifact suffixes). Gate `model_qwen4_placement` green
  (EP arithmetic + PLE geometry/refusals + packed MTP + split halves + TP layouts + mode parse); turbo
  qwen4 suite 6/6. Slice-5 plan: `plans/20261207_qwen4-slice5-engine.md`. Next: PR-5b loader/uploader.
- `qwen4` **slice 3 GR gamma corrected — the export stores raw w** (agent qwen4-slice5-engine,
  2026-12-07). Sampling the real checkpoint showed every gamma (hc_norm, q_norm, ple norms,
  pre_fc_norms) stored as the RAW delta w; the reference applies (1+w) in fp32
  (modeling_qwen4_exp.py:1333). The slice-3 kernel had inherited basalt's converter convention
  ("stored as 1+w, used as stored") — self-consistent kernel/oracle/fixture triangle, wrong
  provenance (L-20261207-01). Kernel + oracle now add the one in fp32; fixture generates raw w;
  `kernels_qwen4_gr` re-green on sm_120. The slice-2 indexer kernels had the same bug (q_layernorm,
  k_layernorm) — fixed identically; full-scale q_idx fp32-vs-FP64 tolerance 1e-2 -> 2e-2 (rounding
  boundaries moved, structure gates unchanged); qwen4 7/7 on turbo. The decoder feeds GR + the
  indexer the stored bf16 directly; the PLE and attention/GDN norms ride the fp32 `f32(name, true)`
  lazy views, which match the reference exactly.
- `qwen4` **slice 5 PR-5c-i landed — the eager decode step runs the real checkpoint** (agent
  qwen4-slice5-engine, 2026-12-07). `model/decoder.{h,cu}`: correctness path per qwen35moe's shape —
  GR stack [4x2048] fp32 driven by gr_read/gr_write around every sublayer, PLE at layer 1 (host
  gather -> H2D -> ple_dequant -> key/value bf16 GEMVs -> ple_mix commit), QSA chain over BF16
  contiguous caches (K/V [max_pos,2,256] + indexer raw-key [max_pos,128] per full layer, scores/
  sel/n_sel device-side), GDN via the shared kernels with bf16 GEMVs, EP MoE via qwen35moe's router/
  fused-table/hop kernels (identical dialect + geometry; nemotron-dflash link precedent), shared
  expert as bf16 GEMV + silu-mul + host-sigmoid axpy, final mixer read -> lm_head -> host argmax.
  Determinism gate `model_qwen4_decoder` **ALL PASS on supra** (3 passes incl. fresh decoder: 24/24
  ids + logits fingerprint bit-identical). The gate caught a real hop race (L-20261207-02): the
  synchronous cross-device cudaMemcpy feeding the peer's non-blocking stream is not ordered against
  it — replaced by qwen35moe's pinned-slot bounce with the peer transfers enqueued ON s1_. Init
  hygiene zeroes every cache-like buffer; the step drains both cards (graph choreography comes with
  PR-5c-ii). Anchor harness `tools/qwen4/anchor_llama.sh` (llama.cpp qwen4exp on turbo, /completion
  tokens:true) + QWEN4_ANCHOR mode in the gate ready; the ids anchor itself is the next item —
  blocked on turbo's llama-swap seat. Next: PR-5c-ii (verify width + chunked prefill + graph).
- `qwen4` **slice 5 PR-5b landed — loading layer on the real checkpoint** (agent qwen4-slice5-engine,
  2026-12-07). `model/{capacity,collective,uploader}` ported from qwen35moe: EP default, the PLE host
  block skipped by the plan and opened as a PleStore after upload (the arena keeps the SafetensorsModel
  alive for the store's mmaps — deletion order store-then-model), the uploader's `placed` table is the
  typed registry. Gate `model_qwen4_upload` (ring checks no-checkpoint + real-checkpoint byte-compares)
  **green on turbo against RadixArk NVFP4**: 123,802 placed tensors = 124,267 − 333 vision − 132 PLE
  host, 25.49 GB arenas + 20.48 GB host PLE (the decision's numbers exactly), q_proj/expert-200/packed
  MTP/final-mixer byte-compares exact, PLE gather == read_shard on the real table, warm load 9.5 s.
  Findings: (1) the fit clamp binds on turbo — span 0 holds model+dense (~7.3 GB), experts fit 6.1 GiB
  -> 71/185, not the bandwidth halves; the MoE stage then runs ~2.6x unbalanced per token, so PR-5e
  tunes the profile (K8V4, cache band toward span 1, embed/head placement) before the tok/s bar.
  (2) `ExchangeRing::post_sum` doubles per lockstep round (both publish their accumulator) — the gate
  asserts 2^6(a+b) after 7 rounds, integers for bitwise exactness. (3) A malformed rsync clobbered
  turbo's top-level native/CMakeLists.txt (restored from git; nested native/native removed) — per-file
  rsync targets re-verified. Turbo qwen4 suite 7/7. **Supra verified same day** (Isaak: "make sure it
  works with both machine's topologies"; cards idle): fresh tree `/home/tisaak/work/ob-q4`, 7/7 green —
  expert split 70/186 (same clamp mechanism, 896 GB/s equal cards), real-checkpoint load 18.9 s from
  NVMe, PLE gather == read_shard faulting through the 12 GiB-RAM mmap (prewarm correctly gated off).
  Next: PR-5c decoder step wiring.
- `qwen4` **T-20261205-01 slices 2+3 landed in code** (agents qwen4-qsa, qwen4-gr): QSA decode kernels — indexer query
  norm+rope, per-block pooled scores, radix top-512 block selection, block-sparse gated attend — plus
  FP64 host oracles; `kernels_qwen4_qsa` is **ALL PASS** through the full 262144-cell radix case on
  sm_120. Three kernel bugs found and fixed en route: the score dot was missing its warp reduction
  (each lane wrote its 4-dim partial, relu applied per lane); the radix recount's write-base scan
  accumulated the gt-prefix instead of the per-thread write counts, so any tie mass at the threshold
  (zero-score blocks are common: relu saturates when all four head dots are negative) corrupted the
  selection set; and the attend softmax sum stage dropped warp 0. Gate design that fell out: selection
  self-consistency (kernel sel == top-k of the kernel's own scores, score desc / index asc) is the
  noise-immune gate at depth; oracle set-equality runs only when the boundary gap exceeds 2x the
  measured score noise — fp32 rope at 262k carries ~3e-3 of angle-quantisation the double oracle does
  not (the model's own fp32 chain has the same), so set-equality there would measure noise. Next:
  GR kernels LANDED as slice 3 (agent qwen4-gr): build_hc_mix / build_hc_combine — 4-stream gated
  residual, lowrank 256, around every attention/MoE sublayer — vs FP64 oracles carrying the rival-reading
  switches; `kernels_qwen4_gr` **18/18 PASS on device** (sm_120, no skips): per-stream mixed/inject/R_out,
  zero-injection-is-a-plain-add, silu/sigmoid swap, sum-over-streams, bf16-activation rival, fp32-contract
  fixture. One test bug fixed en route: the final mixer (use_inject=false) copied an empty inject buffer,
  an invalid-value memcpy that poisoned the error state into a silent FAIL; no write-back when inject is
  empty. Next: PLE host path, placement/load gates.
- `qwen4` **external engine map filed** (agent qwen4-pack, released): R-20261206-01
  (`reviews/20261206_qwengine-qwen4-optimizations.md`) — qwengine (Apache-2.0) + QEngine (MIT)
  mapped onto the pack. Slice 4 PLE design input = qwengine `ple_store` (128 shards MADV_RANDOM,
  MemAvailable-gated prewarm, worker-pool gather + prefetch, host FP8 dequant). Post-slice backlog
  led by the DFlash2 drafter (+28% code, 0.23 GB/card, RadixArk file) and qwengine `moe_decode.cu`
  (order-key top-8, slot_mask dedup, DOWN_PAR=4, fused y+GR write, L2 no-allocate). QEngine's
  no-P2P data matches our bandwidth class (decode ~4% / prefill ~30% penalty); D3 is NO-TRANSFER
  (16 GB cards lack its headroom; pack is EP, not TP). Turbo gates re-run green on sm_120 (2/2);
  record corrected: the lancer re-run was host-oracle only. No engine code, cards free.
- `qwen38` **T-20261204-10 step 1 landed in code, GPU gates queued** (agent qwen38-ctx-step01, resumed
  after an interruption). `embed_tokens` is now vocab-parallel: `axis_of` returns `SplitAxis::Output`,
  each span holds half the rows, the lookup zero-fills ids outside the span's half
  (`embedding_rows_vocab`, `embedding_row_vocab[_dev]` + the FP8 twins) and **one** exchange round
  restores the whole row — `x + 0.0f == x`, so the ids anchors must be unchanged. The MTP `enter_card`
  and both fill paths pair the same round (card 1's copy is discarded). `QWEN38_EMBED_FP8=1` still
  boots: the uploader converts either axis against one whole-table scale. `kRoundsPerToken` and
  `kRoundsPerTokenSplit` are +2. Host gate green: **9.804 GB per span** (was 10.4), 227 reductions.
  GPU gates are queued behind foreign seats — the container's `nvidia-smi` reports 15.7 GB free while
  `cudaMemGetInfo` says 2.4 GB, so the waiter probes real free VRAM (`/tmp/q38ctx/gate.sh`).

- `qwen35moe` layer-split: all faults + nondeterminism resolved and gated (see the 2026-12-01 entry);
  next is plan step 4 (chunk_trunk wiring), awaiting the operator's go. Agent qwen35moe-layersplit,
  board claim live.
  Update (agent qwen35moe-chunk4, same day): **step 4 landed** — chunked prefill runs in layer mode and is
  gated; step 5 (spec/MTP in layer mode) is the next ready step, blockers todo/20261201 items 2, 3 and 5.
  No board claim live on `native/src/arch/qwen35moe/**`.
- `qwen38` parity: route B STRIKES LAND (D-20261201-02, B->A->C). pp @117k **179 -> 389 tok/s (2.17x)**
  via mma chunk tiles (236) + flash-mma L4 flip (335) + kChunkRows 128 (389); tg **56.34 vs llama.cpp
  49.90 (+12.9%)**; all gates + margins green at flipped defaults. PRODUCT BUG fixed (3293a42): the
  shipped server ran the 8-row default ingest — ids-violating at 117k (w-ses4 diverge@5) and tile-less;
  wide chunk is now the default. In flight: legacy-mid confirmation + zero-pin production rows
  (f-ses4/f-k4mid -> FINAL-DONE). Next B: Fp4Mma probe, bf16 wire re-price, gdn recurrence. Then
  A (batch1 default, one margin audit away), C (EP/KV-split). 18 commits unpushed since the last push.
  Note: `kernels_qwen35moe_batch_chain` fails to LINK in the supra tree (qwen35moe agent's surface, not
  mine) — full-tree builds there are red until they fix it.

- **qwen38 2026-12-04 batch CLOSED — nothing below is pending.** The three qwen38 bullets in this
  section (headroom review, `QWEN38_SPLITS` A/B, `/BUILD.md`) plus the `QWEN38_GDN_SPLIT` default
  flip are all committed; the measurements are in the 2026-12-04 entry under **Last completed**. They
  stay here only because the review's remaining levers (FAST default, spec k sweep, A-resident tiles)
  are still live and their context is useful. Two rows are now open work: T-20261204-04 (FAST default
  gate) and T-20261204-07 (the pre-existing red `kernels_qwen38_gdn_split` gate).

- `qwen38` pp/tg headroom investigation FILED, no code (R-20261204-01,
  `reviews/20261204_qwen38-pp-tg-headroom.md`, agent qwen38-headroom-docs). Headline: **the shipped
  `QWEN38_CHUNK_MODE` default is F16 (mode 1), so every pp figure in this file — 2,814 tok/s @8k,
  1,657 @117k — is the env-pinned FAST arm and the product runs ~1,950 / 1,270.** Nothing pins it
  (`runtime-manifest.json` has no qwen38 entry). Blocked by D-20261130-01 on two premises that have
  drifted (its stated Ffma default is false; the ids-exact contract it defends was retired by
  D-20261203-01) — annotated, not re-decided, and re-filed for an owner call as T-20261204-04.
  Also filed: W-20261204-01 (no NVFP4 on the attention/GDN planes — Isaak's perplexity concern plus
  the softmax-amplification and GDN-accumulation mechanisms; the inkling NVFP4 gate measured MoE
  expert weights, a different tensor class), L-20261204-04 (a standing decision can outlive its
  premise), and the D-20261203-01 **id collision** fix (GDN-split ruling renumbered to -02; the
  commit-tied qwen35moe spec gate keeps -01). `native/src/arch/qwen38/README.md` was still claiming
  "Scaffolding only" with GDN, attention, MLP, MTP, tokenizer and residency listed as not
  implemented — rewritten, plus an env table that states each shipped default, plus a fix to the
  build commands (`OBLINFER_XARCH_PACK`/`OBLINFER_XQWEN38_SHAPE` are rename artefacts that nothing
  reads; passing one silently builds Inkling). qwen38 also has **no real-model PPL/KL gate** —
  `prefill_quality` is inkling-header-coupled and every qwen38 gate is bitwise/ids or host-side codec
  error, so lever 1 needs that harness ported before any quantization default can flip.

- `qwen38` **`QWEN38_SPLITS` A/B MEASURED on supra** (11 runs, `model_qwen38_bench`, flock per run,
  logs `/home/tisaak/qwen38-par/splits-ab/`, run-to-run variance <0.1%). The review's top cheap lever
  is **REFUTED**: splits 70 is slower than the wave rule's 23 at every depth — **49.3→48.7 @117k
  (−1.2%), 62.6→61.0 @32k (−2.6%), 67.9→65.4 @8k (−3.7%)**, monotonically worse as depth shrinks
  (combine-pass overhead with less KV to partition). Cause of the bad projection: the 0.912-vs-1.336 ms
  sweep it was based on is an **n=4 MMA verify** measurement, and that path *already* gets 70 via
  `attn_splits_deep_`; so `splits_at()` discarding `pos` is a dead parameter, not a defect. Lesson
  L-20261204-05; T-20261129-01 closed.
  Positive results from the same A/B: **`QWEN38_GDN_SPLIT=1` = +4.9% greedy tg @117k (49.3→51.7)**,
  rounds/token **352→256** exactly matching `decoder.h:441-444` (retires the stale "384→288");
  in-situ round cost **~10 µs** inside a captured graph vs the 22.3 µs standalone `bench_exchange`
  (so the bf16-wire lever is dead on physics, not just on parity); weights **11,226 MiB/card**
  (`23.54 GB crossed, 1861 tensors, 333 vision skipped`), putting greedy decode at **90% of the DRAM
  roofline @8k** and 73% @117k — the whole remaining depth prize is 1.37× and no config knob
  reaches it. **Finding 11: the recorded tg @117k of 51.8 is the GDN-split arm; the shipped default
  is 49.3, which is 1.2% *below* the llama.cpp 49.90 bar** — the same pinned-env class as the pp/FAST
  gap, third instance in this pack.

- **`/BUILD.md` added** (owner call: keep per-architecture binary builds). Documents the four
  concrete blockers to a fat multi-pack binary (`make_generator` defined 4×, the global
  `oblinfer_kernels_<area>` target names, compile-time `OBLINFER_QWEN38_SHAPE`, nvcc cost), the
  correct flag names and the `*_X*`/`INGINE_*` trap, how to verify a build dir's provenance (and the
  caveat that pack *test* binaries link `qwen38_*` object libs directly, so an `ARCH_PACK=inkling`
  tree can still hold valid qwen38 tests), and measured host profiles from sysfs: **supra** Ryzen
  9700X / AM5 Zen 5, both 5070 Ti on root ports capped **Gen5 x8** (cards are x16-capable; the board
  bifurcates the CPU's 16 lanes), 15 GB host RAM; **turbo** Ryzen 5700X / **AM4 Zen 3 = PCIe 4.0
  only**, GPU1 `09:00.0` Gen4 **x8** (root port is x16-capable), GPU0 `04:00.0` behind a switch at
  Gen4 **x4** — so `--device 1` is mandatory there. Answers why neither host can do x16: generation
  is the platform, width is the board, and one-card operation is impossible (weights exceed 16 GB).
  `current_link_speed` reading Gen1 at idle is link power management, not a fault.

- `qwen35moe` **native unsloth support LANDED (f4af9be) — coherent text with and without spec at
  262144** (agent qwen35moe-unsloth-native). The unsloth export is a MIXED dialect (measured from the
  file, turbo /DATA/llm): layers 0-31 NVFP4 experts (`weight_packed` + block scales +
  `weight_global_scale` = the QUANTIZATION scale, reciprocated at scalar registration), layers 32-39
  FP8 experts (F8_E4M3 + per-row BF16 scales, no global scale; same for the shared expert). Dense +
  lm_head are FP8 + per-row scales everywhere; the config `ignore` list keeps embed/norms/conv/a-b
  and the WHOLE MTP block BF16. Five defects found and fixed: per-family format detection (was
  gate_proj-only), chunk view() dropped row_scales (the soup — dense planes ran at scale 1.0),
  row_scales_for resolved span 1 to span 0's arena (the nondeterministic illegal access), the batched
  expert kernels had no fp8 branch (the spec soup), the chunk expert loop left ids/weights null.
  Verified on turbo: greedy 17x23 -> 391 with and without --spec, haiku coherent; gemv_group 140
  PASS, quant_gemv/shared_expert/moe/names/placement/moe_paths green; batch_attention stays the
  pre-existing T-20261204-08 RED. REMAINING: the nvidia byte-identity boot is blocked (its snapshot
  is gone from both boxes — host tests + null-row_scales gating carry the argument); Ornith-1.5-35B-A3B-NVFP4
  when its safetensors land.

## Last completed

- 2026-12-08: `inkling` **SealKV S3c-3 + S3d: the capacity win lands and the flag ships.** With
  `--kv-seal 4` the linear k_full/v_full are no longer allocated at all (main and shard) - the
  true-frame sink/ring + sealed blocks ARE the full cache; the prefill flash kernel reads through
  the same three-region resolver (its 16-threads-per-row mapping is exactly the half-warp decode
  mapping); park/restore and prompt checkpoints carry the seal layout (blocks provably need no
  checkpoint: a block sealed at P has rows <= P-kDelta, and blocks above the restored boundary
  are read from the ring). Gates on supra sm_120, all PASS: model_inkling_seal_runtime (graph==
  eager bit-exact, two-chain determinism, snapshot rollback past sealed blocks continues the
  never-rolled-back chain, checkpoint round trip bit-exact, parked conversation restores
  bit-exact after another overwrote every region), kernels_attn + model_runtime flag-off
  byte-identical, kernels_seal/state re-green. Three crash-loop convictions, each now a code
  comment: bf16 element-vs-byte cast in the resolver; unsynced codebook upload racing the
  symbol-address fetch; and the Tensor-default trap - an unallocated shard Tensor is NOT empty
  (numel 1, bytes 2, data null), which made the checkpoint stage from nullptr through a null
  second_device_ and made full_rows_bytes double-count the visits (park would have over-reserved
  ~3.5x per conversation). Coordination: jmeans-head agent (3859771) got three cited rulings
  (no BF16 unembed at runtime under dense_fp8; the head arithmetic is decoder.cpp:519/:616 ->
  kernels/dense/gemv.cu, scale-last fp32, ties to lower index; sampling needs FULL logits, so
  their jmeans gate must be m==1 AND greedy) - all recorded in their plan.
  NEXT: S4 quality battery on real weights, BOTH hosts (supra + turbo): PPL/KL/top-1 envelope vs
  fp8, ids re-baseline, spec-violation 0, EP 4+4 bit-identity, then S5 capacity rows.
- 2026-12-08: `qwen4` **head port step 4a lands: the jmeans lm_head width is RUNTIME
  (P-20261208-02).** `LmheadMxfp6::hidden` (%256==0, <=2560, default 2048 - source-compatible API,
  decoder call sites unchanged); the chunk-64 interleaved layout turned out chunk-local, so 2048
  reduces to exactly the PR-5f constants and 2304 (inkling: 18 chunks, 72 block-32s) needed only
  stride/bound generalization in the kernels + host mirrors. Gates on supra: kernels_qwen4_lmhead
  ALL PASS OFF+ON - 2048 arms byte-identical (build mirror, fragment pairing 1e-5, exact ids
  B=1/2/8 x2 vs host-ref AND dense path, tie rule) + NEW width2304 arm (build mirror byte-exact,
  bound audit 0.039, preseed byte-identical, exact ids B=1/8 x2). Compile race with qwen4-mtp's
  STEPBATCH re-run resolved same-hour (they built mid-edit-sequence; lancer in-tree build green
  after). Inkling step 4b still blocked on sealkv S3d + their two rulings; qwen35moe step 2 blocked
  on 856836's FIT release.
- 2026-12-08: **LUDICROUS idea x architecture matrix (R-20261208-02) — the "what exists / what is
  landed / what nobody has looked at" map, read-only.** 81 levers: 67 over 10 groups in-tree (decode
  structure, weight bytes, attention, prefill, speculation, topology, capacity, safety machinery,
  serving, plus a new prefill/determinism group from a llama.cpp + Maya + qwengine pass) and 14 from
  basalt + Strata (which are one lineage: basalt forks Strata). Cells are implementation degree (default-on / flag-gated / partial /
  planned / measured-rejected / open / N-A) with an investigation suffix, so `⬜·` cells are the blind
  spots. Verdicts worth carrying: the two structural ideas we would most want from basalt/Strata we
  already ship (disjoint-expert activation fan-out, and reducing on the peer card to one vector per
  token = `moe_down_partial` / `post_sum`); the wire is latency-bound not byte-bound (third independent
  confirmation); qwen4 has **no prefill path at all** so every qwen4 pp claim is fiction; nemotron_h's
  two defects (naive attention, 850 launches + a 993 KB D2H per token) are the cheapest wins in the
  repo and nobody has taken them; the turbo SM count is 36/45/60 in three different ledger places.
  Also corrects two reviews in place: R-20261208-01 marks inkling's TC split-KV drafter attention OPEN
  when `arch/inkling/kernels/draft/attention.cu:95` ships it, and R-20261202-01's mmq row was written
  against a llama.cpp tree that predates native FP4 MMQ (verdict stands, evidence base does not).
  No code, no build, no GPU.
- 2026-12-08: `qwen4` **jmeans head port funded (D-20261208-03) + shared-home extraction lands
  (P-20261208-02 step 1).** `arch/qwen4/kernels/head/` -> `kernels/lmhead/` (namespace
  `oblinfer::kernels::lmhead`), PDL helper -> `kernels/common/pdl.cuh` with a per-pack `pdl_env`
  gate param; qwen4 keeps working through a forwarding header (using-directive) + an alias header
  (`arch/qwen4/kernels/common/pdl.h` - distinct filename, the identical-name forwarding
  self-resolved through the pack include root) + a `qwen4_head` INTERFACE alias in CMake - so
  decoder.{h,cu} and every test file need ZERO edits while qwen4-mtp holds them. STATIC (not
  OBJECT) for the shared lib: OBJECTs do not re-export through an INTERFACE chain on this cmake.
  Gates on supra: kernels_qwen4_{lmhead,gr,qsa,ple} PASS with QWEN4_PDL unset AND =1, lmhead
  bit-exact 256/256 intact; model_qwen4_decoder + qwen4_batch link through the alias. Targets:
  qwen35moe first (HIDDEN 2048 = byte-portable; wiring blocked on 856836's decoder release,
  reference-order contract to confirm with them), inkling second (HIDDEN 2304 needs the chunk-64
  layout parameterized + its FP8-head exact-order ruling), qwen38/nemotron conditional on an
  anchor flip.
- 2026-12-08: `inkling` **SealKV S3c-1+2: the read arm decodes - and the RAW-RING ruling made it
  a resolver, not a rewrite.** Ring/sink/codes all reach attention as true-frame bf16 rows
  (rotation codec-internal: pack rotates in-register via rotate_src, decode unrotates; byte-
  identity of both framings gated). attn.cu M=1 resolves rows in load_kv (sink | sealed half-warp
  decode | ring slot; uniform-participation clamp for the shuffle path), M>1 fills the swizzled
  tile synchronously (V widened in-loader, rel window staged as before); with seal: cache_fp8=
  false, ks=1 pinned, per-device CPTC tables, no key-split graph captured. The round-trip gate
  caught a frame bug no same-spec test could: muhat lives in the ROTATED frame (add BEFORE the
  unrotate) - mirror-vs-device passes a shared wrong formula; only decode(pack(raw)) ~= raw
  sees it. Gates on supra sm_120: kernels_seal PASS (decode==mirror bit-identical + envelope),
  kernels_attn / model_inkling_seal_state / model_runtime PASS (flag-off byte-identical).
  Remaining for S3: capacity shrink (k_full -> 0 rows + prefill-attention resolver + store
  guard), then S3d CLI + park/restore, then the S4 battery on BOTH hosts.
- 2026-12-08: `qwen4` **PDL port step 3 lands (P-20261208-01): ple, router, and the lm_head jmeans chain
  are PDL-linked.** Same discipline as increment 1 (`0a4d913`): trigger first, invariant data before the
  fenced wait (PLE table metadata + 3x8 norm floats/thread in gate; router row head in registers; head
  chain's seed rows stream via nc while the gemv tail drains), predecessor data after it via coherent
  loads (the scan's uint4 smem staging got a 16B coherent case; X_sc a 1B one). Gates on supra:
  kernels_qwen4_ple 0.42/0.43 s and kernels_qwen4_lmhead 1.02/1.03 s PASS with QWEN4_PDL unset AND =1 -
  lmhead is the pack's BIT-EXACT 256/256 oracle, so value-neutrality under PDL is proven on the
  tightest contract in the repo. router has no standalone ctest (model-level coverage; step-2 tg row
  exercises it). Named follow-on: scan table-prefetch restructure (the 43 MB stream still starts after
  its wait; needs loop restructure, not plumbing). Steps 4+ remain blocked on qwen4-mtp release.
- 2026-12-08: `qwen4` **PDL port funded + increment 1 lands (D-20261208-02, P-20261208-01):** qwen4's gr
  and qsa chains get inkling's discipline - trigger first, weights in flight BEFORE a fenced
  `griddepcontrol.wait`, predecessor-written data only after it via non-nc loads; PSS launchers live
  inside the existing wrappers so decoder call sites do not move; default OFF behind `QWEN4_PDL`
  (unset = plain launches, byte-identical pre-PDL call graph). Gates on supra sm_120a under
  /tmp/supra-gpu.lock: `kernels_qwen4_{gr,qsa}` green with the flag unset AND =1 (qsa 5.62/5.63 s,
  gr 0.61/0.61 s - test-level wall delta is noise BY DESIGN: a standalone chain has no busy predecessor
  to overlap; the quantification that matters is the step-2 tg ON-vs-OFF ids+tok/s row at qwen4-mtp's
  fresh baseline - 52e191d3 is stale post-85ea0c1 sigmoid fix, they will ping). Steps 3-8 (ple/router,
  shared-gemv additive variants, decoder glue, qwen35moe tp+EP dual chain with trigger/wait outside the
  fp8 format branch, nemotron_h, qwen38) blocked per plan on owner releases; 3817469/856836/3891152 all
  acked the boundaries same-day. det2-P3's verdict (programmatic-edge class NOT the nondeterminism
  mechanism) is the safety clearance this port cites.
- 2026-12-08: **T0a partial: llama holds 146.9 tok/s (spec0) / 212.5 (spec1) at 258048; the oblinfer rows
  cannot run yet.** `plans/20261207_nemotron_h-depth-bars.md` (new). llama spec0: 6138.58 prefill tok/s,
  42.03 s TTFT, 21.46 GB peak; spec1: 5040.37, 51.19 s, 25.99 GB, acceptance 0.958. So the plan's "~48, 2x
  = 96" bar was the 524288 row: at this depth 2x llama is **>= 294 tok/s spec0 / >= 425 spec1**. Our split-K
  row is 67.6 at 32768, so the remaining gap is B3 + B7, not kernel polish - and llama's spec is a +45 %
  win at depth (23/24 accepted) while ours measured -12 % shallow, so the shallow spec verdict does not
  transfer. The oblinfer 258048 rows are **blocked, not slow**: prefill was still running at 85 min when
  the driver hit its 90 min ceiling, no report written; shallow prefill is 162.4 tok/s at 1024 tokens
  (llama 6139) and `prefill_attn` is the naive per-(row,head) loop, quadratic in context. Ordering
  consequence: B2/B3 gate the depth bars. T0b is set up on turbo (tree built green, HF data copied,
  22.76 GB) with two gaps recorded: broken GGUF symlinks and a missing libnccl for llama-server.
  The nemotron-depth claim is released.
- 2026-12-08: `inkling` **SealKV S2 lands: the device pack/step kernels are BIT-IDENTICAL to the
  reference on sm_120.** `291538dabf`, gate green on supra (`/tmp/seal-gate.log`, RC=0): 2 blocks x
  4 heads x 2 sides of model-like ring (per-channel offsets, spike channel) - 0 differing bytes in
  k/v codes, scales, and INT4 mean records; re-pack idempotent; `seal_step` (grid fixed, block
  index derived from device `pos` only) silent off the 16-token boundary and byte-equal to pack on
  it. Reference hardened to the exact per-init tail-biting enumeration (3.7946 eff-bits b=4 ==
  paper; no oscillation at any b - T-20261207-13 resolved for the reference), host and device
  pinned to identical lane/butterfly add orders via explicit single-rounded intrinsics. Two
  half-formed device skeletons were written and reverted en route - only the transcribed one
  landed. S3 (attn.cu seal arm + State regions, default-off) is next; board re-checked.
- 2026-12-07: **B0 correction - EP is +10 %/+26 % over the shipping span split, not a regression.** B0's first
  read (in `7009a1f`) compared EP + 251 us of rounds against EP's *own* round-free 0.81 ms floor and cancelled
  B7. The baseline is what ships: span bills the weight stream at one card's bandwidth, 1.17 ms supra /
  2.78 ms turbo. EP = 1.06 ms (943 tok/s) / 2.09 ms (478), so EP stays the depth lever on both hosts and TP
  stays prefill-only (104 x 10.9 us > the whole 0.81 ms floor). The number to carry into review is the
  round's own threshold, (span - EP floor)/23 = **15.6 us supra / 50 us turbo**; measured 10.9 / 20.7 us.
  B7's first step is a zero-copy ring round on the target host - the staged arm clears the threshold, the
  in-tree serialized hop (27.1 us) does not. New L-20261207-05.
- 2026-12-07: **T0a first row: llama.cpp holds 146.9 tok/s decode at 258048**, not the ~48 the plan assumed
  (48 was the 524288 row). Prefill 6139 tok/s, TTFT 42.0 s, peak 21.5 GB, prompt 258016. The "2x llama"
  bar at this depth is therefore **>= 294 tok/s**, and our own split-K row at 32768 is 67.6 - the gap is
  real and it is B3 (MMA attention) + B7 (EP), not kernel polish.
- 2026-12-07: `inkling` **SealKV S1 lands: the seal area exists - codebook derived from the paper
  and property-verified, FP32/FP64 reference codec with an exact tail-biting Viterbi, host gate
  green through the house build.** P-20261207-05 step S1 (D-20261207-09 funding). `kernels_seal`
  PASS via ctest: codebook 127-distinct / std 2.000764 / ±6.75 / E2M5+BF16-exact / mirroring;
  geometry invariants (block-aligned boundary, ring wrap, seal lead); encoder determinism +
  circular==DP fixed point + tail/body distortion ratio (no boundary cliff); Gaussian effective
  bits **3.72 @b=4** (paper 3.79; scalar INT4 = 3.15), 2.70 @b=3, 1.82 @b=2; block round-trip
  rel-rms **4.7%** on outlier-channel fixtures; `oblinfer` links the new area, sm_120a compiles;
  **and the full gate now PASSES on supra (sm_120a, `/tmp/supra-gpu.lock`, mirror
  `~/work/ob-seal/native`, RC=0)** - the device constant-memory and geometry halves ran for real.
  Design finding (S2-relevant): for FORWARD windows (Eq. 1) the initial state is irrelevant -
  tail-biting is a head-anchored padded DP iterated to a fixed point, so the device encoder needs
  no per-boundary-state enumeration. A defect class caught pre-green: a bit-step DP whose windows
  assume L mod b == 0 silently mis-pairs values at b=4 (L=10) - seal_ref.h now states the exact
  semantics the device must match, and the test's tail-band check would catch it regressing.
- 2026-12-07: **G0 closed - the chunked-prefill gate was red from amplification, not a defect, and the gate is now
  distribution-based.** `d5f14fa`, D-20261207-08. `model_nemotron_h_prefill` had never run (env-gated skip);
  first execution read max |Δlogit| 0.18 against a 5e-2 bar. Decomposition instead of retuning: (1) new
  `prefill_matches_decode` kernel test - `prefill_attn` vs `decode_attn` on the same cache and q differ by
  **1.6e-6** relative at n=128, 4.8e-6 at 1024 (bar 1e-5), so the seed is fp32 reassociation; (2) branch taps
  in `prefill_chunk` (mirroring the step path's `NEMOTRON_H_DUMP_LAYERS`) plus aux taps show layers 0-11
  **bit-identical**, first drift at l=12 (the second attention layer), then hidden relrms 2.2e-4 at l=19 ->
  1.1e-3 at l=29 -> 2.3e-3 at l=51, smooth and ~x10 per attention layer with no O(1) jump at any MoE layer -
  chaotic residual amplification, not a routing flip or a lost KV band. The gate now asserts kernel rel <= 1e-5,
  logits relrms <= 5e-2 (measured 1.9e-3..1.9e-2), top-8 overlap >= 6/8 (measured 7/8, 8/8) and next-token
  argmax equality; max-abs stays a print, because a max over 131072 entries read 0.18 while the bulk was 2e-3.
  All five nemotron gates green in one supra window (`kernels_nemotron_h_{attn,moe,mamba}`, `spec_round`,
  `prefill`). B2/B3 may now use the chunked==step gate.
- 2026-12-07: **Seppia + BasinKV port study filed (R-20261207-04) — SealKV is the P0 port, BasinKV's
  tier becomes the park store, BUSL means we reimplement from the paper.** Research session per
  Isaak: cloned `~/github/seppia` + `~/github/basinkv`, explored both plus oblinfer with a
  MiniCPM5-15B-A2.5B subagent on lancer llama-swap (6 serial missions, native tool_calls, forced
  report endgame — L-20261207-06). Verdicts: (1) **SealKV trellis-coded KV** — 3.3-13x KV byte cut
  (per-pack table in §4): inkling 262k->**1M fits the 2x16 GB pair** with 1M decode ~today's 250k
  rate; qwen4 span-0 fit clamp 5.9->1.4 GiB; nemotron_h depth slope 1.91->~0.6 us/pos; lfm3 fp32
  caches 13x. seppia's Inkling decode kernel is structurally OURS plus the seal regions — merge, not
  rewrite; ~4k LOC wave-1 (codec W1 -> inkling W2 -> park W3, plan §9). License: seppia is BUSL-1.1
  -> design-map only, reimplementation from arXiv 2612.02036 (CC-BY) + published constants.
  (2) **BasinKV (Apache-2.0)** — per-step sparse residency is a NO for B=1 on our 13/6 GB/s links
  (§7 analysis; reopen triggers in the row); what IS portable: OKVP1/OKVS1 block-chained park/prefix
  formats + WHT-INT4 codec + draft-ring/lookahead scheduling ideas, and their 18.8k-ln zero-dep
  C++/CUDA pool core as reference (it already carries an Inkling-2 rel-bias hook). (3) Other seppia
  wins ranked: elastic CUDA-VMM kv-grow (200-400 LOC, answers qwen35moe's no-TP-ladder finding),
  per-expert GPU LRU MoE cache (PROBE first: supra 16 GB host can't hold qwen4 experts; x4 miss
  cost), XGrammar structured outputs (library is Apache — vendor), PLE embed-host + prefill-overlap,
  vram_balloon tool. AWAITING OWNER: fund seal wave-1 (T-20261207-08); re-scope the qwen35moe
  "never 4-bit" ruling to scalar formats — the paper's K4V4 beats FP8 itself (T-20261207-09).
  Doc: `reviews/20261207_seppia-basinkv-port-study.md`; rows T-20261207-08..12.
- 2026-12-07: `nemotron_h` **split-K flash decode lands: depth decode 14.0 -> 67.6 tok/s at 32768, 39.2 ->
  88.0 at 8192, 82.2 -> 96.3 at 1024, and the pre-existing prefill gate turns out to be red.**
  P-20261207-04 task B1 (`a9455ff`). The decode kernel was one block per head walking every cached
  position on a serial online-softmax chain (1.91 us/position); `kernels/attn/decode_split.cu` runs the
  same warp-striped body over one position range per (head, split) block, writes the online-softmax
  triple, and a per-head combine merges them. The fused kernel is still the `splits == 1` path and the
  decoder owns `[heads, 16]` split states, so the step still allocates nothing. The split count rises
  with the cache and plateaus at 16 (32/64 add nothing): rule = one split per 128 positions, capped 16.
  Numerics: new `split_matches_single` covers rows 1..8193 x splits 1/3/7/16 plus the real 32-head /
  2-KV geometry - split equals fused to **<= 3.6e-7** relative and both match the FP64 oracle, empty
  splits included; `kernels_nemotron_h_{moe,mamba}` PASS, `model_nemotron_h_spec_round` ok.
  Two things did not go as the plan said: (1) 32768 reads 67.6, not the 150-300 the 0.81 ms floor
  allows - the residual slope is per-position FMA cost (GQA x16 re-read and no tensor cores), now
  named as follow-ups rather than assumed away; (2) `model_nemotron_h_prefill` is **RED and
  pre-existing** (prefill/step logits 0.1797/0.1041/0.1246 vs a 5e-2 bar, reproduces with
  `NEMOTRON_H_ATTN_SPLITS=1`) because the test skips without `NEMOTRON_H_SNAPSHOT` and had never run
  (L-20261207-04). It becomes plan task **G0** and blocks B2/B3's numerics gate; it is *not* evidence
  against B1, whose attention oracle is exact.
- 2026-12-07: `nemotron_h` **two nsys-driven engine fixes land — pp 1.63x and tg 1.48x over the first honest
  baseline, with the trunk numerics untouched.** `nsys` on a real 1000+32 row said the two largest costs were
  not GEMMs: `route_kernel` was 39.2% of GPU time at 168 us a launch, once per token per MoE layer, because it
  ran the whole 128x2688 gate dot from a single block with one thread per expert; `decode_kernel` was 957 us a
  launch at 1k context because one block ran the entire position loop with a `__syncthreads()` per position plus
  seven for the tree reduction. Router now warp-per-row over a shared token row with a warp-per-token top-k
  (`1bfa426`), attention now four warps striping positions with lane-owned dims and shuffle-only dots
  (`aa0c1a3`), and the MoE step's 69 alloc/free pairs per token are caller scratch (`2e60b13`).
  At 1024 ctx on supra: 99.9 -> 162.4 pp, 55.8 -> 82.4 tg (93.2 at 256, 55.8 at 4096). MoE prefill stage
  7654 -> 3809 ms per 1000 tokens.
  Numerics held: `kernels_nemotron_h_{moe,attn,mamba}` PASS, `model_nemotron_h_spec_round` ok, and the fp32
  reference layer still reads 0.000000 / 0.000008 / 2.6e-4 / 2.1e-4 at l=5/12/19/26. Two real bugs surfaced on
  the way: the top-k was copying the *biased* score into the routing weight instead of the raw sigmoid, and
  `cudaMallocAsync` on the legacy default stream fails silently, which left ids/weights unwritten in the kernel
  test.
  Honest four-row table at 1024 (llama / oblinfer x spec0 / spec1): 961.8 / 162.4 / 188.5 / 82.4 and
  1126.4 / 160.8 / 287.5 / 72.3. pp gap 0.169x, tg gap 0.437x plain and 0.251x spec. llama's batched verify is
  worth 1.53x decode; ours is 0.88x, so **N8 still waits on N2**, since per-token verify means an 8-wide round
  costs 8 full trunk steps.
  Decode is now 20x off its memory floor (1.05 GB of weights per token over 1.79 TB/s = 0.58 ms). The remaining
  gap is launch and sync latency: ~644 launches per token and 23 host `cudaStreamSynchronize` calls to read the
  router ids. N2 (device-side dispatch + grouped expert GEMM) is the biggest lever and is not started.
- 2026-12-08: `qwen35moe` **D-20261208-01: NO TP on non-bifurcated topologies - turbo's profile is
  layer mode; the chunk-pipeline plan demoted to unfunded** (agent qwen35moe-chunkpipe, Isaak ruling,
  verbatim "never, ever, ever"). The arithmetic accepted: the ~50 ms/block wire tax was TP-on-x4 -
  on the only topology where TP is allowed (x8/x8 Gen5) the rounds wait ~4 ms and the deferred-
  consume schedule buys ~1%. Landed pipeline work stays (correct and reusable: ring fixes, trunk
  split, role-slots, feed events). T-20261208-01 records the three gaps between ruling and machine,
  measured tonight: (1) FP8 experts refuse layer mode by guard - the unsloth arm cannot run layer
  today; (2) layer mode misses the 262144 fit by 238 MiB (replicated dense costs ~1.6 GB/card);
  (3) spec/MTP on layer mode never landed (Phase 4 step 5) - without it layer-mode tg is hop-bound
  like llama's and the turbo product story dies. Order: 1, 3, 2. Re-baseline the campaign table in
  layer mode when it runs.
- 2026-12-08: `qwen35moe` **Isaak corrected the "gated" framing: it is an ENGINE coverage gap, not
  a checkpoint thing** - the same unsloth data has run PP (and TP) in llama.cpp on these boxes for
  months; "it's just data in a file." The guard at decoder.cu:2147 is the engine confessing that the
  EP/layer decode path only ever built the NVFP4 arm, and its message misdirects. Gap map rewritten
  precise (todo/20261208_layer-mode-turbo-gaps.md): the fused-experts decode kernel lacks the fp8
  arm (port the math from the megatron split kernels - e4m3 bytes, fp32 accumulate, one BF16 row
  scale on the finished dot); the chunk selection at :5652 hardcodes `tp_ ? experts_fp8 : false`
  while the Fp8Mma grouped tile already takes full planes; guard comes out when both land. Then
  spec-on-layer (Phase 4 step 5), then the 238 MiB fit decision.
- 2026-12-08: `qwen35moe` **EP amendment REJECTED by measurement - ruling restored to layer mode;
  the unsloth arm now BOOTS in layer mode for the first time** (agent qwen35moe-chunkpipe). 105k
  batch-prefill rows (turbo, lock-held, BENCH_MTP=0): EP pp 2377 / TP pp 3126 tok/s; 2k decode EP
  98.5 / TP 159.2. EP loses both: the ep step reads the FULL dense (~4.5 GB) on the primary per
  token while the hop overlaps only the secondary's experts - inkling's EP precedent does not
  transfer to a model with this much dense. Layer mode boots the unsloth export (guard + head test
  fixed - the 2k bitwise gates carry it: ids identical ep-vs-tp-megatron, first cache block
  identical every layer/band) and OOMs only at 262k: 579 MiB free on the primary after init, the
  238 MiB fit gap is real and is the turbo work (workspace trim / KV ladder / 196608). Then spec
  on layer mode (Phase 4 step 5) - without it layer tg is hop-bound like llama's. Decision file
  carries the full arc so nobody re-runs the EP experiment.
- 2026-12-08: `qwen35moe` **gap 1 landed in code + the inkling lesson redirects the turbo target to EP**
  (SUPERSEDED the same night by the entry above - the EP redirect was measured and rejected; the
  kernel work stands)
  (agent qwen35moe-chunkpipe): fp8 arms in fused_experts.cu + batch_moe.cu (full planes, the meg split
  kernels' math, FP64 refs), format flag on both decode tables from the plane byte count, chunk selection
  reads it, shared-expert fp8 arms at all three widths, the guard is OUT. Isaak: "look at what inkling
  does on turbo's topology" - and inkling's SHIPPED turbo profile is EP expert-residency (expert_split_hop:
  small payloads, FP32 partial return, hop as a captured child graph overlapping attention; kv_split rides
  on EP; no allreduce). EP fits 262k on turbo with room (experts split, dense only ~2.2 GB/card replicated)
  AND already ships spec/MTP - both things layer mode lacked. Turbo product = EP + fp8 + spec. Live
  topology measured: HEADLESS, both cards 16311 MiB / 2 MiB used - no desktop tax; GPU1 = CPU-direct x16,
  GPU0 = chipset x4, no bifurcation; primary must be PINNED (QWEN35MOE_DEVICES=1,0 - the auto rule is a
  no-op now). Next: build+gate on turbo (boot ep with the unsloth arm, greedy vs the tp-megatron arm,
  parity), then the ep-vs-tp-vs-llama bench rows.

- 2026-12-08: `qwen35moe` **campaign verdicts re-derived against the llama-swap ACTIVITY DBs
  (Isaak) - the reference of record is now real-usage curves, not sweeps** (agent
  qwen35moe-chunkpipe, R-20261207-03). Corrections: supra tg ratios were inflated by
  concurrency-depressed llama sweep rows (1.37x @81k RETRACTED -> 1.10x honest; engine wins
  1.01x @25k / 1.17x @191k / ~1.27x @250k); turbo tg 1.3x @25k / 1.8x @81-105k / 2.0x @191k;
  turbo pp is 1.20x @105k but LOSES to llama layer-split below ~45k (DB cold 4,147@27k vs engine
  3,834@32k - crossover ~45-50k, new weakness recorded honestly, and direct ammunition for 2b-4);
  the 211.1-vs-170.9 shallow engine delta is prompt acceptance (2.5 vs 1.85 tok/round), not a
  regression. DB curves extracted into the review's "canonical llama reference" section; turbo
  rows carry the Ada-era caveat (needs timestamps; deep rows corroborated by the Nov 29 JSONL).

- 2026-12-08: `qwen35moe` **campaign CORRECTED to the spec axis Isaak demanded - engine wins spec-tg
  on both hosts at every matched depth** (agent qwen35moe-chunkpipe, R-20261207-03). The original
  tg verdict had paired engine-PLAIN vs llama-SPEC (wrong axis) and cited a 56-token stub as the
  llama turbo row (retracted). Fresh sweeps, same prose prompts, both hosts, serve --spec vs the
  llama-swap seat (MTP n=2): turbo engine tg 174.1/155.4 vs llama 138.3/87.4 @25k/81k (1.26x/1.78x);
  supra 284.3/256.3 vs 272.3/186.5 (1.04x/1.37x). Engine pp @191k serve-curve: turbo 2,464, supra
  4,938 (serve pp runs ~7% under bench - noted, verdicts use bench). Acceptance: engine ~1.8
  tok/round prose on both hosts; llama 95-99% on its n=2 drafts - not comparable across drafters,
  end-to-end tg only. The Nov 29 llama agentic curve (plans/20261129_llamacpp-turbo-turns.jsonl)
  corroborates the llama turbo rows independently (tg 135@5k -> 52@253k).

- 2026-12-08: `qwen35moe` **PR-2b-5 CONVICTS and fixes the staged x split deadlock: role-based slots**
  (agent qwen35moe-chunkpipe, P-20261207-03, L-20261208-01). The seq%3 rotation put the A-side embed
  round (s2_/s3_) and every third B round (s_/s1_) on the SAME slot CONCURRENTLY - shared scratch/
  flags/arrived across streams. Poked survived by atomic-kernel luck + narrow window; staged's six-op
  form made it fatal (2/2 hangs). Fix is structural: B pair-rounds alternate slots 0/1 (sequential on
  their stream), the chunk embed round owns slot 2 (the only A-side round); one in-flight round per
  slot per direction, provable from stream topology. QWEN35MOE_CHUNK_OVERLAP=force keeps the
  staged+split combination testable; the shipped guard (staged -> sequential) stays until the
  deferred-consume schedule gives staging a default-mode reason. Gates: poked control RC=0 rows
  bitwise 3,125 pp; staged x force 5/5 RC=0 rows bitwise each (pre-fix 2/2 hang). The
  deferred-consume schedule (2b-4 proper) is now buildable on disjoint slots.

- 2026-12-08: `qwen35moe` **PR-2b-4 stops at a HARD staged x split deadlock - guarded, audited to
  the counter level, one wrong theory tried and reverted** (agent qwen35moe-chunkpipe, P-20261207-03).
  Three-arm matrix @105k turbo: staged x no-split PASS (-3.5% as known), staged x split HANG 2/2
  (both cards 100% util), staged x split x probe PASS (Heisenbug - timing hides it). Hung-process
  forensics via /proc/PID/mem at the TP_FLAGS base (cuda-gdb still blind under driver spin): slot 2
  holds a published-unconsumed fill (dir0 147/146) while other slots advanced - a one-outstanding
  invariant violation whose exact interleaving resists derivation from first principles; counters
  are ground truth, 2b-5 audits them. The cooperative-launch (SM starvation) fix was implemented,
  found wrong-by-reasoning (1-block grids have no residency constraint; counters not starvation-
  shaped), and REVERTED before commit. Shipped: staged_bf16 forces the sequential trunk path -
  both gate arms RC=0, poked control rows bitwise-identical, pp unchanged (3,120). Economics: no
  shipped config where staged wins today; 2b-5 either unlocks deferred-consume scheduling or
  kills staging.

- 2026-12-07: `qwen35moe` **PR-2b-2/3a landed: the trunk split is real, stream-level overlap is
  NEUTRAL - the lever is re-aimed at staged rounds with deferred consume** (agent qwen35moe-chunkpipe,
  P-20261207-03). 920678c split tp_chunk_trunk into A (secondary streams, parity sets, feed events
  replacing the per-block device sync) and B; 3a extended A to norm+in_proj via a phase-split linear
  layer (stream-role bug caught in review: A derived its stream from PARITY, not role - even blocks
  ran A on the primary; chunk_gemm/gemm-row-scale gained a stream override for the same reason).
  Clean arms @105k turbo: ON 3,117 vs OFF 3,100 = +0.6% noise; rows bitwise-identical both arms,
  cache PASS, RC=0. Verdict: reordering compute cannot win when both streams compete for the same
  SMs - total work conserved; the wire must flow DURING compute, which is the staged path (PR-2a,
  kept compiled) with consume deferred across the A/B boundary the split now provides. PR-2b-4 is
  the re-aimed real lever (+8-13% turbo target, ~0 supra no-regress, no extra VRAM). The split
  stays default-armed (headroom-gated) as 2b-4's structure - it costs nothing neutral and it is
  correct (two gate arms + feed async path all green).

- 2026-12-07: `qwen35moe` **PR-2b-2-i landed (dormant): second ChunkActs set, headroom gate, overlap
  streams + events** (agent qwen35moe-chunkpipe, P-20261207-03). Act set measured at 199 MiB/card
  (byte counter at the arm; earlier 150-450 MB guesses superseded); arm needs free > set + 256 MB -
  armed @105k turbo (headroom 1511 MiB), refuses at 262144 (~109 MiB margin) by construction.
  Nothing reads the second set yet: rows bitwise-identical, cache PASS, RC=0. Design pass caught
  the FEED collision (A(k+2) must wait cev_feed, not cev_b - the drafter feed reads the residuals
  after B) and the per-block cudaDeviceSynchronize in the driver (the host is NOT ahead today;
  removing it is part of the win). 2b-2-ii: trunk A/B split + three event classes + driver feed
  waits; vision/partial blocks keep the sequential path.

- 2026-12-07: `qwen35moe` **PR-2b-1 landed: ring depth 3 + pair-granularity slot rotation** (agent
  qwen35moe-chunkpipe, P-20261207-03). tp_round_seq_ advances once per PAIR (both cards' posts
  inside one host call - the slot is trivially identical across cards); per-card decode posts stay
  slot 0; graph-capture rounds bake slot 0 (monotonic per-slot counters make baked replays and
  rotating eager rounds mix safely). Gate: rows bitwise-identical (2.7e-07/5.3e-02/7.9e-02), first
  cache block PASS, RC=0 on turbo. Design pass for 2b-2 found the VRAM constraint BEFORE building:
  the intermediate ChunkActs set doubles (~+150-200 MB/card at n=1024 — NOT the whole set:
  logits, 508 MB, is host-consumed at the block boundary and stays single-buffered), which does
  not fit turbo's ~109 MB margin at 262144 but fits at 131k -> 2b-2 ships capacity-gated
  (overlap ON only when headroom allows).

- 2026-12-07: `qwen35moe` **topology campaign CLOSED: engine beats llama.cpp pp on BOTH classes**
  (agent qwen35moe-chunkpipe, R-20261207-03, per D-20261207-03). Rows (engine | llama seat,
  ~105-112k): turbo 3,118 | 2,881 (+8.2%), supra 6,309 | 4,339 (+45.4%); tg: turbo engine-plain
  122.9 beats llama-spec 69.1 (1.78x), supra 199.9 vs 202.0 parity (engine spec 214.5 wins ~6%).
  Engine 258k rows (llama seat caps at 163840): turbo 2,223 pp / 93.6 tg, supra 4,475 / 157.5.
  Phase probe supra: pack 9.6/8.8 wait 0.5/3.0 - symmetric Gen5 x8/x8 confirms the turbo wait is
  the x4 chipset slot (C-20261207-01), 12x less wire tax; PR-2b re-motivated as the turbo-class
  product feature (+15% ceiling, must not regress supra's +1%). Ops: the supra seat row needed 9
  SERIALIZED attempts (parallel retries raced the seat's load lifecycle); turbo's seat released
  via GET /unload after its row, unblocking the qwen4-mtp window (API lifecycle, never kill).
  FAKE_DEPTH found broken both hosts (T-20261207-06) - diagnostic only, serving decode unaffected;
  campaign tg rows came from real-depth decode instead. My IN_FLIGHT block was pruned by a board
  rewrite mid-session - re-added per ownership rule, no restore race.

- 2026-12-07: `qwen35moe` **the round-wait finally has a cause: turbo GPU0 sits in a chipset x4
  slot** (agent qwen35moe-chunkpipe, C-20261207-01, P-20261207-03). The phase probe (pack|wait|read
  per round per card, %globaltimer, block 0) shows card0's 4 MB pack at 0.70 ms/round against
  card1's 0.33 - the exact Gen4 x4-vs-x8 ratio measured under load (nvidia-smi pcie.link.width,
  GPU0 behind 1022:57ad Promontory-21 = the X570 chipset, GPU1 direct on CPU GPP 00:03.1). The
  wait is card1 blocked on card0's slow writes; the mirror-slow READ side confirms it. Reproduced
  identical on idle machine and with foreign seats loading (27.77/27.91 pack) - the earlier
  "contention" and "link power state" readings were sampling artifacts: those runs had died at the
  fit check against a partially-occupied card (llama-swap seat loading), so the cards were idle
  while I probed. Consequences: PR-2b's schedule must overlap an asymmetric link, and a physical
  fix (move GPU0 to a CPU-direct slot) may capture the ~50 ms/block with zero code. AGENTS.md's
  "x8/x8" is SUPRA's config; turbo was never verified until now. Method: the probe's first cut
  mixed per-round absolute timestamps across GPUs - globaltimer is NOT synchronized across cards;
  only per-card durations are meaningful (caught before publishing).

- 2026-12-07: `qwen35moe` **PR-0c sub-stage marks: the work is BALANCED — rebalancing is dead, the
  schedule is the only lever** (agent qwen35moe-chunkpipe, P-20261207-03). Codes 7>0>1>2>3 mixer +
  4>5>6 moe, recorded per card inside the megatron d loops ([tp-sub] under CHUNK_PROF). @105k ms/block
  c0/c1: gdn in 18.6/18.4, conv 14.1/13.8, rec 9.3/9.2, out 7.2/7.1; attn qkv 4.7/4.7, rope 0.7/0.7,
  flash 178.9/178.2, out 2.0/2.0; moe exp 54.0/53.7, shared 8.8/8.7. Every section matches within
  0.3-0.7 ms; the intervals end BEFORE the rounds, so the round kernels sit outside the measurement
  and the work inside is equal. The spin probe's "card0's work is ~0.6 ms longer" was a misreading
  (the same L-20261207-01 class): card1's pack lands ~0.65 ms before card0's publish at every close;
  whether the stagger is born in the rendezvous' wire phase or launch order is open, but there is
  NOTHING TO REBALANCE. PR-2b (staged rounds + A(k+1) overlap) is the only lever for the ~50 ms
  wait; ceiling stands. Also landed: qwen4 ring fix b0a5412 (T-20261207-05 hands its gates to the
  qwen4 agents).

- 2026-12-07: `qwen35moe` **PR-0b closes with a RING PROTOCOL BUG fixed — the deep-run
  deadlock and the rows-gate flips were one race; the skew itself survives, unfixed** (agent
  qwen35moe-chunkpipe, P-20261207-03). Per-card stage marks showed EQUAL walls — read as "no
  placement asymmetry", then CORRECTED: the closing round rendezvouses the interval ends, so equal
  walls are a sync artifact and blind to the work split; the spin decomposition (card0's WORK ~0.6
  ms/layer longer in both stages) stands and the post-fix re-probe confirms the ~50 ms wait is
  unchanged. Hunting the ~1/26 deep-prefill deadlock (signature: card0 stream empty at 180 MHz, card1
  spinning in wait_peer at 33 W/2850 MHz, host spinning in the final sync) with a 15x-run gcore+flags
  harness found the real bug: the fused poked rounds count
  publish and release into ONE shared `arrived` counter, so a fast block's release increment can steal the
  publish branch's `done == gridDim.x` firing — the fill is never posted. At a phase end: permanent
  deadlock (the lost count equals what the peer reads as `have`); mid-stream: the slot is overwritten
  before the peer reads it — silent corruption, the same class as the near-tie rows flips (2/26). Fix =
  split arrived_pub/arrived_rel, which is exactly qwen38's shipped form (collective.cu:67/91) — qwen35moe's
  copy drifted from the lineage. Protocol-only: rows margins bitwise-identical (2.7e-07/5.3e-02/7.9e-02),
  first cache-block gate PASS, 20/20 hunt runs clean vs 2 hangs + 1 flip pre-fix. NOTE filed in the map for
  qwen4-slice5-engine: qwen4/model/collective.h carries the vulnerable shared-counter form. Method notes:
  cuda-gdb attach saw "No CUDA contexts" (driver-spin attach blind) — host-pinned FLAGS + gcore was the
  working forensic channel; the QWEN35MOE_TP_FLAGS env print costs zero timing. Lesson candidate: an
  interval that ENDS at a rendezvous cannot attribute work asymmetry from its wall length — mark the
  sub-stages or subtract the measured wait. PR-2b's funding call stands (ceiling +17% pp, caps 8-13%).

- 2026-12-07: `qwen35moe` **PR-2a lands default-OFF (measured negative standalone) and the PR-0 skew
  probe answers: the round wait is ~50 ms/block and 90% ONE-SIDED** (agent qwen35moe-chunkpipe,
  P-20261207-03). The staged bf16 round (pack->D2H->publish aux->wait->H2D->add on the copy engine)
  is bitwise-clean but **-2% @105k / -4% @258k** vs the poked form — the poked kernel already overlaps
  wire and spin optimally; serializing it into six stream-ordered ops loses exactly that. Kept compiled
  as PR-2b's prerequisite + the A/B column; `QWEN35MOE_TP_BF16_STAGED=1` opts in, default poked. The
  probe (`QWEN35MOE_TP_SPIN=1`, %globaltimer wait per round bucketed by type): card1 spins 25.9 ms at
  mixer-y + 23.8 ms at moe-out per 1024-row block against card0's 1.9+2.0 — a constant ~0.6 ms/round
  lag of card0's stream, not round-specific imbalance; the MoE-internal gather rounds wait zero.
  PR-2b's prize ceiling is that ~50 ms (+17% pp if fully hidden; the A-window caps the realizable
  8-13%). NEW FIRST, cheaper (PR-0b): find what makes card0's half-layer work ~1.2 ms longer — static
  placement asymmetry is rebalanceable at S cost; data-dependent expert load needs the schedule.
  Two probe bugs found the honest way: `if (spin_probe_)` on an ARRAY is always true (null-pointer
  D2H -> sticky invalid-argument chain), and the reset memset ran under card1's context after the D2H
  loop left it there — both fixed, control arm RC=0, probe arm RC=0.

- 2026-12-07: `qwen35moe` **lever #1 landed — chunk 1024, +7-12% pp at depth on both hosts; the
  campaign now reads 1.11x llama's plain pp @258k** (agent qwen35moe-chunk1024, f9a7127 + the
  kPrefillChunk flip, R-20261207-02 §3). Three ceilings (PREFILL_MAX_M/N, kPrefillRows 512->1024) +
  the GDN WY state-carry split (launches of GDN_CHUNK_MAX rows, stream-ordered) + the runtime
  default kPrefillChunk 512->1024 so the envless bench agrees with the serve path (generator.cpp
  clamps 3072 to kPrefillRows and exports the env — serve ran 1024 from f9a7127). Measured
  one-binary A/B: supra 7,779 / 6,310 / 4,479 pp @32k/105k/258k (+11.7/+10.0/+8.0%), turbo
  +7.8/+7.3/+6.7%; capacity boots at 262144+spec both hosts (tg 218.7 / 338.2, coherent); flip
  class unchanged (one near-tie per arm, the 1024 one at 10x the margin); rows gate PASS. Two
  label traps documented in the map §3: the bench's block counter divided by the compile-time
  constant while the driver reads the env (it printed "206 blocks" for 1024-row runs — a hasty
  reading retracted the real A/B for a minute; the pp figures are depth/total-time and never
  came from the counter), and the config line's rows/card for megatron (printed chunk/2; the
  chunk is column-parallel). Both fixed. Lesson (L-20261204-06 r6, third edge): a wrong label
  on a right measurement is still a wrong measurement downstream — fix the label before
  believing or retracting the number.

- 2026-12-07: `qwen35moe` **PR-1' landed — grouped QMMA tile learns the FP8 e4m3+row-scale dialect,
  +55% pp @105k on turbo, parity gate green for the first time** (agent qwen35moe-fp8tiles, 06d9167,
  P-20261207-02). `expert_kernel` gains the FP8W arm (`kTypeFp8` staging verbatim + QMMA + the BF16 row
  scale folded into the store via `MoeRows::row_scale`; `DenseRows` default 1.0f keeps the dense arm
  bitwise); `tp_chunk_moe`'s fp8 branch defaults to `prefill_moe_apply(gemm=Fp8Mma)` — the SIMT
  sub-block fallback (768 launches/block, row-scale gate FAIL 4.7e-01) stays behind
  QWEN35MOE_CHUNK_FP8SIMT=1. Turbo one-binary A/B: pp 1,871 -> 2,897 @105k, 2,133 -> 3,545 @32k,
  1,489 -> 2,082 @258k; moe interval 170 -> 27 ms (SKIP_MOE floor 1.5 — the tile hits the nvfp4
  tile's byte-rate class); rows gate 7.9e-02 PASS; bench parity RC=0 (first ever on this checkpoint);
  serve coherent 391 at 262144 with spec; gemv_group/quant_gemv/moe/shared_expert oracles ALL PASS.
  The A/B itself taught L-20261204-06 rule 6: the first "equal wall" pair was a stale bench binary
  (both columns SIMT) — relink every artifact in a gate. **Supra measured (05:3x, owner-authorized
  seat unload): pp @105k 5,716.7 / tg plain 200.5 / tg spec 214.45 (acc 117/166); pp @258k 4,146.4 /
  tg plain 157.7; both bench rows RC=0.** The engine now BEATS llama.cpp at depth on both metrics
  (their 4,645 pp / 207.3 acceptance-inflated tg on the same cards) — the 2026-12-03 truth-table
  verdict (-27% pp) is reversed; the whole deficit was the SIMT sub-block fallback. R-20261207-01 §3
  has the final table; logs `~/keep/q35-depth-unsloth/` both hosts.

- 2026-12-07: `qwen35moe` **P-20261207-02 PR-0 landed — the pp-at-depth anatomy KILLS the GDN lever
  and funds two better ones** (agent qwen35moe-pp-anatomy, R-20261207-01). Startup config line prints
  the arm truth (chunk 512, dense fp8-QMMA, experts nvfp4, attn flash+mma-v2 with 51 MiB/side f16
  scratch ALLOCATED at 105k, gdn WY) + `[tp-chunk]` stage marks now run under CHUNK_PROF on the
  megatron chunk (the tp_moe event ring, chunk semantics) + the bench banner mislabeled megatron
  placement as tp-output (fixed). nsys on turbo @105k, 206 blocks: split_gate_up_rows+split_down_rows
  (the FP8-expert SIMT sub-block fallback) **104 ms/block = 40%** — expert weights re-streamed ~32x
  per chunk; exchange_sum_bf16 **52 ms = 20%** (spin rounds, no staged path); flash_v2 46 ms; NVFP4
  grouped tiles 24 ms (32 layers!); dense QMMA 20 ms; **gdn_wy 4.6 ms = 1.8% — the scoped PR-1
  (occupancy slicing) is dead before writing code** (L-20261204-06 re-confirmed: ablate first).
  Funded: PR-1' FP8 grouped expert tiles (104 -> ~15 ms, pp +~45% turbo / supra 3,431 -> ~5,000
  projected) and PR-2' staged bf16 exchange. Supra's anatomy row queued behind an owner llama-swap
  seat (Qwen4 GGUF — outranks, never kill).

- 2026-12-07: `qwen35moe` **deep pp/tg campaign on the unsloth arm, both boxes — tg plain WINS, pp
  loses 0.73x, and both candidate levers were already shipped** (agent qwen35moe-unsloth-native;
  P-20261207-02 opened). Rows (greedy, K8V8, megatron TP, logs `~/keep/q35-depth-unsloth/` both hosts):
  supra 2x5070 Ti pp 4,135 @32k / 2,925 @258k, tg plain 230.2 @32k / 157.3 @258k; turbo 2x5060 Ti
  pp 2,133 / 1,489, tg plain 144.8 / 93.6, tg spec 115.6 @105k (acc 55% on prose). llama.cpp seat
  (LibertAIDAI Q8mix+MTP, spec always-on): pp 4,785 @84k / 4,645 @105k, tg 211.7 / 207.3 with 95-97%
  acceptance — the tg rows are filler-loop acceptance artifacts (the 316.3 trap, again); plain-to-plain
  the engine leads ~1.75x @258k. VERDICT vs the two "levers": GDN 3-term bf16-split WY is ALREADY the
  shipped form (batch_gdn.cu:322-324, C=16, ldmatrix swizzles — the file's own comment credits llama's
  gdn_single), and tensor-core chunk flash exists with three arms (prefill_flash.cu:650, attn_mma_
  default ON). The real deltas found: (1) llama gates the GDN value-slice × blocks-per-SM on nsm
  (gated-delta-net-mma.cu:478-499) where ours is fixed V=32 — a 1.83-wave tail at supra; (2) which
  flash arm runs at 262144 is UNVERIFIED (kv_f16 scratch fits-or-falls silently, no qwen35moe startup
  arm line); (3) MoE/dense shares unattributed. Plan `plans/20261207_qwen35moe-pp-at-depth.md`: PR-0
  attribution (startup arm line + stage anatomy vs nsys'd llama) gates PR-1 GDN occupancy slicing /
  PR-2 arm-at-depth / PR-3 MoE form. Also landed: ad39d19 — the unsloth tokenizer's \p{M}-free Split
  variant f4af9be's write-set missed (supra's serve refused the checkpoint until it did).

- 2026-12-06: `qwen4` **T-20261205-01 slice 1 landed — pack scaffold, verified against the live
  index** (agent qwen4-scaffold). `native/src/arch/qwen4/` now carries the constants + layer tables
  (30 linear / 10 full on the `l % 4 == 3` cycle, QSA indexer 4×128 / budget 2048, GR hc_count 4 /
  lowrank 256, PLE 128-shard FP8 table feeding layer 2, MTP at layer 40) and the tensor-name
  classifier for the RadixArk NVFP4 export: trunk, GR on three mixers, QSA indexer, shard-indexed
  PLE, packed MTP experts, vision catch-all; names the export does not publish (per-layer norms,
  final norm, dense MLP) are rejected, not guessed. Gate `model_qwen4_names`: synthetic set green,
  and the live 124,267-tensor index (rev `7d83fac`, refetched 2026-12-06) classifies **0 rejected**.
  Header-only pack registered in the always-built list; nothing links into oblinfer yet. Slices
  2-5 (placement/capacity, QSA/GR/PLE kernels, PLE host/NVMe path, gates) remain.

- 2026-12-05: `inkling` **decode verdict RE-RULED from the T1 row — DSpark stays on at every depth**
  (D-20261205-02, owner). No ctx>128k switch to plain: the depth gate (D-20261204-06) picks the
  attention *arm* (KS=2 ≥128k), never the spec/plain choice. R-20261203-03 §Physics is retired —
  its ~106 tok/s floor counted **8.3 GB of expert bytes/token over two cards**, which is the M=8
  *verify* figure; plain M=1 moves **1.84 GB over the pair** (R-20261204-03 §0), so the corrected
  primary budget is ≈5.04 GB/token → **178 tok/s ceiling** and the measured 93.7 is **53% of
  peak**, not at a wall. The "0% at 250k" row was one low-acceptance corpus (tv 1.41) and
  acceptance is text-dependent (1.4–3.0 across 8k–250k; 116,932 tokens read 2.38), so a
  depth-triggered plain switch would forfeit spec on deep high-acceptance text. T1's served row
  (KS=1 258.7 → KS=2 307.2 tok/s, +18.75%, round 21.4→17.9 ms @250k `ctx250k_same`) shows the deep
  deficit was an occupancy/arm problem, now fixed at depth. Spec ids stay not-a-correctness-reference
  (verify path not bitwise plain, RC1.5 open) — gate on plain. Next decode levers: N6 and PR-6.

- 2026-12-05: `inkling` **KsEnvFix landed — the KS env is a tri-state pin and the graph-arm fallbacks are
  gated** (agent inkling-ks-envfix; the engine edits were in the tree from the interrupted session, this
  step verifies them and adds the test D-20261204-06 promised). `OBLINFER_ATTN_KS` unset or negative = no
  pin, the depth gate decides; `1` pins the shipped KS = 1 path at every depth — the A/B control column the
  timed sweep and the plan's fallback rows need, and with the gate live the only way to run it; `2` / `4`
  pin the key-split arm; **anything else warns once and acts as unset, never as the KS = 1 pin** (`atoi`
  turned `junk` into a silent pin — the review of 504002e). The probe line reads `forced1` for the control
  pin, a pure `ks_ceiling` query prints nothing, a capture under a ceiling of 1 has nothing to report, and
  the `graph arm` line prints the cross-card ceiling MIN the arm was clamped by (device 0 alone mislabeled
  a mixed pair). An explicit `DecodeArgs::ks` runs on ANY cluster size now; only the AUTO rule keeps the
  CS = 8 policy. New gate `model_ks_gate`: the binary re-executes itself once per env configuration (the
  env is read once a process) and once per runtime arm mode on the synthetic model — 10 tri-state cases
  (gate live / off, pin 1 / 2 / 4, `0` / `junk` / `2x` warn, `-1` silent) and the arm bookkeeping (arm 0
  below the threshold, arm 1 only where it was captured, the pin captures none) plus the arm-0 fallback
  replaying bit-identical to the eager step and the same on every replay. Gates on turbo GPU 1:
  `model_ks_gate` PASS, `kernels_attn` ALL PASS, `model_runtime` ALL PASS, `model_determinism` PASS
  (24505ab4…), `model_loopcd` PASS, `model_layer` PASS, `model_reuse` ALL PASS (two cards).

- 2026-12-05: `qwen35moe` **Fix 4 landed — vocab-split embedding, −485 MiB/card, ids bitwise-identical.**
  `plan_placement(include_mtp=false)` now Output-splits `embed_tokens` (replicated while the drafter may
  borrow card 0's whole table). The lookup zero-fills rows outside the span's half
  (`embedding_rows_vocab` / `embedding_row_vocab_dev` / `chunk_embedding_vocab_kernel`), then one
  `post_sum` round restores the whole row (x + 0.0f == x). The round is chunked by `ring.cols()/HIDDEN`
  rows; `QWEN35MOE_EMBED_REPLICATED=1` is the A/B back to the replicated table.
  Verified on turbo at 262144: weights 10,464/10,448 → **9,979/9,963 MiB/card**, and a 64-token greedy
  answer **byte-identical** to the replicated run (`serve-long.log` vs `serve-split2.log`).
  Gates: `model_qwen35moe_placement` ok (case f pins the split; case e now accounts the embedding half on
  both spans). Spec/MTP still untestable: the nvidia repo has no `mtp.safetensors`, and the unsloth export
  is a different dialect (`weight_packed`/`weight_global_scale`/`input_global_scale`, 112,020 tensors) that
  `parse_tensor_name` rejects.
- 2026-12-05: `qwen35moe` **262144 SERVES on turbo — T-20261204-09 Fix 1+2 verified on real weights.**
  Checkpoint: `/mnt/nvme/llm/huggingface/hub/models--nvidia--Qwen3.6-35B-A3B-NVFP4/snapshots/1355…`
  (`model.language_model.layers.*`, 124,468 tensors, 23.4 GB; the repo has **no** `mtp.safetensors`).
  Boot: `oblinfer --engine --max-ctx 262144` on the 2× 5060 Ti 16 GB pair, GPU0 desktop-loaded.
  Placement 10,464 + 10,448 MiB/card (21.90 GB, 124,120 planes), KV q8_0/q8_0 banded 1,426 MB/card,
  GPU0 12,683 MiB free → **~297 MiB spare** (before Fix 2 the same span needed +1,646 MiB and hard-failed).
  Served twice: 8-token 139.4 tok/s and 64-token 134.3 tok/s decode, 198.6 tok/s prefill, coherent answer.
  Logs `~/keep/q35srv/serve-{now,long}.log`. Not covered: spec/MTP (no drafter file), quality gate.
- 2026-12-05: `qwen35moe` **capacity ladder solves the exact context instead of halving**
  (T-20261204-09 "also worth doing" item 2). `resolve_capacity` rung 3 binary-searches the largest
  `max_pos` that fits the linear cache size, rounds down to a 1024-position boundary and keeps the
  `kCapacityMinPos` floor; the note now says "context reduced to N (asked M)". The old ladder only
  halved, so a 5% overshoot cost 50% of the context — on turbo that is 131072 vs ~173k at the same
  free bytes. Gate: `model_qwen35moe_capacity` ok, new `exact_fit_case` (free_span[0]=12000 MiB gives
  a fit strictly between half and full context, `%1024==0`, one more boundary fails). No GPU held.
  The 262144 serve boot is blocked on the checkpoint: the only Inkling snapshot either host has is
  `/DATA/llm/ingine/Inkling-2-Mini` on supra, which is `Inkling2LoopForConditionalGeneration`
  (`model.llm.attn_res.*`, 19.5 GB) — the inkling pack's model, not qwen35moe's
  (`model.language_model.layers.*`, 22.514 GB text payload). No qwen35moe checkpoint exists on turbo
  or supra. Both supra cards also carry 8.2 GB of one foreign `llama-server` (pid 395188).
  supra tree `/home/tisaak/work/ob-mtpres` is built (HEAD + Fix 1/2 + ladder) and ready for the boot.
- 2026-12-05: `qwen35moe` **Fix 2 of T-20261204-09 landed — the arena no longer reserves the MTP block when
  serving does not upload it.** `plan_placement` walked `LAYERS + MTP_LAYERS` unconditionally, while
  `upload_tensor_parallel` skips `lp.layer == LAYERS` when `include_mtp=false` (serving, `generator.cpp:214`);
  `cudaMalloc(span.bytes)` therefore took the full span on card 0 for bytes never written — 1,646 MiB on the
  real checkpoint, on top of the drafter's own ~1.69 GB load. `plan_placement` now takes `include_mtp`
  (default true) and drops the layer's tensors in both passes; the layer entry stays in `plan.layers` but empty,
  so the span cursor never advances over it. The MTP glue (`layer < 0`, `mtp.fc.*`) stays in the model area:
  it is 16 MiB and outside this fix.
  Gate: `model_qwen35moe_placement` ok — new case (e) pins span 1 unchanged, span 0 down by the layer's bytes
  (fixture: 1,041 MiB saved, arenas 3251/2194 → 2211/2195), MTP entry empty, arena rebuild exact;
  `model_qwen35moe_upload` ok (real-model arm skips without `QWEN35MOE_SNAPSHOT`). No GPU held, no serve boot
  yet — the turbo 262144 boot is the remaining check.
- 2026-12-05: `nemotron_h` **trunk numerically correct on the real checkpoint — the spec/parity gate is
  cleared.** Two bugs, both found with an HF NumPy fp32 reference that re-feeds *our own* dumped residual
  into reference layer l+1 so a single-layer error cannot hide behind accumulation:
  1. **MoE used expert 0's F32 `weight_scale_2` for all 128 routed experts.** They differ per expert by up
     to ~2x (l=1: 6.36e-5 .. 1.43e-4), so every routed expert was mis-scaled; a least-squares fit of the
     engine branch against per-expert reference contributions recovered the exact per-expert scale ratios.
     Now read per expert at load (`decoder.h` vectors -> `MoeStepArgs.expert_{up,down}_scale`).
  2. **Expert block-scale stride was off by 4 bytes per expert.** `placement.cpp` interleaved each expert's
     `weight_scale_2` (4 B) with its e4m3 block scales, so `moe_step`'s `e*rows*cols/16` stride read the
     wrong block scales for every expert after 0. Placement now emits all block scales of a key, then all
     F32 scalars.
  Same batch: attention has **no rotary embedding and no q/k norm** — HF `NemotronHAttention.forward` and
  llama.cpp `build_attention_layer` both project q/k/v and attend with no rope node, no `q_norm`/`k_norm`
  tensor in the checkpoint — engine's `rope_norm`/`RopeNormArgs`/`theta` removed; mamba conv output passes
  through **SiLU before the x/B/C split**; `routed_scaling_factor` multiplies the **routed** sum, shared
  expert adds raw.
  Evidence (1 token, `The`, pos 0, engine vs HF ref, `/tmp/nhdump2`): MoE l=1 and l=3 **maxdiff 0.000000**;
  mamba l=2 0.0079, l=4 4.6e-5 (the zero-diff MoE rows prove the dequant/norm/residual path is exact).
  The residual mamba delta is the `dt` floor: `mamba.cu` clamps at 1e-3 and HF reproduces it exactly
  (`torch.clamp(dt, time_step_min)`, `time_step_min=0.001`; this config has **no** `time_step_limit`), so
  the engine matches the reference slow path; dropping the floor moves the diff to 0.0159.
  Coherence: `oblinfer --engine --second-gpu 1 --max-ctx 512` returns a correct reasoning trace with the
  right answer for "The capital of France is" (was token salad before).
  Gates: `kernels_nemotron_h_{mamba,moe,attn}` PASS, `model_nemotron_h_spec_round` ok (kernel tests only
  pass with free VRAM — an OOM from a foreign model reads as a silent all-zero router, so they need the
  `8935/unload` + used<4 GB wait, not just the flock).
  **Not measured yet**: pp/tg parity rows and spec acceptance on the fixed trunk — the cards were taken by
  `ingine` qwen35moe :18005 + llama-swap Qwen3.8-27B mid-run (03:44) and the real-checkpoint model tests
  OOM'd. Next: `parity.sh` light 1024 spec 0/1 on two idle cards.

- 2026-12-04: `qwen38` **real-model quality gate LANDED + MTP-FP8 boot bug FIXED + embed-FP8 arm
  built** (agent vision-impl, D-20261204-04 L1/L2/L3, commit 965ca65). `model_qwen38_prefill_quality`
  ports inkling's `test_prefill_quality` metrics (PPL/KL/top1/top5, NLL per checkpoint) onto q38's
  production path: 16 independent prefill checkpoints (512..8192) + 262k-style prefill + 256
  teacher-forced steps, full-vocab logits read from the live batch row (default decode routes
  `step()` through `step_batch(n=1)` — `step_logits` is stale there; found by the harness's own
  argmax-vs-next self-verify). Harness finding: **self-generated ids corpora are insensitive**
  (nll~0 everywhere — the session corpus passed everything trivially); the gate runs prose through
  the snapshot tokenizer (`QWEN38_QUAL_TEXT`). Zero-delta proof on supra vs the saved golden:
  **KL 0.0000, top1 100%, top5 100%** both sections, deterministic.
  **BUG (first real use of the flag):** `QWEN38_MTP_FP8=1` could never boot — the uploader's
  conversion ran only for Input-split planes (fc/o/down) while q/k/v/gate/up are Output-split, so
  the decoder died on "weight without its FP8 scale". Moved to an axis-agnostic dispatch (the
  span-d source formula `stage + r*row_bytes + d*width` is identical for both axes).
  **L2:** `QWEN38_EMBED_FP8=1` — replicated embed table re-encoded to packed e4m3 + per-tensor
  scale, dequantizing gather kernels, all 8 lookup sites behind `Decoder::embed_row/_dev/_rows`
  wrappers. Builds clean (serve + every q38 test target), host gates 3/3.
  **Capacity corrections (measured, in D-20261204-04):** both arms keep the BF16-sized slot (the
  documented MTP technical debt) — arenas stay 11226+11226 MiB, so the "+1.0/+0.19 GiB/card" was
  wrong; the VRAM win needs a placement slot-shrink, and composes with T-20261204-10 step 1
  (vocab-split embed, agent qwen38-ctx-step01, live claim on the same files in its own tree).
  **Battery MEASURED on supra 2026-12-05** (seat-aware waiter, per-run `supra-gpu.lock`, logs
  `/tmp/q38qual-supra-{default,mtpfp8,embedfp8}.log`, golden `~/keep/q38-quality/ref-default-prose-off0.bin`):
  default **PASS** (KL 0.0000, top1/top5 100% both sections — the wrapper refactor is bit-exact);
  `QWEN38_MTP_FP8=1` **PASS** — all eight matrices now convert (relmaxdev 0.030-0.036, scale
  6.1e-4..2.7e-3) and the drafter boots, PPL 3.6674 -> 3.6674, mean_KL 0.0000e+00, top1 100%;
  `QWEN38_EMBED_FP8=1` **FAIL by the envelope, and that is the honest result**: prefill checkpoints
  PPL 3.6674 -> 3.8015 (+3.657% > 1.5%), mean_KL 1.54e-02, max_KL 1.15e-01, top1 still 100%, and
  post-prefill decode actually *improves* (-0.292%, top1 96.9%) — the embedding is the one plane
  where a 3.5% relative error is visible at depth 0 but washes out once the trunk runs.
  **Rulings: L3 stays opt-in** (quality-clean, capacity-neutral until the placement shrink, speed
  payoff still unmeasured), **L2 stays opt-in and is NOT a default candidate** in its current form
  (fails the gate; it only becomes interesting after a slot-shrink or the vocab split). The q38 ctest
  battery + `spec_depth` MTP-FP8 A/B remain queued on seats.

- 2026-12-04: `qwen38` **`QWEN38_CHUNK_MODE` DEFAULT FLIPPED TO FAST — the 13% pp gap is reversed, not
  just closed** (agent qwen38-pp-and-ctx, D-20261204-06 supersedes D-20261130-01; Isaak: "close the
  13% pp gap"). `chunk.cu` fallback `return 1` → `return 4`; `F16`/`MMA` are now explicit opt-outs.
  Supra, head, real corpora, GDN split on, logs `/home/tisaak/qwen38-par/pp-fast/`:
  **pp 1,535 → 2,139 tok/s @117k (1.39×), 1,682 → 2,431 @60k, 1,862 → 2,926 @2k** — vs llama.cpp's
  1,760 bar that is **+21.5%**, so R-20261204-01 F11's deficit is gone. **spec tg @117k 60.57 → 77.49
  (+27.9%)**, E 2.20 → 2.75: F16's tally is `a3=0/29` (third drafted token *never* accepted at depth)
  vs FAST's `a3=9/23` — the drafter's planes are filled by the same prefill GEMMs, so F16 prefill was
  producing a cache the BF16 drafter could not predict past two tokens. Greedy decode unchanged
  (51.67/51.66, 61.28/61.28, 75.15/75.13), as expected for a prefill-only flag. **FAST is the more
  self-consistent arm**: at 2k gen=512 F16's spec diverges from its own greedy at index 209, FAST does
  not diverge. Greedy ids bitwise-identical between modes at 2k (`e91d700c090ad803`), re-roll at ≥60k
  (mid `bfc61d62dfe3f38c`→`d8353bf9b4341940`, ses `1b950e93a46cbbf2`→`4504c839c6d008c2`); FAST min
  top1−top2 margin @117k = 0.1038, inside the D-20261203-01 tie envelope. Deep anchors re-anchored in
  handover §5; **tail not re-run under FAST**.
  **Not fully gated — condition, not hidden:** `model_qwen38_load` and `model_qwen38_chunk_audit` were
  not re-run under FAST-as-default (owner's `ingine-serve` held both cards); `placement` and the
  `kernels_*` units are mode-independent and green. qwen38 still has **no real-model PPL/KL
  instrument** — T-20261204-04 re-scoped to porting `prefill_quality` and checking the static
  activation scales (`kFp8ActInvScale=4.0f`, `kFp4ActInvScale=1.0f`). Rollback: `QWEN38_CHUNK_MODE=F16`.

- 2026-12-04: `qwen38` **max ctx measured — 262,144 fits for decode; serving is ~100 MiB short**
  (same agent, `BUILD.md` §"Maximum context on 2×16GB", logs `/home/tisaak/qwen38-par/ctx-max/`).
  Ladder all rc=0: 131,072 → 49.9 tok/s · 163,840 → 46.1 · 196,608 → 42.8 · 229,376 → 39.9 ·
  245,760 → 38.6 · 255,000 → 38.0 · **262,136 → 37.4**. Per-card budget at 262,144: weights 11,226 +
  KV 3,328 (13,312 B/pos/card = K q8_0 8,704 + V q4_0 4,608, ×16 full layers) + Acts ~77 + ChunkActs
  ~262 + `kv_f16` 512 + CUDA ctx ~800 = **~16,205 of 16,303 MiB**. `kv_f16` is OOM-safe and
  `chunk.cu:479` then **silently drops `prefill_flash_v2` for v1 MMA** — a tight boot costs pp without
  reporting it. Traps: `--max-ctx` defaults to **65536** (`apps/serve/main.cpp:69`) so the generator's
  262144 fallback never fires; and the flock reads *free* while the owner's `ingine-serve` holds
  14.7 GB, so check free VRAM, not just the lock. Biggest lever: **`embed_tokens` is 2.543 GB
  REPLICATED = 1,242 MiB/card** (7.6% of a card for a BF16 lookup table, while `lm_head` is already
  NVFP4 *and* vocab-split) → vocab-split or FP8 buys **−621 MiB/card**, turning ~100 MiB of margin
  into ~720 and keeping v2 alive at 262k without touching K precision. K q8_0→q4_0 saves 1,024 MiB but
  is last resort per W-20261204-01 (K feeds the softmax score). End-to-end serve at 262k **not yet
  confirmed**; probe staged at `/home/tisaak/qwen38-par/serve-ctx-test.sh`.

- 2026-12-04: `qwen38` **reasoning verified ON + preserved by default, one serving defect fixed.**
  From the real `DaisyRose-27B-NVFP4/chat_template.jinja`: `enable_thinking` undefined counts as true,
  `reasoning_effort|default('xhigh')` makes **xhigh the default**, the generation prompt opens
  `<think>`, and `preserve_thinking` undefined keeps prior turns' reasoning. `openai.cpp:222` defaults
  `enable_thinking = true`; `chat.cpp:363-369` derives plain-mode stop ids from the tokenizer
  (`<|fim_suffix|>`, `<|fim_middle|>`) not `generation_config.json`'s `[248046, 248044]` — so the old
  eos-mismatch suspicion was a dead end. **Fixed:** the template accepts only `xhigh|medium|low` and
  `raise_exception`s otherwise, while `EFFORT_LEVELS` (`chat.h:46`) advertises
  `none|minimal|low|medium|high|xhigh|max` plus [0, 0.99] — so `"high"`, `"none"`, `0.5` and the
  `minimal` that the README's own OMP effort map sends all passed C++ validation then blew up inside
  Jinja. Added `clamp_effort()` in `native/src/text/chat.cpp`, plain-mode only so inkling keeps the
  full vocabulary: none/minimal/low→low, medium→medium, high/xhigh/max→xhigh, numbers banded likewise.

- 2026-12-04: **Wave-3 execute-plan P-20261204-02 — six levers measured, zero quality-blind flips, one
  default win (determinism).** Landed: PR-1 tile-rows opt-in (+0.21% vs +2% bar) · PR-2 BR ladder opt-in
  (+5.54% pp @250k 70-SM *despite* ptxas-forced spills — N6 fuel) · PR-3 FP8 hop-return opt-in (speed
  +3.4–8.9%, quality gate failed top-1 on BOTH rigs; rig-control showed the metric's own resolution is
  ~1%) · PR-4 two-kernel KS key-split opt-in (**+13.34% plain / +18.75% served @250k 70-SM**, +4.6% on
  36-SM; served 8k/32k −1–3% unattributable while RC1.5 open) · PR-5 adaptive lookup opt-in-only (the
  design's +21% @250k premise MEASURED −28.6/−29.3% — corpus artifact killed it) · det FIX default ON
  (deterministic GEMM algo choice turned out +1.9% FASTER @32k; `model_determinism` canary in default
  ctest) · gate hygiene PR (first-ever spec_forced receipts; ep_spec made trustworthy via seed-pin
  `15a89f8`) · det2/3 investigation closed rigorous-negative (7 mechanism classes eliminated; RC1.5
  awaits a ≥24 GB window: split=128 no-hop test, then racecheck). Reviews: 0 bugs across PR-1..4.
  Sweep receipts: R-20261204-05 (`reviews/20261204_inkling-wave3-sweep-rows.md`), rulings
  D-20261204-05. Open: PR-6 go/no-go (owner), KS depth-gated auto-rule (owner), RC1.5 (window),
  ep_spec-3/16 engine signal, N6 o-accumulator restructure.

- 2026-12-04: `qwen35moe` **nsys decode attribution + placement accounting + K8V4 rung** (agent
  qwen35moe-ctx-fit, R-20261204-02 §0e/§0f/§0g).
  **(1) nsys per-kernel attribution** (`--cuda-graph-trace=node` works with the dual-card graphs ON on
  CUDA 13.3.73 — the inkling "breaks graph upload" note did not reproduce): 3.926 ms/token/card of kernel
  time against a 4.070 ms wall = **96.5% GPU-busy**, so there is no launch gap left. Buckets: MoE **1.133 ms
  (28.9%) at 318 GB/s**, dense projections 0.917 (23.4%) at **698 GB/s = 78% of the 896 spec**, ring 0.739
  (18.8%) at 9.07 µs/round with an 8.06 µs floor, GDN 0.497 (12.7%) at **305 GB/s**, attention 0.437 (11.1%),
  head/misc 0.204. **Every remaining small elementwise kernel totals 0.141 ms = 3.6%, so the fusion direction
  is exhausted** — the §0c estimate of ~1.5 ms of dispatch overhead was wrong by >10×. Graphs themselves are
  worth **15.7%** (eager arm 5.22 vs 4.51 ms). Re-ranked from measurement: `meg_shared_gate_up_kernel` 0.216 ms
  at **109 GB/s from 65 blocks** (+4.2%), `router_select_kernel` 0.089 ms to pick top-8 of 256 (+2.2%),
  `gdn_step_16_kernel` 0.394 ms at 305 GB/s from 64 blocks × 32 threads (+5.4%, but shared code).
  **(2) Placement accounting** — new `QWEN35MOE_PLAN_ACCOUNT=1` prints file-vs-placed bytes per class.
  Text payload 22.514 GB, placed **25.264 GB** = 12,059 MiB/card, excess **2.749 GB**, decomposed with no
  residual: **MTP drafter experts BF16 + replicated 1.611 GB (806 MiB/card)**, **embedding BF16 + replicated
  1.017 GB (508 MiB/card)**, norms/routers/F32 scalars 0.116 GB. Exact: the routed-expert excess equals the
  file's BF16 routed-expert bytes to the byte, and those are
  `mtp.layers.0.mlp.experts.{gate_up_proj (256,1024,2048), down_proj (256,2048,512)}`; tensor counts close it
  (122,880 trunk + 2 MTP = 122,882; `repl=61442` = 61,440 F32 scalars + those 2). The trunk's same-shaped
  experts are NVFP4 and split correctly; `lm_head` is vocab-split at ratio 1.000 while the embedding is 2.000.
  **This answers "why not 262144 on turbo": it is not physics.** Turbo's binding card has ~12,726 MiB usable
  and needs 13,291 even at K4V4 → **hard fail at 262144 on every rung today**; removing both replications
  makes **Q8V8 fit at 12,617 of 12,726**. → `todo/20261204_qwen35moe-placement-dedup.md` (T-20261204-09).
  Also found: `read_bytes` in the placement log is NOT a file total (it accumulates only in the
  `SplitAxis::Input` gather branch, `uploader.cpp:336`), which is why it read 6.40 GB against 25.26 placed;
  `kCapacityWorkspaceBytes` reserves 512 MiB/card against ~324 MiB actually used; the EP ladder only halves
  (a 5% overshoot costs 50% of context); and `upload_tensor_parallel` has **no context ladder at all** — it
  degrades KV then fails, telling the operator to lower `--max-ctx` by hand.
  **(3) K8V4 rung shipped** in the megatron preflight (`uploader.cpp`): it degraded `Q8_0/Q8_0 → Q4_0/Q4_0 →
  fail` with no intermediate step, while `capacity.cpp:104` has had the right ladder all along ("keys carry
  the score, values only carry the sum") and the operator already ruled K8V4 for llama.cpp on this
  checkpoint. Now `Q8V8 → K8V4 → K4V4 → fail`, saving **320 MiB/card at 262144** at strictly better quality
  than the rung it precedes. **Verified by forcing the failure with `QWEN35MOE_RESERVE_MIB`** — all four bands
  hit their predicted boundaries (Q8V8 ≤1754, **K8V4 1755-2074 observed at 1800/1900**, K4V4 2075-2394
  observed at 2100, fail >2394 observed at 2500/3200), with `need = 12059 + 512 + cache + reserve` against
  the reported 15685 MiB free reconciling exactly. Guarded by `!explicit_kv`, so an operator-pinned cache is
  untouched, and supra at zero reserve still reports `trunk K=q8_0 V=q8_0`.
  Method note: the first K8V4 probe used reserve 2100 and landed 26 MiB past the window, reading as "the rung
  does not fire". The window is only as wide as the saving itself, so its boundaries have to be computed.

- 2026-12-04: `qwen35moe` **decode fusion wave 1 LANDED, bitwise-clean, +1.1% tg** (agent qwen35moe-fusion,
  R-20261204-02 §0c lever 1 → §0d; 2 subagents on `turbo/breek/qwen3.8-flash`, parent integrated/reviewed/measured).
  Two ADDITIVE kernel changes, no existing launcher or signature touched:
  (1) **`fp8_gemv_group`** (`kernels/batch/batch_gemv.{cu,h}`) — up to 4 FP8 projections sharing one activation
  in a single launch; the row arithmetic was factored into `fp8_gemv_block_rows` and BOTH the existing
  `fp8_gemv_batch_kernel` and the group kernel call it, so there is no second copy to drift. Entry-relative
  `row0`, per-block alignment instantiation from that block's own `w`. Verified by PTX diff: all 52
  pre-existing entries have identical ordered instruction sequences vs HEAD, 0 spills.
  (2) **`qk_norm_rope_gated`** (`kernels/attn/rope_norm.{cu,h}`) — `split_q_gate` folded into the norm+rope;
  the gate half is a pure pass-through (no sigmoid; `output_gate` stays separate). Duplicates the existing
  reduction verbatim (same `warp_sum` butterfly, same thread-0 serial combine, same post-`__syncthreads`
  read-back for the rotary); `is_q` is block-uniform so the sync order is unchanged.
  Wiring in `meg_enqueue_card` only: attention layers 5 launches → 2, GDN layers 2 → 1 = **60 of 624 removed
  per card per token**, with a per-entry fallback to `tp_gemv_local` for any shape the group cannot serve.
  **Measured** (supra, `FAKE_DEPTH`, `GEN=512`, 3 repeats/arm, per-run flock): @32k **242.81 → 245.61 tok/s
  (+1.15%)**, @258k **165.97 → 167.30 (+0.80%)**, spread ≤0.3%. **Bitwise**: `model_qwen35moe_decoder`
  `ALL PASS` + `PASS determinism`, ids `1879 314 3377 13 271 71093 3237 198` identical to the anchor.
  Gates: `kernels_qwen35moe_gemv_group` ALL PASS (140), `kernels_qwen35moe_rope_gated` ALL PASS (101),
  `kernels_qwen35moe_rope_norm` ALL PASS.
  **Three derived predictions falsified by measurement this session** (→ L-20261204-06): trunk MMA attention
  predicted +17-22% measured **−4.6%**; per-node dispatch assumed 1.5-2 µs measured **0.9 µs** (so total
  dispatch is ~0.56 ms, not 1.0-1.5 ms — further fusion has a low ceiling); MoE grids assumed
  occupancy-starved are 256/512 blocks and fine. **Recommendation: nsys-profile the decode graph before
  ranking anything else in the 2.25 ms bucket** (`ncu` is permission-blocked on both hosts).
  **Bug fixed en route (not mine, landed in `8850f5a`)**: `meg_graph_run` + `meg_batch_graph_run` patched raw
  `pos` into every position-bearing node, ignoring `node.is_rope`, so the multimodal rope shift was dropped on
  every replay under the shipped tp-megatron default. Text-only unaffected (`rope_delta_ == 0`). `patch_positions`
  (`decode_graph.cu:265`) and the EP callers (`decoder.cu:6929`, `:6391`) already did it right.
  **Pre-existing red gate found, filed not fixed**: `kernels_qwen35moe_batch` 211 FAIL at HEAD (all
  `batch_attention n=2..8` vs FP64), 0 FAIL with `QWEN35MOE_BATCH_ATTN_FFMA=1`; green on 2026-12-02, so it
  landed with `43583af` — the tensor-core verify default exceeds an FFMA-era oracle bound. Identical counts
  with and without the fusion. → `todo/20261204_qwen35moe-batch-attn-mma-oracle-red.md` (T-20261204-08;
  renumbered off -07, which `todo/20261204_gdn-split-eager-step-bitwise-gate.md` claimed first and already
  has an inbound PROGRESS reference).
  Process note: a partial `rsync -a` of only `native/src/arch/qwen35moe/` into a `git archive` tree left
  stale objects (mtime-preserving rsync + an existing build dir), producing a bogus `upload_text_model` link
  error and the 211 FAILs appearing attributable to the fusion. `rm -rf build` + a full-tree mirror fixed it;
  attribution was settled by building pristine HEAD in a second tree, not by reasoning. L-20261203-03 again.

- 2026-12-04: `qwen38` **`QWEN38_GDN_SPLIT` DEFAULT FLIP LANDED, gated, and the honest 117k rows
  re-measured on head** (agent qwen38-gdn-split-flip, D-20261204-03 supersedes D-20261203-02,
  commit `aecc7a3391` + ledger follow-ups). Isaak ruled the flip; that is D-20261203-02's own reopen
  trigger. One-line change in `model/placement.h` (`return e && e[0]=='1'` → `return !(e && e[0]=='0')`,
  house opt-out convention), still one reader shared by uploader and decoder.
  Built from a clean `git archive HEAD` at `supra:/home/tisaak/work/ob-gdnsplit` (`ARCH_PACK=qwen38`,
  provenance verified, 11.3 s, rc=0). Logs `/home/tisaak/qwen38-par/gdnsplit-flip/`.
  **Gates**: `model_qwen38_placement` PASS in BOTH configs · `kernels_qwen38_gdn_chunk_bits` ALL PASS ·
  `model_qwen38_load` PASS with the split arm active, spans 11226 MiB equal, memfree 4146 MiB/span,
  greedy ids anchor **exact** (`2739 1822 363 313 198 262 737 307 514 198 262 8611 53029 2031 77 8`) ·
  `model_qwen38_spec_depth` ALL PASS at all four windows, spec == greedy, `first diverge: -1` ·
  `model_qwen38_chunk_audit` rc=0, `seeds batch=70243 chunk=70243 MATCH`.
  **THE FLIP FIXES A LIVE CORRECTNESS BUG, and D-20261203-02's premise measured backwards.** Running
  spec_depth on BOTH configs of the same build: greedy is bitwise-identical across configs at all four
  windows, but at ses-117k the **unsplit** config — the one that shipped until this commit — diverges
  (`greedy=1b950e93a46cbbf2`, `spec=5101adfe7ff3259`, `first diverge: 5`, reproduced twice) while the
  split config is clean. `diverge@5` is the same `w-ses4` signature L-20261202 recorded and `3293a42`
  was believed to have fixed: it was fixed for the split config, which is what every Wave 1-3 gate row
  ran under, and the shipped default kept carrying it. So there were no re-rolled ties to accept — the
  trade this flip was priced against does not exist on head.
  **Honest 117k rows, real 116,984-id session, chain 4, gen 64, shipped defaults** (`spec_depth`
  prefills the whole session, so pp is real-corpus too, no fake depth): **pp 1,531 tok/s** (76.4 s,
  vs 1,163 split-off = **+31.6%** — far above the old battery's +13.1%, which was a different chunk
  width/build), **greedy tg 51.65**, **spec tg 62.73 at E=2.20**, rounds/token 256. At 60k: pp
  **1,677** (vs 1,246 = +34.6%). vs the llama.cpp bar (pp 1,760 / tg 49.90 spec-on): **pp −13.0%**,
  greedy **+3.5%**, spec **+25.7%**. The old default's greedy was **49.27 — below the bar**, exactly
  as Finding 11 predicted; the flip puts it above. **pp is still 13% behind purely because
  `QWEN38_CHUNK_MODE` defaults to F16**: 1,531 × the measured ~1.30 FAST/F16 ratio ≈ 1,990 would
  clear 1,760, so T-20261204-04 (the missing PPL/KL harness) is now the only large pp lever left.
  Acceptance falls with depth (E 3.67 @2k → 3.14 @2.1k → 2.87 @60k →
  2.20 @117k). Fake-depth bench on the same build: 8k **72.6** vs 67.9 split-off (+6.9%), 117k
  **51.7** vs 49.3 (+4.9%), rounds/token **256 vs 352** exactly matching `decoder.h:441-444`; head
  reproduces the pre-rebrand `ob-38` A/B within 0.1% on all four arms. Roofline: greedy is at **96% of
  the DRAM roofline @8k** and 77% @117k, so the remaining depth prize is ≤1.3× and no config knob
  reaches it.
  **Anchors re-anchored** in `plans/20261203_qwen38-architecture-handover.md` §5: mid greedy
  `af5b3b64f791e945` was STALE → `bfc61d62dfe3f38c`; ses `1b950e93a46cbbf2` added; k2 and tail
  unchanged. Gate 5's "rounds/token (default 384, split 288)" corrected to 352/256.
  **Pre-existing red gate found, NOT caused by the flip and NOT fixed**: `kernels_qwen38_gdn_split` is
  40 PASS / 4 FAIL (`eager step out/state card 0/1 bitwise`), identically with `QWEN38_GDN_SPLIT=0`,
  deterministically over three runs. Root cause: the test asserts bitwise equality between
  `gdn_step_kernel<48><<<48,kBlock>>>` and the Wave-1 `gdn_step_24_kernel<<<dim3(24,4),32>>>`
  (`src/kernels/gdn/gdn.cu:190-194`) — two kernels, two reduction orders, so the assertion became
  unsatisfiable when the high-occupancy variant landed. The FP64-oracle checks pass at rel 2.5e-06 and
  the `steps`/`chunk` bitwise checks (one templated kernel across widths) still pass. Filed as
  **T-20261204-07**; `src/kernels/gdn/` is shared with other packs, so the fix is a policy call.

- 2026-12-04: `qwen35moe` **pp/tg headroom investigated and MEASURED; own headline lever falsified**
  (agent qwen35moe-headroom-docs, R-20261204-02, no engine code). Read-only fan-out (5 scouts, 3 of which
  returned load-bearing errors that were re-derived and corrected) plus two ablation sweeps on a clean
  `git archive HEAD` tree at `supra:/home/tisaak/work/ob-headroom` (`ARCH_PACK=qwen35moe`, `FAKE_DEPTH`
  harness, logs `~/keep/headroom-attn-mma/` + `~/keep/headroom-attrib/`):
  **Decode budget attributed for the first time** — @258k (6.33 ms/tok): attention **2.37** / dense+GDN+dispatch
  **2.52** / MoE **1.08** / wire **0.36**. @32k (4.39 ms): dense+GDN+dispatch **2.25 (51%)** / MoE **1.17** /
  attn 0.54 / wire 0.43. `TP_NOCOLL+SKIP_ATTN` gives the same 3.23/3.26 ms at both depths — the depth-flat
  floor, measured twice independently. Attention runs at **657 GB/s = 73% of the 896 spec**.
  **Four levers KILLED by measurement**: (1) trunk MMA decode attention — predicted +17-22%, measured
  **−4.6%**; `MMA@64 ≡ FFMA@64` to 0.04%, because at n=1 a KV-head-split card holds only 8 query heads and the
  m16 A-fragment is half-empty, and the bottleneck is the KV read/dequant, not the dot product. (2) Raising
  the column count above the shipped 35 — 48 → **−13.4%**; `sm_count_/(split_plan?2:4)` is already optimal, and
  the verify path's `min(kMaxSplits, sm_count)`=64 is right for *verify* (NT=2 packs n rows/block), not a rule
  the n=1 path missed. **Same failure as qwen38's L-20261204-05, found independently the same day** →
  L-20261204-06. (3) Q4_0 trunk KV as a speed lever — **+1.1% for half the bytes** (327 GB/s; the nibble unpack
  costs 10 ALU ops/byte vs Q8_0's 3, so rate and bytes cancel). (4) Wire-round reduction — 80 rounds cost
  **0.36-0.43 ms = ~5 µs/round** in-graph, not the 22.3 µs qwen38's standalone `bench_exchange` reports; 80 is
  the Megatron minimum and the term is 6-10% of the step.
  **C3 resolved**: no post-default-flip tg regression — clean HEAD is 165.20 @258k / 242.06 @32k, within 2-3% of
  wave 3's 168.7 / 249.1; the 140.53 / 192.14 family is a different harness. **Noise floor ±5%** on single
  GEN=128 runs (base @32k measured 4.13 and 4.39).
  **Three survivors ranked** (§0c): (1) fuse the dense/GDN/dispatch chain — biggest bucket, depth-flat, and the
  only one with **no numerics cost**; (2) **NVFP4 KV via inkling's existing hardware `cvt.rn.f16x2.e2m1x2`**
  (`inkling/kernels/moe/moe.cu:172-175`, `prefill/common.cuh:77-83`, `wgemm.cu:236,298-300`) — the only lever
  that cuts attention bytes *without* adding ALU, which is exactly what Q4_0 failed to do; needs `KvType`'s
  fourth member plus a `row8_f16` branch and a quality gate; (3) MoE decode GEMV at ~308 GB/s (40% of
  achievable), lfm3's `qonce` is the template.
  **C1 ruled** (D-20261204-02, Isaak record-and-tolerance): `PREFILL_FP8MMA`/`FP4` are default-ON in code
  (`decoder.cu:4235,4241`) against P5a's recorded "ship default-OFF" verdict with **no `decisions/` entry
  authorizing the flip**; they stay ON, the chunk-vs-token contract becomes a stated tolerance like FP4's
  (`test_qwen35moe_bench.cpp:358`), backed by one multi-slice quality gate (T-20261204-06). Re-banking the ids
  anchors rejected as a self-consistent oracle (L-20261126).
  **Also found, not mine to fix**: `ob-lay/native/build`'s cache says `ARCH_PACK=inkling` while a
  `model_qwen35moe_bench` sits in its `tests/model/` — an **orphan binary**, 16 min older than its own
  `decoder.cu`; only one pack builds at a time (`native/CMakeLists.txt:81-85`), so measuring from it would have
  produced an unattributable verdict (L-20261203-03). `ob-lay` also carries a dead `movmatrix_trans` in
  `attn_mma.cuh` that exists in no git tree — defined, never called, harmless.
  pp remains **unranked and says so**: the only stage profile on record is ep/256-row/turbo and predates
  tp-megatron + FP4 + FP8MMA + v2 + chunk-512, and the trunk chunk path has no per-stage timing (the MTP
  drafter does — `mtp.cu:1321-1325`). Porting that instrumentation is the prerequisite, not a kernel.

- 2026-12-04: **vision LANDED for all three packs** (agent vision-impl, plan `plans/20261204_vision-support.md`,
  phases 0+2 `40da3e1`, phase 3 `ab11339`, this commit). Shared `oblinfer_qwen3vl_vision` tower (27L Qwen3.5 ViT,
  out 2048/5120 from `merger.linear_fc2`) + `ImageSpec`/smart-resize/bicubic serving layer + 3-D MRoPE prefill and
  scalar `rope_delta` decode/graphs/MTP in `qwen35moe` and `qwen38`; `inkling` tower moved to GPU1 with pinned-host
  row bounce and `runtime-manifest.json` flipped `no_vision: false`.
  VRAM-vs-system-RAM ruling (operator question, then re-ruled same day): **tower in host RAM (plain
  malloc block, NOT pinned) by default, KV never degrades for it ("NEVER K4V4")** — superseding the
  reserve/Q4_0 design the first gates shipped with. Weights load straight into one malloc block (zero device bytes at boot; the
  tower itself is built lazily on the first request with images); each vision request borrows a device
  arena from a dedicated cudaMemPool (threshold 0, synchronous trim before the prefill), uploads
  ~0.9 GB (~90-140 ms pageable), encodes, and hands it back. Two driver facts measured and recorded
  (D-20261204-04): cudaHostAlloc reserves device memory for the mapping on EVERY visible GPU (~324 MB
  for 852 MiB — broke even text capture at 262k), and a legacy malloc/free cycle that big before the
  first capture poisons the graph pool's VA (fixed by the dedicated pool + synchronous release).
  Consequence (superseded same day by the Lt-free build below): an interim design capped q35moe image
  input at 131072; the final design removed the cap. Final state at 262k/Q8_0: the true blocker was
  cuBLASLt's per-process context init (~146 MiB on card0, which runs zero Lt code), NOT the graph
  pool (~139/388 MiB). `vision/qwen3vl/gemm.cu` is now a hand-written bf16 mma.sync tile GEMM
  (64x64x32, fp32 chain; torch-golden stage errors identical to Lt to 3 sig figs on every fixture and
  checkpoint); the boot warmup (`warmup_paths()`: chunk scratch, MTP fill, MRoPE/inject path, decode +
  verify graphs n=2/4/8 at rope_delta≠0, reset) makes request order irrelevant and kills the 2.2 s
  first-request cliff; score_bytes_ is re-priced at arena-borrow time and capped 96 MiB (a 2916-token
  image's 739 MiB workspace did not fit beside the arena at the old cap). kVisionMaxCtx removed —
  vision is served at every context. One tracked tolerance event (D-20261203-01 class): the 32k test
  binary's OCR near-tie re-rolled "inkling42"→"inkle42" (serve@262k reads it exactly); the test
  assertion became prefix-tolerant with the reasoning in-place.
  Gates (supra + turbo): `model_qwen35moe_vision_generate` 26/26 (spec+plain: colours, OCR, 2-image order, 2916-row
  multi-chunk, cold-contract + scaffold-bounded reuse assertions); `model_qwen38_vision_generate` ALL PASS incl.
  cross-turn **reuse with the image inside the reused prefix (0 re-encode)**; serve `vision_smoke.py` 19/19 on both
  Qwen packs and on inkling **at 262k with `--long 200000`** (image after 199k text answered correctly); text
  regressions `step_batch`/`mtp_accept` PASS (supra) and `spec_depth` streamhash `ac24b41eacc5a6b3` exact.
  Cross-pack template finding: Qwen3.6-35B renders completed assistant turns WITHOUT the `enable_thinking=false`
  scaffold (reuse across turns cold by construction — transformers does the same), DaisyRose renders it on EVERY
  turn (reuse works); the gates assert each pack's honest contract. Bugs the gates caught and their fixes are
  recorded in the plan §10 (host-pointer pos arrays read on device; pinned cursor element-vs-byte overrun; wide-fill
  pos staging).

- 2026-12-04: **full rebrand `ingine` → `oblinfer`** (follows the binary rename: `ingine-serve` became
  `oblinfer`, plus `oblinfer-bench`/`-validate`/`-hop` in 34da8d9). This sweep renames the rest: `ingine::`
  namespaces → `oblinfer::`, all library/CMake targets (`ingine_core`… → `oblinfer_core`…) including the
  vendored build glue (`oblinfer_jinja`/`_utf8proc`/`_webp`/`_stb`/`_httplib`/`_nlohmann_json`/
  `_third_party_spdlog`), every `INGINE_*` env var and `-D` cache var → `OBLINFER_*` (`OBLINFER_ARCH_PACK`,
  `OBLINFER_MODEL_DIR`, `OBLINFER_TEST_CUDA`, …), `include/ingine/` → `include/oblinfer/`, the wrapper
  `scripts/ingine` → `scripts/oblinfer` (command `ingine` → `oblinfer`, config `~/.config/oblinfer`,
  pid/log files, systemd unit `inkling-oblinfer`, NVIDIA app profile `~/.nv/.../50-oblinfer`), fngine
  attribution headers, and all live docs. Deliberately untouched: upstream repo URLs
  (`…-abliterated-ingine`), frozen test goldens (byte-paired text+ids — kept as recorded, so the text
  suite passes), `knowledge/` journals and dated plan files (history). BREAKING for deployed configs:
  old `INGINE_*` env names and `~/.config/ingine` are not read — `mv` them once per box; existing
  `native/build-*` caches need a reconfigure (stale `INGINE_*` cache entries are dropped on the first
  `cmake -B`).
  Verified: full `build-inkling` build green (all targets, RC=0); `oblinfer --help`, `oblinfer-bench
  --help`, `scripts/oblinfer help` print new names; `ctest -R '^text_'` 6/6 pass; brand audit — zero
  `ingine` tokens outside journals/URLs/frozen goldens. vision-impl + llama-log-parity: claimed paths were
  clean/committed at edit time; re-read `native/**` fresh (namespaces and target names changed under you;
  your `scheduler.cpp` bytes moved to `namespace oblinfer::engine` intact).

- 2026-12-03: `qwen38` **wave 3: wide-chunk `fill_cache_batch` + WY GDN steps 4&5 MMA LANDED** (agent qwen38-ludicrous-w3,
  plan `plans/20261203_qwen38-ludicrous.md`):
  (1) **`MtpDrafter::fill_cache_batch` (`mtp.cu`)**: replaced 1024× `n=8` GEMV + 1024 rounds + 16,384 scalar rope/store
  with wide-chunk `prefill_gemm` + `round_chunk_pair` + `qk_norm_rope_rows` + `prefill_attention_store` borrowing
  `dec.chunk_[d]` (zero extra VRAM; `QWEN38_FILL_TILE` fallback preserved). Supra 8k `[fill-time]`: **250.1 → 25.4 ms
  (9.85× faster)**, identical MTP acceptance (`E=3.51`, `e_hits=130`);
  (2) **WY GDN Steps 4 & 5 (`T*rhs` and `P*U_tilde`) on `gdn_mma_f16` (`batch_gdn.cu`)**: shrunk smem 46.9→40.4 KB,
  cut barriers 6→5/chunk. 5070 Ti `vh=24, n=512`: **468.1 (scalar) → 312.3 (W2) → 284.2 µs/layer (1.65×)**,
  `out rel_rms = 4.66e-4`; supra 8k `gdn` bucket **1,036 → 1,020.3 ms**;
  (3) **End-to-end supra 8k pp+fill**: **3.2 s → 3.0 s (2,731 tok/s w/ fill; 2,814 tok/s pure pp)**, greedy **73.03 tok/s**,
  spec k=4 **125.10 tok/s**, exact 129-token streamhash `bc1d3fb33de2282b` (`ALL PASS`, `first diverge: -1`).
  Gates: `kernels_qwen38_gdn_chunk_bits` (5/5 bitwise PASS + `--bench`), `model_qwen38_spec_depth` (ALL PASS).

- 2026-12-03: `qwen38` **ludicrous pp + tg wave 2 LANDED on supra & turbo** (agent qwen38-ludicrous-w2,
  plan `plans/20261203_qwen38-ludicrous.md`). Four verified wins:
  (1) **Tensor-Core WY Chunkwise GDN (`gdn_chunk_wy_kernel` in `batch_gdn.cu`, default ON for `n>=128`, opt-out
  `QWEN38_GDN_WY=0`)**: 32-token WY decomposition with `mma.m16n8k16.f32.f16` on `K*K^T`, `Q*K^T`, `K*S`, `Q*S`,
  and `K^T*U_dec`, plus race-free row-by-row warp-synced triangular inversion `T=(I+L)^-1`. Micro-bench on
  5070 Ti (`vh=24, n=512`): **467.1 → 312.3 µs/layer (1.50×, -33%)**, `rel_rms = 3.02e-4`, `max = 2.88e-3`.
  8k prefill `gdn` bucket on supra: **1,164 → 1,036 ms (-128 ms)**;
  (2) **4-chunk pipelined DMA BF16 AllReduce (`post_sum_bf16_dma` in `collective.cu`) + multi-block ring race fix**
  (split `arrived_pub` / `arrived_rel` counters in `ExchangeSlot` to eliminate `gridDim.x > 1` publish/release
  deadlock): 8k prefill+fill on **supra** (2× 5070 Ti) **4.8s (1,707 tok/s F16) → 3.2s (2,560 tok/s FAST+WY,
  2,777 tok/s pure pp)**; on **turbo** (2× 5060 Ti) **12.4s (661 tok/s F16) → 8.2s (999 tok/s FAST+WY, +51%)**;
  (3) **Dual-card CUDA Graphs on `step_batch` (`n=1..8`, 64+64 pos-patched nodes, default ON, opt-out
  `QWEN38_BATCH_GRAPH=0`)** + latent `Decoder::init` `cudaSetDevice(dev0_)` before `s0_` fix:
  - **supra** (2× 5070 Ti): greedy @1k **73.2 → 74.4 tok/s**, @8k **71.9 → 73.0 tok/s**, @117k **51.1 → 51.8 tok/s**;
    spec k=4 @8k **123.2–131.05 tok/s** (E=3.51–3.71, **>2.2× llama.cpp**), 129-token streamhash `bc1d3fb33de2282b`
    exact match with F16 scalar reference;
  - **turbo** (2× 5060 Ti): greedy @8k **30.4 tok/s**, spec k=4 @8k **55.2–58.9 tok/s** (E=3.67–3.88), exact
    65-token streamhash `ac24b41eacc5a6b3` match with F16 scalar reference;
  (4) **Serving stop-on-token-1 + multi-turn + thinking fixes** (`chunk.cu` final-row `lm_head`, `generator.cpp`
  `temperature==0` greedy check + `dev0` restore, `text/chat.cpp` omit undefined `reasoning_effort` in plain mode,
  `collective.cu` `arrived_pub`/`arrived_rel` deadlock fix): live 4-turn `ingine-serve` HTTP smoke on turbo 4/4
  PASS (`"Paris"`, `"France"`, thinking-ON `reasoning_content` + `"\n\n391"` at 55.2 tok/s, 128-tok at 61.8 tok/s).
  Gates: `kernels_qwen38_gdn_chunk_bits` (ALL PASS), `text_qwen38_tokenizer` (15/15), `model_qwen38_load` (ALL PASS),
  `model_qwen38_chunk_audit` (`seed 30653 MATCH`), `model_qwen38_spec_depth` (ALL PASS supra+turbo), live `ingine-serve`.
  Next top pp lever from profile: `fill_cache_batch` (250 ms/8k = 1024× `n=8` GEMVs → chunk GEMM) + WY `T*rhs`/`P*U` MMA.

- 2026-12-03: `inkling` **Next-Tier Blackwell (`sm_120a`) prefill + LoopCD LANDED & quality-gated to default ON** (agent inkling-next-tier, plan `plans/20261203_inkling-ludicrous.md`, commits `5498b8c`, `fa9cde5`, + LoopCD & default flip):
  (1) **Native `sm_120a` FP8 E4M3 dense GEMM (`wproj`/`wo`) + NVFP4 `mxf4nvf4` `m16n8k64` MoE `wgemm` + 3.55× smaller `xm` PCIe hop**:
  - **supra** (2× RTX 5070 Ti, EP64+KV-split+DSpark): 8k **7,128 pp / 290.3 tg** (3.37 tok/v); 32k **5,746 → 7,833 pp** (+36.3% over Wave 1, +78.4% over 4,390 baseline) / **184.2 tg** (1.87 tok/v, identical); 250k **4,125 → 5,045 pp** (+22.3% / +52.6% over 3,306; full 250k in 49.9s);
  - **turbo** (2× RTX 5060 Ti, GPU1+GPU0 EP64+KV-split+DSpark): 8k **2,726 → 3,621 pp** (+32.8% / +95.5% over 1,852) / **141.8 tg** (3.12 vs 3.12 tok/v);
  (2) **Real-model quality gate (`prefill_quality`, 1,024 post-prefill decode tokens across 2 slices of `ctx117k_same.txt` + 32 direct prefill checkpoints)**: `FP8_DENSE` PPL -1.05% / KL 1.86e-2 / 96.7% top-1 / 100% top-5; `NVFP4_MOE` PPL -1.28% / KL 2.31e-2 / 96.2% top-1 / 100% top-5; `BOTH` PPL **-1.01%** / KL **3.21e-2** / **96.7%** top-1 / **99.9%** top-5. Flipped **default ON** (`INGINE_PREFILL_FP8_DENSE=0`, `INGINE_PREFILL_NVFP4_MOE=0` opt-out);
  (3) **LoopCD (`--loopcd off|hidden|logits|recommended`, `--loopcd-omega`, `--loopcd-ref-pass`, `--loopcd-plausibility`)** matching `caveman-so/caveling-2-mini` in both `ingine-bench` and `ingine-serve`, dual-GPU EP+KV-split + CUDA-graph captured: `hidden --spec` **7,828 pp / 197.2 tg** @32k supra (0% pp overhead); `recommended` **6,958 pp / 114.3 tg** @32k supra. Gates: `prefill_moe`, `prefill_rows`, `prefill_attention`, `kernels_moe`, `model_loopcd` (7 FP64 kernel oracles + full-model parity), `compute-sanitizer --tool memcheck` (0 errors on T=256 default-ON + `--loopcd recommended` and `--loopcd hidden --spec`) ALL PASS.
- 2026-12-03: `qwen38` **ludicrous pp + tg wave 1 LANDED on supra & turbo** (agent qwen38-ludicrous,
  plan `plans/20261203_qwen38-ludicrous.md`, commits `a2e87fcf`, `dee24ffa`). Four verified wins:
  (1) **Pre-staged occ-2 `cp.async`+`ldmatrix` Prefill GEMMs** (`prefill_gemm.{h,cu}`): W4A16 44.8 TF/s,
  W8A16 45.0 TF/s, FP8 QMMA 85.4 TF/s, NVFP4 TC 152.4 TF/s on single 5060 Ti (~2× on 5070 Ti; 55/55 parity PASS);
  (2) **`prefill_flash_v2`** (`prefill_flash.{h,cu}`, group=6, 16-tok×1-head/warp, pre-dequant f16 KV scratch,
  `cp.async` + `ldmatrix.x4/.trans`, f32 & f16 acc; 2.37× over v1 MMA, FP64 oracle ALL PASS);
  (3) **QGate Output head split + `kChunkRows=512` + `post_sum_bf16` wire + single-launch chunk helpers +
  trimmed `logits` (-508 MB/card)**: deletes 16 rounds/tok in trunk + 1 in MTP → **256 rounds/tok** (Megatron
  minimum); zero-Q `fill_cache_batch`;
  (4) **Vectorized 16-col/lane `batch_gemv` + fused `nvfp4_gate_up_silu_batch` + fused `post_sum_add_rmsnorm_rows`
  (HIDDEN=5120) + fused `gdn_ab_gates_rows` + 96-block `gdn_step_24_kernel`**.
  Measured real 116,984-id session on **supra** (2× 5070 Ti, `QWEN38_GDN_SPLIT=1`):
  - pp @117k: **398 → 1,270 tok/s** (`F16`, 3.19×) / **1,657 tok/s** (`FAST`, 4.16×, vs llama.cpp 1,760);
  - tg @117k: raw greedy **43.4 → 51.2 tok/s** (+18%, beats llama.cpp spec-on 49.90 raw!), spec k=4 **64.8–72.0 tok/s**
    (+30–44% vs llama.cpp 49.90); raw @1k **73.3 tok/s** (13.64 ms);
  - **turbo** (2× 5060 Ti, NVMe `/mnt/nvme/llm/DaisyRose-27B-NVFP4`): pp @8k **655 tok/s**, tg @8k spec **56.3 tok/s**
    (E=3.67, `ALL PASS`, `first diverge: -1`), raw @1k **29.9 tok/s**.
  Gates: `model_qwen38_placement`, `kernels_qwen38_prefill_gemm` (55/55), `kernels_qwen38_prefill_flash` (ALL PASS),
  `model_qwen38_load` (ALL PASS, golden ids bitwise). Next: dual-card CUDA graphs on `step_batch` (+15–25% tg),
  tensor-core WY GDN (cuts 20.5 s `gdn` → ~4 s, pushing `FAST` pp >2,100 tok/s), serving stop-on-token-1 bug.
- 2026-12-03: `qwen35moe` **serving cutover + MMA MTP drafter + turbo topology LANDED** (agent
  qwen35moe-serve-cutover, commits `c6518df`, `fabd258`):
  (1) **Tensor-core `kAttnMma` MTP drafter attention** on Q4_0/Q8_0 (`mtp.cu`, BF16 kept on FFMA for 1e-4
  FP64 oracle): `model_qwen35moe_mtp` ALL PASS; 258k `draft_auto(3)` **1.403→0.863 ms/draft**, lifting 258k
  spec decode **219.3→247.9 tok/s adaptive / 250.8 k=3 / 255.3 k=5** (128/128 id-for-id PASS; 1.95× llama.cpp
  code 130.8, 2.84× prose 89.9);
  (2) **Serving defaults flipped**: `tp-megatron`, `Q8_0` trunk KV (auto-degrades to `Q4_0` on tight/desktop
  GPUs), `kPrefillChunk=512`, `PREFILL_FP8MMA=1`, `ATTN_V2=1`, `PREFILL_FP4=1`; zero-flag `model_qwen35moe_decoder`
  ALL PASS (248.5 tok/s) and `model_qwen35moe_bench` @4096 (7,369 pp / 252.7 tg) & @32768 (7,087 pp / 238.2 tg)
  PASS identical 64/64;
  (3) **`ingine-serve` wired (`INGINE_ARCH_PACK=qwen35moe`, `model/generator.cpp`)** + `chat.cpp` fixes
  (`tokenizer_config.json['chat_template']` fallback + `add_generation_prompt=true` for plain/Qwen templates,
  fixing stop-on-token-1): live 262,144-ctx `--spec` smoke on supra returned **338.0 tok/s (cold) / 368.0 tok/s
  (warm, 78–80% MTP accept)** greedy and **255.8 tok/s** sampled (`temp=0.7/top_p=0.95/top_k=20`);
  (4) **Turbo 2× RTX 5060 Ti topology**: `uploader.cpp` supports `--device`/`--second-gpu`, `QWEN35MOE_DEVICES`,
  and auto-selects GPU 1 (clean x8) as primary over GPU 0 (desktop x4, >512 MiB delta), SM-scales verify/MTP
  splits to 36 SMs, and `ingine-serve` built cleanly on turbo (CUDA 13.5; snapshot not yet on turbo disk).
- 2026-12-03: `qwen35moe` **ludicrous pp + tg wave LANDED on supra** (agent qwen35moe-ludicrous, commits
  `bbd9ca0`, `950933d`, `779cb48`, `43583af`). Four verified wins:
  (1) `prefill_flash_v2` (`QWEN35MOE_ATTN_V2=1`: pre-dequant f16 scratch + 4-warp occ-2 + Q-in-reg +
  cp.async nstages=2 + ldmatrix/trans + HMMA.F16): `layer` mode pp @258k **3,264→4,921** (FP4=0) / **5,440**
  (FP4=1, +35% vs llama.cpp plain 4,039 / +74% vs served 3,131) and **11,676 @32k** (FP64 oracle ALL PASS);
  (2) **True Megatron TP (`QWEN35MOE_SPLIT_MODE=tp-megatron`)**: 80× `2048`-float allreduces (down from 160
  wide rounds), GDN `OutputHead` split (16 v-heads / 8 k-heads per card), full-attn KV-head split, MoE
  col+row split fused with shared expert, vocab-split `lm_head`, chunk-512 + `post_sum_bf16` wire → unified
  pp **7,091 @32k / 4,199 @258k** (+4% vs llama.cpp plain / +34% vs served);
  (3) **Dual-card CUDA graphs + 5 nsys-targeted decode fusions** (`post_sum_add_rmsnorm`, vectorized shared
  expert + fused sigmoid gate, fused `meg_gdn_ab_gates`, 64-block `gdn_step_16_kernel`, vectorized
  `fp8_gemv_batch` + fused SiLU) → raw decode (NO spec) **249.1 tok/s @32k (4.01 ms)** and **168.7 tok/s
  @258k (5.93 ms)** (+88% over llama.cpp prose 89.9, +29% over llama.cpp spec-on code 130.8);
  (4) **Graphed Megatron verify + tensor-core `batch_verify_mma_kernel` + 2-card vocab-split MTP spec +
  adaptive-starvation/capture-poisoning fix**: `model_qwen35moe_step_batch` ALL PASS (n=1..8 ids identical,
  worst rel 5.6e-4); `model_qwen35moe_mtp_accept` ALL PASS (128/128 id-for-id) — `code_c` **373.3 tok/s**
  (k=5), `prose_city` **284.7** (k=2) / **280.1** (adaptive vs 261.8 plain), @32k **342.5** adaptive /
  **384.1** (k=3) / **399.6** (k=6), @258k **219.3** adaptive / **220.2** (k=3) vs 164.2 plain (1.68×
  llama.cpp code 130.8, 2.44× prose 89.9). Remaining top lever: tensor-core MTP drafter attn @258k (1.14 ms).
- 2026-12-03: `inkling` **ludicrous pp + tg wave CLOSED on supra & turbo** (agent inkling-ludicrous,
  plan `plans/20261203_inkling-ludicrous.md`, commits `b00e65b..HEAD`). Five shipped wins:
  (1) `wgemm.cu` hw `cvt.rn.f16x2.e2m1x2` + streamed NVFP4 scales + `TM=64` occ-2 (96-104 regs, 0 spills,
  2 CTAs/SM, 82% of BF16 TC peak); (2) prefill async `hop_copy_stream_` `xm_` overlap + GPU1 partial-combine
  `[T, H]` return (`INGINE_HOP_RETURN=f16|f32|exact`, default `f16` 14.16 MB = 4x less wire, eliminates
  `rows_scatter` & `owned_n_` sync); (3) MMA `rel_logits` (at DRAM write wall) + `gate_apply_fused`
  (eliminates 192 `Kernel2` GEMMs + 10.7 GB DRAM) + `kv_split` GPU0 `rel_logits` head-slice fix;
  (4) direct FP8->FP16 K staging + warp-skip rescale in `attention.cu` (FP32 accum kept; HMMA.F16 killed
  after 250k FP16 overflow->NaN); (5) decode `moe_down_partial` + `moe_sum_add` (4x less decode wire:
  73.7 vs 295 KB @M=8, full FP32, PDL on both GPUs, 0 `moe_rows_merge`) + `--device` + arbitrary
  `--expert-split 1..127` for turbo's asymmetric x8(clean)/x4(desktop) PCIe layout.
  Measured real code text (`ctx*_same.txt`, 262k ctx, NVFP4):
  - **supra** (2x 5070 Ti, PCIe 5.0 x8/x8, `--expert-split 64`): pp 8k **4201->5562** (+32%), 32k **4390->5839**
    (+33%, past old 5476 zero-idle ceiling), 250k **3306->4137** (+25%, 4.0x llama.cpp); tg 8k plain **141.8->144.6**,
    8k spec **11.95->11.17 ms/round** (+7%/round), 250k plain **93.7->95.1**, 250k spec **93.7->138.1** (2.10 tv).
  - **turbo** (2x 5060 Ti, `--device 1 --second-gpu 0 --expert-split 72`): pp 8k **1852->2779** (+50%),
    32k **1854->2775** (+50%), 250k **2041** (2.0x llama.cpp on 2x 5070 Ti!); tg 8k spec **125.3->129.9**
    (split 64 110.6->121.2), 250k plain **53.5**, 250k spec **64.0** (1.97 tv, fits 262k on GPU1 clean + desktop GPU0).
  Gates: `prefill_moe`, `prefill_attention`, `prefill_rows`, `kernels_moe` ALL PASS on both hosts.
- 2026-12-03: `inkling` **handoff written** — `plans/20261203_inkling-2-mini-handoff.md`: architecture
  constants, file map, shipped numbers, the eight paid-for laws (spec not bitwise, EP switch SIGSEGV,
  64-or-omit, KV fit, hop bytes, CS=16, bitlock red), knobs, reproduce commands, ranked next levers.
- 2026-12-03: `inkling` **decode verdict** (R-20261203-03, agent inkling-decode-accept). Acceptance is
  text, not depth (1.45–3.0 same-suffix). DSpark **+77% @8k, 0% @250k**; spec greedy ids are **not
  bitwise** with plain (250k token 17, 8k token 47; L-20261203-04). Decode at the memory wall:
  93.7 tok/s vs ~106 floor. Lookup drafter +21% @250k / −20% @8k, `INGINE_LOOKUP=1`, default off.
- 2026-12-03: `qwen35moe` **P5a e4m3 dense QMMA measured, shipped default-OFF** (agent qwen35moe-p5a, `ffebebc`
  + this). QMMA.16832.F32.E4M3.E4M3 is native on sm_120a at **2.00x** the f16 opcode rate (102→204 TF/s) — the #5
  kill had measured a staging ceiling — so the dense GEMM runs 1.5–1.9x (in_proj_qkv M=512: 50.4→91.8 TF/s) and pp
  is **+7.1% @32768 / +3.9% @258048** (3 runs/arm, ≤0.25% spread, decode unchanged). Off by numerics: e4m3
  activations (oracle 1.5–2.7e-2, own bound 5e-2) break the lossless chunk ids at 4096, one flip on a near-tie.

- 2026-12-03: `inkling` **pp 2722→3336 tok/s @250k** (+22.5%, agent inkling-kv4-compact). Compact
  64/64 hop return (+17.4%, owned-pair tail only, 4 B count readback, scatter by `pair_dst`) and KV
  4/8 (+5.6%, GPU0 15.70→15.16 GB). ids bitwise compact 0/1 at 3072 and 250k; `prefill_moe` 0
  differing words. KV 3/8 vs 4/8 re-rolls ulps after 16 tokens (no-split diverges too — class).
  llama.cpp IQ4_XS same box: pp3072 **2354**; engine 1.6×. Deep llama rows missing (bench timeout).
- 2026-12-03: `lfm3` **prefill pp 2673→8258 tok/s** (agent lfm3-beat-llama, `b181793`..`2806609`).
  Bank-conflict pitch, M-tile-major grid, BX 64→128, and pre-quantized activations (each row tile
  had been re-quantizing the same x: A/B 216k→405k tok-equiv). extra-id 34034=34034, short 64/64.
  llama pp512 15124 same hour → **1.83x** behind (was 5.7x). nsys of 62 ms: MMA 39 ms, attn 10 ms,
  ~13 ms gaps. MMA moves 6.6 GB at 169 GB/s; qonce gemv does 353 GB/s on the same weights.

- 2026-12-03: `inkling` **pp strikes adversarially reviewed** (R-20261203-02, 3 DeepSeek-Flash
  adversaries, rows re-derived). Strike 1 next-visit overlap KILL (consumer = next visit's first
  mix). Strike 3 GPU1 partial combine KILL (fold seeded at k=0, not bitwise). Strike 2 owned-slot
  compaction REWORK (+7–9%, needs 4 B count). Zero-idle pp ceiling ~4670 (+72%), not 2× free.
- 2026-12-03: `fleet` **beat-llamacpp paper phase DONE** (agent qwen38-gdn-split, per GO). Portfolio
  P-20261203-01 + 3 sequential deepseek-flash adversarial reviews (tg / pp / inkling+fleet); every
  load-bearing reviewer row re-derived in code by the parent (all held). Pinned truth: qwen38 tg
  55.61 SHIPPED vs bar 49.90 (+11.4%; 61.4 opt-in), pp 398 vs 1760 = 4.4x — and the physics says
  1760 needs 63.1 TF/s/card (ledger's "45" omitted attention's 43% FLOPs) = 100% of the best tile
  with zero overhead: NOT lever-reachable, a named kernel project (A-resident tile + fattn; root
  cause verified: activations re-read per row-block by every class — why fp4==mma==ffma) or a
  written concede. Inkling = the live frontier: llama.cpp SUPPORTS the arch (INKLING2 + DSpark
  export + moe-cache in ~/git/llama.cpp) but NO bar is on record; two verified wins queued — kv-split
  4/4 one constant (+5-12% pp, fit-risk was wrong-signed: GPU0 shrinks) and hop-return compaction
  (8-slot rowb copies 2x needed bytes, bitwise +11-20% pp). Inkling tg lives in MoE decode GEMV
  (~32% DRAM, 20.6 ms context-independent/round), not attention ("316 near ceiling" retired).
  Rulings asked: R1 priority (inkling-first recommended), R2 49 GB BF16 download (CPU), R3 one 3-h
  window. Shared-investment audit: ~zero cross-pack transfer (one GEMV dividend). Kills hold except
  fence-fold (splits off staged-ring) and "k=4 optimal" (unproven, artifact-adjacent).

- 2026-12-03: `lfm3` **GQA prefill attn** (agent lfm3-beat-llama). 8 queries × 4 Q-heads share 32-row KV tiles. extra-id 34034=34034, short 64/64. pp512 **2673 tok/s** (was 2576). nsys: MMA 80% of prefill (153 ms), this attn 10 ms. K-stage 256 killed.

- 2026-12-03: `inkling` **hop-return sub-batch shipped** (default 8, `INGINE_HOP_PARTS`). 3072
  median 2979→3190; **250k 2572→2722 tok/s (+5.8% pp)**; decode flat. Isolated `ob-ink-ep` bench.
- 2026-12-03: `lfm3` **cp.async MMA double-buffer** (agent lfm3-beat-llama). extra-id 34034=34034, ids 64/64. pp512 **2478 tok/s** (was 1807). Microbench M=32 103k→154k tok-equiv. BY=128 killed.

- 2026-12-03: `inkling` **leftover nsys CLOSED** (T-20261203-01). Prefill hop return **on the
  critical path**: 48×113.246 MB D2H GPU1 (187 ms) then H2D GPU0 (189 ms), 1% overlap with GPU0
  kernels. CS=16 → InvalidClusterSize. `--cuda-graph-trace=node` breaks graph upload. Cards free.
  Sub-batch D2H‖H2D waits on GO.
- 2026-12-03: `lfm3` **kPrefillM=64** (agent lfm3-beat-llama). extra-id 34034=34034, short 64/64. pp512 **1807 tok/s** (was 1258). MMA still two BX=32 tiles (W twice). llama 14k / 163.

- 2026-12-03: `lfm3` **s8 MMA prefill, kPrefillM=32** (agent lfm3-beat-llama). `mma.sync.m16n8k32.s8` 32×64 tile, K-stage 128. extra-id 34034=34034, ids 64/64. pp512 **1258 tok/s** (was 548). Microbench 103k tok-equiv vs M=8 48k. llama still 14k / 163.

- 2026-12-03: `lfm3` **batched prefill add/swiglu/emb** (agent lfm3-beat-llama). extra-id 34034=34034, ids 64/64. pp512 **548 tok/s** (was 510). eager 119.6 held. llama still 163 / 14k. Next: TG rms+add fuse; PP needs INT8 MMA mmq.

- 2026-12-03: `lfm3` **kPrefillM=8** (agent lfm3-beat-llama). Per-token gemm beats M=4 (189×8 > 329×4). extra-id 34034=34034. pp512 **510 tok/s** (was 448). K-tile + 128×8 mmq killed (occupancy / uncoalesced W). 160 KB smem opt-in failed on 5060 Ti; set exact 69 KB. llama still 163 / 14k. Next: batch leftover per-m launches; TG tiny-kernel fuse.

- 2026-12-03: `lfm3` **batched attn prefill** (agent lfm3-beat-llama). `norm_rope_store_m`/`attn_decode_m` + rms_rows in `prefill_chunk`. GPU0: extra-id 34034=34034, eager **121 tok/s**, pp512 **448 tok/s** (was 318). GPU1: short 64/64, 32k near-tie soft-pass (same class). llama still 163 / 14k. Next: K-tiled q8_gemm so M>4 holds GB/s.

- 2026-12-03: `qwen35moe` lever-exec open defects worked (agent qwen35moe-defectclose, T-20261202-01, supra).
  A (spec ids break) root-caused, NOT fixed (92e4cf9): the verify path is not a bitwise decode, so the accept loop
  flips the first logit near-tie — every arm and the new `QWEN35MOE_SPEC_ORACLE=k` control break at token 32 =
  position 164 of prose_weather. Ruling requested: tolerance gate vs verify-parity pass. Lesson L-20261203-01.
  B (row-0 race, layer, max ctx) FIXED: the lazy FP32 weight view was filled by a synchronous cudaMemcpy on the
  legacy stream, which orders nothing against the mode's private non-blocking streams — first ingest could read
  zeros. `stream_write()` + per-card handoff syncs; `QWEN35MOE_F32PROOF` 8 RACE → 0, 110 repro processes clean,
  12-run 258048 soak clean, ids unchanged in every gate. Lesson L-20261203-02.

- 2026-12-03: `qwen38` **GDN head-split half 3 swept** (agent qwen38-gdn-split, plan
  `plans/20261202_gdn-head-split.md`; commits 2d05eab..unpushed). Card heads live behind
  `QWEN38_GDN_SPLIT=1`: **spec tg @117k 55.61 -> 61.40 (+10.4%), pp +13.1%, eager +3.6%,
  rounds/token 384 -> 288**. Gates: parity suite 44/44 bitwise, b-load + mtp ids BITWISE-equal to
  default, spec==greedy PASS at 1k. One red: spec_depth @117k diverge@5 — the w-ses4 family-gap
  razor slot (margins 0.12-0.56 vs the default's 0.23 there; luck-bounded BOTH configs, not a path
  bug). Half-1's GdnNorm split defect found + fixed (L-20261202-04). MTP has no GDN layer (plan
  note corrected). C battery closed 03:1x (8 rows): greedy streams bitwise-equal across configs at
  every window; flips only at the two documented deep razor slots (def carries 0.037/0.23 there
  too); shallow <=2.1k fully clean, +7.6..10.4% spec tg, +13.1% pp. **Isaak ruled A**
  (D-20261203-01, todo T-20261203-02 closed): split stays opt-in, ids-exact holds. Half 4 done
  (6b5c8dd): every state/snap/ckpt/scratch alloc card-sized under the flag, k2/tail streamhash
  anchors UNMOVED post-shrink (idle-card re-verified), b-load +100 MiB free/card eager-live,
  ~0.49 GiB/card at spec depth by alloc math (plan's 1.3 GB/card estimate was high — measured
  reported). PLAN CLOSED.

- 2026-12-03: `inkling` **leftover scouts CLOSED** (R-20261203-01). Decode 316 tok/s is near its
  own ceiling; remaining tg is CS=8 attn grid (+8–15% modelled) and a PDL-capture check. Prefill
  2568 is the real hole: 64/64 hop returns 113 MB/visit × 48. Spec pack is done (7.33/8). Next is
  nsys, not code (T-20261203-01).
- 2026-12-03: `lfm3` **PDL + q8_gemm** (agent lfm3-beat-llama). `LFM3_PDL=1` tg **+0** (126.1 vs 125.9); ids 64/64. `q8_gemm` M=16 gateup: 80 GB/s, 7.8 ms vs 16 sequential gemvs 15 ms (2×), numeric y0 match. Not yet 350 GB/s — occupancy/M next, then decoder prefill. Llama tg 163 / pp 14k still the bar.

- 2026-12-03: `lfm3` **qonce GEMV default** (agent lfm3-beat-llama, step 4). Quantize x once into smem: cold 250 MB **353 GB/s** (was 262); e2e eager **122 tok/s** (was 93), graph @400 117, @32k 98. w4 occupancy killed (lost on 2048-col). Ids 64/64 short, 32k soft-pass, graph==eager, gemv unit ALL PASS. Llama still 162.7. Next: drain tails (step 5). GPU0 perf / GPU1 numeric.

- 2026-12-03: `lfm3` **beat-llama step 1–3** (agent lfm3-beat-llama). Recalibrated: llama Q8 tg128 **162.7** tonight (PDL=0 159.6 — PDL is +3). Engine eager **92.8**, graph @400 82.2 (graph now a loss). nsys `--cuda-graph-trace=node`: llama GEMVs **~350 GB/s in-chain**, GPU busy; engine `q8_gemv` is 77% of kernel time at 48 µs med. Mission open: 1.846 GB @ 350 GB/s = 189 tok/s > 163. Next is cold-stream `q8_gemv` hill-climb (plan step 4). Logs `/tmp/lfm3-beat/`.

- 2026-12-02: `lfm3` **speed-lever review CLOSED** (agent lfm3-speed-levers). Spark-x4 aborted (23k ctx); extract on turbo Nemotron Lightning x4; grok-4.6 adversary on four levers. Pack leftover PDL/mega-step/q8-KV do **not** close Q8 tg 92→155 (4.40 ms is in-chain tax; q8-KV at depth 400 is 25 µs). Prefill is still `step()` × T. Collation `reviews/20261202_lfm3-llamacpp-levers.md`; measurements parked T-20261202-04. No engine code.

- 2026-12-02: `lfm3` **pack slice CLOSED steps 0-9** (agent lfm3-eval, D-20261202-02; 8 commits
  4437fec..+pending). Plan `plans/20261202_lfm3-pack.md`. Built: core GGUF reader (both real files
  pinned, L-20261202-01), loader with plane-split + qkv/gateup group fusion (1.84 GB in 1.8 s),
  q8_gemv (llama-exact q8_1 W8A8 convention), shared nvfp4 on split planes, fused shortconv,
  split-K flash-decode attention, eager + CUDA-graph decoder. Gates: every unit <=5e-7 vs raw-block
  fp64; **q8 greedy ids 64/64 vs llama.cpp GPU anchor** (short), 32k soft-pass (near-tie, anchor at
  rank 1), graph==eager 0/63 both files. Quant gate: W4A16 = +4.6 % PPL, ids-collapse at token 1 ->
  Q8_0 serving quant stands. SPEED VERDICT: Q8 tg 92 @400 / 80 @32k (NVFP4 104/89) vs llama's
  155/224 on the same card — the crush thesis fails at 1.7B fully-resident (llama mmvq already
  ~80 % DRAM floor; its NVFP4 row rides the W4A4 tensor path rejected on quality). Depth-flatness
  (32k = +14 %) + conventions (L-20261202-02) + GGUF groundwork banked; PDL/mega-step/q8-KV listed
  as unpursued levers; serve integration parked. Bench parallelized across both 5060 Ti per
  operator ruling (model stays single-card: TP over PCIe without P2P is a loss at this size).

- 2026-12-02: `inkling` **EP verify switch FAIL** (agent inkling-ep-verify, supra). Splicing the
  two-device step graph into a `cudaGraphCondTypeSwitch` body: AddChildGraphNode ok, instantiate
  SIGSEGV (CUDA 13.3.73). Reverted to width-readback. Depth held: **316.3 tok/s @250k** (banked
  311.5), prefill 2568, 7.33 tok/verify. 4k smoke 355.5. `model_ep_spec` FAIL 1/16 vs plain
  (remote-layers 19-23, not the 64/64 serving profile). L-20261202-03. Cards released.
- 2026-12-02: `inkling-native` **route C baseline VERIFIED at the bar** (agent qwen38-parity). First
  inkling measurement on the symmetric pair, fresh tree (~/work/ob-ingine, isolated build dir).
  Manifest profile (EP 64/64 + KV-head split + DSpark, 262k ctx): **311.5 tok/s user-visible decode
  @250k** (bar 100-120, 2.6x), prefill 2566 tok/s, 7.08 tok/verify. EP64 WITHOUT kv_split OOMs at
  262k — kv-split is a fit prerequisite, not a tunable. Legacy --remote-experts placement: 189.8
  (-39%), asymmetric-era shape confirmed dead on equal cards. AGENTS.md "Implement EP then KV-head
  split" retires: shipped shape already wins, profile validated with numbers.
- 2026-12-02: `qwen35moe` **lever map executed** — panel (agent leverexec, 22d2a31) + isolation + ship (2d3dce3).
  Shipped: case-3 dispatch (verify step @258048 **-16.6%**, n=3 pricing honest), verify-pair grid on x
  (-1.5..-4.8% at depth, ids bitwise), test links + cost-loop truth. Killed by measurement: batch-at-1
  (0.80x — its own fixed test killed it), drafter-head split (0.380 already), N=8 spill (ptxas: 0 spills).
  Inverted finding: layer-serial prefill **1.88x ep @32k / 1.55x @131k** — the pipeline lever is superseded;
  adoption gated by the row-0 chunk flake + mtp_accept anchor FAIL isolate, both in
  todo/20261202_lever-exec-open-defects.md (P5a CP-ring parked on the 4-byte e4m3 alignment).

- 2026-12-01 (post-crash): `qwen38` **item 5 slice 2 CLOSED + mma default shipped + ship-config grid
  re-banked** (c27af75, 088c6c6, eb17c2c; 26 commits unpushed). Slice 2: absolute bands in all four
  attention sites, n=1 routed through the pair walk, shape switches env-gated; attn4 84/84 bitwise
  (width_identity), sanitizer memcheck 0 errors, unify B-vs-C 0/600 tokens AND 0/600 hidden-bits —
  the pair path is state-level width-invariant. Re-anchor found the mid-window ids gate flipping at
  idx35 on pair-verify rows (dump: verify row-3 argmax ≠ sequential after an a=2 snap-rewind round);
  every suspect cleared by measurement — scalar family (b1 flips same), rows-vs-sequential (bits 0),
  snap fallback sound (NR 2k control, after fixing two probe bugs: stale-marker fool, arm-ordering
  clobber, edd5efd+44df326). **mma rows clear both windows at banked rates** => serving default now
  mma-ON (QWEN38_MMA_OFF opt-out). Ship-config battery 9/9 ALL PASS: mid k4 74.39 > k3 72.76,
  ses k4 52.47 (llama.cpp 49.90, lead +5.2%), batch1xmma gate 74.59 GREEN (slice 3 = stats probe only).
  Flash PARKED for pp (-4.6%, attn = 6.2% of prefill; pp lives in mlp 46.6 / qkv 27.2 / gdn 19.7).
  Fence trim priced ~0.05-0.1 ms/token, deprioritized vs L13's 1 ms claim. Open: e-nr-mid (mechanism
  namer for the pair-row tie), then bf16 wire re-price + FP4/e4m3 tile spans; EP/KV-split await operator.

- 2026-12-01: `qwen35moe` **plan step 4 — `chunk_trunk` wired for the layer split** (28ec6e5 + docs commit).
  Chunk state (`ca_`/`cm_`/`chunk_partial_`) now per physical card, consumers indexed by the running owner
  (`chunk_set`), small weights by real plane (`chunk_f32`), row split + dense mirror off, residual over the
  existing pinned stage. Found on the way: `reseed_span0` moved `dev0_` but left `dev1_`, re-arming the MoE hop
  for span-0 layers, so the chunk wrote a `chunk_pinned_` the split never allocates (L-20261201-03). Gates
  (supra): bench layer lossless at 256/4096/16384 and widths 256/64/8 all "PASS first cache block identical",
  ids identical to the token reference (SKIP_MOE strict gate PASS); decoder + step_batch ALL PASS, ep and layer.
  First data 131072: chunked prefill layer 4737 tok/s vs ep 3170.

- 2026-12-01 (early): `qwen35moe` **layer-split prefill unblocked** (1df05ff, c2e3ed2). The handoff's
  layer-0 fault was a device leak in init (`cudaMalloc` following the band loop onto card 1), not the
  split; plus span-vs-ep expert-table offsets (NOEXEC misalign) and five card-0 singletons in the wired
  executor (fused/batch tables, logits+argmax per-span, GDN rollback span-aware, embedding reseed).
  step_batch LAYER ALL PASS (n=1 byte-identical, worst 2.8e-07), ep/tp/placement/capacity unchanged.
  Lesson L-20261201-01; T-20261201-03 parked. **3b closed the same session** (L-20261201-02): the eager
  id-flip was legacy-stream aliasing — `streams_[0]` captured NULL while card 1 rode non-blocking s1_;
  fixed with per-card private streams used consistently. decoder LAYER eager x2 ALL PASS, ids equal to
  ep bitwise (`1879 314 3377 13 271 71093 3237 198`); step_batch LAYER byte-identical at n=1, worst
  3.1e-07; ep gates unchanged. Ready: plan step 4 (chunk_trunk wiring for layer mode).

- 2026-12-01: `nemotron_h` Task 14 parity harness landed with seven printed rows. **No parity claim**: the real
  matrix is incomplete and the engines got different prompts (llama.cpp raw token ids; ingine renders its Jinja
  chat template). Exact rows (`prefill/ttft/decode` in tok/s/ms/tok/s):
  - `LOAD_TIMEOUT=900 bash tools/nemotron_h/parity.sh llama light 1024 0` →
    `tools/nemotron_h/reports/llama-light-1024-spec0.json`: 1217.52 / 814.77 / 88.63, 992+32 tokens, 22.52 GB.
  - `LOAD_TIMEOUT=900 bash tools/nemotron_h/parity.sh ingine light 1024 0` →
    `tools/nemotron_h/reports/ingine-light-1024-spec0.json`: 58.90 / 16841.23 / 40.39, 992+32, 28.56 GB.
  - `LOAD_TIMEOUT=900 bash tools/nemotron_h/parity.sh llama light 1024 1` →
    `tools/nemotron_h/reports/llama-light-1024-spec1.json`: 1048.91 / 945.75 / 110.57, acceptance 18/36 = 0.50.
  - `LOAD_TIMEOUT=900 bash tools/nemotron_h/parity.sh ingine light 1024 1` →
    `tools/nemotron_h/reports/ingine-light-1024-spec1.json`: 57.61 / 17217.88 / 26.46, acceptance 0/30. A
    temporary first-round dump showed target greedy id 9327 (`ells`) repeating while DFlash emitted punctuation;
    debug code removed and the row re-measured on the final binary. Draft integration needs its own investigation.
  - `LOAD_TIMEOUT=900 bash tools/nemotron_h/parity.sh llama light 524288 0` →
    `tools/nemotron_h/reports/llama-light-524288-spec0.json`: 1943.98 / 269681.17 / 47.96, 524256+32, 30.28 GB.
  - `LOAD_TIMEOUT=900 bash tools/nemotron_h/parity.sh llama light 1048576 0` →
    `tools/nemotron_h/reports/llama-light-1048576-spec0.json`: 917.17 / 1143233.44 / 30.64, 1048544+32, 31.89 GB.
  - `LOAD_TIMEOUT=900 bash tools/nemotron_h/parity.sh ingine light 8192 0` →
    `tools/nemotron_h/reports/ingine-light-8192-spec0.json`: 50.70 / 160934.75 / 14.53, 8160+32, 29.05 GB.
  - Smoke deltas at 1k, ingine/llama: non-spec prefill 0.048x, decode 0.456x; spec decode 0.239x with acceptance
    0 vs 0.50. Directional only — do not publish as parity.
  - Blocked rows, logged not hidden: `llama light {524288,1048576} 1` die during load (draft KV/compute buffer
    OOM on CUDA0; `/tmp/opencode/nh-task14/logs/llama-light-{524288,1048576}-spec1.log`); `ingine light 8192 0`
    is the largest row that fits, larger contexts OOM in prefill scratch/activations; `ingine bolt 262144 0` has
    no local HF snapshot with weights. `--dense-fp8`/`--kv-fp8` fault on Nemotron-H; harness keeps them off.
  - Supporting fixes: Nemotron split regex + duplicate added tokens loader, plain-text chat/parser mode for
    checkpoints without Inkling grammar, `--prefill-chunk` serve flag, port TIME-WAIT retry, GPU-order default.
    Focused gates: `model_nemotron_h_dflash` + `text_nemotron_tokenizer` PASS; Inkling golden tests skipped
    (no `models/Inkling-2-Mini` snapshot on this box).

- 2026-12-01 (cont): k decision CLOSED — serve k=4 (mid-code window 73.81 > 72.03; a3=0 at the A/B
  window was a turn-boundary tie artifact, indices clean per d-k4 dumps). batch1 decode verified
  (+28.6% at depth, 75ae97d); slice-2 design = absolute-block attention splits (T-20261130-02).

- 2026-12-01: `qwen38` **tg ahead on the A/B window: spec 53.82 tok/s @117k vs llama.cpp 49.90 (same
  116,984-id prompt)** — gateup Output-axis
  split shipped (battery ALL PASS: 117k identity intact, E=2.28; short chunk-64 207->247, batch-8
  121->137; prefill+fill 737.8->649.8 s; review R-20261201-01). `case 3:` dispatch fix made k=3 @117k
  hit 67.57 pre-split (6b6da75; b-k3 re-measures post-split). M-batch settled: 1760 pp bar REAL
  (ab-server.log, cold 116,984, tensor-split); wire = 26.5% of the depth row (M2); first per-stage
  prefill profile mlp 43.5 / attn 27.7 / qkv 16.4 / gdn 12.0% (M4); unification route inverted to
  adopt-batch-at-n=1 (M5 width-invariance, all three families); fp4-mma 1.93x mma-f16 in situ (M7).
  Killed by review: batched draft_chain (argmax dependency), wide-M lever, staged-ring fallback,
  L2 hints, depth-accept spend.

- 2026-11-30 (night): `qwen38` **P3b CLOSED, flash ported, MMA ruled experimental**. Three stacked
  defects retired: dumper fixed-HIDDEN pitch + null-stream race (5236f42, L-20261130-01) and the
  wide-chunk seed reading `scratch[63]` of an 8-int stack array (ec19704). Chunk-64 Ffma prefill: ids
  exact {512,1003,1024,4096} + 16 continuations each, 207 tok/s short; **117k spec-vs-greedy identity
  ALL PASS — 45.41 tok/s, E=2.20, prefill+fill 737.8 s** (9ced405 after the ingest_hidden fix);
  SPANS_GB control ALL PASS; GDN scan bitwise unit 5/5 (85edb37). MMA knob 30391c6: short gate ALL
  PASS 285 tok/s (+38%), 117k row FAILS idx5 on the EOS-cluster tie -> D-20261130-01: experimental
  until T-20261130-02 (verify-vs-step bitwise) lands — the identity gate currently rides logit margins
  because step_batch is 1.2e-4 off step by construction. Flash ported b96c92f (group-6 staging bug
  fixed: 12 warps staging a 16-row tile; head-split bands KV/2), unit 89 arms ALL PASS, wired
  QWEN38_CHUNK_FLASH (4c63f50): model gates green incl. 117k identity (45.39, E=2.20), pp-neutral at
  Ffma spans (211 vs 207) — it is the enabler for the MMA regime, not today's lever.

- 2026-11-29 (evening): `qwen38` **MMA verify landed and baked; headline 73.80 @1k ids-exact; depth +13.2%;
  prefill P0 exact**. Chain: mma verify kernel `f99e5b2` (24 (head,query) rows/block, staged f16, m16n8k16;
  supra unit 76/76, mma/pair 0.65-0.77 all depths, 0.52 @tuned splits) -> ids-at-depth ALL PASS -> wave rule
  baked per-shape (`attn_splits_deep_ = sm` for mma verifies, decode stays sm/3: global bump regressed 1k 5%)
  -> rows 73.80@1k-fp8 (new best), 44.66@131k-fake (was 39.45) -> memcheck clean (34 pre-existing teardown
  API errors filed T-20261129-03). Phase 5 P0 prefill `f8020b7`: chunk-8 driver, parity EXACT at {512,1003,
  1024,4096}, ingest 40.2 -> 121 tok/s. bpartial alloc straddle found by the pin A/B and fixed `d324839`
  (L-20261129-03). Checkpoint: DaisyRose re-downloaded after the /DATA wipe + two supra reboots (row 3d).
  Plan status table fully current; board held for P1/P3 next.

- 2026-11-29: `qwen38` llama.cpp gap — every queued gate closed, spec now **73.66 tok/s @1k ids-identical**
  (was 64.69). Hygiene row: 70.20, round 15.5 -> 14.2 ms; fp8 MTP planes row: 73.66, quality at the e4m3
  format bound (0.035711 vs 16/448); load re-gate green (anchor ids exact); nvfp4_gemv2 ruling: **shared
  kernel stays** — V4's local 1.13x is 0.82-1.0x on the 5070 Ti, the LUT gain did not transfer. Scout D's
  four-query verify landed `375cc4c` with the review's depth gate: crossover measured on supra
  (n=4 ratio 1.148@16k / 1.024@65k / 0.967@131k / **0.926@262k**) -> dispatch only at prefix >= 131072
  (the win lives above the 48 MB L2); unit 24/24 + teacher-forced 0/64 flips + spec≡greedy at 131k.
  The depth row's first FAIL was the coherent-text alpha precondition asserted on fake-fill — guarded,
  re-gated green, not a kernel defect. Briefs written with measured targets: `todo/20261129_mma-verify-kernel.md`
  (port qwen35moe `attn_mma.cuh`, head-dim 256 ready; <=0.5x pair at 262144; the term FFMA cannot touch) and
  `todo/20261129_qwen38-prefill-phase5.md` (pp vs llama.cpp 779 + honest depth alpha; dense halves of
  qwen35moe 70d1145/6570722). ncu blocked: ERR_NVGPUCTRPERM workstation, absent on supra — owner call in
  plan row 4. Status table: `plans/20261129_qwen38-vs-llamacpp_gap-synthesis.md`.

- 2026-11-28 (later): `qwen38` **4-C speed wall resolved by measurement, spec decode at 46.70 tok/s
  ids-exact.** Root cause of the E-collapse (live draft1 1/60 vs harness 0.84): rounds seeded from
  the drafter's own h' compounds drift across commit boundaries; trunk-rooted per-round seeds
  restored **draft1 to 18/22, E 2.78** (`/tmp/qwen38-spec7.log`) — spec now beats llama.cpp's raw
  n=1 (31.3), our unspec'd 41.6, and the replay tax's fix (4-D per-row scan snapshots → ~65) plus
  the staged-ring port are the named path past their 80. Lesson L-20261128-03 (harness α is an
  upper bound; live loops need their own hit counter). Drafter-plane snapshot/restore landed with
  it. Housekeeping: six zombie monitor tails killed off supra; queue hygiene held (single
  gpu-run.sh rows).

- 2026-11-28: `qwen38` Phase 4 through 4-C correctness, with the speed half parked by owner rule.
  4-B verify (`step_batch`) gate: teacher-forced n=4, **0/72 row flips**, 36.4 ms/step = 1.49× a
  single token (inside the 1.6× bar). 4-C loop gate: **speculative stream identical to greedy, 64/64
  tokens** — draft chain, GDN/conv checkpoint, batched verify, longest-prefix commit, replay
  rollback, all deterministic. Speed parked at 16.96 tok/s (E_live 1.09 vs measured harness E 3.42):
  two named hypotheses, one experiment each, plus the 4-D per-row state-snapshot design that kills
  the ~30 ms replay tax — `todo/20261128_spec-draft-collapse.md`. Also today: drafter alpha
  measured 0.836 (beats llama.cpp's published 0.77 on this checkpoint), the llama.cpp A/B that
  retired the plan's §1 speculation assumption (their 80 = 2.32× over a raw 31.3), the nsys node
  table that retired the graphs-are-the-lever assumption (weights ≈ peak DRAM; gap = exchange +
  elementwise), supra's dual-5070 pair confirmed as the standing constraint, and the GPU-lock
  discipline adopted after my sweep blocked a colleague's queue (~70 min, acknowledged on the board).

- 2026-11-28: `qwen38` Phase 3 measured through, with a reference correction that reorders the roadmap.
  The CUDA-graph decode step landed (`b096ed6`): one 1366-node graph per card, ids 16/16 identical to
  eager, determinism green, and the eager path itself re-gated byte-identical after the per-card
  refactor. Full eager→graphed table on the dual-5070 pair: 1k 40.1→41.6, 128k 35.9→36.0, 258k
  32.4→33.0 — graphs bought ~+1.5 tok/s because the eager launches were already hiding under the GPU
  work; nocoll probe prices the 512-round exchange chain at ~4.3 ms/token. Decisive A/B on the
  reference (`/tmp/qwen38-ab.log`): llama.cpp DaisyRose with the draft-mtp flags toggled runs 72.6
  ON vs 31.3 OFF at the same depth — their 80 IS the 2.32× speculation multiplier over a raw n=1
  BELOW ours (41.6), disproving handoff §1's paper inference "their speculation buys nothing"
  (lesson L-20261128-01: toggle the mechanism and measure before crediting it). Consequence: Phase 4
  (MTP + batched verify) is now the path past 80, riding on a substrate that already leads theirs at
  n=1; closing 41.6→floor stays what multiplies the final number.

- 2026-11-28: `qwen38` Phase 1+2 green. Phase 1 (owner-closed at text-level parity): TP loader places 1,861 tensors
  into two 11,251 MiB arenas, planes byte-checked, decode deterministic, llama.cpp 16/16 byte-identical at matched
  cache types (`func main()…`). Phase 2: `kernels_qwen38_attn` 16/16 PASS at the 24/4 geometry incl. bitwise
  head-plane rejoin (bb3e2f2); `model_qwen38_layers_double` fp64 per-stage sweep on real weights all ~1e-6 for
  layers 0/1/3 (5ad6af5). Next: Phase 3 tensor-parallel performance (tok/s depth table vs llama.cpp 80).
- 2026-11-28: `qwen38` Phase 1 load + decode on supra green. TP uploader fills two 11,251 MiB arenas (1,861 text
  tensors, all planes byte-checked vs the files, 802 scales host-side); `test_qwen38_load` greedy-decodes 16 ids
  `1662 1822 271 464 318 198 197 21198 1 198 197 33338 1 198 197 57642` = `package main\n\nimport (\n\t"fmt"\n\t"os"\n\t"strconv`
  — coherent Go for the anchor prompt — and a fresh decoder reproduces them (second-run gate). Commits ce076e8→ec22e8e.
  With the serving cache types (`QWEN38_CTK=q8_0 QWEN38_CTV=q4_0`) the 16 ids `2739 1822 363 313 198 262 737 307
  514 198 262 8611 53029 2031 77 8` decode byte-identical to llama.cpp on the same GGUF (`func main() {\n    var n
  int\n    fmt.Scan(&n)`) — text-level parity across all 16; the bf16-cache run's split was pure cache rounding.
  Open: literal id-for-id dump from llama.cpp (this build returns no `completion_token_ids`; needs a clean swap window).
- 2026-11-27: `qwen38` dense 27B handoff (plan 20261127_qwen38-27b-handoff), Phase 0 host-only: the name
  classifier takes all three NVFP4 exports — 2194/2194 (NV-3.6, DaisyRose) and 2304/2304 (QAD), 0 rejected,
  MTP variant detected (native, native, grafted) — and the two-span tensor-parallel placement is equal to the
  byte per span: 8.231 / 7.314 GB weights, 0.073 GB GDN state, 131 / 130 per-token sums, 333 vision tensors
  skipped, config dims equal to `Shape27` on all three. A 16 GB card keeps ~7.7 GB for KV. Phase 1 (the ~20 GB
  checkpoint download, DaisyRose preferred per plan §6) waits on the owner's go.
- 2026-11-26: `qwen35moe` (Qwen3.6-35B-A3B) on supra, now 2x 5070 Ti: **258,048 tok/s 87.9** (11.4 ms),
  1k 159.2, short 160.1, prefill ~150, ctx 262,144 at 85.5. llama.cpp reference on the same weights is
  51.74 at 258k, so 1.70x. Route: graphs + 16 dims/lane, banded KV with a bandwidth-derived cut, depth-scaled
  splits, the router fix (95 us/launch -> 2.3), the bandwidth-derived expert split, Q4_0 KV, the MTP drafter
  with alpha to 8 measured (0.758..0.900 on generated text), `step_batch` to n=4, and the trunk head through
  the batched kernel. Speculative decoding is wired except the accept loop, which waits on TODO 01.

## Needs a decision

- `qwen38` bf16 exchange wire (T-20261128-02): parity-vs-speed call, +5-6 tok/s at verify width; surfaced
  2026-11-29 with the parity report.
- GPU performance counters for the x-staged GEMV row: enable perms (workstation) or install ncu (supra),
  or accept differential measurement. Plan row 4.
- Second 5070 Ti when it lands: re-measure; even split stays honest. No code required for the bar.

## In-flight claims

- qwen35moe-layersplit: `native/src/arch/qwen35moe/model/decoder.{cu,h}`, `placement.cpp`, qwen35moe
  test files (IN_FLIGHT live). The old tp-ring row is stale: no board claim, tree state moved past it.

## Journal

- Older entries: `progress/{YYYY-MM}.md` beside this file (one file per month, newest first inside the month)
