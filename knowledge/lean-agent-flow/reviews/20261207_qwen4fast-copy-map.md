---
id: R-20261207-05
date: 2026-12-07
status: standing
areas: [qwen4, serving, gpu]
source: Isaak 2026-12-07 — clone and investigate chenwainuo/qwen4_fast (~/github/qwen4_fast, Apache-2.0),
  README + BENCHMARK_REPORT.md + AUTORESEARCH_GOAL.md read in full, key kernels spot-verified in source
  (kernels_tc.cuh §16 jmeans, engine_iq.cu expert-profile format), oblinfer side verified against
  native/src/** by grep this session. Third external qwen4 engine after R-20261206-01 (qwengine, QEngine).
question: Which qwen4_fast ideas are new to oblinfer and transfer to 2x16 GB (supra 2x5070 Ti, turbo
  2x5060 Ti, no P2P), and which does oblinfer already implement?
---

# qwen4_fast (chenwainuo) — copy map and already-have tally

## 0. What it is

Zero-Python C++17 + CUDA engine for the same model and checkpoint as our qwen4 pack —
`Qwen4-35B-A3B-NVFP4` (30 GDN + 10 QSA layers, 256-expert top-8 + shared, GR = their "HC",
PLE n-gram = their "Engram") + `RadixArk/Qwen4-35B-A3B-Dflash2` drafter. Two binaries:
`engine.cu` (sm_120a, NVFP4/MXFP6/MXFP8) and `engine_iq.cu` (sm_86/89/120 fatbin over GGUF/IQ quants,
12 GB card fit). Built by an autonomous optimization loop on a rented RTX 5090 over 2026-12-06/07,
one day after R-20261206-01 was filed; self-reported to beat qwengine on published metrics
(T=1 2.62 ms vs 3.08, T=8 4.16 vs ~4.15, draft 336 vs ~350-390 us, ingest 25 us).

Hardware caveat: 5090 = 170 SM / 1792 GB/s / 32 GB vs our 70 SM (supra) / 45 SM (turbo) per card,
896/448 GB/s pair bandwidth, 2x16 GB, no P2P. Absolute ms does not transfer; **the per-plane
quality-budget table, the exact-lm_head scheme, and the negative results do.**
All numbers below are their reported single-stream measurements unless marked "verified in source".

## 1. Tally — oblinfer already implements these

| qwen4_fast idea | oblinfer state (evidence) |
|---|---|
| QSA decode chain: 4x128-Q / 1-KV indexer, group-4 pooled keys, radix top-512 with ties -> smaller block id, structural tail, gated sparse attend | Same design, landed and green: `arch/qwen4/kernels/qsa/qsa.h` + `qsa_indexer.cu` (FP64 oracles; deliberate basalt-deviation on whole-block selection documented in the header) |
| DFlash2-style block drafter + K=8/16 verify, 0-diff parity vs nospec | `arch/qwen35moe/kernels/dflash/` + `arch/nemotron_h/model/dflash.cu` (two packs); RadixArk Qwen4 DFlash2 checkpoint on both hosts, qwen4 wiring = post-slice T-20261206-01 |
| PDL chaining across the decode step + weights loaded before the dependency wait | `core/pdl.cuh` + whole inkling stack (`gemv.cu` measures 13.7->11.8 us from pre-wait weight loads; `pdl_wait_fenced` in gates/mix/router/moe/draft; lfm3 q8_gemv). qwen4 adoption is already an R-20261206-01 §3.2 action, not a new idea |
| Chunked WY/Schur GDN prefill (chunk-64, T>=64 verify, n_acc>=32 commit) | `qwen35moe/kernels/batch/batch_gdn.cu` (wy_index/wy_store), `qwen38/kernels/batch/batch_gdn.cu` (`gdn_chunk_wy_kernel`, heads 24/32/48) — same UT-transform algebra |
| Zero-atomic deterministic split-K reduces; B=1 and B=8 on the identical reduction order | Our bit-identical contract: `gemv_bf16_batch` asserts exact equality to N single gemvs (test PASS); hop pinned-bounce (L-20261207-02); 3-pass bit-identical determinism gates |
| Batched verify amortizes the weight read (all spec tokens share one scan; B=8 ~= B=1 in attention) | `dense::gemv_bf16_batch` landed today: 2.0x/4.0x/6.0x at N=2/4/8; their long-context B=8~=B=1 table corroborates the batched-target-forward step of PR-5d |
| Full-step static CUDA graph with position patching | `Qwen4GraphCapture` + `patch_positions` + `full_capture_probe` (5414==5414); we already learned the same lesson they implicitly confirm: the graph is not the lever when GPU-execution-bound (~5% on turbo) |
| Host-resident PLE table outside VRAM (10.7 GiB pinned, n-gram + dilated conv) | `arch/qwen4/model/ple_store.{h,cpp}` (128 FP8 shards, mmap, MemAvailable-gated prewarm) + eager CPU gather measured 0.00 ms/token warm; a variant difference, see C8 |
| Multi-slot 4-gram / corpus-frequency drafting with adaptive width ("AIMD hybrid") | inkling: `draft/shortlist.h`, `markov.cu`, DSpark, `OBLINFER_LOOKUP` width override (2*acc >= m-1) — the same controller shape |
| Spec-parity gating (nospec == drafter == hybrid, 0-token diff) + mid-block EOS truncation | ids-anchor + streamhash gates across packs; the EOS-mid-block fix class is our lfm3 first-divergence convention territory |
| Accuracy gates as the quality bar (PPL/KL/top-1) | qwen38 `model_qwen38_prefill_quality` (ported, goldens banked); qwen4 PR-5e schedules the same battery |
| FP8 / INT4 KV bands with block scales | qwen4 PR-5c-ii/5e plans q8_0/q4_0 bands; inkling ships kv-fp8; their block-32 INT4 is the 1M-stretch rung, out of our 262k bar |
| Order-key deterministic top-8 routing, unique-expert dedup on the down pass | already a COPY-ADAPT item from R-20261206-01 §3.4 (qwengine `moe_decode.cu`); qwen4_fast confirms the same pattern |
| `-gencode arch=compute_120a,code=sm_120a` (never `-arch=sm_120a`, CUDA 13.x MMA qualifiers) | our CMake sets `CMAKE_CUDA_ARCHITECTURES=120a`, which emits -gencode — already compliant |

## 2. New / copy candidates

### C1. Per-plane FP8/MXFP dense stack + a measured quality-budget table — feeds PR-5c-ii follow-up

Their Gate B (HumanEval-164 + GSM8K-200 vs unquantized BF16 ref) says exactly which qwen4 dense
planes tolerate what precision, on our model:

| plane | finding | their cost/quality |
|---|---|---|
| HC/GR mixers (684 -> 342 MB) | per-row FP8 safe | **0.00% on both suites**; -250..350 us at B=8 |
| GDN + QSA projections | MXFP6 (e2m3) tier is zero-loss | fp6 tier HE **155/164 > REF 152/164**, GSM8K 197/200; NVFP4 tier costs HE -1.22% |
| Shared expert (always active) | per-row FP8 NOT safe | -1.50% GSM8K; BF16 restore costs ~75 us; block-32 MXFP8 (252->124 MB) restores AND lifts HE to 154/164 |
| lm_head | NVFP4 not safe | -1.22% HE / -1.00% GSM8K — the motivation for C2 |
| MoE GU/Down | FP16-TC (dequant NVFP4 -> FP16 mma, FP32 group-16 scale) | **improved** accuracy over the BF16 accumulate path (151->152 / 197->198) and -297 us MoE |
| PLE key/value projections (K=256) | keep exact BF16 | an FP8 TC path had a K<1024 tile OOB (see §3); exact costs ~7 us |

Ours: every qwen4 dense plane runs `dense::gemv_bf16` today (decoder.cu:573,1003-1243,1324) — the
61.7% GEMV wall in the qwen4-mtp nsys profile is raw BF16 bytes. Inkling already ships the
dense-FP8 machinery; the qwen4 move is uploader-time conversion + fp8 gemv twins
(`kernels/dense/dense_ops.*` — qwen4-mtp's live file, coordinate via the board).
GR/QSA-indexer/gdn planes are their own C1 firsts: HC-FP8 + MXFP6 GDN/QSA proj halves the two
largest per-token weight reads with a documented 0.00%/better-than-ref budget from the same model.

### C2. jmeans-MXFP6 exact-argmax lm_head — the flagship new idea; proposed PR-5f

100% bit-exact BF16 argmax by pruning, verified in source (`kernels_tc.cuh` §16):
startup precomputes per vocab row `||w_j||` and `||w_j - w_hat_j||` for the MXFP6 copy; per token
the activation quantizer emits `||x||`, `||x_hat||`, `||x - x_hat||`; the bound
`|<x,w> - <x_hat,w_hat>| <= ||x_hat||*||w-w_hat|| + ||x-x_hat||*||w||` (Cauchy-Schwarz) prunes
99.991% of the 248,320 rows during the low-precision scan (online `atomicMax` tau + warp-max
`tau_ord` tightening + `surv_ub` re-prune); only ~22 survivors are re-scored in exact BF16.
Their timing: 299 us (B=1) / 319 us (B=8) vs 456 us for the FP8 variant vs NVFP4's 183 us but
-1.22% quality. Crucially exact — the ids anchor stays bit-identical, so it is an anchor-safe
B=1 decode lever that batching cannot replace (batched gemv needs N tokens; raw decode has 1).
For us: lm_head bf16 = 1.02 GB/token = 2.388 ms alone on turbo; MXFP6 = ~400 MB -> roughly
1.1-1.3 ms at pair bandwidth, exact. No e2m3 MMA exists anywhere in our tree (grep: 0 hits);
their `mma_m16n8k32_mxfp6_e2m3_e4m3` + fused kernels are Apache-2.0, portable with attribution.
Bank their graveyard entry too: NVFP4 bounds are too loose for this (13.8 logit slack -> survivor
overflow) — MXFP6 slack is 4.1. Do not try e2m1 for the exact path.

### C3. Wave-quantized grids + zero-spill audit — free discipline, adopt now

They size hot grids to exact multiples of the SM count (168 CTA = 1.00 wave, 340 = 2.00 on 170 SMs;
PF_MAX_C=2688 -> 336 QSA CTAs = 1.98 waves) and gate every hot kernel on `STACK: 0` via
`cuobjdump --dump-resource-usage`. We do neither formally (no wave logic in arch/qwen4; no spill
audit in the build scripts). Our cards: supra 70 SM, turbo 45 SM — query once at init, re-tune the
PR-5c-ii grids and the split-K slice counts to 70/140/210/280 (supra) and 45/90/135 (turbo) grids,
and add the dump-resource-usage check to the qwen4 gate script.

### C4. Tensor-core QSA scorer + split-KV + head-major KV layout — feeds PR-5c-ii depth rows

Their measured path: FP8-TC indexer scorer with 32-query reuse (4x less key-cache traffic),
zero-bin-skip 256-bin radix with early-out when `n_complete <= budget`, 16-way warp-ballot union
sparse prefill, 64-split zero-spill FlashDecoding over the selected cells, all 8 spec queries x
8 GQA heads reading the KV once. Net 10-layer QSA decode: 1.63 ms @128K (w21) -> 0.55/0.65/1.09 ms
@128K/256K/1M (w22). Their crossover rule: keep DENSE attention under ~16K context (fixed indexer
cost loses), QSA-sparse wins 32K-1M.
Ours: scalar fp32 kernels over bf16 caches; at 250k the indexer key read alone is
250k x 256 B x 10 layers ~= 650 MB/token ~= 1.5 ms on turbo — before the attend. Priority order
for our pack: (a) read the selected cells / indexer keys ONCE per batched-verify block (fuses with
qwen4-mtp's increment 3), (b) TC-ify the scorer once e2m3/e4m3 MMA lands for C2, (c) head-major
`[2][max_seq][dim]` cache re-layout (their measured 1.54-1.6x on the split-kv kernels; same bytes,
a layout change to make before the cache manager hardens in PR-5c-ii), (d) the select early-out.

### C5. Routing-profile expert placement — reuse their shipped data file in PR-5e

`profiles/expert_profile_q4ep.bin` (format verified in source: magic "Q4EP" + 40x256 uint32 hit
counts, 19.1M hits total; top 75% of experts cover 98.76% of routed hits). Two uses for us:
(a) weight `plan_expert_split` by measured hit mass per layer per card, not just bytes — the PR-5e
tune of the fit clamp (71/185) wants exactly this; (b) bank their coverage statistic as corroboration
for W-20261124-02 (experts stay in VRAM; the cold tail is thin). Their placement use-case (hot
VRAM / cold-UVA on 12 GB) is NO-TRANSFER for us — we fit — but the profile itself is model-level
data. Their histogram is a device-side `launch_acc_exp_hist` per spec round; we can regenerate ours
cheaply the same way once PR-5d runs. Router weights are BF16 in both engines -> routing agrees
modulo requant noise; treat theirs as a prior, regenerate at PR-5e.

### C6. Drafter engineering detail for PR-5d (MTP + DFlash2)

- **TC split-KV draft context attention**: their draft block at ctx 2048 went 2.20 -> 0.365 ms (6x)
  once draft attention got the same split-KV TC treatment; without it, drafting loses to raw decode
  on hard prose. Our `qwen35moe/kernels/dflash/dflash_attn.cu` block attention walks context rows
  per query — at 250k this is where long-context spec dies on our cards; price it in PR-5d.
- **Draft vocab 32768** (`df_vocab`, draft lmhead_topk16 = 43 us) vs our PR-5d note "draft vocab:
  all 248320". Their rule, which matches ours: draft quantization/vocab can only move ACCEPTANCE,
  never output — gate on end-to-end tok/s, not draft us. Bank the sweep (16k/32k/49k).
- **Overlap choreography**: context ingest 25 us; commit+rollback (182 us) run 100% hidden behind
  draft+verify on an aux stream inside the MEGA step. Same shape as our event-driven hop work.
- **Acceptance profile**: K=8 block, avg_accept 3.2-7.2 by domain (edit/json >> prose/reason);
  quantizing the draft MLP NVFP4 cost ~0 acceptance on code (340 us draft). Supports the
  per-conversation auto-switch already in our plan, and gives qwen4-mtp's increment-2 acceptance
  gate published prior expectations for this model + drafter pair.

### C7. Wide-verify hybrid (4-gram + drafter, T=8..128) — post-slice

Their iq engine runs packed INT8-TC verify T=8..128 with multi-slot 4-gram + DFlash2 hybrid and
hits 1,042 tok/s sustained on a 1,536-token agentic edit on a 3090 (52.8x raw). We have every piece
of this on inkling (lookup + adaptive width + spec receipts) but not on qwen4; when PR-5d lands,
the wide-verify rung is the agentic-text lever. No new kernel needed to prototype — it is our
shortlist machinery pointed at the qwen4 trunk.

### C8. PLE via cudaHostRegister (UVA) read inside the captured graph — evaluate at graph wiring

Their PLE n-gram table lives in pinned host RAM and the kernels read it through a device pointer:
graph-safe with no CPU pass, "zero CUDA graph breaks". We keep an eager CPU gather + staged upload
(measured free at warm pages, turbo's 64 GB fits the table). If PR-5c-ii's graph integration pays
for itself, registering the mmap'd shards (`cudaHostRegister` on the PleStore mapping) pulls the
gather kernel itself into the graph — one launch round removed. Test both arms at graph wiring;
their 12 GB UVA-expert-streaming mode is out of scope (W-20261124-02, and our cards fit).

### C9. MXFP6 (e2m3) as a general mid tier — adopt only as C1/C2 demand

Native sm_120a MXFP6 MMA sits between FP8 and FP4 at 0.75x bytes with a materially tighter error
bound; their fp6 tier shows it can beat BF16 on downstream accuracy (more mantissa bits than BF16's
7 at these shapes: e2m3 x block-32 UE8M0 scales). Do not build it speculatively — it arrives as a
dependency of C2 and then extends to GDN/QSA projections per C1's budget table.

### C10. Banked negative results (their graveyard — skip these experiments)

- 60 MiB L2 pinning of GDN state: +0.15 ms (starves MoE L2).
- Output-stationary 1024-CTA MoE down (1024x re-read of inter_act): +0.17 ms — SMEM-cached scatter wins.
- NVFP4 bounds for exact lm_head pruning: survivor overflow 7-32% — use MXFP6 (C2).
- Native W4A4 MoE (`m16n8k64 nvfp4` with quantized activations): slower end-to-end than FP16-TC
  dequant (+40 quant launches) and -0.12 draft acceptance — despite better GB/s on the raw kernel.
- Full-warp `__shfl_down_sync(0xffffffff)` across independent half-warps with divergent bounds:
  deadlock. Half-warp masks only. (General Blackwell CUDA lesson, file it against our warp-reduce
  kernels too.)
- `--use_fast_math` is not parity-safe by assumption — they gate on it every round; we do too.

## 3. Process findings (method, not code)

1. **Parity gates are blind to shared-kernel bugs.** Their Gate A (0-diff nospec==drafter) passed a
   silent out-of-bounds read (a K>=1024 TC kernel invoked on K=256 PLE projections) because BOTH
   arms ran the same wrong kernel; Gate B (HumanEval/GSM8K) caught it at -1.22%. Direct lesson for
   our stack: ids-anchor + determinism do NOT prove a kernel reads only what it should — run the
   PPL/KL/top-1 quality harness per quantization/plane change, not only at slice end (tightens
   PR-5e's schedule). (Analogous to our L-20261204 "ablate before extrapolating" line.)
2. Their whole loop is a mirror of our ledger method: single-hypothesis experiments, per-iteration
   KEEP/REVERT tsv, revert-on-fail, honest caveats section. The repo is worth citing in our
   expectation bands as a third datapoint beside qwengine and QEngine.
3. Provenance: one-day agent-built, self-reported, raw logs + per-problem JSON shipped (better than
   most). Still unverified by a second party — every quality delta is a PRIOR until our own gate
   re-runs it. The T=1/T=8 numbers are single-stream 5090; our bar remains >=100-120 tok/s @250k
   on the pair (AGENTS.md).

## 4. Action list

1. **PR-5e prior**: adopt C1's table — GR/HC + GDN/QSA proj to FP8/MXFP6 at upload, shared expert
   stays BF16 or block-32 MXFP8, PLE projections exact BF16; each plane gated by our own quality
   battery (§3.1). Biggest single lever left on turbo's 61.7% gemv wall.
2. **PR-5f (new)**: jmeans-MXFP6 exact lm_head (C2) — port from `kernels_tc.cuh` §16 +
   `kernels_w15.cuh` with Apache-2.0 attribution; gate = 1/1 & 8/8 exact vs brute BF16 + ids
   anchor unchanged + B=1 step time.
3. **PR-5c-ii depth rows**: wave-fit grids + STACK:0 audit (C3), QSA select early-out, then the
   C4 (a)-(c) sequence keyed to the batched-verify increments.
4. **PR-5d**: draft-vocab 32768 + df_vocab sweep gated on acceptance/end-to-end tok/s; TC split-KV
   draft-attention row before drafting at depth; commit+rb on aux stream (C6). qwen4-mtp: their
   avg_accept priors (3.2-7.2 by domain, K=8) are the prior for your increment-2 gate.
5. **PR-5e tooling**: expert-profile analysis (C5) feeding plan_expert_split balance; regenerate on
   our trunk before use.
6. **C10** into any new MoE/L2/spin experiment as the do-not-try list.

License: repo is Apache-2.0; ported code keeps `Adapted from chenwainuo/qwen4_fast (Apache-2.0)`
headers, same rule as R-20261206-01 §5.

## 5. What does not transfer

- Single-card assumptions throughout (they never cross a PCIe hop; no EP/KV-split story) — our
  placement, collective and fit-clamp work stays ours (as with qwengine/QEngine in R-20261206-01 §6).
- GGUF/IQ quant stack (D-20261205-01 keeps native NVFP4/MXFP8; IQ3_XXS is a different product).
- 1M-INT4-KV stretch mode and `--force-vram-mb` UVA expert streaming (W-20261124-02 rejects host
  expert tiers for us; our bar is 262k).
- `--cvec` refusal-control vectors — a product feature we do not ship.
