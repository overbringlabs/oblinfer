---
id: R-20261204-03
date: 2026-12-04
status: standing
areas: [inkling, serving, gpu, spec]
source: static code read of native/src/arch/inkling/** at HEAD (post-rebrand oblinfer::) + ledger evidence + bounded arithmetic. No GPU, no builds, no benches.
question: Wave-3 lever map — push Inkling-2-Mini pp and tg far beyond the Wave-2 bar on the two dual-16 GB Blackwell rigs; what is real, what is bandwidth-neutral, what is already killed, and what does the arithmetic actually bound?
---

# inkling Wave-3 pp/tg lever map (R-20261204-03)

Method: every lever is grounded in the current tree (`native/src/arch/inkling/**`, read as-is at HEAD).
Byte budgets are derived from the checkpoint shapes in `model/model_data.h` and the kernel load paths,
never from a ledger's aggregate. Bandwidth-claim discipline (L-20261129-01) is enforced: every rate is
**one card's own bytes ÷ that card's own kernel time**; peak ceilings use the card's GDDR rate
(896 GB/s on the 70-SM rig, 448 GB/s on the 36-SM rig). Rows I did not run are labelled **[INFERENCE]**;
measured rows carry their source ledger and corpus. Hardware is named by topology only.

## 0. The bar and the byte budget (read this before any lever)

Shipped defaults (profile `--dense-fp8 --kv-fp8 --kv-split --expert-split 64 --spec`,
`runtime-manifest.json:79-93`): FP8 E4M3 dense prefill GEMMs (`wproj`/`wo`), NVFP4 `mxf4nvf4` MoE
prefill, KV-head split 4/4, compact/f16 hop return, DSpark spec, LoopCD available.

| rig | 8k pp / tg (tv) | 32k pp / tg (tv) | 250k pp / tg (tv) | source |
|---|---|---|---|---|
| 2× 70-SM, PCIe 5.0 x8/x8, no P2P, 16 GB host | 7,128 / 290 (3.37) | 7,833 / 184 (1.87) | 5,045 / 113 (1.74) | plan W2-1..4 |
| 2× 36-SM, PCIe 4.0 x8 + desktop x4 | 3,621 / 142 (3.12) | — | 2,041 / 64 spec, 53.5 plain | plan step 6 |

LoopCD hidden `--spec`: 7,828 pp / 197 tg @32k (0% pp cost); recommended (no spec): 6,958 / 114 @32k.

**Per-expert bytes (authoritative, `model_data.h:152-167`).** The task brief's "~4.5 MB NVFP4 +
~8.2 MB MXFP8 per visit" are **per-expert** sizes, not per-visit totals:
- NVFP4 expert (layers 0–19): w13 u8[2304,1152]=2.654 MB + w13_scale e4m3[2304,144]=0.332 MB +
  w2 u8[2304,576]=1.327 MB + w2_scale[2304,72]=0.166 MB = **4.479 MB**.
- MXFP8 expert (layers 20–23): w13 e4m3[2304,2304]=5.308 MB + scale u8[2304,72]=0.166 MB +
  w2 e4m3[2304,1152]=2.654 MB + scale[2304,36]=0.083 MB = **8.211 MB**.

Visits: 48 = layers 0–5 (6) + 6–17 ×3 (36) + 18–23 (6). NVFP4 visits = 44 (layers 0–19), MXFP8 = 4.
Full-attention visits = 8 (layers 5,11,17,23), KV_HEADS=8, HEAD_DIM=128, FP8 cache; sliding = 40, WINDOW=1024, BF16 ring.

**Plain decode (M=1) bytes per token, ONE card (the primary, which runs all 48 visits' dense + its expert half + its KV shard).** [INFERENCE, derived]

| term | bytes @250k | bytes @8k | derivation |
|---|---:|---:|---|
| full-attn KV read (K+V) | 2.048 GB | 67 MB | 8 visits × L × 4 heads × 128 × 1 B × 2; read once per KV head (`attn.cu:6-12`, GQA shares within the cluster) |
| sliding rings read | 168 MB | 168 MB | 40 × 1024 × 1024 ch × 2 B × 2 |
| routed experts (owned half) | 919 MB | 919 MB | E[owned]=64×8/128=4 per visit; 44×4×4.479 + 4×4×8.211 |
| dense wproj FP8 (+scales) | 954 MB | 954 MB | (40×8600 + 8×8664) rows × 2304 B |
| dense wo FP8 | 340 MB | 340 MB | 48 × 2304 × 3072 B |
| router bf16 + gates + norms | ~150 MB | ~150 MB | 48×128×2304×2 + 24 msgs visits' gate stacks |
| lm_head unembed FP8 | 461 MB | 461 MB | 200058 × 2304 B (`gemv.cu head()`, `rows.cu head_kernel<true>`) |
| **primary total** | **≈5.04 GB** | **≈3.06 GB** | |

Peak-bytes ceiling (bytes ÷ card GDDR rate): **250k ≈ 178 tok/s, 8k ≈ 293 tok/s** on the 70-SM rig;
**250k ≈ 89 tok/s, 8k ≈ 146 tok/s** on the 36-SM rig (448 GB/s). Measured plain: 93.7 @250k / 141.8 @8k
(70-SM, R-20261203-03 corpus) → **~53% / ~48% of peak**; 53.5 @250k (36-SM, plan step 6) → ~60%.
**Decode is NOT at the byte wall; it is at ~half the byte wall.** The gap is kernel efficiency, occupancy
and latency, not bytes. This contradicts the "~106 tok/s floor, ≤12% left" framing — see §5-C.

The second card runs only its expert half + its KV-shard attention (≈2.97 GB @250k → 3.3 ms peak); it is
**not the pacer**. The primary's dense+head+KV chain is. Any tg lever must shorten the primary chain or
move work off it.

## 1. PREFILL levers (ranked)

Chunk wall context: `prefill_chunk = 3072` (`include/oblinfer/generator.h:157`), capped by the sliding
key-tile table `kAttnMaxTiles=64 × kAttnKeyTile=64 → max_chunk ≤ 3072` (`kernels/prefill/prefill.h:19-20`,
`prefill.cpp:181-185`). Prefill is **eager** (no graphs; `prefill.cpp:66` BindDevice comment). Per chunk
@250k the wall is 3072/5045 ≈ 609 ms; @32k ≈ 392 ms.

| # | lever | mechanism (code) | gain band | cost | confidence | gate | kill condition |
|---|---|---|---|---|---|---|---|
| P1 | **Flash-prefill query-tile doubling (BR 128→256)** | `kernels/prefill/attention.cu:32` BR=NWARPS×16=128 rows/CTA (GQA-packed 3 heads → ~42.7 tokens). Each CTA re-streams its causal key prefix; KV bytes ∝ #row-tiles × L. At 250k: 72 tiles/head × ~251.5k keys × 16 KB/tile × 4 heads × 8 visits ≈ **148 GB/chunk/card → 166 ms @896** [INFERENCE]. BR=256 (16 warps, NT=512) halves row-tiles → ~74 GB → ~83 ms; Q regs/thread unchanged, smem unchanged, grid 36×4=144 CTAs (2 waves on 70 SMs). | **+8–15% pp @250k**, ~+1.5% @32k, ~0 @8k [INFERENCE] | M | med-high | `prefill_attention` FP64 oracle + ids parity; timed 250k/32k ×3 | register spill at NT=512 (ptxas), or 2-wave tail imbalance eats the byte saving |
| P2 | **MoE grouped-GEMM tile-rows retune (TR 64→128)** | `kernels/prefill/moe.cu:125-132` default TR=64 for T>512 (header comment says 128 — stale, §5-G). Tiles/expert = ceil(count/TR); count≈192 @3072. Weight bytes/card/visit = 64 experts × ceil(192/TR) × expert-size. TR=64→3 tiles: NVFP4 44×860 MB=37.8 GB + MXFP8 4×1.578 GB=6.3 GB ≈ **44 GB/chunk → 49 ms**. TR=128→2 tiles: ×2/3 ≈ 29 GB → 33 ms. Compute is NOT the bound: 9.36 TFLOP/chunk ÷ 814 TF/s (mxf4nvf4 measured, qwen35moe P5a probe) = 11.5 ms ideal. This is a **byte** lever (the qwen38 physics lesson: 63.1 TF/s sustained = 100% of best tile is not lever-reachable, `plans/20261203_beat-llamacpp_lever-portfolio.md:127`). | **+2–4% pp @32k/250k** [INFERENCE] | S (env `OBLINFER_MOE_TILE_ROWS=128` exists) | med | `prefill_moe` bitwise + timed ×3 | TR=128 forces occ-1 (`Fp4Cfg<128>::SMEM` 56320 > 50688, `wgemm.cu:387-399`) → half occupancy loses more than the byte saving; partial-tile fill drops to 75% |
| P3 | **FP8/FP4 coverage gaps: tails + MXFP8 MoE + router/gates** | (a) FP8 dense gated `T>=64 && T%16==0` (`prefill.cpp:497,599`); NVFP4 MoE gated `T>=32` (`prefill.cpp:630`). Last-chunk tails below those fall back to BF16 dequant (`dequant_rows` materializes 8664×2304 bf16 = 39.9 MB scratch + GEMM). (b) **MXFP8 experts (layers 20–23) never take the FP4 path** (`use_fp4` requires `fmt==NVFP4`); they run the BF16-decode `wgemm_kernel<1>` at ~102 TF/s f16 rate. (c) router GEMM always BF16 (`prefill.cpp:673` `router_bf16`), gate GEMMs BF16 (`gates` lambda). | tails: **<1% pp** (one chunk); MXFP8 native `mxf8f6f4` MMA: **+0–2% pp** (bytes already FP8 on DRAM, only decode-instruction/opcode relief; staging-bound per qwen35moe FP4-tile 0.97× lesson); router/gates FP8: **<0.5%** (N=128/64 tiny) [INFERENCE] | S (tails) / M (MXFP8 MMA) | low-med | `prefill_moe`/`prefill_rows` + multi-slice quality gate for any new quant arm | MXFP8 MMA is bandwidth-neutral (DRAM bytes unchanged) → null if staging-bound; tails only matter for prompts that end mid-chunk |
| P4 | **KV-write / ring-scratch traffic** | Full visits write FP8 KV directly in `attn_prep` (`rows.cu:130-140`, `out_fp8`): T×4×128×1×2 = 3.1 MB/visit/card → 25 MB/chunk (negligible). Sliding visits: `ring_gather` reads 4.2 MB ring + writes (1024+T)×1024×2×2 = 16.8 MB scratch; attention reads scratch; `ring_update` writes 4.2 MB back ≈ 42 MB/visit × 40 = 1.7 GB/chunk → ~2 ms [INFERENCE]. Scratch fits L2 (48 MB) so attention re-reads are mostly L2 hits. | **~0–1% pp** [INFERENCE] | S | low | timed chunk | already small; not worth a rewrite |
| P5 | **EP hop wire after xm NVFP4 — what dominates now** | xm forward hop is FP4 codes+scales = T×(H/2+H/16) = **3.98 MB @3072** (3.55× less than bf16 14.16 MB; `prefill.cpp:219-222,630-645`). The **return** now dominates: default `HopReturn::F16` (`prefill.cpp:97-109`) → GPU1 partial-combines its shard to FP16 [T,H] = **14.16 MB/visit × 48 = 680 MB/chunk**, sub-batched 8 parts D2H‖H2D. At the measured ~29 GB/s link (R-20261203-01) that is ~0.49 ms each way, ~0.5–1 ms exposed/visit → 24–48 ms/chunk. KV-split packet (`full_attn_split`, `prefill.cpp:1159-1274`): in T×4332×2 = 26.6 MB + out 9.4 MB per full visit ×8 = 288 MB/chunk, partly overlapped. Work lists ~0.4 MB. | return FP8 E4M3 [T,H] (7.08 MB, 2× less) or NVFP4 (3.98 MB, 3.55× less): **+2–5% pp @250k** [INFERENCE] | M | med | `prefill_moe` combine gate + multi-slice quality (f16→fp8/fp4 is a new lossy rung) | partial-sum values are small/signed; FP4 block-scale error on the combine may flip near-ties → quality gate FAIL; hop exposure already ~8% post-compaction (handoff §7.2) so the ceiling is bounded |
| P6 | **Chunk-size retune (3072 chosen pre-NVFP4)** | Upward (4096/6144) needs `kAttnMaxTiles` ≥ 80/112 (kernel cap, not VRAM-only) AND ~+0.8–1 GB scratch → **OOM at 262k** (primary residency 15.16 GB, R-20261203-02). Downward (2048) frees VRAM but worsens MoE tile fill and doubles hop count/token. NVFP4 xm + f16 return already cut the per-chunk hop cost that motivated 3072. | **~0–2% pp**, fit-gated [INFERENCE] | M | low | 262k fit re-derive + timed | upward OOMs; downward loses amortization — 3072 stays near-optimal under the fit constraint |
| P7 | **Prefill pipelining / graphs / dual-card expert-half overlap** | Expert-half overlap **already shipped**: `expert_split_hop` streams xm during router/topk/route and runs GPU0's half concurrent with GPU1 (`prefill.cpp:630-700,966-1090`). Next-visit overlap **KILLED** (consumer = next visit's first mix reads `y2_`, R-20261203-02 strike 1). Prefill CUDA graphs **KILLED** (R-20261203-01 kill list; eager BindDevice + dynamic T/pos0). | 0 (shipped/killed) | — | — | — | do not re-propose without new evidence |

### Prefill physics floor (why pp headroom is ~2×, not 10×) [INFERENCE]
Per chunk @32k, one card: MoE weights ~44 GB (TR=64) + dense weights 1.3 GB + activation re-reads
(proj/act/down/combine/rel_logits/mix/conv ≈ 50 GB) + full-attn KV re-read ~10.5 GB ≈ **~106 GB → ~118 ms
@896**; compute (dense FP8 7.93 TFLOP ÷ 204 TF/s ≈ 39 ms + MoE 11.5 ms + attn ~8 ms) overlaps. Measured
chunk 392 ms → ~2–3× above a bytes+compute floor. The dominant residual is **activation re-read per
weight-row-block** (the qwen38 A-resident class, portfolio:127-135) and small-kernel latency, not wire.
The honest pp ceiling is a **named kernel project** (A-resident grouped tile + wider flash query tile),
not a hop-schedule tweak. P1 is the cheapest real piece of it.

## 2. DECODE levers (ranked)

Round anatomy (spec, 250k, R-20261203-03 corpus): round ≈ 25.7 ms (93.7 tg, 1.41 tv → 2.41 tok/round),
verify ≈ 15 ms, plain token ≈ 10.7 ms. EP verify = host width readback + `graphs_[m]` replay
(`spec.cpp:252-266`); the step graph holds GPU1 hop children (`decoder.cpp:617-698`).

| # | lever | mechanism (code) | gain band | cost | confidence | gate | kill condition |
|---|---|---|---|---|---|---|---|
| T1 | **Full-attn decode grid occupancy (second grid axis)** | `attn.cu:1237` grid = (CS, head_count); CS=8 (16 invalid on both rigs, `attn.cu:1250-1253` probe comment), head_count=4 under kv-split → **32 blocks on 70 SMs (46%)**. M=1 streams 16–32 KB/block in flight (`attn.cu:38-42`) → ~0.5–1 MB total, marginal BW. Real-corpus plain depth delta 250k−8k = 10.7−7.05 = **3.65 ms for ΔKV 1.98 GB/card → 542 GB/s = 61% of peak** [INFERENCE from R-20261203-03 rows]. Add a key-split grid axis (grid.z) with cross-block partial reduce through the existing workspace (flash-decode style) → 64–128 blocks. On the 36-SM rig 32 blocks ≈ 89% occupancy → lever helps the 70-SM rig far more. | **+8–15% tg @250k on 70-SM**, ~+2–4% @8k, ~0–3% on 36-SM [INFERENCE] | M | med | `kernels_attn` FP64 oracle + ids-at-depth flip measure + timed ×3 | re-opens portfolio I2 KILL — see §5-E for the new evidence; kill if the marginal-BW delta is actually hop/latency not attention (needs one nsys per-kernel row) |
| T2 | **Context-aware / adaptive lookup drafter** | `spec.cpp:170-245` lookup (OBLINFER_LOOKUP=1, greedy) overrides DSpark whenever a 3-gram suffix matches; measured **+21% @250k / −20% @8k** (R-20261203-03). It displaces DSpark's better drafts at short ctx. Policy: keep DSpark when its leading conf > threshold (verify_width would pick ≥4), use lookup only when DSpark conf is low AND the match span is long; or depth-gate (ctx>128k). Host-side only. | **keep +21% @250k, remove −20% @8k → default-on candidate** [INFERENCE] | S | med-high | acceptance + tok/s at 8k/32k/250k real corpus; ids-safe (verify checks equality) | mixed-corpus acceptance drops below DSpark-only; handoff §7.5 already names the hybrid policy |
| T3 | **Lookup width promotion (conf=0 → width 2 today)** | `spec.cpp:240-248` pads lookup proposals with `conf=0`; `override_draft` copies conf verbatim (`drafter.cpp:349-352`); `verify_width_of` (`model_kernels.cu:195-202`) then picks the **smallest width ≥ lead+1 = 2**. So a 7-token context copy is verified at width 2 (2 tok/round max). Setting lookup conf high (copies are deterministic; acceptance still by equality) promotes to width 8 → up to 8 tok/round at ~15 ms vs 2 tok/~11 ms. | **up to +50–100% tg @250k on repeat-heavy code** [INFERENCE, high variance]; ~0 on prose (no match) | S | low-med | acceptance + tok/s on repeat-heavy AND prose corpus; width-8 waste when copy is wrong | wrong-copy rounds cost ~+4 ms vs width 2; on non-repetitive text the promotion never fires (no match) so it is safe-but-null there |
| T4 | **2-card vocab-split lm_head** | head = 461 MB FP8 GEMV on the primary per token (`gemv.cu head()`, 12504 blocks M=1). GPU1 is idle during the head phase (its expert half finished). Split unembed rows 50/50; GPU1 computes half, returns [M,V/2] fp32 ≈ 400 kB @M=1 (~14 µs/link). Row-parallel split keeps each row's reduction order → **bitwise-identical logits**. Primary saves ~230 MB → ~0.26 ms peak, ~0.4 ms realistic. | **+3–5% tg @250k, +5–7% @8k** [INFERENCE] | M | med | logits bitwise gate + residency/fit + drafter shortlist gather (`short_head_` rows from `w.unembed`) must reach both shards | VRAM: primary −230 MB / second +230 MB (second has room); touches residency + drafter; spec accept reads full [m,V] logits → merge before argmax |
| T5 | **Native mxf4nvf4 decode MoE (vs decode-to-bf16-in-registers + bf16 mma)** | `kernels/moe/moe.cu:150-230` streams FP4 codes+scales from DRAM, decodes to bf16 in registers (`cvt.rn.f16x2.e2m1x2` + hmul2 + factor), products on `mma.m16n8k16.bf16`. **DRAM bytes are already FP4** — native `mxf4nvf4.m16n8k64` removes the decode instructions and 4× fewer MMAs, but **does not reduce DRAM bytes**. At M=1 the kernel is bandwidth-bound (comment: 89% DRAM microbench, `moe.cu:18-20`); M=8 verify dedups experts so weight traffic = M=1. | **bandwidth-neutral at M=1; +0–12% on the MoE kernel only if issue-bound** (89%→100% ceiling) → **~+1–3% tg** [INFERENCE] | M | low | `kernels_moe` FP64 oracle + per-kernel nsys (is it issue- or DRAM-bound in situ?) | if in-situ DRAM% is already ~89 (microbench claim), the decode-instruction relief buys ~nothing; the portfolio's "32% DRAM" is a stale/contaminated attribution (§5-D) |
| T6 | **L2 persistence / hot-expert pinning across loop passes** | Layers 6–17 ×3 re-read the same layer's experts at passes 2/3, but `WEIGHT_L2 = Evict::first` (`moe.cu:73-74`, `gemv.cu:58`) deliberately evicts weight lines first; ~540 MB/card streams between passes ≫ 48 MB L2 → **no reuse today by design**. Router-bias popularity could pin a hot subset evict-last. Negative prior: gates/router (70 MB) evict-last made the step **~2% slower** (`l2.cuh:11-13`). | **0 to +5% tg**, low confidence [INFERENCE] | M | low | timed step + acceptance; per-expert popularity profile | pinning evicts KV rings/activations → sliding attention slows (the documented −2% class); routing differs per pass so overlap is data-dependent and may be ~0 |
| T7 | **FP4 KV at depth (quality-gated)** | KV is FP8 E4M3 (`--kv-fp8`). FP4 (E2M1 + block-16 ue4m3) halves KV bytes: decode KV term 2.048→~1.15 GB/card → ~1 ms saved → **+10% tg @250k**; prefill attn KV re-read 148→~83 GB → stacks with P1. | **+8–12% tg @250k, +5–10% pp @250k** [INFERENCE] | L | low | **multi-slice real-model PPL/KL/top-1/top-5 + spec acceptance** (`test_prefill_quality.cpp` machinery, L-20261204-01); bounded softmax error | W-20261204-01 mechanism transfers: softmax amplifies q/k error; the inkling NVFP4 gate measured **MoE expert weights, a different tensor class**. K error → attention-score error → near-tie flips. Reopen only on a real-model gate, not the MoE gate |
| T8 | **Verify-step graphing under EP / switch** | EP verify already replays `graphs_[m]` (one launch, hop children). The `cudaGraphCondTypeSwitch` wrapper SIGSEGV'd at instantiate on CUDA 13.3 (L-20261202-03). **Not an upstream bug fixed in 13.4/13.5**: the CUDA Programming Guide (v13.5) §4.2.4.2 *Conditional Node Body Graph Requirements* states **"The graph's nodes must all reside on a single device."** The EP step graph contains cross-device child nodes → invalid inside a conditional body by documentation. Toolkit here is nvcc 13.5.37; serving manifest pins 13.4.92. The width-readback host sync (~4 B D2H + event) is ~0.05% of a 25.7 ms round. | **~0** (the remaining sync is negligible; the switch is unsupported, not buggy) | — | high (doc-cited) | — | do not re-attempt the switch; the single-device body rule is documented, cite §4.2.4.2 |
| T9 | **PDL chain depth / hop round reduction** | PDL is pervasive (`pdl.cuh`, gemv/moe/attn trigger-after-wait; captured as programmatic edges). Decode hop already FP32 partial-sum return (9.2 KB @M=1, 73.7 KB @M=8, 4× less than per-slot rows; `decoder.cpp:617-698`, `moe.cu MODE 2`). Further round reduction: the 48 expert hops + 8 KV hops are data-serial (mix→attn→proj→mix→router→moe→conv). Scout's "PDL edges vs ordinary graph edges" unpriced; `--cuda-graph-trace=node` breaks upload (instrumentation dead, R-20261203-01). | **≤2% tg**, measurement-blocked [INFERENCE] | M | low | needs a working graph-trace or per-kernel nsys | hop bytes already minimal; latency ~27 µs/round-trip × 48 ≈ 1.3 ms is the floor, partly overlapped |

### Decode ceiling math, BOTH rigs (bandwidth-claim discipline) [INFERENCE]
- **70-SM rig (896 GB/s, 48 MB L2, 70 SMs):** primary 5.04 GB/token @250k → 5.62 ms → **178 tok/s peak ceiling**; measured plain 93.7 → 10.67 ms → **472 GB/s effective = 53%**. @8k: 3.06 GB → 3.42 ms → 293 ceiling; measured 141.8 → 7.05 ms → 434 GB/s = 48%. Attention runs 32 blocks/70 SMs → occupancy-starved (T1).
- **36-SM rig (448 GB/s, 32 MB L2, 36 SMs):** primary ≈5.03 GB/token @250k (expert-split 72 → 4.5 routed/visit) → 11.2 ms → **89 tok/s peak ceiling**; measured plain 53.5 → 18.7 ms → **269 GB/s = 60%**. @8k: ~3.05 GB → 6.8 ms → 146 ceiling. Attention 32 blocks/36 SMs ≈ 89% occupancy → **not** occupancy-starved; T1 buys little here. The 36-SM rig's gap is small-kernel latency + the desktop x4 link on the second card.
- Spec tg = (acceptance+1) / round_time. At 250k acceptance is **text-dependent, not depth-degrading** (R-20261203-03: 1.41–3.0 non-monotone). The 113 tg (1.74 tv) bar vs 93.7 (1.41 tv) is a corpus difference, not a regression. DSpark +77% @8k, ~0% @250k on the probe corpus.

## 3. CROSS-CUTTING: what transfers from qwen38 / qwen35moe, and what does not

| source win | transfers to inkling? | why |
|---|---|---|
| qwen35moe batched verify (`step_batch` n=1..8, `batch_verify_mma_kernel`) | **already present** | inkling decode kernels are M=1..8 templated (`moe.cu`, `gemv.cu`, `attn.cu`), verify widths {2,4,8}. The qwen35moe "batch kernels at n=1" lever was KILLED (0.80×, lever-map #5); inkling's M=1 path is already a dedicated CUDA-core GEMV. Nothing new. |
| qwen38/qwen35moe tensor-core attention (MMA verify, kAttnMma drafter) | **partial, low value** | inkling decode attn M>1 is already tensor-core (`attn.cu:44-58` mma m16n8k16 bf16/fp16). M=1 is scalar (half-warp/key, xor-shuffle). MMA at M=1 pads 3 q-rows to 16 → 5× waste; at depth attn is bandwidth-bound (KV bytes unchanged) → no byte win. The qwen35moe n=1-FFMA-at-35-cols finding is pack-specific (their splits bug); inkling's M=1 attn is bytes/latency-bound, not column-count-bound. |
| qwen35moe 2-card vocab-split lm_head (Megatron) | **YES → T4** | inkling head is a 461 MB FP8 GEMV on the primary; row-parallel split is bitwise-safe and the second card is idle during the head. Direct transfer. |
| qwen38 4-chunk pipelined DMA BF16 allreduce ring (`post_sum_bf16_dma`) | **NO** | inkling EP is scatter/combine over pinned-host staging (no P2P), not allreduce; the f16 partial-combine return + 8-part sub-batch overlap is already the analog. The qwen38 "wire transport 9.4→29 GB/s" fence fix is pack-specific — inkling already measures 29 GB/s (portfolio audit:173). |
| qwen38 A-resident tile rewrite (activations re-read per row-block) | **concept YES, project L** | inkling `wgemm` re-reads activations per n0 block (18×); the NVFP4 path pre-quantizes to FP4 (3.55× smaller) and L2 catches tile-local re-reads, so the residual is smaller than qwen38's. An A-resident grouped tile (whole A tile in smem, stream all N columns) is the named kernel project behind the pp floor (§1). TM=32 FP4 A-tile 41.5 KB + weight ring 33.8 KB = 75.3 KB fits smem at occ-1; TM=64 (116.7 KB) does not. Not a lever row. |
| qwen35moe P5a native e4m3 QMMA dense prefill | **already present** | inkling ships cuBLASLt FP8 E4M3 dense (`gemm.cpp run_fp8`, "~3.8× BF16 rate"), which uses native QMMA internally. |
| qwen38 wide-chunk `fill_cache_batch` drafter fill | **already present** | inkling drafter large commits run cuBLASLt pieces ≤1024 (`drafter.cpp run_commit`); small commits are graph-captured. |
| qwen35moe chunk-512 retune | **constraint differs** | inkling chunk is capped at 3072 by `kAttnMaxTiles`, not by a cuBLASLt M-cap; retune is fit-gated (P6), not a free +6–19%. |

## 4. Killed / dead-idea table (considered, why dead, cite)

| idea | verdict | why | cite |
|---|---|---|---|
| Next-visit hop overlap (prefill) | KILL | consumer = next visit's first mix reads `y2_`; the overlap window is the consumer | R-20261203-02 strike 1 |
| GPU1 partial combine, exact [T,H] return | KILL as *exact/bitwise*; **f16/f32 shipped** | ordered fp32 fold seeded at k=0; exact combine gate 0.0/0.0. The lossy f16/f32 partial-combine return IS the shipped default (quality-gated) — the kill-pool line "<T,H> returns of any dtype" is stale | R-20261203-02 strike 3 vs `prefill.cpp:97-109` (§5-A) |
| Slot-owns duplicate expert residency | KILL | needs 13.8 GB/card — impossible on 16 GB | R-20261203-02 kill-pool |
| CS=16 decode attention cluster | KILL | `cudaErrorInvalidClusterSize` on both 70-SM and 36-SM rigs; probe falls back to 8 | `attn.cu:1250-1253`, R-20261203-01 |
| EP verify `capture_switch` | KILL (documented, not a bug) | conditional body must be single-device; EP step has cross-device children | L-20261202-03 + CUDA PG 13.5 §4.2.4.2 (T8) |
| Prefill CUDA graphs | KILL | eager BindDevice, dynamic T/pos0; scout kill list | R-20261203-01 |
| `spec_threshold` retune | KILL | device already picks m=8 when conf high; acceptance is text not threshold | R-20261203-01 |
| Verify width > 8 | KILL | expert uniqueness does not amortize; M=8 dedup already shares weight traffic | R-20261203-01 |
| Drafter / LM-head onto GPU1 (whole) | KILL as posed | serial in the round by data dependency (but vocab-split head T4 is row-parallel, different) | R-20261203-01, portfolio I5 |
| Expert RAM offload / moe-cache | KILL | experts ALL resident VRAM (6.9 GB/card); llama.cpp moe-cache is their host-RAM fallback, not an advantage; WONTDO standing | portfolio I6, W-20261124-02 |
| Single-GPU load | KILL | weights 19.5 GB exceed one 16 GB card; host RAM cannot take spill | WONTDO, AGENTS.md |
| NVFP4 on attention/KV planes without a gate | KILL as default | softmax amplifies q/k error; MoE gate is a different tensor class (T7 may reopen ONLY on a real-model KV gate) | W-20261204-01 mechanism |
| bf16 exchange wire (decode) | KILL on physics | round is latency-bound (22.3→22.9 µs flat in payload); dtype cannot halve it | qwen38 R-20261204-01 F5, todo/20261128 |
| "316 tg near ceiling" / "acceptance degrades with depth" | RETIRED | 316 was a repeat-fill corpus artifact; acceptance is text-dependent non-monotone | R-20261203-03, handoff §3 |

## 5. Ledger-vs-code contradictions (stale claims found)

- **A. "<T,H> returns of any dtype" kill-pool is stale.** R-20261203-02 strike-3 KILL and its kill-pool
  line forbid [T,H] returns; the shipped default IS `HopReturn::F16` [T,H] partial-combine
  (`prefill.cpp:96-109`, Wave-1 step 2 `22660ff`), quality-gated. The kill was re-opened and shipped;
  the review's kill-pool line was never amended.
- **B. "zero-idle pp ceiling ~4670 @250k" is falsified by shipped code.** R-20261203-02 / handoff §7.2
  cite ~4670 (+72%) as the kernel-bound ceiling; Wave-2 shipped **5045 @250k**, above it. The ceiling was
  computed pre-FP8-dense/NVFP4-MoE; those changed the kernel floor. Do not reuse 4670.
- **C. "~106 tok/s decode floor, experts 8.3 GB/token over two cards, ≤12% left" overcounts expert bytes.**
  R-20261203-03 Physics: code-derived plain M=1 expert bytes = **1.84 GB over two cards** (0.92/card, §0),
  not 8.3. The 8.3 GB figure matches **M=8 verify** unique-expert bytes (~4.3/card, portfolio:155). The
  floor conflates verify-round bytes with plain-token bytes. Plain peak-bytes ceiling ≈ **178 tok/s**
  (70-SM), measured 93.7 = ~53% → tg headroom is kernel efficiency, potentially large, not ≤12%.
- **D. Portfolio "inkling tg expert GEMV at ~32% DRAM, 20.6 ms/round" is contaminated.** It rests on the
  invalidated 316 tg repeat-fill row, and attributes the whole context-independent round time to expert
  bytes alone (4.3 GB ÷ 20.6 ms) — the L-20261129-01 error class (one kernel's bytes over a whole-round
  time). `moe.cu:18-20` claims 89% DRAM for the decode MoE design. Both cannot be the same kernel's
  in-situ rate. Needs a fresh per-kernel nsys row, not a ledger number. T5's band is bounded by this
  uncertainty.
- **E. Portfolio I2 KILL "attn AT the wall, +8–15% arithmetically impossible" used the invalid corpus.**
  Its premise: depth delta of the whole round 2.6 ms ≈ KV DRAM floor 2.8 ms. Real-corpus plain delta
  250k−8k = 3.65 ms for ΔKV 1.98 GB/card → **542 GB/s marginal = 61% of peak**, and the grid is 32 blocks
  on 70 SMs. Attention is NOT at the wall on the 70-SM rig. T1 re-opens I2 with this new arithmetic; the
  kill still holds on the 36-SM rig (32/36 ≈ 89% occupancy).
- **F. tg rows are corpus-pinned, not regressions.** Handoff §3 "93.7/93.7 (1.41 tv)" vs the task bar
  "113 (1.74 tv)" is the text-dependence of acceptance (R-20261203-03), not a code regression. Always
  name the corpus when quoting tg.
- **G. Stale code comments (cosmetic, but they mislead lever pricing):**
  - `prefill.h:41-42` "this device's 5 heads and the second device's 3" and `prefill.cpp:38` "the second
    device's 3 full-attention KV heads" and `decoder.cpp` "8, or 5 with --kv-split" and `runtime.cpp`
    "no room for 3/8" — all predate `KV_SPLIT_SECOND_HEADS=4` (`model_data.h:68`); the split is **4/4**.
  - `prefill.h:164-165` moe_tile_rows "32 for small chunks … 128 otherwise" — code returns **64** for
    T>512 (`kernels/prefill/moe.cu:131`).
  - `prefill.h:120-122` attention "Q.K in BF16 MMA" — code converts Q to FP16 and uses `mma_f16`
    (`kernels/prefill/attention.cu`, bf16x2_to_half2 + mma_f16); FP32 accumulation kept.
  - `pdl.cuh:27-30` references `hot_gate_up`/`hot_down`/a "CPU tier" — no such kernels exist in inkling
    (ported fngine comment).

## 6. Shortlists

### Top-3 pp
1. **P1 flash-prefill BR 128→256** — +8–15% pp @250k [INFERENCE]. *Plan: add a 16-warp/512-thread BR=256
   variant of `attn_kernel` behind an env flag, FP64-oracle + ids parity, timed 250k/32k ×3; flip if
   ≥+5% at 250k with no 32k regression.*
2. **P2 MoE tile-rows 64→128 A/B** — +2–4% pp [INFERENCE]. *Plan: run the existing
   `OBLINFER_MOE_TILE_ROWS=128` arm vs default at 32k/250k ×3 with `prefill_moe` bitwise; ship only if
   occ-1 does not eat the byte saving (one bench decides).*
3. **P5 hop return FP8/NVFP4 [T,H]** — +2–5% pp @250k [INFERENCE]. *Plan: add an FP8 E4M3 partial-combine
   return rung to `moe_combine_shard_*`, multi-slice quality gate (f16→fp8 is a new lossy rung), timed
   250k; keep f16 default if the gate flips near-ties.*

### Top-3 tg
1. **T1 full-attn decode key-split grid axis** — +8–15% tg @250k on the 70-SM rig [INFERENCE]. *Plan: add
   grid.z key-splits with workspace partial reduce to `attn_decode_kernel` M=1, FP64 oracle +
   ids-at-depth flip measure + timed 250k/8k on both rigs; re-opens portfolio I2 on the §5-E arithmetic.*
2. **T2+T3 adaptive lookup drafter + width promotion** — keep +21% @250k, remove −20% @8k, up to
   +50–100% on repeat-heavy code [INFERENCE]. *Plan: host-side policy in `spec.cpp` (use lookup only when
   DSpark conf low AND match long; promote lookup conf to verify width 8), acceptance + tok/s at
   8k/32k/250k on repeat-heavy AND prose corpora; ids-safe by equality verify.*
3. **T4 2-card vocab-split lm_head** — +3–5% tg @250k, +5–7% @8k [INFERENCE]. *Plan: split unembed rows
   50/50 in residency, shard the head GEMV, return [M,V/2] fp32 over the idle second card, merge before
   argmax; logits bitwise gate + drafter shortlist gather reachability + fit re-derive.*

**Do not fund** (bandwidth-neutral or killed): native mxf4nvf4 decode MoE as a byte lever (T5 — bytes
already FP4), L2 hot-expert pinning against the evict-first design (T6 — negative prior), EP verify
switch (T8 — documented single-device rule), chunk upward retune (P6 — OOM), any hop-schedule rework
past the shipped compaction/f16 return (P7 — exposure already ~8%).