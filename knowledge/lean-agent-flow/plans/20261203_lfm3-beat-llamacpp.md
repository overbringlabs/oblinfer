---
id: P-20261203-01
date: 2026-12-03
status: active
areas: [lfm3, serving, gpu, kernels]
question: Beat llama.cpp on LFM3-1.7B Q8_0 pp and tg on the 5060 Ti
---

# Beat llama.cpp on LFM3-1.7B Q8_0

Isaak 2026-12-03: keep pushing; refuse "cannot". Prior review (R-20261202-01)
killed *copying llama's leftovers as the 92→155 closer*. It did not kill the
mission. The 155 row is **64% of DRAM spec**, not the floor.

## Ceiling (corrected)

Q8 file 1.846 GB. 5060 Ti spec 448 GB/s. KV at the measured tg row is 15 MB (ignore).

| | GB/s | tok/s at 1.846 GB |
|---|---:|---:|
| spec DRAM | 448 | 243 |
| 90% spec | 403 | 218 |
| 80% spec | 358 | 194 |
| llama Q8 tg128 | 287 | **155** (64% spec) |
| isolated q8_gemv (L2-warm single matrix) | 238–271 | 129–147 — **wrong ceiling** |
| engine graph @400 | 169 | **92** (38% spec) |

Original pack bar still stands: **engine ≥ 180–215 Q8 tg** (80–90% of spec).
llama at 155 leaves 36% of spec on the table. Isolated 271 is a warm-cache
microbench of one tensor; a 1.85 GB step is a cold stream through 32 MB L2.

## What we will not cargo-cult

Copying mmq into `step()`, mega-step, q8-KV-as-the-155-story. Those stay dead
(R-20261202-01). Quantize-once and PDL stay as *kernel-quality* tools after
nsys, not as 4.4 ms closers on paper.

## Attack order (one change per experiment)

| # | Step | Write-set | Depends | Status |
|---|---|---|---|---|
| 0 | Recalibrate ceiling; claim the 180–215 bar | this plan | — | DONE |
| 1 | Measure copy BW on GPU0 (do not trust 448) | /tmp/lfm3-bw.log | 0 | DONE — cudaMemcpy ~176 GB/s is the copy engine; clocks idle at 7 GHz mem |
| 2 | Re-bench llama Q8 tg128 + engine graph @400 (same card, same hour) | /tmp/lfm3-beat/*.log | 1 | DONE |
| 3 | nsys llama decode and engine bench; `--cuda-graph-trace=node` | /tmp/lfm3-beat/*.nsys-rep | 2 | DONE |
| 4 | Hill-climb `q8_gemv` for **cold** streams on sm_120 (occupancy, x in smem, quantize-once as ILP) | `native/src/arch/lfm3/kernels/quant/**` | 3 | DONE — qonce default. w4 killed (lost on 2048-col). e2e 93→121 eager |
| 5 | Drain tails (PDL) only after gemv GB/s matches llama | lfm3 decoder + gemv | 4 | DONE — LFM3_PDL=1 is +0 (126.1 vs 125.9). Leave opt-in. |
| 6 | Fold tiny rms/add/swiglu into GEMV epilogue only if nsys says they are ≥10% | lfm3 decoder | 5 | KILL for now (engine tiny = 5% of kernel time) |
| 7 | T-row prefill driver (pp). Separate slice | lfm3 prefill | 3 | DONE: packed groups + batched attn/rms. extra-id 34034=34034, ids 64/64. pp512 **448 tok/s** (was 318). M=4 gemm still occupancy-capped (M=8 192, M=16 81). |
| 8 | K-tiled / 128×8 mmq | `q8_gemv.cu` | 7 | KILL — acc[BX] occupancy still dies; mmq uncoalesced W 102 GB/s. Wrong metric was GB/s: M=8 @189 GB/s is faster per token than M=4 @329. |
| 9 | kPrefillM=8 on the old full-x-smem gemm | decoder.h + smem opt-in | 7 | DONE. extra-id ok. pp512 **510 tok/s** (was 448). FfnDown 69 KB needed opt-in (160 KB setAttribute failed on 5060 Ti ~99 KB cap). |
| 10 | Batch leftover per-m add/swiglu/emb/rms | decoder.cu | 9 | DONE. extra-id ok, ids 64/64. pp512 **548 tok/s** (was 510). |
| 11 | Fuse residual rms+add in launch_step | decoder.cu | — | KILL. extra-id ok, ids 64/64. eager 119.6→118.3, graph 110.9→112.6, pp 548→542. +0. Reverted. |
| 12 | s8 mma.sync.m16n8k32, kPrefillM=32 | q8_gemv.cu + decoder.h | 10 | DONE. pp512 **1258**. |
| 13 | kPrefillM=64 | decoder.h | 12 | DONE. extra-id ok, ids 64/64. pp512 **1807 tok/s** (was 1258). MMA still 2× W re-read (BX=32). |
| 14 | MMA BX=64 (one W pass at M=64) | q8_gemv.cu | 13 | KILL. acc[16] occupancy: M=32 103k→69k tok-equiv. M=64 50.8 GB/s ≡ two BX=32 passes. Reverted. |
| 15 | MMA BY=128 × 512 thr | q8_gemv.cu | 13 | KILL. M=32 103k→73k tok-equiv (reg/occupancy). |
| 16 | cp.async double-buffer W | q8_gemv.cu | 13 | DONE. M=32 103k→154k tok-equiv. extra-id ok, ids 64/64. pp512 **2478 tok/s** (was 1807). |
| 17 | kPrefillM=128 | decoder.h | 16 | DONE. extra-id ok. pp512 **2576 tok/s** (was 2478). |
| 18 | Prefill attn: 8 queries × 4 GQA heads share KV tiles | attn.cu | 17 | DONE. extra-id ok. pp512 **2673 tok/s**. nsys: MMA 80% of pp (153 ms), this attn 10 ms. |
| 19 | MMA K-stage 256 | q8_gemv.cu | 16 | KILL. M=32 154k→112k tok-equiv. |
| 20 | MMA smem row pitch +16 B | q8_gemv.cu | 18 | DONE. Row stride 128 B = 32 banks → 8-way conflicts on every fragment load. M=64 tok-equiv 148k→220k. extra-id ok. pp512 **3363 tok/s** (was 2673). |

## Live llama bar (same box, same hour, `llama-bench -fa 1 -ngl 99`, build f6d944f6d)

| test | llama | engine | gap |
|---|---:|---:|---:|
| pp512 | **15124 ± 2196** | 10456 (GPU1) / 7163–9114 (GPU0, desktop) | 1.45× |
| tg128 | **199.80 ± 0.58** | 164.5 (GPU1) / 121.6–141 (GPU0, desktop) | 1.21× |
| tg graph @400 | — | 168.5 (GPU1) | — |

GPU0 is now a bad instrument (desktop): the same HEAD build reads 121.6–141.1 tg and 7163–9114 pp
within minutes. GPU1 is stable to ~1%. Report GPU1 unless a run is swapped and repeated.

The 163 tok/s tg bar quoted earlier in this file was stale. Re-measured 2026-12-03 with
`llama-bench -p 0 -n 128 -r 3 -fa 1 -ngl 99` on both cards.
| pp2048 | **17020 ± 997** | (not yet run) | — |

Traffic identity found 2026-12-03: total pp weight traffic = (tokens / BX) × model_bytes,
independent of chunk size. At BX=32 and 512 tokens that is 26 GB vs the model's 1.65 GB —
the pp wall is W amplification, not MMA issue rate. BX is therefore the knob, and it trades
against occupancy: 32→3534, 64→4068, 128→3080 tok/s (acc[8] / acc[16] / acc[32]).
Also landed: `ldmatrix.x4/.x2` fragments (neutral), M-tile-major grid for L2 reuse (+5%),
non-volatile MMA asm (neutral).

| 21 | MMA BX 32→64→128 | q8_gemv.cu | 20 | BX=64 WON (pp512 3534→4068, gated 3778). BX=128 KILL (3080, acc[32]). |
| 22 | ldmatrix A/B, grid M-tile-major, non-volatile MMA | q8_gemv.cu | 20 | DONE. ldmatrix neutral, grid +5%, asm volatile neutral. |
| 23 | Pre-quantize activations once per GEMM (llama `quantize_q8_1`) | q8_gemv.cu + decoder | 21 | DONE. Every row tile was re-quantizing the same x (32 divides/thread/stage). A/B: M=64 216k→405k tok-equiv. extra-id ok, ids 64/64. pp512 **6995 tok/s** (was 3778). |
| 24 | MMA BX=128 with pre-quantized x | q8_gemv.cu | 23 | DONE (it lost at step 21 under in-kernel quantization). tiles_m=1 at kPrefillM=128. extra-id ok, ids 64/64. pp512 **8258 tok/s**. |
| 25 | kPrefillM=512 (whole prompt, one chunk) | decoder.h | 24 | DONE. tiles_m=4 launch adjacent, so the 4 M-tiles share W through L2 — the only way to beat the tokens/BX traffic identity without acc[64]. extra-id ok, ids 64/64. pp512 **9226–9538 tok/s**. |
| 26 | One position H2D per chunk (was one per attn layer) | decoder.cu | 25 | +0 (9216 vs 9226, noise). Kept: strictly fewer pageable copies. The ~8 ms gap is not this. |
| 27 | Prefill attn: 16 queries/block vs 8 (`LFM3_ATTN_Q`) | attn.cu | 26 | KILL. Same-GPU A/B: GPU1 10539 (16) vs 10545 (8). Reverted. |
| 28 | Prefill attn: KV tile pitch +4 floats | attn.cu | 26 | KILL. GPU0 8543 vs 9499, GPU1 10238 vs 10545: the loads were already conflict-free, and the non-power-of-2 index cost more. Reverted. |

| 29 | MMA BX=64 at kPrefillM=512 (occupancy vs W passes) | q8_gemv.cu | 25 | KILL. GPU0 8794 vs 9499, GPU1 10091 vs 10545: BX=128's single pass still wins. |
| 30 | Prefill attn: elide `expf(0)` when the running max does not move | attn.cu | 26 | KILL. GPU1 10517 vs 10545 (neutral): the branch costs what the transcendental saved. |

## tg (option B), 2026-12-03: three levers, all neutral

Bar re-measured first: llama tg128 **199.80 tok/s on GPU1**, 168.78 on GPU0 (desktop).
Engine: **143.5 on GPU1**, 124 on GPU0 — a consistent **1.38×**, card-independent.

Per token the engine moves 1.65 GB of weights: 6.97 ms at GPU1's 143.5 tok/s = 239 GB/s.
llama's 5.01 ms = 330 GB/s. An isolated *cold* 250 MB stream in this kernel already reaches
329 GB/s, so the deficit is in-chain, not in the kernel's steady-state rate.

| lever | GPU0 | GPU1 | verdict |
|---|---:|---:|---|
| `.cs` evict-first weight loads (`LFM3_GEMV_CS`) | 122.3 vs 122.7 | 144.9 vs 143.3 | neutral |
| 2 rows/warp (`LFM3_GEMV_RPW=2`) | — | 143.7 vs 143.3 | neutral |
| 4 rows/warp (`LFM3_GEMV_RPW=4`) | 128.1 vs 124.4 | 143.5 vs 143.3 | +3% on GPU0 only = that card's noise |

So memory-level parallelism per warp and L2 pollution are both already handled. All three reverted.

**Then the real decode waste was found: attention ran 16 warps on 36 SMs.** The split-K grid was
`HEADS x (ctx/ATTN_CHUNK)` with 32-thread blocks, so a token at 1024 context launched 16 single-warp
blocks. Fixed by making one block = one KV head x one chunk with **4 warps = the 4 Q heads of that
GQA group** (they read the same K/V rows anyway) and dropping `ATTN_CHUNK` 1024 → 128 so the grid
fills the device:

| | GPU0 | GPU1 |
|---|---:|---:|
| eager tg before | 123.9 | 143.5 |
| eager tg after | **134.1** | **163.1** |
| graph @400 | 137.3 | **166.8** |
| graph @32768 | 102.7 | 127.8 |

ids: short 64/64, 32k near-tie soft-pass (margin 1.13 vs 1.29 before). Gate green.

Then: 16-byte (`int4`) weight loads in the decode GEMV — bit-identical, 163.1→164.8 GPU1.
Then: 16 rows/block (512 threads) for contiguous 32 KB streams — **neutral** (164.9 vs 164.8),
reverted. The decode GEMM is at a hard 345 GB/s with this kernel shape; llama sits at ~369-400.

**Owner ruling 2026-12-03:** the target is Q8_0 on a **single GPU** — this is the lightweight
ultra-fast subagent model. No NVFP4, no second card, no layer pipelining (a two-card layer split
cannot speed one sequence; llama's own 2-card run confirms it: pp 14663 / tg 180.8, *worse* than
its single-card 15124 / 199.8).

## Exact accounting, 2026-12-03 (supersedes my earlier "gaps" and "GEMM parity" claims)

Both were wrong. llama's **entire** 512-token prefill is 33.9 ms (15124 tok/s); our GEMM alone is
35.6 ms, so our GEMM is *slower* than llama's whole prefill, and the profile shows **no launch
gaps** at all — the prefill kernels sum to 48.9 ms against a 49.0 ms wall.

Prefill 512, GPU1, nsys:

| part | ours | llama (implied) | ratio |
|---|---:|---:|---:|
| GEMM (`q8_gemm_mma`) | 35.6 ms | ~32.4 | 1.10× |
| prefill attention | 7.85 ms | ~1 | **~8×** |
| swiglu (silu `expf`) | 1.83 ms | fused | |
| quantize activations | 1.41 ms | | |
| add / rms / shortconv / rope | 2.2 ms | ~1 | |
| **total** | **48.9 ms** | **33.9 ms** | 1.44× |

Decode, per token, GPU1 (`nsys`, 265 tokens): `q8_gemv_qonce` **4.706 ms at 392 GB/s** (better than
llama's implied 369), `attn_split` 0.367 (11 launches at 33 µs), `rms_norm` 0.353 (97 launches at
3.6 µs), add/rope/swiglu/conv/argmax/emb 0.104; GPU sum 5.55 ms, wall 6.08 ms vs llama 5.005.
So decode loses 0.55 ms to little kernels and 0.2 to launch, with the GEMM already ahead.

**Both attention kernels are the same wall**: a warp-wide fp32 dot plus a 5-shuffle reduction per
KV position reaches ~8.6% of FP32 peak (prefill 0.75 TMAC/s of 8.7). The o-accumulator needs few
dims per lane while the dot wants many, so the scalar layout cannot be fixed by reshaping alone.
Tried and reverted: 4-position flash blocks (pp 10456 → 9576, *slower*, and it reorders the
softmax so prefill numerics move).

## pp option A′ (3xTF32 attention): de-risked 2026-12-03

fp16 rounds the operands and fails the 32k anchor, so the tensor-core path needs an
accuracy-preserving split. **3xTF32 (Ozaki)**: split each fp32 value into a tf32 high part
(`cvt.rna.tf32.f32`) plus its residual, issue `mma.m16n8k8.f32.tf32.tf32.f32` three times
(hi*hi + hi*lo + lo*hi). Measured on this card by `kernels_lfm3_attn_tf32`
(16x8 Q·K^T tile, contraction over head_dim 128, vs an fp64 oracle):

| path | worst rel err |
|---|---:|
| single-pass tf32 | 1.30e-02 |
| **3xTF32** | **1.51e-05** |

That also confirms the fragment map (a wrong map gives O(1) error). 1.5e-5 is ~1000x below the
smallest flip margin we have ever seen (0.026 on logits), so the anchor gates should hold — to be
proven by the gates, not assumed.

Expected effect: prefill attention 7.85 ms -> ~1.5-2 ms (both QK and PV move to the tiles, and a
32-score block update halves the silu/softmax transcendentals), i.e. pp 49 -> ~43 ms, ~12k on GPU1.

## pp option A (tensor-core attention): quality probe, 2026-12-03

`LFM3_ATTN_F16=1` rounds stored prefill Q/K to the fp16 grid — exactly the values an
`mma.sync.m16n8k16.f16.f16.f32` QK would consume, with fp32 accumulation, so it is a faithful
pre-check of that kernel's numerics. Greedy continuation from the 512-token prefill state
(16 ids, deterministic, reproduced on both cards with the roles swapped):

| variant | ids |
|---|---|
| fp32 Q/K (today) | 51 386 11 54 11 51 11 54 11 51 11 54 11 51 11 54 |
| fp16 Q/K | 51 386 11 54 **2673 275 8** 89289 89289 89289 89289 89289 89289 89289 89289 |

Divergence at index 4/16, and the fp16 arm then collapses into a repeated token. extra-id
(34034=34034) still passes, so the single-token gate is blind to this — which is why the
16-token continuation was added to the bench. **The ids line is not preserved by fp16 QK.**

Extended to the decode path and run against the llama anchor (the real gate):

| variant | short | 32k |
|---|---|---|
| fp32 Q/K | 64/64 PASS | ALL PASS (near-tie only) |
| fp16 Q/K | 64/64 PASS | **FAIL — divergence at 19/64, top-2 margin 0.0257** |

The 32k break is *sharp*, not the 1.29 near-tie class we accept, so fp16 Q/K is a quality
regression rather than a re-roll. **Decision (Isaak, 2026-12-03): pp option A is dead.** Tensor
cores need fp16 operands, and fp16 Q/K breaks the deep-context ids gate. pp stays on fp32
attention, which cannot use tensor cores, so the remaining pp gap is not closable this way.

Consequence: pp is parked at **~9.4k GPU0 / 10.5k GPU1** with GEMM at llama's rate and attention
at its fp32 structural floor. Option B (tg, 119-123 vs 163) is the live line.

**Plateau, measured.** GEMM runs at ~50 TFLOP/s and llama's own pp512 implies ~52, so the
GEMM is at parity and the whole remaining gap is attention (7.8 ms, scalar fp32) plus ~5 ms of
launch/tail gaps in a 54-60 ms prefill. Seven consecutive levers on those two items bounced
(KQ=16, KV pitch, `launch_bounds` 4, BX=64@512, expf elision, position-copy hoist, K-stage 256).
`ncu` is permission-blocked on this host (`ERR_NVGPUCTRPERM`), so the next move has to be a
structural rewrite rather than another knob: tensor-core flash attention, or a CUDA-graph
prefill chunk.

**Card note:** GPU1 measures ~10% faster than GPU0 on identical runs (10545 vs 9499 pp512),
because the desktop (Chrome/Viber) sits on GPU0. Official numbers stay GPU0; GPU1 is the
cleaner exploratory card. Parallel A/B must be swapped between cards before believing a delta —
the failed KQ=16 (9121 GPU0) vs KQ=8 (10545 GPU1) first read as a 13% regression that was the card.

## Where pp stands (2026-12-03, kPrefillM=512, BX=128, preq)

nsys of the 512-token prefill (54 ms wall):

| part | time | notes |
|---|---:|---|
| `q8_gemm_mma` (96 calls) | 35.6 ms | **50 TFLOP/s effective**; llama's own pp implies ~52 |
| prefill attn (11 calls) | 7.8 ms | scalar fp32 softmax, no tensor cores |
| rms/add/swiglu/quant/rope | ~3 ms | |
| unattributed gaps | ~8 ms | ~300 launches/chunk |

GEMM is at llama's per-token compute rate. The 1.6x is now overhead llama does not pay:
flash-attention on tensor cores, and launch gaps.

Engine pp is ~11.6 TOPS effective; llama's 15.1k tok/s implies ≥52 TOPS on the same card,
so the remaining pp gap is MMA inner-loop efficiency, not DRAM.

## Step 2–3 numbers (2026-12-03, GPU0, mem 13801 MHz P1)

| row | tok/s | ms/tok | source |
|---|---:|---:|---|
| llama Q8 tg128 fa+q8KV | **162.7** | 6.15 | llama-bench -p 512 -n 128 -r 3 |
| llama same, `GGML_CUDA_PDL=0` | 159.6 | 6.27 | -p 0 -n 128 — PDL is **+3 tok/s** |
| engine eager | **92.8** | 10.78 | model_lfm3_bench |
| engine graph @400 | 82.2 | 12.16 | graph now *slower* than eager |
| engine graph @32k | 72.0 | 13.89 | still depth-flat-ish |

llama nsys (`--cuda-graph-trace=node`, decode): GEMVs **~350 GB/s in-chain**. fused mmvq (gate+up+SWIGLU) 35% of kernel time, 83 µs med, 363 GB/s on the 33 MB FFN tile. unfused mmvq 48%, 13 µs med. quantize_q8_1 5%, 1.2 µs med. Kernel time ≈ wall — GPU busy. PDL is not the 163.

engine nsys: `q8_gemv_kernel` **77%** of kernel time, 48 µs med. Tiny rms/add/swiglu/conv **~5%**. attn_split 18% is the 32k rows in this capture. 5060 Ti is **36 SMs** (ATTN_CHUNK comment said 70).

**The hole is `q8_gemv` cold-stream rate vs llama mmvq, not leftover fusion/PDL/q8-KV.** 1.846 GB at llama's 350 GB/s = **5.3 ms = 189 tok/s**, which beats 163.

## Step 4 A/B (2026-12-03, GPU0 perf / GPU1 numeric+ids)

Cold GB/s (250 MB `128000x2048` is the L2-honest row; 15–30 MB tiles sit in 32 MB L2):

| mode | 15360×2048 | 2048×7680 | 128000×2048 | e2e eager | ids |
|---|---:|---:|---:|---:|---|
| baseline | 263 | 203 | 262 | 93.2 | — |
| w4 | 181 | 258 | 171 | — | unit PASS |
| **qonce** | 642 (L2) | 681 (L2) | **353** | **121.2** | 64/64 short, 32k soft |

w4 killed. qonce is the default. Remaining vs llama 162.7: 8.25 vs 6.15 ms. Next is drain tails (step 5), not more fusion of the 5% tiny kernels.

Bar: Q8 tg @400 **> 154.7** and still ids-gated (graph==eager, short 64/64).
Stretch: 180. pp bar: beat 15.1k @2048 after step 7.

## GPU

turbo GPU0, flock `/tmp/turbo-gpu.lock` per run. llama-swap empty. Do not kill
Chrome/Viber. supra is qwen35moe-defectclose — do not touch.
