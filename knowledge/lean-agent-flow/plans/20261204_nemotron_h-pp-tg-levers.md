---
id: P-20261204-01
date: 2026-12-04
status: active
areas: [nemotron_h, prefill, decode, moe, mamba, serving]
question: What did the Neon-optimised packs actually win with, and which of those levers move nemotron_h?
---

# nemotron_h pp/tg levers — ported from the three Neon-optimised packs

Read-only survey, 2026-12-04. Sources: `plans/20261203_beat-llamacpp_lever-portfolio.md`,
`plans/20261203_{qwen35moe-session-handoff,qwen38-architecture-handover,inkling-2-mini-handoff,inkling-ludicrous}.md`,
`PROGRESS.md` entries of 2026-12-03, and the nemotron_h sources cited below. No GPU rows in this pass.

## 1. What the three packs shipped (measured, same rig)

| pack | lever | delta | why it worked |
|---|---|---|---|
| inkling | native `sm_120a` FP8 E4M3 dense GEMM (cuBLASLt, per-row dynamic scale) | 32k pp 5746→6493 (+13%) | deleted `dequant_rows`; kept weights in their quantised form |
| inkling | native `sm_120a` NVFP4 MoE `wgemm` (`mma.m16n8k64.kind::mxf4nvf4`) + pre-quantised `cp.async` | 32k pp +19.9%; combined **4390→7833 (+78%)**, 250k 3306→5045 (+53%) | tensor cores on quantised weights, no per-token dispatch |
| inkling | `moe_down_partial` + `moe_sum_add` (partial sums instead of row merge) | 4× less decode wire (73.7 vs 295 KB @M=8) | bytes are the currency on the hop |
| inkling | compact hop return (owned-pair suffix only) | return 113.2→56.6 MB/visit | half the return was unowned |
| inkling | async `hop_copy_stream_` overlap + f16 return | 8k pp 1957→2641 | hid the link behind compute |
| inkling | MMA `rel_logits` + `gate_apply_fused` (kills 192 GEMs + 10.7 GB DRAM) | 2641→2698 pp | router was a hidden DRAM hog |
| qwen38 | wide-chunk `fill_cache_batch` for the drafter (GEMV loop → `prefill_gemm` + rope rows + `prefill_attention_store`) | fill 250.1→25.4 ms (**9.85×**), acceptance identical | 1024 tiny GEMVs became one tiled GEMM |
| qwen38 | Tensor-Core WY chunkwise GDN + steps 4&5 on MMA | 467→284 µs/layer (1.65×) | mma on the scan, not just the GEMMs |
| qwen38 | 4-chunk pipelined DMA allreduce + ring race fix | 8k pp 1707→2560; turbo 661→999 | exchange rounds, not bytes, were the cost |
| qwen38 | dual-card CUDA graphs on `step_batch` | tg 73.2→74.4 @1k, 51.1→51.8 @117k | launch overhead at decode |
| qwen35moe | chunk 256→512 | +16.1% pp @258k, +27.6% @32k stacked with fp8 | one knob, ids-identical |
| qwen35moe | e4m3 dense MMA prefill | 2.00× probe, +7.1% pp @32k | same class as inkling's FP8 dense |
| qwen35moe | case-3 verify dispatch, verify-pair grid | −16.6% @258k verify step | verify width, not kernel |
| qwen35moe | layer-split prefill faults + stream aliasing | made layer mode usable at all | determinism before speed |

## 2. The rules that produced them (they transfer; the kernels mostly do not)

1. **Reuse weights across tokens.** Every pack's pp win is the same move: a per-token/per-row loop became one
   tile GEMM over the chunk. Where that move was impossible, pp stayed flat.
2. **Tensor cores on the shipped quantisation.** FP8/NVFP4 MMA with the weights left packed. Dequantising first
   (`dequant_rows`) was the thing being deleted. W4A4 *dense* was killed (0.97×) — quantised MMA wins at
   prefill shapes, not at every shape.
3. **Round count is the currency on a no-P2P pair.** The exchange round is latency-flat (~22 µs regardless of
   payload): deleting rounds (qgate split, GDN split, partial sums) beat shrinking bytes once bytes were small.
4. **Instrument the stages before picking a lever.** `QWEN38_CHUNK_TIME` is what located qwen38's real headroom
   (mlp+attn ≈ 80% of the budget at ~20% of the demonstrated tile rate). Without it the lever list was guesses.
5. **Measure the bar on the same box, corpus and depth.** Inkling's banked 316 tok/s @250k was a repeat-fill
   corpus artifact (honest 117.4); llama's own spec is net-negative at depth (17.75 vs 41.0 raw). Banked rows
   with different prompts are directional only.
6. **Quality gate, then flip.** Inkling's default-ON flip rests on a 1,024-token multi-slice gate: PPL −1.01%,
   mean KL 3.21e-2, 96.7% top-1 / 99.9% top-5, acceptance identical, `compute-sanitizer` clean. Copy that
   template verbatim for any nemotron numerics change.

Kill-pool carries (do not re-propose without new data): W4A4 dense, FP4-Mma on dense, `CS=16` clusters on this
pair, prefill CUDA graphs (qwen38 M8), spec-as-correctness-reference (spec ids ≠ plain, inkling L-20261203-04).

## 3. nemotron_h today: four structural gaps, not tuning gaps

Shape30 (Lightning-30B-A3B): hidden 2688, 52 layers = 23 Mamba + 23 MoE + 6 attention, 128 experts / top-6,
moe_inter 1856, shared 3712, Q_DIM 4096, KV_DIM 256, vocab 131072 (`model/model_data.h:248`).

| # | gap | evidence | consequence |
|---|---|---|---|
| G1 | **MoE prefill is a per-token, per-expert GEMV loop on the host** | `kernels/moe/experts.cu:47-91` — routing ids/weights D2H + `cudaStreamSynchronize` per layer, then `for t { for k { gemv; relu2; gemv; axpy } }`; the file's own `shortcut:` note at `:48` | zero weight reuse across the chunk; ~12k GEMV launches per MoE layer at a 1k chunk |
| G2 | **Mamba prefill advances one token at a time** | `kernels/mamba/mamba.cu:151-156` — `shortcut: tokens are advanced one at a time even inside a chunk` | 23 of 52 layers cannot batch at all; the recurrence is serial by construction until a chunked scan lands |
| G3 | **Attention prefill is per-row GEMV + untiled attention** | `model/decoder.cu:490-531` (4 GEMVs per row per layer), `kernels/attn/prefill_attn.cu:28-70` (one block per (row, head), streams the whole KV prefix) | 6 layers only, so it is not the 1k bottleneck; it becomes one at 32k+ |
| G4 | **Scratch is allocated per chunk** | `model/decoder.cu:425-443` + `:563-566` — 8 `cudaMalloc` + 8 `cudaFree` per chunk | pure overhead, ~1 ms/chunk at 512 rows, and it fragments the allocator |

Measured (turbo, 1k, Task-14 row): ingine pp **57.61** / tg **26.46** vs llama **1048.91** / **110.57**.
The pp/tg ratio is the tell: ingine 1.5×, llama 9.5×. A batched prefill must be several times faster than
decode; ours costs the same per token, which is what "no reuse" looks like.

Weight floor for Lightning at NVFP4, per token: routed experts 6 × 2 × 1856 × 2688 ≈ 60M params (30 MB),
shared 20M (10 MB), Mamba in/out 38.7M (19 MB), attention 23.4M (12 MB) → ≈ 1.43 GB per token across 23+23+6
layers. At 896 GB/s aggregate (turbo pair) that is **1.6 ms/token ≈ 625 tok/s** of decode ceiling; we run 37.8
ms/token. Prefill at 16.8 ms/token is the same number as decode, i.e. batching is buying nothing.

## 4. Ranked ports (prices are GPU-free effort; each needs a gate)

| # | port | source pattern | expected | price |
|---|---|---|---|---|
| N1 | **Stage timer first** (`NEMOTRON_H_CHUNK_TIME`, per stage: mamba / moe / attn / norm / hop) — **LANDED** 2026-12-04 | qwen38 `QWEN38_CHUNK_TIME` | locates the split before any kernel; one 1k row | XS |
| N2 | **Grouped expert GEMM for prefill** — sort chunk tokens by expert, one tile GEMM per expert over its token block, weighted accumulate; device-side routing (kill the D2H + sync) | inkling `kernels/prefill/{wgemm,moe}.cu`, qwen35moe `kernels/prefill/prefill_gemm.cu` | the 18× pp gap lives here; ceiling ~625 tok/s weight floor | L |
| N3 | **Mamba chunked scan** — batch in_proj/out_proj as GEMMs (easy), then a chunked SSM scan replacing the serial token loop (the real work) | qwen38 `gdn_chunk_wy_kernel` is the shape of the answer, not a drop-in | 23/52 layers currently serial | L |
| N4 | **Persistent scratch** — allocate the chunk buffers once at init, size for `max_prefill_rows` | qwen35moe capacity ladder | removes 16 alloc/free per chunk | XS |
| N5 | **Chunk ladder** 512 / 1024 with a capacity re-gate | qwen35moe +16..27% | free once N2/N3 exist | S |
| N6 | **Attention prefill** — batched QKV GEMM, pre-dequantised KV staging + `cp.async` stages, tiled flash | qwen35moe `prefill_flash.cu`, qwen38 flash-mma | 32k+ only; 1k gains are small | M |
| N7 | **Decode dispatch** — grouped GEMV with better n=1 geometry, CUDA graphs on the decode chain | qwen38 `batch_gemv` (410→556 GB/s lesson), inkling graphs | tg 26 → 50-80 plausible; 24× off the floor today | M |
| N8 | **Spec acceptance** — the alignment row, then the drafter's cache fill as a wide chunk if it shows the qwen38 pathology | qwen38 `fill_cache_batch` (9.85×) | unblocks the whole spec lane | S |

Order: N1 → N4 (free) → N2 → N5 → N3 → N7 → N6 → N8-conditional. N1 and N4 are GPU-free now; N2 is the
single biggest number on the board and everything else is smaller than it.

### 2026-12-05 baseline on the *correct* trunk (supra 2×5070 Ti, 1024 ctx, 992+32 tokens)

The trunk now matches an fp32 reference layer by layer (`tools/nemotron_h/ref_layer.py`, commit 6d6adc8), so
these are the first honest rows: llama.cpp **961.8 pp / 188.5 tg**, ingine **99.9 pp / 55.8 tg** — 0.104× pp,
0.30× tg. Spec rows: ingine 99.6 pp / 50.9 tg at 0.647 acceptance (22/34), i.e. **spec is net-negative**.

Why spec loses: `verify_draft_round` (`model/spec_round.h`) verifies with `SpecStepAndSample` per token, so an
8-wide round costs 8 full single-token trunk steps (17.9 ms each) plus 7 drafter steps — exactly the plain
decode cost plus draft overhead. A batched verify needs per-row logits over the draft window (one NVFP4 GEMM
on lm_head), which is the same work as N2's dense-GEMM path. **N8 is blocked on N2, not on acceptance.**

llama.cpp flags that matter on this pair (from the operator's live llama-swap recipe, and 12991 OOMs without
them): `-sm layer -fit off`, and `-md ... --spec-draft-ngl 999 --spec-draft-n-max 6` for the drafter. `-ts 1,1`
was tried and reverted: it makes even the spec-off row fail to load. Most spec-row failures were llama-swap
re-taking the cards mid-load, not flags.

Measured llama spec1 at 1024 ctx: **1126.4 pp / 880.7 ms ttft / 287.5 tg**, acceptance 24/24. So llama's batched
verify turns drafting into 1.53× decode; our per-token verify costs 9%. Decode gap in the spec configuration is
5.6×, the widest of the four cells.

### 2026-12-05: two structural fixes landed (nsys-driven)

`nsys` on decode+prefill (HEAD `7406a7a`) showed the two largest costs were not GEMMs at all:

- `route_kernel` 39.2% of GPU time, 168 µs per launch, once per token per MoE layer. It ran the whole
  128×2688 gate dot from a single block with one thread per expert. Rewritten as a warp-per-row GEMV with the
  token row staged in shared plus a warp-per-token top-k (`1bfa426`). MoE stage at 1000 tokens 7654 → 3809 ms;
  prefill 99.8 → 161.8 tok/s, decode 55.8 → 63.3.
- `decode_kernel` (attention) 957 µs per launch at 1k context: one block ran the entire position loop with a
  `__syncthreads()` per position and seven more for the tree reduction, 8k barriers per head per layer.
  Rewritten as four warps striping positions, lane-owned dims, shuffle-only dots, one merge at the end
  (`aa0c1a3`). Decode 63.3 → 82.3 tok/s at 1024 (+30%), 93.2 at 256, 55.8 at 4096.

Both are numerically clean: the MoE kernel test passes at E=128/304/496 plus the tie case, and the fp32
reference layer still reads 0.000000 / 0.000008 / 2.6e-4 / 2.1e-4 at l=5/12/19/26.

Decode is now 20× off its memory floor (1.05 GB of weights per token over 1.79 TB/s = 0.58 ms), and the
remaining gap is launch and sync latency, not bandwidth: ~644 kernel launches per token, 23 host
`cudaStreamSynchronize` calls to read the router ids, and 69 `cudaMallocAsync`/`cudaFreeAsync` pairs (the
allocation half of that is gone: the MoE scratch is now resident, `2e60b13`). N2
(device-side dispatch + grouped expert GEMM) is still the biggest lever; the host sync in `moe_step` is the
part of it that does not need a batched GEMM.


## 5. Not to port

- A-resident tile rewrite (qwen38's 3-6 week project): nemotron's MoE/Mamba dominate, not attention.
- Hop-byte compaction (inkling's win): nemotron hops per layer between spans; count the rounds first (N1), and
  the fix is round deletion, not byte shaving.
- Anything that changes numerics before the stage timer says the numerics path is the bottleneck.
