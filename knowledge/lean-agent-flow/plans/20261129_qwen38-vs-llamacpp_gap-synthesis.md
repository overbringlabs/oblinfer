# qwen38 vs llama.cpp — gap synthesis and ranked levers (2026-11-29)

Inputs: three deepseek scouts (llama.cpp spec-flow; llama.cpp CUDA economics; qwen38 round audit — their
file:line refs carry through), cross-confirmed by the qwen35moe session's independent synthesis
(`20261129_three-way-gap-synthesis.md`, commit `204361b`). Measured qwen38 today: n=1 graphed 41.6,
spec k=4 64.86 @ 1k ids-exact, 28.24 @ 258k fake-fill. Reference: 31.3 raw / 79-82 spec'd (real
prefills, layer split — see §1).

## 1. The framing corrections (all verified by arithmetic or two independent sources)

- **llama.cpp's numbers are ONE-CARD numbers.** Default `-sm layer`; the scheduler host-syncs between
  splits (`ggml-backend.cpp:2293-2301`). Their 31.3 raw = 21.9 GB through one card = 686 GB/s ≈ 77%
  of that card's floor. Not TP, not 38%. Two sources agree.
- **Our NVFP4 GEMV is NOT at peak — it is the weak kernel.** Recomputed from my own nsys table:
  MLP+head NVFP4 = 5.17 GB/card in 12.6 ms = **410 GB/s (46%)**; the FP8 GEMVs run ~766 (85%). My
  earlier "920 GB/s ≈ peak" was wrong (all weight bytes ÷ NVFP4-kernel-only time). Lesson L-20261129-01.
  Shared kernel (`kernels/quant/nvfp4_gemv.cu`) — the fix lifts the MoE pack too.
- **Our draft round costs 2× what I recorded.** The loop runs 7 drafter rows + 5 head passes per
  k=4 round (3 single drafts + the w-row chain whose output is dead code): ~7.3 ms/round, not 3.5.
  Arithmetic reconciles the measured 44.2 ms round (36.5+7.3+0.4 ≈ 44.2 ✓).
- **Their 79-82 is real-context; our depth rows are fake-fill** (uniform-softmax filler drags α
  0.82→0.58). Part of the "gap" at depth is a measurement regime, not the engine. Phase 5 settles it.

## 1b. FALSIFICATION PASS (2026-11-29, scout A, commit a8c0050) — §1's lever #1 was WRONG

NVFP4's 410 GB/s is not "46% of peak": fp4 carries 0.5625 B/val vs fp8's 1.0, so per ELEMENT the
shared kernel runs 729 G-val/s against fp8's 766 — 95%. Comparing GB/s ACROSS encodings was a units
error stacked on the earlier aggregate error. The decode-ALU hypothesis is dead (LUTs measured
SLOWER: __constant__ replays per lane-index; V4 __ldg +5-13% span-rows only, kept bit-exact).
What the corrected lens shows: per weight byte the kernel streams ~7 bytes of fp32 x re-reads
(20 KB x per 2.9 KB row) — the real GEMV lever is x staging / multi-row warps (new brief; MUST be
ncu-measured before any ms claim). Revised lever order:

| # | lever | est. spec tok/s @1k | status |
|---|---|---|---|
| 1 | draft hygiene (dead chain out, −2.2 ms) | 64.9 -> ~68 | LANDED a8c0050, GPU gate pending |
| 2 | fp8 MTP planes (draft bytes /2) | ~71 | LANDED gated, alpha check pending |
| 3 | shared-row batch attention (n=4: 2->1 KV passes) | +~10-15 at depth | NOT STARTED — now the top real lever |
| 4 | x-staged/multi-row GEMV (true form of old #1) | unknown-until-measured | needs ncu on supra |
| 5 | bf16 exchange wire (owner call) | +5-6 | T-20261128-02 |
| 6 | Phase 5 real prefill | unlocks honest depth α | last unstarted phase |

## 2. Why we are behind on spec, term by term (1k context)

| term | ours (ms/round) | theirs (ms/round, derived) | verdict |
|---|---|---|---|
| verify (4 rows) | 36.5 | ~33 (weights dominate; dp4a reuses the n=1 kernel, 4 accs/row) | close — but ours carries +9-13 ms exchange ×4 bytes |
| draft (3 toks + head) | ~7.3 | ~7-9 (1.57 GB/draft at their rate, +3 host syncs) | wash |
| rollback | 0.4 + 0.7 snap-write | ~0 (rs-snapshot index write / replay-in-next-ubatch) | theirs cheaper at state, we win vs our old replay |
| logits/host | 0.1 (2 pinned floats) | ~2 (4×248k fp32 = 4 MB D2H + 4 CPU samplers) | **we win — keep** |
| base n=1 quality | 24.2 (floor 13.9) | 32.0 (floor 24.4) | our edge is TP, not kernels |

Net: we lose the round on (a) the NVFP4 kernel deficit in every step, (b) exchange bytes ×4 at
verify, (c) draft-row duplication, (d) depth attention ×2 re-read. We win on logits, argmax fusion,
and the raw bandwidth split. Theirs is 79-82 at REAL depth — our honest apples-to-apples at real
1k-ish text is the 64.86, and the levers below close it.

## 3. Ranked levers (expected qwen38 spec tok/s at 1k unless noted)

| # | lever | est. gain | evidence / first experiment |
|---|---|---|---|
| 1 | **NVFP4 GEMV 410→766 GB/s** | 64.9 → **~78** | one ncu run (`dram__bytes_read.sum`, issue/occupancy on nvfp4_gemv_kernel) vs the fp8 kernel's same counts; suspect: block-scale plane read pattern (UE4M3 every 16) and 2× scale ALU per block vs Q4_0 (their note: same penalty exists in their LUT path) |
| 2 | **draft hygiene**: delete dead w-chain (−1.26), one extra single draft; then head-pass fusion or fp8 MTP planes (−2/−1.5) | +3 → **+~85 with #1** | ids gate already covers it; fp8 planes = owner parity call + Phase-2 MTP oracle re-run |
| 3 | **shared-row batch attention** (KV row loaded once for all n rows, not pairs) | +10-12 ms at 258k (28.2 → ~40 fake-fill; parity-class at real depth) | `batch_attn.cu:323-417` grid (pairs, splits, n/2); llama.cpp's MMA path shares 8-32 cols — copy the SHAPE, not the code |
| 4 | **bf16 exchange wire** | n=1 −2.2 ms, verify −4.5 | owner call `T-20261128-02` (parity); staged-ring alternative is DEAD (colleague ceiling numbers) |
| 5 | **real-prefill depth measurement (Phase 5)** | unblocks honest α; expect E 2.0→2.9 at 258k | the fake-fill artifact is documented; Phase 5 unstarted either way |
| 6 | adaptive draft count (they have NONE — fixed n_max) | +5-10% at depth | k=5/6 net-negative TODAY only because of the w≥6 replay fallback; #1+#3 change that math |
| 7 | verify-step graph capture | unknown-small (n=1 lesson: +1.5) — bundle with elementwise fusion (672 row-loop nodes) | seam list in scout-3 Graph-gaps; not before #1 |

Sequence: #1 first (it moves n=1 AND verify AND spec, and it's one profiling run to root-cause);
#2 is a half-day; #3 is the depth unlock; #4/#5 are decisions/dependencies outside kernels.

## 4. Big-picture opportunities past parity (where llama.cpp structurally cannot follow)

- **Per-card TP balance**: they have no token axis at all (`ggml-backend.h:404-418`); our split is
  honest 50/50 — prefill and verify both scale, theirs never will (colleague synthesis says the same).
- **Device-side accept**: we merge two host floats; they copy 4 MB full-vocab logits per round and
  CPU-sample (sampling.cpp:698-730). A fully device-resident accept loop (argmax compare kernel +
  in-graph rollback) eliminates the last host round-trips their architecture forces.
- **Draft under the verify graph**: capture chain+verify+argmax as ONE per-card graph pair per n
  bucket (n is template-bound; positions already patch; the seam list exists) — their graph cache is
  2-deep and rebuilds on every draft-length change (llama-context.cpp:453-454).
- **PDL**: live in their decode kernels, zero uses in our tree (`core/pdl.cuh`) — free small-kernel
  latency at the tail of #7's fuse list.
- **The shared-kernel dividend**: #1's fix lands in `kernels/quant/` — both packs get it free.

## 5. Do NOT (inherited + new)

- Do not port their layer split (one-card throughput; colleague §Do-not-1, mine agree).
- Do not chase exchange MECHANISM (staged ring dead at our sizes — measured ceiling 90-93%).
- Do not add continuous batching or speculative k>5 before #1-#3 (measured net-negative today).
- Do not weaken the ids-unchanged gate for any of it.
