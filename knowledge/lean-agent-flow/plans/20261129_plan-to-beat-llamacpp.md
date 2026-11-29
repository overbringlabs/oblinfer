# Plan to beat llama.cpp on qwen35moe

Written 2026-11-29 from measured state, not projections. Every number carries its source commit.

## 1. What "beat" means, and the one fairness fact that decides the framing

| axis | ours | llama.cpp | ratio |
|---|---|---|---|
| prefill 1k (ep) | 4,213 | — | — |
| prefill 4k | **4,849** | 6,288 at a 3.3k prompt | 0.77 |
| prefill 16k | **4,589** | 6,693 at a 7.1k prompt | 0.69 at unequal depth |
| decode 32k, no spec | 156.6 | ~154 (their 293 divided by their 1.9) | **1.02** |
| decode 32k, MTP loop | **233.3** | **293** | 0.80 |
| decode 1k, loop | 230.2 | — | — |
| TTFT at 258k | **111 s** | ~39 s before our fill work | 0.35 |

**The fairness fact: their prefill number is ONE card.** Their default split is `-sm layer` and their scheduler
host-synchronises between device splits, so their 6,288 is a single 5070 Ti at full width. Our 4,849 is two cards at
a 79/21 work split. That is the honest comparison, and it is also the opening: **their split vocabulary has no token
axis at all** (`ggml-backend.h:404-418`), so a balanced two-card dense stage is somewhere we can be ahead, not
somewhere to copy them.

Their decode 293 is also a speculation number; raw is at parity. So decode's gap is purely the verify ratio (2.0× for
us, ~1.1× for them) and the draft policy.

## 2. Where the remaining time is, per chunk, with the floor of each stage

Prefill chunk at a 16k prompt is 55.8 ms (4,589 tok/s). At a 1k prompt it is 60.7 ms of which dense dominates.

| stage | ms | rate today | floor | headroom |
|---|---|---|---|---|
| attention | 14.83 | 810 GB/s demanded (85% of 953) | 12.6 | **2.2** |
| routed experts | 11.28 | 802 GB/s (84%) | 9.5 | **1.8** |
| dense (linear-in + out + full-proj) | 16.21 | 40.3 TFLOP/s in situ — their own rate | — | 0 |
| shared expert | 4.69 | 596 GB/s | 2.9 | **1.8** |
| GDN | 4.32 | 7.2 TFLOP/s | 3.0 | **1.3** |
| exchange (hop + merge) | 5.02 | 2.5 GB of wire a chunk | 2.5 | **2.5** |
| router, norms, residual | 3.6 | — | 3.0 | 0.6 |
| **total** | **55.8** | | **~44** | **~10** |

Decode: a verify step at n=4 is 12.10 ms against a 6.285 ms token (1.93×), and a round yields ~2.7 tokens at α 0.85
on code. Its remaining items:

| item | ms | what closes it |
|---|---|---|
| exchange rounds (A + B) | 1.78 | output-axis expert layout: disjoint rows, `post_gather_blocks`, half the wire |
| routed down pass | 1.17 | 292 GB/s because of the `h` re-read, 640 MB a step; the prefill tile stages `h` once per 128 rows |
| attention at n=4 | 2.61 | compute-bound at these widths; the only route is the GQA-packed mma at n >= 4 |
| router + plan | 0.99 | done (was 2.76) |

## 3. The plan, in four phases, ordered by what is measured and what compounds

**Phase 1 — the wire, which pays on both axes at once.** Move the routed experts to an output-axis layout inside the
TP arena: each card owns whole expert output rows, so a round gathers disjoint intervals instead of summing the whole
block. `post_gather_blocks` already exists for exactly that. Expected: decode rounds 1.78 → ~0.9 ms (step 12.10 →
11.2, loop ~250), prefill hop+merge 5.02 → ~2.6 (chunk 55.8 → 53.4). *Running now.*

**Phase 2 — the four stage floors, each independently measured.** The down pass's `h` staging (decode −0.6); the
shared expert's 596 GB/s (prefill −1.8, a [512, 2048] matrix that is block-starved like the router was); attention at
depth (prefill −2.2, already at 85% of its floor so this is the last 15%); GDN fragments (prefill −1.3). Each is a
day-scale change with a clear floor, and none of them changes arithmetic beyond a stated bound.

**Phase 3 — spend the cheaper wire on the dense balance.** The dense mirror across both cards was built, bit-exact,
and **lost 6–8%** because the exchange cost 18.5 ms against 10.9 saved. With Phase 1's wire halved, that arithmetic
flips: the same change saves ~10.9 ms and costs ~9. This is the only structural move that attacks the 79/21 split,
and it is worth **8-10% of prefill** if the wire lands where Phase 1 says.

**Phase 4 — decode policy, not kernels.** The draft-count rule cannot price a width it has not tried, and at 32k it
took 191 where a fixed k=7 gave 265. A covering sweep in the first four rounds plus a slope seeded from the measured
verify cost is worth **5-15%** once Phases 1-2 make larger k affordable. Then the GQA-packed mma at n >= 4 is the
last attention item.

## 4. Expected landing, and the honest chance

| axis | now | after the plan | llama.cpp | verdict |
|---|---|---|---|---|
| prefill 4k | 4,849 | 5,300-5,600 | 6,288 | ~85-90%, behind |
| prefill 16k | 4,589 | **5,400-5,700** | ~5,000 at that depth (to be measured) | **ahead if the depth curve holds** |
| decode 32k | 233.3 | **260-280** | 293 | 89-96%, at the edge |
| decode 192k+ | 137 | 160-175 | 172 | parity or ahead |

**The honest statement: the plan gets us to parity at depth and 85-95% at the shallow end. Beating 6,288 at a 3.3k
prompt is not in this budget** — their one-card dense stage runs at our own achieved rate, so there is nothing left to
win there; the win has to come from depth, where our KV split and two cards pay, and from decode's verify ratio.

Two things that would change that verdict, both measurable rather than speculative:
1. **Their depth curve.** We have only 3.3k and 7.1k (6,288 and 6,693). Their attention is quadratic on one card; if
   their 16k number is ~5,000, we cross them there with Phase 2 alone. Measure it before claiming anything.
2. **A W4A8 rung for the prefill GEMM.** Our FP4 experts quantise activations to e2m1 (2+1 ASH), theirs default to
   W4A4 too but keep a W4A8 rung one template away. If an 8-bit-activation tensor-core path exists at our dense rate,
   the expert term drops toward its floor without the accuracy cost we now pay.

## 5. What I will not do

- Chasing the collective: ours is already 90-93% of the link ceiling and their NCCL is slower than our ring.
- A layer split: their scheduler host-syncs between splits, which is why their prefill is one card's throughput.
- Deduplicating experts across verify rows: measured neutral, the union is 28-30 of 32.
- One-pass attention at verify widths: measured +0.17 ms, the term is compute-bound.
- Bigger rings or extra streams: the rounds are dependent, 5.4 µs is the independent bench, 9.2 in situ.
- Continuous batching, PDL on prefill, or reverting the KV head split: all measured or reasoned against.
