---
id: T-20261204-09
date: 2026-12-04
status: open
trigger: Fix 1 + Fix 2 landed; remaining is Fix 3 (serve borrows the drafter via `init_from_arena`) or Fix 4 (vocab-split embedding), plus a real turbo boot at 262144.
areas: [qwen35moe, serving, gpu, memory]
question: Recover the ~1.31 GiB/card of duplicated placement so 262144 fits on a desktop-loaded 16 GB card.
---

# qwen35moe: 1.31 GiB/card of weights are duplicated across the two cards

Found by `QWEN35MOE_PLAN_ACCOUNT=1` (R-20261204-02 §0f). The checkpoint's text payload is **22.514 GB**;
we place **25.264 GB** — 12,059 MiB per card. The 2.749 GB excess decomposes with no residual:

| cause | GB total | MiB/card | share |
|---|---|---|---|
| **MTP drafter experts, BF16, replicated** | 1.611 | **806** | 58.6% |
| **Embedding, BF16, replicated** | 1.017 | **508** | 37.0% |
| norms + routers + per-expert F32 scalars, replicated | 0.116 | 58 | 4.2% |
| lm_head | 0 | 0 | already vocab-split, ratio 1.000 |

Attribution is exact, not inferred. The routed-expert excess is 21.341 − 19.730 = **1.611 GB**, and the
file's BF16 routed-expert bytes are **1.611 GB**. Those two tensors are
`mtp.layers.0.mlp.experts.gate_up_proj` `(256, 1024, 2048)` = 1.074 GB and
`mtp.layers.0.mlp.experts.down_proj` `(256, 2048, 512)` = 0.537 GB. The tensor counts close it too:
122,880 trunk-expert tensors (40 × 256 × 12) + 2 MTP tensors = **122,882** as reported, and the
`repl=61442` bucket is 61,440 per-expert F32 scalars (40 × 256 × 6, negligible bytes) **plus those same 2**.

The trunk's own experts are NVFP4 at 0.5625 B/param and split correctly. **The MTP drafter's experts are the
same shapes in BF16 at 2 B/param and are copied whole to both cards.**

## Why it matters

> **CORRECTED 2026-12-04, same session.** The first version of this section said removing "both
> replications (−1314 MiB/card)" makes Q8V8 fit on turbo. That was derived from the *bench* footprint and is
> wrong in three ways, all since measured or read out of the code:
>
> 1. **The MTP block is 1,646 MiB per card, not 806.** It is `Replicated`, so each card holds the *whole*
>    1.683 GB, not half. 806 MiB was the average saving from *splitting* it; the saving from moving it to one
>    span is the full 1,646 MiB on the span that drops it.
> 2. **The arena reserves the MTP block whether or not it is filled.** Measured with
>    `QWEN35MOE_BENCH_MTP=0` vs `=1`: the banner reports **`12059 + 12059 MiB` in both arms**, while the
>    accounting reports 10.959 GB/card placed with MTP off vs 12.632 GB with it on. `plan.total_bytes_span`
>    is computed by `placement.cpp`'s span cursor, which walks all `LAYERS + MTP_LAYERS` LayerPlans and does
>    not know about the uploader's `include_mtp`; `cudaMalloc(span.bytes)` then takes the full amount. So
>    **serving (`generator.cpp:214`, `include_mtp=false`) allocates ~1,646 MiB/card of arena space that is
>    never written.**
> 3. **Serving then allocates the MTP weights a second time.** `generator.cpp:249` calls
>    `dr_->init(model_dir, head, max_ctx, kMtpKvDefault, dev0, …)` — the own-load path from `mtp.h:127`, not
>    `init_from_arena`. So **card 0 pays for the MTP block twice**: once as dead reserved arena, once as the
>    drafter's own ~1.69 GB.
>
> Corrected turbo budget (usable = nvidia-smi free − ~248 MiB CUDA context, the delta measured on supra where
> the preflight reported 15685 MiB free of 15933 total): span0 = GPU1 ≈ 15,640 MiB usable, span1 = GPU0
> (desktop) ≈ 12,726 MiB usable. Weights 12,059 MiB/card, workspace 512, Q8V8 KV @262144 1,360/card,
> drafter weights 1,644 + drafter Q4_0 cache ~151, both on span 0.
>
> | state | span0 need | span1 need | verdict |
> |---|---|---|---|
> | today | 12059+512+1360+1644+151 = **15,726** | 12059+512+1360 = **13,931** | **fails on BOTH cards** (−86, −1,205) |
> | + Fix 1 (MTP → span 0 only) | 15,726 | **12,285** | span1 ✓ (441 spare), span0 still −86 |
> | + Fix 1 + Fix 2 (don't reserve unfilled MTP) | **14,082** | **12,285** | **both fit — Q8V8 @262144** |
> | + Fix 1 + Fix 3 (serve borrows via `init_from_arena`) | **14,081** | **12,285** | both fit; matches the EP design |
>
> These are `[D]` derived from measured components, not a turbo run — the snapshot is not on turbo's disk.
> Fix 2 and Fix 3 are alternatives to each other; Fix 3 is the design EP already uses, but it edits
> `generator.cpp`, which another agent is concurrently modifying, so Fix 2 is the safer route.

Turbo (2× 5060 Ti 16 GB, GPU0 desktop-loaded) at 262144, with `F` = 12,974 MiB free on the binding card and
~248 MiB of CUDA context → **~12,726 MiB usable**:

| rung | need/card | fits? |
|---|---|---|
| Q8V8 | 12059 + 512 + 1360 = 13,931 | no, short 1,205 |
| K8V4 (new rung) | 12059 + 512 + 1040 = 13,611 | no, short 885 |
| K4V4 | 12059 + 512 + 720 = 13,291 | no, short 565 |
| **hard fail** | | **turbo cannot serve 262144 today at any KV format** |

With the MTP experts de-duplicated (−806 MiB/card): K4V4 fits with 241 MiB spare, K8V4 misses by 79 MiB.
With **both** replications removed (−1,314 MiB/card): **Q8V8 fits**, 12,617 of 12,726 — full context at full
KV precision, which is what llama.cpp achieves on the same box.

## Options, cheapest first

1. **Do not place the MTP layer when spec is off.** `include_mtp` already gates it in the upload loop
   (`if (lp.layer == LAYERS && !include_mtp) continue;`). Thread the serve/bench `--spec` flag to it.
   **806 MiB/card for free**, zero quality cost, no new code path. Does not help a `--spec` deployment.
2. **Split the MTP experts across cards** the way the trunk's are, instead of replicating. Same 806 MiB/card,
   and it helps spec deployments too. Needs the MTP forward to read a per-card expert plane — check
   `mtp.cu`'s expert table against `span_experts`/`stride_span`, which already do this for the trunk under
   `LayerParallel` (see the 2026-12-01 layer-split audit, defect 2).
3. **Quantize the MTP experts to NVFP4.** 1.611 GB → ~0.45 GB; combined with splitting → ~0.23 GB placed per
   card, i.e. **~1.15 GiB/card recovered**. One layer, so the blast radius is bounded and directly measurable
   as MTP acceptance / E. Needs the multi-slice quality gate
   (`lessons_learned/20261204_quality-gate-before-default-flip.md`) because drafter acceptance *is* the
   product — and note the drafter's own KV cache is already Q4_0 (`kMtpKvDefault`), so 4-bit is already the
   accepted precision for the drafter's state, just not its weights.
4. **Vocab-split the embedding** as `lm_head` already is (ratio 1.000 vs the embedding's 2.000, same
   248320×2048 shape). 508 MiB/card. Costs one cross-card row fetch per token when the id lands outside the
   local half — foldable into an existing ring round, but it is on the critical path, so measure it.
   Narrowing the embedding to Q8_0 instead is the cheaper edit and the worse idea: it spends precision on the
   *input* side.

## Also worth doing, from the same investigation

- **`kCapacityWorkspaceBytes` is 512 MiB/card against ~324 MiB actually used** (supra: 13,743 used − 12,059
  weights − 1,360 KV). The preflight decides fit from the reservation, so 188 MiB/card is pure pessimism —
  and on turbo that alone is a quarter of the K4V4 shortfall.
- ~~**The context ladder only halves**~~ **LANDED 2026-12-05**: `resolve_capacity` now solves the largest
  fitting `max_pos` from the linear cache size (binary search, rounded down to a 1024 boundary, floor
  `kCapacityMinPos`). A 5% overshoot no longer costs 50% of the context. `model_qwen35moe_capacity` case
  `exact_fit_case` pins it.
- **`upload_tensor_parallel` has no context ladder at all**: it degrades KV then fails, telling the operator
  to lower `--max-ctx` by hand. `resolve_capacity` (the EP path) does halve. Unifying them would make the
  megatron default degrade gracefully instead of refusing to boot.

## Pre-existing bug found on the way (not caused by this work, not fixed here)

**`SPLIT_MODE=layer` cannot borrow the drafter from its arena.** `placement.h:110-113`:

```cpp
inline int layer_parallel_owner(bool embedding_or_vision, bool head_or_mtp, int layer) noexcept {
  if (head_or_mtp) return 1;                       // <-- MTP block goes to span 1
  return layer >= LAYERS / 2 ? 1 : 0;
}
```

but `mtp.cu:793-803` (`init_from_arena`) does `device_ = arena.spans[0].cuda_device` and resolves every
plane through `placed_on`, which filters `p.span == 0`. So under LayerParallel the block sits on span 1 and
the borrower looks only at span 0 — it fails with "the arena does not hold mtp.fc.weight". The parent
verified both sides in source. Latent, not a regression: layer mode is not the shipped default and
`init_from_arena` is reached only with `include_mtp=true`, which serving does not pass.

It is also **evidence for span 0 being the MTP block's only workable home**, which is what Fix 1 now makes
tp-megatron agree with — and the expert-parallel layout already does (`mtp.h:131-132`). The fix is one
character in `layer_parallel_owner` (`return 1` → `return 0` for the mtp case), but it must not be bundled
with this work: it changes the layer arena's layout and needs `model_qwen35moe_placement`'s layer cases plus
a layer-mode drafter run, and `todo/20261201_qwen35moe-layer-mode-remaining.md` already tracks layer-mode
gaps ("MTP tables on layer" is one of its four triggers). Cross-reference it there rather than fixing it here.

## Verification available

`QWEN35MOE_PLAN_ACCOUNT=1` prints the per-class table above; `QWEN35MOE_RESERVE_MIB` forces any rung
deterministically without needing a smaller card (boundaries on supra at 262144: Q8V8 ≤1754,
**K8V4 1755-2074**, K4V4 2075-2394, fail >2394). Both landed in R-20261204-02 §0f/§0g.

## Coordination

`native/src/arch/qwen35moe/model/uploader.cpp` and `placement.cpp`; option 2 also touches `model/mtp.cu`.
`qwen35moe/model/generator.cpp` has concurrent edits from another agent — do not bundle it.
