---
id: T-20261204-09
date: 2026-12-04
status: open
trigger: Ready now. Instrumentation and the K8V4 rung are landed; this is the VRAM they exposed. Needed before turbo can serve 262144 at all — turbo currently hard-fails at that context even on the K4V4 rung.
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
- **The context ladder only halves** (`capacity.cpp:111`), so reachable contexts are 262144/131072/65536/…
  A 5% overshoot costs 50% of the context. Solving for the exact maximum `P` from free bytes is a few lines —
  `capacity_kv_bytes` is already linear in `max_pos`.
- **`upload_tensor_parallel` has no context ladder at all**: it degrades KV then fails, telling the operator
  to lower `--max-ctx` by hand. `resolve_capacity` (the EP path) does halve. Unifying them would make the
  megatron default degrade gracefully instead of refusing to boot.

## Verification available

`QWEN35MOE_PLAN_ACCOUNT=1` prints the per-class table above; `QWEN35MOE_RESERVE_MIB` forces any rung
deterministically without needing a smaller card (boundaries on supra at 262144: Q8V8 ≤1754,
**K8V4 1755-2074**, K4V4 2075-2394, fail >2394). Both landed in R-20261204-02 §0f/§0g.

## Coordination

`native/src/arch/qwen35moe/model/uploader.cpp` and `placement.cpp`; option 2 also touches `model/mtp.cu`.
`qwen35moe/model/generator.cpp` has concurrent edits from another agent — do not bundle it.
