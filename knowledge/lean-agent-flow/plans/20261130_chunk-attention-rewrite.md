# Chunk attention rewrite: to the reference shape

Ruled 2026-11-30 (A). Target: `kernels/attn/prefill_flash.cu`'s `prefill_flash_mma_kernel`, the chunk path that is
>50% of a prefill block at depth and ~49% on turbo at 32k. Reference: `llama.cpp/ggml/src/ggml-cuda/fattn-mma-f16.cuh`
(sections 13-14 of `20261129_llamacpp-real-baseline.md` carry the line references).

## Why the current kernel cannot be patched into it

| | ours | reference |
|---|---|---|
| block | 16 rows x 8 heads = 128 columns, 512 threads, 1 block/SM | 8 positions x 8 heads = 64 columns, 128 threads, 2 blocks/SM |
| Q | A operand, 128 dims per warp (2 warps per head) | B operand, in registers, whole head |
| score | split across 2 warps, round trip through shared, 2 barriers per 16-position tile | stays in the warp that computed it |
| shared | plain pitch, synchronous stores, decoded f16 | swizzled, `cp.async` two stages, raw bytes |
| softmax | after a block-wide barrier | warp shuffles; shared only when `np > 1` |

The two-warp score split is the reason the barrier cannot be removed without also changing the block shape: with
Q as the A operand a warp owns only half a head's dims, so its partial score must be summed with its partner's.
Q as the B operand is what makes one warp's score complete, and that is what frees the registers for 2 blocks/SM
at 128 threads.

## Steps, each with its gate

1. **New kernel beside the old one.** `prefill_flash_mma2_kernel` in the same file, launched when
   `QWEN35MOE_ATTN_MMA2=1`; the shipped path untouched. Shape: 64 columns (8 positions x 8 heads), 128 threads,
   `nbatch_fa = 32`, Q in registers as B, swizzled shared tiles, `cp.async` double buffered. Gate:
   `kernels_qwen35moe_prefill_attn` (FP64, all shapes) plus the existing ids gate in the bench.
2. **Swizzle + ldmatrix.** `stride_tile = nbatch + 8` halfs with the XOR swizzle their `load_ldmatrix_swizzled`
   uses; K and V fragments both through `ldmatrix` (`_trans` for V). Gate: same FP64 test, then 107 ms/block.
3. **Raw staging.** `cp.async` copies the cache's stored bytes; dequantisation moves into the fragment build
   (`s8`-style decode on the fragment words). This is what makes the staging asynchronous. Gate: FP64 test, then
   the block time.
4. **Split policy.** With 4 warps and 64 columns a block covers a quarter of the current tile, so `chunk_attn_splits`
   must be re-derived (`2 * sm_count` blocks a wave, not one). Gate: 32k and 251k block times.
5. **Keep or revert.** Ship only if 107.14 ms/block at 251k (supra) and 134.7 at 32k (turbo) improve; report both.

## What is expected, honestly

The reference reaches ~70% of fp16 peak in a prefill; we measure 53% at 251k and far less at 32k. Closing to ~70%
takes the 55 s of attention at 251k to ~42 s, i.e. prefill 105 s -> ~92 s, still behind llama.cpp's 80 s with
their drafter. The remaining gap after this rewrite is the dense/MoE stages, not attention.

## Risks

* Register pressure is the binding constraint; if 64 columns at 128 threads does not fit two blocks, fall back to
  32 columns at 128 threads (their `ncols = 32` row, KV tile 32).
* The masking of the last partial tile and the cross-tile softmax have to move with the shape; the FP64 gate
  covers both, so a wrong mapping fails loudly rather than silently.
* Supra is off-limits while the dense 27B run owns it; the gate and the turbo bench are enough for steps 1-3.

## Step 1 result (2026-11-30, measured and reverted)

Built `prefill_flash_mma_w1_kernel` behind `QWEN35MOE_ATTN_MMA_W1`: one warp a head over the whole 256 dims, so
the score stays in the warp that computed it and the tile loop keeps one barrier (the staging handoff) instead of
two. Compiles to **254-255 registers, zero spill**, 256 threads, one block an SM; FP64 gate ALL PASS on every
shape including the head split.

| turbo, ep, chunk 256 | shipped | one warp a head | delta |
|---|---:|---:|---:|
| 32,768 | 126.51 ms/block | 126.93 | +0.3% (neutral) |
| 131,072 | 174.93 ms/block | 179.50 | +2.6% (inside run variance) |

A third run of the same shipped configuration measured 181.98 ms/block at 131k, so run-to-run spread is about
4%: the 131k difference is noise, and the honest verdict is **no measurable change at either depth**.

Reverted. The barrier and the shared score round trip are therefore **not** what the chunk attention spends: with
them gone the kernel does not move, and at depth it loses a little to the extra register pressure (one block an
SM at 255 registers).

What that leaves as the difference against the reference is the transposed form proper: Q as the **B** operand so
a warp holds 8 queries x the whole head, 64 columns a block, 128 threads, two blocks an SM, and the score/value
passes swapped as their kernel does. That changes the mma count and the operand traffic, not just the plumbing,
and it is the remaining step of this plan.

## Where the time actually is (turbo, ep, chunked, per 256-row block)

| stage | 32k | 131k |
|---|---:|---:|
| attn | 65.3 | **145** |
| moe-xpert | 19.5 | 26 |
| moe-merge (the exchange's merge) | 14.5 | 20 |
| linear-in | 17.1 | 17.1 |
| gdn | 8.5 | 8.5 |
| linear-out | 8.2 | 8.2 |
| moe-hop | 6.6 | 6.8 |
| shared | 5.5 | 5.5 |
| block total | 126-135 | 175-182 |

At 131k attention is ~80% of a prefill block on turbo and it grew 2.2x for 4x the depth, so a large part of the
per-block attention cost does not scale with positions. The exchange's two halves (hop 6.8, merge 20) are the
second item at 15% and are exactly what the layer split removes. Everything else is flat and small.

## The rewrite's premises are all falsified (2026-11-30)

| change to the chunk attention | result on turbo |
|---|---|
| split columns 35 -> 8 | decode 115 -> 66 tok/s, verify worse |
| KV value at q4_0 (K8V4) | +1.2% prefill (noise); attention not KV-bandwidth-bound |
| `ldmatrix.trans` for the value operand | -2% (noise) |
| one warp a head, no shared score, one barrier a tile | neutral at 32k, noise at 131k; 255 registers, no spill |
| two blocks an SM (half a group a block) | 107.00 vs 107.14 ms/block (noise) |
| chunk width 128 / 256 / 512 | 256 best (128 and 512 both worse) |
| **bf16 cache staging instead of decoding q8** | **attn 60.45 vs 62.00 ms (2.4%)** |

The last one is the informative one: if the staging decode dominated, removing it entirely would have moved the
stage by tens of percent. It moves it by 2.4%. Combined with the barrier and operand-assembly results, the chunk
attention's time is the mma plus shared-load stream itself, running at ~53% of fp16 peak, and no structural knob
on this arrangement moves it.

The reference's exact transposed arrangement (Q as B, C->B conversion for the probabilities) is the one thing not
tried. On this evidence it is a multi-day rewrite whose nearby relatives all measured flat, and the expected
landing (~70% of peak, 105 s -> 92 s at 251k) still trails llama.cpp's 80 s. Recommendation: stop the rewrite and
spend the budget where the measurements point -- the layer split (15% of a turbo block: hop 6.8 + merge 20 ms at
131k) and the dense stages.
