# Three-way gap analysis, synthesised (2026-11-29)

Three read-only reviews — prefill kernels, decode+speculation, engine structure — against llama.cpp mainline on
this box (2× 5070 Ti, no P2P). They converge, and one of their findings invalidates how I had been framing the whole
comparison.

## The correction that matters most

**llama.cpp's 6,288 tok/s prefill is a ONE-CARD number.** Their default is `-sm layer`, and their scheduler
host-synchronises between device splits (`ggml-backend.cpp:2297-2301`), so only one card computes at a time. Our
2,851 is a two-card number with a **79/21 work split**: in `ep`, every dense GEMM and the shared expert run on card 0
(`decoder.cu:3449-3510`) while card 1 does its expert half and then idles.

So the comparison was never 2 cards against 2 cards. Per card we are 2.8× behind, and 1.58× of that is our own
imbalance, not their skill: their split vocabulary has no token axis at all (`ggml-backend.h:404-418`), so balancing
dense across the pair is somewhere **we can be ahead**, not somewhere to copy them.

## Prefill, ranked

| # | change | expected | evidence |
|---|---|---|---|
| 1 | **Mirror the 0.83 GB dense + shared-expert weights on card 1 and row-split the chunk's dense stages** | critical path 79 → 50 units: **2,851 → ~4,500 at 1k, 2,139 → ~3,380 at 16k**, bit-exact | `uploader.cpp:357,381`, `decoder.cu:3449-3510`; card 1 has 5.70 GiB free against card 0's 1.44 |
| 2 | **Reshape the GEMM tile to 128 output rows × J tokens with 16 mma per warp per k-step** | dense term 45 ms at 14.6 TFLOP/s → 33 ms; **+15-25%** | theirs `mmq-config-blackwell.cuh:1-35` (I=128, J to 128, 16 C-tiles/warp), ours `prefill_tile.cuh:49-52,843-864` (64×64, 4 mma, 2 barriers) |
| 3 | **GDN: raise parallelism (8-16-column groups, float4 state) then take the WY/MMA form** | 20 ms at **1.2 TFLOP/s** → −8-10 ms occupancy, −16 ms with WY; **+20%** | theirs `gated-delta-net-mma.cu:145-410` (16-token WY block, two-term bf16 residuals), ours `batch_gdn.cu:153-228` (128 blocks, 32-deep FMA chain) |
| 4 | **Attention mma on by default with the GQA group packed into one block**, after fixing the 16k failure | 33 ms → 7 ms at 16k; **+27% at 16k** | ours `prefill_flash.cu:787` (one block per query head, so a KV row is decoded 8×), measured 4.6× on the kernel; the mma path returns nothing at 16k and that bug is the item |
| 5 | Fuse gate+up+GLU into one launch, f16 pair scratch | −3-5 ms, +4-5% | theirs `fusion.cu:1089`, `mmq.cu:171-192`; ours `prefill_moe.cu:152-159,242` |
| 6 | One captured graph per chunk with PDL on the small kernels only | unquantified; PDL is live on Blackwell in their decode path only | ours has `core/pdl.cuh` and zero uses |

Budget behind those numbers, from the config: 4.97 GFLOP a token — dense 52%, routed 40%, shared 5%, GDN 2%, router
1%. **Prefill is not expert-dominated**; the experts are DRAM-bound at 680 GB/s and take 13 ms, while dense takes 45.

## Decode and speculation, ranked

| # | change | expected | evidence |
|---|---|---|---|
| 1 | **Run the accept loop under `ep`** — its verify is 1.68× a token against tp's 2.2×, because ep moves only the MoE stage and tp pays a round for every matmul | 191 → **~213 at 32k (+22%)**; a flag, not a build | `plans/20261128_llamacpp-gap-analysis.md` measured both; they have no such mode (`arg.cpp:2803`) |
| 2 | **Decode attention: one block per query head and a split count from live occupancy** instead of the fixed 64 | 2.95 → ~1.8 ms at 258k, **+16%** | ours `batch_attn.h:5` (135 GB/s), `decode_attn.h:26` (kMaxSplits 64); theirs `fattn-common.cuh:1491-1572` auto-tunes to ≥95% wave efficiency |
| 3 | **Deferred-commit GDN rollback** — replay the pending rows inside the next verify kernel instead of a 63 MB checkpoint plus a replay wave | +6%, zero measurement risk | theirs `llama-memory-recurrent.cpp:233-258` (a counter write), `delta-net-base.cpp:286-311`; ours `decoder.cu:1874-1918` |
| 4 | **Drafter head: split-K over the vocab with a fused argmax, and no host readback per draft** | 470 → ~900 GB/s on the 286 MB head, +4% | ours `mtp.h:29-31,172-177`; theirs samples on the backend (`speculative.cpp:1975-1986`) |
| 5 | Draft-count explorer that tries widths it has not priced yet | +5-15% once 1-4 land; ~0 today | ours `mtp.h:352-400`; theirs has no adaptive rule at all — `n_max` is a CLI choice, and **nothing in their code caps it at 2** |
| 6 | Batch the MTP cache catch-up over the target batch | +2-4% | theirs `speculative.cpp:2098-2200` (device rows, no host copy); ours one `fill_cache` per row |

And the framing fact for decode: our token pays **170 rounds at 8.66 µs = 1.82 ms of 6.40**, where llama.cpp pays zero
per-layer collectives because it splits by layer and runs one card. Expert dedup is *not* a lever — expert bytes are
n× physically, and they pay it too (`mmid.cu:87`).

## Do not do

1. Do not adopt `-sm layer` as a mode here: their scheduler host-syncs between splits, which is why their prefill is
   one card's throughput.
2. Do not chase the collective: their NCCL is 8.23 µs a round, their internal path is our ring, and our rounds overlap
   compute rather than adding to it.
3. Do not add ring slots or streams to the tp step — the rounds are dependent; 5.4 µs is the independent bench, the
   integrated shape is 9.2 µs and deliberately one slot.
4. Do not port `mmid`: our compaction already spans all pairs with a duplicate-free list.
5. Do not add continuous batching for a single-stream objective.
6. Do not revert the KV head split to position bands (+28% at 258k, bit-identical).
7. Do not put PDL on prefill first; their PDL is on decode-shaped kernels only.
8. Do not copy their KV restriction under tensor mode — the docs claim a guard that is not in the tree; our K8V8 head
   split is worth ~10% and half the bytes.

## The accept loop measured on the committed tree (2026-11-29)

Before acting on the ranked list, the loop itself, `QWEN35MOE_MTP_ACCEPT_MODE=spec`, 32 tokens, ids gated:

| depth | plain | loop on | gain |
|---|---|---|---|
| 1024 | 171.48 tok/s | **211.18** (4.74 ms/token, 21.65 ms/round) | +23% |
| 32768 | 163.72 | **205.62** (4.86 ms/token, 19.45 ms/round) | +26% |

Both PASS id-for-id against plain decode. At 32k that is 70% of llama.cpp's 293, and the acceptance was 2.88-3.43
tokens a round.

Two defects the run exposed:
- **Under `ep` the loop FAILs outright** ("FAIL accept loop"), where the earlier agent's table had it beating tp
  (227.5 against 191.3). The likely cause is the drafter's 1.69 GB not fitting beside card 0's experts — the same
  reason that agent found `QWEN35MOE_SPLIT=96` necessary at depth. So the "run the loop under ep" recommendation is
  unproven until the drafter's placement in ep is fixed.
- **Ingest at a 32k prompt is 50 s**, of which the drafter's cache catch-up is ~36 s at 1.1 ms a prompt token against
  the trunk prefill's 11 s. That is now the dominant cost of serving a long prompt, and batching the drafter fill is
  worth more wall-clock than any further decode tuning.
