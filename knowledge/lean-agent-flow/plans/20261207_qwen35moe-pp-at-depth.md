---
id: P-20261207-02
date: 2026-12-07
status: done
areas: [qwen35moe, serving, gpu]
question: How does qwen35moe close the pp-at-depth gap to llama.cpp (0.73x @105k on the unsloth arm),
  given that the two "obvious" levers (3-term bf16 GDN WY, tensor-core chunk flash) are already shipped?
---

# qwen35moe pp-at-depth: attribution first, then the two real deltas

Isaak 2026-12-07: "scope lever 1 — and fold in lever 2 if it's the same seam", following the deep
pp/tg campaign (rows banked `~/keep/q35-depth-unsloth/`, both hosts).

## 0. The re-scope (why the levers as stated are dead on arrival)

Direct reads, today:

- **Lever 1 (3-term bf16-split GDN WY) is already in the tree.** `arch/qwen35moe/kernels/batch/batch_gdn.cu:309-423`:
  WY solve, C=16, `al*bh + ah*bl + ah*bh` three-product form (:322-324), ldmatrix + XOR swizzle everywhere,
  state in registers across the call. The header comment (:329) says so outright: "This is llama.cpp's
  `gdn_single` schedule (ggml-cuda/gated-delta-net-mma.cu), with our fp32 inputs". Default ON for every
  prefill chunk (`kGdnWyMinRows = 64`, :845; scan-vs-WY measured 1.49-1.59x).
- **Lever 2 (tensor-core flash at head_dim 256) is also in the tree.** `arch/qwen35moe/kernels/attn/prefill_flash.cu`:
  `mma.sync.aligned.m16n8k16.row.col.f16.f16` (:650) with staged KV (`kAttnMma`) and pre-dequantized f16
  scratch arms (`kAttnMmaV2`/`kAttnMmaV2F16`); `attn_mma_` default ON (model/decoder.cu:4650). The "FFMA
  unless QWEN35MOE_ATTN_MMA=1" comment at :4648 gates the **step** path only — the chunk mixer takes mma.
- llama.cpp's GDN dispatch (`gated-delta-net-mma.cu:469-500`) also uses **C=16** — no chunk-width delta.
- qwengine's MoE prefill (`src/kernels/moe/moe_prefill.cu:1-60`) is NVFP4→BF16 tiles on the same m16n8k16
  HMMA + cp.async ring — same family as ours; whether ours is the SIMT-dequant form at prefill is unverified.

So the 1.35x pp deficit @105k (engine 3,431-3,495 vs llama 4,645; banked truth-table said the same shape
for nvidia: -27% vs their plain) is NOT operand math in the two big stages. It is one (or a mix) of:

1. **GDN occupancy slicing.** llama picks the schedule by grid-vs-SM count: whole-head V=128 when
   `H*n_seqs*2 > nsm`, else V=32 slices with 1-or-2 blocks/SM for register budget
   (`gated-delta-net-mma.cu:478-499`). Ours is fixed V=32 x 4 slices = 128 blocks/seq regardless. At
   supra (70 SM) a 128-block grid is 1.83 waves — a 33% tail; whole-head (32 blocks) is 0.46 waves.
2. **Which attention arm actually ran at 262144.** The f16 scratch is allocated iff free VRAM covers
   `2*f16_bytes + 64 MiB` (model/decoder.cu:4715-4727) and falls back to v1 silently; qwen35moe prints no
   startup arm line (qwen38's step 0 landed that line for its pack only). Today's logs carry no arm record.
3. **MoE prefill form + dense GEMM tiles** — unattributed share of the 175 ms/block.

## 1. PR-0 — attribution, no numerics (the gate for everything else)

- Add the qwen35moe startup config line mirroring qwen38's: attention arm (FFMA/v1/v2/v2-f16), kv_f16
  scratch allocated yes/no + bytes, GDN form (WY/scan), chunk rows/card, FP8Mma on/off. (model/decoder.cu
  init + ensure_chunk; ~30 lines, zero risk.)
- Stage anatomy @105k on both hosts: `QWEN35MOE_CHUNK_PROF` per-stage ms/block (it exists; extend to the
  megatron chunk if it refuses) + one nsys lap against the llama.cpp seat process for their stage split
  (their kernel names are the comparison: `gdn_single`, `fattn_mma`, `mmq`, `mul_mat_id`).
- Deliverable: `reviews/20261207_qwen35moe-pp-at-depth-anatomy.md` with a per-stage table (ours vs theirs,
  same depth) and a ranked, MEASURED lever list. Kill anything PR-0 attributes < 10% of the block.

## 2. PR-1 — GDN occupancy-adaptive slicing — **KILLED by PR-0 (2026-12-07)**

> R-20261207-01 §2: `gdn_wy_kernel` measures 1.8% of the block (4.6 ms of 273). There is no 31%-tail
> prize to win in a stage that costs 5 ms. Kept for the audit trail; the levers that survived
> attribution are PR-1' and PR-2' below.

## 2'. PR-1' — FP8 grouped expert tiles — **LANDED 2026-12-07 (06d9167), +55% pp @105k**

> The grouped QMMA tile learned the e4m3+row-scale dialect (MoeRows::row_scale folded into the store,
> DenseRows default 1.0 keeps the dense arm bitwise) and replaced the SIMT sub-block fallback as the
> megatron chunk default. Turbo: pp 1,871 -> 2,897 @105k, 2,133 -> 3,545 @32k, 1,489 -> 2,082 @258k;
> rows gate 4.7e-01 -> 7.9e-02 PASS; parity gate RC=0 first time; serve coherent. QWEN35MOE_CHUNK_FP8SIMT=1
> pins the old arm. **Supra MEASURED (owner-authorized seat unload): pp @105k 5,717 / tg spec 214.5;
> pp @258k 4,146 / tg plain 157.7; RC=0 both — the engine beats llama.cpp (4,645 / 207.3 inflated)
> at depth on both metrics.** R-20261207-01 §3 has the final table and the stale-binary A/B lesson.

## 2''. PR-2' — staged bf16 exchange — **CLOSED AS NO-OP (R-20261207-02 §1)**

`post_sum_bf16` has no staged path and needs none: the zero-copy kernel already __stwt's uint4-packed
bf16 to mapped host memory and consumes with __ldcv uint4 vector reads — same wire bytes as any staged
mirror, minus two extra copies and an unpack. The 652 µs average is the peer-wait at a lockstep
rendezvous; staging cannot shorten it. The successor lever is chunk pipelining (R-20261207-02 §2).

## 3. PR-2 — attention arm at depth — **answered by PR-0 for 105k; open at 262144**

The startup line shows v2 + f16 scratch ALLOCATED at max_pos 105k — 51 MiB/side (the split gives each
card one KV head). At 262144 the same sizing needs ~134 MiB/side against a ~300 MiB spare — the
`enough` gate may fall there; the line now prints "NOT allocated -> v1 fallback" loudly when it does,
so the ladder decision is on the record instead of inferred. Follow-up (not a lever): if the 262144
boot shows the fallback, size the scratch to `used_rows` (pos+n at request time) instead of max_pos.
Bitwise-safe either way (arm choice is numerics-visible → ids gate + record-and-tolerance if it moves).

## 4. PR-3 — MoE prefill form — **folded into PR-1' (the funded lever)**

PR-0 attributes 104 ms/block (40%) to the fp8 SIMT sub-block fallback — see PR-1'. The qwengine recipe
(NVFP4→bf16 tiles, cp.async ring, `moe_prefill.cu`, Apache-2.0, lineage "Adapted from ingine") is one
of the two implementation options named there; our NVFP4 grouped tiles already exist and are cheap
(24 ms for 32 layers), so the port target is the e4m3+row-scale dialect of the same tile.

## 5. Explicitly not in this plan

- Chunk width C: no delta exists (both engines at 16).
- D3/two-card prefill: NO-TRANSFER (R-20261206-01 §3.8 — 16 GB cards).
- PDL chains, budget scheduler: decode/serve-side, not pp.
- The tg verdict is already banked (plain 1.75x at 258k; llama's 207 @105k is an acceptance-shaped
  filler artifact — do not chase it with prose-identical claims).

## 6. Success bar — MET AND EXCEEDED

pp @105k supra >= 4,180 (0.9x llama) after PR-1+PR-2, parity (>= 4,645) as the stretch, with ids bitwise
on the anchors and tg rows unmoved. Every arm that moves ids goes through the D-20261204-02
record-and-tolerance ruling, not a re-banked anchor.

> Measured: **5,717 = 1.23x** (bar 0.9x, stretch 1.0x both cleared); tg spec 214.5 beats their inflated
> 207.3. Ids: near-tie flips tracked, not re-banked (R-20261207-01 §4); tg rows unmoved (122.6 vs 122.8
> turbo plain). The plan is DONE; PR-2' (staged bf16 exchange) stays open as opportunity, not deficit.
