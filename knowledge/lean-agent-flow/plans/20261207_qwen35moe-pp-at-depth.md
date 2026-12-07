---
id: P-20261207-02
date: 2026-12-07
status: proposed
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

## 2. PR-1 — GDN occupancy-adaptive slicing (the one concrete delta found)

- Template the WY kernel over `V in {32, 128}` and blocks-per-SM, port llama's selection rule
  (grid vs nsm), keep C=16 and the 3-term product. Our swizzle pitch already parameterizes on V
  (`kPitchV`); whole-head V=128 reuses the state-in-registers layout at 4x columns/warp budget —
  occupancy math first (register file: 128x32 fp32 state = 16 KB/block = fits one block/SM at 256
  threads; llama's `whole_head` path is exactly this).
- Gates: `kernels_qwen35moe_batch` WY oracle (bound unchanged — per-column arithmetic is invariant to
  slicing, so ids MUST stay bitwise); bench pp @32k/105k/258k x3 both hosts, 4% spread bar; tg rows
  unchanged.
- Expected: the 1.83-wave tail is ~31% of GDN stage time at supra; GDN is 30/40 layers. If PR-0 says the
  GDN stage is, say, 35% of the block, this is worth ~1.25-1.35x on pp — the whole gap.

## 3. PR-2 — attention arm at depth (conditional on PR-0)

If the arm fell to v1/FFMA at 262144 because the f16 scratch can't fit next to 13 GB of weights: the fix
is capacity-side (scratch sized to the CHUNK rows x used KV, not max_pos — the prefill only needs
`[used_rows, kv_heads, 256]` f16 per side, and `used_rows <= pos+n`, so at 105k depth it's ~270 MB/side,
not the 262144-sized ~1 GB). Re-scope the allocation to depth-at-need + the ladder already prints the
rung. Bitwise-safe (arm choice is numerics-visible → ids gate + record-and-tolerance if it moves).

## 4. PR-3 — MoE prefill form (only if PR-0 attributes >= 15%)

Port the qwengine recipe (NVFP4→bf16 tiles, cp.async ring, fused shared+gate write) with attribution
header (Apache-2.0; lineage note: theirs is "Adapted from ingine", a sibling — our own
`prefill_moe`/`wgemm` equivalents may already be that form; PR-0 decides).

## 5. Explicitly not in this plan

- Chunk width C: no delta exists (both engines at 16).
- D3/two-card prefill: NO-TRANSFER (R-20261206-01 §3.8 — 16 GB cards).
- PDL chains, budget scheduler: decode/serve-side, not pp.
- The tg verdict is already banked (plain 1.75x at 258k; llama's 207 @105k is an acceptance-shaped
  filler artifact — do not chase it with prose-identical claims).

## 6. Success bar

pp @105k supra >= 4,180 (0.9x llama) after PR-1+PR-2, parity (>= 4,645) as the stretch, with ids bitwise
on the anchors and tg rows unmoved. Every arm that moves ids goes through the D-20261204-02
record-and-tolerance ruling, not a re-banked anchor.
