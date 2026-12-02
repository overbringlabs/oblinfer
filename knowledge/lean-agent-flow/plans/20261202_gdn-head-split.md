# GDN-per-card head split: implementation plan (qwen38's kv-head analog)

Deliverable of the 2026-12-02 wire analysis (T-20261202-01). Goal: kill the qkvz exchange round —
3 rounds/layer -> 2 on 48 of 64 layers (GDN layers), ~-1/3 of all wire sync points, est +8-15% tg,
plus ~2.6 GB decode-state VRAM recovered (conv/gdn state is currently FULL width on BOTH cards).

## Why the round exists (placement.cpp, verified 2026-12-02)

InQkv/InZ/OutProj carry SplitAxis::Input (column-split): each card gemvs all 10240/6144 rows over
ITS HALF of HIDDEN columns => partial qkvz => summed by round(:528). Both cards then run the full
head-width body on the summed plane. GDN heads are independent (conv per-channel, recurrence per
head, norm per head — audited clean in gdn_body_card, decoder.cu:531-580), so each card can run
only ITS heads if each card can only COMPUTE its heads' rows: flip InQkv/InZ to Output-axis splits
over head blocks.

## The design

Per card d, owns value heads [24d, 24d+24) and key heads [8d, 8d+8) (Shape27: 48V/16K per layer,
halves integral in both). Card-local layout per plane is contiguous:
  qkvz_c = [q_h 8x128=1024 | k_h 1024 | v_h 24x128=3072 | z_h 3072]  (8192 rows, was 16384)
so ConvStep/gdn kernels keep their plane-concat assumptions with halved totals:
  LIN_KEY_DIM_TOT -> 1024, LIN_CONV_DIM -> 5120, LIN_VALUE_DIM_TOT -> 3072 (card constants).

### Touch list (file:what)

1. placement.cpp: InQkv/InZ/InA/InB/Conv1d/ALog/DtBias -> SplitAxis::Output with head-block row
   ranges; build_matmul already does Output rows/2-full-cols for gate/up (66d4f4f pattern — reuse;
   NOTE the ranges are per-PLANE contiguous slices of the checkpoint rows: q rows [2048d*? ...]:
   checkpoint layout is [q16|k16|v48] planes concatenated => card ranges = 3 (or 1 for z/a/b)
   contiguous row runs per plane — span builder must emit MULTI-RANGE spans OR rows get gathered at
   load (weights.cpp) into one contiguous per-card block — RECOMMEND load-time gather (one memcpy
   loop, runtime stays single-range).
2. weights.cpp: gather in_qkv/in_z/conv_w/in_a/in_b/a_log/dt_bias rows per card into the card
   block order [q_h|k_h|v_h] (z separate plane already contiguous).
3. decoder.cu: gdn_qkv_card drops round(:528), gemv rows use card dims; gdn_body_card pointer
   offsets = card constants (q=0,k=1024,v=2048,z=+5120); conv_state/gdn_state/history sized per
   card (halve!); gated_norm z pointer + v_heads=24; MTP drafter (mtp.cpp) has its own GDN layer —
   same treatment; a.qkvz/a.qkv2/a.gout buffers half width.
4. chunk.cu + gdn_chunk_scan: identical card-local head walk (the chunk pass has its own gdn stage
   with snap rings — same halving; kSnapWin copies halve too).
5. graph module: buffer sizes are derived from the same constants — verify capture sizing.
6. placement axis_of + kRoundsPerToken: 2*64*3 -> mixed count (GDN layers 2 rounds, attn layers 3:
   their qgate/y story unchanged) — the token-stream math and ALL banked rows RE-ANCHOR (rounds
   change -> exchange sequence in graphs changes).

### Gates (hard order)

- Unit: gdn parity test — split body vs full body on SAME inputs must be BITWISE per head block
  (heads independent; a mismatch = hidden cross-head op found, stop and investigate).
- ids-exact battery + h-rows: expected BITWISE-stable token streams (same arithmetic per head).
- margin audit + b-m3 wire rows re-price; tg @117k A/B vs 55.5 baseline (QWEN38_GDN_SPLIT knob).
- VRAM: report state-buffer delta (expect ~1.3 GB/card recovered at 262k).

### Sequencing

Day 1: placement + weights gather + decode path + unit parity. Day 2: chunk path + mtp + battery +
rows. Ship as default only on bitwise battery; opt-out kept for bisection.

## Explicitly NOT in scope

The attention qgate round (attn layers keep their shape — Q heads already per-card, the qgate
round is input-split partials over 7168 rows: same trick applies LATER, one layer class at a time).
