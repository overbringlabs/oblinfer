---
id: T-20261208-01
date: 2026-12-08
status: open
trigger: funded by D-20261208-01 (turbo must run layer mode; this is the path)
areas: [qwen35moe, serving, hardware]
question: Make the unsloth NVFP4+FP8 checkpoint servable in layer mode on turbo, then beat llama
  there - the three gaps the ruling exposed.
---

# Layer mode on turbo: the engine-coverage gaps between the ruling and the kernels

Isaak corrected the framing (2026-12-08): the checkpoint is NOT the obstacle - unsloth's own
DGUF/GGUF of the same weights has run TP and PP on these boxes for months in llama.cpp. The guard
at decoder.cu:2147 is an engine-coverage confession ("the EP/layer DECODE path only ever built the
NVFP4 arm"), and its message ("do not run this checkpoint") misdirects. The data is e4m3 planes +
one BF16 scale per output row - the same tensors the tp-megatron tables already read.

Measured gaps, precisely (all in the engine):

1. **Decode kernel lacks the fp8 arm.** `fused_experts.cu` (the EP/layer single-token path) reads
   e2m1 nibbles + block scales only. The fp8 math already exists in `split_gate_up_rows_kernel` /
   `split_down_rows_kernel` (megatron TP): e4m3 bytes, fp32 accumulate, one BF16 row scale applied
   to the finished dot, no scale2. Port to the whole-plane form + a per-layer format flag on
   FusedExpertLayer (the table builder already resolves the WeightScale slots - they ARE the row
   vectors).
2. **Chunk prefill is nearly done**: the grouped tile's Fp8Mma arm (PR-1') takes full planes
   (inter_dim=MOE_INTER is its original EP shape); the selection at :5652 hardcodes
   `tp_ ? experts_fp8 : false` - replace with a per-layer byte test stored at init.
3. **Remove the guard** once 1+2 land; replace with the format flag driving the right arm.
4. **Fit**: layer mode at 262144 misses by 238 MiB (replicated dense ~1.6 GB/card over TP
   splits). Options: KV ladder degrade before refuse, trim the 512 MiB workspace, or ship
   196608 on turbo. Decide with measurements.
5. **Spec/MTP on layer mode** (Phase 4 step 5) - without it layer-mode tg is hop-bound like
   llama's; the product story needs it. Order: 1,2,3 (make it RUN correct), 5 (make it FAST),
   4 (make it FIT max ctx).

Gate: layer-mode arm vs tp-megatron arm bitwise on rows + first cache block + chunk-vs-token
parity at 105k on turbo.

## 2026-12-08 landing + the inkling lesson (Isaak: "look at what inkling does on turbo's topology")

Gaps 1-3 LANDED IN CODE (this checkout, canonical; compile-clean, gating on turbo):
format flag on FusedExpertLayer/BatchExpertBlock (set from the plane byte count in the fused
table builder, copied by the batch table); fp8 arms in fused_experts.cu + batch_moe.cu (the
meg split kernels' math on full planes) incl. FP64 CPU refs; chunk selection reads the flag;
shared-expert fp8 arms at all three widths (single-token via the ep fp8_gemv sequence, verify
via fp8_gemv_batch + row_scales_for, chunk via chunk_dense(Fp8)); the guard is OUT.

THE MODE CHOICE, measured (superseding the EP-first guess in this file's earlier revision): the
inkling precedent (expert_split_hop: x+idx+wts out, FP32 partial [m,H] back, hop as captured child
graph, kv_split riding on EP, no allreduce) is real and inkling ships it on turbo - but for
qwen35moe it loses: measured tonight at 105k batch pp EP 2377 vs TP 3126, at 2k decode EP 98.5 vs
TP 159.2. The ep step reads the FULL dense (~4.5 GB) on the primary per token; inkling's dense is
small, so its shape does not transfer. LAYER MODE is the turbo profile (the ruling's original
prescription): it halves per-card bytes without allreduce, hops once per token like llama, and
NOW RUNS the unsloth export (guard + head test fixed). Open gaps, in order:
- FIT: layer at 262144 misses by 238 MiB (measured: 579 MiB free on the primary after init,
  weights 10285+12525 MiB). Options: trim the 512 MiB workspace, KV ladder degrade before refuse,
  or ship 196608 on turbo. Decide with measurements.
- SPEC ON LAYER (Phase 4 step 5): spec rollback's span-keyed recording, MTP tables on layer,
  graphs refused until role-snapshot is capture-safe. Without it layer tg is hop-bound like
  llama's (~135 @25k); with it the target is llama's curve x the acceptance factor.
EP stays supported and gated-correct (its rows are now in the record); layer mode's fp8 arms share
every kernel EP just used, so the bitwise gates carry both.

LIVE TOPOLOGY (measured 2026-12-08, ssh turbo.local): HEADLESS - both 5060 Ti at 16311 MiB,
2 MiB used. NO DESKTOP TAX ANYMORE; the plans' "GPU0 ~2 GB desktop / GPU1 clean x8" prose is
the old config. PCI tree: GPU1 (09:00.0) hangs off CPU root port 03.1 = the x16 slot; GPU0
(04:00.0) is behind the X570 chipset = x4. No bifurcation. Consequences:
- PRIMARY MUST BE PINNED: QWEN35MOE_DEVICES=1,0 (the auto-select rule "clean GPU1 when the
  free-VRAM delta > 512 MiB" is a no-op now - both cards read equal - and would pick GPU0=x4).
- The inkling asymmetric-split precedent (--expert-split 72 toward the fast card) applies to
  qwen35moe EP on turbo once the 64/64 baseline lands.
- This workstation (~/github/oblinfer, single 4070 SUPER) is NOT turbo; all GPU runs go over
  ssh; all code lands in this checkout.

Build order now: (1) gate the fp8 arms on turbo EP (boot, greedy vs the tp-megatron arm,
chunk-vs-token parity), (2) ep-vs-tp-vs-llama bench rows at 25k/105k/250k pp+tg-spec,
(3) asymmetric expert split if the x4 card idles, (4) the fit ladder question is moot on EP
unless 262k proves tight.
