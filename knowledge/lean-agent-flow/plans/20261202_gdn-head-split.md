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

## STATE 2026-12-03 ~06:3x — HALF 4 DONE, PLAN CLOSED (A ratified, D-20261203-01 banked)

Isaak ruled A: split stays OPT-IN; decision entry + reopen trigger banked (same-family bitwise
plain/verify pairing, or explicit tie-re-roll acceptance). Half 4 (6b5c8dd): gdn_* size helpers
single-source ALL flag-shrinkable allocs (acts, batch/chunk scratch, gsnaps/csnaps, checkpoint
ring); flagged streamhashes UNCHANGED vs anchors post-shrink (k2 e91d700c090ad803, tail
eec29f86c214d266 — both sides, idle-card re-verified), b-load ids identical default+flag.
VRAM measured: +100 MiB free/card eager-live (b-load, idle cards); snap/ckpt/scratch classes add
~387 MiB/card by exact alloc math -> ~0.49 GiB/card, ~0.97 GiB total at spec depth. The plan's
1.3 GB/card estimate was high — reported as measured, not as promised. Default-path allocs are
byte-identical to pre-half-4 (helpers return full constants when flag off).
PLAN STATUS: halves 1-4 complete. Open follow-ons live as decisions-reopen-trigger (above) and
the b-m3 ship-battery re-anchor that rides a future default flip; nothing else owed.

## STATE 2026-12-03 ~03:1x — C BATTERY DONE: exposure quantified, verdict = hold opt-in (A)


spec_depth x {default, flag} x 4 windows (serving recipe: chunk-64 ingest, chain 4, samepass, margins):
| window | def gate | flag gate | flag-diverge | min margin DEF (spec/plain) | FLAG (spec/plain) | greedy hash def==flag | flag spec tg |
| k2 2048 | PASS | PASS | — | 0.72/0.75 @L+36 | 0.73/0.73 | e91d700c090ad803 = | 102.39->110.33 (+7.8%) |
| tail 2104 | PASS | PASS | — | 0.51/0.48 @L+41 | 0.54/0.51 | eec29f86c214d266 = | 89.31->96.08 (+7.6%) |
| mid 60k | PASS | FAIL @35 | L+35 | 0.037/0.055 | 0.003/0.009 | af5b3b64f791e945 = | 70.93->78.31 (+10.4%) |
| ses 117k | PASS | FAIL @5 | L+5 | 0.23/1.13 | 0.12/0.56 | (greedy ids bitwise-equal in mtp/b-load rows) | 55.61->61.40 (+10.4%) |
Reading: (1) the plain/greedy stream is BITWISE-stable across configs at every window measured (hashes
equal; the split never moves a committed token on the eager path). (2) The flips are spec-vs-plain
within-run: the flag's verify-path logits differ from its own plain path at razor slots — re-rolled
dice of the SAME class the default carries (def min 0.037 at mid L+35 = the documented 2026-12-01
pair-verify slot; the near-EOS idx5 = w-ses4 class). (3) <=2.1k depth: clean, margins 0.5-0.7,
bitwise-stable spec too. (4) Gain: +7.6..10.4% spec tg, +13.1% pp, rounds 384->288.
C's criterion result: slots under 0.1 EXIST (flag: 0.003, 0.12; default: 0.037 same slots) -> house
precedence (w-ses4: ids-exact violation = block ship) says A: hold opt-in, do not flip default.
Revisit B after half 4 (VRAM) or if a same-family decode gate is built (batch1 n=1 shares the
staged-scan kernel family with verify -> a bitwise plain-verify pairing kills the tie-class by
construction — untested note for the next wave).
BANKED anchors (new streamhash instrument): k2 e91d700c090ad803, tail eec29f86c214d266,
mid af5b3b64f791e945 (all = flag greedy). Logs /home/tisaak/qwen38-par/M-*.log + GDN{DEF,FLAG}.log.

## STATE 2026-12-03 ~00:4x — half 3 SWEEP DONE: gates green except the deep-row luck-bounded flip

Numbers (supra, same recipes): spec tg @116,984 55.61 -> 61.40 (+10.4%), pp 117k 348.0 -> 307.9 s
(+13.1%), eager tg @117k (bench) 41.9 -> 43.4 (+3.6%), rounds/token 384 -> 288, first-token round
calls 8832 -> 6624 (= the 96 dropped qkvz pairs). Unit: kernels_qwen38_gdn_split 44/44 BITWISE;
b-load flagged ids BITWISE-equal; mtp flagged 65-token greedy stream BITWISE-equal to default +
spec==greedy + teacher-forced rows ALL PASS.
THE ONE RED: spec_depth @117k spec-vs-plain diverge@5 flagged. The slot is the w-ses4 family-gap
razor edge (DEF margins there 0.23/1.13, FLAG 0.12/0.56, elsewhere 1.4-21): the gate is luck-bounded
BOTH configs — the house batch-scan-vs-single-row contract is "agreement within fp32 rounding, not
bitwise" (test_qwen38_batch_gdn header), and the split reorders the qkv GEMV (full-row dot vs
half-column partials summed at the round) so the dice get re-rolled. The plan's "h-rows expected
BITWISE-stable" premise was wrong at input projections: heads independent in the BODY, not in the
GEMV accumulation. Ship-bar decision (opt-in vs default-after-margin-quantification) at operator.
DEFERRED: half 4 buffer trims (state/qkvz/gout sizes -> the ~2.6 GB decode-state VRAM recovery),
b-m3 wire rows re-price, margin quantification across the k-window battery if default ship chosen.

## STATE 2026-12-02 ~23:5x — half 3 CODED + unit/flagship gates GREEN; spec/bench sweep running

Landed: 3a 2d05eab (placement GdnNorm DEFECT FIXED — the weight is [v_dim] shared, half-1 had given
it an Output split; flag never ran until now = the lesson L-20261202-04; placement test re-anchored
278/277 default — the stale 408 predated this plan (R2), bisected aca552d — plus flag-path axis
checks), 3b 84aaf1e (batch/chunk <24,8> + oracle group-3/pitch guards + kernels_qwen38_gdn_split
parity test: 44/44 BITWISE incl. snaps rings and the conv/gather csnaps strides; siblings ALL PASS),
3c 68b14ca (card math eager/batch/chunk + build-time out_proj span_begin zero + rounds() 288),
3d 3a234d6 (b-load head_plane_case; flagged b-load ALL PASS on supra: greedy ids BITWISE-equal to
default, determinism PASS, first-token rounds 8832->6624 = exactly the 96 dropped qkvz pairs).
NOTE: the plan's MTP-GDN assumption was moot — mtp.layers.0 is full-attention, classifier ships no
linear_attn there (verified at the read-through).
Running: model_qwen38_spec_depth pair (default vs flag, pppma2 recipe, /home/tisaak/qwen38-par/
GDN{DEF,FLAG}.log, marker GDN-SPEC-DONE) — ids streams MUST be identical; then tg A/B @117k vs
55.5 and the mtp/battery rows. VRAM delta: DEFERRED (half 4 shrinks buffers — by design).
Gate list now includes model_qwen38_placement every wave (L-20261202-04).

## STATE 2026-12-02 ~19:3x — halves 1+2 LANDED (22d0d46, 3149128), half 3 = the model sweep

Done: SplitAxis::OutputHead + plane-run gather (uploader q:k:v = R/5,R/5,3R/5 row runs into one
contiguous card block) + build_matmul view (rows/2, full cols) + shared env flag
placement.h::gdn_split_enabled() + gdn_step_kernel<24,8> + CPU oracle group=3 for 24.
Default path compiled+verified green (b-load ALL PASS + determinism); flag path INERT (body not
yet card-aware) — do not set QWEN38_GDN_SPLIT=1 until half 3 lands.

Half 3 spec (file:what):
1. decoder.cu gdn_qkv_card(:522): gemv rows -> S::LIN_CONV_DIM/2 and S::LIN_VALUE_DIM_TOT/2 under
   the flag; z dest offset a.qkvz + LIN_CONV_DIM/2; DELETE round(:528) when flag on.
2. decoder.cu gdn_body_card(:531): in_a/in_b rows 24 (builder already halves Output rows — pass
   m.rows not the S:: constant); conv: conv_dim 5120, history stride 5120, same per-lin base;
   gates heads 24; step q/k/v pointers = card layout offsets (0, 1024, 2048), v_heads 24, state
   stride lin*24*K*V (buffer stays full-size, stride changes); norm z = qkvz+5120, v_heads 24.
3. out_proj gemv: x = a.gout with span_begin ZEROED under the flag (x is card-local now) — do it
   once at build time (decoder.cpp ~:282 block, after build_matmul(t.out_proj...)), NOT per call.
4. chunk.cu gdn stage: same card dims (find the LIN_* sites ~:300-450; the chunk scan kernel takes
   heads as args — if it hard-codes 48/32 dispatch like gdn.cu did, add the 24 case there too).
5. mtp.cpp/its gdn layers: same mapping (they build via the same placement — verify spans).
6. parity unit test FIRST (no model run): gdn_step_kernel<24,8> on card-24 slice vs full-48 kernel
   heads 0-23 rows => BITWISE equal state+out; and gated_norm/conv 5120-slice vs 10240-slice.
7. then h-rows + battery + margins; ids rows expected BITWISE-stable vs h-baseline (same arithmetic,
   reordered placement); a token flip = hidden cross-head coupling found -> stop + bisect.
VRAM note for the ship commit: conv_state/gdn_state sized LIN-heads × layers per card — halving is
half-4 cleanup (buffers intentionally left full in half 3 to shrink the diff).
