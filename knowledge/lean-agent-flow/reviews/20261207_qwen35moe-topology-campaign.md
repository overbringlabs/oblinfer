---
id: R-20261207-03
date: 2026-12-07
status: current
areas: [qwen35moe, serving, hardware, fleet]
question: Does the engine beat llama.cpp on BOTH fleet topologies, and what does each topology cost?
---

# Topology campaign: engine vs llama.cpp on turbo (x4+x8) and supra (Gen5 x8/x8)

Per D-20261207-03 (Isaak): both topology classes are first-class targets - the X570 consumer class
(one CPU-direct slot + one chipset x4) is the mainstream dual-GPU box, and the X870E workstation
class (Gen5 x8/x8 CPU bifurcation) the other. Rows measured 2026-12-07 evening, unsloth NVFP4 arm
(safetensors, K8V8, megatron TP, chunk 1024, ring fix f9b1eb8), vs the LibertAIDAI Q8mix+MTP
llama-swap seat (ctx 163840, spec n=2, q8_0 K/V, -fa on) on the same GGUF repos both hosts hold.

## Engine rows (pp tok/s chunked prefill | tg tok/s plain decode at real depth, GEN=512)

| depth | turbo pp | turbo tg | supra pp | supra tg |
|---|---:|---:|---:|---:|
| 32768 | 3,834 | 145.1 | 7,767 | 230.0 |
| 105472 | 3,118 | 122.9 | 6,309 | 199.9 |
| 258048 | 2,223 | 93.6 | 4,475 | 157.5 |

## llama.cpp rows (seat, spec ON; prompt 112,512 tokens mixed prose+code, n=512, temp 0)

| host | pp @105k | tg @105k | tg @258k |
|---|---:|---:|---:|
| turbo | 2,881 | see sweep rows below | cannot (ctx 163840) |
| supra | 4,339 | 186.5 (sweep, prose) | 89.9 (prior prose row) |

llama.cpp seat rows, same prose prompts as the engine sweep (measured 2026-12-08, seat spec MTP
n=2; the 5k row on each host is seat-load-warmup contaminated and discarded):

| host | pp @25k | pp @81k | tg @25k | tg @81k |
|---|---:|---:|---:|---:|
| turbo | 4,825 | 3,079 | 138.3 | 87.4 |
| supra | 5,946 | 4,697 | 272.3 | 186.5 |

llama tg carries the filler-acceptance caveat (MTP n=2 on repetitive synthetic text accepts high;
the campaign's known 316.3 trap) - treat llama tg as an upper-ish bound, not a clean plain rate.

## Phase probe per topology (mixer-y rounds, ms per 1024-row block)

| phase | turbo c0 | turbo c1 | supra c0 | supra c1 |
|---|---:|---:|---:|---:|
| pack (own 4 MB write) | **27.9** | 13.3 | 9.6 | 8.8 |
| wait (peer fill visible) | 1.9 | **25.5** | 0.5 | 3.0 |

Turbo: card0 sits behind the X570 Promontory-21 chipset bridge at Gen4 x4 (C-20261207-01) - its
pack is 2.1x slower and card1 waits ~50 ms/block on it. Supra: Gen5 x8/x8, symmetric, total wait
~4 ms/block (12x less). The wire tax is a TOPOLOGY property, confirmed both directions.

## Engine spec sweep rows (serve --spec, same prose prompts, 2026-12-08, both hosts)

| host | depth (actual tok) | pp | tg spec | acc (tok/round) |
|---|---:|---:|---:|---|
| turbo | 3,921 | 3,810 | 170.9 | 157/85 |
| turbo | 25,033 | 3,721 | 174.1 | 137/90 |
| turbo | 80,553 | 3,190 | 155.4 | 143/85 |
| turbo | 190,919 | 2,464 | 112.2 | 121/76 |
| supra | 3,921 | 7,540 | 280.3 | 165/84 |
| supra | 25,033 | 7,470 | 284.3 | 152/77 |
| supra | 80,553 | 6,406 | 256.3 | 143/87 |
| supra | 190,919 | 4,938 | 200.4 | 144/84 |

NOTE: serve-side pp runs ~7% under the bench pp at matched depth (chunking path differs); the
verdict rows below use the bench number for engine pp (3,118 @105k turbo) and note the serve
number where the comparison came from the sweep.

## Verdicts

1. **Engine beats llama.cpp at pp on turbo: 3,118 vs 2,881 (+8.2%)** at ~105k. PASS.
2. **Engine beats llama.cpp at pp on supra: 6,309 vs 4,339 (+45.4%)** at ~105-112k. PASS. (The
   prior campaign's 4,645 @105k and today's 4,339 @112k are the same seat on its pp-vs-depth slope.)
3. **tg - AXIS CORRECTION (Isaak, 2026-12-08): the metric that matters is SPEC-ON tg.** The
   original row 3 paired engine-PLAIN against llama-SPEC - wrong axis. Spec-vs-spec, same prose
   prompts, same hosts, measured 2026-12-08: **turbo engine 174.1 vs llama 138.3 @25k (1.26x),
   155.4 vs 87.4 @81k (1.78x); supra engine 284.3 vs llama 272.3 @25k (1.04x), 256.3 vs 186.5
   @81k (1.37x).** The engine wins spec-tg on both hosts at every matched depth; the turbo margin
   widens with depth (llama's decode is hop-bound on the layer-split pair, the engine's TP split
   degrades slower). PASS.
4. **Retracted citation**: the earlier "llama tg 69.1 @112k turbo" was a 56-token short generation
   (pred_ms 810 for 512 requested) - steady-state timing invalid; superseded by the sweep rows.
   Acceptance counts (engine ~1.8 tok/round prose vs llama 95-99% on its MTP n=2 drafts) are NOT
   directly comparable across drafters - compare end-to-end tg only.
5. **PR-2b value is topology-specific and now priced**: ~50 ms/block hideable on the turbo class
   (+~15% pp ceiling, A-window caps 8-13%); ~4 ms/block on supra (+~1%, do not regress). The
   schedule must be gated on BOTH hosts, and the asymmetric host is where it earns its keep.
   Seat-loading note: the supra row needed 9 serialized attempts - parallel retry attempts raced
   the seat's own load lifecycle; one retry loop at a time converges. Turbo's seat was released
   via GET /unload after its row (it had blocked the qwen4-mtp window; API lifecycle, never kill).
6. FAKE_DEPTH diagnostic broken both hosts (T-20261207-06); serving path unaffected.

## Method notes

- Rows: model_qwen35moe_bench DEPTHS=32768,105472,258048 GEN=512 PREFILL=batch (locked per run).
- Seat rows: POST /completion (llama-swap :8935), timings from the response; one collision caused
  a seat OOM crash when my chain guard self-matched pgrep and ran the seat against the engine
  (T-20261207-06 sibling lesson: chain guards must not match their own command line).
- Probes: QWEN35MOE_CHUNK_PROF=1 QWEN35MOE_TP_SPIN=1 (f9b1eb8/761f609).
