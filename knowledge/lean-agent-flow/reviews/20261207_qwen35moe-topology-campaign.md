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

| host | pp tok/s @112k | tg tok/s @112k |
|---|---:|---:|
| turbo | 2,881 | 69.1 |
| supra | 4,339 | 202.0 |

llama cannot serve 258k through this seat (ctx 163840); engine 258k rows are engine-only.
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

## Verdicts

1. **Engine beats llama.cpp at pp on turbo: 3,118 vs 2,881 (+8.2%)** at ~105k. PASS.
2. **Engine beats llama.cpp at pp on supra: 6,309 vs 4,339 (+45.4%)** at ~105-112k. PASS. (The
   prior campaign's 4,645 @105k and today's 4,339 @112k are the same seat on its pp-vs-depth slope.)
3. **tg**: engine plain beats llama spec-on on turbo (122.9 vs 69.1, 1.78x). On supra they are at
   parity (199.9 plain vs 202.0 spec); the engine's OWN spec decode (214.5 @105k, P-20261207-02
   close) beats llama's 202.0 by ~6%. PASS both, acceptance caveat on llama's side.
4. **PR-2b value is topology-specific and now priced**: ~50 ms/block hideable on the turbo class
   (+~15% pp ceiling, A-window caps 8-13%); ~4 ms/block on supra (+~1%, do not regress). The
   schedule must be gated on BOTH hosts, and the asymmetric host is where it earns its keep.
   Seat-loading note: the supra row needed 9 serialized attempts - parallel retry attempts raced
   the seat's own load lifecycle; one retry loop at a time converges. Turbo's seat was released
   via GET /unload after its row (it had blocked the qwen4-mtp window; API lifecycle, never kill).
5. FAKE_DEPTH diagnostic broken both hosts (T-20261207-06); serving path unaffected.

## Method notes

- Rows: model_qwen35moe_bench DEPTHS=32768,105472,258048 GEN=512 PREFILL=batch (locked per run).
- Seat rows: POST /completion (llama-swap :8935), timings from the response; one collision caused
  a seat OOM crash when my chain guard self-matched pgrep and ran the seat against the engine
  (T-20261207-06 sibling lesson: chain guards must not match their own command line).
- Probes: QWEN35MOE_CHUNK_PROF=1 QWEN35MOE_TP_SPIN=1 (f9b1eb8/761f609).
