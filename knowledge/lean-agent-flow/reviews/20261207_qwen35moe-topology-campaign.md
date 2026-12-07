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

1. **Engine beats llama.cpp at pp on turbo above ~45k ctx: 3,118 vs ~2,600 @105-109k (1.20x)** —
   corrected against the DB cold rows (the earlier "+8.2% vs 2,881" cited a sweep row with cache
   help). Below ~45k llama wins pp on turbo (verdict 4). PASS at target depths, LOSS at shallow.
2. **Engine beats llama.cpp at pp on supra: 6,309 vs 4,645 @~105k (1.36x)** — DB-matched depth
   (the +45.4% paired engine@105k against llama@112k; at matched ctx it is 1.36x). PASS.
3. **tg - AXIS CORRECTION (Isaak, 2026-12-08): the metric that matters is SPEC-ON tg.** The
   original row 3 paired engine-PLAIN against llama-SPEC - wrong axis. Corrected AGAIN the same
   day against the llama-swap activity DB (real agentic usage, the canonical reference - the
   seat-sweep rows are biased by concurrent owner traffic and by the sweep's own prefix cache):
   **turbo engine tg 174.1 vs llama ~124-136 @25k (1.3x), 155.4 vs ~85 @81-105k (1.8x), 112.2 vs
   ~55 @191k (2.0x); supra engine 284.3 vs ~280 @25k (1.01x), 256.3 vs ~233 @81k (1.10x), 200.4
   vs ~172 @191k (1.17x), ~175 vs 137.4 @250k (~1.27x).** The earlier supra "1.37x @81k" is
   RETRACTED - the 186.5 llama row was concurrency-depressed; the DB's multi-turn curve (~233 at
   matched ctx) is the honest number.
4. **NEW WEAKNESS, recorded honestly (turbo DB, cold-prefill rows): llama's layer-split pp BEATS
   our TP pp below ~45k ctx on turbo** - DB cold rows 4,147@26.9k / 4,082@23.9k / 4,164@20.8k vs
   engine bench 3,834@32k. The TP allreduce wire is pure cost at small batch; the crossover to
   engine-favor is ~45-50k (engine 3,118 vs llama ~2,600 @105-109k = 1.20x, widening with depth).
   The 2b-4 deferred-consume schedule attacks exactly this: at depth it is worth +8-13%, at
   shallow ctx it is the difference between winning and losing pp on the turbo class.
5. **Retracted citations**: the "llama tg 69.1 @112k turbo" (56-token stub) and the supra seat-
   sweep tg rows (concurrency-depressed) - superseded by the DB curve. The engine's 211.1 shallow
   row (Dec 6) vs today's 170.9 is prompt-acceptance (2.5 vs 1.85 tok/round), NOT a regression -
   no decode-path change landed between them; same-build serve row 164.2 @105k Dec 7 corroborates.
6. **PR-2b value is topology-specific and now priced**: ~50 ms/block hideable on the turbo class
   (+~15% pp ceiling, A-window caps 8-13%); ~4 ms/block on supra (+~1%, do not regress). The
   schedule must be gated on BOTH hosts, and the asymmetric host is where it earns its keep.
   Seat-loading note: the supra row needed 9 serialized attempts - parallel retry attempts raced
   the seat's own load lifecycle; one retry loop at a time converges. Turbo's seat was released
   via GET /unload after its row (it had blocked the qwen4-mtp window; API lifecycle, never kill).
7. FAKE_DEPTH diagnostic broken both hosts (T-20261207-06); serving path unaffected.

## The canonical llama reference (activity DBs, both hosts, 2026-12-08)

Isaak supplied the llama-swap activity tables (`llama-swap-logs.sqlite`, model_id = the Qwen3.6
seat). These are real-usage rows - multi-turn agentic sessions with cache hits, thousands of
generated tokens - and they are now the reference of record; sweep rows must be sanity-checked
against them (concurrency and prefix-cache state bias ad-hoc sweeps). Extracted curves:

- **supra tg@ctx (multi-turn, steady decode)**: 287.6@8.5k, 282.6@16k, 279.4@29k, 276.3@35k,
  263.5@49k, 251.4@63k, 240.1@72k, 226.7@86k, 221.1@99k, 216.2@108k, 206.1@120k, 193.7@142k,
  176.6@181k, 169.6@197k (cold pp 3,489), 163.5@211k, 157.4@227k, 137.4@251k.
- **supra pp (cold, cache=0)**: 4,785@84k, 4,745@65k, 4,645@106k, 4,339@113k, 3,489@197k.
- **turbo pp (cold)**: 4,164@21k, 4,082@24k, 4,147@27k, 3,626@47k, 2,637@109k, 2,581@109k,
  2,699@109k, 2,528@113k - the sub-45k layer-split advantage over engine TP pp (verdict 4).
- **turbo tg (cold-ish sessions)**: ~135@5k, ~128@10k, 124.1@30k, 106.7@49k, 90.5@85k, 85.1@96k,
  82.1@104k, 71.4-54.2@109-113k, ~60@190-210k, 43.8@200k.
- Caveat kept from Isaak: some turbo rows predate the 5060 Ti pair (4070 SUPER + 4060 Ti 16 GB
  era); era attribution needs timestamps. The deep-ctx turbo rows used in verdicts match the
  Nov 29 agentic JSONL (plans/20261129_llamacpp-turbo-turns.jsonl), which is Blackwell-era.

## Method notes

- Rows: model_qwen35moe_bench DEPTHS=32768,105472,258048 GEN=512 PREFILL=batch (locked per run).
- Seat rows: POST /completion (llama-swap :8935), timings from the response; one collision caused
  a seat OOM crash when my chain guard self-matched pgrep and ran the seat against the engine
  (T-20261207-06 sibling lesson: chain guards must not match their own command line).
- Probes: QWEN35MOE_CHUNK_PROF=1 QWEN35MOE_TP_SPIN=1 (f9b1eb8/761f609).
