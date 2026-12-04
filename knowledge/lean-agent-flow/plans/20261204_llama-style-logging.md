---
id: P-20261204-02
date: 2026-12-04
status: active
areas: [logging, serving]
question: Should ingine log the same way llama.cpp does — end-of-request timings plus the two throttled live progress lines — without touching any GPU path?
---

# Plan: log like llama.cpp (request timings parity)

Owner ruling 2026-12-04: "Do what llama.cpp does." Read as: adopt llama.cpp's logging shape,
not its features. Nothing about the GPU path, the graphs, or the flag set changes.

## What llama.cpp does (evidence, not inference)

`~/build/llama.cpp`, `tools/server/server-context.cpp`:

- End of request, once per request — `print_timings()` (line 769):
  - `prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)`
  - `       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)`
  - `      total time = %10.2f ms / %5d tokens`
  - `   graphs reused = %d`, `  graph reallocs = d / d (same size / changed size)`
  - `draft acceptance` block when spec (we already log the equivalent counters: `spec_rounds`/`spec_accepted`)
- Live while a request runs, throttled — `print_timings_pp()` (line 755): `prompt processing, n_tokens = N, progress = p, t = X s / Y tokens per second` — only when `t_prompt_total >= 3000 ms`, and `print_timings_tg()` (line 743): `n_gen = %d, tg = X t/s, tg_3s = Y t/s` — only when `n_gen >= 100`, at most one print per 3 s.
- Copy of these lines per request; per chunk/token lines do not exist. We must not add per-token or per-chunk prints.

## Steps

| # | Step | Write-set | Deps |
|---|------|-----------|------|
| 1 | Add the three-line eval block (`prompt eval time` / `eval time` / `total time`) to the request log in the scheduler, host-side, from existing `GenerateStats`. Keep the current custom `prompt=… completion=…` / `reuse=…` lines untouched in the same place. | `native/src/engine/scheduler.cpp` | — |
| 2 | Add the two live lines, throttled exactly as llama.cpp: `prompt processing …` when the prompt has taken >= 3 s (unthrottled below that, one line max per 3 s), `n_gen = …, tg = … tg_3s = …` once >= 100 generated, at most one per 3 s. Host-side wall-clock; no GPU sync, no events, no per-chunk prints. | `native/src/engine/scheduler.cpp`, `native/src/engine/scheduler.h` (the two print-throttle counters) | 1 |
| 3 | Bench lines (`apps/bench`): leave alone — it already prints `prefill N tokens: X tok/s` + `decode at M: Y tok/s`, which is the same pair of numbers in a different format. Out of scope. | — | — |

## Gates

- Both live lines print exactly once per long-enough request (prompt >= 3 s; generation >= 100 tokens); a short request shows end-of-eval block only, exactly like llama.cpp prints nothing live for a short run.
- No new `cudaStreamSynchronize`/`cudaEvent*` in the diff (grep the two files).
- Request log text ends with the three lines; the existing custom lines still print.
- Build green (`cmake --build build`), one smoke run, no GPU harness beyond the standard GPU-lock discipline (`/tmp/gpu-run.sh` stays out of the plan; the logging change is CPU-side).

## Non-goals

- Graph/reused-graph lines (we track no graphs), `draft acceptance` (we keep `spec_rounds`/`spec_accepted`), llama.cpp's `-progress`/`--log-disable` flags, per-token progress bars.
- Changing what the custom lines print or the default log level.

## Open questions for the owner

1. Live-progress lines (`prompt processing…`, `n_gen …`) — include, copying llama.cpp's triggers exactly (>= 3 s prompt, >= 100 tokens, <= 1 print / 3 s)? (Recommended: yes — they are the only prefill/decode "progress" llama.cpp shows, and they are the point of the request.)
2. Keep the existing custom per-job lines (`reuse=…`, `prompt=…/completion=…`, `spec_rounds`) alongside the new block, or make the new block the only request line? (Recommended: keep — llama.cpp prints both the request line and the timings block; dropping is a user-visible regression for our spec reporting.)
3. `total time` line — the only one of the three that needs a wall-clock stamp captured at request start. Capture it at `submit` (host-side), not from the end-of-request `::now()`. (Recommended: yes, so `total time = prompt + decode` is honest.)

## Status

| item | status |
|------|--------|
| owner ruling 2026-12-04 | "1. yes, 2. yes" — live lines in, custom lines stay |
| step 1 (eval block) | done — f263881, corrected in the follow-up fix commit |
| step 2 (live `n_gen` line) | done — f263881 |
| step 2 (live `prompt processing` line) | not started — needs a callback seam in `Generator::generate` (prefill has no callback); awaiting an owner ruling |
| step 3 (bench) | not in scope |
| smoke run on GPU | not run (no GPU window); build green and `serve_scheduler` passes |

## Status table

| # | state | owner | note |
|---|---|---|---|
| 1 | done | agent | prompt count = `prompt_tokens - reused_tokens` (llama.cpp's `n_prompt_processed`); `/max(…, 1)` guards |
| 2a | done | agent | `n_gen >= 100`, at most one print per 3 s |
| 2b | blocked | owner | the pp line needs a generator-level callback (contract change across 4 packs), not a scheduler-only edit |
| 3 | out of scope | — | — |

Open question 3 is superseded: `total time` = `prefill_seconds + decode_seconds` from `GenerateStats`.
A submit-time stamp would add queue wait, and `prefill_seconds` already measures the phase itself.

Status table last updated: 2026-12-04

## Rollback

Additive log lines. Revert the 2-file diff; nothing else changes.

## Note on performance

The three end-of-eval lines are host-side formatting and need no GPU work. The live line(s) are
throttled (>= 3 s, one print per throttle window) and carry host-side wall-clock arithmetic; no
`cudaStreamSynchronize` or event is added, so the async pipeline and CUDA-graph paths are untouched.
The one thing that would cost performance — a live progress line driven by a GPU sync — is what this plan
explicitly does not do.
