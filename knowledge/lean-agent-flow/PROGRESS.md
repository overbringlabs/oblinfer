# Progress

Updated in the same turn as code. This file is the **status head**: the STATE
block below plus the last two dated entries. When an entry ages out of the head,
it moves to `progress/{YYYY-MM}.md` beside this file, unchanged — the journal is the
archive of why, and it is never read at cold start.

Cap: the STATE block stays at or under ~80 lines. If it grows, the oldest
bullets move into the journal; the head answers "where are we", not "how did we
get here".

## In flight

- (none)

## Last completed

- 2026-11-26: `qwen35moe` (Qwen3.6-35B-A3B) on supra, now 2x 5070 Ti: **258,048 tok/s 87.9** (11.4 ms),
  1k 159.2, short 160.1, prefill ~150, ctx 262,144 at 85.5. llama.cpp reference on the same weights is
  51.74 at 258k, so 1.70x. Route: graphs + 16 dims/lane, banded KV with a bandwidth-derived cut, depth-scaled
  splits, the router fix (95 us/launch -> 2.3), the bandwidth-derived expert split, Q4_0 KV, the MTP drafter
  with alpha to 8 measured (0.758..0.900 on generated text), `step_batch` to n=4, and the trunk head through
  the batched kernel. Speculative decoding is wired except the accept loop, which waits on TODO 01.
- 2026-11-25: dual-16 GB Blackwell serving on supra (5070 Ti + 5060 Ti, no P2P). Live llama-swap
  `inkling-2-mini-ingine`: prefix cache to ~237k, prefill ~1.1–2.8k tok/s, decode **108–122 tok/s**
  at that depth with DSpark (real chat). Bar 100–120 at 256k is met at ~237k. Installer and README
  match EP 64/64 + KV-split + `--no-vision --park-mb 0`. Timings on the last SSE chunk.
- 2026-11-24–25: two-GPU engine (second device, hop, EP decode, chunked prefill, KV-split 5/3,
  64/64 experts, child-graph splice, CS=8 cluster fallback).

## Needs a decision

- Second 5070 Ti when it lands: re-measure; even split stays honest. No code required for the bar.

## In-flight claims

- (none)

## Journal

- Older entries: `progress/{YYYY-MM}.md` beside this file (one file per month, newest first inside the month)
