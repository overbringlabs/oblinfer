---
id: L-20261204-02
date: 2026-12-04
areas: [process, qwen38, gates]
rule: A decision's status says whether it was reversed, not whether its premises still hold. Before treating a standing ruling as a blocker, re-read the code it describes — and when a premise has drifted, annotate the body and re-file the question; never silently re-decide it.
---

# A standing decision can outlive its premise

`decisions/20261130_mma-experimental-verify-bitwise-prereq.md` (D-20261130-01, status *standing*)
kept the qwen38 prefill GEMM in its slow arm for five days on two premises, both of which had quietly
become false:

1. **"Ffma ships as the default chunk engine."** `model/chunk.cu:259-267` falls back to
   `gemm_mode = 1` = `MmaF16`. The default moved from Ffma to MmaF16 with no superseding decision —
   a code change silently executed half of a ruling that was never reopened.
2. **"The identity contract (spec == plain, ids-exact) outranks the pp gain."** D-20261203-01 retired
   that contract three days later in favour of a tolerance gate. The blocker was lifted by a ruling
   about something else, and nobody went back to check what D-20261130-01 was still holding shut.

Cost: the product ships the F16 prefill arm (~1,950 tok/s @8k derived, 1,270 @117k measured) while
every pp number in `PROGRESS.md` is the FAST arm (2,814 @8k, 1,657 @117k) — a **1.3-1.5× gap between
the reported and the shipped engine**, hidden behind an env var that no launcher sets.

This is a distinct failure from `20261202_pinned-env-hides-shipped-default.md`. That lesson is about
*measurements* pinning an override and never testing the default. This one is about a *ruling* whose
description of the default went stale, so the default was never re-examined either. Same blind spot,
two doors: the pinned-env lesson would not have caught it, because here the benchmark arm and the
ruling agreed with each other and both disagreed with the code.

Rules extracted:

1. **A blocker citation is a claim about code.** When a plan or review says "blocked by D-…", read the
   lines that decision describes before accepting the block. `status: standing` means "not
   reversed", not "still accurate".
2. **Annotate, do not rewrite.** Decisions are history. The fix is a dated annotation in the body
   naming the drifted premise and pointing at the evidence, plus a new TODO row re-filing the
   question for the owner. Reversing a ruling is a new decision and belongs to whoever owns it.
3. **Check for id collisions when a ruling is cited as a blocker.** Two decisions carried
   `D-20261203-01` (qwen38 GDN split, qwen35moe spec gate) and six live references resolved
   ambiguously. A blocker you cannot uniquely name is a blocker you cannot check.
4. **Front-matter is parsed.** D-20261130-01 had no terminating `---`, so the index generator was
   reading the `decision:` and `follow-up:` keys out of an unterminated YAML block. Closed this turn.

Applied in `reviews/20261204_qwen38-pp-tg-headroom.md` Finding 9 and
`todo/20261204_qwen38-fast-default-gate.md`.
