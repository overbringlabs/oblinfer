---
id: D-20261130-01
date: 2026-11-30
status: standing
areas: [qwen38, serving, correctness]
question: Ship MmaF16 chunked prefill (+38% pp short, +26% at 117k) although its 117k spec-vs-greedy identity row fails?
decision: No — MMA stays behind QWEN38_CHUNK_MODE as experimental; Ffma ships as the default chunk engine.
  The identity contract (spec decode output == plain-decode output, ids-exact) outranks the pp gain, and the
  failure is structural, not noise: verify runs step_batch (batched GEMVs, 1.2e-4 off scalar step per
  L-20261129-04), so the gate has always depended on logit margins; MMA's f16 staging moved a tie inside the
  EOS/newline cluster at a turn boundary (idx5 of the 117k row). Same trap guards the flash row.
follow-up: Prereq task filed — verify-vs-step bitwise GEMVs (promoted from plan row 4's perf framing to a
  correctness item). When verify is bitwise-equal to step for identical state, prefill engine class stops
  mattering for ids and MMA + flash re-gate cleanly.
---

## Annotation 2026-12-04 (R-20261204-01) — premise drifted, ruling text untouched

Filed by the headroom investigation, not by a ruling. (This body also closes the front-matter block,
which had no terminating `---` — the index generator parses it as YAML.)

Two factual premises of this decision no longer hold, so it should not be read as the current barrier
on its own:

1. **"Ffma ships as the default chunk engine" is false today.** `model/chunk.cu:259-267` falls back to
   `gemm_mode = 1` = `MmaF16` (W4A16 + W8A16) when `QWEN38_CHUNK_MODE` is unset, and `mode_for()`
   (`chunk.cu:290-296`) then selects `MmaF16` for every weight type. `Ffma` (mode 0) is reachable only
   by pinning the env. The default moved from Ffma to MmaF16 with no superseding decision.
2. **The blocking contract was retired three days later.** This ruling's reason was "the identity
   contract (spec decode output == plain-decode output, ids-exact) outranks the pp gain."
   D-20261203-01 (`decisions/20261203_spec-gate-tolerance-based.md`) replaced that contract:
   spec-arm ids may differ at near-ties, flip-distance and flip-rate became tracked metrics, and only
   margin breaks FAIL. The follow-up prereq above was therefore resolved by relaxing the gate rather
   than by making verify bitwise.

Still true and still binding: `FAST` (mode 4 = NVFP4 TC on the MLP + FP8 QMMA on GDN/Attn) is **not**
the default, and every pp figure in `PROGRESS.md` (2,814 tok/s @8k, 1,657 @117k) is the env-pinned
FAST arm. The shipped product runs the F16 arm (~1,950 @8k derived, 1,270 @117k measured).

Whether FAST becomes the default is re-filed for an owner call as
`todo/20261204_qwen38-fast-default-gate.md`; it needs the inkling-style multi-slice quality gate
(PPL / mean-KL / top-1), not a bitwise argument. Superseding this ruling properly is that decision's
job, not this annotation's.
