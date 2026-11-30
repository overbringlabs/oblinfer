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
