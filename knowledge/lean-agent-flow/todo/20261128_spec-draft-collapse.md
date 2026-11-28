---
id: T-20261128-03
date: 2026-11-28
status: parked
trigger: Next session on qwen38 Phase 4. Correctness is done and committed; this is the speed half of 4-C.
areas: [gpu, qwen38, spec-decode]
question: >
  Live draft acceptance collapsed (E≈1.09 vs the harness-measured 3.42). Which of two named causes is real?
---

# Spec loop is correct but slow — two hypotheses, one experiment each

Measured 2026-11-28 (`/tmp/qwen38-spec3.log`, commit following `7d1f122`): 64 tokens in 59 rounds,
ids identical to greedy — accept/rollback/commit proven. But rounds/tok ≈ 1.09 means W[1] == m[0]
almost never holds: the round's first candidate is wrong ~90% of the time while the teacher-forced
harness measures alpha[1]=0.836 in the same binary's same run.

**H1 — the round-start chain call clobbers the re-draft state (code-order, test).**
`spec3` added `dr.draft_chain(W, h, w, p, props)` whose result is never read, but which overwrites
`hrows` and the drafter cache rows the per-candidate drafts had just produced — `h = chain_hidden +
a*HIDDEN` then feeds the NEXT round a row written by the discarded call. Delete the dead call (or
move it before the candidate drafts) and re-run: 1 build + 1 gated run. Prediction if H1: E jumps to
≈3.2-3.4, tok/s ≈ 50 (replay tax remains).

**H2 — row-0 hidden pairing (trunk h vs mtp h′) matters more than the one-off argument allowed.**
Old spec3 code fed trunk stash rows and got E≈2.0; new code feeds hrows[a] and got 1.09. If H1's fix
leaves E < 2, A/B the pairing explicitly (one-line source swap at the round tail, same binary twice).

**4-D regardless — kill the replay tax.** step(n=4) 36.4 ms + restore+replay(a+1 rows) ~30 ms per
round: E=3.4 pays ~20 ms/token. Per-row state snapshots inside `gdn_steps_kernel` (state already in
registers between positions; writing k snapshots costs ~0.7 ms bandwidth, ~633 MB/card at k=4) turn
rollback into one 0.35 ms copy from snapshot a. Projected: (36.4+3.5+1+0.4)/3.4 ≈ 12 ms → ~80 tok/s,
then staged-ring (-4 ms verify) and deeper k push past llama.cpp's 82.
