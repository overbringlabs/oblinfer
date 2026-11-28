---
id: T-20261128-03
date: 2026-11-28
status: resolved
trigger: resolved 2026-11-28 (spec7): cross-round h'-seeding compounded hidden drift; trunk-rooted
  per-round seeds restored live draft1 to 18/22. Kept as the analysis record for 4-D.
areas: [gpu, qwen38, spec-decode]
question: >
  Live draft acceptance collapsed (E≈1.09 vs the harness-measured 3.42). Which of two named causes is real?
---

# Spec loop is correct but slow — UPDATED 2026-11-28 evening: two fixes landed, wall moved, parked

Attempt 1 (position fix, spec4): R0's first candidate already wrong → H1 (state clobber) dead.
Attempt 2 (latest-candidate chaining + h′ bootstrap, spec5, `/tmp/qwen38-spec5.log`):

```
R0 p=8  W: 2739 11 1784 1610 | truth 1822.. | accept 0     (seeded from warm hrows[0])
R1 p=9  W: 1822 363 313 198 | ALL FOUR CORRECT | accept 3  (seeded from hrows[0])
R2 p=13 W: 262 713 514 318  | truth 737.. | accept 0       (seeded from hrows[3])
R3 p=14 W: 737 318 390 8    | accept 0                      (seeded from hrows[0])
R4 p=15 W: 307 8 313 333    | accept 0                      (seeded from hrows[0])
```

E_live ≈ 1.05, 16.5 tok/s; ids STILL exact (64/64, gate green all along).

**The live shape now**: the drafter's one-back pair (token, MTP h′ of the predecessor) predicts
perfectly when the seed row is the FIRST chain row of a full-prefix state (R1: 4/4). It breaks
(R2) when seeded from `hrows[a]` with a>0 — deeper chain rows — and unreproducibly at a=0
(R3/R4). Suspects, in order:
1. Chain-row h′ states are valid continuations only within their own chain call; the props chain's
   row-a state at round end differs from what the re-drafts would produce — check by drafting
   `draft_chain([m_a], hrows[a], 1, newp)` IMMEDIATELY after the round's chain (same hrows, no
   verify in between) and comparing to R-patterns; if it hits, the verify/checkpoint window breaks
   the drafter cache rows (restore_gdn does not roll back the MTP cache — it's not checkpointed;
   rejected rows p+a+1..p+w-1 stay in the MTP cache and poison subsequent attention!). ← this is
   almost certainly it: R1 accept-3 left rows 10-12 VALID, R2's own drafts overwrite 13.. ✓ hmm,
   but R0 accept-0 left garbage rows 9-11 poisoned → R1 drafted over them ✓ clean… R3: R2 accept-0
   left garbage rows 14-16, R3 drafts row 14 ✓, chain rows 15-16 rewrite ✓ … the MTP-cache rollback
   gap remains un-excluded: verify step_batch does NOT touch the drafter cache, but the round's
   PROPS CHAIN does write rejected rows. A replay-rollback equivalence argument needs a targeted
   experiment, not armchair.
2. Warm-up row semantics for R0 (same-index seed).

**PRIMARY SUSPECT (found while writing the row-by-row check — explains R1-vs-R2 exactly):** the
drafter MTP cache is never rolled back. A round whose chain ran w rows leaves rows p..p+w-1 written;
on reject at a, rows a+1..w-1 hold poisoned (token, h′) states and the NEXT round's attention
window includes them. R1 worked because its rejected rows (10-12 from R0) were overwritten by its
own correct drafts before it attended to them (full-prefix case); R2 attended row 13 with poisoned
rows ≤12 still in place (R1 accepted to 12, R2's own drafts only overwrite 13-15… wait R1 accepted
ALL FOUR, rows 9-12 valid — R2 drafts 13-15 over… the exact over/under pattern needs one printed
case, see experiment). Either way llama.cpp solves this by saving/restoring the drafter context on
reject (context_checkpoint_rollback for draft contexts) — the qwen38 loop has GDN rollback but NOT
the MTP cache. Fix direction: the drafter cache rows past the accept point are simply stale — the
next chain's overwrite covers positions it attends ONLY IF drafts fill the same positions; make the
round always re-draft from position p (it does) and verify no query reads rows beyond its own
position… rows 0..pos are all read — rejected rows at pos ≤ newp ARE in the window. Real fix:
checkpoint/restore the two drafter planes (1 MB at 256k… actually 2 planes × max_pos × 2 heads × 256
× 2B ≈ 537 MB at 258k — or restore-by-rewrite: re-run the accepted prefix through the drafter, which
the chain already does every round from position p — the poison window is rows p_old+a+1..p_old+w-1,
positions < newp — NOT overwritten by the next round (drafts start AT newp). Hence: next round must
either (a) checkpoint the drafter planes too (D2D of the row range, cheap: w rows × 2 KB), or
(b) rewrite rows p+a+1.. by re-drafting the accepted prefix (extra chain rows). Option (a) is one
memcpy of ≤ 8 rows — do that.
**FINAL STATE 2026-11-28 (spec6, `/tmp/qwen38-spec6.log`, two fixes + rollback + stats landed):**
ids gate STILL green (64/64). Drafter-plane snapshot/restore now implemented (`snapshot_rows`/
`restore_rows` in mtp.cu, wired into the test) — the poison-row hole is closed regardless.
**live draft1 hit = 1/60** vs harness alpha[1] = 0.836 IN THE SAME BINARY AND RUN. The surviving
contradiction: R1's draft1 hit with the exact pair form the harness scores at 0.87 —
(token=fed[9], hrows[a_prev] = MTP h' after the predecessor row) — and R2, same form, same seed
depth, missed; after R1, every round misses (R3/R4 seeds are clean per the audit above: rows
below the window are rewritten before read, rejected rows restored, hrows untouched by n=1 calls).
Two suspects left, in order of cheapness:
1. **The props chain's row-a h' is subtly not the harness row-a h'** — both are `close_card` rms
   outputs, but the props call runs AFTER the round's own n=1 draft calls touched hrows rows and
   the cache rows p.. — dump `hrows[a]` fp32 (64 floats) after a FULL-ACCEPT round and diff against
   the harness pass's hrows for the same position, one small test addition, one run.
2. mtp-cache WINDOW divergence for rounds whose drafts start mid-window (R2 starts at 13 where the
   last chain ended at 12 — but R1 started at 9 where R0 ended at 11 — OVERWRITING downward may be
   the issue: drafter cache rows above the new chain start hold future-position garbage from the
   prior round's tail, and the store-then-attend order only cleans them as the chain walks up —
   R1 attended rows ≤9 clean (10-11 garbage ABOVE window); R2 attended ≤13... rows 13+ garbage
   ABOVE — same shape — so this only bites if splits read beyond pos. Check the batch store/split
   bounds for pos+n reach.)
If both come up clean, E-collapse gets a fresh session; do not burn a third here. The 4-D snapshot
kernel and staged-ring remain the named speed items after E is restored.

**Unchanged regardless**: 4-D per-row state snapshots (the replay tax) and the staged-ring port are
the speed items after E restores; correctness is done (`1a046dd` + fixes in this file's commit).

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
