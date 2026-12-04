---
id: RV-20261204-02
date: 2026-12-04
status: approved
reviewer: DesignReviewW3
round: 5 (sign-off)
subject: P-20261204-02 (plans/20261204_inkling-ludicrous3.md, rev 4) — Wave-3 inkling pp/tg execution plan
---

# Review round 5 — sign-off

**Issue 22 resolved.** KD9 (doc :860) now reads "+2.8–4.4%", matching the reprice. Grep-swept the doc +
summary: the served band is **+2.8–4.4%** at every location — banner (:16), WS-T1 gain (:444), OQ3
(:676), KD5 (:843), KD9 (:860), summary (:38). No stale `2.5–4.3`, `+75%`, or `~64` remains. Nothing
else drifted; all round-1…4 fixes hold (flat-grid T1 traced correct against attn.cu, two-kernel PDL
chain race-free, 128-reg cap every M, workspace KS_MAX=4 sizing, whole-file-disjoint PR sets, gate-class
taxonomy, corpus-named speedups, CS=8-only +48 instantiations / ~48 baseline).

## Verdict

**approve** — 0 open issues (0 critical, 0 major, 0 minor, 0 nit).

The plan is a complete, sound implementation contract: six env-gated levers with recomputed gain
arithmetic, correct occupancy/register/workspace analysis, a race-free two-kernel T1 with no residency
hazard, change-type-appropriate gates, and whole-file-disjoint independently-mergeable PRs (PR-3 after
PR-1). Owner decisions remain flagged in Open Questions (T4 worth OQ2, T1 KS=4 third arm OQ3,
decode-verdict re-ruling OQ5) — not blockers. Cleared for implementation.
