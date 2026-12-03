---
id: L-20261203-03
date: 2026-12-03
status: standing
areas: [supra, tooling, coordination]
rule: "Before rebuilding anything in a mirrored work tree, check the build dir's CMAKE_HOME_DIRECTORY - a mirror's sources and its binary can belong to DIFFERENT trees; and before re-implementing a lever a review told you is open, grep the code for its flag name first - today's 'top two inkling levers' were both already shipped by a colleague session while the reviews were running."
---

# A bench tree that builds from somewhere else, and two levers that weren't open (2026-12-03)

## What happened

1. I0 follow-up: the plan said to re-run inkling rows from `/home/tisaak/work/ob-ink-ep` (the
   "isolated" scout bench tree). Its `native/build/apps/bench/ingine-bench` was a Dec 2 binary.
   rsync'd current sources into ob-ink-ep, touched, `make` -> "all Built targets", mtime unmoved.
   Root cause: `build/CMakeCache.txt` carried `CMAKE_HOME_DIRECTORY=/home/tisaak/work/ob-ingine/native`
   - the build dir compiles a THIRD tree (ob-ingine, itself stale, pre-compaction). Syncing the
   mirror's sources rebuilds nothing; the binary silently stays old code. My engine-row chain would
   have "confirmed" the banked rows of obsolete code and I would have called the compaction lever
   dead-by-measurement. Fixed with a fresh `build-h4` configured from ob-ink-ep itself.
2. Both reviewer-promoted inkling levers (I3 kv-split 4/4, I1 hop-return compaction +11-20%) had
   ALREADY been shipped the same day by a colleague commit `b64ed49` (13:58) while the adversarial
   reviews were running - the scout material behind both reviews was hours stale, and my "design"
   note re-derived a plan whose primitives already exist (`hop_compact()` default ON,
   `moe_rows_scatter`, `rank_base` suffix). The reviews were still worth running (they found the
   llama.cpp draft-is-net-negative fact and the physics corrections), but implementation must start
   from `grep`, not from a review doc.

## The rule

- Supra has many mirror trees (ob-38, ob-lay, ob-ingine, ob-ink-ep...). Before trusting or
  refreshing ANY build: `grep CMAKE_HOME_DIRECTORY <builddir>/CMakeCache.txt`. Rebuild = verify the
  binary's mtime actually moved AND its source home is the tree you synced. When in doubt, a fresh
  build dir costs 15 min and one false conclusion.
- A lever list is a claim about the tree AT REVIEW TIME. Before writing a single line against an
  "open" lever: `grep` its feature word in the current sources + `git log --since=<review date>`.
