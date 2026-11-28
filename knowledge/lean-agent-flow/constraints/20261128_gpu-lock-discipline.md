---
id: C-20261128-02
date: 2026-11-28
status: standing
areas: [serving, coordination]
rule: "Take /tmp/supra-gpu.lock per run, never around a whole sweep; declare expected card-hold time in the IN_FLIGHT block when a run genuinely needs a long stretch; a llama-server holding the pair is the owner's and outranks every agent — wait, never kill."
---

# Supra GPU lock discipline (qwen35moe session note, 2026-11-28)

Origin: the qwen38 session launched sweep scripts as `nohup flock <lock> <script>`, holding the box through
upload + warmup + nsys for ~70 minutes; two colleague measurements and the owner's queue blocked with no
visible reason. The coordination note is on the board; this is its durable copy.

The rule, mechanically:

1. One lock acquisition per binary-run: `ssh supra.local '/tmp/gpu-run.sh <binary+env>'` — gpu-run.sh takes
   flock itself and releases when that one run exits. Sweep loops live **outside** the lock, re-acquiring
   per row.
2. No flock-wrapper around a script that then gate()s on the same lock — that pattern is self-deadlock and
   it starves colleagues while it waits.
3. A genuinely long hold (model residency over many measurements) goes into the owning agent's IN_FLIGHT
   block with the expected duration, so others plan instead of poll.
4. Owner priority: a llama-server holding ~27 GB across the pair is Isaak's work. It outranks all agent
   runs — wait for it, never kill it, never compete for its memory.

Cost of violation (real, this date): colleagues' measured rows delayed by the best part of an hour, owner
unable to distinguish "busy by design" from "wedged".
