# Stale completion markers fake out chain watchers

2026-12-01, qwen38-parity session (post-crash resume).

A chain of GPU runs gated on marker files (`while [ ! -f X-DONE ]`) died on two naming collisions with
pre-crash artifacts of the same names: a `FLASH-DONE` from yesterday and an `e-k3mid.log` from this
morning. The monitor saw them at first poll, declared "ALL CHAINS COMPLETE" in 0.1 s, and exited —
while the real k-curve was still running its first leg. The same rerun also hid a false negative:
`compute-sanitizer` is not on the bare-ssh non-login PATH, so the sanitizer "completed" (marker was
written by a script whose only output was `command not found`, RC absent from my grep set).

Rules for chained runs on supra:

1. The writer script must `rm -f` its own marker as its FIRST action, before any wait loop; a watcher
   only trusts a marker whose mtime is newer than the launch.
2. Marker + log names for a re-run of yesterday's experiment get a new suffix (`-v2`, date), never reuse.
3. A chain log that ends without an explicit `RC=` line is a crashed leg, not a slow one — every
   launcher appends `echo RC=$?` and every watcher includes `RC=` in its patterns.
4. Resolve CUDA tools by absolute path (`/usr/local/cuda*/bin/...`) in ssh-launched scripts; bare PATH
   differs from interactive shells.

Cost: ~40 minutes of false "done" and one sanitizer leg re-queued. No correctness impact — the model
battery itself (9 runs, all gates) completed cleanly under its own fresh markers.

## Addendum 2026-12-02: a hung holder starves every queue on the lock

A chained spec_depth run spin-hung (host 100%, no log progress) while holding `/tmp/supra-gpu.lock`
from 04:31 to 18:14 — blocking a colleague's bench and two of my own chains for the whole afternoon.
Marker hygiene was followed; the missing rule was time: **every chained GPU run must be wrapped in
`timeout <upper-bound>`**, and a lock holder with no log mtime movement for > 2x the expected run
length is a hung holder — sample it (`/proc/PID/syscall`), kill your own, free the queue, note it on
the board. Suspect class for the hang itself: partial incremental rebuild after a header member add
(ABI skew between test TU and cached library objects) — force `--clean-first` when a class layout
changes.
