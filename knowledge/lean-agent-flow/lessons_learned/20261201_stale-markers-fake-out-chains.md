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
