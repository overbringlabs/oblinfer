---
id: L-20261129-02
date: 2026-11-29
status: standing
areas: [gpu, qwen38, testing, coordination]
touches: ["native/tests/**", "/tmp/gpu-run.sh workflows"]
rule: A supra queue row's verdict is the log's ALL PASS marker beside a checkpoint-loaded run, never the exit code; these tests return 0 on skip.
---

# RC=0 is not a pass: the model tests skip with exit 0

## Symptom

The `mmadepth` queue row reported `RC=0` (and the monitor announced it green). The log held two lines:
"skip: set QWEN38_SNAPSHOT or pass the snapshot directory" + "RC=0". The ids-at-depth gate had not run
at all. The checkpoint directory disappeared from `/DATA/llm/huggingface/hub/` between row runs (an owner
llama-swap disk reshuffle the same day — config backups dated 20261129), and `test_qwen38_mtp.cpp` (and
its sibling gates) `return 0` on the skip path by design, so a missing checkpoint reads as a pass to any
waiter that greps only `^RC=`.

## Cause

Skip-with-zero is correct for ctest (untested cards must not fail the suite) and wrong for a queue
monitor that equates exit code with verdict. Two consumers, one contract — the ambiguity is the trap.

## Rule next time

Queue rows over model gates grep `ALL PASS` and the INFO lines that prove the model loaded (e.g.
"INFO snapshot:"), and treat a bare RC=0 as UNKNOWN until then. When a whole batch of rows turns green
without any INFO output between acquisitions, suspect the skip path first.
