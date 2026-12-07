---
id: L-20261207-06
date: 2026-12-07
status: standing
areas: [process, tooling]
rule: A local-model subagent loop must FORCE the report — cut its tools for the last turns and
  inject "budget exhausted, output the report now" — small models over-explore and never volunteer;
  and use the served model's NATIVE tool-call format, never a text protocol.
---

# L-20261207-06: subagent loops need a forced-report endgame

Evidence (this session, MiniCPM5-15B-A2.5B via lancer llama-swap, harness
`/tmp/sealkv-study/harness.py`): four of six missions hit their iteration cap with **zero report**
while happily exploring (M2 26 it, M3 32 it, M3b-run1 20 it, M5-run1 14 it, ~4-14 s/iter). Two
fixes made every subsequent mission land: (1) after `cap-2`, drop the `tools` array from the
request and append a steering user message ("output the full report NOW, partial coverage + an
uncovered-list is acceptable") — a model with no tools writes text; (2) on `finish_reason=length`
mid-report, run a no-tools continuation loop and concatenate. Separately: the first harness used a
hand-rolled `CALL: TOOL args` text protocol — the model answered with its template's native XML
function syntax and burned 26 empty iterations in 26 s; llama.cpp serves structured `tool_calls`
when the request carries `tools`, so use them (capabilities.tools in the config was the tell).
Budget guidance from the timings: ~6-15 s/turn on the 4070S; a useful scope per mission is ~5
questions with a stated tool-call budget (M5's four-question brief delivered a complete,
file:line-grounded map in 137 s; 9-section briefs cap out).
