---
id: T-20261207-11
date: 2026-12-07
status: parked
trigger: any agent/tool-calling product surface for oblinfer-serve, or Isaak ranks structured
  outputs above the current roadmap.
areas: [serving, scope, cpu]
question: Add OpenAI response_format (json_object / json_schema strict) to oblinfer's server, as seppia ships?
---

# Structured outputs via XGrammar

seppia's design map (R-20261207-04 §6.5; their wrapper text/grammar.cpp is BUSL — reimplement):
vendored XGrammar (THE LIBRARY IS Apache-2.0 from mlc-ai, directly vendorable) compiles a schema to
a pushdown automaton; per decode step a device bitmask restricts logits (zero-spill kernel);
thinking-aware — enforcement activates after the close of the think block (matches our
enable_thinking/preserve_thinking template findings); speculative verification stays enabled under
the constraint (~2% throughput cost measured on 4090); fail-loud HTTP 400 when disabled+requested.

Effort: vendor xgrammar (third_party + CMake), ~400-600 LOC wrapper + one mask kernel + serve
plumbing into the sample step and spec accept path; per-pack template tokens handled by the
tokenizer info. Reopen trigger above; nothing here touches numerics gates (masked steps are
sampling-time only, greedy ids unchanged).
