---
id: D-20261203-01
date: 2026-12-03
status: active
areas: [qwen35moe, serving, gates, spec]
question: Bitwise or tolerance-based ids gate for speculative decode?
---

# Ruling: spec gate becomes tolerance-based (Option 1)

Ruled by Isaak 2026-12-03, after the `prose_weather` analysis (Defect A, 92e4cf9;
L-20261203-01): batched verify carries ~4e-4 relative arithmetic noise vs the single-token tree,
so true near-ties flip. Industry check: vLLM (#10318), SGLang, TensorRT-LLM, llama.cpp all ship
the same property with at most a "may differ" caveat; no engine guarantees bitwise spec==plain,
and batch-invariance remains an open research area.

Decision:
1. **Gate**: spec-arm ids may differ from plain only at near-ties. The harness reports a
   flip-distance histogram and per-prompt flip rate as tracked metrics; any break with margin
   (not a tie) remains a hard FAIL.
2. **Policy stays content-aware**: k=3 where spec pays (code, <=131k depth); default OFF for
   long prose (measured 0.98x at 258k). Not a gate question — already banked by the sweep.
3. Rejected (Option 2): bitwise-parity pass over batch MoE/attention/GDN reductions — pays verify
   throughput and levies a permanent ordering tax on kernel work, for a guarantee no persona buys.

Reopen trigger: a customer persona requiring replay-identical output across spec on/off, or a
flip-rate trend breaking the measured ~1-per-250-tie envelope (then the noise floor itself moved
and the numerics question is back, empirically).
