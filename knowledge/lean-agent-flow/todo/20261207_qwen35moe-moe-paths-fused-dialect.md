---
id: T-20261207-04
date: 2026-12-07
status: parked
trigger: the next agent that needs the qwen35moe ctest battery green on an unsloth-dialect checkpoint
areas: [qwen35moe, tests]
question: model_qwen35moe_moe_paths aborts "not placed: mlp.experts.0.gate_proj.weight" on the unsloth
  checkpoint - it is written for the per-expert dialect and the unsloth export fuses the routed experts.
---

# moe_paths needs the fused-expert dialect

`native/tests/model/test_qwen35moe_moe_paths.cpp` builds its reference path by looking up
`model.language_model.layers.<l>.mlp.experts.<e>.gate_proj/up_proj/down_proj.weight` per expert
(:111ff, `ptr()` throws "not placed"). The unsloth NVFP4 export has no per-expert tensors - the routed
experts are fused `[EXPERTS, ...]` planes (the same dialect the shared-expert finding documented), so
the test aborts at load with the snapshot env set. It skips cleanly only without it.

Found 2026-12-07 while gating the ring protocol fix (P-20261207-03 PR-0b): the abort is placement-stage,
structurally unrelated to the ring; the fix's gates ran through the bench (rows bitwise-identical, first
cache block PASS, 20/20 deep runs). The engine itself loads and serves the fused dialect fine.

Fix shape: read the fused planes through the uploader's own placement (the engine's expert-view math in
`tensor_names.cpp`/`decoder.cu` already resolves them) instead of per-expert names, or synthesize the
per-expert table from the fused rows for the reference path. One test file, no engine change.
