---
id: T-20261201-03
date: 2026-12-01
status: parked
areas: [qwen35moe, multi-gpu, serving]
question: Which layer-mode gaps must close before layer mode serves, and what triggers each?
---

# Layer-mode remainder after the batch/decode fix (2026-12-01)

Four named gaps, each with its trigger. All found while resolving the prefill faults
(plans/20261130_qwen35moe-handoff.md status table).

1. **Packed checkpoint + layer arena**: `upload_tensor_parallel` registers placed entries only under the
   source name for packed expert blocks (`uploader.cpp` packed branch), while the decoder resolves
   `mlp.experts.<e>.gate_proj.weight`. A packed export therefore fails at init with "tensor not placed"
   (clean failure, no silent wrong bytes; today's nvidia export is per-expert and fine). Close it when a
   packed export (e.g. an APEX gate_up layout) is to run on a layer arena: map the packed block into
   per-expert placed entries the way the ep uploader does.
2. **`record_linear_layer(0, ...)` hardcodes span 0**: with the spec module's rollback on
   (`options.rollback` -> `record_linear_inputs(true)`), span-1 layers record qkv/a/b from card-1 buffers
   through card-0 streams/buffers. Fix before running spec on layer mode; replay reads must be span-keyed
   like the state pairs. Trigger: any spec-decode run with `QWEN35MOE_SPLIT_MODE=layer`.
3. **MTP expert tables under the layer arena**: `mtp.cu` resolves expert planes via `ptr()` (span-correct)
   but its block arithmetic and the step_batch/test skips have never been exercised end-to-end on layer
   mode. The test's own line says it: "skip MTP expert run: the tp arena splits the block". Trigger:
   spec/MTP gates after the `chunk_trunk` wiring lands.
4. **Graph capture + collapsed roles**: `ensure_layer_roles` snapshots `s_`/`s1_` into `streams_[]` on
   first use; a graph path that swaps `s_` afterwards would leave the snapshot stale, and the handoff's
   `cudaStreamSynchronize` cannot run inside a capture. `QWEN35MOE_GRAPH=1` with `layer` is untested and
   expected to misbehave; refuse it explicitly at init (one line) when someone asks for graphs on turbo.
   Trigger: graph-on serving experiment in layer mode.
5. **`read_linear_state` / `reset_linear_state` stay member-bound**: both resolve the trunk recurrence through
   `gdn_state_`/`conv_state_` (`if (!tp_)`), which `rebind_acts` points at the *active* card, so in layer mode
   span 1 reads the same array as span 0 and a reset zeroes only one card's slots. The chunk/step paths are
   unaffected (they use the bound pair deliberately, per layer); what is wrong is the per-span *view*:
   `QWEN35MOE_STATEDIAG=1` in layer mode compares one card against itself, and `model_qwen35moe_bench`'s
   `spans` is 2 there. Fix: key both on `tp_ || layer_split_` and address `acts_[span]` on `phys_[span]`.
   Trigger: the state-diag run in layer mode, or step 5's spec gates, which reset and read per span.
