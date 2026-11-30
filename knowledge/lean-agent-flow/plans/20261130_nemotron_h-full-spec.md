# Nemotron-H full-spec build: design

Written 2026-11-30 after the operator chose **full-spec build** and a parity bar of **512k / 1M context
(if possible with MTP)**. This is a design for approval, not an implementation plan.

## Decision

Build the whole `arch/nemotron_h` serving path before taking the first llama.cpp parity measurement on turbo:

- Lightning 30B-A3B NVFP4 base + MTP head + DFlash/DSpark drafter.
- Bolt 74B-A9B-24GB text core as a second shape, including its per-block MoE configs.
- Two-GPU residency on turbo, decode and prefill, up to the checkpoint context limits.
- No tensor split on turbo. No supra work. No P2P assumption.

The operator was told this is the highest-risk slice with no early parity numbers and chose it anyway. Internal
unit checks still gate each component; only the llama.cpp head-to-head benchmark is deferred.

## Facts that constrain the design

| checkpoint | arch | layers | context | notes |
|---|---|---:|---:|---|
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` | `NemotronHForCausalLM` | 52 (23 Mamba / 23 MoE / 6 attn) | 1,048,576 | 128 experts, top-6, one MTP step with 2 physical layers |
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DFlash` | `DFlashDraftModel` | 6 | 1,048,576 | separate drafter, hidden 2688, 32/2 heads, head_dim 128 |
| `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` | `NemotronH_Omni_Reasoning_V3` | 88 (40 Mamba / 40 MoE / 8 attn) | **262,144** | LLM core `NemotronHPuzzleForCausalLM`; no MTP; per-block MoE configs |

MTP / DFlash do **not** extend maximum context. Therefore:

- Lightning parity target: 512k and 1M, with MTP/DFlash enabled where the baseline can use them.
- Bolt parity target: 256k, its config ceiling. 512k/1M is impossible for Bolt without changing the model.

Bolt source config was read 2026-11-30: hidden 4096, 32 attention heads, 2 KV heads, head_dim 128, 128 Mamba
heads x 64, 8 SSM groups, state 128, conv 4, chunk 128, shared expert 5376, 14 distinct MoE block configs with
expert counts 240/304/368/432/496 and top-9, `routed_scaling_factor` 5.0. It ships vision/audio outer config; this design
covers the **text LLM core only**. Vision/audio stay out of scope unless the operator says otherwise.

## Components to implement

All work stays under `native/src/arch/nemotron_h/` plus the existing shared `core/safetensors`, `kernels/quant`
and `kernels/dense` code. Reuse the qwen35moe pack for MoE/attention kernel patterns; do not add a dependency.

1. **Shapes and tensor names**
   - Keep `Shape<...>`; add `Shape74` with Bolt's 88-entry block table and text dimensions.
   - Extend the shape model to carry per-MoE-block expert count, top-k and intermediate width. Lightning keeps a
     uniform specialization; Bolt reads `block_configs` at load time.
   - Classify `backbone.layers.*.mixer.*`, `*.mlp.*`, attention, MTP and draft tensors; reject unknown names loudly.

2. **Weight residency and upload**
   - Read NVIDIA safetensors (52 Lightning shards; Bolt shards from `model.safetensors.index.json`).
   - Decode NVFP4/FP8 with the existing `kernels/quant` format: codes + scales + per-tensor/row factors from
     `hf_quant_config.json`. No GGUF conversion path.
   - Place weights across two devices by layer, not tensor split. Keep the existing `second_gpu`, `expert_split`
     and KV-hop conventions where they fit; add a Nemotron-H-specific residency plan only where they do not.
   - Host RAM staging must stay bounded; stream shards through pinned buffers like qwen35moe/qwen38 uploaders.

3. **Mamba-2 mixer**
   - Decode: `in_proj` -> gate / conv input / dt split, causal conv1d over 4 taps with bias, FP32 SSD recurrence,
     RMSNorm groups, `out_proj`. Per-layer conv and state buffers.
   - Prefill: chunked scan at `chunk_size` 128, same arithmetic as decode at the boundaries; one small CPU/device
     reference check for chunk boundary equality before wiring the pack.
   - Bias and time-step handling from the config: conv bias true, projection bias false, `time_step_min` 1e-3.

4. **MoE**
   - Router: BF16/f32 gate over 128 (Lightning) or per-block 240/304/368/432/496 (Bolt) experts, top-6 / top-9, sigmoid,
     `norm_topk_prob`, routed scaling 2.5 / 5.0.
   - Routed experts: non-gated relu2 NVFP4 W4A16 at width 1856 (Lightning) or per-block widths (Bolt), plus the
     shared expert at 3712 / 5376. Reuse the fused expert kernels where shapes match; generalize only the shape
     parameters, not the arithmetic.
   - Decode and prefill paths must produce the same routing and reduction order within the existing tolerance.

5. **Full attention**
   - Six Lightning / eight Bolt layers, 32 query heads, 2 KV heads, head_dim 128, full rotary, no bias, full causal.
   - KV cache type follows the checkpoint: FP8 for Lightning; read Bolt quant config and honor it.
   - Decode kernel from qwen35moe/qwen38; prefill tile from qwen35moe. Keep the six/eight-layer slot tables.

6. **MTP and speculative decode**
   - Lightning MTP: one prediction step, physical attention + MoE block at logical layer 52.
   - DFlash drafter: 6 layers, separate safetensors, target embeddings/tokenizer inherited from Lightning.
   - DSpark Markov head if the downloaded draft carries it; otherwise report it as unavailable rather than
     inventing weights.
   - Draft acceptance path must work at 512k/1M without recomputing the full target prefill on every accepted token.

7. **LLM core serving path**
   - `ingine-serve -m <Lightning|Bolt dir>` resolves the pack by `config.json` and selects shape.
   - Decode graph and prefill both run on two devices; no per-token host sync beyond the existing scheduler.
   - Tokenizer/chat template from the checkpoint; smoke test one short greedy prompt before the parity benchmark.

## Verification plan

Unit checks during implementation (not parity benchmarks):

- `model_data_check.cpp` extended for `Shape74`, block tables and per-block MoE configs.
- Tensor-name classifier fixture over the downloaded index: every tensor classified or explicitly skipped, no
  silent drops; quantized tensors carry a scale.
- Mamba-2 decode vs chunked prefill boundary equality on a small deterministic state.
- Router top-k/normalization against a CPU reference for both Lightning and one Bolt block variant.
- Build: default pack and `-DINGINE_ARCH_PACK=nemotron_h`, both clean.

Parity benchmark after all components land:

- Baseline: `~/ggrun/.bin/llama-server` with `ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf`
  (19.79 GB), `-sm layer` on turbo; add `dflash-...-NVFP4.gguf` / `dspark-...-NVFP4.gguf` for the speculative
  rows. No `mtp-...-NVFP4.gguf` is published; only BF16/Q4_0/Q8_0 MTP GGUFs exist, so that row uses Q8_0 if run.
- Bolt baseline: `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` (22.02 GB) is already in `$HF_HOME`; convert no
  GGUF. If a text-core-only GGUF cannot be located, record the Bolt row as engine-only rather than inventing a
  llama.cpp number.
- Metrics: prefill tokens/s and TTFT, decode tokens/s, acceptance rate for speculative rows, peak VRAM per GPU.
- Contexts: Lightning 512k and 1M; Bolt 256k. Short 1k/8k rows only as correctness smoke, not parity claims.

## Risks

- Full-spec before benchmark means weeks of work can pass before a speed number exists. This was accepted.
- 1M KV cache plus 21.56 GB weights may force careful per-device placement; the second GPU's PCIe 4.0 x4 link
  is the bottleneck. No tensor split is allowed as an escape hatch.
- Bolt's 14 MoE block variants and vision/audio wrapper can expand scope. This design covers the text core only.
- DFlash/DSpark artifacts may not match the base tokenizer exactly; the loader must fail loudly rather than
  produce plausible wrong tokens.
- `MAX_POS` in the existing scaffold is 1,048,576 for Lightning; Bolt needs 262,144. Shape74 must not inherit
  the Lightning constant.

## Open approval points

1. Confirm Bolt scope is **text LLM core only** (no vision/audio), with its hard 256k context ceiling.
2. Confirm the first parity benchmark is deliberately after the whole stack, per the full-spec choice.

No code, download, or GPU use occurs until this design is approved.
