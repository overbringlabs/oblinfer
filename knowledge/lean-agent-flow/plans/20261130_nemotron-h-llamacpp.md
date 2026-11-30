# Nemotron-H in llama.cpp: read-only trace and tensor-split ruling

Written 2026-11-30 from `~/git/llama.cpp` without touching GPUs. Scope from
`knowledge/lean-agent-flow/decisions/20261125_target-checkpoints.md`: `arch/nemotron_h` currently means
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` + DFlash drafter; status scaffold. Muse-Glimmer and
LFM3 stay later rows.

## Bottom line

**Not physically impossible.** It is a llama.cpp implementation limit.

Three different "split" meanings matter:

| mode | llama.cpp name | Nemotron-H status |
|---|---|---|
| `layer` | pipeline: contiguous layers + their KV per GPU | works, default |
| `row` | deprecated split buffer; dense weights only | not tensor parallelism; can place weights, no per-layer head split |
| `tensor` | meta device + graph-level tensor split, NCCL/allreduce | **hard-error rejected** for `nemotron_h` and `nemotron_h_moe` |

Do not confuse `-ts` (`--tensor-split`, a ratio) with `-sm tensor`. `-ts 50,50 -sm layer` is still pipeline.

## Guard and rejection

- Arch mapping: `src/llama-model.cpp:252-255` maps `LLM_ARCH_NEMOTRON_H` / `_MOE` to `llama_model_nemotron_h` / `_moe`.
- Hard guard: `src/llama-model.cpp:414-425` throws
  `LLAMA_SPLIT_MODE_TENSOR not implemented for architecture '...'` when `split_mode == TENSOR`.
- Allow-list: `src/llama-arch.cpp:1579-1623` — `llm_arch_supports_sm_tensor()` returns **false** for both
  `LLM_ARCH_NEMOTRON_H` (1605) and `LLM_ARCH_NEMOTRON_H_MOE` (1606), alongside Mamba/Mamba2/Jamba/Falcon-H1,
  PLAMO2, MiniCPM3, Gemma-3n, OLMo2, BitNet, T5 and other MoE/hybrid shapes.
- Docs agree: `docs/multi-gpu.md:80-94` lists Nemotron-H / Nemotron-H-MoE under modes that fail with
  `--split-mode tensor`; mode semantics are at `docs/multi-gpu.md:18-29`.
- Tensor mode creates a meta device wrapping all GPUs (`src/llama.cpp:157-220`); row mode alone asks the backend
  for a split buffer (`src/llama-model.cpp:1378-1414`). Hence `-sm row` is not evidence that TP works.

## Architecture trace

Converter and checkpoint surface:

- `conversion/nemotron.py:423-442`: `NemotronHModel` registers `NemotronHForCausalLM`, arch `NEMOTRON_H`,
  `supports_mtp_export = True`, and chooses `NEMOTRON_H_MOE` from config.
- `conversion/nemotron.py:19-21`: `LiLiCorrDraftModel` is a `DFlashModel` with arch `DFLASH`; DSpark is documented in
  `docs/speculative.md:109-129`. `tests/test-model-resolution.cpp:1249-1259` shows the Lightning-30B repo carries
  separate `mtp-...gguf` drafts, so the support target's draft is a separate checkpoint family, not part of the base GGUF.
- `tests/test-backend-ops.cpp:15552-15553` already exercises `SSM_SCAN` at Nemotron-3.5-Lightning shapes
  (d_state 128, d_head 64, n_head 64, n_group 8; prefill token block 512 and generate 1).

Graph and state:

- `src/llama-model.cpp:2864-2880`: Nemotron-H is in the SSM hparams log group.
- `src/models/nemotron-h.cpp:12-15`: a layer is recurrent iff `n_head_kv == 0 && n_ff == 0`; appended MTP blocks are dense.
- `src/models/nemotron-h.cpp:198-276`: graph is `llm_build_mamba_base`; `build_inp_mem_hybrid()` wraps recurrent state
  plus attention KV; per layer it picks Mamba2 (`build_mamba2_layer`), attention (`build_attention_layer`), or FFN/MoE
  (`build_ffn_layer`).
- `src/llama-graph.cpp:4380-4389`: `build_inp_mem_hybrid()` builds both recurrent-state and KV inputs from the hybrid context.
- `src/models/mamba-base.cpp:152-294`: fused `ssm_in` projection produces `z, xBC, dt`; conv history lives in
  `cache_r_l*`; `ggml_ssm_conv` then `ggml_ssm_scan` update `cache_s_l*`; `ssm_out` projects `d_inner` back to `n_embd`.
- `src/models/models.h:1886-1896`: `NEMOTRON_H_MOE` reuses the same graph; its `graph_mtp` supports one MTP block
  (`src/models/nemotron-h-moe.cpp:11-13`).

## Why llama.cpp says no

Tensor mode assigns every static tensor a split state — mirrored, partial, or a real dimension split — and propagates
it through the graph:

- `ggml/include/ggml-backend.h:411-439`: `MIRRORED` = all values on all devices, `PARTIAL` = each device has a partial
  sum; real-dim splits are expressed as per-device slices with optional segments.
- `src/llama-model.cpp:436-...`: `llama_meta_device_get_split_state()` matches tensor names by regex. The generic
  map covers attention Q/K/V/cache, FFN/MoE weights and SSM tensors including `ssm_dt`, `ssm_a`, `ssm_conv1d`,
  `ssm_out`, `cache_r_l*`, `cache_s_l*` (`src/llama-model.cpp:466-481`, `647-668`). The machinery exists because
  Qwen/GDN and GLM5-Next style hybrids are supported; Nemotron-H is still excluded at the arch guard.
- `ggml/src/ggml-backend-meta.cpp:553-574`: `handle_generic()` rejects differing source split states and, with
  `scalar_only=true`, rejects any real-dimension split.
- `ggml/src/ggml-backend-meta.cpp:866-876`: `GGML_OP_SSM_CONV` has a custom split handler.
- `ggml/src/ggml-backend-meta.cpp:1105-1115`: `GGML_OP_SSM_SCAN` falls into `handle_generic(..., scalar_only=true)`,
  i.e. every scan source must be mirrored or partial today. That is the Mamba2 seam: recurrent state and conv/scan
  outputs cannot be head-sharded by the current meta backend.
- `ggml/src/ggml-backend-meta.cpp:612-642`: `MUL_MAT` does understand split-K partial sums and output-dim shards;
  `ggml/src/ggml-backend-meta.cpp:838-856`: `FLASH_ATTN_EXT` understands Q/K/V head splits. Dense attention and FFN
  paths therefore work under TP; the Mamba2 scan path does not.

So the blocker is specific: llama.cpp can shard the attention and projection matmuls but has no split-aware Mamba2
scan/cache semantics for Nemotron-H. It could shard only `ssm_out`'s output dimension while mirroring the scan,
which saves weight memory and some projection work but duplicates the recurrent compute — not useful as a speed win.

## Physical feasibility and cost

Mamba2's recurrence is per head/group and the conv is per channel. Splitting heads/channels across GPUs is
mathematically valid; the only cross-device step is the accumulation over the sharded `ssm_out` result. Attention and
MoE follow the same already-solved pattern. So TP for Nemotron-H is an implementation gap, not an architecture law.

Cost on supra is the real question. Two RTX 5070 Ti 16 GB, PCIe 5.0 x8/x8, **no P2P**: every layer's allreduce goes
over PCIe. Our own prior measurements put one NCCL round at ~8.2 us and the mapped ring at 4.2-5.4 us
(`knowledge/lean-agent-flow/plans/20261128_llamacpp-gap-analysis.md`). A head-split scan would add collectives on top
of that. The physically cheap shape may instead be EP for routed experts plus KV-head split, per the standing
AGENTS.md direction, with TP added only where the collective count is justified by measurement.

## Consequences for oblinfer

1. Baseline llama.cpp Nemotron-H on supra is `-sm layer`; `-sm tensor` cannot be used as a reference before patching llama.cpp.
2. Do not treat llama.cpp's rejection as proof the topology is wrong. Treat it as missing scan-split metadata/reduction.
3. Keep native NVFP4/MXFP8. Do not add tensor splitting on turbo (PCIe 4.0 x16 + x4 bottleneck); only supra.
4. Order remains EP then KV-head split (user-gated). Revisit Mamba2 scan TP only after those land and are measured.
5. If we ever implement it: assign `cache_r_l*` / `cache_s_l*` and `ssm_*` the same head/channel split as `ssm_out`,
   shard `z/xBC/dt` views consistently, and reduce only at `ssm_out`; mirroring the scan is a memory-saving mode, not a speed mode.

## Open questions for Isaak

- Is a llama.cpp baseline wanted at all, given GPUs stay busy until ~04:00 and its tensor mode is unavailable here?
- For Nemotron-H speed work, should we stay on the AGENTS.md EP → KV-head order, or open a separate scan-split lane?

No GPU was used. No native code changed.
