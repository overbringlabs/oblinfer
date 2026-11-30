# Nemotron-H Full-Spec Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. **Operator override: no subagents; execution is native in this session via `executing-plans`.**

**Goal:** Build the complete `arch/nemotron_h` serving path — Lightning 30B and Bolt 74B text cores, Mamba-2, MoE, attention, MTP, DFlash/DSpark, two-GPU decode and prefill — before taking the first llama.cpp parity measurement on turbo.

**Architecture:** Reuse shared safetensors loading and NVFP4/FP8 quant GEMV; port the qwen35moe MoE/attention kernel patterns into this pack so no cross-pack link is required. Place whole layers across the two turbo GPUs by byte budget; never tensor-split. Resolve shape and per-block MoE config from each checkpoint's `config.json`, then drive a common decoder over three layer kinds.

**Tech Stack:** C++20 / CUDA `sm_120a`, CMake, `core/safetensors`, `kernels/quant`, CTest, nlohmann/json, llama.cpp `9873` for the baseline.

**Spec:** `knowledge/lean-agent-flow/plans/20261130_nemotron_h-full-spec.md`

## Global Constraints

- `CMAKE_CUDA_ARCHITECTURES=120a` only; default build remains `inkling`, selected build is `-DINGINE_ARCH_PACK=nemotron_h`.
- No tensor split on turbo. Two-GPU placement is whole-layer/pipeline only, chosen by byte budget from `second_gpu`.
- Lightning context ceiling **1,048,576**; Bolt context ceiling **262,144**. MTP/DFlash do not extend context.
- Bolt scope is **text LLM core only**; `vision_model.*`, `sound_config.*` and `mlp1.*` are skipped, not loaded.
- No new dependencies. No changes to `ingine::model::RuntimeOptions` shared fields; use `second_gpu` only and reject qwen-specific residency flags in this pack.
- No subagents. All work is done in this session; claim stays in `knowledge/lean-agent-flow/IN_FLIGHT.md` until the final commit.
- Stage only files named in the owning task; never `git add -A`.
- llama.cpp head-to-head benchmark runs only in Task 14, after all components land.

## Review Focus

- **Missing/mismatched quant scales** (`weight_scale`, `weight_scale_2`, `input_scale`, `k_scale`, `v_scale`): a quantized tensor without its scale must fail load, never silently dequantize with scale 1. Pinned by Task 3 classifier test and Task 5 upload test.
- **Mamba chunk boundary at 128**: prefill chunked scan must equal the one-token recurrence at every boundary. Pinned by Task 6 test.
- **MoE router ties and Bolt's 14 per-block configs**: top-k/tie order and `n_routed_experts`/`moe_intermediate_size` must come from the block config, not the Lightning constants. Pinned by Task 7 test on Lightning and one 240/304 block variant.
- **1M position arithmetic**: position 1,048,575 must index the last KV row without wraparound; Bolt must reject positions ≥262,144. Pinned by Task 10 test.
- **Draft/head mismatch**: a DFlash or MTP checkpoint whose tokenizer/embedding shape differs from the target must be rejected before decode. Pinned by Tasks 11–12 loader refusal tests.

---

### Task 1: Shape constants and static guards

**Files:**
- Modify: `native/src/arch/nemotron_h/model/model_data.h`
- Modify: `native/src/arch/nemotron_h/model/model_data_check.cpp`
- Create: `native/tests/model/test_nemotron_h_data.cpp`
- Modify: `native/tests/model/CMakeLists.txt`

**Interfaces:**
- Consumes: existing `Shape<...>`, `LayerKind`, `LIGHTNING_BLOCK_TYPE`, `Shape30`.
- Produces: `struct MoeBlockConfig { int experts; int top_k; int intermediate; int shared_intermediate; float routed_scaling; };`, `struct Shape74`, `BOLT_BLOCK_TYPE`, `BOLT_MOE_CONFIG[88]`, `Shape74::MOE_CONFIG`, `Shape74::MAX_POS`, `Shape30::MAX_POS`, existing `NemotronHShape`/`Defaults` aliases.

- [ ] **Step 1: Write the failing test**

Create `native/tests/model/test_nemotron_h_data.cpp` with assertions:
`Shape74::LAYERS == 88`, `Shape74::HIDDEN == 4096`, `Shape74::HEADS == 32`, `Shape74::MAMBA_HEADS == 128`, `Shape74::NUM_MAMBA_LAYERS == 40`, `Shape74::NUM_MOE_LAYERS == 40`, `Shape74::NUM_ATTENTION_LAYERS == 8`; `Shape74::MAX_POS == 262144` and `Shape30::MAX_POS == 1048576`; `BOLT_BLOCK_TYPE[7] == LayerKind::Attention`; `BOLT_MOE_CONFIG[1].experts == 240`, `BOLT_MOE_CONFIG[1].top_k == 9`, `BOLT_MOE_CONFIG[1].intermediate == 2048`, `BOLT_MOE_CONFIG[8].experts == 304`, `BOLT_MOE_CONFIG[8].intermediate == 2304`, `BOLT_MOE_CONFIG[48].experts == 496`, `BOLT_MOE_CONFIG[48].intermediate == 2560`, `BOLT_MOE_CONFIG[48].routed_scaling == 5.0f`; plus a small constexpr helper defined in the test that asserts every layer index has exactly one of `MAMBA_INDEX`/`MOE_INDEX`/`ATTENTION_INDEX` set.

- [ ] **Step 2: Add the test target and run it to failure**

Append to `native/tests/model/CMakeLists.txt`:
`ingine_add_test(NAME model_nemotron_h_data SOURCES test_nemotron_h_data.cpp LIBS nemotron_h_data TIMEOUT 60)`

Run: `cmake -S native -B native/build-nh -DINGINE_ARCH_PACK=nemotron_h -DINGINE_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release && cmake --build native/build-nh -j$(nproc) --target model_nemotron_h_data`
Expected: compile failure on missing `Shape74` / `BOLT_MOE_CONFIG`.

- [ ] **Step 3: Implement the shapes**

In `model_data.h`, add `MoeBlockConfig`, the 88-entry `BOLT_BLOCK_TYPE` transcribed from `config.json.llm_config.layers_block_type`, `BOLT_MOE_CONFIG` with default `{240, 9, 1536, 5376, 5.0f}` overridden per `block_configs` (expert counts 240/304/368/432/496, intermediates 1536/2048/2304/2560). Add an `int MaxPos` template parameter to `Shape<...>` before `BlockTypes`, exposing `static constexpr int MAX_POS = MaxPos`; instantiate `Shape30` with `1048576` and `Shape74` with `262144`, and keep the namespace-level `MAX_POS` alias as `Defaults::MAX_POS`. `Shape74` has `has_mtp = false`, `Shape30` has `has_mtp = true`. Keep `NemotronHShape = Shape30` so existing aliases remain valid. Add matching `static_assert`s to `model_data_check.cpp`.

- [ ] **Step 4: Run the test to pass**

Run: `cmake --build native/build-nh -j$(nproc) --target model_nemotron_h_data && ctest --test-dir native/build-nh -R '^model_nemotron_h_data$' --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add native/src/arch/nemotron_h/model/model_data.h native/src/arch/nemotron_h/model/model_data_check.cpp native/tests/model/test_nemotron_h_data.cpp native/tests/model/CMakeLists.txt
git commit -m "nemotron_h: add Bolt shape and per-block MoE constants"
```

### Task 2: Checkpoint acquisition and config resolver

**Files:**
- Create: `native/src/arch/nemotron_h/model/config.h`, `config.cpp`
- Create: `native/tests/model/test_nemotron_h_config.cpp`
- Modify: `native/src/arch/nemotron_h/CMakeLists.txt`
- Modify: `native/tests/model/CMakeLists.txt`

**Interfaces:**
- Consumes: `Shape30::MAX_POS` / `Shape74::MAX_POS` ceilings and `MoeBlockConfig` from Task 1.
- Produces: `enum class ShapeId { Lightning30, Bolt74 };`, `struct ResolvedConfig { ShapeId shape; int max_pos; int layers; bool has_mtp; int mtp_steps; std::vector<MoeBlockConfig> moe; std::filesystem::path draft_dir; };`, `ResolvedConfig resolve_config(const std::filesystem::path& model_dir, const std::filesystem::path& draft_dir);`. Throws `std::runtime_error` on unknown `model_type`, missing `layers_block_type`, or a MoE block without a config.

- [ ] **Step 1: Write the failing test**

`test_nemotron_h_config.cpp` writes two tiny JSON fixtures into a temp dir: one with `model_type: nemotron_h`, 2 layers, one MoE block `{"n_routed_experts":128,"num_experts_per_tok":6,"moe_intermediate_size":1856,"moe_shared_expert_intermediate_size":3712,"routed_scaling_factor":2.5}`, `mtp_layers_block_type:["attention","moe"]`; one with `model_type: nemotron_h_omni`, nested `llm_config` with `block_configs` `[{"block_type":"mamba"},{"block_type":"moe","n_routed_experts":304,"num_experts_per_tok":9,"moe_intermediate_size":2304}]`. Assert `shape`, `max_pos`, `has_mtp`, `moe[0].experts`, `moe[0].top_k`, `moe[0].routed_scaling`. Also assert a config with `model_type: qwen3_5` throws.

- [ ] **Step 2: Add target and run to failure**

Append `ingine_add_test(NAME model_nemotron_h_config SOURCES test_nemotron_h_config.cpp LIBS nemotron_h_config nemotron_h_data TIMEOUT 60)`. Run the same configure/build as Task 1 with target `model_nemotron_h_config`. Expected: link failure on missing `nemotron_h_config`.

- [ ] **Step 3: Fetch real checkpoints and configs**

Run, in this order ( disk has ~67 GB free; stop if `df -h /mnt/nvme/llm/huggingface` drops below 5 GB ):
```bash
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 config.json hf_quant_config.json model.safetensors.index.json
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DFlash
hf download nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB config.json hf_quant_config.json model.safetensors.index.json
hf download ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf dflash-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf dspark-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf
```
No `mtp-...-NVFP4.gguf` is published (only BF16/Q4_0/Q8_0); the MTP head is loaded from the safetensors base checkpoint. The Bolt GGUF (`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF`, 22.02 GB) and its LiLiCorr draft are already in `$HF_HOME`. Record each resolved path in the test command environment `NEMOTRON_H_*` for later model tests.

- [ ] **Step 4: Implement the resolver**

`config.cpp` uses `nlohmann::json`, checks `architectures[0]` plus `model_type`, reads `llm_config` when present, maps `max_position_embeddings` to `Shape30::MAX_POS` or `Shape74::MAX_POS` but rejects a value above the shape's ceiling, builds `moe` in decoder layer order, and resolves `draft_dir` by appending `-DFlash` when the sibling repository exists. The DFlash fixture with `rope_parameters.rope_type == yarn` is accepted; a draft with `hidden_size != model hidden_size` is rejected in Task 12.

- [ ] **Step 5: Run test to pass and commit**

Run: `cmake --build native/build-nh -j$(nproc) --target model_nemotron_h_config && ctest --test-dir native/build-nh -R '^model_nemotron_h_config$' --output-on-failure`
Expected: PASS. Commit the four named paths with message `nemotron_h: config resolver for Lightning and Bolt`.

### Task 3: Tensor-name classifier

**Files:**
- Create: `native/src/arch/nemotron_h/model/tensor_names.h`, `tensor_names.cpp`
- Create: `native/tests/model/test_nemotron_h_names.cpp`
- Modify: `native/src/arch/nemotron_h/CMakeLists.txt`
- Modify: `native/tests/model/CMakeLists.txt`

**Interfaces:**
- Consumes: `TensorInfo` input name/shape/dtype from `SafetensorsTensor`.
- Produces: `enum class TensorKey { Skip, Embed, LmHead, FinalNorm, LayerNorm, MambaNorm, MambaALog, MambaD, MambaDtBias, MambaConvWeight, MambaConvBias, MambaInProj, MambaOutProj, AttnQ, AttnK, AttnV, AttnO, AttnNorm, RouterGate, RouterBias, ExpertUp, ExpertDown, SharedUp, SharedDown, MtpENorm, MtpHNorm, MtpEHProj, MtpAttnQ, MtpAttnK, MtpAttnV, MtpAttnO, MtpNorm, MtpRouterGate, MtpExpertUp, MtpExpertDown };`, `enum class ScaleKind { None, Weight, Weight2, Input, K, V };`, `struct TensorInfo { TensorKey key; ScaleKind scale; int layer; int expert; int mtp_layer; };`, `TensorInfo classify_tensor(std::string_view name);`. Unknown names throw; names starting `vision_model.`, `sound_config.` or `mlp1.` return `Skip` with `key == Skip`.

- [ ] **Step 1: Write the failing test**

Assert exact classifications for these real names:
`backbone.layers.0.mixer.in_proj.weight` → `MambaInProj/None/layer 0`; `backbone.layers.0.mixer.in_proj.weight_scale` → `MambaInProj/Weight`; `backbone.layers.0.mixer.in_proj.input_scale` → `MambaInProj/Input`; `backbone.layers.0.mixer.A_log` → `MambaALog`; `backbone.layers.1.mixer.experts.30.up_proj.weight_scale_2` → `ExpertUp/Weight2/layer 1/expert 30`; `backbone.layers.5.mixer.k_proj.k_scale` → `AttnK/K/layer 5`; `mtp.layers.0.eh_proj.weight` → `MtpEHProj/mtp_layer 0`; `language_model.backbone.layers.1.mixer.in_proj.weight_scale_2` → `MambaInProj/Weight2/layer 1`; `vision_model.radio_model.model.blocks.0.norm1.weight` → `Skip`; `not.a.model.tensor` throws. With env `NEMOTRON_H_INDEX` pointing at a real `model.safetensors.index.json`, assert every key maps to a non-`Skip` classification except the known skipped prefixes and that the counts of `ExpertUp/None` equal `128 * 23` for Lightning and `sum(block.experts)` for Bolt.

- [ ] **Step 2: Add target and run to failure**

`ingine_add_test(NAME model_nemotron_h_names SOURCES test_nemotron_h_names.cpp LIBS nemotron_h_names TIMEOUT 120)`. Build target `model_nemotron_h_names`; expected link failure.

- [ ] **Step 3: Implement classifier**

Match with a small ordered regex table: optional `language_model.` or `backbone.` prefix, `backbone.layers.<n>.`, `mtp.layers.<n>.`, `mixer.` + suffix, and scale suffixes. Return `Skip` before any throw for the three non-text prefixes. Preserve expert/layer numbers as `int`.

- [ ] **Step 4: Run test to pass and commit**

`ctest --test-dir native/build-nh -R '^model_nemotron_h_names$' --output-on-failure`, with `NEMOTRON_H_INDEX=/mnt/nvme/llm/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/snapshots/*/model.safetensors.index.json` if the snapshot exists. Expected: PASS. Commit with `nemotron_h: classify Lightning and Bolt tensor names`.

### Task 4: Placement plan and weight structures

**Files:**
- Create: `native/src/arch/nemotron_h/model/placement.h`, `placement.cpp`, `weights.h`
- Create: `native/tests/model/test_nemotron_h_placement.cpp`
- Modify: `native/src/arch/nemotron_h/CMakeLists.txt`
- Modify: `native/tests/model/CMakeLists.txt`

**Interfaces:**
- Consumes: `ResolvedConfig`, `TensorInfo`, `SafetensorsModel`.
- Produces: `struct DeviceSpan { int cuda_device; void* device; std::uint64_t bytes; };`, `struct PlacedTensor { std::string name; TensorInfo info; int span; std::uint64_t offset; std::uint64_t bytes; };`, `struct PlacementPlan { std::vector<PlacedTensor> tensors; int cut_layer; std::uint64_t span_bytes[2]; };`, `PlacementPlan plan_placement(const SafetensorsModel& model, const ResolvedConfig& cfg, std::uint64_t budget_bytes);`, `struct WeightBlock { std::vector<DeviceSpan> spans; std::vector<PlacedTensor> placed; PlacementPlan plan; };`. `cut_layer` is the first decoder layer placed on device 1; all tensors of layer `< cut_layer` and all shared tensors are on span 0.

- [ ] **Step 1: Write the failing test**

Using a synthetic `SafetensorsModel` directory written by the test with 88 tiny layer tensors, assert: `cut_layer` in `[1, layers]`; every tensor’s `span` matches `(layer >= cut_layer ? 1 : 0)` for layer tensors and `0` for shared tensors; no two `PlacedTensor` offsets overlap inside a span; `span_bytes[i] <= budget_bytes`; changing `budget_bytes` from `1<<20` to `1<<30` moves `cut_layer` monotonically up. With env `NEMOTRON_H_INDEX`, assert the real Lightning index plans under a 15 GiB budget per span.

- [ ] **Step 2: Add target and run to failure**

`ingine_add_test(NAME model_nemotron_h_placement SOURCES test_nemotron_h_placement.cpp LIBS nemotron_h_placement nemotron_h_names nemotron_h_config ingine_core TIMEOUT 120)`. Build expected to fail on missing target.

- [ ] **Step 3: Implement planner**

Sort layer tensors by decoder layer, accumulate bytes in layer order, choose the largest `cut_layer` that leaves both spans within `budget_bytes` after reserving KV cache per span: `attention_layers_on_span * 2 (K/V) * KV_HEADS * HEAD_DIM * max_ctx` bytes at FP8, plus a small fixed Mamba-state allowance. At 1M context the six attention layers need ~3.1 GB total; a flat 1 GiB reserve is wrong. If no cut fits, throw with the two totals. Assign offsets inside each span by tensor size descending to avoid alignment gaps; assert summed bytes equal `span_bytes`.

- [ ] **Step 4: Run test to pass and commit**

`ctest --test-dir native/build-nh -R '^model_nemotron_h_placement$' --output-on-failure`. Commit with `nemotron_h: two-device layer placement planner`.

### Task 5: Streaming safetensors upload

**Files:**
- Create: `native/src/arch/nemotron_h/model/uploader.h`, `uploader.cpp`
- Create: `native/tests/model/test_nemotron_h_upload.cpp`
- Modify: `native/src/arch/nemotron_h/CMakeLists.txt`
- Modify: `native/tests/model/CMakeLists.txt`

**Interfaces:**
- Consumes: `PlacementPlan`, `SafetensorsModel`, `DeviceUploader`.
- Produces: `bool upload_nemotron_model(const std::filesystem::path& dir, const ResolvedConfig& cfg, int second_gpu, WeightBlock* out, std::string* error);` and `void free_weight_block(WeightBlock*);`. Allocates both device spans with `cudaMallocAsync`, streams with `DeviceUploader`, and sets `error` rather than throwing on unknown tensor, missing scale, allocation failure, or `second_gpu < 0` when the plan needs two spans.

- [ ] **Step 1: Write the failing test**

Host part: a synthetic checkpoint with one quantized tensor whose scale tensor is deleted; assert `upload_nemotron_model` returns false and `error` contains `scale`. Device part (skips with code 77 without `NEMOTRON_H_SNAPSHOT` and two sm_120 devices): load real Lightning, assert `span_bytes[0] <= 15 GiB`, `span_bytes[1] <= 15 GiB`, and byte-compare 12 named tensors (`backbone.embeddings.weight`, `lm_head.weight`, `backbone.layers.0.mixer.in_proj.weight`, `backbone.layers.5.mixer.q_proj.weight`, `backbone.layers.1.mixer.experts.0.up_proj.weight`, `mtp.layers.0.eh_proj.weight`, plus their scales) against `SafetensorsModel::read()`.

- [ ] **Step 2: Add target and run to failure**

`ingine_add_test(NAME model_nemotron_h_upload SOURCES test_nemotron_h_upload.cpp LIBS nemotron_h_uploader nemotron_h_placement nemotron_h_names nemotron_h_config ingine_core CUDA::cudart GPU MODEL TIMEOUT 1800)`. Build expected to fail on missing target.

- [ ] **Step 3: Implement uploader**

Use `SafetensorsModel::find` for each planned name, pair base tensor with its `ScaleKind` tensor(s), and reject a base whose required scale is absent. Use `DeviceUploader` per span; set the CUDA device before allocation and copy. Release all spans on failure.

- [ ] **Step 4: Run test to pass and commit**

`ctest --test-dir native/build-nh -R '^model_nemotron_h_upload$' --output-on-failure` with `NEMOTRON_H_SNAPSHOT` set. Expected: PASS. Commit with `nemotron_h: streaming two-device safetensors upload`.

### Task 6: Mamba-2 decode and chunked prefill kernels

**Files:**
- Create: `native/src/arch/nemotron_h/kernels/mamba/mamba.h`, `mamba.cu`
- Create: `native/tests/kernels/test_nemotron_h_mamba.cpp`
- Modify: `native/src/arch/nemotron_h/CMakeLists.txt`
- Modify: `native/tests/kernels/CMakeLists.txt`

**Interfaces:**
- Consumes: per-shape widths (`MAMBA_IN_PROJ_ROWS`/`MAMBA_CONV_DIM`/`MAMBA_INNER`/`MAMBA_HEADS`: 10304/6144/4096/64 for Lightning, 18560/10240/8192/128 for Bolt), FP8 `in_proj`/`out_proj` via `kernels/quant`.
- Produces: `struct MambaState { void* conv; void* ssm; };`, `struct MambaStepArgs { const void* in_proj; const void* in_scale; const void* a_log; const void* dt_bias; const void* d; const void* conv_w; const void* conv_b; const void* norm_w; const void* out_proj; const void* out_scale; MambaState state; void* out; int batch; };`, `void mamba_step(const MambaStepArgs&, cudaStream_t);`, `void mamba_prefill(const MambaPrefillArgs&, cudaStream_t);` where `MambaPrefillArgs` adds `const void* input`, `int tokens`, `int chunk`.

- [ ] **Step 1: Write the failing test**

FP64 host oracle over a deterministic synthetic layer: 3 tokens, `batch=1`, `inner=4096`, `conv_dim=6144`, `heads=64`, `state=128`, chunk 128. Assert per-output relative error ≤ `2e-3` for decode, and `max |prefill[t] - replayed_step(t)| <= 2e-3` at `t=0,1,127,128,129`. Assert `dt` clamp `>= 1e-3`, `A = exp(A_log)` positive, and conv history shifts by one token. Skip the CUDA part off `sm_120a`.

- [ ] **Step 2: Add target and run to failure**

`ingine_add_test(NAME kernels_nemotron_h_mamba SOURCES test_nemotron_h_mamba.cpp LIBS nemotron_h_mamba ingine_kernels_quant CUDA::cudart GPU ORACLE TIMEOUT 600)`. Build expected to fail.

- [ ] **Step 3: Implement kernels**

`mamba_step`: GEMV `in_proj`, split rows into gate `[4096]`, conv input `[6144]`, dt `[64]`; shift conv state and apply bias; split conv output into `x[4096]`, `B[8*128]`, `C[8*128]`; `dt = softplus(dt_raw + dt_bias)` clamped to `[1e-3, inf)`; update FP32 state `[64*128]` with group-shared `A`; `y = state·C + D*x`, gate with `SiLU(z)`, RMSNorm with 512-wide groups, then FP8 `out_proj`. `mamba_prefill` uses the same recurrence, chunked at 128, and writes the final state back.

- [ ] **Step 4: Run test to pass and commit**

`ctest --test-dir native/build-nh -R '^kernels_nemotron_h_mamba$' --output-on-failure`. Commit with `nemotron_h: Mamba-2 decode and chunked scan kernels`.

### Task 7: MoE router and relu2 expert kernels

**Files:**
- Create: `native/src/arch/nemotron_h/kernels/moe/router.h`, `router.cu`, `experts.h`, `experts.cu`
- Create: `native/tests/kernels/test_nemotron_h_moe.cpp`
- Modify: `native/src/arch/nemotron_h/CMakeLists.txt`
- Modify: `native/tests/kernels/CMakeLists.txt`

**Interfaces:**
- Consumes: `MoeBlockConfig`, NVFP4 expert weights via `kernels/quant`.
- Produces: `void route_moe(const void* gate, const void* bias, int tokens, int hidden, const MoeBlockConfig&, int* ids, float* weights, cudaStream_t);`, `void moe_step(const void* x, const void* gate_w, const void* up_w, const void* down_w, ... const MoeBlockConfig&, void* out, cudaStream_t);`. `ids/weights` are `[tokens, top_k]`.

- [ ] **Step 1: Write the failing test**

FP64 oracle with three configs: Lightning `{128,6,1856,3712,2.5f}`, Bolt block 8 `{304,9,2304,5376,5.0f}` and Bolt block 48 `{496,9,2560,5376,5.0f}`. Assert selected ids, ordering by descending score, `sum(weights) == 1` with `norm_topk_prob`, expert output `down(relu(up(x))^2)` relative error ≤ `3e-3`, shared expert added with `routed_scaling`, and a forced tie case selects lowest expert id first. Skip CUDA off `sm_120a`.

- [ ] **Step 2: Add target and run to failure**

`ingine_add_test(NAME kernels_nemotron_h_moe SOURCES test_nemotron_h_moe.cpp LIBS nemotron_h_moe ingine_kernels_quant CUDA::cudart GPU ORACLE TIMEOUT 600)`. Build expected to fail.

- [ ] **Step 3: Implement kernels**

Router computes sigmoid logits, adds `e_score_correction_bias`, selects top-k with lowest-id tie break, normalizes over selected weights. Experts use the existing NVFP4 GEMV; activate with `relu(v)^2` (no gate projection), reduce by routed weight, add shared expert scaled by `routed_scaling`. Keep expert count and intermediate width as arguments.

- [ ] **Step 4: Run test to pass and commit**

`ctest --test-dir native/build-nh -R '^kernels_nemotron_h_moe$' --output-on-failure`. Commit with `nemotron_h: per-block MoE router and relu2 experts`.

### Task 8: Full-attention decode and prefill kernels

**Files:**
- Create: `native/src/arch/nemotron_h/kernels/attn/decode_attn.h`, `decode_attn.cu`, `prefill_attn.h`, `prefill_attn.cu`
- Create: `native/tests/kernels/test_nemotron_h_attn.cpp`
- Modify: `native/src/arch/nemotron_h/CMakeLists.txt`
- Modify: `native/tests/kernels/CMakeLists.txt`

**Interfaces:**
- Consumes: `HEAD_DIM=128`, `KV_HEADS=2`, `Shape30::HEADS=32`, `Shape74::HEADS=32`, FP8 KV from the checkpoint.
- Produces: `void rope_norm(...);`, `void decode_attn(const AttnArgs&, cudaStream_t);`, `void prefill_attn(const AttnPrefillArgs&, cudaStream_t);` with arguments carrying Q/K/V/O pointers, KV cache slots, `position`, `int64_t pos_count`, and `bool kv_fp8`.

- [ ] **Step 1: Write the failing test**

FP64 oracle: 4 query heads, 2 KV heads, head_dim 128, 96 cached positions, `position = 95`, FP8 cache bytes. Assert attention output relative error ≤ `5e-3`; assert GQA mapping `head -> head / (32/2)`; assert RoPE rotates all 128 dims with theta 10000; assert a request at `position = 1048575` reads slot 1048575 without wrap and one at `262144` is rejected for Bolt. Skip CUDA off `sm_120a`.

- [ ] **Step 2: Add target and run to failure**

`ingine_add_test(NAME kernels_nemotron_h_attn SOURCES test_nemotron_h_attn.cpp LIBS nemotron_h_attn CUDA::cudart GPU ORACLE TIMEOUT 900)`. Build expected to fail.

- [ ] **Step 3: Implement kernels**

Port the qwen35moe decode and prefill attention bodies with `head_dim=128`, 2 KV heads, full rotary, no bias and no output gate. KV cache stores FP8 E4M3 with per-tensor scales `k_scale`/`v_scale` from the checkpoint. Use `int64_t` position arithmetic internally.

- [ ] **Step 4: Run test to pass and commit**

`ctest --test-dir native/build-nh -R '^kernels_nemotron_h_attn$' --output-on-failure`. Commit with `nemotron_h: GQA attention decode and prefill kernels`.

### Task 9: Decode runtime over the three layer kinds

**Files:**
- Create: `native/src/arch/nemotron_h/model/decoder.h`, `decoder.cu`
- Create: `native/tests/model/test_nemotron_h_decode.cpp`
- Modify: `native/src/arch/nemotron_h/CMakeLists.txt`
- Modify: `native/tests/model/CMakeLists.txt`

**Interfaces:**
- Consumes: `WeightBlock`, all kernels from Tasks 6–8, `ResolvedConfig`.
- Produces: `class NemotronDecoder { public: NemotronDecoder(WeightBlock&&, const ResolvedConfig&, int second_gpu); void step(int32_t token, int64_t pos, std::vector<float>* logits, cudaStream_t); void capture_aux(std::array<void*, 12>* out); };`. `capture_aux` records hidden states after layers 1,5,19,29,41,51 and final norm for DFlash.

- [ ] **Step 1: Write the failing test**

With `NEMOTRON_H_SNAPSHOT` and two GPUs, load Lightning, run greedy token 0 from a fixed prompt of 16 ids, assert the 16-token continuation is deterministic across two runs and that no tensor is read from the wrong span (each kernel's arguments carry `span` from `PlacementPlan`). Also assert `step` rejects `pos >= cfg.max_pos` and that `capture_aux` fills 12 non-null pointers at layer indices `[1,2,5,6,19,20,29,30,41,42,51,52]`.

- [ ] **Step 2: Add target and run to failure**

`ingine_add_test(NAME model_nemotron_h_decode SOURCES test_nemotron_h_decode.cpp LIBS nemotron_h_decoder nemotron_h_uploader nemotron_h_mamba nemotron_h_moe nemotron_h_attn nemotron_h_placement nemotron_h_names ingine_core CUDA::cudart GPU MODEL TIMEOUT 1800)`. Build expected to fail.

- [ ] **Step 3: Implement decoder**

Walk `LAYER_KIND[l]`; apply input layer norm, then Mamba / MoE / attention with residual. For MoE, use `MOE_INDEX[l]` and `cfg.moe[MOE_INDEX[l]]`. For attention, use `ATTENTION_INDEX[l]` for KV slot. When a layer's weights live on span 1, switch the current device and hop hidden states with one `cudaMemcpyAsync` per direction; no host sync between layers. Apply final norm + `lm_head` to produce logits.

- [ ] **Step 4: Run test to pass and commit**

`ctest --test-dir native/build-nh -R '^model_nemotron_h_decode$' --output-on-failure`. Commit with `nemotron_h: three-kind two-device decode runtime`.

### Task 10: Chunked prefill

**Files:**
- Create: `native/src/arch/nemotron_h/model/prefill.h`, `prefill.cu`
- Create: `native/tests/model/test_nemotron_h_prefill.cpp`
- Modify: `native/src/arch/nemotron_h/CMakeLists.txt`
- Modify: `native/tests/model/CMakeLists.txt`

**Interfaces:**
- Consumes: `NemotronDecoder`, kernels from Tasks 6–8.
- Produces: `struct PrefillStats { double seconds; int chunks; };`, `PrefillStats prefill_chunked(NemotronDecoder*, std::span<const int32_t> ids, int64_t start_pos, int chunk, cudaStream_t);`; mutates decoder state and KV caches.

- [ ] **Step 1: Write the failing test**

With real weights: greedy replay of 512 ids through `prefill_chunked` with `chunk=128` must yield the same next logits as 512 `step()` calls within `5e-2`; a 1003-id ragged tail and a 1024-id aligned case must do the same. Assert `start_pos + ids.size() <= cfg.max_pos`, and that a synthetic call with `start_pos = 1048576 - 1024` succeeds for Lightning but the same with Bolt config fails.

- [ ] **Step 2: Add target and run to failure**

`ingine_add_test(NAME model_nemotron_h_prefill SOURCES test_nemotron_h_prefill.cpp LIBS nemotron_h_decoder nemotron_h_prefill nemotron_h_uploader nemotron_h_mamba nemotron_h_moe nemotron_h_attn nemotron_h_placement nemotron_h_names ingine_core CUDA::cudart GPU MODEL TIMEOUT 1800)`. Build expected to fail.

- [ ] **Step 3: Implement prefill**

Feed `chunk` tokens per pass; run Mamba chunked scan, MoE over token-major rows, and attention over the chunk's queries against cached positions. Keep `int64_t` positions. On each chunk boundary write the final Mamba state into decoder state so `step()` continues exactly.

- [ ] **Step 4: Run test to pass and commit**

`ctest --test-dir native/build-nh -R '^model_nemotron_h_prefill$' --output-on-failure`. Commit with `nemotron_h: chunked prefill with exact step handoff`.

### Task 11: MTP draft head

**Files:**
- Create: `native/src/arch/nemotron_h/model/mtp.h`, `mtp.cu`
- Create: `native/tests/model/test_nemotron_h_mtp.cpp`
- Modify: `native/src/arch/nemotron_h/CMakeLists.txt`
- Modify: `native/tests/model/CMakeLists.txt`

**Interfaces:**
- Consumes: 270 base-checkpoint MTP tensors, decoder auxiliary hidden states, base embeddings/`lm_head`.
- Produces: `class NemotronMtp { public: bool load(const std::filesystem::path& model_dir, std::string* error); void draft(const void* hidden, const void* aux[12], int32_t token, int64_t pos, int32_t* out, cudaStream_t); };`. `load` returns false when a required MTP tensor or scale is missing.

- [ ] **Step 1: Write the failing test**

With real Lightning weights: load MTP, assert all 270 tensors classified (no `Skip` except known vision/audio in Bolt), run one teacher-forced draft at `pos=1024`, compare the drafted token against an FP64 host reference of attention+MoE MTP block within the checkpoint's quantization tolerance; assert a directory missing `mtp.layers.0.eh_proj.weight` is rejected.

- [ ] **Step 2: Add target and run to failure**

`ingine_add_test(NAME model_nemotron_h_mtp SOURCES test_nemotron_h_mtp.cpp LIBS nemotron_h_mtp nemotron_h_decoder nemotron_h_attn nemotron_h_moe nemotron_h_uploader ingine_kernels_quant CUDA::cudart GPU MODEL ORACLE TIMEOUT 1800)`. Build expected to fail.

- [ ] **Step 3: Implement MTP**

Load `mtp.layers.0` (attention: `hnorm`, `enorm`, `eh_proj`, q/k/v/o, norm) and `mtp.layers.1` (MoE with 128 experts from the base's MTP tensors), borrow base embedding and `lm_head`, and emit one next-token draft. Borrow the target's KV cache format and tokenizer by construction — there is no separate MTP tokenizer.

- [ ] **Step 4: Run test to pass and commit**

`ctest --test-dir native/build-nh -R '^model_nemotron_h_mtp$' --output-on-failure`. Commit with `nemotron_h: Lightning MTP draft head`.

### Task 12: DFlash / DSpark drafter

**Files:**
- Create: `native/src/arch/nemotron_h/model/dflash.h`, `dflash.cu`
- Create: `native/tests/model/test_nemotron_h_dflash.cpp`
- Modify: `native/src/arch/nemotron_h/CMakeLists.txt`
- Modify: `native/tests/model/CMakeLists.txt`

**Interfaces:**
- Consumes: DFlash safetensors, target embeddings/`lm_head`, decoder aux states from Task 9.
- Produces: `class NemotronDflash { public: bool load(const std::filesystem::path& dir, const ResolvedConfig& target, std::string* error); void draft_block(const void* aux[12], int32_t anchor, int64_t pos, int32_t* out, int n, cudaStream_t); bool has_dspark() const; };`. `load` returns false if `hidden_size`, `vocab_size`, or `rope_parameters` disagree with the target in an unfixable way.

- [ ] **Step 1: Write the failing test**

With `NEMOTRON_H_DFLASH_SNAPSHOT` and real Lightning weights: assert the six `target_layer_ids` `[1,5,19,29,41,51]` and six `eagle_aux_hidden_state_layer_ids` `[2,6,20,30,42,52]` are read; assert YaRN `factor=128`, `original_max_position_embeddings=8192`; draft one 7-token block against an FP64 oracle over the 6-layer forward; assert a fixture with `hidden_size=2688` target and `hidden_size=4096` draft is rejected. Assert `has_dspark() == false` for the NVIDIA DFlash repo and that the loader accepts a fixture containing `dspark_fixup_head_type`/`dspark_markov_rank` weights.

- [ ] **Step 2: Add target and run to failure**

`ingine_add_test(NAME model_nemotron_h_dflash SOURCES test_nemotron_h_dflash.cpp LIBS nemotron_h_dflash nemotron_h_decoder nemotron_h_mtp nemotron_h_attn ingine_kernels_quant ingine_core CUDA::cudart GPU MODEL ORACLE TIMEOUT 1800)`. Build expected to fail.

- [ ] **Step 3: Implement drafter**

Port the qwen35moe DFlash block diffusion forward with hidden 2688, 6 layers, 32/2 heads, head_dim 128 and YaRN rope. Read the six target hidden states and anchor embedding, run one block per draft call, emit `n` draft ids. DSpark Markov fixup runs only when weights exist; otherwise `has_dspark()` is false and no fixup is applied.

- [ ] **Step 4: Run test to pass and commit**

`ctest --test-dir native/build-nh -R '^model_nemotron_h_dflash$' --output-on-failure`. Commit with `nemotron_h: DFlash block drafter with optional DSpark fixup`.

### Task 13: Serve integration

**Files:**
- Create: `native/src/arch/nemotron_h/model/generator.cpp`
- Modify: `native/src/arch/nemotron_h/CMakeLists.txt`
- Modify: `native/CMakeLists.txt` (only the `INGINE_HEADER_ONLY_PACKS` list)

**Interfaces:**
- Consumes: `Generator`, `RuntimeOptions`, all model classes from Tasks 9–12.
- Produces: `std::unique_ptr<Generator> make_generator(const RuntimeOptions&)` for this pack; `model_id()` returns `nemotron-h-lightning-30b` or `nemotron-h-bolt-74b`; `max_model_len()` returns the resolved `max_pos`.

- [ ] **Step 1: Write the failing smoke test**

Extend `test_nemotron_h_decode.cpp` with a call through `make_generator` using `RuntimeOptions o;` then `o.model_dir = ...; o.second_gpu = 1; o.spec = true;`; assert one request of 32 prompt tokens returns ≥1 token and `stats.prefill_seconds > 0`, `stats.decode_seconds > 0`. Assert `options.expert_residency` non-default or `kv_split=true` throws `std::invalid_argument` in this pack.

- [ ] **Step 2: Add target and run to failure**

Add `nemotron_h_decoder`/`nemotron_h_model` to the existing test's `LIBS`. Build expected to fail on missing `make_generator`.

- [ ] **Step 3: Implement generator**

Resolve config, upload weights, construct decoder, prefill driver, MTP and DFlash. Implement `generate()` with greedy/sampling, stop ids, `on_tokens`, and `GenerateStats`. Text prompts only: throw on `PromptImage`. Wire `make_generator` into the `nemotron_h` pack target and remove `nemotron_h` from `INGINE_HEADER_ONLY_PACKS` only when the target exists.

- [ ] **Step 4: Build server and run smoke test**

Run: `cmake --build native/build-nh -j$(nproc) --target ingine-serve model_nemotron_h_decode && ctest --test-dir native/build-nh -R '^model_nemotron_h_decode$' --output-on-failure`
Expected: PASS, and `native/build-nh/apps/serve/ingine-serve --help` exits 0.

- [ ] **Step 5: Commit**

Commit named paths with message `nemotron_h: wire generator and serve entry point`.

### Task 14: Parity harness and final benchmark

**Files:**
- Create: `tools/nemotron_h/parity.sh`
- Create: `tools/nemotron_h/measure.py`
- Modify: `knowledge/lean-agent-flow/PROGRESS.md`

**Interfaces:**
- Consumes: `ingine-serve` from Task 13, `~/ggrun/.bin/llama-server`, downloaded GGUFs.
- Produces: one JSON report per row with `engine`, `model`, `context`, `spec`, `prefill_tok_s`, `ttft_ms`, `decode_tok_s`, `acceptance`, `peak_vram_bytes`.

- [ ] **Step 1: Write the harness**

`parity.sh` takes `<engine> <model> <context> <spec>` and starts the matching server on port 8936: llama.cpp with `-ngl 99 -sm layer -c <context>` and `-md` for draft rows; ingine with `--engine --second-gpu 1 --max-ctx <context>` and `--spec` for draft rows. `measure.py` sends a fixed token-id prompt of length `context-32`, records `timings.prompt_eval_time`/`timings.eval_time` from llama.cpp or `GenerateStats` from ingine via a small local HTTP client, and writes the JSON row. Both scripts fail loudly on missing files or a non-200 response.

- [ ] **Step 2: Verify harness against a short smoke row**

Run: `bash tools/nemotron_h/parity.sh llama light 1024 0` then `bash tools/nemotron_h/parity.sh ingine light 1024 0`. Expected: two JSON rows with non-zero `prefill_tok_s` and `decode_tok_s`; this is a smoke check, not a parity claim.

- [ ] **Step 3: Run the real parity matrix**

After Tasks 1–13 all pass, free turbo with `curl -s http://localhost:8935/unload`, then run:
```
light, 524288, spec=0
light, 524288, spec=1
light, 1048576, spec=0
light, 1048576, spec=1
bolt,  262144, spec=0
```
Expected: seven JSON rows (two smoke + five real) with no errors. Record tok/s deltas in `PROGRESS.md` with the exact commands and report paths; do not claim parity without the printed numbers.

- [ ] **Step 4: Commit and release the claim**

Commit the harness, report JSON files and `PROGRESS.md`. Delete only the `nemotron-h-full` block from `knowledge/lean-agent-flow/IN_FLIGHT.md`; leave the qwen38 block untouched. Commit that deletion separately.
