# Qwen3.5/3.8 dense-hybrid pack

Pack identity: `Qwen3.8-27B`, `Qwen3.6-27B`, `Qwen3.5-9B` and `Qwen3.5-4B` are the same architecture,
`Qwen3_5ForConditionalGeneration` (`text_config.model_type` `qwen3_5_text`). `Qwen3.8-27B` and `Qwen3.6-27B`
publish the same `text_config`, so they are the same shape and the same pack. `DaisyRose`/`Swift` builds belong
here too as long as they keep that config. The constants in `model/model_data.h` come from the checkpoint configs
copied to [`docs/arch/qwen3.8-27b.config.json`](../../../../docs/arch/qwen3.8-27b.config.json),
[`docs/arch/qwen3.5-9b.config.json`](../../../../docs/arch/qwen3.5-9b.config.json) and
[`docs/arch/qwen3.5-4b.config.json`](../../../../docs/arch/qwen3.5-4b.config.json).

This is **not** Inkling and **not** the `qwen35moe` pack:

- Inkling-2-Mini has 24 layers, 128 experts, hidden 2304 and a 48-visit loop plan. No loop here.
- `qwen35moe` (Qwen3.6-35B-A3B) is the MoE sibling: 40 layers, 256 experts, hidden 2048. That pack's router,
  top-8 dispatch and 512-wide shared expert do not apply.
- Every shape here has **no experts**. Every layer runs one dense SwiGLU MLP of `intermediate_size` width.

What the two Qwen packs share is the hybrid attention recipe: a 3 linear / 1 full cycle, GDN-style linear
attention with `conv_k` 4, and full attention with `head_dim` 256, partial rotary and an output gate. The kernel
shapes differ (`LIN_VALUE_HEADS` 48 on the 27B against 32 on both small shapes, different hidden and head counts).

## One pack, three shapes

`Shape<...>` in `model/model_data.h` derives every dependent constant from the checkpoint's per-shape fields.

| Shape | HIDDEN | LAYERS (linear + full) | HEADS / KV | INTERMEDIATE | LIN_VALUE_HEADS | tie_word_embeddings |
|---|---|---|---|---|---|---|
| `Shape27` (`Qwen3.8-27B` = `Qwen3.6-27B`) | 5120 | 64 (48 + 16) | 24 / 4 | 17408 | 48 | false |
| `Shape9` (`Qwen3.5-9B`) | 4096 | 32 (24 + 8) | 16 / 4 | 12288 | 32 | false |
| `Shape4` (`Qwen3.5-4B`) | 2560 | 32 (24 + 8) | 16 / 4 | 9216 | 32 | true |

The 9B and 4B share layer counts and GDN head counts; only hidden size and MLP width differ. All three share
`VOCAB` 248320, `HEAD_DIM` 256, `CONV_K` 4, `LIN_KEY_HEADS` 16 / `LIN_KEY_DIM` 128, `LIN_VALUE_DIM` 128, partial
rotary 0.25 (`ROTARY_DIM` 64), `ROPE_THETA` 1e7, mrope `[11, 11, 10]` and one MTP layer.

The derived widths therefore split in two:

| Derived | 27B | 9B | 4B |
|---|---|---|---|
| `Q_DIM` / `Q_PROJ_ROWS` | 6144 / 12288 | 4096 / 8192 | 4096 / 8192 |
| `KV_DIM` | 1024 | 1024 | 1024 |
| `LIN_KEY_DIM_TOT` | 2048 | 2048 | 2048 |
| `LIN_VALUE_DIM_TOT` | 6144 | 4096 | 4096 |
| `LIN_CONV_DIM` | 10240 | 8192 | 8192 |

The shapes are selected at compile time, not at runtime. This is **not a safetensors swap**: one binary compiles
for one `Qwen38Shape` and its kernels instantiate on that shape's constants. Serving a different size means a
rebuild with another `OBLINFER_QWEN38_SHAPE`, not pointing the same binary at other weights. Kernels are written as
`template <class S>` and read `S::HIDDEN`, `S::LAYERS`, `S::Q_DIM`, `S::LAYER_KIND` and friends; one templated
kernel set serves 9B and 4B (and 27B where the width is the only difference) without per-shape source forks.

## Status

Shipped and gated on `Shape27` (`Qwen3.8-27B` = `Qwen3.6-27B`, `DaisyRose-27B-NVFP4` safetensors),
two cards mandatory — the weights exceed one 16 GB card. Weight format is NVFP4 MLP + FP8
attention/GDN + BF16 MTP; the KV cache defaults to `q8_0` K / `q4_0` V.

`model/`:

- `model_data.h` — shared recipe constants, the `Shape<...>` template (`Shape27` / `Shape9` / `Shape4`),
  the layer kind table (`LAYER_KIND`, `FULL_INDEX`, `LINEAR_INDEX`), the MTP head shape and the
  `Qwen38Shape` typedef. Header-only, no CUDA. Back-compat aliases: bare `HIDDEN`, `LAYERS`, `HEADS`,
  `LAYER_KIND`, … resolve to `Shape27`.
- `tensor_names.*`, `placement.*`, `uploader.cpp` — safetensors name resolution, the two-card
  residency/TP2 span plan (`SplitAxis::{Replicated, Output, Input, OutputHead}`) and the load. The
  placement and the body math read one shared `gdn_split_enabled()` so they cannot disagree.
- `decoder.{h,cu}` — the engine: eager `step`, `step_batch` (n = 1..8) and wide-chunk `step_chunk`
  (n ≤ `kChunkRows` = 512); the exchange rounds; GDN snapshot/restore and checkpointing.
- `chunk.cu` — the wide-chunk prefill trunk step: pre-staged activation GEMMs, QGate head split
  (zero exchange round on q/k/v), flash attention, the GDN chunk scan, the SwiGLU MLP, and a
  final-row-only `lm_head`.
- `prefill.cu` — the chunked ingest driver. Wide-chunk ingest is the shipped default; `QWEN38_PREFILL_CHUNK`
  pins any width 8..`kChunkRows` and is the bisection escape hatch.
- `decode_graph.{h,cu}` — dual-card CUDA graphs over `step_batch` (n = 1..8, pos-patched nodes).
- `collective.{h,cu}` — the host-pinned exchange ring (no P2P on either host): fp32 `post_sum`,
  `post_sum_bf16`, the 4-chunk pipelined bf16 DMA `post_sum_bf16_dma`, and the fused
  reduce+add+rmsnorm rows variants.
- `mtp.{h,cu}`, `mtp_fp8.h` — the one-layer BF16 MTP drafter (DSpark chain), its wide-chunk
  `fill_cache_batch`, and the optional E4M3 re-encode of its eight big matrices.
- `generator.cpp` — the serving `ingine::model::Generator`: **greedy only** (temperature > 0 throws),
  `Extend` / `Checkpoint` / `None` prompt reuse, and the spec driver at a fixed `kSpecChain = 4`.

`kernels/`:

- `attn/` — `decode_attn.cu` (split-K decode + verify), `prefill_flash.cu` (v1 MMA and v2
  pre-dequant f16 / `ldmatrix` / f16-acc), `rope_norm.cu` (partial rotary 64 of 256, mrope, q/k norm,
  output gate).
- `batch/` — `batch_gemv.cu` (fp8 / nvfp4 / bf16 GEMV templated on n = 1..8, `vec16` arms, fused
  `nvfp4_gate_up_silu`, `rms_norm_rows`, `argmax_rows`), `batch_attn.cu` + `attn_mma.cuh`,
  `batch_gdn.cu` (serial steps, chunk scan, and the chunkwise WY tensor-core scan; `conv_silu`,
  `gather_qkv_rows`, `gated_norm_rows`, `gdn_ab_gates_rows`), `batch_dequant.cuh`.
- `prefill/` — `prefill_tile.cuh` + `prefill_gemm.cu`: `cp.async` + `ldmatrix` occ-2 tiles over
  FFMA / `MmaF16` (W4A16, W8A16) / `Fp8Mma` (W8A8 QMMA) / `Fp4Mma` (W4A4 NVFP4 `mxf4nvf4`).
- `quant/` — `nvfp4_gemv2.cu`.

Tokenizer and chat template live in the shared text layer (Qwen3 BPE family), not in this pack.
`CMakeLists.txt` builds the object libraries `qwen38_{data,data_check,names,placement,collective,attn,
uploader,batch,decoder,prefill,nvfp4_gemv2}`; `oblinfer_model` is produced only when this pack is the
selected one.

Gates: `model_qwen38_placement`, `model_qwen38_load`, `model_qwen38_chunk_audit`,
`model_qwen38_spec_depth`, `text_qwen38_tokenizer`, and the kernel units
`kernels_qwen38_{prefill_gemm,prefill_flash,batch_gemv_bits,gdn_split,gdn_chunk_bits,batch_attn4}`.

## Shared constants

All values are `text_config` fields of the configs above unless the note says derived or gives another source.

| Constant | Value | Config key / note |
|---|---|---|
| `VOCAB` | 248320 | `vocab_size`, all shapes |
| `MAX_POS` | 262144 | `max_position_embeddings` |
| `EPS` | 1e-6 | `rms_norm_eps` |
| activation | SiLU | `hidden_act` |
| `FULL_ATTENTION_INTERVAL` | 4 | `full_attention_interval`, `layer_types` |
| `HEAD_DIM` | 256 | `head_dim` |
| `ROTARY_DIM` | 64 of 256 | derived from `partial_rotary_factor` 0.25 |
| `ROPE_THETA` | 1e7 | `rope_parameters.rope_theta` |
| `MROPE_SECTION` | 11, 11, 10 | `rope_parameters.mrope_section`, interleaved |
| `CONV_K` | 4 | `linear_conv_kernel_dim` |
| `LIN_KEY_HEADS` / `LIN_KEY_DIM` | 16 / 128 | `linear_num_key_heads` / `linear_key_head_dim` |
| `LIN_VALUE_DIM` | 128 | `linear_value_head_dim` |
| recurrence dtype | FP32 | `mamba_ssm_dtype` |
| `MTP_LAYERS` | 1 | `mtp_num_hidden_layers`; `mtp_use_dedicated_embeddings` false |
| token ids | eos/bos 248044, image 248056, video 248057, vision start/end 248053/248054 | root and `text_config` |

Layer kinds: `layer_types` is a 3 linear / 1 full cycle in every shape, so `is_full_layer(l)` is `l % 4 == 3`
(layers 3, 7, …, `LAYERS - 1`) and each shape's `FULL_INDEX` / `LINEAR_INDEX` give the layer its slot in the
full-attention KV cache or the linear attention state, `-1` on the other kind.

## Not implemented yet

- **Vision tower.** `vision_config`: 27B/9B are depth 27, hidden 1152, intermediate 4304, out_hidden
  5120/4096; the 4B is depth 24, hidden 1024, intermediate 4096, out_hidden 2560. The shared
  Qwen3.5-family tower is being built at `src/vision/qwen3vl` (`plans/20261204_vision-support.md`);
  this pack gets the image path after it lands. The `image` / `video` / `vision_start` / `vision_end`
  token ids are already in `model_data.h`.
- **`Shape9` / `Shape4` checkpoints.** Both shapes compile and the kernels are templated on them, but
  only `Shape27` has weights, a residency plan and gates. Nothing is measured on 9B or 4B.
- **Sampling.** `generator.cpp` is greedy-only by construction — `temperature > 0` throws. Every
  ids-exact row this pack ships was measured greedy; a sampler is a separate, ruled ticket.

## Environment surface, with the shipped default called out

A flag with a code default and an env override is **two configurations**, and the default column is
the product. Validate the default, not the pinned arm — see
`knowledge/lean-agent-flow/lessons_learned/20261202_pinned-env-hides-shipped-default.md`, which cost
this pack a broken shipped path once already.

| Env | Shipped default | Effect |
|---|---|---|
| `QWEN38_CHUNK_MODE` | **FAST** (mode 4: NVFP4 TC on the MLP + FP8 QMMA on GDN/Attn) | `F16`/`MMA` = the pre-2026-12-04 default (W4A16 + W8A16), `FFMA` = exact reference, `FP4` / `FP8` = one-sided arms. Default flipped by D-20261204-06: pp 1,535 → **2,139 tok/s** @117k (1.39×), spec tg 60.57 → **77.49** (E 2.20 → 2.75). Greedy ids are bitwise-identical to F16 at 2k and re-roll at ≥60k, so banked deep anchors are mode-specific. |
| `QWEN38_GDN_SPLIT` | **on** | `0` opts out. Per-card GDN head halves; 176 → 128 logical exchange rounds/token, measured +4.9% greedy tg @117k and +13.1% pp. Default ON since 2026-12-04 (D-20261204-03). Changes the placement, so it must be identical at load and at run — one reader, `placement.h`, serves both. |
| `QWEN38_PREFILL_CHUNK` | **512** (`kChunkRows`) | pins the ingest width 8..512; 8 is the legacy bisection hatch. |
| `QWEN38_GDN_WY` | **on for n ≥ 128** | `0` opts out of the chunkwise WY tensor-core scan; `1` forces it from n ≥ 32. |
| `QWEN38_BATCH_GRAPH` | **on** | `0` runs `step_batch` eager. Implicitly off under `QWEN38_STEP_TRACE` / `QWEN38_NOCOLL`. |
| `QWEN38_ATTN_V2` | **1** (v2 f16-acc) | `0` = v1 MMA, `2`/`f32` = v2 f32-acc. |
| `QWEN38_CHUNK_FLASH`, `QWEN38_CHUNK_FLASH_MMA` | **on**, **on** | flash prefill attention, and its MMA path. |
| `QWEN38_BF16_WIRE` | **on** | `0` forces the fp32 wire. Only applies when `n ≥ 32·HIDDEN`, so decode rounds stay fp32. |
| `QWEN38_DMA_WIRE` | **on** | `0` disables the 4-chunk pipelined bf16 DMA path (which also needs `n ≥ 64·HIDDEN`). |
| `QWEN38_CTK` / `QWEN38_CTV` | **q8_0** / **q4_0** | KV cache types. Greedy ids only match a reference run when both sides carry the same cache rounding. |
| `QWEN38_MTP_FP8` | **off** | `1` re-encodes the drafter's eight big BF16 matrices to E4M3 at load. |
| `QWEN38_GRAPH` | **off** | `1` captures the n=1 single-step graph — distinct from `QWEN38_BATCH_GRAPH`. |
| `QWEN38_MTP_CHAIN`, `QWEN38_MTP_GEN` | — | **tests only**. The serving draft window is `kSpecChain = 4`, a compile-time constant in `generator.cpp`. |
| `QWEN38_MMA_OFF` | **off** (i.e. MMA verify is ON) | set it to disable `batch_verify_mma_kernel`. MMA verify is the default for n ∈ [3,4] at `pos0+n ≥ 16384`, measured 0.652-0.774× of the pair shape at every depth. |
| `QWEN38_VERIFY_SHAPES` | **off** | `1` also enables the four-query verify shape at `pos0+n ≥ 131072`. Off by default on purpose: it reduces in a different lane pattern, so a row's answer stops being bitwise-identical across verify widths. |
| `QWEN38_SPLITS` | **unset** → `attn_splits_ = min(SM/3, kMaxSplits)` = 23, `attn_splits_deep_ = SM` = 70 | pins **both** to one value. Note `splits_at(pos)` (`model/decoder.h:414`) discards its argument, so n=1 decode and the drafter always get 23; a measured sweep put 70 at 0.912 ms vs 23 at 1.336 ms. The pin escapes the wave cap and grows the partial-state buffer. |
| diagnostics | off | `QWEN38_CHUNK_TIME` (bucket timers + `[fill-time]`), `QWEN38_CHUNK_DUMP`, `QWEN38_STEP_TRACE`, `QWEN38_NOCOLL` (fault isolation — **wrong math**), `QWEN38_SERVE_TRACE`, `QWEN38_CHUNK_SPANS_GB`, `QWEN38_CHUNK_GDN_STEPS`, `QWEN38_CHUNK_FORCE`, `QWEN38_FILL_TILE`. |

## Build wiring

The default pack stays `inkling`. `native/CMakeLists.txt` adds this directory unconditionally, so the
constants header is always compiled, but `oblinfer_model` is produced from `model/generator.cpp` only
when this pack is the selected one (`OBLINFER_ARCH_PACK STREQUAL "qwen38"`). The default shape is the 27B.

```bash
# default: Inkling
cmake --preset release

# this pack, 27B shape (Shape27) — the only shape with weights and gates
cmake -S native -B native/build-qwen38 -DOBLINFER_ARCH_PACK=qwen38

# the same pack built for 9B (Shape9) or 4B (Shape4); one shape per build, compiles but unmeasured
cmake -S native -B native/build-qwen38-9b -DOBLINFER_ARCH_PACK=qwen38 -DOBLINFER_QWEN38_SHAPE=9
cmake -S native -B native/build-qwen38-4b -DOBLINFER_ARCH_PACK=qwen38 -DOBLINFER_QWEN38_SHAPE=4
```

The cache variables are `OBLINFER_ARCH_PACK` (`native/CMakeLists.txt`) and `OBLINFER_QWEN38_SHAPE`
(`src/arch/qwen38/CMakeLists.txt`, validated against `^(27|9|4)$`); the latter becomes the
`OBLINFER_QWEN38_SHAPE` compile definition on `qwen38_data`, so `Qwen38Shape` names `Shape27`,
`Shape9` or `Shape4`. A plain `-DOBLINFER_QWEN38_SHAPE=9` compile definition also works.

Two traps for the next reader:

- The names are `OBLINFER_ARCH_PACK` / `OBLINFER_QWEN38_SHAPE`. The `OBLINFER_XARCH_PACK` /
  `OBLINFER_XQWEN38_SHAPE` spellings that an earlier revision of this file (and the comment at
  `native/CMakeLists.txt:81`) carried are **rename artefacts and are not read by anything** — passing
  one configures silently and builds Inkling.
- A fresh pack selection needs a fresh build directory. `ingine-serve` / `oblinfer-serve` builds for
  this pack from a separate configured tree (`build-q38srv` in the serving logs); reconfiguring the
  default tree to `qwen38` leaves Inkling as the linked model.
