# LFM3-1.7B handoff — 2026-12-03

Owner goal, ruled this day: this pack is the **lightweight, ultra-fast subagent model**. **Q8_0 on a
single GPU**, one 16 GB card. Not a batch server, not a big-context monster — short prompts, fast
turnaround. Comparative bar is llama.cpp's own Q8_0 on the same card. Nothing here is generic; the
other packs (inkling, qwen38, qwen35moe) have their own handoffs.

Read with: `plans/20261203_lfm3-beat-llamacpp.md` (the running measurement ledger and every dead
end), `plans/20261202_lfm3-pack.md` (how the pack was built, step by step).

## 1. The model

| | |
|---|---|
| Layers | 24 : **13 shortconv-only + 6 full attention + 5 sliding-window (256) attention** |
| Dense hidden `H` | 2048 |
| Attention | 16 Q / 4 KV heads (**GQA 4:1**), `HEAD_DIM=128`, per-head sigmoid output gate, per-head q/k RMSNorm before rope |
| Rope | full layers **partial** `partial_rotary_factor 0.5` (64 dims), theta 1e6; sliding layers full 128 dims, theta 1e4 |
| FFN | dense SwiGLU, `FFN=7680`; silu on the **gate** branch |
| Norms | sandwich: attn-norm, post-attn, ffn-norm, post-ffn; all RMS, `EPS=1e-5` |
| Shortconv | 7-tap depthwise (`CONVK=7`, 6 taps), `in_proj` 3·H splits b \| c \| x, `y = out_proj(c * conv(b*x))` |
| Vocab / ctx | 128000, tied embeddings, max ctx 262144 |
| Quant | **Q8_0** is the shipped numerics (`D-20261202-02`). NVFP4 W4A16 exists for measurement only: +4.6 % PPL and breaks greedy ids at token 1 |
| Constants | `native/src/arch/lfm3/model/model_data.h` |
| Weights | `/home/tisaak/models/LFM3-1.7B-Q8_0.gguf` (1.846 GB) |

**Traffic identity (the governing fact):** decode streams all 1.846 GB per token; prefill streams
`model_bytes × tokens / BX` where `BX` is the MMA token tile. Prefill is compute-bound (INT8 tensor
cores), decode is DRAM-bound. Every performance decision in this pack follows from those two.

## 2. Where the code is

| Path | Role |
|---|---|
| `model/model_data.h` | constants only, header-only, no CUDA |
| `model/weights.{h,cpp}` | GGUF → split planes (`int8 data` + `f16 scales` for Q8; nibbles + e4m3 for NVFP4), `Entry`/`Group` by `(Role, layer)`; two-pass pack so qkv/gateup groups are contiguous |
| `model/decoder.{h,cu}` | `Lfm3Decoder`: eager `step`, `prefill` (chunked, `kPrefillM=512`), CUDA-graph `capture`/`step_graph` |
| `kernels/quant/q8_gemv.{h,cu}` | decode GEMV (`qonce` default) + prefill GEMM (`q8_gemm`: M=4/8 full-x-smem, M>8 s8 `mma` 32×64 tiles) |
| `kernels/attn/attn.{h,cu}` | `norm_rope_store[_m]`, `attn_decode` (split-K GQA), `attn_prefill_m` (GQA-shared tiles) |
| `kernels/shortconv*` | fused 7-tap conv + shift-left state, decode and chunked |
| `tests/model/test_lfm3_{bench,ids,gemv,gemv_perf,shortconv,attn}.cpp` | the gates and the microbenches |
| `tests/kernels/test_lfm3_attn_tf32.cu` | tensor-core fragment map + 3xTF32 accuracy (see §7) |
| `tools/lfm3/anchor.py` | records the llama.cpp greedy-ids anchor the ids test consumes |

## 3. Numerics that are load-bearing (do not "clean up")

- **q8_1 activation quantization** (`quant_x_block`: per-32 block, `d = amax/127`, `roundf(x/d)`),
  matching llama's `quantize_q8_1`. Changing rounding moves ids.
- **rope is a factor DIVIDE over the full pairing span**, not a multiply over the rotated half; the
  `1e30` factors are what pass the tail through on partial-rotary layers.
- **q/k RMSNorm happens before rope**, per head.
- **silu on the gate branch** (`LLM_FFN_PAR`), `silu(g) * u`.
- KV cache is **f32** (deliberately: fp16/q8 KV changes the deep-context ids; see §6).
- SWA layers use a **ring** of 256 rows; `attn_prefill_m`/`attn_decode` mask by absolute position,
  not ring index.

## 4. Build, run, gate

```bash
cd native/build && cmake --build . -j8 --target model_lfm3_bench --target model_lfm3_ids
BIN=native/build/tests/model; GGUF=/home/tisaak/models/LFM3-1.7B-Q8_0.gguf

# measured rows: eager tg, graph tg at 400/8192/32768, prefill 512, extra-id, 16-token continuation
CUDA_VISIBLE_DEVICES=0 INGINE_LFM3_Q8_GGUF=$GGUF $BIN/model_lfm3_bench

# llama.cpp anchor gate (short 64/64 must be EXACT; 32k allows near-tie flips)
CUDA_VISIBLE_DEVICES=0 INGINE_LFM3_Q8_GGUF=$GGUF $BIN/model_lfm3_ids
```

Gates in force: **short 64/64 exact**, **32k soft-pass** (near-tie flips accepted, margin ~1.1–1.3),
**extra-id** `34034 == 34034`, and the bench's **16-token prefill continuation**
`51 386 11 54 11 51 11 54 11 51 11 54 11 51 11 54`. That last one exists because extra-id alone is
blind to prefill numerics changes — fp16 Q/K passes extra-id while the sequence is already wrong.

llama bar, same box, `llama-bench -fa 1 -ngl 99`, build `f6d944f6d`, 2026-12-03:
pp512 **15124 ± 2196**, pp2048 **17019 ± 997**, tg128 **199.80 ± 0.58** (GPU1) / 168.78 (GPU0).
Two-card llama is *worse* (`-sm layer`: pp 14663, tg 180.8) — a layer split cannot speed one
sequence, so a second GPU is not a lever for this pack.

## 5. Where the time actually goes (measured, GPU1)

Prefill 512 = **48.9 ms** (pp 10456 tok/s), llama 33.9:

| part | ms | note |
|---|---:|---|
| `q8_gemm_mma` (96 calls) | 35.6 | s8 `mma.m16n8k32`, 32×64 tile, ~50 TFLOP/s |
| prefill attention (11 calls) | **7.85** | scalar fp32, ~8× llama |
| swiglu (silu `expf`) | 1.83 | ``24 calls × 76 µs`` |
| quantize activations | 1.41 | 96 calls, divide-bound |
| add / rms / shortconv / rope | 2.2 | |
| **sum** | **48.9** | = the wall: **there are no launch gaps** |

Decode = **6.08 ms/token** (164.5 tok/s), llama 5.005:

| kernel | calls/token | ms/token |
|---|---:|---:|
| `q8_gemv_qonce` | 97 | **4.706** (**392 GB/s** — ahead of llama's implied 369) |
| `attn_split` | 11 | 0.367 (33 µs each) |
| `rms_norm` | 97 | 0.353 (3.6 µs each) |
| add/rope/swiglu/conv/argmax/emb | 71 | 0.104 |
| GPU sum | **316 launches** | 5.55 (wall 6.08) |

So: the GEMM is not the problem. Decode loses to many-microsecond kernels, prefill loses to a
scalar attention and to elementwise work.

## 6. Tried and killed — do not re-run these

| Lever | Result |
|---|---|
| K-tiled GEMM (`pairwise`/`BX` output tiles) | GB/s halves as M doubles: `acc[BX]` occupancy |
| 128×8 mmq, output-stationary | 102 GB/s, uncoalesced W |
| MMA `BY=128` × 512 thr | M=32 103k→73k tok-equiv (registers) |
| MMA `BX=64` at `kPrefillM=512` | GPU1 10091 vs 10545 |
| MMA `BX=128` + `__launch_bounds__(4)` | spills: 9295 vs 10545 |
| K-stage 256 | M=32 154k→112k |
| `.cs` evict-first weight loads | neutral (144.9 vs 143.3) |
| 2 and 4 rows/warp in decode GEMV | neutral (143.7 / 143.5 vs 143.3) |
| 16 rows/block (512 thr) for contiguity | neutral on the clean card |
| `rms_add` kernel fusion | eager 119.6→118.3 |
| RMS fused into the GEMV prologue (`rms_w`) | 122→106: the norm is redone per block |
| prefill attn: 16 queries/block | neutral (10539 vs 10545) |
| prefill attn: KV smem pitch +4 floats | harmful (10238 vs 10545) — loads were already conflict-free |
| prefill attn: 4-position flash blocks | **slower** (9576 vs 10456) and reorders the softmax |
| `expf(0)` elision in decode attn | neutral |
| fp16 Q/K anywhere | **fails**: 32k diverges at 19/64, margin 0.026 vs the 1.29 near-tie class |
| NVFP4 (any density) | ruled out by the owner ruling and by `D-20261202-02` |
| second GPU / layer pipeline | llama's own 2-card run is worse; a layer split cannot speed one sequence |

Wins that are in the tree, in order of size: s8 MMA prefill + `kPrefillM` 8→32→64→128→512
(pp 318 → 10456), pre-quantized activations (`q8_gemm_mma<true>`, +1.9× at M=64), MMA smem row
pitch +16 B (bank conflicts, 2673→3363), M-tile-major grid for L2 W reuse, `BX` 32→64→128,
GQA decode-attention blocks + `ATTN_CHUNK` 1024→128 (tg 143.5→163.1), 16-byte weight loads
(→164.8).

## 7. What remains, ranked

1. **Prefill attention on tensor cores with 3xTF32.** The scalar fp32 kernel runs at 0.75 TMAC/s of
   8.7 peak because the o-accumulator wants few dims per lane while the dot wants many; reshaping
   cannot fix it, tensor cores can. fp16 is banned (§6); **3xTF32 (Ozaki) is not**: split each fp32
   value into a tf32 high part plus residual and issue `mma.m16n8k8.f32.tf32.tf32.f32` three times.
   `tests/kernels/test_lfm3_attn_tf32.cu` (PASSING) pins the fragment map and measures **1.51e-05**
   worst relative error over a 16×8 Q·Kᵀ tile versus **1.30e-02** for single-pass tf32 — fp32-class,
   ~1000× below the smallest flip margin ever observed. Expected: attention 7.85 → ~1.5–2 ms,
   prefill 49 → ~43, pp ~12k; then the same tiles in decode (0.367 → ~0.15 ms).
2. **Prefill GEMM 35.6 → ~32 ms.** It is the last 10 %: `acc[BX/16*4]` registers cap occupancy at
   3 blocks/SM (24 of 64 warps) and every attempt to force more spills (§6). A tile that keeps
   `acc[16]` *and* one W pass needs a different mapping — e.g. two M-tiles per warp with KP-split
   accumulators in smem.
3. **Elementwise 5.4 ms of prefill** (swiglu 1.83 expf-bound, quantize 1.41 divide-bound). Both are
   `expf`/divide cost per element; only fast-math or fusing into the GEMM epilogue helps, and both
   move numerics — gate them.

## 8. Traps

- **`5060 Ti` opt-in smem cap is ~99 KB.** `cudaFuncSetAttribute(..., 160 KB)` fails *silently* and
  the 69 KB FfnDown launch then dies with `invalid argument`. Always set the exact size and check
  the return.
- `kThreads` (`q8_gemv.cu`) is 256 and is shared by the prefill MMA (`BY=64`, 8 warps, W-load map
  `tid % 64`). Changing it globally breaks prefill. Give any new kernel its own constant.
- NVFP4 has a decode GEMV but **no prefill GEMM** — `q8_gemm` throws `gemm needs Q8`. The bench's
  `INGINE_LFM3_NVFP4_GGUF` path therefore dies at prefill (tg is still measurable before that).
- `ncu` is **permission-blocked** on this host (`ERR_NVGPUCTRPERM`). Use `nsys --stats` kernel
  tables; `--delay/--duration` lands a capture in the eager-decode phase, which is the clean way to
  profile decode.
- `ATTN_CHUNK` is now **128** (was 1024) and the split/merge scratch scales with `max_ctx/128`
  (16 MB at 256k). The graph grid is `KV_HEADS × maxch` and must stay fixed per capture.
- Token and position live in device cells (`d_ctl_`) so a capture replays at every position; keep
  new work off host values or the graph breaks.
- `cudaMemcpyAsync` from pageable memory stalls the stream. Token/pos staging is now once per
  prefill chunk; do not reintroduce per-layer copies.

## 9. Measurement discipline (this is where I wasted the most time)

- **GPU0 carries the desktop** (Chrome/Viber): the *same* build reads 121.6–141.1 tg and
  7163–9114 pp within minutes, and a "13 % regression" once turned out to be the card. Report GPU0
  only when the owner asks for official timing; otherwise measure on **GPU1** (stable to ~1 %).
- Any A/B must be **swapped between the cards** before believing a delta, or run twice on GPU1.
- The flock pattern (`/tmp/turbo-gpuN.lock`) lets both cards run at once: bench on one, ids gate on
  the other — that halves wall time per experiment.
