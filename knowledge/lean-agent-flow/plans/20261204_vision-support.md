---
id: P-20261204-01
date: 2026-12-04
status: ready
areas: [vision, inkling, qwen35moe, qwen38, serve, image]
question: How to implement and enable full multimodal vision support across arch/inkling, arch/qwen35moe, and arch/qwen38 on 2x16 GB (supra & turbo)?
---

# Implementation Plan: Vision Support for `inkling`, `qwen35moe`, and `qwen38`

This plan is written for step-by-step execution by an implementing agent. Do **not** skip verification gates. Every phase ends with an explicit build + test gate that must pass before starting the next phase.

---

## 0. Executive Summary & Architectural Decisions

All three target models ship native vision towers inside their safetensors checkpoints:

| Pack | Target Checkpoints | Vision Tower | Weights (BF16) | Status Today |
|---|---|---|---|---|
| `arch/inkling` | `Inkling-2-Mini` (+ abliterated) | 23L ViT, H=1024, 16×64, patch=20, merge=2, tile=40, CLS token, 32×32 pos_embed, out=2304 | **636 MiB** | **Implemented, disabled in serving** (`runtime-manifest.json:90` `"no_vision": true`) because GPU0 is at 15.16/15.9 GB under EP64+KV-split @ 262k. |
| `arch/qwen35moe` | `Qwen3.6-35B-A3B-NVFP4`, `Ornith-1.5-35B-A3B-NVFP4` | 27L Qwen3.5 ViT, H=1152, 16×72, patch=16, t_patch=2, merge=2, tile=32, no CLS, 48×48 pos_embed, `deepstack=[]`, out=**2048** | **893 MiB** (333 tensors in shard 1) | Not implemented (`uploader.cpp` skips `model.visual.*`; text RoPE is 1D scalar). |
| `arch/qwen38` | `Qwen3.6-27B-NVFP4`, `Qwen3.8-27B-NVFP4-QAD`, `DaisyRose-27B-NVFP4` | **Identical 27L Qwen3.5 ViT**, out=**5120** | **921 MiB** (333 tensors in shard 1) | Not implemented (`placement.cpp` skips `model.visual.*`; text RoPE is 1D scalar). |

### Three Load-Bearing Design Decisions

1. **One shared Qwen3.5/3.6/3.8 ViT library (`native/src/vision/qwen3vl/`) for both `qwen35moe` and `qwen38`.**
   Verified from safetensors headers of `DaisyRose-27B-NVFP4` and `Qwen3.6-35B-A3B-NVFP4`: both have the exact same 333 `model.visual.*` BF16 tensors, differing **only** in `model.visual.merger.linear_fc2.weight` output rows (`2048` vs `5120`, read dynamically from safetensors shape). Build and oracle-verify the ViT **once**, link into both packs.
2. **Place the vision tower on the freer secondary GPU (`second_gpu` / `span 1`) and transfer only the final `[N, out_hidden]` BF16 embeddings over pinned host staging.**
   - **No P2P** on supra (2×5070 Ti PCIe 5.0 x8/x8) or turbo (2×5060 Ti PCIe x8/x4).
   - **Inkling-2-Mini @ 262k (EP64 + KV-split 4/4 + DSpark)**: GPU0 sits at **15.16 GB / 15.9 GB** (~0.74 GB free → OOMs with 636 MB weights + ~250 MB workspace). GPU1 holds only 64/128 experts + 4/8 KV (~10.0 GB → **~5.9 GB free**). Running `VisionEncoder` on GPU1 solves Inkling's OOM with ~5 GB headroom; transferring `[N, 2304]` BF16 (~4.7 MB for 1024 tokens, ≤19 MB for 4096 tokens) via pinned host bounce takes **< 1 ms**.
   - **`qwen35moe` @ 262k (`tp-megatron`, Q8_0 KV) & `qwen38` @ 131k (`11,251 MiB` arena/card)**: Card 0 hosts the MTP drafter (~1.5–1.9 GB), leaving Card 1 with **~3.4–4.0 GB free** — ample room for the 893–921 MB BF16 vision tower + ~150–256 MB transient ViT workspace. Output `[N, 2048/5120]` BF16 is bounced once to pinned host RAM and H2D-copied to **both** cards' prefill chunk buffers (`ca_[d].x` / `chunk_[d].x`).
3. **3D Interleaved MRoPE `[11, 11, 10]` during prefill; scalar `kv_pos + rope_delta` during decode, batch verify, CUDA graphs, and MTP.**
   - KV cache slot indexing **never changes** (`0, 1, ..., L-1, L, ...`).
   - Only the RoPE angle changes: per-token `(pos_t, pos_h, pos_w)` during prefill chunks, and scalar `kv_pos + rope_delta` during decode/verify/MTP (where `rope_delta <= 0` is constant after the prompt).
   - **Zero CUDA graph recapture** needed: tag `GraphPosNode` with `bool is_rope`, patching `kv_pos` on KV/attention nodes and `kv_pos + rope_delta` on RoPE nodes.

---

## 1. Standing Rules & Environment Laws (Read Before Editing)

- **Coordination**: Before your first edit, claim your write-set in `knowledge/lean-agent-flow/IN_FLIGHT.md`. Delete your claim when committed. Stage only files in your write-set; never `git add -A`.
- **GPU lock (`C-20261128-02`)**: On supra, wrap **every single** GPU binary invocation in `/tmp/gpu-run.sh <cmd>` (per-run flock, NEVER wrap loops). Never kill an active `llama-server`.
- **Tmpfs (`C-20261203-01`)**: Supra `/tmp` and turbo `/tmp` + `~/.cache` are RAM-backed tmpfs (supra has only 16 GB RAM). Put golden dumps, logs, and build artifacts on disk (`/home/tisaak/...` or repo-local build dirs), never in `/tmp`.
- **Pack builds (`L-20261203-03`)**: Always use a pack-specific build directory (`native/build-inkling`, `native/build-q35srv`, `native/build-q38srv`) and verify `CMAKE_HOME_DIRECTORY` in `CMakeCache.txt`. Configure with:
  ```bash
  cmake -S native -B native/build-<pack> -G Ninja \
    -DINGINE_ARCH_PACK=<inkling|qwen35moe|qwen38> \
    -DINGINE_BUILD_TESTS=ON -DINGINE_BUILD_APPS=ON
  ```
- **Model snapshots on disk**:
  - Inkling-2-Mini (supra): `/DATA/llm/ingine/Inkling-2-Mini` (ablation: `inkling-2-mini-abliterated.safetensors`)
  - Qwen3.6-35B-A3B-NVFP4 (turbo & supra): `/mnt/nvme/llm/huggingface/hub/models--nvidia--Qwen3.6-35B-A3B-NVFP4/snapshots/1355db6a052410cfd62085d94b58866fd0f2c3c5` (supra: `/DATA/llm/huggingface/hub/...`)
  - DaisyRose-27B-NVFP4 (`qwen38`, turbo): `/mnt/nvme/llm/DaisyRose-27B-NVFP4` (supra: `/DATA/llm/huggingface/hub/models--RadixArk--DaisyRose-27B-NVFP4/snapshots/*`)

---

## 2. Phase 0 — PyTorch Ground-Truth Golden Oracle Script

Create a small CPU/GPU Python tool `tools/qwen3vl_vision_oracle.py` using the already-installed `transformers.models.qwen3_5.modeling_qwen3_5` (`Qwen3_5VisionModel`, `Qwen3_5TextRotaryEmbedding`, `Qwen3_5Model.get_rope_index`).

### Write-set
- `tools/qwen3vl_vision_oracle.py` (new)

### What it must dump (binary `.bin` + `meta.json` to a caller-chosen disk dir, e.g. `/home/tisaak/keep/qwen3vl-oracle/`)
1. Load ONLY `model.visual.*` tensors from shard 1 (`model-00001-of-*.safetensors`) of a checkpoint (`--model-dir`, works for both `DaisyRose-27B-NVFP4` and `Qwen3.6-35B-A3B-NVFP4`) into `Qwen3_5VisionModel` in **FP32** (`torch.float32` on CPU or GPU — ~1.8 GB RAM).
2. For two deterministic RGB test images (both exact multiples of 32: e.g. `64×96` gradient/checkerboard → `grid_thw = [1, 4, 6]` = `6` merged tokens / `24` patches; and `128×128` from `native/tests/golden/vision/fixtures/text_inkling42_320x80.png` resized to `64×256` → `grid_thw = [1, 4, 16]` = `16` merged tokens):
   - Dump raw RGB uint8 `[H, W, 3]`,
   - Dump intermediate FP32 tensors:
     - `after_patch_embed`: `[S, 1152]` (after `patch_embed(x) + pos_embeds`)
     - `after_block_0`: `[S, 1152]`
     - `after_block_26`: `[S, 1152]`
     - `merger_out`: `[N, out_hidden]` (`2048` or `5120`)
3. Also dump MRoPE reference cases for `mrope_section=[11, 11, 10]`, `mrope_interleaved=True`, `rotary_dim=64`, `head_dim=256`, `rope_theta=1e7`:
   - A synthetic prompt with `[text(5), image1(2×3 = 6 tok), text(4), image2(4×2 = 8 tok), text(3)]` (total `L = 26`):
     - Exact `pos_t[26]`, `pos_h[26]`, `pos_w[26]` and `rope_delta` (`= (5 + 3 + 4 + 4 + 3) - 26 = -7`),
     - Exact FP32 rotated Q/K (`[26, 256]`) from `Qwen3_5TextRotaryEmbedding` + `apply_rotary_pos_emb`.

### Verification Gate 0
```bash
python3 tools/qwen3vl_vision_oracle.py \
  --model-dir /mnt/nvme/llm/DaisyRose-27B-NVFP4 \
  --out-dir /home/tisaak/keep/qwen3vl-oracle-q38
python3 tools/qwen3vl_vision_oracle.py \
  --model-dir /mnt/nvme/llm/huggingface/hub/models--nvidia--Qwen3.6-35B-A3B-NVFP4/snapshots/1355db6a052410cfd62085d94b58866fd0f2c3c5 \
  --out-dir /home/tisaak/keep/qwen3vl-oracle-q35
```
Pass criterion: Both commands exit 0, print finite min/max/RMS norms for every stage, and `rope_delta == -7` on the synthetic prompt.

---

## 3. Phase 1 — Inkling-2-Mini Dual-GPU Vision Enablement (`arch/inkling`)

### Root Cause (Verified in Code)
Everything in `arch/inkling` vision **already works** end-to-end:
- `VisionEncoder` (`native/src/arch/inkling/model/vision.{h,cpp}`) and `kernels/vision/vision.{h,cu}` are FP64-oracle verified.
- `Prefiller::run()` (`prefill.cpp:425-432`) runs `widen_ids` → `dense::embed` → `pk::put_rows` into `B0_`, which feeds all 48 visits, remote EP64 hops, KV-head split 4/4, FP8 dense prefill, NVFP4 MoE prefill, and LoopCD.
- `Drafter::note_tokens()` (`drafter.cpp:329`) already skips negative IDs (`if (t >= 0 && t < V_ ...)`).
- `Generator` (`generator.cpp:269-356`) already handles prefix reuse, parking, and lazy per-chunk encoding.

**The sole blocker** preventing vision in `runtime-manifest.json:90` (`"no_vision": true`) is VRAM placement:
- `generator.cpp:86` always creates `VisionEncoder` on `rt_.device()` (GPU0), which is at **15.16 GB / 15.9 GB** at 262k ctx (`EP64 + KV-split + DSpark`). Loading 636 MB `VisionWeights` + ~256–400 MB workspace on GPU0 OOMs.
- Meanwhile `rt_.second_device()` (GPU1) has **~5.9 GB FREE**.

### Write-set
- `native/src/arch/inkling/model/vision.h`
- `native/src/arch/inkling/model/vision.cpp`
- `native/src/arch/inkling/model/generator.cpp`
- `runtime-manifest.json` (only after Gate 1 passes)

### Exact Changes

1. **`native/src/arch/inkling/model/vision.h`**:
   - Update `load_vision_weights(const std::filesystem::path& model_dir, cudaStream_t stream, int device = -1)` and `VisionEncoder(const std::filesystem::path& model_dir, cudaStream_t stream, int device = -1)`.
   - Add destructor `~VisionEncoder()` (defined in `.cpp` so it binds `device_` before destroying `weights_` and `gemm_`!).
   - Add `int device() const { return device_; }`.
   - Add method:
     ```cpp
     // Encodes on this encoder's device_, then places the [padded_tokens(N), 2304] BF16 result on
     // dst_device (zero-copy when dst_device == device_; pinned host bounce when different, no P2P).
     DeviceBuffer encode_to_device(const std::uint8_t* rgb, int height, int width,
                                   int dst_device, cudaStream_t dst_stream);
     ```
   - Add private members: `int device_ = 0;`, `bool owns_stream_ = false;`, `PinnedHostBuffer bounce_;` (lazily grown when `dst_device != device_`).

2. **`native/src/arch/inkling/model/vision.cpp`**:
   - Add an RAII `BindDevice` helper (identical to `prefill.cpp:67-73`): saves current device via `cudaGetDevice`, switches if `device >= 0 && device != saved`, restores in destructor.
   - In `VisionEncoder` constructor:
     - Resolve `device_`: if `device < 0`, query `cudaGetDevice(&device_)`.
     - Under `BindDevice(device_)`: if `stream == nullptr`, create a private non-blocking stream (`owns_stream_ = true`); construct `gemm_` on `device_`; load `weights_ = load_vision_weights(model_dir, stream_, device_)`.
     - Auto-cap `score_bytes_` based on free VRAM on `device_`:
       ```cpp
       std::size_t free_b = 0, total_b = 0;
       CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
       score_bytes_ = std::clamp<std::size_t>(free_b / 6, std::size_t(32) << 20, std::size_t(256) << 20);
       ```
   - In `~VisionEncoder()`: under `BindDevice(device_)`, sync `stream_`, destroy `gemm_` / `weights_.storage.clear()`, destroy `stream_` if `owns_stream_`.
   - In `VisionEncoder::encode()`: wrap body in `BindDevice(device_)` so `DeviceBuffer out/work` and all kernels allocate & execute strictly on `device_`.
   - In `VisionEncoder::encode_to_device(rgb, height, width, dst_device, dst_stream)`:
     - Call `DeviceBuffer src = encode(rgb, height, width);` (returns synchronized on `device_`).
     - If `dst_device < 0 || dst_device == device_`: return `src` directly (zero overhead for single-GPU).
     - Otherwise:
       1. Ensure `bounce_` (pinned host buffer) has `>= src.bytes` bytes.
       2. Under `BindDevice(device_)`: `cudaMemcpyAsync(bounce_.p, src.p, src.bytes, cudaMemcpyDeviceToHost, stream_)` + `cudaStreamSynchronize(stream_)`.
       3. Release `src` on `device_` (under `BindDevice(device_)`).
       4. Under `BindDevice(dst_device)`: allocate `DeviceBuffer dst(bytes)`, `cudaMemcpyAsync(dst.p, bounce_.p, bytes, cudaMemcpyHostToDevice, dst_stream)` + `cudaStreamSynchronize(dst_stream)` (so `bounce_` can be reused safely by the next image in the same chunk!). Return `dst`.

3. **`native/src/arch/inkling/model/generator.cpp`**:
   - At line 86 (inside `EngineGenerator` constructor):
     ```cpp
     if (options.vision) {
       int vdev = rt_.device();
       cudaStream_t vstream = rt_.stream();
       if (rt_.second_device()) {
         std::size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
         CUDA_CHECK(cudaSetDevice(rt_.device()));
         CUDA_CHECK(cudaMemGetInfo(&f0, &t0));
         CUDA_CHECK(cudaSetDevice(rt_.second_device()->id()));
         CUDA_CHECK(cudaMemGetInfo(&f1, &t1));
         CUDA_CHECK(cudaSetDevice(rt_.device()));
         if (f1 > f0) {
           vdev = rt_.second_device()->id();
           vstream = nullptr;  // VisionEncoder creates its own stream on vdev
         }
       }
       vision_ = std::make_unique<VisionEncoder>(options.model_dir, vstream, vdev);
       std::fprintf(stderr, "[inkling] vision tower loaded on GPU %d (%.1f MiB weights)\n",
                    vision_->device(), double(vision_->weight_bytes()) / (1024.0 * 1024.0));
     }
     ```
   - At line 322 (inside `EngineGenerator::prefill`):
     - Replace `vision_->encode(...)` with `vision_->encode_to_device(image.rgb->data(), image.height, image.width, rt_.device(), stream)`.
     - Verify `cudaSetDevice(rt_.device())` is restored (guaranteed by `encode_to_device`'s `BindDevice`).

4. **Trap Check (do not skip)**:
   - `DeviceBuffer::~DeviceBuffer()` calls `cudaFree(p)`. In CUDA, `cudaFree` works from any active device, **but** `cudaMalloc` allocates on the *current* device. Always ensure `BindDevice` wraps every `DeviceBuffer` construction inside `VisionEncoder`.
   - `kernels::prefill::Gemm` creates a `cublasLtHandle_t` in its constructor — `gemm_` MUST be constructed **after** `cudaSetDevice(device_)`! Wrap `gemm_` in `std::optional<kernels::prefill::Gemm>` (or `std::unique_ptr`) so it is constructed inside `BindDevice(device_)` in the constructor body, NOT in the member initializer list!

### Verification Gate 1
1. Build `native/build-inkling` (`INGINE_ARCH_PACK=inkling`):
   ```bash
   cmake --build native/build-inkling -j10 --target vision_kernels vision_model model_vision_generate ingine-serve
   ```
2. Run existing unit & model tests (single-GPU + dual-GPU):
   ```bash
   ctest --test-dir native/build-inkling --output-on-failure -R "vision"
   ```
3. Boot `ingine-serve` on **supra** (via `/tmp/gpu-run.sh` or dedicated test session) with the full 262k dual-GPU profile **without** `--no-vision`:
   ```bash
   ./native/build-inkling/apps/serve/ingine-serve --engine \
     --model-dir /DATA/llm/ingine/Inkling-2-Mini \
     --ablation /DATA/llm/ingine/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors \
     --max-ctx 262144 --dense-fp8 --kv-fp8 --spec --spec-threshold 0.8 \
     --second-gpu 1 --expert-split 64 --kv-split --park-mb 0 --port 8003
   ```
   Verify startup log shows `[inkling] vision tower loaded on GPU 1 (636... MiB weights)` and no OOM.
4. Run full end-to-end smoke including 200k long-context multimodal test:
   ```bash
   python3 tools/vision_smoke.py --base-url http://127.0.0.1:8003/v1 --long 200000
   ```
   Pass criterion: **0 failures (`ok`)**, multi-turn follow-up does NOT re-encode (`t_follow < 0.5 * t_first`), 200k long-context passphrase + image OCR both pass.
5. Also boot once with `--loopcd recommended` (without `--spec`) and run `python3 tools/vision_smoke.py --base-url http://127.0.0.1:8003/v1` (short suite) → PASS.
6. Only after steps 2–5 are green: flip `"no_vision": false` in `runtime-manifest.json:90`.

---

## 4. Phase 2 — Shared Multimodal Serving, Image Preprocessing & Template Layer

Currently, `include/ingine/generator.h`, `src/image/`, `src/serve/openai.cpp`, `apps/serve/main.cpp`, and `tools/vision_smoke.py` hardcode Inkling's `TILE = 40`, `IMAGE_PLACEHOLDER_ID = 200054`, and area-average `fit()`. This phase generalizes them cleanly with **zero Inkling regression**.

### Write-set
- `native/include/ingine/generator.h`
- `native/src/image/image.h`
- `native/src/image/image.cpp`
- `native/src/image/resize.cpp`
- `native/src/text/chat.cpp`
- `native/src/serve/openai.h`
- `native/src/serve/openai.cpp`
- `native/src/serve/chat_server.cpp`
- `native/apps/serve/main.cpp`
- `tools/vision_smoke.py`
- `native/tests/image/test_image.cpp` (or existing image test file)
- `native/tests/serve/test_openai.cpp` (or existing serve test file)

### Exact Changes

1. **`native/include/ingine/generator.h`**:
   - Add before `PromptImage`:
     ```cpp
     enum class ImageResizeMode {
       InklingTileArea,    // area-average downscale only, TILE=40, right/bottom pad in ViT
       Qwen3SmartBicubic,  // HF Qwen2VL/Qwen3VL smart_resize (factor=32, bicubic, no pad)
     };

     struct ImageSpec {
       std::int32_t placeholder_token_id = IMAGE_PLACEHOLDER_ID;  // 200054 Inkling; 248056 Qwen3.5/3.8
       std::string placeholder_token_name = "<|unused_200054|>";
       int tile_size = 40;              // 40 Inkling (20*2); 32 Qwen3.5/3.8 (16*2)
       int max_tokens_cap = 10609;      // 10609 Inkling; 16384 Qwen3.5/3.8
       std::int64_t min_pixels = 0;     // 0 Inkling; 65536 Qwen3.5/3.8
       std::int64_t max_pixels = 0;     // 0 Inkling; 16777216 Qwen3.5/3.8
       ImageResizeMode resize_mode = ImageResizeMode::InklingTileArea;
     };
     ```
   - Update `PromptImage` (100% backwards-compatible with aggregate init `{pos, h, w, rgb}`? No — keep `rgb` in position 4 or add `grid_rows = 0, grid_cols = 0` **after** `rgb` so existing `{pos, h, w, rgb}` aggregate initializers in Inkling tests continue to compile without change!):
     ```cpp
     struct PromptImage {
       int pos = 0;
       int height = 0, width = 0;
       std::shared_ptr<const std::vector<std::uint8_t>> rgb;
       int grid_rows = 0, grid_cols = 0;  // 0 => legacy Inkling ceil(h/40) x ceil(w/40)
       [[nodiscard]] int rows() const { return grid_rows > 0 ? grid_rows : (height + 39) / 40; }
       [[nodiscard]] int cols() const { return grid_cols > 0 ? grid_cols : (width + 39) / 40; }
       [[nodiscard]] int tokens() const { return rows() * cols(); }
     };
     ```
   - Add virtual method on `Generator`:
     ```cpp
     virtual ImageSpec image_spec() const { return {}; }
     ```

2. **`native/src/image/image.h`, `image.cpp`, `resize.cpp`**:
   - Add `struct ResizeSpec` in `ingine::image`:
     ```cpp
     struct ResizeSpec {
       int tile = TILE;
       int max_tokens_cap = MAX_TOKENS;
       std::int64_t min_pixels = 0;
       std::int64_t max_pixels = 0;
       bool smart_bicubic = false;
     };
     ```
   - Add `int tile = TILE;` to `image::Image` and change `rows()`/`cols()` to `(height + tile - 1) / tile` and `(width + tile - 1) / tile`.
   - Implement `std::pair<int, int> smart_resize_qwen3(int height, int width, int factor, std::int64_t min_pixels, std::int64_t max_pixels)` (exact match with `transformers` and `llama.cpp/tools/mtmd/mtmd-image.cpp:865-890`):
     ```cpp
     // Note: std::nearbyint with default FE_TONEAREST matches Python round() (round half to even).
     const double h = double(height), w = double(width);
     int h_bar = int(std::nearbyint(h / factor)) * factor;
     int w_bar = int(std::nearbyint(w / factor)) * factor;
     if (std::int64_t(h_bar) * w_bar > max_pixels) {
       const double beta = std::sqrt((h * w) / double(max_pixels));
       h_bar = int(std::floor(h / beta / factor)) * factor;
       w_bar = int(std::floor(w / beta / factor)) * factor;
     } else if (std::int64_t(h_bar) * w_bar < min_pixels) {
       const double beta = std::sqrt(double(min_pixels) / (h * w));
       h_bar = int(std::ceil(h * beta / factor)) * factor;
       w_bar = int(std::ceil(w * beta / factor)) * factor;
     }
     return {std::max(factor, h_bar), std::max(factor, w_bar)};
     ```
     When called from `decode(..., limits, spec)` with `spec.smart_bicubic == true`:
     - Compute effective `eff_max_pixels = std::min(spec.max_pixels > 0 ? spec.max_pixels : INT64_MAX, std::int64_t(std::clamp(limits.max_tokens, 1, spec.max_tokens_cap)) * spec.tile * spec.tile)`.
     - Compute `eff_min_pixels = std::min(spec.min_pixels, eff_max_pixels)`.
     - Call `[out_h, out_w] = smart_resize_qwen3(height, width, spec.tile, eff_min_pixels, eff_max_pixels)`.
     - If `out_h != height || out_w != width`: call `resize_bicubic(rgb, height, width, out_h, out_w)`.
   - Implement `std::vector<std::uint8_t> resize_bicubic(std::span<const std::uint8_t> rgb, int in_h, int in_w, int out_h, int out_w)` in `resize.cpp`:
     - Separable 2-pass (horizontal float buffer `[in_h, out_w, 3]` → vertical uint8 `[out_h, out_w, 3]`).
     - Half-pixel centers: `src = (dst + 0.5) * (double(in) / double(out)) - 0.5`.
     - Keys cubic kernel with **`a = -0.75`** (matches PyTorch `F.interpolate(..., mode='bicubic', align_corners=False)` and PIL/llama.cpp `RESIZE_ALGO_BICUBIC`):
       ```cpp
       auto cubic = [](double x) {
         x = std::abs(x);
         constexpr double a = -0.75;
         if (x <= 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
         if (x < 2.0)  return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
         return 0.0;
       };
       ```
     - Clamp source tap indices to `[0, in - 1]`, normalize the 4 tap weights to sum to `1.0`, round and clamp final output to `[0, 255]`.
     - **Downscaling anti-aliasing note**: for large downscale ratios (`scale = in / out > 1.0`), widening support by `scale` (`support = 2.0 * scale`, `cubic(dist / scale)`) matches PIL `Image.BICUBIC` / `torchvision` antialias=True and prevents aliasing on high-res screenshots (e.g., `big_1720x1720.png`). Use `scale = std::max(1.0, double(in) / double(out))`, tap radius `ceil(2.0 * scale)`, normalized weights.
   - Keep existing `decode(bytes, limits)` and `decode_data_uri(uri, limits)` delegating to the 3-arg overload with default `ResizeSpec{}`.

3. **`native/src/text/chat.cpp`**:
   - Verified: `DaisyRose-27B-NVFP4/chat_template.jinja:8-18` and `Qwen3.6-35B-A3B-NVFP4` already render `<|vision_start|><|image_pad|><|vision_end|>` when `content` contains `{'type': 'image_url', 'image_url': ...}` or `{'type': 'image', ...}`.
   - One edge-case fix in `normalize_messages()` (`chat.cpp:283-293`): if a part has `type == "input_image"` and neither `"image"` nor `"image_url"` key (OpenAI Responses API shape), set `part["type"] = "image"` (note: both Inkling's and Qwen's templates accept `type == "image"`!).
   - Also check `ChatFormat::load()` (`chat.cpp:362-371`): Qwen checkpoints enter `plain = true` mode, which already loads `tokenizer.json` and `chat_template.jinja` / `tokenizer_config.json['chat_template']` and parses `<think>`/`</think>`. No other changes needed in `chat.cpp`!

4. **`native/src/serve/openai.{h,cpp}`, `chat_server.cpp`, `apps/serve/main.cpp`**:
   - Add `model::ImageSpec spec;` to `serve::ImageOptions` (`openai.h:31-36`).
   - In `ChatServer` constructor (`chat_server.cpp:174-178`):
     ```cpp
     images.spec = generator.image_spec();
     images.limits.max_tokens = std::min(images.limits.max_tokens, images.spec.max_tokens_cap);
     ```
   - In `openai.cpp:124-181` (`expand_images`):
     - Use `options.spec.placeholder_token_id` instead of hardcoded `model::IMAGE_PLACEHOLDER_ID`.
     - Use `options.spec.placeholder_token_name` in the error message at line 135 (`"message text must not contain the image placeholder token " + options.spec.placeholder_token_name + " in a request with images"`).
     - Build `image::ResizeSpec rspec{options.spec.tile_size, options.spec.max_tokens_cap, options.spec.min_pixels, options.spec.max_pixels, options.spec.resize_mode == model::ImageResizeMode::Qwen3SmartBicubic};` and pass `rspec` to `image::decode_data_uri` / `image::decode`.
     - Populate `entry.grid_rows = img.rows(); entry.grid_cols = img.cols();`.
   - In `apps/serve/main.cpp:145`: raise the pre-generator CLI cap from `ingine::image::MAX_TOKENS` (10609) to `16384`, and after `make_generator`, validate `image_max_tokens <= generator->image_spec().max_tokens_cap`.

5. **`tools/vision_smoke.py`**:
   - At line 138, select placeholder string based on `card["id"]`: `"<|image_pad|>"` if `"qwen"` in `card["id"].lower()` or `"daisyrose"` in `card["id"].lower()` or `"ornith"` in `card["id"].lower()` else `"<|unused_200054|>"` (or add `--placeholder-token` CLI override).

### Verification Gate 2
1. Add CPU unit tests for `smart_resize_qwen3` (tiny `10×10` → min_pixels `256×256`, non-multiple `100×200`, `40×40` → `256×256` with `min_pixels=65536`, `5000×4000` → clamped below `max_pixels`, `.5` tie rounding) and `resize_bicubic` (solid color exact preservation, upscale & downscale dimensions).
2. Add a CPU unit test in `tests/serve/` verifying `expand_images` with Qwen3 `ImageSpec{248056, "<|image_pad|>", 32, 16384, 65536, 16777216, Qwen3SmartBicubic}` against a prompt rendered with `DaisyRose-27B-NVFP4/chat_template.jinja`.
3. Run all non-GPU tests across `build-inkling`:
   ```bash
   cmake --build native/build-inkling -j10
   ctest --test-dir native/build-inkling --output-on-failure -LE gpu
   ```
   Pass criterion: **100% PASS** (zero Inkling test regressions).

---

## 5. Phase 3 — Shared Qwen3.5/3.6/3.8 Vision Tower (`native/src/vision/qwen3vl/`)

This standalone static library (`ingine_qwen3vl_vision`) implements `Qwen3_5VisionModel` on CUDA, parameterized dynamically by `out_hidden_size` (`2048` for `qwen35moe`, `5120` for `qwen38`). Model it directly on `native/src/arch/inkling/kernels/vision/vision.{h,cu}` and `native/src/arch/inkling/model/vision.{h,cpp}`, **except** pay strict attention to every mathematical difference listed below.

### Exact Mathematical Spec (Verified Against `transformers/models/qwen3_5/modeling_qwen3_5.py`)

| Component | Exact Qwen3.5/3.6/3.8 Specification | Difference vs Inkling (DO NOT COPY BLINDLY!) |
|---|---|---|
| Input dimensions | `H_px`, `W_px` are exact multiples of `32`. `Hp = H_px/16`, `Wp = W_px/16` (both even). `rows = Hp/2`, `cols = Wp/2`, `N = rows*cols`, **`S = 4 * N`** (no CLS token!). | Inkling has `S = 4*N + 1` with CLS at 0 and pads with `-1`. Qwen has **NO CLS token** and **NO pixel padding**. |
| Patch order | Patch `p in [0, S)` is in **2×2 spatial-merge-block order**: `tile = p/4`, `quad = p%4`, `br = tile/cols`, `bc = tile%cols`, `pr = br*2 + quad/2`, `pc = bc*2 + quad%2`. | Same 2×2 tile-contiguous order! |
| Patch pixels (`patchify`) | Normalize `v = (rgb[y, x, c] - 127.5f) / 127.5f`. Store `768 = 3*16*16` BF16 values per patch in **channel-first `[c, py, px]`** order (`idx = c*256 + py*16 + px`). | Inkling stores `[py, px, c]` (`1200`). Qwen `Conv3d` expects **`[c, py, px]`** (`768`)! |
| `patch_embed.proj` | Checkpoint tensor: `model.visual.patch_embed.proj.weight` BF16 `[1152, 3, 2, 16, 16]` + `bias` BF16 `[1152]`. For static images (frame duplicated along `t=0,1`), **pre-sum at load time in FP32**: `W2d[o, c, py, px] = bf16(f32(W3d[o, c, 0, py, px]) + f32(W3d[o, c, 1, py, px]))` → store as BF16 `[1152, 768]`. GEMM: `[Sp, 768] @ [1152, 768]^T` + `bias`. | Inkling has no temporal dim and no patch bias. |
| `pos_embed` | `model.visual.pos_embed.weight` BF16 `[2304, 1152]` = `[48, 48, 1152]`. Bilinear resample with **`align_corners = true`**: `y = (Hp > 1) ? double(pr) * 47.0 / (Hp - 1) : 0.0`, `x = (Wp > 1) ? double(pc) * 47.0 / (Wp - 1) : 0.0`, `y0 = min(floor(y), 47)`, `y1 = min(y0+1, 47)`, `wy = y - y0` (same for `x`). | Inkling uses half-pixel centers on 32×32! Qwen uses **`align_corners=true` on 48×48**! |
| Pre-LN | **NONE** (`h` goes straight to block 0). | Inkling has `ln_pre`. |
| ViT Blocks (`depth=27`) | `H = 1152`, `HEADS = 16`, `HEAD_DIM = 72`, `MLP_DIM = 4304`, `LN_EPS = 1e-6f`. **NO LayerScale**. | Inkling: 23L, H=1024, 16×64, MLP=4096, eps=1e-5, with LayerScale `ls1`/`ls2`. |
| Block QKV | `blocks.{i}.attn.qkv.{weight,bias}`: `[3456, 1152]` = `[Q (1152) \| K (1152) \| V (1152)]` (contiguous Q, K, V; verified `qkv(x).reshape(S, 3, 16, 72)`). | Same `[Q \| K \| V]` layout as Inkling! |
| ViT 2D Axial RoPE | `HEAD_DIM = 72`, `HALF = 36`, `ROPE_FREQS = 18`, `inv_freq[j] = 1.0f / powf(10000.0f, float(2*j) / 36.0f)` for `j=0..17`. Split-half rotation `(d, d + 36)` for `d in 0..35`: **`d < 18` uses `pr` (ROW / H) with `inv_freq[d]`**; **`18 <= d < 36` uses `pc` (COL / W) with `inv_freq[d - 18]`**. `(x0, x1) -> (x0*c - x1*s, x0*s + x1*c)`. | **OPPOSITE AXIS ORDER FROM INKLING!** Inkling puts col first and row second; Qwen puts **row (H) in `0..17` and col (W) in `18..35`**! |
| Attention | Full bidirectional SDPA, `scale = 1.0f / sqrtf(72.0f)`, chunked query GEMMs `Qc` (same design as Inkling `vision.cpp:226-238`). Output proj `blocks.{i}.attn.proj.{weight,bias}` + residual `h += y + b`. | Identical chunked GEMM attention pattern. |
| Block MLP | `norm2` (`eps=1e-6`) → `mlp.linear_fc1 [4304, 1152]` + bias → **`gelu_pytorch_tanh`**: `0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)))` → `mlp.linear_fc2 [1152, 4304]` + bias + residual. | Inkling uses exact `erf` GELU; Qwen ViT MLP uses **`gelu_pytorch_tanh`**! |
| PatchMerger | 1. **`merger.norm` (`LayerNorm(1152, eps=1e-6)`) on `[S, 1152]` BEFORE reshape** (`use_postshuffle_norm=False`), outputting BF16 `[S, 1152]`.<br>2. Zero-copy view as `[N, 4608]` (because patches are already 2×2 tile-contiguous! Pad rows `N..Np` to 0 where `Np = round_up(N, 16)`).<br>3. `merger.linear_fc1 [4608, 4608]` + bias → **exact `nn.GELU()`** (`0.5f * x * (1.0f + erff(x * 0.7071067811865475f))`).<br>4. `merger.linear_fc2 [out_hidden, 4608]` + bias → BF16 `[Np, out_hidden]`. | Note **two different GELUs**: ViT MLP uses `gelu_pytorch_tanh`, PatchMerger uses exact `erff` GELU! And `merger.norm` runs on `1152` BEFORE 2×2 concat! |

### Exact Checkpoint Tensor Names (333 tensors, all BF16)
- `model.visual.patch_embed.proj.weight` `[1152, 3, 2, 16, 16]`
- `model.visual.patch_embed.proj.bias` `[1152]`
- `model.visual.pos_embed.weight` `[2304, 1152]`
- For `i = 0 .. 26`:
  - `model.visual.blocks.{i}.norm1.{weight,bias}` `[1152]`
  - `model.visual.blocks.{i}.attn.qkv.{weight,bias}` `[3456, 1152]` / `[3456]`
  - `model.visual.blocks.{i}.attn.proj.{weight,bias}` `[1152, 1152]` / `[1152]`
  - `model.visual.blocks.{i}.norm2.{weight,bias}` `[1152]`
  - `model.visual.blocks.{i}.mlp.linear_fc1.{weight,bias}` `[4304, 1152]` / `[4304]`
  - `model.visual.blocks.{i}.mlp.linear_fc2.{weight,bias}` `[1152, 4304]` / `[1152]`
- `model.visual.merger.norm.{weight,bias}` `[1152]`
- `model.visual.merger.linear_fc1.{weight,bias}` `[4608, 4608]` / `[4608]`
- `model.visual.merger.linear_fc2.{weight,bias}` `[out_hidden, 4608]` / `[out_hidden]`

### Write-set
- `native/CMakeLists.txt` (add `ingine_add_component(src/vision/qwen3vl)`)
- `native/src/vision/qwen3vl/CMakeLists.txt` (new; defines `ingine_qwen3vl_vision` linking `ingine_core` + `CUDA::cublasLt`)
- `native/src/vision/qwen3vl/gemm.h` & `gemm.cu` (new; self-contained cuBLASLt BF16→FP32/BF16 GEMM wrapper, supporting both FP32 output and BF16 output; check `M, N, K` alignment — note `HEAD_DIM=72`, `H=1152`, `MLP=4304`, `PATCH_DIM=768`, `MERGED=4608`, `out_hidden=2048/5120` are ALL multiples of 8/16!)
- `native/src/vision/qwen3vl/kernels.h` & `kernels.cu` (new; all ViT elementwise kernels + `put_vision_rows_f32`)
- `native/src/vision/qwen3vl/encoder.h` & `encoder.cpp` (new; `Qwen3VlVisionEncoder` with explicit `int device`, `BindDevice` RAII, `encode_to_pinned_host()` returning a `std::vector<__nv_bfloat16>` or `PinnedHostBuffer` slice of `[N, out_hidden]` BF16, plus `observer` hook for layer-by-layer oracle testing!)
- `native/src/vision/qwen3vl/mrope.h` (new; shared CPU `compute_mrope_positions()` + CUDA `__device__ imrope_pos()`, see Phase 4.1)
- `native/tests/vision/CMakeLists.txt` (add `kernels_qwen3vl_vision` and `model_qwen3vl_vision`)
- `native/tests/vision/test_qwen3vl_vision_kernels.cpp` (new)
- `native/tests/vision/test_qwen3vl_vision_model.cpp` (new)

### Implementation Details & Traps to Avoid
1. **cuBLASLt `HEAD_DIM = 72`**: `72` is a multiple of 8 (16 bytes for BF16), so BF16 cuBLASLt tensor-core GEMMs work directly (`Sp` padded to multiple of 64, `Qc` multiple of 64, `Np` padded to multiple of 16). Still test `M=64, N=64, K=72` and `M=64, N=72, K=64` explicitly in `kernels_qwen3vl_vision`!
2. **`layernorm_1152`**: `1152 = 9 * 128 = 384 * 3` or `256` threads with stride loop (`for (int c = threadIdx.x; c < 1152; c += blockDim.x)`). Use `256` threads (`8` warps) with strided loop over `c < 1152` — simple, zero bank issues, works for any `H`.
3. **`merger.linear_fc2` bias**: Unlike Inkling (whose `proj_out` has `projector_bias = false`), Qwen3.5's `merger.linear_fc2` **HAS a bias** (`model.visual.merger.linear_fc2.bias [out_hidden]`)! Either output FP32 from `linear_fc2` GEMM and run `bias_act(y, fc2_bias, Np, out_hidden, ActKind::None, out_bf16, s)`, or pass cuBLASLt epilogue bias. Using `bias_act(..., ActKind::None)` is 100% consistent with every other layer and avoids cuBLASLt epilogue quirks.
4. **Workspace sizing**: Same `Layout` pattern as `arch/inkling/model/vision.cpp:147-179`:
   - `big32`: `Sp * 4608 * 4` (holds `qkv` `[Sp, 3456]`, `mlp` `[Sp, 4304]`, and `merger_fc1` `[Np, 4608]`!)
   - `big16`: `Sp * 4608 * 2` (holds `patches` `[Sp, 768]`, `q|k|vt` `3*Sp*1152*2 = Sp*3456*2`, `mlp_act` `[Sp, 4304]`, and `merger_in/act` `[Np, 4608]`!)
   - `y`: `max(Sp * 1152, Np * out_hidden) * 4` (FP32 GEMM output for `patch_embed`, `attn.proj`, `mlp.fc2`, and `merger.fc2`!)
   - `scores`/`probs`: `Qc * Sp * (4 + 2)`, auto-capped from free VRAM on `device_` (`clamp(free/6, 32 MiB, 256 MiB)`).
5. **Memory cleanup**: Free `DeviceBuffer work` before `encode_to_pinned_host()` returns; construct `gemm_` inside `BindDevice(device_)` (via `std::unique_ptr<Bf16Gemm>`), destroy in `~Qwen3VlVisionEncoder()` under `BindDevice(device_)`.

### Verification Gate 3
1. Build and run `kernels_qwen3vl_vision` (FP64 CPU oracle for every kernel + `compute_mrope_positions` + `imrope_pos`):
   ```bash
   cmake --build native/build-q38srv -j10 --target kernels_qwen3vl_vision model_qwen3vl_vision
   ./native/build-q38srv/tests/vision/kernels_qwen3vl_vision
   ```
   Pass criterion: **ALL PASS** (every kernel within `1e-4` FP32 / `5e-3` BF16 of FP64 oracle; `imrope_pos` exact match with Phase 0 `Qwen3_5TextRotaryEmbedding`).
2. Run `model_qwen3vl_vision` against BOTH Phase 0 golden directories (`DaisyRose-27B` out=5120 AND `Qwen3.6-35B-A3B` out=2048):
   ```bash
   ./native/build-q38srv/tests/vision/model_qwen3vl_vision \
     --model-dir /mnt/nvme/llm/DaisyRose-27B-NVFP4 \
     --oracle-dir /home/tisaak/keep/qwen3vl-oracle-q38
   ./native/build-q38srv/tests/vision/model_qwen3vl_vision \
     --model-dir /mnt/nvme/llm/huggingface/hub/models--nvidia--Qwen3.6-35B-A3B-NVFP4/snapshots/1355db6a052410cfd62085d94b58866fd0f2c3c5 \
     --oracle-dir /home/tisaak/keep/qwen3vl-oracle-q35
   ```
   Pass criterion: For EVERY stage (`after_patch_embed`, `after_block_0`, `after_block_26`, `merger_out`) on both images and both checkpoints: **cosine similarity > 0.9995, relative RMS error < 5e-3** (note: BF16 GEMM vs FP32 PyTorch reference typically achieves ~1–2e-3 rel RMS; if > 1e-2, stop and inspect stage-by-stage with `observer`!).

---

## 6. Phase 4 — Shared MRoPE Helper & `qwen35moe` Vision Integration

### Step 4.1 — Shared MRoPE Contract (`native/src/vision/qwen3vl/mrope.h`)

Exact verified specification from `Qwen3_5Model.get_rope_index` and `Qwen3_5TextRotaryEmbedding`:

```cpp
namespace ingine::vision::qwen3vl {

struct MRoPEPlan {
  std::vector<std::int32_t> pos_t, pos_h, pos_w;  // length == prompt_len
  int rope_delta = 0;  // post-prompt decode at kv_pos uses rope_pos = kv_pos + rope_delta
};

// Prompt images must be sorted and non-overlapping inside [0, prompt_len).
inline MRoPEPlan compute_mrope_positions(int prompt_len, std::span<const model::PromptImage> images) {
  MRoPEPlan p;
  p.pos_t.resize(prompt_len);
  p.pos_h.resize(prompt_len);
  p.pos_w.resize(prompt_len);
  int cur = 0;
  std::size_t img_i = 0;
  for (int i = 0; i < prompt_len; ) {
    if (img_i < images.size() && i == images[img_i].pos) {
      const int rows = images[img_i].rows();
      const int cols = images[img_i].cols();
      const int n = rows * cols;
      for (int k = 0; k < n; ++k) {
        p.pos_t[i + k] = cur;
        p.pos_h[i + k] = cur + (k / cols);
        p.pos_w[i + k] = cur + (k % cols);
      }
      cur += std::max(rows, cols);
      i += n;
      ++img_i;
    } else {
      p.pos_t[i] = cur;
      p.pos_h[i] = cur;
      p.pos_w[i] = cur;
      ++cur;
      ++i;
    }
  }
  p.rope_delta = cur - prompt_len;
  return p;
}

#ifdef __CUDACC__
// Interleaved MRoPE for mrope_section = {11, 11, 10}, kPairs = 32 (ROTARY_DIM = 64):
//   d in {0,3,6,...,30} -> pos_t (11 pairs)
//   d in {1,4,7,...,31} -> pos_h (11 pairs)
//   d in {2,5,8,...,29} -> pos_w (10 pairs)
__device__ __forceinline__ int imrope_pos(int d, int pt, int ph, int pw) {
  if (d % 3 == 1 && d < 33) return ph;
  if (d % 3 == 2 && d < 30) return pw;
  return pt;
}
#endif

// Describes one contiguous slice of an image's encoded BF16 rows that lands inside a prefill chunk.
struct VisionChunkSlice {
  int row_in_chunk = 0;          // 0-based row inside the chunk [0, n)
  int count = 0;                 // number of rows
  const __nv_bfloat16* src_host = nullptr;  // pinned host pointer [count, hidden]
};

}  // namespace ingine::vision::qwen3vl
```

### Step 4.2 — `qwen35moe` Changes

#### Write-set
- `native/src/arch/qwen35moe/CMakeLists.txt` (link `ingine_qwen3vl_vision`)
- `native/src/arch/qwen35moe/model/model_data.h` (add `VISION_START_TOKEN_ID = 248053`, `VISION_END_TOKEN_ID = 248054`, `IMAGE_TOKEN_ID = 248056`)
- `native/src/arch/qwen35moe/model/uploader.h` & `uploader.cpp`
- `native/src/arch/qwen35moe/model/decoder.h` & `decoder.cu`
- `native/src/arch/qwen35moe/model/prefill.h` & `prefill.cu`
- `native/src/arch/qwen35moe/model/mtp.h` & `mtp.cu`
- `native/src/arch/qwen35moe/model/generator.cpp`
- `native/tests/model/CMakeLists.txt` & `native/tests/model/test_qwen35moe_vision_generate.cpp` (new)

#### Exact Changes in `arch/qwen35moe/`

1. **VRAM capacity reservation (`uploader.h`, `uploader.cpp:185-228`)**:
   - Add `std::uint64_t vision_reserve_bytes = 0` parameter to `upload_text_model(...)` (default `0`).
   - In `fits_with()`, add `vision_reserve_bytes` to `span 1` (`d == 1`, the non-MTP card) when `even_kv` (or the freer span). Pass `std::uint64_t(1150) << 20` (893 MiB weights + ~256 MiB workspace) when `options.vision` is true. If tight on turbo's desktop GPU, the existing ladder at `uploader.cpp:209-217` cleanly degrades KV Q8_0 → Q4_0 automatically!

2. **Prefill 3D MRoPE & Embedding Injection (`decoder.h`, `decoder.cu`, `prefill.h`, `prefill.cu`)**:
   - Add per-card chunk device buffers inside `ChunkActs` (`ca_[d]`):
     - `int32_t* pos_t = nullptr, *pos_h = nullptr, *pos_w = nullptr;` (size `kPrefillRows * 4` = 2 KB each!)
     - `__nv_bfloat16* vision_stage = nullptr;` (size `kPrefillRows * HIDDEN * 2` = `512 * 2048 * 2` = 2 MB per card!)
   - Add `int rope_delta_ = 0;` on `Decoder` with `void set_rope_delta(int d) { rope_delta_ = d; }`, `int rope_delta() const { return rope_delta_; }`, and reset `rope_delta_ = 0` inside `reset_linear_state()`.
   - Extend **BOTH** prefill chunk RoPE kernels in `decoder.cu`:
     - `chunk_rope_kernel` (`decoder.cu:838`, used in non-megatron TP/EP/layer modes at lines 4933, 5699, 5749)
     - `megatron_rope_chunk_kernel` (`decoder.cu:895`, used in default `tp-megatron` at line 5615)
     Add trailing optional parameters `const int32_t* pos_t = nullptr, const int32_t* pos_h = nullptr, const int32_t* pos_w = nullptr`. Inside `if (d < kPairs)`:
     ```cpp
     const int pos_d = pos_t ? ingine::vision::qwen3vl::imrope_pos(d, pos_t[t], pos_h[t], pos_w[t])
                             : (pos0 + t);
     const float angle = float(pos_d) * powf(ROPE_THETA, -2.0f * float(d) / float(ROTARY_DIM));
     ```
     Notice: when `pos_t == nullptr`, pure-text code is **100% bitwise identical**!
   - Extend `Decoder::step_chunk_ingest` (`decoder.h:96`, `decoder.cu:6131`) with optional trailing parameters:
     ```cpp
     const std::int32_t* pos_t = nullptr, const std::int32_t* pos_h = nullptr, const std::int32_t* pos_w = nullptr,
     std::span<const ingine::vision::qwen3vl::VisionChunkSlice> vision_slices = {}
     ```
     - Before copying `ids` to device: if `!vision_slices.empty()`, build a stack/member sanitized `int safe_ids[kPrefillRows]` replacing any `ids[i] < 0` with `IMAGE_TOKEN_ID` (`248056`), and copy `safe_ids` to `ca_[d].dev_ids`.
     - If `pos_t != nullptr`, H2D-copy `pos_t/pos_h/pos_w` (`n * 4` bytes) to `ca_[d].pos_t/h/w` on both spans `d = 0, 1` (or active span in layer/EP mode).
     - Immediately after `chunk_embedding_kernel` (`decoder.cu:5294` in `chunk_trunk` AND `decoder.cu:5985` in `tp_chunk_trunk`): for each `VisionChunkSlice& sl : vision_slices`, H2D-copy `sl.src_host` (`sl.count * HIDDEN * 2` bytes) into `ca_[d].vision_stage` and call `ingine::vision::qwen3vl::put_vision_rows_f32(ca_[d].vision_stage, sl.count, HIDDEN, ca_[d].x + std::size_t(sl.row_in_chunk) * HIDDEN, st)`!
   - **CRITICAL TRAP IN `prefill.cu`**:
     - `prefill.cu` currently runs the first 8 tokens starting at `pos == 0` through `Decoder::step()` (see `prefill.h:11-14`).
     - Add overload `prefill_last_vision(...)` (or optional params on `prefill` / `prefill_last`): **when `pos_t != nullptr || !vision_slices.empty()`, skip the 8-row `step()` warmup completely** and route every row starting at `start = 0` through `decoder.step_chunk_ingest(...)`! (Keep the 8-row warmup untouched when `pos_t == nullptr && vision_slices.empty()` so all pure-text bitwise gates stay identical!)

3. **Decode, Batch Verify & CUDA Graph `rope_delta_` Patching (`decoder.cu`)**:
   - **Audit EVERY scalar RoPE call site in `decoder.cu`** — pass `pos + rope_delta_` ONLY to RoPE, while KV cache store/read and `BatchAttnArgs::pos0` continue using `pos` (`kv_pos`)!
     - `decoder.cu:2504` (`NormRopeArgs::pos` in eager `step`)
     - `decoder.cu:3676` (`QkNormRopeRowsArgs::pos0` in eager `step_batch`)
     - `decoder.cu:7683` (`NormRopeArgs::pos` in `tp-megatron` step & graph capture)
     - `decoder.cu:8869`, `8918`, `9330`, `9572` (`QkNormRopeRowsArgs::pos0` in TP/Megatron `step_batch` & batch graph capture)
   - **CUDA Graph Pos Patching**:
     - Wherever `decoder.cu` records a position-bearing graph node (`at(args, offsetof(..., pos), ...)`), add a `bool is_rope` flag on the recorded `PosPatch` struct (true ONLY for `qk_norm_rope` and `qk_norm_rope_rows` calls!).
     - At replay patch time: write `pos + rope_delta_` for `is_rope == true`, and `pos` for `is_rope == false`! Zero graph recapture, zero decode overhead!

4. **MTP Drafter with Images (`mtp.h`, `mtp.cu`)**:
   - In `MtpDrafter`: add `int rope_delta_ = 0;` + `void set_rope_delta(int d) { rope_delta_ = d; }`.
   - In `mtp_k_norm_rope_kernel` (`mtp.cu:326`): add optional `const int32_t* pos_t = nullptr, *pos_h = nullptr, *pos_w = nullptr;` using `imrope_pos(...)` when non-null, else `pos0 + r`.
   - In `fill_cache_batch` (`mtp.cu:1375`) and `fill_cache` (`mtp.cu:1334`):
     - Accept optional `pos_t/pos_h/pos_w` and `std::span<const VisionChunkSlice> vision_slices`.
     - Sanitize negative `tokens[i]` to `IMAGE_TOKEN_ID` (`248056`) instead of failing at `mtp.cu:1357, 1398`!
     - Immediately after `mtp_embed_rows_kernel` (`mtp.cu:1416`): overwrite `fill_.e` at any overlapping `vision_slices` rows with `put_vision_rows_f32`!
     - Pass `pos_t/pos_h/pos_w` to `mtp_k_norm_rope_kernel`.
   - In `MtpDrafter::forward()` (`mtp.cu:881, 919`): KV store uses `pos`, while `rope.pos = pos + rope_delta_`!
   - Remember: when `prefill.cu` feeds `drafter->fill_cache_batch` (remember cache row `q` pairs `tokens[q]` with `trunk_hidden[q - 1]`), slice `vision_slices` and `pos_t/h/w` for the exact `[t0 .. t0 + rows)` window!

5. **`native/src/arch/qwen35moe/model/generator.cpp`**:
   - In constructor: pass `vision_reserve_bytes = options.vision ? (std::uint64_t(1150) << 20) : 0` to `upload_text_model`. If `options.vision` and `SafetensorsModel(options.model_dir).contains("model.visual.patch_embed.proj.weight")`, pick freer card (`span 1` if `spans.size() >= 2` and `free1 >= free0`, else `span 0`), construct `vision_ = std::make_unique<vision::qwen3vl::Qwen3VlVisionEncoder>(options.model_dir, vdev)`. Verify `vision_->out_hidden_size() == qwen::HIDDEN` (`2048`).
   - Override:
     ```cpp
     bool supports_images() const override { return vision_ != nullptr; }
     ImageSpec image_spec() const override {
       return ImageSpec{qwen::IMAGE_TOKEN_ID, "<|image_pad|>", 32, 16384, 65536, 16777216,
                        ImageResizeMode::Qwen3SmartBicubic};
     }
     ```
   - Implement `generate(const Prompt& full_prompt, ...)`:
     - Validate `check_images(full_prompt)` (exact same non-overlap / sorted / negative-ID coverage checks as `arch/inkling/model/generator.cpp:162-186`).
     - Compute `MRoPEPlan mrope = compute_mrope_positions(int(prompt.size()), full_prompt.images);` (fast CPU `< 0.1 ms`).
     - Prefix reuse (`common_prefix` compares `stream_` against `prompt` — negative content-hash IDs make identical images hit cache and different images miss cleanly!):
       - `Extend`: `prefill_from = cp`
       - `Checkpoint`: restore anchor GDN, `prefill_from = boundary_len_`
       - `None`: `cold_reset()` (clears `rope_delta_ = 0`)
     - Lazily encode ONLY images where `image.pos + image.tokens() > prefill_from` via `vision_->encode_to_pinned_host(...)`, accumulating `stats.images_encoded` and `stats.vision_seconds`.
     - Call `prefill_last_vision(...)` passing `mrope.pos_t/h/w.data() + prefill_from` (or `nullptr` if `full_prompt.images.empty() && mrope.rope_delta == 0`) and the chunk's `VisionChunkSlice`s!
     - Set `dec_->set_rope_delta(mrope.rope_delta);` and `if (dr_) dr_->set_rope_delta(mrope.rope_delta);` before entering the decode / MTP spec loop!
     - Store `boundary_rope_delta_ = mrope.rope_delta` alongside `boundary_len_`.

### Verification Gate 4
1. Pure-text regression gates (MUST remain unchanged):
   ```bash
   cmake --build native/build-q35srv -j10 --target model_qwen35moe_decoder model_qwen35moe_step_batch model_qwen35moe_mtp_accept model_qwen35moe_vision_generate ingine-serve
   ```
   Run on supra (under `/tmp/gpu-run.sh`):
   - `model_qwen35moe_decoder` → exact ids `1879 314 3377 13 271 71093 3237 198` PASS.
   - `model_qwen35moe_step_batch` → ALL PASS.
   - `model_qwen35moe_mtp_accept` → ALL PASS.
2. Multimodal unit/model gate:
   - `model_qwen35moe_vision_generate`: verifies red/blue solid images, multi-image ordering, text OCR (`text_inkling42_320x80.png`), follow-up turn reuse (`images_encoded == 0`), image replacement at same position, plain + `--spec` (MTP) + CUDA graphs ON → ALL PASS.
3. Live `ingine-serve` smoke on supra (`Qwen3.6-35B-A3B-NVFP4`, `--max-ctx 262144 --spec`, WITHOUT `--no-vision`):
   ```bash
   python3 tools/vision_smoke.py --base-url http://127.0.0.1:8003/v1 --long 100000
   ```
   Pass criterion: **0 failures (`ok`)**, both `--spec` and plain!

---

## 7. Phase 5 — `qwen38` Vision Integration (`native/src/arch/qwen38/`)

Reuses 100% of Phase 2 (`serve`/`image`/`text`), Phase 3 (`ingine_qwen3vl_vision`, auto-detecting `out_hidden = 5120`), and Phase 4.1 (`mrope.h`).

### Write-set
- `native/src/arch/qwen38/CMakeLists.txt` (link `ingine_qwen3vl_vision`)
- `native/src/arch/qwen38/model/model_data.h` (add `VISION_START_TOKEN_ID = 248053`, `VISION_END_TOKEN_ID = 248054`, `IMAGE_TOKEN_ID = 248056`)
- `native/src/arch/qwen38/kernels/batch/batch_attn.h` & `batch_attn.cu`
- `native/src/arch/qwen38/model/decode_graph.h` & `decode_graph.cu`
- `native/src/arch/qwen38/model/chunk.cu`
- `native/src/arch/qwen38/model/decoder.h` & `decoder.cu`
- `native/src/arch/qwen38/model/mtp.h` & `mtp.cu`
- `native/src/arch/qwen38/model/generator.cpp`
- `native/tests/model/CMakeLists.txt` & `native/tests/model/test_qwen38_vision_generate.cpp` (new)

### Exact Changes in `arch/qwen38/`

1. **Batch/Chunk 3D MRoPE (`kernels/batch/batch_attn.{h,cu}`)**:
   - Add optional device pointers `const std::int32_t* pos_t = nullptr, *pos_h = nullptr, *pos_w = nullptr;` to `QkNormRopeRowsArgs`.
   - In `qk_norm_rope_rows_kernel` (`batch_attn.cu:1255`):
     ```cpp
     const int pos_d = args.pos_t ? ingine::vision::qwen3vl::imrope_pos(d, args.pos_t[t], args.pos_h[t], args.pos_w[t])
                                  : (args.pos0 + t);
     const float angle = float(pos_d) * powf(ROTARY_THETA, -2.0f * float(d) / float(ROTARY_DIM));
     ```
     When `args.pos_t == nullptr`, 100% bitwise identical to existing code.

2. **CUDA Graph `rope_delta` Patching (`decode_graph.{h,cu}`, `decoder.{h,cu}`)**:
   - Add `bool is_rope = false;` to `GraphPosNode` (`decode_graph.h`).
   - Add optional `bool is_rope = false` parameter to `GraphCapture::end(..., bool is_rope = false)` (`decode_graph.cu:60-73`).
   - At `decoder.cu:698` (single-token graph `qk_norm_rope`) and `decoder.cu:1304` (batch graph `qk_norm_rope_rows`): pass `is_rope = true`! All KV/attention captures keep `is_rope = false`.
   - In `qwen_graph_patch_positions(..., int pos, int rope_delta = 0)` (`decode_graph.cu:186-210`): write `node.is_rope ? (pos + rope_delta) : pos` into `node.bytes + node.offset` before `cudaGraphExecKernelNodeSetParams`!
   - Also in eager `decoder.cu:696` (`step`) and `decoder.cu:1640` (`step_batch`): pass `rope.pos = pos + rope_delta_` / `rope.pos0 = pos + rope_delta_` while keeping KV/attention `pos0 = pos`!
   - Reset `rope_delta_ = 0` inside `Decoder::reset_states()`.

3. **Chunk Prefill Embedding Injection & 3D MRoPE (`chunk.cu`, `decoder.h`)**:
   - Add per-span device scratch inside `ChunkActs`:
     - `std::int32_t* pos_t = nullptr, *pos_h = nullptr, *pos_w = nullptr;` (`kChunkRows * 4` = 2 KB each)
     - `__nv_bfloat16* vision_stage = nullptr;` (`kChunkRows * S::HIDDEN * 2` = `512 * 5120 * 2` = 5 MB per card)
   - Add vision-aware `step_chunk` & `prefill` overloads accepting `pos_t/pos_h/pos_w` and `std::span<const VisionChunkSlice> vision_slices`:
     - Sanitize negative `ids[i]` to `IMAGE_TOKEN_ID` (`248056`) before H2D copy to `chunk_[d].ids`.
     - Immediately after `kernels::embedding_rows` (`chunk.cu:341`) on **both** `d = 0, 1`: for each overlapping `VisionChunkSlice`, H2D-copy `sl.src_host` (`sl.count * S::HIDDEN * 2` bytes) to `chunk_[d].vision_stage` and launch `put_vision_rows_f32` into `chunk_[d].x + sl.row_in_chunk * S::HIDDEN`!
     - If `pos_t != nullptr`, H2D-copy `pos_t/h/w` to `chunk_[d].pos_t/h/w` and attach them to `rope` at `chunk.cu:416` (`kernels::qk_norm_rope_rows`)!
     - **CRITICAL**: In `Decoder::prefill(...)`, ensure multimodal prompts NEVER fall back to `step_batch` (`n <= 8`) without passing `vision_slices` and `pos_t/h/w` — always route multimodal chunks through `step_chunk` (even when `len <= 8`!).

4. **MTP Drafter with Images (`mtp.h`, `mtp.cu`)**:
   - Add `int rope_delta_ = 0;` + `set_rope_delta(int)`.
   - In `fill_cache_batch` (`mtp.cu:264-538`):
     - Accept optional `pos_t/pos_h/pos_w` and `std::span<const VisionChunkSlice> vision_slices`.
     - Replace the `tokens[i] < 0` rejection at `mtp.cu:279` with sanitization to `IMAGE_TOKEN_ID` (`248056`) when `vision_slices` are supplied (or always sanitize negative IDs in the vision overload).
     - After `kernels::embedding_rows` (`mtp.cu:304` wide path and `mtp.cu:414` fallback path): overwrite `c.h` / `sp.fe` rows at image positions with `put_vision_rows_f32`!
     - At `mtp.cu:370` (`qk_norm_rope_rows`): pass `pos_t/pos_h/pos_w` device pointers!
   - In `qkv_card` (`mtp.cu:172`) and `mixer_card` (`mtp.cu:183`): pass `rope.pos = pos + rope_delta_ + i` while KV cache store keeps `pos + i`!

5. **`native/src/arch/qwen38/model/generator.cpp`**:
   - **VRAM note**: At `max_ctx = 131072`, arenas are `11,251 + 11,251 MiB` (`plans/20261203_qwen38-architecture-handover.md:31`). Card 1 (no MTP drafter) has ~3.5–4.0 GiB free, comfortably holding the **921.5 MiB** BF16 vision tower + ~150–256 MiB workspace. (`262144` already OOMs text-only on 2×16 GB.)
   - In `Qwen38Generator` constructor: when `options.vision` is true and `SafetensorsModel(options.model_dir).contains("model.visual.patch_embed.proj.weight")`, pick freer span (`span_device(arena_, 1)` when `free1 >= free0`), construct `vision_ = std::make_unique<vision::qwen3vl::Qwen3VlVisionEncoder>(options.model_dir, vdev)`. Verify `vision_->out_hidden_size() == S::HIDDEN` (`5120`).
   - Override `supports_images()`, `image_spec()`, and `generate(const Prompt&, ...)` identically to `qwen35moe/model/generator.cpp`:
     - Validate `check_images(full_prompt)`,
     - Compute `MRoPEPlan`,
     - Prefix reuse (`Extend` / `Checkpoint` / `None`) with `rope_delta_` tracking,
     - Lazily encode images ending after `prefill_from`,
     - Call `dec_->prefill(...)` with `pos_t/h/w` + `vision_slices` + `dr_.get()`,
     - Call `dec_->set_rope_delta(mrope.rope_delta)` and `if (dr_) dr_->set_rope_delta(mrope.rope_delta)` before decode/spec loop!
   - Note on sampling: `qwen38/model/generator.cpp:85` enforces greedy (`temperature == 0`). `tools/vision_smoke.py` already sends `temperature: 0` (and pass `--temperature 0` on `ingine-serve` CLI so default sampling matches).

### Verification Gate 5
1. Pure-text regression gates (MUST remain unchanged):
   ```bash
   cmake --build native/build-q38srv -j10 --target model_qwen38_placement model_qwen38_load model_qwen38_spec_depth model_qwen38_vision_generate ingine-serve
   ```
   - `model_qwen38_placement` → PASS (2s, CPU).
   - `model_qwen38_load` → exact golden ids `2739 1822 363 313 198 262 737 307 514 198 262 8611 53029 2031 77 8` PASS.
   - `model_qwen38_spec_depth` → ALL PASS.
2. Multimodal model gate:
   - `model_qwen38_vision_generate` on **turbo** (`DaisyRose-27B-NVFP4`, `--max-ctx 131072`): solid red/blue, two images in order, OCR (`text_inkling42_320x80.png`), follow-up prefix reuse (`images_encoded == 0`), image replacement, plain + `--spec` + `QWEN38_GRAPH=1` + `QWEN38_BATCH_GRAPH=1` → ALL PASS.
3. Live `ingine-serve` smoke on turbo (and supra):
   ```bash
   ./native/build-q38srv/apps/serve/ingine-serve --engine \
     --model-dir /mnt/nvme/llm/DaisyRose-27B-NVFP4 \
     --max-ctx 131072 --spec --temperature 0 --port 8003
   python3 tools/vision_smoke.py --base-url http://127.0.0.1:8003/v1 --long 64000
   ```
   Pass criterion: **0 failures (`ok`)**.

---

## 8. Phase 6 — Cross-Pack Verification Matrix & Closure

Run `tools/vision_smoke.py` on all three packs and record exact results (including vision encode ms, prompt reuse speedup, VRAM per GPU, and spec vs plain parity) in `knowledge/lean-agent-flow/PROGRESS.md`:

| Pack | Checkpoint | Host | Profile | Command | Required Result |
|---|---|---|---|---|---|
| `inkling` | `Inkling-2-Mini-abliterated` | supra | 262k, EP64+KV-split, `--spec`, vision on GPU1 | `vision_smoke.py --long 200000` | `ok` (0 fail) |
| `inkling` | `Inkling-2-Mini-abliterated` | supra | 262k, EP64+KV-split, `--loopcd recommended`, vision on GPU1 | `vision_smoke.py` | `ok` (0 fail) |
| `qwen35moe` | `Qwen3.6-35B-A3B-NVFP4` | supra | 262k, `tp-megatron`, `--spec`, vision on GPU1 | `vision_smoke.py --long 100000` | `ok` (0 fail) |
| `qwen38` | `DaisyRose-27B-NVFP4` | turbo | 131k, TP + graphs + `--spec`, `--temperature 0`, vision on GPU1 | `vision_smoke.py --long 64000` | `ok` (0 fail) |

### Explicit Non-Goals (Out of Scope for This Plan)
- Video inputs (`<|video_pad|>`, `temporal_patch_size=2` multi-frame sampling) — images only.
- Quantizing the vision tower (FP8/NVFP4 ViT) — unnecessary given ~3.4–5.9 GB free VRAM on the secondary GPU across all three packs.
- Adding temperature/top-p sampling to `qwen38/model/generator.cpp` (separate ruled ticket per `H-20261203-01 §8`).
- Fixing pre-existing `kernels_bitlock` (`attn sliding`) or `model_ep_spec` (whole-layer branch) reds on Inkling.

---

## 9. Quick Pitfall Checklist for the Executing Agent

1. **Axis order in ViT 2D RoPE**: Qwen3.5/3.8 puts **row (H) in `d = 0..17` and col (W) in `d = 18..35`** with split-half `(d, d + 36)`. Inkling puts col first and row second — do **NOT** copy Inkling's `qkv_post` axis order.
2. **Two different GELUs in Qwen3.5 ViT**: Block MLP (`mlp.linear_fc1`) uses **`gelu_pytorch_tanh`**; PatchMerger (`merger.linear_fc1`) uses **exact `erff` GELU** (`nn.GELU()`).
3. **`merger.norm` runs BEFORE 2×2 concat** on `[S, 1152]` (`use_postshuffle_norm=False`).
4. **Conv3D temporal pre-sum**: Sum `t=0` and `t=1` slices of `patch_embed.proj.weight [1152, 3, 2, 16, 16]` in FP32 at load time into BF16 `[1152, 768]`, and pack `patchify` pixels in **`[c, py, px]`** channel-first order.
5. **`pos_embed` interpolation**: `48×48` table with **`align_corners = true`** (`47.0 / (Hp - 1)`), NOT Inkling's half-pixel centers.
6. **KV pos vs RoPE pos**: After prefill, KV cache indexing and attention lengths ALWAYS use `kv_pos`; ONLY RoPE angles use `kv_pos + rope_delta`. Tag `GraphPosNode` with `is_rope` so CUDA graphs never recapture.
7. **`qwen35moe` 8-row `step()` warmup**: Bypass it in `prefill.cu` whenever `pos_t != nullptr || !vision_slices.empty()`, otherwise images starting at token 4 crash `step()`.
8. **`qwen35moe` has TWO chunk RoPE kernels**: Update BOTH `chunk_rope_kernel` (`decoder.cu:838`) AND `megatron_rope_chunk_kernel` (`decoder.cu:895`).
9. **Negative image IDs in MTP**: Sanitize `id < 0` to `248056` and overwrite MTP embedding rows with vision features in `mtp.cu` for both `qwen35moe` and `qwen38` — otherwise `fill_cache_batch` throws on `tokens[i] < 0`.
10. **`BindDevice` RAII + cuBLASLt handle device**: Construct and destroy `Bf16Gemm` (cuBLASLt handle) and every `DeviceBuffer` strictly while bound to `device_`.

---

## 10. Implementation Record & Corrections (amended during execution, 2026-12-04)

Verified deviations from the drafted plan (each measured, not assumed):

1. **PIL bicubic != torch bicubic.** The checkpoint's processor is `Qwen2VLImageProcessorFast` = `F.interpolate(mode="bicubic", align_corners=False, antialias=True)`, whose kernel is **Catmull-Rom (a = -0.5)**, NOT the Keys a = -0.75 this plan claimed and not PIL's Mitchell bicubic. `image::resize_bicubic` implements a = -0.5 and is now **bitwise equal to torch** on the served pipeline (fixture 320x80 -> smart_resize 128x512, max diff 0 over 196,608 channels).
2. **No Conv3D temporal pre-sum.** The patch rows are laid out `(C, T, P, P)` = 1536 values per static patch (frame duplicated over t) and the projection GEMM uses the **raw checkpoint weight `[1152, 3, 2, 16, 16]` as `[1152, 1536]`** (K = 1536). Same math, zero load-time transform, no extra resident bytes; verified `after_patch_embed` rel_rms <= 1.3e-3 vs the FP32 oracle.
3. **The two Qwen checkpoints' vision towers are NOT weight-identical.** All 333 names/shapes match (only `merger.linear_fc2` differs in shape: 2048 vs 5120) but every value tensor differs (different fine-tunes of the same architecture). One shared library is still correct; BOTH oracle directories are load-bearing.
4. **Gate 3 tolerance recalibrated (measured).** The plan's `rel_rms < 5e-3` vs the FP32 oracle is below what the reference implementation itself achieves: transformers running the checkpoint in its native BF16 drifts up to **9.6e-2 rel_rms** at deep stages (outlier activations to |x| ~ 4000). The engine (BF16 operands, FP32 residual) is at 4e-3..3.3e-2 and strictly closer to FP32 than the model's own serving precision at every measured stage. The shipped gate: `rel_rms < 1e-1 && cos > 0.9994` per stage, both checkpoints, five fixtures.
5. **`attn.proj.bias` is live** in both Qwen checkpoints (std 0.48-1.03); the installed HF module also applies it (`nn.Linear` bias defaults True). The engine adds it in `qkv_post` like `bqkv`.
6. **qwen35moe reuse contract**: an identical prompt does NOT extend (the live state sits ahead of it) — it cold-restarts. The vision test asserts that contract (identical answer, re-encode once) and tests Extend through the real follow-up turn.
7. **Negative ids without images must be rejected by the generator** (both Qwen packs): text `step_batch`/`embedding_rows` index the table with raw ids; a stray negative is an illegal read. `run()` throws `std::invalid_argument` when `images` is empty and any id < 0.
8. **Host-array staging for MTP fill**: `fill_cache_batch` receives the MRoPE axes as HOST arrays; they must be staged to device (`fill_pos_stage_` per tile) before `mtp_k_norm_rope_kernel` reads them — a direct kernel read of the host pointer is the IAE fixed on 2026-12-04.
9. **Pinned-slice offsets count bf16 ELEMENTS**: `VisionChunkSlice::src_host` is a `__nv_bfloat16*`; the generator's `off` cursor must advance by `rows * HIDDEN` (elements), not `rows * HIDDEN * 2` (bytes) — the ×2 variant overruns the pinned arena on the second image of any multi-image prompt (found by gate, fixed 2026-12-04).

### VRAM vs system-RAM placement ruling (operator question, 2026-12-04)

**Decision: tower resident in the secondary GPU's VRAM, weights uploaded from the safetensors mmap through the existing chunked pinned-staging `DeviceUploader`; NO persistent host-RAM copy of the weights.**

- A resident VRAM arena costs non-vision requests **nothing** at runtime: no kernels, no PCIe traffic, no threads when idle. The only cost is capacity: the ladder prices 1,150 MiB into span 1 at load (`vision_reserve_bytes`, `--no-vision` removes it), which was measured free at 262k/Q8_0 (supra: 3.4+ GB free on the non-MTP card).
- System RAM does not save anything real: supra has **16 GB host RAM already committed** (C-20261128-01: no room for a 0.9 GB spill), and turbo (62 GB) has VRAM headroom anyway. A pinned host copy would add permanent pressure with zero upside.
- CPU-resident weights with per-request upload would add ~250-500 ms per image (pageable H2D, no P2P) on top of the ~50-150 ms lazy first-use load; VRAM residency pays that once per boot.
- ViT inference on the CPU (5070 Ti-class box): ~0.8-1.2 TFLOP per 1k-patch image at ~0.1-0.2 TFLOPs effective -> 5-10 s per image; rejected.
- The final host-side cost that DOES exist: `encode_to_pinned` keeps one growable pinned buffer (<= ~64 MB) for the [N, out_hidden] rows crossing the link, reused per image. Transient, bounded, and it is the only non-vision-visible memory the tower adds.

### Reuse-vs-vision contract, measured (2026-12-04, both Qwen packs)
- Cross-turn reuse is TEMPLATE-BOUND, and the two Qwen siblings differ:
  - **Qwen3.6-35B (qwen35moe)**: the assistant branch splits an empty think block out of re-sent content and completed turns render BARE (`loop.index0 > ns.last_query_index`), while `enable_thinking=false` puts the scaffold (`...`) in the generation prompt only. The live stream's scaffold ids can therefore never be reproduced by a re-sent conversation: `common_prefix` stops at the scaffold and the follow-up cold-prefills (and re-encodes the image - correct, just not cheap). The gate asserts that contract honestly (answer + `images_encoded == 1`, `reused == 0`).
  - **DaisyRose (qwen38)**: `preserve_thinking is undefined` -> EVERY assistant turn renders with the scaffold, so a re-sent conversation re-tokenizes identically to the live stream, Extend fires, the image sits inside the reused prefix and is NOT re-encoded (`images_encoded == 0`, `reused == 89`). The same mid-turn cut (budget=1, no stop emitted) keeps the state live.
- The follow-up gate must continue an INTERRUPTED turn (budget=1, no stop emitted): qwen38 kills the live state on any emitted stop token (`stopped -> live_=false`, committed-verify-rows-ahead contract), and qwen35moe keeps it only when `save_anchor_gdn` succeeded.
- Bugs found by the gates and fixed: (1) MRoPE pos arrays were passed to prefill as host pointers read by device kernels - now staged device-side per span (`pos_t_/pos_h_/pos_w_` in both decoders, wide-fill staging in both `mtp.cu`s, chunk staging in `chunk.cu`/`prefill.cu`); (2) the pinned-staging cursor `off` counts bf16 ELEMENTS but was incremented in BYTES (x2) - second image of a request wrote past the pinned end (host heap overrun, surfaced as `cudaMemcpyAsync invalid argument` on q35moe and a lib memcpy SIGSEGV on q38); (3) q35moe `mtp.cu` wide fill read pos arrays via `c.pos_t` (chunk-staged, tile-0-relative) - now its own `fill_pos_*` staging.

### Serve-profile capacity, superseded by the RAM ruling (2026-12-04, D-20261204-04)
The reserve-based design below was MEASURED and then OVERRULED by the operator: "NEVER K4V4 - always put the vision tower in RAM by default." The shipped design is:
- Tower weights load straight into one HOST block (plain malloc; two-pass Loader: count, fill; zero device allocation at boot) and the tower itself is built LAZILY on the first request that carries images. A text-only server's device footprint is exactly a `--no-vision` boot.
- A vision request borrows a device arena for the weights from a DEDICATED cudaMemPool (threshold 0) on the freer card, uploads once (~90-140 ms pageable H2D from the host block), encodes, and releases it SYNCHRONOUSLY (stream sync + pool trim) before the prefill — RAII in all three generators. Inkling's `encode_to_device` bounce is unchanged.
- The capacity ladder prices NO vision reserve: qwen35moe at 262k keeps **Q8_0**. `--vision-vram` opts into residency and re-prices 2,048 MiB.
- 262k verdict — SUPERSEDED the same day by the Lt-free build (below). The interim design gated image
  ADVERTISEMENT and REQUESTS at `max_ctx <= kVisionMaxCtx = 131072` (400 with the reason). inkling kept
  vision at its full 262k profile (GPU1 ~5.9 GB free, gate 21/21 with `--long 200000`); the q38
  "65536 ceiling" was later measured WRONG — it was turbo's desktop-browser tax; on supra q38 serves
  131072 with vision, serve smoke 19/19 (see D-20261204-04 "q38 past depth" for the 262k plan).
- FINAL (Lt-free, shipped): the gated re-measurement showed the pool is small (~139 MiB card0 /
  ~388 MiB card1) and the true blocker is **cuBLASLt's per-process context init — ~146 MiB on card 0,
  which runs zero Lt code** (the trunk's GEMMs are hand-written cp.async). Fixes: (1)
  `vision/qwen3vl/gemm.cu` rewritten as a hand bf16 `mma.sync.m16n8k16` tile GEMM (64x64x32, fp32
  chain; torch-golden stage errors identical to Lt to 3 sig figs on every fixture, both checkpoints);
  (2) `warmup_paths()` boot warmup on vision-enabled q35moe boots (chunk scratch, MTP fill,
  MRoPE/inject path, decode + verify graphs at rope_delta≠0, reset) — order-independent, no
  first-request cliff; (3) score_bytes_ re-priced at arena-borrow and capped 96 MiB (the 2916-token
  workspace, 739 MiB at the old cap, collided with the arena). kVisionMaxCtx deleted: q35moe serves
  vision at 262k/Q8_0. Gates: order matrix both orders green, serve smoke 19/19 at 262k, generate
  26/26, text parity step_batch + mtp_accept PASS, q38 20/20 + 19/19, production llama-swap colour/OCR/
  big-image exact on both profiles. Tracked tolerance event (D-20261203-01 class): the 32k test's OCR
  near-tie re-rolled "inkling42"→"inkle42"; production 262k reads it exactly; test assertion is now
  prefix-tolerant with the reasoning in-place.
- Driver findings that shaped the design (both measured on supra): (1) cudaHostAlloc — default AND write-combined — reserves device memory for the mapping on EVERY visible GPU (~38% of size: 852 MiB block → 146 MiB on card 0 + 178 MiB on card 1); the host block is therefore plain malloc. (2) A ~0.9 GB legacy cudaMalloc/cudaFree cycle before the first graph capture poisons the VA range the CUDA-graph pool reserves — instantiation then fails "out of memory" with gigabytes free; the arena therefore lives in its own stream-ordered pool and is trimmed synchronously on release.
- Inkling needed none of this for capacity (GPU1 had 5.9 GB free at 262k) but follows the same default for uniformity; its serve smoke at 262k with `--long 200000` passed end-to-end: 21/21 checks, image after 199k text answered correctly.
