// The shared Qwen3.5/3.6/3.8 vision tower (transformers Qwen3_5VisionModel /
// Qwen3_5MoeVisionModel): RGB pixels of one image (already smart-resized to multiples of 32) -> one
// out_hidden-wide BF16 embedding row per merged 32x32-pixel tile, in merge-block order. Both the
// qwen35moe (out_hidden 2048) and qwen38 (5120) packs link this library; out_hidden is read from the
// checkpoint (model.visual.merger.linear_fc2.weight shape).
//
// Residency (operator ruling 2026-12-04: the tower NEVER costs the language model's KV capacity):
//  - kHostRam (default): the 333 BF16 tensors (~0.9 GB) live in one pinned host block; a vision request
//    borrows VRAM - cudaMalloc + one pinned H2D upload (~40-60 ms at PCIe5 x8) + the per-image workspace -
//    and releases it at the request's end (release_arena()). Text-only requests never touch it.
//  - kDeviceVram: weights resident on `device()` from construction (--vision-vram); zero upload cost,
//    permanent capacity cost. Only where the profile has the room to spare.
// Matrix products take BF16 operands with FP32 accumulation (cuBLASLt tensor cores); the residual
// stream, LayerNorm, softmax and GELU are FP32, so the result is closer to FP32 arithmetic than
// transformers' BF16 model (same convention as arch/inkling's tower). Bitwise-equal either way: the
// uploaded bytes are the same.
//
// The host-visible output is Pinned host memory (encode_to_pinned): the packs copy the [N, out_hidden]
// rows to whichever device(s) run the language model — there is no P2P between the two GPUs.
#pragma once

#include "core/arena.h"
#include "vision/qwen3vl/gemm.h"
#include "vision/qwen3vl/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

namespace oblinfer::vision::qwen3vl {

struct Qwen3VlVisionLayer {
  const float *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr, *ln2_b = nullptr;  // [1152]
  const __nv_bfloat16* wqkv = nullptr;  // [3456, 1152]: q, k and v projections stacked
  const float* bqkv = nullptr;          // [3456]
  const __nv_bfloat16* wo = nullptr;    // [1152, 1152]
  const float* bo = nullptr;            // [1152]
  const __nv_bfloat16* fc1 = nullptr;   // [4304, 1152]
  const float* bfc1 = nullptr;          // [4304]
  const __nv_bfloat16* fc2 = nullptr;   // [1152, 4304]
  const float* bfc2 = nullptr;          // [1152]
};

struct Qwen3VlVisionWeights {
  std::vector<DeviceBuffer> storage;
  const __nv_bfloat16* patch_w = nullptr;  // [1152, 1536] (Conv3d as stored: C, T, P, P)
  const float* patch_b = nullptr;          // [1152]
  const __nv_bfloat16* pos = nullptr;      // [48 * 48, 1152]
  std::array<Qwen3VlVisionLayer, LAYERS> layers{};
  const float *mnorm_w = nullptr, *mnorm_b = nullptr;  // merger.norm, on 1152 before the concat
  const __nv_bfloat16* mfc1 = nullptr;     // [4608, 4608]
  const float* bmfc1 = nullptr;            // [4608]
  const __nv_bfloat16* mfc2 = nullptr;     // [out_hidden, 4608]
  const float* bmfc2 = nullptr;            // [out_hidden]
  const float* inv_freq = nullptr;         // [18]
  int out_hidden = 0;
  std::size_t bytes = 0;
};

// Reads model.visual.* from the checkpoint in model_dir; returns once the weights are on `device`.
Qwen3VlVisionWeights load_vision_weights(const std::filesystem::path& model_dir, cudaStream_t stream, int device);

// Where the tower's ~0.9 GB of weights live between vision requests (operator ruling 2026-12-04:
// the default NEVER costs the language model KV capacity — see the header).
enum class Residency { kHostRam, kDeviceVram };

class Encoder {
 public:
  // device < 0: the calling thread's current device. stream == nullptr: a private non-blocking stream
  // on `device` (owned). All buffers, the cuBLASLt handle and every kernel live on `device`.
  // kHostRam packs the tensors into one pinned host block at construction (the device copy is freed);
  // every encode() then borrows a device arena (one cudaMalloc + one pinned H2D upload) until
  // release_arena() hands it back. kDeviceVram keeps today's behaviour: resident from construction.
  explicit Encoder(const std::filesystem::path& model_dir, int device = -1, cudaStream_t stream = nullptr,
                   Residency residency = Residency::kHostRam);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  // Hands the borrowed device arena back (kHostRam); no-op when nothing is borrowed or in kDeviceVram.
  // Generators call it at the end of a vision request (RAII); encode() re-borrows on the next call.
  void release_arena();

  [[nodiscard]] Residency residency() const { return residency_; }
  [[nodiscard]] bool arena_borrowed() const { return arena_ != nullptr; }
  [[nodiscard]] int device() const { return device_; }
  [[nodiscard]] int out_hidden_size() const { return weights_.out_hidden; }
  [[nodiscard]] std::size_t weight_bytes() const { return weights_.bytes; }
  [[nodiscard]] static int padded_tokens(int tokens) { return (tokens + 15) / 16 * 16; }
  void set_score_bytes(std::size_t bytes) { score_bytes_ = bytes; }
  [[nodiscard]] std::size_t workspace_bytes(int height, int width) const;

  // Embeddings of the image rgb u8 [height, width, 3] (host): bf16 [padded_tokens(N), out_hidden] on
  // device(), N = (height / 32) * (width / 32) tiles in merge-block order. Returns once computed.
  DeviceBuffer encode(const std::uint8_t* rgb, int height, int width);

  // Same, then copied to pinned host memory owned by the encoder: returns [N, out_hidden] BF16 rows
  // (the padding rows are dropped) and sets *rows = N. The pointer stays valid until the next call.
  const __nv_bfloat16* encode_to_pinned(const std::uint8_t* rgb, int height, int width, int* rows);

  // Tests: stage -1 with the conv output f32 [tokens, 1152] (bias included, before pos_embed), i >= 0
  // after encoder layer i. h is a device pointer on device_, read before the next stage runs.
  std::function<void(int stage, const float* h, int tokens)> observer;

 private:
  // Visits every pointer field of the table through a mutable void* slot (the fields themselves are
  // const-typed; the walk copies out and back). Rebase (device -> pinned host) and shift (host <->
  // borrowed arena) share it, so the single table `weights_` is always the active one.
  static void walk_weights(Qwen3VlVisionWeights& w, const std::function<void(void*&)>& visit);

  int device_ = 0;
  cudaStream_t stream_;
  bool owns_stream_ = false;
  Residency residency_ = Residency::kHostRam;
  Qwen3VlVisionWeights weights_;       // the ACTIVE table: arena pointers while borrowed, host between
  void* host_base_ = nullptr;          // kHostRam: one pinned block holding every tensor, 256-aligned packing
  std::size_t host_bytes_ = 0;
  void* arena_ = nullptr;              // kHostRam: the borrowed device block (null between requests)
  cudaMemPool_t pool_ = nullptr;       // kHostRam: its own stream-ordered pool (see ensure_arena)
  void ensure_arena();
  std::unique_ptr<Bf16Gemm> gemm_;
  std::size_t score_bytes_ = std::size_t(256) << 20;
  void* pinned_ = nullptr;
  std::size_t pinned_bytes_ = 0;
};

}  // namespace oblinfer::vision::qwen3vl
