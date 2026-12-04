// The shared Qwen3.5/3.6/3.8 vision tower on the GPU (transformers Qwen3_5VisionModel /
// Qwen3_5MoeVisionModel): RGB pixels of one image (already smart-resized to multiples of 32) -> one
// out_hidden-wide BF16 embedding row per merged 32x32-pixel tile, in merge-block order. Both the
// qwen35moe (out_hidden 2048) and qwen38 (5120) packs link this library; out_hidden is read from the
// checkpoint (model.visual.merger.linear_fc2.weight shape).
//
// Weights (333 BF16 tensors, model.visual.*) stay resident on `device()` (chosen at construction,
// normally the GPU with more free VRAM); matrix products take BF16 operands with FP32 accumulation
// (cuBLASLt tensor cores); the residual stream, LayerNorm, softmax and GELU are FP32, so the result is
// closer to FP32 arithmetic than transformers' BF16 model (same convention as arch/inkling's tower).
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

class Encoder {
 public:
  // device < 0: the calling thread's current device. stream == nullptr: a private non-blocking stream
  // on `device` (owned). All buffers, the cuBLASLt handle and every kernel live on `device`.
  explicit Encoder(const std::filesystem::path& model_dir, int device = -1, cudaStream_t stream = nullptr);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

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
  int device_ = 0;
  cudaStream_t stream_;
  bool owns_stream_ = false;
  Qwen3VlVisionWeights weights_;
  std::unique_ptr<Bf16Gemm> gemm_;
  std::size_t score_bytes_ = std::size_t(256) << 20;
  void* pinned_ = nullptr;
  std::size_t pinned_bytes_ = 0;
};

}  // namespace oblinfer::vision::qwen3vl
