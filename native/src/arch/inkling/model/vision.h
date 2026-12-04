// Inkling-2's vision tower on the GPU (transformers Inkling2VisionModel): RGB pixels of one image -> one
// 2304-wide embedding row per image token, the rows that replace the embeddings of the image's placeholder
// tokens in the language model's input.
//
// The tower's weights (model.visual.*, 636 MB of BF16 in the checkpoint) stay resident. Matrix products
// take BF16 operands with FP32 accumulation (cuBLASLt, tensor cores); the residual stream, LayerNorm,
// softmax and GELU are FP32, so the result is closer to FP32 arithmetic than transformers' BF16 model.
// Attention is one GEMM pair per head over chunks of queries, the scores of a chunk held in FP32.
#pragma once

#include "core/arena.h"
#include "kernels/prefill/prefill.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

namespace oblinfer::model {

inline constexpr int VISION_LAYERS = 23;
inline constexpr int VISION_OUT = 2304;  // the language model's hidden size

struct VisionLayer {
  const float *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr, *ln2_b = nullptr;  // [1024]
  const float *ls1 = nullptr, *ls2 = nullptr;                                          // layer scale [1024]
  const __nv_bfloat16* wqkv = nullptr;  // [3072, 1024]: q, k and v projections stacked
  const float* bqkv = nullptr;          // [3072]
  const __nv_bfloat16* wo = nullptr;    // [1024, 1024]
  const float* bo = nullptr;
  const __nv_bfloat16* fc = nullptr;    // [4096, 1024]
  const float* bfc = nullptr;           // [4096]
  const __nv_bfloat16* proj = nullptr;  // [1024, 4096]
  const float* bproj = nullptr;
};

struct VisionWeights {
  std::vector<DeviceBuffer> storage;
  const __nv_bfloat16* patch_w = nullptr;   // [1024, 1200]
  const float* pos = nullptr;               // [32 * 32, 1024]
  const float* cls = nullptr;               // [1024]: class embedding + class position embedding
  const float *ln_pre_w = nullptr, *ln_pre_b = nullptr;
  std::array<VisionLayer, VISION_LAYERS> layers{};
  const __nv_bfloat16* proj_in = nullptr;   // [4096, 4096]
  const __nv_bfloat16* proj_out = nullptr;  // [2304, 4096]
  const float* inv_freq = nullptr;          // [16] rotary frequencies
  std::size_t bytes = 0;                    // device memory held
};

// Reads model.visual.* from the checkpoint in model_dir; returns once the weights are on the device.
// `device` < 0: the calling thread's current device; every allocation runs bound to it.
VisionWeights load_vision_weights(const std::filesystem::path& model_dir, cudaStream_t stream, int device = -1);

class VisionEncoder {
 public:
  // device < 0: the calling thread's current device (weights, workspaces and kernels all live there).
  // stream == nullptr: a private non-blocking stream on `device` (owned, so the tower is self-contained
  // when it lives on the second GPU, away from the runtime's primary stream).
  VisionEncoder(const std::filesystem::path& model_dir, cudaStream_t stream, int device = -1);
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  // Embeddings of the image rgb u8 [height, width, 3] (host): bf16 [padded_tokens(N), 2304] on the device,
  // rows [0, N) for its N = ceil(height / 40) * ceil(width / 40) tokens in raster order (the rest is
  // padding). Returns once they are computed. Working memory (workspace_bytes) is held only during the call.
  DeviceBuffer encode(const std::uint8_t* rgb, int height, int width);

  // Same, but the returned buffer lives on `dst_device`: when that is the tower's own device this is
  // `encode`; otherwise the (small, <= a few MB) rows cross over a pinned host bounce (there is no P2P
  // between the pair). Returns with the rows on dst_device and the bounce reusable.
  DeviceBuffer encode_to_device(const std::uint8_t* rgb, int height, int width, int dst_device,
                                cudaStream_t dst_stream);

  [[nodiscard]] int device() const { return device_; }
  [[nodiscard]] static int padded_tokens(int tokens) { return (tokens + 15) / 16 * 16; }
  [[nodiscard]] std::size_t workspace_bytes(int height, int width) const;
  [[nodiscard]] std::size_t weight_bytes() const { return weights_.bytes; }

  // Device memory for the attention scores and probabilities of one chunk of queries (default 256 MiB):
  // the queries per GEMM are what fits, at least 64.
  void set_score_bytes(std::size_t bytes) { score_bytes_ = bytes; }

  // Tests: called with -1 after the embeddings (before ln_pre) and with i after encoder layer i; h is the
  // residual stream f32 [tokens, 1024] on the device, complete once the stream is synchronised.
  std::function<void(int stage, const float* h, int tokens)> observer;

 private:
  int device_ = 0;
  cudaStream_t stream_;
  bool owns_stream_ = false;
  VisionWeights weights_;  // filled in the constructor, once device_ is bound
  // The cuBLASLt handle belongs to the device current at construction: created in the body under BindDevice.
  std::unique_ptr<kernels::prefill::Gemm> gemm_;
  std::size_t score_bytes_ = std::size_t(256) << 20;
  void* bounce_ = nullptr;       // pinned host staging for encode_to_device (cross-device only)
  std::size_t bounce_bytes_ = 0;
};

}  // namespace oblinfer::model
