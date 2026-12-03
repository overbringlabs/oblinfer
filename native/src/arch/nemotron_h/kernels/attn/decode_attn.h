// Nemotron-H full attention: 32 query heads, 2 KV heads, head_dim 128, full rotary (theta 10000), FP8 E4M3 KV
// cache with one F32 scale per K and V tensor. Positions are int64_t end to end; no int arithmetic wraps.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace oblinfer::arch::nemotron_h::kernels {

inline constexpr int NH_ATTN_HEADS = 32;
inline constexpr int NH_KV_HEADS = 2;
inline constexpr int NH_HEAD_DIM = 128;
inline constexpr float NH_ROPE_THETA = 10000.0f;

struct RopeNormArgs {
  float* q = nullptr;       // [heads, head_dim], normalised and rotated in place
  float* k = nullptr;       // [kv_heads, head_dim]
  const float* q_weight = nullptr;
  const float* k_weight = nullptr;
  int heads = NH_ATTN_HEADS;
  int kv_heads = NH_KV_HEADS;
  int head_dim = NH_HEAD_DIM;
  std::int64_t pos = 0;
  float eps = 1e-5f;
};

void rope_norm(const RopeNormArgs& args, cudaStream_t stream);

struct AttnArgs {
  const float* q = nullptr;    // [heads, head_dim], post rope_norm
  const float* k_new = nullptr;// [kv_heads, head_dim]
  const float* v_new = nullptr;// [kv_heads, head_dim]
  void* k_cache = nullptr;     // [cache_rows, kv_heads, head_dim] FP8 E4M3 (or FP32 when kv_fp8 is false)
  void* v_cache = nullptr;
  float k_scale = 1.0f;
  float v_scale = 1.0f;
  float* out = nullptr;        // [heads, head_dim]
  std::int64_t position = 0;
  std::int64_t pos_begin = 0;  // global position of cache row 0
  std::int64_t pos_count = 0;  // positions 0..position inclusive that are valid
  std::int64_t cache_rows = -1;// -1 means max_pos - pos_begin
  std::int64_t max_pos = 0;
  int heads = NH_ATTN_HEADS;
  int kv_heads = NH_KV_HEADS;
  int head_dim = NH_HEAD_DIM;
  bool kv_fp8 = true;
};

// Returns false without touching the cache when position >= max_pos or the cache band cannot hold the new row.
bool decode_attn(const AttnArgs& args, cudaStream_t stream);

}  // namespace oblinfer::arch::nemotron_h::kernels
