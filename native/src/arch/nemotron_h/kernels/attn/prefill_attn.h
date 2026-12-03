// Chunked prefill attention: stores n new K/V rows then runs causal attention for each query row against the
// cache. Same head, cache and scale contract as decode_attn.h.
#pragma once

#include "arch/nemotron_h/kernels/attn/decode_attn.h"

namespace oblinfer::arch::nemotron_h::kernels {

struct AttnPrefillArgs {
  const float* q = nullptr;      // [n, heads, head_dim]
  const float* k_new = nullptr;  // [n, kv_heads, head_dim]
  const float* v_new = nullptr;
  void* k_cache = nullptr;
  void* v_cache = nullptr;
  float k_scale = 1.0f;
  float v_scale = 1.0f;
  float* out = nullptr;          // [n, heads, head_dim]
  std::int64_t pos0 = 0;
  int n = 0;
  std::int64_t pos_begin = 0;
  std::int64_t cache_rows = -1;
  std::int64_t max_pos = 0;
  int heads = NH_ATTN_HEADS;
  int kv_heads = NH_KV_HEADS;
  int head_dim = NH_HEAD_DIM;
  bool kv_fp8 = true;
};

bool prefill_attn(const AttnPrefillArgs& args, cudaStream_t stream);

}  // namespace oblinfer::arch::nemotron_h::kernels
