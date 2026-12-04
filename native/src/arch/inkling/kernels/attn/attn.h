// Attention core of one layer visit for M = 1..8 consecutive decode tokens (the PyTorch extension's kernel ported
// to a raw-pointer launcher; contract in native/KERNELS.md, area `attn`): q/rel post-processing, key/value convs +
// state update, KV cache write, split-K attention with relative bias, sink and output gate, in one kernel
// (`ks` = 1 / auto-off: the shipped cluster path; forced KS > 1 on full layers runs the two-kernel flat-grid
// key-split: kernel A + reduce B, launched together by attn_decode).
// Launched with programmatic dependent launch (as the Python binding does); graph capturable. One launch (two at
// KS > 1) covers `head_count` KV heads of the 8 (a KV-head split runs one launch per device).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace oblinfer::kernels::attn {

struct DecodeArgs {
  const float* proj = nullptr;  // fp32 [M, R]: R = 8600 (sliding) or 8664 (full), SEG order
  int M = 1;                    // 1..8
  const float* q_scale = nullptr;   // fp32 [24, 128]
  const float* r_scale = nullptr;   // fp32 [24, 16]
  const float* rel_proj = nullptr;  // fp32 [16, 1024]
  const float* k_conv = nullptr;    // sliding: fp32 [1024, 4] (conv1d order); full: k_static [4, 1024] by lag
  const float* v_conv = nullptr;
  float* conv_k_state = nullptr;    // fp32 [3, 1024]
  float* conv_v_state = nullptr;
  void* k_cache = nullptr;          // [rows, 8, 128] bf16, or float8_e4m3fn (full layers only)
  void* v_cache = nullptr;
  bool cache_fp8 = false;
  std::int64_t cache_rows = 0;      // 1024 (sliding) or max_ctx (full), at most 2^30
  std::int64_t* kpos = nullptr;     // sliding: int64 [1024] slot positions (-1 = empty); full: unused
  const std::int64_t* pos = nullptr;  // int64 device, pos[0] = position of the first token
  int window = 0;                   // 1024 (sliding ring) or 0 (full layer, linear cache)
  bool log_scaling = false;         // full layers: q, rel *= tau(p)
  void* workspace = nullptr;        // workspace_bytes(M) bytes, zeroed once at allocation
  std::size_t workspace_size = 0;
  __nv_bfloat16* out = nullptr;     // bf16 [M, out_stride / D * D] rows, head-major from out_head0
  // KV-head split (--kv-split): this launch covers KV heads [head_begin, head_begin + head_count) of the 8;
  // the cache/conv-state rows hold `cache_heads` heads (its own shard) and `out` starts at query head
  // out_head0 with `out_stride` elements per row. The defaults are the one-device launch over all 8 heads.
  int head_begin = 0;
  int head_count = 8;
  int cache_heads = 8;   // heads per cache row and conv-state row on this device
  int out_head0 = 0;     // first query head written to `out` (3 per KV head, from head_begin)
  int out_stride = 3072; // elements between `out` rows
  // Full-attention key-split arm (WS-T1): 0 = auto (OBLINFER_ATTN_KS clamped to the device's single-wave
  // ceiling), 1 = shipped cluster path, 2 / 4 = force the two-kernel flat grid (FULL layers only; the
  // auto path ignores the force for sliding layers). Forcing tests arms past the ceiling — multi-wave
  // launches are legal, just less bandwidth-efficient.
  int ks = 0;
};

// Bytes of workspace attn_decode needs for up to max_m tokens: a counter (zero the workspace once; the
// kernel resets the counter itself) and the split partials, sized for the widest cluster (CS = 16) and
// the KS = 4 key-split ceiling so the size is device and env independent. One workspace serves every
// layer of a stream-ordered decode step.
std::size_t workspace_bytes(int max_m);

// How many of the kernel's per-head clusters (8 per call) fit on the GPU at once.
int max_active_clusters(int M, int window);

void attn_decode(const DecodeArgs& a, cudaStream_t stream);

}  // namespace oblinfer::kernels::attn
