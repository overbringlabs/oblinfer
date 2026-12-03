#include "arch/qwen35moe/kernels/dflash/dflash_attn.h"

#include <cmath>
#include <cstddef>

namespace oblinfer::arch::qwen35moe::kernels {
namespace {

constexpr int kStoreThreads = 256;
constexpr int kAttnThreads = 128;
constexpr int kWarpsPerBlock = kAttnThreads / 32;
constexpr int kDimsPerLane = kDFlashMaxHeadDim / 32;  // four registers per lane

// Every lane needs the score, not just lane 0: each lane carries four dims of the value accumulator, so the
// reduction is a butterfly (shfl_xor) and leaves the full sum in all 32 lanes.
__device__ __forceinline__ float warp_sum_all(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

// One block per context row: K and V of row `row` land at position pos + row, wrapped through the ring. When the
// batch is longer than the ring, a later row of the same launch overwrites an earlier one; only the last
// cache_rows rows survive, so the rest return before touching the cache and two blocks never write one slot.
__global__ __launch_bounds__(kStoreThreads) void kv_store_rows_kernel(DFlashKvStoreArgs args) {
  const int row = blockIdx.x;
  if (row + args.cache_rows < args.rows) return;
  const int pos = args.pos + row;
  const int slot = pos % args.cache_rows;
  const float* src_k = args.k + std::size_t(row) * args.width;
  const float* src_v = args.v + std::size_t(row) * args.width;
  auto* dst_k = static_cast<__nv_bfloat16*>(args.k_cache) + std::size_t(slot) * args.width;
  auto* dst_v = static_cast<__nv_bfloat16*>(args.v_cache) + std::size_t(slot) * args.width;
  for (int i = threadIdx.x; i < args.width; i += kStoreThreads) {
    dst_k[i] = __float2bfloat16(src_k[i]);
    dst_v[i] = __float2bfloat16(src_v[i]);
  }
}

// One warp per (block row, query head). Each lane owns up to four dims of the head; a key costs one dot, one
// warp reduction and one online-softmax update, and the whole block's key rows are part of the same loop.
__global__ __launch_bounds__(kAttnThreads) void block_attention_kernel(DFlashAttnArgs args) {
  const int slot_index = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
  if (slot_index >= args.block * args.heads) return;
  const int query = slot_index / args.heads;
  const int head = slot_index % args.heads;
  const int lane = threadIdx.x & 31;
  const int dim = args.head_dim;
  const int per_lane = (dim + 31) / 32;
  const int d0 = lane * per_lane;
  const int kv_width = args.kv_heads * dim;
  const int group = args.heads / args.kv_heads;
  const int kvh = head / group;
  const float scale = rsqrtf(float(dim));

  const float* qrow = args.q + (std::size_t(query) * args.heads + head) * dim;
  float qreg[kDimsPerLane];
#pragma unroll
  for (int i = 0; i < kDimsPerLane; ++i) {
    const int d = d0 + i;
    qreg[i] = (i < per_lane && d < dim) ? qrow[d] : 0.0f;
  }

  const auto* k_cache = static_cast<const __nv_bfloat16*>(args.k_cache);
  const auto* v_cache = static_cast<const __nv_bfloat16*>(args.v_cache);
  const int keys = args.ctx_rows + args.block;
  const int ctx_base = args.block_start - args.ctx_rows;  // position of context key 0

  float m = -INFINITY;
  float l = 0.0f;
  float acc[kDimsPerLane];
#pragma unroll
  for (int i = 0; i < kDimsPerLane; ++i) acc[i] = 0.0f;

  for (int key = 0; key < keys; ++key) {
    if (!dflash_key_visible(query, key, args.ctx_rows, args.window)) continue;
    const bool cached = key < args.ctx_rows;

    const __nv_bfloat16* k_bf = nullptr;
    const __nv_bfloat16* v_bf = nullptr;
    const float* k_f = nullptr;
    const float* v_f = nullptr;
    if (cached) {
      const int slot = (ctx_base + key) % args.cache_rows;
      k_bf = k_cache + std::size_t(slot) * kv_width + std::size_t(kvh) * dim;
      v_bf = v_cache + std::size_t(slot) * kv_width + std::size_t(kvh) * dim;
    } else {
      const int row = key - args.ctx_rows;
      k_f = args.k_block + (std::size_t(row) * args.kv_heads + kvh) * dim;
      v_f = args.v_block + (std::size_t(row) * args.kv_heads + kvh) * dim;
    }

    float kreg[kDimsPerLane];
    float vreg[kDimsPerLane];
#pragma unroll
    for (int i = 0; i < kDimsPerLane; ++i) {
      const int d = d0 + i;
      if (i < per_lane && d < dim) {
        kreg[i] = cached ? __bfloat162float(k_bf[d]) : k_f[d];
        vreg[i] = cached ? __bfloat162float(v_bf[d]) : v_f[d];
      } else {
        kreg[i] = 0.0f;
        vreg[i] = 0.0f;
      }
    }

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kDimsPerLane; ++i) dot = fmaf(qreg[i], kreg[i], dot);
    const float score = warp_sum_all(dot) * scale;

    const float m_new = fmaxf(m, score);
    const float corr = expf(m - m_new);
    const float p = expf(score - m_new);
    l = l * corr + p;
    m = m_new;
#pragma unroll
    for (int i = 0; i < kDimsPerLane; ++i) acc[i] = fmaf(p, vreg[i], acc[i] * corr);
  }

  float* orow = args.out + (std::size_t(query) * args.heads + head) * dim;
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
  for (int i = 0; i < kDimsPerLane; ++i) {
    const int d = d0 + i;
    if (i < per_lane && d < dim) orow[d] = acc[i] * inv;
  }
}

}  // namespace

cudaError_t dflash_kv_store_rows(const DFlashKvStoreArgs& args, cudaStream_t stream) {
  if (!args.k_cache || !args.v_cache || !args.k || !args.v || args.cache_rows <= 0) return cudaErrorInvalidValue;
  if (args.rows <= 0 || args.width <= 0 || args.pos < 0) return cudaErrorInvalidValue;
  kv_store_rows_kernel<<<args.rows, kStoreThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

cudaError_t dflash_block_attention(const DFlashAttnArgs& args, cudaStream_t stream) {
  if (!args.q || !args.k_block || !args.v_block || !args.k_cache || !args.v_cache || !args.out) {
    return cudaErrorInvalidValue;
  }
  if (args.block <= 0 || args.block > kDFlashMaxBlock || args.heads <= 0 || args.kv_heads <= 0) {
    return cudaErrorInvalidValue;
  }
  if (args.heads % args.kv_heads != 0 || args.cache_rows <= 0 || args.block_start < args.ctx_rows) {
    return cudaErrorInvalidValue;
  }
  if (args.head_dim <= 0 || args.head_dim > kDFlashMaxHeadDim || (args.head_dim % 2) != 0) {
    return cudaErrorInvalidValue;
  }
  const int warps = args.block * args.heads;
  block_attention_kernel<<<(warps + kWarpsPerBlock - 1) / kWarpsPerBlock, kAttnThreads, 0, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace oblinfer::arch::qwen35moe::kernels
