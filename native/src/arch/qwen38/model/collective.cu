#include "arch/qwen38/model/collective.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace oblinfer::arch::qwen38 {
namespace {

constexpr int kRingThreads = 1024;

// One block per 12288 floats: a block is the unit that pays the system fence and the flag poll (both PCIe
// round trips), so the block count is the cost, not the byte count. The widest block this pack rounds is
// the summed gate/up pair, 2 * INTERMEDIATE = 34816 floats (139 KB) in three blocks.
int ring_blocks(int n) {
  if (n >= 131072) {
    const int blocks = (n + 16383) / 16384;
    return std::max(8, std::min(32, blocks));
  }
  const int blocks = (n + 12288 - 1) / 12288;
  return std::max(1, std::min(8, blocks));
}

// Producer stores: write-through, so by the fence in publish they are in system memory.
__device__ __forceinline__ void store_host(float* dst, const float* src, int n) {
  const int stride = gridDim.x * blockDim.x * 4;
  const int vec = n & ~3;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < vec; i += stride) {
    __stwt(reinterpret_cast<float4*>(dst + i), *reinterpret_cast<const float4*>(src + i));
  }
  const int tail = gridDim.x * blockDim.x;
  for (int i = vec + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += tail) __stwt(dst + i, src[i]);
}

// Consumer add: the peer's block is system memory written by the other card, so the read bypasses the
// cache.
__device__ __forceinline__ void add_peer(const float* peer, float* acc, int n) {
  const int stride = gridDim.x * blockDim.x * 4;
  const int vec = n & ~3;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < vec; i += stride) {
    const float4 a = *reinterpret_cast<const float4*>(acc + i);
    const float4 b = __ldcv(reinterpret_cast<const float4*>(peer + i));
    *reinterpret_cast<float4*>(acc + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  }
  const int tail = gridDim.x * blockDim.x;
  for (int i = vec + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += tail) acc[i] += __ldcv(peer + i);
}

// Producer, before the first store: wait until the peer has read the slot's previous content. Every block
// calls it; it contains a __syncthreads.
__device__ __forceinline__ void acquire(const ExchangeSlot& s) {
  if (threadIdx.x == 0) {
    const unsigned int have = *s.posted;
    while (*s.taken != have) __nanosleep(64);
  }
  __syncthreads();
  __threadfence_system();
}

// Producer, after the block's last store: count the block; the last one publishes the fill.
__device__ __forceinline__ void publish(const ExchangeSlot& s) {
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int done = atomicAdd(s.arrived_pub, 1u) + 1u;
    if (done == gridDim.x) {
      *s.arrived_pub = 0u;
      __threadfence_system();
      *s.posted = *s.posted + 1u;
    }
  }
}

// Consumer, before the first read: wait until a fill is waiting in the peer's slot.
__device__ __forceinline__ void wait_peer(const ExchangeSlot& s) {
  if (threadIdx.x == 0) {
    const unsigned int have = *s.peer_taken;
    while (*s.peer_posted == have) __nanosleep(64);
  }
  __syncthreads();
  __threadfence_system();
}

// Consumer, after the block's last read: the peer may overwrite the slot.
__device__ __forceinline__ void release_peer(const ExchangeSlot& s) {
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int done = atomicAdd(s.arrived_rel, 1u) + 1u;
    if (done == gridDim.x) {
      *s.arrived_rel = 0u;
      __threadfence_system();
      *s.peer_taken = *s.peer_posted;
    }
  }
}

// Both halves of a round in one launch: publish, wait for the peer, add.
__global__ __launch_bounds__(kRingThreads) void exchange_sum_kernel(ExchangeSlot slot,
                                                                    const float* __restrict__ partial,
                                                                    float* __restrict__ acc, int n) {
  acquire(slot);
  store_host(slot.own, partial, n);
  publish(slot);
  wait_peer(slot);
  add_peer(slot.peer, acc, n);
  release_peer(slot);
}

// Half-width bf16 wire allreduce: packs 8 floats -> uint4 (16 B of bf16) write-through to mapped host memory,
// waits for peer, loads uint4 cache-bypassing, unpacks to fp32 and accumulates into `acc`.
__global__ __launch_bounds__(kRingThreads) void exchange_sum_bf16_kernel(ExchangeSlot slot,
                                                                         const float* __restrict__ partial,
                                                                         float* __restrict__ acc, int n) {
  acquire(slot);
  auto* const own_bf = reinterpret_cast<__nv_bfloat16*>(slot.own);
  const auto* const peer_bf = reinterpret_cast<const __nv_bfloat16*>(slot.peer);
  const int stride8 = gridDim.x * blockDim.x * 8;
  const int vec8 = n & ~7;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8; i < vec8; i += stride8) {
    const float4 a = *reinterpret_cast<const float4*>(partial + i);
    const float4 b = *reinterpret_cast<const float4*>(partial + i + 4);
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y);
    const __nv_bfloat162 h1 = __floats2bfloat162_rn(a.z, a.w);
    const __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y);
    const __nv_bfloat162 h3 = __floats2bfloat162_rn(b.z, b.w);
    const uint4 pkt = make_uint4(*reinterpret_cast<const unsigned int*>(&h0),
                                 *reinterpret_cast<const unsigned int*>(&h1),
                                 *reinterpret_cast<const unsigned int*>(&h2),
                                 *reinterpret_cast<const unsigned int*>(&h3));
    __stwt(reinterpret_cast<uint4*>(own_bf + i), pkt);
  }
  for (int i = vec8 + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const unsigned short bits = __bfloat16_as_ushort(__float2bfloat16(partial[i]));
    __stwt(reinterpret_cast<unsigned short*>(own_bf + i), bits);
  }
  publish(slot);
  wait_peer(slot);
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8; i < vec8; i += stride8) {
    const uint4 pkt = __ldcv(reinterpret_cast<const uint4*>(peer_bf + i));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pkt.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pkt.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pkt.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pkt.w));
    const float4 a = *reinterpret_cast<const float4*>(acc + i);
    const float4 b = *reinterpret_cast<const float4*>(acc + i + 4);
    *reinterpret_cast<float4*>(acc + i) = make_float4(a.x + f0.x, a.y + f0.y, a.z + f1.x, a.w + f1.y);
    *reinterpret_cast<float4*>(acc + i + 4) = make_float4(b.x + f2.x, b.y + f2.y, b.z + f3.x, b.w + f3.y);
  }
  for (int i = vec8 + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const unsigned short bits = __ldcv(reinterpret_cast<const unsigned short*>(peer_bf + i));
    acc[i] += __bfloat162float(__ushort_as_bfloat16(bits));
  }
  release_peer(slot);
}

// Fused decode allreduce + residual add + RMSNorm for HIDDEN=5120: 640 threads (20 warps), 2 float4/thread.
constexpr int kNormRingThreads = 640;
__global__ __launch_bounds__(kNormRingThreads) void exchange_sum_add_rmsnorm_kernel(
    ExchangeSlot slot, const float* __restrict__ partial, float* __restrict__ x, const float* __restrict__ norm_w,
    float* __restrict__ norm_out, float eps) {
  const int tid = threadIdx.x;
  const int idx0 = tid * 4;
  const int idx1 = idx0 + 2560;
  const float4 p0 = *reinterpret_cast<const float4*>(partial + idx0);
  const float4 p1 = *reinterpret_cast<const float4*>(partial + idx1);
  acquire(slot);
  __stwt(reinterpret_cast<float4*>(slot.own + idx0), p0);
  __stwt(reinterpret_cast<float4*>(slot.own + idx1), p1);
  publish(slot);
  wait_peer(slot);
  const float4 q0 = __ldcv(reinterpret_cast<const float4*>(slot.peer + idx0));
  const float4 q1 = __ldcv(reinterpret_cast<const float4*>(slot.peer + idx1));
  const float4 x0 = *reinterpret_cast<const float4*>(x + idx0);
  const float4 x1 = *reinterpret_cast<const float4*>(x + idx1);
  const float4 v0 = make_float4(x0.x + (p0.x + q0.x), x0.y + (p0.y + q0.y), x0.z + (p0.z + q0.z), x0.w + (p0.w + q0.w));
  const float4 v1 = make_float4(x1.x + (p1.x + q1.x), x1.y + (p1.y + q1.y), x1.z + (p1.z + q1.z), x1.w + (p1.w + q1.w));
  *reinterpret_cast<float4*>(x + idx0) = v0;
  *reinterpret_cast<float4*>(x + idx1) = v1;

  float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
             v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
  __shared__ float warp_sums[kNormRingThreads / 32];
  __shared__ float inv;
  if ((tid & 31) == 0) warp_sums[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float sum = tid < (kNormRingThreads / 32) ? warp_sums[tid] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (tid == 0) inv = rsqrtf(sum / 5120.0f + eps);
  }
  __syncthreads();
  const float s = inv;
  const float4 w0 = *reinterpret_cast<const float4*>(norm_w + idx0);
  const float4 w1 = *reinterpret_cast<const float4*>(norm_w + idx1);
  *reinterpret_cast<float4*>(norm_out + idx0) = make_float4(v0.x * s * w0.x, v0.y * s * w0.y, v0.z * s * w0.z, v0.w * s * w0.w);
  *reinterpret_cast<float4*>(norm_out + idx1) = make_float4(v1.x * s * w1.x, v1.y * s * w1.y, v1.z * s * w1.z, v1.w * s * w1.w);
  release_peer(slot);
}

// Batched fused allreduce + residual add + RMSNorm over n_rows of 5120 floats (1..8 verify rows).
__global__ __launch_bounds__(kNormRingThreads) void exchange_sum_add_rmsnorm_rows_kernel(
    ExchangeSlot slot, const float* __restrict__ partial, float* __restrict__ x, const float* __restrict__ norm_w,
    float* __restrict__ norm_out, int n_rows, float eps) {
  const int tid = threadIdx.x;
  const int idx0 = tid * 4;
  const int idx1 = idx0 + 2560;
  acquire(slot);
  for (int t = 0; t < n_rows; ++t) {
    const std::size_t base = std::size_t(t) * 5120;
    __stwt(reinterpret_cast<float4*>(slot.own + base + idx0), *reinterpret_cast<const float4*>(partial + base + idx0));
    __stwt(reinterpret_cast<float4*>(slot.own + base + idx1), *reinterpret_cast<const float4*>(partial + base + idx1));
  }
  publish(slot);
  wait_peer(slot);
  const float4 w0 = *reinterpret_cast<const float4*>(norm_w + idx0);
  const float4 w1 = *reinterpret_cast<const float4*>(norm_w + idx1);
  __shared__ float warp_sums[kNormRingThreads / 32];
  __shared__ float inv;
  for (int t = 0; t < n_rows; ++t) {
    const std::size_t base = std::size_t(t) * 5120;
    const float4 p0 = *reinterpret_cast<const float4*>(partial + base + idx0);
    const float4 p1 = *reinterpret_cast<const float4*>(partial + base + idx1);
    const float4 q0 = __ldcv(reinterpret_cast<const float4*>(slot.peer + base + idx0));
    const float4 q1 = __ldcv(reinterpret_cast<const float4*>(slot.peer + base + idx1));
    const float4 x0 = *reinterpret_cast<const float4*>(x + base + idx0);
    const float4 x1 = *reinterpret_cast<const float4*>(x + base + idx1);
    const float4 v0 = make_float4(x0.x + (p0.x + q0.x), x0.y + (p0.y + q0.y), x0.z + (p0.z + q0.z), x0.w + (p0.w + q0.w));
    const float4 v1 = make_float4(x1.x + (p1.x + q1.x), x1.y + (p1.y + q1.y), x1.z + (p1.z + q1.z), x1.w + (p1.w + q1.w));
    *reinterpret_cast<float4*>(x + base + idx0) = v0;
    *reinterpret_cast<float4*>(x + base + idx1) = v1;
    float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +
               v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
      float sum = tid < (kNormRingThreads / 32) ? warp_sums[tid] : 0.0f;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
      if (tid == 0) inv = rsqrtf(sum / 5120.0f + eps);
    }
    __syncthreads();
    const float s = inv;
    *reinterpret_cast<float4*>(norm_out + base + idx0) = make_float4(v0.x * s * w0.x, v0.y * s * w0.y, v0.z * s * w0.z, v0.w * s * w0.w);
    *reinterpret_cast<float4*>(norm_out + base + idx1) = make_float4(v1.x * s * w1.x, v1.y * s * w1.y, v1.z * s * w1.z, v1.w * s * w1.w);
    __syncthreads();
  }
  release_peer(slot);
}
__global__ __launch_bounds__(256) void f32_to_bf16_kernel(const float* __restrict__ src,
                                                          __nv_bfloat16* __restrict__ dst, int n) {
  const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (i + 3 < n) {
    const float4 v = *reinterpret_cast<const float4*>(src + i);
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(dst + i) =
        make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
    return;
  }
  for (int j = i; j < n; ++j) dst[j] = __float2bfloat16(src[j]);
}

__global__ __launch_bounds__(256) void add_bf16_to_f32_kernel(float* __restrict__ acc,
                                                              const __nv_bfloat16* __restrict__ peer, int n) {
  const int i = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (i + 3 < n) {
    const uint2 p = *reinterpret_cast<const uint2*>(peer + i);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
    const float4 a = *reinterpret_cast<const float4*>(acc + i);
    *reinterpret_cast<float4*>(acc + i) = make_float4(a.x + f0.x, a.y + f0.y, a.z + f1.x, a.w + f1.y);
    return;
  }
  for (int j = i; j < n; ++j) acc[j] += __bfloat162float(peer[j]);
}


unsigned int* flags_at(unsigned int* flags, int direction, int slot, int slots, int kind) {
  return flags + (std::size_t(direction) * std::size_t(slots) + std::size_t(slot)) * 2 + kind;
}

bool fail(std::string* error, const std::string& what) {
  if (error) *error = what;
  return false;
}

}  // namespace

ExchangeRing::~ExchangeRing() { release(); }

bool ExchangeRing::init(int device0, int device1, int cols, int slots, std::string* error) {
  release();
  if (cols < 4 || cols % 4 != 0) return fail(error, "ring: cols must be a positive multiple of four");
  if (slots < 1 || slots > kMaxSlots) return fail(error, "ring: bad slot count");
  int current = 0;
  if (cudaGetDevice(&current) != cudaSuccess) return fail(error, "ring: no current device");

  device_[0] = device0;
  device_[1] = device1;
  cols_ = cols;
  slots_ = slots;

  const std::size_t bytes = std::size_t(slots) * std::size_t(cols) * sizeof(float);
  for (int d = 0; d < 2; ++d) {
    // One mapped buffer per direction, ported so both contexts see the same address.
    if (cudaHostAlloc(reinterpret_cast<void**>(&slot_host_[d]), bytes,
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
      release();
      if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
      return fail(error, "ring: mapped staging allocation failed");
    }
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&slot_dev_[d]), slot_host_[d], 0) != cudaSuccess) {
      release();
      if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
      return fail(error, "ring: mapped staging has no device alias");
    }
    std::memset(slot_host_[d], 0, bytes);
    if (cudaSetDevice(device_[d]) != cudaSuccess) {
      release();
      if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
      return fail(error, "ring: cannot select device " + std::to_string(device_[d]));
    }
    if (cudaMalloc(reinterpret_cast<void**>(&arrived_[d]), std::size_t(slots) * 2 * sizeof(unsigned int)) !=
        cudaSuccess) {
      release();
      if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
      return fail(error, "ring: device " + std::to_string(device_[d]) + " counter allocation failed");
    }
    if (cudaMemset(arrived_[d], 0, std::size_t(slots) * 2 * sizeof(unsigned int)) != cudaSuccess) {
      release();
      if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
      return fail(error, "ring: counter reset failed");
    }
  }
  const std::size_t flag_bytes = std::size_t(2) * std::size_t(slots) * 2 * sizeof(unsigned int);
  if (cudaHostAlloc(reinterpret_cast<void**>(&flags_host_), flag_bytes,
                    cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
    release();
    if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
    return fail(error, "ring: mapped flag allocation failed");
  }
  if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&flags_dev_), flags_host_, 0) != cudaSuccess) {
    release();
    if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
    return fail(error, "ring: mapped flags have no device alias");
  }
  std::memset(flags_host_, 0, flag_bytes);
  if (cudaSetDevice(current) != cudaSuccess) {
    release();
    return fail(error, "ring: cannot restore the current device");
  }
  return true;
}

void ExchangeRing::release() {
  int current = -1;
  const bool have_current = cudaGetDevice(&current) == cudaSuccess;
  for (int d = 0; d < 2; ++d) {
    if (device_[d] >= 0) cudaSetDevice(device_[d]);
    if (dma_own_[d]) { cudaFree(dma_own_[d]); dma_own_[d] = nullptr; }
    if (dma_peer_[d]) { cudaFree(dma_peer_[d]); dma_peer_[d] = nullptr; }
    if (dma_ev_ready_) {
      for (int c = 0; c < kDmaChunks; ++c) {
        if (dma_ev_[d][c]) { cudaEventDestroy(dma_ev_[d][c]); dma_ev_[d][c] = nullptr; }
      }
    }
    if (arrived_[d]) {
      cudaFree(arrived_[d]);
      arrived_[d] = nullptr;
    }
    if (slot_host_[d]) {
      cudaFreeHost(slot_host_[d]);
      slot_host_[d] = nullptr;
    }
    slot_dev_[d] = nullptr;
    device_[d] = -1;
  }
  dma_cap_ = 0;
  dma_ev_ready_ = false;
  if (flags_host_) {
    cudaFreeHost(flags_host_);
    flags_host_ = nullptr;
  }
  flags_dev_ = nullptr;
  cols_ = 0;
  slots_ = 0;
  if (have_current && current >= 0) cudaSetDevice(current);
}

ExchangeSlot ExchangeRing::view(int card, int slot) const noexcept {
  ExchangeSlot view;
  if (!ready() || card < 0 || card > 1 || slot < 0 || slot >= slots_) return view;
  const int peer = 1 - card;
  const std::size_t offset = std::size_t(slot) * std::size_t(cols_);
  view.own = slot_dev_[card] + offset;
  view.peer = slot_dev_[peer] + offset;
  view.posted = flags_at(flags_dev_, card, slot, slots_, 0);
  view.taken = flags_at(flags_dev_, card, slot, slots_, 1);
  view.peer_posted = flags_at(flags_dev_, peer, slot, slots_, 0);
  view.peer_taken = flags_at(flags_dev_, peer, slot, slots_, 1);
  view.arrived_pub = arrived_[card] + slot * 2;
  view.arrived_rel = arrived_[card] + slot * 2 + 1;
  return view;
}

cudaError_t ExchangeRing::check_target(int card, int slot) const {
  if (!ready()) return cudaErrorInvalidValue;
  if (card < 0 || card > 1) return cudaErrorInvalidDevice;
  if (slot < 0 || slot >= slots_) return cudaErrorInvalidValue;
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess) return cudaGetLastError();
  if (current != device_[card]) return cudaErrorInvalidDevice;
  return cudaSuccess;
}

void ExchangeRing::flags_snapshot(unsigned int* out) const {
  if (flags_host_ == nullptr) {
    std::memset(out, 0, std::size_t(2) * std::size_t(slots_) * 2 * sizeof(unsigned int));
    return;
  }
  std::memcpy(out, flags_host_, std::size_t(2) * std::size_t(slots_) * 2 * sizeof(unsigned int));
}

cudaError_t ExchangeRing::post_sum(int card, int slot, const float* partial, float* acc, int n,
                                   cudaStream_t stream) {
  if (!partial || !acc) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  if (n < 1 || n > cols_) return cudaErrorInvalidValue;
  exchange_sum_kernel<<<ring_blocks(n), kRingThreads, 0, stream>>>(view(card, slot), partial, acc, n);
  return cudaGetLastError();
}

cudaError_t ExchangeRing::post_sum_bf16(int card, int slot, const float* partial, float* acc, int n,
                                        cudaStream_t stream) {
  if (!partial || !acc) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  if (n < 1 || n > cols_) return cudaErrorInvalidValue;
  exchange_sum_bf16_kernel<<<ring_blocks(n), kRingThreads, 0, stream>>>(view(card, slot), partial, acc, n);
  return cudaGetLastError();
}

cudaError_t ExchangeRing::post_sum_add_rmsnorm(int card, int slot, const float* partial, float* x,
                                               const float* norm_w, float* norm_out, int n, float eps,
                                               cudaStream_t stream) {
  if (!partial || !x || !norm_w || !norm_out || n != 5120) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  if (n > cols_) return cudaErrorInvalidValue;
  exchange_sum_add_rmsnorm_kernel<<<1, kNormRingThreads, 0, stream>>>(view(card, slot), partial, x, norm_w, norm_out,
                                                                      eps);
  return cudaGetLastError();
}

cudaError_t ExchangeRing::post_sum_add_rmsnorm_rows(int card, int slot, const float* partial, float* x,
                                                    const float* norm_w, float* norm_out, int n_rows, float eps,
                                                    cudaStream_t stream) {
  if (!partial || !x || !norm_w || !norm_out || n_rows < 1 || n_rows * 5120 > cols_) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  exchange_sum_add_rmsnorm_rows_kernel<<<1, kNormRingThreads, 0, stream>>>(view(card, slot), partial, x, norm_w,
                                                                           norm_out, n_rows, eps);
  return cudaGetLastError();
}

cudaError_t ExchangeRing::post_sum_bf16_dma(float* block0, float* block1, int n, cudaStream_t s0, cudaStream_t s1) {
  if (!ready() || !block0 || !block1 || n < 1 || n > cols_) return cudaErrorInvalidValue;
  int saved_dev = device_[0];
  cudaGetDevice(&saved_dev);
  if (dma_cap_ < n) {
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(device_[d]);
      if (dma_own_[d]) { cudaFree(dma_own_[d]); dma_own_[d] = nullptr; }
      if (dma_peer_[d]) { cudaFree(dma_peer_[d]); dma_peer_[d] = nullptr; }
      const std::size_t bytes = std::size_t(cols_) * sizeof(__nv_bfloat16);
      cudaError_t e1 = cudaMalloc(&dma_own_[d], bytes);
      cudaError_t e2 = cudaMalloc(&dma_peer_[d], bytes);
      if (e1 != cudaSuccess || e2 != cudaSuccess) {
        cudaSetDevice(saved_dev);
        return e1 != cudaSuccess ? e1 : e2;
      }
    }
    dma_cap_ = cols_;
  }
  if (!dma_ev_ready_) {
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(device_[d]);
      for (int c = 0; c < kDmaChunks; ++c) {
        cudaError_t e = cudaEventCreateWithFlags(&dma_ev_[d][c], cudaEventDisableTiming);
        if (e != cudaSuccess) { cudaSetDevice(saved_dev); return e; }
      }
    }
    dma_ev_ready_ = true;
  }
  float* blocks[2] = {block0, block1};
  cudaStream_t streams[2] = {s0, s1};
  __nv_bfloat16* hosts[2] = {reinterpret_cast<__nv_bfloat16*>(slot_host_[0]),
                             reinterpret_cast<__nv_bfloat16*>(slot_host_[1])};
  const int per = ((n + kDmaChunks - 1) / kDmaChunks + 3) & ~3;
  for (int c = 0; c < kDmaChunks; ++c) {
    const int off = c * per;
    const int cnt = std::min(per, n - off);
    if (cnt <= 0) break;
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(device_[d]);
      auto* own_bf = static_cast<__nv_bfloat16*>(dma_own_[d]) + off;
      f32_to_bf16_kernel<<<((cnt + 3) / 4 + 255) / 256, 256, 0, streams[d]>>>(blocks[d] + off, own_bf, cnt);
      cudaError_t e = cudaMemcpyAsync(hosts[d] + off, own_bf, std::size_t(cnt) * sizeof(__nv_bfloat16),
                                      cudaMemcpyDeviceToHost, streams[d]);
      if (e != cudaSuccess) { cudaSetDevice(saved_dev); return e; }
      e = cudaEventRecord(dma_ev_[d][c], streams[d]);
      if (e != cudaSuccess) { cudaSetDevice(saved_dev); return e; }
    }
  }
  for (int c = 0; c < kDmaChunks; ++c) {
    const int off = c * per;
    const int cnt = std::min(per, n - off);
    if (cnt <= 0) break;
    for (int d = 0; d < 2; ++d) {
      const int peer = 1 - d;
      cudaSetDevice(device_[d]);
      cudaError_t e = cudaStreamWaitEvent(streams[d], dma_ev_[peer][c], 0);
      if (e != cudaSuccess) { cudaSetDevice(saved_dev); return e; }
      auto* peer_bf = static_cast<__nv_bfloat16*>(dma_peer_[d]) + off;
      e = cudaMemcpyAsync(peer_bf, hosts[peer] + off, std::size_t(cnt) * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice, streams[d]);
      if (e != cudaSuccess) { cudaSetDevice(saved_dev); return e; }
      add_bf16_to_f32_kernel<<<((cnt + 3) / 4 + 255) / 256, 256, 0, streams[d]>>>(blocks[d] + off, peer_bf, cnt);
    }
  }
  for (int d = 0; d < 2; ++d) {
    cudaSetDevice(device_[d]);
    cudaEventRecord(dma_ev_[d][0], streams[d]);
  }
  for (int d = 0; d < 2; ++d) {
    cudaSetDevice(device_[d]);
    cudaStreamWaitEvent(streams[d], dma_ev_[1 - d][0], 0);
  }
  cudaSetDevice(saved_dev);
  return cudaGetLastError();
}

}  // namespace oblinfer::arch::qwen38
