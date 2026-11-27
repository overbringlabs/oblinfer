#include "arch/qwen38/model/collective.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace ingine::arch::qwen38 {
namespace {

constexpr int kRingThreads = 1024;

// One block per 12288 floats: a block is the unit that pays the system fence and the flag poll (both PCIe
// round trips), so the block count is the cost, not the byte count. The widest block this pack rounds is
// the summed gate/up pair, 2 * INTERMEDIATE = 34816 floats (139 KB) in three blocks.
int ring_blocks(int n) {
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
    const unsigned int done = atomicAdd(s.arrived, 1u) + 1u;
    if (done == gridDim.x) {
      *s.arrived = 0u;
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
    const unsigned int done = atomicAdd(s.arrived, 1u) + 1u;
    if (done == gridDim.x) {
      *s.arrived = 0u;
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
    if (cudaMalloc(reinterpret_cast<void**>(&arrived_[d]), std::size_t(slots) * sizeof(unsigned int)) !=
        cudaSuccess) {
      release();
      if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
      return fail(error, "ring: device " + std::to_string(device_[d]) + " counter allocation failed");
    }
    if (cudaMemset(arrived_[d], 0, std::size_t(slots) * sizeof(unsigned int)) != cudaSuccess) {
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
    if (arrived_[d]) {
      if (device_[d] >= 0) cudaSetDevice(device_[d]);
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
  view.arrived = arrived_[card] + slot;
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

}  // namespace ingine::arch::qwen38
