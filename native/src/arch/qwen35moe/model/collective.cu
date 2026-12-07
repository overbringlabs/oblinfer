#include "arch/qwen35moe/model/collective.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace oblinfer::arch::qwen35moe {
namespace {

// acc += other over the block. One launch covers rows * cols floats, so a verify block of n rows pays one copy
// pair and one launch, not n. 2048 and its multiples are whole float4s, which is the width this pack reduces.
__global__ void sum_partial(float* __restrict__ acc, const float* __restrict__ other, int n) {
  const int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const int stride = gridDim.x * blockDim.x * 4;
  for (int i = base; i < n; i += stride) {
    const float4 a = *reinterpret_cast<const float4*>(acc + i);
    const float4 b = *reinterpret_cast<const float4*>(other + i);
    *reinterpret_cast<float4*>(acc + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  }
}

bool fail(std::string* error, const std::string& what) {
  if (error) *error = what;
  return false;
}

}  // namespace

TwoCardSum::~TwoCardSum() { release(); }

bool TwoCardSum::init(int device0, int device1, int rows, int cols, int slots, std::string* error) {
  release();
  if (rows < 1 || rows > 8 || cols < 4 || cols % 4 != 0) return fail(error, "collective: bad block shape");
  if (slots < 1 || slots > kMaxSlots) return fail(error, "collective: bad slot count");
  int current = 0;
  if (cudaGetDevice(&current) != cudaSuccess) return fail(error, "collective: no current device");

  device_[0] = device0;
  device_[1] = device1;
  rows_ = rows;
  cols_ = cols;
  slots_ = slots;

  const std::size_t bytes = std::size_t(rows) * std::size_t(cols) * sizeof(float);
  for (int d = 0; d < 2; ++d) {
    if (cudaSetDevice(device_[d]) != cudaSuccess) {
      release();
      return fail(error, "collective: cannot select device " + std::to_string(device_[d]));
    }
    // The scratch holds the peer's partial until the add has read it.
    if (cudaMalloc(reinterpret_cast<void**>(&scratch_[d]), bytes) != cudaSuccess) {
      release();
      if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
      return fail(error, "collective: device " + std::to_string(device_[d]) + " scratch allocation failed");
    }
    for (int s = 0; s < slots; ++s) {
      // An event is recorded on the device it was created on and may be waited on from the other card's stream
      // (the MoE hop's ev_x/ev_y pair works the same way). `sent` is recorded by the sender; `taken` is recorded
      // by the card that reads the slot, so it belongs to the other device and is created below.
      if (cudaEventCreateWithFlags(&sent_[d][s], cudaEventDisableTiming) != cudaSuccess) {
        release();
        if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
        return fail(error, "collective: event creation failed");
      }
    }
  }
  for (int d = 0; d < 2; ++d) {
    if (cudaSetDevice(device_[1 - d]) != cudaSuccess) {
      release();
      return fail(error, "collective: cannot select device " + std::to_string(device_[1 - d]));
    }
    for (int s = 0; s < slots; ++s) {
      if (cudaEventCreateWithFlags(&taken_[d][s], cudaEventDisableTiming) != cudaSuccess) {
        release();
        if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
        return fail(error, "collective: event creation failed");
      }
    }
  }
  for (int s = 0; s < slots; ++s) {
    for (int d = 0; d < 2; ++d) {
      if (cudaHostAlloc(&pinned_[d][s], bytes, cudaHostAllocDefault) != cudaSuccess) {
        release();
        if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
        return fail(error, "collective: pinned staging allocation failed");
      }
    }
  }
  if (cudaSetDevice(current) != cudaSuccess) {
    release();
    return fail(error, "collective: cannot restore the current device");
  }
  return true;
}

void TwoCardSum::release() {
  int current = -1;
  const bool have_current = cudaGetDevice(&current) == cudaSuccess;
  for (int s = 0; s < kMaxSlots; ++s) {
    for (int d = 0; d < 2; ++d) {
      if (pinned_[d][s]) {
        cudaFreeHost(pinned_[d][s]);
        pinned_[d][s] = nullptr;
      }
      // Each event is destroyed on the device it was created on: `sent` on the sender, `taken` on the reader.
      if (taken_[d][s]) {
        if (device_[1 - d] >= 0) cudaSetDevice(device_[1 - d]);
        cudaEventDestroy(taken_[d][s]);
        taken_[d][s] = nullptr;
      }
      if (sent_[d][s]) {
        if (device_[d] >= 0) cudaSetDevice(device_[d]);
        cudaEventDestroy(sent_[d][s]);
        sent_[d][s] = nullptr;
      }
    }
  }
  for (int d = 0; d < 2; ++d) {
    if (scratch_[d]) {
      if (device_[d] >= 0) cudaSetDevice(device_[d]);
      cudaFree(scratch_[d]);
      scratch_[d] = nullptr;
    }
    device_[d] = -1;
  }
  rows_ = 0;
  cols_ = 0;
  slots_ = 0;
  if (have_current && current >= 0) cudaSetDevice(current);
}

cudaError_t TwoCardSum::check_call(int card, int slot, int rows) const {
  if (!ready()) return cudaErrorInvalidValue;
  if (card < 0 || card > 1) return cudaErrorInvalidDevice;
  if (slot < 0 || slot >= slots_) return cudaErrorInvalidValue;
  if (rows < 1 || rows > rows_) return cudaErrorInvalidValue;
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess) return cudaGetLastError();
  // Silently adding to a buffer on the wrong card is the one failure this API cannot let through.
  if (current != device_[card]) return cudaErrorInvalidDevice;
  return cudaSuccess;
}

cudaError_t TwoCardSum::post(int card, int slot, const float* partial, int rows, cudaStream_t stream) {
  cudaError_t status = check_call(card, slot, rows);
  if (status != cudaSuccess) return status;
  const std::size_t bytes = std::size_t(rows) * std::size_t(cols_) * sizeof(float);
  return cudaMemcpyAsync(pinned_[card][slot], partial, bytes, cudaMemcpyDeviceToHost, stream);
}

cudaError_t TwoCardSum::reduce(int card, int slot, float* partial, int rows, cudaStream_t stream) {
  cudaError_t status = check_call(card, slot, rows);
  if (status != cudaSuccess) return status;
  const int peer = 1 - card;
  const int n = rows * cols_;
  const std::size_t bytes = std::size_t(n) * sizeof(float);
  if ((status = cudaMemcpyAsync(scratch_[card], pinned_[peer][slot], bytes, cudaMemcpyHostToDevice, stream)) !=
      cudaSuccess) {
    return status;
  }
  sum_partial<<<(n / 4 + 255) / 256, 256, 0, stream>>>(partial, scratch_[card], n);
  return cudaGetLastError();
}

cudaError_t TwoCardSum::post_eager(int card, int slot, const float* partial, int rows, cudaStream_t stream) {
  cudaError_t status = check_call(card, slot, rows);
  if (status != cudaSuccess) return status;
  // The peer's read of this slot from the previous round. Never recorded yet is a no-op, which is what the first
  // round of a token needs.
  if ((status = cudaStreamWaitEvent(stream, taken_[card][slot], 0)) != cudaSuccess) return status;
  if ((status = post(card, slot, partial, rows, stream)) != cudaSuccess) return status;
  return cudaEventRecord(sent_[card][slot], stream);
}

cudaError_t TwoCardSum::reduce_eager(int card, int slot, float* partial, int rows, cudaStream_t stream) {
  cudaError_t status = check_call(card, slot, rows);
  if (status != cudaSuccess) return status;
  // The peer's post has to be enqueued before this call, or the wait below binds to nothing.
  if ((status = cudaStreamWaitEvent(stream, sent_[1 - card][slot], 0)) != cudaSuccess) return status;
  if ((status = reduce(card, slot, partial, rows, stream)) != cudaSuccess) return status;
  // This card has the peer's partial in its scratch now; the peer may overwrite that slot next round.
  return cudaEventRecord(taken_[1 - card][slot], stream);
}

// -------------------------------------------------------------------------------------------------- ring

namespace {

constexpr int kRingThreads = 1024;

// One block for an activation block. A block is the unit that pays the system fence and the flag poll, and both
// are PCIe round trips: sixteen blocks cost sixteen of each and measure 10x a round with one. The widest block
// the tensor-parallel step moves is 12288 floats (48 KB), which one block of 1024 threads carries at write
// bandwidth; a verify block of several rows spills to a few blocks, one per 12288 floats.
int ring_blocks(int n) {
  const int blocks = (n + 12288 - 1) / 12288;
  return std::max(1, std::min(8, blocks));
}

// Producer stores: write-through, so by the fence in exchange_publish they are in system memory.
__device__ __forceinline__ void store_host(float* dst, const float* src, int n) {
  const int stride = gridDim.x * blockDim.x * 4;
  const int vec = n & ~3;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < vec; i += stride) {
    __stwt(reinterpret_cast<float4*>(dst + i), *reinterpret_cast<const float4*>(src + i));
  }
  const int tail = gridDim.x * blockDim.x;
  for (int i = vec + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += tail) __stwt(dst + i, src[i]);
}

// Consumer add: the peer's block is system memory written by the other card, so the read bypasses the cache.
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

// Consumer add for the staged path: the peer's block has already been copied into this card's device memory,
// so it is an ordinary cached read.
__device__ __forceinline__ void add_staged(const float* staged, float* acc, int n) {
  const int stride = gridDim.x * blockDim.x * 4;
  const int vec = n & ~3;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < vec; i += stride) {
    const float4 a = *reinterpret_cast<const float4*>(acc + i);
    const float4 b = *reinterpret_cast<const float4*>(staged + i);
    *reinterpret_cast<float4*>(acc + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  }
  const int tail = gridDim.x * blockDim.x;
  for (int i = vec + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += tail) acc[i] += staged[i];
}

// Staged path: the counters around a DMA pair. The acquire precedes the D2H (the slot's previous content must
// have been read), the publish follows it (the copy is stream order before this launch, so the fill is in host
// memory when the counter moves), and the consumer's wait precedes its H2D. Every one of these is a one-block
// launch whose cost is the flag round trip, not the block.
constexpr int kAuxThreads = 32;

__global__ __launch_bounds__(kAuxThreads) void acquire_kernel(ExchangeSlot slot) { exchange_acquire(slot); }

__global__ __launch_bounds__(kAuxThreads) void wait_kernel(ExchangeSlot slot) { exchange_wait_peer(slot); }

// The producer's publish and the consumer's wait in one launch: a fused form puts it between its D2H and its
// H2D, so a round needs one aux launch there instead of two.
__global__ __launch_bounds__(kAuxThreads) void publish_wait_kernel(ExchangeSlot slot) {
  exchange_publish(slot);
  exchange_wait_peer(slot);
}

__global__ __launch_bounds__(kAuxThreads) void publish_kernel(ExchangeSlot slot) { exchange_publish(slot); }

__global__ __launch_bounds__(kRingThreads) void sum_staged_kernel(ExchangeSlot slot, const float* __restrict__ staged,
                                                                 float* __restrict__ acc, int n) {
  add_staged(staged, acc, n);
  exchange_release_peer(slot);
}

__global__ __launch_bounds__(kRingThreads) void post_kernel(ExchangeSlot slot, const float* __restrict__ partial,
                                                            int n) {
  exchange_acquire(slot);
  store_host(slot.own, partial, n);
  exchange_publish(slot);
}

__global__ __launch_bounds__(kRingThreads) void sum_kernel(ExchangeSlot slot, float* __restrict__ acc, int n) {
  exchange_wait_peer(slot);
  add_peer(slot.peer, acc, n);
  exchange_release_peer(slot);
}

// `out + begin` is not required to be 16-byte aligned (a split may fall anywhere), so the ranges move as
// scalars; at these widths the transfer is PCIe-bound either way.
__global__ __launch_bounds__(kRingThreads) void gather_kernel(ExchangeSlot slot, const float* __restrict__ own,
                                                              int own_begin, int own_count, int peer_begin,
                                                              int peer_count, float* __restrict__ out) {
  exchange_wait_peer(slot);
  const int stride = gridDim.x * blockDim.x;
  const int base = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = base; i < own_count; i += stride) out[own_begin + i] = own[i];
  for (int i = base; i < peer_count; i += stride) out[peer_begin + i] = __ldcv(slot.peer + i);
  exchange_release_peer(slot);
}

// The staged gather: the peer's half is in this card's device scratch, the own half is device memory.
__global__ __launch_bounds__(kRingThreads) void gather_staged_kernel(ExchangeSlot slot,
                                                                    const float* __restrict__ own, int own_begin,
                                                                    int own_count, int peer_begin, int peer_count,
                                                                    const float* __restrict__ staged,
                                                                    float* __restrict__ out) {
  const int stride = gridDim.x * blockDim.x;
  const int base = blockIdx.x * blockDim.x + threadIdx.x;
  for (int i = base; i < own_count; i += stride) out[own_begin + i] = own[i];
  for (int i = base; i < peer_count; i += stride) out[peer_begin + i] = staged[i];
  exchange_release_peer(slot);
}

// Both halves of a round in one launch: publish, wait for the peer, add.
__global__ __launch_bounds__(kRingThreads) void exchange_sum_kernel(ExchangeSlot slot,
                                                                    const float* __restrict__ partial,
                                                                    float* __restrict__ acc, int n) {
  exchange_acquire(slot);
  store_host(slot.own, partial, n);
  exchange_publish(slot);
  exchange_wait_peer(slot);
  add_peer(slot.peer, acc, n);
  exchange_release_peer(slot);
}

// ---- staged bf16 rounds (P-20261207-03 PR-2a) -------------------------------------------------------------
//
// The poked form above moves the payload with SM instructions: __stwt writes and __ldcv remote reads issued
// from the compute stream's blocks. At chunk widths that is ~90% spin + SM-side wire emulation against a
// ~11 ms DMA floor (336 MB bf16 per block at PCIe5 x8), so the staged form moves the same bf16 bytes through
// the copy engine instead: pack (device float -> device bf16), D2H memcpy, publish+wait aux, H2D memcpy,
// staged add (local cached reads). Bitwise-identical by construction: the pack rounds with the same
// __floats2bfloat162_rn at the same point, and every output element is acc + one peer value, so the add
// order cannot differ. The device scratch and the host slot are shared with the f32 staged path as raw
// bytes (a round is one form or the other, and the taken/acquire protocol serializes slot reuse); n bf16
// is at most half the slot's f32 bytes.

// partial -> bf16 into this card's device scratch (uint4 = 8 values a lane-step, matching the poked pack).
__global__ __launch_bounds__(kRingThreads) void pack_bf16_kernel(const float* __restrict__ partial,
                                                                  __nv_bfloat16* __restrict__ dst, int n) {
  const int stride8 = gridDim.x * blockDim.x * 8;
  const int vec8 = n & ~7;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8; i < vec8; i += stride8) {
    const float4 a = *reinterpret_cast<const float4*>(partial + i);
    const float4 b = *reinterpret_cast<const float4*>(partial + i + 4);
    const __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y);
    const __nv_bfloat162 h1 = __floats2bfloat162_rn(a.z, a.w);
    const __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y);
    const __nv_bfloat162 h3 = __floats2bfloat162_rn(b.z, b.w);
    *reinterpret_cast<uint4*>(dst + i) = make_uint4(*reinterpret_cast<const unsigned int*>(&h0),
                                                    *reinterpret_cast<const unsigned int*>(&h1),
                                                    *reinterpret_cast<const unsigned int*>(&h2),
                                                    *reinterpret_cast<const unsigned int*>(&h3));
  }
  for (int i = vec8 + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    dst[i] = __float2bfloat16(partial[i]);
}

// The consumer's half: the peer's bf16 block is already in this card's scratch (cached local reads), add it
// into acc and release the slot. Same per-element arithmetic as the poked form's tail.
__global__ __launch_bounds__(kRingThreads) void sum_staged_bf16_kernel(ExchangeSlot slot,
                                                                       const __nv_bfloat16* __restrict__ staged,
                                                                       float* __restrict__ acc, int n) {
  const int stride8 = gridDim.x * blockDim.x * 8;
  const int vec8 = n & ~7;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8; i < vec8; i += stride8) {
    const uint4 pkt = *reinterpret_cast<const uint4*>(staged + i);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pkt.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pkt.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pkt.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pkt.w));
    const float4 a = *reinterpret_cast<const float4*>(acc + i);
    const float4 b = *reinterpret_cast<const float4*>(acc + i + 4);
    *reinterpret_cast<float4*>(acc + i) = make_float4(a.x + f0.x, a.y + f0.y, a.z + f1.x, a.w + f1.y);
    *reinterpret_cast<float4*>(acc + i + 4) = make_float4(b.x + f2.x, b.y + f2.y, b.z + f3.x, b.w + f3.y);
  }
  for (int i = vec8 + blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    acc[i] += __bfloat162float(staged[i]);
  exchange_release_peer(slot);
}

// Half-width bf16 wire allreduce: packs 8 floats -> uint4 (16 B of bf16) write-through to mapped host memory,
// waits for peer, loads uint4 cache-bypassing, unpacks to fp32 and accumulates into `acc`.
// `spin` (nullable, PR-2b PR-0): block 0 thread 0 times the peer wait in SM cycles into spin[bucket] and
// counts rounds in spin[8]; the bucket (0..7) is the round type + stage parity the caller tagged, so the
// 103.6 ms the NOCOLL probe attributed to "rounds" splits into wire (kernel time outside the wait) AND,
// per round type, into which skew a two-stream schedule can actually overlap with useful work.
// PR-2b design probe (all nanoseconds of %globaltimer, block 0 thread 0; globaltimer is NOT
// synchronized ACROSS GPUs, so only per-card durations are meaningful, never cross-card absolutes):
//   [bucket]      own publish -> peer's fill visible (the wait)
//   [bucket+8]    own publish -> own add+release complete (wait + the wire READ of the peer's fill)
//   [bucket+16]   kernel start -> own publish complete (acquire spin + pack; the WRITE side)
//   spin[22]      rounds counted.
__global__ __launch_bounds__(kRingThreads) void exchange_sum_bf16_kernel(ExchangeSlot slot,
                                                                         const float* __restrict__ partial,
                                                                         float* __restrict__ acc, int n,
                                                                         unsigned long long* spin, int bucket) {
  unsigned long long t_start = 0ull;
  if (spin && threadIdx.x == 0 && blockIdx.x == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));
  exchange_acquire(slot);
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
  exchange_publish(slot);
  unsigned long long t0 = 0ull;
  if (spin && threadIdx.x == 0 && blockIdx.x == 0) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    atomicAdd(spin + bucket + 16, t0 - t_start);  // acquire + own pack (the WRITE side)
  }
  exchange_wait_peer(slot);
  if (spin && threadIdx.x == 0 && blockIdx.x == 0) {
    unsigned long long t1 = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    atomicAdd(spin + bucket, t1 - t0);  // nanoseconds
    atomicAdd(spin + 22, 1ull);
  }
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
  exchange_release_peer(slot);
  if (spin && threadIdx.x == 0 && blockIdx.x == 0) {
    unsigned long long t2 = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t2));
    atomicAdd(spin + bucket + 8, t2 - t0);
  }
}

// Fused allreduce + residual add + RMSNorm for HIDDEN=2048 (1 block of 1024 threads, 2 floats per thread).
__global__ __launch_bounds__(kRingThreads) void exchange_sum_add_rmsnorm_kernel(
    ExchangeSlot slot, const float* __restrict__ partial, float* __restrict__ x, const float* __restrict__ norm_w,
    float* __restrict__ norm_out, float eps) {
  const int tid = threadIdx.x;
  const int idx = tid * 2;
  const float2 p2 = *reinterpret_cast<const float2*>(partial + idx);
  exchange_acquire(slot);
  __stwt(reinterpret_cast<float2*>(slot.own + idx), p2);
  exchange_publish(slot);
  exchange_wait_peer(slot);
  const float2 peer2 = __ldcv(reinterpret_cast<const float2*>(slot.peer + idx));
  const float2 x2 = *reinterpret_cast<const float2*>(x + idx);
  const float v0 = x2.x + (p2.x + peer2.x);
  const float v1 = x2.y + (p2.y + peer2.y);
  *reinterpret_cast<float2*>(x + idx) = make_float2(v0, v1);

  float sq = v0 * v0 + v1 * v1;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
  __shared__ float warp_sums[kRingThreads / 32];
  __shared__ float inv;
  if ((tid & 31) == 0) warp_sums[tid >> 5] = sq;
  __syncthreads();
  if (tid < 32) {
    float sum = warp_sums[tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (tid == 0) inv = rsqrtf(sum / 2048.0f + eps);
  }
  __syncthreads();
  const float s = inv;
  const float2 w2 = *reinterpret_cast<const float2*>(norm_w + idx);
  *reinterpret_cast<float2*>(norm_out + idx) = make_float2(v0 * s * w2.x, v1 * s * w2.y);
  exchange_release_peer(slot);
}

// Batched fused allreduce + residual add + RMSNorm over n_rows of 2048 floats (1 block of 1024 threads).
__global__ __launch_bounds__(kRingThreads) void exchange_sum_add_rmsnorm_rows_kernel(
    ExchangeSlot slot, const float* __restrict__ partial, float* __restrict__ x, const float* __restrict__ norm_w,
    float* __restrict__ norm_out, int n_rows, float eps) {
  const int tid = threadIdx.x;
  const int idx = tid * 2;
  exchange_acquire(slot);
  for (int t = 0; t < n_rows; ++t) {
    const std::size_t off = std::size_t(t) * 2048 + idx;
    const float2 p2 = *reinterpret_cast<const float2*>(partial + off);
    __stwt(reinterpret_cast<float2*>(slot.own + off), p2);
  }
  exchange_publish(slot);
  exchange_wait_peer(slot);
  const float2 w2 = *reinterpret_cast<const float2*>(norm_w + idx);
  __shared__ float warp_sums[kRingThreads / 32];
  __shared__ float inv_rms;
  for (int t = 0; t < n_rows; ++t) {
    const std::size_t off = std::size_t(t) * 2048 + idx;
    const float2 p2 = *reinterpret_cast<const float2*>(partial + off);
    const float2 peer2 = __ldcv(reinterpret_cast<const float2*>(slot.peer + off));
    const float2 x2 = *reinterpret_cast<const float2*>(x + off);
    const float v0 = x2.x + (p2.x + peer2.x);
    const float v1 = x2.y + (p2.y + peer2.y);
    *reinterpret_cast<float2*>(x + off) = make_float2(v0, v1);

    float sq = v0 * v0 + v1 * v1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, o);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < kRingThreads / 32; ++w) total += warp_sums[w];
      inv_rms = rsqrtf(total / 2048.0f + eps);
    }
    __syncthreads();
    const float s = inv_rms;
    *reinterpret_cast<float2*>(norm_out + off) = make_float2(v0 * s * w2.x, v1 * s * w2.y);
    __syncthreads();
  }
  exchange_release_peer(slot);
}

__global__ __launch_bounds__(kRingThreads) void exchange_gather_kernel(ExchangeSlot slot,
                                                                       const float* __restrict__ own,
                                                                       int own_begin, int own_count,
                                                                       int peer_begin, int peer_count,
                                                                       int groups, int stride,
                                                                       float* __restrict__ out) {
  exchange_acquire(slot);
  for (int g = 0; g < groups; ++g) {
    store_host(slot.own + std::size_t(g) * std::size_t(own_count), own + std::size_t(g) * std::size_t(own_count),
               own_count);
  }
  exchange_publish(slot);
  exchange_wait_peer(slot);
  const int step = gridDim.x * blockDim.x;
  const int base = blockIdx.x * blockDim.x + threadIdx.x;
  for (int g = 0; g < groups; ++g) {
    const float* mine = own + std::size_t(g) * std::size_t(own_count);
    const float* theirs = slot.peer + std::size_t(g) * std::size_t(peer_count);
    float* dst = out + std::size_t(g) * std::size_t(stride);
    for (int i = base; i < own_count; i += step) dst[own_begin + i] = mine[i];
    for (int i = base; i < peer_count; i += step) dst[peer_begin + i] = __ldcv(theirs + i);
  }
  exchange_release_peer(slot);
}

__global__ __launch_bounds__(kRingThreads) void gather_blocks_staged_kernel(
    ExchangeSlot slot, const float* __restrict__ own, int own_begin, int own_count, int peer_begin, int peer_count,
    int groups, int stride, const float* __restrict__ staged, float* __restrict__ out) {
  const int step = gridDim.x * blockDim.x;
  const int base = blockIdx.x * blockDim.x + threadIdx.x;
  for (int g = 0; g < groups; ++g) {
    const float* mine = own + std::size_t(g) * std::size_t(own_count);
    const float* theirs = staged + std::size_t(g) * std::size_t(peer_count);
    float* dst = out + std::size_t(g) * std::size_t(stride);
    for (int i = base; i < own_count; i += step) dst[own_begin + i] = mine[i];
    for (int i = base; i < peer_count; i += step) dst[peer_begin + i] = theirs[i];
  }
  exchange_release_peer(slot);
}

// The row form: every row's payload is its `groups` intervals (a gather, the cards disjoint) followed by
// `sum_count` floats of the same outputs on both cards (a sum). Both halves of a round in one launch when
// `staged` is null — publish, wait, then write and add; the staged path is handed the peer's payload already in
// this card's memory and only releases the slot.
//
// Work is one interval a warp (or a warp group, when there are fewer intervals than warps) and 16-byte words when
// the shape allows them, so a host read is one instruction per lane with the rest of the round in flight beside
// it. Scalar loads are what a round pays for: the first form spread each interval across the whole grid, and at
// a 4-byte load a lane the sixteen intervals of a row serialised into 121 us a round at 20480 floats.
__global__ __launch_bounds__(kRingThreads) void exchange_gather_rows_kernel(
    ExchangeSlot slot, const float* __restrict__ own, const float* __restrict__ staged, int own_begin,
    int own_count, int peer_begin, int peer_count, int rows, int groups, int out_stride, int out_group,
    int sum_begin, int sum_count, float* __restrict__ out) {
  const int own_row = groups * own_count + sum_count;
  const int peer_row = groups * peer_count + sum_count;
  if (staged == nullptr) {
    exchange_acquire(slot);
    for (int r = 0; r < rows; ++r) {
      store_host(slot.own + std::size_t(r) * std::size_t(own_row), own + std::size_t(r) * std::size_t(own_row),
                 own_row);
    }
    exchange_publish(slot);
    exchange_wait_peer(slot);
  }
  const float* peer = staged != nullptr ? staged : slot.peer;
  const int lane = threadIdx.x & 31;
  const int gwarp = int((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int warps = int((gridDim.x * blockDim.x) >> 5);
  const int intervals = rows * groups;
  const int wpi = warps / (intervals < warps ? intervals : warps);  // warps an interval, at least one
  const int passes = warps / wpi;                                    // intervals in flight
  const int start = (gwarp % wpi) * 32 + lane;                       // this lane's first interval element
  const int lanes = wpi * 32;
  // Every interval of the verify block and of the prefill chunk starts on a 16-byte word and is a multiple of one,
  // which is what lets the round move float4s; a caller that breaks that gets scalars.
  const bool vec = ((own_count | peer_count | own_begin | peer_begin) & 3) == 0;
  for (int iv = gwarp / wpi; iv < intervals; iv += passes) {
    const int r = iv / groups;
    const int g = iv - r * groups;
    const float* mine = own + std::size_t(r) * std::size_t(own_row) + std::size_t(g) * std::size_t(own_count);
    const float* theirs = peer + std::size_t(r) * std::size_t(peer_row) + std::size_t(g) * std::size_t(peer_count);
    float* d = out + std::size_t(r) * std::size_t(out_stride) + std::size_t(g) * std::size_t(out_group);
    if (vec) {
      const int own_words = own_count >> 2, peer_words = peer_count >> 2;
      for (int i = start; i < own_words; i += lanes) {
        *reinterpret_cast<float4*>(d + own_begin + i * 4) = *reinterpret_cast<const float4*>(mine + i * 4);
      }
      for (int i = start; i < peer_words; i += lanes) {
        const float4 v = staged != nullptr ? *reinterpret_cast<const float4*>(theirs + i * 4)
                                           : __ldcv(reinterpret_cast<const float4*>(theirs + i * 4));
        *reinterpret_cast<float4*>(d + peer_begin + i * 4) = v;
      }
    } else {
      for (int i = start; i < own_count; i += lanes) d[own_begin + i] = mine[i];
      for (int i = start; i < peer_count; i += lanes) {
        d[peer_begin + i] = staged != nullptr ? theirs[i] : __ldcv(theirs + i);
      }
    }
  }
  // The summed tail: `rows` ranges of `sum_count`, one flat sweep over the whole grid.
  const int step = int(gridDim.x * blockDim.x);
  const int base = int(blockIdx.x * blockDim.x + threadIdx.x);
  if ((sum_count & 3) == 0) {
    const int words = (rows * sum_count) >> 2;
    for (int i = base; i < words; i += step) {
      const int at = i * 4;
      const int r = at / sum_count;
      const int c = at - r * sum_count;
      const float* mine = own + std::size_t(r) * std::size_t(own_row) + std::size_t(groups) * std::size_t(own_count);
      const float* theirs =
          peer + std::size_t(r) * std::size_t(peer_row) + std::size_t(groups) * std::size_t(peer_count);
      const float4 a = *reinterpret_cast<const float4*>(mine + c);
      const float4 b = staged != nullptr ? *reinterpret_cast<const float4*>(theirs + c)
                                         : __ldcv(reinterpret_cast<const float4*>(theirs + c));
      *reinterpret_cast<float4*>(out + std::size_t(r) * std::size_t(out_stride) + sum_begin + c) =
          make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
  } else {
    for (int i = base; i < rows * sum_count; i += step) {
      const int r = i / sum_count;
      const int c = i - r * sum_count;
      const float* mine = own + std::size_t(r) * std::size_t(own_row) + std::size_t(groups) * std::size_t(own_count);
      const float* theirs =
          peer + std::size_t(r) * std::size_t(peer_row) + std::size_t(groups) * std::size_t(peer_count);
      out[std::size_t(r) * std::size_t(out_stride) + sum_begin + c] =
          mine[c] + (staged != nullptr ? theirs[c] : __ldcv(theirs + c));
    }
  }
  exchange_release_peer(slot);
}

unsigned int* flags_at(unsigned int* flags, int direction, int slot, int slots, int kind) {
  return flags + (std::size_t(direction) * std::size_t(slots) + std::size_t(slot)) * 2 + kind;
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
    if (cudaMalloc(reinterpret_cast<void**>(&arrived_[d]), 2 * std::size_t(slots) * sizeof(unsigned int)) !=
        cudaSuccess) {
      release();
      if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
      return fail(error, "ring: device " + std::to_string(device_[d]) + " counter allocation failed");
    }
    if (cudaMemset(arrived_[d], 0, 2 * std::size_t(slots) * sizeof(unsigned int)) != cudaSuccess) {
      release();
      if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
      return fail(error, "ring: counter reset failed");
    }
    // The staged path's receive block per slot: the peer's fill is copied here before the add or gather reads it.
    for (int s = 0; s < slots; ++s) {
      if (cudaMalloc(reinterpret_cast<void**>(&scratch_[d][s]), std::size_t(cols) * sizeof(float)) != cudaSuccess) {
        release();
        if (cudaSetDevice(current) != cudaSuccess) { /* nothing better to do */ }
        return fail(error, "ring: device " + std::to_string(device_[d]) + " scratch allocation failed");
      }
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
  if (std::getenv("QWEN35MOE_TP_FLAGS")) {
    // Hang forensics: the four counters live at this host address (dir0.posted, dir0.taken, dir1.posted,
    // dir1.taken). A core dump plus this line settles round-count divergence (one direction behind) vs
    // publish pollution (both posted ahead of what the spin can see) without cuda-gdb's device view.
    std::fprintf(stderr, "[tp-flags] base=%p\n", reinterpret_cast<void*>(flags_host_));
    std::fflush(stderr);
  }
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
    if (device_[d] >= 0) cudaSetDevice(device_[d]);
    for (int s = 0; s < kMaxSlots; ++s) {
      if (scratch_[d][s]) {
        cudaFree(scratch_[d][s]);
        scratch_[d][s] = nullptr;
      }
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
  view.arrived_pub = arrived_[card] + slot;
  view.arrived_rel = arrived_[card] + slots_ + slot;
  return view;
}

cudaError_t ExchangeRing::check_target(int card, int slot) const {
  if (!ready()) return cudaErrorInvalidValue;
  if (card < 0 || card > 1) return cudaErrorInvalidDevice;
  if (slot < 0 || slot >= slots_) return cudaErrorInvalidValue;
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess) return cudaGetLastError();
  // Silently writing another card's slot, or waiting on the wrong pair of flags, is the one failure this API
  // cannot let through.
  if (current != device_[card]) return cudaErrorInvalidDevice;
  return cudaSuccess;
}

cudaError_t ExchangeRing::stage_produce(int card, int slot, const float* src, int floats, bool and_wait,
                                        cudaStream_t stream) {
  acquire_kernel<<<1, kAuxThreads, 0, stream>>>(view(card, slot));
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  if (floats > 0) {
    status = cudaMemcpyAsync(slot_host_[card] + slot_offset(slot), src, std::size_t(floats) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess) return status;
  }
  if (and_wait) {
    publish_wait_kernel<<<1, kAuxThreads, 0, stream>>>(view(card, slot));
  } else {
    publish_kernel<<<1, kAuxThreads, 0, stream>>>(view(card, slot));
  }
  return cudaGetLastError();
}

cudaError_t ExchangeRing::stage_copy_in(int card, int slot, int floats, cudaStream_t stream) {
  if (floats <= 0) return cudaSuccess;
  return cudaMemcpyAsync(scratch_[card][slot], slot_host_[1 - card] + slot_offset(slot),
                         std::size_t(floats) * sizeof(float), cudaMemcpyHostToDevice, stream);
}

cudaError_t ExchangeRing::post(int card, int slot, const float* partial, int n, cudaStream_t stream) {
  if (!partial) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  if (n < 1 || n > cols_) return cudaErrorInvalidValue;
  if (staged_round(n)) return stage_produce(card, slot, partial, n, false, stream);
  post_kernel<<<ring_blocks(n), kRingThreads, 0, stream>>>(view(card, slot), partial, n);
  return cudaGetLastError();
}

cudaError_t ExchangeRing::sum(int card, int slot, float* acc, int n, cudaStream_t stream) {
  if (!acc) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  if (n < 1 || n > cols_) return cudaErrorInvalidValue;
  if (staged_round(n)) {
    wait_kernel<<<1, kAuxThreads, 0, stream>>>(view(card, slot));
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    if ((status = stage_copy_in(card, slot, n, stream)) != cudaSuccess) return status;
    sum_staged_kernel<<<ring_blocks(n), kRingThreads, 0, stream>>>(view(card, slot), scratch_[card][slot], acc, n);
    return cudaGetLastError();
  }
  sum_kernel<<<ring_blocks(n), kRingThreads, 0, stream>>>(view(card, slot), acc, n);
  return cudaGetLastError();
}

cudaError_t ExchangeRing::gather(int card, int slot, const float* own, const GatherShape& shape, float* out,
                                 cudaStream_t stream) {
  if (!own || !out) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  if (shape.total < 1) return cudaErrorInvalidValue;
  for (int d = 0; d < 2; ++d) {
    if (shape.begin[d] < 0 || shape.count[d] < 0 || shape.begin[d] + shape.count[d] > shape.total) {
      return cudaErrorInvalidValue;
    }
    if (shape.count[d] > cols_) return cudaErrorInvalidValue;
  }
  const int low = std::min(shape.begin[0] + shape.count[0], shape.begin[1] + shape.count[1]);
  const int high = std::max(shape.begin[0], shape.begin[1]);
  if (high < low) return cudaErrorInvalidValue;  // the two ranges overlap
  const int peer = 1 - card;
  const int n = std::max(shape.count[0], shape.count[1]);
  if (staged_round(std::max(1, n))) {
    wait_kernel<<<1, kAuxThreads, 0, stream>>>(view(card, slot));
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    if ((status = stage_copy_in(card, slot, shape.count[peer], stream)) != cudaSuccess) return status;
    gather_staged_kernel<<<ring_blocks(std::max(1, n)), kRingThreads, 0, stream>>>(
        view(card, slot), own, shape.begin[card], shape.count[card], shape.begin[peer], shape.count[peer],
        scratch_[card][slot], out);
    return cudaGetLastError();
  }
  gather_kernel<<<ring_blocks(std::max(1, n)), kRingThreads, 0, stream>>>(
      view(card, slot), own, shape.begin[card], shape.count[card], shape.begin[peer], shape.count[peer], out);
  return cudaGetLastError();
}

cudaError_t ExchangeRing::post_sum(int card, int slot, const float* partial, float* acc, int n,
                                   cudaStream_t stream) {
  if (!partial || !acc) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  if (n < 1 || n > cols_) return cudaErrorInvalidValue;
  if (staged_round(n)) {
    if ((status = stage_produce(card, slot, partial, n, true, stream)) != cudaSuccess) return status;
    if ((status = stage_copy_in(card, slot, n, stream)) != cudaSuccess) return status;
    sum_staged_kernel<<<ring_blocks(n), kRingThreads, 0, stream>>>(view(card, slot), scratch_[card][slot], acc, n);
    return cudaGetLastError();
  }
  exchange_sum_kernel<<<ring_blocks(n), kRingThreads, 0, stream>>>(view(card, slot), partial, acc, n);
  return cudaGetLastError();
}

cudaError_t ExchangeRing::post_sum_bf16(int card, int slot, const float* partial, float* acc, int n,
                                        cudaStream_t stream) {
  if (!partial || !acc) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  if (n < 1 || n > cols_) return cudaErrorInvalidValue;
  if (staged_round(n)) {
    // The staged form (PR-2a): pack into the device scratch, DMA out, publish+wait as one aux, DMA the
    // peer's block in, add locally. MEASURED NEGATIVE standalone at every depth (-2 to -4% pp: the poked
    // kernel already overlaps the two cards' wire and spin, and the staged sequence serializes them into
    // six stream-ordered ops), so the default is the poked form and QWEN35MOE_TP_BF16_STAGED=1 opts INTO
    // staging — it stays compiled as PR-2b's prerequisite (a schedule that moves the wire off the compute
    // streams needs exactly these halves) and as the A/B column.
    static const bool staged_on = [] {
      const char* v = std::getenv("QWEN35MOE_TP_BF16_STAGED");
      return v && std::string(v) != "0";
    }();
    if (staged_on) {
      const ExchangeSlot view0 = view(card, slot);
      acquire_kernel<<<1, kAuxThreads, 0, stream>>>(view0);
      if ((status = cudaGetLastError()) != cudaSuccess) return status;
      pack_bf16_kernel<<<ring_blocks(n), kRingThreads, 0, stream>>>(
          partial, reinterpret_cast<__nv_bfloat16*>(scratch_[card][slot]), n);
      if ((status = cudaGetLastError()) != cudaSuccess) return status;
      auto* const own_bytes = reinterpret_cast<unsigned char*>(slot_host_[card]) + slot_offset(slot) * sizeof(float);
      auto* const peer_bytes =
          reinterpret_cast<unsigned char*>(slot_host_[1 - card]) + slot_offset(slot) * sizeof(float);
      status = cudaMemcpyAsync(own_bytes, scratch_[card][slot], std::size_t(n) * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost, stream);
      if (status != cudaSuccess) return status;
      publish_wait_kernel<<<1, kAuxThreads, 0, stream>>>(view0);
      if ((status = cudaGetLastError()) != cudaSuccess) return status;
      status = cudaMemcpyAsync(scratch_[card][slot], peer_bytes, std::size_t(n) * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream);
      if (status != cudaSuccess) return status;
      sum_staged_bf16_kernel<<<ring_blocks(n), kRingThreads, 0, stream>>>(
          view0, reinterpret_cast<const __nv_bfloat16*>(scratch_[card][slot]), acc, n);
      return cudaGetLastError();
    }
  }
  exchange_sum_bf16_kernel<<<ring_blocks(n), kRingThreads, 0, stream>>>(view(card, slot), partial, acc, n,
                                                                        spin_probe_[card], tl_spin_bucket_);
  return cudaGetLastError();
}

cudaError_t ExchangeRing::post_sum_add_rmsnorm(int card, int slot, const float* partial, float* x,
                                               const float* norm_w, float* norm_out, int n, float eps,
                                               cudaStream_t stream) {
  if (!partial || !x || !norm_w || !norm_out || n != 2048) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  if (n > cols_) return cudaErrorInvalidValue;
  exchange_sum_add_rmsnorm_kernel<<<1, kRingThreads, 0, stream>>>(view(card, slot), partial, x, norm_w, norm_out, eps);
  return cudaGetLastError();
}

cudaError_t ExchangeRing::post_sum_add_rmsnorm_rows(int card, int slot, const float* partial, float* x,
                                                    const float* norm_w, float* norm_out, int n_rows, float eps,
                                                    cudaStream_t stream) {
  if (!partial || !x || !norm_w || !norm_out || n_rows < 1 || n_rows * 2048 > cols_) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  exchange_sum_add_rmsnorm_rows_kernel<<<1, kRingThreads, 0, stream>>>(view(card, slot), partial, x, norm_w, norm_out,
                                                                       n_rows, eps);
  return cudaGetLastError();
}

cudaError_t ExchangeRing::post_gather(int card, int slot, const float* own, const GatherShape& shape, float* out,
                                      cudaStream_t stream) {
  return post_gather_blocks(card, slot, own, 1, shape.total, shape, out, stream);
}

cudaError_t ExchangeRing::post_gather_blocks(int card, int slot, const float* own, int groups, int stride,
                                             const GatherShape& shape, float* out, cudaStream_t stream) {
  if (!own || !out) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  if (shape.total < 1 || groups < 1 || stride < 1) return cudaErrorInvalidValue;
  for (int d = 0; d < 2; ++d) {
    if (shape.begin[d] < 0 || shape.count[d] < 0 || shape.begin[d] + shape.count[d] > stride) {
      return cudaErrorInvalidValue;
    }
    if (shape.count[d] * groups > cols_) return cudaErrorInvalidValue;
  }
  const int low = std::min(shape.begin[0] + shape.count[0], shape.begin[1] + shape.count[1]);
  const int high = std::max(shape.begin[0], shape.begin[1]);
  if (high < low) return cudaErrorInvalidValue;
  const int peer = 1 - card;
  const int n = std::max(shape.count[0], shape.count[1]);
  const int floats = groups * n;
  if (staged_round(std::max(1, floats))) {
    if ((status = stage_produce(card, slot, own, groups * shape.count[card], true, stream)) != cudaSuccess) {
      return status;
    }
    if ((status = stage_copy_in(card, slot, groups * shape.count[peer], stream)) != cudaSuccess) return status;
    gather_blocks_staged_kernel<<<ring_blocks(std::max(1, floats)), kRingThreads, 0, stream>>>(
        view(card, slot), own, shape.begin[card], shape.count[card], shape.begin[peer], shape.count[peer], groups,
        stride, scratch_[card][slot], out);
    return cudaGetLastError();
  }
  exchange_gather_kernel<<<ring_blocks(std::max(1, floats)), kRingThreads, 0, stream>>>(
      view(card, slot), own, shape.begin[card], shape.count[card], shape.begin[peer], shape.count[peer], groups,
      stride, out);
  return cudaGetLastError();
}

cudaError_t ExchangeRing::post_gather_sum_rows(int card, int slot, const float* own, const GatherRows& shape,
                                              float* out, cudaStream_t stream) {
  if (!own || !out) return cudaErrorInvalidValue;
  cudaError_t status = check_target(card, slot);
  if (status != cudaSuccess) return status;
  if (shape.rows < 1 || shape.groups < 1 || shape.out_stride < 1 || shape.out_group < 1) return cudaErrorInvalidValue;
  if (shape.sum_begin < 0 || shape.sum_count < 0 || shape.sum_begin + shape.sum_count > shape.out_stride) {
    return cudaErrorInvalidValue;
  }
  for (int d = 0; d < 2; ++d) {
    if (shape.begin[d] < 0 || shape.count[d] < 0 || shape.begin[d] + shape.count[d] > shape.out_group) {
      return cudaErrorInvalidValue;
    }
    if ((shape.groups * shape.count[d] + shape.sum_count) * shape.rows > cols_) return cudaErrorInvalidValue;
  }
  // The gathered ranges may not overlap; the summed tail is the same outputs on both cards, which is the point.
  const int low = std::min(shape.begin[0] + shape.count[0], shape.begin[1] + shape.count[1]);
  const int high = std::max(shape.begin[0], shape.begin[1]);
  if (high < low) return cudaErrorInvalidValue;
  const int peer = 1 - card;
  const int floats = (shape.groups * std::max(shape.count[0], shape.count[1]) + shape.sum_count) * shape.rows;
  const int payload = (shape.groups * shape.count[card] + shape.sum_count) * shape.rows;
  const int peer_payload = (shape.groups * shape.count[peer] + shape.sum_count) * shape.rows;
  if (staged_round(std::max(1, floats))) {
    if ((status = stage_produce(card, slot, own, payload, true, stream)) != cudaSuccess) return status;
    if ((status = stage_copy_in(card, slot, peer_payload, stream)) != cudaSuccess) return status;
    exchange_gather_rows_kernel<<<ring_blocks(std::max(1, floats)), kRingThreads, 0, stream>>>(
        view(card, slot), own, scratch_[card][slot], shape.begin[card], shape.count[card], shape.begin[peer],
        shape.count[peer], shape.rows, shape.groups, shape.out_stride, shape.out_group, shape.sum_begin,
        shape.sum_count, out);
    return cudaGetLastError();
  }
  exchange_gather_rows_kernel<<<ring_blocks(std::max(1, floats)), kRingThreads, 0, stream>>>(
      view(card, slot), own, nullptr, shape.begin[card], shape.count[card], shape.begin[peer], shape.count[peer],
      shape.rows, shape.groups, shape.out_stride, shape.out_group, shape.sum_begin, shape.sum_count, out);
  return cudaGetLastError();
}

}  // namespace oblinfer::arch::qwen35moe
