#include "arch/qwen35moe/model/collective.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

namespace ingine::arch::qwen35moe {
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

}  // namespace ingine::arch::qwen35moe
