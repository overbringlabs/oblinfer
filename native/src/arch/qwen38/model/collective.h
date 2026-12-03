// The cross-card operation of the qwen38 tensor-parallel step: the zero-copy exchange ring.
//
// Every projection keeps full rows and half the columns on each span (placement.h), computes its partial
// against the replicated residual, and one round sums the pair. The pair has no P2P link (PCIe 5.0 x8/x8),
// so the payload crosses through mapped pinned host memory. What decides the cost is the count, not the
// bytes: a block is what pays a round (the system fence and the flag poll are PCIe round trips), so each
// half is one launch of one block per 12288 floats, and the host never enters a round.
//
// Each direction owns `slots` blocks of `cols` floats and two counters per block. The producer waits until
// TAKEN == POSTED (the peer read the block's previous content) before its write-through stores, and bumps
// POSTED when its last block is done; the consumer waits until POSTED != TAKEN, reads with cache-bypassing
// loads, and sets TAKEN = POSTED after its last read. No event, no host operation, no graph edge: each
// card's half is capture-legal on its own stream, and the cross-card ordering lives in the flags.
//
// Shape provenance: the ring form, the thread shape and the measurements are the qwen35moe pack's
// (model/collective.h, 5.4 us a round at 8 KB with three slots on supra); this copy carries only the
// summing round, because this pack's placement leaves no tensor output-split except lm_head, and the
// head's halves never cross (each card argmaxes its own vocab range on device and the step compares two
// host floats).
#pragma once

#include <cstdint>
#include <string>

#include <cuda_runtime.h>

namespace oblinfer::arch::qwen38 {

// One direction and slot of the ring, as a kernel sees it. `own`, `peer` and the four counters are device
// views of mapped host memory valid on both cards; `arrived` is device memory on the current card.
struct ExchangeSlot {
  float* own = nullptr;                     // this card's block of its direction's ring
  const float* peer = nullptr;              // the peer's block of its direction's ring
  volatile unsigned int* posted = nullptr;  // fills published on this card's direction
  volatile unsigned int* taken = nullptr;   // fills read on this card's direction (written by the peer)
  volatile unsigned int* peer_posted = nullptr;  // fills published on the peer's direction
  volatile unsigned int* peer_taken = nullptr;   // fills this card has read of the peer's direction
  unsigned int* arrived_pub = nullptr;           // per-launch publish block counter for this slot
  unsigned int* arrived_rel = nullptr;           // per-launch release block counter for this slot
};

class ExchangeRing {
 public:
  ExchangeRing() = default;
  ~ExchangeRing();
  ExchangeRing(const ExchangeRing&) = delete;
  ExchangeRing& operator=(const ExchangeRing&) = delete;

  // `cols` floats per direction per slot: the widest payload one round moves (this pack: the summed
  // gate/up block, 2 * INTERMEDIATE). `slots` blocks per direction; three hide a round of latency the
  // way the MoE pack measured. Allocates one mapped pinned buffer per direction, one mapped flag block
  // shared by both cards, and one device block counter per card; switches the host thread's device and
  // restores it.
  bool init(int device0, int device1, int cols, int slots = kDefaultSlots, std::string* error = nullptr);
  void release();
  bool ready() const noexcept { return cols_ > 0; }
  int cols() const noexcept { return cols_; }
  int slots() const noexcept { return slots_; }
  int device(int card) const noexcept { return device_[card]; }

  ExchangeSlot view(int card, int slot) const noexcept;

  // Both halves of a round in one launch per card: this card's `n`-float partial goes into its slot, then
  // the same kernel waits for the peer's fill, reads it out of host memory and adds it into `acc` (`acc`
  // may be `partial`). The current device must be `card`'s, which the call checks: silently writing the
  // other card's slot is the one failure this API cannot let through.
  cudaError_t post_sum(int card, int slot, const float* partial, float* acc, int n, cudaStream_t stream);
  // Half-width bf16 wire allreduce: packs 8 floats -> uint4 (16 B bf16) write-through over PCIe,
  // unpacks peer uint4 and accumulates into fp32 acc. Halves prefill PCIe wire traffic.
  cudaError_t post_sum_bf16(int card, int slot, const float* partial, float* acc, int n, cudaStream_t stream);
  // Fused decode allreduce + residual add + RMSNorm for HIDDEN=5120 (640 threads x 2 float4 = 5120 exact).
  // x += (partial + peer); norm_out = rms_norm(x, norm_w, eps). Kills 2 downstream launches per round.
  cudaError_t post_sum_add_rmsnorm(int card, int slot, const float* partial, float* x, const float* norm_w,
                                   float* norm_out, int n, float eps, cudaStream_t stream);
  // Batched fused allreduce + residual add + RMSNorm over n_rows of 5120 floats (verify rows 1..8).
  cudaError_t post_sum_add_rmsnorm_rows(int card, int slot, const float* partial, float* x, const float* norm_w,
                                        float* norm_out, int n_rows, float eps, cudaStream_t stream);
  // High-throughput pipelined DMA allreduce for large prefill payloads (PCIe DMA copy engines,
  // 4-way overlapped D2H||H2D in bf16).
  cudaError_t post_sum_bf16_dma(float* block0, float* block1, int n, cudaStream_t s0, cudaStream_t s1);

  static constexpr int kDefaultSlots = 3;

  // Host-side read of the flag block for the trace: out gets [direction][slot][posted, taken] for
  // all slots, 2*slots*2 values. Only valid while init()'d; a debug aid, not a step API.
  void flags_snapshot(unsigned int* out) const;

 private:
  static constexpr int kMaxSlots = 8;

  cudaError_t check_target(int card, int slot) const;

  int device_[2] = {-1, -1};
  int cols_ = 0;
  int slots_ = 0;
  float* slot_host_[2] = {nullptr, nullptr};  // [direction]: mapped pinned, slots * cols floats
  float* slot_dev_[2] = {nullptr, nullptr};   // the same addresses as the device sees them
  unsigned int* flags_host_ = nullptr;  // [direction][slot][posted, taken], mapped pinned
  unsigned int* flags_dev_ = nullptr;
  unsigned int* arrived_[2] = {nullptr, nullptr};  // [card]: one block counter per slot, device memory
  static constexpr int kDmaChunks = 4;
  void* dma_own_[2] = {nullptr, nullptr};
  void* dma_peer_[2] = {nullptr, nullptr};
  int dma_cap_ = 0;
  cudaEvent_t dma_ev_[2][kDmaChunks] = {};
  bool dma_ev_ready_ = false;
};

}  // namespace oblinfer::arch::qwen38
