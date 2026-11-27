// The one cross-card operation of a tensor-parallel step: the sum of two partial rows.
//
// When every weight tensor is split on its input axis (placement.h, SplitAxis::Input), each span computes a
// partial sum over its own slice and the two partials must be added. The pair has no P2P link (PCIe 5.0 x8/x8),
// so a partial crosses as a device-to-host copy into pinned host memory and a host-to-device copy out of it: for
// one 2048-wide row that is 8 KB out and 8 KB in per card, 32 KB of copies for the whole round.
//
// What decides whether this is fast is not the bytes but the count: a Qwen3.6 layer reduces 3 or 4 matmuls and
// its MoE block reduces 4 more, so a token is ~290 of these. They have to be graph nodes that overlap the
// cards' own work, not host-issued copies the host then waits on.
//
// CAPTURE LEGALITY. Each half is capture-legal on its own card: post() enqueues one device-to-host copy and
// reduce() one host-to-device copy plus one add kernel, all on the stream passed in and all on the current
// device — no host synchronisation, no blocking copy, no cudaSetDevice, no event operation. Capturing BOTH
// halves into one graph from one stream is not legal and is not attempted: a capture belongs to one device, and
// an event pair split across two graph launches does not order them
// (knowledge/lean-agent-flow/lessons_learned/20251125_cross-device-graph-events.md). A captured token therefore
// supplies the cross-card edge itself, exactly as the MoE hop does (model/decode_graph.h):
//
//   post(card 0)  ->  child graph [ post(card 1); reduce(card 1) ]  ->  reduce(card 0)
//
// where the child graph is the second card's half captured in that card's own stream and spliced into the step
// graph (DecodeGraphCapture::splice / ::join). Outside a capture the same four calls run with their events:
// post_eager() on both cards, then reduce_eager() on both cards, in that order. The order matters and is why the
// eager handshake is four calls rather than one per card: a wait on an event that has not been recorded yet is a
// no-op, so a card that posted *and* reduced in one call would take in a slot the peer had not filled.
//
// One TwoCardSum serves every layer: the pinned slots are sized once, and a collective reuses slot `n % slots` so
// the peer may still be reading the slot of the round before.
#pragma once

#include <cstdint>
#include <string>

#include <cuda_runtime.h>

namespace ingine::arch::qwen35moe {

class TwoCardSum {
 public:
  TwoCardSum() = default;
  ~TwoCardSum();
  TwoCardSum(const TwoCardSum&) = delete;
  TwoCardSum& operator=(const TwoCardSum&) = delete;

  // `rows` is the widest block one call reduces (1 for decode, up to 8 for the verify block), `cols` the
  // activation width (HIDDEN, or a projection's output width), `slots` the pinned slots per direction. Allocates
  // pinned host staging on both directions and one device scratch block per card; switches the host thread's
  // device and restores it.
  bool init(int device0, int device1, int rows, int cols, int slots, std::string* error);
  void release();
  bool ready() const noexcept { return cols_ > 0; }
  int rows() const noexcept { return rows_; }
  int cols() const noexcept { return cols_; }
  int slots() const noexcept { return slots_; }

  // First half: `rows * cols` floats of this card's partial into the pinned slot. Enqueue-only, and the call
  // never changes the current device: it must be `card`'s, which it checks.
  cudaError_t post(int card, int slot, const float* partial, int rows, cudaStream_t stream);

  // Second half: take the peer's partial out of the slot and add it to `partial` in place. It must run after the
  // peer's post — the caller's graph edges in a capture, the event pair below when running eager.
  cudaError_t reduce(int card, int slot, float* partial, int rows, cudaStream_t stream);

  // Eager path, first half: post(), preceded by a wait for the peer to have taken this slot's previous content
  // and followed by a record that the slot is filled.
  cudaError_t post_eager(int card, int slot, const float* partial, int rows, cudaStream_t stream);

  // Eager path, second half: a wait for the peer's post, then reduce(), then a record that this card has taken
  // the peer's slot so the peer may fill it again. Enqueue all four calls of a round before draining either
  // stream: post_eager(0), post_eager(1), reduce_eager(0), reduce_eager(1).
  cudaError_t reduce_eager(int card, int slot, float* partial, int rows, cudaStream_t stream);

 private:
  static constexpr int kMaxSlots = 4;

  cudaError_t check_call(int card, int slot, int rows) const;

  int device_[2] = {-1, -1};
  int rows_ = 0;
  int cols_ = 0;
  int slots_ = 0;
  void* pinned_[2][kMaxSlots] = {};   // [sender card][slot]: the partial the sender put there
  float* scratch_[2] = {nullptr, nullptr};  // [receiving card]: the peer's partial, taken in
  cudaEvent_t sent_[2][kMaxSlots] = {};     // sender card: its partial is in pinned memory
  cudaEvent_t taken_[2][kMaxSlots] = {};    // receiving card: the sender may reuse its slot
};

}  // namespace ingine::arch::qwen35moe
