// The cross-card operations of a tensor-parallel step.
//
// When every weight tensor is split on its input axis (placement.h, SplitAxis::Input), each span computes a
// partial sum over its own slice and the two partials must be added. When it is split on its output axis
// (SplitAxis::Output), each span owns whole output rows and the consumer must assemble the whole vector. The
// pair has no P2P link (PCIe 5.0 x8/x8), so both cross as host memory: 8 KB out and 8 KB in per card for one
// 2048-wide row.
//
// What decides whether this is fast is not the bytes but the count: a Qwen3.6 layer reduces 3 or 4 matmuls and
// its MoE block reduces 4 more, so a token is ~290 of these. They have to be kernel work that overlaps the
// cards' own, not host-issued copies the host then waits on.
//
// ============================================================================================================
// THE ZERO-COPY RING (ExchangeRing)
//
// The four-transfer round below measures 11.3 us at 8 KB on supra, 11.2 of it host time against 4.0 us of
// actual transfer: the host is in the round. The ring takes it out. Each direction gets one mapped pinned
// buffer of `slots` blocks. A producer writes its partial into its own block with write-through stores from its
// own kernel - the matmul epilogue, or the standalone post() launch - and the consumer reads the peer's block
// straight out of host memory and adds it inline. Ordering is two counters per direction and slot, both in the
// same mapped memory: the producer waits until TAKEN == POSTED (the previous content of the block has been
// read) before it stores, and bumps POSTED when its last block is done; the consumer waits until POSTED !=
// TAKEN, reads, and sets TAKEN = POSTED when its last block is done. No host operation is in a round, no event
// is recorded, and nothing is baked into a graph, so the same graph may be replayed any number of times: each
// replay advances the counters.
//
// CAPTURE LEGALITY AND ENQUEUE ORDER. Each call enqueues kernels on the stream it is given, on the current
// device only: no host synchronisation, no blocking copy, no cudaSetDevice, no event operation. One half is
// therefore capture-legal on its own card:
//
//   card 0 stream:  post(0, slot, ...)  ->  sum(0, slot, ...)     (or gather)
//   card 1 stream:  post(1, slot, ...)  ->  sum(1, slot, ...)
//
// The cross-card edge is the flag inside the kernels, not a graph edge, so the two halves need no child-graph
// splice: one step graph per card is enough, and either may be launched first. Capturing both halves into one
// graph is still illegal and is not attempted (a capture belongs to one device;
// lessons_learned/20261125_cross-device-graph-events.md). A kernel that writes the slot itself - the matmul's
// epilogue - calls exchange_acquire / exchange_publish around its stores instead of using post(), which removes
// the first launch of a half; the round is then the matmul plus one consumer launch per card.
//
// THREAD SHAPE. A block is what pays a round: it does the system fence and, while it waits, polls a flag over
// PCIe. So the block count is the cost, not the byte count. post / sum / gather / post_sum run one block (a few
// for a multi-row verify block), and a warp-per-row matmul epilogue that calls the helpers from every block
// measures two orders of magnitude worse at production width: 1536 blocks of 4-byte stores cost 233 us a round
// against 5.6 us for the single-launch post_sum on supra. Write the epilogue into device memory and let
// post_sum move it.
//
// SLOT OWNERSHIP. A slot is filled and read in pairs: post(card, slot) then sum(card, slot) (or gather). One
// slot belongs to one stream per card at a time; N slots let N rounds be in flight on N streams, and a
// producer's wait makes reuse safe however many rounds pass, because the wait is on the peer's read rather
// than on the round's position. Every block of a producer or consumer kernel must call its acquire/release pair
// exactly once (they contain __syncthreads), and a round's n is the producer's and the consumer's.
//
// THE STAGED PATH. The zero-copy ring above pays for a small round with a flag round trip, which is what makes
// it cheap at activation width, and for a large round with write-through stores into mapped host memory. Above a
// payload threshold the same ring therefore copies through the DMA engines instead: the producer's partial is
// already in device memory, one cudaMemcpyAsync D2H puts it in the pinned slot, the publish happens after the
// copy, and on the consumer side one H2D puts the peer's slot in a per-slot device scratch block that the add
// (or gather) then reads. The counters and the cross-card edge are unchanged - the copy is stream-ordered
// inside each half, so "TAKEN == POSTED before the overwrite" and "POSTED != TAKEN before the read" still hold -
// and memcpy nodes are capture-legal, so a half stays capturable on its own card exactly as before.
//
// WHERE THAT HELPS, measured (bench_exchange.cu, supra 2x RTX 5070 Ti, the decoder's own form: one post_sum a
// round, one stream a card, exact to 0.0 at every payload): the paths cross at 3 MB. Zero-copy wins below it -
// 26.3 us against 9.2 at 8 KB, 141.7 against 129.1 at 1 MB - and from 3 MB up the two tie: 353.0 against 351.1
// at 3 MB, 459.7 against 460.1 at 4 MB, 517.4 against 511.9 at the largest round. They tie because at those
// payloads a round on both cards is bound by the pair's copy ceiling, 39.5 GB/s of aggregate link traffic
// (measured, both cards copying at once), and the ring runs at 85-93% of it on either mechanism: the staged
// path's three counter launches and its local add cost about what its better copy rate saves. So the threshold
// is the crossover, and the mechanism never decides a prefill on this box - the bytes do.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include <cuda_runtime.h>

namespace oblinfer::arch::qwen35moe {

// --------------------------------------------------------------------------------------------- staged sum

// The four-transfer round: D2H into pinned host memory, H2D back out, one add kernel per card. Kept because
// the expert-parallel paths use it and because it is the reference the ring is measured against; the ring is
// the primitive for the tensor-parallel step.
//
// CAPTURE LEGALITY. Each half is capture-legal on its own card: post() enqueues one device-to-host copy and
// reduce() one host-to-device copy plus one add kernel, all on the stream passed in and all on the current
// device — no host synchronisation, no blocking copy, no cudaSetDevice, no event operation. Capturing BOTH
// halves into one graph from one stream is not legal and is not attempted: a capture belongs to one device, and
// an event pair split across two graph launches does not order them
// (knowledge/lean-agent-flow/lessons_learned/20261125_cross-device-graph-events.md). A captured token therefore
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

// ---------------------------------------------------------------------------------------- zero-copy ring

// The two counters of one direction and slot, and the two slot views, as a kernel sees them. `own`, `peer`,
// `posted`, `taken` and the two `peer_*` pointers are device views of mapped host memory and are valid on both
// cards; `arrived_pub`/`arrived_rel` are device memory on the current card, and are SEPARATE counters:
// a fused kernel publishes and releases in one launch, and if a fast block's release increment lands
// before a slow block's publish increment, a shared counter lets the release branch steal the publish's
// `done == gridDim.x` firing - the fill is never posted and both cards spin (measured: ~1/26 deep-prefill
// runs deadlocked with exactly this flag state). Two counters make each phase count only its own blocks.
struct ExchangeSlot {
  float* own = nullptr;                     // this card's block of its direction's ring
  const float* peer = nullptr;              // the peer's block of its direction's ring
  volatile unsigned int* posted = nullptr;  // fills published on this card's direction
  volatile unsigned int* taken = nullptr;   // fills read on this card's direction (written by the peer)
  volatile unsigned int* peer_posted = nullptr;  // fills published on the peer's direction
  volatile unsigned int* peer_taken = nullptr;   // fills this card has read of the peer's direction
  unsigned int* arrived_pub = nullptr;             // per-launch block counter, publish phase
  unsigned int* arrived_rel = nullptr;             // per-launch block counter, release phase
};

#if defined(__CUDACC__)

// Producer, before the first store: wait until the peer has read the slot's previous content. Every block of
// the producer kernel calls it; it contains a __syncthreads.
__device__ __forceinline__ void exchange_acquire(const ExchangeSlot& s) {
  if (threadIdx.x == 0) {
    const unsigned int have = *s.posted;
    while (*s.taken != have) __nanosleep(64);
  }
  __syncthreads();
  __threadfence_system();
}

// Producer, after the block's last store: count the block, and the last one publishes the fill. Every block
// calls it once, so the published fill means every block's stores are visible in host memory.
__device__ __forceinline__ void exchange_publish(const ExchangeSlot& s) {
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

// Consumer, before the first read: wait until a fill is waiting in the peer's slot. At most one is, because the
// peer's producer does not publish again until this direction's read is counted.
__device__ __forceinline__ void exchange_wait_peer(const ExchangeSlot& s) {
  if (threadIdx.x == 0) {
    const unsigned int have = *s.peer_taken;
    while (*s.peer_posted == have) __nanosleep(64);
  }
  __syncthreads();
  __threadfence_system();
}

// Consumer, after the block's last read: the peer may overwrite the slot.
__device__ __forceinline__ void exchange_release_peer(const ExchangeSlot& s) {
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

// A producer's epilogue store of one value: write-through, so the value is in host memory by the time the
// thread reaches exchange_publish's fence.
__device__ __forceinline__ void exchange_store(float* dst, float value) { __stwt(dst, value); }

#endif  // __CUDACC__

// The output-axis layout: card 0 owns output elements [begin[0], begin[0] + count[0]) and card 1 the next
// range, so a consumer assembles the whole vector instead of summing two partials. `total` is its width.
struct GatherShape {
  int total = 0;
  int begin[2] = {0, 0};
  int count[2] = {0, 0};
};

// The verify block's round, row by row. One row holds `groups` intervals in `out`, each `out_group` floats wide
// with the two cards' disjoint ranges at `begin[card]`/`count[card]` (a gather), and then a `sum_count`-float
// tail at `sum_begin` that is the same outputs on both cards (a sum). One card's payload is `rows` rows of
// `groups * count[card] + sum_count` floats, packed that way, so a row's intervals and its tail are contiguous.
//
// Why one round and not two: the MoE block's routed part is output-axis (each card owns whole rows of every
// expert, so the ranges are disjoint) while the shared expert stays input-axis (each card holds a partial over
// half of its input columns). Two rounds would cost two flag round trips a layer, which at verify width is more
// than the bytes saved.
struct GatherRows {
  int rows = 0;
  int groups = 0;
  int out_stride = 0;  // floats a row occupies in `out`
  int out_group = 0;   // floats an interval occupies in `out`
  int begin[2] = {0, 0};
  int count[2] = {0, 0};
  int sum_begin = 0;
  int sum_count = 0;
};

class ExchangeRing {
 public:
  ExchangeRing() = default;
  ~ExchangeRing();
  ExchangeRing(const ExchangeRing&) = delete;
  ExchangeRing& operator=(const ExchangeRing&) = delete;

  // Which mechanism a round uses. `Auto` picks by the round's payload of floats - staged at or above the
  // threshold, zero-copy below it - and is what the decoder runs; the two fixed values exist so the bench can
  // price both at every payload. A payload is one round's per-direction block: n for post/sum/post_sum, and
  // groups * max(count) for the gather forms.
  enum class Path { Auto, ZeroCopy, Staged };

  // Where the staged path stops losing: the measured crossover, 3 MB (see the note above). Below it the DMA
  // path's counter launches cost more than its copy rate saves; above it the two tie at the link's ceiling.
  static constexpr int kDefaultStagedFloats = 786432;

  // `cols` floats per direction per slot (the widest payload one call moves), `slots` blocks per direction.
  // Allocates one mapped pinned buffer per direction, one mapped flag block shared by both cards, one
  // device block counter per card and, for the staged path, one device scratch block per card and slot;
  // switches the host thread's device and restores it.
  bool init(int device0, int device1, int cols, int slots = kDefaultSlots, std::string* error = nullptr);
  void release();
  bool ready() const noexcept { return cols_ > 0; }
  int cols() const noexcept { return cols_; }
  int slots() const noexcept { return slots_; }
  int device(int card) const noexcept { return device_[card]; }

  // Measurement knobs: the payload threshold, in floats, and the forced mechanism.
  int staged_floats() const noexcept { return staged_floats_; }
  void set_staged_floats(int floats) noexcept { staged_floats_ = floats > 0 ? floats : 1; }
  void set_path(Path path) noexcept { path_ = path; }
  Path path() const noexcept { return path_; }

  // What a matmul epilogue needs for one slot, or the four helpers above. Never switches the current device.
  ExchangeSlot view(int card, int slot) const noexcept;

  // Producer: one launch copies `n` floats of this card's partial into its slot and publishes the fill.
  // Enqueue-only; the current device must be `card`'s, which it checks.
  cudaError_t post(int card, int slot, const float* partial, int n, cudaStream_t stream);

  // Consumer, in place: wait for the peer's fill, read it out of host memory and add it into `acc`.
  cudaError_t sum(int card, int slot, float* acc, int n, cudaStream_t stream);

  // Consumer, gather: wait for the peer's fill, write this card's own `count[card]` floats at
  // `out + begin[card]` and the peer's at `out + begin[peer]`. `own` is this card's device half.
  cudaError_t gather(int card, int slot, const float* own, const GatherShape& shape, float* out,
                     cudaStream_t stream);

  // Both halves in one launch: the partial goes into this card's slot, then the same kernel waits for the
  // peer's fill, reads it out of host memory and adds it into `acc` (`acc` may be `partial`). One launch per
  // card per round, and the cheapest form when the local result is a device block rather than an epilogue.
  cudaError_t post_sum(int card, int slot, const float* partial, float* acc, int n, cudaStream_t stream);
  // Half-width wire variant of post_sum: packs partials as bf16 (16-byte uint4 stores/loads over PCIe) and
  // accumulates into fp32 `acc`. Halves prefill PCIe wire traffic on large payloads.
  cudaError_t post_sum_bf16(int card, int slot, const float* partial, float* acc, int n, cudaStream_t stream);
  // Fused decode allreduce + residual add + RMSNorm: x += (partial + peer), norm_out = rms_norm(x, norm_w, eps).
  // Requires n == 2048 (single 1024-thread block, 2 floats/thread); kills two downstream kernel launches per round.
  cudaError_t post_sum_add_rmsnorm(int card, int slot, const float* partial, float* x, const float* norm_w,
                                   float* norm_out, int n, float eps, cudaStream_t stream);
  // Batched fused allreduce + residual add + RMSNorm over n rows of 2048 floats (1..8 verify rows).
  cudaError_t post_sum_add_rmsnorm_rows(int card, int slot, const float* partial, float* x, const float* norm_w,
                                        float* norm_out, int n_rows, float eps, cudaStream_t stream);
  cudaError_t post_gather(int card, int slot, const float* own, const GatherShape& shape, float* out,
                          cudaStream_t stream);
  // The same round for a payload that is `groups` intervals of `stride` floats: this card holds [groups] blocks of
  // its own `count[card]` floats, one per interval, and both cards end with every interval whole in `out`. The
  // routed experts' gate/up block is sixteen such intervals — the eight selected experts' gate rows, then their
  // up rows — which one contiguous range per card cannot express.
  cudaError_t post_gather_blocks(int card, int slot, const float* own, int groups, int stride,
                                 const GatherShape& shape, float* out, cudaStream_t stream);
  // The verify block's MoE round, `rows` rows of `groups` intervals plus a summed tail: the routed experts'
  // intervals are disjoint between the cards and the shared expert's tail is a partial on each. `own` is this
  // card's packed payload, `rows * (groups * count[card] + sum_count)` floats. Both cards end with `out` whole and
  // the tail added in the same order a post_sum would (`own + peer`).
  cudaError_t post_gather_sum_rows(int card, int slot, const float* own, const GatherRows& shape, float* out,
                                   cudaStream_t stream);

  static constexpr int kDefaultSlots = 3;

 private:
  static constexpr int kMaxSlots = 8;

  cudaError_t check_target(int card, int slot) const;
  // The staged halves: the producer's acquire, D2H and publish (the fused forms append the consumer's wait to
  // the same aux launch), and the consumer's H2D of the peer's slot into this card's scratch. The add or gather
  // that follows the H2D ends with exchange_release_peer.
  cudaError_t stage_produce(int card, int slot, const float* src, int floats, bool and_wait, cudaStream_t stream);
  cudaError_t stage_copy_in(int card, int slot, int floats, cudaStream_t stream);
  bool staged_round(int floats) const noexcept {
    if (path_ == Path::Staged) return true;
    if (path_ == Path::ZeroCopy) return false;
    return floats >= staged_floats_;
  }

  std::size_t slot_offset(int slot) const noexcept { return std::size_t(slot) * std::size_t(cols_); }

 public:
  // PR-2b PR-0 skew probe: a device histogram [spin cycles x 8 buckets, rounds] per card, written by the
  // poked bf16 kernel's block 0. nullptr (the default) costs one predicate per round. The bucket is set
  // thread-local by the chunk engine (round type x linear/full stage) and read at the round call.
  void set_spin_probe(int card, unsigned long long* probe) noexcept { spin_probe_[card] = probe; }
  const unsigned long long* spin_probe(int card) const noexcept { return spin_probe_[card]; }
  static void set_spin_bucket(int b) noexcept { tl_spin_bucket_ = b; }

 private:
  unsigned long long* spin_probe_[2] = {nullptr, nullptr};
  inline static thread_local int tl_spin_bucket_ = 0;

  int device_[2] = {-1, -1};
  int cols_ = 0;
  int slots_ = 0;
  int staged_floats_ = kDefaultStagedFloats;
  Path path_ = Path::Auto;
  float* slot_host_[2] = {nullptr, nullptr};  // [direction]: mapped pinned, slots * cols floats
  float* slot_dev_[2] = {nullptr, nullptr};   // the same addresses as the device sees them
  unsigned int* flags_host_ = nullptr;  // [direction][slot][posted, taken], mapped pinned
  unsigned int* flags_dev_ = nullptr;
  unsigned int* arrived_[2] = {nullptr, nullptr};     // [card]: one block counter per slot, device memory
  // [card][slot]: the peer's staged payload, taken in, `cols` floats each. The decoder's ring is sized for its
  // largest round, the prefill chunk's MoE stage (kChunkMoeWidth * kPrefillRows = 1,179,648 floats), so a card
  // holds 4.5 MiB per slot here.
  float* scratch_[2][kMaxSlots] = {};
};

}  // namespace oblinfer::arch::qwen35moe
