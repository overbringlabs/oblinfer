// Cross-card partial exchange bench for the tensor-parallel step
// (knowledge/lean-agent-flow/plans/20261127_qwen36-tensor-parallel.md).
//
// A tensor-parallel decode reduces one activation block per matmul: a Qwen3.6 layer reduces 3-4 matmuls and its
// MoE block 4 more, so a token is ~170-290 rounds of 8-48 KB across two cards with no P2P link. Today that is
// TwoCardSum (model/collective.h): D2H into pinned host memory, H2D back out, one add kernel per card, 16.24 us
// eager and 25.47 us captured. This bench prices the alternatives on the same box, in one harness, so the
// exchange that decides the architecture is chosen by measurement.
//
// Variants. Every variant is timed over `rounds` rounds after a warm-up, and every timed round is checked
// against a host reference of that round's own inputs, so a fast-but-wrong variant cannot win.
//
//   v1  today: TwoCardSum's eager path - 2 D2H + 2 H2D + 2 add kernels + 4 events per round.
//   v2  D2H-only ring, host-ordered: one kernel per card writes its partial into its half of a mapped host ring
//       (fire and forget), then the consumer kernel reads the peer's half straight out of host memory over
//       PCIe and adds it. No H2D, no separate add kernel; the host records one event and enqueues one wait per
//       card for the cross-card edge. It has no acknowledgement, so with one slot the peer can fill the slot
//       before the other card has read it: its own exactness check fails on roughly one run in three at 8 KB.
//       That is the defect the ring's TAKEN counter exists to remove; v2 is kept as the reference it was.
//   v3  v2 with device-side ordering: the consumer spins on a tag published in the ring, so the host enqueues
//       no event operation at all.
//   v4  zerocopy fused: a single mapped buffer, one kernel per card that writes its own half, publishes its
//       tag, spins for the peer's tag, reads the peer's half and writes local + peer. One launch per card, no
//       events, no host operation after the launches.
//   v5  v4 with `depth` ring slots on `depth` streams per card, so consecutive rounds overlap: the pipeline
//       question for a layer whose q/k/v partials are independent.
//   v6  the shipped primitive, ExchangeRing (model/collective.h): one post launch and one sum launch per card,
//       both mapped host memory and device-side counters, no event and no host operation in the round.
//   v7  the same ring used as a gather: each card posts its half of the output and the consumer assembles.
//   v8  the same ring, forced onto its DMA-staged path: the producer's device partial is copied D2H into the
//       pinned slot, the consumer H2Ds the peer's slot into a device scratch and adds it there.
//   v9  the staged path used as a gather.  v10 is the ring's Auto choice at this payload.
//   v11/v12  the decoder's own form: one post_sum launch per card, zero-copy and staged.
//   capture  one half of a round, captured on its own card and instantiated (never executed): the graph gate.
//   floor  the pure cudaMemcpyAsync cost of one D2H and one H2D of the same block through pinned memory, and
//       one NCCL all-reduce over the pair when NCCL is available. Both are references, not candidates.
//
// Payloads are the fused bucket of the split model: 2048 floats (8 KB, one activation row), 8192 (32 KB) and
// 12288 (48 KB). The production section at the end prices the shape the engine actually runs: a GEMV-like
// kernel at 2048 output rows against 2048 input columns, FP8 and NVFP4, whose producer is either the matmul's
// own epilogue or a second post launch - and the exchange on top of it. Its inputs make every partial sum an
// exact multiple of 1/8, so its max|diff| is exact like the rest.
//
//   bench_exchange [payload_bytes|0=all] [rounds] [name-filter]
//
// Exits 77 on any device other than two sm_120 cards, like the other GPU benches here.

#include "arch/qwen35moe/model/collective.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(BENCH_EXCHANGE_NCCL)
#include <nccl.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using oblinfer::arch::qwen35moe::ExchangeRing;
using oblinfer::arch::qwen35moe::ExchangeSlot;
using oblinfer::arch::qwen35moe::GatherShape;
using oblinfer::arch::qwen35moe::TwoCardSum;

constexpr int kThreads = 1024;
constexpr int kSlots = 4;        // ring slots and distinct input sets (TwoCardSum allows at most four)
constexpr int kMaxRounds = 512;  // one output buffer per timed round, so every round is checked
constexpr int kWarmup = 16;
constexpr int kStreams = 3;      // per card, for the ring-depth variant

#define CK(x)                                                                                                  \
  do {                                                                                                         \
    cudaError_t e_ = (x);                                                                                      \
    if (e_ != cudaSuccess) {                                                                                   \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                  \
      std::exit(1);                                                                                            \
    }                                                                                                          \
  } while (0)

// ---- inputs ---------------------------------------------------------------------------------------------
// Every value is a multiple of 1/8 with magnitude <= 1.125, so a round's sum is exact in fp32 whatever the
// order of the adds: the reference check is exact, not approximate.
float host_value(int card, int set, int j) {
  return 0.125f * static_cast<float>(1 + ((j * (set + 3) + 5 * card) % 9));
}

float host_ref(int set, int j) { return host_value(0, set, j) + host_value(1, set, j); }

// ---- device kernels -------------------------------------------------------------------------------------

// Reads of the peer's half must not be served from a cache: the peer wrote system memory through PCIe.
__device__ __forceinline__ float4 ld_peer(const float* p) {
  return __ldcv(reinterpret_cast<const float4*>(p));
}

// Write-through, so the half is in system memory when the fence below is reached.
__device__ __forceinline__ void st_host(float* p, float4 v) {
  __stwt(reinterpret_cast<float4*>(p), v);
}

// Producer: this card's partial into its half of the host ring, then publish the round's tag.
__global__ __launch_bounds__(kThreads) void post_partial(const float* __restrict__ local, float* host_half,
                                                         volatile int* flag, int n, int tag) {
  const int stride = gridDim.x * blockDim.x * 4;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n; i += stride) {
    st_host(host_half + i, *reinterpret_cast<const float4*>(local + i));
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) *flag = tag;
}

// Consumer whose ordering the host already enqueued: one event wait in front of this launch.
__global__ __launch_bounds__(kThreads) void sum_peer(const float* __restrict__ local, const float* host_peer,
                                                     float* __restrict__ out, int n) {
  __threadfence_system();
  const int stride = gridDim.x * blockDim.x * 4;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n; i += stride) {
    const float4 a = *reinterpret_cast<const float4*>(local + i);
    const float4 b = ld_peer(host_peer + i);
    *reinterpret_cast<float4*>(out + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  }
}

// Consumer that waits on the peer's tag itself, so the host never enqueues a synchronisation.
__global__ __launch_bounds__(kThreads) void sum_peer_spin(const float* __restrict__ local, const float* host_peer,
                                                          volatile int* flag, float* __restrict__ out, int n,
                                                          int tag) {
  if (threadIdx.x == 0) {
    while (*flag != tag) __nanosleep(64);
  }
  __syncthreads();
  __threadfence_system();
  const int stride = gridDim.x * blockDim.x * 4;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n; i += stride) {
    const float4 a = *reinterpret_cast<const float4*>(local + i);
    const float4 b = ld_peer(host_peer + i);
    *reinterpret_cast<float4*>(out + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  }
}

// v4/v5: one launch per card does the whole round - publish, wait, read the peer, add.
__global__ __launch_bounds__(kThreads) void fused_exchange(const float* __restrict__ local, float* host_own,
                                                           const float* host_peer, volatile int* own_flag,
                                                           volatile int* peer_flag, float* __restrict__ out, int n,
                                                           int tag) {
  const int stride = gridDim.x * blockDim.x * 4;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n; i += stride) {
    st_host(host_own + i, *reinterpret_cast<const float4*>(local + i));
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) *own_flag = tag;

  if (threadIdx.x == 0) {
    while (*peer_flag != tag) __nanosleep(64);
  }
  __syncthreads();
  __threadfence_system();
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n; i += stride) {
    const float4 a = *reinterpret_cast<const float4*>(local + i);
    const float4 b = ld_peer(host_peer + i);
    *reinterpret_cast<float4*>(out + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  }
}

// v4b/v5b: fused round with the CONSUMER-side all-thread fence folded away (the trim candidate from
// reviews/20261201 L13: collective.cu :54/:78 are fences after a spin, before uncached cv loads that
// cannot be prefetched stale; the producer-side fence stays — it orders the __stwt stores before the
// flag store). Difference v4-v4b prices the trim per round; model rounds are 3 x 64 per token.
__global__ __launch_bounds__(kThreads) void fused_exchange_trim(const float* __restrict__ local, float* host_own,
                                                                const float* host_peer, volatile int* own_flag,
                                                                volatile int* peer_flag, float* __restrict__ out,
                                                                int n, int tag) {
  const int stride = gridDim.x * blockDim.x * 4;
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n; i += stride) {
    st_host(host_own + i, *reinterpret_cast<const float4*>(local + i));
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) *own_flag = tag;

  if (threadIdx.x == 0) {
    while (*peer_flag != tag) __nanosleep(64);
  }
  __syncthreads();
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n; i += stride) {
    const float4 a = *reinterpret_cast<const float4*>(local + i);
    const float4 b = ld_peer(host_peer + i);
    *reinterpret_cast<float4*>(out + i) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  }
}

// ---- state ----------------------------------------------------------------------------------------------
struct Row {
  std::string name;
  std::string sync;  // what the round needs from the host: "events", "launches", "none"
  double gpu_us = -1.0;
  double host_us = -1.0;
  double max_diff = -1.0;
  double gbs = -1.0;  // round traffic (a payload each way) over the timed round, -1 when not a round
  bool pass = false;
};

struct State {
  int dev[2] = {0, 1};
  int n = 0;
  int bytes = 0;
  int rounds = 0;
  int tag = 0;

  float* in[2][kSlots] = {};
  float* out[2][kMaxRounds] = {};
  float* warm[2] = {};
  cudaStream_t stream[2][kStreams] = {};
  cudaEvent_t sent[2][kSlots] = {};

  float* ring_host = nullptr;  // [slot][card] halves of n floats
  float* ring_dev = nullptr;
  int* flag_host = nullptr;  // [slot][card]
  int* flag_dev = nullptr;

  TwoCardSum today;
  ExchangeRing ring;

  float* half(int card, int slot) const { return ring_dev + std::size_t(slot * 2 + card) * n; }
  volatile int* flag(int card, int slot) const { return reinterpret_cast<volatile int*>(flag_dev + slot * 2 + card); }
  int src(int r) const { return r % kSlots; }  // the input set a round reads
};

void release_state(State& s) {
  int current = 0;
  cudaGetDevice(&current);
  s.today.release();
  s.ring.release();
  for (int c = 0; c < 2; ++c) {
    cudaSetDevice(s.dev[c]);
    for (int k = 0; k < kSlots; ++k) {
      if (s.in[c][k]) cudaFree(s.in[c][k]);
      s.in[c][k] = nullptr;
      if (s.sent[c][k]) cudaEventDestroy(s.sent[c][k]);
      s.sent[c][k] = nullptr;
    }
    for (int r = 0; r < kMaxRounds; ++r) {
      if (s.out[c][r]) cudaFree(s.out[c][r]);
      s.out[c][r] = nullptr;
    }
    if (s.warm[c]) cudaFree(s.warm[c]);
    s.warm[c] = nullptr;
    for (int j = 0; j < kStreams; ++j) {
      if (s.stream[c][j]) cudaStreamDestroy(s.stream[c][j]);
      s.stream[c][j] = nullptr;
    }
  }
  if (s.ring_host) cudaFreeHost(s.ring_host);
  s.ring_host = s.ring_dev = nullptr;
  if (s.flag_host) cudaFreeHost(s.flag_host);
  s.flag_host = s.flag_dev = nullptr;
  cudaSetDevice(current);
}

bool init_state(State& s, int n, int rounds, std::string* error) {
  s.n = n;
  s.bytes = n * 4;
  s.rounds = std::min(rounds, kMaxRounds);
  if (s.rounds < 1) {
    *error = "rounds must be positive";
    return false;
  }

  // One mapped host buffer serves v2-v5: slot s, card c's half at (s * 2 + c) * n. Under UVA the same address
  // is a device pointer on both cards, which is what makes a peer read a plain load.
  const std::size_t ring_bytes = std::size_t(kSlots) * 2 * std::size_t(n) * sizeof(float);
  if (cudaHostAlloc(reinterpret_cast<void**>(&s.ring_host), ring_bytes,
                    cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
    *error = "mapped host ring allocation failed";
    return false;
  }
  if (cudaHostAlloc(reinterpret_cast<void**>(&s.flag_host), std::size_t(kSlots) * 2 * sizeof(int),
                    cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
    *error = "mapped host flag allocation failed";
    return false;
  }
  std::memset(s.ring_host, 0, ring_bytes);
  for (int i = 0; i < kSlots * 2; ++i) s.flag_host[i] = 0;
  if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&s.ring_dev), s.ring_host, 0) != cudaSuccess ||
      cudaHostGetDevicePointer(reinterpret_cast<void**>(&s.flag_dev), s.flag_host, 0) != cudaSuccess) {
    *error = "mapped host memory has no device alias";
    return false;
  }

  std::vector<float> staging(n);
  for (int c = 0; c < 2; ++c) {
    if (cudaSetDevice(s.dev[c]) != cudaSuccess) {
      *error = "cannot select device " + std::to_string(s.dev[c]);
      return false;
    }
    for (int k = 0; k < kSlots; ++k) {
      for (int j = 0; j < n; ++j) staging[j] = host_value(c, k, j);
      if (cudaMalloc(reinterpret_cast<void**>(&s.in[c][k]), std::size_t(n) * sizeof(float)) != cudaSuccess) {
        *error = "input allocation failed";
        return false;
      }
      if (cudaMemcpy(s.in[c][k], staging.data(), s.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        *error = "input upload failed";
        return false;
      }
    }
    for (int r = 0; r < kMaxRounds; ++r) {
      if (cudaMalloc(reinterpret_cast<void**>(&s.out[c][r]), std::size_t(n) * sizeof(float)) != cudaSuccess) {
        *error = "output allocation failed";
        return false;
      }
    }
    if (cudaMalloc(reinterpret_cast<void**>(&s.warm[c]), std::size_t(n) * sizeof(float)) != cudaSuccess) {
      *error = "warm-up allocation failed";
      return false;
    }
    for (int j = 0; j < kStreams; ++j) {
      if (cudaStreamCreateWithFlags(&s.stream[c][j], cudaStreamNonBlocking) != cudaSuccess) {
        *error = "stream creation failed";
        return false;
      }
    }
    for (int k = 0; k < kSlots; ++k) {
      if (cudaEventCreateWithFlags(&s.sent[c][k], cudaEventDisableTiming) != cudaSuccess) {
        *error = "event creation failed";
        return false;
      }
    }
  }
  if (!s.today.init(s.dev[0], s.dev[1], 1, n, kSlots, error)) return false;
  if (!s.ring.init(s.dev[0], s.dev[1], n, ExchangeRing::kDefaultSlots, error)) return false;
  return true;
}

// v1 adds the peer into the block in place, so its output buffer has to start as this card's own partial. Every
// other variant writes its output from scratch, and zeroing makes a round that never ran show up as a diff.
void prepare_outputs(State& s, bool in_place) {
  std::vector<float> staging(s.n);
  for (int c = 0; c < 2; ++c) {
    CK(cudaSetDevice(s.dev[c]));
    for (int r = 0; r < s.rounds; ++r) {
      float* out = s.out[c][r];
      if (!in_place) {
        CK(cudaMemset(out, 0, s.bytes));
        continue;
      }
      const int set = s.src(r);
      for (int j = 0; j < s.n; ++j) staging[j] = host_value(c, set, j);
      CK(cudaMemcpy(out, staging.data(), s.bytes, cudaMemcpyHostToDevice));
    }
    const int set = s.src(0);
    if (in_place) {
      for (int j = 0; j < s.n; ++j) staging[j] = host_value(c, set, j);
      CK(cudaMemcpy(s.warm[c], staging.data(), s.bytes, cudaMemcpyHostToDevice));
    } else {
      CK(cudaMemset(s.warm[c], 0, s.bytes));
    }
  }
}

// What a variant's output should hold: the sum of the two cards' partials, or - for the gather - the
// concatenation of card 0's half and card 1's half.
enum class Ref { Sum, Gather };

double max_diff_from_reference(State& s, Ref ref) {
  std::vector<float> got(s.n);
  double worst = 0.0;
  const int half = s.n / 2;
  for (int c = 0; c < 2; ++c) {
    CK(cudaSetDevice(s.dev[c]));
    for (int r = 0; r < s.rounds; ++r) {
      CK(cudaMemcpy(got.data(), s.out[c][r], s.bytes, cudaMemcpyDeviceToHost));
      const int set = s.src(r);
      for (int j = 0; j < s.n; ++j) {
        const float want = ref == Ref::Sum ? host_ref(set, j)
                                           : host_value(j < half ? 0 : 1, set, j < half ? j : j - half);
        worst = std::max(worst, double(std::fabs(got[j] - want)));
      }
    }
  }
  return worst;
}

// One variant run: warm-up, then `rounds` timed rounds, then the reference check over every timed round.
// `enqueue` gets (round, ring slot, stream index, tag, this card's output, peer card's output) and is expected to
// pass `s.out[0][round]` / `s.out[1][round]` for timed rounds. `round_bytes` is one round's traffic through one
// card's link, for the GB/s column: two payloads for a sum (one out, one in), one for a gather (each card posts
// its own half and takes the peer's).
template <typename Enqueue>
Row run_variant(State& s, const char* name, const char* sync, int depth, int streams, bool in_place, Ref ref,
                double round_bytes, Enqueue&& enqueue) {
  Row row{name, sync};
  prepare_outputs(s, in_place);

  for (int r = 0; r < kWarmup; ++r) enqueue(r, 0, 0, ++s.tag, s.warm[0], s.warm[1]);

  cudaEvent_t t0[2][kStreams], t1[2][kStreams];
  for (int c = 0; c < 2; ++c) {
    CK(cudaSetDevice(s.dev[c]));
    for (int j = 0; j < streams; ++j) {
      CK(cudaEventCreate(&t0[c][j]));
      CK(cudaEventCreate(&t1[c][j]));
      CK(cudaEventRecord(t0[c][j], s.stream[c][j]));
    }
  }

  const auto host0 = std::chrono::steady_clock::now();
  for (int r = 0; r < s.rounds; ++r) {
    const int idx = r % streams;
    enqueue(r, r % depth, idx, ++s.tag, s.out[0][r], s.out[1][r]);
  }
  const auto host1 = std::chrono::steady_clock::now();

  double ms = 0.0;
  for (int c = 0; c < 2; ++c) {
    CK(cudaSetDevice(s.dev[c]));
    for (int j = 0; j < streams; ++j) {
      CK(cudaEventRecord(t1[c][j], s.stream[c][j]));
      CK(cudaEventSynchronize(t1[c][j]));
      float pair_ms = 0.0f;
      CK(cudaEventElapsedTime(&pair_ms, t0[c][j], t1[c][j]));
      ms = std::max(ms, double(pair_ms));
      cudaEventDestroy(t0[c][j]);
      cudaEventDestroy(t1[c][j]);
    }
  }

  row.gpu_us = ms * 1000.0 / s.rounds;
  row.host_us = std::chrono::duration<double, std::micro>(host1 - host0).count() / s.rounds;
  row.gbs = round_bytes / row.gpu_us / 1000.0;
  row.max_diff = max_diff_from_reference(s, ref);
  row.pass = row.max_diff == 0.0;
  return row;
}

// v1: the shipped primitive, eager. Two halves interleaved the way the decoder issues them.
Row run_today(State& s, int depth, const char* label) {
  return run_variant(s, label, "events", depth, 1, true, Ref::Sum, 2.0 * s.bytes,
                     [&](int r, int slot, int, int, float* o0, float* o1) {
    (void)r;
    CK(cudaSetDevice(s.dev[0]));
    CK(s.today.post_eager(0, slot, o0, 1, s.stream[0][0]));
    CK(cudaSetDevice(s.dev[1]));
    CK(s.today.post_eager(1, slot, o1, 1, s.stream[1][0]));
    CK(cudaSetDevice(s.dev[0]));
    CK(s.today.reduce_eager(0, slot, o0, 1, s.stream[0][0]));
    CK(cudaSetDevice(s.dev[1]));
    CK(s.today.reduce_eager(1, slot, o1, 1, s.stream[1][0]));
  });
}

// v2: kernel D2H into the mapped ring, one event per card carries the cross-card edge, consumer reads the
// peer's half out of host memory and adds it in place of a separate add kernel.
Row run_event_ring(State& s, int depth) {
  return run_variant(s, "v2 d2h ring, host event", "events", depth, 1, false, Ref::Sum, 2.0 * s.bytes,
                     [&](int r, int slot, int, int tag, float* o0, float* o1) {
                       const int set = s.src(r);
                       CK(cudaSetDevice(s.dev[0]));
                       post_partial<<<1, kThreads, 0, s.stream[0][0]>>>(s.in[0][set], s.half(0, slot),
                                                                       s.flag(0, slot), s.n, tag);
                       CK(cudaEventRecord(s.sent[0][slot], s.stream[0][0]));
                       CK(cudaSetDevice(s.dev[1]));
                       post_partial<<<1, kThreads, 0, s.stream[1][0]>>>(s.in[1][set], s.half(1, slot),
                                                                       s.flag(1, slot), s.n, tag);
                       CK(cudaEventRecord(s.sent[1][slot], s.stream[1][0]));
                       CK(cudaSetDevice(s.dev[0]));
                       CK(cudaStreamWaitEvent(s.stream[0][0], s.sent[1][slot], 0));
                       sum_peer<<<1, kThreads, 0, s.stream[0][0]>>>(s.in[0][set], s.half(1, slot), o0, s.n);
                       CK(cudaSetDevice(s.dev[1]));
                       CK(cudaStreamWaitEvent(s.stream[1][0], s.sent[0][slot], 0));
                       sum_peer<<<1, kThreads, 0, s.stream[1][0]>>>(s.in[1][set], s.half(0, slot), o1, s.n);
                     });
}

// v3: the same two kernels, but the consumer spins on the ring tag, so the round has no host-issued wait.
Row run_flag_ring(State& s, int depth) {
  return run_variant(s, "v3 d2h ring, device flag", "none", depth, 1, false, Ref::Sum, 2.0 * s.bytes,
                     [&](int r, int slot, int, int tag, float* o0, float* o1) {
                       const int set = s.src(r);
                       CK(cudaSetDevice(s.dev[0]));
                       post_partial<<<1, kThreads, 0, s.stream[0][0]>>>(s.in[0][set], s.half(0, slot),
                                                                       s.flag(0, slot), s.n, tag);
                       sum_peer_spin<<<1, kThreads, 0, s.stream[0][0]>>>(s.in[0][set], s.half(1, slot),
                                                                        s.flag(1, slot), o0, s.n, tag);
                       CK(cudaSetDevice(s.dev[1]));
                       post_partial<<<1, kThreads, 0, s.stream[1][0]>>>(s.in[1][set], s.half(1, slot),
                                                                       s.flag(1, slot), s.n, tag);
                       sum_peer_spin<<<1, kThreads, 0, s.stream[1][0]>>>(s.in[1][set], s.half(0, slot),
                                                                        s.flag(0, slot), o1, s.n, tag);
                     });
}

// v4/v5: one mapped buffer, one kernel per card, `depth` ring slots on `depth` streams.
Row run_zerocopy(State& s, int depth, const char* label) {
  return run_variant(s, label, "none", depth, depth, false, Ref::Sum, 2.0 * s.bytes,
                     [&](int r, int slot, int idx, int tag, float* o0, float* o1) {
                       const int set = s.src(r);
                       CK(cudaSetDevice(s.dev[0]));
                       fused_exchange<<<1, kThreads, 0, s.stream[0][idx]>>>(s.in[0][set], s.half(0, slot),
                                                                           s.half(1, slot), s.flag(0, slot),
                                                                           s.flag(1, slot), o0, s.n, tag);
                       CK(cudaSetDevice(s.dev[1]));
                       fused_exchange<<<1, kThreads, 0, s.stream[1][idx]>>>(s.in[1][set], s.half(1, slot),
                                                                           s.half(0, slot), s.flag(1, slot),
                                                                           s.flag(0, slot), o1, s.n, tag);
                     });
}

// v4b/v5b: same rounds, consumer-side fence trimmed (prices L13's fold per round).
Row run_zerocopy_trim(State& s, int depth, const char* label) {
  return run_variant(s, label, "none", depth, depth, false, Ref::Sum, 2.0 * s.bytes,
                     [&](int r, int slot, int idx, int tag, float* o0, float* o1) {
                       const int set = s.src(r);
                       CK(cudaSetDevice(s.dev[0]));
                       fused_exchange_trim<<<1, kThreads, 0, s.stream[0][idx]>>>(s.in[0][set], s.half(0, slot),
                                                                                s.half(1, slot), s.flag(0, slot),
                                                                                s.flag(1, slot), o0, s.n, tag);
                       CK(cudaSetDevice(s.dev[1]));
                       fused_exchange_trim<<<1, kThreads, 0, s.stream[1][idx]>>>(s.in[1][set], s.half(1, slot),
                                                                                s.half(0, slot), s.flag(1, slot),
                                                                                s.flag(0, slot), o1, s.n, tag);
                     });
}

// v6/v7 (zero-copy) and v8/v9 (DMA-staged), the shipped ExchangeRing. One post and one consumer launch per
// card, ordered by the ring's own counters in mapped host memory; the host does nothing inside the round. With
// `depth` slots on `depth` streams the producer's acknowledgement (the peer's read of the same slot) is depth
// rounds behind, so consecutive rounds overlap; at depth 1 it serialises the two cards' halves. `path` forces
// one mechanism so both are priced at every payload; Auto is what the decoder runs.
Row run_ring(State& s, int depth, bool gather, ExchangeRing::Path path, const char* mechanism) {
  GatherShape shape;
  shape.total = s.n;
  shape.begin[0] = 0;
  shape.count[0] = s.n / 2;
  shape.begin[1] = s.n / 2;
  shape.count[1] = s.n - s.n / 2;
  char name[96];
  const int id = path == ExchangeRing::Path::Staged ? (gather ? 9 : 8)
                 : path == ExchangeRing::Path::ZeroCopy ? (gather ? 7 : 6)
                                                        : 10;
  std::snprintf(name, sizeof name, "v%d ring post+%s %s D=%d", id, gather ? "gather" : "sum", mechanism, depth);
  s.ring.set_path(path);
  Row row = run_variant(s, name, "none", depth, depth, !gather, gather ? Ref::Gather : Ref::Sum,
                        gather ? double(s.bytes) : 2.0 * double(s.bytes),
                        [&](int r, int slot, int idx, int, float* o0, float* o1) {
                          const int set = s.src(r);
                          const int n = gather ? s.n / 2 : s.n;  // each card posts its own half of a gather
                          CK(cudaSetDevice(s.dev[0]));
                          CK(s.ring.post(0, slot, s.in[0][set], n, s.stream[0][idx]));
                          CK(gather ? s.ring.gather(0, slot, s.in[0][set], shape, o0, s.stream[0][idx])
                                    : s.ring.sum(0, slot, o0, s.n, s.stream[0][idx]));
                          CK(cudaSetDevice(s.dev[1]));
                          CK(s.ring.post(1, slot, s.in[1][set], n, s.stream[1][idx]));
                          CK(gather ? s.ring.gather(1, slot, s.in[1][set], shape, o1, s.stream[1][idx])
                                    : s.ring.sum(1, slot, o1, s.n, s.stream[1][idx]));
                        });
  s.ring.set_path(ExchangeRing::Path::Auto);
  return row;
}

// v11/v12: the decoder's own form - one post_sum launch per card, the payload already in device memory, so the
// round has no separate producer launch. This is what a prefill chunk issues.
Row run_ring_fused(State& s, ExchangeRing::Path path, const char* mechanism) {
  char name[96];
  const int id = path == ExchangeRing::Path::Staged ? 12 : 11;
  std::snprintf(name, sizeof name, "v%d ring post_sum %s D=1", id, mechanism);
  s.ring.set_path(path);
  Row row = run_variant(s, name, "none", 1, 1, true, Ref::Sum, 2.0 * s.bytes,
                        [&](int r, int slot, int, int, float* o0, float* o1) {
                          const int set = s.src(r);
                          CK(cudaSetDevice(s.dev[0]));
                          CK(s.ring.post_sum(0, slot, s.in[0][set], o0, s.n, s.stream[0][0]));
                          CK(cudaSetDevice(s.dev[1]));
                          CK(s.ring.post_sum(1, slot, s.in[1][set], o1, s.n, s.stream[1][0]));
                        });
  s.ring.set_path(ExchangeRing::Path::Auto);
  return row;
}

// The capture gate, per card: one half of a round has to be recordable on its own card - kernels and memcpy
// nodes are fine, a host synchronisation is not. The graph is instantiated and destroyed, never executed: a
// replay needs the peer's half to run beside it, which is the caller's splice (decode_graph.h) and not this
// bench's subject.
void run_capture_check(State& s, ExchangeRing::Path path, const char* mechanism) {
  bool ok = true;
  for (int c = 0; c < 2 && ok; ++c) {
    CK(cudaSetDevice(s.dev[c]));
    s.ring.set_path(path);
    cudaGraph_t graph = nullptr;
    CK(cudaStreamBeginCapture(s.stream[c][0], cudaStreamCaptureModeThreadLocal));
    const cudaError_t called = s.ring.post_sum(c, 0, s.in[c][0], s.out[c][0], s.n, s.stream[c][0]);
    const cudaError_t ended = cudaStreamEndCapture(s.stream[c][0], &graph);
    cudaGraphExec_t exec = nullptr;
    if (called != cudaSuccess || ended != cudaSuccess || !graph) {
      ok = false;
    } else if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
      ok = false;
    }
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
  }
  s.ring.set_path(ExchangeRing::Path::Auto);
  std::printf("  %-34s %-9s %s\n", (std::string("capture post_sum ") + mechanism).c_str(), "graph",
              ok ? "PASS" : "FAIL");
  std::fflush(stdout);
}

// The floor: one D2H and one H2D of the same block through pinned memory, and the D2H content checked against
// the same host reference so the floor is not a silent no-op.
Row run_copy_floor(State& s) {
  Row row{"floor 1x D2H + 1x H2D (pinned)", "memcpy", 0.0};
  void* pin = nullptr;
  CK(cudaHostAlloc(&pin, s.bytes, cudaHostAllocDefault));
  float* dev = nullptr;
  cudaEvent_t t0, t1;
  CK(cudaSetDevice(s.dev[0]));
  CK(cudaMalloc(reinterpret_cast<void**>(&dev), s.bytes));
  CK(cudaEventCreate(&t0));
  CK(cudaEventCreate(&t1));

  for (int i = 0; i < kWarmup; ++i) {
    CK(cudaMemcpyAsync(pin, s.in[0][0], s.bytes, cudaMemcpyDeviceToHost, s.stream[0][0]));
    CK(cudaMemcpyAsync(dev, pin, s.bytes, cudaMemcpyHostToDevice, s.stream[0][0]));
  }
  const auto host0 = std::chrono::steady_clock::now();
  CK(cudaEventRecord(t0, s.stream[0][0]));
  for (int i = 0; i < s.rounds; ++i) {
    CK(cudaMemcpyAsync(pin, s.in[0][0], s.bytes, cudaMemcpyDeviceToHost, s.stream[0][0]));
    CK(cudaMemcpyAsync(dev, pin, s.bytes, cudaMemcpyHostToDevice, s.stream[0][0]));
  }
  const auto host1 = std::chrono::steady_clock::now();
  CK(cudaEventRecord(t1, s.stream[0][0]));
  CK(cudaEventSynchronize(t1));
  float ms = 0.0f;
  CK(cudaEventElapsedTime(&ms, t0, t1));
  row.gpu_us = double(ms) * 1000.0 / s.rounds;
  row.host_us = std::chrono::duration<double, std::micro>(host1 - host0).count() / s.rounds;
  row.gbs = 2.0 * double(s.bytes) / row.gpu_us / 1000.0;

  // The last D2H landed in `pin` and the last H2D read it, so the copy path is exercised end to end.
  const float* got = static_cast<const float*>(pin);
  double worst = 0.0;
  for (int j = 0; j < s.n; ++j) worst = std::max(worst, double(std::fabs(got[j] - host_value(0, 0, j))));
  row.max_diff = worst;
  row.pass = worst == 0.0;

  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
  cudaFree(dev);
  cudaFreeHost(pin);
  return row;
}

// ---- production shape -----------------------------------------------------------------------------------
//
// The producers above are one block that writes what it computed from a device buffer. In the engine the
// producer is the matmul: a GEMV at the production width over the split weight plane, one warp per row as the
// shipped kernels are shaped, and its epilogue has to put the partial in the ring. Three forms are priced on
// the same weights, because the engine can run any of them:
//
//   local     the GEMV alone - the baseline a round is added to
//   post      the GEMV, then the ring's post launch and its consumer: two extra launches per card
//   epilogue  the GEMV's own epilogue writes each row straight into the slot (scattered 4-byte stores)
//   fused     the GEMV, then one ring launch per card that publishes and consumes (post_sum / post_gather)
//
// plus the consumer, sum or gather. The sum layout gives each card 1024 of the 2048 input columns and every
// row; the gather layout gives each card all 2048 columns and half the rows, which is what the output-axis
// split needs. Every weight is an e4m3/e2m1 code of one of {0, 0.5, 1, 1.5, 2, 3, 4, 6} and x is a power of
// two per column, so every partial sum is an exact multiple of 1/8 below 2^24: the checks are exact.

constexpr int kHidden = 2048;
constexpr int kProdBuckets[] = {2048, 4096, 8192, 9216, 12288};
constexpr int kProdForms = 4;

// Defined with the table above; declared here because the production rows use the same printer and filter.
void print_row(const Row& row);
bool wanted(const std::string& filter, const char* name);

// e4m3 codes of {0, 0.5, 1, 1.5, 2, 3, 4, 6}; the e2m1 code of a value is its index.
constexpr std::uint8_t kFp8Code[8] = {0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C};
constexpr float kWeightValue[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
constexpr float kXValue[4] = {1.0f, 0.5f, 0.25f, 2.0f};

int weight_index(int row, int col) { return (row * 7 + col * 3) % 8; }

// The checkpoint's two weight formats as kernels/quant/gemv.cu decodes them: one 16-bit word holds two e4m3
// codes (low byte first), one byte holds two e2m1 codes (even column low).
__device__ __forceinline__ uint32_t f16x2_from_e4m3x2(std::uint16_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}

__device__ __forceinline__ uint32_t f16x2_from_e2m1x2(std::uint8_t b) {
  uint32_t r;
  const std::uint32_t w = b;
  asm("{\n.reg .b8 b0, b1, b2, b3;\nmov.b32 {b0, b1, b2, b3}, %1;\ncvt.rn.f16x2.e2m1x2 %0, b0;\n}"
      : "=r"(r)
      : "r"(w));
  return r;
}

__device__ __forceinline__ float2 halves2(uint32_t h2) {
  const __half2 v = *reinterpret_cast<const __half2*>(&h2);
  return make_float2(__low2float(v), __high2float(v));
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

struct ProdGemv {
  const std::uint8_t* w = nullptr;
  const std::uint8_t* scales = nullptr;  // NVFP4 block scales; null for FP8
  const float* x = nullptr;
  float* y = nullptr;
  int rows = 0;
  int cols = 0;
};

// One warp per row, the shipped decode shape, with the optional ring epilogue: acquire after the dot product
// so the wait hides behind the compute, then the row's value to the device result and to the slot.
template <bool kNvfp4, bool kPost>
__global__ __launch_bounds__(256) void prod_gemv(ProdGemv a, ExchangeSlot slot) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  float acc = 0.0f;
  if (row < a.rows) {
    if (kNvfp4) {
      const int bytes = a.cols / 2;
      const std::uint8_t* w = a.w + std::size_t(row) * bytes;
      const std::uint8_t* s = a.scales + std::size_t(row) * (a.cols / 16);
      for (int j = lane; j < bytes; j += 32) {
        const float2 v = halves2(f16x2_from_e2m1x2(w[j]));
        const float block = halves2(f16x2_from_e4m3x2(s[j / 8])).x;
        acc += (v.x * a.x[2 * j] + v.y * a.x[2 * j + 1]) * block;
      }
    } else {
      const int pairs = a.cols / 2;
      const std::uint8_t* w = a.w + std::size_t(row) * a.cols;
      for (int j = lane; j < pairs; j += 32) {
        const std::uint16_t code = std::uint16_t(w[2 * j]) | (std::uint16_t(w[2 * j + 1]) << 8);
        const float2 v = halves2(f16x2_from_e4m3x2(code));
        acc += v.x * a.x[2 * j] + v.y * a.x[2 * j + 1];
      }
    }
    acc = warp_sum(acc);
  }
  if (kPost) exchange_acquire(slot);
  if (row < a.rows && lane == 0) {
    a.y[row] = acc;
    if (kPost) oblinfer::arch::qwen35moe::exchange_store(slot.own + row, acc);
  }
  if (kPost) exchange_publish(slot);
}

struct Plane {
  std::vector<std::uint8_t> w;
  std::vector<std::uint8_t> s;
};

void fill_plane(Plane& p, bool nvfp4, int row_begin, int rows, int col_begin, int cols) {
  const int row_bytes = nvfp4 ? cols / 2 : cols;
  p.w.assign(std::size_t(rows) * std::size_t(row_bytes), 0);
  for (int r = 0; r < rows; ++r) {
    std::uint8_t* row = p.w.data() + std::size_t(r) * std::size_t(row_bytes);
    if (!nvfp4) {
      // weight_index advances by 3 per column, so a row is an eight-byte pattern repeated.
      std::uint8_t pattern[8];
      for (int c = 0; c < 8; ++c) pattern[c] = kFp8Code[weight_index(row_begin + r, col_begin + c)];
      for (int c = 0; c < cols; c += 8) std::memcpy(row + c, pattern, 8);
    } else {
      // Two codes per byte and an advance of 6 per byte, so the byte pattern repeats every four.
      std::uint8_t pattern[4];
      for (int j = 0; j < 4; ++j) {
        const std::uint8_t lo = std::uint8_t(weight_index(row_begin + r, col_begin + 2 * j));
        const std::uint8_t hi = std::uint8_t(weight_index(row_begin + r, col_begin + 2 * j + 1));
        pattern[j] = std::uint8_t(lo | (hi << 4));
      }
      for (int j = 0; j < cols / 2; j += 4) std::memcpy(row + j, pattern, 4);
    }
  }
  if (nvfp4) p.s.assign(std::size_t(rows) * std::size_t(cols / 16), 0x38);  // block scale 1.0
}

// The whole row's dot product: the eight-column period repeats kHidden / 8 times, and every partial sum is exact.
std::vector<float> whole_reference(int rows) {
  std::vector<float> ref(static_cast<std::size_t>(rows));
  for (int r = 0; r < rows; ++r) {
    double one = 0.0;
    for (int c = 0; c < 8; ++c) one += double(kWeightValue[weight_index(r, c)]) * double(kXValue[c % 4]);
    ref[std::size_t(r)] = float(one * (kHidden / 8));
  }
  return ref;
}

struct Prod {
  int dev[2] = {0, 1};
  ExchangeRing ring;
  cudaStream_t stream[2][kStreams] = {};
  float* x[2] = {nullptr, nullptr};  // [card]: the replicated activation, kHidden floats
  // One result block per card and stream: with several rounds in flight the GEMV and the exchange of different
  // rounds must not share a buffer.
  float* y[2][kStreams] = {};
  float* out[2][kStreams] = {};
};

bool init_prod(Prod& p, std::string* error) {
  for (int c = 0; c < 2; ++c) {
    if (cudaSetDevice(p.dev[c]) != cudaSuccess) {
      *error = "cannot select device " + std::to_string(p.dev[c]);
      return false;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&p.x[c]), std::size_t(kHidden) * sizeof(float)) != cudaSuccess) {
      *error = "production buffer allocation failed";
      return false;
    }
    for (int j = 0; j < kStreams; ++j) {
      if (cudaMalloc(reinterpret_cast<void**>(&p.y[c][j]), std::size_t(kProdBuckets[4]) * sizeof(float)) !=
              cudaSuccess ||
          cudaMalloc(reinterpret_cast<void**>(&p.out[c][j]), std::size_t(kProdBuckets[4]) * sizeof(float)) !=
              cudaSuccess) {
        *error = "production buffer allocation failed";
        return false;
      }
    }
    std::vector<float> x(kHidden);
    for (int j = 0; j < kHidden; ++j) x[std::size_t(j)] = kXValue[j % 4];
    if (cudaMemcpy(p.x[c], x.data(), std::size_t(kHidden) * sizeof(float), cudaMemcpyHostToDevice) !=
        cudaSuccess) {
      *error = "activation upload failed";
      return false;
    }
    for (int j = 0; j < kStreams; ++j) {
      if (cudaStreamCreateWithFlags(&p.stream[c][j], cudaStreamNonBlocking) != cudaSuccess) {
        *error = "production stream creation failed";
        return false;
      }
    }
  }
  return p.ring.init(p.dev[0], p.dev[1], kProdBuckets[4], ExchangeRing::kDefaultSlots, error);
}

void release_prod(Prod& p) {
  int current = 0;
  cudaGetDevice(&current);
  p.ring.release();
  for (int c = 0; c < 2; ++c) {
    cudaSetDevice(p.dev[c]);
    if (p.x[c]) cudaFree(p.x[c]);
    p.x[c] = nullptr;
    for (int j = 0; j < kStreams; ++j) {
      if (p.y[c][j]) cudaFree(p.y[c][j]);
      if (p.out[c][j]) cudaFree(p.out[c][j]);
      p.y[c][j] = p.out[c][j] = nullptr;
      if (p.stream[c][j]) cudaStreamDestroy(p.stream[c][j]);
      p.stream[c][j] = nullptr;
    }
  }
  cudaSetDevice(current);
}

// form 0 local, 1 post launch, 2 GEMV epilogue, 3 fused publish-and-consume; the consumer follows 1, 2 and 3.
template <bool kNvfp4>
void prod_round(Prod& p, int card, cudaStream_t stream, int slot, const ProdGemv& a, int form, bool gather,
                const GatherShape& shape, float* out) {
  const int blocks = (a.rows + 7) / 8;
  if (form == 0) {
    prod_gemv<kNvfp4, false><<<blocks, 256, 0, stream>>>(a, ExchangeSlot{});
    return;
  }
  if (form == 3) {
    prod_gemv<kNvfp4, false><<<blocks, 256, 0, stream>>>(a, ExchangeSlot{});
    if (gather) {
      CK(p.ring.post_gather(card, slot, a.y, shape, out, stream));
    } else {
      CK(p.ring.post_sum(card, slot, a.y, a.y, a.rows, stream));
    }
    return;
  }
  if (form == 2) {
    prod_gemv<kNvfp4, true><<<blocks, 256, 0, stream>>>(a, p.ring.view(card, slot));
  } else {
    prod_gemv<kNvfp4, false><<<blocks, 256, 0, stream>>>(a, ExchangeSlot{});
    CK(p.ring.post(card, slot, a.y, a.rows, stream));
  }
  if (gather) {
    CK(p.ring.gather(card, slot, a.y, shape, out, stream));
  } else {
    CK(p.ring.sum(card, slot, a.y, a.rows, stream));
  }
}

template <typename Enqueue>
void prod_time(Prod& p, int rounds, int depth, double* gpu_us, double* host_us, Enqueue&& enqueue) {
  for (int r = 0; r < kWarmup; ++r) enqueue(r % depth);

  cudaEvent_t t0[2][kStreams], t1[2][kStreams];
  for (int c = 0; c < 2; ++c) {
    CK(cudaSetDevice(p.dev[c]));
    for (int j = 0; j < depth; ++j) {
      CK(cudaEventCreate(&t0[c][j]));
      CK(cudaEventCreate(&t1[c][j]));
      CK(cudaEventRecord(t0[c][j], p.stream[c][j]));
    }
  }
  const auto host0 = std::chrono::steady_clock::now();
  for (int r = 0; r < rounds; ++r) enqueue(r % depth);
  const auto host1 = std::chrono::steady_clock::now();

  double ms = 0.0;
  for (int c = 0; c < 2; ++c) {
    CK(cudaSetDevice(p.dev[c]));
    for (int j = 0; j < depth; ++j) {
      CK(cudaEventRecord(t1[c][j], p.stream[c][j]));
      CK(cudaEventSynchronize(t1[c][j]));
      float pair_ms = 0.0f;
      CK(cudaEventElapsedTime(&pair_ms, t0[c][j], t1[c][j]));
      ms = std::max(ms, double(pair_ms));
      cudaEventDestroy(t0[c][j]);
      cudaEventDestroy(t1[c][j]);
    }
  }
  *gpu_us = ms * 1000.0 / rounds;
  *host_us = std::chrono::duration<double, std::micro>(host1 - host0).count() / rounds;
}

double prod_diff(Prod& p, int width, bool gather, int form, const std::vector<float>& ref) {
  const int rows = width / 2;
  std::vector<float> first(std::size_t(width), 0.0f);
  std::vector<float> second(std::size_t(width), 0.0f);
  double worst = 0.0;
  if (gather) {
    for (int c = 0; c < 2; ++c) {
      CK(cudaSetDevice(p.dev[c]));
      CK(cudaMemcpy(first.data(), form == 0 ? p.y[c][0] : p.out[c][0], std::size_t(width) * sizeof(float),
                    cudaMemcpyDeviceToHost));
      // A local GEMV holds only this card's half, at output rows [c * rows, (c + 1) * rows).
      const int offset = form == 0 ? c * rows : 0;
      const int count = form == 0 ? rows : width;
      for (int r = 0; r < count; ++r) {
        worst = std::max(worst, double(std::fabs(first[std::size_t(r)] - ref[std::size_t(offset + r)])));
      }
    }
    return worst;
  }
  CK(cudaSetDevice(p.dev[0]));
  CK(cudaMemcpy(first.data(), p.y[0][0], std::size_t(width) * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaSetDevice(p.dev[1]));
  CK(cudaMemcpy(second.data(), p.y[1][0], std::size_t(width) * sizeof(float), cudaMemcpyDeviceToHost));
  for (int r = 0; r < width; ++r) {
    const float got = form == 0 ? first[std::size_t(r)] + second[std::size_t(r)] : first[std::size_t(r)];
    worst = std::max(worst, double(std::fabs(got - ref[std::size_t(r)])));
    if (form != 0) {
      worst = std::max(worst, double(std::fabs(second[std::size_t(r)] - ref[std::size_t(r)])));
    }
  }
  return worst;
}

void run_prod_combo(Prod& p, int width, bool nvfp4, bool gather, int rounds, const std::vector<float>& ref,
                    const std::string& filter) {
  const int rows = gather ? width / 2 : width;  // rows this card computes
  const int cols = gather ? kHidden : kHidden / 2;
  const char* dtype = nvfp4 ? "nvfp4" : "fp8";
  const char* layout = gather ? "gather" : "sum";

  Plane plane[2];
  std::uint8_t* w[2] = {nullptr, nullptr};
  std::uint8_t* s[2] = {nullptr, nullptr};
  for (int c = 0; c < 2; ++c) {
    const int row_begin = gather ? c * rows : 0;
    const int col_begin = gather ? 0 : c * cols;
    fill_plane(plane[c], nvfp4, row_begin, rows, col_begin, cols);
    CK(cudaSetDevice(p.dev[c]));
    CK(cudaMalloc(reinterpret_cast<void**>(&w[c]), plane[c].w.size()));
    CK(cudaMemcpy(w[c], plane[c].w.data(), plane[c].w.size(), cudaMemcpyHostToDevice));
    if (nvfp4) {
      CK(cudaMalloc(reinterpret_cast<void**>(&s[c]), plane[c].s.size()));
      CK(cudaMemcpy(s[c], plane[c].s.data(), plane[c].s.size(), cudaMemcpyHostToDevice));
    }
  }

  GatherShape shape;
  shape.total = width;
  shape.begin[0] = 0;
  shape.count[0] = gather ? rows : width;
  shape.begin[1] = gather ? rows : 0;
  shape.count[1] = gather ? width - rows : width;

  auto enqueue = [&](int form_id, int stream_index) {
    const int slot = stream_index % p.ring.slots();
    for (int c = 0; c < 2; ++c) {
      CK(cudaSetDevice(p.dev[c]));
      const ProdGemv a{w[c], s[c], p.x[c] + (gather ? 0 : c * cols), p.y[c][stream_index], rows, cols};
      if (nvfp4) {
        prod_round<true>(p, c, p.stream[c][stream_index], slot, a, form_id, gather, shape, p.out[c][stream_index]);
      } else {
        prod_round<false>(p, c, p.stream[c][stream_index], slot, a, form_id, gather, shape, p.out[c][stream_index]);
      }
    }
  };

  for (int form = 0; form < kProdForms; ++form) {
    const char* form_name = form == 0 ? "local" : (form == 1 ? "post" : (form == 2 ? "epilogue" : "fused"));
    char name[96];
    std::snprintf(name, sizeof name, "prod %s %s w%d %s", dtype, layout, width, form_name);
    if (!wanted(filter, name)) continue;
    double gpu = 0.0, host = 0.0;
    prod_time(p, rounds, 1, &gpu, &host, [&](int idx) { enqueue(form, idx); });
    Row row{name, form == 0 ? "none" : "launches", gpu, host, prod_diff(p, width, gather, form, ref), false};
    row.pass = row.max_diff == 0.0;
    print_row(row);
  }

  // The same round with three slots on three streams: the decoder would need a stream per independent matmul
  // group, and this is what that buys.
  char piped[96];
  std::snprintf(piped, sizeof piped, "prod %s %s w%d fused D=3", dtype, layout, width);
  if (wanted(filter, piped)) {
    double gpu = 0.0, host = 0.0;
    prod_time(p, rounds, 3, &gpu, &host, [&](int idx) { enqueue(3, idx); });
    Row row{piped, "launches", gpu, host, prod_diff(p, width, gather, 3, ref), false};
    row.pass = row.max_diff == 0.0;
    print_row(row);
  }

  for (int c = 0; c < 2; ++c) {
    CK(cudaSetDevice(p.dev[c]));
    cudaFree(w[c]);
    if (s[c]) cudaFree(s[c]);
  }
}

void run_production(int rounds, const std::string& filter) {
  Prod p;
  std::string error;
  if (!init_prod(p, &error)) {
    std::printf("production shape: %s\n", error.c_str());
    release_prod(p);
    return;
  }
  std::printf("\nproduction shape: GEMV 2048 in, fp8 and nvfp4, ring built in model/collective.h; supra 2x RTX "
              "5070 Ti\n");
  std::printf("  %-34s %-9s %8s %8s %8s %9s   %-6s %s\n", "row", "sync", "us/round", "GB/s", "host us",
              "max|diff|", "host", "check");
  std::fflush(stdout);
  for (int width : kProdBuckets) {
    const std::vector<float> ref = whole_reference(width);
    for (int nvfp4 = 0; nvfp4 < 2; ++nvfp4) {
      for (int gather = 0; gather < 2; ++gather) {
        run_prod_combo(p, width, nvfp4 != 0, gather != 0, rounds, ref, filter);
      }
    }
  }
  release_prod(p);
}

// The same floor on both cards at once, one stream each: the ceiling a round with this traffic can reach when
// both links are busy, which is what an exchange round does. Its GB/s is the pair's aggregate, four payloads a
// round.
Row run_copy_floor_pair(State& s) {
  Row row{"floor pair 2x(D2H+H2D)", "memcpy", 0.0};
  struct Side {
    int dev = 0;
    cudaStream_t stream = nullptr;
    void* pin = nullptr;
    float* scratch = nullptr;
    const float* src = nullptr;
    double ms = -1.0;
    bool ok = false;
  };
  Side side[2];
  for (int c = 0; c < 2; ++c) {
    side[c].dev = s.dev[c];
    side[c].stream = s.stream[c][0];
    side[c].src = s.in[c][0];
    CK(cudaSetDevice(s.dev[c]));
    CK(cudaHostAlloc(&side[c].pin, s.bytes, cudaHostAllocDefault));
    CK(cudaMalloc(reinterpret_cast<void**>(&side[c].scratch), s.bytes));
  }
  auto run = [&](Side& side_) {
    CK(cudaSetDevice(side_.dev));
    for (int i = 0; i < kWarmup; ++i) {
      CK(cudaMemcpyAsync(side_.pin, side_.src, s.bytes, cudaMemcpyDeviceToHost, side_.stream));
      CK(cudaMemcpyAsync(side_.scratch, side_.pin, s.bytes, cudaMemcpyHostToDevice, side_.stream));
    }
    cudaEvent_t t0 = nullptr;
    cudaEvent_t t1 = nullptr;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    CK(cudaEventRecord(t0, side_.stream));
    for (int i = 0; i < s.rounds; ++i) {
      CK(cudaMemcpyAsync(side_.pin, side_.src, s.bytes, cudaMemcpyDeviceToHost, side_.stream));
      CK(cudaMemcpyAsync(side_.scratch, side_.pin, s.bytes, cudaMemcpyHostToDevice, side_.stream));
    }
    CK(cudaEventRecord(t1, side_.stream));
    CK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    side_.ms = ms;
    side_.ok = true;
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
  };
  std::thread peer(run, std::ref(side[1]));
  run(side[0]);
  peer.join();
  if (side[0].ok && side[1].ok) {
    row.gpu_us = std::max(side[0].ms, side[1].ms) * 1000.0 / s.rounds;
    row.gbs = 4.0 * double(s.bytes) / row.gpu_us / 1000.0;
    double worst = 0.0;
    for (int c = 0; c < 2; ++c) {
      const float* got = static_cast<const float*>(side[c].pin);
      for (int j = 0; j < s.n; ++j) {
        worst = std::max(worst, double(std::fabs(got[j] - host_value(c, 0, j))));
      }
    }
    row.max_diff = worst;
    row.pass = worst == 0.0;
  }
  for (int c = 0; c < 2; ++c) {
    CK(cudaSetDevice(s.dev[c]));
    cudaFree(side[c].scratch);
    cudaFreeHost(side[c].pin);
  }
  return row;
}

#if defined(BENCH_EXCHANGE_NCCL)
// What the same round would cost through NCCL if our pinned-staged exchange were replaced by one. Fails into a
// skipped row on any NCCL error, because a reference is not worth a fight.
//
// One thread per rank: a first collective on rank 0 does the connection setup with rank 1, and a single thread
// calling the two ranks in turn deadlocks there.
Row run_nccl(State& s) {
  Row row{"ref ncclAllReduce (2 ranks)", "nccl", 0.0};
  ncclComm_t comms[2] = {nullptr, nullptr};
  int devices[2] = {s.dev[0], s.dev[1]};
  if (ncclCommInitAll(comms, 2, devices) != ncclSuccess) {
    row.name += " - unavailable";
    return row;
  }
  struct Rank {
    int dev = 0;
    ncclComm_t comm = nullptr;
    float* in = nullptr;
    float* out = nullptr;
    int n = 0;
    int bytes = 0;
    int rounds = 0;
    double ms = -1.0;
    bool ok = false;
  };
  Rank ranks[2];
  for (int c = 0; c < 2; ++c) {
    ranks[c] = Rank{s.dev[c], comms[c], nullptr, nullptr, s.n, s.bytes, s.rounds};
    CK(cudaSetDevice(s.dev[c]));
    CK(cudaMalloc(reinterpret_cast<void**>(&ranks[c].in), std::size_t(s.bytes)));
    CK(cudaMalloc(reinterpret_cast<void**>(&ranks[c].out), std::size_t(s.bytes)));
    CK(cudaMemcpy(ranks[c].in, s.in[c][0], s.bytes, cudaMemcpyDeviceToDevice));
  }
  auto run_rank = [](Rank& r) {
    if (cudaSetDevice(r.dev) != cudaSuccess) return;
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) return;
    for (int i = 0; i < kWarmup; ++i) {
      if (ncclAllReduce(r.in, r.out, r.n, ncclFloat, ncclSum, r.comm, stream) != ncclSuccess) return;
    }
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0, stream);
    for (int i = 0; i < r.rounds; ++i) {
      if (ncclAllReduce(r.in, r.out, r.n, ncclFloat, ncclSum, r.comm, stream) != ncclSuccess) return;
    }
    cudaEventRecord(t1, stream);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    r.ms = ms;
    r.ok = true;
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaStreamDestroy(stream);
  };
  std::thread peer(run_rank, std::ref(ranks[1]));
  run_rank(ranks[0]);
  peer.join();
  if (!ranks[0].ok || !ranks[1].ok) {
    row.name += " - unavailable";
  } else {
    row.gpu_us = std::max(ranks[0].ms, ranks[1].ms) * 1000.0 / s.rounds;
    std::vector<float> got(s.n);
    CK(cudaSetDevice(s.dev[0]));
    CK(cudaMemcpy(got.data(), ranks[0].out, s.bytes, cudaMemcpyDeviceToHost));
    double worst = 0.0;
    for (int j = 0; j < s.n; ++j) worst = std::max(worst, double(std::fabs(got[j] - host_ref(0, j))));
    row.max_diff = worst;
    row.pass = worst == 0.0;
  }
  for (int c = 0; c < 2; ++c) {
    CK(cudaSetDevice(s.dev[c]));
    cudaFree(ranks[c].in);
    cudaFree(ranks[c].out);
    ncclCommDestroy(comms[c]);
  }
  return row;
}
#endif

void print_row(const Row& row) {
  if (row.gpu_us < 0.0) {
    std::printf("  %-34s %-9s %s\n", row.name.c_str(), row.sync.c_str(), "not run");
    std::fflush(stdout);
    return;
  }
  char gbs[16] = "--";
  if (row.gbs >= 0.0) std::snprintf(gbs, sizeof gbs, "%.1f", row.gbs);
  std::printf("  %-34s %-9s %8.2f %8s %8.2f %9.1f   %-6s %s\n", row.name.c_str(), row.sync.c_str(), row.gpu_us, gbs,
              row.host_us, row.max_diff, row.sync == "none" ? "no" : "yes", row.pass ? "PASS" : "FAIL");
  std::fflush(stdout);
}

bool wanted(const std::string& filter, const char* name) {
  return filter.empty() || std::string(name).find(filter) != std::string::npos;
}

void run_payload(int n, int rounds, const std::string& filter) {
  State s;
  std::string error;
  if (!init_state(s, n, rounds, &error)) {
    std::printf("payload %d B: %s\n", n * 4, error.c_str());
    release_state(s);
    return;
  }

  std::printf("\npayload %d B (%d floats), %d rounds, %d warm-up rounds, supra 2x RTX 5070 Ti (sm_120, x8/x8, "
              "no P2P)\n",
              s.bytes, s.n, s.rounds, kWarmup);
  std::printf("  %-34s %-9s %8s %8s %8s %9s   %-6s %s\n", "variant", "sync", "us/round", "GB/s", "host us",
              "max|diff|", "host", "check");
  std::fflush(stdout);

  if (wanted(filter, "floor")) print_row(run_copy_floor(s));
  if (wanted(filter, "floorp")) print_row(run_copy_floor_pair(s));
  if (wanted(filter, "v1 today D=1")) print_row(run_today(s, 1, "v1 today D=1"));
  if (wanted(filter, "v1 today D=4")) print_row(run_today(s, 4, "v1 today D=4"));
  if (wanted(filter, "v2 ")) print_row(run_event_ring(s, 1));
  if (wanted(filter, "v3 ")) print_row(run_flag_ring(s, 1));
  if (wanted(filter, "v6 ")) {
    print_row(run_ring(s, 1, false, ExchangeRing::Path::ZeroCopy, "zero"));
    print_row(run_ring(s, 3, false, ExchangeRing::Path::ZeroCopy, "zero"));
  }
  if (wanted(filter, "v7 ")) {
    print_row(run_ring(s, 1, true, ExchangeRing::Path::ZeroCopy, "zero"));
    print_row(run_ring(s, 3, true, ExchangeRing::Path::ZeroCopy, "zero"));
  }
  if (wanted(filter, "v8 ")) {
    print_row(run_ring(s, 1, false, ExchangeRing::Path::Staged, "staged"));
    print_row(run_ring(s, 3, false, ExchangeRing::Path::Staged, "staged"));
  }
  if (wanted(filter, "v9 ")) {
    print_row(run_ring(s, 1, true, ExchangeRing::Path::Staged, "staged"));
    print_row(run_ring(s, 3, true, ExchangeRing::Path::Staged, "staged"));
  }
  if (wanted(filter, "v10 ")) print_row(run_ring(s, 1, false, ExchangeRing::Path::Auto, "auto"));
  if (wanted(filter, "v11 ")) print_row(run_ring_fused(s, ExchangeRing::Path::ZeroCopy, "zero"));
  if (wanted(filter, "v12 ")) print_row(run_ring_fused(s, ExchangeRing::Path::Staged, "staged"));
  if (wanted(filter, "cap")) {
    run_capture_check(s, ExchangeRing::Path::ZeroCopy, "zero-copy");
    run_capture_check(s, ExchangeRing::Path::Staged, "staged");
  }
  if (wanted(filter, "v4 ")) print_row(run_zerocopy(s, 1, "v4 zerocopy fused D=1"));
  if (wanted(filter, "v5 ")) print_row(run_zerocopy(s, 3, "v5 zerocopy fused D=3"));
  if (wanted(filter, "v4b")) print_row(run_zerocopy_trim(s, 1, "v4b fused D=1 fence-trim"));
  if (wanted(filter, "v5b")) print_row(run_zerocopy_trim(s, 3, "v5b fused D=3 fence-trim"));
#if defined(BENCH_EXCHANGE_NCCL)
  if (wanted(filter, "nccl")) print_row(run_nccl(s));
#endif
  std::fflush(stdout);
  release_state(s);
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // a hung round is diagnosed from what was printed before it
  const int payload = argc > 1 ? std::atoi(argv[1]) : 0;
  const int rounds = argc > 2 ? std::atoi(argv[2]) : 200;
  const std::string filter = argc > 3 ? argv[3] : "";

  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
    std::printf("skip: two CUDA devices required, %d visible\n", devices);
    return 77;
  }
  cudaDeviceProp prop[2];
  for (int c = 0; c < 2; ++c) cudaGetDeviceProperties(&prop[c], c);
  std::printf("supra: %s (sm_%d%d, %d MiB, bus %02x:%02x) + %s (sm_%d%d, %d MiB, bus %02x:%02x)\n", prop[0].name,
              prop[0].major, prop[0].minor, int(prop[0].totalGlobalMem >> 20), prop[0].pciBusID >> 8,
              prop[0].pciBusID & 0xff, prop[1].name, prop[1].major, prop[1].minor,
              int(prop[1].totalGlobalMem >> 20), prop[1].pciBusID >> 8, prop[1].pciBusID & 0xff);
  if (prop[0].major != 12 || prop[1].major != 12) {
    std::printf("skip: kernels target sm_120\n");
    return 77;
  }
  int peer01 = 0, peer10 = 0;
  cudaDeviceCanAccessPeer(&peer01, 0, 1);
  cudaDeviceCanAccessPeer(&peer10, 1, 0);
  std::printf("P2P 0->1 %d, 1->0 %d (a peer read of host memory is the only cross-card path)\n", peer01, peer10);
  std::printf("floor reference: cudaMemcpyAsync through pinned host memory, one D2H and one H2D per round\n");

  if (payload > 0) {
    run_payload(payload / 4, rounds, filter);
  } else {
    // 8 KB, 32 KB and 48 KB are the decode bucket; 64 KB to 1 MB is where the staged path has to take over.
    run_payload(2048, rounds, filter);
    run_payload(8192, rounds, filter);
    run_payload(12288, rounds, filter);
    run_payload(16384, rounds, filter);
    run_payload(65536, rounds, filter);
    run_payload(262144, rounds, filter);
  }
  run_production(rounds, filter);
  return 0;
}
