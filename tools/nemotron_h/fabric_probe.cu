// B0 (P-20261207-04 §1c): price one cross-card round on the host it runs on.
//
// The topology ruling hangs on one number: a 32 KB two-card round with no P2P link. If a round prices at <= 10 us
// on supra, expert-parallel MoE stays inside the decode step's budget there; if it does not, the span split stays
// and EP is a prefill-only experiment. turbo's x4 chipset slot is the other half of the question, so the same
// binary runs on both boxes and its output is CSV for the report.
//
// Legs per payload (4/16/32/64 KB), each timed per round with its own event pair, all deltas kept, p50/p99 us plus
// GB/s of the one-way payload at p50:
//   d2h    dev0 -> pinned host
//   h2d    pinned host -> dev1
//   round  d2h then h2d, the h2d ordered after the d2h - the staged round the engine would pay per exchange
//   peer   dev0 -> dev1 direct, only when cudaDeviceCanAccessPeer says so (the plan expects it to say no)
//
//   fabric_probe [rounds] [--load]
//
// --load runs a saturating FMA kernel on card 1 for the whole timed section, so the numbers describe a busy
// neighbour rather than only an idle box. Both cards must be CC 12.x; anything else exits 77.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "fabric_probe: %s: %s\n", what, cudaGetErrorString(err));
    std::exit(1);
  }
}

// Busy-neighbour work for the --load arm: register-only FMA with the stop flag in *device* memory, read once per
// 1024 iterations. A host-mapped flag would put that read on PCIe and the neighbour itself would then be the thing
// the transfers contend with - measured as a 100x h2d regression on turbo's x4 slot before this change.
__global__ void spin_kernel(volatile int* stop) {
  float acc = threadIdx.x * 1e-6f;
  while (true) {
    for (int k = 0; k < 1024; ++k) acc = fmaf(acc, 1.000001f, 1e-8f);
    if (*stop != 0) break;
  }
  if (acc == 1234.5678f) printf("");  // keeps the accumulator live without touching memory
}

struct Stats {
  double p50, p99;
};

Stats stats_of(std::vector<float>& v) {
  std::sort(v.begin(), v.end());
  return {v[v.size() / 2], v[std::min(v.size() - 1, static_cast<std::size_t>(double(v.size()) * 0.99))]};
}

void report(const char* host, const char* leg, int bytes, std::vector<float>& us) {
  const Stats s = stats_of(us);
  const double gbps = s.p50 > 0.0 ? double(bytes) / (s.p50 * 1e-6) / 1e9 : 0.0;
  std::printf("%s,%s,%d,%.3f,%.3f,%.2f\n", host, leg, bytes, s.p50, s.p99, gbps);
}

}  // namespace

int main(int argc, char** argv) {
  int rounds = 2000;
  bool load = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--load") == 0) load = true;
    else rounds = std::atoi(argv[i]);
  }
  if (rounds < 10) rounds = 10;

  int devices = 0;
  check(cudaGetDeviceCount(&devices), "device count");
  if (devices < 2) {
    std::printf("skip: need two GPUs, found %d\n", devices);
    return 77;
  }
  cudaDeviceProp p0{}, p1{};
  check(cudaGetDeviceProperties(&p0, 0), "props 0");
  check(cudaGetDeviceProperties(&p1, 1), "props 1");
  if (p0.major != 12 || p1.major != 12) {
    std::printf("skip: needs CC 12.x cards, got %d.%d and %d.%d\n", p0.major, p0.minor, p1.major, p1.minor);
    return 77;
  }
  int peer = 0;
  check(cudaSetDevice(0), "set 0");
  if (cudaDeviceCanAccessPeer(&peer, 0, 1) != cudaSuccess) peer = 0;

  const char* host = std::getenv("FABRIC_HOST");
  if (host == nullptr) host = "host";
  std::printf("host,leg,bytes,p50_us,p99_us,gbps\n");
  std::printf("%s,info,0,%d,0,0\n", host, peer);  // fourth column carries the peer-capable flag

  cudaStream_t s0 = nullptr, s1 = nullptr, sl = nullptr;
  check(cudaStreamCreate(&s0), "stream 0");
  check(cudaSetDevice(1), "set 1");
  check(cudaStreamCreate(&s1), "stream 1");
  check(cudaStreamCreate(&sl), "load stream");
  void* host_buf = nullptr;
  check(cudaHostAlloc(&host_buf, 65536, cudaHostAllocDefault), "pinned host");
  int* stop = nullptr;
  if (load) {
    check(cudaMalloc(&stop, sizeof(int)), "stop");
    const int zero = 0;
    check(cudaMemcpyAsync(stop, &zero, sizeof(int), cudaMemcpyHostToDevice, s1), "stop clear");
    check(cudaStreamSynchronize(s1), "stop sync");
    spin_kernel<<<60, 256, 0, sl>>>(reinterpret_cast<volatile int*>(stop));
  }

  // Events belong to the device that records them, so each card gets its own pools.
  const std::size_t two = 2 * std::size_t(rounds);
  const std::size_t one = std::size_t(rounds);
  std::vector<cudaEvent_t> e0(two), e1(two), rs(one), re(one), rq(one);
  check(cudaSetDevice(0), "set 0");
  for (auto& e : e0) check(cudaEventCreate(&e), "event 0");
  for (auto& e : rs) check(cudaEventCreate(&e), "event 0");
  for (auto& e : rq) check(cudaEventCreate(&e), "event 0");
  check(cudaSetDevice(1), "set 1");
  for (auto& e : e1) check(cudaEventCreate(&e), "event 1");
  for (auto& e : re) check(cudaEventCreate(&e), "event 1");

  // One 64 KB pair reused by every payload: cudaFree implicitly synchronizes a device, which cannot return while
  // the --load kernel owns card 1, so the frees happen once after the load is stopped.
  void* d0 = nullptr;
  void* d1 = nullptr;
  check(cudaSetDevice(0), "set 0");
  check(cudaMalloc(&d0, 65536), "d0");
  check(cudaSetDevice(1), "set 1");
  check(cudaMalloc(&d1, 65536), "d1");

  for (int bytes : {4096, 16384, 32768, 65536}) {
    check(cudaMemsetAsync(d0, 1, bytes, s0), "d0 fill");
    check(cudaMemsetAsync(d1, 2, bytes, s1), "d1 fill");
    // Stream syncs, not cudaDeviceSynchronize: under --load the spin kernel owns device 1 and would never let a
    // device-wide sync return.
    check(cudaStreamSynchronize(s0), "fill sync 0");
    check(cudaStreamSynchronize(s1), "fill sync 1");

    std::vector<float> d2h, h2d, round, peerl;
    d2h.reserve(rounds);
    h2d.reserve(rounds);
    round.reserve(rounds);
    peerl.reserve(rounds);

    for (int r = 0; r < rounds; ++r) {
      check(cudaSetDevice(0), "set 0");
      check(cudaEventRecord(e0[2 * r], s0), "rec");
      check(cudaMemcpyAsync(host_buf, d0, bytes, cudaMemcpyDeviceToHost, s0), "d2h");
      check(cudaEventRecord(e0[2 * r + 1], s0), "rec");
      check(cudaSetDevice(1), "set 1");
      check(cudaEventRecord(e1[2 * r], s1), "rec");
      check(cudaMemcpyAsync(d1, host_buf, bytes, cudaMemcpyHostToDevice, s1), "h2d");
      check(cudaEventRecord(e1[2 * r + 1], s1), "rec");
    }
    check(cudaSetDevice(1), "set 1");
    check(cudaStreamSynchronize(s1), "h2d sync");
    check(cudaSetDevice(0), "set 0");
    check(cudaStreamSynchronize(s0), "d2h sync");
    for (int r = 0; r < rounds; ++r) {
      float ms = 0.0f;
      check(cudaSetDevice(0), "set 0");
      check(cudaEventElapsedTime(&ms, e0[2 * r], e0[2 * r + 1]), "d2h elapsed");
      d2h.push_back(ms * 1000.0f);
      check(cudaSetDevice(1), "set 1");
      check(cudaEventElapsedTime(&ms, e1[2 * r], e1[2 * r + 1]), "h2d elapsed");
      h2d.push_back(ms * 1000.0f);
    }

    // The staged round: d2h on card 0, h2d on card 1 ordered after it, and card 0 waits for the h2d before the next
    // round starts - a serialized round, which is the number the decode critical path budget is made of.
    for (int r = 0; r < rounds; ++r) {
      check(cudaSetDevice(0), "set 0");
      check(cudaEventRecord(rs[r], s0), "round start");
      check(cudaMemcpyAsync(host_buf, d0, bytes, cudaMemcpyDeviceToHost, s0), "round d2h");
      check(cudaEventRecord(e0[2 * r], s0), "round mid");
      check(cudaSetDevice(1), "set 1");
      check(cudaStreamWaitEvent(s1, e0[2 * r], 0), "round wait");
      check(cudaMemcpyAsync(d1, host_buf, bytes, cudaMemcpyHostToDevice, s1), "round h2d");
      check(cudaEventRecord(re[r], s1), "round end");
      check(cudaSetDevice(0), "set 0");
      check(cudaStreamWaitEvent(s0, re[r], 0), "round close");
      check(cudaEventRecord(rq[r], s0), "round close rec");  // same-device end mark for the interval
    }
    check(cudaSetDevice(1), "set 1");
    check(cudaStreamSynchronize(s1), "round sync");
    check(cudaSetDevice(0), "set 0");
    check(cudaStreamSynchronize(s0), "round sync");
    for (int r = 0; r < rounds; ++r) {
      float ms = 0.0f;
      check(cudaSetDevice(0), "set 0");
      check(cudaEventElapsedTime(&ms, rs[r], rq[r]), "round elapsed");
      round.push_back(ms * 1000.0f);
    }

    if (peer) {
      for (int r = 0; r < rounds; ++r) {
        check(cudaSetDevice(0), "set 0");
        check(cudaEventRecord(e0[2 * r], s0), "rec");
        check(cudaMemcpyPeerAsync(d1, 1, d0, 0, bytes, s0), "peer");
        check(cudaEventRecord(e0[2 * r + 1], s0), "rec");
      }
      check(cudaStreamSynchronize(s0), "peer sync");
      for (int r = 0; r < rounds; ++r) {
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, e0[2 * r], e0[2 * r + 1]), "peer elapsed");
        peerl.push_back(ms * 1000.0f);
      }
    }

    report(host, "d2h", bytes, d2h);
    report(host, "h2d", bytes, h2d);
    report(host, "round", bytes, round);
    if (peer) report(host, "peer", bytes, peerl);
  }

  if (load) {
    const int one = 1;
    check(cudaMemcpyAsync(stop, &one, sizeof(int), cudaMemcpyHostToDevice, s1), "stop set");
    check(cudaStreamSynchronize(s1), "stop set sync");
    check(cudaStreamSynchronize(sl), "load join");
    check(cudaFree(stop), "free stop");
  }
  check(cudaSetDevice(0), "set 0");
  check(cudaFree(d0), "free d0");
  check(cudaSetDevice(1), "set 1");
  check(cudaFree(d1), "free d1");
  check(cudaSetDevice(0), "set 0");
  for (auto e : e0) cudaEventDestroy(e);
  for (auto e : rs) cudaEventDestroy(e);
  for (auto e : rq) cudaEventDestroy(e);
  check(cudaSetDevice(1), "set 1");
  for (auto e : e1) cudaEventDestroy(e);
  for (auto e : re) cudaEventDestroy(e);
  check(cudaFreeHost(host_buf), "free host");
  return 0;
}
