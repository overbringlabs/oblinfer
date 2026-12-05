// The cache/context ladder: given what each card had free and what its arena must hold, which cache formats and
// position count the run can accept. Host only; the free-memory numbers are synthetic because the real ones come
// from the driver at plan time.
#include "arch/qwen35moe/model/capacity.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace qwen = oblinfer::arch::qwen35moe;

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);   \
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)

namespace {

constexpr std::uint64_t GiB = 1ull << 30;
constexpr std::uint64_t MiB = 1ull << 20;
constexpr std::uint64_t kMaxPos = 262144;

// A pair like turbo: 32 GB of cards, one of them carrying a desktop, and a layer split's worth of weights.
qwen::CapacityInputs turbo_like() {
  qwen::CapacityInputs in;
  in.weights_span[0] = 10'285 * MiB;
  in.weights_span[1] = 11'198 * MiB;
  in.free_span[0] = 14'474 * MiB;
  in.free_span[1] = 15'888 * MiB;
  return in;
}

void cache_sizes_case() {
  // One side at 262144: 10 layers x 2 heads x 256 dims x 262144 values. K and V together at q8_0 are ~3.4 GB.
  const std::uint64_t q8 = qwen::capacity_kv_bytes(qwen::CacheType::Q8_0, qwen::CacheType::Q8_0, kMaxPos);
  const std::uint64_t k8v4 = qwen::capacity_kv_bytes(qwen::CacheType::Q8_0, qwen::CacheType::Q4_0, kMaxPos);
  const std::uint64_t bf16 = qwen::capacity_kv_bytes(qwen::CacheType::Bf16, qwen::CacheType::Bf16, kMaxPos);
  CHECK(k8v4 < q8);
  CHECK(q8 < bf16);
  // q4_0 values are half of q8_0 plus the same scale, so dropping V saves just under a quarter.
  CHECK(k8v4 > q8 * 3 / 4);
  CHECK(k8v4 < q8 * 4 / 5);
  // The bands put two thirds on the first span and add up.
  const std::uint64_t first = qwen::capacity_kv_bytes_on_span(q8, 0);
  const std::uint64_t second = qwen::capacity_kv_bytes_on_span(q8, 1);
  CHECK(first + second == q8);
  CHECK(first > second);
  // Half the positions is half the bytes.
  CHECK(qwen::capacity_kv_bytes(qwen::CacheType::Q8_0, qwen::CacheType::Q8_0, kMaxPos / 2) == q8 / 2);
}

void request_fits_case() {
  // At 32768 positions the cache is small enough that the request stands untouched.
  qwen::CapacityInputs in = turbo_like();
  const qwen::CapacityDecision d =
      qwen::resolve_capacity(in, qwen::CacheType::Q8_0, qwen::CacheType::Q8_0, 32768);
  CHECK(d.fits);
  CHECK(!d.degraded);
  CHECK(d.k == qwen::CacheType::Q8_0);
  CHECK(d.v == qwen::CacheType::Q8_0);
  CHECK(d.max_pos == 32768);
}

void value_degrades_case() {
  // Full context on the same pair: K8V8 does not fit, K8V4 does. The ladder must take the cheaper value cache
  // before it touches the context.
  qwen::CapacityInputs in = turbo_like();
  in.free_span[0] = 12'600 * MiB;
  in.free_span[1] = 12'900 * MiB;
  const qwen::CapacityDecision at_q8 =
      qwen::resolve_capacity(in, qwen::CacheType::Q8_0, qwen::CacheType::Q8_0, kMaxPos);
  CHECK(at_q8.fits);
  CHECK(at_q8.degraded);
  CHECK(at_q8.v == qwen::CacheType::Q4_0);
  CHECK(at_q8.k == qwen::CacheType::Q8_0);
  CHECK(at_q8.max_pos == kMaxPos);
}

void context_halves_case() {
  // Tight enough that even K8V4 at full context is short: the context must shrink until it fits.
  qwen::CapacityInputs in = turbo_like();
  in.free_span[0] = 11'400 * MiB;
  in.free_span[1] = 13'000 * MiB;
  const qwen::CapacityDecision d =
      qwen::resolve_capacity(in, qwen::CacheType::Q8_0, qwen::CacheType::Q8_0, kMaxPos);
  CHECK(d.fits);
  CHECK(d.degraded);
  CHECK(d.v == qwen::CacheType::Q4_0);
  CHECK(d.max_pos < kMaxPos);
  CHECK(d.max_pos >= qwen::kCapacityMinPos);
  // The accepted size really is the largest that fits: doubling it must fail.
  const std::uint64_t kv = qwen::capacity_kv_bytes(d.k, d.v, d.max_pos * 2);
  CHECK(in.free_span[0] < in.weights_span[0] + qwen::kCapacityWorkspaceBytes +
                              qwen::capacity_kv_bytes_on_span(kv, 0));
}

void exact_fit_case() {
  // A card short by less than half the context: the ladder must take the largest context that fits, not the
  // halved one. The old ladder only halved, so this request lost 50% of the context for a 5% overshoot.
  qwen::CapacityInputs in = turbo_like();
  in.free_span[0] = 12'000 * MiB;
  const qwen::CapacityDecision d =
      qwen::resolve_capacity(in, qwen::CacheType::Q8_0, qwen::CacheType::Q8_0, kMaxPos);
  CHECK(d.fits);
  CHECK(d.degraded);
  CHECK(d.v == qwen::CacheType::Q4_0);
  CHECK(d.max_pos > kMaxPos / 2);
  CHECK(d.max_pos < kMaxPos);
  CHECK(d.max_pos % 1024 == 0);
  // One more boundary must not fit, or the solve rounded up.
  const std::uint64_t kv = qwen::capacity_kv_bytes(d.k, d.v, d.max_pos + 1024);
  CHECK(in.free_span[0] < in.weights_span[0] + qwen::kCapacityWorkspaceBytes +
                              qwen::capacity_kv_bytes_on_span(kv, 0));
}

void does_not_fit_case() {
  // A card with less free memory than its own weights: no cache size rescues it, and the note has to say which
  // device is short and by how much.
  qwen::CapacityInputs in = turbo_like();
  in.free_span[0] = 9 * GiB;
  const qwen::CapacityDecision d =
      qwen::resolve_capacity(in, qwen::CacheType::Q8_0, qwen::CacheType::Q8_0, kMaxPos);
  CHECK(!d.fits);
  CHECK(d.note.find("device 0") != std::string::npos);
  CHECK(d.note.find("short") != std::string::npos);
  CHECK(!d.note.empty());
}

void reserve_is_honoured_case() {
  // Headroom is as binding as a smaller card: the same request fails once the caller reserves a gigabyte.
  qwen::CapacityInputs in = turbo_like();
  in.free_span[0] = 12'900 * MiB;
  in.free_span[1] = 12'900 * MiB;
  const qwen::CapacityDecision plain =
      qwen::resolve_capacity(in, qwen::CacheType::Q8_0, qwen::CacheType::Q8_0, kMaxPos);
  CHECK(plain.fits);
  in.reserve_span[0] = 1024 * MiB;
  const qwen::CapacityDecision reserved =
      qwen::resolve_capacity(in, qwen::CacheType::Q8_0, qwen::CacheType::Q8_0, kMaxPos);
  CHECK(reserved.fits);
  CHECK(reserved.max_pos <= plain.max_pos);
  CHECK(reserved.degraded || reserved.v != plain.v || reserved.max_pos != plain.max_pos);
}

}  // namespace

int main() {
  cache_sizes_case();
  request_fits_case();
  value_degrades_case();
  context_halves_case();
  exact_fit_case();
  does_not_fit_case();
  reserve_is_honoured_case();
  std::printf("qwen35moe capacity: ok\n");
  return 0;
}
