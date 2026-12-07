#include "arch/qwen4/model/capacity.h"

#include <algorithm>
#include <cstdio>

#include "arch/qwen4/model/model_data.h"  // NUM_FULL_LAYERS, KV_HEADS, HEAD_DIM

namespace oblinfer::arch::qwen4 {

namespace {

// Values one side of the trunk cache holds at `max_pos`: K and V of every full-attention layer, one side at a
// time. qwen4: 10 layers x 2 heads x 256 dims - identical to qwen35moe's geometry.
std::uint64_t values_per_side(std::uint64_t max_pos) {
  return std::uint64_t(NUM_FULL_LAYERS) * KV_HEADS * HEAD_DIM * max_pos;
}

std::uint64_t need_on_span(const CapacityInputs& in, std::uint64_t kv_total, int span) {
  return in.weights_span[span] + kCapacityWorkspaceBytes + capacity_kv_bytes_on_span(kv_total, span) +
         in.reserve_span[span];
}

// The largest span's shortfall in MiB, and which span it was, for the log line.
std::string shortfall(const CapacityInputs& in, std::uint64_t kv_total) {
  std::uint64_t worst_gap = 0;
  int worst_span = -1;
  for (int d = 0; d < 2; ++d) {
    const std::uint64_t need = need_on_span(in, kv_total, d);
    if (need > in.free_span[d] && need - in.free_span[d] > worst_gap) {
      worst_gap = need - in.free_span[d];
      worst_span = d;
    }
  }
  if (worst_span < 0) return {};
  char buf[192];
  std::snprintf(buf, sizeof buf, "device %d is %llu MiB short (needs %llu, has %llu MiB free)", worst_span,
                static_cast<unsigned long long>(worst_gap >> 20),
                static_cast<unsigned long long>(need_on_span(in, kv_total, worst_span) >> 20),
                static_cast<unsigned long long>(in.free_span[worst_span] >> 20));
  return buf;
}

bool fits(const CapacityInputs& in, std::uint64_t kv_total) {
  for (int d = 0; d < 2; ++d) {
    if (need_on_span(in, kv_total, d) > in.free_span[d]) return false;
  }
  return true;
}

}  // namespace

double capacity_bytes_per_value(CacheType type) noexcept {
  switch (type) {
    case CacheType::Bf16: return 2.0;
    case CacheType::Q8_0: return 1.0 + 2.0 / 32.0;  // a byte a value, a half-precision scale per block of 32
    case CacheType::Q4_0: return 0.5 + 2.0 / 32.0;  // a nibble a value, the same scale
  }
  return 2.0;
}

std::uint64_t capacity_kv_bytes(CacheType k, CacheType v, std::uint64_t max_pos) noexcept {
  const double per_value = capacity_bytes_per_value(k) + capacity_bytes_per_value(v);
  return static_cast<std::uint64_t>(static_cast<double>(values_per_side(max_pos)) * per_value);
}

std::uint64_t capacity_kv_bytes_on_span(std::uint64_t kv_total, int span) noexcept {
  const std::uint64_t first = static_cast<std::uint64_t>(
      static_cast<double>(kv_total) * kCapacityKvBandRatio / (1.0 + kCapacityKvBandRatio));
  return span == 0 ? first : kv_total - first;
}

const char* capacity_kv_name(CacheType type) noexcept {
  switch (type) {
    case CacheType::Bf16: return "bf16";
    case CacheType::Q8_0: return "q8_0";
    case CacheType::Q4_0: return "q4_0";
  }
  return "bf16";
}

CapacityDecision resolve_capacity(const CapacityInputs& in, CacheType k_want, CacheType v_want,
                                  std::uint64_t max_pos_want) {
  CapacityDecision out;
  out.k = k_want;
  out.v = v_want;
  out.max_pos = max_pos_want;

  auto request = [&](CacheType k, CacheType v, std::uint64_t pos) {
    return capacity_kv_bytes(k, v, pos);
  };

  // Rung 1: the request as asked.
  if (fits(in, request(k_want, v_want, max_pos_want))) {
    out.fits = true;
    return out;
  }

  // Rung 2: the value cache at a nibble. K stays at the requested precision: keys carry the score (and under
  // QSA the indexer budget bounds how many are read, not how precisely), values only carry the sum, so the
  // cheaper side is the one that costs accuracy least.
  if (v_want != CacheType::Q4_0 && fits(in, request(k_want, CacheType::Q4_0, max_pos_want))) {
    out.v = CacheType::Q4_0;
    out.degraded = true;
    out.fits = true;
    out.note = std::string("cache value degraded to q4_0 (K8V4) to fit");
    return out;
  }

  // Rung 3: shrink the context to the largest that fits. The cache is linear in `max_pos`, so solve for it
  // instead of halving. Rounded down to a 1024-position boundary, never below the floor.
  const CacheType v_floor = CacheType::Q4_0;
  auto pos_fits = [&](std::uint64_t pos) { return fits(in, request(k_want, v_floor, pos)); };
  if (pos_fits(kCapacityMinPos)) {
    std::uint64_t lo = kCapacityMinPos;  // fits
    std::uint64_t hi = max_pos_want;     // does not fit: rung 2 proved it
    while (hi - lo > 1) {
      const std::uint64_t mid = lo + (hi - lo) / 2;
      if (pos_fits(mid)) lo = mid;
      else hi = mid;
    }
    const std::uint64_t pos = std::max<std::uint64_t>(kCapacityMinPos, lo / 1024 * 1024);
    out.v = v_floor;
    out.max_pos = pos;
    out.degraded = true;
    out.fits = true;
    out.note = "cache value degraded to q4_0 and context reduced to " + std::to_string(pos) + " (asked " +
               std::to_string(max_pos_want) + ") to fit";
    return out;
  }

  // Nothing fits. Report the request's shortfall against the smallest rung, which is the most room available.
  out.fits = false;
  out.degraded = true;
  out.note = "does not fit even at " + std::to_string(kCapacityMinPos) + " positions with a q4_0 value cache: " +
             shortfall(in, request(k_want, CacheType::Q4_0, kCapacityMinPos));
  return out;
}

}  // namespace oblinfer::arch::qwen4
