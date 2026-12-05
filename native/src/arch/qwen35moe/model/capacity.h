#pragma once

// Capacity: what the trunk cache can be, given what the cards have free. The uploader prices the run and the
// decoder allocates it, so both read one decision from here instead of each parsing the same environment on its
// own (which is how a fit and an allocation came to disagree).
//
// The ladder is the one the owner set: keep the request if it fits, otherwise drop V to q4_0 (K8V4 against K8V8),
// otherwise shrink the context to the largest that fits (solved from the linear cache size, rounded down to a
// 1024-position boundary), otherwise fail with the shortfall. Nothing here touches CUDA; the caller hands in
// the free bytes it measured and the bytes its weights need.

#include <cstdint>
#include <string>

namespace oblinfer::arch::qwen35moe {

// Mirrors CacheType (kernels/attn/decode_attn.h) by value so this header stays free of CUDA headers: the
// ladder is arithmetic, and the decoder translates at the boundary.
enum class CacheType : int { Bf16 = 0, Q8_0 = 1, Q4_0 = 2 };

// Full-attention scratch the decoder allocates outside the arena: state, bookkeeping, logits. Measured at
// ~324 MiB/card on supra at 251,658 (R-20261204-02 §0f), but the mixed FP8/NVFP4 export (unsloth) has more
// planes and its generate path allocates past 384: a 384 reservation OOMed on turbo at 262144. Keep 512.
inline constexpr std::uint64_t kCapacityWorkspaceBytes = 512ull << 20;
// Two thirds of the cache on the first span when the cache is banded by head.
inline constexpr double kCapacityKvBandRatio = 2.0;
// Smallest context the ladder will fall back to.
inline constexpr std::uint64_t kCapacityMinPos = 4096;

// Bytes one value takes in the cache, scale included: BF16 two, q8_0 one plus a half per block, q4_0 a nibble
// plus the same scale.
[[nodiscard]] double capacity_bytes_per_value(CacheType type) noexcept;

// Both sides of the trunk cache at `max_pos`, for the formats given.
[[nodiscard]] std::uint64_t capacity_kv_bytes(CacheType k, CacheType v, std::uint64_t max_pos) noexcept;

// This span's share of the cache. Band 0 takes the first `ratio` parts of every position range.
[[nodiscard]] std::uint64_t capacity_kv_bytes_on_span(std::uint64_t kv_total, int span) noexcept;

struct CapacityInputs {
  std::uint64_t weights_span[2] = {0, 0};  // what each span's arena must hold
  std::uint64_t free_span[2] = {0, 0};     // what each card had free when the run started
  std::uint64_t reserve_span[2] = {0, 0};  // headroom the caller keeps for itself, per card
};

struct CapacityDecision {
  CacheType k = CacheType::Q8_0;
  CacheType v = CacheType::Q8_0;
  std::uint64_t max_pos = 0;
  bool fits = false;
  bool degraded = false;  // true when the request did not fit and the ladder moved
  std::string note;       // one line for the log: what was asked, what was accepted, what is short
};

// Resolve the ladder. `k_want`/`v_want`/`max_pos_want` are the request as the caller parsed it.
[[nodiscard]] CapacityDecision resolve_capacity(const CapacityInputs& in, CacheType k_want, CacheType v_want,
                                                std::uint64_t max_pos_want);

// llama-server's names for the formats, as the decoder parses them.
[[nodiscard]] const char* capacity_kv_name(CacheType type) noexcept;

}  // namespace oblinfer::arch::qwen35moe
