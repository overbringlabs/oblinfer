// SealKV: trellis-coded KV cache for the Inkling full-attention caches.
//
// Implementation of arXiv 2612.02036 (SealKV: Accurate Low-Bit KV Cache Compression for Faster LLM
// Inference; CC-BY 4.0) for this engine - clean-room from the paper; decisions on our hardware
// and rollback shapes are documented per constant. Each KV head's full cache is three disjoint
// regions: a BF16 sink of the first kSink tokens (positions whose error attention amplifies), a
// sealed interior of complete kBlock-token blocks coded by a CPTC trellis (arXiv 2611.22019,
// L=10 window), and a BF16 ring of the newest tokens. Sealing a block computes the block's
// per-channel mean (BMS), subtracts it, scales each row to the codebook's standard deviation, and
// writes b payload bits per value; reconstruction is exact-on-the-stored-code, so the attention
// kernel needs no dequantized round trip (S2/S3).
//
// FRAME (S3c-1 ruling, RAW-RING): the sink AND the ring store PLAIN BF16 rows in the true frame
// (seppia stores the ring pre-rotated; we do not). The Hadamard rotation is codec-internal:
// pack rotates in-register (SealPackArgs::rotate_src, byte-identity gated vs pre-rotated input),
// decode unrotates in-register (seal_decode.cuh). Consequence: all three regions read to
// attention as true-frame bf16 rows - the read arm is a row resolver over the existing bf16
// machinery, with no frame split in the softmax and no per-block mu bookkeeping.
//
// Layout per sealed block (head_dim d = 128, h = d/128 = 1 here; a later arm adds d = 256):
//   k block: [kBlock tokens][k bits * d] + [16 * bf16 scale a_t]        = k*k*d/8 + 2*kBlock B
//   v block: same with b_v                                              (v array separate, like k8v8 today)
//   aux    : one 144 B record per block, shared by K and V of one head:
//            64 B K mean codes (d x 4-bit) | 64 B V mean codes | 2+2 B BF16 scales m_k,m_v | 12 B pad
// Block arrays are indexed [block][head] so a head's blocks are strided, and the ring is indexed
// [ring_slot][head] - per-head contiguous inside a row, matching the [pos, heads, dim] full-cache
// row order the attn kernels already read (R-20261207-04 §5).
//
// Bit order (paper Eq. 1): a row of T = d values is coded by a circular bitstream c of b*T bits;
// the reconstruction window for value i is w_i = sum_{j<L} 2^j * c[(b*i + j) mod b*T], and
// xhat_i = a * C_L[w_i] + muhat. The bitstream stores c[k] at bit k of byte k/8 (LSB-first within
// the byte): w_i then spans ceil((L-1)/b)+1 consecutive bytes, read with two loads.
//
// Rollback: the seal region only ever contains blocks that ended at least kDelta tokens behind the
// frontier, so speculative rollback of up to kMaxVerify tokens never rewrites a sealed byte:
//   kRing = 256 physical slots, kTail = 240 logical (16 guard slots), kDelta = 208.
// The paper's vLLM frame uses W = 256, Delta = 226; we widen the guard for the m = 8 verify width
// of this engine's spec loop (D-20261207-09): frontier - (block_end + kDelta) >= kTail - kDelta =
// 32 > kMaxVerify = 8, and the tail itself is ring-only, never sealed.
//
// Codebook: CPTC L=10 with a0=0x39C0, a1=0x4E00 (paper §2.1, §4 refs [8]/[25]). The 1024 windows
// hash to 127 distinct values via h = (((a0*w) & 0xFFFF) >> 10) + (((a1*w) & 0xFFFF) >> 10),
// h < 64 -> table[h], else -table[126-h]; the 64 magnitudes are the conditional means of N(0,4)
// over the cumulative-probability cells of that histogram, symmetrised, rounded to E2M5 - the
// construction of Appendix F, evaluated here (see kCptc10Tab64 below; re-derived and asserted in
// tests/kernels/test_inkling_seal.cpp). Properties: mean 0, std 2.000764, range +/-6.75, 127
// distinct values, every entry exact in FP16 and BF16.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace oblinfer::arch::inkling::kernels::seal {

// --- frame geometry (model-independent) --------------------------------------------------------
inline constexpr int kBlock = 16;      // mean-sharing / sealing block size, paper §3.1
inline constexpr int kSink = 128;      // BF16 prefix tokens, paper §3.1 / seppia parity
inline constexpr int kRing = 256;      // physical BF16 ring slots per head
inline constexpr int kTail = 240;      // logical tail window (kRing - 16 guard slots)
inline constexpr int kDelta = 208;     // seal distance: block end sits >= kDelta behind frontier
inline constexpr int kHeadDim = 128;   // inkling head_dim (d); h = d/128 = 1
inline constexpr int kAuxBytes = 144;  // per-block K+V mean record
inline constexpr int kMaxVerify = 8;   // spec verify width this guard protects (decoder.cpp)

// --- codec constants ---------------------------------------------------------------------------
inline constexpr int kTrellisL = 10;            // CPTC window width L
inline constexpr uint32_t kCptcA0 = 0x39C0u;    // window hash multiplier a0 (paper App. F)
inline constexpr uint32_t kCptcA1 = 0x4E00u;    // window hash multiplier a1
inline constexpr float kSigmaC = 2.0f;          // codebook std target; rows scale to it
inline constexpr float kRhoEps = 1e-12f;        // std floor of Eq. (H residual scale)
inline constexpr float kMeanEps = 1e-30f;       // m floor of Eq. (10)
inline constexpr int kMeanBits = 4;             // beta_mu: offset-binary INT4 per channel
inline constexpr float kMeanQuant = 7.0f;       // m = bf16(||mu||_inf / 7), so u in [-7, 7]

// The 64-entry E2M5 magnitude table (fp16 bit patterns, ascending h -> descending value).
// Derived from the paper's published construction; properties asserted in the test.
inline constexpr uint16_t kCptc10Tab64[64] = {
    0x46C0u, 0x4600u, 0x45A0u, 0x4560u, 0x4520u, 0x44E0u, 0x44C0u, 0x44A0u,
    0x4480u, 0x4460u, 0x4440u, 0x4420u, 0x43E0u, 0x43A0u, 0x4380u, 0x4340u,
    0x4300u, 0x42E0u, 0x42A0u, 0x4280u, 0x4260u, 0x4220u, 0x4200u, 0x41C0u,
    0x41A0u, 0x4180u, 0x4160u, 0x4140u, 0x4100u, 0x40E0u, 0x40C0u, 0x40A0u,
    0x4080u, 0x4040u, 0x4020u, 0x4000u, 0x3FA0u, 0x3F60u, 0x3F20u, 0x3EC0u,
    0x3E80u, 0x3E40u, 0x3DE0u, 0x3DA0u, 0x3D60u, 0x3D20u, 0x3CE0u, 0x3C80u,
    0x3C40u, 0x3C00u, 0x3B80u, 0x3B00u, 0x3A40u, 0x39C0u, 0x3940u, 0x38C0u,
    0x3800u, 0x3700u, 0x3600u, 0x3500u, 0x3300u, 0x3100u, 0x2C00u, 0x0000u,
};

// Value of an fp16 pattern as double, IEEE-exact (constexpr; the subnormal path is unused here -
// every table entry is normal or +0).
constexpr double fp16_value(uint16_t h) {
  const int e = (h >> 10) & 0x1F;
  const uint32_t m = h & 0x3FFu;
  double v = 0.0;
  if (e == 0)
    v = static_cast<double>(m) * 5.9604644775390625e-8;
  else {
    double f = 1.0 + static_cast<double>(m) / 1024.0;
    for (int i = 0; i < 15 - e; ++i) f *= 0.5;
    for (int i = 0; i < e - 15; ++i) f *= 2.0;
    v = f;
  }
  return (h & 0x8000u) ? -v : v;
}

// The same table in value form (host and device constant memory both carry doubles; the fp16
// patterns are the storage truth, tests cross-check the two).
inline constexpr std::array<double, 64> make_cptc_tab64() {
  std::array<double, 64> t{};
  for (int i = 0; i < 64; ++i) t[static_cast<std::size_t>(i)] = fp16_value(kCptc10Tab64[i]);
  return t;
}
inline constexpr auto kCptcTab64 = make_cptc_tab64();
inline constexpr int kTab64N = 64;

// WHT sign vector: deterministic balanced +/-1 (64 of each). Our derivation (the paper only says
// "generated with seed zero, exactly D/2 signs of each value"): splitmix64(seed=0) draws the
// signs of channels 0..63, channels 64..127 take the complement. Frozen by this header; encoder
// and decoder must use the same map (it never travels with the code).
inline constexpr uint64_t splitmix64_next(uint64_t& x) {
  x += 0x9E3779B97F4A7C15ull;
  uint64_t z = x;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

struct SignVec {  // pos[c] = +1 for channel c, else -1
  bool pos[kHeadDim];
};

inline constexpr SignVec make_signs(uint64_t seed = 0) {
  SignVec s{};
  uint64_t x = seed;
  for (int c = 0; c < kHeadDim / 2; ++c) s.pos[c] = (splitmix64_next(x) >> 63) != 0;
  for (int c = kHeadDim / 2; c < kHeadDim; ++c) s.pos[c] = !s.pos[c - kHeadDim / 2];
  return s;
}

// The sign map as two bit masks (bit c of lo = channel c is +1; channels 64..127 are the
// complement, so hi is implicit). Both reference and device read these constants.
inline constexpr uint64_t make_sign_lo() {
  uint64_t m = 0;
  const SignVec s = make_signs();
  for (int c = 0; c < 64; ++c) if (s.pos[c]) m |= 1ull << c;
  return m;
}
inline constexpr uint64_t kSignLo = make_sign_lo();

// nvcc gives implicit __host__ __device__ only to constexpr unadorned functions (the S3b rotate
// helper calls this from device code), and constexpr inline is plain-C++ legal too (tests).
inline constexpr float seal_sign(int c) {
  const uint64_t m = (c < 64) ? kSignLo : ~kSignLo;
  return ((m >> (c & 63)) & 1ull) ? 1.0f : -1.0f;
}

// --- region geometry ---------------------------------------------------------------------------

// First position that is not yet ring: sealed interior covers [kSink, seal_boundary(N)), the ring
// covers [seal_boundary, N). One truth shared by pack and read: a block is sealed iff its end is
// <= N - kDelta (block_sealable below) - the previous stage-kTail form undercounted blocks for
// every N that was not a kBlock multiple (caught in S3b design: the step trigger and the read
// arm would have disagreed). Ring occupancy stays N - boundary <= kDelta + kBlock - 1 = 223 <= kTail.
constexpr int seal_boundary(int tokens) {
  if (tokens <= kSink) return tokens > 0 ? tokens : 0;
  const int avail = tokens - kDelta - kSink;  // rows behind the seal distance
  if (avail < kBlock) return kSink;           // no complete sealable block yet
  return kSink + (avail / kBlock) * kBlock;   // complete blocks only
}

constexpr bool block_sealable(int block_start, int tokens) {
  return block_start >= kSink && block_start + kBlock <= tokens - kDelta;
}

constexpr int sealed_blocks_at(int tokens) {  // complete sealed blocks for boundary B
  const int b = seal_boundary(tokens);
  return b <= kSink ? 0 : (b - kSink) / kBlock;
}

// Ring slot of position t (only valid for t >= kSink).
constexpr int ring_slot(int t) { return (t - kSink) & (kRing - 1); }
// Block index of a sealed position t (t >= kSink, t < seal_boundary).
constexpr int sealed_block(int t) { return (t - kSink) / kBlock; }

// --- byte sizes ----------------------------------------------------------------------------------
struct Spec {
  int b_k, b_v;
  std::size_t k_bytes;   // per block, per head: codes + 16 token scales
  std::size_t v_bytes;
  std::size_t aux_bytes;  // per block, per head (shared K+V mean record)
  std::size_t k_row;      // code bytes of one token row (scale excluded)
  std::size_t v_row;
};

constexpr std::size_t code_bytes(int b) { return kHeadDim * static_cast<std::size_t>(b) / 8; }

constexpr Spec spec(int b_k, int b_v) {
  const std::size_t cr = code_bytes(b_k), vr = code_bytes(b_v);
  return Spec{b_k, b_v,
              cr * kBlock + 2 * kBlock,  // 16 code rows + 16 BF16 token scales
              vr * kBlock + 2 * kBlock,
              static_cast<std::size_t>(kAuxBytes), cr, vr};
}
constexpr Spec spec_seal4() { return spec(4, 4); }   // D-20261207-09: ship rung
constexpr Spec spec_seal42() { return spec(4, 2); }
constexpr Spec spec_seal3() { return spec(3, 3); }
constexpr Spec spec_seal2() { return spec(2, 2); }

// Bytes per sealed token per head, each side (S4 capacity report asserts the frame totals of
// R-20261207-04 §4).
constexpr std::size_t bytes_per_tok(const Spec& s) {
  return (s.k_bytes + s.v_bytes + s.aux_bytes) / kBlock;
}

// Window hash CPTC Eq. (9) shared by encode/decode: value = +/-kCptc10Tab64[h].
constexpr int cptc_h(uint32_t w) {
  return static_cast<int>((((kCptcA0 * w) & 0xFFFFu) >> 10) + (((kCptcA1 * w) & 0xFFFFu) >> 10));
}

}  // namespace oblinfer::arch::inkling::kernels::seal
