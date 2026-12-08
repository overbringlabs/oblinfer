// SealKV codec reference gates (P-20261207-05 S1): published codebook properties, frame geometry,
// tail-biting fixed point, rate-distortion bands, and end-to-end block seal/unseal on model-like
// rows. Host gates run everywhere; the constant-memory / geometry mirror compares only on an
// sm_120 device (the device codec halves arrive with S2).
#include "arch/inkling/kernels/seal/seal.h"
#include "arch/inkling/kernels/seal/seal_ref.h"
#include "arch/inkling/kernels/seal/seal_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace oblinfer::arch::inkling::kernels::seal;
using namespace oblinfer::arch::inkling::kernels::seal::ref;

namespace {

bool ok = true;
void expect(bool c, const std::string& what) {
  if (!c) {
    std::printf("FAIL %s\n", what.c_str());
    ok = false;
  }
}

struct Rng {
  std::uint64_t x = 0x243f6a8885a308d3ull;
  std::uint32_t next() {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    return static_cast<std::uint32_t>((x * 0x2545F4914F6CDD1Dull) >> 32);
  }
  double normal() {  // Box-Muller
    double u1 = (next() + 1.0) / 4294967297.0;
    double u2 = next() / 4294967296.0;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979310 * u2);
  }
};

// --- 1. format math (R-20261207-04 §3 published table) --------------------------------------------

void test_spec() {
  const Spec s4 = spec(4, 4), s42 = spec(4, 2), s3 = spec(3, 3), s2 = spec(2, 2);
  expect(s4.k_bytes == 1056 && s4.v_bytes == 1056 && s4.aux_bytes == 144, "seal4 block sizes");
  expect(s42.v_bytes == 544 && s2.k_bytes == 544, "seal42/seal2 block sizes");
  expect(bytes_per_tok(s4) == 141, "seal4 bytes/token/head == 141");
  expect(bytes_per_tok(s42) == 109, "seal42 == 109");
  expect(bytes_per_tok(s3) == 109, "seal3 == 109");
  expect(bytes_per_tok(s2) == 77, "seal2 == 77");
  const double b4 = 8.0 * bytes_per_tok(s4) / (2.0 * kHeadDim);
  expect(std::fabs(b4 - 4.40625) < 1e-9, "seal4 bits/value == 4.40625");
  const double b2 = 8.0 * bytes_per_tok(s2) / (2.0 * kHeadDim);
  expect(std::fabs(b2 - 2.40625) < 1e-9, "seal2 bits/value == 2.40625");
}

// --- 2. frame geometry ---------------------------------------------------------------------------

void test_geometry() {
  expect(seal_boundary(0) == 0 && seal_boundary(1) == 1 && seal_boundary(127) == 127, "boundary small N");
  expect(seal_boundary(128) == 128 && seal_boundary(351) == 128 && seal_boundary(352) == 144 &&
             seal_boundary(383) == 160,
         "boundary from the seal distance (kDelta), not the stage");
  expect(seal_boundary(400) == 192 && seal_boundary(1000) == 784, "boundary staged");
  int prev = 0;
  for (int N = 1; N <= 4000; ++N) {
    const int b = seal_boundary(N);
    expect(b >= prev, "boundary monotone");
    prev = b;
    expect(b <= N, "boundary <= N");
    if (b > kSink) expect((b - kSink) % kBlock == 0, "boundary block-aligned");
    if (N >= kSink + kTail) expect(N - b <= kRing, "reader window fits the ring");
    if (b - kBlock >= kSink) expect(block_sealable(b - kBlock, N), "last exposed block sealable");
    if (b >= kSink && N > kSink && b + kBlock <= N)
      expect(!block_sealable(b, N), "boundary block NOT yet sealable (maximality)");
    if (N >= kSink + kDelta + 8 && b > kSink) expect(N - b >= kDelta - kRing + kTail, "seal lead time");
  }
  expect(ring_slot(128) == 0 && ring_slot(128 + kRing) == 0 && ring_slot(300) == 172, "ring slot wrap");
  expect(sealed_block(128) == 0 && sealed_block(128 + kBlock) == 1, "block index");
  expect(sealed_blocks_at(1000) == 41, "sealed blocks @1000 == (784-128)/16");
}

// --- 3. codebook properties (paper App. H) -------------------------------------------------------

void test_codebook() {
  const std::vector<double>& C = codebook1024();
  double sum = 0.0, sq = 0.0, mx = 0.0;
  bool signed_pair = true, mirror = true;
  for (int w = 0; w < 1024; ++w) {
    sum += C[w];
    sq += C[w] * C[w];
    mx = std::fabs(C[w]) > mx ? std::fabs(C[w]) : mx;
  }
  for (uint32_t w = 0; w < 1024; ++w) {
    const int h = cptc_h(w);
    const double v = C[w];
    const double t = half_decode(h < 64 ? kCptc10Tab64[h] : kCptc10Tab64[126 - h]);
    if (std::fabs(std::fabs(v) - t) > 0.0) signed_pair = false;
    if (v != 0.0 && !std::isfinite(v)) mirror = false;
  }
  std::vector<double> vs = C;
  std::sort(vs.begin(), vs.end());
  vs.erase(std::unique(vs.begin(), vs.end()), vs.end());
  const int distinct = static_cast<int>(vs.size());
  expect(distinct == 127, "127 distinct codebook values");
  expect(std::fabs(sum) < 1e-9, "codebook zero mean");
  expect(std::fabs(std::sqrt(sq / 1024.0) - 2.000764) < 2e-4, "codebook std == 2.000764");
  expect(std::fabs(mx - 6.75) < 1e-12, "codebook range +/- 6.75");
  expect(signed_pair && mirror, "table mirroring (h>=64 negates 126-h)");
  expect(half_decode(kCptc10Tab64[63]) == 0.0, "table tail is +0");
  bool e2m5 = true, bf16 = true;
  for (int i = 0; i < 64; ++i) {
    const double v = half_decode(kCptc10Tab64[i]);
    const double e = std::fabs(v);
    bool in_grid = false;
    for (int ee = 0; ee < 4 && !in_grid; ++ee)
      for (int mm = 0; mm < 32 && !in_grid; ++mm) {
        const double g = ee ? std::ldexp(1.0 + mm / 32.0, ee - 1) : mm / 32.0;
        if (g == e) in_grid = true;
      }
    if (!in_grid) e2m5 = false;
    if (static_cast<double>(bf16r(static_cast<float>(v))) != e) bf16 = false;
  }
  expect(e2m5, "every entry E2M5-representable");
  expect(bf16, "every entry exact in BF16");
}

// --- 4. rotation -----------------------------------------------------------------------------------

void test_rotate() {
  Rng r;
  const SignVec S = make_signs();
  int pos = 0;
  for (int c = 0; c < kHeadDim; ++c) pos += S.pos[c] ? 1 : 0;
  expect(pos == kHeadDim / 2, "sign vector balanced (64/64)");
  double worst_rt = 0.0, worst_nr = 0.0;
  for (int t = 0; t < 64; ++t) {
    float x[kHeadDim], xr[kHeadDim], xb[kHeadDim], back[kHeadDim];
    for (int c = 0; c < kHeadDim; ++c) x[c] = static_cast<float>(r.normal() * 2.0);
    for (int c = 0; c < kHeadDim; ++c) xb[c] = bf16r(x[c]);  // ring holds bf16
    rotate_row(xb, xr);
    double n0 = 0.0, n1 = 0.0, de = 0.0;
    for (int c = 0; c < kHeadDim; ++c) {
      n0 += double(xb[c]) * xb[c];
      n1 += double(xr[c]) * xr[c];
    }
    worst_nr = std::max(worst_nr, std::fabs(std::sqrt(n1 / (n0 + 1e-12)) - 1.0));
    unrotate_row(xr, back);
    for (int c = 0; c < kHeadDim; ++c) de = std::max(de, double(std::fabs(back[c] - xb[c])));
    worst_rt = std::max(worst_rt, de);
  }
  expect(worst_nr < 3e-3, "rotation preserves norm");
  expect(worst_rt < 3e-2, "unrotate inverts rotate (bf16 inputs)");
}

// --- 5. tail-biting fixed point + determinism -------------------------------------------------------

void test_viterbi() {
  Rng r;
  for (int b : {4, 3, 2}) {
    double tail_sum = 0.0, body_sum = 0.0;
    int tail_n = 0, body_n = 0;
    for (int t = 0; t < 24; ++t) {
      float z[kHeadDim];
      for (int c = 0; c < kHeadDim; ++c) z[c] = f16r(static_cast<float>(2.0 * r.normal()));
      std::vector<uint8_t> bits(code_bytes(b)), bits2(code_bytes(b));
      const double fc = encode_row(z, b, bits.data());
      const double cc = row_cost_circular(z, b, bits.data()) * kHeadDim;
      expect(std::fabs(cc - fc) < 1e-4 * (fc + 1.0), "reported cost == circular cost");
      encode_row(z, b, bits2.data());
      expect(bits == bits2, "encoder deterministic");
      // per-value errors: exact circular coding => boundary values pay like body values
      const std::vector<double>& C = codebook1024();
      const int bits_n = b * kHeadDim;
      auto werr = [&](int d) {
        uint32_t w = 0;
        for (int j = 0; j < kTrellisL; ++j)
          w |= static_cast<uint32_t>((bits[((b * d + j) % bits_n) >> 3] >> ((b * d + j) & 7)) & 1u) << j;
        const double e = z[d] - C[w];
        return e * e;
      };
      for (int d = 0; d < 3; ++d) { tail_sum += werr(kHeadDim - 1 - d); ++tail_n; }
      for (int d = 40; d < 60; ++d) { body_sum += werr(d); ++body_n; }
    }
    const double tr = tail_sum / tail_n, br = body_sum / body_n;
    char msg[128];
    std::snprintf(msg, sizeof msg, "b=%d exact-cycle tail/body distortion %.2f < 2.0", b, tr / br);
    expect(tr < 2.0 * br, msg);
  }
}

// --- 6. rate-distortion bands (paper Table 1 discipline) --------------------------------------------

void test_rate() {
  Rng r;
  double prev_be = 0.0;
  for (int b : {2, 3, 4}) {
    double dsum = 0.0;
    const int rows = 192;
    for (int t = 0; t < rows; ++t) {
      float z[kHeadDim];
      for (int c = 0; c < kHeadDim; ++c) z[c] = f16r(static_cast<float>(2.0 * r.normal()));
      std::vector<uint8_t> bits(code_bytes(b));
      encode_row(z, b, bits.data());
      dsum += row_cost_circular(z, b, bits.data());
    }
    const double mse = dsum / rows;                       // source var = 4 (sigma_C)
    const double be = -0.5 * std::log2(mse / 4.0);
    char msg[96];
    std::snprintf(msg, sizeof msg, "b=%d effective bits %.4f", b, be);
    std::printf("INFO %s\n", msg);
    expect(be > prev_be, "effective bits monotone in b");
    prev_be = be;
    if (b == 4) expect(be >= 3.70 && be <= 4.001, "b4 eff-bits band [3.70, 4.0] (exact DP, paper 3.79)");
    if (b == 3) expect(be >= 2.55 && be <= 3.10, "b3 eff-bits band [2.55, 3.1]");
    if (b == 2) expect(be >= 1.55 && be <= 2.15, "b2 eff-bits band [1.55, 2.15]");
  }
}

// --- 7. block seal/unseal on model-like rows ---------------------------------------------------------

void test_block() {
  Rng r;
  float mu_true[kHeadDim];
  float sig[kHeadDim];
  for (int c = 0; c < kHeadDim; ++c) {
    mu_true[c] = static_cast<float>(2.0 * r.normal());   // per-channel offsets survive rotation poorly
    sig[c] = static_cast<float>(0.2 + 0.8 * std::fabs(r.normal()));
  }
  sig[77] *= 8.0f;  // one spike channel (keys have outliers; RHT exists for exactly this)

  float rows[kBlock][kHeadDim], rows_rot[kBlock][kHeadDim];
  const float* rp[kBlock];
  for (int t = 0; t < kBlock; ++t) {
    float raw[kHeadDim];
    for (int c = 0; c < kHeadDim; ++c) raw[c] = bf16r(mu_true[c] + sig[c] * static_cast<float>(r.normal()));
    rotate_row(raw, rows_rot[t]);
    for (int c = 0; c < kHeadDim; ++c) rows_rot[t][c] = bf16r(rows_rot[t][c]);  // ring is rotated BF16
    rp[t] = rows_rot[t];
  }

  SideCodes codes;
  MeanRecord rec;
  float muhat[kHeadDim];
  seal_side(rp, 4, &codes, &rec, muhat);

  // mean record: within its own INT4 grid, and a quantization fixed point (re-quantizing the
  // STORED mean reproduces the record bit-exactly - the paper's idempotence requirement)
  double mse_mu = 0.0, var_mu = 0.0;
  for (int c = 0; c < kHeadDim; ++c) {
    double tm = 0.0;
    for (int t = 0; t < kBlock; ++t) tm += rows_rot[t][c];
    tm /= kBlock;
    mse_mu += (tm - muhat[c]) * (tm - muhat[c]);
    var_mu += tm * tm;
  }
  expect(std::sqrt(mse_mu / (var_mu + 1e-12)) < 0.35, "muhat within INT4-grid fidelity");
  MeanRecord rec_again;
  float muhat2[kHeadDim];
  quantize_mean(muhat, &rec_again, muhat2);
  expect(rec_again.m == rec.m && std::memcmp(rec_again.u, rec.u, sizeof rec.u) == 0 &&
             std::memcmp(muhat2, muhat, sizeof muhat2) == 0,
         "mean requantization is a bit-exact fixed point");

  float back[kBlock][kHeadDim];
  unseal_side(codes, 4, rec, back);
  double se = 0.0, sx = 0.0, worst = 0.0;
  for (int t = 0; t < kBlock; ++t)
    for (int c = 0; c < kHeadDim; ++c) {
      const double d = back[t][c] - rows_rot[t][c];
      se += d * d;
      sx += double(rows_rot[t][c]) * rows_rot[t][c];
      worst = std::max(worst, std::fabs(d));
    }
  const double rel = std::sqrt(se / (sx + 1e-12));
  std::printf("INFO seal4 block rel-rms %.4f (max abs %.3f)\n", rel, worst);
  expect(rel < 0.10, "seal4 block rel-rms < 10%");

  // idempotence: re-seal from the same rows -> bit-identical codes, record, and scales
  SideCodes codes2;
  MeanRecord rec2;
  seal_side(rp, 4, &codes2, &rec2, nullptr);
  expect(codes2.codes == codes.codes, "re-seal bit-identical codes");
  expect(rec2.m == rec.m && std::memcmp(rec2.u, rec.u, sizeof rec.u) == 0, "re-seal identical record");
  expect(std::memcmp(codes2.a, codes.a, sizeof codes.a) == 0, "re-seal identical scales");
}

// host: bf16 pattern bits -> value (the ring's storage truth)
inline float half_decode_bits(uint16_t h) {
  const uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void test_device_pack(int dev_index) {
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, dev_index) != cudaSuccess || p.major != 12) {
    std::printf("INFO device is sm_%d%d, not sm_120: pack bit-identity gate skipped\n", p.major, p.minor);
    return;
  }
  const int heads = 4, nblk = 2, nref = 3, bb = 4;
  const Spec sp = spec(bb, bb);
  Rng r;

  // synthetic rotated ring: model-like offsets + per-channel sigma + one spike channel per head
  std::vector<uint16_t> ring_k(static_cast<std::size_t>(kRing) * heads * kHeadDim, 0);
  std::vector<uint16_t> ring_v(ring_k.size(), 0);
  std::vector<uint16_t> scratch_k(static_cast<std::size_t>(nref) * kBlock * heads * kHeadDim, 0);
  std::vector<uint16_t> scratch_v(scratch_k.size(), 0);  // pre-rotation bf16 bits (mirror/pack src)
  for (int h = 0; h < heads; ++h) {
    float mu_c[kHeadDim], sig_c[kHeadDim];
    for (int c = 0; c < kHeadDim; ++c) {
      mu_c[c] = static_cast<float>(1.8 * r.normal());
      sig_c[c] = static_cast<float>(0.25 + 0.75 * std::fabs(r.normal()));
    }
    sig_c[77] *= 8.0f;
    for (int t = 0; t < kSink + nref * kBlock; ++t) {  // sink rows never read by pack; fill anyway
      for (int side = 0; side < 2; ++side) {
        float raw[kHeadDim], rot[kHeadDim];
        for (int c = 0; c < kHeadDim; ++c)
          raw[c] = bf16r(mu_c[c] + sig_c[c] * static_cast<float>(r.normal()) * (side ? 1.3f : 1.0f));
        rotate_row(raw, rot);
        if (t < kSink) continue;
        const int slot = (t - kSink) & (kRing - 1);
        uint16_t* dst = (side == 0 ? ring_k.data() : ring_v.data()) +
                        (static_cast<std::size_t>(slot) * heads + h) * kHeadDim;
        uint16_t* scr = (side == 0 ? scratch_k.data() : scratch_v.data()) +
                        (static_cast<std::size_t>(t - kSink) * heads + h) * kHeadDim;
        for (int c = 0; c < kHeadDim; ++c) {
          const uint16_t rb = static_cast<uint16_t>(std::bit_cast<uint32_t>(bf16r(raw[c])) >> 16);
          scr[c] = rb;
          dst[c] = rb;  // RAW-RING (S3c-1): the ring holds plain bf16 rows; rotation is codec-internal
        }
      }
    }
  }

  // host expectation via the reference codec on the same bf16 ring values (nref blocks; the
  // bulk pack below writes nblk of them, the step trigger seals the rest)
  std::vector<uint8_t> exp_k(static_cast<std::size_t>(nref) * heads * sp.k_bytes, 0);
  std::vector<uint8_t> exp_v(exp_k.size(), 0), exp_aux(static_cast<std::size_t>(nref) * heads * kAuxBytes, 0);
  for (int bi = 0; bi < nref; ++bi)
    for (int h = 0; h < heads; ++h)
      for (int side = 0; side < 2; ++side) {
        const std::vector<uint16_t>& ring = side == 0 ? ring_k : ring_v;
        std::vector<float> rows_store[kBlock];
        const float* rp[kBlock];
        for (int t = 0; t < kBlock; ++t) {
          const int slot = (bi * kBlock + t) & (kRing - 1);
          const uint16_t* src = ring.data() + (static_cast<std::size_t>(slot) * heads + h) * kHeadDim;
          rows_store[t].resize(kHeadDim);
          float raw_row[kHeadDim];
          for (int c = 0; c < kHeadDim; ++c) raw_row[c] = half_decode_bits(src[c]);
          rotate_row(raw_row, rows_store[t].data());
          // the codec's frame truth is bf16(rot(bf16(raw))): the device rotates the ring's bf16
          // rows in-register and rounds to bf16 before coding (seal_rotate_warp_bits) - the
          // reference must see the same values
          for (int c = 0; c < kHeadDim; ++c) rows_store[t][c] = bf16r(rows_store[t][c]);
          rp[t] = rows_store[t].data();
        }
        SideCodes codes;
        MeanRecord rec;
        seal_side(rp, bb, &codes, &rec, nullptr);
        uint8_t* ob = (side == 0 ? exp_k.data() : exp_v.data()) +
                      (static_cast<std::size_t>(bi) * heads + h) * sp.k_bytes;
        std::memcpy(ob, codes.codes.data(), kBlock * code_bytes(bb));
        for (int t = 0; t < kBlock; ++t)
          std::memcpy(ob + kBlock * code_bytes(bb) + 2 * t, &codes.a[t], 2);
        uint8_t* aux = exp_aux.data() + (static_cast<std::size_t>(bi) * heads + h) * kAuxBytes;
        for (int c = 0; c < kHeadDim / 2; ++c)
          aux[(side == 0 ? 0 : 64) + c] =
              static_cast<uint8_t>(rec.u[2 * c] | (rec.u[2 * c + 1] << 4));
        const uint16_t mb = static_cast<uint16_t>(std::bit_cast<uint32_t>(rec.m) >> 16);
        std::memcpy(aux + 128 + 2 * side, &mb, 2);
      }

  // device run
  uint16_t *drk = nullptr, *drv = nullptr;
  uint8_t *dk = nullptr, *dv = nullptr, *da = nullptr;
  int64_t* dpos = nullptr;
  cudaMalloc(&drk, ring_k.size() * 2);
  cudaMalloc(&drv, ring_v.size() * 2);
  cudaMalloc(&dk, exp_k.size());
  cudaMalloc(&dv, exp_v.size());
  cudaMalloc(&da, exp_aux.size());
  cudaMalloc(&dpos, 8);
  cudaMemcpy(drk, ring_k.data(), ring_k.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(drv, ring_v.data(), ring_v.size() * 2, cudaMemcpyHostToDevice);
  cudaMemset(dk, 0, exp_k.size());
  cudaMemset(dv, 0, exp_v.size());
  cudaMemset(da, 0, exp_aux.size());

  upload_codebook(0);
  SealPackArgs a{};
  a.ring_k = drk;
  a.ring_v = drv;
  a.k_blk = dk;
  a.v_blk = dv;
  a.aux = da;
  a.heads = heads;
  a.blk_first = 0;
  a.nblk = nblk;
  a.rotate_src = true;  // RAW-RING: the ring holds plain bf16; pack rotates in-register
  seal_pack_blocks(0, a);
  const cudaError_t le = cudaGetLastError();
  const cudaError_t se = cudaDeviceSynchronize();
  expect(le == cudaSuccess && se == cudaSuccess, "seal_pack_blocks launches clean");

  std::vector<uint8_t> got_k(exp_k.size()), got_v(exp_v.size()), got_aux(exp_aux.size());
  cudaMemcpy(got_k.data(), dk, got_k.size(), cudaMemcpyDeviceToHost);
  cudaMemcpy(got_v.data(), dv, got_v.size(), cudaMemcpyDeviceToHost);
  cudaMemcpy(got_aux.data(), da, got_aux.size(), cudaMemcpyDeviceToHost);
  int bad = 0;
  const std::size_t cmp_k = static_cast<std::size_t>(nblk) * heads * sp.k_bytes;
  const std::size_t cmp_a = static_cast<std::size_t>(nblk) * heads * kAuxBytes;
  for (std::size_t i = 0; i < cmp_k; ++i) bad += got_k[i] != exp_k[i];
  for (std::size_t i = 0; i < cmp_k; ++i) bad += got_v[i] != exp_v[i];
  for (std::size_t i = 0; i < cmp_a; ++i) bad += got_aux[i] != exp_aux[i];
  char msg[128];
  std::snprintf(msg, sizeof msg, "device pack bit-identical to reference (bad bytes = %d of %zu)",
                bad, cmp_k * 2 + cmp_a);
  expect(bad == 0, msg);
  if (bad != 0) {
    // first divergence, for diagnosis
    for (std::size_t i = 0; i < cmp_k; ++i)
      if (got_k[i] != exp_k[i]) { std::printf("   K diff @%zu got %02x want %02x\n", i, got_k[i], exp_k[i]); break; }
  }

  // idempotence: second pack over zeroed output -> identical
  cudaMemset(dk, 0, exp_k.size());
  cudaMemset(dv, 0, exp_v.size());
  cudaMemset(da, 0, exp_aux.size());
  seal_pack_blocks(0, a);
  cudaDeviceSynchronize();
  std::vector<uint8_t> again(got_k.size());
  cudaMemcpy(again.data(), dk, again.size(), cudaMemcpyDeviceToHost);
  expect(again == got_k, "device pack idempotent");

  // seal_step (counter trigger): seals [ctr, sealed_blocks_at(pos + step_m)). A verify round
  // advances the frontier by 1..8 and may roll it back - no boundary can be skipped, and
  // already-sealed bytes are never rewritten.
  int32_t* dctr = nullptr;
  cudaMalloc(&dctr, heads * 2 * sizeof(int32_t));
  a.pos_dev = dpos;
  a.ctr = dctr;
  const std::size_t kb = static_cast<std::size_t>(heads) * sp.k_bytes;  // one block of one side
  const std::size_t ab = static_cast<std::size_t>(heads) * kAuxBytes;
  auto step_at = [&](int64_t pos, int m) {
    cudaMemcpy(dpos, &pos, 8, cudaMemcpyHostToDevice);
    a.step_m = m;
    seal_step(0, a);
    cudaDeviceSynchronize();
  };
  auto block_state = [&](int bi, int fill) {  // fill < 0: expect reference bytes; else expect untouched
    std::vector<uint8_t> gk(kb), gv(kb), ga(ab);
    cudaMemcpy(gk.data(), dk + bi * kb, kb, cudaMemcpyDeviceToHost);
    cudaMemcpy(gv.data(), dv + bi * kb, kb, cudaMemcpyDeviceToHost);
    cudaMemcpy(ga.data(), da + bi * ab, ab, cudaMemcpyDeviceToHost);
    bool good = true;
    for (std::size_t i = 0; i < kb && good; ++i)
      good = good && gk[i] == (fill < 0 ? exp_k[bi * kb + i] : static_cast<uint8_t>(fill));
    for (std::size_t i = 0; i < kb && good; ++i)
      good = good && gv[i] == (fill < 0 ? exp_v[bi * kb + i] : static_cast<uint8_t>(fill));
    // aux: bytes 132..143 are pad - neither the kernel nor the reference writes them; don't care
    for (int h = 0; h < heads && good; ++h)
      for (std::size_t i = 0; i < 132 && good; ++i)
        good = ga[h * kAuxBytes + i] ==
               (fill < 0 ? exp_aux[(bi * heads + h) * kAuxBytes + i] : static_cast<uint8_t>(fill));
    return good;
  };
  auto ctr_at = [&](int idx) {
    int v = -1;
    cudaMemcpy(&v, dctr + idx, 4, cudaMemcpyDeviceToHost);
    return v;
  };
  cudaMemset(dk, 0xAA, exp_k.size());
  cudaMemset(dv, 0xAA, exp_v.size());
  cudaMemset(da, 0xAA, exp_aux.size());
  cudaMemset(dctr, 0, heads * 2 * sizeof(int32_t));
  step_at(359, 1);  // n = 360: avail 24 -> target 1: seals block 0 only, block 1 stays untouched
  bool c0 = block_state(0, -1), c1 = block_state(1, 0xAA), cc = ctr_at(0) == 1;
  bool s1 = c0 && c1 && cc;
  expect(s1, "step seals [ctr, target): block 0 at n=360");
  if (!s1) {  // clause-level verdict + first-divergence dump
    std::printf("   clauses: block0==ref %s, block1 untouched %s, ctr0==1 %s (ctr[0..7] =", c0 ? "y" : "N",
                c1 ? "y" : "N", cc ? "y" : "N");
    for (int i = 0; i < heads * 2; ++i) std::printf(" %d", ctr_at(i));
    std::printf(")\n");
    std::vector<uint8_t> gk(kb), gv(kb), ga(ab), ek(kb), ev(kb), ea(ab);
    cudaMemcpy(gk.data(), dk, kb, cudaMemcpyDeviceToHost);
    cudaMemcpy(gv.data(), dv, kb, cudaMemcpyDeviceToHost);
    cudaMemcpy(ga.data(), da, ab, cudaMemcpyDeviceToHost);
    std::memcpy(ek.data(), exp_k.data(), kb);
    std::memcpy(ev.data(), exp_v.data(), kb);
    std::memcpy(ea.data(), exp_aux.data(), ab);
    int dk_ = 0, dv_ = 0, da_ = 0;
    for (std::size_t i = 0; i < kb; ++i) { dk_ += gk[i] != ek[i]; dv_ += gv[i] != ev[i]; }
    for (std::size_t i = 0; i < ab; ++i) da_ += ga[i] != ea[i];
    std::printf("   block0 diffs: k %d/%zu v %d aux %d/%zu\n", dk_, kb, dv_, da_, ab);
  }
  step_at(368, 1);  // n = 369: target 2 -> block 1
  expect(block_state(1, -1) && block_state(2, 0xAA) && ctr_at(0) == 2, "step seals block 1 at n=369");
  step_at(352, 1);  // n = 353: target 1 < ctr=2 - rollback bounce, silent
  expect(block_state(1, -1) && block_state(2, 0xAA), "step silent on rollback bounce (target < ctr)");
  step_at(368, 1);  // recovery: target == ctr - silent, no re-pack
  expect(block_state(1, -1), "step silent on recovery (target == ctr)");
  step_at(376, 8);  // verify width 8: n = 384: target 3 -> block 2 (the exact-match trigger's skip case)
  expect(block_state(2, -1) && ctr_at(0) == 3, "step_m covers the verify frontier (n=384 from pos=376, m=8)");
  bool all_ctr = true;
  int32_t hc[8] = {};
  cudaMemcpy(hc, dctr, sizeof hc, cudaMemcpyDeviceToHost);
  for (int i = 0; i < heads * 2; ++i) all_ctr = all_ctr && hc[i] == 3;
  expect(all_ctr, "every (head, side) counter reached target");
  expect(block_state(0, -1) && block_state(1, -1) && block_state(2, -1),
         "step-sealed bytes bit-identical to reference for all blocks");

  // S3b-b2: the prefill mirror reproduces the host ring bits, and packing the raw scratch with
  // rotate_src=true seals byte-identical to packing the mirrored ring (prefill.cpp contract).
  auto aux_cmp = [](const uint8_t* g, const uint8_t* e) {  // bytes 132..143 pad: don't care
    for (std::size_t i = 0; i < 132; ++i)
      if (g[i] != e[i]) return false;
    return true;
  };
  uint16_t *dsk = nullptr, *dsv = nullptr, *drk2 = nullptr, *drv2 = nullptr;
  uint8_t *pk_ = nullptr, *pv_ = nullptr, *pa_ = nullptr;
  cudaMalloc(&dsk, scratch_k.size() * 2);
  cudaMalloc(&dsv, scratch_v.size() * 2);
  cudaMemcpy(dsk, scratch_k.data(), scratch_k.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(dsv, scratch_v.data(), scratch_v.size() * 2, cudaMemcpyHostToDevice);
  cudaMalloc(&drk2, ring_k.size() * 2);
  cudaMalloc(&drv2, ring_v.size() * 2);
  cudaMemset(drk2, 0, ring_k.size() * 2);
  cudaMemset(drv2, 0, ring_v.size() * 2);
  seal_mirror_rows(0, dsk, dsv, kSink, nref * kBlock, nullptr, nullptr, drk2, drv2, heads);
  expect(cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess, "seal_mirror_rows launches clean");
  std::vector<uint16_t> got_ring(ring_k.size());
  cudaMemcpy(got_ring.data(), drk2, ring_k.size() * 2, cudaMemcpyDeviceToHost);
  bool ring_ok = true;
  for (std::size_t i = 0; i < static_cast<std::size_t>(nref) * kBlock * heads * kHeadDim; ++i)
    ring_ok = ring_ok && got_ring[i] == ring_k[i];  // slots 0..nref*16-1 vs the raw host ring
  expect(ring_ok, "mirror ring bits == raw bf16 rows (RAW-RING scatter)");
  cudaMalloc(&pk_, exp_k.size());
  cudaMalloc(&pv_, exp_v.size());
  cudaMalloc(&pa_, exp_aux.size());
  SealPackArgs pa2{};
  pa2.ring_k = dsk;  // scratch as source
  pa2.ring_v = dsv;
  pa2.k_blk = pk_;
  pa2.v_blk = pv_;
  pa2.aux = pa_;
  pa2.heads = heads;
  pa2.blk_first = 0;
  pa2.nblk = nref;
  pa2.slot_base = 0;  // scratch index = kernel row coordinate (both kSink-relative)
  pa2.slot_mask = std::numeric_limits<int>::max();
  pa2.rotate_src = true;
  seal_pack_blocks(0, pa2);
  expect(cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess, "rotate_src pack launches clean");
  std::vector<uint8_t> g2k(exp_k.size()), g2v(exp_v.size()), g2a(exp_aux.size());
  cudaMemcpy(g2k.data(), pk_, g2k.size(), cudaMemcpyDeviceToHost);
  cudaMemcpy(g2v.data(), pv_, g2v.size(), cudaMemcpyDeviceToHost);
  cudaMemcpy(g2a.data(), pa_, g2a.size(), cudaMemcpyDeviceToHost);
  int p2bad = 0;
  for (std::size_t i = 0; i < g2k.size(); ++i) p2bad += g2k[i] != exp_k[i] || g2v[i] != exp_v[i];
  for (std::size_t bi = 0; bi < nref; ++bi)
    for (int h = 0; h < heads; ++h)
      p2bad += !aux_cmp(g2a.data() + (bi * heads + h) * kAuxBytes, exp_aux.data() + (bi * heads + h) * kAuxBytes);
  std::snprintf(msg, sizeof msg, "rotate_src pack == ring pack, bit-identical (bad = %d)", p2bad);
  expect(p2bad == 0, msg);
  cudaFree(dsk); cudaFree(dsv); cudaFree(drk2); cudaFree(drv2); cudaFree(pk_); cudaFree(pv_); cudaFree(pa_);

  // S3c-1 read side: the half-warp decode reproduces the host mirror bit-for-bit, and the
  // round-trip decode(pack(raw)) stays inside the seal4 error envelope. dk/dv/da hold the
  // step-sealed blocks 0..2 (bit-identical to exp, asserted above).
  uint16_t* dout = nullptr;
  const std::size_t dout_n = static_cast<std::size_t>(nref) * 2 * heads * kBlock * kHeadDim;
  cudaMalloc(&dout, dout_n * 2);
  seal_decode_test(0, dk, dv, da, dout, heads, nref);
  expect(cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess, "seal_decode_test launches clean");
  std::vector<uint16_t> got_dec(dout_n);
  cudaMemcpy(got_dec.data(), dout, dout_n * 2, cudaMemcpyDeviceToHost);
  auto bf2f = [](uint16_t h) { return std::bit_cast<float>(static_cast<uint32_t>(h) << 16); };
  const std::vector<double>& Ctab = codebook1024();
  int dbad = 0;
  double worst = 0.0;
  for (int bi = 0; bi < nref; ++bi)
    for (int side = 0; side < 2; ++side)
      for (int h = 0; h < heads; ++h)
        for (int t = 0; t < kBlock; ++t) {
          const uint8_t* ob = (side ? exp_v.data() : exp_k.data()) + (bi * heads + h) * sp.k_bytes;
          const uint8_t* rec = exp_aux.data() + (bi * heads + h) * kAuxBytes;
          const uint16_t a_bits = *reinterpret_cast<const uint16_t*>(ob + kBlock * code_bytes(4) + 2 * t);
          const float a_f = bf2f(a_bits);
          const uint32_t* words = reinterpret_cast<const uint32_t*>(ob + t * code_bytes(4));
          const float m_f = bf2f(*reinterpret_cast<const uint16_t*>(rec + 128 + 2 * side));
          float rowv[kHeadDim], tmp[kHeadDim];
          for (int i = 0; i < kHeadDim; ++i) {
            const uint64_t comb = (static_cast<uint64_t>(words[((i / 8) + 1) & 15]) << 32) | words[i / 8];
            const uint32_t w = (comb >> (4 * (i % 8))) & 0x3FFu;
            const uint32_t u = (rec[(i / 2) + (side ? 64 : 0)] >> (4 * (i & 1))) & 0xFu;
            // rotated basis: a * C_L[w] + muhat, then the caller unrotates (seal_ref::unseal_side)
            rowv[i] = static_cast<float>(Ctab[w]) * a_f + m_f * static_cast<float>(static_cast<int>(u) - 8);
          }
          unrotate_row(rowv, tmp);
          double se = 0.0, sx = 0.0;
          for (int i = 0; i < kHeadDim; ++i) {
            const float xh = tmp[i];
            const uint16_t want = static_cast<uint16_t>(std::bit_cast<uint32_t>(bf16r(xh)) >> 16);
            dbad += got_dec[(((bi * 2 + side) * heads + h) * kBlock + t) * kHeadDim + i] != want;
            const float orig =
                bf2f((side ? scratch_v : scratch_k)[static_cast<std::size_t>((bi * kBlock + t) * heads + h) *
                                                       kHeadDim + i]);
            se += double(xh - orig) * (xh - orig);
            sx += double(orig) * orig;
          }
          worst = std::max(worst, std::sqrt(se / (sx > 0 ? sx : 1.0)));
        }
  std::snprintf(msg, sizeof msg, "decode == host mirror, bit-identical (bad = %d of %zu)", dbad, dout_n);
  expect(dbad == 0, msg);
  std::snprintf(msg, sizeof msg, "round-trip decode(pack(raw)) rel-rms worst block %.4f < 0.08", worst);
  expect(worst < 0.08, msg);
  cudaFree(dout);

  cudaFree(drk); cudaFree(drv); cudaFree(dk); cudaFree(dv); cudaFree(da); cudaFree(dpos); cudaFree(dctr);
}

void test_device_rotate() {  // S3b store mirror: the warp FWHT == seal_ref::rotate_row + bf16 round
  const int nrows = 64;
  Rng r;
  std::vector<float> raw(static_cast<std::size_t>(nrows) * kHeadDim);
  for (float& x : raw) x = bf16r(static_cast<float>(3.5 * r.normal()));  // model-like bf16 values
  std::vector<uint16_t> want(raw.size());
  for (int i = 0; i < nrows; ++i) {
    float rot[kHeadDim];
    rotate_row(raw.data() + static_cast<std::size_t>(i) * kHeadDim, rot);
    for (int c = 0; c < kHeadDim; ++c)
      want[static_cast<std::size_t>(i) * kHeadDim + c] =
          static_cast<uint16_t>(std::bit_cast<uint32_t>(bf16r(rot[c])) >> 16);
  }
  float* draw = nullptr;
  uint16_t* dout = nullptr;
  cudaMalloc(&draw, raw.size() * sizeof(float));
  cudaMalloc(&dout, want.size() * 2);
  cudaMemcpy(draw, raw.data(), raw.size() * sizeof(float), cudaMemcpyHostToDevice);
  seal_rotate_rows(0, draw, dout, nrows);
  expect(cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess, "seal_rotate_rows launches clean");
  std::vector<uint16_t> got(want.size());
  cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (std::size_t i = 0; i < got.size(); ++i) bad += got[i] != want[i];
  char msg[96];
  std::snprintf(msg, sizeof msg, "device rotate bit-identical to reference (%d of %zu differ)", bad, got.size());
  expect(bad == 0, msg);
  cudaFree(draw);
  cudaFree(dout);
}

void test_device_mirror() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    std::printf("INFO no CUDA device: constant-memory gate skipped\n");
    return;
  }
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, dev) != cudaSuccess || p.major != 12) {
    std::printf("INFO device is sm_%d%d, not sm_120: constant-memory and pack gates skipped\n", p.major, p.minor);
    return;
  }
  upload_codebook(0);
  double back[kTab64N];
  expect(verify_codebook(back, 0), "codebook readback succeeds");
  bool same = true;
  for (int i = 0; i < kTab64N; ++i) same = same && back[i] == kCptcTab64[i];
  expect(same, "device constant memory == host codebook");
  SealDeviceConsts c{};
  fill_device_consts(&c, 0);
  expect(c.block == kBlock && c.sink == kSink && c.ring == kRing && c.tail == kTail &&
             c.delta == kDelta && c.head_dim == kHeadDim && c.aux_bytes == kAuxBytes &&
             c.sigma_c == kSigmaC && c.a0 == kCptcA0 && c.a1 == kCptcA1,
         "device geometry mirror == header");
  test_device_pack(dev);
  test_device_rotate();
}

}  // namespace

int main() {
  test_spec();
  test_geometry();
  test_codebook();
  test_rotate();
  test_viterbi();
  test_rate();
  test_block();
  test_device_mirror();
  std::printf(ok ? "kernels_seal PASS\n" : "kernels_seal FAIL\n");
  return ok ? 0 : 1;
}
