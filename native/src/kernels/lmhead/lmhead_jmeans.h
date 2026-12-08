#pragma once
// jmeans-MXFP6 exact-argmax lm_head, SHARED HOME (kernels/lmhead/).
//
// Provenance: PR-5f for Qwen4-35B-A3B (T-20261205-01, funded by D-20261207-11), ported from
// chenwainuo/qwen4_fast (Apache-2.0): the SHIPPED v2 pair (csrc/kernels_w16.cuh
// k_quantize_lmhead_bf16_to_mxfp6_v2 + k_tc_lmhead_jmeans_mxfp6_v2, which engine.cu wires at every
// call site), csrc/kernels_w15.cuh (k_jm_quant_and_preseed_bf16 + converters), csrc/kernels_tc.cuh
// §16 (exact BF16 survivor verify). v2 chosen over the unwired w15 fused variant because it is what
// their engine ships and runs (LDG.128 vectorized table reads); the w15 variant was not proven wrong
// - an early peaked-pool "failure" traced to an out-of-bounds in THIS repo's test harness (lessons).
// Moved here from arch/qwen4/kernels/head/ by the funded cross-pack port (D-20261208-03,
// P-20261208-02); a forwarding header keeps the qwen4 include path and namespace working.
//
// Adaptations to this repo (unchanged from PR-5f):
//   - The activation is FP32 (the trunk hands the head an fp32 vector); the reference took BF16.
//   - "Exact" is defined against the ADOPTING PACK's reference head arithmetic: for qwen4 it is
//     bit-identical ARGMAX of dense::gemv_bf16 (per-lane c=lane; c<2048; c+=32 fp32 chain +
//     shfl_down 16..1 reduce) followed by dense::argmax (ties -> smaller id). The seed dots and the
//     survivor re-score reproduce that arithmetic verbatim, so the ids anchor cannot flip by
//     construction. Non-argmax logits are NOT produced (the quality battery keeps the BF16 path;
//     greedy serving only consumes the id). A pack whose reference head is a different kernel (e.g.
//     an fp8 gemv) must port the seed/verify order to ITS reference - the exactness contract is
//     per-pack, the machinery is not.
//   - PDL chaining landed with port step 3 (c0732bc): the four kernels trigger/wait through
//     kernels/common/pdl.cuh, gated per pack (QWEN4_PDL).
//   - Survivors carry their bound (ub) so the final-tau re-prune skips stale candidates (their v2).
//
// The scheme (mathematically exact argmax at ~1.6 KB/row of scan instead of 4 KB/row of BF16):
//   1. One-time build: quantize W[v][2048] to planar MXFP6 e2m3 (lo4 1 KB + hi2 512 B + 64 UE8M0
//      block-32 scale bytes per row, MMA-interleaved) and precompute the exact bounds
//      ||w_v||_2 and ||w_v - w6_v||_2.
//   2. Per token b: quantize x -> MXFP8 e4m3 (block-32 UE8M0) with the exact ||x_hat||_2 and
//      ||x - x_hat||_2; seed tau[b] with the max REFERENCE-ORDER exact dot over 16 hot candidates.
//   3. Single fused scan: every vocab row gets an approximate score v via the native Blackwell
//      mma.kind::mxf8f6f4 m16n8k32 (A = e2m3 weights, B = e4m3 activations, 8 token columns free).
//      By Cauchy-Schwarz the true logit lies in [v - dm, v + dm] with
//          dm = ||x_hat||*eps_w + ||x - x_hat||*||w|| + 2e-3*||x_hat||*||w|| + 0.05
//      (last two terms: MMA block-scale/accumulate slack, their empirical constant). Rows whose
//      upper bound < tau are provably not the argmax; tau tightens online via atomicMax of lower
//      bounds (order-preserving float->int). Typical survivors on qwen4: ~20-500 of 248,320.
//   4. Exact pass: re-score survivors (skipping ub < final tau) with the reference arithmetic,
//      merge with the seed (ties -> smaller id). Overflow (survivors hit the cap) falls back to an
//      exact full-vocabulary scan - slow, but correct.
//
// Portability across packs:
//   - Width is RUNTIME (LmheadMxfp6::hidden): the chunk-64 interleaved layout is chunk-local
//     (hidden/128 independent 128-element chunks), so any hidden % 256 == 0 <= 2560 works and 2048
//     reduces to exactly the PR-5f constants (2048 = 16 chunks, 64 block-32s; 2304 = 18, 72).
//     qwen4/qwen35moe: 2048. inkling: 2304 - the arithmetic generalizes; the pack's own reference
//     head order is the remaining inkling question (P-20261208-02 step 4).
//   - Rows (vocabulary) are a runtime parameter, so the ctest can gate on a reduced table and any
//     V works today (V % 16 == 0 for the mma tile).
//   - The 16 seed ids are the most common short-ASCII tokens of the Qwen BPE family (shared by
//     qwen4 and qwen35moe). Seeds only tighten tau - a foreign tokenizer's ids cost survivors,
//     never exactness - but an adopter with a different family should re-derive the list.
//   - B is 1..8 (the mma N dimension); the same three kernels run for B=1 and B=8 unchanged, so
//     verify-width parity is automatic; a batch of 8 tokens amortizes the scan the same way the
//     BF16 GEMV batch amortizes it.
//
// Namespace: oblinfer::kernels::lmhead (the qwen4 forwarding header injects it into
// oblinfer::arch::qwen4::kernels for the existing call sites).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace oblinfer::kernels::lmhead {

// Survivor buffer cap per token (their JM_MAX_SURV); beyond it the exact pass scans the full vocab.
constexpr int kJmMaxSurv = 32768;
// Verify-pass block grid per token (128 threads = 4 warps each); the merge reduces this many partials.
constexpr int kJmPartBlocks = 256;
// Seed candidates: the 16 most common short-ASCII token ids of the Qwen BPE family (shared tokenizer
// lineage; any id outside [0, rows) falls back to another common candidate - the seed only tightens
// tau, so a bad pick costs survivors, never exactness).
constexpr int kJmSeedCount = 16;
inline constexpr int kJmCommonIds[kJmSeedCount] = {11,  13,  198, 220, 262, 279, 315, 323,
                                                   369, 374, 389, 25,  284, 304, 311, 90};
// The device __constant__ copy lives in lmhead_jmeans.cu; the ctest asserts it byte-identical to
// the host table via this accessor so the two cannot drift.
cudaError_t lmhead_get_seed_ids(int out[kJmSeedCount]);

// Device side table over the BF16 lm_head weights [rows, hidden]. Built once after upload.
// hidden must satisfy hidden % 256 == 0 and hidden <= 2560 (kJmMaxHidden); 2048 (qwen4,
// qwen35moe) and 2304 (inkling) are the shapes in play. The chunk-64 interleaved layout is
// CHUNK-LOCAL (hidden/128 independent 128-element chunks), so the width is runtime arithmetic,
// not a template: 2048 reduces to exactly the PR-5f constants.
struct LmheadMxfp6 {
  uint8_t* lo4 = nullptr;   // [rows, hidden/2] low nibbles, MMA-interleaved
  uint8_t* hi2 = nullptr;   // [rows, hidden/4] high 2-bit pairs, same interleave
  uint8_t* sc = nullptr;    // [rows, hidden/32] UE8M0 scale per block-32
  float* w_norm = nullptr;  // [rows] ||w_v||_2
  float* fp6_eps = nullptr; // [rows] ||w_v - w6_v||_2
  int rows = 0;
  int hidden = 2048;
};

// Per-step scratch, B <= 8 sized once (rows stride kJmMaxHidden; the real width is in the table).
struct LmheadJmScratch {
  uint8_t* x_fp8 = nullptr;   // [8, kJmMaxHidden]
  uint8_t* x_sc = nullptr;    // [8, kJmMaxHidden/32]
  float* x_hat_norm = nullptr;  // [8]
  float* x_err_norm = nullptr;  // [8]
  int* tau_ord = nullptr;     // [8] ordered-int online lower bound
  float* seed_tau = nullptr;  // [8] exact reference-order seed max
  int64_t* seed_id = nullptr; // [8] argmax seed candidate (ties -> smaller id)
  int* surv_ids = nullptr;    // [8, kJmMaxSurv]
  float* surv_ub = nullptr;   // [8, kJmMaxSurv] upper bounds, for the final-tau re-prune
  int* surv_cnt = nullptr;    // [8]
  float* part_val = nullptr;  // [8, 64]
  int* part_id = nullptr;     // [8, 64]
};

// Allocate/release the side table (device). rows % 16 must be 0; hidden % 256 == 0, <= 2560.
cudaError_t lmhead_mxfp6_alloc(LmheadMxfp6& t, int rows, int hidden = 2048);
cudaError_t lmhead_mxfp6_build(LmheadMxfp6& t, const __nv_bfloat16* w, cudaStream_t stream);
void lmhead_mxfp6_free(LmheadMxfp6& t);
cudaError_t lmhead_jm_scratch_alloc(LmheadJmScratch& s);
void lmhead_jm_scratch_free(LmheadJmScratch& s);

// The whole exact-argmax head: preseed+quant -> fused MXFP6 scan -> exact survivor verify -> merge.
// x is [B, 2048] FP32 (row stride 2048); out_ids receives B device ints. grid is the scan launch in
// CTAs of 128 threads (wave-fit to the card, e.g. 5 * SM count; rows/16 upper bound applies).
// seed_ids optionally supplies [B, kJmSeedCount] device ints (draft candidates) replacing the
// static hot list; nullptr is always safe. pdl_env names the pack's gate variable ("QWEN4_PDL").
cudaError_t lmhead_exact_argmax(const LmheadMxfp6& t, const __nv_bfloat16* w, const float* x, int B,
                                int* out_ids, LmheadJmScratch& s, int grid, cudaStream_t stream,
                                const int* seed_ids = nullptr, const char* pdl_env = "QWEN4_PDL");

// Host mirrors (lmhead_ref.cpp) - the ctest compares these against the device pipeline:
// reference-order logits + argmax over [0, rows), and the byte-exact build mirror. hidden defaults
// to 2048; audit/ideal-dot read t.hidden.
void lmhead_reference_argmax_cpu(const __nv_bfloat16* w, const float* x, int B, int rows, int* out_ids,
                                 int hidden = 2048);
void lmhead_mxfp6_build_cpu(LmheadMxfp6& t, const __nv_bfloat16* w, int rows, int hidden = 2048);  // mallocs t members
void lmhead_mxfp6_free_host(LmheadMxfp6& t);
// Audit helper: worst |approx - exact| over all rows vs the kernel's dm for one token (fp32 dequant
// of the side table, exact-order dot). Returns worst ratio (must be <= 1.0 for the bounds to hold).
double lmhead_bound_audit_cpu(const LmheadMxfp6& t, const __nv_bfloat16* w, const float* x, int rows);

// Bisection surface for the ctest (PR-5f fragment debugging, 2026-12-08):
// Host mirror of the preseed activation quantizer: x_fp8 [hidden] codes, x_sc [hidden/32] bytes, norms.
void lmhead_quant_act_cpu(const float* x, uint8_t* x_fp8, uint8_t* x_sc, float* x_hat_norm,
                          float* x_err_norm, int hidden = 2048);
// Ideal dequant dot for ONE row from the HOST-mirror side table: sum_k deq(W6[r,k])*deq(x̂[k]) in fp64.
double lmhead_ideal_dot_cpu(const LmheadMxfp6& t, int row, const uint8_t* x_fp8, const uint8_t* x_sc);
// Ordered-int inverse (host) and the reference single-row fp32 chain (host) for dump diagnostics.
float ordered_int_to_float_cpu(int i);
double gemv_row_reference_cpu(const __nv_bfloat16* wrow, const float* x, int hidden = 2048);
// Device debug: full approximate-score vector y[r] = the scan's mma result for the token already in
// the scratch (run lmhead_exact_argmax once first to populate x̂). No bounds, no pruning - this is
// the raw pairing the prune consumes, for fragment-bisection against lmhead_ideal_dot_cpu. B=1.
cudaError_t lmhead_debug_scores(const LmheadMxfp6& t, const LmheadJmScratch& s, float* y, int grid,
                                cudaStream_t stream);

}  // namespace oblinfer::kernels::lmhead
