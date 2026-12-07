// Per-layer n-gram embedding (PLE) host path of the Qwen4-35B-A3B: FP8 E4M3 n-gram row dequant,
// the fused device-side hash + gather for the VRAM-resident variant, the gated value / dilated conv
// mixer that feeds layer 2, and the conv-state fold speculative rollback commits with.
//
// Numerical semantics: the transformers 5.20.2 qwen4_exp modeling code, Qwen4MoeTextNGramEmbedding
// and the PLE mixer (the ground truth the checkpoint ships with), transcribed and confirmed against
// qwengine's ple.cu (github.com/satellitedown/qwengine).
//
//   E   = 16 FP8-E4M3 rows x 128 B, dequantized by weight_scale          -> BF16 [T][2048]
//   K   = key(E) BF16 [T][8192], V = value(E) BF16 [T][2048]             (linear area)
//   per 2048-wide stream s (X is the residual stack [T][4][2048]):
//     Kn_s = bf16(rmsnorm(K_s) * norm_key_s)
//     Qn_s = bf16(rmsnorm(X_s) * norm_query_s)
//     g_s  = sum_d Kn_s*Qn_s / sqrt(2048);  g_s = sign(g_s)*sqrt(max(|g_s|, 1e-6))
//     GV_s = bf16(sigmoid(g_s) * V)
//     c_s  = bf16(rmsnorm(GV_s) * norm_conv_s)
//     out  = GV + silu(w0*c[t-9] + w1*c[t-6] + w2*c[t-3] + w3*c[t])  (depthwise, 8192 channels)
//     X   += out
// All norms use eps 1e-6 (model_data EPS) with FP32 effective multipliers (1 + w). The conv state
// is the last 9 c vectors, BF16 [9][8192] oldest first (zero at sequence start).
//
// The n-gram hash (ple_store's ngram_row_ids and ple_gather_dequant agree on it): for token x_t
// with history h1 = x_{t-1}, h2 = (h1 == eos) ? eos : x_{t-2} (positions before sequence start
// read as eos):
//   mixed2 = x_t*m0 ^ h1*m1,  mixed3 = mixed2 ^ h2*m2
//   row[h] = mixed2 % size[h] + offset[h]   for heads 0..7   (bigrams)
//   row[h] = mixed3 % size[h] + offset[h]   for heads 8..15  (trigrams)
//
// Every kernel has a host oracle in ple_ref.cpp. Dequant and fold are bit-identical against their
// oracles (exact decode / pure moves); the mixer is fp32 on device with its own reduction orders,
// so oracle agreement there is a tolerance, not a bit-match - the repo's twin pattern (gr.h). The
// oracle's bf16_activations switch marks the rival reading (FP64 activations through gate and
// conv), so a refactor cannot slide onto it silently.
#pragma once

#include "arch/qwen4/model/model_data.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace oblinfer::arch::qwen4::kernels {

// PLE kernel geometry, derived from the pack's constants (model_data.h). The PLE shape is fixed by
// the checkpoint, so these are compile-time, not runtime arguments.
inline constexpr int PLE_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM;       // 16 hash heads
inline constexpr int PLE_ROW_BYTES = PLE_EMBED_DIM / PLE_HEADS;            // 128 B FP8 rows
inline constexpr int PLE_STREAMS = HC_COUNT;                               // 4 residual streams
inline constexpr int PLE_STREAM_HIDDEN = PLE_STREAMS * PLE_EMBED_DIM;      // 8192 channels
inline constexpr int PLE_CONV_STATE = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE;  // 9 oldest-first c vectors
inline constexpr int PLE_CONV_TAPS = PLE_CONV_KERNEL;                      // 4
inline constexpr int PLE_CONV_DILATION = NGRAM_SIZE;                       // 3
// Record-only (decode/verify) ple_mix runs over at most this many tokens: the spec verify width
// (oblinfer's verify widths are 1..4; qwengine's kMaxStepTokens is 8).
inline constexpr int PLE_MAX_STEP_TOKENS = 8;

static_assert(PLE_HEADS * PLE_ROW_BYTES == PLE_EMBED_DIM);
static_assert(PLE_CONV_STATE == 9);

// E[t][i] = bf16(e4m3(rows[t*2048 + i]) * weight_scale) from raw FP8 E4M3 rows [T][16][128].
// `rows` may live in host-mapped pinned memory or device memory and must be 16-byte aligned;
// E is BF16 [T][2048], 16-byte aligned. T == 0 is a no-op success.
cudaError_t ple_dequant(const std::uint8_t* rows, std::int32_t T, float weight_scale,
                        __nv_bfloat16* E, cudaStream_t stream);

// Device-resident contiguous FP8-E4M3 PLE table ([total_rows][128], 16-byte aligned) + hash
// parameters.
struct PleDeviceTable {
  const std::uint8_t* data = nullptr;
  std::int64_t multipliers[3] = {};
  std::int64_t head_sizes[PLE_HEADS] = {};
  std::int64_t head_offsets[PLE_HEADS] = {};
  std::int32_t eos = EOS_TOKEN_ID;
  float weight_scale = 1.0f;
};

// Fused device-side n-gram hash + gather from the VRAM-resident FP8 PLE table + BF16 dequant into
// E [T][2048]. When `history_dev` is non-null (CUDA-graph decode/verify), reads {prev1, prev2}
// from device memory; otherwise uses {prev1_host, prev2_host} directly (eager prefill).
cudaError_t ple_gather_dequant(const PleDeviceTable& table, const std::int32_t* tokens,
                               std::int32_t T, const std::int32_t* history_dev,
                               std::int32_t prev1_host, std::int32_t prev2_host, __nv_bfloat16* E,
                               cudaStream_t stream);

struct PleMixWeights {
  const float* norm_key = nullptr;    // [8192] (1 + w)
  const float* norm_query = nullptr;  // [8192] (1 + w)
  const float* norm_conv = nullptr;   // [8192] (1 + w)
  const float* conv_weight = nullptr; // [8192][4], tap 3 multiplies c[t]
};

// Scratch for ple_mix over T tokens (per-(token, stream) gate values). Caller-owned, 16-byte
// aligned; ple_mix CHECKS the size, so an under-sized buffer is loud.
[[nodiscard]] std::size_t ple_mix_workspace_bytes(std::int32_t T);

/**
 * X FP32 [T][4][2048] += out (see above). K bf16 [T][8192], V bf16 [T][2048]. c_record receives
 * c, BF16 [T][8192]; column t's conv reads c_record for t-9+3j >= 0 and conv_state[9 + t-9+3j]
 * otherwise.
 *   commit_state == false (decode/verify, T <= PLE_MAX_STEP_TOKENS): conv_state is read only;
 *     ple_fold later commits the accepted prefix of c_record.
 *   commit_state == true (prefill chunk, any T): afterwards conv_state = last 9 of
 *     (conv_state || c[0:T]).
 * Invalid arguments (null pointers, misaligned buffers, T outside [0, 65535], under-sized or
 * misaligned workspace, record-only T > PLE_MAX_STEP_TOKENS) return cudaErrorInvalidValue without
 * launching.
 */
cudaError_t ple_mix(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                    const PleMixWeights& w, __nv_bfloat16* conv_state, __nv_bfloat16* c_record,
                    std::int32_t T, bool commit_state, void* workspace,
                    std::size_t workspace_bytes, cudaStream_t stream);

// conv_state = last 9 of (conv_state || c_record[0:n]) with n = clamp(*n_commit, 0, max_commit)
// read from device memory (accepted drafts + 1). c_record is BF16 [>= max_commit][8192].
cudaError_t ple_fold(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
                     const std::int32_t* n_commit, std::int32_t max_commit, cudaStream_t stream);

// -------------------------------------------------------------------------------------- oracles

// Bit-identical host references for ple_dequant and ple_fold (NaN FP8 codes are not part of the
// contract - the checkpoint's table does not carry them).
void ple_dequant_ref(const std::uint8_t* rows, std::int32_t T, float weight_scale,
                     __nv_bfloat16* E);
void ple_fold_ref(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record, int n_commit,
                  int max_commit);

struct PleMixOracleArgs {
  const float* X = nullptr;                  // [T][4][2048] fp32 input
  const __nv_bfloat16* K = nullptr;          // [T][8192]
  const __nv_bfloat16* V = nullptr;          // [T][2048]
  const float* norm_key = nullptr;           // [8192] (1 + w)
  const float* norm_query = nullptr;         // [8192]
  const float* norm_conv = nullptr;          // [8192]
  const float* conv_weight = nullptr;        // [8192][4], tap 3 multiplies c[t]
  const __nv_bfloat16* conv_state = nullptr; // [9][8192] oldest first
  std::int32_t T = 0;
  float* X_out = nullptr;     // [T][8192] fp32 output (X + out)
  __nv_bfloat16* c_out = nullptr;  // [T][8192] BF16 c record
  float* gate_sig = nullptr;       // [T][4] sigmoid gates
};

// Which reading the oracle computes. All-default = the model's reading (BF16 activations through
// gate and conv). bf16_activations == false is the rival: FP64 activations all the way, conv taps
// reading the unrounded c. The test requires the device to differ materially from the rival, so a
// refactor cannot slide onto it (the gr.h pattern).
struct PleOracleReading {
  bool bf16_activations = true;
};

// The oracle itself: the FP64 chain over the same buffers the kernels take.
void ple_mix_oracle(const PleMixOracleArgs& args, const PleOracleReading& reading);

}  // namespace oblinfer::arch::qwen4::kernels