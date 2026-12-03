// Fused shortconv of one LFM3 conv layer (semantics pinned against llama.cpp 51ab45e3c on
// 2026-12-02: lfm-base.cpp build_lfm_shortconv + CPU ssm_conv + build_conv_state_store):
//
//   z  = in_proj . cur                                   // [3*HIDDEN]: b | c | xin chunks
//   v  = b (*) xin
//   y[e] = c[e] * SUM_{j<6} W[e*7 + j]*state[e*6 + j] + W[e*7 + 6]*v[e]   // window = state old->new, v newest
//   state'[e*6 + j] = j < 5 ? state[e*6 + j+1] : v[e]                     // shift-left append
//
// No bias, no activation beyond the c gate (ssm_conv applies none for lfm3). W is the F32 plane of
// shortconv.conv.weight {7, HIDDEN} (ne0 = taps, channel-major stride 7); state is [HIDDEN][6],
// one block per layer, owned by the decoder.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace oblinfer::arch::lfm3 {

// One token (decode): z [3*HIDDEN] in, y [HIDDEN] out, state [HIDDEN][6] updated in place.
cudaError_t shortconv_decode(const float* z, const float* conv_w, float* state, float* y,
                             cudaStream_t stream);

// T tokens of one sequence, z rows [T][3*HIDDEN] -> y rows [T][HIDDEN], same state recurrence.
// Used by chunked prefill warm-up and the step-5 consistency gate; launch-bound for small T.
cudaError_t shortconv_chunk(const float* z, const float* conv_w, float* state, float* y, int tokens,
                            cudaStream_t stream);

} // namespace oblinfer::arch::lfm3
