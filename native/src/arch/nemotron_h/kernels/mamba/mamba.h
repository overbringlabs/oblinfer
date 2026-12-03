// Mamba-2 mixer for Nemotron-H. One layer's recurrent state is two device buffers: a causal conv1d history and
// the [heads, state, head_dim] SSM state. Both are owned by the decoder and updated in place.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace oblinfer::arch::nemotron_h::kernels {

struct MambaShape {
  int hidden = 0;      // residual width, in_proj input and out_proj output
  int inner = 0;       // gate width
  int conv_dim = 0;    // inner + 2 * groups * state
  int heads = 0;
  int groups = 0;
  int state = 0;       // SSM state rows
  int head_dim = 0;
  int conv_k = 4;

  int proj_rows() const noexcept { return inner + conv_dim + heads; }
};

inline constexpr MambaShape kLightningMamba{2688, 4096, 6144, 64, 8, 128, 64, 4};
inline constexpr MambaShape kBoltMamba{4096, 8192, 10240, 128, 8, 128, 64, 4};

struct MambaState {
  void* conv = nullptr;  // [batch, conv_k - 1, conv_dim] FP32, oldest row first
  void* ssm = nullptr;   // [batch, heads, state, head_dim] FP32
};

struct MambaCommon {
  const void* input = nullptr;     // [batch, hidden] FP32
  const void* in_proj = nullptr;   // FP8 E4M3 [proj_rows, hidden]
  const void* in_scale = nullptr;  // F32 scalar
  const void* a_log = nullptr;     // BF16 [heads], A = exp(a_log)
  const void* dt_bias = nullptr;   // BF16 [heads]
  const void* d = nullptr;         // BF16 [heads]
  const void* conv_w = nullptr;    // BF16 [conv_dim, conv_k]
  const void* conv_b = nullptr;    // BF16 [conv_dim]
  const void* norm_w = nullptr;    // BF16 [inner]
  const void* out_proj = nullptr;  // FP8 E4M3 [hidden, inner]
  const void* out_scale = nullptr; // F32 scalar
  MambaState state{};
  MambaShape shape = kLightningMamba;
  int batch = 1;
};

struct MambaStepArgs : MambaCommon {
  void* out = nullptr;  // [batch, hidden] FP32
};

struct MambaPrefillArgs : MambaCommon {
  const void* tokens_in = nullptr;  // [tokens, hidden] FP32; use this instead of `input`
  void* out = nullptr;              // [tokens, hidden] FP32
  int tokens = 0;
  int chunk = 128;                  // state is advanced in order, one chunk at a time
};

inline MambaStepArgs step_args(const MambaCommon& c) {
  MambaStepArgs a{};
  static_cast<MambaCommon&>(a) = c;
  return a;
}

inline MambaPrefillArgs prefill_args(const MambaCommon& c) {
  MambaPrefillArgs a{};
  static_cast<MambaCommon&>(a) = c;
  return a;
}

// Both functions advance the state in place and enqueue work on `stream`; neither synchronises or allocates
// persistent memory. Scratch is allocated asynchronously on `stream` and released the same way.
void mamba_step(const MambaStepArgs& args, cudaStream_t stream);
void mamba_prefill(const MambaPrefillArgs& args, cudaStream_t stream);

}  // namespace oblinfer::arch::nemotron_h::kernels
