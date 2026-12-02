// LFM3 attention kernels: (1) per-head q/k RMSNorm + NeoX rope with direct K/V row stores,
// (2) warp-per-head flash-decode over the GQA cache with the per-head sigmoid gate folded into the
// output epilogue. Caller owns cache geometry (rows passed explicitly; ring slots by ring_mod).
//
// Semantics pinned from llama.cpp 51ab45e3c lfm3.cpp/lfm-base.cpp on 2026-12-02:
//   norm BEFORE rope; RMS over the full 128 head dims, eps = lfm3.attention.layer_norm_rms_epsilon;
//   rope rotates ALL 128 head dims (lfm3.rope.dimension_count=128 — HF's partial_rotary_factor 0.5 is
//   baked into the shipped rope_freqs tensor, not the graph), NeoX pairing (i, i+64), 64 pairs;
//   full layers: freqs[i] = rope_freqs tensor (loaded); swa: freqs[i] = 1/base_swa^(i/64) at runtime;
//   scale = 1/sqrt(128); no softcap; gate = sigmoid(cur . wqkv_gate) applied per-head pre-wo.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ingine::arch::lfm3 {

// One launch per (layer, token). q/k/v: raw GEMV rows; qn/kn: f32[128]; eps: rms epsilon;
// pos: absolute position. llama.cpp rope math: angle = pos * theta_scale^d / factors[d], where
// theta_scale = powf(base, -2/HEAD_DIM) (host), factors = the loaded rope_freqs FACTOR tensor
// (nullptr -> all 1.0, i.e. swa layers). 1e30 factors pass dims through unrotated.
// q_out [2048]; k_row/v_row [512] destination rows (null v_row skips the v copy).
cudaError_t norm_rope_store(const float* q_in, const float* k_in, const float* v_in,
                            const float* qn, const float* kn, const float* factors, float theta_scale,
                            float eps, int pos, float* q_out, float* k_row, float* v_row,
                            cudaStream_t stream);

// Decode attention for the token at absolute position pos over n_valid live rows:
//   row(t_abs) = ring_mod ? t_abs % ring_mod : (t_abs - (pos - n_valid + 1));
//   kc/vc = layer cache base (row 0 for full). gate_logits [HEADS] pre-sigmoid. y [HEADS*128].
cudaError_t attn_decode(const float* q_rot, const float* kc, const float* vc, const float* gate_logits,
                        int n_valid, int pos, int ring_mod, float* y, cudaStream_t stream);

} // namespace ingine::arch::lfm3
