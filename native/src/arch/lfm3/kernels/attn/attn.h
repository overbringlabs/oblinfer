// LFM3 attention blocks: (1) per-head q/k RMSNorm + NeoX rope with K/V cache store, (2) warp-per-head
// flash-decode over the GQA cache with the per-head sigmoid gate folded into the output epilogue.
//
// Semantics pinned from llama.cpp 51ab45e3c lfm3.cpp/lfm-base.cpp on 2026-12-02:
//   norm BEFORE rope; RMS over the full 128 head dims, eps = lfm3.attention.layer_norm_rms_epsilon;
//   rope rotates ALL 128 head dims (lfm3.rope.dimension_count=128 — HF's partial_rotary_factor 0.5 is
//   baked into the shipped rope_freqs tensor, not the graph), NeoX pairing (i, i+64), 64 pairs;
//   full layers: freqs[i] = rope_freqs tensor (loaded, one per file, duplicated across layers);
//   swa layers:   no tensor — freqs[i] = 1/base_swa^(i/64) computed at kernel start (base 1e4);
//   scores*scale, scale = 1/sqrt(128); no logit softcap; causal over min(pos+1, window);
//   gate = sigmoid(cur . wqkv_gate) [HEADS], multiplied per-head onto the attention output BEFORE wo.
//
// Cache (f32 for steps 6-7; the dtype decision rides with the step-8 bench):
//   full layers: k/v [cap][KV_HEADS*HEAD_DIM], row = position;
//   swa layers:  ring [SWA_WINDOW][...], slot = pos % SWA_WINDOW (natural overwrite of expired taps).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ingine::arch::lfm3 {

// norm_rope + store: one launch per (layer, token).
//   q_in/k_in/v_in: raw GEMV rows [HEADS*128], [KV_HEADS*128], [KV_HEADS*128]
//   qn/kn: f32[128] per-head norm weights; eps: rms epsilon
//   freqs: f32[64] loaded tensor (full layers) — pass nullptr to compute from theta (swa layers)
//   k_cache/v_cache: row for full layers at k_cache + pos*512; swa rings at (pos % SWA_WINDOW)*512
cudaError_t norm_rope_store(const float* q_in, const float* k_in, const float* v_in,
                            const float* qn, const float* kn, const float* freqs, float theta,
                            float eps, int pos, bool swa_ring,
                            float* q_out, float* k_cache, float* v_cache, cudaStream_t stream);

// decode attention for one token at position pos over a seeded cache:
//   q_rot [HEADS*128] (from norm_rope_store), kc/vc cache rows, n_valid = number of live positions
//   (full: pos+1; swa: min(pos+1, SWA_WINDOW)), gate_logits [HEADS] raw (pre-sigmoid, from its GEMV)
//   y [HEADS*128] gated attention output, ready for the out_proj GEMV.
cudaError_t attn_decode(const float* q_rot, const float* kc, const float* vc, const float* gate_logits,
                        int n_valid, bool swa_ring, int pos, float* y, cudaStream_t stream);

} // namespace ingine::arch::lfm3
