// LFM3 attention kernels (graphable, step 8): (1) per-head q/k RMSNorm + NeoX rope with K/V row
// stores, (2) SPLIT-K flash-decode over the GQA cache with the per-head sigmoid gate in the merge.
//
// Semantics pinned from llama.cpp 51ab45e3c lfm3.cpp/lfm-base.cpp + ggml-cuda (rope.cu:294,
// quantize.cu:54) on 2026-12-02 — see plan findings, step 6/7:
//   norm BEFORE rope; RMS over the full 128 head dims, eps = layer_norm_rms_epsilon;
//   rope: NeoX pairs (d, d+64) over the dimension_count=128 span; angle =
//   pos * (freq_base^(-2/128))^d / FACTORS[d]. The GGUF rope_freqs tensor holds FACTORS
//   (32x1.0 + 32x1e30): the 1e30 entries divide the angle to ~0 — THAT is HF
//   partial_rotary_factor=0.5 in the graph (only the first 32 pairs actually turn);
//   swa layers: no factor tensor, freq_base = 1e4;
//   scale = 1/sqrt(128); no softcap; gate = sigmoid(cur . wqkv_gate) per-head, applied pre-wo.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace oblinfer::arch::lfm3 {

// Positions/token arrive as DEVICE CELLS; rows derive from *pos in-kernel, so one graph capture
// replays at every position.

// One launch per (layer, token). q/k/v: raw GEMV rows; qn/kn: f32[128]; eps: rms epsilon;
// pos: device int (absolute position). factors: loaded rope_freqs (nullptr -> all 1.0, swa).
// k_base/v_base: LAYER cache base; destination row: ring_size ? *pos % ring_size : *pos.
// q_out [2048]; v_base null skips the v copy (v_in ignored then).
cudaError_t norm_rope_store(const float* q_in, const float* k_in, const float* v_in,
                            const float* qn, const float* kn, const float* factors, float theta_scale,
                            float eps, const int* pos, int ring_size, float* q_out, float* k_base,
                            float* v_base, cudaStream_t stream);

// Split-K decode attention for the token at *pos over the layer cache base:
//   live window: ring_size ? [max(0,*pos-ring_size+1), *pos] : [0,*pos]; row = ring t%ring : t.
//   k1: HEADS*max_chunks blocks (fixed grid for graph replay; out-of-range chunks exit after
//   reading *pos), online (m,l,o) per chunk into scratch; k2: HEADS blocks merge + sigmoid gate.
//   scratch m/l: [HEADS*max_chunks] each; scratch o: [HEADS*max_chunks*HEAD_DIM]. Caller-owned
//   (per-layer reuse is safe — the stream serializes). gate_logits [HEADS] pre-sigmoid.
cudaError_t attn_decode(const float* q_rot, const float* kc, const float* vc, const float* gate_logits,
                        const int* pos, int ring_size, float* scratch_m, float* scratch_l,
                        float* scratch_o, int max_chunks, float* y, cudaStream_t stream);

// Prefill: M queries. pos_m[M] on device. q/k/v/gate packed as [M][q_stride]; y as [M][y_stride].
// scratch_* laid out [M][HEADS*max_chunks] (o has *HEAD_DIM).
cudaError_t norm_rope_store_m(float* qkv, int q_stride, const float* qn, const float* kn,
                              const float* factors, float theta_scale, float eps, const int* pos_m, int M,
                              int ring_size, float* k_base, float* v_base, cudaStream_t stream);
cudaError_t attn_decode_m(const float* qkv, int q_stride, const float* kc, const float* vc, const int* pos_m,
                          int M, int ring_size, float* scratch_m, float* scratch_l, float* scratch_o,
                          int max_chunks, float* y, int y_stride, cudaStream_t stream);
// Prefill: 8 queries of one head share each KV row in smem. No split-K scratch.
cudaError_t attn_prefill_m(const float* qkv, int q_stride, const float* kc, const float* vc, const int* pos_m,
                           int M, int ring_size, float* y, int y_stride, cudaStream_t stream);

// Positions per split chunk. 128 (was 1024): the split grid was KV_HEADS x (ctx/ATTN_CHUNK)
// blocks of 4 warps, and at 1024 a short-context token ran 16 warps on 36 SMs.
inline constexpr int ATTN_CHUNK = 128;

} // namespace oblinfer::arch::lfm3
