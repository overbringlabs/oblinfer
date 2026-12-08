// Prefill kernels (new for oblinfer): the pieces of model.Model.prefill for a chunk of T tokens that the decode
// kernels do not cover. Launchers are raw-pointer, run on `stream`, never allocate or synchronise. Shapes are
// row-major (Python order). H = 2304; positions of chunk row t are pos0 + t.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace oblinfer::kernels::prefill {

inline constexpr int kHidden = 2304;
inline constexpr int kHeads = 24, kKvHeads = 8, kHeadDim = 128, kRel = 16, kRelExtent = 1024;
inline constexpr int kKvDim = kKvHeads * kHeadDim;  // 1024
inline constexpr int kInter = 1152, kExperts = 128, kTopK = 8;
inline constexpr int kAttnKeyTile = 64;    // keys per attention tile (tile bounds granularity)
inline constexpr int kAttnMaxTiles = 64;   // explicit-position key tiles per call (ring + chunk)

// ------------------------------------------------------------------------------------------------- GEMM

// cuBLASLt BF16 GEMM: C[M, N] (row-major, ldc) = A[M, K] (bf16, lda) . B[N, K]^T (bf16, ldb), FP32 accumulation
// and FP32 split-K reductions; C is bf16 (rounded once) or fp32.
class Gemm {
 public:
  Gemm();
  ~Gemm();
  Gemm(const Gemm&) = delete;
  Gemm& operator=(const Gemm&) = delete;
  void run(const __nv_bfloat16* A, int lda, const __nv_bfloat16* B, int ldb, void* C, int ldc, bool c_fp32, int M,
           int N, int K, cudaStream_t stream);
  // cuBLASLt native FP8 E4M3 GEMM (sm_120a, ~3.8x BF16 rate): C[M, N] (bf16, ldc) = Aq[M, K] . Bq[N, K]^T,
  // FP32 accumulation (FAST_ACCUM=0). Caller scales C by per-row/col scales.
  void run_fp8(const void* Aq, int lda, const void* Bq, int ldb, __nv_bfloat16* C, int ldc, int M, int N, int K,
               cudaStream_t stream);

 private:
  struct Impl;
  Impl* impl_;
};

// ------------------------------------------------------------------------------------------- attention

// Keys/values of one sliding visit for the chunk: rows [0, 1024) are the ring before the chunk, rotated so
// row i holds slot (pos0 + i) % 1024 (position order for a filled ring), rows [1024, 1024 + T) the chunk.
// ring_gather fills rows [0, 1024) and the positions of every row (kpos int32 [kpos_rows], -1 = empty, padding
// rows -1); attn_prep writes the chunk rows.
void ring_gather(const __nv_bfloat16* k_ring, const __nv_bfloat16* v_ring, const int64_t* ring_pos, int pos0, int T,
                 __nv_bfloat16* k_rows, __nv_bfloat16* v_rows, int* kpos, int kpos_rows, cudaStream_t stream);

// model.prefill's ring update: the last min(T, 1024) chunk rows (rows 1024.. of k_rows/v_rows) into their slots
// (pos % 1024), ring_pos = pos.
void ring_update(const __nv_bfloat16* k_rows, const __nv_bfloat16* v_rows, int pos0, int T, __nv_bfloat16* k_ring,
                 __nv_bfloat16* v_ring, int64_t* ring_pos, cudaStream_t stream);

// Per key tile of kAttnKeyTile rows: int4 {min valid position, max valid position, all rows valid, any valid}.
void key_tile_bounds(const int* kpos, int L, int4* bounds, cudaStream_t stream);

struct AttnPrepParams {
  const __nv_bfloat16* proj = nullptr;  // [T, ld] BF16-rounded projections in SEG order (fast.proj_layout)
  int ld = 0;
  int T = 0, pos0 = 0;
  bool full = false;
  const float* q_scale = nullptr;  // [24, 128], by absolute head
  const float* r_scale = nullptr;  // [24, 16]
  // full: k_static [4, cache_heads * 128] by lag; sliding: k_conv [cache_heads * 128, 4] conv1d order
  const float* k_w = nullptr;
  const float* v_w = nullptr;
  // [3, cache_heads * 128] previous conv inputs (read only; see conv_state_update)
  const float* conv_k = nullptr;
  const float* conv_v = nullptr;
  __nv_bfloat16* q = nullptr;      // out [T, 24, 128], by absolute head
  __nv_bfloat16* rel = nullptr;    // out [T, 24, 16]
  // out [T, cache_heads, 128] rows: bf16, or fp8 e4m3 (out_fp8: full caches with kv_fp8)
  void* k_out = nullptr;
  void* v_out = nullptr;
  bool out_fp8 = false;
  // SealKV (S3b-b2): optional bf16 scratch [T, cache_heads, 128] receiving the pre-e4m3 rows
  // (sink/ring mirror + pack source); null = off.
  void* k_bf16 = nullptr;
  void* v_bf16 = nullptr;
  // KV-head split (--kv-split): this call covers KV heads [head_begin, head_begin + head_count) of the 8 and
  // their query / rel heads (3 per KV head); the cache rows, conv state and k_static/v_static hold
  // `cache_heads` heads (this device's shard). proj, q, rel and q_scale/r_scale stay full width (absolute
  // heads). The defaults are the one-device call over all 8 heads.
  int head_begin = 0;
  int head_count = kKvHeads;
  int cache_heads = kKvHeads;
};
// model._qkv per token: q (scale, clip, tau, BF16), rel (scale, clip, tau, BF16), keys/values through the
// static (sliding) or dynamic (full) conv, BF16, key clip / value RMS norm, stored at the cache precision.
void attn_prep(const AttnPrepParams& p, cudaStream_t stream);

// rel_logits[t, h, d] = bf16(sum_j rel[t, h, j] * bf16(rel_proj[j, d])), rel bf16 [T, 24, 16], rel_proj fp32
// [16, 1024], out bf16 [T, 24, 1024]; heads [head0, head0 + heads) of the 24 (the KV-head split fills only
// its own shard's rows).
void rel_logits(const __nv_bfloat16* rel, const float* rel_proj, int T, __nv_bfloat16* out, cudaStream_t stream,
                int head0 = 0, int heads = kHeads);

struct AttnParams {
  const __nv_bfloat16* q = nullptr;  // [T, 24, 128]
  const void* k = nullptr;           // key rows [L, cache_heads, 128]: bf16, or fp8 e4m3 (kv_fp8)
  const void* v = nullptr;
  bool kv_fp8 = false;
  // SealKV read arm (S3c-3): with seal_k_blk set (full attention, kv_fp8 false), key/value rows
  // resolve from the true-frame regions instead of k/v: sink [0,kSink), sealed
  // [kSink, seal_boundary(L)), ring [boundary, L). Value fields (AttnParams passes by value to
  // the kernel - a host struct pointer would be dereferenced on device).
  const void *seal_sink_k = nullptr, *seal_sink_v = nullptr, *seal_ring_k = nullptr, *seal_ring_v = nullptr;
  const uint8_t *seal_k_blk = nullptr, *seal_v_blk = nullptr, *seal_aux = nullptr;
  const float* seal_cptc = nullptr;
  const int* kpos = nullptr;         // positions of the L keys (padded to tiles with -1), or null: key j at j
  const int4* bounds = nullptr;      // key_tile_bounds of kpos (with kpos)
  int L = 0;
  int T = 0, pos0 = 0;
  int window = 0;                    // 0: causal; else keys with 0 <= qpos - kpos < window
  const __nv_bfloat16* rel = nullptr;  // rel_logits [T, 24, 1024]
  const __nv_bfloat16* proj = nullptr; // [T, ld]: gate (sigmoid input) and sink logits in SEG order
  int ld = 0;
  __nv_bfloat16* out = nullptr;        // [T, 3072] = bf16(bf16(attention * sigmoid(lse - sink)) * sigmoid(gate))
  // KV-head split (--kv-split): this call covers KV heads [head_begin, head_begin + head_count) of the 8; the
  // key / value rows hold `cache_heads` heads (this device's shard) and q, rel, proj and out stay full width,
  // by absolute head. The defaults are the one-device call over all 8 heads.
  int head_begin = 0;
  int head_count = kKvHeads;
  int cache_heads = kKvHeads;
};
// flex.attend + the output gate of model._visit: scores (q.k)/sqrt(128) + rel bias (distance < 1024), masked,
// softmax with the per-head sink folded in through the log-sum-exp. Q.K in FP16 MMA with FP32 accumulation
// (Q and the staged keys convert BF16/E4M3 -> FP16 exactly, attention.cu); probabilities in FP16 (scaled by
// 2^15) times FP16 values (exact for BF16/E4M3 values in range), FP32 accumulation; FP32 softmax statistics.
void attention(const AttnParams& p, cudaStream_t stream);

// ----------------------------------------------------------------------------------------- convolutions

// model.static_conv on BF16-valued inputs: out[t, c] = (sum_j w[c, j] * ext[t + j] + x[t, c]) / sqrt(5),
// ext = [state (3 rows), x]; x bf16 [T, ld], w fp32 [C, 4], state fp32 [3, C], out fp32 [T, C].
void static_conv(const __nv_bfloat16* x, int ld, int T, int C, const float* w, const float* state, float* out,
                 cudaStream_t stream);

// state <- the last three rows of [state, x] (x bf16 [T, ld], C channels). Run after every reader of state.
void conv_state_update(float* state, const __nv_bfloat16* x, int ld, int T, int C, cudaStream_t stream);

// ---------------------------------------------------------------------------------------- message gates

// gin[g, t] = bf16([rms_norm(h[g, t]), rms_norm(msg[g, t])]) (bf16 [G, T, 2H]); h_g / msg_g fp32 [T, H].
struct GateRows {
  const float* h[3] = {};
  const float* msg[3] = {};
};
void gate_inputs(const GateRows& rows, int G, int T, __nv_bfloat16* gin, cudaStream_t stream);

// out[t] = bf16(rms_norm((1 - tanh(f)) * h + tanh(g) * msg) * norm_w); f, g fp32 [T, H] (the forget / gain
// products of the BF16 down projection).
void gate_apply(const float* h, const float* msg, const float* f, const float* g, const float* norm_w, int T,
                __nv_bfloat16* out, cudaStream_t stream);
// Fused rank-64 forget/gain projection + gate_apply: computes f = g16 . forget16^T and g = g16 . gain16^T
// on the fly via mma.m16n8k16 without materializing fpre/gpre in DRAM.
void gate_apply_fused(const float* h, const float* msg, const __nv_bfloat16* g16, const __nv_bfloat16* forget16,
                      const __nv_bfloat16* gain16, const float* norm_w, int T, __nv_bfloat16* out,
                      cudaStream_t stream);

// ------------------------------------------------------------------------------------------------- MoE

struct MoeWork {
  int* counts = nullptr;      // [128] (zeroed by moe_topk's caller)
  int* tiles_n = nullptr;     // [1]
  int4* tiles = nullptr;      // [moe_max_tiles(T)] {expert, first pair, pairs, 0}
  int* pair_token = nullptr;  // [T * 8] token of each expert-sorted pair
  int* pair_dst = nullptr;    // [T * 8] t * 8 + slot of each expert-sorted pair
  int* offs_split = nullptr;  // [1] pairs of experts < split (the 64/64 hop's owned-count boundary)
};
// (token, expert) pairs per grouped-GEMM tile: 32 for small chunks (T <= 512: few pairs per expert, deeper
// weight prefetch), 64 otherwise. OBLINFER_MOE_TILE_ROWS (32, 64 or 128) overrides it (benchmarks; 128 halves
// occupancy on both grouped paths — FP4 SMEM 56,320 B and MXFP8 99,328 B both exceed the 50,688 B occ-2
// budget).
int moe_tile_rows(int T);
inline int moe_max_tiles(int T) { return (T * kTopK + moe_tile_rows(T) - 1) / moe_tile_rows(T) + kExperts; }
// tile-list capacity for every chunk size up to max_T
int moe_tiles_capacity(int max_T);

// Router selection on FP32 logits [T, 128] (x . router^T): s = sigmoid, top-8 of s + bias (descending),
// wts = 8 s / (sum s + 1e-20); counts[e] += hits.
void moe_topk(const float* logits, const float* bias, int T, int* idx, float* wts, int* counts, cudaStream_t stream);
// Expert-sorted pair lists and moe_tile_rows(T)-pair tiles from idx and counts. With `split` in (0, 128) and
// w.offs_split set, the pair count of experts < split lands there (the 64/64 hop's compact boundary).
void moe_route(const int* idx, int T, const MoeWork& w, int split, cudaStream_t stream);

struct MoeExperts {
  int fmt = 0;  // 0 NVFP4, 1 MXFP8 (weights.py layouts)
  // The contiguous expert shard these weights hold: experts [ebase, ebase + ecount), each tensor's rows
  // starting at its first expert. The defaults are the whole table.
  int ebase = 0;
  int ecount = kExperts;
  const void* w13 = nullptr;
  const void* w13_scale = nullptr;
  const float* w13_factor = nullptr;
  const void* w2 = nullptr;
  const void* w2_scale = nullptr;
  const float* w2_factor = nullptr;
};
// Pre-quantized NVFP4 activation tensor (row-major [rows, K/2] e2m1 codes + [rows, K/16] ue4m3 block-16 scales).
struct Nvfp4Act {
  uint8_t* codes = nullptr;
  uint8_t* scales = nullptr;
};
// Dynamically quantize BF16 [rows, K] -> NVFP4 (K % 16 == 0). If row_split != nullptr:
//   take_hi == false -> quantize rows [0, *row_split); take_hi == true -> quantize rows [*row_split, rows).
void moe_quant_nvfp4(const __nv_bfloat16* x, int rows, int K, const Nvfp4Act& out, cudaStream_t stream,
                     const int* row_split = nullptr, bool take_hi = false);

// act[pair] = bf16(softcap(g, 4) * sigmoid(g) * softcap(u, 25)), g/u = bf16(W13_e . x[token]) (experts decoded
// exactly as model.decode_experts). x bf16 [T, H], act bf16 [T * 8, 1152] by sorted pair. Tiles whose expert is
// outside the shard are skipped (the device holding it runs them), so a shard may take a subset of the tiles.
// When a_fp4 != nullptr and e.fmt == 0, uses native sm_120a mxf4nvf4.m16n8k64 tensor cores on pre-quantized A.
void moe_gate_up(const MoeExperts& e, const __nv_bfloat16* x, int T, const MoeWork& w, __nv_bfloat16* act,
                 cudaStream_t stream, const Nvfp4Act* a_fp4 = nullptr);
// down[t * 8 + slot] = bf16(W2_e . act[pair]), bf16 [T * 8, H]. With `rank_base >= 0` the row goes to
// pair position - rank_base instead (compact return of a shard's owned pairs; pairs are expert-sorted, so a
// shard holding experts >= split owns the contiguous tail from rank_base).
void moe_down(const MoeExperts& e, const __nv_bfloat16* act, int T, const MoeWork& w, __nv_bfloat16* down,
              cudaStream_t stream, int rank_base = -1, const Nvfp4Act* a_fp4 = nullptr);
// out[t] = bf16(sum over slots in order of down[t, slot] * wts[t, slot]), bf16 [T, H].
void moe_combine(const __nv_bfloat16* down, const float* wts, int T, __nv_bfloat16* out, cudaStream_t stream);
// down[p] = down_hi[p] for every slot p = t * 8 + k whose expert is >= ebase (the slots the second device's
// shard owns in a 64/64 split); the others keep the rows this device wrote. Both bf16 [T * 8, H].
void moe_rows_merge(__nv_bfloat16* down, const __nv_bfloat16* down_hi, const int* idx, int T, int ebase,
                    cudaStream_t stream);
// Compact return: for pair p in [rank_base, T * 8), down[pair_dst[p]] = compact[p - rank_base]. Values are the
// rows the second device computed for the slots its shard owns, placed where moe_combine reads them.
void moe_rows_scatter(__nv_bfloat16* down, const __nv_bfloat16* compact, const int* pair_dst, int T,
                      int rank_base, cudaStream_t stream);
// Shard partial-combine (64/64 EP): sum only slots whose expert lies in [ebase, eend) into [T, H].
// FP16 output (14 MB for T=3072, 10-bit mantissa) cuts hop return 4x vs compact pairs; FP32 (28 MB) 2x;
// FP8 E4M3 codes (7 MB + a [T] f32 per-row-scale plane) halves f16 further — the block-wide per-row amax
// bounds the error to the E4M3 mantissa class (rel 2^-4 of the row max), gated as its own lossy rung.
void moe_combine_shard_f32(const __nv_bfloat16* down, const float* wts, const int* idx, int T, int ebase, int eend,
                           float* out, cudaStream_t stream);
void moe_combine_shard_f16(const __nv_bfloat16* down, const float* wts, const int* idx, int T, int ebase, int eend,
                           __half* out, cudaStream_t stream);
// FP8 rung: codes [T, H] u8 (per-row amax/448 scale plane, scale[t] = amax > 0 ? amax / 448 : 1).
void moe_combine_shard_fp8(const __nv_bfloat16* down, const float* wts, const int* idx, int T, int ebase, int eend,
                           uint8_t* codes, float* scale, cudaStream_t stream);
// Finish shard combine on GPU0: out[t, c] = bf16(sum0[t, c] + sum1[t, c]).
void moe_combine_add_f16(const float* sum0, const __half* sum1, int T, __nv_bfloat16* out, cudaStream_t stream);
void moe_combine_add_f32(const float* sum0, const float* sum1, int T, __nv_bfloat16* out, cudaStream_t stream);
void moe_combine_add_fp8(const float* sum0, const uint8_t* codes, const float* scale, int T, __nv_bfloat16* out,
                         cudaStream_t stream);

// ------------------------------------------------------------------------------------------------ misc

// int32 -> int64 token ids; a negative id (an image token, whose embedding row put_rows replaces) becomes
// `negative_as`, so the embedding lookup stays inside its table.
void widen_ids(const int32_t* in, int T, int64_t* out, int32_t negative_as, cudaStream_t stream);
// Dynamic per-row BF16 -> FP8 E4M3 quantization for native sm_120a FP8 dense GEMMs:
// xscale[m] = amax_row(m) / 448, xq[m, k] = e4m3(x[m, k] / xscale[m]). K must be a multiple of 8.
void quant_fp8_rows(const __nv_bfloat16* x, int M, int K, void* xq, float* xscale, cudaStream_t stream);
// In-place post-scale of FP8 GEMM output: C[m, n] = bf16(C[m, n] * row_scale[m] * col_scale[n]).
void scale_bf16_rows_cols(__nv_bfloat16* C, int ldc, const float* row_scale, const float* col_scale, int M, int N,
                          cudaStream_t stream);
// dst[r] = float(src[r]) for `count` rows of H: precomputed embedding rows (image tokens) over the rows of
// the embedding block. src bf16 [count, H], dst f32 [count, H].
void put_rows(const __nv_bfloat16* src, int count, float* dst, cudaStream_t stream);
// out[t * out_stride] = bf16(x[t]) per row, x fp32 [T, H] (DSpark taps).
void store_tap(const float* x, int T, __nv_bfloat16* out, int64_t out_stride, cudaStream_t stream);
// model.logits for one row: out[v] = 30 tanh(bf16(w_v . x) / 30), w bf16 [V, H] or FP8 rows dequantized
// as weights.dequant (bf16(fp8 * scale[v])); x bf16 [H].
void head_logits(const __nv_bfloat16* x, const void* w, const float* scale, int V, float* out, cudaStream_t stream);

}  // namespace oblinfer::kernels::prefill
