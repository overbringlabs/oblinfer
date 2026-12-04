// Elementwise kernels of the shared Qwen3.5/3.6/3.8 vision tower (transformers Qwen3_5VisionModel /
// Qwen3_5MoeVisionModel — verified identical key sets and forwards). Matrix products run through
// vision::qwen3vl::Bf16Gemm (BF16 operands, FP32 accumulation); the residual stream, LayerNorm, softmax
// and GELU are FP32. One image at a time, no class token, no layer scale, no pre-LayerNorm.
//
// Token order. An image of rows x cols merged tiles (32x32 pixels each) has S = 4 * rows * cols patches
// in merge-block order: tile t owns patches 4t .. 4t+3 = its (0,0), (0,1), (1,0), (1,1) quadrants, so a
// tile's patches are contiguous and the merger is a reshape. Patch p sits at (pr, pc) =
// (2*(t/cols) + q/2, 2*(t%cols) + q%2) with t = p/4, q = p%4. Buffers hold Sp >= S rows (Sp a multiple
// of 64); rows >= S are padding that no valid row reads.
//
// Differences from Inkling-2's tower that must NOT be regressed (all verified against the checkpoints
// and transformers 5.20.2 sources):
//   * patch rows are (c, t, py, px) of a STATIC image (frame duplicated over t = 0, 1): 3*2*16*16 = 1536
//     values, laid out exactly as the Conv3d weight [1152, 3, 2, 16, 16] is stored, so the projection is
//     the raw checkpoint GEMM (K = 1536). No temporal pre-sum, no right/bottom padding.
//   * learned pos_embed table 48 x 48, bilinear resample with align_corners = TRUE.
//   * 2-D axial vision RoPE, split-half pairs (d, d + 36): pairs d < 18 turn with the ROW (H) axis,
//     18 <= d < 36 with the COLUMN (W) axis (opposite of Inkling), inv_freq[j] = 10000^(-2j/36).
//   * block MLP activation is gelu_pytorch_tanh; the PatchMerger fc1 activation is exact GELU (erf).
//   * attn.proj HAS a bias; merger.linear_fc2 HAS a bias; merger.norm (LayerNorm 1152) runs BEFORE the
//     2x2 concat.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace oblinfer::vision::qwen3vl {

inline constexpr int HIDDEN = 1152;          // residual width
inline constexpr int HEADS = 16;
inline constexpr int HEAD_DIM = 72;          // HIDDEN / HEADS
inline constexpr int ROPE_HALF = 36;         // split-half rotation pairs per vector
inline constexpr int ROPE_FREQS = 18;        // frequencies per axis (row 0..17, col 18..35)
inline constexpr int PATCH = 16;             // pixels per side of a patch
inline constexpr int TILE = 32;              // pixels per side of a merged tile (one LM token)
inline constexpr int PATCH_DIM = 1536;       // 3 * 2 * 16 * 16 values per static-image patch row
inline constexpr int POS_GRID = 48;          // the learned position table is 48 x 48
inline constexpr int MLP_DIM = 4304;
inline constexpr int MERGED = 4608;          // 4 patches of 1152
inline constexpr int LAYERS = 27;
inline constexpr float LN_EPS = 1e-6f;

enum class ActKind : int { None = 0, GeluTanh = 1, GeluErf = 2 };

// out[p * 1536 + i] = bf16((v - 127.5) / 127.5), i = ((c * 2 + t) * 16 + py) * 16 + px (i.e. the Conv3d
// operand layout of the checkpoint weight), pixel = (pr * 16 + py, pc * 16 + px) of patch p's frame t
// (a static image: the same pixel for t = 0 and 1). rgb u8 [height, width, 3] with both sides exact
// multiples of 32; out bf16 [out_rows, 1536]; rows >= S = 4 * rows * cols are zero.
void patchify(const std::uint8_t* rgb, int height, int width, int rows, int cols, __nv_bfloat16* out, int out_rows,
              cudaStream_t stream);

// h[p] = patches[p] + pos_embed(p), the 48x48 table bilinearly resampled with align_corners=true to
// the Hp = 2*rows x Wp = 2*cols patch grid: src = pr * 47 / (Hp - 1) (0 when Hp == 1), taps
// floor/floor+1 clamped to [0, 47]. patches f32 [S, 1152] (conv output with bias), pos_table bf16
// [2304, 1152], h f32 [out_rows, 1152]; rows >= S are zero.
void embed_assemble(const float* patches, const __nv_bfloat16* pos_table, int rows, int cols, float* h, int out_rows,
                    cudaStream_t stream);

// x += bias (FP32, in place). x f32 [M, N], bias f32 [N].
void add_bias(float* x, const float* bias, int M, int N, cudaStream_t stream);

// LayerNorm over HIDDEN columns, FP32 statistics, eps = LN_EPS: out[m] = (x - mean) / sqrt(var + eps) *
// w + b. out bf16 [M, 1152] or, with out_fp32, f32 [M, 1152] (may alias x).
void layernorm(const float* x, const float* w, const float* b, int M, void* out, bool out_fp32, cudaStream_t stream);

// Attention inputs from qkv f32 [Sp, 3456] = [q | k | v] (before bias). Adds bias f32 [3456], rotates
// q and k by the patch's 2-D axial angles (pair j < 18 by the ROW coordinate pr, 18 <= j < 36 by the
// COLUMN pc, angle = axis * inv_freq[j % 18]; (a, b) -> (a cos - b sin, a sin + b cos) over (d, d + 36))
// and writes q, k bf16 [16, Sp, 72] head-major, vt bf16 [16, 72, Sp] values transposed. Rows >= S zero.
void qkv_post(const float* qkv, const float* bias, const float* inv_freq, int rows, int cols, int out_rows,
              __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* vt, cudaStream_t stream);

// p[m] = bf16(softmax(scale * scores[m, 0:S])) with zeros in columns >= S. scores f32 [M, ld], p [M, ld].
void softmax_rows(const float* scores, int M, int ld, int S, float scale, __nv_bfloat16* p, cudaStream_t stream);

// out = bf16(act(x + bias)); act from ActKind. x f32 [M, N], bias f32 [N] or null, out bf16 [M, N].
void bias_act(const float* x, const float* bias, std::int64_t M, int N, ActKind act, __nv_bfloat16* out,
              cudaStream_t stream);

// Residual: h += y + bias. y, h f32 [M, N]; bias f32 [N].
void bias_residual(const float* y, const float* bias, std::int64_t M, int N, float* h, cudaStream_t stream);

// Merger input: out[t] = bf16( layernorm(h)[4t .. 4t+3] ) — merger.norm (LayerNorm 1152, w/b f32) on
// every patch row FIRST, then the four rows of tile t concatenated into 4608 (no copy needed beyond the
// LN), for t < N; rows N .. out_rows are zero. h f32 [>= 4N, 1152], out bf16 [out_rows, 4608].
void merger_pre(const float* h, const float* w, const float* b, int N, int out_rows, __nv_bfloat16* out,
                cudaStream_t stream);

// x[0 .. n) = f32(rows[0 .. n)) — overwrites embedding rows with vision features. rows bf16 [n, hidden],
// x f32 [>= n, hidden].
void put_vision_rows(const __nv_bfloat16* rows, int n, int hidden, float* x, cudaStream_t stream);

}  // namespace oblinfer::vision::qwen3vl
