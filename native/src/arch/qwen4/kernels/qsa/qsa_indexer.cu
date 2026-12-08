// QSA decode kernels: indexer query norm+rope, per-block scores, radix block selection, block-sparse
// gated attend. Chain and semantics: qsa.h. FP64 host oracles: qsa_ref.cpp.
//
// PDL (kernels/common/pdl.cuh): the four launches are one serial chain, so every kernel triggers its
// dependent, waits before touching predecessor-written data (q_idx/scores/sel/caches), and prefetches
// only the invariant indexer weights. QWEN4_PDL unset = plain launches, device helpers no-op.
#include "arch/qwen4/kernels/qsa/qsa.h"

#include "arch/qwen4/kernels/common/pdl.h"

#include <cstddef>
#include <cstdint>

namespace oblinfer::arch::qwen4::kernels {
namespace {

// 512 blocks x 4 cells + the incomplete tail (at most IDX_R - 1 cells).
constexpr int kMaxCells = IDX_TOPK_BLOCKS * IDX_R + (IDX_R - 1);

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

// The model's stage rounding: every intermediate the transformers code materialises as bf16 is rounded
// here, so fp32-vs-FP64 divergence only ever shifts a rounding boundary, never accumulates.
__device__ __forceinline__ float round_bf16(float f) { return __bfloat162float(__float2bfloat16(f)); }

__device__ __forceinline__ float bf16f(__nv_bfloat16 v) { return __bfloat162float(v); }

// Indexer query: per-head RMSNorm over 128 (weight bf16), then partial rotary on the leading 64 dims at
// pos. One block per head, 128 threads = 4 warps; the reduction is the repo's warp-sum + stage recipe.
__global__ __launch_bounds__(IDX_DIM) void qsa_q_norm_rope_kernel(QsaQNormRopeArgs args, uint32_t zero) {
  pdl::trigger();
  __shared__ float warp_sums[IDX_DIM / 32];
  __shared__ float inv;
  const int h = blockIdx.x, d = threadIdx.x;
  float* x = args.q + h * IDX_DIM;
  const float wq = __bfloat162float(args.q_weight[d]);  // invariant weight: in flight before the wait
  pdl::wait_fenced(zero);
  const float v = pdl::coherent_load(x + d);  // q row: written by the q_proj gemv earlier in the stream
  float sum = v * v;
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
  if ((d & 31) == 0) warp_sums[d >> 5] = sum;
  __syncthreads();
  if (d == 0) {
    float total = 0.0f;
    for (int w = 0; w < IDX_DIM / 32; ++w) total += warp_sums[w];
    inv = rsqrtf(total / float(IDX_DIM) + EPS);
  }
  __syncthreads();
  x[d] = round_bf16(v * inv * (1.0f + wq));
  __syncthreads();
  if (d < IDX_ROT / 2) {
    const float x0 = x[d], x1 = x[d + IDX_ROT / 2];
    const float angle = float(args.pos) * powf(ROPE_THETA, -2.0f * float(d) / float(IDX_ROT));
    const float c = cosf(angle), s = sinf(angle);
    x[d] = round_bf16(x0 * c - x1 * s);
    x[d + IDX_ROT / 2] = round_bf16(x0 * s + x1 * c);
  }
}

// One warp per complete block: pool the block's four raw keys (fp32 mean, rounded to bf16 like the
// model's .float().mean().to(bf16)), k_layernorm, rotary at the block's FIRST member position, then the
// four indexer-head dots in fp32, relu per head, summed over heads, divided by sqrt(128). The lane owns
// four of the 128 dims; the pool/norm reductions are warp butterflies.
__global__ __launch_bounds__(256) void qsa_score_kernel(QsaScoreArgs args, uint32_t zero) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int b = blockIdx.x * 8 + warp;
  const int n_complete = args.n_kv / IDX_R;
  pdl::trigger();
  if (b >= n_complete) return;
  const int d0 = lane * 4;
  const int pos_blk = b * IDX_R;

  float kw[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) kw[j] = bf16f(args.k_weight[d0 + j]);  // invariant: before the wait
  pdl::wait_fenced(zero);

  float p[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < IDX_R; ++c)
      s += bf16f(pdl::coherent_load(&args.raw_keys[(std::size_t(IDX_R * b + c)) * IDX_DIM + d0 + j]));
    p[j] = round_bf16(s * 0.25f);
  }

  float sumsq = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) sumsq += p[j] * p[j];
  sumsq = warp_sum(sumsq);
  const float inv = rsqrtf(sumsq / float(IDX_DIM) + EPS);
  float n[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) n[j] = round_bf16((p[j] * inv) * (1.0f + kw[j]));

  // Partial rotary at the block's first member position. The 16 lanes owning dims 0..63 rotate; the
  // partner is eight lanes away (pair i lives at dims i and i + IDX_ROT/2). The shuffle runs on every
  // lane so the full-mask sync stays legal; lanes past the window simply discard it.
  float other[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) other[j] = __shfl_xor_sync(0xffffffffu, n[j], IDX_ROT / 8);
  if (lane < IDX_ROT / 4) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = (d0 + j) & (IDX_ROT / 2 - 1);
      const float angle = float(pos_blk) * powf(ROPE_THETA, -2.0f * float(i) / float(IDX_ROT));
      const float c = cosf(angle), s = sinf(angle);
      n[j] = round_bf16(lane < IDX_ROT / 8 ? n[j] * c - other[j] * s : other[j] * s + n[j] * c);
    }
  }

  float acc = 0.0f;
#pragma unroll
  for (int h = 0; h < IDX_HEADS; ++h) {
    const float* q = args.q_idx + h * IDX_DIM + d0;  // written by norm_rope: after the wait
    float d = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) d += n[j] * pdl::coherent_load(q + j);
    d = warp_sum(d);
    acc += d > 0.0f ? d : 0.0f;
  }
  if (lane == 0) args.scores[b] = acc / IDX_SQRT_DIM;
}

// Radix top-k selection of whole blocks: four passes of 8-bit digits on the order key (score descending,
// ties by ascending block index), then a gt/eq recount and an ascending write. Adapted from basalt's
// qsa_select.cu block_topk_kernel with the weight bookkeeping dropped - every block weighs 1 here.
__device__ __forceinline__ uint32_t order_key(float s) {
  const float v = s + 0.0f;  // normalise -0.0 onto +0.0
  if (!(v == v)) return 0u;  // NaN sorts last
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__global__ __launch_bounds__(256) void qsa_select_kernel(QsaSelectArgs args, uint32_t zero) {
  __shared__ int hist[256];
  __shared__ int s_a[256], s_b[256], s_c[256];
  __shared__ int s_digit, s_above, s_total;
  const int t = threadIdx.x;
  const int n = args.n_complete;
  pdl::trigger();
  pdl::wait_fenced(zero);
  if (n <= IDX_TOPK_BLOCKS) {  // everything fits the budget: identity selection
    for (int j = t; j < n; j += 256) args.sel_blocks[j] = j;
    if (t == 0) *args.n_sel = n;
    return;
  }
  const int width = IDX_TOPK_BLOCKS;
  const float* sc = args.scores;  // written by the score kernel: after the wait
  const int per = (n + 255) / 256;
  const int b0 = t * per, b1 = min(b0 + per, n);

  int prefix = 0, above = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[t] = 0;
    __syncthreads();
    const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
    for (int b = b0; b < b1; ++b) {
      const uint32_t k = order_key(pdl::coherent_load(sc + b));
      if ((k & hi_mask) == (uint32_t(prefix) & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
    }
    __syncthreads();
    if (t == 0) {
      int cum = above, d = 255;
      for (; d > 0; --d) {
        if (cum + hist[d] >= width) break;
        cum += hist[d];
      }
      s_digit = d;
      s_above = cum;
    }
    __syncthreads();
    prefix |= s_digit << shift;
    above = s_above;
    __syncthreads();
  }
  const uint32_t thr = uint32_t(prefix);
  const int eq_budget = width - above;

  int gt = 0, eq = 0;
  for (int b = b0; b < b1; ++b) {
    const uint32_t k = order_key(pdl::coherent_load(sc + b));
    if (k > thr) ++gt;
    else if (k == thr) ++eq;
  }
  s_a[t] = gt;
  s_b[t] = eq;
  __syncthreads();
  if (t == 0) {  // exclusive prefix scans: gt base, eq base, and this thread's written count
    int ag = 0, ae = 0;
    for (int i = 0; i < 256; ++i) {
      const int g = s_a[i], e = s_b[i];
      s_a[i] = ag;
      s_b[i] = ae;
      ag += g;
      ae += e;
    }
  }
  __syncthreads();
  const int eq_before = s_b[t];
  const int my_eq = max(0, min(eq, eq_budget - eq_before));
  s_c[t] = gt + my_eq;
  __syncthreads();
  if (t == 0) {
    int a = 0, total = 0;
    for (int i = 0; i < 256; ++i) {
      const int cnt = s_c[i];
      s_a[i] = a;  // per-thread ascending write base
      a += cnt;
      total += s_c[i];
    }
    s_total = total;
  }
  __syncthreads();
  if (t == 0) *args.n_sel = s_total;
  int64_t wpos = s_a[t];
  int eq_left = my_eq;
  for (int b = b0; b < b1; ++b) {
    const uint32_t k = order_key(pdl::coherent_load(sc + b));
    if (k > thr) args.sel_blocks[wpos++] = b;
    else if (k == thr && eq_left > 0) {
      args.sel_blocks[wpos++] = b;
      --eq_left;
    }
  }
}

// Block-sparse gated attention: gather the selected cells (four per block, ascending) plus the
// incomplete tail, GQA scores in fp32, softmax, probabilities rounded to bf16 like the model's
// .to(query.dtype), P@V accumulated in fp32 and rounded to bf16, then the sigmoid output gate. One
// block per q head, 256 threads; the cell list and scores live in static smem (16.4 KB).
__global__ __launch_bounds__(256) void qsa_attend_kernel(QsaAttendArgs args, uint32_t zero) {
  __shared__ int s_cells[kMaxCells];
  __shared__ float s_scores[kMaxCells];
  __shared__ float s_warp[8];
  pdl::trigger();
  pdl::wait_fenced(zero);
  const int t = threadIdx.x;
  const int h = blockIdx.x;
  const int kv = h / (HEADS / KV_HEADS);
  const int n_sel = pdl::coherent_load(args.n_sel);  // select kernel output: after the wait
  const int n_tail = args.n_kv - args.tail_start;
  const int n_cells = n_sel * IDX_R + n_tail;
  const int n_sel_cells = n_sel * IDX_R;

  // Cell list: selected blocks ascending, then the tail. The oracle builds the same order, so P@V's
  // sequential accumulation sees the same sequence in both chains.
  for (int c = t; c < n_cells; c += 256) {
    s_cells[c] = c < n_sel_cells ? pdl::coherent_load(args.sel_blocks + (c >> 2)) * IDX_R + (c & 3)
                                 : args.tail_start + (c - n_sel_cells);
  }
  __syncthreads();

  // Scores: one warp per cell stride; the lane owns eight of the 256 dims.
  const int lane = t & 31, warp = t >> 5;
  float qv[8];
  const float* qrow = args.q + h * HEAD_DIM + lane * 8;  // norm_rope output
#pragma unroll
  for (int j = 0; j < 8; ++j) qv[j] = pdl::coherent_load(qrow + j);
  for (int c = warp; c < n_cells; c += 8) {
    const __nv_bfloat16* krow =
        args.k_cache + (std::size_t(s_cells[c]) * KV_HEADS + kv) * HEAD_DIM + lane * 8;
    float d = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) d += qv[j] * bf16f(pdl::coherent_load(krow + j));
    d = warp_sum(d);
    if (lane == 0) s_scores[c] = d * ATTN_SCALE;
  }
  __syncthreads();

  // Softmax: block max, exp in place, block sum, probabilities rounded to bf16.
  float lm = s_scores[0];
  for (int c = t; c < n_cells; c += 256) lm = fmaxf(lm, s_scores[c]);
  if (lane == 0) s_warp[warp] = lm;
  __syncthreads();
  if (t == 0) {
    float m = s_warp[0];
    for (int w = 1; w < 8; ++w) m = fmaxf(m, s_warp[w]);
    s_warp[0] = m;
  }
  __syncthreads();
  const float mx = s_warp[0];
  for (int c = t; c < n_cells; c += 256) s_scores[c] = expf(s_scores[c] - mx);
  __syncthreads();
  float ls = 0.0f;
  for (int c = t; c < n_cells; c += 256) ls += s_scores[c];
  ls = warp_sum(ls);
  if (lane == 0) s_warp[warp] = ls;
  __syncthreads();
  if (t == 0) {
    float total = s_warp[0];
    for (int w = 1; w < 8; ++w) total += s_warp[w];
    s_warp[0] = total;
  }
  __syncthreads();
  const float total = s_warp[0];
  for (int c = t; c < n_cells; c += 256) s_scores[c] = round_bf16(s_scores[c] / total);
  __syncthreads();

  // P@V: thread d owns dim d; cells in list order (sequential, deterministic). Then the output gate.
  float acc = 0.0f;
  for (int c = 0; c < n_cells; ++c) {
    const __nv_bfloat16* vrow =
        args.v_cache + (std::size_t(s_cells[c]) * KV_HEADS + kv) * HEAD_DIM + t;
    acc += s_scores[c] * bf16f(pdl::coherent_load(vrow));
  }
  acc = round_bf16(acc);
  const float g = pdl::coherent_load(args.gate + h * HEAD_DIM + t);
  const float sig = round_bf16(1.0f / (1.0f + __expf(-g)));
  args.out[h * HEAD_DIM + t] = round_bf16(acc * sig);
}

}  // namespace

cudaError_t qsa_q_norm_rope(QsaQNormRopeArgs args, cudaStream_t stream) {
  if (!args.q || !args.q_weight) return cudaErrorInvalidValue;
  return pdl::launch(qsa_q_norm_rope_kernel, dim3(IDX_HEADS), dim3(IDX_DIM), pdl::enabled("QWEN4_PDL"), stream,
                     args, 0u);
}

cudaError_t qsa_score(QsaScoreArgs args, cudaStream_t stream) {
  if (!args.q_idx || !args.raw_keys || !args.k_weight || !args.scores || args.n_kv < 1)
    return cudaErrorInvalidValue;
  const int n_complete = args.n_kv / IDX_R;
  if (n_complete <= 0) return cudaSuccess;  // no complete block: nothing to score
  return pdl::launch(qsa_score_kernel, dim3((n_complete + 7) / 8), dim3(256), pdl::enabled("QWEN4_PDL"), stream,
                     args, 0u);
}

cudaError_t qsa_select(QsaSelectArgs args, cudaStream_t stream) {
  if (!args.sel_blocks || !args.n_sel || (args.n_complete > 0 && !args.scores))
    return cudaErrorInvalidValue;
  // The kernel's identity path covers n_complete <= IDX_TOPK_BLOCKS, including 0.
  return pdl::launch(qsa_select_kernel, dim3(1), dim3(256), pdl::enabled("QWEN4_PDL"), stream, args, 0u);
}

cudaError_t qsa_attend(QsaAttendArgs args, cudaStream_t stream) {
  if (!args.q || !args.gate || !args.k_cache || !args.v_cache || !args.sel_blocks || !args.n_sel ||
      !args.out || args.n_kv < 1)
    return cudaErrorInvalidValue;
  return pdl::launch(qsa_attend_kernel, dim3(HEADS), dim3(256), pdl::enabled("QWEN4_PDL"), stream, args, 0u);
}

}  // namespace oblinfer::arch::qwen4::kernels