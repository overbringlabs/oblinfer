#include "model/model_kernels.h"

#include "core/device.h"

#include <stdexcept>

namespace oblinfer::model {
namespace {

__global__ void f32_to_bf16_rows_kernel(const float* __restrict__ src, int rows, int cols,
                                        __nv_bfloat16* __restrict__ dst, long long dst_stride) {
  const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= (long long)rows * cols) return;
  const long long r = i / cols, c = i % cols;
  dst[r * dst_stride + c] = __float2bfloat16_rn(src[i]);
}

constexpr int kThreads = 256;
constexpr int kMaxRows = 8;                      // widest decode call
constexpr int kRowVec = CONV_ROW_FLOATS / 4;     // float4 per visit across the four conv states (1664)
constexpr int kConvVecs = NUM_VISITS * kRowVec;  // float4 per conv-state row of all visits
constexpr int kRingVec = KV_DIM * 2 / 16;        // uint4 per ring slot row (128)

// float4 q of [visit][k | v | attn | mlp] -> (tensor, visit, float4 column, float4 per row of the tensor)
struct ConvAt {
  int t, v, c, cols;
};
__device__ __forceinline__ ConvAt conv_at(int q) {
  const int v = q / kRowVec, c = q % kRowVec;
  constexpr int k4 = KV_DIM / 4, h4 = HIDDEN / 4;
  if (c < k4) return {0, v, c, k4};
  if (c < 2 * k4) return {1, v, c - k4, k4};
  if (c < 2 * k4 + h4) return {2, v, c - 2 * k4, h4};
  return {3, v, c - 2 * k4 - h4, h4};
}

__device__ __forceinline__ float4* conv_row(float* const* conv, const ConvAt& a, int row) {
  return reinterpret_cast<float4*>(conv[a.t]) + (std::size_t(a.v) * 3 + row) * a.cols + a.c;
}

__device__ __forceinline__ uint4* ring_row(__nv_bfloat16* ring, int r, int slot) {
  return reinterpret_cast<uint4*>(ring + (std::size_t(r) * WINDOW + slot) * KV_DIM);
}

unsigned blocks_for(long long items) { return unsigned((items + kThreads - 1) / kThreads); }

struct StepInputs {
  long long tokens[kMaxRows];
  long long pos;
  int m;
};

__global__ void set_step_inputs_kernel(StepInputs in, long long* __restrict__ token, long long* __restrict__ pos) {
  const int i = threadIdx.x;
  if (i < in.m) token[i] = in.tokens[i];
  if (i == 0) *pos = in.pos;
}

// items: conv row 0 (kConvVecs float4), ring k and v slots (40 * 2 * kRingVec uint4), ring positions (40)
__global__ void chain_advance_kernel(const int* __restrict__ sampled, long long* __restrict__ token,
                                     long long* __restrict__ pos, int position, volatile int* host_token,
                                     StatePtrs st, StepUndo undo) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i == 0) {
    const int t = *sampled;
    *token = t;
    *pos = position;
    *host_token = t;
  }
  const int slot = position % WINDOW;
  if (i < kConvVecs) {
    const ConvAt a = conv_at(i);
    reinterpret_cast<float4*>(undo.conv)[i] = *conv_row(st.conv, a, 0);
    return;
  }
  int j = i - kConvVecs;
  if (j < NUM_SLIDING_VISITS * 2 * kRingVec) {
    const int r = j / (2 * kRingVec), k = j % (2 * kRingVec);
    if (k < kRingVec)
      reinterpret_cast<uint4*>(undo.k)[r * kRingVec + k] = ring_row(st.k_ring, r, slot)[k];
    else
      reinterpret_cast<uint4*>(undo.v)[r * kRingVec + k - kRingVec] = ring_row(st.v_ring, r, slot)[k - kRingVec];
    return;
  }
  j -= NUM_SLIDING_VISITS * 2 * kRingVec;
  if (j < NUM_SLIDING_VISITS) undo.pos[j] = st.ring_pos[std::size_t(j) * WINDOW + slot];
}

__global__ void chain_undo_kernel(StatePtrs st, StepUndo undo, int position) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const int slot = position % WINDOW;
  if (i < kConvVecs) {
    const ConvAt a = conv_at(i);
    float4* r0 = conv_row(st.conv, a, 0);
    float4* r1 = conv_row(st.conv, a, 1);
    float4* r2 = conv_row(st.conv, a, 2);
    const float4 x0 = *r0, x1 = *r1;
    *r2 = x1;
    *r1 = x0;
    *r0 = reinterpret_cast<const float4*>(undo.conv)[i];
    return;
  }
  int j = i - kConvVecs;
  if (j < NUM_SLIDING_VISITS * 2 * kRingVec) {
    const int r = j / (2 * kRingVec), k = j % (2 * kRingVec);
    if (k < kRingVec)
      ring_row(st.k_ring, r, slot)[k] = reinterpret_cast<const uint4*>(undo.k)[r * kRingVec + k];
    else
      ring_row(st.v_ring, r, slot)[k - kRingVec] = reinterpret_cast<const uint4*>(undo.v)[r * kRingVec + k - kRingVec];
    return;
  }
  j -= NUM_SLIDING_VISITS * 2 * kRingVec;
  if (j < NUM_SLIDING_VISITS) st.ring_pos[std::size_t(j) * WINDOW + slot] = undo.pos[j];
}

// items: conv rows 1, 2 (2 * kConvVecs), ring k/v rows r < m (40 * m * 2 * kRingVec), positions (40 * m)
__global__ void verify_save_kernel(StatePtrs st, VerifyBackup bk, const long long* __restrict__ pos_dev,
                                   int pos_host, int m) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i < 2 * kConvVecs) {
    const int row = 1 + i / kConvVecs;
    const ConvAt a = conv_at(i % kConvVecs);
    *conv_row(bk.conv, a, row) = *conv_row(st.conv, a, row);
    return;
  }
  const int P = pos_dev ? int(*pos_dev) : pos_host;
  int j = i - 2 * kConvVecs;
  const int per_ring = m * 2 * kRingVec;
  if (j < NUM_SLIDING_VISITS * per_ring) {
    const int r = j / per_ring, k = j % per_ring;
    const int row = k / (2 * kRingVec), c = k % (2 * kRingVec);
    const int slot = (P + row) % WINDOW;
    const std::size_t b = (std::size_t(r) * kMaxRows + row) * kRingVec;
    if (c < kRingVec)
      reinterpret_cast<uint4*>(bk.k)[b + c] = ring_row(st.k_ring, r, slot)[c];
    else
      reinterpret_cast<uint4*>(bk.v)[b + c - kRingVec] = ring_row(st.v_ring, r, slot)[c - kRingVec];
    return;
  }
  j -= NUM_SLIDING_VISITS * per_ring;
  if (j < NUM_SLIDING_VISITS * m) {
    const int r = j / m, row = j % m;
    bk.pos[r * kMaxRows + row] = st.ring_pos[std::size_t(r) * WINDOW + (P + row) % WINDOW];
  }
}

struct Hist {
  const float* p[4];
};

// items: conv rows 0..2 (3 * kConvVecs), ring k/v rows r < m (only r >= commit restored), positions (40 * m)
__global__ void verify_rollback_kernel(StatePtrs st, VerifyBackup bk, Hist hist, const long long* __restrict__ pos_dev,
                                       int pos_host, const int* __restrict__ accepted_dev, int commit_host, int m) {
  const int commit = accepted_dev ? *accepted_dev + 1 : commit_host;
  if (commit >= m) return;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i < 3 * kConvVecs) {
    const int j = i / kConvVecs, src = commit + j;
    const ConvAt a = conv_at(i % kConvVecs);
    const float4 x = src < 3 ? *conv_row(bk.conv, a, src)
                             : reinterpret_cast<const float4*>(hist.p[a.t])[(std::size_t(a.v) * m + src - 3) * a.cols + a.c];
    *conv_row(st.conv, a, j) = x;
    return;
  }
  const int P = pos_dev ? int(*pos_dev) : pos_host;
  int j = i - 3 * kConvVecs;
  const int per_ring = m * 2 * kRingVec;
  if (j < NUM_SLIDING_VISITS * per_ring) {
    const int r = j / per_ring, k = j % per_ring;
    const int row = k / (2 * kRingVec), c = k % (2 * kRingVec);
    if (row < commit) return;
    const int slot = (P + row) % WINDOW;
    const std::size_t b = (std::size_t(r) * kMaxRows + row) * kRingVec;
    if (c < kRingVec)
      ring_row(st.k_ring, r, slot)[c] = reinterpret_cast<const uint4*>(bk.k)[b + c];
    else
      ring_row(st.v_ring, r, slot)[c - kRingVec] = reinterpret_cast<const uint4*>(bk.v)[b + c - kRingVec];
    return;
  }
  j -= NUM_SLIDING_VISITS * per_ring;
  if (j < NUM_SLIDING_VISITS * m) {
    const int r = j / m, row = j % m;
    if (row >= commit) st.ring_pos[std::size_t(r) * WINDOW + (P + row) % WINDOW] = bk.pos[r * kMaxRows + row];
  }
}

__device__ __forceinline__ unsigned width_index(const Widths& widths, int m) {
  unsigned idx = 0;
  while (int(idx) < widths.n && widths.w[idx] != m) ++idx;
  return idx;  // widths.n (no body) if m is not a width
}

// engine._generate_spec's verify width: the smallest width holding the anchor and every leading draft whose
// confidence is above the threshold (the widest when none holds that many).
__device__ __forceinline__ int verify_width_of(const float* __restrict__ conf, float threshold, const Widths& widths) {
  int lead = 0;
  while (lead < 7 && conf[lead] > threshold) ++lead;
  int m = widths.w[widths.n - 1];
  for (int k = widths.n - 1; k >= 0; --k)
    if (widths.w[k] >= lead + 1) m = widths.w[k];
  return m;
}

__global__ void verify_width_kernel(const float* __restrict__ conf, const int* __restrict__ drafts, float threshold,
                                    Widths widths, long long* __restrict__ token, int* __restrict__ m_out) {
  const int i = threadIdx.x;
  if (i < 7) token[1 + i] = drafts[i];
  if (i == 0) *m_out = verify_width_of(conf, threshold, widths);
}

__global__ void verify_select_kernel(const float* __restrict__ conf, const int* __restrict__ drafts, float threshold,
                                     Widths widths, long long* __restrict__ token, int* __restrict__ m_out,
                                     cudaGraphConditionalHandle handle) {
  const int i = threadIdx.x;
  if (i < 7) token[1 + i] = drafts[i];
  if (i == 0) {
    const int m = verify_width_of(conf, threshold, widths);
    *m_out = m;
    cudaGraphSetConditional(handle, width_index(widths, m));
  }
}

__global__ void width_select_kernel(const int* __restrict__ m, Widths widths, cudaGraphConditionalHandle handle) {
  cudaGraphSetConditional(handle, width_index(widths, *m));
}

__global__ void verify_publish_kernel(const int* __restrict__ m, const int* __restrict__ accepted,
                                      const int* __restrict__ next, const long long* __restrict__ token,
                                      volatile VerifyRecord* rec) {
  const int i = threadIdx.x;
  if (i < 7) rec->drafts[i] = int(token[1 + i]);
  if (i == 0) {
    rec->m = *m;
    rec->accepted = *accepted;
    if (next) rec->next = *next;
  }
}

StatePtrs checked(const StatePtrs& st) {
  for (float* c : st.conv)
    if (!c) throw std::invalid_argument("model kernels: null conv state");
  if (!st.k_ring || !st.v_ring || !st.ring_pos) throw std::invalid_argument("model kernels: null ring");
  return st;
}

}  // namespace

void f32_to_bf16_rows(const float* src, int rows, int cols, __nv_bfloat16* dst, std::int64_t dst_stride,
                      cudaStream_t stream) {
  const long long n = (long long)rows * cols;
  if (n == 0) return;
  f32_to_bf16_rows_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(src, rows, cols, dst, dst_stride);
  CUDA_CHECK(cudaGetLastError());
}

void set_step_inputs(const std::int32_t* tokens, int m, int position, std::int64_t* token, std::int64_t* pos,
                     cudaStream_t stream) {
  if (m < 1 || m > kMaxRows) throw std::invalid_argument("set_step_inputs: width out of range");
  StepInputs in{};
  for (int i = 0; i < m; ++i) in.tokens[i] = tokens[i];
  in.pos = position;
  in.m = m;
  set_step_inputs_kernel<<<1, 32, 0, stream>>>(in, reinterpret_cast<long long*>(token),
                                               reinterpret_cast<long long*>(pos));
  CUDA_CHECK(cudaGetLastError());
}

void chain_advance(const std::int32_t* sampled, std::int64_t* token, std::int64_t* pos, int position,
                   std::int32_t* host_token, const StatePtrs& st, const StepUndo& undo, cudaStream_t stream) {
  const long long items = kConvVecs + NUM_SLIDING_VISITS * (2 * kRingVec + 1);
  chain_advance_kernel<<<blocks_for(items), kThreads, 0, stream>>>(sampled, reinterpret_cast<long long*>(token),
                                                                   reinterpret_cast<long long*>(pos), position,
                                                                   host_token, checked(st), undo);
  CUDA_CHECK(cudaGetLastError());
}

void chain_undo(const StatePtrs& st, const StepUndo& undo, int position, cudaStream_t stream) {
  const long long items = kConvVecs + NUM_SLIDING_VISITS * (2 * kRingVec + 1);
  chain_undo_kernel<<<blocks_for(items), kThreads, 0, stream>>>(checked(st), undo, position);
  CUDA_CHECK(cudaGetLastError());
}

void verify_save(const StatePtrs& st, const VerifyBackup& bk, const std::int64_t* pos_dev, int pos_host, int m,
                 cudaStream_t stream) {
  if (m < 1 || m > kMaxRows) throw std::invalid_argument("verify_save: width out of range");
  const long long items = 2LL * kConvVecs + NUM_SLIDING_VISITS * m * (2 * kRingVec + 1);
  verify_save_kernel<<<blocks_for(items), kThreads, 0, stream>>>(
      checked(st), bk, reinterpret_cast<const long long*>(pos_dev), pos_host, m);
  CUDA_CHECK(cudaGetLastError());
}

void verify_rollback(const StatePtrs& st, const VerifyBackup& bk, const float* const hist[4],
                     const std::int64_t* pos_dev, int pos_host, const std::int32_t* accepted_dev, int commit_host,
                     int m, cudaStream_t stream) {
  if (m < 1 || m > kMaxRows) throw std::invalid_argument("verify_rollback: width out of range");
  if (!accepted_dev && (commit_host < 1 || commit_host > m))
    throw std::invalid_argument("verify_rollback: commit out of range");
  const long long items = 3LL * kConvVecs + NUM_SLIDING_VISITS * m * (2 * kRingVec + 1);
  const Hist h{{hist[0], hist[1], hist[2], hist[3]}};
  verify_rollback_kernel<<<blocks_for(items), kThreads, 0, stream>>>(
      checked(st), bk, h, reinterpret_cast<const long long*>(pos_dev), pos_host, accepted_dev, commit_host, m);
  CUDA_CHECK(cudaGetLastError());
}

void verify_width(const float* conf, const std::int32_t* drafts, float threshold, const Widths& widths,
                  std::int64_t* token, std::int32_t* m_out, cudaStream_t stream) {
  if (widths.n < 1 || widths.n > 3) throw std::invalid_argument("verify_width: 1 to 3 widths");
  verify_width_kernel<<<1, 32, 0, stream>>>(conf, drafts, threshold, widths, reinterpret_cast<long long*>(token),
                                            m_out);
  CUDA_CHECK(cudaGetLastError());
}

void verify_select(const float* conf, const std::int32_t* drafts, float threshold, const Widths& widths,
                   std::int64_t* token, std::int32_t* m_out, cudaGraphConditionalHandle handle, cudaStream_t stream) {
  if (widths.n < 1 || widths.n > 3) throw std::invalid_argument("verify_select: 1 to 3 widths");
  verify_select_kernel<<<1, 32, 0, stream>>>(conf, drafts, threshold, widths, reinterpret_cast<long long*>(token),
                                             m_out, handle);
  CUDA_CHECK(cudaGetLastError());
}

void width_select(const std::int32_t* m, const Widths& widths, cudaGraphConditionalHandle handle,
                  cudaStream_t stream) {
  width_select_kernel<<<1, 1, 0, stream>>>(m, widths, handle);
  CUDA_CHECK(cudaGetLastError());
}

void verify_publish(const std::int32_t* m, const std::int32_t* accepted, const std::int32_t* next,
                    const std::int64_t* token, VerifyRecord* rec, cudaStream_t stream) {
  verify_publish_kernel<<<1, 32, 0, stream>>>(m, accepted, next, reinterpret_cast<const long long*>(token), rec);
  CUDA_CHECK(cudaGetLastError());
}


// ---- LoopCD kernels (matching caveman-so/caveling-2-mini modeling_caveling_loopcd.py) ----

__global__ void __launch_bounds__(192)
    loopcd_guide_hidden_kernel(float* __restrict__ b2_final, const float* __restrict__ b2_ref,
                               float* __restrict__ e_final, const float* __restrict__ e_ref,
                               const float* __restrict__ part, const float* __restrict__ y2,
                               const float* __restrict__ abl_r, const float* __restrict__ abl_d,
                               const float* __restrict__ abl_w, float omega) {
  constexpr int T = 192;
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const std::size_t off = std::size_t(row) * HIDDEN;
  float4 y[3];
#pragma unroll
  for (int u = 0; u < 3; ++u) y[u] = reinterpret_cast<const float4*>(y2 + off)[tid + u * T];

  float c = 0.f;
  if (abl_r) {
    float dot_r = 0.f, dot_d = 0.f;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int idx = tid + u * T;
      const float4 r4 = reinterpret_cast<const float4*>(abl_r)[idx];
      dot_r += y[u].x * r4.x + y[u].y * r4.y + y[u].z * r4.z + y[u].w * r4.w;
      if (abl_d) {
        const float4 d4 = reinterpret_cast<const float4*>(abl_d)[idx];
        dot_d += y[u].x * d4.x + y[u].y * d4.y + y[u].z * d4.z + y[u].w * d4.w;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      dot_r += __shfl_xor_sync(0xffffffffu, dot_r, o);
      if (abl_d) dot_d += __shfl_xor_sync(0xffffffffu, dot_d, o);
    }
    __shared__ float sr[6], sd[6];
    if (lane == 0) {
      sr[warp] = dot_r;
      if (abl_d) sd[warp] = dot_d;
    }
    __syncthreads();
    float tr = 0.f, td = 0.f;
#pragma unroll
    for (int w = 0; w < 6; ++w) {
      tr += sr[w];
      if (abl_d) td += sd[w];
    }
    const float4 ap = __ldg(reinterpret_cast<const float4*>(abl_w));
    c = (!abl_d || td > ap.w) ? ap.x * fmaxf(tr - ap.y, ap.z) : 0.f;
  }

#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int idx = tid + u * T;
    if (abl_r && c != 0.f) {
      const float4 r4 = reinterpret_cast<const float4*>(abl_r)[idx];
      y[u] = make_float4(y[u].x - c * r4.x, y[u].y - c * r4.y, y[u].z - c * r4.z, y[u].w - c * r4.w);
    }
    const float4 p4 = reinterpret_cast<const float4*>(part + off)[idx];
    const float4 er = reinterpret_cast<const float4*>(e_ref + off)[idx];
    const float4 en = make_float4(p4.x + y[u].x, p4.y + y[u].y, p4.z + y[u].z, p4.w + y[u].w);
    reinterpret_cast<float4*>(e_final + off)[idx] =
        make_float4(en.x + omega * (en.x - er.x), en.y + omega * (en.y - er.y), en.z + omega * (en.z - er.z),
                    en.w + omega * (en.w - er.w));
    const float4 bf = reinterpret_cast<const float4*>(b2_final + off)[idx];
    const float4 br = reinterpret_cast<const float4*>(b2_ref + off)[idx];
    reinterpret_cast<float4*>(b2_final + off)[idx] =
        make_float4(bf.x + omega * (bf.x - br.x), bf.y + omega * (bf.y - br.y), bf.z + omega * (bf.z - br.z),
                    bf.w + omega * (bf.w - br.w));
  }
}

__global__ void __launch_bounds__(256)
    loopcd_guide_logits_kernel(float* __restrict__ logits, const float* __restrict__ ref_logits, int vocab,
                               float omega, float omega_max, bool adaptive, float plausibility, bool answer_only,
                               const std::int32_t* __restrict__ row_answer) {
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (answer_only && row_answer && row_answer[row] == 0) return;
  float* z = logits + std::size_t(row) * vocab;
  const float* r = ref_logits + std::size_t(row) * vocab;

  float w = omega;
  float max_z = -3.4028234e38f;
  if (adaptive || plausibility > 0.f) {
    float t1 = -3.4028234e38f, t2 = -3.4028234e38f;
    for (int v = tid; v < vocab; v += 256) {
      const float x = z[v];
      if (x > t1) {
        t2 = t1;
        t1 = x;
      } else if (x > t2) {
        t2 = x;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float o1 = __shfl_xor_sync(0xffffffffu, t1, o);
      const float o2 = __shfl_xor_sync(0xffffffffu, t2, o);
      if (o1 > t1) {
        t2 = fmaxf(t1, o2);
        t1 = o1;
      } else {
        t2 = fmaxf(t2, o1);
      }
    }
    __shared__ float st1[8], st2[8], ssum[8];
    if (lane == 0) st1[warp] = t1, st2[warp] = t2;
    __syncthreads();
    if (warp == 0) {
      float b1 = -3.4028234e38f, b2 = -3.4028234e38f;
      for (int i = 0; i < 8; ++i) {
        if (st1[i] > b1) {
          b2 = fmaxf(b1, st2[i]);
          b1 = st1[i];
        } else {
          b2 = fmaxf(b2, st1[i]);
        }
      }
      if (lane == 0) st1[0] = b1, st2[0] = b2;
    }
    __syncthreads();
    max_z = st1[0];
    const float second_z = st2[0];
    if (adaptive) {
      float sum = 0.f;
      for (int v = tid; v < vocab; v += 256) sum += expf(z[v] - max_z);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      if (lane == 0) ssum[warp] = sum;
      __syncthreads();
      float tot = 0.f;
      for (int i = 0; i < 8; ++i) tot += ssum[i];
      const float p1 = 1.f / tot;
      const float p2 = expf(second_z - max_z) / tot;
      w = omega_max * (1.f - (p1 - p2));
    }
  }
  const float cut = plausibility > 0.f ? max_z + logf(plausibility) : -3.4028234e38f;
  for (int v = tid; v < vocab; v += 256) {
    if (answer_only && v >= 199998 && v <= 200057) continue;
    const float f = z[v];
    if (plausibility > 0.f && f < cut) {
      z[v] = -3.4028234e38f;
    } else {
      z[v] = f + w * (f - r[v]);
    }
  }
}

__device__ __host__ inline int loopcd_marker_kind(std::int64_t tok) {
  if (tok == 200004 || tok == 200049 || tok == 200057 || tok == 200024) return 1;
  if ((tok >= 200000 && tok <= 200003) || tok == 200008 || tok == 200010 || tok == 200006 || tok == 199999) return 0;
  return -1;
}

__global__ void loopcd_answer_flags_kernel(const long long* __restrict__ tokens, int m,
                                           std::int32_t* __restrict__ answer_state,
                                           std::int32_t* __restrict__ out_flags) {
  int st = answer_state ? *answer_state : 0;
  for (int i = 0; i < m; ++i) {
    const int k = loopcd_marker_kind(tokens[i]);
    if (k >= 0) st = k;
    out_flags[i] = st;
  }
  if (answer_state) *answer_state = st;
}

void loopcd_guide_hidden(float* b2_final, const float* b2_ref, float* e_final, const float* e_ref,
                         const float* part, const float* y2, const float* abl_r, const float* abl_d,
                         const float* abl_w, float omega, int rows, cudaStream_t stream) {
  loopcd_guide_hidden_kernel<<<rows, 192, 0, stream>>>(b2_final, b2_ref, e_final, e_ref, part, y2, abl_r, abl_d, abl_w,
                                                       omega);
}

void loopcd_guide_logits(float* logits, const float* ref_logits, int rows, int vocab, float omega, float omega_max,
                         bool adaptive, float plausibility, bool answer_only, const std::int32_t* row_answer,
                         cudaStream_t stream) {
  loopcd_guide_logits_kernel<<<rows, 256, 0, stream>>>(logits, ref_logits, vocab, omega, omega_max, adaptive,
                                                       plausibility, answer_only, row_answer);
}

void loopcd_answer_flags(const std::int64_t* tokens, int m, std::int32_t* answer_state,
                         std::int32_t* out_flags, cudaStream_t stream) {
  loopcd_answer_flags_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<const long long*>(tokens), m, answer_state,
                                                  out_flags);
}
bool loopcd_in_answer(const std::int32_t* tokens, std::size_t n) {
  for (std::size_t i = n; i > 0; --i) {
    const int k = loopcd_marker_kind(tokens[i - 1]);
    if (k >= 0) return k == 1;
  }
  return false;
}
}  // namespace oblinfer::model
