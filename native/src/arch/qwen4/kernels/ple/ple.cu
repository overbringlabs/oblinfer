// PLE kernels for Qwen4-35B-A3B: FP8 E4M3 n-gram row dequantization, the gated value / dilated
// conv mixer, and the conv-state fold used by speculative rollback.
//
// Ported from qwengine's ple.cu (github.com/satellitedown/qwengine) with the arithmetic unchanged;
// the programmatic dependent launch plumbing is RESTORED (kernels/common/pdl.cuh, D-20261208-02):
// trigger first, invariant table metadata before the fenced wait, predecessor-written data after it.
// Argument errors return cudaErrorInvalidValue instead of throwing. QWEN4_PDL unset = plain launches.
#include "arch/qwen4/kernels/ple/ple.h"

#include "arch/qwen4/kernels/common/pdl.h"

#include <cuda_fp8.h>

#include <cstdint>

namespace oblinfer::arch::qwen4::kernels {
namespace {

inline constexpr int kTokenRawBytes = PLE_HEADS * PLE_ROW_BYTES;  // 16 * 128 = 2048
inline constexpr int kDequantThreads = PLE_EMBED_DIM / 8;         // 256
static_assert(kTokenRawBytes == PLE_EMBED_DIM);

constexpr std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }
constexpr std::int64_t div_up(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }

__device__ __forceinline__ uint2 load_relaxed_sys_u2(const void* p) {
  uint2 v;
  asm volatile("ld.relaxed.sys.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)
               : "memory");
  return v;
}

// One CTA per token: 256 threads x 8 FP8 elements = 2048 BF16 outputs.
__launch_bounds__(kDequantThreads) __global__ void ple_dequant_fp8_kernel(
    const std::uint8_t* rows, float scale, __nv_bfloat16* E, uint32_t zero) {
  pdl::trigger();
  pdl::wait_fenced(zero);  // rows arrive via the stream (copy or earlier kernel)
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const std::uint8_t* src = rows + static_cast<std::int64_t>(t) * kTokenRawBytes + tid * 8;
  const uint2 q = load_relaxed_sys_u2(src);

  const std::uint32_t words[2] = {q.x, q.y};
  __align__(16) __nv_bfloat16 out[8];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    __nv_fp8x2_e4m3 lo, hi;
    lo.__x = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
    hi.__x = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
    const float2 a = static_cast<float2>(lo);
    const float2 b = static_cast<float2>(hi);
    out[4 * i + 0] = __float2bfloat16_rn(a.x * scale);
    out[4 * i + 1] = __float2bfloat16_rn(a.y * scale);
    out[4 * i + 2] = __float2bfloat16_rn(b.x * scale);
    out[4 * i + 3] = __float2bfloat16_rn(b.y * scale);
  }
  *reinterpret_cast<uint4*>(E + static_cast<std::int64_t>(t) * PLE_EMBED_DIM + tid * 8) =
      *reinterpret_cast<const uint4*>(out);
}

// One CTA per token: 256 threads = 16 heads x 16 threads/head (each thread loads 8 FP8 bytes =
// 128 B coalesced per half-warp directly from the VRAM-resident PLE table and writes 8 BF16
// outputs).
__launch_bounds__(kDequantThreads) __global__ void ple_gather_dequant_fp8_kernel(
    PleDeviceTable table, const std::int32_t* __restrict__ tokens,
    const std::int32_t* __restrict__ history_dev, std::int32_t prev1_host,
    std::int32_t prev2_host, __nv_bfloat16* __restrict__ E, uint32_t zero) {
  pdl::trigger();
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int head = tid >> 4;  // 0..15
  const int sub = tid & 15;   // 0..15 (8 bytes per thread -> 128 B row)

  // Invariant table metadata in flight before the wait; the row itself needs the token, which is
  // predecessor-written, so the gather load stays after it.
  const std::int64_t m0 = table.multipliers[0], m1 = table.multipliers[1], m2 = table.multipliers[2];
  const std::int64_t hsz = table.head_sizes[head];
  const std::int64_t hoff = table.head_offsets[head];

  pdl::wait_fenced(zero);
  const std::int32_t p1 = history_dev != nullptr ? pdl::coherent_load(history_dev) : prev1_host;
  const std::int32_t p2 = history_dev != nullptr ? pdl::coherent_load(history_dev + 1) : prev2_host;
  const std::int32_t x0 = pdl::coherent_load(tokens + t);
  const std::int32_t h1 = (t == 0) ? p1 : pdl::coherent_load(tokens + t - 1);
  const std::int32_t h2_raw =
      (t == 0) ? p2 : (t == 1 ? p1 : pdl::coherent_load(tokens + t - 2));
  const std::int32_t h2 = (h1 == table.eos) ? table.eos : h2_raw;

  const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * m0) ^ (static_cast<std::int64_t>(h1) * m1);
  const std::int64_t mixed = (head < 8) ? mixed2 : (mixed2 ^ (static_cast<std::int64_t>(h2) * m2));
  const std::uint64_t row = static_cast<std::uint64_t>(mixed % hsz + hoff);

  const std::uint8_t* src =
      table.data + row * static_cast<std::uint64_t>(PLE_ROW_BYTES) + sub * 8;
  const uint2 q = *reinterpret_cast<const uint2*>(src);

  const float scale = table.weight_scale;
  const std::uint32_t words[2] = {q.x, q.y};
  __align__(16) __nv_bfloat16 out[8];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    __nv_fp8x2_e4m3 lo, hi;
    lo.__x = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
    hi.__x = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
    const float2 a = static_cast<float2>(lo);
    const float2 b = static_cast<float2>(hi);
    out[4 * i + 0] = __float2bfloat16_rn(a.x * scale);
    out[4 * i + 1] = __float2bfloat16_rn(a.y * scale);
    out[4 * i + 2] = __float2bfloat16_rn(b.x * scale);
    out[4 * i + 3] = __float2bfloat16_rn(b.y * scale);
  }
  *reinterpret_cast<uint4*>(E + static_cast<std::int64_t>(t) * PLE_EMBED_DIM + tid * 8) =
      *reinterpret_cast<const uint4*>(out);
}

// ---------------------------------------------------------------- ple_mix

inline constexpr int kMixThreads = 256;
inline constexpr int kMixPerThread = PLE_EMBED_DIM / kMixThreads;  // 8
static_assert(kMixPerThread * kMixThreads == PLE_EMBED_DIM);

// Deterministic block sum (fixed shuffle tree, warps summed in order); result in every thread.
__device__ __forceinline__ float ple_block_sum(float v, float* red) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  __syncthreads();
  if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5] = v; }
  __syncthreads();
  float s = 0.0f;
#pragma unroll
  for (int w = 0; w < kMixThreads / 32; ++w) { s += red[w]; }
  return s;
}

__device__ __forceinline__ float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

// Phase 1, one CTA per (stream s, token t): Kn, Qn, the gate, GV and c of one 2048 group.
__launch_bounds__(kMixThreads) __global__ void ple_gate_kernel(
    const float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, PleMixWeights w,
    __nv_bfloat16* c_record, float* gate_sig, uint32_t zero) {
  __shared__ float red[kMixThreads / 32];
  const int s = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  // K, X and c share the [T][8192] = [T][4][2048] indexing.
  const float* nk = w.norm_key + s * PLE_EMBED_DIM;
  const float* nq = w.norm_query + s * PLE_EMBED_DIM;
  const float* nc = w.norm_conv + s * PLE_EMBED_DIM;

  pdl::trigger();
  // The three norm vectors are invariant weights: 8 fp32 each per thread, in flight before the wait.
  float nv[kMixPerThread], qv[kMixPerThread], cv[kMixPerThread];
#pragma unroll
  for (int i = 0; i < kMixPerThread; ++i) {
    const int d = tid + i * kMixThreads;
    nv[i] = nk[d];
    qv[i] = nq[d];
    cv[i] = nc[d];
  }
  pdl::wait_fenced(zero);
  const std::int64_t group = static_cast<std::int64_t>(t) * PLE_STREAM_HIDDEN + s * PLE_EMBED_DIM;

  float kv[kMixPerThread], xv[kMixPerThread];
  float sk = 0.0f, sx = 0.0f;
#pragma unroll
  for (int i = 0; i < kMixPerThread; ++i) {
    const int d = tid + i * kMixThreads;
    kv[i] = __bfloat162float(K[group + d]);
    xv[i] = X[group + d];
    sk += kv[i] * kv[i];
    sx += xv[i] * xv[i];
  }
  sk = ple_block_sum(sk, red);
  sx = ple_block_sum(sx, red);
  const float rk = 1.0f / sqrtf(sk / static_cast<float>(PLE_EMBED_DIM) + EPS);
  const float rx = 1.0f / sqrtf(sx / static_cast<float>(PLE_EMBED_DIM) + EPS);

  float dot = 0.0f;
#pragma unroll
  for (int i = 0; i < kMixPerThread; ++i) {
    const float kn = round_bf16(kv[i] * rk * nv[i]);
    const float qn = round_bf16(xv[i] * rx * qv[i]);
    dot += kn * qn;
  }
  dot = ple_block_sum(dot, red);

  float g = dot / 45.254833995939045f;  // sqrt(2048)
  g = g == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
  const float sig = 1.0f / (1.0f + expf(-g));

  const __nv_bfloat16* v = V + static_cast<std::int64_t>(t) * PLE_EMBED_DIM;
  float gv[kMixPerThread];
  float sg = 0.0f;
#pragma unroll
  for (int i = 0; i < kMixPerThread; ++i) {
    const int d = tid + i * kMixThreads;
    gv[i] = round_bf16(sig * __bfloat162float(v[d]));
    sg += gv[i] * gv[i];
  }
  sg = ple_block_sum(sg, red);
  const float rc = 1.0f / sqrtf(sg / static_cast<float>(PLE_EMBED_DIM) + EPS);
#pragma unroll
  for (int i = 0; i < kMixPerThread; ++i) {
    const int d = tid + i * kMixThreads;
    c_record[group + d] = __float2bfloat16_rn(gv[i] * rc * cv[i]);
  }
  if (tid == 0) { gate_sig[t * PLE_STREAMS + s] = sig; }
}

inline constexpr int kConvThreads = 256;
inline constexpr int kChunksPerToken = PLE_STREAM_HIDDEN / 8;  // 1024

__device__ __forceinline__ void bf16x8_to_float(const uint4& packed, float (&out)[8]) {
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(pairs[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

// Phase 2, one thread per (token, 8 channels): GV + silu(dilated conv over c), added to X.
__launch_bounds__(kConvThreads) __global__ void ple_conv_kernel(
    float* X, const __nv_bfloat16* V, const float* conv_weight, const __nv_bfloat16* conv_state,
    const __nv_bfloat16* c_record, const float* gate_sig, std::int32_t T, uint32_t zero) {
  pdl::trigger();
  pdl::wait_fenced(zero);
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<std::int64_t>(T) * kChunksPerToken) { return; }
  const int t = static_cast<int>(idx / kChunksPerToken);
  const int chunk = static_cast<int>(idx - static_cast<std::int64_t>(t) * kChunksPerToken);
  const int ch0 = chunk * 8;
  const int s = ch0 / PLE_EMBED_DIM;
  const int d0 = ch0 - s * PLE_EMBED_DIM;

  const float sig = gate_sig[t * PLE_STREAMS + s];
  float v[8];
  bf16x8_to_float(
      *reinterpret_cast<const uint4*>(V + static_cast<std::int64_t>(t) * PLE_EMBED_DIM + d0), v);

  float taps[PLE_CONV_TAPS][8];
#pragma unroll
  for (int j = 0; j < PLE_CONV_TAPS; ++j) {
    const int p = t - PLE_CONV_STATE + j * PLE_CONV_DILATION;
    const __nv_bfloat16* src = p >= 0
                                   ? c_record + static_cast<std::int64_t>(p) * PLE_STREAM_HIDDEN
                                   : conv_state + (PLE_CONV_STATE + p) * PLE_STREAM_HIDDEN;
    bf16x8_to_float(*reinterpret_cast<const uint4*>(src + ch0), taps[j]);
  }

  float* x = X + static_cast<std::int64_t>(t) * PLE_STREAM_HIDDEN + ch0;
  const float4* wv = reinterpret_cast<const float4*>(conv_weight) + ch0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float4 wt = wv[e];
    float acc = 0.0f;
    acc = fmaf(wt.x, taps[0][e], acc);
    acc = fmaf(wt.y, taps[1][e], acc);
    acc = fmaf(wt.z, taps[2][e], acc);
    acc = fmaf(wt.w, taps[3][e], acc);
    const float gv = round_bf16(sig * v[e]);
    const float act = acc / (1.0f + expf(-acc));
    x[e] += gv + act;
  }
}

template <bool kDeviceCount>
__global__ void ple_fold_kernel(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
                                const std::int32_t* n_commit, std::int32_t n_scalar,
                                std::int32_t max_commit, uint32_t zero) {
  pdl::trigger();
  pdl::wait_fenced(zero);
  const int chunk = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (chunk >= kChunksPerToken) { return; }
  int n = kDeviceCount ? *n_commit : n_scalar;
  n = n < 0 ? 0 : (n > max_commit ? max_commit : n);
  if (n == 0) { return; }
  const int ch0 = chunk * 8;
#pragma unroll
  for (int i = 0; i < PLE_CONV_STATE; ++i) {
    const int j = n + i;
    const uint4 val = j < PLE_CONV_STATE
                          ? *reinterpret_cast<const uint4*>(
                                conv_state + j * PLE_STREAM_HIDDEN + ch0)
                          : *reinterpret_cast<const uint4*>(
                                c_record +
                                static_cast<std::int64_t>(j - PLE_CONV_STATE) * PLE_STREAM_HIDDEN +
                                ch0);
    *reinterpret_cast<uint4*>(conv_state + i * PLE_STREAM_HIDDEN + ch0) = val;
  }
}

inline constexpr int kFoldThreads = 128;

}  // namespace

cudaError_t ple_dequant(const std::uint8_t* rows, std::int32_t T, float weight_scale,
                        __nv_bfloat16* E, cudaStream_t stream) {
  if (T == 0) return cudaSuccess;
  if (rows == nullptr || E == nullptr) return cudaErrorInvalidValue;
  if ((reinterpret_cast<std::uintptr_t>(rows) % 16) != 0 ||
      (reinterpret_cast<std::uintptr_t>(E) % 16) != 0) {
    return cudaErrorInvalidValue;
  }
  return pdl::launch(ple_dequant_fp8_kernel, dim3(static_cast<unsigned>(T)), dim3(kDequantThreads),
                     pdl::enabled("QWEN4_PDL"), stream, rows, weight_scale, E, 0u);
}

cudaError_t ple_gather_dequant(const PleDeviceTable& table, const std::int32_t* tokens,
                               std::int32_t T, const std::int32_t* history_dev,
                               std::int32_t prev1_host, std::int32_t prev2_host,
                               __nv_bfloat16* E, cudaStream_t stream) {
  if (T == 0) return cudaSuccess;
  if (table.data == nullptr || tokens == nullptr || E == nullptr) return cudaErrorInvalidValue;
  if ((reinterpret_cast<std::uintptr_t>(table.data) % 16) != 0 ||
      (reinterpret_cast<std::uintptr_t>(E) % 16) != 0) {
    return cudaErrorInvalidValue;
  }
  return pdl::launch(ple_gather_dequant_fp8_kernel, dim3(static_cast<unsigned>(T)),
                     dim3(kDequantThreads), pdl::enabled("QWEN4_PDL"), stream, table, tokens, history_dev,
                     prev1_host, prev2_host, E, 0u);
}

std::size_t ple_mix_workspace_bytes(std::int32_t T) {
  return align_up(static_cast<std::size_t>(T) * PLE_STREAMS * sizeof(float), 16);
}

cudaError_t ple_mix(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                    const PleMixWeights& w, __nv_bfloat16* conv_state, __nv_bfloat16* c_record,
                    std::int32_t T, bool commit_state, void* workspace,
                    std::size_t workspace_bytes, cudaStream_t stream) {
  if (T == 0) return cudaSuccess;
  if (T < 0 || T > 65535) return cudaErrorInvalidValue;
  if (!commit_state && T > PLE_MAX_STEP_TOKENS) return cudaErrorInvalidValue;
  if (X == nullptr || K == nullptr || V == nullptr || conv_state == nullptr ||
      c_record == nullptr || w.norm_key == nullptr || w.norm_query == nullptr ||
      w.norm_conv == nullptr || w.conv_weight == nullptr || workspace == nullptr) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<std::uintptr_t>(workspace) % 16) != 0) return cudaErrorInvalidValue;
  if (workspace_bytes < ple_mix_workspace_bytes(T)) return cudaErrorInvalidValue;
  auto* gate_sig = static_cast<float*>(workspace);
  const bool pdl = pdl::enabled("QWEN4_PDL");
  cudaError_t e = pdl::launch(ple_gate_kernel, dim3(PLE_STREAMS, static_cast<unsigned>(T)),
                              dim3(kMixThreads), pdl, stream, X, K, V, w, c_record, gate_sig, 0u);
  if (e != cudaSuccess) return e;
  const std::int64_t items = static_cast<std::int64_t>(T) * kChunksPerToken;
  e = pdl::launch(ple_conv_kernel, dim3(static_cast<unsigned>(div_up(items, kConvThreads))),
                  dim3(kConvThreads), pdl, stream, X, V, w.conv_weight, conv_state, c_record,
                  gate_sig, T, 0u);
  if (e != cudaSuccess) return e;
  if (commit_state) {
    return pdl::launch(ple_fold_kernel<false>, dim3(div_up(kChunksPerToken, kFoldThreads)),
                       dim3(kFoldThreads), pdl, stream, conv_state, c_record,
                       static_cast<const std::int32_t*>(nullptr), T, T, 0u);
  }
  return cudaSuccess;
}

cudaError_t ple_fold(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
                     const std::int32_t* n_commit, std::int32_t max_commit,
                     cudaStream_t stream) {
  if (conv_state == nullptr || c_record == nullptr || n_commit == nullptr)
    return cudaErrorInvalidValue;
  return pdl::launch(ple_fold_kernel<true>, dim3(div_up(kChunksPerToken, kFoldThreads)),
                     dim3(kFoldThreads), pdl::enabled("QWEN4_PDL"), stream, conv_state, c_record, n_commit, 0,
                     max_commit, 0u);
}

}  // namespace oblinfer::arch::qwen4::kernels