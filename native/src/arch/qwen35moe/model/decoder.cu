#include "arch/qwen35moe/model/decoder.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "arch/qwen35moe/kernels/attn/decode_attn.h"
#include "arch/qwen35moe/kernels/attn/rope_norm.h"
#include "arch/qwen35moe/kernels/batch/batch_dequant.cuh"
#include "arch/qwen35moe/kernels/batch/batch_gdn.h"
#include "arch/qwen35moe/kernels/moe/moe_apply.h"
#include "arch/qwen35moe/kernels/moe/router.h"
#include "arch/qwen35moe/kernels/moe/shared_expert.h"
#include "arch/qwen35moe/model/model_data.h"
#include "kernels/dense/dense_ops.h"
#include "kernels/gdn/conv.h"
#include "kernels/gdn/gates.h"
#include "kernels/gdn/gdn.h"
#include "kernels/quant/gemv.h"
#include "vision/qwen3vl/kernels.h"
#include "vision/qwen3vl/mrope.h"

namespace oblinfer::arch::qwen35moe {
namespace {

namespace attn = oblinfer::arch::qwen35moe::kernels;
namespace gdn = oblinfer::kernels::gdn;
namespace dense = oblinfer::kernels::dense;
namespace quant = oblinfer::kernels::quant;

constexpr const char* kLayer = "model.language_model.layers.";
std::string layer_name(int l, const char* suffix) {
  return std::string(kLayer) + std::to_string(l) + "." + suffix;
}

void check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

void* alloc(std::size_t bytes) {
  void* p = nullptr;
  check(cudaMalloc(&p, bytes), "cudaMalloc");
  return p;
}

const char* kv_name(attn::KvType type) {
  return type == attn::KvType::Q8_0 ? "q8_0" : type == attn::KvType::Q4_0 ? "q4_0" : "bf16";
}

// LAYERDBG: which allocation owns this pointer. A device the kernel does not run on is the arena assumption.
std::string pdev(const void* p) {
  cudaPointerAttributes a{};
  if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
    cudaGetLastError();
    return "?";
  }
  const char* t = a.type == cudaMemoryTypeHost     ? "h"
                  : a.type == cudaMemoryTypeDevice ? "d"
                  : a.type == cudaMemoryTypeManaged ? "m"
                                                    : "u";
  return std::string(t) + std::to_string(a.device);
}

}  // namespace

namespace {

namespace bd = oblinfer::arch::qwen35moe::kernels::batch::detail;

// Device-routed routed-expert passes over a tensor-parallel plane: one span's half of gate/up for the eight
// selected experts, and its half of the down projection. The arithmetic is kernels/moe/fused_experts.cu's —
// the same decode, the same in-warp reduction, the same silu-then-multiply — but that kernel's widths
// (MOE_HIDDEN columns of gate/up, MOE_INTER of down) and its row strides are compile-time constants of the
// expert-parallel pack. A tp plane holds half of every expert: half of its columns under the input-axis layout,
// or half of its rows under the output-axis one, where `row_begin` and `row_count` say which rows this span
// computes. The element decoders are the shared ones in kernels/batch/batch_dequant.cuh, which that directory
// keeps for exactly this.
struct SplitExpertArgs {
  const std::uint8_t* w_base = nullptr;  // the span's expert block; its scales share the stride
  std::int64_t stride = 0;
  std::int64_t gate_w = 0, up_w = 0, down_w = 0;
  std::int64_t gate_s = 0, up_s = 0, down_s = 0;
  const float* scale2 = nullptr;   // [EXPERTS][3]: gate, up, down weight_scale_2
  const float* x = nullptr;        // this span's slice of the MoE input, `cols` wide
  const int* ids = nullptr;        // [TOP_K], read on the device
  const float* weights = nullptr;  // [TOP_K], normalised
  float* gate = nullptr;           // [TOP_K, row_count] this span's rows, before the reduction
  float* up = nullptr;             // the same for up, right after gate
  float* h = nullptr;              // [TOP_K, MOE_INTER] the assembled silu product: the down pass's input
  float* down = nullptr;           // [down_count] this span's rows, before the reduction
  int cols = 0;                    // this span's logical input columns
  int h_begin = 0;                 // where this span's intermediate columns start
  // The output rows this span computes of gate/up and of down, and where they start: whole rows of every
  // expert under an output-axis split, every row under an input-axis one.
  int row_begin = 0;
  int row_count = MOE_INTER;
  int down_begin = 0;
  int down_count = HIDDEN;
  int h_stride = MOE_INTER;
  bool fuse_silu = false;
  // The unsloth export's later layers (32-39) ship experts as FP8 E4M3 with a BF16 scale per output
  // row; the `*_s` offsets then address that row-scale vector instead of the NVFP4 block scales.
  bool fp8 = false;
};

constexpr int kExpertThreads = 128;
constexpr int kExpertWarps = kExpertThreads / 32;
constexpr int kExpertColChunk = 8;                     // columns one lane decodes per step
constexpr int kExpertWarpCols = kExpertColChunk * 32;  // 256: two lanes share one 16-column scale pair
constexpr int kGateUpRowsPerWarp = 2;
constexpr int kGateUpRowsPerBlock = kExpertWarps * kGateUpRowsPerWarp;
constexpr int kDownRowsPerBlock = kExpertWarps;

__global__ __launch_bounds__(kExpertThreads, 6) void split_gate_up_kernel(SplitExpertArgs a) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, kExpertThreads);
  (void)lut;
  const int groups = (a.row_count + kGateUpRowsPerBlock - 1) / kGateUpRowsPerBlock;
  const int k = blockIdx.x / groups;
  const int row0 = a.row_begin + (blockIdx.x % groups) * kGateUpRowsPerBlock;
  const int eid = a.ids[k];
  const std::uint8_t* wb = a.w_base + std::int64_t(eid) * a.stride;
  const std::uint8_t* gw = wb + a.gate_w;
  const std::uint8_t* uw = wb + a.up_w;
  const std::uint8_t* gs = wb + a.gate_s;
  const std::uint8_t* us = wb + a.up_s;
  const float s2g = a.scale2[eid * 3];
  const float s2u = a.scale2[eid * 3 + 1];

  const int lane = threadIdx.x & 31;
  const int rowg = row0 + (threadIdx.x >> 5) * kGateUpRowsPerWarp;
  float part_g[kGateUpRowsPerWarp], part_u[kGateUpRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kGateUpRowsPerWarp; ++r) part_g[r] = part_u[r] = 0.0f;

  for (int base = 0; base < a.cols; base += kExpertWarpCols) {
    const int c = base + lane * kExpertColChunk;
    if (c >= a.cols) continue;  // a tail narrower than a lane's chunk: the columns are handled by the lane below it
    const float2* x = reinterpret_cast<const float2*>(a.x + c);
#pragma unroll
    for (int r = 0; r < kGateUpRowsPerWarp; ++r) {
      const int row = rowg + r;
      if (row >= a.row_begin + a.row_count) continue;
      // The plane holds this span's rows only, so its row index is local to `row_begin`.
      const int lrow = row - a.row_begin;
      if (a.fp8) {
        // e4m3 bytes, one BF16 scale per output row: the lane's eight columns are one uint2.
        const std::uint8_t* g8 = gw + std::int64_t(lrow) * a.cols + c;
        const std::uint8_t* u8 = uw + std::int64_t(lrow) * a.cols + c;
        const uint2 gword = *reinterpret_cast<const uint2*>(g8);
        const uint2 uword = *reinterpret_cast<const uint2*>(u8);
        const std::uint16_t gp[4] = {std::uint16_t(gword.x & 0xFFFFu), std::uint16_t(gword.x >> 16),
                                     std::uint16_t(gword.y & 0xFFFFu), std::uint16_t(gword.y >> 16)};
        const std::uint16_t up_[4] = {std::uint16_t(uword.x & 0xFFFFu), std::uint16_t(uword.x >> 16),
                                      std::uint16_t(uword.y & 0xFFFFu), std::uint16_t(uword.y >> 16)};
        float pg = 0.0f, pu = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 gvv = bd::e4m3x2_decode(gp[i]);
          const float2 uvv = bd::e4m3x2_decode(up_[i]);
          pg += gvv.x * x[i].x + gvv.y * x[i].y;
          pu += uvv.x * x[i].x + uvv.y * x[i].y;
        }
        part_g[r] += pg;
        part_u[r] += pu;
        continue;
      }
      const std::uint32_t gc =
          *reinterpret_cast<const std::uint32_t*>(gw + std::int64_t(lrow) * (a.cols / 2) + c / 2);
      const std::uint32_t uc =
          *reinterpret_cast<const std::uint32_t*>(uw + std::int64_t(lrow) * (a.cols / 2) + c / 2);
      const float2 gsc = bd::e4m3x2_decode(
          reinterpret_cast<const std::uint16_t*>(gs + std::int64_t(lrow) * (a.cols / 16))[c / 32]);
      const float2 usc = bd::e4m3x2_decode(
          reinterpret_cast<const std::uint16_t*>(us + std::int64_t(lrow) * (a.cols / 16))[c / 32]);
      std::uint32_t gv[4], uv[4];
      bd::deq4w(gc, lut, gv);
      bd::deq4w(uc, lut, uv);
      float pg = 0.0f, pu = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 gvv = bd::halves(gv[i]);
        const float2 uvv = bd::halves(uv[i]);
        pg += gvv.x * x[i].x + gvv.y * x[i].y;
        pu += uvv.x * x[i].x + uvv.y * x[i].y;
      }
      part_g[r] += pg * ((c / 16) & 1 ? gsc.y : gsc.x);
      part_u[r] += pu * ((c / 16) & 1 ? usc.y : usc.x);
    }
  }
#pragma unroll
  for (int r = 0; r < kGateUpRowsPerWarp; ++r) {
    float ag = bd::warp_sum(part_g[r]) * s2g;
    float au = bd::warp_sum(part_u[r]) * s2u;
    const int row = rowg + r;
    if (a.fp8 && row < a.row_begin + a.row_count) {
      // One BF16 scale per output row, applied to the finished dot (the row is computed whole on this span).
      ag *= __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(gs)[row - a.row_begin]);
      au *= __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(us)[row - a.row_begin]);
    }
    if (row < a.row_begin + a.row_count && lane == 0) {
      const std::size_t at = std::size_t(k) * std::size_t(a.row_count) + std::size_t(row - a.row_begin);
      if (a.fuse_silu) {
        a.gate[at] = (ag / (1.0f + __expf(-ag))) * au;
      } else {
        a.gate[at] = ag;
        a.up[at] = au;
      }
    }
  }
}

// The down projection folds all eight slots into one register total per output row, as the expert-parallel
// kernel does, so the weighting and the reduction never leave the warp.
__global__ __launch_bounds__(kExpertThreads) void split_down_kernel(SplitExpertArgs a) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, kExpertThreads);
  (void)lut;
  const int row = blockIdx.x * kDownRowsPerBlock + (threadIdx.x >> 5);
  if (row >= a.down_count) return;
  const int lane = threadIdx.x & 31;
  float total = 0.0f;
  for (int k = 0; k < TOP_K; ++k) {
    const int eid = a.ids[k];
    const std::uint8_t* w = a.w_base + std::int64_t(eid) * a.stride + a.down_w;
    const std::uint8_t* s = a.w_base + std::int64_t(eid) * a.stride + a.down_s;
    const float* h = a.h + std::size_t(k) * a.h_stride + a.h_begin;
    const float scale = a.fp8
                            ? a.weights[k] * __bfloat162float(
                                  reinterpret_cast<const __nv_bfloat16*>(s)[row])
                            : a.scale2[eid * 3 + 2] * a.weights[k];
    if (a.fp8) {
      for (int base = 0; base < a.cols; base += kExpertWarpCols) {
        const int c = base + lane * kExpertColChunk;
        if (c >= a.cols) continue;
        const uint2 word = *reinterpret_cast<const uint2*>(w + std::int64_t(row) * a.cols + c);
        const std::uint16_t pairs[4] = {std::uint16_t(word.x & 0xFFFFu), std::uint16_t(word.x >> 16),
                                        std::uint16_t(word.y & 0xFFFFu), std::uint16_t(word.y >> 16)};
        const float2* hp = reinterpret_cast<const float2*>(h + c);
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 d = bd::e4m3x2_decode(pairs[i]);
          acc += d.x * hp[i].x + d.y * hp[i].y;
        }
        total += scale * acc;
      }
      continue;
    }
    for (int base = 0; base < a.cols; base += kExpertWarpCols) {
      const int c = base + lane * kExpertColChunk;
      if (c >= a.cols) continue;
      const std::uint32_t code =
          *reinterpret_cast<const std::uint32_t*>(w + std::int64_t(row) * (a.cols / 2) + c / 2);
      const float2 sc = bd::e4m3x2_decode(
          reinterpret_cast<const std::uint16_t*>(s + std::int64_t(row) * (a.cols / 16))[c / 32]);
      std::uint32_t gv[4];
      bd::deq4w(code, lut, gv);
      const float2* hp = reinterpret_cast<const float2*>(h + c);
      float acc = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 g = bd::halves(gv[i]);
        acc += g.x * hp[i].x + g.y * hp[i].y;
      }
      total += scale * ((c / 16) & 1 ? sc.y : sc.x) * acc;
    }
  }
  total = bd::warp_sum(total);
  if (lane == 0) a.down[row] = total;
}

// ---- the verify block's row passes over a tp plane ----
//
// The routed experts' split kernels with the block's rows as an outer loop: one block owns one (slot, row
// group) and walks the n rows, so an expert's weight rows are read once for every token that selected it and
// stay in cache between them. The caller gives the row layout: gate/up in a block of `gate_stride` floats a
// row, the down block in one of `down_stride`.
struct SplitRowsArgs {
  const std::uint8_t* w_base = nullptr;
  std::int64_t stride = 0;
  std::int64_t gate_w = 0, up_w = 0, down_w = 0;
  std::int64_t gate_s = 0, up_s = 0, down_s = 0;
  const float* scale2 = nullptr;   // [EXPERTS][3] of this layer
  const float* x = nullptr;        // [n][HIDDEN] this span's slice
  const int* ids = nullptr;        // [n][TOP_K]
  const float* weights = nullptr;  // [n][TOP_K]
  float* gate = nullptr;           // [n][TOP_K][row_count] at gate_stride
  float* h = nullptr;              // the silu product, same layout
  float* down = nullptr;           // [n][down_count] at down_stride
  int x_stride = 0;
  int gate_stride = 0;
  int down_stride = 0;
  int h_begin = 0;
  int cols = 0;
  int row_begin = 0;
  int row_count = MOE_INTER;
  int down_begin = 0;
  int down_count = HIDDEN;
  int h_stride = MOE_INTER;
  bool fuse_silu = false;
  bool fp8 = false;  // the unsloth layers 32+ expert form: e4m3 bytes, one BF16 scale per output row
  int n = 0;
};

__global__ __launch_bounds__(kExpertThreads, 6) void split_gate_up_rows_kernel(SplitRowsArgs a) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, kExpertThreads);
  (void)lut;
  const int groups = (a.row_count + kGateUpRowsPerBlock - 1) / kGateUpRowsPerBlock;
  const int k = blockIdx.x / groups;
  const int row0 = a.row_begin + (blockIdx.x % groups) * kGateUpRowsPerBlock;
  const int lane = threadIdx.x & 31;
  const int rowg = row0 + (threadIdx.x >> 5) * kGateUpRowsPerWarp;

  for (int t = 0; t < a.n; ++t) {
    const int eid = a.ids[std::size_t(t) * TOP_K + k];
    const std::uint8_t* wb = a.w_base + std::int64_t(eid) * a.stride;
    const std::uint8_t* gw = wb + a.gate_w;
    const std::uint8_t* uw = wb + a.up_w;
    const std::uint8_t* gs = wb + a.gate_s;
    const std::uint8_t* us = wb + a.up_s;
    const float s2g = a.scale2[eid * 3];
    const float s2u = a.scale2[eid * 3 + 1];
    const float* x = a.x + std::size_t(t) * a.x_stride;
    float* gate = a.gate + std::size_t(t) * a.gate_stride;
    float* up = gate + TOP_K * a.row_count;

    float part_g[kGateUpRowsPerWarp], part_u[kGateUpRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kGateUpRowsPerWarp; ++r) part_g[r] = part_u[r] = 0.0f;

    for (int base = 0; base < a.cols; base += kExpertWarpCols) {
      const int c = base + lane * kExpertColChunk;
      if (c >= a.cols) continue;
      const float2* xf = reinterpret_cast<const float2*>(x + c);
#pragma unroll
      for (int r = 0; r < kGateUpRowsPerWarp; ++r) {
        const int row = rowg + r;
        if (row >= a.row_begin + a.row_count) continue;
      const int lrow = row - a.row_begin;
      if (a.fp8) {
        const std::uint8_t* g8 = gw + std::int64_t(lrow) * a.cols + c;
        const std::uint8_t* u8 = uw + std::int64_t(lrow) * a.cols + c;
        const uint2 gword = *reinterpret_cast<const uint2*>(g8);
        const uint2 uword = *reinterpret_cast<const uint2*>(u8);
        const std::uint16_t gp[4] = {std::uint16_t(gword.x & 0xFFFFu), std::uint16_t(gword.x >> 16),
                                     std::uint16_t(gword.y & 0xFFFFu), std::uint16_t(gword.y >> 16)};
        const std::uint16_t up_[4] = {std::uint16_t(uword.x & 0xFFFFu), std::uint16_t(uword.x >> 16),
                                      std::uint16_t(uword.y & 0xFFFFu), std::uint16_t(uword.y >> 16)};
        float pg = 0.0f, pu = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 gvv = bd::e4m3x2_decode(gp[i]);
          const float2 uvv = bd::e4m3x2_decode(up_[i]);
          pg += gvv.x * xf[i].x + gvv.y * xf[i].y;
          pu += uvv.x * xf[i].x + uvv.y * xf[i].y;
        }
        part_g[r] += pg;
        part_u[r] += pu;
        continue;
      }
      const std::uint32_t gc =
          *reinterpret_cast<const std::uint32_t*>(gw + std::int64_t(lrow) * (a.cols / 2) + c / 2);
      const std::uint32_t uc =
          *reinterpret_cast<const std::uint32_t*>(uw + std::int64_t(lrow) * (a.cols / 2) + c / 2);
      const float2 gsc = bd::e4m3x2_decode(
          reinterpret_cast<const std::uint16_t*>(gs + std::int64_t(lrow) * (a.cols / 16))[c / 32]);
      const float2 usc = bd::e4m3x2_decode(
          reinterpret_cast<const std::uint16_t*>(us + std::int64_t(lrow) * (a.cols / 16))[c / 32]);
      std::uint32_t gv[4], uv[4];
      bd::deq4w(gc, lut, gv);
      bd::deq4w(uc, lut, uv);
      float pg = 0.0f, pu = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 gvv = bd::halves(gv[i]);
        const float2 uvv = bd::halves(uv[i]);
        pg += gvv.x * xf[i].x + gvv.y * xf[i].y;
        pu += uvv.x * xf[i].x + uvv.y * xf[i].y;
      }
      part_g[r] += pg * ((c / 16) & 1 ? gsc.y : gsc.x);
      part_u[r] += pu * ((c / 16) & 1 ? usc.y : usc.x);
    }
  }
#pragma unroll
  for (int r = 0; r < kGateUpRowsPerWarp; ++r) {
    float ag = bd::warp_sum(part_g[r]) * s2g;
    float au = bd::warp_sum(part_u[r]) * s2u;
    const int row = rowg + r;
    if (a.fp8 && row < a.row_begin + a.row_count) {
      ag *= __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(gs)[row - a.row_begin]);
      au *= __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(us)[row - a.row_begin]);
    }
    if (row < a.row_begin + a.row_count && lane == 0) {
      const std::size_t at = std::size_t(k) * std::size_t(a.row_count) + std::size_t(row - a.row_begin);
      gate[at] = ag;
      up[at] = au;
    }
  }
  }
}

__global__ __launch_bounds__(kExpertThreads) void split_down_rows_kernel(SplitRowsArgs a) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, kExpertThreads);
  (void)lut;
  const int row = blockIdx.x * kDownRowsPerBlock + (threadIdx.x >> 5);
  if (row >= a.down_count) return;
  const int lane = threadIdx.x & 31;
  for (int t = 0; t < a.n; ++t) {
    const float* hrow = a.h + std::size_t(t) * a.gate_stride;
    float total = 0.0f;
    for (int k = 0; k < TOP_K; ++k) {
      const int eid = a.ids[std::size_t(t) * TOP_K + k];
      const std::uint8_t* w = a.w_base + std::int64_t(eid) * a.stride + a.down_w;
      const std::uint8_t* s = a.w_base + std::int64_t(eid) * a.stride + a.down_s;
      const float* h = hrow + std::size_t(k) * a.h_stride + a.h_begin;
      if (a.fp8) {
        const float scale =
            a.weights[std::size_t(t) * TOP_K + k] *
            __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(s)[row]);
        for (int base = 0; base < a.cols; base += kExpertWarpCols) {
          const int c = base + lane * kExpertColChunk;
          if (c >= a.cols) continue;
          const uint2 word = *reinterpret_cast<const uint2*>(w + std::int64_t(row) * a.cols + c);
          const std::uint16_t pairs[4] = {std::uint16_t(word.x & 0xFFFFu), std::uint16_t(word.x >> 16),
                                          std::uint16_t(word.y & 0xFFFFu), std::uint16_t(word.y >> 16)};
          const float2* hp = reinterpret_cast<const float2*>(h + c);
          float acc = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 d = bd::e4m3x2_decode(pairs[i]);
            acc += d.x * hp[i].x + d.y * hp[i].y;
          }
          total += scale * acc;
        }
        continue;
      }
      const float scale = a.scale2[eid * 3 + 2] * a.weights[std::size_t(t) * TOP_K + k];
      for (int base = 0; base < a.cols; base += kExpertWarpCols) {
        const int c = base + lane * kExpertColChunk;
        if (c >= a.cols) continue;
        const std::uint32_t code =
            *reinterpret_cast<const std::uint32_t*>(w + std::int64_t(row) * (a.cols / 2) + c / 2);
        const float2 sc = bd::e4m3x2_decode(
            reinterpret_cast<const std::uint16_t*>(s + std::int64_t(row) * (a.cols / 16))[c / 32]);
        std::uint32_t gv[4];
        bd::deq4w(code, lut, gv);
        const float2* hp = reinterpret_cast<const float2*>(h + c);
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 g = bd::halves(gv[i]);
          acc += g.x * hp[i].x + g.y * hp[i].y;
        }
        total += scale * ((c / 16) & 1 ? sc.y : sc.x) * acc;
      }
    }
    total = bd::warp_sum(total);
    if (lane == 0) a.down[std::size_t(t) * a.down_stride + row] = total;
  }
}

// ---- the verify block's deduplicated expert passes ----
//
// The block's n * TOP_K (token, expert) pairs share experts: neighbouring drafts keep most of the router's
// eight, so the union is well under 8n (measured 19.8 of 32 at n = 4 on code). These are the split kernels
// above with the per-token loop replaced by the plan's per-expert row group, so one read of an expert's plane
// serves every token that selected it. The plan is built on the device from the routed ids in first-seen
// order, exactly as kernels/batch/batch_moe.cu builds it for the expert-parallel block; n = 1 gives every
// unique expert a group of one and the gate/up arithmetic is the single-token path's own.
struct TpMoePlan {
  int* unique_ids = nullptr;   // [BATCH_PAIRS], first-seen order
  int* unique_count = nullptr;  // one int
  int* pair_of = nullptr;      // [BATCH_PAIRS * BATCH_MAX] -> pair (t * TOP_K + k), -1 when unused
  int* rows = nullptr;         // [BATCH_PAIRS] pairs the unique expert holds
};

__global__ __launch_bounds__(kExpertThreads) void tp_moe_plan_kernel(const TpMoePlan plan, const int* ids, int n) {
  __shared__ int slot_of[EXPERTS];
  for (int e = threadIdx.x; e < EXPERTS; e += blockDim.x) slot_of[e] = -1;
  for (int i = threadIdx.x; i < kernels::BATCH_PAIRS * kernels::BATCH_MAX; i += blockDim.x) plan.pair_of[i] = -1;
  for (int i = threadIdx.x; i < kernels::BATCH_PAIRS; i += blockDim.x) plan.rows[i] = 0;
  __syncthreads();
  if (threadIdx.x != 0) return;
  const int total = n * TOP_K;
  int unique = 0;
  for (int d = 0; d < total; ++d) {
    const int eid = ids[d];
    int u = slot_of[eid];
    if (u < 0) {
      u = unique++;
      slot_of[eid] = u;
      plan.unique_ids[u] = eid;
    }
    plan.pair_of[u * kernels::BATCH_MAX + plan.rows[u]++] = d;
  }
  *plan.unique_count = unique;
}

// gate/up for one unique expert, at most kGateUpGroup rows of the expert's group per pass: the plane's rows are
// read and decoded once per column step and dotted against the pass's rows, so one weight read serves up to
// kGateUpGroup tokens. Two rows a pass keep the register count at the per-token kernel's occupancy (the whole
// group in registers cost two blocks an SM and lost 1.5 ms), while covering the groups a draft chain makes —
// most hold one or two tokens, so the read count approaches the union.
constexpr int kGateUpGroup = 2;

__global__ __launch_bounds__(kExpertThreads, 8) void tp_batch_gate_up_kernel(SplitRowsArgs a, const TpMoePlan plan) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, kExpertThreads);
  (void)lut;
  const int groups = (a.row_count + kGateUpRowsPerBlock - 1) / kGateUpRowsPerBlock;
  const int u = blockIdx.x / groups;
  if (u >= *plan.unique_count) return;
  const int rows = plan.rows[u];
  if (rows == 0) return;
  const int eid = plan.unique_ids[u];
  const int row0 = a.row_begin + (blockIdx.x % groups) * kGateUpRowsPerBlock;
  const int lane = threadIdx.x & 31;
  const int rowg = row0 + (threadIdx.x >> 5) * kGateUpRowsPerWarp;

  const std::uint8_t* wb = a.w_base + std::int64_t(eid) * a.stride;
  const std::uint8_t* gw = wb + a.gate_w;
  const std::uint8_t* uw = wb + a.up_w;
  const std::uint8_t* gs = wb + a.gate_s;
  const std::uint8_t* us = wb + a.up_s;
  const float s2g = a.scale2[eid * 3];
  const float s2u = a.scale2[eid * 3 + 1];

  constexpr int QG = kGateUpGroup;
  for (int j0 = 0; j0 < rows; j0 += QG) {
    const int qn = min(QG, rows - j0);
    float part_g[kGateUpRowsPerWarp][QG], part_u[kGateUpRowsPerWarp][QG];
#pragma unroll
    for (int r = 0; r < kGateUpRowsPerWarp; ++r)
#pragma unroll
      for (int q = 0; q < QG; ++q) part_g[r][q] = part_u[r][q] = 0.0f;

    // The plane read is one 8-column word a lane, so a pass is four independent column steps on the input-axis
    // plane; unrolled, a warp has all four of a row's loads in flight before the first dequant needs one.
#pragma unroll 4
    for (int base = 0; base < a.cols; base += kExpertWarpCols) {
      const int c = base + lane * kExpertColChunk;
      if (c >= a.cols) continue;
      float2 xv[QG][kExpertColChunk / 2];
#pragma unroll
      for (int q = 0; q < QG; ++q) {
        if (q >= qn) {
#pragma unroll
          for (int p = 0; p < kExpertColChunk / 2; ++p) xv[q][p] = make_float2(0.0f, 0.0f);
          continue;
        }
        const int pair = plan.pair_of[u * kernels::BATCH_MAX + j0 + q];
        const int t = pair / TOP_K;
        const float2* xp = reinterpret_cast<const float2*>(a.x + std::size_t(t) * a.x_stride + c);
#pragma unroll
        for (int p = 0; p < kExpertColChunk / 2; ++p) xv[q][p] = xp[p];
      }
#pragma unroll
      for (int r = 0; r < kGateUpRowsPerWarp; ++r) {
        const int row = rowg + r;
        if (row >= a.row_begin + a.row_count) continue;
        const int lrow = row - a.row_begin;
        if (a.fp8) {
          // The unsloth layers 32+ form: e4m3 bytes and one BF16 scale per output row. The row is computed
          // whole on this span, so the finished dot takes the row factor and `s2g`/`s2u` stay 1.0.
          const std::uint8_t* g8 = gw + std::int64_t(lrow) * a.cols + c;
          const std::uint8_t* u8 = uw + std::int64_t(lrow) * a.cols + c;
          const uint2 gword = *reinterpret_cast<const uint2*>(g8);
          const uint2 uword = *reinterpret_cast<const uint2*>(u8);
          const std::uint16_t gp[4] = {std::uint16_t(gword.x & 0xFFFFu), std::uint16_t(gword.x >> 16),
                                       std::uint16_t(gword.y & 0xFFFFu), std::uint16_t(gword.y >> 16)};
          const std::uint16_t up_[4] = {std::uint16_t(uword.x & 0xFFFFu), std::uint16_t(uword.x >> 16),
                                        std::uint16_t(uword.y & 0xFFFFu), std::uint16_t(uword.y >> 16)};
          float pg[QG], pu[QG];
#pragma unroll
          for (int q = 0; q < QG; ++q) pg[q] = pu[q] = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 gvv = bd::e4m3x2_decode(gp[i]);
            const float2 uvv = bd::e4m3x2_decode(up_[i]);
#pragma unroll
            for (int q = 0; q < QG; ++q) {
              pg[q] += gvv.x * xv[q][i].x + gvv.y * xv[q][i].y;
              pu[q] += uvv.x * xv[q][i].x + uvv.y * xv[q][i].y;
            }
          }
#pragma unroll
          for (int q = 0; q < QG; ++q) {
            part_g[r][q] += pg[q];
            part_u[r][q] += pu[q];
          }
          continue;
        }
        const std::uint32_t gc =
            *reinterpret_cast<const std::uint32_t*>(gw + std::int64_t(lrow) * (a.cols / 2) + c / 2);
        const std::uint32_t uc =
            *reinterpret_cast<const std::uint32_t*>(uw + std::int64_t(lrow) * (a.cols / 2) + c / 2);
        const float2 gsc = bd::e4m3x2_decode(
            reinterpret_cast<const std::uint16_t*>(gs + std::int64_t(lrow) * (a.cols / 16))[c / 32]);
        const float2 usc = bd::e4m3x2_decode(
            reinterpret_cast<const std::uint16_t*>(us + std::int64_t(lrow) * (a.cols / 16))[c / 32]);
        std::uint32_t gv[4], uv[4];
        bd::deq4w(gc, lut, gv);
        bd::deq4w(uc, lut, uv);
        float pg[QG], pu[QG];
#pragma unroll
        for (int q = 0; q < QG; ++q) pg[q] = pu[q] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 gvv = bd::halves(gv[i]);
          const float2 uvv = bd::halves(uv[i]);
#pragma unroll
          for (int q = 0; q < QG; ++q) {
            pg[q] += gvv.x * xv[q][i].x + gvv.y * xv[q][i].y;
            pu[q] += uvv.x * xv[q][i].x + uvv.y * xv[q][i].y;
          }
        }
#pragma unroll
        for (int q = 0; q < QG; ++q) {
          part_g[r][q] += pg[q] * ((c / 16) & 1 ? gsc.y : gsc.x);
          part_u[r][q] += pu[q] * ((c / 16) & 1 ? usc.y : usc.x);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < kGateUpRowsPerWarp; ++r) {
      const int row = rowg + r;
      if (row >= a.row_begin + a.row_count) continue;
#pragma unroll
      for (int q = 0; q < QG; ++q) {
        if (q >= qn) break;
        const int pair = plan.pair_of[u * kernels::BATCH_MAX + j0 + q];
        const int t = pair / TOP_K;
        const int k = pair - t * TOP_K;
        const float ag = bd::warp_sum(part_g[r][q]) * s2g *
                         (a.fp8 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(gs)[row - a.row_begin])
                                 : 1.0f);
        const float au = bd::warp_sum(part_u[r][q]) * s2u *
                         (a.fp8 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(us)[row - a.row_begin])
                                 : 1.0f);
        if (lane == 0) {
          float* gate = a.gate + std::size_t(t) * a.gate_stride;
          const std::size_t at = std::size_t(k) * std::size_t(a.row_count) + std::size_t(row - a.row_begin);
          if (a.fuse_silu) {
            gate[at] = (ag / (1.0f + __expf(-ag))) * au;
          } else {
            gate[at] = ag;
            gate[TOP_K * a.row_count + at] = au;
          }
        }
      }
    }
  }
}

// down for one unique expert: the weight row is read and decoded once per column step and dotted against the
// group's silu rows, the router weight folded in here. Each token keeps its own running sum in registers, so a
// token's eight contributions still meet in one warp reduction exactly as the per-token kernel's do.
//
// The tile form below is the prefill grouped GEMM's shape ported over: a block owns a tile of output rows and
// stages the block's activation rows — one per (token, slot) pair, `n * TOP_K` of them — in shared memory once
// instead of re-reading them per block. It measured slower at both layouts (supra, n = 4: 2.30 against 1.75 ms a
// stage in the mixed layout, 2.69 against 1.75 on the input axis), so it runs only under QWEN35MOE_DOWN_TILE and
// the four-row kernel is the default. The reason is that the port kept the per-row dot: a lane still reads one
// activation pair per weight word, just from shared, so the load count is the row kernel's and the tile only
// changes where it reads — while its shared budget (n * TOP_K * cols floats, 64 KB at n = 4) leaves one block an
// SM against the row kernel's four. What the prefill tile has that this does not is register reuse of both
// operands: a lane holding R rows and T tokens reads one weight value per R * T products, and reaching that here
// means re-deriving the down dot's reduction order.
constexpr int kDownTile = 16;  // output rows one block covers
constexpr int kDownTileWarps = 16;
constexpr int kDownTileThreads = kDownTileWarps * 32;

// The four-row form, one warp a row, reading the activation rows from global memory: the shipped down pass.
__global__ __launch_bounds__(kExpertThreads, 8) void tp_batch_down_rows_kernel(SplitRowsArgs a, const TpMoePlan plan) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, kExpertThreads);
  (void)lut;
  const int row = blockIdx.x * kDownRowsPerBlock + (threadIdx.x >> 5);
  if (row >= a.down_count) return;
  const int lane = threadIdx.x & 31;
  constexpr int kN = kernels::BATCH_MAX;
  float total[kN];
#pragma unroll
  for (int t = 0; t < kN; ++t) total[t] = 0.0f;

  const int unique = *plan.unique_count;
#pragma unroll 4
  for (int u = 0; u < unique; ++u) {
    const int rows = plan.rows[u];
    if (rows == 0) continue;
    const int eid = plan.unique_ids[u];
    const std::uint8_t* w = a.w_base + std::int64_t(eid) * a.stride + a.down_w;
    const std::uint8_t* s = a.w_base + std::int64_t(eid) * a.stride + a.down_s;
    const float s2 = a.scale2[eid * 3 + 2];
    for (int base = 0; base < a.cols; base += kExpertWarpCols) {
      const int c = base + lane * kExpertColChunk;
      if (c >= a.cols) continue;
      if (a.fp8) {
        // The unsloth layers 32+ form: e4m3 bytes, one BF16 scale per output row, no global scale. The row
        // factor is uniform over `j`, so it folds into the same product the NVFP4 arm builds per pair.
        const uint2 word = *reinterpret_cast<const uint2*>(w + std::int64_t(row) * a.cols + c);
        const std::uint16_t cp[4] = {std::uint16_t(word.x & 0xFFFFu), std::uint16_t(word.x >> 16),
                                     std::uint16_t(word.y & 0xFFFFu), std::uint16_t(word.y >> 16)};
        const float rs = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(s)[row]) * s2;
#pragma unroll
        for (int j = 0; j < kN; ++j) {
          if (j >= rows) break;
          const int pair = plan.pair_of[u * kN + j];
          const int t = pair / TOP_K;
          const int k = pair - t * TOP_K;
          const float2* hp = reinterpret_cast<const float2*>(
              a.h + std::size_t(t) * a.gate_stride + std::size_t(k) * a.h_stride + a.h_begin + c);
          float d = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 g = bd::e4m3x2_decode(cp[i]);
            d += g.x * hp[i].x + g.y * hp[i].y;
          }
          total[t] += rs * a.weights[pair] * d;
        }
        continue;
      }
      const std::uint32_t code =
          *reinterpret_cast<const std::uint32_t*>(w + std::int64_t(row) * (a.cols / 2) + c / 2);
      const float2 sc =
          bd::e4m3x2_decode(reinterpret_cast<const std::uint16_t*>(s + std::int64_t(row) * (a.cols / 16))[c / 32]);
      std::uint32_t gv[4];
      bd::deq4w(code, lut, gv);
      const float block = (c / 16) & 1 ? sc.y : sc.x;
#pragma unroll
      for (int j = 0; j < kN; ++j) {
        if (j >= rows) break;
        const int pair = plan.pair_of[u * kN + j];
        const int t = pair / TOP_K;
        const int k = pair - t * TOP_K;
        const float2* hp = reinterpret_cast<const float2*>(
            a.h + std::size_t(t) * a.gate_stride + std::size_t(k) * a.h_stride + a.h_begin + c);
        float d = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 g = bd::halves(gv[i]);
          d += g.x * hp[i].x + g.y * hp[i].y;
        }
        total[t] += block * s2 * a.weights[pair] * d;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kN; ++t) {
    if (t >= a.n) break;
    const float out = bd::warp_sum(total[t]);
    if (lane == 0) a.down[std::size_t(t) * a.down_stride + row] = out;
  }
}

__global__ __launch_bounds__(kDownTileThreads) void tp_batch_down_kernel(SplitRowsArgs a, const TpMoePlan plan) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, kDownTileThreads);
  (void)lut;
  extern __shared__ float s_h[];  // [n * TOP_K][cols]: this block's silu rows
  const int pairs = a.n * TOP_K;
  for (int i = threadIdx.x; i < pairs * a.cols; i += blockDim.x) {
    const int p = i / a.cols;
    const int c = i - p * a.cols;
    const int t = p / TOP_K;
    const int k = p - t * TOP_K;
    s_h[i] = a.h[std::size_t(t) * a.gate_stride + std::size_t(k) * MOE_INTER + a.h_begin + c];
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int row0 = blockIdx.x * kDownTile;
  const int unique = *plan.unique_count;
  constexpr int kN = kernels::BATCH_MAX;
  for (int r = threadIdx.x >> 5; r < kDownTile; r += kDownTileWarps) {
    const int row = row0 + r;
    if (row >= a.down_count) break;
    float total[kN];
#pragma unroll
    for (int t = 0; t < kN; ++t) total[t] = 0.0f;

#pragma unroll 4
    for (int u = 0; u < unique; ++u) {
      const int rows = plan.rows[u];
      if (rows == 0) continue;
      const int eid = plan.unique_ids[u];
      const std::uint8_t* w = a.w_base + std::int64_t(eid) * a.stride + a.down_w;
      const std::uint8_t* s = a.w_base + std::int64_t(eid) * a.stride + a.down_s;
      const float s2 = a.scale2[eid * 3 + 2];
      for (int base = 0; base < a.cols; base += kExpertWarpCols) {
        const int c = base + lane * kExpertColChunk;
        if (c >= a.cols) continue;
        const std::uint32_t code =
            *reinterpret_cast<const std::uint32_t*>(w + std::int64_t(row) * (a.cols / 2) + c / 2);
        const float2 sc =
            bd::e4m3x2_decode(reinterpret_cast<const std::uint16_t*>(s + std::int64_t(row) * (a.cols / 16))[c / 32]);
        std::uint32_t gv[4];
        bd::deq4w(code, lut, gv);
        const float block = (c / 16) & 1 ? sc.y : sc.x;
#pragma unroll
        for (int j = 0; j < kN; ++j) {
          if (j >= rows) break;
          const int pair = plan.pair_of[u * kN + j];
          const int t = pair / TOP_K;
          const float2* hp = reinterpret_cast<const float2*>(s_h + std::size_t(pair) * a.cols + c);
          float d = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 g = bd::halves(gv[i]);
            d += g.x * hp[i].x + g.y * hp[i].y;
          }
          total[t] += block * s2 * a.weights[pair] * d;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kN; ++t) {
      if (t >= a.n) break;
      const float out = bd::warp_sum(total[t]);
      if (lane == 0) a.down[std::size_t(t) * a.down_stride + row] = out;
    }
  }
}

__global__ __launch_bounds__(256) void tp_silu_rows_kernel(float* g, const float* u, int width, int stride) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width) return;
  float* gt = g + std::size_t(t) * stride;
  const float v = gt[i];
  gt[i] = (v / (1.0f + __expf(-v))) * (u + std::size_t(t) * stride)[i];
}

// Sigmoid of the gate over `count` floats of each row, starting at `begin`, in place. The whole-cache mixer is
// one contiguous range and the head-split one is each card's own heads of a wider row.
__global__ __launch_bounds__(256) void tp_output_gate_rows_kernel(float* x, const float* gate, int count, int stride,
                                                                  int begin) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const std::size_t at = std::size_t(t) * stride + begin + i;
  x[at] *= 1.0f / (1.0f + __expf(-gate[at]));
}

// The MoE block's tail: the routed down rows move to `moe`, and the shared expert's down rows are scaled by the
// sigmoid of its bf16 dot with the normed input, the same reduction kernels/moe/shared_expert.cu runs.
__global__ __launch_bounds__(256) void tp_moe_finish_rows_kernel(const float* mid, const __nv_bfloat16* gate_w,
                                                                 const float* x, float* moe, float* shared) {
  const int t = blockIdx.x;
  const float* mt = mid + std::size_t(t) * 2 * HIDDEN;
  float* moe_t = moe + std::size_t(t) * HIDDEN;
  float* shared_t = shared + std::size_t(t) * HIDDEN;
  for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) moe_t[i] = mt[i];

  __shared__ float warp_sums[8];
  __shared__ float gate;
  const float* xt = x + std::size_t(t) * HIDDEN;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) acc += __bfloat162float(gate_w[i]) * xt[i];
  acc = bd::warp_sum(acc);
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) total += warp_sums[w];
    gate = 1.0f / (1.0f + __expf(-total));
  }
  __syncthreads();
  for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) shared_t[i] = mt[HIDDEN + i] * gate;
}

// ---- the prefill chunk's row passes -------------------------------------------------------------------------
//
// The verify-width row passes (kernels/batch) are one block per row, but their launchers accept at most
// BATCH_MAX rows, and a 64-row chunk at eight launches per pass would spend more on launch than on work. These
// are the same bodies with the row count open: the arithmetic per row — every reduction order included — is the
// batch kernel's, so a chunk row still equals the row the token path computes to fp32 reduction order.
constexpr int kChunkThreads = 256;

__global__ __launch_bounds__(kChunkThreads) void chunk_rms_norm_kernel(const float* x, const float* weight,
                                                                      float* y, int width, float eps) {
  const float* xr = x + std::size_t(blockIdx.x) * width;
  float* yr = y + std::size_t(blockIdx.x) * width;
  __shared__ float warp_sums[kChunkThreads / 32];
  __shared__ float inv;
  const int lane = threadIdx.x & 31;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < width; i += kChunkThreads) sum += xr[i] * xr[i];
  sum = bd::warp_sum(sum);
  if (lane == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < kChunkThreads / 32; ++w) total += warp_sums[w];
    inv = rsqrtf(total / float(width) + eps);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < width; i += kChunkThreads) yr[i] = xr[i] * inv * weight[i];
}

__global__ __launch_bounds__(kChunkThreads) void chunk_embedding_kernel(const __nv_bfloat16* table,
                                                                       const int* row_ids, float* x, int width) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * kChunkThreads + threadIdx.x;
  if (i >= width) return;
  x[std::size_t(t) * width + i] = __bfloat162float(table[std::size_t(row_ids[t]) * width + i]);
}

// The vocab-split chunk lookup: rows outside [lo, hi) are the peer's and are written as exact zeros, so the
// round that follows restores the whole row (x + 0.0f == x).
__global__ __launch_bounds__(kChunkThreads) void chunk_embedding_vocab_kernel(const __nv_bfloat16* table,
                                                                             const int* row_ids, float* x,
                                                                             int width, int lo, int hi) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * kChunkThreads + threadIdx.x;
  if (i >= width) return;
  const int row = row_ids[t];
  x[std::size_t(t) * width + i] =
      row >= lo && row < hi ? __bfloat162float(table[std::size_t(row - lo) * width + i]) : 0.0f;
}

// The causal conv1d with its SiLU over `n` rows: the history rolls forward once per row inside the block, so a
// row equals kernels/gdn/conv.cu's output for that position.
__global__ __launch_bounds__(kChunkThreads) void chunk_conv_kernel(const float* x, const float* weight,
                                                                  float* history, float* y, int conv_dim, int n) {
  const int c = blockIdx.x * kChunkThreads + threadIdx.x;
  if (c >= conv_dim) return;
  float* h0 = history;
  float* h1 = history + conv_dim;
  float* h2 = history + 2 * conv_dim;
  float x0 = h0[c], x1 = h1[c], x2 = h2[c];
  const float* w = weight + std::size_t(c) * gdn::CONV_K;
  for (int p = 0; p < n; ++p) {
    const float xn = x[std::size_t(p) * conv_dim + c];
    const float acc = w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * xn;
    const float v = acc;
    y[std::size_t(p) * conv_dim + c] = v / (1.0f + __expf(-v));
    x0 = x1;
    x1 = x2;
    x2 = xn;
  }
  h0[c] = x0;
  h1[c] = x1;
  h2[c] = x2;
}

__global__ void chunk_gates_kernel(const float* a, const float* b, const float* dt_bias, const float* a_log,
                                   float* beta, float* g, int heads, int total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int h = i % heads;
  const float bv = b[i];
  beta[i] = 1.0f / (1.0f + __expf(-bv));
  const float x = a[i] + dt_bias[h];
  const float softplus = x > 20.0f ? x : __logf(1.0f + __expf(x));
  g[i] = -__expf(a_log[h]) * softplus;
}

__global__ void chunk_gather_kernel(const float* qkv, float* q, float* k, float* v, int key_heads, int key_dim,
                                    int value_heads, int value_dim, int rows, bool grouped) {
  const int kt = key_heads * key_dim;
  const int vt = value_heads * value_dim;
  const int per_row = 2 * kt + vt;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * per_row) return;
  const int t = i / per_row;
  const int j = i - t * per_row;
  const float* src = qkv + std::size_t(t) * per_row;
  if (j < kt) {
    const int kh = j / key_dim, d = j - kh * key_dim;
    q[std::size_t(t) * kt + j] = src[grouped ? kh * (2 * key_dim + vt / key_heads) + d : j];
  } else if (j < 2 * kt) {
    const int jj = j - kt;
    const int kh = jj / key_dim, d = jj - kh * key_dim;
    k[std::size_t(t) * kt + jj] =
        src[grouped ? kh * (2 * key_dim + vt / key_heads) + key_dim + d : j];
  } else {
    const int jj = j - 2 * kt;
    const int kh = jj / (vt / key_heads);
    const int d = jj - kh * (vt / key_heads);
    v[std::size_t(t) * vt + jj] =
        src[grouped ? kh * (2 * key_dim + vt / key_heads) + 2 * key_dim + d : j];
  }
}

__global__ __launch_bounds__(128) void chunk_gated_norm_kernel(float* x, const float* z, const float* weight,
                                                              int v_dim, float eps) {
  const int row = blockIdx.x;
  const int d = threadIdx.x;
  const int base = row * v_dim;
  __shared__ float warp_sums[128 / 32];
  __shared__ float inv;

  const float v = x[base + d];
  float sum = bd::warp_sum(v * v);
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < 128 / 32; ++w) total += warp_sums[w];
    inv = rsqrtf(total / float(v_dim) + eps);
  }
  __syncthreads();

  const float zv = z[base + d];
  x[base + d] = v * inv * weight[d] * (zv / (1.0f + __expf(-zv)));
}

// Per-head RMSNorm and partial rotary for `n` rows: the batch kernel with the position its row carries.
// With the multimodal arrays (pt/ph/pw, chunk-row indexed) each pair d turns with its MRoPE axis instead
// of the scalar pos0 + t; null arrays keep the text path bitwise identical.
__global__ __launch_bounds__(kernels::ATTN_HEAD_DIM) void chunk_rope_kernel(float* q, float* k, const float* q_weight,
                                                                  const float* k_weight, int pos0, float eps,
                                                                  const int* pt = nullptr, const int* ph = nullptr,
                                                                  const int* pw = nullptr) {
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const bool is_q = h < kernels::ATTN_HEADS;
  float* x = is_q ? q + (std::size_t(t) * kernels::ATTN_HEADS + h) * kernels::ATTN_HEAD_DIM
                  : k + (std::size_t(t) * kernels::ATTN_KV_HEADS + (h - kernels::ATTN_HEADS)) * kernels::ATTN_HEAD_DIM;
  const float* weight = is_q ? q_weight : k_weight;
  const int d = threadIdx.x;

  __shared__ float warp_sums[kernels::ATTN_HEAD_DIM / 32];
  __shared__ float inv;

  const float v = x[d];
  float sum = v * v;
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < kernels::ATTN_HEAD_DIM / 32; ++w) total += warp_sums[w];
    inv = rsqrtf(total / float(kernels::ATTN_HEAD_DIM) + eps);
  }
  __syncthreads();
  x[d] = v * inv * weight[d];
  __syncthreads();

  constexpr int kPairs = ROTARY_DIM / 2;
  if (d < kPairs) {
    const int pos_i = pt ? vision::qwen3vl::imrope_pos(d, pt[t], ph[t], pw[t]) : pos0 + t;
    const float angle = float(pos_i) * powf(ROPE_THETA, -2.0f * float(d) / float(ROTARY_DIM));
    const float c = cosf(angle), s = sinf(angle);
    const float x0 = x[d];
    const float x1 = x[d + kPairs];
    x[d] = x0 * c - x1 * s;
    x[d + kPairs] = x0 * s + x1 * c;
  }
}

// Megatron TP chunk helper: splits card d's local [q | gate] slice (q_heads heads) into a.q and a.gate at
// head_begin = d * q_heads inside [n, HEADS, HEAD_DIM] buffers.
__global__ void megatron_split_q_gate_rows_kernel(const float* __restrict__ qgate, float* __restrict__ q,
                                                  float* __restrict__ gate, int n, int q_heads, int head_begin) {
  const int per_row = q_heads * HEAD_DIM;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n * per_row) return;
  const int t = idx / per_row;
  const int rem = idx - t * per_row;
  const int h_local = rem / HEAD_DIM;
  const int d = rem - h_local * HEAD_DIM;
  const std::size_t src = std::size_t(t) * Q_PROJ_ROWS + std::size_t(head_begin + h_local) * 2 * HEAD_DIM + d;
  const std::size_t dst = (std::size_t(t) * HEADS + head_begin + h_local) * HEAD_DIM + d;
  q[dst] = qgate[src];
  gate[dst] = qgate[src + HEAD_DIM];
}

// Megatron TP chunk helper: RMSNorm + RoPE over card d's local `q_heads` Q heads (at head_begin) and
// `kv_heads` K heads (at kv_begin) inside [n, HEADS/KV_HEADS, HEAD_DIM] buffers.
__global__ __launch_bounds__(kernels::ATTN_HEAD_DIM) void megatron_rope_chunk_kernel(
    float* q, float* k, const float* q_weight, const float* k_weight, int pos0, float eps, int head_begin,
    int q_heads, int kv_begin, int kv_heads, const int* pt = nullptr, const int* ph = nullptr,
    const int* pw = nullptr) {
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const bool is_q = h < q_heads;
  float* x = is_q ? q + (std::size_t(t) * HEADS + head_begin + h) * HEAD_DIM
                  : k + (std::size_t(t) * KV_HEADS + kv_begin + (h - q_heads)) * HEAD_DIM;
  const float* weight = is_q ? q_weight : k_weight;
  const int d = threadIdx.x;
  __shared__ float warp_sums[HEAD_DIM / 32];
  __shared__ float inv;
  const float v = x[d];
  float sum = v * v;
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int w = 0; w < HEAD_DIM / 32; ++w) total += warp_sums[w];
    inv = rsqrtf(total / float(HEAD_DIM) + eps);
  }
  __syncthreads();
  x[d] = v * inv * weight[d];
  __syncthreads();
  constexpr int kPairs = ROTARY_DIM / 2;
  if (d < kPairs) {
    const int pos_i = pt ? vision::qwen3vl::imrope_pos(d, pt[t], ph[t], pw[t]) : pos0 + t;
    const float angle = float(pos_i) * powf(ROPE_THETA, -2.0f * float(d) / float(ROTARY_DIM));
    const float c = cosf(angle), s = sinf(angle);
    const float x0 = x[d];
    const float x1 = x[d + kPairs];
    x[d] = x0 * c - x1 * s;
    x[d + kPairs] = x0 * s + x1 * c;
  }
}

// Fused GDN in_proj_a + in_proj_b + gdn_gates for Megatron TP (16 V-heads per card).
__global__ __launch_bounds__(256) void meg_gdn_ab_gates_kernel(const __nv_bfloat16* __restrict__ wa,
                                                               const __nv_bfloat16* __restrict__ wb,
                                                               const float* __restrict__ h,
                                                               const float* __restrict__ dt_bias,
                                                               const float* __restrict__ a_log,
                                                               float* __restrict__ beta, float* __restrict__ g) {
  const int head = blockIdx.x;
  const int tid = threadIdx.x;
  const int base = tid * 8;
  const float4 x0 = *reinterpret_cast<const float4*>(h + base);
  const float4 x1 = *reinterpret_cast<const float4*>(h + base + 4);
  const uint4 a4 = *reinterpret_cast<const uint4*>(wa + std::size_t(head) * HIDDEN + base);
  const uint4 b4 = *reinterpret_cast<const uint4*>(wb + std::size_t(head) * HIDDEN + base);
  auto dot8 = [&](uint4 w) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
    return f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z +
           f3.y * x1.w;
  };
  float sa = bd::warp_sum(dot8(a4));
  float sb = bd::warp_sum(dot8(b4));
  __shared__ float wsa[8], wsb[8];
  if ((tid & 31) == 0) {
    wsa[tid >> 5] = sa;
    wsb[tid >> 5] = sb;
  }
  __syncthreads();
  if (tid == 0) {
    float ta = 0.0f, tb = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      ta += wsa[w];
      tb += wsb[w];
    }
    beta[head] = 1.0f / (1.0f + __expf(-tb));
    const float xv = ta + dt_bias[head];
    const float sp = xv > 20.0f ? xv : __logf(1.0f + __expf(xv));
    g[head] = -__expf(a_log[head]) * sp;
  }
}

// Batched fused GDN in_proj_a + in_proj_b + gdn_gates for Megatron TP (16 V-heads per card, n rows).
// Also writes raw `a_out` and `b_out` when non-null (for linear_record_ prefix replay).
__global__ __launch_bounds__(256) void meg_batch_ab_gates_kernel(
    const __nv_bfloat16* __restrict__ wa, const __nv_bfloat16* __restrict__ wb, const float* __restrict__ h,
    const float* __restrict__ dt_bias, const float* __restrict__ a_log, float* __restrict__ a_out,
    float* __restrict__ b_out, float* __restrict__ beta, float* __restrict__ g, int heads) {
  const int head = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int base = tid * 8;
  const float* ht = h + std::size_t(t) * HIDDEN;
  const float4 x0 = *reinterpret_cast<const float4*>(ht + base);
  const float4 x1 = *reinterpret_cast<const float4*>(ht + base + 4);
  const uint4 a4 = *reinterpret_cast<const uint4*>(wa + std::size_t(head) * HIDDEN + base);
  const uint4 b4 = *reinterpret_cast<const uint4*>(wb + std::size_t(head) * HIDDEN + base);
  auto dot8 = [&](uint4 w) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
    return f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w + f2.x * x1.x + f2.y * x1.y + f3.x * x1.z +
           f3.y * x1.w;
  };
  float sa = bd::warp_sum(dot8(a4));
  float sb = bd::warp_sum(dot8(b4));
  __shared__ float wsa[8], wsb[8];
  if ((tid & 31) == 0) {
    wsa[tid >> 5] = sa;
    wsb[tid >> 5] = sb;
  }
  __syncthreads();
  if (tid == 0) {
    float ta = 0.0f, tb = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      ta += wsa[w];
      tb += wsb[w];
    }
    const std::size_t at = std::size_t(t) * heads + head;
    if (a_out) a_out[at] = ta;
    if (b_out) b_out[at] = tb;
    beta[at] = 1.0f / (1.0f + __expf(-tb));
    const float xv = ta + dt_bias[head];
    const float sp = xv > 20.0f ? xv : __logf(1.0f + __expf(xv));
    g[at] = -__expf(a_log[head]) * sp;
  }
}

// Adds sigmoid(shared_gate_w . h2[t]) * shared[t] into moe[t] in place, one 256-thread block per row.
__global__ __launch_bounds__(256) void meg_batch_moe_add_shared_kernel(
    const __nv_bfloat16* __restrict__ gate_w, const float* __restrict__ h2, const float* __restrict__ shared,
    float* __restrict__ moe) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const float* xt = h2 + std::size_t(t) * HIDDEN;
  float acc = 0.0f;
  for (int i = tid; i < HIDDEN; i += 256) acc += __bfloat162float(gate_w[i]) * xt[i];
  acc = bd::warp_sum(acc);
  __shared__ float ws[8];
  __shared__ float g_val;
  if ((tid & 31) == 0) ws[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += ws[w];
    g_val = 1.0f / (1.0f + __expf(-total));
  }
  __syncthreads();
  const float gv = g_val;
  const float* sh = shared + std::size_t(t) * HIDDEN;
  float* dst = moe + std::size_t(t) * HIDDEN;
  for (int i = tid; i < HIDDEN; i += 256) dst[i] += gv * sh[i];
}

// Fused vectorized NVFP4 shared_gate + shared_up + SiLU*up + sigmoid gate scalar for Megatron TP (256 inter rows).
__global__ __launch_bounds__(128) void meg_shared_gate_up_kernel(
    const std::uint8_t* __restrict__ gw, const std::uint8_t* __restrict__ gs, float gs2,
    const std::uint8_t* __restrict__ uw, const std::uint8_t* __restrict__ us, float us2,
    const __nv_bfloat16* __restrict__ gate_w, const float* __restrict__ x, float* __restrict__ sh,
    float* __restrict__ gate_scalar_out) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, 128);
  (void)lut;
  const int lane = threadIdx.x & 31;
  if (blockIdx.x == 64) {
    float acc = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN; i += 128) acc += __bfloat162float(gate_w[i]) * x[i];
    acc = bd::warp_sum(acc);
    __shared__ float sp[4];
    if (lane == 0) sp[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
      const float tot = sp[0] + sp[1] + sp[2] + sp[3];
      gate_scalar_out[0] = 1.0f / (1.0f + __expf(-tot));
    }
    return;
  }
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const std::uint8_t* gwr = gw + std::size_t(row) * (HIDDEN / 2);
  const std::uint8_t* uwr = uw + std::size_t(row) * (HIDDEN / 2);
  const std::uint16_t* gsr = reinterpret_cast<const std::uint16_t*>(gs) + std::size_t(row) * (HIDDEN / 32);
  const std::uint16_t* usr = reinterpret_cast<const std::uint16_t*>(us) + std::size_t(row) * (HIDDEN / 32);
  float ag = 0.0f, au = 0.0f;
#pragma unroll
  for (int step = 0; step < HIDDEN / 256; ++step) {
    const int c = step * 256 + lane * 8;
    const float2* xp = reinterpret_cast<const float2*>(x + c);
    const std::uint32_t gc = *reinterpret_cast<const std::uint32_t*>(gwr + c / 2);
    const std::uint32_t uc = *reinterpret_cast<const std::uint32_t*>(uwr + c / 2);
    const float2 gsc = bd::e4m3x2_decode(gsr[c / 32]);
    const float2 usc = bd::e4m3x2_decode(usr[c / 32]);
    std::uint32_t gv[4], uv[4];
    bd::deq4w(gc, lut, gv);
    bd::deq4w(uc, lut, uv);
    float pg = 0.0f, pu = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 gvv = bd::halves(gv[i]);
      const float2 uvv = bd::halves(uv[i]);
      pg += gvv.x * xp[i].x + gvv.y * xp[i].y;
      pu += uvv.x * xp[i].x + uvv.y * xp[i].y;
    }
    ag += pg * ((c / 16) & 1 ? gsc.y : gsc.x);
    au += pu * ((c / 16) & 1 ? usc.y : usc.x);
  }
  ag = bd::warp_sum(ag) * gs2;
  au = bd::warp_sum(au) * us2;
  if (lane == 0) sh[row] = (ag / (1.0f + __expf(-ag))) * au;
}

// Fused vectorized NVFP4 shared_down (2048 x 256) * gate_scalar + add in-place into moe[2048].
__global__ __launch_bounds__(128) void meg_shared_down_add_kernel(
    const std::uint8_t* __restrict__ dw, const std::uint8_t* __restrict__ ds, float ds2,
    const float* __restrict__ sh, const float* __restrict__ gate_scalar, float* __restrict__ moe) {
  OBLINFER_BATCH_E2M1_TABLE(s_lut, 128);
  (void)lut;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int c = lane * 8;
  const std::uint8_t* dwr = dw + std::size_t(row) * (256 / 2);
  const std::uint16_t* dsr = reinterpret_cast<const std::uint16_t*>(ds) + std::size_t(row) * (256 / 32);
  const float2* hp = reinterpret_cast<const float2*>(sh + c);
  const std::uint32_t dc = *reinterpret_cast<const std::uint32_t*>(dwr + c / 2);
  const float2 dsc = bd::e4m3x2_decode(dsr[c / 32]);
  std::uint32_t dv[4];
  bd::deq4w(dc, lut, dv);
  float p = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 dvv = bd::halves(dv[i]);
    p += dvv.x * hp[i].x + dvv.y * hp[i].y;
  }
  const float acc = bd::warp_sum(p * ((c / 16) & 1 ? dsc.y : dsc.x)) * ds2;
  if (lane == 0) moe[row] += acc * gate_scalar[0];
}

// The unsloth layers 32+ ship the shared expert as FP8 E4M3 with one BF16 scale per output row. Same
// decomposition as the NVFP4 pair above: gate/up rows are split across spans (each span computes whole
// rows), down runs over this span's half of the intermediate and its row scale is the full replicated
// vector. `gs`/`us`/`ds` address the row-scale vectors, not block scales.
__global__ __launch_bounds__(128) void meg_shared_gate_up_fp8_kernel(
    const std::uint8_t* __restrict__ gw, const __nv_bfloat16* __restrict__ gs,
    const std::uint8_t* __restrict__ uw, const __nv_bfloat16* __restrict__ us,
    const __nv_bfloat16* __restrict__ gate_w, const float* __restrict__ x, float* __restrict__ sh,
    float* __restrict__ gate_scalar_out) {
  const int lane = threadIdx.x & 31;
  if (blockIdx.x == 64) {
    float acc = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN; i += 128) acc += __bfloat162float(gate_w[i]) * x[i];
    acc = bd::warp_sum(acc);
    __shared__ float sp[4];
    if (lane == 0) sp[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
      const float tot = sp[0] + sp[1] + sp[2] + sp[3];
      gate_scalar_out[0] = 1.0f / (1.0f + __expf(-tot));
    }
    return;
  }
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const std::uint8_t* gwr = gw + std::size_t(row) * HIDDEN;
  const std::uint8_t* uwr = uw + std::size_t(row) * HIDDEN;
  float ag = 0.0f, au = 0.0f;
#pragma unroll
  for (int step = 0; step < HIDDEN / 256; ++step) {
    const int c = step * 256 + lane * 8;
    const float2* xp = reinterpret_cast<const float2*>(x + c);
    const uint2 gword = *reinterpret_cast<const uint2*>(gwr + c);
    const uint2 uword = *reinterpret_cast<const uint2*>(uwr + c);
    const std::uint16_t gp[4] = {std::uint16_t(gword.x & 0xFFFFu), std::uint16_t(gword.x >> 16),
                                 std::uint16_t(gword.y & 0xFFFFu), std::uint16_t(gword.y >> 16)};
    const std::uint16_t up_[4] = {std::uint16_t(uword.x & 0xFFFFu), std::uint16_t(uword.x >> 16),
                                  std::uint16_t(uword.y & 0xFFFFu), std::uint16_t(uword.y >> 16)};
    float pg = 0.0f, pu = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 gvv = bd::e4m3x2_decode(gp[i]);
      const float2 uvv = bd::e4m3x2_decode(up_[i]);
      pg += gvv.x * xp[i].x + gvv.y * xp[i].y;
      pu += uvv.x * xp[i].x + uvv.y * xp[i].y;
    }
    ag += pg;
    au += pu;
  }
  ag = bd::warp_sum(ag) * __bfloat162float(gs[row]);
  au = bd::warp_sum(au) * __bfloat162float(us[row]);
  if (lane == 0) sh[row] = (ag / (1.0f + __expf(-ag))) * au;
}

__global__ __launch_bounds__(128) void meg_shared_down_add_fp8_kernel(
    const std::uint8_t* __restrict__ dw, const __nv_bfloat16* __restrict__ ds,
    const float* __restrict__ sh, const float* __restrict__ gate_scalar, float* __restrict__ moe) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int c = lane * 8;
  const uint2 word = *reinterpret_cast<const uint2*>(dw + std::size_t(row) * 256 + c);
  const std::uint16_t pairs[4] = {std::uint16_t(word.x & 0xFFFFu), std::uint16_t(word.x >> 16),
                                  std::uint16_t(word.y & 0xFFFFu), std::uint16_t(word.y >> 16)};
  const float2* hp = reinterpret_cast<const float2*>(sh + c);
  float p = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 d = bd::e4m3x2_decode(pairs[i]);
    p += d.x * hp[i].x + d.y * hp[i].y;
  }
  const float acc = bd::warp_sum(p) * __bfloat162float(ds[row]);
  if (lane == 0) moe[row] += acc * gate_scalar[0];
}

// The router over a chunk. The first version gave one warp one expert and one block eight experts over an
// eight-row tile; every warp in the block re-read the same eight activation rows, and every expert-group block
// re-read them again, so a layer moved ~512 MB of activation traffic (L2 bound at ~2.6 TB/s) for a 1 MB matrix:
// measured 8.05 ms a 256-row chunk. Now the tile is staged once in shared memory per block, each warp holds four
// experts and reuses one staged activation row across them, and a block covers 32 experts, so an activation row
// crosses L2 once per (row tile, 32-expert group): ~16 MB a layer against 512. The per-expert accumulation order
// is unchanged (lane stride 32, then the warp sum), so a token's logit is still the fp32 value the token path
// produces.
constexpr int kChunkRouterTile = 4;
constexpr int kChunkRouterExpertsPerWarp = 8;
constexpr int kChunkRouterExpertsPerBlock = 8 * kChunkRouterExpertsPerWarp;

__global__ __launch_bounds__(256) void chunk_router_logits_kernel(const __nv_bfloat16* w, const float* x,
                                                                 float* logits, int rows) {
  extern __shared__ float s_x[];  // [kChunkRouterTile, kStride], padded so the tile rows do not share a bank
  constexpr int kHidden = kernels::ROUTER_HIDDEN;
  constexpr int kStride = kHidden + 1;
  const int t0 = blockIdx.y * kChunkRouterTile;
  const int count = min(kChunkRouterTile, rows - t0);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int i = threadIdx.x; i < count * kHidden; i += 256) {
    s_x[(i >> 11) * kStride + (i & 2047)] = __ldg(x + std::size_t(t0) * kHidden + i);
  }
  __syncthreads();

  const int expert0 = blockIdx.x * kChunkRouterExpertsPerBlock + warp * kChunkRouterExpertsPerWarp;
  const __nv_bfloat16* row0 = w + std::size_t(expert0) * kHidden;
  float acc[kChunkRouterExpertsPerWarp][kChunkRouterTile];
#pragma unroll
  for (int e = 0; e < kChunkRouterExpertsPerWarp; ++e)
#pragma unroll
    for (int t = 0; t < kChunkRouterTile; ++t) acc[e][t] = 0.0f;
  // The tile width is compile time so the accumulators stay in registers; rows past `count` read staged-but-unused
  // shared memory and are not written out.
  for (int i = lane; i < kHidden; i += 32) {
    float xv[kChunkRouterTile];
#pragma unroll
    for (int t = 0; t < kChunkRouterTile; ++t) xv[t] = t < count ? s_x[t * kStride + i] : 0.0f;
#pragma unroll
    for (int e = 0; e < kChunkRouterExpertsPerWarp; ++e) {
      const float wi = __bfloat162float(__ldg(row0 + std::size_t(e) * kHidden + i));
#pragma unroll
      for (int t = 0; t < kChunkRouterTile; ++t) acc[e][t] += wi * xv[t];
    }
  }
#pragma unroll
  for (int e = 0; e < kChunkRouterExpertsPerWarp; ++e) {
    const int expert = expert0 + e;
    if (expert >= kernels::ROUTER_EXPERTS) break;
#pragma unroll
    for (int t = 0; t < kChunkRouterTile; ++t) {
      acc[e][t] = bd::warp_sum(acc[e][t]);
      if (lane == 0 && t < count) logits[std::size_t(t0 + t) * kernels::ROUTER_EXPERTS + expert] = acc[e][t];
    }
  }
}

inline void chunk_router_logits_launch(const __nv_bfloat16* w, const float* x, float* logits, int rows,
                                       cudaStream_t stream) {
  constexpr int kStride = kernels::ROUTER_HIDDEN + 1;
  constexpr int kSmem = kChunkRouterTile * kStride * int(sizeof(float));
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(chunk_router_logits_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    configured = true;
  }
  const dim3 grid((kernels::ROUTER_EXPERTS + kChunkRouterExpertsPerBlock - 1) / kChunkRouterExpertsPerBlock,
                  (rows + kChunkRouterTile - 1) / kChunkRouterTile);
  chunk_router_logits_kernel<<<grid, 256, kSmem, stream>>>(w, x, logits, rows);
}

// The rank sweep of kernels/moe/router.cu, one block per token: the same total order, the same weights.
__global__ __launch_bounds__(kernels::ROUTER_EXPERTS) void chunk_router_select_kernel(const float* logits, int* ids,
                                                                            float* weights) {
  const int t = blockIdx.x;
  __shared__ __align__(16) float s_key[kernels::ROUTER_EXPERTS];
  __shared__ float s_pick[kernels::ROUTER_TOP_K];
  const int e = threadIdx.x;
  const float v = logits[std::size_t(t) * kernels::ROUTER_EXPERTS + e];
  s_key[e] = v != v ? -INFINITY : v;
  __syncthreads();

  const float k = s_key[e];
  int rank = 0;
#pragma unroll 4
  for (int b = 0; b < kernels::ROUTER_EXPERTS; b += 4) {
    const float4 q4 = reinterpret_cast<const float4*>(s_key)[b >> 2];
    const auto beats = [&](float a, int ia) { return a > k || (a == k && ia < e); };
    rank += beats(q4.x, b + 0) + beats(q4.y, b + 1) + beats(q4.z, b + 2) + beats(q4.w, b + 3);
  }
  if (rank < kernels::ROUTER_TOP_K) {
    ids[std::size_t(t) * kernels::ROUTER_TOP_K + rank] = e;
    s_pick[rank] = v;
  }
  __syncthreads();

  if (e != 0) return;
  float m = -INFINITY;
  for (int r = 0; r < kernels::ROUTER_TOP_K; ++r) m = fmaxf(m, s_pick[r]);
  float sum = 0.0f;
  for (int r = 0; r < kernels::ROUTER_TOP_K; ++r) sum += expf(s_pick[r] - m);
  for (int r = 0; r < kernels::ROUTER_TOP_K; ++r) weights[std::size_t(t) * kernels::ROUTER_TOP_K + r] = expf(s_pick[r] - m) / sum;
}

// The unsloth NVFP4 export's FP8 dense weights carry a per-output-row BF16 scale. The prefill tile GEMM
// runs with the scalar 1.0 and this pass folds the row scale into the tile's output: one block per token
// row of the chunk, walking the matrix's rows. Exact against the exchange's partial sums the same way the
// batch GEMV's fold is: the factor distributes over the K-split fixup's sum.
__global__ __launch_bounds__(256) void chunk_row_scale_kernel(float* y, int ys, int rows,
                                                              const __nv_bfloat16* scales) {
  const int t = blockIdx.x;
  float* yt = y + std::size_t(t) * ys;
  for (int r = threadIdx.x; r < rows; r += blockDim.x) yt[r] *= __bfloat162float(scales[r]);
}

// The shared expert's scalar gate, one block per row.
__global__ __launch_bounds__(256) void chunk_scale_sigmoid_kernel(float* y, const __nv_bfloat16* w, const float* x,
                                                                 int width) {
  const int t = blockIdx.x;
  float* yt = y + std::size_t(t) * width;
  const float* xt = x + std::size_t(t) * width;
  __shared__ float warp_sums[8];
  __shared__ float gate;

  float acc = 0.0f;
  for (int i = threadIdx.x; i < width; i += blockDim.x) acc += __bfloat162float(w[i]) * xt[i];
  acc = bd::warp_sum(acc);
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (int k = 0; k < 8; ++k) total += warp_sums[k];
    gate = 1.0f / (1.0f + __expf(-total));
  }
  __syncthreads();
  for (int i = threadIdx.x; i < width; i += blockDim.x) yt[i] *= gate;
}

// Half-width transport for the FP4 expert hop: the activations the expert tile consumes are quantised to e2m1
// anyway, so rounding the wire to bf16 (8-bit mantissa) costs ~4e-3 relative against that form's 3e-1 bound.
__global__ void chunk_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    dst[i] = __float2bfloat16(src[i]);
  }
}

__global__ void chunk_from_bf16_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    dst[i] = __bfloat162float(src[i]);
  }
}

}  // namespace
enum : int { kTpSmall = 0, kTpMid = 1, kTpAttention = 2, kTpLinear = 3 };
constexpr int kTpWidths[4] = {2048, 4096, 9216, 12288};

Decoder::Decoder() = default;

Decoder::~Decoder() {
  // The step graphs before anything they reference: their child nodes clone the per-layer hop graphs, which go
  // with the rest of device 1 further down.
  if (layer_split_) {
    dev0_ = phys_[0];
    dev1_ = phys_[1];
    cudaSetDevice(dev0_);
    rebind_acts(0);
  } else {
    cudaSetDevice(dev0_);
  }
  // The tensor-parallel buffers: span 1's activations, both spans' staging blocks and per-expert scales.
  for (int d = 0; d < 2; ++d) {
    cudaSetDevice(d == 0 ? dev0_ : dev1_);
    if (d == 1 || tp_) {
      Acts& a = acts_[d];
      for (float* p : {a.x, a.h, a.h2, a.y, a.qkv, a.qkv2, a.z, a.a, a.b, a.beta, a.g, a.gout, a.q_lin, a.k_lin,
                       a.v_lin, a.qgate, a.k, a.v, a.attn, a.q_attn, a.gate_attn, a.moe, a.shared, a.sh, a.su}) {
        // Span 0 aliases the single-card members, which the loop below frees; `y` is the small staging block,
        // freed with the buckets.
        if (d == 1 && p && p != tp_stage_[1][kTpSmall]) cudaFree(p);
      }
      if (d == 1) {
        if (a.gdn_state) cudaFree(a.gdn_state);
        if (a.conv_state) cudaFree(a.conv_state);
        if (a.gdn_ckpt) cudaFree(a.gdn_ckpt);
        if (a.conv_ckpt) cudaFree(a.conv_ckpt);
        if (a.ids) cudaFree(a.ids);
        if (a.weights) cudaFree(a.weights);
        if (a.router_logits) cudaFree(a.router_logits);
        if (a.logits) cudaFree(a.logits);
        if (a.argmax) cudaFree(a.argmax);
        if (a.argmax_val) cudaFree(a.argmax_val);
      }
      if (a.scale2) cudaFree(a.scale2);
    }
    if (tp_kv_partial_[d]) {
      if (kv_partial_ == tp_kv_partial_[d]) kv_partial_ = nullptr;  // rebound member alias
      cudaFree(tp_kv_partial_[d]);
      tp_kv_partial_[d] = nullptr;
    }
    for (int b = 0; b < 4; ++b) {
      if (tp_stage_[d][b]) cudaFree(tp_stage_[d][b]);
      tp_stage_[d][b] = nullptr;
    }
    tp_exchange_free();  // the ring, the slot streams and their events, on their own devices
  }
  cudaSetDevice(dev0_);
  for (auto& [splits, graph] : graphs_) {
    (void)splits;
    decode_graph_free(&graph);
  }
  graphs_.clear();
  if (cap0_) cudaStreamDestroy(cap0_);
  if (token_dev_) cudaFree(token_dev_);
  if (pos_dev_) cudaFree(pos_dev_);
  for (float* p : {x_, h_, h2_, y_, qkv_, qkv2_, z_, a_, b_, beta_, g_, gout_, q_lin_, k_lin_, v_lin_, qgate_,
                   k_, v_, attn_, q_attn_, gate_attn_, moe_out_, shared_out_, shared_h_, shared_up_, logits_, gdn_state_,
                   conv_state_}) {
    if (p) cudaFree(p);
  }
  // A banded step leaves work on the peer stream; the bands and the staging it writes into go next.
  if (s1_ && dev1_ != dev0_) {
    cudaSetDevice(dev1_);
    cudaStreamSynchronize(s1_);
    cudaSetDevice(dev0_);
  }
  for (auto& bands : kv_bands_) {
    kv_bands_free(&bands);
  }
  kv_band_exchange_free(&kv_exchange_);
  if (ids_dev_) cudaFree(ids_dev_);
  if (weights_dev_) cudaFree(weights_dev_);
  for (int d = 0; d < 2; ++d) {
    cudaSetDevice(d == 0 ? dev0_ : dev1_);
    for (float* p : {fscratch_gate_[d], fscratch_up_[d], fscratch_down_[d]}) {
      if (p) cudaFree(p);
    }
    if (fused_[d].device) cudaFree(fused_[d].device);
  }
  for (int d = 0; d < 2; ++d) {
    if (!layer_streams_[d]) continue;
    cudaSetDevice(phys_[d]);
    cudaStreamSynchronize(layer_streams_[d]);
  }
  for (int i = 0; i < 2; ++i) {
    if (layer_d2h_done_[i]) {
      cudaSetDevice(phys_[0]);
      cudaEventDestroy(layer_d2h_done_[i]);
      layer_d2h_done_[i] = nullptr;
    }
    if (layer_ids_done_[i]) {
      cudaSetDevice(phys_[0]);
      cudaEventDestroy(layer_ids_done_[i]);
      layer_ids_done_[i] = nullptr;
    }
    if (layer_h2d_done_[i]) {
      cudaSetDevice(phys_[1]);
      cudaEventDestroy(layer_h2d_done_[i]);
      layer_h2d_done_[i] = nullptr;
    }
    if (layer_stage_[i]) {
      cudaFreeHost(layer_stage_[i]);
      layer_stage_[i] = nullptr;
    }
    if (layer_ids_[i]) {
      cudaFreeHost(layer_ids_[i]);
      layer_ids_[i] = nullptr;
    }
  }
  for (int d = 0; d < 2; ++d) {
    if (!layer_streams_[d]) continue;
    cudaSetDevice(phys_[d]);
    cudaStreamDestroy(layer_streams_[d]);
    layer_streams_[d] = nullptr;
  }
  // Layer mode collapses the role pair; the peer exchange objects exist whenever init saw two cards.
  if (dev1_ != dev0_ || layer_split_) {
    if (pinned_) cudaFreeHost(pinned_);
    // Events are context objects: ev_x_/ev_y_free_ were created on card 0's, the other pair on card 1's.
    const int card0 = layer_split_ ? phys_[0] : dev0_;
    const int card1 = layer_split_ ? phys_[1] : dev1_;
    cudaSetDevice(card0);
    for (int i = 0; i < 2; ++i) {
      if (ev_x_[i]) cudaEventDestroy(ev_x_[i]);
      if (ev_y_free_[i]) cudaEventDestroy(ev_y_free_[i]);
    }
    cudaSetDevice(card1);
    for (int i = 0; i < 2; ++i) {
      if (ev_x_free_[i]) cudaEventDestroy(ev_x_free_[i]);
      if (ev_y_[i]) cudaEventDestroy(ev_y_[i]);
    }
    if (s1_) {
      if (layer_split_) cudaSetDevice(phys_[1]);
      cudaStreamDestroy(s1_);
    }
    cudaSetDevice(card0);
  }
  if (peer_ids_) cudaFree(peer_ids_);
  if (peer_weights_) cudaFree(peer_weights_);
  cudaSetDevice(dev0_);
  // The verify-width path: its activations, then the per-card MoE scratch, the pinned exchange and its events.
  // Each event is created on the device whose stream records it, so each is destroyed in the same context.
  for (float* p : {ba_.x, ba_.h, ba_.h2, ba_.y, ba_.moe, ba_.shared, ba_.sh, ba_.su, ba_.qkv, ba_.qkv2, ba_.z, ba_.a,
                   ba_.b, ba_.beta, ba_.g, ba_.gout, ba_.q_lin, ba_.k_lin, ba_.v_lin, ba_.qgate, ba_.q, ba_.gate,
                   ba_.attn, ba_.k, ba_.v, ba_.logits, ba_.router_logits, ba_.weights, gdn_ckpt_, conv_ckpt_}) {
    if (p) cudaFree(p);
  }
  for (int d = 0; d < 2; ++d) {
    if (!lin_rec_qkv_[d] && !lin_rec_a_[d] && !lin_rec_b_[d] && !gdn_anchor_[d]) continue;
    cudaSetDevice(d == 0 ? dev0_ : dev1_);
    for (float* p : {lin_rec_qkv_[d], lin_rec_a_[d], lin_rec_b_[d], gdn_anchor_[d], conv_anchor_[d]}) {
      if (p) cudaFree(p);
    }
  }
  cudaSetDevice(dev0_);
  if (ba_.partial) cudaFree(ba_.partial);
  for (int* p : {ba_.ids, ba_.argmax, ba_.dev_ids}) {
    if (p) cudaFree(p);
  }
  if (ba_.band_states) cudaFree(ba_.band_states);  // dev0 is current here; the loop below switches
  for (int d = 0; d < 2; ++d) {
    cudaSetDevice(d == 0 ? dev0_ : dev1_);
    for (float* p : {batch_[d].gate, batch_[d].up, batch_[d].down, batch_[d].peer_weights}) {
      if (p) cudaFree(p);
    }
    for (int* p : {batch_[d].unique_ids, batch_[d].unique_count, batch_[d].pair_unique, batch_[d].pair_of,
                   batch_[d].rows, batch_[d].peer_ids}) {
      if (p) cudaFree(p);
    }
    for (void* p : {static_cast<void*>(batch_[d].layers), batch_[d].peer_x, batch_[d].peer_y}) {
      if (p) cudaFree(p);
    }
    for (int i = 0; i < 2; ++i) {
      cudaEvent_t& own_x = d == 0 ? bev_x_[i] : bev_x_free_[i];
      cudaEvent_t& own_y = d == 0 ? bev_y_free_[i] : bev_y_[i];
      if (own_x) {
        cudaEventDestroy(own_x);
        own_x = nullptr;
      }
      if (own_y) {
        cudaEventDestroy(own_y);
        own_y = nullptr;
      }
    }
  }
  check(cudaSetDevice(dev1_), "batch band device 1");
  for (float* p : {band1_.q, band1_.k, band1_.v, band1_.out}) {
    if (p) cudaFree(p);
  }
  if (band1_.partial) cudaFree(band1_.partial);
  if (band1_.band_states) cudaFree(band1_.band_states);
  if (band1_.q_consumed) cudaEventDestroy(band1_.q_consumed);
  if (band1_.states_ready) cudaEventDestroy(band1_.states_ready);
  check(cudaSetDevice(dev0_), "batch band device 0");
  if (band1_.q_ready) cudaEventDestroy(band1_.q_ready);
  if (band1_.states_consumed) cudaEventDestroy(band1_.states_consumed);
  if (band1_.pinned) cudaFreeHost(band1_.pinned);
  if (bpinned_) cudaFreeHost(bpinned_);
  cudaSetDevice(dev0_);
  // The verify block's per-span state, on the card each block was allocated on.
  if (tp_batch_ready_) {
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(d == 0 ? dev0_ : dev1_);
      TpBatchActs& t = tb_[d];
      for (float* p : {t.x, t.h, t.h2, t.y, t.qkv, t.qkv2, t.z, t.a, t.b, t.beta, t.g, t.gout, t.q_lin, t.k_lin,
                       t.v_lin, t.qgate, t.q, t.gate, t.attn, t.k, t.v, t.moe, t.shared, t.router_logits,
                       t.weights, tp_bstage_[d][0], tp_bstage_[d][1]}) {
        if (p) cudaFree(p);
      }
      for (int* p : {t.ids, t.dev_ids}) {
        if (p) cudaFree(p);
      }
      if (t.partial) cudaFree(t.partial);
    }
    cudaSetDevice(dev0_);
    if (tp_batch_logits_) cudaFree(tp_batch_logits_);
    if (tp_batch_argmax_) cudaFree(tp_batch_argmax_);
    for (int d = 0; d < 2; ++d) {
      if (!meg_head_part_val_[d] && !meg_head_tok_[d]) continue;
      cudaSetDevice(d == 0 ? dev0_ : dev1_);
      if (meg_head_part_val_[d]) cudaFree(meg_head_part_val_[d]);
      if (meg_head_part_idx_[d]) cudaFree(meg_head_part_idx_[d]);
      if (meg_head_tok_[d]) cudaFree(meg_head_tok_[d]);
      if (meg_head_val_[d]) cudaFree(meg_head_val_[d]);
      if (meg_head_logits_[d]) cudaFree(meg_head_logits_[d]);
      meg_head_logits_[d] = nullptr;
      meg_head_part_val_[d] = nullptr;
      meg_head_part_idx_[d] = nullptr;
      meg_head_tok_[d] = nullptr;
      meg_head_val_[d] = nullptr;
    }
    cudaSetDevice(dev0_);
    for (auto& [key, pair] : meg_batch_graphs_) {
      (void)key;
      for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d == 0 ? dev0_ : dev1_);
        decode_graph_free(&pair[std::size_t(d)]);
      }
    }
    meg_batch_graphs_.clear();
    if (meg_batch_ids_pin_) {
      cudaFreeHost(meg_batch_ids_pin_);
      meg_batch_ids_pin_ = nullptr;
    }
    if (meg_batch_tok_pin_) {
      cudaFreeHost(meg_batch_tok_pin_);
      meg_batch_tok_pin_ = nullptr;
    }
    if (meg_batch_val_pin_) {
      cudaFreeHost(meg_batch_val_pin_);
      meg_batch_val_pin_ = nullptr;
    }
    cudaSetDevice(dev0_);
  }
  for (auto& [name, buffer] : f32_) {
    (void)name;
    if (!buffer) continue;
    // A per-span FP32 copy lives on the card it was made for.
    cudaSetDevice(name.ends_with("@1") && dev1_ != dev0_ ? dev1_ : dev0_);
    cudaFree(buffer);
  }
  cudaSetDevice(dev0_);
  if (router_logits_) cudaFree(router_logits_);
  if (kv_partial_) cudaFree(kv_partial_);
  if (kv_partial_home_ && kv_partial_home_ != kv_partial_) cudaFree(kv_partial_home_);
  if (argmax_dev_) cudaFree(argmax_dev_);
  if (argmax_val_dev_) cudaFree(argmax_val_dev_);
  if (chunk_head_1_) {
    cudaSetDevice(dev1_);
    cudaFree(chunk_head_1_);
    chunk_head_1_ = nullptr;
    cudaSetDevice(dev0_);
  }
  // Vision chunk scratch (decoder.h ChunkActs), allocated lazily with the first image-bearing prefill.
  for (int d = 0; d < 2; ++d) {
    cudaSetDevice(d == 0 ? dev0_ : dev1_);
    for (int* p : {ca_[d].pos_t, ca_[d].pos_h, ca_[d].pos_w}) {
      if (p) cudaFree(p);
    }
    if (ca_[d].vision_rows) cudaFree(ca_[d].vision_rows);
    ca_[d] = ChunkActs{};
  }
  for (int d = 0; d < 2; ++d) {
    if (!meg_experts_[d]) continue;
    cudaSetDevice(d == 0 ? dev0_ : dev1_);
    cudaFree(meg_experts_[d]);
    meg_experts_[d] = nullptr;
  }
  cudaSetDevice(dev0_);
  for (auto& [splits, pair] : meg_graphs_) {
    (void)splits;
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(d == 0 ? dev0_ : dev1_);
      decode_graph_free(&pair[std::size_t(d)]);
    }
  }
  meg_graphs_.clear();
  for (int d = 0; d < 2; ++d) {
    cudaSetDevice(d == 0 ? dev0_ : dev1_);
    if (meg_cap_[d]) {
      cudaStreamDestroy(meg_cap_[d]);
      meg_cap_[d] = nullptr;
    }
    if (meg_token_dev_[d]) {
      cudaFree(meg_token_dev_[d]);
      meg_token_dev_[d] = nullptr;
    }
    if (meg_pos_dev_[d]) {
      cudaFree(meg_pos_dev_[d]);
      meg_pos_dev_[d] = nullptr;
    }
  }
  cudaSetDevice(dev0_);
  if (dev1_ != dev0_) {
    cudaSetDevice(dev1_);
    // The hop graphs were captured with device 1 current.
    for (cudaGraph_t hop : hop_graphs_) {
      if (hop) cudaGraphDestroy(hop);
    }
    hop_graphs_.clear();
    for (float* p : {peer_x_, peer_h_, peer_up_, peer_out_}) {
      if (p) cudaFree(p);
    }
    cudaSetDevice(dev0_);
    if (pinned_in_) cudaFreeHost(pinned_in_);
    if (pinned_out_) cudaFreeHost(pinned_out_);
  }
  // The layer split's second activation set — the pair that swaps into ba_ at every card change — lives on
  // card 1; nothing else frees it.
  if (layer_split_ && ba_alt_ready_) {
    cudaSetDevice(phys_[1]);
    for (float* p : {ba_alt_.x, ba_alt_.h, ba_alt_.h2, ba_alt_.y, ba_alt_.moe, ba_alt_.shared, ba_alt_.sh,
                     ba_alt_.su, ba_alt_.qkv, ba_alt_.qkv2, ba_alt_.z, ba_alt_.a, ba_alt_.b, ba_alt_.beta,
                     ba_alt_.g, ba_alt_.gout, ba_alt_.q_lin, ba_alt_.k_lin, ba_alt_.v_lin, ba_alt_.qgate,
                     ba_alt_.q, ba_alt_.gate, ba_alt_.attn, ba_alt_.k, ba_alt_.v, ba_alt_.logits,
                     ba_alt_.router_logits, ba_alt_.weights}) {
      if (p) cudaFree(p);
    }
    for (int* p : {ba_alt_.ids, ba_alt_.argmax, ba_alt_.dev_ids}) {
      if (p) cudaFree(p);
    }
    if (ba_alt_.partial) cudaFree(ba_alt_.partial);
    if (ba_alt_.band_states) cudaFree(ba_alt_.band_states);
    if (ba_alt_.head_states) cudaFree(ba_alt_.head_states);
  }
  for (int d = 0; d < 2; ++d) {
    if (!chunk_kv_f16_[d][0] && !chunk_kv_f16_[d][1]) continue;
    cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_));
    if (chunk_kv_f16_[d][0]) cudaFree(chunk_kv_f16_[d][0]);
    if (chunk_kv_f16_[d][1]) cudaFree(chunk_kv_f16_[d][1]);
    chunk_kv_f16_[d][0] = chunk_kv_f16_[d][1] = nullptr;
  }
  cudaSetDevice(dev0_);
  // A teardown must not leave a sticky error for the next Decoder in the process.
  const cudaError_t dtor_sticky = cudaGetLastError();
  if (dtor_sticky != cudaSuccess) {
    std::fprintf(stderr, "[dtor] sticky: %s\n", cudaGetErrorString(dtor_sticky));
    std::fflush(stderr);
  }
}

void* Decoder::ptr(const std::string& name) const {
  const auto it = placed_.find(name);
  if (it == placed_.end()) throw std::runtime_error("tensor not placed: " + name);
  const PlacedTensor& p = *it->second;
  return static_cast<std::byte*>(arena_->spans[std::size_t(p.span)].device) + p.offset;
}

const void* Decoder::weight_on(int card, const std::string& name) const {
  if (card == 0 || !dense_mirror_) return ptr(name);
  const PlacedTensor* p = plane(name, card);
  return static_cast<const std::byte*>(span_base(card)) + p->offset;
}

// One span's plane of `name`. Under the expert-parallel layout a tensor lives on one span and the second entry
// is absent; under the tensor-parallel one every tensor has a plane on both.
const PlacedTensor* Decoder::plane(const std::string& name, int span) const {
  const auto it = planes_.find(name);
  if (it == planes_.end() || !it->second[std::size_t(span)]) {
    std::string detail;
    for (const TensorSlot& s : arena_->plan.model)
      if (s.source == name)
        detail = " model axis=" + std::to_string(int(s.split.axis)) +
                 " bytes=" + std::to_string(s.split.bytes[0]) + "/" + std::to_string(s.split.bytes[1]);
    for (const LayerPlan& lp : arena_->plan.layers)
      for (const TensorSlot& s : lp.dense)
        if (s.source == name)
          detail = " layer axis=" + std::to_string(int(s.split.axis)) +
                   " bytes=" + std::to_string(s.split.bytes[0]) + "/" + std::to_string(s.split.bytes[1]);
    for (const LayerPlan& lp : arena_->plan.layers)
      for (const TensorSlot& s : lp.experts.slots)
        if (s.source == name)
          detail = " expert layer " + std::to_string(lp.layer) + " axis=" + std::to_string(int(s.split.axis)) +
                   " bytes=" + std::to_string(s.split.bytes[0]) + "/" + std::to_string(s.split.bytes[1]);
    throw std::runtime_error("tensor not placed on span " + std::to_string(span) + ": " + name + detail);
  }
  return it->second[std::size_t(span)];
}

void* Decoder::span_base(int span) const {
  return arena_->spans[std::size_t(span_of_[span])].device;
}

// A host->device copy that the calling stream, and every stream launched after it, is guaranteed to see:
// enqueued on `st` so it is ordered against the work already queued there, then waited so the bytes are
// resident before the function returns and the caller moves on to another stream. `st` null means the legacy
// stream, where a synchronous copy is already ordered with every blocking stream of the device.
inline cudaError_t stream_write(void* dst, const void* src, std::size_t bytes, cudaStream_t st, bool wait) {
  const cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st);
  if (err != cudaSuccess || !wait) return err;  // inside a capture the node carries the order, no host wait
  return cudaStreamSynchronize(st);
}

// QWEN35MOE_F32PROOF=1: does the step's stream see the lazy FP32 weight view the way the next kernel will?
// The copy that fills the view rides the legacy stream, which orders nothing against this mode's private
// non-blocking streams, so a D2H sample enqueued on the step's own stream is a faithful witness of what the
// step reads next. One check per tensor, once per process.
static void f32_proof(const char* key, const float* device, const std::vector<float>& host, cudaStream_t st) {
  if (!std::getenv("QWEN35MOE_F32PROOF") || !st) return;  // never during a capture: it would stop the stream
  std::vector<float> seen(host.size());
  if (cudaMemcpyAsync(seen.data(), device, seen.size() * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) return;
  if (cudaStreamSynchronize(st) != cudaSuccess) return;
  std::size_t i = 0;
  while (i < seen.size() && seen[i] == host[i]) ++i;
  std::printf("[f32proof] %-52s %s", key, i < seen.size() ? "RACE" : "ok");
  if (i < seen.size()) std::printf(" at %zu/%zu host %.9g seen %.9g", i, seen.size(), host[i], seen[i]);
  std::printf("\n");
  std::fflush(stdout);
}

const float* Decoder::f32(const std::string& name, bool plus_one) {
  const std::string key = plus_one ? name + "#1" : name;
  const auto hit = f32_.find(key);
  if (hit != f32_.end()) return hit->second;
  const auto it = placed_.find(name);
  if (it == placed_.end()) throw std::runtime_error("tensor not placed: " + name);
  const PlacedTensor& p = *it->second;
  const std::size_t count = p.bytes / 2;
  std::vector<__nv_bfloat16> staging(count);
  check(cudaMemcpy(staging.data(), ptr(name), p.bytes, cudaMemcpyDeviceToHost), "bf16 read");
  std::vector<float> fp32(count);
  for (std::size_t i = 0; i < count; ++i) fp32[i] = __bfloat162float(staging[i]) + (plus_one ? 1.0f : 0.0f);
  float* device = static_cast<float*>(alloc(count * 4));
  // The view is filled on the stream that reads it and waited on: a synchronous copy rides the legacy stream,
  // which orders nothing against the private non-blocking streams the step runs on, so the stage that asked
  // for this tensor could read the fresh allocation (zeros) before the bytes landed.
  check(stream_write(device, fp32.data(), count * 4, s_, !cap_), "fp32 write");
  f32_proof(key.c_str(), device, fp32, s_);
  f32_[key] = device;
  return device;
}

// The same conversion for one span's plane of a replicated tensor: under tp both cards hold their own copy and
// each needs its own FP32 view on its own device.
const float* Decoder::f32_on(const std::string& name, bool plus_one, int span) {
  const std::string key = (plus_one ? name + "#1" : name) + "@" + std::to_string(span);
  const auto hit = f32_.find(key);
  if (hit != f32_.end()) return hit->second;
  const PlacedTensor* p = plane(name, span);
  const std::size_t count = p->bytes / 2;
  std::vector<__nv_bfloat16> staging(count);
  const void* src = static_cast<std::byte*>(span_base(span)) + p->offset;
  int current = dev0_;
  check(cudaGetDevice(&current), "f32 current device");
  check(cudaSetDevice(span == 0 ? dev0_ : dev1_), "f32 device");
  check(cudaMemcpy(staging.data(), src, p->bytes, cudaMemcpyDeviceToHost), "bf16 read");
  std::vector<float> fp32(count);
  for (std::size_t i = 0; i < count; ++i) fp32[i] = __bfloat162float(staging[i]) + (plus_one ? 1.0f : 0.0f);
  float* device = static_cast<float*>(alloc(count * 4));
  check(stream_write(device, fp32.data(), count * 4, span == 0 ? s_ : s1_, !cap_), "fp32 write");
  f32_proof(key.c_str(), device, fp32, span == 0 ? s_ : s1_);
  check(cudaSetDevice(current), "f32 restore device");
  f32_[key] = device;
  return device;
}

// The chunk path's FP32 view of a small tensor. Under the layer split a tensor has one plane, on its owner, and
// the owner is the running card when a chunk stage asks — `plane(name, 0)` there is the zero-byte plane of a
// span-1 tensor, so the shard-plane form cannot be used. f32() resolves the real plane and allocates the copy on
// the current device, which is what the step path does for the same tensors.
const float* Decoder::chunk_f32(const std::string& name, bool plus_one, int shard_card) {
  return layer_split_ ? f32(name, plus_one) : f32_on(name, plus_one, shard_card);
}

float Decoder::scalar(const std::string& name, float fallback) const {
  const auto it = scalars_.find(name);
  return it == scalars_.end() ? fallback : it->second;
}

const __nv_bfloat16* Decoder::row_scales_for(const std::string& base, int span, int rows) const {
  // The row-scaled form is a BF16 [rows, 1] vector: one entry per output row of the whole tensor, placed on
  // the same axis as its weight, so a span's plane holds exactly that plane's rows and the kernel's plane-
  // local row index addresses it from the plane's head. The 4-byte per-tensor scalar and the e4m3 block
  // scales of NVFP4 are other widths and stay unaddressed here.
  const auto it = planes_.find(base + ".weight_scale");
  if (it == planes_.end()) return nullptr;
  const auto pick = [&](int s) -> const PlacedTensor* {
    return s < int(it->second.size()) ? it->second[std::size_t(s)] : nullptr;
  };
  // A whole-plane tensor (the layer split's head, ep's dense-on-span-0) lives on exactly one span: when the
  // asked span holds no plane, the vector on the other span IS the whole row vector - take it. A genuinely
  // split tensor's per-span plane is rows/2 wide and fails the byte test below, so this fallback can never
  // hand a half vector to a caller that asked for the whole.
  const PlacedTensor* sp = pick(span);
  if (!sp || sp->bytes != std::uint64_t(rows) * 2) {
    const PlacedTensor* other = pick(1 - span);
    if (other && other->bytes == std::uint64_t(rows) * 2) {
      sp = other;
    } else if (!sp || sp->bytes != std::uint64_t(rows) * 2) {
      return nullptr;
    }
  }
  const int found = sp == pick(0) ? 0 : 1;
  // `found` is the PHYSICAL span holding the plane; `span_base` takes the role index, which the layer split
  // swaps mid-step, so the arena's own span is the only correct base for a physically-indexed plane.
  return static_cast<const __nv_bfloat16*>(
      static_cast<const void*>(static_cast<const std::byte*>(arena_->spans[std::size_t(found)].device) +
                               sp->offset));
}

bool Decoder::init(const TextArena& arena, int max_pos, std::string* error) {
  try {
    arena_ = &arena;
    // QWEN35MOE_LAYER_NOEXEC keeps the layer-mode arena but runs the shipped executor: the A/B that separates a
    // placement problem from an executor one.
    layer_split_ = arena.mode == PlacementMode::LayerParallel && std::getenv("QWEN35MOE_LAYER_NOEXEC") == nullptr;
    if (layer_split_) {
      // The byte-balanced contiguous point from the plan, not a fixed half: the unsloth export's fp8 tail
      // layers would otherwise land 2.2 GiB heavier on span 1 and the 262k cache would not fit the tight
      // card (the split point is what the placement's owner rule used, so the two cannot disagree). The
      // pipeline's end - the layer whose residual the head consumes - follows the plan's head_home.
      const int split = arena.plan.layer_split;
      for (int l = 0; l < LAYERS; ++l) layer_span_[l] = l < split ? 0 : 1;
      for (int l = LAYERS; l < LAYERS + MTP_LAYERS; ++l) layer_span_[l] = arena.plan.head_home;
    }
    max_pos_ = max_pos;
    dev0_ = arena.spans.empty() ? 0 : arena.spans[0].cuda_device;
    dev1_ = arena.spans.size() > 1 ? arena.spans[1].cuda_device : dev0_;
    check(cudaSetDevice(dev0_), "set device 0");
    // The split rule counts waves of blocks on card 0's multiprocessors.
    check(cudaDeviceGetAttribute(&sm_count_, cudaDevAttrMultiProcessorCount, dev0_), "sm count");
    // One entry per (name, span). The expert-parallel arena has one entry per name; the tensor-parallel one has
    // a plane on each span, and `placed_` keeps the first so every single-span lookup (scalars, the ep path)
    // keeps resolving to the tensor's own placement.
    // The unsloth NVFP4 export spells three artifacts differently (`weight_packed`, `weight_global_scale`,
    // `input_global_scale`); the decoder asks for the Nvidia spelling, so each plane is registered under both.
    auto canonical = [](std::string name) {
      auto swap = [&name](const std::string& from, const std::string& to) {
        if (name.size() > from.size() && name.compare(name.size() - from.size(), from.size(), from) == 0)
          name.replace(name.size() - from.size(), from.size(), to);
      };
      swap(".weight_packed", ".weight");
      swap(".weight_global_scale", ".weight_scale_2");
      swap(".input_global_scale", ".input_scale");
      return name;
    };
    for (const PlacedTensor& p : arena.placed) {
      planes_[p.name][std::size_t(p.span)] = &p;
      // Under the layer split a tensor has a real plane on its owner and a zero-byte one on the other span; every
      // single-span lookup means the real one, or a norm resolves to a null pointer.
      const auto hit = placed_.find(p.name);
      if (hit == placed_.end() || (hit->second->bytes == 0 && p.bytes != 0)) placed_[p.name] = &p;
      const std::string alias = canonical(p.name);
      if (alias != p.name) {
        planes_[alias][std::size_t(p.span)] = &p;
        const auto other = placed_.find(alias);
        if (other == placed_.end() || (other->second->bytes == 0 && p.bytes != 0)) placed_[alias] = &p;
      }
    }
    // The layer split is its own executor: each layer runs whole on one card, so the tensor-parallel step (every
    // stage on both cards) and its tables are not what it uses.
    tp_ = arena.mode != PlacementMode::ExpertParallel && arena.mode != PlacementMode::LayerParallel;
    tp_megatron_ = arena.mode == PlacementMode::TensorParallelMegatron;
    route_log_on_ = std::getenv("QWEN35MOE_ROUTE_LOG") != nullptr;
    // The balanced chunk needs a copy of every layer's dense slots on span 1; the uploader places them under
    // ep unless QWEN35MOE_DENSE_MIRROR=0, which is the A/B against the one-card chunk. The row split is an ep
    // layout feature: under the layer split span 1's arena holds the *other* layers' slots, so a mirrored dense
    // plane does not exist there and the chunk runs one shard per layer on the owner card instead.
    dense_mirror_ = arena.dense_mirrored && dev1_ != dev0_ && !layer_split_;
    if (const char* ratio = std::getenv("QWEN35MOE_CHUNK_SPLIT")) {
      chunk_split_ratio_ = float(std::atof(ratio));
      if (!(chunk_split_ratio_ > 0.0f && chunk_split_ratio_ < 1.0f)) {
        throw std::runtime_error(std::string("QWEN35MOE_CHUNK_SPLIT must be in (0, 1), got ") + ratio);
      }
    }

    // Every 4-byte F32 tensor ending in a scale name is a per-tensor scalar. The unsloth spellings register
    // under their canonical key too: `weight_global_scale` must resolve as `weight_scale_2`, or every NVFP4
    // expert silently runs with scale 1.0 (the garbage first-token boot of 2026-12-07). And unsloth stores
    // that global scale INVERTED — it is the quantization multiplier (448*6/amax), where the engine's
    // `weight_scale_2` is the dequantization multiplier (amax/(448*6)) — so it is reciprocated at
    // registration. Measured: unsloth expert scale2 reads as 3.1e+04 where the dequant value is 3.2e-05.
    for (const PlacedTensor& p : arena.placed) {
      if (p.bytes != 4) continue;
      // A mirrored dense tensor has one entry per span; the value is the same and the copy below resolves the
      // name to its first placement, so one entry per name is read.
      if (placed_.at(p.name) != &p) continue;
      const bool inverted = p.name.ends_with(".weight_global_scale");
      const std::string scalar_key = canonical(p.name);
      if (scalar_key.ends_with(".weight_scale") || scalar_key.ends_with(".weight_scale_2") ||
          scalar_key.ends_with(".input_scale")) {
        float value = 0.0f;
        check(cudaSetDevice(arena.spans[std::size_t(p.span)].cuda_device), "scale device");
        check(cudaMemcpy(&value, ptr(p.name), 4, cudaMemcpyDeviceToHost), "scale read");
        if (inverted && value != 0.0f) value = 1.0f / value;
        scalars_[scalar_key] = value;
      }
    }
    check(cudaSetDevice(dev0_), "set device 0");

    // The head's format decides the argmax structure: the nvidia export ships lm_head as NVFP4 (packed
    // weights, block scales), the unsloth export as FP8 E4M3 with per-output-row BF16 scales. Byte count
    // separates them exactly - summed over placed entries, which is the whole tensor in every layout:
    // megatron vocab-splits the rows across spans, ep/layer hold one whole entry (on span 1 under the
    // layer split), and a plane lookup per span would throw on the layouts that do not mirror the head.
    // Same rule as generator.cpp's build_trunk_head.
    {
      std::uint64_t head_bytes = 0;
      for (const PlacedTensor& p : arena.placed)
        if (p.name == "lm_head.weight") head_bytes += p.bytes;
      head_fp8_ = head_bytes == std::uint64_t(VOCAB) * HIDDEN;
    }
    // The expert-parallel and layer layouts read the FP8 expert form through the same tables as NVFP4: the
    // fused/batch decode kernels and the grouped chunk tile branch on FusedExpertLayer::fp8 (set in the table
    // builder below from the plane's byte count). The unsloth export's layers 32+ run here exactly as the
    // tp-megatron layout runs them - one BF16 scale per output row, full planes on the owning card.

    x_ = static_cast<float*>(alloc(HIDDEN * 4));
    h_ = static_cast<float*>(alloc(HIDDEN * 4));
    h2_ = static_cast<float*>(alloc(HIDDEN * 4));
    y_ = static_cast<float*>(alloc(HIDDEN * 4));
    qkv_ = static_cast<float*>(alloc(LIN_CONV_DIM * 4));
    qkv2_ = static_cast<float*>(alloc(LIN_CONV_DIM * 4));
    z_ = static_cast<float*>(alloc(LIN_VALUE_DIM_TOT * 4));
    a_ = static_cast<float*>(alloc(LIN_VALUE_HEADS * 4));
    b_ = static_cast<float*>(alloc(LIN_VALUE_HEADS * 4));
    beta_ = static_cast<float*>(alloc(LIN_VALUE_HEADS * 4));
    g_ = static_cast<float*>(alloc(LIN_VALUE_HEADS * 4));
    gout_ = static_cast<float*>(alloc(LIN_VALUE_DIM_TOT * 4));
    q_lin_ = static_cast<float*>(alloc(LIN_KEY_DIM_TOT * 4));
    k_lin_ = static_cast<float*>(alloc(LIN_KEY_DIM_TOT * 4));
    v_lin_ = static_cast<float*>(alloc(LIN_VALUE_DIM_TOT * 4));
    grouped_qkv_ = std::getenv("QWEN35MOE_GROUPED_QKV") != nullptr;
    qgate_ = static_cast<float*>(alloc(Q_PROJ_ROWS * 4));
    k_ = static_cast<float*>(alloc(KV_DIM * 4));
    v_ = static_cast<float*>(alloc(KV_DIM * 4));
    attn_ = static_cast<float*>(alloc(Q_DIM * 4));
    q_attn_ = static_cast<float*>(alloc(Q_DIM * 4));
    gate_attn_ = static_cast<float*>(alloc(Q_DIM * 4));
    moe_out_ = static_cast<float*>(alloc(HIDDEN * 4));
    shared_out_ = static_cast<float*>(alloc(HIDDEN * 4));
    shared_h_ = static_cast<float*>(alloc(MOE_INTER * 4));
    shared_up_ = static_cast<float*>(alloc(MOE_INTER * 4));
    logits_ = static_cast<float*>(alloc(std::size_t(VOCAB) * 4));
    logits_host_.resize(VOCAB);

    // KV element formats, selected per cache like llama-server's -ctk/-ctv/-ctkd/-ctvd. q8_0 is a quarter of
    // BF16 and is what makes 262144 fit on two 16 GB cards; q4_0 is half of q8_0 again and stays available per
    // side, but it is not the trunk default (K8V8 loses nothing against what supra runs today).
    auto parse_kv = [](const char* name, attn::KvType fallback) {
      const char* v = std::getenv(name);
      if (!v) return fallback;
      if (std::string(v) == "q8_0") return attn::KvType::Q8_0;
      if (std::string(v) == "q4_0") return attn::KvType::Q4_0;
      if (std::string(v) == "bf16" || std::string(v) == "f16") return attn::KvType::Bf16;
      throw std::runtime_error(std::string(name) + " must be bf16, q8_0 or q4_0, got " + v);
    };
    const attn::KvType kv_default = tp_megatron_ ? attn::KvType::Q8_0 : attn::KvType::Bf16;
    kv_type_k_ = parse_kv("QWEN35MOE_CTK", kv_default);
    kv_type_v_ = parse_kv("QWEN35MOE_CT_V", kv_default);
    // The drafter's own cache is the -ctkd/-ctvd of the speculation plan. It only has to propose tokens, so a
    // coarse cache costs acceptance rather than correctness and K4V4 is its default. No drafter module exists
    // yet: the pair carries the setting and its default, and allocates nothing.
    kv_type_k_drafter_ = parse_kv("QWEN35MOE_CTKD", attn::KvType::Q4_0);
    kv_type_v_drafter_ = parse_kv("QWEN35MOE_CT_VD", attn::KvType::Q4_0);
    std::fprintf(stderr, "[qwen35moe] KV cache: trunk K=%s V=%s, drafter K=%s V=%s (drafter cache not built)\n",
                 kv_name(kv_type_k_), kv_name(kv_type_v_), kv_name(kv_type_k_drafter_),
                 kv_name(kv_type_v_drafter_));
    std::fflush(stderr);
    // Position bands: on by default, because the capacity gate below keeps them dormant under 98304 positions
    // and from there up they are a measured 9% (258048: 20.99 -> 19.28 ms/token). QWEN35MOE_KV_BANDS=0 pins the
    // single cache; with bands off the plan is one band covering the whole capacity on card 0, same allocation
    // and same launch as before.
    const char* bands_env = std::getenv("QWEN35MOE_KV_BANDS");
    kv_bands_on_ = !bands_env || std::string(bands_env) != "0";
    if (const char* r = std::getenv("QWEN35MOE_KV_BAND_RATIO")) {
      kv_band_ratio_ = float(std::atof(r));
      if (!(kv_band_ratio_ > 0.0f)) throw std::runtime_error(std::string("QWEN35MOE_KV_BAND_RATIO must be > 0, got ") + r);
    } else if (dev1_ != dev0_) {
      // The cut follows the two cards' bandwidth ratio, which reproduced both measured boxes: 896/448 wanted 2.0,
      // and a matching pair wants 1.0 (measured at 258048: 79.7 tok/s at 2.0 against 86.5 at 1.0, +8%).
      const std::uint64_t bw0 = device_bandwidth(dev0_);
      const std::uint64_t bw1 = device_bandwidth(dev1_);
      if (bw0 > 0 && bw1 > 0) kv_band_ratio_ = std::clamp(float(bw0) / float(bw1), 1.0f, 3.0f);
    }
    if (kv_bands_on_ && dev1_ == dev0_) {
      std::fprintf(stderr, "[qwen35moe] KV bands idle: one device holds both bands\n");
      std::fflush(stderr);
      kv_bands_on_ = false;
    }
    // Measured break-even (supra, q8_0, gen 8, eager, ms/token): 65536 14.30 -> 14.85 loss, 98304 15.52 ->
    // 15.39 gain, 114688 16.29 -> 16.01, 131072 16.51 -> 16.22, 258048 20.99 -> 19.28. A banded step costs
    // roughly 0.5 ms/token of pinned staging whatever the depth and saves a share of the cache read that grows
    // with it, so the plan only splits from 98304 positions up. QWEN35MOE_KV_BAND_MIN_POS=0 forces the split at
    // any capacity, which is how the shallow parity and sanitizer runs exercise the banded path.
    kv_band_min_pos_ = 98304;
    if (const char* m = std::getenv("QWEN35MOE_KV_BAND_MIN_POS")) kv_band_min_pos_ = std::atoi(m);
    // Under tp the step's activations are replicated but the cache does not have to stay on one card. This model
    // has HEADS query heads over KV_HEADS KV heads, and ATTN_HEADS / ATTN_KV_HEADS = 8 of them group onto each,
    // so card d can own KV head d, the eight query heads that read it, and the whole position range. The
    // projections already allow it: q/k/v are input-axis planes whose one round leaves every card with the whole
    // row, and o_proj is an input-axis plane over the 4096-wide mixer output, so span d reads exactly the 2048
    // columns of one KV head's heads — the half that card also computes. Attention then runs on both cards,
    // unbanded over its own cache, and no gather is needed anywhere: the mixer's 4096-float broadcast goes away
    // rather than moving.
    if (tp_megatron_ && dev1_ != dev0_) kv_bands_on_ = true;
    if (tp_ && kv_bands_on_) {
      const std::string o_proj = layer_name(FULL_ATTENTION_INTERVAL - 1, "self_attn.o_proj.weight");
      const int per_card = HEADS / 2;  // 8 of 16 query heads, the group one KV head serves
      bool fits = !tp_output_ && KV_HEADS == 2 && HEADS == 2 * per_card;
      for (int d = 0; fits && d < 2; ++d) {
        const SpanLayout own = span_layout(plane(o_proj, d)->split, d);
        fits = own.axis == SplitAxis::Input && own.total == std::uint64_t(Q_DIM) &&
               own.begin == std::uint64_t(d) * std::uint64_t(per_card) * HEAD_DIM &&
               own.count == std::uint64_t(per_card) * HEAD_DIM;
      }
      tp_head_split_ = fits;
      if (!fits) {
        std::fprintf(stderr,
                     "[qwen35moe] KV bands idle: a tensor-parallel step keeps the cache on card 0 (o_proj's "
                     "plane is not one KV head's query heads, or the layout is output-axis)\n");
        std::fflush(stderr);
        kv_bands_on_ = false;
      }
    }
    const bool engage = kv_bands_on_ && (tp_head_split_ || max_pos >= kv_band_min_pos_);
    if (kv_bands_on_ && !engage) {
      std::fprintf(stderr, "[qwen35moe] QWEN35MOE_KV_BANDS=1 idle: capacity %d below the %d break-even\n", max_pos,
                   kv_band_min_pos_);
      std::fflush(stderr);
    }
    // One plan per full-attention layer. The decision is all-or-nothing: a mix of two-band and one-band
    // layers would leave the plain path pointing at a band 0 that does not cover the capacity. Under tp the
    // plan is forced to the KV-head split, which is what each card's own heads and own o_proj plane can read
    // without a staging round.
    auto plan_all = [&](bool split, std::string* why) -> bool {
      for (int i = 0; i < NUM_FULL_LAYERS; ++i) {
        if (!kv_bands_init(&kv_bands_[i], max_pos, dev0_, split ? dev1_ : dev0_, kv_type_k_, kv_type_v_, why,
                           kv_band_ratio_, 0, tp_head_split_ ? 1 : -1))
          return false;
        if (split && kv_bands_[i].count != 2) {
          *why = "layer " + std::to_string(i) + " collapsed to one band";
          return false;
        }
      }
      return true;
    };
    auto free_all_bands = [&]() {
      for (int i = 0; i < NUM_FULL_LAYERS; ++i) kv_bands_free(&kv_bands_[i]);
    };
    std::string band_error;
    if (layer_split_) {
      // One full-range cache per full-attention layer, on the card that owns the layer: nothing is shared across
      // the link, and a layer's mixer reads its own band 0 as the plain path does.
      // kv_bands_ is indexed by full-attention layer, the owner table by trunk layer: walk the trunk.
      int full = 0;
      for (int l = 0; l < LAYERS; ++l) {
        if (!is_full_layer(l)) continue;
        const int owner = layer_span_[l] == 0 ? dev0_ : dev1_;
        if (!kv_bands_init(&kv_bands_[full], max_pos, owner, owner, kv_type_k_, kv_type_v_, &band_error)) {
          if (error) *error = band_error;
          return false;
        }
        ++full;
      }
      kv_bands_on_ = false;
      tp_head_split_ = false;
      // The per-owner loop left the last owner (card 1) current. The member arenas below — kv_partial_,
      // gdn_state_, conv_state_ — belong to card 0 like every other dense stage, and a cudaMalloc here
      // without the restore lands them on card 1: no P2P, and the layer-0 conv faults on a d1 pointer.
      check(cudaSetDevice(dev0_), "layer bands restore");
    } else if (engage && plan_all(true, &band_error)) {
      kv_bands_on_ = true;
    } else {
      if (engage) {
        std::fprintf(stderr, "[qwen35moe] bands off: %s\n", band_error.c_str());
        std::fflush(stderr);
      }
      free_all_bands();
      band_error.clear();
      if (!plan_all(false, &band_error)) {
        if (error) *error = band_error;
        return false;
      }
      // One collapsed cache: the mixer falls back to card 0 with the whole cache, as does o_proj's staging.
      kv_bands_on_ = false;
      tp_head_split_ = false;
    }
    // Flash-decoding scratch: one SplitState per (query head, position split).
    argmax_val_dev_ = static_cast<float*>(alloc(4));
    kv_partial_ = static_cast<kernels::SplitState*>(
        alloc(std::size_t(HEADS) * kernels::kMaxSplits * sizeof(kernels::SplitState)));
    kv_partial_home_ = kv_partial_;
    gdn_state_ = static_cast<float*>(
        alloc(std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4));
    conv_state_ = static_cast<float*>(alloc(std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4));
    check(cudaMemset(gdn_state_, 0, std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4),
          "state zero");
    check(cudaMemset(conv_state_, 0, std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4), "conv zero");

    if (dev1_ != dev0_) {
      check(cudaSetDevice(dev1_), "set device 1");
      check(cudaStreamCreateWithFlags(&s1_, cudaStreamNonBlocking), "stream 1");
      if (!tp_) {
        for (int i = 0; i < 2; ++i) {
          check(cudaEventCreateWithFlags(&ev_x_free_[i], cudaEventDisableTiming), "event x free");
          check(cudaEventCreateWithFlags(&ev_y_[i], cudaEventDisableTiming), "event y");
        }
        peer_x_ = static_cast<float*>(alloc(HIDDEN * 4));
        peer_h_ = static_cast<float*>(alloc(MOE_INTER * 4));
        peer_up_ = static_cast<float*>(alloc(MOE_INTER * 4));
        peer_out_ = static_cast<float*>(alloc(HIDDEN * 4));
      }
      check(cudaSetDevice(dev0_), "set device 0");
      if (!tp_) {
        check(cudaHostAlloc(reinterpret_cast<void**>(&pinned_), 2 * sizeof(Exchange), cudaHostAllocDefault),
              "host alloc");
        for (int i = 0; i < 2; ++i) {
          check(cudaEventCreateWithFlags(&ev_x_[i], cudaEventDisableTiming), "event x");
          check(cudaEventCreateWithFlags(&ev_y_free_[i], cudaEventDisableTiming), "event y free");
        }
      }
    }

    router_logits_ = static_cast<float*>(alloc(attn::ROUTER_EXPERTS * 4));
    ids_dev_ = static_cast<int*>(alloc(attn::ROUTER_TOP_K * 4));
    weights_dev_ = static_cast<float*>(alloc(attn::ROUTER_TOP_K * 4));
    argmax_dev_ = static_cast<int*>(alloc(4));

    // Per-expert pointers, one row per expert per layer. The expert-parallel layout resolves them here; a
    // tensor-parallel arena holds half of every expert on each span, and build_tp_tables describes that instead.
    if (!tp_) {
      experts_.resize(LAYERS);
      for (int l = 0; l < LAYERS; ++l) {
        experts_[l].resize(EXPERTS);
        for (int e = 0; e < EXPERTS; ++e) {
          const std::string base = layer_name(l, "mlp.experts.") + std::to_string(e) + ".";
          auto fill = [&](ExpertRow::Args& args, const char* proj) {
            const std::string name = base + proj + "_proj";
            args.w = static_cast<const std::uint8_t*>(ptr(name + ".weight"));
            args.scales = static_cast<const std::uint8_t*>(ptr(name + ".weight_scale"));
            args.scale = scalar(name + ".weight_scale_2", 1.0f);
          };
          fill(experts_[l][e].gate, "gate");
          fill(experts_[l][e].up, "up");
          fill(experts_[l][e].down, "down");
          experts_[l][e].span = placed_.at(base + "gate_proj.weight")->span;
        }
      }
    }

    // Fused MoE tables, one per device: entry [l * EXPERTS + e]. A foreign expert carries stride 0 and the
    // kernel skips it, so both cards run the same router ids and each contributes its own experts.
    if (!tp_) {
    for (int d = 0; d < 2; ++d) {
      fused_[d].host.assign(std::size_t(LAYERS) * EXPERTS, kernels::FusedExpertLayer{});
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "set scratch device");
      fscratch_gate_[d] = static_cast<float*>(alloc(std::size_t(attn::ROUTER_TOP_K) * MOE_INTER * 4));
      fscratch_up_[d] = static_cast<float*>(alloc(std::size_t(attn::ROUTER_TOP_K) * MOE_INTER * 4));
      fscratch_down_[d] = static_cast<float*>(alloc(std::size_t(attn::ROUTER_TOP_K) * HIDDEN * 4));
    }
    check(cudaSetDevice(dev0_), "set device 0");
    // The layer split uploads each expert block with the span layout: slots padded to kPlaneAlign and the
    // per-span stride. The unsuffixed plan fields describe the expert-parallel arena instead, and mixing the
    // two reads the wrong bytes; `tp_` is false in layer mode, so this builder serves both.
    const bool span_experts = arena.mode == PlacementMode::LayerParallel;
    for (int l = 0; l < LAYERS; ++l) {
      const LayerPlan& lp = arena.plan.layers[std::size_t(l)];
      if (!lp.has_experts) throw std::runtime_error("layer " + std::to_string(l) + " has no expert block");
      int off[3][4] = {};
      int off_span[2][3][4] = {};
      for (const TensorSlot& slot : lp.experts.slots) {
        const int proj = slot.projection == Projection::GateProj ? 0 : slot.projection == Projection::UpProj ? 1 : 2;
        const int art = slot.artifact == Artifact::Weight          ? 0
                        : slot.artifact == Artifact::WeightScale   ? 1
                        : slot.artifact == Artifact::WeightScale2  ? 2
                                                                   : 3;
        off[proj][art] = int(slot.offset);
        for (int d = 0; d < 2; ++d) off_span[d][proj][art] = int(slot.span_offset[d]);
      }
      const int stride = int(lp.experts.stride);
      // The unsloth dialect: its FP8 layers' gate planes are MOE_INTER * HIDDEN e4m3 bytes, the NVFP4 packed
      // form exactly half. The flag rides on every table entry of the layer; the fused/batch decode kernels
      // and the chunk tile branch on it (the tp-megatron split kernels' fp8 arm, full planes here).
      const bool lfp8 = placed_.at(layer_name(l, "mlp.experts.0.gate_proj.weight"))->bytes ==
                        std::uint64_t(MOE_INTER) * HIDDEN;
      for (int e = 0; e < EXPERTS; ++e) {
        const std::string ebase = layer_name(l, "mlp.experts.") + std::to_string(e) + ".";
        const int span = placed_.at(ebase + "gate_proj.weight")->span;
        // weight_scale_2 is per expert, not per layer.
        const float gate2 = scalar(ebase + "gate_proj.weight_scale_2", 1.0f);
        const float up2 = scalar(ebase + "up_proj.weight_scale_2", 1.0f);
        const float down2 = scalar(ebase + "down_proj.weight_scale_2", 1.0f);
        for (int d = 0; d < 2; ++d) {
          kernels::FusedExpertLayer& f = fused_[d].host[std::size_t(l) * EXPERTS + e];
          f.fp8 = lfp8;
          if (span != d) {
            f.stride_bytes = 0;
            continue;
          }
          const int st = span_experts ? int(lp.experts.stride_span[d]) : stride;
          const int (*o)[4] = span_experts ? off_span[d] : off;
          f.stride_bytes = st;
          f.scale_stride_bytes = st;
          f.gate_weight_off = o[0][0];
          f.up_weight_off = o[1][0];
          f.down_weight_off = o[2][0];
          f.gate_scale_off = o[0][1];
          f.up_scale_off = o[1][1];
          f.down_scale_off = o[2][1];
          f.gate_scale2 = gate2;
          f.up_scale2 = up2;
          f.down_scale2 = down2;
          f.w_base = static_cast<const std::uint8_t*>(ptr(ebase + "gate_proj.weight")) -
                     std::size_t(e) * std::size_t(st) - std::size_t(o[0][0]);
          f.s_base = static_cast<const std::uint8_t*>(ptr(ebase + "gate_proj.weight_scale")) -
                     std::size_t(e) * std::size_t(st) - std::size_t(o[0][1]);
        }
      }
    }
    for (int d = 0; d < 2; ++d) {
      const std::size_t bytes = fused_[d].host.size() * sizeof(kernels::FusedExpertLayer);
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "set table device");
      fused_[d].device = static_cast<kernels::FusedExpertLayer*>(alloc(bytes));
      check(cudaMemcpy(fused_[d].device, fused_[d].host.data(), bytes, cudaMemcpyHostToDevice), "fused table");
    }
    check(cudaSetDevice(dev1_), "set device 1");
    peer_ids_ = static_cast<int*>(alloc(attn::ROUTER_TOP_K * 4));
    peer_weights_ = static_cast<float*>(alloc(attn::ROUTER_TOP_K * 4));
    check(cudaSetDevice(dev0_), "set device 0");
    }

    // The layer split runs the single-token step on either card, so both cards' activation sets must exist even
    // though the tensor-parallel step, which normally allocates them, is off.
    if (layer_split_) {
      alloc_span_acts(0);
      alloc_span_acts(1);
      // The flash-decoding split states are scratch behind one attention launch: each card that runs a layer
      // needs its own, or the launch reads a pointer from the other card.
      for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "layer split states");
        tp_kv_partial_[d] = static_cast<kernels::SplitState*>(
            alloc(std::size_t(HEADS) * kernels::kMaxSplits * sizeof(kernels::SplitState)));
      }
      check(cudaSetDevice(dev0_), "layer split states device");
    }
    if (tp_) {
      for (const char* unsupported : {"QWEN35MOE_SWAP_QG", "QWEN35MOE_FLAT_QG", "QWEN35MOE_DUMP"}) {
        if (std::getenv(unsupported)) {
          std::fprintf(stderr, "[qwen35moe] %s ignored: the tensor-parallel path builds its own layer\n",
                       unsupported);
          std::fflush(stderr);
        }
      }
      alloc_span_acts(0);
      alloc_span_acts(1);
      tp_output_ = arena.mode == PlacementMode::TensorParallelOutput;
      tp_experts_output_ = experts_on_output_axis(arena.mode);
      tp_nocoll_ = std::getenv("QWEN35MOE_TP_NOCOLL") != nullptr;
      const char* bw_env = std::getenv("QWEN35MOE_TP_BF16_WIRE");
      tp_bf16_wire_ = !(bw_env && std::string(bw_env) == "0");
      const char* g_env = std::getenv("QWEN35MOE_GRAPH");
      meg_use_graph_ = tp_megatron_ && !(g_env && std::string(g_env) == "0");
      build_tp_tables();
      std::fprintf(stderr, "[qwen35moe] tp: %s layout, ring %d floats a round, one stream per card\n",
                   tp_megatron_ ? "megatron (80 rounds)" : (tp_output_ ? "output-axis" : "input-axis"),
                   tp_ring_.cols());
      std::fflush(stderr);
      if (const char* probe = std::getenv("QWEN35MOE_TP_COLLTEST")) {
        tp_collective_probe(std::max(1, std::atoi(probe)));
      }
      // The head plan's flash columns, one block per card: each card's mixer writes only its own query heads
      // and the combine reads them head-relative, so a per-card buffer serves both cards' launches.
      if (tp_head_split_) {
        for (int d = 0; d < 2; ++d) {
          check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp mixer scratch");
          tp_kv_partial_[d] = static_cast<kernels::SplitState*>(
              alloc(std::size_t(HEADS) * kernels::kMaxSplits * sizeof(kernels::SplitState)));
        }
        check(cudaSetDevice(dev0_), "tp mixer scratch device");
      }
    }

    // The peer staging for a banded cache, last: kv_band_exchange_init leaves the host card current, and the
    // allocations above must stay on device 1. The tensor-parallel head plan runs each band on its own card
    // with its own query heads, so it needs no staging and allocates none.
    if (kv_bands_on_) {
      std::string exchange_error;
      if (!tp_head_split_ && !kv_band_exchange_init(&kv_exchange_, dev0_, dev1_, &exchange_error)) {
        if (error) *error = "kv_band_exchange_init: " + exchange_error;
        return false;
      }
      const KvBands& b = kv_bands_[0];
      const int top = splits_at(max_pos - 1);
      const int c1 = kv_band_columns(b, max_pos - 1, top);
      if (b.by_head) {
        std::fprintf(stderr,
                     "[qwen35moe] banded KV on: %d layers, KV-head split (no position boundary, no mirror): "
                     "%.0f MB per card, %d heads each, %d columns at the top of the cache\n",
                     NUM_FULL_LAYERS,
                     (kv_band_bytes(b.max_pos, kv_type_k_, 1) + kv_band_bytes(b.max_pos, kv_type_v_, 1)) *
                         NUM_FULL_LAYERS / 1e6,
                     HEADS / 2, top);
        std::fflush(stderr);
      } else {
        // Bytes one token reads per position in the cache's own formats (both sides, all full layers).
        const double per_pos =
            double(attn::kv_cache_bytes(kv_type_k_, 32) + attn::kv_cache_bytes(kv_type_v_, 32)) / 32.0 *
            NUM_FULL_LAYERS / 1e6;
        std::fprintf(stderr,
                     "[qwen35moe] banded KV on: %d layers, boundary at %d/%d positions (%.4f), mirror %d rows; "
                     "%.0f MB on card %d plus %.0f MB on card %d; at the top of the cache card 1 runs %d of %d "
                     "columns and %.0f MB per token, card 0 the rest\n",
                     NUM_FULL_LAYERS, b.cut, b.max_pos, double(b.cut) / double(b.max_pos), b.overlap,
                     (kv_band_bytes(b.bands[0].pos_end - b.bands[0].pos_begin, kv_type_k_) +
                      kv_band_bytes(b.bands[0].pos_end - b.bands[0].pos_begin, kv_type_v_)) * NUM_FULL_LAYERS /
                         1e6,
                     b.bands[0].device,
                     (kv_band_bytes(b.bands[1].pos_end - b.bands[1].pos_begin, kv_type_k_) +
                      kv_band_bytes(b.bands[1].pos_end - b.bands[1].pos_begin, kv_type_v_)) * NUM_FULL_LAYERS /
                         1e6,
                     b.bands[1].device, c1 >= 0 ? top - c1 : 0, top,
                     double(b.max_pos - b.cut) * per_pos);
        std::fflush(stderr);
      }
    }

    use_graph_ = std::getenv("QWEN35MOE_GRAPH") && std::string(std::getenv("QWEN35MOE_GRAPH")) == "1";
    // Nothing about the tensor-parallel step can be captured: every stage runs on both cards and each
    // collective switches the host thread's device inside the step, which a capture executes once at capture
    // time instead of holding (decode_graph.h, and the same refusal the two-card band plan gets below).
    if (use_graph_ && tp_) {
      std::fprintf(stderr, "[qwen35moe] QWEN35MOE_GRAPH=1 ignored: a tensor-parallel step runs eager\n");
      std::fflush(stderr);
      use_graph_ = false;
    }
    // A cross-card band launch switches the host thread's device inside the step, and a launch issued while the
    // step stream captures and another device is current is executed once at capture time instead of being
    // captured. The MoE hop reaches the graph as a child graph because it is position-free; the peer band's
    // store and split are not, and a child graph is frozen once the executable exists (decode_graph.h has the
    // measurements). So the step and the verify block stay eager while a plan splits.
    if (use_graph_ && kv_bands_on_) {
      std::fprintf(stderr,
                   "[qwen35moe] QWEN35MOE_GRAPH=1 ignored: a two-card band plan runs eager. QWEN35MOE_KV_BANDS=0 "
                   "captures a single cache if the capacity fits one card\n");
      std::fflush(stderr);
      use_graph_ = false;
    }
    // Split count: one wave of blocks per card, see splits_at. QWEN35MOE_ATTN_SPLITS_WAVE=0 restores the old
    // one-column-per-2048-positions rule (and QWEN35MOE_ATTN_SPLITS_DEPTH=0 is honoured as the same thing), for
    // an A/B against the rule.
    const char* wave_env = std::getenv("QWEN35MOE_ATTN_SPLITS_WAVE");
    const char* depth_env = std::getenv("QWEN35MOE_ATTN_SPLITS_DEPTH");
    attn_splits_wave_ = (!wave_env || std::string(wave_env) != "0") && (!depth_env || std::string(depth_env) != "0");
    // QWEN35MOE_ATTN_SPLITS=n pins the column count at every depth, which is how the rule below was measured.
    if (const char* pin = std::getenv("QWEN35MOE_ATTN_SPLITS")) {
      attn_splits_pin_ = std::atoi(pin);
      if (attn_splits_pin_ < 1 || attn_splits_pin_ > kernels::kMaxSplits) {
        throw std::runtime_error(std::string("QWEN35MOE_ATTN_SPLITS must be 1..") +
                                 std::to_string(kernels::kMaxSplits) + ", got " + pin);
      }
      std::fprintf(stderr, "[qwen35moe] attention splits pinned at %d columns\n", attn_splits_pin_);
      std::fflush(stderr);
    }
    // Capturing a step cannot coexist with these: SWAP_QG reassigns the query/gate buffers on every call, so a
    // fixed graph would not follow the layer loop, and the dump and debug paths read activations back to the
    // host inside the loop.
    for (const char* forbid : {"QWEN35MOE_SWAP_QG", "QWEN35MOE_DUMP", "QWEN35MOE_DEBUG", "QWEN35MOE_BATCH_DUMP"}) {
      if (use_graph_ && std::getenv(forbid)) {
        std::fprintf(stderr, "[qwen35moe] QWEN35MOE_GRAPH=1 ignored: %s is set\n", forbid);
        std::fflush(stderr);
        use_graph_ = false;
      }
    }
    // Init filled its buffers (activation sets, zeroed recurrence, expert tables) on the legacy stream while
    // the step paths run on the private non-blocking streams created above. Legacy orders nothing against
    // non-blocking, so hand each card's content over once, here: without it the first stage that reads a
    // table or a zeroed state on the peer's stream can see the fresh allocation instead of the bytes.
    check(cudaSetDevice(dev0_), "init handoff device 0");
    check(cudaDeviceSynchronize(), "init handoff card 0");
    if (dev1_ != dev0_) {
      check(cudaSetDevice(dev1_), "init handoff device 1");
      check(cudaDeviceSynchronize(), "init handoff card 1");
    }
    check(cudaSetDevice(dev0_), "init handoff restore");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

void Decoder::fp8_gemv(const std::string& base, const float* x, float* y, int rows, int cols) {
  quant::Fp8GemvArgs args;
  args.w = static_cast<const std::uint8_t*>(ptr(base + ".weight"));
  args.scale = scalar(base + ".weight_scale", 1.0f);
  args.row_scales = row_scales_for(base, 0, rows);
  args.x = x;
  args.y = y;
  args.rows = rows;
  args.cols = cols;
  check(quant::fp8_gemv(args, s_), "fp8 gemv");
}

void Decoder::nvfp4_gemv(const std::string& base, const float* x, float* y, int rows, int cols) {
  quant::Nvfp4GemvArgs args;
  args.w = static_cast<const std::uint8_t*>(ptr(base + ".weight"));
  args.scales = static_cast<const std::uint8_t*>(ptr(base + ".weight_scale"));
  args.scale = scalar(base + ".weight_scale_2", 1.0f);
  args.x = x;
  args.y = y;
  args.rows = rows;
  args.cols = cols;
  check(quant::nvfp4_gemv(args, s_), "nvfp4 gemv");
}

void Decoder::linear_layer(int l) {
  const std::string p = layer_name(l, "linear_attn.");
  const bool stage_dump = std::getenv("QWEN35MOE_HASH") && l == 21;
  auto stage_hash = [&](const char* what, const void* buf, int floats) {
    if (!stage_dump) return;
    std::vector<float> tmp(floats);
    check(cudaMemcpy(tmp.data(), buf, std::size_t(floats) * 4, cudaMemcpyDeviceToHost), "stage hash");
    std::uint64_t hv = 1469598103934665603ull;
    const unsigned char* b = reinterpret_cast<const unsigned char*>(tmp.data());
    for (std::size_t i = 0; i < tmp.size() * 4; ++i) {
      hv ^= b[i];
      hv *= 1099511628211ull;
    }
    std::printf("[stage] %s=%016llx\n", what, static_cast<unsigned long long>(hv));
    std::fflush(stdout);
  };
  stage_hash("h", h_, HIDDEN);
  fp8_gemv(p + "in_proj_qkv", h_, qkv_, LIN_CONV_DIM, HIDDEN);
  stage_hash("qkv", qkv_, LIN_CONV_DIM);
  stage_hash("view_conv1d", f32(p + "conv1d.weight"), LIN_CONV_DIM * CONV_K);
  if (std::getenv("QWEN35MOE_DUMP") && l == 0) {
    std::vector<float> q(LIN_CONV_DIM);
    check(cudaMemcpy(q.data(), qkv_, LIN_CONV_DIM * 4, cudaMemcpyDeviceToHost), "dump qkv");
    std::printf("in_proj_qkv:");
    for (int i = 0; i < 4; ++i) std::printf(" %.9g", q[std::size_t(i)]);
    std::printf("\n");
  }
  fp8_gemv(p + "in_proj_z", h_, z_, LIN_VALUE_DIM_TOT, HIDDEN);
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "in_proj_a.weight")), h_, a_, LIN_VALUE_HEADS,
                         HIDDEN, s_),
        "in_proj_a");
  check(dense::gemv_bf16(static_cast<const __nv_bfloat16*>(ptr(p + "in_proj_b.weight")), h_, b_, LIN_VALUE_HEADS,
                         HIDDEN, s_),
        "in_proj_b");

  // Conv state per linear layer, in checkpoint order (no active layer index compression).
  const int linear_slot = l * NUM_LINEAR_LAYERS / LAYERS;  // only used as a base below
  (void)linear_slot;
  int slot = 0;
  for (int i = 0; i < l; ++i) slot += is_full_layer(i) ? 0 : 1;
  float* conv_hist = conv_state_ + std::size_t(slot) * (CONV_K - 1) * LIN_CONV_DIM;
  gdn::ConvStepArgs conv;
  conv.x = qkv_;
  conv.weight = f32(p + "conv1d.weight");
  conv.history = conv_hist;
  conv.y = qkv2_;
  conv.conv_dim = LIN_CONV_DIM;
  if (std::getenv("QWEN35MOE_LAYERDBG") && l == 0) {
    int dev = -1;
    check(cudaGetDevice(&dev), "dbg");
    std::fprintf(stderr, "[dl0] dev=%d conv x=%p%s w=%p%s hist=%p%s y=%p%s\n", dev, static_cast<const void*>(conv.x),
                 pdev(conv.x).c_str(), static_cast<const void*>(conv.weight), pdev(conv.weight).c_str(),
                 static_cast<const void*>(conv.history), pdev(conv.history).c_str(), static_cast<const void*>(conv.y),
                 pdev(conv.y).c_str());
    std::fflush(stderr);
  }
  check(gdn::conv_silu_step(conv, s_), "conv");
  stage_hash("qkv2", qkv2_, LIN_CONV_DIM);
  stage_hash("hist", conv.history, (CONV_K - 1) * LIN_CONV_DIM);

  gdn::GdnGateArgs gates;
  gates.a = a_;
  gates.b = b_;
  gates.dt_bias = f32(p + "dt_bias");
  gates.a_log = f32(p + "A_log");
  gates.beta = beta_;
  gates.g = g_;
  gates.heads = LIN_VALUE_HEADS;
  check(gdn::gdn_gates(gates, s_), "gdn gates");

  const float* q_ptr = qkv2_;
  const float* k_ptr = qkv2_ + LIN_KEY_DIM_TOT;
  const float* v_ptr = qkv2_ + 2 * LIN_KEY_DIM_TOT;
  if (grouped_qkv_) {
    gdn::GatherQkvArgs g;
    g.qkv = qkv2_;
    g.q = q_lin_;
    g.k = k_lin_;
    g.v = v_lin_;
    g.key_heads = LIN_KEY_HEADS;
    g.key_dim = LIN_KEY_DIM;
    g.value_heads = LIN_VALUE_HEADS;
    g.value_dim = LIN_VALUE_DIM;
    check(gdn::gather_qkv_grouped(g, s_), "gather qkv");
    q_ptr = q_lin_;
    k_ptr = k_lin_;
    v_ptr = v_lin_;
  }

  gdn::GdnStepArgs step;
  step.q = q_ptr;
  step.k = k_ptr;
  step.v = v_ptr;
  step.beta = beta_;
  step.g = g_;
  step.state = gdn_state_ + std::size_t(slot) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM;
  step.out = gout_;
  step.v_heads = LIN_VALUE_HEADS;
  check(gdn::gdn_recurrent_step(step, s_), "gdn step");

  gdn::GatedNormArgs norm;
  norm.x = gout_;
  norm.z = z_;
  norm.weight = f32(p + "norm.weight");
  norm.v_heads = LIN_VALUE_HEADS;
  norm.v_dim = LIN_VALUE_DIM;
  norm.eps = EPS;
  check(gdn::gated_norm(norm, s_), "gdn norm");

  fp8_gemv(p + "out_proj", gout_, y_, HIDDEN, LIN_VALUE_DIM_TOT);
  stage_hash("gout", gout_, LIN_VALUE_DIM_TOT);
  stage_hash("y", y_, HIDDEN);
}

// A by-value kernel argument is frozen when the capture ends, so a launch whose argument carries the position
// has to be found in the graph and rewritten before every replay. Outside a capture this is the plain launch.
template <typename Args, typename Launch>
void Decoder::at(const Args& args, std::size_t pos_offset, Launch&& launch, bool is_rope) {
  if (!cap_) {
    launch();
    return;
  }
  cap_->begin(s_);
  launch();
  cap_->end(s_, &args, sizeof(args), pos_offset, nullptr, 0, is_rope);
}

template <typename Args, typename Launch>
void Decoder::at_multi(const Args& args, std::size_t pos_offset, const int* counts, int expected,
                       Launch&& launch, bool is_rope) {
  if (!cap_) {
    launch();
    return;
  }
  cap_->begin(s_);
  launch();
  cap_->end(s_, &args, sizeof(args), pos_offset, counts, expected, is_rope);
}

void Decoder::clear(void* p, std::size_t bytes) {
  // cudaMemset enqueues no node inside a capture and reports no error: the work would simply be missing.
  check(cudaMemsetAsync(p, 0, bytes, s_), "clear");
}

void Decoder::copy(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind) {
  check(cudaMemcpyAsync(dst, src, bytes, kind, s_), "copy");
}

void Decoder::read_back(void* dst, const void* src, std::size_t bytes) {
  // A synchronous cudaMemcpy orders the legacy stream only, so a replay on the capture stream needs the copy
  // enqueued there first.
  if (s_) {
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s_), "read back");
    check(cudaStreamSynchronize(s_), "read back sync");
  } else {
    check(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "read back");
  }
}

void Decoder::full_layer(int l, int pos) {
  const std::string p = layer_name(l, "self_attn.");
  const int slot = l / FULL_ATTENTION_INTERVAL;

  fp8_gemv(p + "q_proj", h_, qgate_, Q_PROJ_ROWS, HIDDEN);
  fp8_gemv(p + "k_proj", h_, k_, KV_DIM, HIDDEN);
  fp8_gemv(p + "v_proj", h_, v_, KV_DIM, HIDDEN);

  auto dump = [&](const char* file, const float* buffer, int count) {
    std::vector<float> host(count);
    check(cudaMemcpy(host.data(), buffer, count * 4, cudaMemcpyDeviceToHost), "dump");
    if (FILE* f = std::fopen(file, "wb")) {
      std::fwrite(host.data(), 4, count, f);
      std::fclose(f);
    }
  };
  const bool dump_here = std::getenv("QWEN35MOE_DUMP") && l == 3 && pos == std::atoi(std::getenv("QWEN35MOE_DUMP_POS") ? std::getenv("QWEN35MOE_DUMP_POS") : "0");
  if (dump_here) {
    dump("/tmp/qwen_attn_h.bin", h_, HIDDEN);
    dump("/tmp/qwen_attn_qgate.bin", qgate_, Q_PROJ_ROWS);
    dump("/tmp/qwen_attn_k.bin", k_, KV_DIM);
    dump("/tmp/qwen_attn_v.bin", v_, KV_DIM);
  }

  if (std::getenv("QWEN35MOE_SWAP_QG")) {
    // per head [gate | query] instead of [query | gate]
    attn::SplitQGateArgs split;
    split.qgate = qgate_;
    split.q = gate_attn_;  // swapped: second half is the query
    split.gate = q_attn_;  // first half is the gate
    split.heads = HEADS;
    split.head_dim = HEAD_DIM;
    check(attn::split_q_gate(split, s_), "split q gate");
    float* tmp = q_attn_;
    q_attn_ = gate_attn_;
    gate_attn_ = tmp;
  } else if (std::getenv("QWEN35MOE_FLAT_QG")) {
    // Exporter fused q and gate as two contiguous halves instead of per head.
    copy(q_attn_, qgate_, Q_DIM * 4, cudaMemcpyDeviceToDevice);
    copy(gate_attn_, qgate_ + Q_DIM, Q_DIM * 4, cudaMemcpyDeviceToDevice);
  } else {
    attn::SplitQGateArgs split;
    split.qgate = qgate_;
    split.q = q_attn_;
    split.gate = gate_attn_;
    split.heads = HEADS;
    split.head_dim = HEAD_DIM;
    check(attn::split_q_gate(split, s_), "split q gate");
  }

  attn::NormRopeArgs rope;
  rope.q = q_attn_;
  rope.k = k_;
  rope.q_weight = f32(p + "q_norm.weight", true);
  rope.k_weight = f32(p + "k_norm.weight", true);
  rope.pos = pos + rope_delta_;
  rope.eps = EPS;
  at(rope, offsetof(attn::NormRopeArgs, pos),
     [&] { check(attn::qk_norm_rope(rope, s_), "qk norm rope"); }, true);

  attn::DecodeAttnArgs dec;
  dec.q = q_attn_;
  dec.k_new = k_;
  dec.v_new = v_;
  const KvBands& bands = kv_bands_[slot];
  dec.k_cache = bands.bands[0].k;
  dec.v_cache = bands.bands[0].v;
  dec.kv_type_k = kv_type_k_;
  dec.kv_type_v = kv_type_v_;
  dec.impl = attn_step_mma_ ? attn::kAttnMma : attn::kAttnFfma;
  dec.out = attn_;
  dec.pos = pos;
  dec.max_pos = max_pos_;
  dec.partial = kv_partial_;
  // One split per 2048 positions keeps the SMs busy; the count is also the graph bucket.
  dec.splits = splits_at(pos);
  if (kv_bands_on_ && bands.count == 2) {
    // Both cards stream the positions they hold. A capture cannot hold this launch: it switches the host
    // thread's device, and the peer's store and split carry the position by value, so the child-graph splice the
    // MoE hop uses has nothing position-free to take. init() keeps the step eager while a plan splits.
    if (cap_) throw std::runtime_error("banded attention: a two-card band launch cannot be captured");
    std::string band_error;
    if (!decode_attention_bands(dec, bands, kv_partial_, dec.splits, s_, s1_, &band_error, &kv_exchange_)) {
      throw std::runtime_error("banded attention: " + band_error);
    }
  } else {
    at(dec, offsetof(attn::DecodeAttnArgs, pos), [&] { check(attn::decode_attention(dec, s_), "attention"); });
  }

  attn::OutputGateArgs gate;
  gate.x = attn_;
  gate.gate = gate_attn_;
  gate.count = Q_DIM;
  check(attn::output_gate(gate, s_), "output gate");
  if (dump_here) dump("/tmp/qwen_attn_out.bin", attn_, Q_DIM);

  fp8_gemv(p + "o_proj", attn_, y_, HIDDEN, Q_DIM);
  if (dump_here) dump("/tmp/qwen_attn_y.bin", y_, HIDDEN);
}

void Decoder::moe(int l) {
  const bool stage_dump = std::getenv("QWEN35MOE_HASH") && l == 21;
  auto stage_hash = [&](const char* what, const void* buf, std::size_t bytes) {
    if (!stage_dump) return;
    std::vector<unsigned char> tmp(bytes);
    check(cudaMemcpy(tmp.data(), buf, bytes, cudaMemcpyDeviceToHost), "moe stage hash");
    std::uint64_t hv = 1469598103934665603ull;
    for (unsigned char c : tmp) {
      hv ^= c;
      hv *= 1099511628211ull;
    }
    std::printf("[mstage] %s=%016llx\n", what, static_cast<unsigned long long>(hv));
    std::fflush(stdout);
  };
  attn::RouterArgs router;
  router.weight = static_cast<const __nv_bfloat16*>(ptr(layer_name(l, "mlp.gate.weight")));
  router.x = h2_;
  router.ids = ids_dev_;
  router.weights = weights_dev_;
  router.logits = router_logits_;
  check(cudaSetDevice(dev0_), "set device 0");
  check(attn::route(router, s_), "router");
  stage_hash("h2", h2_, HIDDEN * 4);
  stage_hash("gate_w", router.weight, std::size_t(attn::ROUTER_EXPERTS) * HIDDEN * 2);
  stage_hash("ids", ids_dev_, attn::ROUTER_TOP_K * 4);
  stage_hash("rweights", weights_dev_, attn::ROUTER_TOP_K * 4);
  stage_hash("rlogits", router_logits_, attn::ROUTER_EXPERTS * 4);
  log_route(l, last_pos_, 1, ids_dev_, router_logits_);

  exch_ = l & 1;
  Exchange* slot = pinned_ + exch_;
  const bool debug = std::getenv("QWEN35MOE_DEBUG") != nullptr;
  const bool hop = dev1_ != dev0_;

  if (hop) {
    // The routing reaches card 1 through this pinned slot. Eagerly the four events order it; in a captured step
    // the edges of the spliced child node do, and they also cover the slot reuse that ev_x_free_ and ev_y_free_
    // guard between the layer two steps back.
    if (!cap_ && l >= 2) check(cudaStreamWaitEvent(s_, ev_x_free_[exch_], 0), "x free");
    check(cudaMemcpyAsync(slot->x, h2_, HIDDEN * 4, cudaMemcpyDeviceToHost, s_), "x out");
    check(cudaMemcpyAsync(slot->ids, ids_dev_, sizeof(slot->ids), cudaMemcpyDeviceToHost, s_), "ids out");
    check(cudaMemcpyAsync(slot->weights, weights_dev_, sizeof(slot->weights), cudaMemcpyDeviceToHost, s_),
          "weights out");
    if (cap_) {
      cap_->splice(s_, hop_graph(l));  // device 1 stays unbound here: the hop is a node, not a launch
    } else {
      check(cudaEventRecord(ev_x_[exch_], s_), "x ready");
      check(cudaSetDevice(dev1_), "set device 1");
      check(cudaStreamWaitEvent(s1_, ev_x_[exch_], 0), "wait x");
      check(cudaMemcpyAsync(peer_x_, slot->x, HIDDEN * 4, cudaMemcpyHostToDevice, s1_), "x in");
      check(cudaMemcpyAsync(peer_ids_, slot->ids, sizeof(slot->ids), cudaMemcpyHostToDevice, s1_), "ids in");
      check(cudaMemcpyAsync(peer_weights_, slot->weights, sizeof(slot->weights), cudaMemcpyHostToDevice, s1_),
            "weights in");
      kernels::FusedMoeArgs a1;
      a1.layers = fused_[1].device + std::size_t(l) * EXPERTS;
      a1.x = peer_x_;
      a1.ids = peer_ids_;
      a1.weights = peer_weights_;
      a1.y = peer_out_;
      a1.scratch_gate = fscratch_gate_[1];
      a1.scratch_up = fscratch_up_[1];
      a1.scratch_down = fscratch_down_[1];
      check(kernels::fused_moe_apply(a1, s1_), "fused moe dev1");
      check(cudaEventRecord(ev_x_free_[exch_], s1_), "x consumed");
      if (l >= 2) check(cudaStreamWaitEvent(s1_, ev_y_free_[exch_], 0), "y free");
      check(cudaMemcpyAsync(slot->y, peer_out_, HIDDEN * 4, cudaMemcpyDeviceToHost, s1_), "y back");
      check(cudaEventRecord(ev_y_[exch_], s1_), "y ready");
      check(cudaSetDevice(dev0_), "set device 0");
    }
  } else {
    clear(y_, HIDDEN * 4);
  }

  kernels::FusedMoeArgs a0;
  // Under the layer split the running card is its owner's: the fused table and the scratch it reads must be
  // that card's (fused_[d].device is allocated on physical card d at init, with real entries for its span).
  const int fspan = layer_split_ ? active_span_ : 0;
  a0.layers = fused_[fspan].device + std::size_t(l) * EXPERTS;
  a0.x = h2_;
  a0.ids = ids_dev_;
  a0.weights = weights_dev_;
  a0.y = moe_out_;
  a0.scratch_gate = fscratch_gate_[fspan];
  a0.scratch_up = fscratch_up_[fspan];
  a0.scratch_down = fscratch_down_[fspan];
  check(kernels::fused_moe_apply(a0, s_), "fused moe dev0");

  if (hop) {
    // The join leaves the device-0 experts above running beside the hop, as the eager event pair does.
    if (cap_) cap_->join(s_);
    else check(cudaStreamWaitEvent(s_, ev_y_[exch_], 0), "wait y");
    check(cudaMemcpyAsync(y_, slot->y, HIDDEN * 4, cudaMemcpyHostToDevice, s_), "y in");
    check(attn::axpy(moe_out_, y_, 1.0f, HIDDEN, s_), "merge expert partials");
    if (!cap_) check(cudaEventRecord(ev_y_free_[exch_], s_), "y consumed");
  }

  if (debug && l == 0) {
    int ids[attn::ROUTER_TOP_K] = {};
    int peer[attn::ROUTER_TOP_K] = {};
    std::vector<float> dev0_out(HIDDEN), merged(HIDDEN);
    check(cudaMemcpyAsync(ids, ids_dev_, sizeof(ids), cudaMemcpyDeviceToHost, nullptr), "dbg ids");
    check(cudaMemcpyAsync(merged.data(), moe_out_, HIDDEN * 4, cudaMemcpyDeviceToHost, nullptr), "dbg merged");
    check(cudaStreamSynchronize(nullptr), "dbg sync");
    check(cudaSetDevice(dev1_), "dbg dev1");
    check(cudaMemcpy(peer, peer_ids_, sizeof(peer), cudaMemcpyDeviceToHost), "dbg peer ids");
    check(cudaSetDevice(dev0_), "dbg dev0");
    float amax0 = 0, amaxm = 0;
    for (float f : dev0_out) amax0 = std::max(amax0, std::fabs(f));
    for (float f : merged) amaxm = std::max(amaxm, std::fabs(f));
    std::printf("[moe dbg] id0=%d peer0=%d merged|max|=%.5g\n", ids[0], peer[0], amaxm);
    std::fflush(stdout);
  }
  // The shared expert ships in the same dialect as the routed ones: NVFP4 with block scales, or the unsloth
  // FP8 form (e4m3 planes, one BF16 scale per output row). The fp8 arm reuses the ep dense gemv helper, the
  // generic silu and the sigmoid gate - the same sequence shared_expert.cu's fallback runs for NVFP4.
  const std::string shb = layer_name(l, "mlp.shared_expert.");
  const bool sh_fp8 = placed_.at(shb + "gate_proj.weight")->bytes == std::uint64_t(SHARED_INTER) * HIDDEN;
  if (sh_fp8) {
    fp8_gemv(shb + "gate_proj", h2_, shared_h_, SHARED_INTER, HIDDEN);
    fp8_gemv(shb + "up_proj", h2_, shared_up_, SHARED_INTER, HIDDEN);
    check(kernels::silu_mul_batch(shared_h_, shared_up_, SHARED_INTER, s_), "shared fp8 silu");
    fp8_gemv(shb + "down_proj", shared_h_, shared_out_, HIDDEN, SHARED_INTER);
    check(attn::scale_sigmoid_dot(shared_out_,
                                  static_cast<const __nv_bfloat16*>(
                                      ptr(layer_name(l, "mlp.shared_expert_gate.weight"))),
                                  h2_, HIDDEN, s_),
          "shared fp8 gate");
  } else {
  attn::SharedExpertArgs shared;
  shared.gate = {static_cast<const std::uint8_t*>(ptr(layer_name(l, "mlp.shared_expert.gate_proj.weight"))),
                 static_cast<const std::uint8_t*>(ptr(layer_name(l, "mlp.shared_expert.gate_proj.weight_scale"))),
                 scalar(layer_name(l, "mlp.shared_expert.gate_proj.weight_scale_2"), 1.0f),
                 h2_, nullptr, SHARED_INTER, HIDDEN};
  shared.up = {static_cast<const std::uint8_t*>(ptr(layer_name(l, "mlp.shared_expert.up_proj.weight"))),
               static_cast<const std::uint8_t*>(ptr(layer_name(l, "mlp.shared_expert.up_proj.weight_scale"))),
               scalar(layer_name(l, "mlp.shared_expert.up_proj.weight_scale_2"), 1.0f),
               h2_, nullptr, SHARED_INTER, HIDDEN};
  shared.down = {static_cast<const std::uint8_t*>(ptr(layer_name(l, "mlp.shared_expert.down_proj.weight"))),
                 static_cast<const std::uint8_t*>(ptr(layer_name(l, "mlp.shared_expert.down_proj.weight_scale"))),
                 scalar(layer_name(l, "mlp.shared_expert.down_proj.weight_scale_2"), 1.0f),
                 nullptr, nullptr, HIDDEN, SHARED_INTER};
  shared.gate_weight = static_cast<const __nv_bfloat16*>(ptr(layer_name(l, "mlp.shared_expert_gate.weight")));
  shared.x = h2_;
  shared.y = shared_out_;
  shared.scratch_h = shared_h_;
  shared.scratch_up = shared_up_;
  check(attn::shared_expert(shared, s_), "shared expert");
  }
  stage_hash("moe_out", moe_out_, HIDDEN * 4);
  stage_hash("shared_out", shared_out_, HIDDEN * 4);
}

// --------------------------------------------------------------------------------- verify width (step_batch)
//
// The same 40 layers, one launch per stage for the whole block. Everything that was per position in the
// single-token path becomes per block: the norm, the routing, the cross-card hop (n rows through one pinned
// slot) and the attention (one cache pass for n queries). The GDN recurrence stays serial in position by
// construction, but it runs one launch for the block with the state held in registers.

// Point the single-token members at one card's activation set. The sets are the same shapes, allocated per card
// by alloc_span_acts; the layer split swaps which one the step writes.
void Decoder::rebind_acts(int span) {
  const Acts& a = acts_[span];
  x_ = a.x;
  h_ = a.h;
  h2_ = a.h2;
  y_ = a.y;
  qkv_ = a.qkv;
  qkv2_ = a.qkv2;
  z_ = a.z;
  a_ = a.a;
  b_ = a.b;
  beta_ = a.beta;
  g_ = a.g;
  gout_ = a.gout;
  q_lin_ = a.q_lin;
  k_lin_ = a.k_lin;
  v_lin_ = a.v_lin;
  qgate_ = a.qgate;
  k_ = a.k;
  v_ = a.v;
  attn_ = a.attn;
  q_attn_ = a.q_attn;
  gate_attn_ = a.gate_attn;
  moe_out_ = a.moe;
  shared_out_ = a.shared;
  shared_h_ = a.sh;
  shared_up_ = a.su;
  gdn_state_ = a.gdn_state;
  conv_state_ = a.conv_state;
  ids_dev_ = a.ids;
  weights_dev_ = a.weights;
  router_logits_ = a.router_logits;
  logits_ = a.logits;
  argmax_dev_ = a.argmax;
  if (tp_kv_partial_[span] != nullptr) kv_partial_ = tp_kv_partial_[span];
}

// Layer split: arm the per-span roles once. Physical devices and streams are captured here, because the
// member roles collapse (dev1_ = dev0_: one card owns each layer, the peer hop is off) and later callers
// like ensure_batch must still find both cards.
void Decoder::ensure_layer_roles() {
  if (layer_roles_ready_ || !layer_split_) return;
  layer_roles_ready_ = true;
  phys_[0] = dev0_;
  phys_[1] = dev1_;
  // Private non-blocking streams per physical card, used consistently: the legacy default stream aliases
  // per current-device, which silently mixes the two cards' work when the roles swap mid-step. All card-0
  // launches move here too (s_ below), so no path rides the legacy stream in layer mode.
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(phys_[d]), "layer stream device");
    check(cudaStreamCreateWithFlags(&layer_streams_[d], cudaStreamNonBlocking), "layer stream");
  }
  streams_[0] = layer_streams_[0];
  streams_[1] = layer_streams_[1];
  // Everything init filled — the per-span activation sets, the zeroed GDN/conv state, the expert tables — was
  // written on the legacy stream, which orders nothing against these non-blocking ones. One sync per card
  // hands that content over; without it the first step of a process can read a fresh allocation before its
  // bytes land (cudaDeviceSynchronize is per device, so both cards get their own).
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(phys_[d]), "layer streams sync device");
    check(cudaDeviceSynchronize(), "layer streams handoff");
  }
  check(cudaSetDevice(dev0_), "layer streams sync restore");
  if (active_span_ == 0 && s_ == nullptr) s_ = streams_[0];
  const char* pipe_env = std::getenv("QWEN35MOE_LAYER_PIPE");
  layer_pipe_ = !(pipe_env && std::string(pipe_env) == "0");
  for (int i = 0; i < 2; ++i) {
    if (layer_stage_[i] == nullptr) {
      check(cudaHostAlloc(&layer_stage_[i], std::size_t(kPrefillRows) * HIDDEN * 4, cudaHostAllocDefault),
            "layer stage");
    }
    if (layer_ids_[i] == nullptr) {
      check(cudaHostAlloc(&layer_ids_[i], std::size_t(kPrefillRows) * sizeof(int), cudaHostAllocDefault),
            "layer ids");
    }
    check(cudaSetDevice(phys_[0]), "layer event dev0");
    if (!layer_d2h_done_[i]) {
      check(cudaEventCreateWithFlags(&layer_d2h_done_[i], cudaEventDisableTiming), "layer d2h event");
    }
    if (!layer_ids_done_[i]) {
      check(cudaEventCreateWithFlags(&layer_ids_done_[i], cudaEventDisableTiming), "layer ids event");
    }
    check(cudaSetDevice(phys_[1]), "layer event dev1");
    if (!layer_h2d_done_[i]) {
      check(cudaEventCreateWithFlags(&layer_h2d_done_[i], cudaEventDisableTiming), "layer h2d event");
    }
  }
  check(cudaSetDevice(phys_[0]), "layer stream restore");
  // The hop stays off for every layer of this run: one card owns a layer outright.
  dev1_ = dev0_;
}

// The seed stage (embedding) belongs to span 0, which holds the embedding table. A step re-seeds the residual
// stream, so when the previous step's last layer left the roles on the other card nothing has to cross the
// link: move the roles and the binds back before the embedding launch. The batch pair follows the same
// invariant (ba_ belongs to active_span_), so it swaps together.
void Decoder::reseed_span0() {
  if (!layer_split_) return;
  ensure_layer_roles();
  if (active_span_ == 0) {
    s_ = streams_[0];  // step() resets s_ to the legacy stream every call; the private one is the role's
    check(cudaSetDevice(dev0_), "reseed device");
    return;
  }
  std::swap(ba_, ba_alt_);
  dev0_ = phys_[0];
  // Collapse the peer with the primary, as ensure_layer_roles did: one card owns each layer, so `hop` (which
  // every path tests as dev1_ != dev0_) must stay off for the whole run. Leaving dev1_ on the previous owner
  // turned the single-token and chunk MoE hops back on for span-0 layers, and the chunk's hop found a pinned
  // slot that the layer split never allocates.
  dev1_ = phys_[0];
  s_ = streams_[0];
  span_of_[0] = 0;
  span_of_[1] = 1;
  active_span_ = 0;
  check(cudaSetDevice(dev0_), "reseed device");
  rebind_acts(0);
}

// Layer split: run the layer on its owning card. The roles (primary, peer), the stream and the activation set all
// move together, and the residual stream crosses once, through pinned host memory, because these cards have no
// peer access. Every layer's experts live in its own arena, so the peer is off for the whole run.
void Decoder::activate_layer(int l, int rows, int residual) {
  if (!layer_split_) return;
  ensure_layer_roles();
  const int owner = layer_span_[l];
  if (owner == active_span_) {
    check(cudaSetDevice(phys_[owner]), "activate current owner");
    return;
  }
  const int prev = active_span_;
  const std::size_t bytes = std::size_t(rows) * HIDDEN * 4;
  // One stage serves all three paths, and the arithmetic says it is enough: the widest block any path hands
  // here is kPrefillRows (step_chunk_ingest refuses a chunk wider than that, and QWEN35MOE_PREFILL_CHUNK is
  // clamped to it), and the stage holds exactly kPrefillRows * HIDDEN * 4 bytes. So the chunk's 256-row handoff
  // needs no buffer of its own; past that width a dedicated bridge would be the next step, not a silent overrun.
  if (bytes > std::size_t(kPrefillRows) * HIDDEN * 4) {
    throw std::runtime_error("activate_layer: rows beyond the pinned stage");
  }
  // The residual stream of whichever path is running: the verify block's, the prefill chunk's per-card set, or
  // the single-token members. All three live on the card the previous layer ran on.
  const float* const src = residual == kBatchResidual   ? ba_.x
                          : residual == kChunkResidual ? ca_[prev].x
                                                       : acts_[prev].x;
  float* const dst = residual == kBatchResidual   ? ba_alt_.x
                    : residual == kChunkResidual ? ca_[owner].x
                                                 : acts_[owner].x;
  const bool async_pipe = layer_pipe_ && prev == 0 && owner == 1;
  const int slot = async_pipe ? (layer_stage_slot_++ & 1) : 0;
  check(cudaSetDevice(phys_[prev]), "handoff out");
  if (async_pipe && layer_h2d_pending_[slot]) {
    check(cudaStreamWaitEvent(streams_[prev], layer_h2d_done_[slot], 0), "handoff wait slot free");
  }
  check(cudaMemcpyAsync(layer_stage_[slot], src, bytes, cudaMemcpyDeviceToHost, streams_[prev]), "handoff out");
  if (async_pipe) {
    check(cudaEventRecord(layer_d2h_done_[slot], streams_[prev]), "handoff d2h event");
  } else {
    check(cudaStreamSynchronize(streams_[prev]), "handoff out sync");
  }

  dev0_ = phys_[owner];
  dev1_ = phys_[owner];
  s_ = streams_[owner];
  std::swap(ba_, ba_alt_);
  span_of_[0] = owner;
  span_of_[1] = 1 - owner;
  active_span_ = owner;

  check(cudaSetDevice(dev0_), "handoff in");
  if (async_pipe) {
    check(cudaStreamWaitEvent(s_, layer_d2h_done_[slot], 0), "handoff wait d2h");
  }
  check(cudaMemcpyAsync(dst, layer_stage_[slot], bytes, cudaMemcpyHostToDevice, s_), "handoff in");
  if (async_pipe) {
    check(cudaEventRecord(layer_h2d_done_[slot], s_), "handoff h2d event");
    layer_h2d_pending_[slot] = true;
  } else {
    check(cudaStreamSynchronize(s_), "handoff in sync");
  }
  rebind_acts(owner);  // both paths: the batch MoE and GDN read the per-card state buffers
}

void Decoder::ensure_batch() {
  if (batch_ready_) return;
  // In layer mode the roles may sit on the last step's far card; the batch set is filled on span 0 and
  // reached from there, and reseed also arms the physical pair.
  reseed_span0();
  const int n = kernels::BATCH_MAX;
  const std::size_t h4 = std::size_t(n) * HIDDEN * 4;
  auto fill = [&](BatchActs& b) {
  b.x = static_cast<float*>(alloc(h4));
  b.h = static_cast<float*>(alloc(h4));
  b.h2 = static_cast<float*>(alloc(h4));
  b.y = static_cast<float*>(alloc(h4));
  b.moe = static_cast<float*>(alloc(h4));
  b.shared = static_cast<float*>(alloc(h4));
  b.sh = static_cast<float*>(alloc(std::size_t(n) * SHARED_INTER * 4));
  b.su = static_cast<float*>(alloc(std::size_t(n) * SHARED_INTER * 4));
  b.qkv = static_cast<float*>(alloc(std::size_t(n) * LIN_CONV_DIM * 4));
  b.qkv2 = static_cast<float*>(alloc(std::size_t(n) * LIN_CONV_DIM * 4));
  b.z = static_cast<float*>(alloc(std::size_t(n) * LIN_VALUE_DIM_TOT * 4));
  b.a = static_cast<float*>(alloc(std::size_t(n) * LIN_VALUE_HEADS * 4));
  b.b = static_cast<float*>(alloc(std::size_t(n) * LIN_VALUE_HEADS * 4));
  b.beta = static_cast<float*>(alloc(std::size_t(n) * LIN_VALUE_HEADS * 4));
  b.g = static_cast<float*>(alloc(std::size_t(n) * LIN_VALUE_HEADS * 4));
  b.gout = static_cast<float*>(alloc(std::size_t(n) * LIN_VALUE_DIM_TOT * 4));
  b.q_lin = static_cast<float*>(alloc(std::size_t(n) * LIN_KEY_DIM_TOT * 4));
  b.k_lin = static_cast<float*>(alloc(std::size_t(n) * LIN_KEY_DIM_TOT * 4));
  b.v_lin = static_cast<float*>(alloc(std::size_t(n) * LIN_VALUE_DIM_TOT * 4));
  b.qgate = static_cast<float*>(alloc(std::size_t(n) * Q_PROJ_ROWS * 4));
  b.q = static_cast<float*>(alloc(std::size_t(n) * Q_DIM * 4));
  b.gate = static_cast<float*>(alloc(std::size_t(n) * Q_DIM * 4));
  b.attn = static_cast<float*>(alloc(std::size_t(n) * Q_DIM * 4));
  b.k = static_cast<float*>(alloc(std::size_t(n) * KV_DIM * 4));
  b.v = static_cast<float*>(alloc(std::size_t(n) * KV_DIM * 4));
  b.logits = static_cast<float*>(alloc(std::size_t(n) * VOCAB * 4));
  b.router_logits = static_cast<float*>(alloc(std::size_t(n) * attn::ROUTER_EXPERTS * 4));
  b.ids = static_cast<int*>(alloc(std::size_t(n) * attn::ROUTER_TOP_K * 4));
  b.weights = static_cast<float*>(alloc(std::size_t(n) * attn::ROUTER_TOP_K * 4));
  b.argmax = static_cast<int*>(alloc(std::size_t(n) * 4));
  b.dev_ids = static_cast<int*>(alloc(std::size_t(n) * 4));
  // One split state per (head, split), each holding n online softmax states.
  b.partial = static_cast<kernels::BatchSplitState*>(
      alloc(std::size_t(HEADS) * kernels::kMaxSplits * sizeof(kernels::BatchSplitState)));
  };

  check(cudaSetDevice(dev0_), "batch device 0");
  fill(ba_);
  // The peer's set, when the layers are cut between the cards: same shapes, the other device, so a layer that runs
  // there finds its scratch where it expects it. `phys_`, not the collapsed role pair, is the second card here.
  if (layer_split_ && phys_[1] != phys_[0]) {
    check(cudaSetDevice(phys_[1]), "batch device 1");
    fill(ba_alt_);
    ba_alt_ready_ = true;
    check(cudaSetDevice(dev0_), "batch device 0");
  }

  batch_logits_kept_ = std::getenv("QWEN35MOE_BATCH_LOGITS") != nullptr;
  route_log_on_ = std::getenv("QWEN35MOE_ROUTE_LOG") != nullptr;
  if (batch_logits_kept_) {
    batch_logits_host_.resize(std::size_t(n) * VOCAB);
    batch_residual_host_.resize(std::size_t(n) * HIDDEN);
  }

  // The routed experts at verify width, per card: the same plan buffers on both, and the expert tables the
  // fused path already built, widened to batch_moe.h's 64-bit block description.
  for (int d = 0; d < 2; ++d) {
    if (d == 1 && !layer_split_ && dev1_ == dev0_) continue;  // one card: there is no peer to hold a second plan
    // Under the layer split the member roles are collapsed; the second card is reached through phys_.
    check(cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_)), "batch scratch device");
    BatchCard& c = batch_[d];
    c.gate = static_cast<float*>(alloc(std::size_t(kernels::BATCH_PAIRS) * MOE_INTER * 4));
    c.up = static_cast<float*>(alloc(std::size_t(kernels::BATCH_PAIRS) * MOE_INTER * 4));
    c.down = static_cast<float*>(alloc(std::size_t(kernels::BATCH_PAIRS) * HIDDEN * 4));
    c.unique_ids = static_cast<int*>(alloc(std::size_t(kernels::BATCH_PAIRS) * 4));
    c.unique_count = static_cast<int*>(alloc(std::size_t(kernels::BATCH_PAIRS) * 4));
    c.pair_unique = static_cast<int*>(alloc(std::size_t(kernels::BATCH_PAIRS) * 4));
    c.pair_of = static_cast<int*>(alloc(std::size_t(kernels::BATCH_PAIRS) * kernels::BATCH_MAX * 4));
    c.rows = static_cast<int*>(alloc(std::size_t(kernels::BATCH_PAIRS) * 4));
    c.layers = static_cast<kernels::BatchExpertBlock*>(
        alloc(std::size_t(LAYERS) * EXPERTS * sizeof(kernels::BatchExpertBlock)));
    std::vector<kernels::BatchExpertBlock> host(std::size_t(LAYERS) * EXPERTS);
    for (std::size_t i = 0; i < host.size(); ++i) {
      const kernels::FusedExpertLayer& f = fused_[d].host[i];
      kernels::BatchExpertBlock& b = host[i];
      b.w_base = f.w_base;
      b.s_base = f.s_base;
      b.stride_bytes = f.stride_bytes;
      b.scale_stride_bytes = f.scale_stride_bytes;
      b.gate_w = f.gate_weight_off;
      b.up_w = f.up_weight_off;
      b.down_w = f.down_weight_off;
      b.gate_s = f.gate_scale_off;
      b.up_s = f.up_scale_off;
      b.down_s = f.down_scale_off;
      b.gate_scale2 = f.gate_scale2;
      b.up_scale2 = f.up_scale2;
      b.down_scale2 = f.down_scale2;
      b.fp8 = f.fp8;
    }
    // Stream-ordered like the weight views: the verify block reads this table on the card's own stream, and a
    // legacy-stream copy is not ordered against the private non-blocking streams of the two-card modes.
    const cudaStream_t table_stream = layer_split_ ? streams_[d] : (d == 0 ? s_ : s1_);
    check(stream_write(c.layers, host.data(), host.size() * sizeof(kernels::BatchExpertBlock), table_stream,
                       true),
          "batch expert table");
    if (dev1_ != dev0_ && d == 1) {
      c.peer_x = alloc(h4);
      c.peer_y = alloc(h4);
      c.peer_ids = static_cast<int*>(alloc(std::size_t(n) * attn::ROUTER_TOP_K * 4));
      c.peer_weights = static_cast<float*>(alloc(std::size_t(n) * attn::ROUTER_TOP_K * 4));
    }
  }
  // The two-band attention's peer scratch, only when the KV plan actually splits.
  if (kv_bands_on_ && kv_bands_[0].count == 2) {
    // The per-card loop above left the peer current; the host card's own buffers are the decoder's.
    check(cudaSetDevice(dev0_), "batch band device 0");
    ba_.band_states = static_cast<kernels::BatchSplitState*>(
        alloc(std::size_t(HEADS) * 2 * sizeof(kernels::BatchSplitState)));
    ba_.head_states = static_cast<kernels::SplitState*>(
        alloc(std::size_t(HEADS) * kernels::kMaxSplits * sizeof(kernels::SplitState)));
    check(cudaSetDevice(dev1_), "batch band device 1");
    const std::size_t qf = std::size_t(kPrefillRows) * HEADS * HEAD_DIM;
    const std::size_t kf = std::size_t(kPrefillRows) * KV_HEADS * HEAD_DIM;
    band1_.q = static_cast<float*>(alloc(qf * 4));
    band1_.k = static_cast<float*>(alloc(kf * 4));
    band1_.v = static_cast<float*>(alloc(kf * 4));
    band1_.out = static_cast<float*>(alloc(qf * 4));
    band1_.partial = static_cast<kernels::BatchSplitState*>(
        alloc(std::size_t(HEADS) * kernels::kMaxSplits * sizeof(kernels::BatchSplitState)));
    band1_.band_states = static_cast<kernels::BatchSplitState*>(
        alloc(std::size_t(HEADS) * 2 * sizeof(kernels::BatchSplitState)));
    band1_.head_states = static_cast<kernels::SplitState*>(
        alloc(std::size_t(HEADS) * kernels::kMaxSplits * sizeof(kernels::SplitState)));
    check(cudaSetDevice(dev0_), "batch band device 0");
    // The KV-head plan hands back the peer's half of `out` (n rows of half the heads) through the pinned tail.
    // The staging is chunk-wide: the prefill mixer runs the same exchange over kPrefillRows rows.
    const std::size_t pinned = (qf + 2 * kf) * 4 + std::size_t(HEADS) * sizeof(kernels::BatchSplitState) +
                               std::size_t(kPrefillRows) * (HEADS / 2) * HEAD_DIM * 4;
    check(cudaHostAlloc(reinterpret_cast<void**>(&band1_.pinned), pinned, cudaHostAllocDefault),
          "batch band host alloc");
    check(cudaEventCreateWithFlags(&band1_.q_ready, cudaEventDisableTiming), "batch band event q");
    check(cudaEventCreateWithFlags(&band1_.states_consumed, cudaEventDisableTiming), "batch band event states");
    check(cudaSetDevice(dev1_), "batch band device 1");
    check(cudaEventCreateWithFlags(&band1_.q_consumed, cudaEventDisableTiming), "batch band event q consumed");
    check(cudaEventCreateWithFlags(&band1_.states_ready, cudaEventDisableTiming), "batch band event states ready");
    check(cudaSetDevice(dev0_), "batch band device 0");
  }

  if (dev1_ != dev0_) {
    check(cudaSetDevice(dev0_), "batch device 0");
    check(cudaHostAlloc(reinterpret_cast<void**>(&bpinned_), 2 * sizeof(BatchExchange), cudaHostAllocDefault),
          "batch host alloc");
    for (int i = 0; i < 2; ++i) {
      check(cudaEventCreateWithFlags(&bev_x_[i], cudaEventDisableTiming), "batch event x");
      check(cudaEventCreateWithFlags(&bev_y_free_[i], cudaEventDisableTiming), "batch event y free");
    }
    check(cudaSetDevice(dev1_), "batch device 1");
    for (int i = 0; i < 2; ++i) {
      check(cudaEventCreateWithFlags(&bev_x_free_[i], cudaEventDisableTiming), "batch event x free");
      check(cudaEventCreateWithFlags(&bev_y_[i], cudaEventDisableTiming), "batch event y");
    }
    check(cudaSetDevice(dev0_), "batch device 0");
  }
  batch_ready_ = true;
}

void Decoder::ensure_gdn_checkpoint() {
  if (gdn_ckpt_ready_) return;
  if (layer_split_) ensure_layer_roles();
  // The first pair belongs to span 0's card, which under the layer split is not necessarily the active role.
  check(cudaSetDevice(layer_split_ ? phys_[0] : dev0_), "checkpoint device 0");
  const std::size_t state = std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4;
  const std::size_t conv = std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4;
  gdn_ckpt_ = static_cast<float*>(alloc(state));
  conv_ckpt_ = static_cast<float*>(alloc(conv));
  if (tp_ || layer_split_) {
    // Each card's recurrence is its own copy of the same state, so the rollback copy has to be per card too.
    acts_[0].gdn_ckpt = gdn_ckpt_;
    acts_[0].conv_ckpt = conv_ckpt_;
    check(cudaSetDevice(layer_split_ ? phys_[1] : dev1_), "checkpoint device 1");
    acts_[1].gdn_ckpt = static_cast<float*>(alloc(state));
    acts_[1].conv_ckpt = static_cast<float*>(alloc(conv));
    check(cudaSetDevice(dev0_), "checkpoint device 0");
  }
  // The anchor is the same pair again, per span in use, so the loop's checkpoint cannot disturb it.
  const int spans = tp_ || layer_split_ ? 2 : 1;
  for (int d = 0; d < spans; ++d) {
    check(cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_)), "anchor device");
    gdn_anchor_[d] = static_cast<float*>(alloc(state));
    conv_anchor_[d] = static_cast<float*>(alloc(conv));
  }
  check(cudaSetDevice(dev0_), "checkpoint device 0");
  gdn_ckpt_ready_ = true;
}

// Measurement knob (QWEN35MOE_TOPDUMP): print the two largest logits of a row. It tells an id flip that came
// from a near-tie (a hair-wide gap: the two paths round differently) from one that came from the trunk actually
// disagreeing (a wide gap: state or values differ). Off unless asked for, and it costs a full row readback.
static void top2_dump(const char* path, int pos, int row, const float* logits, int index) {
  if (!std::getenv("QWEN35MOE_TOPDUMP")) return;
  int second = index == 0 ? 1 : 0;
  for (int i = 0; i < VOCAB; ++i) {
    if (i == index) continue;
    if (logits[i] > logits[second]) second = i;
  }
  std::printf("[top2] %-10s pos=%-7d row=%d argmax=%d:%.9g second=%d:%.9g gap=%.4g\n", path, pos, row, index,
              logits[index], second, logits[second], logits[index] - logits[second]);
  std::fflush(stdout);
}

// Non-ordering probe (QWEN35MOE_BUSYCHECK, layer split only): cudaStreamQuery the streams this mode owns at a
// point of the run and print only when something is still in flight there. Unlike QWEN35MOE_DRAIN and the hash
// knobs it waits for nothing, so it cannot close the race window it is meant to catch; a clean run prints
// nothing at all. Streams are queried with their own device current, and the sticky error a pending query
// leaves is cleared by design.
static void busy_probe(const char* where, int pos, cudaStream_t a, cudaStream_t b, int dev_a, int dev_b) {
  const auto busy = [](cudaStream_t st, int dev) {
    int current = 0;
    cudaGetDevice(&current);
    if (current != dev) cudaSetDevice(dev);
    const cudaError_t q = cudaStreamQuery(st);
    cudaGetLastError();
    if (current != dev) cudaSetDevice(current);
    return q != cudaSuccess;
  };
  const bool ba = busy(a, dev_a), bb = busy(b, dev_b);
  if (ba || bb) {
    // Step entry happens thousands of times a run; the rare checkpoints are not capped, the hot one is, since
    // an unbounded stderr line per step is itself a timing perturbation.
    static int entered = 0;
    if (std::string_view(where) != "enter" || entered++ < 64) {
      std::fprintf(stderr, "[busy] %s pos=%d a=%d b=%d\n", where, pos, ba ? 1 : 0, bb ? 1 : 0);
      std::fflush(stderr);
    }
  }
}

bool Decoder::checkpoint_gdn(std::string* error) {
  try {
    ensure_gdn_checkpoint();
    if (tp_ || layer_split_) {
      // Both cards hold live recurrence under the layer split; the members bind only the active one.
      tp_gdn_copies(true);
      return true;
    }
    const std::size_t state = std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4;
    const std::size_t conv = std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4;
    check(cudaMemcpyAsync(gdn_ckpt_, gdn_state_, state, cudaMemcpyDeviceToDevice, nullptr), "checkpoint gdn");
    check(cudaMemcpyAsync(conv_ckpt_, conv_state_, conv, cudaMemcpyDeviceToDevice, nullptr), "checkpoint conv");
    check(cudaStreamSynchronize(nullptr), "checkpoint sync");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::restore_gdn(std::string* error) {
  try {
    if (!gdn_ckpt_ready_) throw std::runtime_error("restore_gdn: no checkpoint was taken");
    if (tp_ || layer_split_) {
      if (layer_split_ && std::getenv("QWEN35MOE_BUSYCHECK")) {
        busy_probe("restore", last_pos_, streams_[0], streams_[1], phys_[0], phys_[1]);
      }
      tp_gdn_copies(false);
      if (layer_split_ && std::getenv("QWEN35MOE_BUSYCHECK")) {
        busy_probe("restored", last_pos_, s_, s1_, dev0_, dev1_);
      }
      return true;
    }
    const std::size_t state = std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4;
    const std::size_t conv = std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4;
    check(cudaMemcpyAsync(gdn_state_, gdn_ckpt_, state, cudaMemcpyDeviceToDevice, nullptr), "restore gdn");
    check(cudaMemcpyAsync(conv_state_, conv_ckpt_, conv, cudaMemcpyDeviceToDevice, nullptr), "restore conv");
    check(cudaStreamSynchronize(nullptr), "restore sync");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

const float* Decoder::batch_logits(int t) const {
  if (!batch_logits_kept_ || batch_logits_host_.empty()) return nullptr;
  if (t < 0 || std::size_t(t + 1) * VOCAB > batch_logits_host_.size()) return nullptr;
  return batch_logits_host_.data() + std::size_t(t) * VOCAB;
}

bool Decoder::save_anchor_gdn(std::string* error) {
  try {
    ensure_gdn_checkpoint();
    const std::size_t state = std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4;
    const std::size_t conv = std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4;
    const int spans = tp_ || layer_split_ ? 2 : 1;
    for (int d = 0; d < spans; ++d) {
      check(cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_)), "anchor device");
      const cudaStream_t st = layer_split_ ? streams_[d] : (d == 0 ? s_ : s1_);
      // Under the layer split both cards' pairs are live in acts_; everywhere else span 0 IS the member pair
      // (ep never calls alloc_span_acts, so acts_[0] is empty there — reading it handed a nullptr memcpy).
      const float* from_state = layer_split_ ? acts_[d].gdn_state : (d == 0 ? gdn_state_ : acts_[1].gdn_state);
      const float* from_conv = layer_split_ ? acts_[d].conv_state : (d == 0 ? conv_state_ : acts_[1].conv_state);
      check(cudaMemcpyAsync(gdn_anchor_[d], from_state, state, cudaMemcpyDeviceToDevice, st), "anchor save state");
      check(cudaMemcpyAsync(conv_anchor_[d], from_conv, conv, cudaMemcpyDeviceToDevice, st), "anchor save conv");
      check(cudaStreamSynchronize(st), "anchor save sync");
    }
    check(cudaSetDevice(dev0_), "anchor device");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::restore_anchor_gdn(std::string* error) {
  try {
    if (!gdn_ckpt_ready_) throw std::runtime_error("restore_anchor_gdn: no anchor was saved");
    const std::size_t state = std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4;
    const std::size_t conv = std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4;
    const int spans = tp_ || layer_split_ ? 2 : 1;
    for (int d = 0; d < spans; ++d) {
      check(cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_)), "anchor device");
      const cudaStream_t st = layer_split_ ? streams_[d] : (d == 0 ? s_ : s1_);
      float* to_state = layer_split_ ? acts_[d].gdn_state : (d == 0 ? gdn_state_ : acts_[1].gdn_state);
      float* to_conv = layer_split_ ? acts_[d].conv_state : (d == 0 ? conv_state_ : acts_[1].conv_state);
      check(cudaMemcpyAsync(to_state, gdn_anchor_[d], state, cudaMemcpyDeviceToDevice, st), "anchor restore state");
      check(cudaMemcpyAsync(to_conv, conv_anchor_[d], conv, cudaMemcpyDeviceToDevice, st), "anchor restore conv");
      check(cudaStreamSynchronize(st), "anchor restore sync");
    }
    check(cudaSetDevice(dev0_), "anchor device");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

// ---- the accept loop: recorded recurrent inputs and the prefix replay ----

const float* Decoder::batch_residual_dev(int t) const {
  const float* base = tp_ ? tb_[0].x : ba_.x;
  if (!base || t < 0 || t >= kernels::BATCH_MAX) return nullptr;
  return base + std::size_t(t) * HIDDEN;
}

const float* Decoder::batch_embed_dev(int t) const {
  if (!embed_split_) return nullptr;
  const float* base = tp_ ? tb_[0].x : ba_.x;
  if (!base || t < 0 || t >= kernels::BATCH_MAX) return nullptr;
  return base + std::size_t(t) * HIDDEN;
}

// Layer split: the drafter's fill runs bound to the primary card (mtp.cu pins device_ at load), while the
// trunk's residual rows sit on the card the last layer ran on - and with the byte-balanced split point that
// card alternates with the prompt's row count. The bridge copies the one row the fill needs onto the primary
// (cross-device D2D is runtime-staged and legal without P2P; a kernel dereferencing the remote pointer is what
// faults). Outside the layer split these are the plain accessors, no copy.
const float* Decoder::residual_for_drafter(std::string* err) {
  if (!layer_split_) return residual_dev();
  return batch_residual_for_drafter(-1, err);
}

const float* Decoder::batch_residual_for_drafter(int t, std::string* err) {
  if (!layer_split_) return t < 0 ? residual_dev() : batch_residual_dev(t);
  const float* src = t < 0 ? x_ : batch_residual_dev(t);
  if (!src) return nullptr;
  if (active_span_ == 0) return src;  // the last stage ran on the primary card the drafter reads from
  const int cur = primary_device();
  if (cudaSetDevice(cur) != cudaSuccess) {
    if (err) *err = "drafter feed stage: device";
    return nullptr;
  }
  if (!feed_row_dev_ && cudaMalloc(reinterpret_cast<void**>(&feed_row_dev_), std::size_t(HIDDEN) * 4) !=
                            cudaSuccess) {
    feed_row_dev_ = nullptr;
    if (err) *err = "drafter feed stage: device alloc failed";
    cudaSetDevice(phys_[active_span_]);
    return nullptr;
  }
  // The source rows are written by streams_[owner]; the prefill/verify drivers sync before the fill, and the
  // single-token step's residual is stream-ordered against the legacy stream this copy rides, so a plain
  // synchronous D2D sees settled bytes.
  if (cudaMemcpy(feed_row_dev_, src, std::size_t(HIDDEN) * 4, cudaMemcpyDeviceToDevice) != cudaSuccess) {
    if (err) *err = "drafter feed stage: copy failed";
    cudaSetDevice(phys_[active_span_]);
    return nullptr;
  }
  return feed_row_dev_;
}

const float* Decoder::chunk_residual_dev(int t) const {
  const float* base = tp_ ? chunk_acts(0, chunk_last_set_).x : ca_[chunk_set(0)].x;
  if (!base || t < 0 || t >= kPrefillRows) return nullptr;
  return base + std::size_t(t) * HIDDEN;
}

const float* Decoder::chunk_embed_dev(int t) const {
  if (!embed_split_) return nullptr;
  const float* base = tp_ ? chunk_acts(0, chunk_last_set_).x : ca_[chunk_set(0)].x;
  if (!base || t < 0 || t >= kPrefillRows) return nullptr;
  return base + std::size_t(t) * HIDDEN;
}

void Decoder::chunk_record_feed(cudaStream_t feed_stream) {
  if (!chunk_feed_armed_) return;
  check(cudaSetDevice(dev0_), "feed record device");
  check(cudaEventRecord(cev_feed_[chunk_last_set_], feed_stream), "feed record");
}

void Decoder::ensure_linear_record() {
  if (lin_rec_qkv_[0]) return;
  // tp keeps one record per card; under the layer split the recorded inputs are each card's own layers' and
  // the replay walks them per span, so both cards need theirs too (phys_, not the collapsed role pair).
  const int spans = tp_ || layer_split_ ? 2 : 1;
  for (int d = 0; d < spans; ++d) {
    check(cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_)), "linear record device");
    const std::size_t rows = std::size_t(NUM_LINEAR_LAYERS) * kernels::BATCH_MAX;
    lin_rec_qkv_[d] = static_cast<float*>(alloc(rows * LIN_CONV_DIM * 4));
    lin_rec_a_[d] = static_cast<float*>(alloc(rows * LIN_VALUE_HEADS * 4));
    lin_rec_b_[d] = static_cast<float*>(alloc(rows * LIN_VALUE_HEADS * 4));
  }
  check(cudaSetDevice(dev0_), "linear record device");
}

void Decoder::record_linear_layer(int span, int slot, int n, const float* qkv, const float* a, const float* b) {
  if (!linear_record_) return;
  ensure_linear_record();
  // Layer split: the record is physical-card indexed and the card's own private stream orders it; the role
  // streams (s_/s1_) are collapsed there.
  const cudaStream_t st = layer_split_ ? streams_[span] : (span == 0 ? s_ : s1_);
  const int cdim = tp_megatron_ ? (LIN_CONV_DIM / 2) : LIN_CONV_DIM;
  const int vheads = tp_megatron_ ? (LIN_VALUE_HEADS / 2) : LIN_VALUE_HEADS;
  const std::size_t qkv_off = std::size_t(slot) * kernels::BATCH_MAX * LIN_CONV_DIM;
  const std::size_t gate_off = std::size_t(slot) * kernels::BATCH_MAX * LIN_VALUE_HEADS;
  check(cudaMemcpyAsync(lin_rec_qkv_[span] + qkv_off, qkv, std::size_t(n) * cdim * 4,
                        cudaMemcpyDeviceToDevice, st), "record conv input");
  check(cudaMemcpyAsync(lin_rec_a_[span] + gate_off, a, std::size_t(n) * vheads * 4,
                        cudaMemcpyDeviceToDevice, st), "record in_proj_a");
  check(cudaMemcpyAsync(lin_rec_b_[span] + gate_off, b, std::size_t(n) * vheads * 4,
                        cudaMemcpyDeviceToDevice, st), "record in_proj_b");
}

bool Decoder::replay_linear_prefix(int rows, std::string* error) {
  try {
    if (!linear_record_) throw std::runtime_error("replay_linear_prefix: the inputs were not recorded");
    if (!gdn_ckpt_ready_) throw std::runtime_error("replay_linear_prefix: no checkpoint was taken");
    if (rows < 1 || rows > linear_record_rows_) {
      throw std::runtime_error("replay_linear_prefix: rows " + std::to_string(rows) + " outside the recorded " +
                               std::to_string(linear_record_rows_));
    }
    if (!restore_gdn(error)) return false;
    // tp keeps one record per card; under the layer split each card replays its own layers on its own card
    // (phys_ + streams_, the role pair is collapsed for the whole run).
    const int spans = tp_ || layer_split_ ? 2 : 1;
    for (int l = 0; l < LAYERS; ++l) {
      if (is_full_layer(l)) continue;
      int slot = 0;
      for (int i = 0; i < l; ++i) slot += is_full_layer(i) ? 0 : 1;
      const std::string p = layer_name(l, "linear_attn.");
      for (int d = 0; d < spans; ++d) {
        if (layer_split_ && layer_span_[l] != d) continue;  // the owner card replays its own layers
        check(cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_)), "replay device");
        const cudaStream_t st = layer_split_ ? streams_[d] : (d == 0 ? s_ : s1_);
        const std::size_t qkv_off = std::size_t(slot) * kernels::BATCH_MAX * LIN_CONV_DIM;
        const std::size_t gate_off = std::size_t(slot) * kernels::BATCH_MAX * LIN_VALUE_HEADS;
        const float* qkv = lin_rec_qkv_[d] + qkv_off;
        const float* a_in = lin_rec_a_[d] + gate_off;
        const float* b_in = lin_rec_b_[d] + gate_off;
        float* qkv2 = tp_ ? tb_[d].qkv2 : (layer_split_ ? acts_[d].qkv2 : ba_.qkv2);
        float* beta = tp_ ? tb_[d].beta : (layer_split_ ? acts_[d].beta : ba_.beta);
        float* g = tp_ ? tb_[d].g : (layer_split_ ? acts_[d].g : ba_.g);
        float* q_lin = tp_ ? tb_[d].q_lin : (layer_split_ ? acts_[d].q_lin : ba_.q_lin);
        float* k_lin = tp_ ? tb_[d].k_lin : (layer_split_ ? acts_[d].k_lin : ba_.k_lin);
        float* v_lin = tp_ ? tb_[d].v_lin : (layer_split_ ? acts_[d].v_lin : ba_.v_lin);
        float* gout = tp_ ? tb_[d].gout : (layer_split_ ? acts_[d].gout : ba_.gout);
        float* conv_hist = (tp_ || layer_split_ ? acts_[d].conv_state : conv_state_) +
                           std::size_t(slot) * (CONV_K - 1) * LIN_CONV_DIM;
        float* state = (tp_ || layer_split_ ? acts_[d].gdn_state : gdn_state_) +
                       std::size_t(slot) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM;
        const float* conv_w = tp_ ? tp_layers_[l].conv_w[d] : chunk_f32(p + "conv1d.weight", false, d);
        const float* dt_bias = tp_ ? tp_layers_[l].dt_bias[d] : chunk_f32(p + "dt_bias", false, d);
        const float* a_log = tp_ ? tp_layers_[l].a_log[d] : chunk_f32(p + "A_log", false, d);

        const int cdim = tp_megatron_ ? (LIN_CONV_DIM / 2) : LIN_CONV_DIM;
        const int kheads = tp_megatron_ ? (LIN_KEY_HEADS / 2) : LIN_KEY_HEADS;
        const int vheads = tp_megatron_ ? (LIN_VALUE_HEADS / 2) : LIN_VALUE_HEADS;
        kernels::ConvStepsArgs conv;
        conv.x = qkv;
        conv.weight = conv_w;
        conv.history = conv_hist;
        conv.y = qkv2;
        conv.conv_dim = cdim;
        conv.n = rows;
        check(kernels::conv_silu_steps(conv, st), "replay conv");

        kernels::GdnGatesRowsArgs gates;
        gates.a = a_in;
        gates.b = b_in;
        gates.dt_bias = dt_bias;
        gates.a_log = a_log;
        gates.beta = beta;
        gates.g = g;
        gates.heads = vheads;
        gates.rows = rows;
        check(kernels::gdn_gates_rows(gates, st), "replay gates");

        kernels::GatherQkvRowsArgs gather;
        gather.qkv = qkv2;
        gather.q = q_lin;
        gather.k = k_lin;
        gather.v = v_lin;
        gather.key_heads = kheads;
        gather.key_dim = LIN_KEY_DIM;
        gather.value_heads = vheads;
        gather.value_dim = LIN_VALUE_DIM;
        gather.rows = rows;
        gather.grouped = tp_megatron_ ? false : grouped_qkv_;
        check(kernels::gather_qkv_rows(gather, st), "replay gather");

        kernels::GdnStepsArgs step;
        step.q = q_lin;
        step.k = k_lin;
        step.v = v_lin;
        step.beta = beta;
        step.g = g;
        step.state = state;
        step.out = gout;
        step.v_heads = vheads;
        step.n = rows;
        check(kernels::gdn_recurrent_steps(step, st), "replay gdn");
      }
    }
    for (int d = 0; d < spans; ++d) {
      check(cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_)), "replay device");
      check(cudaStreamSynchronize(layer_split_ ? streams_[d] : (d == 0 ? s_ : s1_)), "replay sync");
    }
    check(cudaSetDevice(dev0_), "replay device");
    linear_record_rows_ = 0;  // one restore per recorded block
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::read_residual(std::vector<float>* out, std::string* error) {
  try {
    if (!out) throw std::runtime_error("read_residual: null argument");
    out->resize(HIDDEN);
    check(cudaSetDevice(dev0_), "set device 0");
    check(cudaMemcpy(out->data(), x_, std::size_t(HIDDEN) * 4, cudaMemcpyDeviceToHost), "read residual");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

const float* Decoder::batch_residual(int t) const {
  if (!batch_logits_kept_ || batch_residual_host_.empty()) return nullptr;
  if (t < 0 || std::size_t(t + 1) * HIDDEN > batch_residual_host_.size()) return nullptr;
  return batch_residual_host_.data() + std::size_t(t) * HIDDEN;
}

// ------------------------------------------------------------------ measurement: what a prefill left behind
//
// A prefill can be ingested per token or in blocks; the two paths order their fp32 sums differently, so they
// never agree bit for bit. What these four calls make possible is comparing the state each path leaves — the
// trunk residual, the linear-attention state and the KV cache rows — instead of guessing from the logits.

void Decoder::log_route(int l, int pos0, int rows, const int* ids_dev, const float* logits_dev) {
  if (!route_log_on_ || !ids_dev || !logits_dev || cap_ || rows < 1) return;
  std::vector<int> host(std::size_t(rows) * kernels::ROUTER_TOP_K, -1);
  std::vector<float> logits(std::size_t(rows) * attn::ROUTER_EXPERTS, 0.0f);
  if (cudaMemcpy(host.data(), ids_dev, host.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return;
  if (cudaMemcpy(logits.data(), logits_dev, logits.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
    return;
  }
  for (int t = 0; t < rows; ++t) {
    route_log_.push_back(l);
    route_log_.push_back(pos0 + t);
    float lowest_chosen = INFINITY;
    for (int k = 0; k < kernels::ROUTER_TOP_K; ++k) {
      const int id = host[std::size_t(t) * kernels::ROUTER_TOP_K + k];
      route_log_.push_back(id);
      const float score = logits[std::size_t(t) * attn::ROUTER_EXPERTS + id];
      lowest_chosen = std::min(lowest_chosen, score);
    }
    float best_other = -INFINITY;
    for (int e = 0; e < attn::ROUTER_EXPERTS; ++e) {
      bool chosen = false;
      for (int k = 0; k < kernels::ROUTER_TOP_K; ++k) {
        chosen = chosen || host[std::size_t(t) * kernels::ROUTER_TOP_K + k] == e;
      }
      if (!chosen) best_other = std::max(best_other, logits[std::size_t(t) * attn::ROUTER_EXPERTS + e]);
    }
    route_gap_log_.push_back(lowest_chosen);
    route_gap_log_.push_back(best_other);
  }
}

bool Decoder::reset_linear_state(std::string* error) {
  rope_delta_ = 0;  // a cold conversation has no image-shifted rope
  try {
    const std::size_t state = std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4;
    const std::size_t conv = std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4;
    // Which buffers hold the trunk's recurrence depends on the layout: ep keeps it in `gdn_state_`/`conv_state_`
    // on card 0 and the verify path's `acts_` pair is never allocated there, while tp runs the trunk on both
    // cards' batch buffers.
    if (!tp_) {
      check(cudaSetDevice(dev0_), "reset device");
      check(cudaMemset(gdn_state_, 0, state), "reset gdn");
      check(cudaMemset(conv_state_, 0, conv), "reset conv");
      return true;
    }
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "reset device");
      check(cudaMemset(acts_[d].gdn_state, 0, state), "reset gdn");
      check(cudaMemset(acts_[d].conv_state, 0, conv), "reset conv");
    }
    check(cudaSetDevice(dev0_), "reset device");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::read_linear_state(int span, std::vector<float>* out, std::string* error) {
  try {
    if (!out) throw std::runtime_error("read_linear_state: null output");
    // The layer split keeps a recurrence per physical card too, and its roles are collapsed (dev1_ == dev0_),
    // so the card comes from phys_ there — reading dev1_ would hand back span 0's card twice.
    const bool two_spans = tp_ || layer_split_;
    if (span < 0 || span > (two_spans ? 1 : 0)) throw std::runtime_error("read_linear_state: no such span");
    const std::size_t state = std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM;
    const std::size_t conv = std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM;
    out->assign(state + conv, 0.0f);
    check(cudaSetDevice(layer_split_ ? phys_[span] : (span == 0 ? dev0_ : dev1_)), "read state device");
    if (layer_split_ && layer_roles_ready_) check(cudaStreamSynchronize(streams_[span]), "read state sync");
    const float* from_state = two_spans ? acts_[span].gdn_state : gdn_state_;
    const float* from_conv = two_spans ? acts_[span].conv_state : conv_state_;
    check(cudaMemcpy(out->data(), from_state, state * 4, cudaMemcpyDeviceToHost), "read gdn state");
    check(cudaMemcpy(out->data() + state, from_conv, conv * 4, cudaMemcpyDeviceToHost),
          "read conv history");
    check(cudaSetDevice(dev0_), "read state device");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::read_batch_residual(int row, std::vector<float>* out, std::string* error) {
  try {
    if (!out) throw std::runtime_error("read_batch_residual: null output");
    // `row` is relative to the last ingested block, so it serves the verify block and a prefill chunk alike.
    const int rows = chunk_last_ ? chunk_last_rows_ : kernels::BATCH_MAX;
    if (row < 0 || row >= rows) throw std::runtime_error("read_batch_residual: row outside the last block");
    const float* x = chunk_last_ ? ca_[chunk_set(0)].x : (tp_ ? tb_[0].x : ba_.x);
    if (!x) throw std::runtime_error("read_batch_residual: no block has run");
    out->assign(HIDDEN, 0.0f);
    check(cudaSetDevice(dev0_), "read residual device");
    if (layer_split_ && layer_roles_ready_) check(cudaStreamSynchronize(streams_[active_span_]), "read residual sync");
    check(cudaMemcpy(out->data(), x + std::size_t(row) * HIDDEN, std::size_t(HIDDEN) * 4, cudaMemcpyDeviceToHost),
          "read batch residual");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::read_kv_rows(int slot, int band, int rows, std::vector<std::uint8_t>* key,
                           std::vector<std::uint8_t>* val, std::size_t* key_row_bytes, std::size_t* val_row_bytes,
                           std::string* error) {
  try {
    if (!key || !val || !key_row_bytes || !val_row_bytes) throw std::runtime_error("read_kv_rows: null output");
    if (slot < 0 || slot >= NUM_FULL_LAYERS) throw std::runtime_error("read_kv_rows: no such layer");
    const KvBands& bands = kv_bands_[slot];
    if (band < 0 || band >= bands.count) throw std::runtime_error("read_kv_rows: no such band");
    const KvBand& b = bands.bands[band];
    const int capacity = b.pos_end - b.pos_begin;
    if (rows < 1 || rows > capacity) throw std::runtime_error("read_kv_rows: row count outside the band");
    const int blocks = HEAD_DIM / 32;  // quantisation blocks per head
    // Value bytes and scale bytes of one row of one side, in the cache's own layout. A side is [values, scales];
    // row r's scales sit at row r of the array that follows the values.
    const auto side = [&](kernels::KvType type, std::size_t* v_bytes, std::size_t* s_bytes) {
      const std::size_t heads = std::size_t(bands.kv_heads);
      switch (type) {
        case kernels::KvType::Bf16:
          *v_bytes = heads * HEAD_DIM * 2;
          *s_bytes = 0;
          break;
        case kernels::KvType::Q8_0:
          *v_bytes = heads * HEAD_DIM;
          *s_bytes = heads * std::size_t(blocks) * 2;
          break;
        default:  // q4_0: half a byte per value plus the same scale block
          *v_bytes = heads * HEAD_DIM / 2;
          *s_bytes = heads * std::size_t(blocks) * 2;
          break;
      }
    };
    check(cudaSetDevice(b.device), "read kv device");
    if (layer_split_ && layer_roles_ready_) {
      const int owner = (b.device == phys_[1]) ? 1 : 0;
      check(cudaStreamSynchronize(streams_[owner]), "read kv sync");
    }
    const auto dump = [&](void* base, kernels::KvType type, std::vector<std::uint8_t>* out,
                          std::size_t* row_bytes) {
      std::size_t v = 0, s = 0;
      side(type, &v, &s);
      const std::size_t values = std::size_t(capacity) * v;
      std::vector<std::uint8_t> value_bytes(values), scale_bytes(std::size_t(capacity) * s);
      const auto* p = static_cast<const std::uint8_t*>(base);
      check(cudaMemcpy(value_bytes.data(), p, values, cudaMemcpyDeviceToHost), "read kv values");
      if (s > 0) check(cudaMemcpy(scale_bytes.data(), p + values, scale_bytes.size(), cudaMemcpyDeviceToHost),
                       "read kv scales");
      out->resize(std::size_t(rows) * (v + s));
      for (int r = 0; r < rows; ++r) {
        std::memcpy(out->data() + std::size_t(r) * (v + s), value_bytes.data() + std::size_t(r) * v, v);
        if (s > 0) {
          std::memcpy(out->data() + std::size_t(r) * (v + s) + v, scale_bytes.data() + std::size_t(r) * s, s);
        }
      }
      *row_bytes = v + s;
    };
    dump(b.k, kv_type_k_, key, key_row_bytes);
    dump(b.v, kv_type_v_, val, val_row_bytes);
    check(cudaSetDevice(dev0_), "read kv device");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

void Decoder::batch_linear_layer(int l, int n) {
  const std::string p = layer_name(l, "linear_attn.");
  // One weight read serves the whole block. Rows and columns of every projection here are multiples of the
  // batch GEMV's block shape (eight rows, 256 columns).
  check(kernels::fp8_gemv_batch({static_cast<const std::uint8_t*>(ptr(p + "in_proj_qkv.weight")),
                                 scalar(p + "in_proj_qkv.weight_scale", 1.0f), ba_.h, ba_.qkv, LIN_CONV_DIM,
                                 HIDDEN, n, 0, 0, row_scales_for(p + "in_proj_qkv", 0, LIN_CONV_DIM)},
                                s_),
        "batch in_proj_qkv");
  check(kernels::fp8_gemv_batch({static_cast<const std::uint8_t*>(ptr(p + "in_proj_z.weight")),
                                 scalar(p + "in_proj_z.weight_scale", 1.0f), ba_.h, ba_.z, LIN_VALUE_DIM_TOT,
                                 HIDDEN, n, 0, 0, row_scales_for(p + "in_proj_z", 0, LIN_VALUE_DIM_TOT)},
                                s_),
        "batch in_proj_z");
  check(kernels::bf16_gemv_batch(
            {static_cast<const __nv_bfloat16*>(ptr(p + "in_proj_a.weight")), ba_.h, ba_.a, LIN_VALUE_HEADS, HIDDEN, n},
            s_),
        "batch in_proj_a");
  check(kernels::bf16_gemv_batch(
            {static_cast<const __nv_bfloat16*>(ptr(p + "in_proj_b.weight")), ba_.h, ba_.b, LIN_VALUE_HEADS, HIDDEN, n},
            s_),
        "batch in_proj_b");

  int slot = 0;
  for (int i = 0; i < l; ++i) slot += is_full_layer(i) ? 0 : 1;
  // Under the layer split the per-card state pairs live in acts_[] (the member globals are span 0's); the
  // running card is the layer's owner, so the record lands in that card's own record (active_span_).
  float* conv_hist = (layer_split_ ? acts_[active_span_].conv_state : conv_state_) +
                     std::size_t(slot) * (CONV_K - 1) * LIN_CONV_DIM;
  kernels::ConvStepsArgs conv;
  conv.x = ba_.qkv;
  conv.weight = f32(p + "conv1d.weight");
  conv.history = conv_hist;
  conv.y = ba_.qkv2;
  conv.conv_dim = LIN_CONV_DIM;
  conv.n = n;
  if (std::getenv("QWEN35MOE_LAYERDBG") && l == 0) {
    std::fprintf(stderr, "[lay0] conv x=%p%s w=%p%s hist=%p%s y=%p%s n=%d dim=%d\n", static_cast<const void*>(conv.x),
                 pdev(conv.x).c_str(), static_cast<const void*>(conv.weight), pdev(conv.weight).c_str(),
                 static_cast<const void*>(conv.history), pdev(conv.history).c_str(), static_cast<const void*>(conv.y),
                 pdev(conv.y).c_str(), conv.n, conv.conv_dim);
    std::fflush(stderr);
  }
  check(kernels::conv_silu_steps(conv, s_), "batch conv");

  kernels::GdnGatesRowsArgs gates;
  gates.a = ba_.a;
  gates.b = ba_.b;
  gates.dt_bias = f32(p + "dt_bias");
  gates.a_log = f32(p + "A_log");
  gates.beta = ba_.beta;
  gates.g = ba_.g;
  gates.heads = LIN_VALUE_HEADS;
  gates.rows = n;
  check(kernels::gdn_gates_rows(gates, s_), "batch gdn gates");

  kernels::GatherQkvRowsArgs gather;
  gather.qkv = ba_.qkv2;
  gather.q = ba_.q_lin;
  gather.k = ba_.k_lin;
  gather.v = ba_.v_lin;
  gather.key_heads = LIN_KEY_HEADS;
  gather.key_dim = LIN_KEY_DIM;
  gather.value_heads = LIN_VALUE_HEADS;
  gather.value_dim = LIN_VALUE_DIM;
  gather.rows = n;
  gather.grouped = grouped_qkv_;
  check(kernels::gather_qkv_rows(gather, s_), "batch gather qkv");

  record_linear_layer(layer_split_ ? active_span_ : 0, slot, n, ba_.qkv, ba_.a, ba_.b);

  kernels::GdnStepsArgs step;
  step.q = ba_.q_lin;
  step.k = ba_.k_lin;
  step.v = ba_.v_lin;
  step.beta = ba_.beta;
  step.g = ba_.g;
  step.state = (layer_split_ ? acts_[active_span_].gdn_state : gdn_state_) +
               std::size_t(slot) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM;
  step.out = ba_.gout;
  step.v_heads = LIN_VALUE_HEADS;
  step.n = n;
  check(kernels::gdn_recurrent_steps(step, s_), "batch gdn steps");
  kernels::GatedNormRowsArgs norm;
  norm.x = ba_.gout;
  norm.z = ba_.z;
  norm.weight = f32(p + "norm.weight");
  norm.heads = LIN_VALUE_HEADS;
  norm.v_dim = LIN_VALUE_DIM;
  norm.rows = n;
  norm.eps = EPS;
  check(kernels::gated_norm_rows(norm, s_), "batch gdn norm");

  check(kernels::fp8_gemv_batch({static_cast<const std::uint8_t*>(ptr(p + "out_proj.weight")),
                                 scalar(p + "out_proj.weight_scale", 1.0f), ba_.gout, ba_.y, HIDDEN,
                                 LIN_VALUE_DIM_TOT, n, 0, 0, row_scales_for(p + "out_proj", 0, HIDDEN)},
                                s_),
        "batch out_proj");
}

void Decoder::batch_full_layer(int l, int pos, int n) {
  const std::string p = layer_name(l, "self_attn.");
  const int slot = l / FULL_ATTENTION_INTERVAL;

  check(kernels::fp8_gemv_batch({static_cast<const std::uint8_t*>(ptr(p + "q_proj.weight")),
                                 scalar(p + "q_proj.weight_scale", 1.0f), ba_.h, ba_.qgate, Q_PROJ_ROWS, HIDDEN,
                                 n, 0, 0, row_scales_for(p + "q_proj", 0, Q_PROJ_ROWS)},
                                s_),
        "batch q_proj");
  check(kernels::fp8_gemv_batch({static_cast<const std::uint8_t*>(ptr(p + "k_proj.weight")),
                                 scalar(p + "k_proj.weight_scale", 1.0f), ba_.h, ba_.k, KV_DIM, HIDDEN, n, 0, 0,
                                 row_scales_for(p + "k_proj", 0, KV_DIM)}, s_),
        "batch k_proj");
  check(kernels::fp8_gemv_batch({static_cast<const std::uint8_t*>(ptr(p + "v_proj.weight")),
                                 scalar(p + "v_proj.weight_scale", 1.0f), ba_.h, ba_.v, KV_DIM, HIDDEN, n, 0, 0,
                                 row_scales_for(p + "v_proj", 0, KV_DIM)}, s_),
        "batch v_proj");

  // The per-head [query | gate] interleave splits the same way for a block: the rows are contiguous, so the
  // flat split over n * HEADS heads is the per-position split.
  attn::SplitQGateArgs split;
  split.qgate = ba_.qgate;
  split.q = ba_.q;
  split.gate = ba_.gate;
  split.heads = n * HEADS;
  split.head_dim = HEAD_DIM;
  check(attn::split_q_gate(split, s_), "batch split q gate");

  kernels::QkNormRopeRowsArgs rope;
  rope.q = ba_.q;
  rope.k = ba_.k;
  rope.q_weight = f32(p + "q_norm.weight", true);
  rope.k_weight = f32(p + "k_norm.weight", true);
  rope.pos0 = pos + rope_delta_;
  rope.n = n;
  rope.eps = EPS;
  at(rope, offsetof(kernels::QkNormRopeRowsArgs, pos0),
     [&] { check(kernels::qk_norm_rope_rows(rope, s_), "batch qk norm rope"); }, true);

  const KvBands& bands = kv_bands_[slot];
  const Mixer mixer{ba_.q, ba_.k, ba_.v, ba_.attn, ba_.partial};
  if (bands.count == 2) {
    batch_attention_bands(slot, pos, n, mixer);
  } else {
    batch_attention_local(slot, pos, n, mixer);
  }

  attn::OutputGateArgs gate;
  gate.x = ba_.attn;
  gate.gate = ba_.gate;
  gate.count = n * Q_DIM;
  check(attn::output_gate(gate, s_), "batch output gate");

  check(kernels::fp8_gemv_batch({static_cast<const std::uint8_t*>(ptr(p + "o_proj.weight")),
                                 scalar(p + "o_proj.weight_scale", 1.0f), ba_.attn, ba_.y, HIDDEN, Q_DIM, n, 0, 0,
                                 row_scales_for(p + "o_proj", 0, HIDDEN)},
                                s_),
        "batch o_proj");
}

void Decoder::batch_attention_local(int slot, int pos, int n, const Mixer& m) {
  const KvBands& bands = kv_bands_[slot];
  kernels::BatchAttnArgs dec;
  dec.q = m.q;
  dec.k_new = m.k;
  dec.v_new = m.v;
  dec.k_cache = bands.bands[0].k;
  dec.v_cache = bands.bands[0].v;
  dec.kv_type_k = kv_type_k_;
  dec.kv_type_v = kv_type_v_;
  dec.out = m.out;
  dec.pos0 = pos;
  dec.max_pos = max_pos_;
  dec.pos_begin = 0;
  dec.cache_rows = max_pos_;
  dec.partial = m.partial;
  dec.splits = splits_at(pos + n - 1);
  dec.n = n;
  // Two store launches carry the block's side after the struct; the verify launch and the combine carry the
  // struct alone.
  static const int kCounts[4] = {2, 2, 1, 1};
  at_multi(dec, offsetof(kernels::BatchAttnArgs, pos0), kCounts, 4,
           [&] { check(kernels::batch_attention(dec, s_), "batch attention"); });
}

void Decoder::batch_attention_heads(int slot, int pos, int n, int splits, const Mixer& m) {
  // Each band owns one KV head over the whole position range, so the query heads split cleanly: card 0 runs
  // 0..7 against head 0, card 1 runs 8..15 against head 1, and nothing but q, the new rows and card 1's half of
  // `out` crosses the link. The band's cache addresses [rows, 1, HEAD_DIM] via kv_heads / kv_head_base, so each
  // card runs one batched verify pass over its own cache: the store writes the one head it owns, the split
  // kernel streams that cache once for all n queries, and the columns merge per card.
  if (cap_) throw std::runtime_error("batch attention: a head-split band plan cannot be captured");
  const KvBands& bands = kv_bands_[slot];
  if (bands.count != 2 || bands.bands[0].device == bands.bands[1].device) {
    throw std::runtime_error("batch attention: a KV-head plan needs two bands on two devices");
  }
  const int half_heads = HEADS / 2;
  const std::size_t q_row_bytes = std::size_t(HEADS) * HEAD_DIM * 4;
  const std::size_t kv_row_bytes = std::size_t(KV_HEADS) * HEAD_DIM * 4;
  const std::size_t half_bytes = std::size_t(half_heads) * HEAD_DIM * 4;

  float* pinned_q = band1_.pinned;
  float* pinned_k = pinned_q + std::size_t(n) * HEADS * HEAD_DIM;
  float* pinned_v = pinned_k + std::size_t(n) * KV_HEADS * HEAD_DIM;
  // Byte offsets: `pinned` is a float pointer but the block is a raw allocation, and the tail after the query
  // rows and the BatchSplitState slot is where the peer's half of `out` lands.
  auto* pinned_base = reinterpret_cast<std::uint8_t*>(band1_.pinned);
  float* pinned_out = reinterpret_cast<float*>(
      pinned_base + std::size_t(n) * (HEADS + 2 * KV_HEADS) * HEAD_DIM * 4 +
      std::size_t(HEADS) * sizeof(kernels::BatchSplitState));

  // The block on one card: the band's cache holds one KV head over the whole position range, so one batched
  // pass stores the block's rows, streams that cache once for the eight heads and merges the columns into the
  // card's half of `out`.
  const auto card = [&](int band, cudaStream_t stream) {
    const bool peer = band == 1;
    kernels::BatchAttnArgs a;
    a.q = peer ? band1_.q : m.q;
    a.k_new = peer ? band1_.k : m.k;
    a.v_new = peer ? band1_.v : m.v;
    a.k_cache = bands.bands[band].k;
    a.v_cache = bands.bands[band].v;
    a.kv_type_k = kv_type_k_;
    a.kv_type_v = kv_type_v_;
    // The combine writes absolute head offsets, so the card's output is the block's own array.
    a.out = peer ? band1_.out : m.out;
    a.pos0 = pos;
    a.max_pos = max_pos_;
    a.pos_begin = 0;
    a.cache_rows = max_pos_;
    a.kv_heads = 1;
    a.kv_head_base = band;
    a.head_begin = band * half_heads;
    a.head_count = half_heads;
    a.partial = peer ? band1_.partial : m.partial;
    a.splits = splits;
    a.n = n;
    a.col_begin = 0;
    a.col_end = splits;
    check(kernels::batch_attention_split(a, stream), "batch head split");
    check(kernels::batch_attention_combine(a, stream), "batch head combine");
  };

  // Card 1 needs every row's query and new K/V row; it cannot read card 0's memory.
  if (band1_.q_pending) check(cudaStreamWaitEvent(s_, band1_.q_consumed, 0), "batch head q free");
  check(cudaMemcpyAsync(pinned_q, m.q, std::size_t(n) * q_row_bytes, cudaMemcpyDeviceToHost, s_),
        "batch head q out");
  check(cudaMemcpyAsync(pinned_k, m.k, std::size_t(n) * kv_row_bytes, cudaMemcpyDeviceToHost, s_),
        "batch head k out");
  check(cudaMemcpyAsync(pinned_v, m.v, std::size_t(n) * kv_row_bytes, cudaMemcpyDeviceToHost, s_),
        "batch head v out");
  check(cudaEventRecord(band1_.q_ready, s_), "batch head q ready");
  band1_.q_pending = true;

  check(cudaSetDevice(dev1_), "set device 1");
  check(cudaStreamWaitEvent(s1_, band1_.q_ready, 0), "batch head wait q");
  if (band1_.states_pending) check(cudaStreamWaitEvent(s1_, band1_.states_consumed, 0), "batch head out free");
  check(cudaMemcpyAsync(band1_.q, pinned_q, std::size_t(n) * q_row_bytes, cudaMemcpyHostToDevice, s1_),
        "batch head q in");
  check(cudaMemcpyAsync(band1_.k, pinned_k, std::size_t(n) * kv_row_bytes, cudaMemcpyHostToDevice, s1_),
        "batch head k in");
  check(cudaMemcpyAsync(band1_.v, pinned_v, std::size_t(n) * kv_row_bytes, cudaMemcpyHostToDevice, s1_),
        "batch head v in");
  check(cudaEventRecord(band1_.q_consumed, s1_), "batch head q consumed");
  band1_.q_pending = false;
  card(1, s1_);
  // Only the peer's own eight heads come back, one row per query, straight out of its `out`.
  check(cudaMemcpy2DAsync(pinned_out, half_bytes, band1_.out + std::size_t(half_heads) * HEAD_DIM, q_row_bytes,
                          half_bytes, std::size_t(n), cudaMemcpyDeviceToHost, s1_),
        "batch head out back");
  check(cudaEventRecord(band1_.states_ready, s1_), "batch head out ready");
  band1_.states_pending = true;

  check(cudaSetDevice(dev0_), "set device 0");
  card(0, s_);
  check(cudaStreamWaitEvent(s_, band1_.states_ready, 0), "batch head wait out");
  check(cudaMemcpy2DAsync(m.out + std::size_t(half_heads) * HEAD_DIM, q_row_bytes, pinned_out, half_bytes,
                          half_bytes, std::size_t(n), cudaMemcpyHostToDevice, s_),
        "batch head out in");
  check(cudaEventRecord(band1_.states_consumed, s_), "batch head out consumed");
  band1_.states_pending = false;
}

void Decoder::batch_attention_bands(int slot, int pos, int n, const Mixer& m) {
  // Each band runs the flash columns it holds whole, merges them into one state per head, and only the peer's
  // merged states cross the host. That is 66 KB per layer instead of the 1.3 MB the per-column states would
  // cost, and the host card joins the two bands with one more combine over two splits.
  if (cap_) throw std::runtime_error("batch attention: a two-card band plan cannot be captured");
  const KvBands& bands = kv_bands_[slot];
  const int splits = splits_at(pos + n - 1);
  if (bands.by_head) {
    batch_attention_heads(slot, pos, n, splits, m);
    return;
  }
  const int c0 = kv_band_columns(bands, pos + n - 1, splits);
  if (c0 < 0) throw std::runtime_error("batch attention: a flash column straddles the band boundary");

  kernels::BatchAttnArgs dec;
  dec.kv_type_k = kv_type_k_;
  dec.kv_type_v = kv_type_v_;
  dec.pos0 = pos;
  dec.max_pos = max_pos_;
  dec.splits = splits;
  dec.n = n;
  dec.partial = m.partial;

  const std::size_t q_bytes = std::size_t(n) * HEADS * HEAD_DIM * 4;
  const std::size_t kv_bytes = std::size_t(n) * KV_HEADS * HEAD_DIM * 4;
  float* pinned_q = band1_.pinned;
  float* pinned_k = pinned_q + std::size_t(n) * HEADS * HEAD_DIM;
  float* pinned_v = pinned_k + std::size_t(n) * KV_HEADS * HEAD_DIM;
  kernels::BatchSplitState* pinned_states = reinterpret_cast<kernels::BatchSplitState*>(
      pinned_v + std::size_t(n) * KV_HEADS * HEAD_DIM);

  // The peer's previous layer must have consumed the pinned query before it is overwritten.
  if (band1_.q_pending) check(cudaStreamWaitEvent(s_, band1_.q_consumed, 0), "batch band q free");
  check(cudaMemcpyAsync(pinned_q, m.q, q_bytes, cudaMemcpyDeviceToHost, s_), "batch band q out");
  check(cudaMemcpyAsync(pinned_k, m.k, kv_bytes, cudaMemcpyDeviceToHost, s_), "batch band k out");
  check(cudaMemcpyAsync(pinned_v, m.v, kv_bytes, cudaMemcpyDeviceToHost, s_), "batch band v out");
  check(cudaEventRecord(band1_.q_ready, s_), "batch band q ready");
  band1_.q_pending = true;

  // Band 1 on the peer card, beside the host card's own band.
  check(cudaSetDevice(dev1_), "set device 1");
  check(cudaStreamWaitEvent(s1_, band1_.q_ready, 0), "batch band wait q");
  if (band1_.states_pending) check(cudaStreamWaitEvent(s1_, band1_.states_consumed, 0), "batch band states free");
  check(cudaMemcpyAsync(band1_.q, pinned_q, q_bytes, cudaMemcpyHostToDevice, s1_), "batch band q in");
  check(cudaMemcpyAsync(band1_.k, pinned_k, kv_bytes, cudaMemcpyHostToDevice, s1_), "batch band k in");
  check(cudaMemcpyAsync(band1_.v, pinned_v, kv_bytes, cudaMemcpyHostToDevice, s1_), "batch band v in");
  check(cudaEventRecord(band1_.q_consumed, s1_), "batch band q consumed");
  band1_.q_pending = false;

  kernels::BatchAttnArgs peer = dec;
  peer.q = band1_.q;
  peer.k_new = band1_.k;
  peer.v_new = band1_.v;
  peer.k_cache = bands.bands[1].k;
  peer.v_cache = bands.bands[1].v;
  peer.pos_begin = bands.bands[1].pos_begin;
  peer.cache_rows = bands.bands[1].pos_end - bands.bands[1].pos_begin;
  peer.out = band1_.out;
  peer.partial = band1_.partial;
  peer.col_begin = c0;
  peer.col_end = splits;
  peer.band_states = band1_.band_states;
  peer.band_slot = 1;
  check(kernels::batch_attention_split(peer, s1_), "batch band split dev1");
  check(kernels::batch_attention_band_states(peer, s1_), "batch band states dev1");
  // Only the peer's own slot of each head: the array is two states per head and the host card fills the other.
  check(cudaMemcpy2DAsync(pinned_states, sizeof(kernels::BatchSplitState), band1_.band_states + 1,
                          2 * sizeof(kernels::BatchSplitState), sizeof(kernels::BatchSplitState), HEADS,
                          cudaMemcpyDeviceToHost, s1_),
        "batch band states out");
  check(cudaEventRecord(band1_.states_ready, s1_), "batch band states ready");
  band1_.states_pending = true;
  check(cudaSetDevice(dev0_), "set device 0");

  // The host card's band, concurrently.
  kernels::BatchAttnArgs host = dec;
  host.q = m.q;
  host.k_new = m.k;
  host.v_new = m.v;
  host.k_cache = bands.bands[0].k;
  host.v_cache = bands.bands[0].v;
  host.pos_begin = bands.bands[0].pos_begin;
  host.cache_rows = bands.bands[0].pos_end - bands.bands[0].pos_begin;
  host.out = m.out;
  host.col_begin = 0;
  host.col_end = c0;
  host.band_states = ba_.band_states;
  host.band_slot = 0;
  check(kernels::batch_attention_split(host, s_), "batch band split dev0");
  check(kernels::batch_attention_band_states(host, s_), "batch band states dev0");

  // Join the bands: one combine over the two states each head has, then the normalisation into `out`.
  check(cudaStreamWaitEvent(s_, band1_.states_ready, 0), "batch band wait states");
  check(cudaMemcpy2DAsync(ba_.band_states + 1, 2 * sizeof(kernels::BatchSplitState), pinned_states,
                          sizeof(kernels::BatchSplitState), sizeof(kernels::BatchSplitState), HEADS,
                          cudaMemcpyHostToDevice, s_),
        "batch band states in");
  check(cudaEventRecord(band1_.states_consumed, s_), "batch band states consumed");
  band1_.states_pending = false;

  // The join over the two band states: the same query block, the same output buffer, two "columns".
  kernels::BatchAttnArgs join = host;
  join.partial = ba_.band_states;
  join.splits = 2;
  join.col_begin = 0;
  join.col_end = 2;
  check(kernels::batch_attention_combine(join, s_), "batch band join");

  if (std::getenv("QWEN35MOE_BATCH_DUMP")) {
    std::vector<kernels::BatchSplitState> split(HEADS * std::size_t(splits));
    std::vector<kernels::BatchSplitState> states(HEADS * 2);
    std::vector<float> out(Q_DIM);
    check(cudaMemcpy(split.data(), m.partial, split.size() * sizeof(kernels::BatchSplitState),
                     cudaMemcpyDeviceToHost),
          "dump split states");
    check(cudaMemcpy(states.data(), ba_.band_states, states.size() * sizeof(kernels::BatchSplitState),
                     cudaMemcpyDeviceToHost),
          "dump band states");
    check(cudaMemcpy(out.data(), m.out, Q_DIM * 4, cudaMemcpyDeviceToHost), "dump attn out");
    std::printf("[band] pos=%d n=%d splits=%d c0=%d band1=[%d,%d) band0=[%d,%d)\n", pos, n, splits, c0,
                bands.bands[1].pos_begin, bands.bands[1].pos_end, bands.bands[0].pos_begin, bands.bands[0].pos_end);
    for (int h = 0; h < HEADS; ++h) {
      const auto& s0 = split[std::size_t(h) * splits];
      std::printf("[band] h=%2d split m=%9.3g l=%9.3g acc0=%9.3g | b0 m=%9.3g l=%9.3g acc0=%9.3g | b1 m=%9.3g "
                  "l=%9.3g acc0=%9.3g | out0=%9.3g\n",
                  h, s0.m[0], s0.l[0], s0.acc[0], states[std::size_t(h) * 2].m[0], states[std::size_t(h) * 2].l[0],
                  states[std::size_t(h) * 2].acc[0], states[std::size_t(h) * 2 + 1].m[0],
                  states[std::size_t(h) * 2 + 1].l[0], states[std::size_t(h) * 2 + 1].acc[0],
                  out[std::size_t(h) * 256]);
    }
    std::fflush(stdout);
  }
}

void Decoder::batch_moe(int l, int n, bool captured) {
  // One routing pass for the block: the logits are the single-token router's, so the ids and weights are too.
  kernels::BatchRouterArgs router;
  router.weight = static_cast<const __nv_bfloat16*>(ptr(layer_name(l, "mlp.gate.weight")));
  router.x = ba_.h2;
  router.ids = ba_.ids;
  router.weights = ba_.weights;
  router.logits = ba_.router_logits;
  router.n = n;
  check(cudaSetDevice(dev0_), "set device 0");
  check(kernels::route_rows(router, s_), "batch router");
  log_route(l, last_pos_ - n + 1, n, ba_.ids, ba_.router_logits);

  const bool hop = dev1_ != dev0_;
  bexch_ = l & 1;
  BatchExchange* slot = bpinned_ + bexch_;
  const std::size_t rows = std::size_t(n) * HIDDEN * 4;
  const std::size_t routing = std::size_t(n) * attn::ROUTER_TOP_K;

  if (hop) {
    // n rows out in one copy per layer: this is what keeps the per-position overhead off the block.
    if (!captured && l >= 2) check(cudaStreamWaitEvent(s_, bev_x_free_[bexch_], 0), "batch x free");
    check(cudaMemcpyAsync(slot->x, ba_.h2, rows, cudaMemcpyDeviceToHost, s_), "batch x out");
    check(cudaMemcpyAsync(slot->ids, ba_.ids, routing * 4, cudaMemcpyDeviceToHost, s_), "batch ids out");
    check(cudaMemcpyAsync(slot->weights, ba_.weights, routing * 4, cudaMemcpyDeviceToHost, s_),
          "batch weights out");
    if (captured) {
      cap_->splice(s_, batch_hop_graph(l, n));  // device 1 stays unbound here: the hop is a node, not a launch
    } else {
      check(cudaEventRecord(bev_x_[bexch_], s_), "batch x ready");
      check(cudaSetDevice(dev1_), "set device 1");
      check(cudaStreamWaitEvent(s1_, bev_x_[bexch_], 0), "batch wait x");
      BatchCard& c1 = batch_[1];
      check(cudaMemcpyAsync(c1.peer_x, slot->x, rows, cudaMemcpyHostToDevice, s1_), "batch x in");
      check(cudaMemcpyAsync(c1.peer_ids, slot->ids, routing * 4, cudaMemcpyHostToDevice, s1_), "batch ids in");
      check(cudaMemcpyAsync(c1.peer_weights, slot->weights, routing * 4, cudaMemcpyHostToDevice, s1_),
            "batch weights in");
      kernels::BatchMoeArgs a1;
      a1.layers = c1.layers + std::size_t(l) * EXPERTS;
      a1.x = static_cast<const float*>(c1.peer_x);
      a1.ids = c1.peer_ids;
      a1.weights = c1.peer_weights;
      a1.y = static_cast<float*>(c1.peer_y);
      a1.scratch_gate = c1.gate;
      a1.scratch_up = c1.up;
      a1.scratch_down = c1.down;
      a1.plan = {c1.unique_ids, c1.unique_count, c1.pair_unique, c1.pair_of, c1.rows};
      a1.n = n;
      check(kernels::batch_moe_apply(a1, s1_), "batch moe dev1");
      check(cudaEventRecord(bev_x_free_[bexch_], s1_), "batch x consumed");
      if (l >= 2) check(cudaStreamWaitEvent(s1_, bev_y_free_[bexch_], 0), "batch y free");
      check(cudaMemcpyAsync(slot->y, c1.peer_y, rows, cudaMemcpyDeviceToHost, s1_), "batch y back");
      check(cudaEventRecord(bev_y_[bexch_], s1_), "batch y ready");
      check(cudaSetDevice(dev0_), "set device 0");
    }
  } else {
    clear(ba_.moe, rows);
  }

  // Under the layer split the block runs on the layer's owner card, so the verify-width plan, tables and
  // scratch are that card's set (ensure_batch allocated both through phys_).
  BatchCard& c0 = batch_[layer_split_ ? active_span_ : 0];
  kernels::BatchMoeArgs a0;
  a0.layers = c0.layers + std::size_t(l) * EXPERTS;
  a0.x = ba_.h2;
  a0.ids = ba_.ids;
  a0.weights = ba_.weights;
  a0.y = ba_.moe;
  a0.scratch_gate = c0.gate;
  a0.scratch_up = c0.up;
  a0.scratch_down = c0.down;
  a0.plan = {c0.unique_ids, c0.unique_count, c0.pair_unique, c0.pair_of, c0.rows};
  a0.n = n;
  check(kernels::batch_moe_apply(a0, s_), "batch moe dev0");

  if (hop) {
    // The join leaves the device-0 experts above running beside the hop, as the eager event pair does. What
    // follows reads the pinned slot either way; only the event bookkeeping is eager-only.
    if (captured) {
      cap_->join(s_);
    } else {
      check(cudaStreamWaitEvent(s_, bev_y_[bexch_], 0), "batch wait y");
    }
    check(cudaMemcpyAsync(ba_.y, slot->y, rows, cudaMemcpyHostToDevice, s_), "batch y in");
    check(attn::axpy(ba_.moe, ba_.y, 1.0f, n * HIDDEN, s_), "batch merge expert partials");
    if (!captured) check(cudaEventRecord(bev_y_free_[bexch_], s_), "batch y consumed");
  }

  // The shared expert, four launches for the block: gate and up at verify width, the SiLU product, the down
  // projection, then the bf16 scalar gate over the n rows. The unsloth layers' fp8 form rides the batched fp8
  // gemv with its row scales - the same dialect the dense projections already use at this width.
  const std::string sh_base = layer_name(l, "mlp.shared_expert.");
  const bool sh_fp8 = placed_.at(sh_base + "gate_proj.weight")->bytes == std::uint64_t(SHARED_INTER) * HIDDEN;
  auto shared_gemv = [&](const char* proj, float* x, float* y, int r, int c) {
    const std::string base = sh_base + proj;
    if (sh_fp8) {
      check(kernels::fp8_gemv_batch({static_cast<const std::uint8_t*>(ptr(base + "_proj.weight")), 1.0f, x, y, r, c,
                                     n, 0, 0, row_scales_for(base, 0, r)},
                                    s_),
          "batch shared fp8 gemv");
      return;
    }
    check(kernels::nvfp4_gemv_batch({static_cast<const std::uint8_t*>(ptr(base + "_proj.weight")),
                                     static_cast<const std::uint8_t*>(ptr(base + "_proj.weight_scale")),
                                     scalar(base + "_proj.weight_scale_2", 1.0f), x, y, r, c, n},
                                    s_),
          "batch shared gemv");
  };
  shared_gemv("gate", ba_.h2, ba_.sh, SHARED_INTER, HIDDEN);
  shared_gemv("up", ba_.h2, ba_.su, SHARED_INTER, HIDDEN);
  check(kernels::silu_mul_batch(ba_.sh, ba_.su, n * SHARED_INTER, s_), "batch shared silu");
  shared_gemv("down", ba_.sh, ba_.shared, HIDDEN, SHARED_INTER);
  check(kernels::scale_sigmoid_rows(ba_.shared,
                                    static_cast<const __nv_bfloat16*>(
                                        ptr(layer_name(l, "mlp.shared_expert_gate.weight"))),
                                    ba_.h2, n, HIDDEN, s_),
        "batch shared gate");
}

// The block's trunk: the embedding rows, the forty layers and the final norm. The head is separate, because a
// prefill pays it once for the whole prompt instead of once per block (step_batch_ingest).
void Decoder::batch_trunk(const int* ids, int n, int pos, bool captured) {
  reseed_span0();  // the embedding table lives on span 0; the block seed is the fresh residual
  const __nv_bfloat16* embed =
      static_cast<const __nv_bfloat16*>(ptr("model.language_model.embed_tokens.weight"));
  // A capture cannot carry the ids as a host pointer: the embedding kernel reads them out of ba_.dev_ids, which
  // a replay stages right before the launch. The eager path stages them here, on the same stream.
  if (!captured) check(cudaMemcpyAsync(ba_.dev_ids, ids, std::size_t(n) * 4, cudaMemcpyHostToDevice, s_), "batch ids in");
  check(kernels::embedding_rows(embed, ba_.dev_ids, ba_.x, n, HIDDEN, s_), "batch embedding");
  const bool dump = !captured && std::getenv("QWEN35MOE_BATCH_DUMP");
  // The same measurement switches the single-token step has: the full-attention layer's mixer output, and the
  // MoE block's two terms, are zeroed instead of computed so a run isolates the rest. Both ingestion paths must
  // read the same switch, or an A/B between them compares different networks.
  const bool skip_attn = std::getenv("QWEN35MOE_SKIP_ATTN") != nullptr;
  const bool skip_moe = std::getenv("QWEN35MOE_SKIP_MOE") != nullptr;

  for (int l = 0; l < LAYERS; ++l) {
    activate_layer(l, n, kBatchResidual);
    if (std::getenv("QWEN35MOE_LAYERDBG")) {
      int dev = -1;
      check(cudaGetDevice(&dev), "dbg");
      std::fprintf(stderr, "[b%02d] dev=%d active=%d span=%d/%d x=%p%s h2=%p%s qkv=%p%s gdn=%p%s conv=%p%s a1.gdn=%p%s\n",
                   l, dev, active_span_, span_of_[0], span_of_[1], static_cast<void*>(ba_.x), pdev(ba_.x).c_str(),
                   static_cast<void*>(ba_.h2), pdev(ba_.h2).c_str(), static_cast<void*>(ba_.qkv), pdev(ba_.qkv).c_str(),
                   static_cast<void*>(gdn_state_), pdev(gdn_state_).c_str(), static_cast<void*>(conv_state_),
                   pdev(conv_state_).c_str(), static_cast<void*>(acts_[1].gdn_state), pdev(acts_[1].gdn_state).c_str());
      std::fflush(stderr);
    }
    check(kernels::rms_norm_rows(ba_.x, f32(layer_name(l, "input_layernorm.weight"), true), ba_.h, n, HIDDEN, EPS,
                                 s_),
          "batch input norm");
    if (is_full_layer(l) && skip_attn) {
      clear(ba_.y, std::size_t(n) * HIDDEN * 4);
    } else if (is_full_layer(l)) {
      batch_full_layer(l, pos, n);
    } else {
      batch_linear_layer(l, n);
    }
    check(attn::axpy(ba_.x, ba_.y, 1.0f, n * HIDDEN, s_), "batch residual");
    check(kernels::rms_norm_rows(ba_.x, f32(layer_name(l, "post_attention_layernorm.weight"), true), ba_.h2, n,
                                 HIDDEN, EPS, s_),
          "batch post norm");
    if (!skip_moe) {
      batch_moe(l, n, captured);
    } else {
      clear(ba_.moe, std::size_t(n) * HIDDEN * 4);
      clear(ba_.shared, std::size_t(n) * HIDDEN * 4);
    }
    check(attn::axpy(ba_.x, ba_.moe, 1.0f, n * HIDDEN, s_), "batch moe residual");
    check(attn::axpy(ba_.x, ba_.shared, 1.0f, n * HIDDEN, s_), "batch shared residual");
    if (dump) {
      // Which stage of which layer first produces a non-finite value, at verify width.
      std::vector<float> out(Q_DIM), mixer(HIDDEN), res(HIDDEN);
      check(cudaMemcpy(out.data(), ba_.attn, Q_DIM * 4, cudaMemcpyDeviceToHost), "batch dump attn");
      check(cudaMemcpy(mixer.data(), ba_.y, HIDDEN * 4, cudaMemcpyDeviceToHost), "batch dump mixer");
      check(cudaMemcpy(res.data(), ba_.x, HIDDEN * 4, cudaMemcpyDeviceToHost), "batch dump x");
      auto report = [](const char* what, const std::vector<float>& v) {
        float amax = 0.0f;
        int bad = 0;
        for (float f : v) {
          if (!std::isfinite(f)) {
            ++bad;
            continue;
          }
          amax = std::max(amax, std::fabs(f));
        }
        std::printf("[batch] %s |max|=%.4g nonfinite=%d\n", what, amax, bad);
      };
      std::printf("[batch] layer %d\n", l);
      report("attn", out);
      report("mixer", mixer);
      report("x", res);
      std::fflush(stdout);
    }
  }

  // The pipeline's end is span 0 under the layer split (head + MTP block on the primary card, where the
  // drafter borrows them): hop the tail block back before the final norm. No-op outside the layer split.
  activate_layer(LAYERS, n, kBatchResidual);
  check(kernels::rms_norm_rows(ba_.x, f32("model.language_model.norm.weight", true), ba_.h, n, HIDDEN, EPS, s_),
        "batch final norm");
}

void Decoder::batch_body(const int* ids, int n, int pos, bool captured) {
  batch_trunk(ids, n, pos, captured);
  if (head_fp8_)
    check(kernels::fp8_gemv_batch({static_cast<const std::uint8_t*>(ptr("lm_head.weight")), 1.0f, ba_.h,
                                   ba_.logits, VOCAB, HIDDEN, n, 0, 0, row_scales_for("lm_head", 0, VOCAB)},
                                  s_),
          "batch lm_head");
  else
    check(kernels::nvfp4_gemv_batch({static_cast<const std::uint8_t*>(ptr("lm_head.weight")),
                                     static_cast<const std::uint8_t*>(ptr("lm_head.weight_scale")),
                                     scalar("lm_head.weight_scale_2", 1.0f), ba_.h, ba_.logits, VOCAB, HIDDEN, n},
                                    s_),
          "batch lm_head");
}

void Decoder::batch_head_rows(const int* rows, int count) {
  // The last trunk left the final-normed rows in ba_.h (ep) or tb_[0].h (tp); under tp the head is replicated and
  // only card 0 runs it, exactly as step_batch's head does.
  const float* x = tp_ ? tb_[0].h : ba_.h;
  float* y = tp_ ? tp_batch_logits_ : ba_.logits;
  const std::uint8_t* w = tp_ ? tp_lm_head_.w[0] : static_cast<const std::uint8_t*>(ptr("lm_head.weight"));
  const std::uint8_t* s = tp_ ? tp_lm_head_.s[0] : static_cast<const std::uint8_t*>(ptr("lm_head.weight_scale"));
  const float scale = tp_ ? tp_lm_head_.scale : scalar("lm_head.weight_scale_2", 1.0f);
  const __nv_bfloat16* head_rs =
      head_fp8_ ? (tp_ ? tp_lm_head_.row_scales[0] : row_scales_for("lm_head", 0, VOCAB)) : nullptr;
  if (tp_) check(cudaSetDevice(dev0_), "head row device");
  for (int j = 0; j < count; ++j) {
    if (head_fp8_) {
      kernels::Fp8GemvBatchArgs a;
      a.w = w;
      a.scale = 1.0f;
      a.row_scales = head_rs;
      a.x = x + std::size_t(rows[j]) * HIDDEN;
      a.y = y + std::size_t(rows[j]) * VOCAB;
      a.rows = VOCAB;
      a.cols = HIDDEN;
      a.n = 1;
      a.x_stride = HIDDEN;
      a.y_stride = VOCAB;
      check(kernels::fp8_gemv_batch(a, s_), "head row");
      continue;
    }
    kernels::Nvfp4GemvBatchArgs a;
    a.w = w;
    a.scales = s;
    a.scale = scale;
    a.x = x + std::size_t(rows[j]) * HIDDEN;
    a.y = y + std::size_t(rows[j]) * VOCAB;
    a.rows = VOCAB;
    a.cols = HIDDEN;
    a.n = 1;
    a.x_stride = HIDDEN;
    a.y_stride = VOCAB;
    check(kernels::nvfp4_gemv_batch(a, s_), "head row");
  }
}

// ---------------------------------------------------------------------------- prefill width (step_chunk_ingest)
//
// A prompt chunk in one pass over the weights. The dense projections are the prefill module's 64-row x 64-token
// tile (kernels/prefill), the routed experts are its grouped expert GEMM over the chunk's 8n pairs, and the two
// stages that are serial in position — the GDN scan and the full-attention mixer — keep their order: BATCH_MAX
// positions at a time, each sub-block's cache rows stored before the next sub-block queries them.
//
// The chunk state is [kPrefillRows, width] per span, allocated on the first chunk. `s_` is the legacy stream
// here: nothing in this path is captured.

void Decoder::prof_mark(int stage) {
  if (!prof_on_ || cap_) return;
  if (prof_n_ >= static_cast<int>(prof_ev_.size())) return;
  check(cudaEventRecord(prof_ev_[prof_n_], s_), "prof event");
  prof_stage_[prof_n_] = stage;
  ++prof_n_;
}

void Decoder::prof_flush() {
  if (!prof_on_ || prof_n_ < 2) {
    prof_n_ = 0;
    return;
  }
  check(cudaEventSynchronize(prof_ev_[prof_n_ - 1]), "prof sync");
  for (int i = 1; i < prof_n_; ++i) {
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, prof_ev_[i - 1], prof_ev_[i]), "prof elapsed");
    prof_acc_[prof_stage_[i - 1]] += double(ms);  // the interval between two marks is the first mark's stage
  }
  static const char* const kName[16] = {"embed",     "norms",     "linear-in", "gdn",    "linear-out",
                                        "full-proj", "attn",      "full-out",  "router", "moe-hop",
                                        "shared",    "residual",  "final-norm", "moe-xpert", "moe-merge",
                                        "router-sel"};
  std::fprintf(stderr, "[chunk] ms:");
  for (int i = 0; i < 16; ++i) {
    if (prof_acc_[i] > 0.0) std::fprintf(stderr, " %s=%.2f", kName[i], prof_acc_[i]);
  }
  std::fprintf(stderr, "\n");
  std::fflush(stderr);
  for (double& v : prof_acc_) v = 0.0;
  prof_n_ = 0;
}

void Decoder::ensure_chunk() {
  if (chunk_ready_) return;
  // Tensor cores are the default for prompt ingestion: measured 2,138 / 2,159 / 1,716 tok/s at 1024 / 4096 / 16384
  // against the fp32 tile's 1,270 / 1,276 / 1,095, with the first cache block still byte-identical and decode
  // untouched. QWEN35MOE_PREFILL_FFMA=1 pins the fp32 arithmetic for an A/B.
  chunk_mma_ = std::getenv("QWEN35MOE_PREFILL_FFMA") == nullptr;
  // Native FP4 for the routed experts, which are NVFP4 in this checkpoint. The dense linears are FP8 and stay on
  // mma-f16, since there is no e2m1 B operand for them.
  // Native FP4 for the routed experts on by default: it is the only form that clears 700 GB/s of the staging
  // floor (707 at M=128 against 435 for mma-f16), and llama.cpp's MMQ quantises the activation side the same way.
  // The cost is e2m1 activations, ~1e-1 per matmul, which the bench's gate holds to a 3e-1 bound instead of byte
  // equality. QWEN35MOE_PREFILL_FP4=0 pins the lossless mma-f16 form, byte-exact and 15% slower on prefill.
  const char* fp4_env = std::getenv("QWEN35MOE_PREFILL_FP4");
  chunk_fp4_ = chunk_mma_ && !(fp4_env && std::string(fp4_env) == "0");
  // The FP8 sibling of that, for the dense linears: `mma.sync.m16n8k32.e4m3.e4m3` (QMMA) is 2.0x the fp16
  // instruction at the opcode on this card, and the tile skips the expansion of the weight row to half. It
  // quantises the activation side to e4m3, so it is off unless asked for: QWEN35MOE_PREFILL_FP8MMA=1. The
  // value is read, not the presence (lessons 2026-12-02, pinned env): a pinned =0 has to mean off in an A/B.
  const char* fp8_env = std::getenv("QWEN35MOE_PREFILL_FP8MMA");
  chunk_fp8mma_ = chunk_mma_ && !(fp8_env && std::string(fp8_env) == "0");
  if (chunk_fp8mma_) std::fprintf(stderr, "[qwen35moe] QWEN35MOE_PREFILL_FP8MMA: dense FP8 on e4m3 QMMA\n");
  // Both serial stages have a sub-block fallback, and these knobs pin it: the A/B the chunk-width kernels are
  // measured against. The mixer's tile and split pins exist for the sweep the rule came from.
  chunk_attn_flash_ = true;
  if (const char* v = std::getenv("QWEN35MOE_PREFILL_ATTN")) chunk_attn_flash_ = std::atoi(v) != 0;
  chunk_gdn_scan_ = true;
  if (const char* v = std::getenv("QWEN35MOE_GDN_CHUNK")) chunk_gdn_scan_ = std::atoi(v) != 0;
  chunk_attn_tile_ = kernels::PREFILL_TILE_Q;
  // The tensor-core mixer (attn_mma.cuh) is the chunked path's default: one block per KV head's GQA group over
  // 16 query rows, which is 85-88 -> 14.9 ms of a 16384 prompt's last chunk and 1.5x the chunk kernel's own
  // 4.6-4.75x over FFMA. QWEN35MOE_ATTN_FFMA=1 pins the FFMA tiles. The single-token path gains nothing at depth
  // (measured 0.92x on the shipped per-card shape, because an mma block serves a whole KV group and gets half the
  // blocks), so it keeps FFMA unless QWEN35MOE_ATTN_MMA=1 opts in.
  const bool ffma_pinned = std::getenv("QWEN35MOE_ATTN_FFMA") != nullptr;
  attn_mma_ = !ffma_pinned;
  attn_step_mma_ = !ffma_pinned && std::getenv("QWEN35MOE_ATTN_MMA") != nullptr;
  attn_mma_v2_ = attn_mma_ ? 1 : 0;
  if (const char* v = std::getenv("QWEN35MOE_ATTN_V2")) {
    const std::string s(v);
    if (s == "0" || s == "off") attn_mma_v2_ = 0;
    else if (s == "2" || s == "f32") attn_mma_v2_ = attn_mma_ ? 2 : 0;
    else attn_mma_v2_ = attn_mma_ ? 1 : 0;
  }
  if (const char* v = std::getenv("QWEN35MOE_PREFILL_ATTN_TILE")) {
    const int tile = std::atoi(v);
    if (tile != kernels::PREFILL_TILE_Q && tile != kernels::PREFILL_TILE_Q_WIDE) {
      throw std::runtime_error("QWEN35MOE_PREFILL_ATTN_TILE must be 32 or 64, got " + std::string(v));
    }
    chunk_attn_tile_ = tile;
  }
  chunk_attn_splits_ = 0;
  if (const char* v = std::getenv("QWEN35MOE_PREFILL_ATTN_SPLITS")) {
    chunk_attn_splits_ = std::atoi(v);
    if (chunk_attn_splits_ < 1 || chunk_attn_splits_ > kChunkAttnSplits) {
      throw std::runtime_error("QWEN35MOE_PREFILL_ATTN_SPLITS must be 1.." + std::to_string(kChunkAttnSplits) +
                               ", got " + std::string(v));
    }
  }
  prof_on_ = std::getenv("QWEN35MOE_CHUNK_PROF") != nullptr && !tp_ && !layer_split_;
  if (std::getenv("QWEN35MOE_CHUNK_PROF") && tp_) {
    // The tp path instruments through tp_moe_prof_ (below): the marks land on card 0's stream and the flush
    // prints the chunk's stage split. The refusal this line used to print was the pre-tp truth; PR-0 of
    // P-20261207-02 replaced it with the megatron chunk marks.
    std::fprintf(stderr, "[chunk] profile: the tp path reports through [tp-moe]/[tp-chunk] lines\n");
  }
  if (std::getenv("QWEN35MOE_CHUNK_PROF") && layer_split_) {
    // The stage events are one card's objects and a layer-split chunk records on both cards' streams.
    std::fprintf(stderr, "[chunk] profile: the layer split switches cards mid-chunk, so it is not instrumented\n");
  }
  if (prof_on_) {
    prof_ev_.resize(4096);
    prof_stage_.resize(4096);
    for (cudaEvent_t& e : prof_ev_) check(cudaEventCreate(&e), "prof event create");
  }
  const int rows = kPrefillRows;
  // Under the dense mirror the peer has a chunk state too: the balanced chunk runs half of the rows on each card.
  // Under the layer split each card needs its own set as well — there is no row split, but a layer runs whole on
  // its owner, so its chunk activations must live on that card. `ensure_batch` armed the physical pair first.
  if (layer_split_) ensure_layer_roles();
  const int spans = (tp_ || dense_mirror_ || layer_split_) ? 2 : 1;
  // The mixer's split states, the two-band peer scratch and the batch hop slots are the verify block's own.
  if (tp_) {
    ensure_tp_batch();
  } else {
    ensure_batch();
  }
  for (int d = 0; d < spans; ++d) {
    check(cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_)), "chunk device");
    std::size_t set_bytes = 0;
    const auto allocate = [&](int width) {
      auto* p = static_cast<float*>(alloc(std::size_t(rows) * width * 4));
      set_bytes += std::size_t(rows) * width * 4;
      return p;
    };
    const auto fill_acts = [&](ChunkActs& c) {
      set_bytes = 0;  // per set: the lambda above accumulates while this fills
      c.x = allocate(HIDDEN);
      c.h = allocate(HIDDEN);
      c.h2 = allocate(HIDDEN);
      c.y = allocate(HIDDEN);
      c.moe = allocate(HIDDEN);
      c.shared = allocate(HIDDEN);
      const int ch_div = tp_megatron_ ? 2 : 1;
      c.sh = allocate(SHARED_INTER / ch_div);
      c.su = allocate(SHARED_INTER / ch_div);
      c.qkv = allocate(LIN_CONV_DIM / ch_div);
      c.qkv2 = allocate(LIN_CONV_DIM / ch_div);
      c.z = allocate(LIN_VALUE_DIM_TOT / ch_div);
      c.a = allocate(LIN_VALUE_HEADS / ch_div);
      c.b = allocate(LIN_VALUE_HEADS / ch_div);
      c.beta = allocate(LIN_VALUE_HEADS / ch_div);
      c.g = allocate(LIN_VALUE_HEADS / ch_div);
      c.gout = allocate(LIN_VALUE_DIM_TOT / ch_div);
      c.q_lin = allocate(LIN_KEY_DIM_TOT / ch_div);
      c.k_lin = allocate(LIN_KEY_DIM_TOT / ch_div);
      c.v_lin = allocate(LIN_VALUE_DIM_TOT / ch_div);
      c.qgate = allocate(Q_PROJ_ROWS);
      c.q = allocate(Q_DIM);
      c.gate = allocate(Q_DIM);
      c.attn = allocate(Q_DIM);
      c.k = allocate(KV_DIM);
      c.v = allocate(KV_DIM);
      c.router_logits = allocate(attn::ROUTER_EXPERTS);
      c.weights = allocate(attn::ROUTER_TOP_K);
      c.ids = static_cast<int*>(alloc(std::size_t(rows) * attn::ROUTER_TOP_K * 4));
      c.dev_ids = static_cast<int*>(alloc(std::size_t(rows) * 4));
      set_bytes += std::size_t(rows) * attn::ROUTER_TOP_K * 8 + std::size_t(rows) * 4;
      if (dense_mirror_) c.moe_peer = allocate(HIDDEN);
    };
    ChunkActs& c = ca_[d];
    fill_acts(c);
    const std::size_t first_set_bytes = set_bytes;
    // PR-2b-2-i: arm the overlap only where the card can pay for a second set. QWEN35MOE_CHUNK_OVERLAP=0
    // forces off; unset = auto (megatron TP only - the only path that will read the second set). The
    // 256 MB slack keeps the f16 KV scratch and the plan's own reserve out of the comparison.
    const char* ov_env = std::getenv("QWEN35MOE_CHUNK_OVERLAP");
    const bool want_ov = tp_ && tp_megatron_ && !(ov_env && std::string(ov_env) == "0");
    if (want_ov && !cev_b_[d][0]) {  // per-card guard: chunk_overlap_ flips true already at d=0
      std::size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
          free_b > first_set_bytes + (256ull << 20)) {
        fill_acts(ca2_[d]);
        // Events are device-scoped: create card d's under card d's context - the loop's last setdevice
        // leaves it on card 0, and recording a card-0-created event on s1_ fails with
        // invalid resource handle (measured at the first overlap gate).
        check(cudaEventCreateWithFlags(&cev_a_[d][0], cudaEventDisableTiming), "overlap event a");
        check(cudaEventCreateWithFlags(&cev_a_[d][1], cudaEventDisableTiming), "overlap event a1");
        check(cudaEventCreateWithFlags(&cev_b_[d][0], cudaEventDisableTiming), "overlap event b");
        check(cudaEventCreateWithFlags(&cev_b_[d][1], cudaEventDisableTiming), "overlap event b1");
        if (d == 0) {
          check(cudaStreamCreateWithFlags(&s2_, cudaStreamNonBlocking), "overlap stream 2");
          check(cudaEventCreateWithFlags(&cev_feed_[0], cudaEventDisableTiming), "overlap event feed");
          check(cudaEventCreateWithFlags(&cev_feed_[1], cudaEventDisableTiming), "overlap event feed1");
        } else {
          check(cudaStreamCreateWithFlags(&s3_, cudaStreamNonBlocking), "overlap stream 3");
        }
        if (d == 1 && cev_b_[0][0]) {
          chunk_overlap_ = true;  // both cards armed - one set of events with no peer is not an overlap
          std::fprintf(stderr, "[qwen35moe] chunk overlap: armed, second act set %zu MiB/card (headroom %zu MiB)\n",
                       first_set_bytes >> 20, (free_b >> 20) - (first_set_bytes >> 20));
          std::fflush(stderr);
        }
      } else if (d == 0) {
        std::fprintf(stderr, "[qwen35moe] chunk overlap: off (set %.0f MiB, headroom insufficient)\n",
                     double(first_set_bytes) / (1024.0 * 1024.0));
        std::fflush(stderr);
      }
    }
    // The chunk mixer's split states: a span runs at most its own half of the query heads under a KV-head
    // cache plan, all of them otherwise.
    const int attn_heads = tp_head_split_ ? HEADS / 2 : HEADS;
    chunk_partial_[d] = static_cast<kernels::PrefillSplitState*>(
        alloc(std::size_t(rows) * attn_heads * kChunkAttnSplits * sizeof(kernels::PrefillSplitState)));
    if (tp_) {
      if (tp_megatron_) {
        ChunkMoeCard& cm = cm_[d];
        const int pairs = rows * TOP_K;
        cm.gate = static_cast<float*>(alloc(std::size_t(pairs) * (MOE_INTER / 2) * 4));
        cm.up = static_cast<float*>(alloc(std::size_t(pairs) * (MOE_INTER / 2) * 4));
        cm.down = static_cast<float*>(alloc(std::size_t(pairs) * HIDDEN * 4));
        cm.plan_mem = alloc(kernels::prefill_moe_plan_bytes());
        if (!kernels::prefill_moe_plan_attach(cm.plan_mem, &cm.plan)) {
          throw std::runtime_error("megatron chunk moe: plan attach");
        }
      } else {
        chunk_stage_[d] = allocate(kChunkMoeWidth);
        chunk_mid_[d] = allocate(2 * HIDDEN);
        if (tp_experts_output_) chunk_own_[d] = allocate(kChunkMoeWidth);
      }
    }
    if (attn_mma_v2_ > 0) {
      const int f16_kv_heads = tp_head_split_ ? 1 : KV_HEADS;
      const std::size_t f16_bytes = kernels::prefill_kv_f16_bytes(max_pos_, f16_kv_heads);
      std::size_t free_b = 0, total_b = 0;
      const bool enough = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                          free_b >= 2 * f16_bytes + (64ull << 20);
      void* kf = nullptr;
      void* vf = nullptr;
      if (enough && cudaMalloc(&kf, f16_bytes) == cudaSuccess && cudaMalloc(&vf, f16_bytes) == cudaSuccess) {
        chunk_kv_f16_[d][0] = kf;
        chunk_kv_f16_[d][1] = vf;
        chunk_kv_f16_bytes_ = f16_bytes;
      } else {
        if (kf) cudaFree(kf);
        if (vf) cudaFree(vf);
        cudaGetLastError();  // clear OOM sticky error and fall back cleanly to v1 mma
      }
    }
  }

  if (!tp_) {
    // The ep KV-head band plan runs the peer's half of the chunk mixer on card 1, which has no chunk state: only
    // that half's split states live there.
    if (kv_bands_on_ && kv_bands_[0].count == 2 && kv_bands_[0].by_head && !chunk_partial_[1]) {
      check(cudaSetDevice(dev1_), "chunk peer partial");
      chunk_partial_[1] = static_cast<kernels::PrefillSplitState*>(
          alloc(std::size_t(rows) * (HEADS / 2) * kChunkAttnSplits * sizeof(kernels::PrefillSplitState)));
      if (attn_mma_v2_ > 0) {
        const std::size_t f16_bytes = kernels::prefill_kv_f16_bytes(max_pos_, 1);
        void* kf = nullptr;
        void* vf = nullptr;
        if (cudaMalloc(&kf, f16_bytes) == cudaSuccess && cudaMalloc(&vf, f16_bytes) == cudaSuccess) {
          chunk_kv_f16_[1][0] = kf;
          chunk_kv_f16_[1][1] = vf;
          chunk_kv_f16_bytes_ = f16_bytes;  // startup config line's witness
        } else {
          if (kf) cudaFree(kf);
          if (vf) cudaFree(vf);
          cudaGetLastError();
        }
      }
      check(cudaSetDevice(dev0_), "chunk device 0");
    }
    // The grouped expert path: one plan and one set of pair-major scratch per card, and the chunk hop.
    for (int card = 0; card < 2; ++card) {
      // Layer split: the roles are collapsed (dev1_ == dev0_), and the second card is reached through phys_. It
      // owns half the layers, so it runs the chunk's grouped expert GEMM for them and needs its own scratch.
      if (card == 1 && !layer_split_ && dev1_ == dev0_) continue;
      check(cudaSetDevice(layer_split_ ? phys_[card] : (card == 0 ? dev0_ : dev1_)), "chunk moe device");
      ChunkMoeCard& c = cm_[card];
      const int pairs = rows * TOP_K;
      c.gate = static_cast<float*>(alloc(std::size_t(pairs) * MOE_INTER * 4));
      c.up = static_cast<float*>(alloc(std::size_t(pairs) * MOE_INTER * 4));
      c.down = static_cast<float*>(alloc(std::size_t(pairs) * HIDDEN * 4));
      c.plan_mem = alloc(kernels::prefill_moe_plan_bytes());
      if (!kernels::prefill_moe_plan_attach(c.plan_mem, &c.plan)) {
        throw std::runtime_error("chunk moe: plan attach");
      }
      // The peer staging is the expert hop's; the layer split has no hop (a layer's experts are all on its owner).
      if (card == 1 && !layer_split_) {
        c.peer_x = static_cast<float*>(alloc(std::size_t(rows) * HIDDEN * 4));
        c.peer_y = static_cast<float*>(alloc(std::size_t(rows) * HIDDEN * 4));
        c.peer_ids = static_cast<int*>(alloc(std::size_t(rows) * TOP_K * 4));
        c.peer_weights = static_cast<float*>(alloc(std::size_t(rows) * TOP_K * 4));
      }
      if (!layer_split_) {
        // Both cards hold a bf16 x and y staging buffer for the FP4 form's half-width hop.
        c.x_bf = alloc(std::size_t(rows) * HIDDEN * 2);
        c.y_bf = alloc(std::size_t(rows) * HIDDEN * 2);
      }
    }
    check(cudaSetDevice(dev0_), "chunk device 0");
    if (dev1_ != dev0_) {
      // x, ids, weights out and y back per layer, one pinned slot per parity of the layer index.
      const std::size_t floats = 2 * std::size_t(rows) * HIDDEN + 2 * std::size_t(rows) * TOP_K;
      check(cudaHostAlloc(reinterpret_cast<void**>(&chunk_pinned_), 2 * floats * 4, cudaHostAllocDefault),
            "chunk host alloc");
      for (int i = 0; i < 2; ++i) {
        check(cudaEventCreateWithFlags(&cev_x_[i], cudaEventDisableTiming), "chunk event x");
        check(cudaEventCreateWithFlags(&cev_y_free_[i], cudaEventDisableTiming), "chunk event y free");
      }
      check(cudaSetDevice(dev1_), "chunk device 1");
      for (int i = 0; i < 2; ++i) {
        check(cudaEventCreateWithFlags(&cev_x_free_[i], cudaEventDisableTiming), "chunk event x free");
        check(cudaEventCreateWithFlags(&cev_y_[i], cudaEventDisableTiming), "chunk event y");
      }
      check(cudaSetDevice(dev0_), "chunk device 0");
    }
    if (dense_mirror_ && dev1_ != dev0_) {
      // The balanced chunk's staging: one pinned slot per parity of the layer index, `[dir]` being the card
      // that posts. Everything a round moves is one contiguous block per direction, so a round is two copies
      // and one event pair.
      const std::size_t rows_f = std::size_t(rows);
      const std::size_t state_f = std::size_t(LIN_VALUE_HEADS) * LIN_KEY_DIM * LIN_VALUE_DIM +
                                   std::size_t(CONV_K - 1) * LIN_CONV_DIM;
      for (int parity = 0; parity < 2; ++parity) {
        ChunkShard& slot = cshard_[parity];
        for (int dir = 0; dir < 2; ++dir) {
          check(cudaHostAlloc(reinterpret_cast<void**>(&slot.rows[dir]), rows_f * HIDDEN * 4,
                              cudaHostAllocDefault),
                "chunk shard rows");
          check(cudaHostAlloc(reinterpret_cast<void**>(&slot.partial[dir]), rows_f * HIDDEN * 4,
                              cudaHostAllocDefault),
                "chunk shard partial");
          check(cudaHostAlloc(reinterpret_cast<void**>(&slot.ids[dir]), rows_f * TOP_K * 4, cudaHostAllocDefault),
                "chunk shard ids");
          check(cudaHostAlloc(reinterpret_cast<void**>(&slot.weights[dir]), rows_f * TOP_K * 4,
                              cudaHostAllocDefault),
                "chunk shard weights");
          check(cudaHostAlloc(reinterpret_cast<void**>(&slot.state[dir]), state_f * 4, cudaHostAllocDefault),
                "chunk shard state");
          // An event is recorded on the stream of the card that created it, so each direction's belongs to the
          // card that posts it.
          check(cudaSetDevice(dir == 0 ? dev0_ : dev1_), "chunk shard event device");
          check(cudaEventCreateWithFlags(&slot.ready_rows[dir], cudaEventDisableTiming), "chunk shard event rows");
          check(cudaEventCreateWithFlags(&slot.ready_part[dir], cudaEventDisableTiming), "chunk shard event part");
          check(cudaEventCreateWithFlags(&slot.ready_state[dir], cudaEventDisableTiming), "chunk shard event state");
        }
        // q, then k, then v of one card's rows, and the mixer's output rows of one card.
        check(cudaHostAlloc(reinterpret_cast<void**>(&slot.qkv),
                            rows_f * (std::size_t(Q_DIM) + 2 * std::size_t(KV_DIM)) * 4, cudaHostAllocDefault),
              "chunk shard qkv");
        check(cudaHostAlloc(reinterpret_cast<void**>(&slot.attn), rows_f * Q_DIM * 4, cudaHostAllocDefault),
              "chunk shard attn");
        // q/k/v are posted by card 1 and the mixer's rows by card 0.
        check(cudaSetDevice(dev1_), "chunk shard event device");
        check(cudaEventCreateWithFlags(&slot.ready_qkv, cudaEventDisableTiming), "chunk shard event qkv");
        check(cudaSetDevice(dev0_), "chunk shard event device");
        check(cudaEventCreateWithFlags(&slot.ready_attn, cudaEventDisableTiming), "chunk shard event attn");
      }
      check(cudaHostAlloc(reinterpret_cast<void**>(&chunk_xstage_), rows_f * HIDDEN * 4, cudaHostAllocDefault),
            "chunk x staging");
      check(cudaSetDevice(dev0_), "chunk x event device");
      check(cudaEventCreateWithFlags(&cx_embed_, cudaEventDisableTiming), "chunk embed event");
      check(cudaSetDevice(dev1_), "chunk x event device");
      check(cudaEventCreateWithFlags(&cx_gather_, cudaEventDisableTiming), "chunk gather event");
      check(cudaSetDevice(dev1_), "chunk state device");
      chunk_state_1_ = static_cast<float*>(
          alloc(std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4));
      chunk_conv_1_ = static_cast<float*>(alloc(std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4));
      check(cudaSetDevice(dev0_), "chunk device 0");
      chunk_bal_ready_ = true;
      std::fprintf(stderr,
                   "[qwen35moe] chunk: %d rows split %.0f/%.0f across the pair, %.0f MiB of mirrored weights\n",
                   rows, double(rows) * double(chunk_split_ratio_),
                   double(rows) - double(rows) * double(chunk_split_ratio_),
                   double(arena_->dense_mirror_bytes) / (1u << 20));
      std::fflush(stderr);
    }
  }
  if (tp_megatron_) megatron_ensure_experts();
  // The startup config line (P-20261207-02 PR-0): what the chunk will actually run, so an arm that silently
  // fell back is on the record instead of inferred from a perf row. One line per process, after the last
  // decision point (ensure_chunk) and before the first chunk.
  {
    const char* gdn_form = chunk_gdn_scan_ ? "WY" : "scan-pin";
    // The megatron chunk is column-parallel: every card runs all chunk rows over its column half, so
    // rows/card equals the chunk. (The balanced EP mirror is the one that splits rows; its own line says so.)
    std::fprintf(stderr, "[qwen35moe] prefill config: chunk=%d rows/card=%d dense=%s experts=%s attn=%s",
                 kPrefillRows, kPrefillRows,
                 chunk_fp8mma_ ? "fp8-QMMA" : (chunk_mma_ ? "mma-f16" : "ffma"),
                 chunk_fp4_ ? "nvfp4" : "mma-f16", chunk_attn_flash_ ? "flash" : "tile");
    if (!chunk_attn_flash_)
      std::fprintf(stderr, " (FFMA tiles)");
    else if (attn_mma_v2_ == 0)
      std::fprintf(stderr, " +mma-v1(staged)");
    else if (chunk_kv_f16_bytes_)
      std::fprintf(stderr, " +mma-v2(%sf16 scratch %zu MiB/side%s)", attn_mma_v2_ == 2 ? "" : "kv-",
                   chunk_kv_f16_bytes_ >> 20, attn_mma_v2_ == 2 ? ", f32 scores" : "");
    else
      std::fprintf(stderr, " +mma-v2 REQUESTED, scratch NOT allocated -> v1 fallback");
    std::fprintf(stderr, " gdn=%s\n", gdn_form);
    std::fflush(stderr);
  }
  // The first overlapped block's waits must pass: record the done-events on their (empty) streams.
  if (chunk_overlap_) {
    for (int s = 0; s < 2; ++s) {
      check(cudaSetDevice(dev0_), "overlap init 0");
      check(cudaEventRecord(cev_b_[0][s], s_), "overlap init b0");
      check(cudaEventRecord(cev_feed_[s], s_), "overlap init feed");
      check(cudaSetDevice(dev1_), "overlap init 1");
      check(cudaEventRecord(cev_b_[1][s], s1_), "overlap init b1");
    }
    check(cudaSetDevice(dev0_), "overlap init restore");
  }
  chunk_ready_ = true;
}

Decoder::ChunkDense Decoder::chunk_dense(int card, const std::string& base, int rows, int cols,
                                         kernels::PrefillWeight type) const {
  ChunkDense d;
  d.w = weight_on(card, base + ".weight");
  if (type == kernels::PrefillWeight::Nvfp4) {
    d.s = static_cast<const std::uint8_t*>(weight_on(card, base + ".weight_scale"));
  }
  d.scale = scalar(base + (type == kernels::PrefillWeight::Nvfp4 ? ".weight_scale_2" : ".weight_scale"), 1.0f);
  if (type == kernels::PrefillWeight::Fp8) d.row_scales = row_scales_for(base, card, rows);
  d.rows = rows;
  d.cols = cols;
  d.type = type;
  return d;
}

void Decoder::chunk_gemm(int card, const ChunkDense& m, const float* x, int x_stride, float* y, int y_stride,
                         int row_begin, int rows, cudaStream_t st) {
  if (rows <= 0) return;
  kernels::PrefillGemmArgs a;
  a.w = m.w;
  a.scales = m.s;
  a.scale = m.scale;
  const int xs = x_stride > 0 ? x_stride : m.cols;
  const int ys = y_stride > 0 ? y_stride : m.rows;
  // Whole output rows of the chunk: `x` is read whole for every row (the weight's full reduction range) and `y`
  // is written whole for the rows this card owns.
  a.x = x + std::size_t(row_begin) * std::size_t(xs) + m.begin;
  a.y = y + std::size_t(row_begin) * std::size_t(ys);
  a.rows = m.rows;
  a.cols = m.cols;
  a.m = rows;
  a.x_stride = xs;
  a.y_stride = ys;
  a.type = m.type;
  a.mode = chunk_mma_ ? kernels::PrefillGemm::MmaF16 : kernels::PrefillGemm::Ffma;
  // The e4m3 form exists only for the FP8 planes; an NVFP4 or bf16 dense shape keeps the fp16 tile.
  if (chunk_fp8mma_ && m.type == kernels::PrefillWeight::Fp8) a.mode = kernels::PrefillGemm::Fp8Mma;
  // The current device is restored, not forced to card 0: a caller that keeps launching on the peer's stream
  // after this call must still be on the peer's device.
  int current = dev0_;
  check(cudaGetDevice(&current), "chunk gemm device");
  check(cudaSetDevice(card == 0 ? dev0_ : dev1_), "chunk gemm device");
  check(kernels::prefill_gemm(a, st ? st : (card == 0 ? s_ : s1_)), "chunk gemm");
  if (m.row_scales) {
    chunk_row_scale_kernel<<<a.m, 256, 0, st ? st : (card == 0 ? s_ : s1_)>>>(a.y, ys, m.rows, m.row_scales);
    check(cudaGetLastError(), "chunk row scale");
  }
  check(cudaSetDevice(current), "chunk gemm device");
}

void Decoder::chunk_gdn_steps(int l, int n, float* state, const float* q, const float* k, const float* v,
                              const float* beta, const float* g, float* out, cudaStream_t st) {
  (void)l;
  // The recurrence is serial in position, so the chunk form is one launch that walks the chunk's rows in
  // registers: the state is read and written once per layer instead of once per BATCH_MAX-row sub-block.
  // Which form runs is the kernel's rule, keyed on the width it is handed: n >= 64 takes the 16-token WY solve
  // (tensor cores, two-term bf16 operands, bounded against the fp32 scan), below it the fp32 scan, which is
  // also what QWEN35MOE_GDN_WY=0 pins (the bitwise A/B's form). The two agree on the state's meaning, not its
  // bits; the bench's SKIP_MOE id gate and the kernel's FP64 bound are what hold that.
  // A chunk wider than the kernel's single-launch ceiling splits into GDN_CHUNK_MAX-row launches with the
  // state carried in place: stream-ordered on one stream, so the next launch reads what the last wrote.
  for (int t = 0; t < n; t += kernels::GDN_CHUNK_MAX) {
    const int rows = std::min(kernels::GDN_CHUNK_MAX, n - t);
    if (chunk_gdn_scan_) {
      kernels::GdnStepsArgs step;
      step.q = q + std::size_t(t) * LIN_KEY_DIM_TOT;
      step.k = k + std::size_t(t) * LIN_KEY_DIM_TOT;
      step.v = v + std::size_t(t) * LIN_VALUE_DIM_TOT;
      step.beta = beta + std::size_t(t) * LIN_VALUE_HEADS;
      step.g = g + std::size_t(t) * LIN_VALUE_HEADS;
      step.state = state;
      step.out = out + std::size_t(t) * LIN_VALUE_DIM_TOT;
      step.v_heads = LIN_VALUE_HEADS;
      step.n = rows;
      check(kernels::gdn_recurrent_chunk(step, st), "chunk gdn scan");
      continue;
    }
    // QWEN35MOE_GDN_CHUNK=0: the sub-block form, BATCH_MAX rows per launch, in order, each starting where the
    // last ended. Same per-position arithmetic, so the two forms agree bitwise. GDN_CHUNK_MAX divides
    // BATCH_MAX, so a split boundary is never a sub-block boundary.
    for (int s0 = 0; s0 < rows; s0 += kernels::BATCH_MAX) {
      const int sub = std::min<int>(kernels::BATCH_MAX, rows - s0);
      const int t0 = t + s0;
      kernels::GdnStepsArgs step;
      step.q = q + std::size_t(t0) * LIN_KEY_DIM_TOT;
      step.k = k + std::size_t(t0) * LIN_KEY_DIM_TOT;
      step.v = v + std::size_t(t0) * LIN_VALUE_DIM_TOT;
      step.beta = beta + std::size_t(t0) * LIN_VALUE_HEADS;
      step.g = g + std::size_t(t0) * LIN_VALUE_HEADS;
      step.state = state;
      step.out = out + std::size_t(t0) * LIN_VALUE_DIM_TOT;
      step.v_heads = LIN_VALUE_HEADS;
      step.n = sub;
      check(kernels::gdn_recurrent_steps(step, st), "chunk gdn steps");
    }
  }
}

int Decoder::chunk_attn_splits(int head_count, int n, int impl, int kv_heads) const {
  if (chunk_attn_splits_ > 0) return chunk_attn_splits_;
  // One wave of blocks, as the batch column rule counts: a (head, tile, split) block is 256 threads, and a
  // chunk under a tile is on the sub-block path anyway. Split-K leaves the key traffic unchanged (the splits
  // partition the column) and only adds the state write and the merge, so it is worth exactly the blocks it
  // fills.
  if (impl == kernels::kAttnMmaV2 || impl == kernels::kAttnMmaV2F16) {
    // v2 runs 128 threads/block at 2 blocks/SM, so target 2 * sm_count_ blocks to saturate every SM.
    const int tiles = (n + kernels::PREFILL_TILE_Q_V2 - 1) / kernels::PREFILL_TILE_Q_V2;
    const int blocks = kv_heads * tiles;
    const int target = 2 * sm_count_;
    if (blocks >= target) return 1;
    return std::min(kChunkAttnSplits, std::max(1, target / blocks));
  }
  if (impl == kernels::kAttnMma) {
    // The tensor-core block is one KV head's whole GQA group over PREFILL_TILE_Q_MMA rows: kv_heads x ceil(n/16)
    // blocks of 512 threads, one an SM. Floor rather than ceiling, because a split past the SM count adds a
    // second wave instead of filling the first.
    const int tiles = (n + kernels::PREFILL_TILE_Q_MMA - 1) / kernels::PREFILL_TILE_Q_MMA;
    const int blocks = kv_heads * tiles;
    if (blocks >= sm_count_) return 1;
    return std::min(kChunkAttnSplits, sm_count_ / blocks);
  }
  const int tiles = (n + chunk_attn_tile_ - 1) / chunk_attn_tile_;
  const int blocks = head_count * tiles;
  if (blocks >= sm_count_) return 1;
  return std::min(kChunkAttnSplits, (sm_count_ + blocks - 1) / blocks);
}

void Decoder::chunk_attention_flash(const Mixer& m, int pos, int n, const KvBand& band, int kv_heads,
                                    int kv_head_base, int head_begin, int head_count,
                                    kernels::PrefillSplitState* partial, cudaStream_t stream) {
  kernels::PrefillAttnArgs a;
  a.q = m.q;
  a.k_new = m.k;
  a.v_new = m.v;
  a.k_cache = band.k;
  a.v_cache = band.v;
  a.kv_type_k = kv_type_k_;
  a.kv_type_v = kv_type_v_;
  const int scratch_idx = (partial == chunk_partial_[1]) ? 1 : 0;
  const bool use_v2 = attn_mma_v2_ > 0 && chunk_kv_f16_[scratch_idx][0] && chunk_kv_f16_[scratch_idx][1];
  a.impl = !attn_mma_ ? kernels::kAttnFfma
         : use_v2     ? (attn_mma_v2_ == 2 ? kernels::kAttnMmaV2 : kernels::kAttnMmaV2F16)
                      : kernels::kAttnMma;
  if (use_v2) {
    a.k_f16 = chunk_kv_f16_[scratch_idx][0];
    a.v_f16 = chunk_kv_f16_[scratch_idx][1];
  }
  a.out = m.out;
  a.pos0 = pos;
  a.n = n;
  a.max_pos = max_pos_;
  a.pos_begin = band.pos_begin;
  a.cache_rows = band.pos_end - band.pos_begin;
  a.kv_heads = kv_heads;
  a.kv_head_base = kv_head_base;
  a.head_begin = head_begin;
  a.head_count = head_count;
  a.tile_q = chunk_attn_tile_;
  a.splits = chunk_attn_splits(head_count, n, a.impl, kv_heads);
  a.partial = a.splits > 1 ? partial : nullptr;
  check(kernels::prefill_attention(a, stream), "chunk attention");
}

void Decoder::chunk_attention_head_split(int pos, int n, const Mixer& m, const KvBands& bands) {
  // Card 1 has no chunk state (ep keeps every activation on card 0), so the chunk's queries and new KV rows
  // cross in pinned memory and only the peer's half of the mixer output comes back — the verify block's
  // exchange, at chunk width.
  const int half_heads = HEADS / 2;
  const std::size_t q_row = std::size_t(HEADS) * HEAD_DIM * 4;
  const std::size_t kv_row = std::size_t(KV_HEADS) * HEAD_DIM * 4;
  const std::size_t half_bytes = std::size_t(half_heads) * HEAD_DIM * 4;
  float* pinned_q = band1_.pinned;
  float* pinned_k = pinned_q + std::size_t(n) * HEADS * HEAD_DIM;
  float* pinned_v = pinned_k + std::size_t(n) * KV_HEADS * HEAD_DIM;
  auto* pinned_base = reinterpret_cast<std::uint8_t*>(band1_.pinned);
  float* pinned_out = reinterpret_cast<float*>(
      pinned_base + std::size_t(n) * (HEADS + 2 * KV_HEADS) * HEAD_DIM * 4 +
      std::size_t(HEADS) * sizeof(kernels::BatchSplitState));

  if (band1_.q_pending) check(cudaStreamWaitEvent(s_, band1_.q_consumed, 0), "chunk head q free");
  check(cudaMemcpyAsync(pinned_q, m.q, std::size_t(n) * q_row, cudaMemcpyDeviceToHost, s_), "chunk head q out");
  check(cudaMemcpyAsync(pinned_k, m.k, std::size_t(n) * kv_row, cudaMemcpyDeviceToHost, s_), "chunk head k out");
  check(cudaMemcpyAsync(pinned_v, m.v, std::size_t(n) * kv_row, cudaMemcpyDeviceToHost, s_), "chunk head v out");
  check(cudaEventRecord(band1_.q_ready, s_), "chunk head q ready");
  band1_.q_pending = true;

  check(cudaSetDevice(dev1_), "chunk head device 1");
  check(cudaStreamWaitEvent(s1_, band1_.q_ready, 0), "chunk head wait q");
  if (band1_.states_pending) check(cudaStreamWaitEvent(s1_, band1_.states_consumed, 0), "chunk head out free");
  check(cudaMemcpyAsync(band1_.q, pinned_q, std::size_t(n) * q_row, cudaMemcpyHostToDevice, s1_),
        "chunk head q in");
  check(cudaMemcpyAsync(band1_.k, pinned_k, std::size_t(n) * kv_row, cudaMemcpyHostToDevice, s1_),
        "chunk head k in");
  check(cudaMemcpyAsync(band1_.v, pinned_v, std::size_t(n) * kv_row, cudaMemcpyHostToDevice, s1_),
        "chunk head v in");
  check(cudaEventRecord(band1_.q_consumed, s1_), "chunk head q consumed");
  band1_.q_pending = false;

  const Mixer peer{band1_.q, band1_.k, band1_.v, band1_.out, nullptr};
  chunk_attention_flash(peer, pos, n, bands.bands[1], 1, 1, half_heads, half_heads, chunk_partial_[1], s1_);
  check(cudaMemcpy2DAsync(pinned_out, half_bytes, band1_.out + std::size_t(half_heads) * HEAD_DIM, q_row,
                          half_bytes, std::size_t(n), cudaMemcpyDeviceToHost, s1_),
        "chunk head out back");
  check(cudaEventRecord(band1_.states_ready, s1_), "chunk head out ready");
  band1_.states_pending = true;

  check(cudaSetDevice(dev0_), "chunk head device 0");
  chunk_attention_flash(m, pos, n, bands.bands[0], 1, 0, 0, half_heads, chunk_partial_[0], s_);
  check(cudaStreamWaitEvent(s_, band1_.states_ready, 0), "chunk head wait out");
  check(cudaMemcpy2DAsync(m.out + std::size_t(half_heads) * HEAD_DIM, q_row, pinned_out, half_bytes, half_bytes,
                          std::size_t(n), cudaMemcpyHostToDevice, s_),
        "chunk head out in");
  check(cudaEventRecord(band1_.states_consumed, s_), "chunk head out consumed");
  band1_.states_pending = false;
}

void Decoder::chunk_attention(int slot, int pos, int n, const float* q, const float* k, const float* v, float* out,
                              kernels::BatchSplitState* partial) {
  const KvBands& bands = kv_bands_[slot];
  const Mixer m{q, k, v, out, partial};
  // The chunk-width mixer addresses one card's whole cache: both KV heads when the plan collapsed to one band
  // (ep at a capacity below the band break-even), which is what ep's chunk runs. A KV-head plan has one head per
  // card and is driven per card by tp_chunk_full_layer; a two-card position band keeps the sub-block loop below.
  if (chunk_attn_flash_ && n >= kernels::PREFILL_TILE_Q) {
    if (bands.count == 1) {
      // The split states belong to the card that runs the mixer: under the layer split that is the layer's owner,
      // whose cache band this launch addresses.
      chunk_attention_flash(m, pos, n, bands.bands[0], kernels::ATTN_KV_HEADS, 0, 0, HEADS,
                            chunk_partial_[chunk_set(0)], s_);
      return;
    }
    if (bands.by_head) {
      chunk_attention_head_split(pos, n, m, bands);
      return;
    }
  }
  // Causal order inside the chunk: sub-block t is stored and attended before sub-block t + 1 queries, so row 8
  // sees rows 0..7 of the same chunk.
  for (int t = 0; t < n; t += kernels::BATCH_MAX) {
    const int rows = std::min<int>(kernels::BATCH_MAX, n - t);
    const Mixer b{q + std::size_t(t) * Q_DIM, k + std::size_t(t) * KV_DIM, v + std::size_t(t) * KV_DIM,
                  out + std::size_t(t) * Q_DIM, partial};
    if (bands.count == 2) {
      batch_attention_bands(slot, pos + t, rows, b);
    } else {
      batch_attention_local(slot, pos + t, rows, b);
    }
  }
}

// ------------------------------------------------------------- the chunk's shards: two cards on one layer
//
// A chunk arrives here through chunk_trunk. When the arena holds the dense mirror (uploader.h) and both cards
// are present, `csplit_` gives each card a range of the chunk's rows, and every dense stage below runs for that
// range only: whole output rows over the weight's full reduction range, so nothing is summed and no reduction
// order changes. Decode has one row and no such split, which is why this is the chunk's path alone.
//
// What a shard produces stays inside it: the norms, the residual, the shared expert and the routed experts'
// merged output are all per row. Only the two stages that are serial in position cross, and only where they
// have to — the GDN scan (state, then the conv history, in position order) and the mixer (the card that owns
// the cache runs every row of the chunk).

Decoder::Shard Decoder::shard(int card) const {
  return Shard{card, csplit_.begin[card], csplit_.count[card]};
}

void Decoder::chunk_split_plan(int n) {
  csplit_ = ChunkSplit{};
  csplit_.count[0] = n;
  // A shard cannot stay inside itself across the mixer: card 0 owns the cache, so the whole chunk's queries and
  // new KV rows have to reach it. A banded or KV-head plan gives each card a cache of its own, which is the other
  // way to balance the mixer and not this one, so the split needs the single-cache plan below the band
  // break-even. One-row chunks keep one card. The layer split never shards rows: a layer is whole on its owner,
  // so both cards would run the same rows twice and the residual would cross per stage instead of per layer.
  if (layer_split_ || !chunk_balanced() || n < 2) return;
  if (kv_bands_on_ && kv_bands_[0].count != 1) return;
  const int first = std::clamp(int(std::lround(double(n) * double(chunk_split_ratio_))), 1, n - 1);
  csplit_.count[0] = first;
  csplit_.begin[1] = first;
  csplit_.count[1] = n - first;
}

void Decoder::chunk_linear_layer(int l, int n) {
  const std::string p = layer_name(l, "linear_attn.");
  int slot = 0;
  for (int i = 0; i < l; ++i) slot += is_full_layer(i) ? 0 : 1;
  const bool balanced = csplit_.on();
  const Shard s0 = shard(0), s1 = shard(1);
  ChunkShard& stage = cshard_[l & 1];
  constexpr std::size_t kStateFloats = std::size_t(LIN_VALUE_HEADS) * LIN_KEY_DIM * LIN_VALUE_DIM;
  constexpr std::size_t kConvFloats = std::size_t(CONV_K - 1) * LIN_CONV_DIM;
  const std::size_t conv_at = std::size_t(slot) * kConvFloats;
  const std::size_t state_at = std::size_t(slot) * kStateFloats;
  const int per_row = 2 * LIN_KEY_DIM_TOT + LIN_VALUE_DIM_TOT;

  check(cudaSetDevice(dev0_), "chunk device 0");
  prof_mark(2);
  for (int d = 0; d < 2; ++d) {
    const Shard s = d == 0 ? s0 : s1;
    if (s.empty()) continue;
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
    ChunkActs& a = ca_[chunk_set(d)];
    chunk_gemm(d, chunk_dense(d, p + "in_proj_qkv", LIN_CONV_DIM, HIDDEN, kernels::PrefillWeight::Fp8), a.h,
               HIDDEN, a.qkv, LIN_CONV_DIM, s.row_begin, s.rows);
    chunk_gemm(d, chunk_dense(d, p + "in_proj_z", LIN_VALUE_DIM_TOT, HIDDEN, kernels::PrefillWeight::Fp8), a.h,
               HIDDEN, a.z, LIN_VALUE_DIM_TOT, s.row_begin, s.rows);
    chunk_gemm(d, chunk_dense(d, p + "in_proj_a", LIN_VALUE_HEADS, HIDDEN, kernels::PrefillWeight::Bf16), a.h,
               HIDDEN, a.a, LIN_VALUE_HEADS, s.row_begin, s.rows);
    chunk_gemm(d, chunk_dense(d, p + "in_proj_b", LIN_VALUE_HEADS, HIDDEN, kernels::PrefillWeight::Bf16), a.h,
               HIDDEN, a.b, LIN_VALUE_HEADS, s.row_begin, s.rows);
    check(cudaGetLastError(), "chunk linear projections");
  }

  check(cudaSetDevice(dev0_), "chunk device 0");
  prof_mark(3);
  // Card 0's rows, then card 1's. The conv rolls the history across the chunk, so the pair runs in position
  // order and the state (recurrent, then conv history) crosses between them: one 2.1 MB buffer each way.
  for (int d = 0; d < 2; ++d) {
    const Shard s = d == 0 ? s0 : s1;
    if (s.empty()) continue;
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    ChunkActs& a = ca_[chunk_set(d)];
    const std::size_t at = std::size_t(s.row_begin);
    float* conv = d == 0 ? conv_state_ + conv_at : chunk_conv_1_ + conv_at;
    if (balanced && d == 1) {
      check(cudaStreamWaitEvent(st, stage.ready_state[0], 0), "chunk state wait");
      check(cudaMemcpyAsync(chunk_state_1_ + state_at, stage.state[0], kStateFloats * 4, cudaMemcpyHostToDevice, st),
            "chunk state in");
      check(cudaMemcpyAsync(conv, stage.state[0] + kStateFloats, kConvFloats * 4, cudaMemcpyHostToDevice, st),
            "chunk conv history in");
    }
    chunk_conv_kernel<<<(LIN_CONV_DIM + kChunkThreads - 1) / kChunkThreads, kChunkThreads, 0, st>>>(
        a.qkv + at * LIN_CONV_DIM, chunk_f32(p + "conv1d.weight", false, d), conv, a.qkv2 + at * LIN_CONV_DIM,
        LIN_CONV_DIM, s.rows);
    check(cudaGetLastError(), "chunk conv");
    const int gate_count = s.rows * LIN_VALUE_HEADS;
    chunk_gates_kernel<<<(gate_count + 127) / 128, 128, 0, st>>>(
        a.a + at * LIN_VALUE_HEADS, a.b + at * LIN_VALUE_HEADS, chunk_f32(p + "dt_bias", false, d),
        chunk_f32(p + "A_log", false, d), a.beta + at * LIN_VALUE_HEADS, a.g + at * LIN_VALUE_HEADS, LIN_VALUE_HEADS,
        gate_count);
    check(cudaGetLastError(), "chunk gdn gates");
    chunk_gather_kernel<<<(s.rows * per_row + 255) / 256, 256, 0, st>>>(
        a.qkv2 + at * LIN_CONV_DIM, a.q_lin + at * LIN_KEY_DIM_TOT, a.k_lin + at * LIN_KEY_DIM_TOT,
        a.v_lin + at * LIN_VALUE_DIM_TOT, LIN_KEY_HEADS, LIN_KEY_DIM, LIN_VALUE_HEADS, LIN_VALUE_DIM, s.rows,
        grouped_qkv_);
    check(cudaGetLastError(), "chunk gather qkv");
    float* state = d == 0 ? gdn_state_ + state_at : chunk_state_1_ + state_at;
    chunk_gdn_steps(l, s.rows, state, a.q_lin + at * LIN_KEY_DIM_TOT, a.k_lin + at * LIN_KEY_DIM_TOT,
                    a.v_lin + at * LIN_VALUE_DIM_TOT, a.beta + at * LIN_VALUE_HEADS, a.g + at * LIN_VALUE_HEADS,
                    a.gout + at * LIN_VALUE_DIM_TOT, st);
    if (!balanced) continue;
    check(cudaMemcpyAsync(stage.state[d], state, kStateFloats * 4, cudaMemcpyDeviceToHost, st), "chunk state out");
    check(cudaMemcpyAsync(stage.state[d] + kStateFloats, conv, kConvFloats * 4, cudaMemcpyDeviceToHost, st),
          "chunk conv history out");
    check(cudaEventRecord(stage.ready_state[d], st), "chunk state ready");
    if (d == 1) {
      // Card 1's rows end the chunk, so its state is the one the next chunk starts from.
      check(cudaSetDevice(dev0_), "chunk device 0");
      check(cudaStreamWaitEvent(s_, stage.ready_state[1], 0), "chunk state back wait");
      check(cudaMemcpyAsync(gdn_state_ + state_at, stage.state[1], kStateFloats * 4, cudaMemcpyHostToDevice, s_),
            "chunk state back");
      check(cudaMemcpyAsync(conv_state_ + conv_at, stage.state[1] + kStateFloats, kConvFloats * 4,
                            cudaMemcpyHostToDevice, s_),
            "chunk conv history back");
    }
  }

  check(cudaSetDevice(dev0_), "chunk device 0");
  prof_mark(4);
  for (int d = 0; d < 2; ++d) {
    const Shard s = d == 0 ? s0 : s1;
    if (s.empty()) continue;
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    ChunkActs& a = ca_[chunk_set(d)];
    const std::size_t at = std::size_t(s.row_begin);
    chunk_gated_norm_kernel<<<s.rows * LIN_VALUE_HEADS, 128, 0, st>>>(
        a.gout + at * LIN_VALUE_DIM_TOT, a.z + at * LIN_VALUE_DIM_TOT, chunk_f32(p + "norm.weight", false, d),
        LIN_VALUE_DIM, EPS);
    check(cudaGetLastError(), "chunk gdn norm");
    chunk_gemm(d, chunk_dense(d, p + "out_proj", HIDDEN, LIN_VALUE_DIM_TOT, kernels::PrefillWeight::Fp8),
               a.gout, LIN_VALUE_DIM_TOT, a.y, HIDDEN, s.row_begin, s.rows);
  }
  check(cudaSetDevice(dev0_), "chunk device 0");
}

void Decoder::chunk_full_layer(int l, int pos, int n) {
  const std::string p = layer_name(l, "self_attn.");
  const int slot = l / FULL_ATTENTION_INTERVAL;
  const bool balanced = csplit_.on();
  const Shard s0 = shard(0), s1 = shard(1);
  ChunkShard& stage = cshard_[l & 1];
  // The staging holds the peer's q, then its k, then its v: one block per tensor, `s1.rows` rows each.
  const std::size_t q_at = 0;
  const std::size_t k_at = std::size_t(s1.rows) * Q_DIM;
  const std::size_t v_at = k_at + std::size_t(s1.rows) * KV_DIM;

  check(cudaSetDevice(dev0_), "chunk device 0");
  prof_mark(5);
  for (int d = 0; d < 2; ++d) {
    const Shard s = d == 0 ? s0 : s1;
    if (s.empty()) continue;
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
    ChunkActs& a = ca_[chunk_set(d)];
    chunk_gemm(d, chunk_dense(d, p + "q_proj", Q_PROJ_ROWS, HIDDEN, kernels::PrefillWeight::Fp8), a.h, HIDDEN,
               a.qgate, Q_PROJ_ROWS, s.row_begin, s.rows);
    chunk_gemm(d, chunk_dense(d, p + "k_proj", KV_DIM, HIDDEN, kernels::PrefillWeight::Fp8), a.h, HIDDEN, a.k,
               KV_DIM, s.row_begin, s.rows);
    chunk_gemm(d, chunk_dense(d, p + "v_proj", KV_DIM, HIDDEN, kernels::PrefillWeight::Fp8), a.h, HIDDEN, a.v,
               KV_DIM, s.row_begin, s.rows);
    check(cudaGetLastError(), "chunk attention projections");
  }

  check(cudaSetDevice(dev0_), "chunk device 0");
  prof_mark(6);
  for (int d = 0; d < 2; ++d) {
    const Shard s = d == 0 ? s0 : s1;
    if (s.empty()) continue;
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    ChunkActs& a = ca_[chunk_set(d)];
    const std::size_t at = std::size_t(s.row_begin);
    attn::SplitQGateArgs split;
    split.qgate = a.qgate + at * Q_PROJ_ROWS;
    split.q = a.q + at * Q_DIM;
    split.gate = a.gate + at * Q_DIM;
    split.heads = s.rows * HEADS;
    split.head_dim = HEAD_DIM;
    check(attn::split_q_gate(split, st), "chunk split q gate");
    // The rope reads each row's position, so a shard starts at the position its first row has.
    chunk_rope_kernel<<<dim3(HEADS + KV_HEADS, s.rows), HEAD_DIM, 0, st>>>(
        a.q + at * Q_DIM, a.k + at * KV_DIM, chunk_f32(p + "q_norm.weight", true, d),
        chunk_f32(p + "k_norm.weight", true, d), pos + s.row_begin, EPS,
        chunk_mrope_ ? a.pos_t + s.row_begin : nullptr, chunk_mrope_ ? a.pos_h + s.row_begin : nullptr,
        chunk_mrope_ ? a.pos_w + s.row_begin : nullptr);
    check(cudaGetLastError(), "chunk qk norm rope");
  }

  // The mixer runs on the card that owns the cache, over every row of the chunk: the peer's rows of q/k/v
  // travel whole, and its share of the mixer's output comes back for its own output gate.
  check(cudaSetDevice(dev0_), "chunk device 0");
  if (balanced) {
    const std::size_t at = std::size_t(s1.row_begin);
    check(cudaSetDevice(dev1_), "chunk device 1");
    check(cudaMemcpyAsync(stage.qkv + q_at, ca_[1].q + at * Q_DIM, std::size_t(s1.rows) * Q_DIM * 4,
                          cudaMemcpyDeviceToHost, s1_),
          "chunk q out");
    check(cudaMemcpyAsync(stage.qkv + k_at, ca_[1].k + at * KV_DIM, std::size_t(s1.rows) * KV_DIM * 4,
                          cudaMemcpyDeviceToHost, s1_),
          "chunk k out");
    check(cudaMemcpyAsync(stage.qkv + v_at, ca_[1].v + at * KV_DIM, std::size_t(s1.rows) * KV_DIM * 4,
                          cudaMemcpyDeviceToHost, s1_),
          "chunk v out");
    check(cudaEventRecord(stage.ready_qkv, s1_), "chunk qkv ready");
    check(cudaSetDevice(dev0_), "chunk device 0");
    check(cudaStreamWaitEvent(s_, stage.ready_qkv, 0), "chunk qkv wait");
    check(cudaMemcpyAsync(ca_[0].q + at * Q_DIM, stage.qkv + q_at, std::size_t(s1.rows) * Q_DIM * 4,
                          cudaMemcpyHostToDevice, s_),
          "chunk q in");
    check(cudaMemcpyAsync(ca_[0].k + at * KV_DIM, stage.qkv + k_at, std::size_t(s1.rows) * KV_DIM * 4,
                          cudaMemcpyHostToDevice, s_),
          "chunk k in");
    check(cudaMemcpyAsync(ca_[0].v + at * KV_DIM, stage.qkv + v_at, std::size_t(s1.rows) * KV_DIM * 4,
                          cudaMemcpyHostToDevice, s_),
          "chunk v in");
  }
  // One shard, on the layer's owner: the mixer, its cache band and its split states are that card's.
  ChunkActs& a0 = ca_[chunk_set(0)];
  chunk_attention(slot, pos, n, a0.q, a0.k, a0.v, a0.attn, ba_.partial);
  if (balanced) {
    const std::size_t at = std::size_t(s1.row_begin);
    const std::size_t bytes = std::size_t(s1.rows) * Q_DIM * 4;
    check(cudaMemcpyAsync(stage.attn, a0.attn + at * Q_DIM, bytes, cudaMemcpyDeviceToHost, s_), "chunk attn out");
    check(cudaEventRecord(stage.ready_attn, s_), "chunk attn ready");
    check(cudaSetDevice(dev1_), "chunk device 1");
    check(cudaStreamWaitEvent(s1_, stage.ready_attn, 0), "chunk attn wait");
    check(cudaMemcpyAsync(ca_[1].attn + at * Q_DIM, stage.attn, bytes, cudaMemcpyHostToDevice, s1_),
          "chunk attn in");
    check(cudaSetDevice(dev0_), "chunk device 0");
  }

  prof_mark(7);
  for (int d = 0; d < 2; ++d) {
    const Shard s = d == 0 ? s0 : s1;
    if (s.empty()) continue;
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    ChunkActs& a = ca_[chunk_set(d)];
    const std::size_t at = std::size_t(s.row_begin);
    attn::OutputGateArgs gate;
    gate.x = a.attn + at * Q_DIM;
    gate.gate = a.gate + at * Q_DIM;
    gate.count = s.rows * Q_DIM;
    check(attn::output_gate(gate, st), "chunk output gate");
    chunk_gemm(d, chunk_dense(d, p + "o_proj", HIDDEN, Q_DIM, kernels::PrefillWeight::Fp8), a.attn, Q_DIM, a.y,
               HIDDEN, s.row_begin, s.rows);
  }
  check(cudaSetDevice(dev0_), "chunk device 0");
}

void Decoder::chunk_moe(int l, int n) {
  const bool balanced = csplit_.on();
  const Shard s0 = shard(0), s1 = shard(1);
  const int parity = l & 1;
  ChunkShard& stage = cshard_[parity];
  check(cudaSetDevice(dev0_), "chunk device 0");
  prof_mark(8);
  // One routing pass per card over its own rows: the router is per row, so the shards' ids are the block's.
  for (int d = 0; d < 2; ++d) {
    const Shard s = d == 0 ? s0 : s1;
    if (s.empty()) continue;
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk router device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    ChunkActs& a = ca_[chunk_set(d)];
    const __nv_bfloat16* router =
        static_cast<const __nv_bfloat16*>(weight_on(d, layer_name(l, "mlp.gate.weight")));
    const std::size_t at = std::size_t(s.row_begin);
    chunk_router_logits_launch(router, a.h2 + at * HIDDEN, a.router_logits + at * attn::ROUTER_EXPERTS, s.rows,
                               st);
    if (d == 0) prof_mark(15);  // [8,15) is the logits kernel; [15,9) the rank sweep
    if (std::getenv("QWEN35MOE_ROUTER_PROF")) {
      std::fprintf(stderr,
                   "[router] l=%d card=%d logits grid=(%d,%d) block=256 rows=%d; select grid=%d block=%d\n", l, d,
                   (attn::ROUTER_EXPERTS + kChunkRouterExpertsPerBlock - 1) / kChunkRouterExpertsPerBlock,
                   (s.rows + kChunkRouterTile - 1) / kChunkRouterTile, s.rows, s.rows, attn::ROUTER_EXPERTS);
    }
    chunk_router_select_kernel<<<s.rows, attn::ROUTER_EXPERTS, 0, st>>>(
        a.router_logits + at * attn::ROUTER_EXPERTS, a.ids + at * TOP_K, a.weights + at * TOP_K);
    check(cudaGetLastError(), "chunk router");
  }

  check(cudaSetDevice(dev0_), "chunk device 0");
  prof_mark(9);
  const bool hop = dev1_ != dev0_;
  if (balanced) {
    // The routed experts need every row on both cards, so the pair swaps its row ranges: the MoE input and its
    // routing first, the merged partial after. Each direction's rows land at the poster's offsets.
    for (int d = 0; d < 2; ++d) {
      const Shard s = d == 0 ? s0 : s1;
      if (s.empty()) continue;
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      ChunkActs& a = ca_[chunk_set(d)];
      const std::size_t at = std::size_t(s.row_begin);
      check(cudaMemcpyAsync(stage.rows[d], a.h2 + at * HIDDEN, std::size_t(s.rows) * HIDDEN * 4,
                            cudaMemcpyDeviceToHost, st),
            "chunk rows out");
      check(cudaMemcpyAsync(stage.ids[d], a.ids + at * TOP_K, std::size_t(s.rows) * TOP_K * 4,
                            cudaMemcpyDeviceToHost, st),
            "chunk ids out");
      check(cudaMemcpyAsync(stage.weights[d], a.weights + at * TOP_K, std::size_t(s.rows) * TOP_K * 4,
                            cudaMemcpyDeviceToHost, st),
            "chunk weights out");
      check(cudaEventRecord(stage.ready_rows[d], st), "chunk rows ready");
    }
    for (int d = 0; d < 2; ++d) {
      const Shard own = d == 0 ? s0 : s1;
      const Shard peer = d == 0 ? s1 : s0;
      if (own.empty() || peer.empty()) continue;
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      ChunkActs& a = ca_[chunk_set(d)];
      const std::size_t at = std::size_t(peer.row_begin);
      check(cudaStreamWaitEvent(st, stage.ready_rows[1 - d], 0), "chunk rows wait");
      check(cudaMemcpyAsync(a.h2 + at * HIDDEN, stage.rows[1 - d], std::size_t(peer.rows) * HIDDEN * 4,
                            cudaMemcpyHostToDevice, st),
            "chunk rows in");
      check(cudaMemcpyAsync(a.ids + at * TOP_K, stage.ids[1 - d], std::size_t(peer.rows) * TOP_K * 4,
                            cudaMemcpyHostToDevice, st),
            "chunk ids in");
      check(cudaMemcpyAsync(a.weights + at * TOP_K, stage.weights[1 - d], std::size_t(peer.rows) * TOP_K * 4,
                            cudaMemcpyHostToDevice, st),
            "chunk weights in");
    }
    check(cudaSetDevice(dev0_), "chunk device 0");
    if (route_log_on_) {
      // The routing log needs every row's logits on card 0. The router is per row, so one pass over the block
      // reproduces the two shards' ids and weights exactly; only the diagnostic pays for it.
      const __nv_bfloat16* router =
          static_cast<const __nv_bfloat16*>(weight_on(0, layer_name(l, "mlp.gate.weight")));
      chunk_router_logits_launch(router, ca_[0].h2, ca_[0].router_logits, n, s_);
      chunk_router_select_kernel<<<n, attn::ROUTER_EXPERTS, 0, s_>>>(ca_[0].router_logits, ca_[0].ids,
                                                                    ca_[0].weights);
      check(cudaGetLastError(), "chunk router log");
      log_route(l, last_pos_ - n + 1, n, ca_[chunk_set(0)].ids, ca_[chunk_set(0)].router_logits);
    }
  } else if (hop) {
    // One card's rows: the whole chunk's MoE input and routing cross to the peer, its expert partial comes back.
    const std::size_t slot_floats = 2 * std::size_t(kPrefillRows) * HIDDEN + 2 * std::size_t(kPrefillRows) * TOP_K;
    float* slot = chunk_pinned_ + std::size_t(parity) * slot_floats;
    float* slot_x = slot;
    int* slot_ids = reinterpret_cast<int*>(slot + std::size_t(kPrefillRows) * HIDDEN);
    float* slot_w = reinterpret_cast<float*>(slot_ids + std::size_t(kPrefillRows) * TOP_K);
    ChunkActs& a = ca_[0];
    const std::size_t row_bytes = std::size_t(n) * HIDDEN * 4;
    const std::size_t row_bytes_h = std::size_t(n) * HIDDEN * 2;
    const std::size_t routing = std::size_t(n) * TOP_K;
    const bool hop_bf16 = chunk_fp4_;
    const int conv_n = n * HIDDEN, conv_b = std::min((conv_n + 255) / 256, 1024);
    if (l >= 2) check(cudaStreamWaitEvent(s_, cev_x_free_[parity], 0), "chunk x free");
    if (hop_bf16) {
      chunk_to_bf16_kernel<<<conv_b, 256, 0, s_>>>(a.h2, static_cast<__nv_bfloat16*>(cm_[0].x_bf), conv_n);
      check(cudaMemcpyAsync(slot_x, cm_[0].x_bf, row_bytes_h, cudaMemcpyDeviceToHost, s_), "chunk x out");
    } else {
      check(cudaMemcpyAsync(slot_x, a.h2, row_bytes, cudaMemcpyDeviceToHost, s_), "chunk x out");
    }
    check(cudaMemcpyAsync(slot_ids, a.ids, routing * 4, cudaMemcpyDeviceToHost, s_), "chunk ids out");
    check(cudaMemcpyAsync(slot_w, a.weights, routing * 4, cudaMemcpyDeviceToHost, s_), "chunk weights out");
    check(cudaEventRecord(cev_x_[parity], s_), "chunk x ready");

    check(cudaSetDevice(dev1_), "chunk device 1");
    check(cudaStreamWaitEvent(s1_, cev_x_[parity], 0), "chunk wait x");
    ChunkMoeCard& c1 = cm_[1];
    if (hop_bf16) {
      check(cudaMemcpyAsync(c1.x_bf, slot_x, row_bytes_h, cudaMemcpyHostToDevice, s1_), "chunk x in");
      chunk_from_bf16_kernel<<<conv_b, 256, 0, s1_>>>(static_cast<const __nv_bfloat16*>(c1.x_bf), c1.peer_x, conv_n);
    } else {
      check(cudaMemcpyAsync(c1.peer_x, slot_x, row_bytes, cudaMemcpyHostToDevice, s1_), "chunk x in");
    }
    check(cudaMemcpyAsync(c1.peer_ids, slot_ids, routing * 4, cudaMemcpyHostToDevice, s1_), "chunk ids in");
    check(cudaMemcpyAsync(c1.peer_weights, slot_w, routing * 4, cudaMemcpyHostToDevice, s1_), "chunk weights in");
    check(cudaEventRecord(cev_x_free_[parity], s1_), "chunk x consumed");
    check(cudaSetDevice(dev0_), "chunk device 0");
    log_route(l, last_pos_ - n + 1, n, a.ids, a.router_logits);
  } else {
    log_route(l, last_pos_ - n + 1, n, ca_[chunk_set(0)].ids, ca_[chunk_set(0)].router_logits);
  }

  prof_mark(13);  // end of the routing exchange: [9,13) is the hop-out
  // The routed experts: every card runs its own experts over the whole chunk, so both start them together.
  for (int d = 0; d < 2; ++d) {
    if (d == 1 && dev1_ == dev0_) continue;
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk moe device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    // The table, the plan and the pair-major scratch are the running card's: under the layer split `d` is a
    // shard index while the card is the layer's owner, so the set index follows the owner (batch_moe's rule).
    ChunkMoeCard& c = cm_[chunk_set(d)];
    kernels::PrefillMoeArgs args;
    args.layers = batch_[chunk_set(d)].layers + std::size_t(l) * EXPERTS;
    args.x = balanced ? ca_[chunk_set(d)].h2 : (d == 0 ? ca_[chunk_set(d)].h2 : c.peer_x);
    args.ids = balanced ? ca_[chunk_set(d)].ids : (d == 0 ? ca_[chunk_set(d)].ids : c.peer_ids);
    args.weights = balanced ? ca_[chunk_set(d)].weights : (d == 0 ? ca_[chunk_set(d)].weights : c.peer_weights);
    args.y = balanced ? ca_[chunk_set(d)].moe : (d == 0 ? ca_[chunk_set(d)].moe : c.peer_y);
    args.scratch_gate = c.gate;
    args.scratch_up = c.up;
    args.scratch_down = c.down;
    args.plan = c.plan;
    args.m = n;
    // The tile's arithmetic follows the layer's expert form: the tp-megatron tables carry the flag on TpLayer,
    // the EP/layer tables on FusedExpertLayer (fused_[d].host is the mirror the batch table copies from). The
    // grouped tile's Fp8Mma arm takes full planes natively (INTER = MOE_INTER is its original EP shape); the
    // SIMT fp8 form remains the megatron default (equal wall time, better numerics — see tp_chunk_moe).
    const bool layer_fp8 = tp_ ? tp_layers_[l].experts_fp8
                               : fused_[0].host[std::size_t(l) * EXPERTS].fp8;
    args.gemm = layer_fp8 ? kernels::PrefillGemm::Fp8Mma
                          : (chunk_fp4_ ? kernels::PrefillGemm::Fp4Mma
                                        : chunk_mma_ ? kernels::PrefillGemm::MmaF16 : kernels::PrefillGemm::Ffma);
    check(kernels::prefill_moe_apply(args, st), "chunk moe");
  }

  check(cudaSetDevice(dev0_), "chunk device 0");
  prof_mark(14);  // end of card 0's expert launches: [13,14) is card 0's expert stage

  if (!balanced && hop) {
    // Card 1 posts its expert partial back. Without this the merge below read a never-written host slot and the
    // chunk silently ran on card 0's experts only; the FP4 activation bound (3e-1) hid it, the lossless form
    // (FP4=0) does not. The slot is double buffered per layer parity, so the post waits for the merge two layers
    // back to have consumed it.
    const std::size_t slot_floats =
        2 * std::size_t(kPrefillRows) * HIDDEN + 2 * std::size_t(kPrefillRows) * TOP_K;
    float* slot = chunk_pinned_ + std::size_t(parity) * slot_floats;
    float* slot_y = slot + std::size_t(kPrefillRows) * HIDDEN + 2 * std::size_t(kPrefillRows) * TOP_K;
    const std::size_t row_bytes = std::size_t(n) * HIDDEN * 4;
    const std::size_t row_bytes_h = std::size_t(n) * HIDDEN * 2;
    const int conv_n = n * HIDDEN, conv_b = std::min((conv_n + 255) / 256, 1024);
    check(cudaSetDevice(dev1_), "chunk device 1");
    if (l >= 2) check(cudaStreamWaitEvent(s1_, cev_y_free_[parity], 0), "chunk y free");
    if (chunk_fp4_) {
      chunk_to_bf16_kernel<<<conv_b, 256, 0, s1_>>>(cm_[1].peer_y, static_cast<__nv_bfloat16*>(cm_[1].y_bf),
                                                    conv_n);
      check(cudaMemcpyAsync(slot_y, cm_[1].y_bf, row_bytes_h, cudaMemcpyDeviceToHost, s1_), "chunk y out");
    } else {
      check(cudaMemcpyAsync(slot_y, cm_[1].peer_y, row_bytes, cudaMemcpyDeviceToHost, s1_), "chunk y out");
    }
    check(cudaEventRecord(cev_y_[parity], s1_), "chunk y ready");
    check(cudaSetDevice(dev0_), "chunk device 0");
  }

  if (balanced) {
    // Each card holds its own experts' output for every row; the other card needs the rows this one owns.
    for (int d = 0; d < 2; ++d) {
      const Shard peer = d == 0 ? s1 : s0;
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      check(cudaMemcpyAsync(stage.partial[d], ca_[d].moe + std::size_t(peer.row_begin) * HIDDEN,
                            std::size_t(peer.rows) * HIDDEN * 4, cudaMemcpyDeviceToHost, st),
            "chunk partial out");
      check(cudaEventRecord(stage.ready_part[d], st), "chunk partial ready");
    }
    for (int d = 0; d < 2; ++d) {
      const Shard own = d == 0 ? s0 : s1;
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      ChunkActs& a = ca_[chunk_set(d)];
      const std::size_t at = std::size_t(own.row_begin);
      check(cudaStreamWaitEvent(st, stage.ready_part[1 - d], 0), "chunk partial wait");
      check(cudaMemcpyAsync(a.moe_peer + at * HIDDEN, stage.partial[1 - d], std::size_t(own.rows) * HIDDEN * 4,
                            cudaMemcpyHostToDevice, st),
            "chunk partial in");
      check(attn::axpy(a.moe + at * HIDDEN, a.moe_peer + at * HIDDEN, 1.0f, own.rows * HIDDEN, st),
            "chunk merge expert partials");
    }
    check(cudaSetDevice(dev0_), "chunk device 0");
  }

  // The shared expert: the same dense tile, one shard a card, then the silu product and the bf16 scalar gate.
  // The tile's weight format follows the checkpoint's dialect per layer (unsloth: fp8 planes + row scales).
  check(cudaSetDevice(dev0_), "chunk device 0");
  prof_mark(10);
  const std::string base = layer_name(l, "mlp.shared_expert.");
  const auto shwt = placed_.at(base + "gate_proj.weight")->bytes == std::uint64_t(SHARED_INTER) * HIDDEN
                      ? kernels::PrefillWeight::Fp8
                      : kernels::PrefillWeight::Nvfp4;
  for (int d = 0; d < 2; ++d) {
    const Shard s = d == 0 ? s0 : s1;
    if (s.empty()) continue;
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    ChunkActs& a = ca_[chunk_set(d)];
    const std::size_t at = std::size_t(s.row_begin);
    chunk_gemm(d, chunk_dense(d, base + "gate_proj", SHARED_INTER, HIDDEN, shwt), a.h2,
               HIDDEN, a.sh, SHARED_INTER, s.row_begin, s.rows);
    chunk_gemm(d, chunk_dense(d, base + "up_proj", SHARED_INTER, HIDDEN, shwt), a.h2,
               HIDDEN, a.su, SHARED_INTER, s.row_begin, s.rows);
    check(kernels::silu_mul_batch(a.sh + at * SHARED_INTER, a.su + at * SHARED_INTER, s.rows * SHARED_INTER, st),
          "chunk shared silu");
    chunk_gemm(d, chunk_dense(d, base + "down_proj", HIDDEN, SHARED_INTER, shwt), a.sh,
               SHARED_INTER, a.shared, HIDDEN, s.row_begin, s.rows);
    chunk_scale_sigmoid_kernel<<<s.rows, 256, 0, st>>>(
        a.shared + at * HIDDEN,
        static_cast<const __nv_bfloat16*>(weight_on(d, layer_name(l, "mlp.shared_expert_gate.weight"))),
        a.h2 + at * HIDDEN, HIDDEN);
    check(cudaGetLastError(), "chunk shared gate");
  }
  check(cudaSetDevice(dev0_), "chunk device 0");
  prof_mark(14);  // [10,14) is the shared expert; the hop merge that follows is [14,11)
  // The hop's return comes after the shared expert on purpose: card 1's partial is on the wire from the moment
  // its experts finish, and the shared expert (independent of `a.moe`, it reads `a.h2` and writes `a.shared`)
  // fills the wait, so the exchange's latency hides behind work instead of stalling the merge.
  if (!balanced && hop) {
    ChunkActs& a = ca_[0];
    const std::size_t slot_floats =
        2 * std::size_t(kPrefillRows) * HIDDEN + 2 * std::size_t(kPrefillRows) * TOP_K;
    float* slot = chunk_pinned_ + std::size_t(parity) * slot_floats;
    float* slot_y = slot + std::size_t(kPrefillRows) * HIDDEN + 2 * std::size_t(kPrefillRows) * TOP_K;
    const std::size_t row_bytes = std::size_t(n) * HIDDEN * 4;
    const std::size_t row_bytes_h = std::size_t(n) * HIDDEN * 2;
    const int conv_n = n * HIDDEN, conv_b = std::min((conv_n + 255) / 256, 1024);
    check(cudaSetDevice(dev0_), "chunk device 0");
    check(cudaStreamWaitEvent(s_, cev_y_[parity], 0), "chunk wait y");
    if (chunk_fp4_) {
      check(cudaMemcpyAsync(cm_[0].y_bf, slot_y, row_bytes_h, cudaMemcpyHostToDevice, s_), "chunk y in");
      chunk_from_bf16_kernel<<<conv_b, 256, 0, s_>>>(static_cast<const __nv_bfloat16*>(cm_[0].y_bf), a.y, conv_n);
    } else {
      check(cudaMemcpyAsync(a.y, slot_y, row_bytes, cudaMemcpyHostToDevice, s_), "chunk y in");
    }
    check(attn::axpy(a.moe, a.y, 1.0f, n * HIDDEN, s_), "chunk merge expert partials");
    check(cudaEventRecord(cev_y_free_[parity], s_), "chunk y consumed");
  }
  check(cudaSetDevice(dev0_), "chunk device 0");
}

void Decoder::chunk_trunk(const int* ids, int n, int pos) {
  if (tp_) {
    tp_chunk_trunk(ids, n, pos);
    return;
  }
  chunk_split_plan(n);
  const bool balanced = csplit_.on();
  const Shard s0 = shard(0), s1 = shard(1);
  // Layer split: the embedding and the seed rows belong to span 0, so the roles start there and every layer
  // moves them to its owner. In the other modes these calls do nothing.
  reseed_span0();
  // The seed set is span 0's: the embedding table lives there and reseed put the roles back on it at the
  // entry. Every stage after it names its set by chunk_set(), which follows the layer's owner.
  ChunkActs& a = ca_[chunk_set(0)];
  check(cudaSetDevice(dev0_), "chunk device 0");
  const __nv_bfloat16* embed =
      static_cast<const __nv_bfloat16*>(ptr("model.language_model.embed_tokens.weight"));
  prof_mark(0);
  if (layer_split_ && layer_pipe_) {
    const int islot = layer_ids_slot_++ & 1;
    if (layer_ids_pending_[islot]) {
      check(cudaEventSynchronize(layer_ids_done_[islot]), "chunk ids slot sync");
      layer_ids_pending_[islot] = false;
    }
    std::memcpy(layer_ids_[islot], ids, std::size_t(n) * 4);
    check(cudaMemcpyAsync(a.dev_ids, layer_ids_[islot], std::size_t(n) * 4, cudaMemcpyHostToDevice, s_),
          "chunk ids in");
    check(cudaEventRecord(layer_ids_done_[islot], s_), "chunk ids done");
    layer_ids_pending_[islot] = true;
  } else {
    check(cudaMemcpyAsync(a.dev_ids, ids, std::size_t(n) * 4, cudaMemcpyHostToDevice, s_), "chunk ids in");
  }
  chunk_embedding_kernel<<<dim3((HIDDEN + kChunkThreads - 1) / kChunkThreads, n), kChunkThreads, 0, s_>>>(
      embed, a.dev_ids, a.x, HIDDEN);
  check(cudaGetLastError(), "chunk embedding");
  chunk_inject_vision();  // no-op on text chunks
  if (balanced) {
    // Card 1's rows of the residual stream start from the same embedding rows; the table stays on card 0.
    const std::size_t at = std::size_t(s1.row_begin);
    const std::size_t bytes = std::size_t(s1.rows) * HIDDEN * 4;
    check(cudaMemcpyAsync(chunk_xstage_, a.x + at * HIDDEN, bytes, cudaMemcpyDeviceToHost, s_), "chunk x out");
    check(cudaEventRecord(cx_embed_, s_), "chunk x ready");
    check(cudaSetDevice(dev1_), "chunk device 1");
    check(cudaStreamWaitEvent(s1_, cx_embed_, 0), "chunk x wait");
    check(cudaMemcpyAsync(ca_[1].x + at * HIDDEN, chunk_xstage_, bytes, cudaMemcpyHostToDevice, s1_), "chunk x in");
    check(cudaSetDevice(dev0_), "chunk device 0");
  }
  const bool skip_attn = std::getenv("QWEN35MOE_SKIP_ATTN") != nullptr;
  const bool skip_moe = std::getenv("QWEN35MOE_SKIP_MOE") != nullptr;

  for (int l = 0; l < LAYERS; ++l) {
    // The layer's owner runs every stage of it, with this chunk's `n` rows of the residual crossing the pinned
    // bridge when the owner changes. The verify-width path does the same at its own width.
    activate_layer(l, n, kChunkResidual);
    if (layer_split_ && std::getenv("QWEN35MOE_LAYERDBG")) {
      int dev = -1;
      check(cudaGetDevice(&dev), "chunk dbg");
      ChunkActs& ad = ca_[chunk_set(0)];
      std::fprintf(stderr, "[c%02d] dev=%d active=%d span=%d/%d x=%p%s h2=%p%s gdn=%p%s conv=%p%s\n", l, dev,
                   active_span_, span_of_[0], span_of_[1], static_cast<void*>(ad.x), pdev(ad.x).c_str(),
                   static_cast<void*>(ad.h2), pdev(ad.h2).c_str(), static_cast<void*>(gdn_state_),
                   pdev(gdn_state_).c_str(), static_cast<void*>(conv_state_), pdev(conv_state_).c_str());
      std::fflush(stderr);
    }
    prof_mark(1);
    for (int d = 0; d < 2; ++d) {
      const Shard s = d == 0 ? s0 : s1;
      if (s.empty()) continue;
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
      ChunkActs& ad = ca_[chunk_set(d)];
      const std::size_t at = std::size_t(s.row_begin);
      chunk_rms_norm_kernel<<<s.rows, kChunkThreads, 0, d == 0 ? s_ : s1_>>>(
          ad.x + at * HIDDEN, chunk_f32(layer_name(l, "input_layernorm.weight"), true, d), ad.h + at * HIDDEN, HIDDEN,
          EPS);
      check(cudaGetLastError(), "chunk input norm");
    }
    check(cudaSetDevice(dev0_), "chunk device 0");
    if (is_full_layer(l) && skip_attn) {
      for (int d = 0; d < 2; ++d) {
        const Shard s = d == 0 ? s0 : s1;
        if (s.empty()) continue;
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
        check(cudaMemsetAsync(ca_[chunk_set(d)].y + std::size_t(s.row_begin) * HIDDEN, 0, std::size_t(s.rows) * HIDDEN * 4,
                              d == 0 ? s_ : s1_),
              "chunk clear y");
      }
      check(cudaSetDevice(dev0_), "chunk device 0");
    } else if (is_full_layer(l)) {
      chunk_full_layer(l, pos, n);
    } else {
      chunk_linear_layer(l, n);
    }
    prof_mark(11);
    for (int d = 0; d < 2; ++d) {
      const Shard s = d == 0 ? s0 : s1;
      if (s.empty()) continue;
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      ChunkActs& ad = ca_[chunk_set(d)];
      const std::size_t at = std::size_t(s.row_begin);
      check(attn::axpy(ad.x + at * HIDDEN, ad.y + at * HIDDEN, 1.0f, s.rows * HIDDEN, st), "chunk residual");
      chunk_rms_norm_kernel<<<s.rows, kChunkThreads, 0, st>>>(
          ad.x + at * HIDDEN, chunk_f32(layer_name(l, "post_attention_layernorm.weight"), true, d),
          ad.h2 + at * HIDDEN, HIDDEN, EPS);
      check(cudaGetLastError(), "chunk post norm");
    }
    check(cudaSetDevice(dev0_), "chunk device 0");
    prof_mark(1);
    if (skip_moe) {
      for (int d = 0; d < 2; ++d) {
        const Shard s = d == 0 ? s0 : s1;
        if (s.empty()) continue;
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
        const cudaStream_t st = d == 0 ? s_ : s1_;
        const std::size_t at = std::size_t(s.row_begin);
        check(cudaMemsetAsync(ca_[chunk_set(d)].moe + at * HIDDEN, 0, std::size_t(s.rows) * HIDDEN * 4, st), "chunk clear moe");
        check(cudaMemsetAsync(ca_[chunk_set(d)].shared + at * HIDDEN, 0, std::size_t(s.rows) * HIDDEN * 4, st),
              "chunk clear shared");
      }
      check(cudaSetDevice(dev0_), "chunk device 0");
    } else {
      chunk_moe(l, n);
    }
    prof_mark(11);
    for (int d = 0; d < 2; ++d) {
      const Shard s = d == 0 ? s0 : s1;
      if (s.empty()) continue;
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "chunk device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      ChunkActs& ad = ca_[chunk_set(d)];
      const std::size_t at = std::size_t(s.row_begin);
      check(attn::axpy(ad.x + at * HIDDEN, ad.moe + at * HIDDEN, 1.0f, s.rows * HIDDEN, st), "chunk moe residual");
      check(attn::axpy(ad.x + at * HIDDEN, ad.shared + at * HIDDEN, 1.0f, s.rows * HIDDEN, st),
            "chunk shared residual");
    }
    check(cudaSetDevice(dev0_), "chunk device 0");
  }

  // Card 1's rows of the residual stream come back, so the final norm and the head read one block on card 0.
  if (balanced) {
    const std::size_t at = std::size_t(s1.row_begin);
    const std::size_t bytes = std::size_t(s1.rows) * HIDDEN * 4;
    check(cudaSetDevice(dev1_), "chunk device 1");
    check(cudaMemcpyAsync(chunk_xstage_, ca_[1].x + at * HIDDEN, bytes, cudaMemcpyDeviceToHost, s1_), "chunk x back");
    check(cudaEventRecord(cx_gather_, s1_), "chunk x back ready");
    check(cudaSetDevice(dev0_), "chunk device 0");
    check(cudaStreamWaitEvent(s_, cx_gather_, 0), "chunk x back wait");
    check(cudaMemcpyAsync(a.x + at * HIDDEN, chunk_xstage_, bytes, cudaMemcpyHostToDevice, s_), "chunk x back in");
  }
  // The pipeline's end is span 0 under the layer split (the head and the MTP block live on the primary card,
  // where the drafter borrows them - placement.cpp): hop the tail residual back before the final norm and
  // head. Outside the layer split this call is a no-op.
  activate_layer(LAYERS, n, kChunkResidual);
  // The trunk's tail runs on the end's card: the final norm and the head read one block there.
  ChunkActs& out = ca_[chunk_set(0)];
  prof_mark(12);
  chunk_rms_norm_kernel<<<n, kChunkThreads, 0, s_>>>(out.x, f32("model.language_model.norm.weight", true), out.h,
                                                   HIDDEN, EPS);
  check(cudaGetLastError(), "chunk final norm");
  prof_mark(12);
  prof_flush();
}

// ---- the same chunk under tensor parallel ---------------------------------------------------------------
//
// Every dense projection is each span's column plane, so a chunk is one GEMM per span and one ring round of n
// rows per group. The two serial stages keep their sub-blocks on both cards: the recurrence advances one
// sub-block at a time on each span's own state, and the mixer runs per sub-block so that a chunk's attention is
// causal within itself.
void Decoder::megatron_ensure_experts() {
  if (meg_experts_[0] != nullptr) return;
  int current = dev0_;
  check(cudaGetDevice(&current), "meg experts device");
  std::vector<kernels::BatchExpertBlock> table(std::size_t(LAYERS) * EXPERTS);
  for (int d = 0; d < 2; ++d) {
    for (int l = 0; l < LAYERS; ++l) {
      const TpExpertBlock& b = tp_layers_[l].experts[d];
      for (int e = 0; e < EXPERTS; ++e) {
        const std::string ebase = layer_name(l, "mlp.experts.") + std::to_string(e) + ".";
        kernels::BatchExpertBlock& blk = table[std::size_t(l) * EXPERTS + std::size_t(e)];
        blk.w_base = b.base;
        blk.s_base = b.base;
        blk.stride_bytes = b.stride;
        blk.scale_stride_bytes = b.stride;
        blk.gate_w = b.gate_w;
        blk.up_w = b.up_w;
        blk.down_w = b.down_w;
        blk.gate_s = b.gate_s;
        blk.up_s = b.up_s;
        blk.down_s = b.down_s;
        blk.gate_scale2 = scalar(ebase + "gate_proj.weight_scale_2", 1.0f);
        blk.up_scale2 = scalar(ebase + "up_proj.weight_scale_2", 1.0f);
        blk.down_scale2 = scalar(ebase + "down_proj.weight_scale_2", 1.0f);
      }
    }
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg experts alloc");
    const std::size_t bytes = table.size() * sizeof(kernels::BatchExpertBlock);
    meg_experts_[d] = static_cast<kernels::BatchExpertBlock*>(alloc(bytes));
    check(cudaMemcpy(meg_experts_[d], table.data(), bytes, cudaMemcpyHostToDevice), "meg experts copy");
  }
  check(cudaSetDevice(current), "meg experts restore");
}

void Decoder::tp_chunk_linear_layer(int l, int n, int set, int phase) {
  // PR-2b-2-ii: a per-call view over the active act set; the body's `ca_[d]` reads resolve through it, so the
  // megatron and non-megatron branches need no per-site threading (set is 0 outside the overlap path anyway).
  struct ActsView {
    ChunkActs* s[2];
    ChunkActs& operator[](int d) const { return *s[d]; }
  } ca_{ { &chunk_acts(0, set), &chunk_acts(1, set) } };
  (void)ca_;
  const TpLayer& t = tp_layers_[l];
  const auto view = [](const TpMatmul& m, int d, bool local_x = false) {
    ChunkDense c;
    c.w = m.w[d];
    c.s = m.s[d];
    c.scale = m.scale;
    c.row_scales = m.row_scales[d];
    c.rows = m.output ? m.out_rows[d] : m.rows;
    c.cols = m.span_cols[d];
    c.begin = local_x ? 0 : m.span_begin[d];
    c.type = m.nvfp4() ? kernels::PrefillWeight::Nvfp4 : kernels::PrefillWeight::Fp8;
    return c;
  };
  int slot = 0;
  for (int i = 0; i < l; ++i) slot += is_full_layer(i) ? 0 : 1;

  if (tp_megatron_) {
    constexpr int kHalfConv = LIN_CONV_DIM / 2;
    constexpr int kHalfV = LIN_VALUE_DIM_TOT / 2;
    constexpr int kHalfKH = LIN_KEY_HEADS / 2;
    constexpr int kHalfVH = LIN_VALUE_HEADS / 2;
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg chunk linear");
      const cudaStream_t st = d == 0 ? (phase == 1 ? s2_ : s_) : (phase == 1 ? s3_ : s1_);
      ChunkActs& a = ca_[d];
      if (phase == 0) tp_sub_mark(d, l, 7);  // mixer section opens (diagnostics stay on the primary timeline)
      if (phase == 2) tp_sub_mark(d, l, 0);  // B's join is the primary timeline's in-proj-done witness
      if (phase != 2) {
        chunk_gemm(d, view(t.in_qkv, d, true), a.h, HIDDEN, a.qkv, kHalfConv, 0, n, st);
        chunk_gemm(d, view(t.in_z, d, true), a.h, HIDDEN, a.z, kHalfV, 0, n, st);
        ChunkDense small;
        small.w = t.in_a[d];
        small.rows = kHalfVH;
        small.cols = HIDDEN;
        small.type = kernels::PrefillWeight::Bf16;
        chunk_gemm(d, small, a.h, HIDDEN, a.a, kHalfVH, 0, n, st);
        small.w = t.in_b[d];
        chunk_gemm(d, small, a.h, HIDDEN, a.b, kHalfVH, 0, n, st);
        if (phase != 1) tp_sub_mark(d, l, 0);  // in_proj gemms done
      }
      if (phase == 1) continue;  // A's share of layer 0 ends with the in_proj gemms

      float* conv_hist = acts_[d].conv_state + std::size_t(slot) * (CONV_K - 1) * LIN_CONV_DIM;
      chunk_conv_kernel<<<(kHalfConv + kChunkThreads - 1) / kChunkThreads, kChunkThreads, 0, st>>>(
          a.qkv, t.conv_w[d], conv_hist, a.qkv2, kHalfConv, n);
      const int gate_count = n * kHalfVH;
      chunk_gates_kernel<<<(gate_count + 127) / 128, 128, 0, st>>>(a.a, a.b, t.dt_bias[d], t.a_log[d], a.beta, a.g,
                                                                   kHalfVH, gate_count);
      chunk_gather_kernel<<<(n * kHalfConv + 255) / 256, 256, 0, st>>>(
          a.qkv2, a.q_lin, a.k_lin, a.v_lin, kHalfKH, LIN_KEY_DIM, kHalfVH, LIN_VALUE_DIM, n, grouped_qkv_);
      check(cudaGetLastError(), "meg chunk gdn rows");
      tp_sub_mark(d, l, 1);  // conv+gates+gather done
      kernels::GdnStepsArgs step;
      step.q = a.q_lin;
      step.k = a.k_lin;
      step.v = a.v_lin;
      step.beta = a.beta;
      step.g = a.g;
      step.state = acts_[d].gdn_state + std::size_t(slot) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM;
      step.out = a.gout;
      step.v_heads = kHalfVH;
      // Launches of at most GDN_CHUNK_MAX rows with the state carried in place (stream order on st); a
      // chunk wider than the ceiling is several WY launches, not a fallback to the slow scan.
      for (int t = 0; t < n; t += kernels::GDN_CHUNK_MAX) {
        const int rows = std::min(kernels::GDN_CHUNK_MAX, n - t);
        if (chunk_gdn_scan_) {
          kernels::GdnStepsArgs wide = step;
          wide.q = a.q_lin + std::size_t(t) * (LIN_KEY_DIM_TOT / 2);
          wide.k = a.k_lin + std::size_t(t) * (LIN_KEY_DIM_TOT / 2);
          wide.v = a.v_lin + std::size_t(t) * kHalfV;
          wide.beta = a.beta + std::size_t(t) * kHalfVH;
          wide.g = a.g + std::size_t(t) * kHalfVH;
          wide.out = a.gout + std::size_t(t) * kHalfV;
          wide.n = rows;
          check(kernels::gdn_recurrent_chunk(wide, st), "meg chunk gdn");
          continue;
        }
        for (int t0 = t; t0 < t + rows; t0 += kernels::BATCH_MAX) {
          kernels::GdnStepsArgs sub = step;
          sub.q = a.q_lin + std::size_t(t0) * (LIN_KEY_DIM_TOT / 2);
          sub.k = a.k_lin + std::size_t(t0) * (LIN_KEY_DIM_TOT / 2);
          sub.v = a.v_lin + std::size_t(t0) * kHalfV;
          sub.beta = a.beta + std::size_t(t0) * kHalfVH;
          sub.g = a.g + std::size_t(t0) * kHalfVH;
          sub.out = a.gout + std::size_t(t0) * kHalfV;
          sub.n = std::min<int>(kernels::BATCH_MAX, t + rows - t0);
          check(kernels::gdn_recurrent_steps(sub, st), "meg chunk gdn steps");
        }
      }
      tp_sub_mark(d, l, 2);  // recurrence done
      chunk_gated_norm_kernel<<<n * kHalfVH, 128, 0, st>>>(a.gout, a.z, t.gdn_norm[d], LIN_VALUE_DIM, EPS);
      check(cudaGetLastError(), "meg chunk gdn norm");
      chunk_gemm(d, view(t.out_proj, d, true), a.gout, kHalfV, a.y, HIDDEN, 0, n);
      tp_sub_mark(d, l, 3);  // norm + o_proj done
    }
    if (phase == 1) return;  // A's share ends at the in_proj gemms; the y round belongs to B
    float* y[2] = {ca_[0].y, ca_[1].y};
    tp_batch_round(y, n * HIDDEN);
    return;
  }

  for (int d = 0; d < 2; ++d) {
    chunk_gemm(d, view(t.in_qkv, d), ca_[d].h, HIDDEN, ca_[d].qkv, LIN_CONV_DIM, 0, n);
  }
  float* qkv[2] = {ca_[0].qkv, ca_[1].qkv};
  tp_batch_round(qkv, n * LIN_CONV_DIM, 1);
  for (int d = 0; d < 2; ++d) {
    chunk_gemm(d, view(t.in_z, d), ca_[d].h, HIDDEN, ca_[d].z, LIN_VALUE_DIM_TOT, 0, n);
  }
  float* z[2] = {ca_[0].z, ca_[1].z};
  tp_batch_round(z, n * LIN_VALUE_DIM_TOT, 1);

  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp chunk device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    ChunkActs& a = ca_[d];
    ChunkDense small;
    small.w = t.in_a[d];
    small.rows = LIN_VALUE_HEADS;
    small.cols = HIDDEN;
    small.type = kernels::PrefillWeight::Bf16;
    chunk_gemm(d, small, a.h, HIDDEN, a.a, LIN_VALUE_HEADS, 0, n);
    small.w = t.in_b[d];
    chunk_gemm(d, small, a.h, HIDDEN, a.b, LIN_VALUE_HEADS, 0, n);

    float* conv_hist = acts_[d].conv_state + std::size_t(slot) * (CONV_K - 1) * LIN_CONV_DIM;
    chunk_conv_kernel<<<(LIN_CONV_DIM + kChunkThreads - 1) / kChunkThreads, kChunkThreads, 0, st>>>(
        a.qkv, t.conv_w[d], conv_hist, a.qkv2, LIN_CONV_DIM, n);
    const int gate_count = n * LIN_VALUE_HEADS;
    chunk_gates_kernel<<<(gate_count + 127) / 128, 128, 0, st>>>(a.a, a.b, t.dt_bias[d], t.a_log[d], a.beta, a.g,
                                                                LIN_VALUE_HEADS, gate_count);
    const int per_row = 2 * LIN_KEY_DIM_TOT + LIN_VALUE_DIM_TOT;
    chunk_gather_kernel<<<(n * per_row + 255) / 256, 256, 0, st>>>(
        a.qkv2, a.q_lin, a.k_lin, a.v_lin, LIN_KEY_HEADS, LIN_KEY_DIM, LIN_VALUE_HEADS, LIN_VALUE_DIM, n,
        grouped_qkv_);
    check(cudaGetLastError(), "tp chunk gdn rows");
    chunk_gdn_steps(l, n, acts_[d].gdn_state + std::size_t(slot) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM,
                    a.q_lin, a.k_lin, a.v_lin, a.beta, a.g, a.gout, st);
    chunk_gated_norm_kernel<<<n * LIN_VALUE_HEADS, 128, 0, st>>>(a.gout, a.z, t.gdn_norm[d], LIN_VALUE_DIM, EPS);
    check(cudaGetLastError(), "tp chunk gdn norm");
  }
  for (int d = 0; d < 2; ++d) {
    chunk_gemm(d, view(t.out_proj, d), ca_[d].gout, LIN_VALUE_DIM_TOT, ca_[d].y, HIDDEN, 0, n);
  }
  float* y[2] = {ca_[0].y, ca_[1].y};
  tp_batch_round(y, n * HIDDEN);
}

void Decoder::tp_chunk_full_layer(int l, int pos, int n, int set) {
  // PR-2b-2-ii: the same act-set view as tp_chunk_linear_layer.
  struct ActsView {
    ChunkActs* s[2];
    ChunkActs& operator[](int d) const { return *s[d]; }
  } ca_{ { &chunk_acts(0, set), &chunk_acts(1, set) } };
  const TpLayer& t = tp_layers_[l];
  const KvBands& bands = kv_bands_[l / FULL_ATTENTION_INTERVAL];
  if (tp_megatron_) {
    const auto mview = [&](const TpMatmul& m, int d, bool local_x = false) {
      ChunkDense c;
      c.w = m.w[d];
      c.s = m.s[d];
      c.scale = m.scale;
      c.row_scales = m.row_scales[d];
      c.rows = m.output ? m.out_rows[d] : m.rows;
      c.cols = m.span_cols[d];
      c.begin = local_x ? 0 : m.span_begin[d];
      c.type = m.nvfp4() ? kernels::PrefillWeight::Nvfp4 : kernels::PrefillWeight::Fp8;
      return c;
    };
    constexpr int per_card = HEADS / 2;
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg chunk full");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      ChunkActs& a = ca_[d];
      const KvBand& band = bands.bands[d];
      tp_sub_mark(d, l, 7);  // mixer section opens
      chunk_gemm(d, mview(t.q_proj, d, true), a.h, HIDDEN, a.qgate + std::size_t(d) * (Q_PROJ_ROWS / 2), Q_PROJ_ROWS,
                 0, n);
      chunk_gemm(d, mview(t.k_proj, d, true), a.h, HIDDEN, a.k + std::size_t(d) * (KV_DIM / 2), KV_DIM, 0, n);
      chunk_gemm(d, mview(t.v_proj, d, true), a.h, HIDDEN, a.v + std::size_t(d) * (KV_DIM / 2), KV_DIM, 0, n);
      tp_sub_mark(d, l, 0);  // qkv gemms done
      const int split_total = n * per_card * HEAD_DIM;
      megatron_split_q_gate_rows_kernel<<<(split_total + 255) / 256, 256, 0, st>>>(a.qgate, a.q, a.gate, n, per_card,
                                                                                   d * per_card);
      megatron_rope_chunk_kernel<<<dim3(per_card + 1, n), HEAD_DIM, 0, st>>>(
          a.q, a.k, t.q_norm[d], t.k_norm[d], pos, EPS, d * per_card, per_card, d, 1,
          chunk_mrope_ ? a.pos_t : nullptr, chunk_mrope_ ? a.pos_h : nullptr, chunk_mrope_ ? a.pos_w : nullptr);
      check(cudaGetLastError(), "meg chunk qk norm rope");
      tp_sub_mark(d, l, 1);  // split+rope done
      if (chunk_attn_flash_ && n >= kernels::PREFILL_TILE_Q) {
        const Mixer m{a.q, a.k, a.v, a.attn, nullptr};
        chunk_attention_flash(m, pos, n, band, 1, d, d * per_card, per_card, chunk_partial_[d], st);
      } else {
        for (int r = 0; r < n; r += kernels::BATCH_MAX) {
          const int rows = std::min<int>(kernels::BATCH_MAX, n - r);
          kernels::BatchAttnArgs dec;
          dec.q = a.q + std::size_t(r) * Q_DIM;
          dec.k_new = a.k + std::size_t(r) * KV_DIM;
          dec.v_new = a.v + std::size_t(r) * KV_DIM;
          dec.k_cache = band.k;
          dec.v_cache = band.v;
          dec.kv_type_k = kv_type_k_;
          dec.kv_type_v = kv_type_v_;
          dec.out = a.attn + std::size_t(r) * Q_DIM;
          dec.pos0 = pos + r;
          dec.max_pos = bands.max_pos;
          dec.pos_begin = band.pos_begin;
          dec.cache_rows = band.pos_end - band.pos_begin;
          dec.kv_heads = 1;
          dec.kv_head_base = d;
          dec.head_begin = d * per_card;
          dec.head_count = per_card;
          dec.partial = tb_[d].partial;
          dec.splits = splits_at(pos + n - 1);
          dec.n = rows;
          check(kernels::batch_attention_split(dec, st), "meg chunk head split");
          check(kernels::batch_attention_combine(dec, st), "meg chunk head combine");
        }
      }
      tp_output_gate_rows_kernel<<<dim3((per_card * HEAD_DIM + 255) / 256, n), 256, 0, st>>>(
          a.attn, a.gate, per_card * HEAD_DIM, Q_DIM, d * per_card * HEAD_DIM);
      check(cudaGetLastError(), "meg chunk output gate");
      tp_sub_mark(d, l, 2);  // attention done
      chunk_gemm(d, mview(t.o_proj, d), a.attn, Q_DIM, a.y, HIDDEN, 0, n);
      tp_sub_mark(d, l, 3);  // gate + o_proj done
    }
    float* y[2] = {ca_[0].y, ca_[1].y};
    tp_batch_round(y, n * HIDDEN);
    return;
  }
  const auto view = [&](const TpMatmul& m, int d) {
    ChunkDense c;
    c.w = m.w[d];
    c.s = m.s[d];
    c.scale = m.scale;
    c.row_scales = m.row_scales[d];
    c.rows = m.rows;
    c.cols = m.span_cols[d];
    c.begin = m.span_begin[d];
    c.type = m.nvfp4() ? kernels::PrefillWeight::Nvfp4 : kernels::PrefillWeight::Fp8;
    return c;
  };

  for (int d = 0; d < 2; ++d) {
    chunk_gemm(d, view(t.q_proj, d), ca_[d].h, HIDDEN, ca_[d].qgate, Q_PROJ_ROWS, 0, n);
  }
  float* qgate[2] = {ca_[0].qgate, ca_[1].qgate};
  tp_batch_round(qgate, n * Q_PROJ_ROWS, 2);
  for (int d = 0; d < 2; ++d) {
    chunk_gemm(d, view(t.k_proj, d), ca_[d].h, HIDDEN, ca_[d].k, KV_DIM, 0, n);
  }
  float* knew[2] = {ca_[0].k, ca_[1].k};
  tp_batch_round(knew, n * KV_DIM, 2);
  for (int d = 0; d < 2; ++d) {
    chunk_gemm(d, view(t.v_proj, d), ca_[d].h, HIDDEN, ca_[d].v, KV_DIM, 0, n);
  }
  float* vnew[2] = {ca_[0].v, ca_[1].v};
  tp_batch_round(vnew, n * KV_DIM, 2);

  if (tp_head_split_) {
    const int per_card = HEADS / 2;
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp chunk mixer");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      ChunkActs& a = ca_[d];
      const KvBand& band = bands.bands[d];
      attn::SplitQGateArgs split;
      split.qgate = a.qgate;
      split.q = a.q;
      split.gate = a.gate;
      split.heads = n * HEADS;
      split.head_dim = HEAD_DIM;
      check(attn::split_q_gate(split, st), "tp chunk split q gate");
      chunk_rope_kernel<<<dim3(HEADS + KV_HEADS, n), HEAD_DIM, 0, st>>>(a.q, a.k, t.q_norm[d], t.k_norm[d], pos,
                                                                      EPS,
                                                                      chunk_mrope_ ? a.pos_t : nullptr,
                                                                      chunk_mrope_ ? a.pos_h : nullptr,
                                                                      chunk_mrope_ ? a.pos_w : nullptr);
      check(cudaGetLastError(), "tp chunk qk norm rope");
      if (chunk_attn_flash_ && n >= kernels::PREFILL_TILE_Q) {
        // One KV head over the whole position range on this card, the eight query heads that group onto it: the
        // whole chunk in one pass, nothing crosses the link.
        const Mixer m{a.q, a.k, a.v, a.attn, nullptr};
        chunk_attention_flash(m, pos, n, band, 1, d, d * per_card, per_card, chunk_partial_[d], st);
      } else {
        for (int r = 0; r < n; r += kernels::BATCH_MAX) {
          const int rows = std::min<int>(kernels::BATCH_MAX, n - r);
          kernels::BatchAttnArgs dec;
          dec.q = a.q + std::size_t(r) * Q_DIM;
          dec.k_new = a.k + std::size_t(r) * KV_DIM;
          dec.v_new = a.v + std::size_t(r) * KV_DIM;
          dec.k_cache = band.k;
          dec.v_cache = band.v;
          dec.kv_type_k = kv_type_k_;
          dec.kv_type_v = kv_type_v_;
          dec.out = a.attn + std::size_t(r) * Q_DIM;
          dec.pos0 = pos + r;
          dec.max_pos = bands.max_pos;
          dec.pos_begin = band.pos_begin;
          dec.cache_rows = band.pos_end - band.pos_begin;
          dec.kv_heads = 1;
          dec.kv_head_base = d;
          dec.head_begin = d * per_card;
          dec.head_count = per_card;
          dec.partial = tb_[d].partial;
          dec.splits = splits_at(pos + n - 1);
          dec.n = rows;
          check(kernels::batch_attention_split(dec, st), "tp chunk head split");
          check(kernels::batch_attention_combine(dec, st), "tp chunk head combine");
        }
      }
      tp_output_gate_rows_kernel<<<dim3((per_card * HEAD_DIM + 255) / 256, n), 256, 0, st>>>(
          a.attn, a.gate, per_card * HEAD_DIM, Q_DIM, d * per_card * HEAD_DIM);
      check(cudaGetLastError(), "tp chunk output gate");
    }
  } else {
    check(cudaSetDevice(dev0_), "tp chunk mixer");
    ChunkActs& a = ca_[0];
    const KvBand& band = bands.bands[0];
    attn::SplitQGateArgs split;
    split.qgate = a.qgate;
    split.q = a.q;
    split.gate = a.gate;
    split.heads = n * HEADS;
    split.head_dim = HEAD_DIM;
    check(attn::split_q_gate(split, s_), "tp chunk split q gate");
    chunk_rope_kernel<<<dim3(HEADS + KV_HEADS, n), HEAD_DIM, 0, s_>>>(a.q, a.k, t.q_norm[0], t.k_norm[0], pos, EPS,
                                                                     chunk_mrope_ ? a.pos_t : nullptr,
                                                                     chunk_mrope_ ? a.pos_h : nullptr,
                                                                     chunk_mrope_ ? a.pos_w : nullptr);
    check(cudaGetLastError(), "tp chunk qk norm rope");
    if (chunk_attn_flash_ && n >= kernels::PREFILL_TILE_Q) {
      // The cache stayed whole on card 0, so both KV heads are here and the mixer writes every query head.
      const Mixer m{a.q, a.k, a.v, a.attn, nullptr};
      chunk_attention_flash(m, pos, n, band, KV_HEADS, 0, 0, HEADS, chunk_partial_[0], s_);
    } else {
      for (int r = 0; r < n; r += kernels::BATCH_MAX) {
        const int rows = std::min<int>(kernels::BATCH_MAX, n - r);
        kernels::BatchAttnArgs dec;
        dec.q = a.q + std::size_t(r) * Q_DIM;
        dec.k_new = a.k + std::size_t(r) * KV_DIM;
        dec.v_new = a.v + std::size_t(r) * KV_DIM;
        dec.k_cache = band.k;
        dec.v_cache = band.v;
        dec.kv_type_k = kv_type_k_;
        dec.kv_type_v = kv_type_v_;
        dec.out = a.attn + std::size_t(r) * Q_DIM;
        dec.pos0 = pos + r;
        dec.max_pos = bands.max_pos;
        dec.pos_begin = band.pos_begin;
        dec.cache_rows = band.pos_end - band.pos_begin;
        dec.kv_heads = KV_HEADS;
        dec.kv_head_base = 0;
        dec.head_begin = 0;
        dec.head_count = HEADS;
        dec.partial = tb_[0].partial;
        dec.splits = splits_at(pos + n - 1);
        dec.n = rows;
        check(kernels::batch_attention(dec, s_), "tp chunk attention");
      }
    }
    attn::OutputGateArgs gate;
    gate.x = a.attn;
    gate.gate = a.gate;
    gate.count = n * Q_DIM;
    check(attn::output_gate(gate, s_), "tp chunk output gate");
    float* attn[2] = {ca_[0].attn, ca_[1].attn};
    tp_batch_broadcast(attn, n * Q_DIM);
  }

  for (int d = 0; d < 2; ++d) {
    chunk_gemm(d, view(t.o_proj, d), ca_[d].attn, Q_DIM, ca_[d].y, HIDDEN, 0, n);
  }
  float* y[2] = {ca_[0].y, ca_[1].y};
  tp_batch_round(y, n * HIDDEN);
}

void Decoder::tp_chunk_moe(int l, int n, int set) {
  // PR-2b-2-ii: the same act-set view as tp_chunk_linear_layer.
  struct ActsView {
    ChunkActs* s[2];
    ChunkActs& operator[](int d) const { return *s[d]; }
  } ca_{ { &chunk_acts(0, set), &chunk_acts(1, set) } };
  if (tp_megatron_) {
    const TpLayer& t = tp_layers_[l];
    const auto view = [](const TpMatmul& m, int d, bool local_x = false) {
      ChunkDense c;
      c.w = m.w[d];
      c.s = m.s[d];
      c.scale = m.scale;
      c.row_scales = m.row_scales[d];
      c.rows = m.output ? m.out_rows[d] : m.rows;
      c.cols = m.span_cols[d];
      c.begin = local_x ? 0 : m.span_begin[d];
      c.type = m.nvfp4() ? kernels::PrefillWeight::Nvfp4 : kernels::PrefillWeight::Fp8;
      return c;
    };
    constexpr int kHalfInter = MOE_INTER / 2;
    constexpr int kHalfShared = SHARED_INTER / 2;
    // The SIMT sub-block A/B pin (PR-1'): the grouped QMMA tile is the default (equal wall time, and it
    // passes the strict chunk-vs-token parity gate the SIMT form fails); this pin restores the pre-PR form.
    const bool fp8_simt = std::getenv("QWEN35MOE_CHUNK_FP8SIMT") != nullptr;
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg chunk moe");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      ChunkActs& a = ca_[d];
      ChunkMoeCard& cm = cm_[d];
      const __nv_bfloat16* router = reinterpret_cast<const __nv_bfloat16*>(t.router[d]);
      chunk_router_logits_launch(router, a.h2, a.router_logits, n, st);
      chunk_router_select_kernel<<<n, attn::ROUTER_EXPERTS, 0, st>>>(a.router_logits, a.ids, a.weights);
      check(cudaGetLastError(), "meg chunk router");
      if (d == 0) log_route(l, last_pos_ - n + 1, n, a.ids, a.router_logits);
      tp_sub_mark(d, l, 4);  // router done

      if (t.experts_fp8) {
        // FP8 experts (the unsloth export's layers 32+). PR-1' (P-20261207-02): the grouped QMMA tile is the
        // default. Measured against the SIMT sub-block form it replaces: identical wall time @105k (274.14
        // against 274.37 ms/block — the nsys kernel-total share that scoped this as a 40% lever was
        // concurrency double-counting, R-20261207-01 §2), and the tile PASSES the strict chunk-vs-token
        // parity gate at 4096 where the SIMT form fails it (RC 0 against 1): its e4m3 activation rung is the
        // same class the nvfp4 layers already ship by default, and lands closer to the per-token reference
        // than the SIMT's fp32-activation storm of 768 launches per block. QWEN35MOE_CHUNK_FP8SIMT=1 pins
        // the old form as the A/B. Without the FP8 MMA arm (QWEN35MOE_PREFILL_FP8MMA=0) SIMT is the only
        // correct reader.
        if (chunk_fp8mma_ && !fp8_simt) {
          kernels::PrefillMoeArgs ma;
          ma.layers = meg_experts_[d] + std::size_t(l) * EXPERTS;
          ma.x = a.h2;
          ma.ids = a.ids;
          ma.weights = a.weights;
          ma.y = a.moe;
          ma.scratch_gate = cm.gate;
          ma.scratch_up = cm.up;
          ma.scratch_down = cm.down;
          ma.plan = cm.plan;
          ma.m = n;
          ma.gemm = kernels::PrefillGemm::Fp8Mma;
          ma.inter_dim = kHalfInter;
          check(kernels::prefill_moe_apply(ma, st), "meg chunk fp8 prefill moe");
        } else {
        const TpExpertBlock& b = t.experts[d];
        constexpr int kSub = 8;
        const int groups = (b.row_count + kGateUpRowsPerBlock - 1) / kGateUpRowsPerBlock;
        for (int t0 = 0; t0 < n; t0 += kSub) {
          const int ns = std::min(kSub, n - t0);
          SplitRowsArgs ea;
          ea.w_base = b.base;
          ea.stride = b.stride;
          ea.gate_w = b.gate_w;
          ea.up_w = b.up_w;
          ea.gate_s = b.gate_s;
          ea.up_s = b.up_s;
          ea.scale2 = acts_[d].scale2 + std::size_t(l) * EXPERTS * 3;
          ea.fp8 = true;
          ea.x = a.h2 + std::size_t(t0) * HIDDEN;
          ea.ids = a.ids + std::size_t(t0) * TOP_K;
          ea.weights = a.weights + std::size_t(t0) * TOP_K;
          ea.gate = cm.gate;
          ea.x_stride = HIDDEN;
          ea.gate_stride = 2 * TOP_K * b.row_count;
          ea.cols = b.gate_cols;
          ea.row_begin = b.row_begin;
          ea.row_count = b.row_count;
          ea.fuse_silu = false;
          ea.n = ns;
          split_gate_up_rows_kernel<<<TOP_K * groups, kExpertThreads, 0, st>>>(ea);
          check(cudaGetLastError(), "meg chunk fp8 gate/up");
          check(kernels::silu_mul_batch(cm.gate, cm.gate + TOP_K * b.row_count, ns * TOP_K * b.row_count, st),
                "meg chunk fp8 silu");
          SplitRowsArgs da;
          da.w_base = b.base;
          da.stride = b.stride;
          da.down_w = b.down_w;
          da.down_s = b.down_s;
          da.scale2 = acts_[d].scale2 + std::size_t(l) * EXPERTS * 3;
          da.fp8 = true;
          da.ids = a.ids + std::size_t(t0) * TOP_K;
          da.weights = a.weights + std::size_t(t0) * TOP_K;
          da.h = cm.gate;
          da.gate_stride = 2 * TOP_K * b.row_count;
          da.h_stride = b.row_count;
          da.h_begin = 0;  // the products above are span-local: this card's inter columns start at 0
          da.down = a.moe + std::size_t(t0) * HIDDEN;
          da.down_stride = HIDDEN;
          da.down_begin = 0;
          da.down_count = HIDDEN;
          da.cols = b.down_cols;
          da.n = ns;
          split_down_rows_kernel<<<HIDDEN / kDownRowsPerBlock, kExpertThreads, 0, st>>>(da);
          check(cudaGetLastError(), "meg chunk fp8 down");
        }
        }
      } else {
      kernels::PrefillMoeArgs ma;
      ma.layers = meg_experts_[d] + std::size_t(l) * EXPERTS;
      ma.x = a.h2;
      ma.ids = a.ids;
      ma.weights = a.weights;
      ma.y = a.moe;
      ma.scratch_gate = cm.gate;
      ma.scratch_up = cm.up;
      ma.scratch_down = cm.down;
      ma.plan = cm.plan;
      ma.m = n;
      ma.gemm = !chunk_mma_ ? kernels::PrefillGemm::Ffma
              : chunk_fp4_  ? kernels::PrefillGemm::Fp4Mma
                            : kernels::PrefillGemm::MmaF16;
      ma.inter_dim = kHalfInter;
      check(kernels::prefill_moe_apply(ma, st), "meg chunk prefill moe");
      }

      tp_sub_mark(d, l, 5);  // routed experts done
      chunk_gemm(d, view(t.shared_gate, d, true), a.h2, HIDDEN, a.sh, kHalfShared, 0, n);
      chunk_gemm(d, view(t.shared_up, d, true), a.h2, HIDDEN, a.su, kHalfShared, 0, n);
      check(kernels::silu_mul_batch(a.sh, a.su, n * kHalfShared, st), "meg chunk shared silu");
      chunk_gemm(d, view(t.shared_down, d, true), a.sh, kHalfShared, a.shared, HIDDEN, 0, n);
      chunk_scale_sigmoid_kernel<<<n, 256, 0, st>>>(a.shared, t.shared_gate_w[d], a.h2, HIDDEN);
      check(cudaGetLastError(), "meg chunk shared gate");
      check(attn::axpy(a.moe, a.shared, 1.0f, n * HIDDEN, st), "meg chunk moe+shared fuse");
      tp_sub_mark(d, l, 6);  // shared expert done
    }
    float* moe[2] = {ca_[0].moe, ca_[1].moe};
    tp_batch_round(moe, n * HIDDEN, 3);
    return;
  }
  const TpLayer& t = tp_layers_[l];
  const auto view = [&](const TpMatmul& m, int d) {
    ChunkDense c;
    c.w = m.w[d];
    c.s = m.s[d];
    c.scale = m.scale;
    c.row_scales = m.row_scales[d];
    c.rows = m.rows;
    c.cols = m.span_cols[d];
    c.begin = m.span_begin[d];
    c.type = m.nvfp4() ? kernels::PrefillWeight::Nvfp4 : kernels::PrefillWeight::Fp8;
    return c;
  };
  float* stage[2] = {chunk_stage_[0], chunk_stage_[1]};
  float* mid[2] = {chunk_mid_[0], chunk_mid_[1]};
  float* own[2] = {chunk_own_[0], chunk_own_[1]};
  // Under the output-axis expert layout a span's payload is its own rows of every expert then the shared
  // expert's partials: the routed block of a row, then the shared gate/up; the down block the same way. The
  // stride is the span's own, so an uneven split of the rows still packs.

  // Group A: the router (replicated, so both spans agree), the routed experts' gate/up per span, the shared
  // expert's gate/up per span; one round of n rows sums all four planes.
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp chunk moe");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    ChunkActs& a = ca_[d];
    const TpExpertBlock& b = t.experts[d];
    const int up_row = tp_experts_output_ ? 2 * TOP_K * b.row_count + 2 * SHARED_INTER : kChunkMoeWidth;
    const __nv_bfloat16* router = reinterpret_cast<const __nv_bfloat16*>(t.router[d]);
    chunk_router_logits_launch(router, a.h2, a.router_logits, n, st);
    chunk_router_select_kernel<<<n, attn::ROUTER_EXPERTS, 0, st>>>(a.router_logits, a.ids, a.weights);
    check(cudaGetLastError(), "tp chunk router");
    if (d == 0) log_route(l, last_pos_ - n + 1, n, a.ids, a.router_logits);

    SplitRowsArgs ea;
    ea.w_base = b.base;
    ea.stride = b.stride;
    ea.gate_w = b.gate_w;
    ea.up_w = b.up_w;
    ea.gate_s = b.gate_s;
    ea.up_s = b.up_s;
    ea.scale2 = acts_[d].scale2 + std::size_t(l) * EXPERTS * 3;
    ea.fp8 = tp_layers_[l].experts_fp8;
    ea.x = a.h2 + b.gate_begin;
    ea.ids = a.ids;
    ea.weights = a.weights;
    ea.gate = tp_experts_output_ ? own[d] : stage[d];
    ea.x_stride = HIDDEN;
    ea.gate_stride = up_row;
    ea.cols = b.gate_cols;
    ea.row_begin = b.row_begin;
    ea.row_count = b.row_count;
    ea.n = n;
    const int groups = (b.row_count + kGateUpRowsPerBlock - 1) / kGateUpRowsPerBlock;
    split_gate_up_rows_kernel<<<TOP_K * groups, kExpertThreads, 0, st>>>(ea);
    check(cudaGetLastError(), "tp chunk expert gate/up");

    float* shared_gate = tp_experts_output_ ? own[d] + std::size_t(2 * TOP_K * b.row_count)
                                            : stage[d] + std::size_t(2 * TOP_K * MOE_INTER);
    chunk_gemm(d, view(t.shared_gate, d), a.h2, HIDDEN, shared_gate, up_row, 0, n);
    chunk_gemm(d, view(t.shared_up, d), a.h2, HIDDEN, shared_gate + SHARED_INTER, up_row, 0, n);
  }
  if (tp_experts_output_) {
    const int up_begin[2] = {t.experts[0].row_begin, t.experts[1].row_begin};
    const int up_count[2] = {t.experts[0].row_count, t.experts[1].row_count};
    tp_expert_gather(n, 2 * TOP_K, kChunkMoeWidth, MOE_INTER, up_begin, up_count, 2 * TOP_K * MOE_INTER,
                     2 * SHARED_INTER, own, stage);
  } else {
    tp_batch_round(stage, n * kChunkMoeWidth, 4);
  }

  // Group B: the SiLU products, the routed experts' down per span, the shared expert's down; one round.
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp chunk moe");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    ChunkActs& a = ca_[d];
    const TpExpertBlock& b = t.experts[d];
    tp_silu_rows_kernel<<<dim3((TOP_K * MOE_INTER + 255) / 256, n), 256, 0, st>>>(
        stage[d], stage[d] + TOP_K * MOE_INTER, TOP_K * MOE_INTER, kChunkMoeWidth);
    tp_silu_rows_kernel<<<dim3((SHARED_INTER + 255) / 256, n), 256, 0, st>>>(
        stage[d] + 2 * TOP_K * MOE_INTER, stage[d] + 2 * TOP_K * MOE_INTER + SHARED_INTER, SHARED_INTER,
        kChunkMoeWidth);
    check(cudaGetLastError(), "tp chunk silu");

    SplitRowsArgs da;
    da.w_base = b.base;
    da.stride = b.stride;
    da.down_w = b.down_w;
    da.down_s = b.down_s;
    da.scale2 = acts_[d].scale2 + std::size_t(l) * EXPERTS * 3;
    da.fp8 = tp_layers_[l].experts_fp8;
    da.x = a.h2;
    da.ids = a.ids;
    da.weights = a.weights;
    da.h = stage[d];
    da.gate_stride = kChunkMoeWidth;
    da.h_begin = b.down_h_begin;
    da.down = tp_experts_output_ ? own[d] : mid[d];
    da.down_stride = tp_experts_output_ ? b.down_row_count + HIDDEN : 2 * HIDDEN;
    da.down_begin = b.down_row_begin;
    da.down_count = b.down_row_count;
    da.cols = b.down_cols;
    da.n = n;
    split_down_rows_kernel<<<b.down_row_count / kDownRowsPerBlock, kExpertThreads, 0, st>>>(da);
    check(cudaGetLastError(), "tp chunk expert down");

    chunk_gemm(d, view(t.shared_down, d), stage[d] + std::size_t(2 * TOP_K * MOE_INTER), kChunkMoeWidth,
               tp_experts_output_ ? own[d] + b.down_row_count : mid[d] + HIDDEN,
               tp_experts_output_ ? b.down_row_count + HIDDEN : 2 * HIDDEN, 0, n);
  }
  if (tp_experts_output_) {
    const int down_begin[2] = {t.experts[0].down_row_begin, t.experts[1].down_row_begin};
    const int down_count[2] = {t.experts[0].down_row_count, t.experts[1].down_row_count};
    tp_expert_gather(n, 1, 2 * HIDDEN, HIDDEN, down_begin, down_count, HIDDEN, HIDDEN, own, mid);
  } else {
    tp_batch_round(mid, n * 2 * HIDDEN, 5);
  }

  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp chunk moe");
    tp_moe_finish_rows_kernel<<<n, 256, 0, d == 0 ? s_ : s1_>>>(mid[d], t.shared_gate_w[d], ca_[d].h2,
                                                                ca_[d].moe, ca_[d].shared);
    check(cudaGetLastError(), "tp chunk moe finish");
  }
}

void Decoder::tp_chunk_A(const int* ids, int n, int set, bool l0_pre) {
  // l0_pre doubles as the role flag: it is true exactly on the overlap path, where A rides the SECONDARY
  // streams regardless of buffer parity (set alternates the acts, not the streams).
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp chunk A device");
    const cudaStream_t st = d == 0 ? (l0_pre ? s2_ : s_) : (l0_pre ? s3_ : s1_);
    ChunkActs& a = chunk_acts(d, set);
    check(cudaMemcpyAsync(a.dev_ids, ids, std::size_t(n) * 4, cudaMemcpyHostToDevice, st), "tp chunk ids");
    if (embed_split_) {
      chunk_embedding_vocab_kernel<<<dim3((HIDDEN + kChunkThreads - 1) / kChunkThreads, n), kChunkThreads, 0, st>>>(
          tp_embed_[d], a.dev_ids, a.x, HIDDEN, embed_lo_[d], embed_hi_[d]);
    } else {
      chunk_embedding_kernel<<<dim3((HIDDEN + kChunkThreads - 1) / kChunkThreads, n), kChunkThreads, 0, st>>>(
          tp_embed_[d], a.dev_ids, a.x, HIDDEN);
    }
    check(cudaGetLastError(), "tp chunk embedding");
  }
  if (embed_split_) {
    // PR-2b-5: the chunk embed round owns slot 2 - the only A-side round, concurrent with B's 0/1 pair.
    for (int d = 0; d < 2; ++d) tp_embed_round(d, chunk_acts(d, set).x, n, 2, d == 0 ? (l0_pre ? s2_ : s_) : (l0_pre ? s3_ : s1_));
  }
  chunk_inject_vision();  // no-op on text chunks (the overlap path admits only text blocks)
  if (l0_pre) {
    // PR-2b-3a: the layer-0 input norm and in_proj GEMMs read ONLY this block's x - they are independent of
    // the previous block's carry, so they belong in A. The conv that follows needs the conv_hist carry, so
    // the split lands here: A = embed..in_proj, B = conv..head. Layer 0 is always a GDN layer (interval 4).
    const TpLayer& t = tp_layers_[0];
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp chunk A norm device");
      const cudaStream_t st = d == 0 ? s2_ : s3_;  // here l0_pre is true by construction
      chunk_rms_norm_kernel<<<n, kChunkThreads, 0, st>>>(chunk_acts(d, set).x, t.input_norm[d],
                                                         chunk_acts(d, set).h, HIDDEN, EPS);
      check(cudaGetLastError(), "tp chunk A input norm");
    }
    tp_chunk_linear_layer(0, n, set, 1);  // phase 1: the in_proj GEMMs (and their rounds in non-megatron form)
  }
}

void Decoder::tp_chunk_B(int n, int pos, int set, bool l0_pre) {
  const bool skip_attn = std::getenv("QWEN35MOE_SKIP_ATTN") != nullptr;
  const bool skip_moe = std::getenv("QWEN35MOE_SKIP_MOE") != nullptr;
  const std::size_t rows = std::size_t(n) * HIDDEN * 4;

  for (int l = 0; l < LAYERS; ++l) {
    const TpLayer& t = tp_layers_[l];
    tp_moe_prof_mark(0);  // chunk stage: opens the layer (PR-0 attribution; the flush names the intervals)
    if (!(l == 0 && l0_pre)) {
      for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp chunk device");
        chunk_rms_norm_kernel<<<n, kChunkThreads, 0, d == 0 ? s_ : s1_>>>(chunk_acts(d, set).x, t.input_norm[d],
                                                                          chunk_acts(d, set).h, HIDDEN, EPS);
        check(cudaGetLastError(), "tp chunk input norm");
      }
    }
    if (is_full_layer(l) && skip_attn) {
      for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp chunk device");
        check(cudaMemsetAsync(chunk_acts(d, set).y, 0, rows, d == 0 ? s_ : s1_), "tp chunk skip attn");
      }
    } else if (is_full_layer(l)) {
      tp_chunk_full_layer(l, pos, n, set);
    } else if (l == 0 && l0_pre) {
      tp_chunk_linear_layer(0, n, set, 2);  // A already ran the in_proj gemms; do conv..o_proj + round
    } else {
      tp_chunk_linear_layer(l, n, set);
    }
    tp_moe_prof_mark(1);  // chunk stage: mixer done
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp chunk device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      ChunkActs& a = chunk_acts(d, set);
      check(attn::axpy(a.x, a.y, 1.0f, n * HIDDEN, st), "tp chunk residual");
      chunk_rms_norm_kernel<<<n, kChunkThreads, 0, st>>>(a.x, t.post_norm[d], a.h2, HIDDEN, EPS);
      check(cudaGetLastError(), "tp chunk post norm");
    }
    if (!skip_moe) {
      tp_chunk_moe(l, n, set);
    } else {
      for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp chunk device");
        const cudaStream_t st = d == 0 ? s_ : s1_;
        check(cudaMemsetAsync(chunk_acts(d, set).moe, 0, rows, st), "tp chunk skip moe");
        check(cudaMemsetAsync(chunk_acts(d, set).shared, 0, rows, st), "tp chunk skip shared");
      }
    }
    tp_moe_prof_mark(2);  // chunk stage: moe done; the interval to the next opening mark is the glue
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp chunk device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      ChunkActs& a = chunk_acts(d, set);
      check(attn::axpy(a.x, a.moe, 1.0f, n * HIDDEN, st), "tp chunk moe residual");
      if (!tp_megatron_) {
        check(attn::axpy(a.x, a.shared, 1.0f, n * HIDDEN, st), "tp chunk shared residual");
      }
    }
  }

  if (tp_megatron_) {
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg chunk final norm");
      ChunkActs& a = chunk_acts(d, set);
      chunk_rms_norm_kernel<<<n, kChunkThreads, 0, d == 0 ? s_ : s1_>>>(a.x, tp_final_norm_[d], a.h, HIDDEN, EPS);
      check(cudaGetLastError(), "meg chunk final norm");
    }
    check(cudaSetDevice(dev0_), "meg chunk final norm restore");
  } else {
    check(cudaSetDevice(dev0_), "tp chunk device");
    chunk_rms_norm_kernel<<<n, kChunkThreads, 0, s_>>>(ca_[0].x, tp_final_norm_[0], ca_[0].h, HIDDEN, EPS);
    check(cudaGetLastError(), "tp chunk final norm");
  }
  chunk_prof_flush();  // PR-0 attribution: one [tp-chunk] line per chunk block when CHUNK_PROF is set
}

void Decoder::tp_chunk_trunk(const int* ids, int n, int pos) {
  // PR-2b-4 FINDING (measured 2026-12-08): staged bf16 rounds x the split deadlock HARD and
  // reproducibly (2/2 attempts @105k; probe timing hides it - the third run passed). The ring counters
  // at the hang (slot 1: dir0 posted 147 / taken 146, dir1 posted 148 / taken 148) are inconsistent
  // with the one-outstanding-fill-per-slot invariant: the staged sequence splits a round into six
  // stream-ordered ops, and the release's `peer_taken = peer_posted` skip-ahead then lets the peer's
  // NEXT same-slot round pass its acquire before this round's fill has been read - a protocol race,
  // not SM starvation (the cooperative-launch theory was tried and reverted the same day). Poked
  // rounds are atomic acquire..release kernels and hold the invariant - which is why poked x split
  // gates green. Until the release writes the exact consumed count (the protocol fix, designed in
  // the map), staged bf16 forces the sequential path.
  static const bool staged_bf16 = [] {
    const char* v = std::getenv("QWEN35MOE_TP_BF16_STAGED");
    return v && std::string(v) != "0";
  }();
  // Audit override: QWEN35MOE_CHUNK_OVERLAP=force keeps the split on with staged rounds (2b-5 testing).
  static const bool force_overlap = [] {
    const char* v = std::getenv("QWEN35MOE_CHUNK_OVERLAP");
    return v && std::string(v) == "force";
  }();
  // The overlap admits full text blocks only: partial blocks end prefill (the host syncs for the head anyway),
  // vision blocks keep set 0's pos_* buffers, and the skip-attn/skip-moe diagnostic arms run sequential.
  const bool overlap = chunk_overlap_ && (!staged_bf16 || force_overlap) && !chunk_mrope_ && n == kPrefillRows &&
                       !std::getenv("QWEN35MOE_SKIP_ATTN") && !std::getenv("QWEN35MOE_SKIP_MOE");
  if (!overlap) {
    chunk_feed_armed_ = false;
    chunk_last_set_ = 0;
    tp_chunk_A(ids, n, 0);
    tp_chunk_B(n, pos, 0);
    return;
  }
  const int set = chunk_parity_++ & 1;
  chunk_last_set_ = set;
  chunk_feed_armed_ = true;
  // A(k) may not touch set until B(k-2) drained it and the drafter feed finished reading its residuals.
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "overlap wait device");
    const cudaStream_t as = d == 0 ? s2_ : s3_;
    check(cudaStreamWaitEvent(as, cev_b_[d][set], 0), "overlap wait B");
    check(cudaStreamWaitEvent(as, cev_feed_[set], 0), "overlap wait feed");
  }
  tp_chunk_A(ids, n, set, true);
  for (int d = 0; d < 2; ++d) {  // A done witness for B(k)
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "overlap record device");
    check(cudaEventRecord(cev_a_[d][set], d == 0 ? s2_ : s3_), "overlap record a");
  }
  check(cudaSetDevice(dev0_), "overlap record restore");
  for (int d = 0; d < 2; ++d) {  // B(k) joins its own A
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "overlap join device");
    check(cudaStreamWaitEvent(d == 0 ? s_ : s1_, cev_a_[d][set], 0), "overlap wait A");
  }
  check(cudaSetDevice(dev0_), "overlap join restore");
  tp_chunk_B(n, pos, set, true);
  for (int d = 0; d < 2; ++d) {  // B(k) done witness: the carry AND the set's readers are drained
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "overlap done device");
    check(cudaEventRecord(cev_b_[d][set], d == 0 ? s_ : s1_), "overlap record b");
  }
  check(cudaSetDevice(dev0_), "overlap done restore");
}

void Decoder::chunk_head_rows(const float* x, const int* rows, int count, float* logits) {
  if (tp_megatron_) {
    const int r0 = tp_lm_head_.out_rows[0];
    const int r1 = tp_lm_head_.out_rows[1];
    if (chunk_head_rows_ < count) {
      check(cudaSetDevice(dev0_), "meg chunk head dev0");
      if (chunk_head_) cudaFree(chunk_head_);
      chunk_head_ = static_cast<float*>(alloc(std::size_t(count) * r0 * 4));
      chunk_head_rows_ = count;
    }
    if (chunk_head_1_rows_ < count) {
      check(cudaSetDevice(dev1_), "meg chunk head dev1");
      if (chunk_head_1_) cudaFree(chunk_head_1_);
      chunk_head_1_ = static_cast<float*>(alloc(std::size_t(count) * r1 * 4));
      chunk_head_1_rows_ = count;
    }
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg chunk head");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      const int nr = d == 0 ? r0 : r1;
      float* dst = d == 0 ? chunk_head_ : chunk_head_1_;
      const float* hx = d == 0 ? x : ca_[1].h;
      for (int j = 0; j < count; ++j) {
        if (head_fp8_) {
          kernels::Fp8GemvBatchArgs a;
          a.w = tp_lm_head_.w[d];
          a.scale = 1.0f;
          a.row_scales = tp_lm_head_.row_scales[d];
          a.x = hx + std::size_t(rows[j]) * HIDDEN;
          a.y = dst + std::size_t(j) * nr;
          a.rows = nr;
          a.cols = HIDDEN;
          a.n = 1;
          a.x_stride = HIDDEN;
          a.y_stride = nr;
          check(kernels::fp8_gemv_batch(a, st), "meg chunk head row");
          continue;
        }
        kernels::Nvfp4GemvBatchArgs a;
        a.w = tp_lm_head_.w[d];
        a.scales = tp_lm_head_.s[d];
        a.scale = tp_lm_head_.scale;
        a.x = hx + std::size_t(rows[j]) * HIDDEN;
        a.y = dst + std::size_t(j) * nr;
        a.rows = nr;
        a.cols = HIDDEN;
        a.n = 1;
        a.x_stride = HIDDEN;
        a.y_stride = nr;
        check(kernels::nvfp4_gemv_batch(a, st), "meg chunk head row");
      }
    }
    for (int j = 0; j < count; ++j) {
      check(cudaSetDevice(dev0_), "meg chunk head read0");
      check(cudaMemcpyAsync(logits + std::size_t(j) * VOCAB, chunk_head_ + std::size_t(j) * r0,
                            std::size_t(r0) * 4, cudaMemcpyDeviceToHost, s_),
            "meg chunk head d2h 0");
      check(cudaSetDevice(dev1_), "meg chunk head read1");
      check(cudaMemcpyAsync(logits + std::size_t(j) * VOCAB + r0, chunk_head_1_ + std::size_t(j) * r1,
                            std::size_t(r1) * 4, cudaMemcpyDeviceToHost, s1_),
            "meg chunk head d2h 1");
    }
    check(cudaSetDevice(dev0_), "meg chunk head sync0");
    check(cudaStreamSynchronize(s_), "meg chunk head sync0");
    check(cudaSetDevice(dev1_), "meg chunk head sync1");
    check(cudaStreamSynchronize(s1_), "meg chunk head sync1");
    check(cudaSetDevice(dev0_), "meg chunk head restore");
    return;
  }
  if (chunk_head_rows_ < count) {
    check(cudaSetDevice(dev0_), "chunk head device");
    if (chunk_head_) cudaFree(chunk_head_);
    chunk_head_ = static_cast<float*>(alloc(std::size_t(count) * VOCAB * 4));
    chunk_head_rows_ = count;
  }
  const std::uint8_t* w = tp_ ? tp_lm_head_.w[0] : static_cast<const std::uint8_t*>(ptr("lm_head.weight"));
  const std::uint8_t* s = tp_ ? tp_lm_head_.s[0] : static_cast<const std::uint8_t*>(ptr("lm_head.weight_scale"));
  const float scale = tp_ ? tp_lm_head_.scale : scalar("lm_head.weight_scale_2", 1.0f);
  const __nv_bfloat16* head_rs =
      head_fp8_ ? (tp_ ? tp_lm_head_.row_scales[0] : row_scales_for("lm_head", 0, VOCAB)) : nullptr;
  check(cudaSetDevice(dev0_), "chunk head device");
  for (int j = 0; j < count; ++j) {
    if (head_fp8_) {
      kernels::Fp8GemvBatchArgs a;
      a.w = w;
      a.scale = 1.0f;
      a.row_scales = head_rs;
      a.x = x + std::size_t(rows[j]) * HIDDEN;
      a.y = chunk_head_ + std::size_t(j) * VOCAB;
      a.rows = VOCAB;
      a.cols = HIDDEN;
      a.n = 1;
      a.x_stride = HIDDEN;
      a.y_stride = VOCAB;
      check(kernels::fp8_gemv_batch(a, s_), "chunk head row");
      continue;
    }
    kernels::Nvfp4GemvBatchArgs a;
    a.w = w;
    a.scales = s;
    a.scale = scale;
    a.x = x + std::size_t(rows[j]) * HIDDEN;
    a.y = chunk_head_ + std::size_t(j) * VOCAB;
    a.rows = VOCAB;
    a.cols = HIDDEN;
    a.n = 1;
    a.x_stride = HIDDEN;
    a.y_stride = VOCAB;
    check(kernels::nvfp4_gemv_batch(a, s_), "chunk head row");
  }
  read_back(logits, chunk_head_, std::size_t(count) * VOCAB * 4);
}

void Decoder::ensure_chunk_vision() {
  // kPrefillRows x (4 + 4 + 4 + HIDDEN*2) bytes per card: ~6 KB + 2 MB staging — allocated once, at the
  // first image-bearing chunk, never on a text run.
  const int rows = kPrefillRows;
  const int spans = (tp_ || dense_mirror_ || layer_split_) ? 2 : 1;
  for (int d = 0; d < spans; ++d) {
    ChunkActs& a = ca_[d];
    if (a.pos_t) continue;
    check(cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_)), "chunk vision alloc device");
    a.pos_t = static_cast<int*>(alloc(std::size_t(rows) * 4));
    a.pos_h = static_cast<int*>(alloc(std::size_t(rows) * 4));
    a.pos_w = static_cast<int*>(alloc(std::size_t(rows) * 4));
    a.vision_rows = static_cast<__nv_bfloat16*>(alloc(std::size_t(rows) * HIDDEN * 2));
  }
  check(cudaSetDevice(dev0_), "chunk vision alloc restore");
}

void Decoder::chunk_inject_vision() {
  // Replace the embedding rows the image placeholders produced with the tower's features, on both cards'
  // copies of the chunk's residual (called right after the embedding kernel, before any x migration).
  if (chunk_slices_.empty()) return;
  const int spans = (tp_ || dense_mirror_ || layer_split_) ? 2 : 1;
  for (int d = 0; d < spans; ++d) {
    ChunkActs& a = ca_[d];
    check(cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_)), "chunk inject device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    for (const vision::qwen3vl::VisionChunkSlice& sl : chunk_slices_) {
      if (sl.count <= 0) continue;
      check(cudaMemcpyAsync(a.vision_rows, sl.src_host, std::size_t(sl.count) * HIDDEN * 2,
                            cudaMemcpyHostToDevice, st),
            "chunk vision rows in");
      vision::qwen3vl::put_vision_rows(a.vision_rows, sl.count, HIDDEN,
                                       a.x + std::size_t(sl.row_in_chunk) * HIDDEN, st);
      check(cudaGetLastError(), "chunk vision rows put");
    }
  }
  check(cudaSetDevice(dev0_), "chunk inject restore");
}

bool Decoder::step_chunk_ingest(const int* ids, int n, int pos, const int* head_rows, int head_count,
                                float* logits, std::string* error, const std::int32_t* pos_t,
                                const std::int32_t* pos_h, const std::int32_t* pos_w,
                                std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices) {
  const bool vision = pos_t != nullptr || !vision_slices.empty();
  try {
    if (!ids) throw std::runtime_error("step_chunk_ingest: null ids");
    if (n < 1 || n > kPrefillRows)
      throw std::runtime_error("step_chunk_ingest: n must be 1.." + std::to_string(kPrefillRows));
    if (head_count < 0 || (head_count > 0 && (!head_rows || !logits)))
      throw std::runtime_error("step_chunk_ingest: head_count without rows or logits");
    for (int j = 0; j < head_count; ++j) {
      if (head_rows[j] < 0 || head_rows[j] >= n)
        throw std::runtime_error("step_chunk_ingest: head row " + std::to_string(head_rows[j]) +
                                 " outside the chunk");
    }
    if (pos < 0 || pos + n > max_pos_) {
      throw std::runtime_error("step_chunk_ingest: positions " + std::to_string(pos) + ".." +
                               std::to_string(pos + n - 1) + " leave the cache");
    }
    if (vision && pos_t == nullptr) throw std::runtime_error("step_chunk_ingest: vision rows without positions");
    check(cudaSetDevice(dev0_), "set device 0");
    last_pos_ = pos + n - 1;
    chunk_last_ = true;
    chunk_last_rows_ = n;
    if (tp_ && tp_output_) {
      if (vision) throw std::runtime_error("step_chunk_ingest: vision needs a chunked layout, not tp-output");
      // The output-axis layout has no chunked form: the per-token path, with the head it cannot avoid.
      if (!tp_batch_serial_reported_) {
        std::fprintf(stderr, "[qwen35moe] prefill: the output-axis layout ingests one token at a time\n");
        std::fflush(stderr);
        tp_batch_serial_reported_ = true;
      }
      for (int t = 0; t < n; ++t) {
        int next = 0;
        if (!step(ids[t], pos + t, &next, error)) return false;
        for (int j = 0; j < head_count; ++j) {
          if (head_rows[j] == t) {
            std::memcpy(logits + std::size_t(j) * VOCAB, logits_host_.data(), std::size_t(VOCAB) * 4);
          }
        }
      }
      return true;
    }
    s_ = nullptr;
    cap_ = nullptr;
    ensure_chunk();
    // Vision: stage the 3-D rope positions and the sanitized ids onto every card that runs a chunk kernel,
    // and arm the chunk rope launches. Text runs never touch any of this (bitwise path unchanged).
    const int* use_ids = ids;
    if (vision) {
      ensure_chunk_vision();
      safe_ids_.assign(ids, ids + n);
      for (int i = 0; i < n; ++i)
        if (safe_ids_[std::size_t(i)] < 0) safe_ids_[std::size_t(i)] = int(IMAGE_TOKEN_ID);
      use_ids = safe_ids_.data();
      chunk_slices_ = vision_slices;
      chunk_mrope_ = true;
    }
    struct Disarm {
      Decoder* self;
      bool armed;
      ~Disarm() {
        if (armed) {
          self->chunk_mrope_ = false;
          self->chunk_slices_ = {};
        }
      }
    } disarm{this, vision};
    if (vision) {
      const int spans = (tp_ || dense_mirror_ || layer_split_) ? 2 : 1;
      for (int d = 0; d < spans; ++d) {
        check(cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_)), "chunk vision device");
        const cudaStream_t st = d == 0 ? s_ : s1_;
        ChunkActs& a = ca_[d];
        check(cudaMemcpyAsync(a.pos_t, pos_t, std::size_t(n) * 4, cudaMemcpyHostToDevice, st), "chunk pos_t");
        check(cudaMemcpyAsync(a.pos_h, pos_h, std::size_t(n) * 4, cudaMemcpyHostToDevice, st), "chunk pos_h");
        check(cudaMemcpyAsync(a.pos_w, pos_w, std::size_t(n) * 4, cudaMemcpyHostToDevice, st), "chunk pos_w");
      }
      check(cudaSetDevice(dev0_), "chunk host ids device 0");
    }
    chunk_trunk(use_ids, n, pos);
    if (head_count == 0) return true;
    // The final norm wrote the trunk's tail into the last block's set (0 outside the overlap path).
    chunk_head_rows(tp_ ? chunk_acts(0, chunk_last_set_).h : ca_[chunk_set(0)].h, head_rows, head_count, logits);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::step_batch_ingest(const int* ids, int n, int pos, const int* head_rows, int head_count, float* logits,
                                std::string* error) {
  try {
    if (!ids) throw std::runtime_error("step_batch_ingest: null ids");
    if (n < 1 || n > kernels::BATCH_MAX)
      throw std::runtime_error("step_batch_ingest: n must be 1.." + std::to_string(kernels::BATCH_MAX));
    if (head_count < 0 || (head_count > 0 && (!head_rows || !logits)))
      throw std::runtime_error("step_batch_ingest: head_count without rows or logits");
    for (int j = 0; j < head_count; ++j) {
      if (head_rows[j] < 0 || head_rows[j] >= n)
        throw std::runtime_error("step_batch_ingest: head row " + std::to_string(head_rows[j]) + " outside the block");
    }
    if (pos < 0 || pos + n > max_pos_) {
      throw std::runtime_error("step_batch_ingest: positions " + std::to_string(pos) + ".." +
                               std::to_string(pos + n - 1) + " leave the cache");
    }
    check(cudaSetDevice(dev0_), "set device 0");
    last_pos_ = pos + n - 1;
    chunk_last_ = false;
    chunk_last_rows_ = n;
    if (tp_ && tp_output_) {
      // The output-axis layout is not batched at all (tp_batch_serial), so this is the per-token path with the
      // per-token head it exists to avoid. Correct, and said once.
      if (!tp_batch_serial_reported_) {
        std::fprintf(stderr, "[qwen35moe] prefill: the output-axis layout ingests one token at a time\n");
        std::fflush(stderr);
        tp_batch_serial_reported_ = true;
      }
      for (int t = 0; t < n; ++t) {
        int next = 0;
        if (!step(ids[t], pos + t, &next, error)) return false;
        for (int j = 0; j < head_count; ++j) {
          if (head_rows[j] == t) {
            std::memcpy(logits + std::size_t(j) * VOCAB, logits_host_.data(), std::size_t(VOCAB) * 4);
          }
        }
      }
      return true;
    }
    s_ = nullptr;
    cap_ = nullptr;
    if (tp_) {
      ensure_tp_batch();
      tp_batch_trunk(ids, n, pos);
    } else {
      ensure_batch();
      batch_trunk(ids, n, pos, false);
    }
    if (head_count == 0) return true;
    batch_head_rows(head_rows, head_count);
    const float* row_logits = tp_ ? tp_batch_logits_ : ba_.logits;
    for (int j = 0; j < head_count; ++j) {
      read_back(logits + std::size_t(j) * VOCAB, row_logits + std::size_t(head_rows[j]) * VOCAB,
                std::size_t(VOCAB) * 4);
    }
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Decoder::step_batch(const int* ids, int n, int pos, int* next_tokens, std::string* error) {
  try {
    if (!ids || !next_tokens) throw std::runtime_error("step_batch: null argument");
    if (n < 1 || n > kernels::BATCH_MAX) throw std::runtime_error("step_batch: n must be 1.." + std::to_string(kernels::BATCH_MAX));
    if (pos < 0 || pos + n > max_pos_) {
      throw std::runtime_error("step_batch: positions " + std::to_string(pos) + ".." + std::to_string(pos + n - 1) +
                               " leave the cache");
    }
    check(cudaSetDevice(dev0_), "set device 0");
    // One token is the single-token step: exact by construction, and faster than a block of one.
    if (n == 1 && !std::getenv("QWEN35MOE_BATCH_AT_ONE")) {
      linear_record_rows_ = 0;
      return step(ids[0], pos, next_tokens, error);
    }
    if (tp_) {
      // The block runs the tensor-parallel layer loop over n rows: each projection is one n-row GEMV per span,
      // and one ring round per fused group leaves both cards the whole group (tp_batch_body).
      batch_logits_kept_ = std::getenv("QWEN35MOE_BATCH_LOGITS") != nullptr;
      if (batch_logits_kept_) {
        batch_logits_host_.resize(std::size_t(n) * VOCAB);
        batch_residual_host_.resize(std::size_t(n) * HIDDEN);
      }
      last_pos_ = pos + n - 1;
      linear_record_rows_ = linear_record_ ? n : 0;
      tp_step_batch(ids, n, pos, next_tokens);
      return true;
    }
    ensure_batch();
    last_pos_ = pos + n - 1;
    linear_record_rows_ = linear_record_ ? n : 0;
    if (DecodeGraph* graph = batch_graph_for(n, pos)) {
      // One replay: the patch (position, ids, output destination) and the launch. The output copy is a node of
      // the graph, so the n ids land in `next_tokens` when the stream drains and the host copies nothing.
      std::string why;
      s_ = graph->stream;
      cap_ = nullptr;
      if (!decode_graph_run_batch(graph, ids, n, pos, next_tokens, &why, rope_delta_))
        throw std::runtime_error("verify step graph replay: " + why);
      check(cudaStreamSynchronize(graph->stream), "verify step sync");
    } else {
      s_ = nullptr;
      cap_ = nullptr;  // the batch path's eager form switches devices inside the layer loop
      batch_body(ids, n, pos, false);
      batch_primed_[n] = true;  // a capture may now assume every module is loaded and every cache warm
      check(kernels::argmax_rows(ba_.logits, n, VOCAB, ba_.argmax, s_), "batch argmax");
      read_back(next_tokens, ba_.argmax, std::size_t(n) * 4);
    }
    if (batch_logits_kept_) {
      read_back(batch_logits_host_.data(), ba_.logits, std::size_t(n) * VOCAB * 4);
      read_back(batch_residual_host_.data(), ba_.x, std::size_t(n) * HIDDEN * 4);
    }
    if (std::getenv("QWEN35MOE_TOPDUMP")) {
      std::vector<float> rows(std::size_t(n) * VOCAB);
      read_back(rows.data(), ba_.logits, rows.size() * 4);
      for (int j = 0; j < n; ++j) {
        top2_dump("verify", pos + j, j, rows.data() + std::size_t(j) * VOCAB, next_tokens[j]);
      }
    }
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

int Decoder::splits_at(int pos) const {  // The column count, and so the graph bucket.
  if (attn_splits_pin_ > 0) return attn_splits_pin_;
  if (!attn_splits_wave_) {
    return std::max(1, std::min(kernels::kMaxSplits, (pos + kSplitPositions) / kSplitPositions));
  }
  // One wave of blocks per card. A column costs head_count/4 blocks of the 256-thread shape; a two-card plan
  // hands each card either half the columns with all sixteen heads (position bands) or every column with eight
  // (KV-head bands), which is two blocks per column either way, while a single cache runs all sixteen heads
  // over every column, four blocks per column. So a split plan wants SMs/2 columns and one cache SMs/4.
  //
  // Measured on supra (258048, q8_0, KV-head plan, per-layer whole pass): 16 columns 481.2 us, 24 340.7,
  // 30 293.4, 33 276.3, **35 260.7**, 36 454.2, 40 424.2, 48 354.9, 64 305.5. The boundary is sharp because
  // 36 columns is 72 blocks, the second wave of a 70-SM card. 32k and 98k pick the same 35 (62.2 and 125.3 us
  // against 90.1/210.8 at 16 and 74.8/142.3 at 64), and the shallow depths are flat within noise (1k 38.8,
  // 4k 38.7 at 32, 12k 46.4).
  (void)pos;
  const bool split_plan = kv_bands_on_ && kv_bands_[0].count == 2;
  const int columns = sm_count_ / (split_plan ? 2 : 4);
  return std::max(1, std::min(kernels::kMaxSplits, columns));
}

int Decoder::capture_pos(int splits) const {
  // The wave rule gives one split count for the whole context, so one bucket covers every position and 0 is a
  // legal build point: the graph's position-bearing nodes are patched on each replay. The fixed rule keeps its
  // own buckets, [width * (splits - 1), ...) up to the cap.
  if (attn_splits_wave_) return splits_at(0) == splits ? 0 : -1;
  const int first = (splits - 1) * kSplitPositions;
  return first < max_pos_ ? first : -1;
}

cudaGraph_t Decoder::hop_graph(int l) const {
  return l >= 0 && l < int(hop_graphs_.size()) ? hop_graphs_[l] : nullptr;
}

bool Decoder::prepare_graph(std::string* error) {
  try {
    if (tp_) throw std::runtime_error("prepare_graph: a tensor-parallel step runs eager");
    if (cap0_ && token_dev_ && pos_dev_ && (dev1_ == dev0_ || !hop_graphs_.empty())) return true;
    check(cudaSetDevice(dev0_), "set device 0");
    // The legacy default stream cannot be captured, so the step gets a named non-blocking stream of its own.
    if (!cap0_) check(cudaStreamCreateWithFlags(&cap0_, cudaStreamNonBlocking), "step stream");
    if (!token_dev_) token_dev_ = static_cast<int*>(alloc(sizeof(int)));
    if (!pos_dev_) pos_dev_ = static_cast<int*>(alloc(sizeof(int)));
    check(cudaMemset(token_dev_, 0, sizeof(int)), "token zero");
    check(cudaMemset(pos_dev_, 0, sizeof(int)), "pos zero");
    if (dev1_ != dev0_ && hop_graphs_.empty()) {
      // Card 1's half of every MoE layer, one graph per layer, captured with device 1 bound outside the capture
      // (a graph may not switch device inside itself) and with no event in it: the step graph's child node
      // edges are the hop's fork and join, so the same graphs serve every bucket.
      check(cudaSetDevice(dev1_), "set device 1");
      hop_graphs_.assign(LAYERS, nullptr);
      for (int l = 0; l < LAYERS; ++l) {
        Exchange* slot = pinned_ + (l & 1);
        kernels::FusedMoeArgs a1;
        a1.layers = fused_[1].device + std::size_t(l) * EXPERTS;
        a1.x = peer_x_;
        a1.ids = peer_ids_;
        a1.weights = peer_weights_;
        a1.y = peer_out_;
        a1.scratch_gate = fscratch_gate_[1];
        a1.scratch_up = fscratch_up_[1];
        a1.scratch_down = fscratch_down_[1];
        check(cudaStreamBeginCapture(s1_, cudaStreamCaptureModeThreadLocal), "begin hop capture");
        cudaGraph_t hop = nullptr;
        try {
          check(cudaMemcpyAsync(peer_x_, slot->x, HIDDEN * 4, cudaMemcpyHostToDevice, s1_), "x in");
          check(cudaMemcpyAsync(peer_ids_, slot->ids, sizeof(slot->ids), cudaMemcpyHostToDevice, s1_), "ids in");
          check(cudaMemcpyAsync(peer_weights_, slot->weights, sizeof(slot->weights), cudaMemcpyHostToDevice, s1_),
                "weights in");
          check(kernels::fused_moe_apply(a1, s1_), "fused moe dev1 capture");
          check(cudaMemcpyAsync(slot->y, peer_out_, HIDDEN * 4, cudaMemcpyDeviceToHost, s1_), "y back");
          check(cudaStreamEndCapture(s1_, &hop), "end hop capture");
        } catch (...) {
          cudaGraph_t discard = nullptr;
          if (cudaStreamEndCapture(s1_, &discard) == cudaSuccess && discard) cudaGraphDestroy(discard);
          throw;
        }
        hop_graphs_[l] = hop;
      }
    }
    check(cudaSetDevice(dev0_), "set device 0");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

void Decoder::enqueue_graph(int pos, DecodeGraphCapture* cap) {
  const cudaStream_t saved_stream = s_;
  DecodeGraphCapture* const saved_cap = cap_;
  s_ = cap0_;
  cap_ = cap;
  try {
    // The token id is irrelevant here: the captured embedding node reads token_dev_, and capture runs nothing.
    body(0, pos, true);
  } catch (...) {
    s_ = saved_stream;
    cap_ = saved_cap;
    throw;
  }
  s_ = saved_stream;
  cap_ = saved_cap;
}

bool Decoder::bands_split() const {
  // One plan per full-attention layer, and the decision at init is all-or-nothing, so the first layer speaks for
  // every one of them.
  for (int i = 0; i < NUM_FULL_LAYERS; ++i) {
    if (kv_bands_[i].count == 2) return true;
  }
  return false;
}

cudaGraph_t Decoder::batch_hop_graph(int l, int n) const {
  if (l < 0 || l >= LAYERS || n < 1 || n > kernels::BATCH_MAX) return nullptr;
  const std::size_t index = std::size_t(n) * LAYERS + std::size_t(l);
  return index < batch_hop_graphs_.size() ? batch_hop_graphs_[index] : nullptr;
}

bool Decoder::prepare_batch_graph(int n, std::string* error) {
  try {
    if (tp_) throw std::runtime_error("prepare_batch_graph: a tensor-parallel step runs eager");
    if (n < 1 || n > kernels::BATCH_MAX)
      throw std::runtime_error("prepare_batch_graph: width outside 1..BATCH_MAX");
    ensure_batch();
    if (!argmax_host_) {
      check(cudaHostAlloc(reinterpret_cast<void**>(&argmax_host_), std::size_t(kernels::BATCH_MAX) * sizeof(int),
                          cudaHostAllocDefault),
            "output staging");
    }
    if (dev1_ == dev0_) return true;
    if (int(batch_hop_done_.size()) != kernels::BATCH_MAX + 1) batch_hop_done_.assign(kernels::BATCH_MAX + 1, 0);
    if (batch_hop_done_[std::size_t(n)]) return true;
    batch_hop_graphs_.resize(std::size_t(kernels::BATCH_MAX + 1) * LAYERS, nullptr);
    // Card 1's half of every MoE layer at this width, captured with device 1 bound outside the capture (a graph
    // may not switch device inside itself) and with no event in it: the step graph's child node edges are the
    // hop's fork and join. The hop carries no position, so one graph per layer serves every bucket of the width.
    check(cudaSetDevice(dev1_), "set device 1");
    const std::size_t rows = std::size_t(n) * HIDDEN * 4;
    const std::size_t routing = std::size_t(n) * attn::ROUTER_TOP_K;
    BatchCard& c1 = batch_[1];
    for (int l = 0; l < LAYERS; ++l) {
      BatchExchange* slot = bpinned_ + (l & 1);
      kernels::BatchMoeArgs a1;
      a1.layers = c1.layers + std::size_t(l) * EXPERTS;
      a1.x = static_cast<const float*>(c1.peer_x);
      a1.ids = c1.peer_ids;
      a1.weights = c1.peer_weights;
      a1.y = static_cast<float*>(c1.peer_y);
      a1.scratch_gate = c1.gate;
      a1.scratch_up = c1.up;
      a1.scratch_down = c1.down;
      a1.plan = {c1.unique_ids, c1.unique_count, c1.pair_unique, c1.pair_of, c1.rows};
      a1.n = n;
      check(cudaStreamBeginCapture(s1_, cudaStreamCaptureModeThreadLocal), "begin batch hop capture");
      cudaGraph_t hop = nullptr;
      try {
        check(cudaMemcpyAsync(c1.peer_x, slot->x, rows, cudaMemcpyHostToDevice, s1_), "batch x in");
        check(cudaMemcpyAsync(c1.peer_ids, slot->ids, routing * 4, cudaMemcpyHostToDevice, s1_), "batch ids in");
        check(cudaMemcpyAsync(c1.peer_weights, slot->weights, routing * 4, cudaMemcpyHostToDevice, s1_),
              "batch weights in");
        check(kernels::batch_moe_apply(a1, s1_), "batch moe dev1 capture");
        check(cudaMemcpyAsync(slot->y, c1.peer_y, rows, cudaMemcpyDeviceToHost, s1_), "batch y back");
        check(cudaStreamEndCapture(s1_, &hop), "end batch hop capture");
      } catch (...) {
        cudaGraph_t discard = nullptr;
        if (cudaStreamEndCapture(s1_, &discard) == cudaSuccess && discard) cudaGraphDestroy(discard);
        throw;
      }
      batch_hop_graphs_[std::size_t(n) * LAYERS + std::size_t(l)] = hop;
    }
    check(cudaSetDevice(dev0_), "set device 0");
    batch_hop_done_[std::size_t(n)] = 1;
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

void Decoder::enqueue_batch_graph(int n, int pos, DecodeGraphCapture* cap) {
  const cudaStream_t saved_stream = s_;
  DecodeGraphCapture* const saved_cap = cap_;
  s_ = cap0_;
  cap_ = cap;
  try {
    // The ids are irrelevant here: the captured embedding node reads ba_.dev_ids, and capture runs nothing.
    batch_body(nullptr, n, pos, true);
    check(kernels::argmax_rows(ba_.logits, n, VOCAB, ba_.argmax, s_), "batch argmax");
    // The step's output: one copy of n ints, whose host destination the replay points at the caller's array.
    cap_->copy_begin(s_);
    copy(argmax_host_, ba_.argmax, std::size_t(n) * sizeof(int), cudaMemcpyDeviceToHost);
    cap_->copy_end(s_);
  } catch (...) {
    s_ = saved_stream;
    cap_ = saved_cap;
    throw;
  }
  s_ = saved_stream;
  cap_ = saved_cap;
}

DecodeGraph* Decoder::batch_graph_for(int n, int pos) {
  // The accept loop's recording is three copies a layer enqueued between kernels; a captured block would not
  // carry them, so an armed recording forces the eager form.
  if (!use_graph_ || batch_graph_off_ || linear_record_) return nullptr;
  const int splits = splits_at(pos + n - 1);
  const int key = n * (kernels::kMaxSplits + 1) + splits;
  const auto hit = batch_graphs_.find(key);
  if (hit != batch_graphs_.end()) return &hit->second;
  if (n < 1 || n > kernels::BATCH_MAX || !batch_primed_[n]) return nullptr;  // one eager block per width first
  DecodeGraph& graph = batch_graphs_[key];
  std::string why;
  if (decode_graph_build_batch(&graph, *this, n, pos, &why)) {
    std::fprintf(stderr,
                 "[qwen35moe] captured a %d-token verify step: n=%d splits=%d at pos=%d, %d nodes (%d kernels, "
                 "%d copies, %d second-device hops), %d position nodes and %d output copies patched per replay\n",
                 n, n, splits, pos, graph.stats.nodes, graph.stats.kernels, graph.stats.copies, graph.stats.hops,
                 graph.stats.pos_nodes, int(graph.copy_nodes.size()));
    std::fflush(stderr);
    return &graph;
  }
  batch_graphs_.erase(key);
  // A capture that failed once fails on every position of the bucket, so the verify path stays eager for the
  // rest of the run instead of paying for the attempt per step.
  batch_graph_off_ = true;
  if (!batch_graph_reported_) {
    batch_graph_reported_ = true;
    std::fprintf(stderr, "[qwen35moe] verify step graph off, stepping eagerly: %s\n", why.c_str());
    std::fflush(stderr);
  }
  return nullptr;
}

DecodeGraph* Decoder::graph_for(int pos) {
  if (!use_graph_) return nullptr;
  const int splits = splits_at(pos);
  const auto hit = graphs_.find(splits);
  if (hit != graphs_.end()) return &hit->second;
  if (!primed_) return nullptr;  // the first step of the run goes eager: see the note on body()
  DecodeGraph& graph = graphs_[splits];
  std::string why;
  if (decode_graph_build(&graph, *this, splits, &why)) {
    std::fprintf(stderr,
                 "[qwen35moe] captured one token: splits=%d at pos=%d, %d nodes (%d kernels, %d copies, "
                 "%d memsets, %d second-device hops), %d position nodes patched per replay\n",
                 splits, capture_pos(splits), graph.stats.nodes, graph.stats.kernels, graph.stats.copies,
                 graph.stats.memsets, graph.stats.hops, graph.stats.pos_nodes);
    std::fflush(stderr);
    return &graph;
  }
  graphs_.erase(splits);
  use_graph_ = false;  // one failed capture is enough: the step stays eager for the rest of the run
  if (!graph_reported_) {
    graph_reported_ = true;
    std::fprintf(stderr, "[qwen35moe] CUDA graph off, stepping eagerly: %s\n", why.c_str());
    std::fflush(stderr);
  }
  return nullptr;
}

// One token's kernels: the embedding, LAYERS layers, the final norm and the lm_head GEMV, all on `s_`. The
// host readback stays with step(), outside the graph. `captured` marks the graph form, which differs in two
// ways: the embedding reads the token id out of token_dev_ because a captured argument cannot vary, and the
// position-bearing launches are registered with the capture so a replay can rewrite their arguments.
//
// Nothing in here may block or allocate. The first step of a run always takes the eager path, which is what
// loads every module, materialises every cached f32() norm weight and resolves every ptr() name that a later
// capture would otherwise try to build inside itself.
void Decoder::body(int token, int pos, bool captured) {
  reseed_span0();  // the embedding table lives on span 0
  const __nv_bfloat16* embed =
      static_cast<const __nv_bfloat16*>(ptr("model.language_model.embed_tokens.weight"));
  if (captured) {
    check(embedding_row_dev(embed, token_dev_, x_, HIDDEN, s_), "embedding");
  } else {
    if (std::getenv("QWEN35MOE_LAYERDBG") && pos == 0) {
      int dev = -1;
      check(cudaGetDevice(&dev), "embed dbg");
      std::fprintf(stderr, "[embed] dev=%d embed=%p%s x=%p%s s_=%p active=%d split=%d err=%s\n", dev,
                   static_cast<const void*>(embed), pdev(embed).c_str(), static_cast<void*>(x_), pdev(x_).c_str(),
                   static_cast<void*>(s_), active_span_, static_cast<int>(layer_split_),
                   cudaGetErrorString(cudaPeekAtLastError()));
      std::fflush(stderr);
    }
    check(dense::embedding_row(embed, token, x_, HIDDEN, s_), "embedding");
  }
  if (std::getenv("QWEN35MOE_DUMP") && pos == 0) {
    std::vector<float> e(HIDDEN);
    check(cudaMemcpy(e.data(), x_, HIDDEN * 4, cudaMemcpyDeviceToHost), "dump embed");
    std::printf("embed:");
    for (int i = 0; i < 4; ++i) std::printf(" %.9g", e[std::size_t(i)]);
    std::printf("\n");
  }
  for (int l = 0; l < LAYERS; ++l) {
    activate_layer(l, 1, kStepResidual);
    if (std::getenv("QWEN35MOE_LAYERDBG") && pos == 0 && (l == 0 || l == 3 || l == 20 || l == 23 || l == 39)) {
      int dev = -1;
      check(cudaGetDevice(&dev), "dbg d");
      const KvBands& bands = kv_bands_[l / FULL_ATTENTION_INTERVAL];
      std::fprintf(stderr, "[d%02d] dev=%d span=%d x=%s qkv=%s k=%s kv=%s part=%s gdn=%s conv=%s\n", l, dev,
                   active_span_, pdev(x_).c_str(), pdev(qkv_).c_str(), pdev(k_).c_str(),
                   pdev(bands.bands[0].k).c_str(), pdev(kv_partial_).c_str(), pdev(gdn_state_).c_str(),
                   pdev(conv_state_).c_str());
      std::fflush(stderr);
    }
    if (std::getenv("QWEN35MOE_DUMP") && pos == 0 && l == 0) {
      std::vector<float> host(HIDDEN);
      check(cudaMemcpy(host.data(), x_, HIDDEN * 4, cudaMemcpyDeviceToHost), "save x_in");
      if (FILE* f = std::fopen("/tmp/qwen_layer0_x.bin", "wb")) {
        std::fwrite(host.data(), 4, HIDDEN, f);
        std::fclose(f);
      }
    }
    if (std::getenv("QWEN35MOE_DEBUG")) {
      std::printf("[step] pos=%d layer=%d\n", pos, l);
      std::fflush(stdout);
    }
    check(dense::rms_norm(x_, f32(layer_name(l, "input_layernorm.weight"), true), h_, HIDDEN, EPS, s_),
          "input norm");
    const bool skip_attn = std::getenv("QWEN35MOE_SKIP_ATTN") != nullptr;
    if (is_full_layer(l) && skip_attn) {
      clear(y_, HIDDEN * 4);
    } else if (is_full_layer(l)) {
      full_layer(l, pos);
    } else {
      linear_layer(l);
    }
    if (std::getenv("QWEN35MOE_DUMP") && pos == 0 && l == 0) {
      std::vector<float> h(HIDDEN), out(HIDDEN);
      check(cudaMemcpy(h.data(), h_, HIDDEN * 4, cudaMemcpyDeviceToHost), "dump h");
      check(cudaMemcpy(out.data(), y_, HIDDEN * 4, cudaMemcpyDeviceToHost), "dump y");
      std::printf("h0:");
      for (int i = 0; i < 4; ++i) std::printf(" %.9g", h[std::size_t(i)]);
      std::printf("\n");
      if (FILE* fh = std::fopen("/tmp/qwen_h0.bin", "wb")) {
        std::fwrite(h.data(), 4, HIDDEN, fh);
        std::fclose(fh);
      }
      std::printf("qkv0:");
      for (int i = 0; i < 4; ++i) std::printf(" %.9g", out[std::size_t(i)]);
      std::printf("\n");
    }
    if (std::getenv("QWEN35MOE_DUMP") && pos == 0 && l == 0) {
      std::vector<float> host(HIDDEN);
      check(cudaMemcpy(host.data(), y_, HIDDEN * 4, cudaMemcpyDeviceToHost), "save mixer");
      if (FILE* f = std::fopen("/tmp/qwen_layer0_mixer.bin", "wb")) {
        std::fwrite(host.data(), 4, HIDDEN, f);
        std::fclose(f);
      }
    }
    check(attn::axpy(x_, y_, 1.0f, HIDDEN, s_), "residual");
    if (std::getenv("QWEN35MOE_DUMP") && pos == 0) {
      // Mid-iteration witness: residual after the mixer, before the MoE terms.
      std::vector<float> host(HIDDEN);
      check(cudaMemcpy(host.data(), x_, HIDDEN * 4, cudaMemcpyDeviceToHost), "save x_mixer");
      char path[64];
      std::snprintf(path, sizeof(path), "/tmp/qwen_xm_layer_%02d.bin", l);
      if (FILE* f = std::fopen(path, "wb")) {
        std::fwrite(host.data(), 4, HIDDEN, f);
        std::fclose(f);
      }
    }

    check(dense::rms_norm(x_, f32(layer_name(l, "post_attention_layernorm.weight"), true), h2_, HIDDEN, EPS, s_),
          "post norm");
    if (!std::getenv("QWEN35MOE_SKIP_MOE")) {
      moe(l);
    } else {
      clear(moe_out_, HIDDEN * 4);
      clear(shared_out_, HIDDEN * 4);
    }
    if (std::getenv("QWEN35MOE_DUMP") && pos == 0 && (l < 4 || l == 39)) {
      std::vector<float> mo(HIDDEN), sh(HIDDEN), hx(HIDDEN);
      check(cudaMemcpy(mo.data(), moe_out_, HIDDEN * 4, cudaMemcpyDeviceToHost), "dump moe");
      check(cudaMemcpy(sh.data(), shared_out_, HIDDEN * 4, cudaMemcpyDeviceToHost), "dump shared");
      check(cudaMemcpy(hx.data(), x_, HIDDEN * 4, cudaMemcpyDeviceToHost), "dump x");
      auto amax = [](const std::vector<float>& v) {
        float m = 0;
        for (float a : v) m = std::max(m, std::fabs(a));
        return m;
      };
      std::printf("[mag] l=%d |moe|=%.4g |shared|=%.4g |x|=%.4g\n", l, amax(mo), amax(sh), amax(hx));
      if (l == 0) {
        auto save = [&](const char* file, const float* data, int n) {
          std::vector<float> host(n);
          check(cudaMemcpy(host.data(), data, n * 4, cudaMemcpyDeviceToHost), "save");
          if (FILE* f = std::fopen(file, "wb")) {
            std::fwrite(host.data(), 4, n, f);
            std::fclose(f);
          }
        };
        save("/tmp/qwen_layer0_x.bin", x_, HIDDEN);
        save("/tmp/qwen_layer0_h2.bin", h2_, HIDDEN);
        save("/tmp/qwen_layer0_moe.bin", moe_out_, HIDDEN);
        save("/tmp/qwen_layer0_shared.bin", shared_out_, HIDDEN);
        save("/tmp/qwen_layer0_x_after.bin", x_, HIDDEN);  // x before the MoE residuals; fixed below
      }
    }
    check(attn::axpy(x_, moe_out_, 1.0f, HIDDEN, s_), "moe residual");
    check(attn::axpy(x_, shared_out_, 1.0f, HIDDEN, s_), "shared residual");
    if (std::getenv("QWEN35MOE_DUMP") && pos == 0) {
      std::vector<float> host(HIDDEN);
      check(cudaMemcpy(host.data(), x_, HIDDEN * 4, cudaMemcpyDeviceToHost), "save x_after");
      char path[64];
      std::snprintf(path, sizeof(path), "/tmp/qwen_x_layer_%02d.bin", l);
      if (FILE* f = std::fopen(path, "wb")) {
        std::fwrite(host.data(), 4, HIDDEN, f);
        std::fclose(f);
      }
      if (FILE* f = std::fopen("/tmp/qwen_layer0_x_after.bin", "wb")) {
        std::fwrite(host.data(), 4, HIDDEN, f);
        std::fclose(f);
      }
    }

  }

  // The pipeline's end is span 0 under the layer split (head + MTP block on the primary card, where the
  // drafter borrows them): hop the tail row back before the final norm. No-op outside the layer split.
  activate_layer(LAYERS, 1, kStepResidual);
  check(dense::rms_norm(x_, f32("model.language_model.norm.weight", true), h_, HIDDEN, EPS, s_), "final norm");
  if (std::getenv("QWEN35MOE_HASH")) {
    // Measurement knob: hash the head's three inputs to split trunk divergence from head divergence.
    auto fnv = [](const unsigned char* b, std::size_t n) {
      std::uint64_t hv = 1469598103934665603ull;
      for (std::size_t i = 0; i < n; ++i) {
        hv ^= b[i];
        hv *= 1099511628211ull;
      }
      return hv;
    };
    const float* vw = f32("model.language_model.norm.weight", true);
    std::vector<float> hv1(HIDDEN), hv2(HIDDEN), hx(HIDDEN);
    std::vector<std::uint16_t> hw(8192);
    check(cudaMemcpy(hv1.data(), vw, HIDDEN * 4, cudaMemcpyDeviceToHost), "hash view");
    check(cudaMemcpy(hv2.data(), h_, HIDDEN * 4, cudaMemcpyDeviceToHost), "hash h");
    check(cudaMemcpy(hx.data(), x_, HIDDEN * 4, cudaMemcpyDeviceToHost), "hash x");
    check(cudaMemcpy(hw.data(), ptr("lm_head.weight"), hw.size() * 2, cudaMemcpyDeviceToHost), "hash w");
    std::printf("[hash2] pos=%d view=%016llx x=%016llx h=%016llx w0=%016llx\n", last_pos_,
                static_cast<unsigned long long>(fnv(reinterpret_cast<const unsigned char*>(hv1.data()),
                                                    HIDDEN * 4)),
                static_cast<unsigned long long>(fnv(reinterpret_cast<const unsigned char*>(hx.data()),
                                                    HIDDEN * 4)),
                static_cast<unsigned long long>(fnv(reinterpret_cast<const unsigned char*>(hv2.data()),
                                                    HIDDEN * 4)),
                static_cast<unsigned long long>(fnv(reinterpret_cast<const unsigned char*>(hw.data()),
                                                    hw.size() * 2)));
    std::fflush(stdout);
  }
  // The batched kernel beats the single-row one at n = 1 (0.370 against 0.608 ms for the same 286 MB, 773 against
  // 470 GB/s), so the trunk's own head goes through it. Same weights, same arithmetic, different row blocking.
  if (head_fp8_)
    check(kernels::fp8_gemv_batch({static_cast<const std::uint8_t*>(ptr("lm_head.weight")), 1.0f, h_, logits_,
                                   VOCAB, HIDDEN, 1, 0, 0, row_scales_for("lm_head", 0, VOCAB)},
                                  s_),
          "lm_head");
  else
    check(kernels::nvfp4_gemv_batch({static_cast<const std::uint8_t*>(ptr("lm_head.weight")),
                                     static_cast<const std::uint8_t*>(ptr("lm_head.weight_scale")),
                                     scalar("lm_head.weight_scale_2", 1.0f), h_, logits_, VOCAB, HIDDEN, 1},
                                    s_),
          "lm_head");
}

bool Decoder::step(int token, int pos, int* next_token, std::string* error) {
  try {
    last_pos_ = pos;
    if (layer_split_ && layer_roles_ready_ && std::getenv("QWEN35MOE_BUSYCHECK")) {
      busy_probe("enter", pos, streams_[0], streams_[1], phys_[0], phys_[1]);
    }
    // Diagnostic (QWEN35MOE_DRAIN=1: drain card 0, 2: card 1, 3: both). Layer-eager divergence is
    // timing-dependent and memcheck-clean; bisect which card's tail is not waited on.
    if (layer_split_ && std::getenv("QWEN35MOE_DRAIN")) {
      const int drain_mode = std::atoi(std::getenv("QWEN35MOE_DRAIN"));
      if (layer_roles_ready_ && std::getenv("QWEN35MOE_LAYERDBG")) {
        const auto busy = [](cudaStream_t st) {
          const cudaError_t q = cudaStreamQuery(st);
          if (q == cudaSuccess) return false;
          cudaGetLastError();
          return true;
        };
        const bool b0 = busy(streams_[0]), b1 = busy(streams_[1]);
        if (b0 || b1) {
          std::fprintf(stderr, "[busy] pos=%d enter card0=%d card1=%d\n", pos, b0, b1);
          std::fflush(stderr);
        }
      }
      if (drain_mode == 1 || drain_mode == 3) {
        check(cudaSetDevice(phys_[0]), "drain 0");
        check(cudaDeviceSynchronize(), "drain 0 sync");
      }
      if (drain_mode == 2 || drain_mode == 3) {
        check(cudaSetDevice(phys_[1]), "drain 1");
        check(cudaDeviceSynchronize(), "drain 1 sync");
      }
      check(cudaSetDevice(dev0_), "drain restore");
    }
    check(cudaSetDevice(dev0_), "set device 0");
    bool meg_graphed = false;
    if (tp_megatron_) {
      if (std::array<DecodeGraph, 2>* pair = meg_graph_for(pos)) {
        std::string why;
        if (!meg_graph_run(pair, token, pos, &why)) throw std::runtime_error("meg graph replay: " + why);
        meg_graphed = true;
      } else {
        s_ = nullptr;
        cap_ = nullptr;
        tp_body(token, pos);
        primed_ = true;
      }
    } else if (DecodeGraph* graph = graph_for(pos)) {
      std::string why;
      // The replay goes to the capture stream, so the readback below has to follow it there rather than on the
      // legacy stream, which shares no ordering with it.
      s_ = graph->stream;
      cap_ = nullptr;
      if (!decode_graph_run(graph, token, pos, &why, rope_delta_)) throw std::runtime_error("step graph replay: " + why);
    } else if (tp_) {
      s_ = nullptr;
      cap_ = nullptr;
      tp_body(token, pos);
    } else {
      s_ = nullptr;
      cap_ = nullptr;
      body(token, pos, false);
      primed_ = true;  // a capture may now assume every module is loaded and every cache warm
    }
    // Measurement hook for the drafter's acceptance rate: append one record per step, {pos, token} then the
    // pre-final-norm residual, so an offline drafter can be fed exactly what the trunk saw. Off unless asked for,
    // and it forces a host copy per step, so it is a measurement path and not a serving path.
    if (const char* state_path = std::getenv("QWEN35MOE_DUMP_STATE")) {
      std::vector<float> host(HIDDEN);
      check(cudaMemcpy(host.data(), x_, HIDDEN * 4, cudaMemcpyDeviceToHost), "dump state");
      if (FILE* f = std::fopen(state_path, "ab")) {
        const int header[2] = {pos, token};
        std::fwrite(header, sizeof(int), 2, f);
        std::fwrite(host.data(), sizeof(float), HIDDEN, f);
        std::fclose(f);
      }
    }
    // Outside the graph: the argmax reads the logits and the host reads both back.
    int index = 0;
    if (tp_megatron_) {
      const int r0 = tp_lm_head_.out_rows[0];
      const int r1 = tp_lm_head_.out_rows[1];
      const cudaStream_t st0 = meg_graphed ? meg_cap_[0] : s_;
      const cudaStream_t st1 = meg_graphed ? meg_cap_[1] : s1_;
      if (!meg_graphed) {
        for (int d = 0; d < 2; ++d) {
          check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg argmax dev");
          check(dense::argmax(acts_[d].logits, d == 0 ? r0 : r1, acts_[d].argmax, acts_[d].argmax_val,
                              d == 0 ? st0 : st1),
                "meg argmax");
        }
      }
      int idx[2] = {0, 0};
      float val[2] = {-INFINITY, -INFINITY};
      const bool skip_logits = std::getenv("QWEN35MOE_NO_LOGITS_COPY") != nullptr;
      check(cudaSetDevice(dev0_), "meg read0");
      check(cudaMemcpyAsync(&idx[0], acts_[0].argmax, 4, cudaMemcpyDeviceToHost, st0), "meg idx0");
      check(cudaMemcpyAsync(&val[0], acts_[0].argmax_val, 4, cudaMemcpyDeviceToHost, st0), "meg val0");
      if (!skip_logits) {
        check(cudaMemcpyAsync(logits_host_.data(), acts_[0].logits, std::size_t(r0) * 4, cudaMemcpyDeviceToHost, st0),
              "meg logits0");
      }
      check(cudaSetDevice(dev1_), "meg read1");
      check(cudaMemcpyAsync(&idx[1], acts_[1].argmax, 4, cudaMemcpyDeviceToHost, st1), "meg idx1");
      check(cudaMemcpyAsync(&val[1], acts_[1].argmax_val, 4, cudaMemcpyDeviceToHost, st1), "meg val1");
      if (!skip_logits) {
        check(cudaMemcpyAsync(logits_host_.data() + r0, acts_[1].logits, std::size_t(r1) * 4, cudaMemcpyDeviceToHost,
                              st1),
              "meg logits1");
      }
      check(cudaSetDevice(dev0_), "meg sync0");
      check(cudaStreamSynchronize(st0), "meg sync0");
      check(cudaSetDevice(dev1_), "meg sync1");
      check(cudaStreamSynchronize(st1), "meg sync1");
      check(cudaSetDevice(dev0_), "meg restore");
      index = (val[1] > val[0]) ? (r0 + idx[1]) : idx[0];
    } else {
      check(dense::argmax(logits_, VOCAB, argmax_dev_, nullptr, s_), "argmax");
      read_back(&index, argmax_dev_, 4);
      read_back(logits_host_.data(), logits_, std::size_t(VOCAB) * 4);
    }
    top2_dump("step", pos, 0, logits_host_.data(), index);
    if (std::getenv("QWEN35MOE_HASH")) {
      // Measurement knob: a per-step FNV-1a over the full logits, to localize where two identical
      // trunks first disagree at the head without shipping the 600 KB stream anywhere.
      std::uint64_t hv = 1469598103934665603ull;
      const unsigned char* b = reinterpret_cast<const unsigned char*>(logits_host_.data());
      for (std::size_t i = 0; i < std::size_t(VOCAB) * 4; ++i) {
        hv ^= b[i];
        hv *= 1099511628211ull;
      }
      std::printf("[hash] pos=%d idx=%d h=%016llx\n", pos, index, static_cast<unsigned long long>(hv));
      std::fflush(stdout);
    }
    if (std::getenv("QWEN35MOE_DUMP") && pos == 4) {
      auto dump = [&](const char* file, const float* buffer, int count) {
        std::vector<float> host(count);
        check(cudaMemcpy(host.data(), buffer, count * 4, cudaMemcpyDeviceToHost), "dump");
        if (FILE* f = std::fopen(file, "wb")) {
          std::fwrite(host.data(), 4, count, f);
          std::fclose(f);
        }
      };
      dump("/tmp/qwen_final_x.bin", x_, HIDDEN);
      if (FILE* fl = std::fopen("/tmp/qwen_logits.bin", "wb")) {
        std::fwrite(logits_host_.data(), 4, VOCAB, fl);
        std::fclose(fl);
      }
      dump("/tmp/qwen_final_h.bin", h_, HIDDEN);
      // top 5
      int top[5] = {-1, -1, -1, -1, -1};
      for (int v = 0; v < VOCAB; ++v) {
        for (int k = 0; k < 5; ++k) {
          if (top[k] < 0 || logits_host_[std::size_t(v)] > logits_host_[std::size_t(top[k])]) {
            for (int m = 4; m > k; --m) top[m] = top[m - 1];
            top[k] = v;
            break;
          }
        }
      }
      std::printf("top5:");
      for (int k = 0; k < 5; ++k) std::printf(" %d(%.6g)", top[k], logits_host_[std::size_t(top[k])]);
      std::printf("\n");
    }
    *next_token = index;
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

// ------------------------------------------------------------------------------ tensor-parallel weights
//
// QWEN35MOE_SPLIT_MODE=tp gives every weight tensor all of its rows on both spans and half of its columns
// (placement.h, SplitAxis::Input), so a matmul is a partial over this span's columns and one round sums the two;
// `tp-output` gives each span whole output rows instead and a round gathers them. The activations are replicated:
// norms, residuals, the GDN recurrence and the rope/attention run on card 0 with the cache there, and each stage
// is enqueued on both cards. A group's partials are written straight into the block its round moves, so a group
// costs no extra copy.
//
// The round is collective.h's ring - one post_sum launch per card - and its cost was measured in situ on supra
// (2x RTX 5070 Ti, no P2P, K8V8, one round after another on the step's own streams):
//
//   512 floats   8.26 us      4096 floats   9.00 us      12288 floats  11.34 us
//   2048 floats  8.66 us      8192 floats  10.03 us
//
// A round is almost all flag round trip, so the count is what a token pays: 170 rounds, which take 1.82 ms at
// 1024 positions (6.40 ms a token against 4.58 with the exchange switched off). That measurement is also why a
// group rides one stream and one round instead of one round per matmul on its own slot and stream: overlapping
// three rounds needs two events per slot per group, and the host calls cost more than the overlap saves
// (measured: 7.66 ms a token at 1024 against 6.40, supra). QWEN35MOE_TP_STREAMS > 1 runs that form; the output-axis layout,
// whose planes cannot share a payload, is where it still applies.
//
// The block widths, by the number of floats one round moves. Every group fills its block exactly:
//   2048   linear `out_proj`; full-attention `o_proj`
//   4096   full-attention mixer broadcast (only without the KV-head cache plan); MoE `down` + shared `down`
//   9216   full-attention `q`/`k`/`v`; MoE routed `gate`+`up` + shared `gate`+`up`
//   12288  linear `in_proj_qkv` + `in_proj_z`
//
// The verify block runs the same groups with n rows in the payload, so a round costs its flag trip plus n times
// the bytes; the planes are column slices, so every round's width is the same on both cards. Its groups are
// split one projection at a time (q/k/v and qkv/z separately), which costs a few more flag trips than the
// single-token packing and keeps every activation buffer contiguous.

void Decoder::alloc_span_acts(int d) {
  int current = dev0_;
  check(cudaGetDevice(&current), "acts device");
  check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "acts device");
  Acts& a = acts_[d];
  if (d == 0) {
    a.x = x_;
    a.h = h_;
    a.h2 = h2_;
    a.y = y_;
    a.qkv = qkv_;
    a.qkv2 = qkv2_;
    a.z = z_;
    a.a = a_;
    a.b = b_;
    a.beta = beta_;
    a.g = g_;
    a.gout = gout_;
    a.q_lin = q_lin_;
    a.k_lin = k_lin_;
    a.v_lin = v_lin_;
    a.qgate = qgate_;
    a.k = k_;
    a.v = v_;
    a.attn = attn_;
    a.q_attn = q_attn_;
    a.gate_attn = gate_attn_;
    a.moe = moe_out_;
    a.shared = shared_out_;
    a.sh = shared_h_;
    a.su = shared_up_;
    a.gdn_state = gdn_state_;
    a.conv_state = conv_state_;
    a.ids = ids_dev_;
    a.weights = weights_dev_;
    a.router_logits = router_logits_;
    a.logits = logits_;
    a.argmax = argmax_dev_;
    a.argmax_val = argmax_val_dev_;
  } else {
    const std::size_t h4 = HIDDEN * 4;
    a.x = static_cast<float*>(alloc(h4));
    a.h = static_cast<float*>(alloc(h4));
    a.h2 = static_cast<float*>(alloc(h4));
    a.y = static_cast<float*>(alloc(h4));
    a.qkv = static_cast<float*>(alloc(LIN_CONV_DIM * 4));
    a.qkv2 = static_cast<float*>(alloc(LIN_CONV_DIM * 4));
    a.z = static_cast<float*>(alloc(LIN_VALUE_DIM_TOT * 4));
    a.a = static_cast<float*>(alloc(LIN_VALUE_HEADS * 4));
    a.b = static_cast<float*>(alloc(LIN_VALUE_HEADS * 4));
    a.beta = static_cast<float*>(alloc(LIN_VALUE_HEADS * 4));
    a.g = static_cast<float*>(alloc(LIN_VALUE_HEADS * 4));
    a.gout = static_cast<float*>(alloc(LIN_VALUE_DIM_TOT * 4));
    a.q_lin = static_cast<float*>(alloc(LIN_KEY_DIM_TOT * 4));
    a.k_lin = static_cast<float*>(alloc(LIN_KEY_DIM_TOT * 4));
    a.v_lin = static_cast<float*>(alloc(LIN_VALUE_DIM_TOT * 4));
    a.qgate = static_cast<float*>(alloc(Q_PROJ_ROWS * 4));
    a.k = static_cast<float*>(alloc(KV_DIM * 4));
    a.v = static_cast<float*>(alloc(KV_DIM * 4));
    a.attn = static_cast<float*>(alloc(Q_DIM * 4));
    a.q_attn = static_cast<float*>(alloc(Q_DIM * 4));
    a.gate_attn = static_cast<float*>(alloc(Q_DIM * 4));
    a.moe = static_cast<float*>(alloc(h4));
    a.shared = static_cast<float*>(alloc(h4));
    a.sh = static_cast<float*>(alloc(MOE_INTER * 4));
    a.su = static_cast<float*>(alloc(MOE_INTER * 4));
    const std::size_t state = std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4;
    const std::size_t conv = std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4;
    a.gdn_state = static_cast<float*>(alloc(state));
    a.conv_state = static_cast<float*>(alloc(conv));
    check(cudaMemset(a.gdn_state, 0, state), "state zero");
    check(cudaMemset(a.conv_state, 0, conv), "conv zero");
    a.ids = static_cast<int*>(alloc(attn::ROUTER_TOP_K * 4));
    a.weights = static_cast<float*>(alloc(attn::ROUTER_TOP_K * 4));
    a.router_logits = static_cast<float*>(alloc(std::size_t(attn::ROUTER_EXPERTS) * 4));
    a.logits = static_cast<float*>(alloc(std::size_t(VOCAB) * 4));
    a.argmax = static_cast<int*>(alloc(4));
    a.argmax_val = static_cast<float*>(alloc(4));
  }
  if (tp_) a.scale2 = static_cast<float*>(alloc(std::size_t(LAYERS) * EXPERTS * 3 * 4));
  check(cudaSetDevice(current), "acts restore device");
}

Decoder::TpMatmul Decoder::tp_matmul(const std::string& base, int rows, int cols, bool nvfp4) {
  TpMatmul m;
  m.rows = rows;
  m.cols = cols;
  const PlacedTensor* whole = plane(base + ".weight", 0);
  m.output = whole->split.axis == SplitAxis::Output || whole->split.axis == SplitAxis::OutputHead;
  m.split = whole->split.axis != SplitAxis::Replicated;
  m.scale = nvfp4 ? scalar(base + ".weight_scale_2", 1.0f) : scalar(base + ".weight_scale", 1.0f);
  for (int d = 0; d < 2; ++d) {
    const PlacedTensor* p = plane(base + ".weight", d);
    m.w[d] = static_cast<const std::uint8_t*>(span_base(d)) + p->offset;
    if (nvfp4) {
      m.s[d] = static_cast<const std::uint8_t*>(span_base(d)) + plane(base + ".weight_scale", d)->offset;
    }
    const SpanLayout own = span_layout(p->split, d);
    m.span_cols[d] = cols;
    m.span_begin[d] = 0;
    m.out_begin[d] = 0;
    m.out_rows[d] = rows;
    if (!m.split) continue;
    if (own.total == 0) {
      throw std::runtime_error("tp: " + base + " stores no extent to share");
    }
    if (m.output) {
      // Whole rows per span: the tensor's own outermost extent is the matmul's output width, so a stored row is
      // an output row and the round assembles what the two spans computed.
      if (std::uint64_t(rows) != own.total) {
        throw std::runtime_error("tp: " + base + " stores " + std::to_string(own.total) + " rows of a " +
                                 std::to_string(rows) + "-row matmul");
      }
      m.out_begin[d] = int(own.begin * std::uint64_t(rows) / own.total);
      m.out_rows[d] = int(own.count * std::uint64_t(rows) / own.total);
      continue;
    }
    if (std::uint64_t(cols) % own.total != 0) {
      throw std::runtime_error("tp: " + base + " stores " + std::to_string(own.total) + " columns of a " +
                               std::to_string(cols) + "-wide matmul");
    }
    m.span_cols[d] = int(own.count * std::uint64_t(cols) / own.total);
    m.span_begin[d] = int(own.begin * std::uint64_t(cols) / own.total);
  }
  if (!nvfp4)
    for (int d = 0; d < 2; ++d)
      m.row_scales[d] = row_scales_for(base, d, m.output ? m.out_rows[d] : rows);
  for (int d = 0; d < 2; ++d)
    if (m.row_scales[d]) ++row_scaled_planes_;
  return m;
}

void Decoder::build_tp_tables() {
  check(cudaSetDevice(dev0_), "tp tables");
  for (int l = 0; l < LAYERS; ++l) {
    TpLayer& t = tp_layers_[l];
    const std::string p = layer_name(l, "");
    if (!is_full_layer(l)) {
      t.in_qkv = tp_matmul(p + "linear_attn.in_proj_qkv", LIN_CONV_DIM, HIDDEN, false);
      t.in_z = tp_matmul(p + "linear_attn.in_proj_z", LIN_VALUE_DIM_TOT, HIDDEN, false);
      t.out_proj = tp_matmul(p + "linear_attn.out_proj", HIDDEN, LIN_VALUE_DIM_TOT, false);
      for (int d = 0; d < 2; ++d) {
        t.in_a[d] = static_cast<const std::uint8_t*>(span_base(d)) +
                    plane(p + "linear_attn.in_proj_a.weight", d)->offset;
        t.in_b[d] = static_cast<const std::uint8_t*>(span_base(d)) +
                    plane(p + "linear_attn.in_proj_b.weight", d)->offset;
        t.conv_w[d] = f32_on(p + "linear_attn.conv1d.weight", false, d);
        t.dt_bias[d] = f32_on(p + "linear_attn.dt_bias", false, d);
        t.a_log[d] = f32_on(p + "linear_attn.A_log", false, d);
        t.gdn_norm[d] = f32_on(p + "linear_attn.norm.weight", false, d);
      }
    } else {
      t.q_proj = tp_matmul(p + "self_attn.q_proj", Q_PROJ_ROWS, HIDDEN, false);
      t.k_proj = tp_matmul(p + "self_attn.k_proj", KV_DIM, HIDDEN, false);
      t.v_proj = tp_matmul(p + "self_attn.v_proj", KV_DIM, HIDDEN, false);
      t.o_proj = tp_matmul(p + "self_attn.o_proj", HIDDEN, Q_DIM, false);
      for (int d = 0; d < 2; ++d) {
        t.q_norm[d] = f32_on(p + "self_attn.q_norm.weight", true, d);
        t.k_norm[d] = f32_on(p + "self_attn.k_norm.weight", true, d);
      }
    }
    // The unsloth export's mixed dialect: routed and shared experts are NVFP4 in layers 0-31 and FP8 e4m3
    // with BF16 row scales in layers 32-39. Detect from the scale tensor's width, which is split-proof and
    // needs no weight tensor (NVFP4 ships weight_packed instead): FP8 pairs carry one BF16 per row.
    auto fp8_form = [&](const std::string& base) {
      const auto it = planes_.find(base + ".weight_scale");
      if (it == planes_.end()) return false;  // NVFP4: block scales live under the same name...
      const PlacedTensor* p = it->second[0];
      const PlacedTensor* w = nullptr;
      const auto wit = planes_.find(base + ".weight");
      if (wit != planes_.end()) w = wit->second[0];
      // ...but only the FP8 form has a BF16 [rows,1] scale AND a plain .weight tensor; the NVFP4 block
      // scale is e4m3 [rows, cols/16] and its weights are weight_packed.
      return w && p && p->bytes == w->bytes / 1024;
    };
    t.experts_fp8 = fp8_form(layer_name(l, "mlp.experts.0.gate_proj"));
    t.shared_fp8 = fp8_form(layer_name(l, "mlp.shared_expert.gate_proj"));
    t.shared_gate = tp_matmul(layer_name(l, "mlp.shared_expert.gate_proj"), SHARED_INTER, HIDDEN, !t.shared_fp8);
    t.shared_up = tp_matmul(layer_name(l, "mlp.shared_expert.up_proj"), SHARED_INTER, HIDDEN, !t.shared_fp8);
    t.shared_down = tp_matmul(layer_name(l, "mlp.shared_expert.down_proj"), HIDDEN, SHARED_INTER, !t.shared_fp8);
    for (int d = 0; d < 2; ++d) {
      t.input_norm[d] = f32_on(p + "input_layernorm.weight", true, d);
      t.post_norm[d] = f32_on(p + "post_attention_layernorm.weight", true, d);
      t.router[d] = static_cast<const std::uint8_t*>(span_base(d)) + plane(layer_name(l, "mlp.gate.weight"), d)->offset;
      t.shared_gate_w[d] = reinterpret_cast<const __nv_bfloat16*>(
          static_cast<const std::uint8_t*>(span_base(d)) +
          plane(layer_name(l, "mlp.shared_expert_gate.weight"), d)->offset);
    }

    // The routed experts: one stride per expert on each span, so the block base and the per-projection offsets
    // are all the decoder's expert passes need. Every span holds every expert's plane, so `stride_span` is the
    // span's per-expert size rather than a subset of the experts.
    const LayerPlan& lp = arena_->plan.layers[std::size_t(l)];
    if (!lp.has_experts) throw std::runtime_error("tp: layer " + std::to_string(l) + " has no expert block");
    for (int d = 0; d < 2; ++d) {
      TpExpertBlock& b = t.experts[d];
      b.base = static_cast<const std::uint8_t*>(span_base(d)) + lp.experts.arena_offset_span[d];
      b.stride = std::int64_t(lp.experts.stride_span[d]);
      for (const TensorSlot& slot : lp.experts.slots) {
        const std::int64_t off = std::int64_t(slot.span_offset[d]);
        const SpanLayout own = span_layout(slot.split, d);
        const bool gate = slot.projection == Projection::GateProj || slot.projection == Projection::GateUpProj;
        const bool up = slot.projection == Projection::UpProj;
        const bool down = slot.projection == Projection::DownProj;
        if (slot.artifact == Artifact::Weight) {
          if (gate) b.gate_w = off;
          if (up) b.up_w = off;
          if (down) b.down_w = off;
          if (!own.split()) {
            throw std::runtime_error("tp: layer " + std::to_string(l) + " keeps expert " +
                                     std::to_string(int(slot.projection)) +
                                     " whole; the expert planes must be split");
          }
          if (own.axis == SplitAxis::Output) {
            // Each span owns whole rows of every expert, so its plane is the expert's row range and the matmul
            // reads the whole input width. A packed expert block would be split on the expert axis, which this
            // pass does not serve: both spans must hold every expert.
            if (slot.projection == Projection::GateUpProj) {
              throw std::runtime_error("tp: layer " + std::to_string(l) +
                                       " packs gate/up into one expert tensor, which the output-axis layout "
                                       "splits on the expert axis");
            }
            const std::uint64_t total = (gate || up) ? MOE_INTER : HIDDEN;
            if (gate || up) {
              b.gate_cols = HIDDEN;
              b.gate_begin = 0;
              b.row_begin = int(own.begin * total / own.total);
              b.row_count = int(own.count * total / own.total);
            }
            if (down) {
              b.down_cols = MOE_INTER;
              b.down_h_begin = 0;
              b.down_row_begin = int(own.begin * total / own.total);
              b.down_row_count = int(own.count * total / own.total);
            }
          } else {
            // gate/up reduce over HIDDEN, down over MOE_INTER; the plane's range is a fraction of each.
            if (gate || up) {
              b.gate_cols = int(own.count * std::uint64_t(HIDDEN) / own.total);
              b.gate_begin = int(own.begin * std::uint64_t(HIDDEN) / own.total);
            }
            if (down) {
              b.down_cols = int(own.count * std::uint64_t(MOE_INTER) / own.total);
              b.down_h_begin = int(own.begin * std::uint64_t(MOE_INTER) / own.total);
            }
          }
        } else if (slot.artifact == Artifact::WeightScale) {
          if (gate) b.gate_s = off;
          if (up) b.up_s = off;
          if (down) b.down_s = off;
        }
      }
      if (b.gate_cols % kExpertWarpCols != 0 || b.down_cols % kExpertWarpCols != 0) {
        throw std::runtime_error("tp: layer " + std::to_string(l) + " expert planes are " +
                                 std::to_string(b.gate_cols) + "/" + std::to_string(b.down_cols) +
                                 " columns, not a multiple of " + std::to_string(kExpertWarpCols));
      }
    }
  }

  // Per-expert weight_scale_2, once per layer and expert, on both cards: the expert pass resolves the router
  // ids on the device and needs the matching per-tensor scale there.
  std::vector<float> scale2(std::size_t(LAYERS) * EXPERTS * 3, 1.0f);
  for (int l = 0; l < LAYERS; ++l) {
    for (int e = 0; e < EXPERTS; ++e) {
      const std::string ebase = layer_name(l, "mlp.experts.") + std::to_string(e) + ".";
      const std::size_t at = (std::size_t(l) * EXPERTS + std::size_t(e)) * 3;
      scale2[at] = scalar(ebase + "gate_proj.weight_scale_2", 1.0f);
      scale2[at + 1] = scalar(ebase + "up_proj.weight_scale_2", 1.0f);
      scale2[at + 2] = scalar(ebase + "down_proj.weight_scale_2", 1.0f);
    }
  }
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp scale2 device");
    check(cudaMemcpy(acts_[d].scale2, scale2.data(), scale2.size() * sizeof(float), cudaMemcpyHostToDevice),
          "tp scale2");
  }
  check(cudaSetDevice(dev0_), "tp tables");

  for (int d = 0; d < 2; ++d) {
    const PlacedTensor* embed = plane("model.language_model.embed_tokens.weight", d);
    tp_embed_[d] = reinterpret_cast<const __nv_bfloat16*>(static_cast<const std::uint8_t*>(span_base(d)) +
                                                          embed->offset);
    // The vocab-split table's row range: `begin` is this span's first row in the stored table, `count` its rows.
    embed_lo_[d] = int(embed->split.begin[std::size_t(d)]);
    embed_hi_[d] = embed_lo_[d] + int(embed->split.count[std::size_t(d)]);
    embed_split_ = embed_split_ || embed->split.axis == SplitAxis::Output;
    tp_final_norm_[d] = f32_on("model.language_model.norm.weight", true, d);
  }
  if (embed_split_ && (embed_lo_[0] != 0 || embed_hi_[1] != VOCAB)) {
    throw std::runtime_error("vocab-split embedding: the spans do not cover the vocabulary");
  }
  if (embed_split_) {
    check(cudaSetDevice(dev0_), "tp embed row device");
    embed_row_ = static_cast<float*>(alloc(std::size_t(HIDDEN) * sizeof(float)));
  }
  // The head is 286 MB per token and is replicated on both spans: one card runs it, so the other's bandwidth
  // is not spent on a second copy of the same argmax.
  tp_lm_head_ = tp_matmul("lm_head", VOCAB, HIDDEN, !head_fp8_);
  if (row_scaled_planes_ || head_fp8_) {
    std::printf("[qwen35moe] unsloth FP8 form: %d row-scaled planes, lm_head %s\n", row_scaled_planes_,
                head_fp8_ ? "FP8 + row scales" : "NVFP4");
    std::fflush(stdout);
  }

  for (int b = 0; b < 4; ++b) {
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp staging device");
      tp_stage_[d][b] = static_cast<float*>(alloc(std::size_t(kTpWidths[b]) * 4));
      check(cudaMemset(tp_stage_[d][b], 0, std::size_t(kTpWidths[b]) * 4), "tp staging zero");
    }
  }
  tp_exchange_init();
  for (int d = 0; d < 2; ++d) {
    // A mixer's output is its collective block itself, so the residual reads it where the collective left it.
    acts_[d].y = tp_stage_[d][kTpSmall];
  }
  check(cudaSetDevice(dev0_), "tp tables");
}

// ---------------------------------------------------------------------------------------- the exchange
//
// One round is collective.h's ring: a card's partial goes into its slot, the same launch waits for the peer's
// fill and adds it in place, so a round is one launch per card and the cross-card edge is a flag in mapped host
// memory rather than an event on the host's critical path. The round rides the card's own step stream, and the
// sections below give the measurements behind that.

void Decoder::tp_exchange_init() {
  std::string why;
  // The ring holds one round's widest payload. A token's widest group is 12288 floats (in_proj_qkv + in_proj_z),
  // the verify block's is that group over BATCH_MAX rows, and a prefill chunk's is the grouped MoE stage over
  // kPrefillRows rows (9216 a row), so the ring is sized for the widest of the three.
  const int chunk_payload = (tp_megatron_ ? HIDDEN : kChunkMoeWidth) * kPrefillRows;
  const int cols = tp_megatron_ ? std::max(HIDDEN * kernels::BATCH_MAX, chunk_payload)
                                : std::max(kTpRingCols * kernels::BATCH_MAX, chunk_payload);
  if (!tp_ring_.init(dev0_, dev1_, cols, 3, &why)) {
    throw std::runtime_error("tp exchange ring (" + std::to_string(cols) + " floats): " + why);
  }
  // QWEN35MOE_TP_SPIN=1 (PR-2b PR-0): the round-phase histogram, armed on both cards' rings.
  if (std::getenv("QWEN35MOE_TP_SPIN")) {
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "spin probe alloc device");
      spin_probe_[d] = static_cast<unsigned long long*>(alloc(24 * sizeof(unsigned long long)));
      check(cudaMemset(spin_probe_[d], 0, 24 * sizeof(unsigned long long)), "spin probe zero");
      tp_ring_.set_spin_probe(d, spin_probe_[d]);
    }
    check(cudaSetDevice(dev0_), "spin probe alloc restore");
  }
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "exchange device");
    // A span's own output rows before a gather: half a round's payload, the widest such block the step makes.
    tp_own_[d] = static_cast<float*>(alloc(std::size_t(kTpRingCols / 2 + 4) * 4));
  }
  check(cudaSetDevice(dev0_), "exchange device");
}

void Decoder::tp_exchange_free() {
  int current = -1;
  const bool have_current = cudaGetDevice(&current) == cudaSuccess;
  tp_ring_.release();
  for (int d = 0; d < 2; ++d) {
    if (!spin_probe_[d]) continue;
    cudaSetDevice(d == 0 ? dev0_ : dev1_);
    cudaFree(spin_probe_[d]);
    spin_probe_[d] = nullptr;
  }
  for (int d = 0; d < 2; ++d) {
    if (!tp_own_[d]) continue;
    cudaSetDevice(d == 0 ? dev0_ : dev1_);
    cudaFree(tp_own_[d]);
    tp_own_[d] = nullptr;
  }
  if (embed_row_) {
    cudaSetDevice(dev0_);
    cudaFree(embed_row_);
    embed_row_ = nullptr;
  }
  if (have_current && current >= 0) cudaSetDevice(current);
}

void Decoder::tp_gemv(int card, const TpMatmul& m, const float* x, float* y, int rows, cudaStream_t st) {
  if (m.nvfp4()) {
    quant::Nvfp4GemvArgs g;
    g.w = m.w[card];
    g.scales = m.s[card];
    g.scale = m.scale;
    g.x = x + m.span_begin[card];
    g.y = y;
    g.rows = rows;
    g.cols = m.span_cols[card];
    check(quant::nvfp4_gemv(g, st), "tp matmul");
    return;
  }
  quant::Fp8GemvArgs g;
  g.w = m.w[card];
  g.scale = m.scale;
  g.row_scales = m.row_scales[card];
  g.x = x + m.span_begin[card];
  g.y = y;
  g.rows = rows;
  g.cols = m.span_cols[card];
  check(quant::fp8_gemv(g, st), "tp matmul");
}

void Decoder::tp_gemv_local(int card, const TpMatmul& m, const float* x, float* y, cudaStream_t st) {
  const int rows = m.output ? m.out_rows[card] : m.rows;
  const int cols = m.span_cols[card];
  if (m.nvfp4()) {
    if (rows % 8 == 0 && cols % 256 == 0) {
      check(kernels::nvfp4_gemv_batch({m.w[card], m.s[card], m.scale, x, y, rows, cols, 1}, st), "meg nvfp4");
      return;
    }
    quant::Nvfp4GemvArgs g;
    g.w = m.w[card];
    g.scales = m.s[card];
    g.scale = m.scale;
    g.x = x;
    g.y = y;
    g.rows = rows;
    g.cols = cols;
    check(quant::nvfp4_gemv(g, st), "meg matmul");
    return;
  }
  if (rows % 8 == 0 && cols % 256 == 0) {
    check(kernels::fp8_gemv_batch({m.w[card], m.scale, x, y, rows, cols, 1, 0, 0, m.row_scales[card]}, st),
          "meg fp8");
    return;
  }
  quant::Fp8GemvArgs g;
  g.w = m.w[card];
  g.scale = m.scale;
  g.row_scales = m.row_scales[card];
  g.x = x;
  g.y = y;
  g.rows = rows;
  g.cols = cols;
  check(quant::fp8_gemv(g, st), "meg matmul");
}

// Several of this span's FP8 projections that share one input row, in a single launch. The single-token
// tensor-parallel step issues ~624 kernels per card per token and most of them sit at the launch-latency
// floor, so the projections reading the same activation are worth merging: q/k/v (10 full-attention layers)
// and in_qkv/in_z (30 GDN layers). Grouping also widens the grid, which matters for the small planes — k_proj
// and v_proj are 256 rows each, 32 blocks on a 70-SM card, far too few to approach the DRAM rate alone.
//
// Bitwise-neutral by construction: every entry must be FP8, must pass the same rows/cols gate tp_gemv_local
// applies before it will use the batched kernel, and must share `cols`. Anything else falls back to the
// separate calls, so a shape this cannot serve behaves exactly as it did before. The grouped kernel computes
// each row through the same device helper the standalone kernel calls, with an entry-relative row index and
// its own per-block alignment choice, so a row's reduction order is unchanged. Asserted memcmp-equal against
// the separate launches by kernels_qwen35moe_gemv_group.
void Decoder::tp_gemv_group(int card, const TpMatmul* const* m, float* const* y, int count, const float* x,
                            cudaStream_t st) {
  kernels::Fp8GemvGroupArgs g;
  int cols = -1;
  bool groupable = count >= 2 && count <= kernels::kGemvGroupMax;
  for (int i = 0; groupable && i < count; ++i) {
    const TpMatmul& mm = *m[i];
    const int rows = mm.output ? mm.out_rows[card] : mm.rows;
    const int c = mm.span_cols[card];
    // The same gate tp_gemv_local uses to pick the batched kernel over the scalar fallback; rows % 8 is also
    // exactly kGemvRowsPerBlock, which is what keeps a block inside one entry.
    if (mm.nvfp4() || rows % 8 || c % 256) {
      groupable = false;
      break;
    }
    if (cols < 0) {
      cols = c;
    } else if (c != cols) {
      groupable = false;  // an input-axis split would give this tensor a different width
      break;
    }
    g.e[i].w = mm.w[card];
    g.e[i].scale = mm.scale;
    g.e[i].rows = rows;
    g.e[i].y = y[i];
    g.e[i].row_scales = mm.row_scales[card];
  }
  if (!groupable) {
    for (int i = 0; i < count; ++i) tp_gemv_local(card, *m[i], x, y[i], st);
    return;
  }
  g.count = count;
  g.x = x;
  g.cols = cols;
  g.n = 1;
  check(kernels::fp8_gemv_group(g, st), "meg grouped gemv");
}

void Decoder::tp_mm(int card, const TpMatmul& m, const float* x, float* block, int offset) {
  const cudaStream_t st = card == 0 ? s_ : s1_;
  // The input-axis layout leaves a partial the round sums in place; the output-axis one leaves this span's rows
  // in its own block and the round assembles the whole vector from the two.
  float* y = m.output ? tp_own_[card] : block + offset;
  tp_gemv(card, m, x, y, m.output ? m.out_rows[card] : m.rows, st);
  if (!m.split || tp_nocoll_) return;
  if (m.output) {
    GatherShape shape;
    shape.total = m.rows;
    for (int d = 0; d < 2; ++d) {
      shape.begin[d] = m.out_begin[d];
      shape.count[d] = m.out_rows[d];
    }
    check(tp_ring_.post_gather(card, 0, y, shape, block + offset, st), "tp gather");
  } else {
    check(tp_ring_.post_sum(card, 0, block + offset, block + offset, m.rows, st), "tp sum");
  }
  ++tp_collectives_;
}

void Decoder::tp_sum_round(int card, float* block, int n) {
  if (tp_nocoll_) return;
  check(tp_ring_.post_sum(card, 0, block, block, n, card == 0 ? s_ : s1_), "tp sum");
  ++tp_collectives_;
}

void Decoder::tp_broadcast(int bucket) {
  if (tp_nocoll_) return;
  // A gather with an empty span 1 range: card 1 contributes nothing and both cards end with card 0's block, so
  // the receiving side needs no zeroed staging and no memset.
  const int n = kTpWidths[bucket];
  GatherShape shape;
  shape.total = n;
  shape.begin[0] = 0;
  shape.count[0] = n;
  shape.begin[1] = 0;
  shape.count[1] = 0;
  const int slot = tp_round_seq_++ & 1;  // PR-2b-5: B-side alternation (see tp_batch_round)
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "broadcast device");
    check(tp_ring_.post_gather(d, slot, tp_stage_[d][bucket], shape, tp_stage_[d][bucket], d == 0 ? s_ : s1_),
          "broadcast gather");
  }
  check(cudaSetDevice(dev0_), "broadcast device");
  ++tp_collectives_;
}

void Decoder::tp_linear_layer(int l, int pos) {
  (void)pos;
  if (tp_megatron_) {
    const TpLayer& t = tp_layers_[l];
    int slot = 0;
    for (int i = 0; i < l; ++i) slot += is_full_layer(i) ? 0 : 1;
    constexpr int kHalfConv = LIN_CONV_DIM / 2;
    constexpr int kHalfVH = LIN_VALUE_HEADS / 2;
    constexpr int kHalfKH = LIN_KEY_HEADS / 2;
    constexpr int kHalfK = LIN_KEY_DIM_TOT / 2;
    for (int d = 0; d < 2; ++d) {
      const Acts& a = acts_[d];
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg linear");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      tp_gemv_local(d, t.in_qkv, a.h, a.qkv, st);
      tp_gemv_local(d, t.in_z, a.h, a.z, st);
      check(dense::gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(t.in_a[d]), a.h, a.a, kHalfVH, HIDDEN, st),
            "meg in_proj_a");
      check(dense::gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(t.in_b[d]), a.h, a.b, kHalfVH, HIDDEN, st),
            "meg in_proj_b");
      float* conv_hist = a.conv_state + std::size_t(slot) * (CONV_K - 1) * LIN_CONV_DIM;
      gdn::ConvStepArgs conv;
      conv.x = a.qkv;
      conv.weight = t.conv_w[d];
      conv.history = conv_hist;
      conv.y = a.qkv2;
      conv.conv_dim = kHalfConv;
      check(gdn::conv_silu_step(conv, st), "meg conv");
      gdn::GdnGateArgs gates;
      gates.a = a.a;
      gates.b = a.b;
      gates.dt_bias = t.dt_bias[d];
      gates.a_log = t.a_log[d];
      gates.beta = a.beta;
      gates.g = a.g;
      gates.heads = kHalfVH;
      check(gdn::gdn_gates(gates, st), "meg gdn gates");
      const float* q_ptr = a.qkv2;
      const float* k_ptr = a.qkv2 + kHalfK;
      const float* v_ptr = a.qkv2 + 2 * kHalfK;
      if (grouped_qkv_) {
        gdn::GatherQkvArgs g;
        g.qkv = a.qkv2;
        g.q = a.q_lin;
        g.k = a.k_lin;
        g.v = a.v_lin;
        g.key_heads = kHalfKH;
        g.key_dim = LIN_KEY_DIM;
        g.value_heads = kHalfVH;
        g.value_dim = LIN_VALUE_DIM;
        check(gdn::gather_qkv_grouped(g, st), "meg gather qkv");
        q_ptr = a.q_lin;
        k_ptr = a.k_lin;
        v_ptr = a.v_lin;
      }
      gdn::GdnStepArgs step;
      step.q = q_ptr;
      step.k = k_ptr;
      step.v = v_ptr;
      step.beta = a.beta;
      step.g = a.g;
      step.state = a.gdn_state + std::size_t(slot) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM;
      step.out = a.gout;
      step.v_heads = kHalfVH;
      check(gdn::gdn_recurrent_step(step, st), "meg gdn step");
      gdn::GatedNormArgs norm;
      norm.x = a.gout;
      norm.z = a.z;
      norm.weight = t.gdn_norm[d];
      norm.v_heads = kHalfVH;
      norm.v_dim = LIN_VALUE_DIM;
      norm.eps = EPS;
      check(gdn::gated_norm(norm, st), "meg gdn norm");
      tp_gemv_local(d, t.out_proj, a.gout, tp_stage_[d][kTpSmall], st);
      tp_sum_round(d, tp_stage_[d][kTpSmall], HIDDEN);
    }
    return;
  }
  const TpLayer& t = tp_layers_[l];
  // Group A: in_proj_qkv and in_proj_z read the same normed row. Their partials are contiguous in the linear
  // block, so the input-axis layout sums both with one round: a round costs a flag round trip plus its bytes, and
  // two rounds of 8192 and 4096 floats measure 10.03 + 8.98 us against 11.34 for the single 12288-float one. The
  // output-axis layout owns rows instead, so each plane needs its own gather.
  for (int d = 0; d < 2; ++d) {
    const Acts& a = acts_[d];
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
    float* stage = tp_stage_[d][kTpLinear];
    if (!tp_output_) {
      tp_gemv(d, t.in_qkv, a.h, stage, LIN_CONV_DIM, d == 0 ? s_ : s1_);
      tp_gemv(d, t.in_z, a.h, stage + LIN_CONV_DIM, LIN_VALUE_DIM_TOT, d == 0 ? s_ : s1_);
      tp_sum_round(d, stage, kTpWidths[kTpLinear]);
    } else {
      tp_mm(d, t.in_qkv, a.h, stage, 0);
      tp_mm(d, t.in_z, a.h, stage, LIN_CONV_DIM);
    }
  }

  for (int d = 0; d < 2; ++d) {
    const Acts& a = acts_[d];
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    const float* qkv = tp_stage_[d][kTpLinear];
    const float* z = tp_stage_[d][kTpLinear] + LIN_CONV_DIM;
    check(dense::gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(t.in_a[d]), a.h, a.a, LIN_VALUE_HEADS, HIDDEN, st),
          "tp in_proj_a");
    check(dense::gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(t.in_b[d]), a.h, a.b, LIN_VALUE_HEADS, HIDDEN, st),
          "tp in_proj_b");

    int slot = 0;
    for (int i = 0; i < l; ++i) slot += is_full_layer(i) ? 0 : 1;
    float* conv_hist = a.conv_state + std::size_t(slot) * (CONV_K - 1) * LIN_CONV_DIM;
    gdn::ConvStepArgs conv;
    conv.x = qkv;
    conv.weight = t.conv_w[d];
    conv.history = conv_hist;
    conv.y = a.qkv2;
    conv.conv_dim = LIN_CONV_DIM;
    check(gdn::conv_silu_step(conv, st), "tp conv");

    gdn::GdnGateArgs gates;
    gates.a = a.a;
    gates.b = a.b;
    gates.dt_bias = t.dt_bias[d];
    gates.a_log = t.a_log[d];
    gates.beta = a.beta;
    gates.g = a.g;
    gates.heads = LIN_VALUE_HEADS;
    check(gdn::gdn_gates(gates, st), "tp gdn gates");

    const float* q_ptr = a.qkv2;
    const float* k_ptr = a.qkv2 + LIN_KEY_DIM_TOT;
    const float* v_ptr = a.qkv2 + 2 * LIN_KEY_DIM_TOT;
    if (grouped_qkv_) {
      gdn::GatherQkvArgs g;
      g.qkv = a.qkv2;
      g.q = a.q_lin;
      g.k = a.k_lin;
      g.v = a.v_lin;
      g.key_heads = LIN_KEY_HEADS;
      g.key_dim = LIN_KEY_DIM;
      g.value_heads = LIN_VALUE_HEADS;
      g.value_dim = LIN_VALUE_DIM;
      check(gdn::gather_qkv_grouped(g, st), "tp gather qkv");
      q_ptr = a.q_lin;
      k_ptr = a.k_lin;
      v_ptr = a.v_lin;
    }

    gdn::GdnStepArgs step;
    step.q = q_ptr;
    step.k = k_ptr;
    step.v = v_ptr;
    step.beta = a.beta;
    step.g = a.g;
    step.state = a.gdn_state + std::size_t(slot) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM;
    step.out = a.gout;
    step.v_heads = LIN_VALUE_HEADS;
    check(gdn::gdn_recurrent_step(step, st), "tp gdn step");

    gdn::GatedNormArgs norm;
    norm.x = a.gout;
    norm.z = z;
    norm.weight = t.gdn_norm[d];
    norm.v_heads = LIN_VALUE_HEADS;
    norm.v_dim = LIN_VALUE_DIM;
    norm.eps = EPS;
    check(gdn::gated_norm(norm, st), "tp gdn norm");
  }

  // Group B: out_proj over the mixer output.
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
    tp_mm(d, t.out_proj, acts_[d].gout, tp_stage_[d][kTpSmall], 0);
  }
}

void Decoder::tp_full_layer(int l, int pos) {
  const TpLayer& t = tp_layers_[l];
  if (tp_megatron_) {
    constexpr int per_card = HEADS / 2;
    const int splits = splits_at(pos);
    const KvBands& bands = kv_bands_[l / FULL_ATTENTION_INTERVAL];
    for (int d = 0; d < 2; ++d) {
      Acts& a = acts_[d];
      const KvBand& band = bands.bands[d];
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg full");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      tp_gemv_local(d, t.q_proj, a.h, a.qgate, st);
      tp_gemv_local(d, t.k_proj, a.h, a.k + std::size_t(d) * HEAD_DIM, st);
      tp_gemv_local(d, t.v_proj, a.h, a.v + std::size_t(d) * HEAD_DIM, st);

      attn::SplitQGateArgs split;
      split.qgate = a.qgate;
      split.q = a.q_attn + std::size_t(d) * per_card * HEAD_DIM;
      split.gate = a.gate_attn + std::size_t(d) * per_card * HEAD_DIM;
      split.heads = per_card;
      split.head_dim = HEAD_DIM;
      check(attn::split_q_gate(split, st), "meg split q gate");

      attn::NormRopeArgs rope;
      rope.q = a.q_attn + std::size_t(d) * per_card * HEAD_DIM;
      rope.k = a.k + std::size_t(d) * HEAD_DIM;
      rope.q_weight = t.q_norm[d];
      rope.k_weight = t.k_norm[d];
      rope.pos = pos + rope_delta_;
      rope.eps = EPS;
      rope.q_heads = per_card;
      rope.kv_heads = 1;
      check(attn::qk_norm_rope(rope, st), "meg qk norm rope");

      attn::DecodeAttnArgs dec;
      dec.q = a.q_attn;
      dec.k_new = a.k;
      dec.v_new = a.v;
      dec.k_cache = band.k;
      dec.v_cache = band.v;
      dec.kv_type_k = kv_type_k_;
      dec.kv_type_v = kv_type_v_;
      dec.impl = attn_step_mma_ ? attn::kAttnMma : attn::kAttnFfma;
      dec.out = a.attn;
      dec.pos = pos;
      dec.max_pos = bands.max_pos;
      dec.pos_begin = band.pos_begin;
      dec.pos_end = band.pos_end;
      dec.kv_heads = 1;
      dec.kv_head_base = d;
      dec.head_begin = d * per_card;
      dec.head_count = per_card;
      dec.partial = tp_kv_partial_[d];
      dec.splits = splits;
      dec.col_begin = 0;
      check(attn::decode_kv_store(dec, st), "meg kv store");
      check(attn::decode_split(dec, splits, st), "meg attn split");
      check(attn::decode_combine(dec, st), "meg attn combine");

      attn::OutputGateArgs gate;
      gate.x = a.attn + std::size_t(d) * per_card * HEAD_DIM;
      gate.gate = a.gate_attn + std::size_t(d) * per_card * HEAD_DIM;
      gate.count = per_card * HEAD_DIM;
      check(attn::output_gate(gate, st), "meg output gate");

      tp_gemv_local(d, t.o_proj, a.attn + std::size_t(d) * per_card * HEAD_DIM, tp_stage_[d][kTpSmall], st);
      tp_sum_round(d, tp_stage_[d][kTpSmall], HIDDEN);
    }
    return;
  }
  // Group A: q, k and v read the same normed row. The input-axis layout sums all three with one 9216-float round
  // (10.64 us against 10.03 + 2 x 8.26 for one per plane); the output-axis layout gathers each plane.
  for (int d = 0; d < 2; ++d) {
    const Acts& a = acts_[d];
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
    float* stage = tp_stage_[d][kTpAttention];
    const cudaStream_t st = d == 0 ? s_ : s1_;
    if (!tp_output_) {
      tp_gemv(d, t.q_proj, a.h, stage, Q_PROJ_ROWS, st);
      tp_gemv(d, t.k_proj, a.h, stage + Q_PROJ_ROWS, KV_DIM, st);
      tp_gemv(d, t.v_proj, a.h, stage + Q_PROJ_ROWS + KV_DIM, KV_DIM, st);
      tp_sum_round(d, stage, kTpWidths[kTpAttention]);
    } else {
      tp_mm(d, t.q_proj, a.h, stage, 0);
      tp_mm(d, t.k_proj, a.h, stage, Q_PROJ_ROWS);
      tp_mm(d, t.v_proj, a.h, stage, Q_PROJ_ROWS + KV_DIM);
    }
  }

  // The mixer. With a KV-head cache each card owns one KV head over the whole position range and runs the query
  // heads that group onto it, so both caches are read at the same time and nothing about the mixer crosses the
  // link: card d splits its own half of the summed qgate block, norms and rotates it, attends its own cache,
  // gates its own heads and hands its o_proj plane the half it reads. Without that plan the cache is one block
  // on card 0 and the mixer output is broadcast to card 1, which is the term the plan exists to remove.
  if (!tp_head_split_) {
    check(cudaSetDevice(dev0_), "set device 0");
    const float* qgate = tp_stage_[0][kTpAttention];
    const float* k_new = tp_stage_[0][kTpAttention] + Q_PROJ_ROWS;
    const float* v_new = tp_stage_[0][kTpAttention] + Q_PROJ_ROWS + KV_DIM;
    attn::SplitQGateArgs split;
    split.qgate = qgate;
    split.q = q_attn_;
    split.gate = gate_attn_;
    split.heads = HEADS;
    split.head_dim = HEAD_DIM;
    check(attn::split_q_gate(split, s_), "tp split q gate");

    attn::NormRopeArgs rope;
    rope.q = q_attn_;
    rope.k = const_cast<float*>(k_new);
    rope.q_weight = t.q_norm[0];
    rope.k_weight = t.k_norm[0];
    rope.pos = pos + rope_delta_;
    rope.eps = EPS;
    at(rope, offsetof(attn::NormRopeArgs, pos),
       [&] { check(attn::qk_norm_rope(rope, s_), "tp qk norm rope"); }, true);

    const KvBands& bands = kv_bands_[l / FULL_ATTENTION_INTERVAL];
    attn::DecodeAttnArgs dec;
    dec.q = q_attn_;
    dec.k_new = const_cast<float*>(k_new);
    dec.v_new = const_cast<float*>(v_new);
    dec.k_cache = bands.bands[0].k;
    dec.v_cache = bands.bands[0].v;
    dec.kv_type_k = kv_type_k_;
    dec.kv_type_v = kv_type_v_;
    dec.impl = attn_step_mma_ ? attn::kAttnMma : attn::kAttnFfma;
    dec.out = tp_stage_[0][kTpMid];  // the mixer output, gathered to card 1 right after
    dec.pos = pos;
    dec.max_pos = max_pos_;
    dec.partial = kv_partial_;
    dec.splits = splits_at(pos);
    if (bands.count == 2) throw std::runtime_error("tp: the cache stays one band on card 0");
    at(dec, offsetof(attn::DecodeAttnArgs, pos), [&] { check(attn::decode_attention(dec, s_), "tp attention"); });

    attn::OutputGateArgs gate;
    gate.x = tp_stage_[0][kTpMid];
    gate.gate = gate_attn_;
    gate.count = Q_DIM;
    check(attn::output_gate(gate, s_), "tp output gate");
    tp_broadcast(kTpMid);
  } else {
    const int per_card = HEADS / 2;
    const int splits = splits_at(pos);
    const KvBands& bands = kv_bands_[l / FULL_ATTENTION_INTERVAL];
    if (bands.count != 2 || !bands.by_head) throw std::runtime_error("tp: a KV-head cache plan was expected");
    for (int d = 0; d < 2; ++d) {
      Acts& a = acts_[d];
      const KvBand& band = bands.bands[d];
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      // Both cards hold the summed qgate/k/v block, so this is two local passes over it, not a transfer. The
      // query is split for all HEADS because the kernel indexes q by absolute head; only the store, the split
      // and the combine are cut to this card's heads.
      float* k_new = tp_stage_[d][kTpAttention] + Q_PROJ_ROWS;
      float* v_new = k_new + KV_DIM;
      attn::SplitQGateArgs split;
      split.qgate = tp_stage_[d][kTpAttention];
      split.q = a.q_attn;
      split.gate = a.gate_attn;
      split.heads = HEADS;
      split.head_dim = HEAD_DIM;
      check(attn::split_q_gate(split, st), "tp split q gate");

      attn::NormRopeArgs rope;
      rope.q = a.q_attn;
      rope.k = k_new;
      rope.q_weight = t.q_norm[d];
      rope.k_weight = t.k_norm[d];
      rope.pos = pos + rope_delta_;
      rope.eps = EPS;
      check(attn::qk_norm_rope(rope, st), "tp qk norm rope");

      attn::DecodeAttnArgs dec;
      dec.q = a.q_attn;
      dec.k_new = k_new;
      dec.v_new = v_new;
      dec.k_cache = band.k;
      dec.v_cache = band.v;
      dec.kv_type_k = kv_type_k_;
      dec.kv_type_v = kv_type_v_;
      dec.impl = attn_step_mma_ ? attn::kAttnMma : attn::kAttnFfma;
      dec.out = a.attn;
      dec.pos = pos;
      dec.max_pos = bands.max_pos;
      dec.pos_begin = band.pos_begin;  // 0: a KV-head band holds every position of its own head
      dec.pos_end = band.pos_end;
      dec.kv_heads = 1;
      dec.kv_head_base = d;
      dec.head_begin = d * per_card;
      dec.head_count = per_card;
      dec.partial = tp_kv_partial_[d];
      dec.splits = splits;
      dec.col_begin = 0;  // the whole column grid on this card's cache
      check(attn::decode_kv_store(dec, st), "tp kv store");
      check(attn::decode_split(dec, splits, st), "tp attention split");
      check(attn::decode_combine(dec, st), "tp attention combine");

      attn::OutputGateArgs gate;
      gate.x = a.attn + std::size_t(d) * per_card * HEAD_DIM;
      gate.gate = a.gate_attn + std::size_t(d) * per_card * HEAD_DIM;
      gate.count = per_card * HEAD_DIM;
      check(attn::output_gate(gate, st), "tp output gate");
    }
  }

  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
    // The input-axis o_proj plane reads its own half of the mixer output, so a head plan feeds it from the
    // block its own card just wrote and no staging round is needed.
    tp_mm(d, t.o_proj, tp_head_split_ ? acts_[d].attn : tp_stage_[d][kTpMid], tp_stage_[d][kTpSmall], 0);
  }
}

void Decoder::tp_gather_rows(int card, const float* own, int groups, int stride, const int begin[2],
                             const int count[2], float* out) {
  if (tp_nocoll_) return;
  GatherShape shape;
  shape.total = stride;
  for (int d = 0; d < 2; ++d) {
    shape.begin[d] = begin[d];
    shape.count[d] = count[d];
  }
  check(tp_ring_.post_gather_blocks(card, 0, own, groups, stride, shape, out, card == 0 ? s_ : s1_), "tp gather");
  ++tp_collectives_;
}

void Decoder::tp_expert_gather(int rows, int groups, int stride, int group, const int begin[2], const int count[2],
                               int sum_begin, int sum_count, float* const payload[2], float* const out[2]) {
  if (tp_nocoll_) return;
  GatherRows shape;
  shape.rows = rows;
  shape.groups = groups;
  shape.out_stride = stride;
  shape.out_group = group;
  for (int d = 0; d < 2; ++d) {
    shape.begin[d] = begin[d];
    shape.count[d] = count[d];
  }
  shape.sum_begin = sum_begin;
  shape.sum_count = sum_count;
  const int slot = tp_round_seq_++ & 1;  // PR-2b-5: B-side alternation (see tp_batch_round)
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp expert gather device");
    check(tp_ring_.post_gather_sum_rows(d, slot, payload[d], shape, out[d], d == 0 ? s_ : s1_), "tp expert gather");
  }
  check(cudaSetDevice(dev0_), "tp expert gather device");
  ++tp_collectives_;
}

void Decoder::tp_moe(int l) {
  const TpLayer& t = tp_layers_[l];
  if (tp_megatron_) {
    constexpr int kHalfInter = MOE_INTER / 2;
    constexpr int kHalfShared = SHARED_INTER / 2;
    for (int d = 0; d < 2; ++d) {
      const Acts& a = acts_[d];
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg moe");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      attn::RouterArgs router;
      router.weight = reinterpret_cast<const __nv_bfloat16*>(t.router[d]);
      router.x = a.h2;
      router.ids = a.ids;
      router.weights = a.weights;
      router.logits = a.router_logits;
      check(attn::route(router, st), "meg router");
      if (d == 0) log_route(l, last_pos_, 1, a.ids, a.router_logits);

      float* stage = tp_stage_[d][kTpAttention];
      const TpExpertBlock& b = t.experts[d];
      SplitExpertArgs ea;
      ea.w_base = b.base;
      ea.stride = b.stride;
      ea.gate_w = b.gate_w;
      ea.up_w = b.up_w;
      ea.down_w = b.down_w;
      ea.gate_s = b.gate_s;
      ea.up_s = b.up_s;
      ea.down_s = b.down_s;
      ea.scale2 = a.scale2 + std::size_t(l) * EXPERTS * 3;
      ea.fp8 = t.experts_fp8;
      ea.x = a.h2;
      ea.ids = a.ids;
      ea.weights = a.weights;
      ea.gate = stage;
      ea.up = stage + TOP_K * kHalfInter;
      ea.cols = HIDDEN;
      ea.row_begin = b.row_begin;
      ea.row_count = kHalfInter;
      const int groups = (kHalfInter + kGateUpRowsPerBlock - 1) / kGateUpRowsPerBlock;
      split_gate_up_kernel<<<TOP_K * groups, kExpertThreads, 0, st>>>(ea);
      check(cudaGetLastError(), "meg expert gate/up");
      check(kernels::silu_mul_batch(stage, stage + TOP_K * kHalfInter, TOP_K * kHalfInter, st), "meg expert silu");

      ea.h = stage;
      ea.h_stride = kHalfInter;
      ea.h_begin = 0;
      ea.down = a.moe;
      ea.cols = kHalfInter;
      ea.down_begin = 0;
      ea.down_count = HIDDEN;
      split_down_kernel<<<HIDDEN / kDownRowsPerBlock, kExpertThreads, 0, st>>>(ea);
      check(cudaGetLastError(), "meg expert down");

      tp_gemv_local(d, t.shared_gate, a.h2, a.sh, st);
      tp_gemv_local(d, t.shared_up, a.h2, a.su, st);
      check(kernels::silu_mul_batch(a.sh, a.su, kHalfShared, st), "meg shared silu");
      tp_gemv_local(d, t.shared_down, a.sh, a.shared, st);
      check(attn::scale_sigmoid_dot(a.shared, t.shared_gate_w[d], a.h2, HIDDEN, st), "meg shared gate");
      // Fuse routed + gated shared partials before the single 2048-float allreduce.
      check(attn::axpy(a.moe, a.shared, 1.0f, HIDDEN, st), "meg moe+shared fuse");
      tp_sum_round(d, a.moe, HIDDEN);
    }
    return;
  }
  constexpr int kRouted = 2 * TOP_K * MOE_INTER;  // the routed gate/up block, before the shared expert's
  const int rows_begin[2] = {t.experts[0].row_begin, t.experts[1].row_begin};
  const int rows_count[2] = {t.experts[0].row_count, t.experts[1].row_count};
  const int down_begin[2] = {t.experts[0].down_row_begin, t.experts[1].down_row_begin};
  const int down_count[2] = {t.experts[0].down_row_count, t.experts[1].down_row_count};

  // Group A: the eight routed experts' gate and up in the first 8192 floats of the attention block, the shared
  // expert's in the last 1024.
  for (int d = 0; d < 2; ++d) {
    const Acts& a = acts_[d];
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    attn::RouterArgs router;
    router.weight = reinterpret_cast<const __nv_bfloat16*>(t.router[d]);
    router.x = a.h2;
    router.ids = a.ids;
    router.weights = a.weights;
    router.logits = a.router_logits;
    check(attn::route(router, st), "tp router");
    if (d == 0) log_route(l, last_pos_, 1, a.ids, a.router_logits);

    float* stage = tp_stage_[d][kTpAttention];
    const TpExpertBlock& b = t.experts[d];
    SplitExpertArgs ea;
    ea.w_base = b.base;
    ea.stride = b.stride;
    ea.gate_w = b.gate_w;
    ea.up_w = b.up_w;
    ea.down_w = b.down_w;
    ea.gate_s = b.gate_s;
    ea.up_s = b.up_s;
    ea.down_s = b.down_s;
    ea.scale2 = a.scale2 + std::size_t(l) * EXPERTS * 3;
    ea.fp8 = t.experts_fp8;
    ea.x = a.h2 + b.gate_begin;
    ea.ids = a.ids;
    ea.weights = a.weights;
    ea.gate = tp_experts_output_ ? tp_own_[d] : stage;
    ea.up = ea.gate + TOP_K * b.row_count;
    ea.cols = b.gate_cols;
    ea.row_begin = b.row_begin;
    ea.row_count = b.row_count;
    const int groups = (b.row_count + kGateUpRowsPerBlock - 1) / kGateUpRowsPerBlock;
    split_gate_up_kernel<<<TOP_K * groups, kExpertThreads, 0, st>>>(ea);
    check(cudaGetLastError(), "tp expert gate/up");

    if (!tp_experts_output_) {
      // Input-axis layout: the routed partials already sit where the shared expert's go next, so one round of
      // 9216 sums all four planes.
      tp_gemv(d, t.shared_gate, a.h2, stage + kRouted, SHARED_INTER, st);
      tp_gemv(d, t.shared_up, a.h2, stage + kRouted + SHARED_INTER, SHARED_INTER, st);
      tp_sum_round(d, stage, kTpWidths[kTpAttention]);
    } else if (tp_output_) {
      // Output-axis layout: each span owns whole rows of every expert, so the two contributions are disjoint and
      // the round assembles them — sixteen intervals, gate's eight and then up's.
      tp_gather_rows(d, tp_own_[d], 2 * TOP_K, MOE_INTER, rows_begin, rows_count, stage);
      tp_mm(d, t.shared_gate, a.h2, stage, kRouted);
      tp_mm(d, t.shared_up, a.h2, stage, kRouted + SHARED_INTER);
    } else {
      // Mixed layout: the routed rows are disjoint (a gather) and the shared expert is still a partial over half
      // its input columns (a sum), in the one round — the payload is the routed block then the shared partials.
      // The round itself is enqueued once, after both cards have written their payloads.
      const int rows_floats = 2 * TOP_K * b.row_count;
      tp_gemv(d, t.shared_gate, a.h2, tp_own_[d] + rows_floats, SHARED_INTER, st);
      tp_gemv(d, t.shared_up, a.h2, tp_own_[d] + rows_floats + SHARED_INTER, SHARED_INTER, st);
    }
  }
  if (tp_experts_output_ && !tp_output_) {
    float* const payload[2] = {tp_own_[0], tp_own_[1]};
    float* const outs[2] = {tp_stage_[0][kTpAttention], tp_stage_[1][kTpAttention]};
    tp_expert_gather(1, 2 * TOP_K, kTpWidths[kTpAttention], MOE_INTER, rows_begin, rows_count, kRouted,
                     2 * SHARED_INTER, payload, outs);
  }

  // Group B: the down projections over the assembled intermediate.
  for (int d = 0; d < 2; ++d) {
    const Acts& a = acts_[d];
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    float* stage = tp_stage_[d][kTpAttention];
    const float* z = stage + kRouted;
    kernels::silu_mul_batch(stage, stage + TOP_K * MOE_INTER, TOP_K * MOE_INTER, st);
    check(cudaGetLastError(), "tp expert silu");
    // The shared expert's product stays in the attention block: only its own 512 columns are needed and it is
    // consumed before the block is refilled.
    check(kernels::silu_mul_batch(const_cast<float*>(z), z + SHARED_INTER, SHARED_INTER, st),
          "tp shared silu");
    const TpExpertBlock& b = t.experts[d];
    SplitExpertArgs ea;
    ea.w_base = b.base;
    ea.stride = b.stride;
    ea.down_w = b.down_w;
    ea.down_s = b.down_s;
    ea.scale2 = a.scale2 + std::size_t(l) * EXPERTS * 3;
    ea.fp8 = t.experts_fp8;
    ea.ids = a.ids;
    ea.weights = a.weights;
    ea.h = stage;
    ea.down = tp_experts_output_ ? tp_own_[d] : tp_stage_[d][kTpMid];
    ea.cols = b.down_cols;
    ea.h_begin = b.down_h_begin;
    ea.down_begin = b.down_row_begin;
    ea.down_count = b.down_row_count;
    split_down_kernel<<<b.down_row_count / kDownRowsPerBlock, kExpertThreads, 0, st>>>(ea);
    check(cudaGetLastError(), "tp expert down");
    if (!tp_experts_output_) {
      tp_gemv(d, t.shared_down, z, tp_stage_[d][kTpMid] + HIDDEN, HIDDEN, st);
      tp_sum_round(d, tp_stage_[d][kTpMid], kTpWidths[kTpMid]);
    } else if (tp_output_) {
      tp_gather_rows(d, tp_own_[d], 1, HIDDEN, down_begin, down_count, tp_stage_[d][kTpMid]);
      tp_mm(d, t.shared_down, z, tp_stage_[d][kTpMid], HIDDEN);
    } else {
      tp_gemv(d, t.shared_down, z, tp_own_[d] + b.down_row_count, HIDDEN, st);
    }
  }
  if (tp_experts_output_ && !tp_output_) {
    float* const payload[2] = {tp_own_[0], tp_own_[1]};
    float* const outs[2] = {tp_stage_[0][kTpMid], tp_stage_[1][kTpMid]};
    tp_expert_gather(1, 1, kTpWidths[kTpMid], HIDDEN, down_begin, down_count, HIDDEN, HIDDEN, payload, outs);
  }

  for (int d = 0; d < 2; ++d) {
    const Acts& a = acts_[d];
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    check(cudaMemcpyAsync(a.moe, tp_stage_[d][kTpMid], std::size_t(HIDDEN) * 4, cudaMemcpyDeviceToDevice, st),
          "tp moe out");
    check(cudaMemcpyAsync(a.shared, tp_stage_[d][kTpMid] + HIDDEN, std::size_t(HIDDEN) * 4,
                          cudaMemcpyDeviceToDevice, st),
          "tp shared out");
    check(attn::scale_sigmoid_dot(a.shared, t.shared_gate_w[d], a.h2, HIDDEN, st), "tp shared gate");
  }
}

// The vocab-split lookup leaves the peer's half of each row at exact zeros, so a sum round gives both spans
// the whole row: x + 0.0f == x, bitwise. Slot 0 is the same slot the layer rounds use; a round is sequential,
// so the reuse is safe (and the captured graph pairs the two cards' calls by order). A round moves at most
// `cols()` floats, so a multi-row chunk goes in `cols() / HIDDEN`-row blocks.
void Decoder::tp_embed_round(int d, float* x, int rows, int slot, cudaStream_t st) {
  if (!embed_split_ || tp_nocoll_) return;
  // post_sum refuses to run unless this card's device is current (collective.cu check_target).
  check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp embed device");
  const int per = std::max(1, tp_ring_.cols() / HIDDEN);
  for (int r = 0; r < rows; r += per) {
    const int n = std::min(per, rows - r);
    float* block = x + std::size_t(r) * HIDDEN;
    check(tp_ring_.post_sum(d, slot, block, block, n * HIDDEN, st), "tp embed round");
    ++slot;
    if (slot == tp_ring_.slots()) slot = 0;  // a multi-block embed round stays paired across cards
  }
  // Card 0 keeps row 0 for the drafter, which runs on that card and cannot look the id up in a half table.
  if (d == 0 && embed_row_) {
    check(cudaMemcpyAsync(embed_row_, x, std::size_t(HIDDEN) * sizeof(float), cudaMemcpyDeviceToDevice, st),
          "tp embed keep");
  }
}

void Decoder::tp_body(int token, int pos) {
  const bool dump = std::getenv("QWEN35MOE_TP_DUMP") != nullptr && pos == 0;
  auto save = [&](const char* path, const float* buffer, int count) {
    std::vector<float> host;
    host.resize(std::size_t(count));
    check(cudaSetDevice(dev0_), "set device 0");
    check(cudaMemcpy(host.data(), buffer, std::size_t(count) * 4, cudaMemcpyDeviceToHost), "tp dump");
    if (FILE* f = std::fopen(path, "wb")) {
      std::fwrite(host.data(), 4, std::size_t(count), f);
      std::fclose(f);
    }
  };
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    if (embed_split_) {
      check(kernels::embedding_row_vocab(tp_embed_[d], token, acts_[d].x, HIDDEN, embed_lo_[d], embed_hi_[d], st),
            "tp embedding (vocab)");
    } else {
      check(dense::embedding_row(tp_embed_[d], token, acts_[d].x, HIDDEN, st), "tp embedding");
    }
  }
  if (embed_split_) {
    const int eslot = tp_round_seq_++ % tp_ring_.slots();
    for (int d = 0; d < 2; ++d) tp_embed_round(d, acts_[d].x, 1, eslot, d == 0 ? s_ : s1_);
  }
  if (dump) save("/tmp/qwen_tp_embed.bin", x_, HIDDEN);
  const bool skip_attn = std::getenv("QWEN35MOE_SKIP_ATTN") != nullptr;
  const bool skip_moe = std::getenv("QWEN35MOE_SKIP_MOE") != nullptr;
  for (int l = 0; l < LAYERS; ++l) {
    const TpLayer& t = tp_layers_[l];
    for (int d = 0; d < 2; ++d) {
      const Acts& a = acts_[d];
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      check(dense::rms_norm(a.x, t.input_norm[d], a.h, HIDDEN, EPS, st), "tp input norm");
    }
    if (is_full_layer(l) && skip_attn) {
      for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
        check(cudaMemsetAsync(acts_[d].y, 0, std::size_t(HIDDEN) * 4, d == 0 ? s_ : s1_), "tp skip attn");
      }
    } else if (is_full_layer(l)) {
      tp_full_layer(l, pos);
    } else {
      tp_linear_layer(l, pos);
    }
    for (int d = 0; d < 2; ++d) {
      const Acts& a = acts_[d];
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      check(attn::axpy(a.x, a.y, 1.0f, HIDDEN, st), "tp residual");
      check(dense::rms_norm(a.x, t.post_norm[d], a.h2, HIDDEN, EPS, st), "tp post norm");
    }
    if (!skip_moe) {
      tp_moe(l);
    } else {
      for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
        const cudaStream_t st = d == 0 ? s_ : s1_;
        check(cudaMemsetAsync(acts_[d].moe, 0, std::size_t(HIDDEN) * 4, st), "tp skip moe");
        check(cudaMemsetAsync(acts_[d].shared, 0, std::size_t(HIDDEN) * 4, st), "tp skip shared");
      }
    }
    for (int d = 0; d < 2; ++d) {
      const Acts& a = acts_[d];
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "span device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      check(attn::axpy(a.x, a.moe, 1.0f, HIDDEN, st), "tp moe residual");
      if (!tp_megatron_) {
        check(attn::axpy(a.x, a.shared, 1.0f, HIDDEN, st), "tp shared residual");
      }
    }
    if (dump) {
      char path[64];
      std::snprintf(path, sizeof(path), "/tmp/qwen_tp_x_%02d.bin", l);
      save(path, x_, HIDDEN);
    }
  }
  if (tp_megatron_) {
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg head");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      check(dense::rms_norm(acts_[d].x, tp_final_norm_[d], acts_[d].h, HIDDEN, EPS, st), "meg final norm");
      if (head_fp8_)
        check(kernels::fp8_gemv_batch({tp_lm_head_.w[d], 1.0f, acts_[d].h, acts_[d].logits,
                                       tp_lm_head_.out_rows[d], HIDDEN, 1, 0, 0, tp_lm_head_.row_scales[d]},
                                      st),
              "meg lm_head");
      else
        check(kernels::nvfp4_gemv_batch({tp_lm_head_.w[d], tp_lm_head_.s[d], tp_lm_head_.scale, acts_[d].h,
                                         acts_[d].logits, tp_lm_head_.out_rows[d], HIDDEN, 1},
                                        st),
              "meg lm_head");
    }
    check(cudaSetDevice(dev0_), "meg head restore");
  } else {
    check(cudaSetDevice(dev0_), "set device 0");
    check(dense::rms_norm(x_, tp_final_norm_[0], h_, HIDDEN, EPS, s_), "tp final norm");
    // The head is replicated and 286 MB per token, so one card runs it and the other stays out of its bandwidth.
    if (head_fp8_)
      check(kernels::fp8_gemv_batch({tp_lm_head_.w[0], 1.0f, h_, logits_, VOCAB, HIDDEN, 1, 0, 0,
                                     tp_lm_head_.row_scales[0]},
                                    s_),
            "tp lm_head");
    else
      check(kernels::nvfp4_gemv_batch({tp_lm_head_.w[0], tp_lm_head_.s[0], tp_lm_head_.scale, h_, logits_, VOCAB,
                                       HIDDEN, 1},
                                      s_),
            "tp lm_head");
  }
  // before the timings that follow.
  if (pos == 0 && std::getenv("QWEN35MOE_TP_REPORT")) {
    std::fprintf(stderr, "[qwen35moe] tp: %d rounds in the first token\n", tp_collectives_);
    std::fflush(stderr);
  }
}
// ---- dual-card CUDA graphs for True Megatron TP decode -----------------------------------------------------
//
// Each card's 40-layer forward pass + 80 ExchangeRing::post_sum rounds + vocab-split lm_head + argmax is
// captured independently on its own non-blocking stream `meg_cap_[d]`. Cross-card ordering lives in the mapped
// host ring flags inside the kernels, so both graphs replay concurrently with zero host launch overhead.
void Decoder::meg_enqueue_card(int d, int pos, cudaStream_t st, DecodeGraphCapture* cap) {
  const Acts& a = acts_[d];
  if (embed_split_) {
    check(kernels::embedding_row_vocab_dev(tp_embed_[d], meg_token_dev_[d], a.x, HIDDEN, embed_lo_[d],
                                          embed_hi_[d], st),
          "meg graph embed (vocab)");
    tp_embed_round(d, a.x, 1, 0, st);  // capture path: slot 0 baked identically in both cards' graphs
  } else {
    check(embedding_row_dev(tp_embed_[d], meg_token_dev_[d], a.x, HIDDEN, st), "meg graph embed");
  }
  const bool skip_attn = std::getenv("QWEN35MOE_SKIP_ATTN") != nullptr;
  const bool skip_moe = std::getenv("QWEN35MOE_SKIP_MOE") != nullptr;
  const bool fused_ring = !skip_attn && !skip_moe && !tp_nocoll_;
  constexpr int kHalfConv = LIN_CONV_DIM / 2;
  constexpr int kHalfVH = LIN_VALUE_HEADS / 2;
  constexpr int kHalfKH = LIN_KEY_HEADS / 2;
  constexpr int kHalfK = LIN_KEY_DIM_TOT / 2;
  constexpr int kPerCard = HEADS / 2;
  constexpr int kHalfInter = MOE_INTER / 2;
  const int splits = splits_at(pos);
  int lin_slot = 0;
  check(dense::rms_norm(a.x, tp_layers_[0].input_norm[d], a.h, HIDDEN, EPS, st), "meg graph input norm 0");
  for (int l = 0; l < LAYERS; ++l) {
    const TpLayer& t = tp_layers_[l];
    if (!fused_ring && l > 0) {
      check(dense::rms_norm(a.x, t.input_norm[d], a.h, HIDDEN, EPS, st), "meg graph input norm");
    }
    if (is_full_layer(l) && skip_attn) {
      check(cudaMemsetAsync(a.y, 0, std::size_t(HIDDEN) * 4, st), "meg graph skip attn");
    } else if (is_full_layer(l)) {
      const KvBands& bands = kv_bands_[l / FULL_ATTENTION_INTERVAL];
      const KvBand& band = bands.bands[d];
      // Five launches become two: the three projections share `a.h` so they group into one grid, and the
      // q/gate split is a pure float move the norm can absorb by reading the projection row directly. Both are
      // bitwise-identical to the sequence they replace (kernels_qwen35moe_gemv_group asserts the group against
      // separate fp8_gemv_batch calls; kernels_qwen35moe_rope_gated asserts the fusion against split+rope), so
      // the recorded decode ids do not move.
      const TpMatmul* qkv[3] = {&t.q_proj, &t.k_proj, &t.v_proj};
      float* qkv_y[3] = {a.qgate, a.k + std::size_t(d) * HEAD_DIM, a.v + std::size_t(d) * HEAD_DIM};
      tp_gemv_group(d, qkv, qkv_y, 3, a.h, st);

      attn::NormRopeGatedArgs rope;
      rope.qgate = a.qgate;
      rope.k = a.k + std::size_t(d) * HEAD_DIM;
      rope.q = a.q_attn + std::size_t(d) * kPerCard * HEAD_DIM;
      rope.gate = a.gate_attn + std::size_t(d) * kPerCard * HEAD_DIM;
      rope.q_weight = t.q_norm[d];
      rope.k_weight = t.k_norm[d];
      rope.pos = pos + rope_delta_;
      rope.eps = EPS;
      rope.q_heads = kPerCard;
      rope.kv_heads = 1;
      cap->begin(st);
      check(attn::qk_norm_rope_gated(rope, st), "meg graph qk norm rope gated");
      cap->end(st, &rope, sizeof(rope), offsetof(attn::NormRopeGatedArgs, pos), nullptr, 1, true);

      attn::DecodeAttnArgs dec;
      dec.q = a.q_attn;
      dec.k_new = a.k;
      dec.v_new = a.v;
      dec.k_cache = band.k;
      dec.v_cache = band.v;
      dec.kv_type_k = kv_type_k_;
      dec.kv_type_v = kv_type_v_;
      dec.impl = attn_step_mma_ ? attn::kAttnMma : attn::kAttnFfma;
      dec.out = a.attn;
      dec.pos = pos;
      dec.max_pos = bands.max_pos;
      dec.pos_begin = band.pos_begin;
      dec.pos_end = band.pos_end;
      dec.kv_heads = 1;
      dec.kv_head_base = d;
      dec.head_begin = d * kPerCard;
      dec.head_count = kPerCard;
      dec.partial = tp_kv_partial_[d];
      dec.splits = splits;
      dec.col_begin = 0;
      cap->begin(st);
      check(attn::decode_kv_store(dec, st), "meg graph kv store");
      cap->end(st, &dec, sizeof(dec), offsetof(attn::DecodeAttnArgs, pos), nullptr, 1);
      cap->begin(st);
      check(attn::decode_split(dec, splits, st), "meg graph attn split");
      cap->end(st, &dec, sizeof(dec), offsetof(attn::DecodeAttnArgs, pos), nullptr, 1);
      check(attn::decode_combine(dec, st), "meg graph attn combine");

      attn::OutputGateArgs gate;
      gate.x = a.attn + std::size_t(d) * kPerCard * HEAD_DIM;
      gate.gate = a.gate_attn + std::size_t(d) * kPerCard * HEAD_DIM;
      gate.count = kPerCard * HEAD_DIM;
      check(attn::output_gate(gate, st), "meg graph output gate");
      tp_gemv_local(d, t.o_proj, a.attn + std::size_t(d) * kPerCard * HEAD_DIM, tp_stage_[d][kTpSmall], st);
      if (fused_ring) {
        check(tp_ring_.post_sum_add_rmsnorm(d, 0, tp_stage_[d][kTpSmall], a.x, t.post_norm[d], a.h2, HIDDEN, EPS, st),
              "meg graph sum+add+norm");
      } else if (!tp_nocoll_) {
        check(tp_ring_.post_sum(d, 0, tp_stage_[d][kTpSmall], tp_stage_[d][kTpSmall], HIDDEN, st), "meg graph sum");
      }
    } else {
      const int slot = lin_slot++;
      // in_qkv and in_z read the same activation row, so they are one grouped launch instead of two — 30 layers,
      // and in_z at 2048 rows is only 256 blocks on its own.
      const TpMatmul* in_proj[2] = {&t.in_qkv, &t.in_z};
      float* in_proj_y[2] = {a.qkv, a.z};
      tp_gemv_group(d, in_proj, in_proj_y, 2, a.h, st);
      meg_gdn_ab_gates_kernel<<<kHalfVH, 256, 0, st>>>(reinterpret_cast<const __nv_bfloat16*>(t.in_a[d]),
                                                       reinterpret_cast<const __nv_bfloat16*>(t.in_b[d]), a.h,
                                                       t.dt_bias[d], t.a_log[d], a.beta, a.g);
      check(cudaGetLastError(), "meg graph ab gates");
      float* conv_hist = a.conv_state + std::size_t(slot) * (CONV_K - 1) * LIN_CONV_DIM;
      gdn::ConvStepArgs conv;
      conv.x = a.qkv;
      conv.weight = t.conv_w[d];
      conv.history = conv_hist;
      conv.y = a.qkv2;
      conv.conv_dim = kHalfConv;
      check(gdn::conv_silu_step(conv, st), "meg graph conv");
      const float* q_ptr = a.qkv2;
      const float* k_ptr = a.qkv2 + kHalfK;
      const float* v_ptr = a.qkv2 + 2 * kHalfK;
      if (grouped_qkv_) {
        gdn::GatherQkvArgs g;
        g.qkv = a.qkv2;
        g.q = a.q_lin;
        g.k = a.k_lin;
        g.v = a.v_lin;
        g.key_heads = kHalfKH;
        g.key_dim = LIN_KEY_DIM;
        g.value_heads = kHalfVH;
        g.value_dim = LIN_VALUE_DIM;
        check(gdn::gather_qkv_grouped(g, st), "meg graph gather qkv");
        q_ptr = a.q_lin;
        k_ptr = a.k_lin;
        v_ptr = a.v_lin;
      }
      gdn::GdnStepArgs step;
      step.q = q_ptr;
      step.k = k_ptr;
      step.v = v_ptr;
      step.beta = a.beta;
      step.g = a.g;
      step.state = a.gdn_state + std::size_t(slot) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM;
      step.out = a.gout;
      step.v_heads = kHalfVH;
      check(gdn::gdn_recurrent_step(step, st), "meg graph gdn step");
      gdn::GatedNormArgs norm;
      norm.x = a.gout;
      norm.z = a.z;
      norm.weight = t.gdn_norm[d];
      norm.v_heads = kHalfVH;
      norm.v_dim = LIN_VALUE_DIM;
      norm.eps = EPS;
      check(gdn::gated_norm(norm, st), "meg graph gdn norm");
      tp_gemv_local(d, t.out_proj, a.gout, tp_stage_[d][kTpSmall], st);
      if (fused_ring) {
        check(tp_ring_.post_sum_add_rmsnorm(d, 0, tp_stage_[d][kTpSmall], a.x, t.post_norm[d], a.h2, HIDDEN, EPS, st),
              "meg graph sum+add+norm");
      } else if (!tp_nocoll_) {
        check(tp_ring_.post_sum(d, 0, tp_stage_[d][kTpSmall], tp_stage_[d][kTpSmall], HIDDEN, st), "meg graph sum");
      }
    }
    if (!fused_ring) {
      check(attn::axpy(a.x, a.y, 1.0f, HIDDEN, st), "meg graph residual");
      check(dense::rms_norm(a.x, t.post_norm[d], a.h2, HIDDEN, EPS, st), "meg graph post norm");
    }
    if (!skip_moe) {
      attn::RouterArgs router;
      router.weight = reinterpret_cast<const __nv_bfloat16*>(t.router[d]);
      router.x = a.h2;
      router.ids = a.ids;
      router.weights = a.weights;
      router.logits = a.router_logits;
      check(attn::route(router, st), "meg graph router");
      float* stage = tp_stage_[d][kTpAttention];
      const TpExpertBlock& b = t.experts[d];
      SplitExpertArgs ea;
      ea.w_base = b.base;
      ea.stride = b.stride;
      ea.gate_w = b.gate_w;
      ea.up_w = b.up_w;
      ea.down_w = b.down_w;
      ea.gate_s = b.gate_s;
      ea.up_s = b.up_s;
      ea.down_s = b.down_s;
      ea.scale2 = a.scale2 + std::size_t(l) * EXPERTS * 3;
      ea.fp8 = t.experts_fp8;
      ea.x = a.h2;
      ea.ids = a.ids;
      ea.weights = a.weights;
      ea.gate = stage;
      ea.up = stage + TOP_K * kHalfInter;
      ea.cols = HIDDEN;
      ea.row_begin = b.row_begin;
      ea.row_count = kHalfInter;
      ea.fuse_silu = true;
      const int groups = (kHalfInter + kGateUpRowsPerBlock - 1) / kGateUpRowsPerBlock;
      split_gate_up_kernel<<<TOP_K * groups, kExpertThreads, 0, st>>>(ea);
      check(cudaGetLastError(), "meg graph expert gate/up+silu");
      ea.h = stage;
      ea.h_stride = kHalfInter;
      ea.h_begin = 0;
      ea.down = a.moe;
      ea.cols = kHalfInter;
      ea.down_begin = 0;
      ea.down_count = HIDDEN;
      split_down_kernel<<<HIDDEN / kDownRowsPerBlock, kExpertThreads, 0, st>>>(ea);
      check(cudaGetLastError(), "meg graph expert down");

      if (t.shared_fp8) {
        meg_shared_gate_up_fp8_kernel<<<65, 128, 0, st>>>(
            t.shared_gate.w[d], t.shared_gate.row_scales[d], t.shared_up.w[d], t.shared_up.row_scales[d],
            t.shared_gate_w[d], a.h2, a.sh, a.su);
        meg_shared_down_add_fp8_kernel<<<512, 128, 0, st>>>(t.shared_down.w[d], t.shared_down.row_scales[d],
                                                            a.sh, a.su, a.moe);
      } else {
        meg_shared_gate_up_kernel<<<65, 128, 0, st>>>(t.shared_gate.w[d], t.shared_gate.s[d], t.shared_gate.scale,
                                                      t.shared_up.w[d], t.shared_up.s[d], t.shared_up.scale,
                                                      t.shared_gate_w[d], a.h2, a.sh, a.su);
        meg_shared_down_add_kernel<<<512, 128, 0, st>>>(t.shared_down.w[d], t.shared_down.s[d],
                                                        t.shared_down.scale, a.sh, a.su, a.moe);
      }
      check(cudaGetLastError(), "meg graph shared fused");
      if (fused_ring) {
        const float* next_nw = (l + 1 < LAYERS) ? tp_layers_[l + 1].input_norm[d] : tp_final_norm_[d];
        check(tp_ring_.post_sum_add_rmsnorm(d, 0, a.moe, a.x, next_nw, a.h, HIDDEN, EPS, st),
              "meg graph moe sum+add+norm");
      } else if (!tp_nocoll_) {
        check(tp_ring_.post_sum(d, 0, a.moe, a.moe, HIDDEN, st), "meg graph moe sum");
      }
    } else {
      check(cudaMemsetAsync(a.moe, 0, std::size_t(HIDDEN) * 4, st), "meg graph skip moe");
    }
    if (!fused_ring) {
      check(attn::axpy(a.x, a.moe, 1.0f, HIDDEN, st), "meg graph moe residual");
    }
  }
  if (!fused_ring) {
    check(dense::rms_norm(a.x, tp_final_norm_[d], a.h, HIDDEN, EPS, st), "meg graph final norm");
  }
  if (head_fp8_)
    check(kernels::fp8_gemv_batch({tp_lm_head_.w[d], 1.0f, a.h, a.logits, tp_lm_head_.out_rows[d], HIDDEN, 1, 0, 0,
                                   tp_lm_head_.row_scales[d]},
                                  st),
          "meg graph lm_head");
  else
    check(kernels::nvfp4_gemv_batch({tp_lm_head_.w[d], tp_lm_head_.s[d], tp_lm_head_.scale, a.h, a.logits,
                                     tp_lm_head_.out_rows[d], HIDDEN, 1},
                                    st),
          "meg graph lm_head");
  check(dense::argmax(a.logits, tp_lm_head_.out_rows[d], a.argmax, a.argmax_val, st), "meg graph argmax");
}

std::array<DecodeGraph, 2>* Decoder::meg_graph_for(int pos) {
  if (!meg_use_graph_ || !primed_ || route_log_on_) return nullptr;
  const int splits = splits_at(pos);
  const auto hit = meg_graphs_.find(splits);
  if (hit != meg_graphs_.end()) return &hit->second;
  try {
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg graph prep dev");
      if (!meg_cap_[d]) check(cudaStreamCreateWithFlags(&meg_cap_[d], cudaStreamNonBlocking), "meg cap stream");
      if (!meg_token_dev_[d]) meg_token_dev_[d] = static_cast<int*>(alloc(4));
      if (!meg_pos_dev_[d]) meg_pos_dev_[d] = static_cast<int*>(alloc(4));
    }
    auto& pair = meg_graphs_[splits];
    for (int d = 0; d < 2; ++d) {
      DecodeGraph& g = pair[std::size_t(d)];
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg graph cap dev");
      g.splits = splits;
      g.stream = meg_cap_[d];
      DecodeGraphCapture cap;
      check(cudaStreamBeginCapture(meg_cap_[d], cudaStreamCaptureModeThreadLocal), "meg begin capture");
      cudaGraph_t gr = nullptr;
      try {
        meg_enqueue_card(d, pos, meg_cap_[d], &cap);
      } catch (...) {
        if (cudaStreamEndCapture(meg_cap_[d], &gr) == cudaSuccess && gr) cudaGraphDestroy(gr);
        throw;
      }
      check(cudaStreamEndCapture(meg_cap_[d], &gr), "meg end capture");
      g.graph = gr;
      check(cudaGraphInstantiate(&g.exec, gr, 0), "meg instantiate graph");
      g.pos_nodes = cap.take_pos_nodes();
      g.stats.pos_nodes = int(g.pos_nodes.size());
      check(cudaGraphUpload(g.exec, meg_cap_[d]), "meg upload graph");
    }
    check(cudaSetDevice(dev0_), "meg graph restore");
    std::fprintf(stderr, "[qwen35moe] megatron dual-card graph captured: splits=%d pos=%d (%d+%d pos-patched nodes)\n",
                 splits, pos, pair[0].stats.pos_nodes, pair[1].stats.pos_nodes);
    std::fflush(stderr);
    return &pair;
  } catch (const std::exception& e) {
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(d == 0 ? dev0_ : dev1_);
      decode_graph_free(&meg_graphs_[splits][std::size_t(d)]);
    }
    meg_graphs_.erase(splits);
    cudaSetDevice(dev0_);
    meg_use_graph_ = false;
    std::fprintf(stderr, "[qwen35moe] megatron dual-card graph off, stepping eagerly: %s\n", e.what());
    std::fflush(stderr);
    return nullptr;
  }
}

bool Decoder::meg_graph_run(std::array<DecodeGraph, 2>* pair, int token, int pos, std::string* error) {
  try {
    for (int d = 0; d < 2; ++d) {
      DecodeGraph& g = (*pair)[std::size_t(d)];
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg run prep dev");
      for (auto& node : g.pos_nodes) {
        // A rope node replays at the multimodal-shifted angle position, every other position-bearing node at the
        // raw cache slot — the split patch_positions makes for the EP/layer graph path (decode_graph.cu:265).
        // Patching all of them with `pos` dropped the shift on every replay, which only shows up when
        // rope_delta_ is non-zero, i.e. on an image/video prompt under the shipped tp-megatron default.
        const int write = node.is_rope ? pos + rope_delta_ : pos;
        std::memcpy(node.bytes.data() + node.offset, &write, sizeof(write));
        void* kp[4] = {node.bytes.data(), nullptr, nullptr, nullptr};
        for (std::size_t k = 0; k < node.extra.size() && k + 1 < 4; ++k) kp[k + 1] = node.extra[k];
        cudaKernelNodeParams p = node.params;
        p.kernelParams = kp;
        p.extra = nullptr;
        check(cudaGraphExecKernelNodeSetParams(g.exec, node.node, &p), "meg patch pos");
      }
      check(set_step_inputs(token, pos, meg_token_dev_[d], meg_pos_dev_[d], meg_cap_[d]), "meg stage inputs");
    }
    check(cudaSetDevice(dev0_), "meg launch dev0");
    check(cudaGraphLaunch((*pair)[0].exec, meg_cap_[0]), "meg launch 0");
    check(cudaSetDevice(dev1_), "meg launch dev1");
    check(cudaGraphLaunch((*pair)[1].exec, meg_cap_[1]), "meg launch 1");
    check(cudaSetDevice(dev0_), "meg launch restore");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

void Decoder::tp_batch_serial(const int* ids, int n, int pos, int* next_tokens) {
  // The output-axis layout keeps whole output rows per span, so a round gathers instead of summing and the
  // block would need one gather per plane of every row. It stays n single-token steps, exact by construction.
  for (int t = 0; t < n; ++t) {
    int next = 0;
    std::string error;
    if (!step(ids[t], pos + t, &next, &error)) throw std::runtime_error("tp verify step: " + error);
    next_tokens[t] = next;
    if (batch_logits_kept_) {
      std::memcpy(batch_logits_host_.data() + std::size_t(t) * VOCAB, logits_host_.data(),
                  std::size_t(VOCAB) * sizeof(float));
      std::vector<float> residual;
      if (!read_residual(&residual, &error)) throw std::runtime_error("tp verify residual: " + error);
      std::memcpy(batch_residual_host_.data() + std::size_t(t) * HIDDEN, residual.data(),
                  std::size_t(HIDDEN) * sizeof(float));
    }
  }
}

void Decoder::ensure_tp_batch() {
  if (tp_batch_ready_) return;
  const int n = kernels::BATCH_MAX;
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch device");
    TpBatchActs& t = tb_[d];
    const auto rows = [&](int width) { return static_cast<float*>(alloc(std::size_t(n) * width * 4)); };
    t.x = rows(HIDDEN);
    t.h = rows(HIDDEN);
    t.h2 = rows(HIDDEN);
    t.y = rows(HIDDEN);
    t.qkv = rows(LIN_CONV_DIM);
    t.qkv2 = rows(LIN_CONV_DIM);
    t.z = rows(LIN_VALUE_DIM_TOT);
    t.a = rows(LIN_VALUE_HEADS);
    t.b = rows(LIN_VALUE_HEADS);
    t.beta = rows(LIN_VALUE_HEADS);
    t.g = rows(LIN_VALUE_HEADS);
    t.gout = rows(LIN_VALUE_DIM_TOT);
    t.q_lin = rows(LIN_KEY_DIM_TOT);
    t.k_lin = rows(LIN_KEY_DIM_TOT);
    t.v_lin = rows(LIN_VALUE_DIM_TOT);
    t.qgate = rows(Q_PROJ_ROWS);
    t.q = rows(Q_DIM);
    t.gate = rows(Q_DIM);
    t.attn = rows(Q_DIM);
    t.k = rows(KV_DIM);
    t.v = rows(KV_DIM);
    // The fused round's staging, one block per card. Wide enough for a linear layer's [qkv | z]; a full
    // layer's [q | k | v] is narrower. The layer points qkv/z (or qgate/k/v) at runtime-n offsets inside it.
    tp_fused_[d] = rows(LIN_CONV_DIM + LIN_VALUE_DIM_TOT);
    t.moe = rows(HIDDEN);
    t.shared = rows(HIDDEN);
    t.router_logits = rows(attn::ROUTER_EXPERTS);
    t.weights = rows(attn::ROUTER_TOP_K);
    t.ids = static_cast<int*>(alloc(std::size_t(n) * attn::ROUTER_TOP_K * 4));
    t.dev_ids = static_cast<int*>(alloc(std::size_t(n) * 4));
    t.plan_unique = static_cast<int*>(alloc(std::size_t(kernels::BATCH_PAIRS) * 4));
    t.plan_count = static_cast<int*>(alloc(std::size_t(kernels::BATCH_PAIRS) * 4));
    t.plan_pair_of = static_cast<int*>(
        alloc(std::size_t(kernels::BATCH_PAIRS) * kernels::BATCH_MAX * 4));
    t.plan_rows = static_cast<int*>(alloc(std::size_t(kernels::BATCH_PAIRS) * 4));
    t.partial = static_cast<kernels::BatchSplitState*>(
        alloc(std::size_t(HEADS) * kernels::kMaxSplits * sizeof(kernels::BatchSplitState)));
    tp_bstage_[d][0] = rows(2 * HIDDEN);                                  // routed down + shared down
    tp_bstage_[d][1] = rows(2 * TOP_K * MOE_INTER + 2 * SHARED_INTER);    // gate, up, shared gate, shared up
    // The output-axis experts' payload: the same two blocks with this span's rows only, then the shared
    // expert's partials. One round moves it, packed, so it is a buffer of its own.
    if (tp_experts_output_) {
      tp_bmoe_up_[d] = rows(2 * TOP_K * MOE_INTER + 2 * SHARED_INTER);
      tp_bmoe_dn_[d] = rows(2 * HIDDEN);
    }
    // The tile down pass stages the block's activation rows in shared, past the 48 KB default. The opt-in
    // limit is the ceiling it can ask for; a block whose pair set is wider falls back to the four-row kernel.
    // The tile kernel carries the e2m1 table in static shared, so the opt-in it may ask for is the device's
    // per-block maximum minus what it already holds. Requesting the whole maximum fails with invalid argument
    // (which is what made every tensor-parallel run die here, before it ever reached a layer).
    cudaFuncAttributes down_attrs{};
    check(cudaFuncGetAttributes(&down_attrs, tp_batch_down_kernel), "tp batch down attrs");
    int optin = 0;
    check(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, d == 0 ? dev0_ : dev1_),
          "tp batch down shared limit");
    const int dynamic_max = std::max(0, optin - int(down_attrs.sharedSizeBytes));
    down_tile_smem_ = std::size_t(dynamic_max);
    check(cudaFuncSetAttribute(tp_batch_down_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_max),
          "tp batch down shared");
  }
  check(cudaSetDevice(dev0_), "tp batch device");
  tp_batch_logits_ = static_cast<float*>(alloc(std::size_t(n) * VOCAB * 4));
  tp_batch_argmax_ = static_cast<int*>(alloc(std::size_t(n) * 4));
  if (tp_megatron_) {
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg head scratch dev");
      // The fused argmax's chunk scratch belongs to the NVFP4 head form; the FP8 form reads logits buffers
      // instead (meg_head_logits_, allocated in meg_batch_graph_for before any capture).
      if (!head_fp8_) {
        meg_head_chunks_[d] = quant::nvfp4_argmax_chunks(tp_lm_head_.out_rows[d]);
        if (meg_head_chunks_[d] <= 0) throw std::runtime_error("meg batch lm_head chunk alignment");
        meg_head_part_val_[d] =
            static_cast<float*>(alloc(std::size_t(meg_head_chunks_[d]) * n * sizeof(float)));
        meg_head_part_idx_[d] =
            static_cast<int*>(alloc(std::size_t(meg_head_chunks_[d]) * n * sizeof(int)));
      }
      meg_head_tok_[d] = static_cast<int*>(alloc(std::size_t(n) * sizeof(int)));
      meg_head_val_[d] = static_cast<float*>(alloc(std::size_t(n) * sizeof(float)));
    }
    check(cudaSetDevice(dev0_), "meg head scratch restore");
    check(cudaHostAlloc(reinterpret_cast<void**>(&meg_batch_ids_pin_),
                        std::size_t(n) * sizeof(int), cudaHostAllocDefault),
          "meg batch ids pin");
    check(cudaHostAlloc(reinterpret_cast<void**>(&meg_batch_tok_pin_),
                        std::size_t(2 * n) * sizeof(int), cudaHostAllocDefault),
          "meg batch tok pin");
    check(cudaHostAlloc(reinterpret_cast<void**>(&meg_batch_val_pin_),
                        std::size_t(2 * n) * sizeof(float), cudaHostAllocDefault),
          "meg batch val pin");
  }
  tp_moe_prof_ = std::getenv("QWEN35MOE_TP_MOE_PROF") != nullptr || std::getenv("QWEN35MOE_CHUNK_PROF") != nullptr;
  if (tp_moe_prof_) {
    tp_moe_ev_.resize(std::size_t(kTpMoeStages + 1) * LAYERS);
    tp_moe_stage_.resize(tp_moe_ev_.size());
    for (cudaEvent_t& ev : tp_moe_ev_) check(cudaEventCreate(&ev), "tp moe prof event");
    // PR-0b: card 1's marks, created under its own context.
    tp_moe_ev1_.resize(tp_moe_ev_.size());
    check(cudaSetDevice(dev1_), "tp moe prof event device");
    for (cudaEvent_t& ev : tp_moe_ev1_) check(cudaEventCreate(&ev), "tp moe prof event 1");
    check(cudaSetDevice(dev0_), "tp moe prof event device restore");
    // PR-0c: sub-stage events per card, under their own contexts.
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp sub event device");
      tp_sub_ev_[d].resize(std::size_t(LAYERS) * kSubCodes);
      for (cudaEvent_t& ev : tp_sub_ev_[d]) check(cudaEventCreate(&ev), "tp sub event");
    }
    check(cudaSetDevice(dev0_), "tp sub event device restore");
  }
  tp_batch_ready_ = true;
}

void Decoder::tp_batch_gemv(int card, const TpMatmul& m, const float* x, int x_stride, float* y, int y_stride,
                            int n) {
  const cudaStream_t st = card == 0 ? s_ : s1_;
  if (m.nvfp4()) {
    kernels::Nvfp4GemvBatchArgs a;
    a.w = m.w[card];
    a.scales = m.s[card];
    a.scale = m.scale;
    a.x = x + m.span_begin[card];
    a.y = y;
    a.rows = m.rows;
    a.cols = m.span_cols[card];
    a.n = n;
    a.x_stride = x_stride;
    a.y_stride = y_stride;
    check(kernels::nvfp4_gemv_batch(a, st), "tp batch matmul");
    return;
  }
  kernels::Fp8GemvBatchArgs a;
  a.w = m.w[card];
  a.scale = m.scale;
  a.row_scales = m.row_scales[card];
  a.x = x + m.span_begin[card];
  a.y = y;
  a.rows = m.rows;
  a.cols = m.span_cols[card];
  a.n = n;
  a.x_stride = x_stride;
  a.y_stride = y_stride;
  check(kernels::fp8_gemv_batch(a, st), "tp batch matmul");
}

void Decoder::tp_batch_gemv_local(int card, const TpMatmul& m, const float* x, int x_stride, float* y, int y_stride,
                                  int n) {
  const cudaStream_t st = card == 0 ? s_ : s1_;
  const int rows = m.output ? m.out_rows[card] : m.rows;
  if (m.nvfp4()) {
    kernels::Nvfp4GemvBatchArgs a;
    a.w = m.w[card];
    a.scales = m.s[card];
    a.scale = m.scale;
    a.x = x;
    a.y = y;
    a.rows = rows;
    a.cols = m.span_cols[card];
    a.n = n;
    a.x_stride = x_stride;
    a.y_stride = y_stride;
    check(kernels::nvfp4_gemv_batch(a, st), "meg batch matmul");
    return;
  }
  kernels::Fp8GemvBatchArgs a;
  a.w = m.w[card];
  a.scale = m.scale;
  a.row_scales = m.row_scales[card];
  a.x = x;
  a.y = y;
  a.rows = rows;
  a.cols = m.span_cols[card];
  a.n = n;
  a.x_stride = x_stride;
  a.y_stride = y_stride;
  check(kernels::fp8_gemv_batch(a, st), "meg batch matmul");
}

void Decoder::tp_sub_mark(int d, int l, int code) {
  if (!tp_moe_prof_ || tp_sub_ev_[0].empty()) return;
  check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp sub mark device");
  check(cudaEventRecord(tp_sub_ev_[d][std::size_t(l) * kSubCodes + code], d == 0 ? s_ : s1_), "tp sub mark");
}

void Decoder::tp_moe_prof_mark(int stage) {
  if (!tp_moe_prof_) return;
  if (tp_moe_marks_ >= static_cast<int>(tp_moe_ev_.size())) return;
  check(cudaSetDevice(dev0_), "tp moe prof device");
  check(cudaEventRecord(tp_moe_ev_[std::size_t(tp_moe_marks_)], s_), "tp moe prof record");
  if (!tp_moe_ev1_.empty()) {
    check(cudaSetDevice(dev1_), "tp moe prof record device 1");
    check(cudaEventRecord(tp_moe_ev1_[std::size_t(tp_moe_marks_)], s1_), "tp moe prof record 1");
    check(cudaSetDevice(dev0_), "tp moe prof record restore");
  }
  tp_moe_stage_[std::size_t(tp_moe_marks_++)] = stage;
}

void Decoder::tp_moe_prof_flush() {
  if (!tp_moe_prof_ || tp_moe_marks_ < 2) {
    tp_moe_marks_ = 0;
    return;
  }
  check(cudaSetDevice(dev0_), "tp moe prof device");
  check(cudaEventSynchronize(tp_moe_ev_[std::size_t(tp_moe_marks_ - 1)]), "tp moe prof sync");
  for (int j = 1; j < tp_moe_marks_; ++j) {
    const int stage = tp_moe_stage_[std::size_t(j)];
    if (stage < 1 || stage > kTpMoeStages) continue;  // stage 0 opens a layer; the interval before it is not ours
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, tp_moe_ev_[std::size_t(j - 1)], tp_moe_ev_[std::size_t(j)]), "tp moe prof elapsed");
    tp_moe_acc_[stage - 1] += double(ms);
  }
  // The stage's own duration, from a layer's opening mark to its last: it must equal the sum of the terms above.
  for (int j = 0; j < tp_moe_marks_; ++j) {
    if (tp_moe_stage_[std::size_t(j)] != 0) continue;
    int end = j + 1;
    while (end < tp_moe_marks_ && tp_moe_stage_[std::size_t(end)] != 0) ++end;
    if (end >= tp_moe_marks_) break;
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, tp_moe_ev_[std::size_t(j)], tp_moe_ev_[std::size_t(end - 1)]),
          "tp moe prof elapsed");
    tp_moe_acc_[kTpMoeStages - 1] += double(ms);
  }
  static const char* const kName[kTpMoeStages] = {"router", "gate/up", "shared-up", "round-a", "silu",
                                                  "down",   "shared-dn", "round-b", "finish", "stage"};
  std::fprintf(stderr, "[tp-moe] ms:");
  for (int i = 0; i < kTpMoeStages; ++i) std::fprintf(stderr, " %s=%.3f", kName[i], tp_moe_acc_[i]);
  std::fprintf(stderr, "\n");
  std::fflush(stderr);
  for (double& v : tp_moe_acc_) v = 0.0;
  tp_moe_marks_ = 0;
}

// The chunk's read of the same ring: three marks a layer, accumulated over the block, printed once. The names
// carry what each interval holds: mixer = input norm + the GDN/full-attn stage; moe = post norm + the expert
// stage; glue = the two residuals up to the next layer's opening mark.
void Decoder::chunk_prof_flush() {
  if (!tp_moe_prof_ || tp_moe_marks_ < 4) {
    tp_moe_marks_ = 0;
    return;
  }
  check(cudaSetDevice(dev0_), "chunk prof device");
  check(cudaEventSynchronize(tp_moe_ev_[std::size_t(tp_moe_marks_ - 1)]), "chunk prof sync");
  double acc[3] = {0.0, 0.0, 0.0};
  for (int j = 1; j < tp_moe_marks_; ++j) {
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, tp_moe_ev_[std::size_t(j - 1)], tp_moe_ev_[std::size_t(j)]), "chunk prof elapsed");
    const int from = tp_moe_stage_[std::size_t(j - 1)];
    if (from > 2) continue;  // the batch path's stage codes never reach here; a mixed ring is not ours
    acc[from] += double(ms);  // 0 -> mixer, 1 -> moe, 2 -> glue (the interval ending at the next 0)
  }
  // PR-0b: card 1's wall for the same intervals. The stage where acc[card0] > acc[card1] by ~0.6 ms/layer
  // is where the skew the spin probe measured (card1 waits ~50 ms/block) is produced.
  double acc1[3] = {0.0, 0.0, 0.0};
  if (!tp_moe_ev1_.empty()) {
    check(cudaSetDevice(dev1_), "chunk prof device 1");
    check(cudaEventSynchronize(tp_moe_ev1_[std::size_t(tp_moe_marks_ - 1)]), "chunk prof sync 1");
    for (int j = 1; j < tp_moe_marks_; ++j) {
      float ms = 0.0f;
      check(cudaEventElapsedTime(&ms, tp_moe_ev1_[std::size_t(j - 1)], tp_moe_ev1_[std::size_t(j)]),
            "chunk prof elapsed 1");
      const int from = tp_moe_stage_[std::size_t(j - 1)];
      if (from > 2) continue;
      acc1[from] += double(ms);
    }
    check(cudaSetDevice(dev0_), "chunk prof device restore");
  }
  std::fprintf(stderr, "[tp-chunk] ms/blocks c0/c1: mixer=%.2f/%.2f moe=%.2f/%.2f glue=%.2f/%.2f\n",
               acc[0], acc1[0], acc[1], acc1[1], acc[2], acc1[2]);
  // PR-0c: sub-stage attribution. Per card, per interval, over the block; the interval that shows
  // c0 - c1 ~ 0.6 ms x count is where card0's work excess lives. Mixer intervals per layer type:
  // gdn = in_proj/conv/recurrence/out, attn = qkv/rope/attention/out; moe = experts/shared.
  if (!tp_sub_ev_[0].empty()) {
    double sub[3][4][2] = {};  // [0 gdn | 1 attn | 2 moe][interval][card]
    static const int kMixPairs[4][2] = {{7, 0}, {0, 1}, {1, 2}, {2, 3}};
    for (int l = 0; l < LAYERS; ++l) {
      const int type = is_full_layer(l) ? 1 : 0;
      for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp sub elapsed");
        for (int c = 0; c < 4; ++c) {
          float ms = 0.0f;
          check(cudaEventElapsedTime(&ms, tp_sub_ev_[d][std::size_t(l) * kSubCodes + kMixPairs[c][0]],
                                     tp_sub_ev_[d][std::size_t(l) * kSubCodes + kMixPairs[c][1]]),
                "tp sub elapsed");
          sub[type][c][d] += double(ms);
        }
        for (int c = 0; c < 2; ++c) {
          float ms = 0.0f;
          check(cudaEventElapsedTime(&ms, tp_sub_ev_[d][std::size_t(l) * kSubCodes + 4 + c],
                                     tp_sub_ev_[d][std::size_t(l) * kSubCodes + 5 + c]),
                "tp sub elapsed moe");
          sub[2][c][d] += double(ms);
        }
      }
    }
    check(cudaSetDevice(dev0_), "tp sub elapsed restore");
    std::fprintf(stderr,
                 "[tp-sub] ms/blk c0/c1 | gdn: in=%.1f/%.1f conv=%.1f/%.1f rec=%.1f/%.1f out=%.1f/%.1f |"
                 " attn: qkv=%.1f/%.1f rope=%.1f/%.1f att=%.1f/%.1f out=%.1f/%.1f |"
                 " moe: exp=%.1f/%.1f shared=%.1f/%.1f\n",
                 sub[0][0][0], sub[0][0][1], sub[0][1][0], sub[0][1][1],
                 sub[0][2][0], sub[0][2][1], sub[0][3][0], sub[0][3][1],
                 sub[1][0][0], sub[1][0][1], sub[1][1][0], sub[1][1][1],
                 sub[1][2][0], sub[1][2][1], sub[1][3][0], sub[1][3][1],
                 sub[2][0][0], sub[2][0][1], sub[2][1][0], sub[2][1][1]);
  }
  // QWEN35MOE_TP_SPIN=1 (PR-2b PR-0): the peer-wait cycles the poked bf16 rounds accumulated per card, in
  // ms. The bf16 form is chunk-only (decode rounds are f32), so bucket 0 is exactly the round-wait share of
  // the 103.6 ms the NOCOLL probe attributed to rounds: wait -> overlapable by a two-stream schedule,
  // (round total - wait) -> wire + kernel, not winnable by scheduling.
  if (spin_probe_[0]) {
    unsigned long long h[2][24];
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "spin probe device");
      check(cudaMemcpy(h[d], spin_probe_[d], sizeof(h[d]), cudaMemcpyDeviceToHost), "spin probe read");
    }
    // %globaltimer nanoseconds: fixed-rate wall time, no clock attribute involved. Per round type:
    // pack (acquire+own write), wait (peer's fill visible), total (wait+peer-fill read) per card.
    static const char* const kRound[6] = {"mixer-y", "gdn-in", "attn-qkv", "moe-out", "shared", "gate/up"};
    std::fprintf(stderr, "[tp-spin] ms c0/c1 (pack|wait|total):");
    for (int b = 0; b < 6; ++b) {
      std::fprintf(stderr, " %s=%.2f/%.2f|%.2f/%.2f|%.2f/%.2f", kRound[b],
                   double(h[0][b + 16]) / 1e6, double(h[1][b + 16]) / 1e6,
                   double(h[0][b]) / 1e6, double(h[1][b]) / 1e6,
                   double(h[0][b + 8]) / 1e6, double(h[1][b + 8]) / 1e6);
    }
    std::fprintf(stderr, " | rounds=%llu\n", h[0][22]);
    for (int d = 0; d < 2; ++d) {
      // The D2H loop above leaves the current device on card 1; a memset of card 0's probe must run under
      // card 0's context or it fails with invalid argument (measured: it poisoned every later check).
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "spin probe reset device");
      check(cudaMemsetAsync(spin_probe_[d], 0, 24 * sizeof(unsigned long long), d == 0 ? s_ : s1_),
            "spin probe reset");
    }
    check(cudaSetDevice(dev0_), "spin probe restore");
  }
  std::fflush(stderr);
  tp_moe_marks_ = 0;
}

void Decoder::tp_batch_round(float* const block[2], int floats, int bucket) {
  if (tp_nocoll_ || floats <= 0) return;
  if (floats > tp_ring_.cols()) {
    throw std::runtime_error("tp batch round: " + std::to_string(floats) + " floats over the ring's " +
                             std::to_string(tp_ring_.cols()));
  }
  ExchangeRing::set_spin_bucket(bucket);  // only read when the QWEN35MOE_TP_SPIN probe is armed
  // PR-2b-5: role-based slots. B-side rounds (this function) alternate 0/1 - they are stream-sequential on
  // s_/s1_ so never concurrent with each other; the A-side embed round owns slot 2 (it runs on s2_/s3_ and
  // IS concurrent with B rounds). The old seq%3 rotation put embed and every third B round on the SAME
  // slot across the two streams - scratch/flags/arrived shared by two in-flight rounds - which is the
  // staged x split deadlock (map P-20261207-03, counters convicted it: a publish count consumed by the
  // other stream's same-slot round).
  const int slot = tp_round_seq_++ & 1;
  const bool bf16 = tp_megatron_ && tp_bf16_wire_ && floats >= 32 * HIDDEN;
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch round device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    check(bf16 ? tp_ring_.post_sum_bf16(d, slot, block[d], block[d], floats, st)
               : tp_ring_.post_sum(d, slot, block[d], block[d], floats, st),
          "tp batch sum");
  }
  check(cudaSetDevice(dev0_), "tp batch round device");
  ++tp_collectives_;
}

void Decoder::tp_batch_broadcast(float* const block[2], int floats) {
  if (tp_nocoll_ || floats <= 0) return;
  if (floats > tp_ring_.cols()) {
    throw std::runtime_error("tp batch broadcast: " + std::to_string(floats) + " floats over the ring's " +
                             std::to_string(tp_ring_.cols()));
  }
  GatherShape shape;
  shape.total = floats;
  shape.begin[0] = 0;
  shape.count[0] = floats;
  shape.begin[1] = 0;
  shape.count[1] = 0;
  const int slot = tp_round_seq_++ & 1;  // PR-2b-5: B-side alternation (see tp_batch_round)
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch broadcast device");
    check(tp_ring_.post_gather(d, slot, block[d], shape, block[d], d == 0 ? s_ : s1_), "tp batch broadcast");
  }
  check(cudaSetDevice(dev0_), "tp batch broadcast device");
  ++tp_collectives_;
}

void Decoder::tp_batch_linear_layer(int l, int n) {
  const TpLayer& t = tp_layers_[l];
  // The two independent projections cross in one round over [qkv | z], unless the A/B flag restores one round
  // each. The staging offsets follow the runtime n, so a block of any width stays two contiguous sub-blocks.
  const bool fused = std::getenv("QWEN35MOE_VERIFY_FUSED") == nullptr;
  float* fused_block[2] = {tp_fused_[0], tp_fused_[1]};
  float* qkv[2] = {tb_[0].qkv, tb_[1].qkv};
  float* z[2] = {tb_[0].z, tb_[1].z};
  if (fused) {
    for (int d = 0; d < 2; ++d) {
      tb_[d].qkv = tp_fused_[d];
      tb_[d].z = tp_fused_[d] + std::size_t(n) * LIN_CONV_DIM;
      qkv[d] = tb_[d].qkv;
      z[d] = tb_[d].z;
    }
  }
  float* y[2] = {tb_[0].y, tb_[1].y};

  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch device");
    tp_batch_gemv(d, t.in_qkv, tb_[d].h, HIDDEN, tb_[d].qkv, LIN_CONV_DIM, n);
    tp_batch_gemv(d, t.in_z, tb_[d].h, HIDDEN, tb_[d].z, LIN_VALUE_DIM_TOT, n);
  }
  if (fused) {
    tp_batch_round(fused_block, n * (LIN_CONV_DIM + LIN_VALUE_DIM_TOT));
  } else {
    tp_batch_round(qkv, n * LIN_CONV_DIM, 1);
    tp_batch_round(z, n * LIN_VALUE_DIM_TOT, 1);
  }

  int slot = 0;
  for (int i = 0; i < l; ++i) slot += is_full_layer(i) ? 0 : 1;
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    TpBatchActs& a = tb_[d];
    kernels::Bf16GemvBatchArgs ga;
    ga.w = reinterpret_cast<const __nv_bfloat16*>(t.in_a[d]);
    ga.x = a.h;
    ga.y = a.a;
    ga.rows = LIN_VALUE_HEADS;
    ga.cols = HIDDEN;
    ga.n = n;
    ga.x_stride = HIDDEN;
    ga.y_stride = LIN_VALUE_HEADS;
    check(kernels::bf16_gemv_batch(ga, st), "tp batch in_proj_a");
    ga.w = reinterpret_cast<const __nv_bfloat16*>(t.in_b[d]);
    ga.y = a.b;
    check(kernels::bf16_gemv_batch(ga, st), "tp batch in_proj_b");

    kernels::ConvStepsArgs conv;
    conv.x = a.qkv;
    conv.weight = t.conv_w[d];
    conv.history = acts_[d].conv_state + std::size_t(slot) * (CONV_K - 1) * LIN_CONV_DIM;
    conv.y = a.qkv2;
    conv.conv_dim = LIN_CONV_DIM;
    conv.n = n;
    check(kernels::conv_silu_steps(conv, st), "tp batch conv");

    kernels::GdnGatesRowsArgs gates;
    gates.a = a.a;
    gates.b = a.b;
    gates.dt_bias = t.dt_bias[d];
    gates.a_log = t.a_log[d];
    gates.beta = a.beta;
    gates.g = a.g;
    gates.heads = LIN_VALUE_HEADS;
    gates.rows = n;
    check(kernels::gdn_gates_rows(gates, st), "tp batch gdn gates");

    // The recurrence reads q/k/v as contiguous rows, so the block always gathers out of the conv output's
    // [all q | all k | all v] (or per-key-head) row, which `gather_qkv_rows` also does at n = 1.
    kernels::GatherQkvRowsArgs gather;
    gather.qkv = a.qkv2;
    gather.q = a.q_lin;
    gather.k = a.k_lin;
    gather.v = a.v_lin;
    gather.key_heads = LIN_KEY_HEADS;
    gather.key_dim = LIN_KEY_DIM;
    gather.value_heads = LIN_VALUE_HEADS;
    gather.value_dim = LIN_VALUE_DIM;
    gather.rows = n;
    gather.grouped = grouped_qkv_;
    check(kernels::gather_qkv_rows(gather, st), "tp batch gather qkv");

    record_linear_layer(d, slot, n, a.qkv, a.a, a.b);

    kernels::GdnStepsArgs step;
    step.q = a.q_lin;
    step.k = a.k_lin;
    step.v = a.v_lin;
    step.beta = a.beta;
    step.g = a.g;
    step.state = acts_[d].gdn_state + std::size_t(slot) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM;
    step.out = a.gout;
    step.v_heads = LIN_VALUE_HEADS;
    step.n = n;
    check(kernels::gdn_recurrent_steps(step, st), "tp batch gdn steps");

    kernels::GatedNormRowsArgs norm;
    norm.x = a.gout;
    norm.z = a.z;
    norm.weight = t.gdn_norm[d];
    norm.heads = LIN_VALUE_HEADS;
    norm.v_dim = LIN_VALUE_DIM;
    norm.rows = n;
    norm.eps = EPS;
    check(kernels::gated_norm_rows(norm, st), "tp batch gdn norm");
  }

  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch device");
    tp_batch_gemv(d, t.out_proj, tb_[d].gout, LIN_VALUE_DIM_TOT, tb_[d].y, HIDDEN, n);
  }
  tp_batch_round(y, n * HIDDEN);
}

void Decoder::tp_batch_full_layer(int l, int pos, int n) {
  const TpLayer& t = tp_layers_[l];
  const bool fused = std::getenv("QWEN35MOE_VERIFY_FUSED") == nullptr;
  float* fused_block[2] = {tp_fused_[0], tp_fused_[1]};
  float* qgate[2] = {tb_[0].qgate, tb_[1].qgate};
  float* knew[2] = {tb_[0].k, tb_[1].k};
  float* vnew[2] = {tb_[0].v, tb_[1].v};
  if (fused) {
    for (int d = 0; d < 2; ++d) {
      tb_[d].qgate = tp_fused_[d];
      tb_[d].k = tp_fused_[d] + std::size_t(n) * Q_PROJ_ROWS;
      tb_[d].v = tp_fused_[d] + std::size_t(n) * (Q_PROJ_ROWS + KV_DIM);
      qgate[d] = tb_[d].qgate;
      knew[d] = tb_[d].k;
      vnew[d] = tb_[d].v;
    }
  }
  float* y[2] = {tb_[0].y, tb_[1].y};
  const int splits = splits_at(pos + n - 1);
  const KvBands& bands = kv_bands_[l / FULL_ATTENTION_INTERVAL];

  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch device");
    tp_batch_gemv(d, t.q_proj, tb_[d].h, HIDDEN, tb_[d].qgate, Q_PROJ_ROWS, n);
    tp_batch_gemv(d, t.k_proj, tb_[d].h, HIDDEN, tb_[d].k, KV_DIM, n);
    tp_batch_gemv(d, t.v_proj, tb_[d].h, HIDDEN, tb_[d].v, KV_DIM, n);
  }
  // The three attention projections read the same normed row and do not depend on each other, so they cross in
  // one round over the fused [q | k | v] block.
  if (fused) {
    tp_batch_round(fused_block, n * (Q_PROJ_ROWS + 2 * KV_DIM));
  } else {
    tp_batch_round(qgate, n * Q_PROJ_ROWS, 2);
    tp_batch_round(knew, n * KV_DIM, 2);
    tp_batch_round(vnew, n * KV_DIM, 2);
  }

  // Each card holds the whole summed q/k/v block, so the rope, the mixer and the gate are local passes. The
  // head plan gives each card its own KV head over its own cache and its own query heads, so nothing crosses;
  // a whole cache on card 0 runs both KV heads there and the mixer output is copied once.
  if (tp_head_split_) {
    const int per_card = HEADS / 2;
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch mixer");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      TpBatchActs& a = tb_[d];
      const KvBand& band = bands.bands[d];
      attn::SplitQGateArgs split;
      split.qgate = a.qgate;
      split.q = a.q;
      split.gate = a.gate;
      split.heads = n * HEADS;
      split.head_dim = HEAD_DIM;
      check(attn::split_q_gate(split, st), "tp batch split q gate");

      kernels::QkNormRopeRowsArgs rope;
      rope.q = a.q;
      rope.k = a.k;
      rope.q_weight = t.q_norm[d];
      rope.k_weight = t.k_norm[d];
      rope.pos0 = pos + rope_delta_;
      rope.n = n;
      rope.eps = EPS;
      check(kernels::qk_norm_rope_rows(rope, st), "tp batch qk norm rope");

      kernels::BatchAttnArgs dec;
      dec.q = a.q;
      dec.k_new = a.k;
      dec.v_new = a.v;
      dec.k_cache = band.k;
      dec.v_cache = band.v;
      dec.kv_type_k = kv_type_k_;
      dec.kv_type_v = kv_type_v_;
      dec.out = a.attn;
      dec.pos0 = pos;
      dec.max_pos = bands.max_pos;
      dec.pos_begin = band.pos_begin;
      dec.cache_rows = band.pos_end - band.pos_begin;
      dec.kv_heads = 1;
      dec.kv_head_base = d;
      dec.head_begin = d * per_card;
      dec.head_count = per_card;
      dec.partial = a.partial;
      dec.splits = splits;
      dec.n = n;
      check(kernels::batch_attention_split(dec, st), "tp batch head split");
      check(kernels::batch_attention_combine(dec, st), "tp batch head combine");

      tp_output_gate_rows_kernel<<<dim3((per_card * HEAD_DIM + 255) / 256, n), 256, 0, st>>>(
          a.attn, a.gate, per_card * HEAD_DIM, Q_DIM, d * per_card * HEAD_DIM);
      check(cudaGetLastError(), "tp batch output gate");
    }
  } else {
    check(cudaSetDevice(dev0_), "tp batch mixer");
    TpBatchActs& a = tb_[0];
    const KvBand& band = bands.bands[0];
    attn::SplitQGateArgs split;
    split.qgate = a.qgate;
    split.q = a.q;
    split.gate = a.gate;
    split.heads = n * HEADS;
    split.head_dim = HEAD_DIM;
    check(attn::split_q_gate(split, s_), "tp batch split q gate");

    kernels::QkNormRopeRowsArgs rope;
    rope.q = a.q;
    rope.k = a.k;
    rope.q_weight = t.q_norm[0];
    rope.k_weight = t.k_norm[0];
    rope.pos0 = pos + rope_delta_;
    rope.n = n;
    rope.eps = EPS;
    check(kernels::qk_norm_rope_rows(rope, s_), "tp batch qk norm rope");

    kernels::BatchAttnArgs dec;
    dec.q = a.q;
    dec.k_new = a.k;
    dec.v_new = a.v;
    dec.k_cache = band.k;
    dec.v_cache = band.v;
    dec.kv_type_k = kv_type_k_;
    dec.kv_type_v = kv_type_v_;
    dec.out = a.attn;
    dec.pos0 = pos;
    dec.max_pos = bands.max_pos;
    dec.pos_begin = band.pos_begin;
    dec.cache_rows = band.pos_end - band.pos_begin;
    dec.kv_heads = KV_HEADS;
    dec.kv_head_base = 0;
    dec.head_begin = 0;
    dec.head_count = HEADS;
    dec.partial = a.partial;
    dec.splits = splits;
    dec.n = n;
    check(kernels::batch_attention(dec, s_), "tp batch attention");

    attn::OutputGateArgs gate;
    gate.x = a.attn;
    gate.gate = a.gate;
    gate.count = n * Q_DIM;
    check(attn::output_gate(gate, s_), "tp batch output gate");

    float* attn[2] = {tb_[0].attn, tb_[1].attn};
    tp_batch_broadcast(attn, n * Q_DIM);
  }

  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch device");
    tp_batch_gemv(d, t.o_proj, tb_[d].attn, Q_DIM, tb_[d].y, HIDDEN, n);
  }
  tp_batch_round(y, n * HIDDEN);
}

void Decoder::tp_batch_moe(int l, int n) {
  const TpLayer& t = tp_layers_[l];
  constexpr int kStage = 2 * TOP_K * MOE_INTER + 2 * SHARED_INTER;
  float* stage[2] = {tp_bstage_[0][1], tp_bstage_[1][1]};
  float* mid[2] = {tp_bstage_[0][0], tp_bstage_[1][0]};
  // The output-axis expert layout packs this span's rows of each expert, then the shared expert's partials, into
  // a payload of its own; the round assembles the stage from the two and adds the shared halves.
  float* own_up[2] = {tp_bmoe_up_[0], tp_bmoe_up_[1]};
  float* own_dn[2] = {tp_bmoe_dn_[0], tp_bmoe_dn_[1]};
  const int up_begin[2] = {t.experts[0].row_begin, t.experts[1].row_begin};
  const int up_count[2] = {t.experts[0].row_count, t.experts[1].row_count};
  const int down_begin[2] = {t.experts[0].down_row_begin, t.experts[1].down_row_begin};
  const int down_count[2] = {t.experts[0].down_row_count, t.experts[1].down_row_count};
  // The routed experts are read once per unique expert across the block's rows, unless the A/B flags restore
  // the per-token loop for one of the two stages.
  const bool dedup = std::getenv("QWEN35MOE_VERIFY_DEDUP") == nullptr;
  const bool dedup_up = dedup && std::getenv("QWEN35MOE_NO_DEDUP_UP") == nullptr;
  const bool dedup_down = dedup && std::getenv("QWEN35MOE_NO_DEDUP_DOWN") == nullptr;

  // Group A: the router over the block, the block's (token, expert) pairs compacted to their union, the routed
  // experts' gate/up once per unique expert over its whole group, and the shared expert's gate/up. One round of
  // n rows sums all four planes.
  tp_moe_prof_mark(0);
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch moe");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    TpBatchActs& a = tb_[d];
    const TpExpertBlock& b = t.experts[d];
    kernels::BatchRouterArgs router;
    router.weight = reinterpret_cast<const __nv_bfloat16*>(t.router[d]);
    router.x = a.h2;
    router.ids = a.ids;
    router.weights = a.weights;
    router.logits = a.router_logits;
    router.n = n;
    check(kernels::route_rows(router, st), "tp batch router");
    if (d == 0) log_route(l, last_pos_ - n + 1, n, a.ids, a.router_logits);

    TpMoePlan plan;
    plan.unique_ids = a.plan_unique;
    plan.unique_count = a.plan_count;
    plan.pair_of = a.plan_pair_of;
    plan.rows = a.plan_rows;
    if (dedup) {
      tp_moe_plan_kernel<<<1, kExpertThreads, 0, st>>>(plan, a.ids, n);
      check(cudaGetLastError(), "tp batch expert plan");
      if (d == 0 && l == 0 && std::getenv("QWEN35MOE_VERIFY_PLAN_DEBUG")) {
        int uc = 0;
        check(cudaMemcpy(&uc, a.plan_count, sizeof(int), cudaMemcpyDeviceToHost), "plan debug");
        std::fprintf(stderr, "[qwen35moe] verify block n=%d: %d unique of %d pairs\n", n, uc, n * TOP_K);
        std::fflush(stderr);
      }
    }
    if (d == 0) tp_moe_prof_mark(1);

    SplitRowsArgs ea;
    ea.w_base = b.base;
    ea.stride = b.stride;
    ea.gate_w = b.gate_w;
    ea.up_w = b.up_w;
    ea.gate_s = b.gate_s;
    ea.up_s = b.up_s;
    ea.scale2 = acts_[d].scale2 + std::size_t(l) * EXPERTS * 3;
    ea.fp8 = tp_layers_[l].experts_fp8;
    ea.x = a.h2 + b.gate_begin;  // this span's slice of the input columns
    ea.ids = a.ids;
    ea.weights = a.weights;
    ea.gate = tp_experts_output_ ? own_up[d] : stage[d];
    ea.x_stride = HIDDEN;
    ea.gate_stride = tp_experts_output_ ? 2 * TOP_K * b.row_count + 2 * SHARED_INTER : kStage;
    ea.cols = b.gate_cols;
    ea.row_begin = b.row_begin;
    ea.row_count = b.row_count;
    ea.n = n;
    const int groups = (b.row_count + kGateUpRowsPerBlock - 1) / kGateUpRowsPerBlock;
    if (dedup_up) {
      // The union is at most n * TOP_K, so the grid covers every expert it can hold; blocks past the device's
      // unique count return immediately.
      tp_batch_gate_up_kernel<<<n * TOP_K * groups, kExpertThreads, 0, st>>>(ea, plan);
    } else {
      split_gate_up_rows_kernel<<<TOP_K * groups, kExpertThreads, 0, st>>>(ea);
    }
    check(cudaGetLastError(), "tp batch expert gate/up");
    if (d == 0) tp_moe_prof_mark(2);

    // The shared expert's gate/up go next to the routed rows, in the payload under the output-axis layout and in
    // the stage row otherwise.
    float* shared_gate = tp_experts_output_ ? own_up[d] + std::size_t(2 * TOP_K * b.row_count)
                                            : stage[d] + std::size_t(2 * TOP_K * MOE_INTER);
    const int shared_stride = tp_experts_output_ ? 2 * TOP_K * b.row_count + 2 * SHARED_INTER : kStage;
    tp_batch_gemv(d, t.shared_gate, a.h2, HIDDEN, shared_gate, shared_stride, n);
    tp_batch_gemv(d, t.shared_up, a.h2, HIDDEN, shared_gate + SHARED_INTER, shared_stride, n);
  }
  tp_moe_prof_mark(3);
  if (tp_experts_output_) {
    tp_expert_gather(n, 2 * TOP_K, kStage, MOE_INTER, up_begin, up_count, 2 * TOP_K * MOE_INTER,
                     2 * SHARED_INTER, own_up, stage);
  } else {
    tp_batch_round(stage, n * kStage);
  }
  tp_moe_prof_mark(4);

  // Group B: the SiLU products over the assembled gate/up, the routed experts' down once per unique expert over
  // its whole group, the shared expert's down, one round of n rows.
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch moe");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    TpBatchActs& a = tb_[d];
    const TpExpertBlock& b = t.experts[d];
    TpMoePlan plan;
    plan.unique_ids = a.plan_unique;
    plan.unique_count = a.plan_count;
    plan.pair_of = a.plan_pair_of;
    plan.rows = a.plan_rows;
    tp_silu_rows_kernel<<<dim3((TOP_K * MOE_INTER + 255) / 256, n), 256, 0, st>>>(
        stage[d], stage[d] + TOP_K * MOE_INTER, TOP_K * MOE_INTER, kStage);
    tp_silu_rows_kernel<<<dim3((SHARED_INTER + 255) / 256, n), 256, 0, st>>>(
        stage[d] + 2 * TOP_K * MOE_INTER, stage[d] + 2 * TOP_K * MOE_INTER + SHARED_INTER, SHARED_INTER, kStage);
    check(cudaGetLastError(), "tp batch silu");
    if (d == 0) tp_moe_prof_mark(5);

    SplitRowsArgs da;
    da.w_base = b.base;
    da.stride = b.stride;
    da.down_w = b.down_w;
    da.down_s = b.down_s;
    da.scale2 = acts_[d].scale2 + std::size_t(l) * EXPERTS * 3;
    da.fp8 = tp_layers_[l].experts_fp8;
    da.x = a.h2;
    da.ids = a.ids;
    da.weights = a.weights;
    da.h = stage[d];
    da.gate_stride = kStage;
    da.h_begin = b.down_h_begin;
    da.down = tp_experts_output_ ? own_dn[d] : mid[d];
    da.down_stride = tp_experts_output_ ? b.down_row_count + HIDDEN : 2 * HIDDEN;
    da.down_begin = b.down_row_begin;
    da.down_count = b.down_row_count;
    da.cols = b.down_cols;
    da.n = n;
    if (dedup_down) {
      // The tile form stages the block's activation rows in shared and measured slower than the four-row kernel
      // on supra (n = 4: 2.30 against 1.75 ms a stage in the mixed layout, 2.69 against 1.75 on the input axis),
      // so it is the A/B and not the default: QWEN35MOE_DOWN_TILE=1 runs it where the budget allows.
      const std::size_t smem = std::size_t(n) * TOP_K * std::size_t(b.down_cols) * sizeof(float);
      if (std::getenv("QWEN35MOE_DOWN_TILE") != nullptr && smem <= down_tile_smem_) {
        const int tiles = (b.down_row_count + kDownTile - 1) / kDownTile;
        tp_batch_down_kernel<<<tiles, kDownTileThreads, smem, st>>>(da, plan);
      } else {
        tp_batch_down_rows_kernel<<<b.down_row_count / kDownRowsPerBlock, kExpertThreads, 0, st>>>(da, plan);
      }
      check(cudaGetLastError(), "tp batch expert down");
    } else {
      split_down_rows_kernel<<<b.down_row_count / kDownRowsPerBlock, kExpertThreads, 0, st>>>(da);
      check(cudaGetLastError(), "tp batch expert down");
    }
    if (d == 0) tp_moe_prof_mark(6);

    float* shared_down = tp_experts_output_ ? own_dn[d] + b.down_row_count : mid[d] + HIDDEN;
    tp_batch_gemv(d, t.shared_down, stage[d] + 2 * TOP_K * MOE_INTER, kStage, shared_down,
                  tp_experts_output_ ? b.down_row_count + HIDDEN : 2 * HIDDEN, n);
  }
  tp_moe_prof_mark(7);
  if (tp_experts_output_) {
    tp_expert_gather(n, 1, 2 * HIDDEN, HIDDEN, down_begin, down_count, HIDDEN, HIDDEN, own_dn, mid);
  } else {
    tp_batch_round(mid, n * 2 * HIDDEN, 5);
  }
  tp_moe_prof_mark(8);

  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch moe");
    tp_moe_finish_rows_kernel<<<n, 256, 0, d == 0 ? s_ : s1_>>>(mid[d], t.shared_gate_w[d], tb_[d].h2,
                                                                tb_[d].moe, tb_[d].shared);
    check(cudaGetLastError(), "tp batch moe finish");
  }
  tp_moe_prof_mark(9);
}

// The tensor-parallel block without its head: the same layer loop over n rows and the final norm on card 0,
// which is where the head reads it.
void Decoder::tp_batch_trunk(const int* ids, int n, int pos) {
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch device");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    check(cudaMemcpyAsync(tb_[d].dev_ids, ids, std::size_t(n) * 4, cudaMemcpyHostToDevice, st), "tp batch ids");
    if (embed_split_) {
      check(kernels::embedding_rows_vocab(tp_embed_[d], tb_[d].dev_ids, tb_[d].x, n, HIDDEN, embed_lo_[d],
                                          embed_hi_[d], st),
            "tp batch embedding (vocab)");
    } else {
      check(kernels::embedding_rows(tp_embed_[d], tb_[d].dev_ids, tb_[d].x, n, HIDDEN, st), "tp batch embedding");
    }
  }
  if (embed_split_) {
    const int eslot = tp_round_seq_++ % tp_ring_.slots();
    for (int d = 0; d < 2; ++d) tp_embed_round(d, tb_[d].x, n, eslot, d == 0 ? s_ : s1_);
  }
  const bool skip_attn = std::getenv("QWEN35MOE_SKIP_ATTN") != nullptr;
  const bool skip_moe = std::getenv("QWEN35MOE_SKIP_MOE") != nullptr;
  const std::size_t rows = std::size_t(n) * HIDDEN * 4;

  for (int l = 0; l < LAYERS; ++l) {
    const TpLayer& t = tp_layers_[l];
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch device");
      check(kernels::rms_norm_rows(tb_[d].x, t.input_norm[d], tb_[d].h, n, HIDDEN, EPS, d == 0 ? s_ : s1_),
            "tp batch input norm");
    }
    if (is_full_layer(l) && skip_attn) {
      for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch device");
        check(cudaMemsetAsync(tb_[d].y, 0, rows, d == 0 ? s_ : s1_), "tp batch skip attn");
      }
    } else if (is_full_layer(l)) {
      tp_batch_full_layer(l, pos, n);
    } else {
      tp_batch_linear_layer(l, n);
    }
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      check(attn::axpy(tb_[d].x, tb_[d].y, 1.0f, n * HIDDEN, st), "tp batch residual");
      check(kernels::rms_norm_rows(tb_[d].x, t.post_norm[d], tb_[d].h2, n, HIDDEN, EPS, st),
            "tp batch post norm");
    }
    if (!skip_moe) {
      tp_batch_moe(l, n);
    } else {
      for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch device");
        const cudaStream_t st = d == 0 ? s_ : s1_;
        check(cudaMemsetAsync(tb_[d].moe, 0, rows, st), "tp batch skip moe");
        check(cudaMemsetAsync(tb_[d].shared, 0, rows, st), "tp batch skip shared");
      }
    }
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "tp batch device");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      check(attn::axpy(tb_[d].x, tb_[d].moe, 1.0f, n * HIDDEN, st), "tp batch moe residual");
      check(attn::axpy(tb_[d].x, tb_[d].shared, 1.0f, n * HIDDEN, st), "tp batch shared residual");
    }
  }

  check(cudaSetDevice(dev0_), "tp batch device");
  check(kernels::rms_norm_rows(tb_[0].x, tp_final_norm_[0], tb_[0].h, n, HIDDEN, EPS, s_), "tp batch final norm");
  tp_moe_prof_flush();
}

void Decoder::tp_batch_body(const int* ids, int n, int pos, int* next_tokens) {
  tp_batch_trunk(ids, n, pos);
  // The head is replicated and 286 MB a token, so one card runs the block's n rows and the other stays out of
  // its bandwidth.
  if (head_fp8_) {
    kernels::Fp8GemvBatchArgs head;
    head.w = tp_lm_head_.w[0];
    head.scale = 1.0f;
    head.row_scales = tp_lm_head_.row_scales[0];
    head.x = tb_[0].h;
    head.y = tp_batch_logits_;
    head.rows = VOCAB;
    head.cols = HIDDEN;
    head.n = n;
    head.x_stride = HIDDEN;
    head.y_stride = VOCAB;
    check(kernels::fp8_gemv_batch(head, s_), "tp batch lm_head");
  } else {
    kernels::Nvfp4GemvBatchArgs head;
    head.w = tp_lm_head_.w[0];
    head.scales = tp_lm_head_.s[0];
    head.scale = tp_lm_head_.scale;
    head.x = tb_[0].h;
    head.y = tp_batch_logits_;
    head.rows = VOCAB;
    head.cols = HIDDEN;
    head.n = n;
    head.x_stride = HIDDEN;
    head.y_stride = VOCAB;
    check(kernels::nvfp4_gemv_batch(head, s_), "tp batch lm_head");
  }
  check(kernels::argmax_rows(tp_batch_logits_, n, VOCAB, tp_batch_argmax_, s_), "tp batch argmax");
  read_back(next_tokens, tp_batch_argmax_, std::size_t(n) * 4);
  if (batch_logits_kept_) {
    read_back(batch_logits_host_.data(), tp_batch_logits_, std::size_t(n) * VOCAB * 4);
    read_back(batch_residual_host_.data(), tb_[0].x, std::size_t(n) * HIDDEN * 4);
  }
}

void Decoder::meg_batch_linear_layer(int l, int n) {
  const TpLayer& t = tp_layers_[l];
  constexpr int kHalfConv = LIN_CONV_DIM / 2;
  constexpr int kHalfVDim = LIN_VALUE_DIM_TOT / 2;
  constexpr int kHalfKHeads = LIN_KEY_HEADS / 2;
  constexpr int kHalfVHeads = LIN_VALUE_HEADS / 2;
  int lin_slot = 0;
  for (int i = 0; i < l; ++i) lin_slot += is_full_layer(i) ? 0 : 1;

  float* y[2] = {tb_[0].y, tb_[1].y};
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch lin dev");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    TpBatchActs& a = tb_[d];
    tp_batch_gemv_local(d, t.in_qkv, a.h, HIDDEN, a.qkv, kHalfConv, n);
    tp_batch_gemv_local(d, t.in_z, a.h, HIDDEN, a.z, kHalfVDim, n);
    meg_batch_ab_gates_kernel<<<dim3(kHalfVHeads, n), 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(t.in_a[d]), reinterpret_cast<const __nv_bfloat16*>(t.in_b[d]), a.h,
        t.dt_bias[d], t.a_log[d], linear_record_ ? a.a : nullptr, linear_record_ ? a.b : nullptr, a.beta, a.g,
        kHalfVHeads);
    check(cudaGetLastError(), "meg batch ab gates");
    record_linear_layer(d, lin_slot, n, a.qkv, a.a, a.b);

    kernels::ConvStepsArgs conv;
    conv.x = a.qkv;
    conv.weight = t.conv_w[d];
    conv.history = acts_[d].conv_state + std::size_t(lin_slot) * (CONV_K - 1) * LIN_CONV_DIM;
    conv.y = a.qkv2;
    conv.conv_dim = kHalfConv;
    conv.n = n;
    check(kernels::conv_silu_steps(conv, st), "meg batch conv");

    kernels::GatherQkvRowsArgs gather;
    gather.qkv = a.qkv2;
    gather.q = a.q_lin;
    gather.k = a.k_lin;
    gather.v = a.v_lin;
    gather.key_heads = kHalfKHeads;
    gather.key_dim = LIN_KEY_DIM;
    gather.value_heads = kHalfVHeads;
    gather.value_dim = LIN_VALUE_DIM;
    gather.rows = n;
    gather.grouped = false;
    check(kernels::gather_qkv_rows(gather, st), "meg batch gather");

    kernels::GdnStepsArgs step;
    step.q = a.q_lin;
    step.k = a.k_lin;
    step.v = a.v_lin;
    step.beta = a.beta;
    step.g = a.g;
    step.state = acts_[d].gdn_state + std::size_t(lin_slot) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM;
    step.out = a.gout;
    step.v_heads = kHalfVHeads;
    step.n = n;
    check(kernels::gdn_recurrent_steps(step, st), "meg batch gdn");

    kernels::GatedNormRowsArgs norm;
    norm.x = a.gout;
    norm.z = a.z;
    norm.weight = t.gdn_norm[d];
    norm.heads = kHalfVHeads;
    norm.v_dim = LIN_VALUE_DIM;
    norm.rows = n;
    norm.eps = EPS;
    check(kernels::gated_norm_rows(norm, st), "meg batch gated norm");

    tp_batch_gemv_local(d, t.out_proj, a.gout, kHalfVDim, a.y, HIDDEN, n);
  }
  tp_batch_round(y, n * HIDDEN);
}

void Decoder::meg_batch_full_layer(int l, int pos, int n) {
  const TpLayer& t = tp_layers_[l];
  constexpr int kPerCard = HEADS / 2;
  constexpr int kHalfQDim = kPerCard * HEAD_DIM;
  constexpr int kHalfQProj = 2 * kHalfQDim;
  constexpr int kHalfKv = HEAD_DIM;
  const int splits = splits_at(pos + n - 1);
  const KvBands& bands = kv_bands_[l / FULL_ATTENTION_INTERVAL];
  float* y[2] = {tb_[0].y, tb_[1].y};

  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch full dev");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    TpBatchActs& a = tb_[d];
    const KvBand& band = bands.bands[d];

    tp_batch_gemv_local(d, t.q_proj, a.h, HIDDEN, a.qgate, kHalfQProj, n);
    tp_batch_gemv_local(d, t.k_proj, a.h, HIDDEN, a.k, kHalfKv, n);
    tp_batch_gemv_local(d, t.v_proj, a.h, HIDDEN, a.v, kHalfKv, n);

    attn::SplitQGateArgs split;
    split.qgate = a.qgate;
    split.q = a.q;
    split.gate = a.gate;
    split.heads = n * kPerCard;
    split.head_dim = HEAD_DIM;
    check(attn::split_q_gate(split, st), "meg batch split q gate");

    kernels::QkNormRopeRowsArgs rope;
    rope.q = a.q;
    rope.k = a.k;
    rope.q_weight = t.q_norm[d];
    rope.k_weight = t.k_norm[d];
    rope.pos0 = pos + rope_delta_;
    rope.n = n;
    rope.eps = EPS;
    rope.q_heads = kPerCard;
    rope.kv_heads = 1;
    check(kernels::qk_norm_rope_rows(rope, st), "meg batch rope");

    kernels::BatchAttnArgs dec;
    dec.q = a.q;
    dec.k_new = a.k;
    dec.v_new = a.v;
    dec.k_cache = band.k;
    dec.v_cache = band.v;
    dec.kv_type_k = kv_type_k_;
    dec.kv_type_v = kv_type_v_;
    dec.out = a.attn;
    dec.pos0 = pos;
    dec.max_pos = bands.max_pos;
    dec.pos_begin = band.pos_begin;
    dec.cache_rows = band.pos_end - band.pos_begin;
    dec.kv_heads = 1;
    dec.kv_head_base = d;
    dec.head_begin = d * kPerCard;
    dec.head_count = kPerCard;
    dec.q_stride_heads = kPerCard;
    dec.kv_stride_heads = 1;
    dec.partial = a.partial;
    dec.splits = splits;
    dec.n = n;
    check(kernels::batch_attention_split(dec, st), "meg batch attn split");
    check(kernels::batch_attention_combine(dec, st), "meg batch attn combine");

    attn::OutputGateArgs gate;
    gate.x = a.attn;
    gate.gate = a.gate;
    gate.count = n * kHalfQDim;
    check(attn::output_gate(gate, st), "meg batch output gate");

    tp_batch_gemv_local(d, t.o_proj, a.attn, kHalfQDim, a.y, HIDDEN, n);
  }
  tp_batch_round(y, n * HIDDEN);
}

void Decoder::meg_batch_moe(int l, int n) {
  const TpLayer& t = tp_layers_[l];
  constexpr int kHalfInter = MOE_INTER / 2;
  constexpr int kHalfShared = SHARED_INTER / 2;
  float* moe[2] = {tb_[0].moe, tb_[1].moe};

  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch moe dev");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    TpBatchActs& a = tb_[d];
    const TpExpertBlock& b = t.experts[d];

    kernels::BatchRouterArgs router;
    router.weight = reinterpret_cast<const __nv_bfloat16*>(t.router[d]);
    router.x = a.h2;
    router.ids = a.ids;
    router.weights = a.weights;
    router.logits = a.router_logits;
    router.n = n;
    check(kernels::route_rows(router, st), "meg batch router");
    if (d == 0) log_route(l, last_pos_ - n + 1, n, a.ids, a.router_logits);

    TpMoePlan plan;
    plan.unique_ids = a.plan_unique;
    plan.unique_count = a.plan_count;
    plan.pair_of = a.plan_pair_of;
    plan.rows = a.plan_rows;
    tp_moe_plan_kernel<<<1, kExpertThreads, 0, st>>>(plan, a.ids, n);
    check(cudaGetLastError(), "meg batch moe plan");

    SplitRowsArgs ea;
    ea.w_base = b.base;
    ea.stride = b.stride;
    ea.gate_w = b.gate_w;
    ea.up_w = b.up_w;
    ea.gate_s = b.gate_s;
    ea.up_s = b.up_s;
    ea.scale2 = acts_[d].scale2 + std::size_t(l) * EXPERTS * 3;
    ea.fp8 = tp_layers_[l].experts_fp8;
    ea.x = a.h2;
    ea.ids = a.ids;
    ea.weights = a.weights;
    ea.gate = tp_bstage_[d][1];
    ea.x_stride = HIDDEN;
    ea.gate_stride = TOP_K * kHalfInter;
    ea.cols = b.gate_cols;
    ea.row_begin = b.row_begin;
    ea.row_count = b.row_count;
    ea.fuse_silu = true;
    ea.n = n;
    const int groups = (b.row_count + kGateUpRowsPerBlock - 1) / kGateUpRowsPerBlock;
    tp_batch_gate_up_kernel<<<n * TOP_K * groups, kExpertThreads, 0, st>>>(ea, plan);
    check(cudaGetLastError(), "meg batch gate/up");

    SplitRowsArgs da;
    da.w_base = b.base;
    da.stride = b.stride;
    da.down_w = b.down_w;
    da.down_s = b.down_s;
    da.scale2 = acts_[d].scale2 + std::size_t(l) * EXPERTS * 3;
    da.fp8 = tp_layers_[l].experts_fp8;
    da.x = a.h2;
    da.ids = a.ids;
    da.weights = a.weights;
    da.h = tp_bstage_[d][1];
    da.gate_stride = TOP_K * kHalfInter;
    da.h_begin = 0;
    da.h_stride = kHalfInter;
    da.down = a.moe;
    da.down_stride = HIDDEN;
    da.down_begin = 0;
    da.down_count = HIDDEN;
    da.cols = b.down_cols;
    da.n = n;
    tp_batch_down_rows_kernel<<<HIDDEN / kDownRowsPerBlock, kExpertThreads, 0, st>>>(da, plan);
    check(cudaGetLastError(), "meg batch down");

    // Shared expert column+row split fused with routed partial before the single allreduce.
    float* sh_gate = tp_bstage_[d][0];
    float* sh_up = tp_bstage_[d][0] + std::size_t(n) * kHalfShared;
    tp_batch_gemv_local(d, t.shared_gate, a.h2, HIDDEN, sh_gate, kHalfShared, n);
    tp_batch_gemv_local(d, t.shared_up, a.h2, HIDDEN, sh_up, kHalfShared, n);
    tp_silu_rows_kernel<<<dim3((kHalfShared + 255) / 256, n), 256, 0, st>>>(sh_gate, sh_up, kHalfShared, kHalfShared);
    check(cudaGetLastError(), "meg batch shared silu");
    tp_batch_gemv_local(d, t.shared_down, sh_gate, kHalfShared, a.shared, HIDDEN, n);
    meg_batch_moe_add_shared_kernel<<<n, 256, 0, st>>>(t.shared_gate_w[d], a.h2, a.shared, a.moe);
    check(cudaGetLastError(), "meg batch shared add");
  }
  tp_batch_round(moe, n * HIDDEN, 3);
}

void Decoder::meg_batch_trunk(const int* ids, int n, int pos) {
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch emb dev");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    check(cudaMemcpyAsync(tb_[d].dev_ids, ids, std::size_t(n) * 4, cudaMemcpyHostToDevice, st), "meg batch ids");
    if (embed_split_) {
      check(kernels::embedding_rows_vocab(tp_embed_[d], tb_[d].dev_ids, tb_[d].x, n, HIDDEN, embed_lo_[d],
                                          embed_hi_[d], st),
            "meg batch emb (vocab)");
    } else {
      check(kernels::embedding_rows(tp_embed_[d], tb_[d].dev_ids, tb_[d].x, n, HIDDEN, st), "meg batch emb");
    }
  }
  if (embed_split_) {
    const int eslot = tp_round_seq_++ % tp_ring_.slots();
    for (int d = 0; d < 2; ++d) tp_embed_round(d, tb_[d].x, n, eslot, d == 0 ? s_ : s1_);
  }
  const bool skip_attn = std::getenv("QWEN35MOE_SKIP_ATTN") != nullptr;
  const bool skip_moe = std::getenv("QWEN35MOE_SKIP_MOE") != nullptr;
  const std::size_t rows = std::size_t(n) * HIDDEN * 4;

  for (int l = 0; l < LAYERS; ++l) {
    const TpLayer& t = tp_layers_[l];
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch norm dev");
      check(kernels::rms_norm_rows(tb_[d].x, t.input_norm[d], tb_[d].h, n, HIDDEN, EPS, d == 0 ? s_ : s1_),
            "meg batch input norm");
    }
    if (is_full_layer(l) && skip_attn) {
      for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch skip attn dev");
        check(cudaMemsetAsync(tb_[d].y, 0, rows, d == 0 ? s_ : s1_), "meg batch skip attn");
      }
    } else if (is_full_layer(l)) {
      meg_batch_full_layer(l, pos, n);
    } else {
      meg_batch_linear_layer(l, n);
    }
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch post dev");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      check(attn::axpy(tb_[d].x, tb_[d].y, 1.0f, n * HIDDEN, st), "meg batch attn residual");
      check(kernels::rms_norm_rows(tb_[d].x, t.post_norm[d], tb_[d].h2, n, HIDDEN, EPS, st), "meg batch post norm");
    }
    if (!skip_moe) {
      meg_batch_moe(l, n);
    } else {
      for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch skip moe dev");
        check(cudaMemsetAsync(tb_[d].moe, 0, rows, d == 0 ? s_ : s1_), "meg batch skip moe");
      }
    }
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch moe res dev");
      check(attn::axpy(tb_[d].x, tb_[d].moe, 1.0f, n * HIDDEN, d == 0 ? s_ : s1_), "meg batch moe residual");
    }
  }
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch final norm dev");
    check(kernels::rms_norm_rows(tb_[d].x, tp_final_norm_[d], tb_[d].h, n, HIDDEN, EPS, d == 0 ? s_ : s1_),
          "meg batch final norm");
  }
  check(cudaSetDevice(dev0_), "meg batch final norm restore");
}

void Decoder::meg_batch_enqueue_card(int d, int n, int pos, cudaStream_t st, DecodeGraphCapture* cap) {
  const bool skip_attn = std::getenv("QWEN35MOE_SKIP_ATTN") != nullptr;
  const bool skip_moe = std::getenv("QWEN35MOE_SKIP_MOE") != nullptr;
  const std::size_t rows_bytes = std::size_t(n) * HIDDEN * 4;
  const int mma_splits = std::min(kernels::kMaxSplits, std::max(1, sm_count_));
  const int splits = (n <= 4 && pos >= 4096 && attn_splits_pin_ == 0) ? mma_splits : splits_at(pos + n - 1);
  TpBatchActs& a = tb_[d];
  const cudaStream_t saved_s = (d == 0 ? s_ : s1_);
  if (d == 0) s_ = st;
  else s1_ = st;

  constexpr int kHalfConv = LIN_CONV_DIM / 2;
  constexpr int kHalfVDim = LIN_VALUE_DIM_TOT / 2;
  constexpr int kHalfKHeads = LIN_KEY_HEADS / 2;
  constexpr int kHalfVHeads = LIN_VALUE_HEADS / 2;
  constexpr int kPerCard = HEADS / 2;
  constexpr int kHalfQDim = kPerCard * HEAD_DIM;
  constexpr int kHalfQProj = 2 * kHalfQDim;
  constexpr int kHalfKv = HEAD_DIM;
  constexpr int kHalfInter = MOE_INTER / 2;
  constexpr int kHalfShared = SHARED_INTER / 2;
  static constexpr int kSplitCounts[3] = {2, 2, 1};

  const bool fused_ring = !tp_nocoll_ && !skip_attn && !skip_moe;
  if (embed_split_) {
    check(kernels::embedding_rows_vocab(tp_embed_[d], a.dev_ids, a.x, n, HIDDEN, embed_lo_[d], embed_hi_[d], st),
          "meg bgraph emb (vocab)");
    tp_embed_round(d, a.x, n, 0, st);  // capture path: slot 0 baked identically in both cards' graphs
  } else {
    check(kernels::embedding_rows(tp_embed_[d], a.dev_ids, a.x, n, HIDDEN, st), "meg bgraph emb");
  }
  if (fused_ring) {
    check(kernels::rms_norm_rows(a.x, tp_layers_[0].input_norm[d], a.h, n, HIDDEN, EPS, st), "meg bgraph in0");
  }
  int lin_slot = 0;
  for (int l = 0; l < LAYERS; ++l) {
    const TpLayer& t = tp_layers_[l];
    if (!fused_ring) {
      check(kernels::rms_norm_rows(a.x, t.input_norm[d], a.h, n, HIDDEN, EPS, st), "meg bgraph in");
    }
    if (is_full_layer(l) && skip_attn) {
      check(cudaMemsetAsync(a.y, 0, rows_bytes, st), "meg bgraph skip attn");
    } else if (is_full_layer(l)) {
      const KvBands& bands = kv_bands_[l / FULL_ATTENTION_INTERVAL];
      const KvBand& band = bands.bands[d];
      tp_batch_gemv_local(d, t.q_proj, a.h, HIDDEN, a.qgate, kHalfQProj, n);
      tp_batch_gemv_local(d, t.k_proj, a.h, HIDDEN, a.k, kHalfKv, n);
      tp_batch_gemv_local(d, t.v_proj, a.h, HIDDEN, a.v, kHalfKv, n);
      attn::SplitQGateArgs split;
      split.qgate = a.qgate;
      split.q = a.q;
      split.gate = a.gate;
      split.heads = n * kPerCard;
      split.head_dim = HEAD_DIM;
      check(attn::split_q_gate(split, st), "meg bgraph split q gate");
      kernels::QkNormRopeRowsArgs rope;
      rope.q = a.q;
      rope.k = a.k;
      rope.q_weight = t.q_norm[d];
      rope.k_weight = t.k_norm[d];
      rope.pos0 = pos + rope_delta_;
      rope.n = n;
      rope.eps = EPS;
      rope.q_heads = kPerCard;
      rope.kv_heads = 1;
      if (cap) cap->begin(st);
      check(kernels::qk_norm_rope_rows(rope, st), "meg bgraph rope");
      if (cap) cap->end(st, &rope, sizeof(rope), offsetof(kernels::QkNormRopeRowsArgs, pos0), nullptr, 1, true);
      kernels::BatchAttnArgs dec;
      dec.q = a.q;
      dec.k_new = a.k;
      dec.v_new = a.v;
      dec.k_cache = band.k;
      dec.v_cache = band.v;
      dec.kv_type_k = kv_type_k_;
      dec.kv_type_v = kv_type_v_;
      dec.out = a.attn;
      dec.pos0 = pos;
      dec.max_pos = bands.max_pos;
      dec.pos_begin = band.pos_begin;
      dec.cache_rows = band.pos_end - band.pos_begin;
      dec.kv_heads = 1;
      dec.kv_head_base = d;
      dec.head_begin = d * kPerCard;
      dec.head_count = kPerCard;
      dec.q_stride_heads = kPerCard;
      dec.kv_stride_heads = 1;
      dec.partial = a.partial;
      dec.splits = splits;
      dec.n = n;
      if (cap) cap->begin(st);
      check(kernels::batch_attention_split(dec, st), "meg bgraph attn split");
      if (cap) cap->end(st, &dec, sizeof(dec), offsetof(kernels::BatchAttnArgs, pos0), kSplitCounts, 3);
      check(kernels::batch_attention_combine(dec, st), "meg bgraph attn combine");
      attn::OutputGateArgs gate;
      gate.x = a.attn;
      gate.gate = a.gate;
      gate.count = n * kHalfQDim;
      check(attn::output_gate(gate, st), "meg bgraph output gate");
      tp_batch_gemv_local(d, t.o_proj, a.attn, kHalfQDim, a.y, HIDDEN, n);
    } else {
      tp_batch_gemv_local(d, t.in_qkv, a.h, HIDDEN, a.qkv, kHalfConv, n);
      tp_batch_gemv_local(d, t.in_z, a.h, HIDDEN, a.z, kHalfVDim, n);
      meg_batch_ab_gates_kernel<<<dim3(kHalfVHeads, n), 256, 0, st>>>(
          reinterpret_cast<const __nv_bfloat16*>(t.in_a[d]), reinterpret_cast<const __nv_bfloat16*>(t.in_b[d]), a.h,
          t.dt_bias[d], t.a_log[d], linear_record_ ? a.a : nullptr, linear_record_ ? a.b : nullptr, a.beta, a.g,
          kHalfVHeads);
      check(cudaGetLastError(), "meg bgraph ab gates");
      record_linear_layer(d, lin_slot, n, a.qkv, a.a, a.b);
      kernels::ConvStepsArgs conv;
      conv.x = a.qkv;
      conv.weight = t.conv_w[d];
      conv.history = acts_[d].conv_state + std::size_t(lin_slot) * (CONV_K - 1) * LIN_CONV_DIM;
      conv.y = a.qkv2;
      conv.conv_dim = kHalfConv;
      conv.n = n;
      check(kernels::conv_silu_steps(conv, st), "meg bgraph conv");
      kernels::GatherQkvRowsArgs gather;
      gather.qkv = a.qkv2;
      gather.q = a.q_lin;
      gather.k = a.k_lin;
      gather.v = a.v_lin;
      gather.key_heads = kHalfKHeads;
      gather.key_dim = LIN_KEY_DIM;
      gather.value_heads = kHalfVHeads;
      gather.value_dim = LIN_VALUE_DIM;
      gather.rows = n;
      gather.grouped = false;
      check(kernels::gather_qkv_rows(gather, st), "meg bgraph gather");
      kernels::GdnStepsArgs step;
      step.q = a.q_lin;
      step.k = a.k_lin;
      step.v = a.v_lin;
      step.beta = a.beta;
      step.g = a.g;
      step.state = acts_[d].gdn_state + std::size_t(lin_slot) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM;
      step.out = a.gout;
      step.v_heads = kHalfVHeads;
      step.n = n;
      check(kernels::gdn_recurrent_steps(step, st), "meg bgraph gdn");
      kernels::GatedNormRowsArgs norm;
      norm.x = a.gout;
      norm.z = a.z;
      norm.weight = t.gdn_norm[d];
      norm.heads = kHalfVHeads;
      norm.v_dim = LIN_VALUE_DIM;
      norm.rows = n;
      norm.eps = EPS;
      check(kernels::gated_norm_rows(norm, st), "meg bgraph gated norm");
      tp_batch_gemv_local(d, t.out_proj, a.gout, kHalfVDim, a.y, HIDDEN, n);
      ++lin_slot;
    }
    if (fused_ring) {
      check(tp_ring_.post_sum_add_rmsnorm_rows(d, 0, a.y, a.x, t.post_norm[d], a.h2, n, EPS, st),
            "meg bgraph attn fused ring");
    } else {
      if (!tp_nocoll_) check(tp_ring_.post_sum(d, 0, a.y, a.y, n * HIDDEN, st), "meg bgraph attn sum");
      check(attn::axpy(a.x, a.y, 1.0f, n * HIDDEN, st), "meg bgraph attn res");
      check(kernels::rms_norm_rows(a.x, t.post_norm[d], a.h2, n, HIDDEN, EPS, st), "meg bgraph post norm");
    }
    if (!skip_moe) {
      const TpExpertBlock& b = t.experts[d];
      kernels::BatchRouterArgs router;
      router.weight = reinterpret_cast<const __nv_bfloat16*>(t.router[d]);
      router.x = a.h2;
      router.ids = a.ids;
      router.weights = a.weights;
      router.logits = a.router_logits;
      router.n = n;
      check(kernels::route_rows(router, st), "meg bgraph router");
      TpMoePlan plan;
      plan.unique_ids = a.plan_unique;
      plan.unique_count = a.plan_count;
      plan.pair_of = a.plan_pair_of;
      plan.rows = a.plan_rows;
      tp_moe_plan_kernel<<<1, kExpertThreads, 0, st>>>(plan, a.ids, n);
      check(cudaGetLastError(), "meg bgraph moe plan");
      SplitRowsArgs ea;
      ea.w_base = b.base;
      ea.stride = b.stride;
      ea.gate_w = b.gate_w;
      ea.up_w = b.up_w;
      ea.gate_s = b.gate_s;
      ea.up_s = b.up_s;
      ea.scale2 = acts_[d].scale2 + std::size_t(l) * EXPERTS * 3;
      ea.fp8 = tp_layers_[l].experts_fp8;
      ea.x = a.h2;
      ea.ids = a.ids;
      ea.weights = a.weights;
      ea.gate = tp_bstage_[d][1];
      ea.x_stride = HIDDEN;
      ea.gate_stride = TOP_K * kHalfInter;
      ea.cols = b.gate_cols;
      ea.row_begin = b.row_begin;
      ea.row_count = b.row_count;
      ea.fuse_silu = true;
      ea.n = n;
      const int groups = (b.row_count + kGateUpRowsPerBlock - 1) / kGateUpRowsPerBlock;
      tp_batch_gate_up_kernel<<<n * TOP_K * groups, kExpertThreads, 0, st>>>(ea, plan);
      check(cudaGetLastError(), "meg bgraph gate/up");
      SplitRowsArgs da;
      da.w_base = b.base;
      da.stride = b.stride;
      da.down_w = b.down_w;
      da.down_s = b.down_s;
      da.scale2 = acts_[d].scale2 + std::size_t(l) * EXPERTS * 3;
      da.fp8 = tp_layers_[l].experts_fp8;
      da.x = a.h2;
      da.ids = a.ids;
      da.weights = a.weights;
      da.h = tp_bstage_[d][1];
      da.gate_stride = TOP_K * kHalfInter;
      da.h_begin = 0;
      da.h_stride = kHalfInter;
      da.down = a.moe;
      da.down_stride = HIDDEN;
      da.down_begin = 0;
      da.down_count = HIDDEN;
      da.cols = b.down_cols;
      da.n = n;
      tp_batch_down_rows_kernel<<<HIDDEN / kDownRowsPerBlock, kExpertThreads, 0, st>>>(da, plan);
      check(cudaGetLastError(), "meg bgraph down");
      float* sh_gate = tp_bstage_[d][0];
      float* sh_up = tp_bstage_[d][0] + std::size_t(n) * kHalfShared;
      tp_batch_gemv_local(d, t.shared_gate, a.h2, HIDDEN, sh_gate, kHalfShared, n);
      tp_batch_gemv_local(d, t.shared_up, a.h2, HIDDEN, sh_up, kHalfShared, n);
      tp_silu_rows_kernel<<<dim3((kHalfShared + 255) / 256, n), 256, 0, st>>>(sh_gate, sh_up, kHalfShared, kHalfShared);
      check(cudaGetLastError(), "meg bgraph shared silu");
      tp_batch_gemv_local(d, t.shared_down, sh_gate, kHalfShared, a.shared, HIDDEN, n);
      meg_batch_moe_add_shared_kernel<<<n, 256, 0, st>>>(t.shared_gate_w[d], a.h2, a.shared, a.moe);
      check(cudaGetLastError(), "meg bgraph shared add");
      if (fused_ring) {
        const float* next_norm = (l + 1 < LAYERS) ? tp_layers_[l + 1].input_norm[d] : tp_final_norm_[d];
        check(tp_ring_.post_sum_add_rmsnorm_rows(d, 0, a.moe, a.x, next_norm, a.h, n, EPS, st),
              "meg bgraph moe fused ring");
      } else if (!tp_nocoll_) {
        check(tp_ring_.post_sum(d, 0, a.moe, a.moe, n * HIDDEN, st), "meg bgraph moe sum");
      }
    } else {
      check(cudaMemsetAsync(a.moe, 0, rows_bytes, st), "meg bgraph skip moe");
    }
    if (!fused_ring) {
      check(attn::axpy(a.x, a.moe, 1.0f, n * HIDDEN, st), "meg bgraph moe res");
    }
  }
  if (!fused_ring) {
    check(kernels::rms_norm_rows(a.x, tp_final_norm_[d], a.h, n, HIDDEN, EPS, st), "meg bgraph final norm");
  }
  if (head_fp8_) {
    // The FP8 head form has no fused argmax kernel: logits into the per-card scratch, then the same
    // dense::argmax the megatron graph path uses, one launch per position.
    check(kernels::fp8_gemv_batch({tp_lm_head_.w[d], 1.0f, a.h, meg_head_logits_[d], tp_lm_head_.out_rows[d],
                                   HIDDEN, n, 0, 0, tp_lm_head_.row_scales[d]},
                                  st),
          "meg bgraph lm_head");
    for (int t = 0; t < n; ++t)
      check(dense::argmax(meg_head_logits_[d] + std::size_t(t) * tp_lm_head_.out_rows[d],
                          tp_lm_head_.out_rows[d], meg_head_tok_[d] + t, meg_head_val_[d] + t, st),
            "meg bgraph head argmax");
  } else {
    quant::Nvfp4ArgmaxArgs head;
    head.w = tp_lm_head_.w[d];
    head.scales = tp_lm_head_.s[d];
    head.scale = tp_lm_head_.scale;
    head.x = a.h;
    head.rows = tp_lm_head_.out_rows[d];
    head.cols = HIDDEN;
    head.n = n;
    head.chunks = meg_head_chunks_[d];
    head.part_val = meg_head_part_val_[d];
    head.part_idx = meg_head_part_idx_[d];
    head.tokens = meg_head_tok_[d];
    head.token_vals = meg_head_val_[d];
    check(quant::nvfp4_gemv_argmax(head, st), "meg bgraph lm_head");
  }
  check(cudaMemcpyAsync(meg_batch_tok_pin_ + d * kernels::BATCH_MAX, meg_head_tok_[d],
                        std::size_t(n) * sizeof(int), cudaMemcpyDeviceToHost, st),
        "meg bgraph tok d2h");
  check(cudaMemcpyAsync(meg_batch_val_pin_ + d * kernels::BATCH_MAX, meg_head_val_[d],
                        std::size_t(n) * sizeof(float), cudaMemcpyDeviceToHost, st),
        "meg bgraph val d2h");
  if (d == 0) s_ = saved_s;
  else s1_ = saved_s;
}

std::array<DecodeGraph, 2>* Decoder::meg_batch_graph_for(int n, int pos) {
  if (!meg_use_graph_ || tp_nocoll_ || batch_logits_kept_ || route_log_on_) return nullptr;
  if (linear_record_) ensure_linear_record();
  const int mma_splits = std::min(kernels::kMaxSplits, std::max(1, sm_count_));
  const int splits = (n <= 4 && pos >= 4096 && attn_splits_pin_ == 0) ? mma_splits : splits_at(pos + n - 1);
  const int key = (splits << 5) | (n << 1) | (linear_record_ ? 1 : 0);
  auto it = meg_batch_graphs_.find(key);
  if (it != meg_batch_graphs_.end()) return &it->second;
  try {
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg bgraph init dev");
      if (!meg_cap_[d]) check(cudaStreamCreateWithFlags(&meg_cap_[d], cudaStreamNonBlocking), "meg bgraph stream");
      if (head_fp8_ && !meg_head_logits_[d])
        meg_head_logits_[d] =
            static_cast<float*>(alloc(std::size_t(kernels::BATCH_MAX) * tp_lm_head_.out_rows[d] * sizeof(float)));
    }
    std::array<DecodeGraph, 2>& pair = meg_batch_graphs_[key];
    for (int d = 0; d < 2; ++d) {
      DecodeGraph& g = pair[std::size_t(d)];
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg bgraph cap dev");
      DecodeGraphCapture capture;
      check(cudaStreamBeginCapture(meg_cap_[d], cudaStreamCaptureModeThreadLocal), "meg bgraph begin");
      try {
        meg_batch_enqueue_card(d, n, pos, meg_cap_[d], &capture);
        check(cudaStreamEndCapture(meg_cap_[d], &g.graph), "meg bgraph end");
      } catch (...) {
        cudaGraph_t discard = nullptr;
        if (cudaStreamEndCapture(meg_cap_[d], &discard) == cudaSuccess && discard) cudaGraphDestroy(discard);
        throw;
      }
      g.pos_nodes = capture.take_pos_nodes();
      check(cudaGraphInstantiate(&g.exec, g.graph, 0), "meg bgraph instantiate");
      g.splits = splits;
      g.stream = meg_cap_[d];
      g.stats.pos_nodes = int(g.pos_nodes.size());
      check(cudaGraphUpload(g.exec, meg_cap_[d]), "meg bgraph upload");
    }
    check(cudaSetDevice(dev0_), "meg bgraph restore");
    return &pair;
  } catch (const std::exception& e) {
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(d == 0 ? dev0_ : dev1_);
      decode_graph_free(&meg_batch_graphs_[key][std::size_t(d)]);
    }
    meg_batch_graphs_.erase(key);
    cudaSetDevice(dev0_);
    std::fprintf(stderr, "[qwen35moe] megatron batch graph off for n=%d: %s\n", n, e.what());
    std::fflush(stderr);
    return nullptr;
  }
}

bool Decoder::meg_batch_graph_run(std::array<DecodeGraph, 2>* pair, const int* ids, int n, int pos, int* next_tokens,
                                  std::string* error) {
  try {
    std::memcpy(meg_batch_ids_pin_, ids, std::size_t(n) * sizeof(int));
    for (int d = 0; d < 2; ++d) {
      DecodeGraph& g = (*pair)[std::size_t(d)];
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg brun dev");
      for (auto& node : g.pos_nodes) {
        // Same rope/raw split as meg_graph_run and patch_positions; a no-op for a graph that captured no rope
        // node, since is_rope is false for all of them.
        const int write = node.is_rope ? pos + rope_delta_ : pos;
        std::memcpy(node.bytes.data() + node.offset, &write, sizeof(write));
        void* kp[4] = {node.bytes.data(), nullptr, nullptr, nullptr};
        for (std::size_t k = 0; k < node.extra.size() && k + 1 < 4; ++k) kp[k + 1] = node.extra[k];
        cudaKernelNodeParams p = node.params;
        p.kernelParams = kp;
        p.extra = nullptr;
        check(cudaGraphExecKernelNodeSetParams(g.exec, node.node, &p), "meg brun patch pos");
      }
      check(cudaMemcpyAsync(tb_[d].dev_ids, meg_batch_ids_pin_, std::size_t(n) * sizeof(int), cudaMemcpyHostToDevice,
                            meg_cap_[d]),
            "meg brun ids");
    }
    check(cudaSetDevice(dev0_), "meg brun launch 0");
    check(cudaGraphLaunch((*pair)[0].exec, meg_cap_[0]), "meg brun launch 0");
    check(cudaSetDevice(dev1_), "meg brun launch 1");
    check(cudaGraphLaunch((*pair)[1].exec, meg_cap_[1]), "meg brun launch 1");
    check(cudaStreamSynchronize(meg_cap_[1]), "meg brun sync 1");
    check(cudaSetDevice(dev0_), "meg brun sync 0");
    check(cudaStreamSynchronize(meg_cap_[0]), "meg brun sync 0");
    const int r0 = tp_lm_head_.out_rows[0];
    for (int t = 0; t < n; ++t) {
      const float v0 = meg_batch_val_pin_[t];
      const float v1 = meg_batch_val_pin_[kernels::BATCH_MAX + t];
      next_tokens[t] = (v1 > v0) ? (r0 + meg_batch_tok_pin_[kernels::BATCH_MAX + t]) : meg_batch_tok_pin_[t];
    }
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

void Decoder::meg_batch_body(const int* ids, int n, int pos, int* next_tokens) {
  if (auto* pair = meg_batch_graph_for(n, pos)) {
    std::string why;
    if (meg_batch_graph_run(pair, ids, n, pos, next_tokens, &why)) return;
    throw std::runtime_error("megatron batch graph replay: " + why);
  }
  meg_batch_trunk(ids, n, pos);
  const int r0 = tp_lm_head_.out_rows[0];
  const int r1 = tp_lm_head_.out_rows[1];
  if (!batch_logits_kept_) {
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch head dev");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      if (head_fp8_) {
        if (!meg_head_logits_[d])
          meg_head_logits_[d] = static_cast<float*>(
              alloc(std::size_t(kernels::BATCH_MAX) * tp_lm_head_.out_rows[d] * sizeof(float)));
        check(kernels::fp8_gemv_batch({tp_lm_head_.w[d], 1.0f, tb_[d].h, meg_head_logits_[d],
                                       tp_lm_head_.out_rows[d], HIDDEN, n, 0, 0, tp_lm_head_.row_scales[d]},
                                      st),
              "meg batch lm_head");
        for (int t = 0; t < n; ++t)
          check(dense::argmax(meg_head_logits_[d] + std::size_t(t) * tp_lm_head_.out_rows[d],
                              tp_lm_head_.out_rows[d], meg_head_tok_[d] + t, meg_head_val_[d] + t, st),
                "meg batch head argmax");
        continue;
      }
      quant::Nvfp4ArgmaxArgs head;
      head.w = tp_lm_head_.w[d];
      head.scales = tp_lm_head_.s[d];
      head.scale = tp_lm_head_.scale;
      head.x = tb_[d].h;
      head.rows = tp_lm_head_.out_rows[d];
      head.cols = HIDDEN;
      head.n = n;
      head.chunks = meg_head_chunks_[d];
      head.part_val = meg_head_part_val_[d];
      head.part_idx = meg_head_part_idx_[d];
      head.tokens = meg_head_tok_[d];
      head.token_vals = meg_head_val_[d];
      check(quant::nvfp4_gemv_argmax(head, st), "meg batch lm_head argmax");
    }
    int idx[2][kernels::BATCH_MAX];
    float val[2][kernels::BATCH_MAX];
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch head read dev");
      const cudaStream_t st = d == 0 ? s_ : s1_;
      check(cudaMemcpyAsync(idx[d], meg_head_tok_[d], std::size_t(n) * sizeof(int), cudaMemcpyDeviceToHost, st),
            "meg batch idx d2h");
      check(cudaMemcpyAsync(val[d], meg_head_val_[d], std::size_t(n) * sizeof(float), cudaMemcpyDeviceToHost, st),
            "meg batch val d2h");
    }
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch head sync dev");
      check(cudaStreamSynchronize(d == 0 ? s_ : s1_), "meg batch head sync");
    }
    check(cudaSetDevice(dev0_), "meg batch head restore");
    for (int t = 0; t < n; ++t) {
      next_tokens[t] = (val[1][t] > val[0][t]) ? (r0 + idx[1][t]) : idx[0][t];
    }
    return;
  }
  // Full logits requested (QWEN35MOE_BATCH_LOGITS=1): compute both halves and pack into batch_logits_host_.
  if (chunk_head_rows_ < n) {
    check(cudaSetDevice(dev0_), "meg batch logits dev0");
    if (chunk_head_) cudaFree(chunk_head_);
    chunk_head_ = static_cast<float*>(alloc(std::size_t(n) * r0 * 4));
    chunk_head_rows_ = n;
  }
  if (chunk_head_1_rows_ < n) {
    check(cudaSetDevice(dev1_), "meg batch logits dev1");
    if (chunk_head_1_) cudaFree(chunk_head_1_);
    chunk_head_1_ = static_cast<float*>(alloc(std::size_t(n) * r1 * 4));
    chunk_head_1_rows_ = n;
  }
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "meg batch full head dev");
    const cudaStream_t st = d == 0 ? s_ : s1_;
    const int nr = d == 0 ? r0 : r1;
    if (head_fp8_) {
      kernels::Fp8GemvBatchArgs head;
      head.w = tp_lm_head_.w[d];
      head.scale = 1.0f;
      head.row_scales = tp_lm_head_.row_scales[d];
      head.x = tb_[d].h;
      head.y = d == 0 ? chunk_head_ : chunk_head_1_;
      head.rows = nr;
      head.cols = HIDDEN;
      head.n = n;
      head.x_stride = HIDDEN;
      head.y_stride = nr;
      check(kernels::fp8_gemv_batch(head, st), "meg batch full head");
      continue;
    }
    kernels::Nvfp4GemvBatchArgs head;
    head.w = tp_lm_head_.w[d];
    head.scales = tp_lm_head_.s[d];
    head.scale = tp_lm_head_.scale;
    head.x = tb_[d].h;
    head.y = d == 0 ? chunk_head_ : chunk_head_1_;
    head.rows = nr;
    head.cols = HIDDEN;
    head.n = n;
    head.x_stride = HIDDEN;
    head.y_stride = nr;
    check(kernels::nvfp4_gemv_batch(head, st), "meg batch full head");
  }
  for (int t = 0; t < n; ++t) {
    check(cudaSetDevice(dev0_), "meg batch logits d2h 0");
    check(cudaMemcpyAsync(batch_logits_host_.data() + std::size_t(t) * VOCAB, chunk_head_ + std::size_t(t) * r0,
                          std::size_t(r0) * 4, cudaMemcpyDeviceToHost, s_),
          "meg batch logits d2h 0");
    check(cudaSetDevice(dev1_), "meg batch logits d2h 1");
    check(cudaMemcpyAsync(batch_logits_host_.data() + std::size_t(t) * VOCAB + r0,
                          chunk_head_1_ + std::size_t(t) * r1, std::size_t(r1) * 4, cudaMemcpyDeviceToHost, s1_),
          "meg batch logits d2h 1");
  }
  check(cudaSetDevice(dev0_), "meg batch logits sync 0");
  check(cudaStreamSynchronize(s_), "meg batch logits sync 0");
  check(cudaSetDevice(dev1_), "meg batch logits sync 1");
  check(cudaStreamSynchronize(s1_), "meg batch logits sync 1");
  check(cudaSetDevice(dev0_), "meg batch logits restore");
  read_back(batch_residual_host_.data(), tb_[0].x, std::size_t(n) * HIDDEN * 4);
  for (int t = 0; t < n; ++t) {
    const float* row = batch_logits_host_.data() + std::size_t(t) * VOCAB;
    int best = 0;
    float best_v = row[0];
    for (int i = 1; i < VOCAB; ++i) {
      if (row[i] > best_v) {
        best_v = row[i];
        best = i;
      }
    }
    next_tokens[t] = best;
  }
}

void Decoder::tp_step_batch(const int* ids, int n, int pos, int* next_tokens) {
  if (tp_megatron_) {
    ensure_tp_batch();
    s_ = nullptr;
    cap_ = nullptr;
    meg_batch_body(ids, n, pos, next_tokens);
    return;
  }
  if (tp_output_) {
    if (!tp_batch_serial_reported_) {
      std::fprintf(stderr, "[qwen35moe] tp verify: the output-axis layout runs n single steps\n");
      std::fflush(stderr);
      tp_batch_serial_reported_ = true;
    }
    tp_batch_serial(ids, n, pos, next_tokens);
    return;
  }
  // Nothing about this block is captured, so the position and the ids stay ordinary arguments and a width
  // needs no graph of its own.
  ensure_tp_batch();
  s_ = nullptr;
  cap_ = nullptr;
  tp_batch_body(ids, n, pos, next_tokens);
}

void Decoder::tp_gdn_copies(bool save) {
  const std::size_t state = std::size_t(NUM_LINEAR_LAYERS) * LIN_VALUE_HEADS * LIN_KEY_DIM * LIN_VALUE_DIM * 4;
  const std::size_t conv = std::size_t(NUM_LINEAR_LAYERS) * (CONV_K - 1) * LIN_CONV_DIM * 4;
  for (int d = 0; d < 2; ++d) {
    // Under the layer split the member roles are collapsed; the physical pair and its stream are the cards.
    check(cudaSetDevice(layer_split_ ? phys_[d] : (d == 0 ? dev0_ : dev1_)), "gdn copy device");
    const cudaStream_t st = layer_split_ ? streams_[d] : (d == 0 ? s_ : s1_);
    const Acts& a = acts_[d];
    float* from_state = save ? a.gdn_state : a.gdn_ckpt;
    float* to_state = save ? a.gdn_ckpt : a.gdn_state;
    float* from_conv = save ? a.conv_state : a.conv_ckpt;
    float* to_conv = save ? a.conv_ckpt : a.conv_state;
    check(cudaMemcpyAsync(to_state, from_state, state, cudaMemcpyDeviceToDevice, st), "gdn copy state");
    check(cudaMemcpyAsync(to_conv, from_conv, conv, cudaMemcpyDeviceToDevice, st), "gdn copy conv");
    check(cudaStreamSynchronize(st), "gdn copy sync");
  }
  check(cudaSetDevice(dev0_), "gdn copy device");
}

// QWEN35MOE_TP_COLLTEST=N prices a round in the step's own form: one post_sum per card, both halves enqueued
// before either stream drains, over N rounds per payload width. A round costs a fixed flag round trip plus its
// bytes, so the widths the call sites use say whether a group should be one round or several. Measurement only.
void Decoder::tp_collective_probe(int rounds) {
  struct Width {
    const char* what;
    float* block;
    int n;
  };
  const Width widths[] = {
      {"k_proj/v_proj", tp_stage_[0][kTpLinear] + 8192, KV_DIM},
      {"out_proj", tp_stage_[0][kTpSmall], HIDDEN},
      {"broadcast", tp_stage_[0][kTpMid], Q_DIM},
      {"in_proj_z", tp_stage_[0][kTpLinear] + LIN_CONV_DIM, LIN_VALUE_DIM_TOT},
      {"in_proj_qkv", tp_stage_[0][kTpLinear], LIN_CONV_DIM},
      {"q/k/v, gate/up", tp_stage_[0][kTpAttention], 2 * TOP_K * MOE_INTER + 2 * SHARED_INTER},
      {"in_qkv + in_z", tp_stage_[0][kTpLinear], kTpWidths[kTpLinear]},
  };
  const auto round = [&](const Width& w, float* peer_block) {
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(d == 0 ? dev0_ : dev1_), "probe device");
      float* block = d == 0 ? w.block : peer_block;
      check(tp_ring_.post_sum(d, 0, block, block, w.n, d == 0 ? s_ : s1_), "probe round");
    }
  };
  for (const Width& w : widths) {
    float* peer_block = tp_stage_[1][kTpLinear];
    if (w.n > kTpWidths[kTpLinear]) continue;
    for (int r = 0; r < 8; ++r) round(w, peer_block);
    check(cudaSetDevice(dev1_), "probe device 1");
    check(cudaStreamSynchronize(s1_), "probe sync 1");
    check(cudaSetDevice(dev0_), "probe device 0");
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check(cudaEventCreate(&start), "probe event");
    check(cudaEventCreate(&stop), "probe event");
    check(cudaEventRecord(start, s_), "probe record");
    for (int r = 0; r < rounds; ++r) round(w, peer_block);
    check(cudaSetDevice(dev1_), "probe device 1");
    check(cudaStreamSynchronize(s1_), "probe sync 1");
    check(cudaSetDevice(dev0_), "probe device 0");
    check(cudaEventRecord(stop, s_), "probe record");
    check(cudaEventSynchronize(stop), "probe sync");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop), "probe elapsed");
    std::fprintf(stderr, "[qwen35moe] exchange probe: %-16s %5d floats %7.2f us a round (%d rounds)\n", w.what,
                 w.n, double(ms) * 1000.0 / rounds, rounds);
    std::fflush(stderr);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
  check(cudaSetDevice(dev0_), "probe device 0");
}

}  // namespace oblinfer::arch::qwen35moe
