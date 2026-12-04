// Hand-written BF16 tile GEMM for the shared Qwen3.5 vision tower — the cuBLASLt-free replacement.
//
// Contract (unchanged from the Lt version, see gemm.h): row-major C[M,N] (ldc) = A[M,K] (bf16, lda)
// . B[N,K]^T (bf16, ldb); C bf16 or fp32. FP32 accumulation throughout, one K order, no split-K —
// torch's allow_bf16_reduced_precision_reduction=False means the reference is a single fp32 chain
// too, and the tower's oracle gate (tests/vision/test_qwen3vl_model.cpp vs the FP32 torch goldens)
// is the contract, exactly as it was for Lt.
//
// Why not Lt: cublasLtCreate initializes library state across EVERY CUDA context of the process
// (~146 MiB on card 0 measured on supra at 262k/Q8_0, with CUDA_MODULE_LOADING=EAGER, which the
// dual-card TP ring requires). The trunk never calls Lt — its GEMMs are hand-written kernels — so
// that rent buys the language model nothing, and card 0's 421 MiB of boot slack cannot carry it
// beside the chunk scratch and the verify-graph pool. The tower's shapes (K in {72, 1152, 1536,
// 4304, 4608, S}, N up to S, M up to S, S <= 11712) are a closed set the same mma.sync path covers.
//
// Layout notes: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32. A fragment per lane (PTX ISA
// 9.7.13.4.10): r = lane>>2, c = lane&3; a0={A[r][2c],A[r][2c+1]}, a1={A[r+8][2c],A[r+8][2c+1]},
// a2={A[r][2c+8],A[r][2c+9]}, a3={A[r+8][2c+8],A[r+8][2c+9]}. B is stored [N][K] row-major, which
// IS the col-major Kx16x8 operand the instruction wants: b0={B[2c][r],B[2c+1][r]} = smem[n=r][k=2c]
// as one aligned u32 (k contiguous), b1 = the same at k+8. Accumulator c0,c1 = C[r][2c],C[r][2c+1];
// c2,c3 = C[r+8][2c],C[r+8][2c+1].
//
// Tile: block 64x64 output, BK=32, four warps in a 2x2 grid (warp tile 32x32 = 2 m-frags x 4 n-frags).
// Fragments load with plain 32-bit smem reads (no ldmatrix) — the tower runs once per image request,
// and the oracle, not peak TFLOPs, is the bar here.
#include "vision/qwen3vl/gemm.h"

#include <cuda_bf16.h>

#include <stdexcept>

namespace oblinfer::vision::qwen3vl {

namespace {

constexpr int BM = 64, BN = 64, BK = 32;
constexpr int PAD = 2;  // bf16 elements of row padding to break the 8-way lds stride pattern

__device__ __forceinline__ unsigned pack2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  unsigned u;
  __nv_bfloat162 v = {lo, hi};
  __builtin_memcpy(&u, &v, 4);  // NOLINT: intentional bit copy of a bf162
  return u;
}

template <bool C_FP32>
__global__ void bf16_gemm_kernel(const __nv_bfloat16* __restrict__ A, int lda, const __nv_bfloat16* __restrict__ B,
                                 int ldb, void* __restrict__ C, int ldc, int M, int N, int K) {
  __shared__ __nv_bfloat16 sa[BM][BK + PAD];
  __shared__ __nv_bfloat16 sb[BN][BK + PAD];
  const int bm = blockIdx.y * BM;  // M is the row dim (grid.y)
  const int bn = blockIdx.x * BN;  // N is the column dim (grid.x)
  const int tid = threadIdx.x;     // 128 threads
  const int lane = tid & 31, warp = tid >> 5;
  const int wm = (warp & 1) * 32;  // warp row offset within the block tile
  const int wn = (warp >> 1) * 32;  // warp column offset

  // global->smem mapping: each thread copies 8 u32 of A and 8 of B per stage tile.
  // A tile: 64 rows x 32 cols = 64x16 u32 = 1024 u32 / 128 threads = 8 each. Same for B.
  auto load_stage = [&](int kt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int r = tid + i * 128;  // 0..1023 -> row = r>>4, u32 col = (r&15)*2
      int arow = r >> 4, acol = (r & 15) * 2;
      int gm = bm + arow, gk = kt + acol;
      unsigned v = 0;
      if (gm < M && gk + 1 < K) {
        __nv_bfloat16 lo = A[long(gm) * lda + gk], hi = A[long(gm) * lda + gk + 1];
        v = pack2(lo, hi);
      } else if (gm < M && gk < K) {
        v = pack2(A[long(gm) * lda + gk], __nv_bfloat16(0.f));
      }
      *reinterpret_cast<unsigned*>(&sa[arow][acol]) = v;
      // B: rows bn+0..63 (N), cols kt..kt+31 (K)
      int brow = arow, bcol = acol;
      int gn = bn + brow;
      unsigned w = 0;
      if (gn < N && gk + 1 < K) {
        w = pack2(B[long(gn) * ldb + gk], B[long(gn) * ldb + gk + 1]);
      } else if (gn < N && gk < K) {
        w = pack2(B[long(gn) * ldb + gk], __nv_bfloat16(0.f));
      }
      *reinterpret_cast<unsigned*>(&sb[brow][bcol]) = w;
    }
  };

  float acc[2][4][4] = {};  // [m-frag][n-frag]{c0,c1,c2,c3}

  for (int kt = 0; kt < K; kt += BK) {
    load_stage(kt);
    __syncthreads();
    const int ksteps = (K - kt < BK) ? (K - kt) / 16 + ((K - kt) % 16 != 0) : BK / 16;
    for (int kk = 0; kk < ksteps; ++kk) {
      const int kb = kk * 16;
      // A fragments: rows wm + r, wm + r + 8 (r = lane>>2), cols kb + 2c, +8
      unsigned a[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int row = wm + mi * 16 + (lane >> 2);
        const int col = kb + (lane & 3) * 2;
        a[mi][0] = *reinterpret_cast<unsigned*>(&sa[row][col]);
        a[mi][1] = *reinterpret_cast<unsigned*>(&sa[row + 8][col]);
        a[mi][2] = *reinterpret_cast<unsigned*>(&sa[row][col + 8]);
        a[mi][3] = *reinterpret_cast<unsigned*>(&sa[row + 8][col + 8]);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int row = wn + ni * 8 + (lane >> 2);  // n index (B's stored row)
        const int col = kb + (lane & 3) * 2;        // k index
        unsigned b0 = *reinterpret_cast<unsigned*>(&sb[row][col]);
        unsigned b1 = *reinterpret_cast<unsigned*>(&sb[row][col + 8]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
              : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b0), "r"(b1));
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: C[r][c] pairs at (wm+mi*16 + {r, r+8}, wn + ni*8 + 2c).
  auto* cf = static_cast<float*>(C);
  auto* cb = reinterpret_cast<__nv_bfloat16*>(C);
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = bm + wm + mi * 16 + (lane >> 2) + half * 8;
      if (row >= M) continue;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int col = bn + wn + ni * 8 + (lane & 3) * 2;
        const float x0 = acc[mi][ni][half * 2], x1 = acc[mi][ni][half * 2 + 1];
        if (col + 1 < N) {
          if constexpr (C_FP32) {
            cf[long(row) * ldc + col] = x0;
            cf[long(row) * ldc + col + 1] = x1;
          } else {
            __nv_bfloat162 v = {__float2bfloat16_rn(x0), __float2bfloat16_rn(x1)};
            *reinterpret_cast<unsigned*>(&cb[long(row) * ldc + col]) = pack2(v.x, v.y);
          }
        } else if (col < N) {
          if constexpr (C_FP32) {
            cf[long(row) * ldc + col] = x0;
          } else {
            cb[long(row) * ldc + col] = __float2bfloat16_rn(x0);
          }
        }
      }
    }
  }
}

}  // namespace

struct Bf16Gemm::Impl {};

Bf16Gemm::Bf16Gemm() : impl_(new Impl) {}
Bf16Gemm::~Bf16Gemm() { delete impl_; }

void Bf16Gemm::run(const __nv_bfloat16* A, int lda, const __nv_bfloat16* B, int ldb, void* C, int ldc, bool c_fp32,
                   int M, int N, int K, cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) throw std::invalid_argument("qwen3vl Gemm: empty shape");
  const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  const dim3 block(128);
  if (c_fp32) {
    bf16_gemm_kernel<true><<<grid, block, 0, stream>>>(A, lda, B, ldb, C, ldc, M, N, K);
  } else {
    bf16_gemm_kernel<false><<<grid, block, 0, stream>>>(A, lda, B, ldb, C, ldc, M, N, K);
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string("qwen3vl Gemm launch: ") + cudaGetErrorString(err));
}

}  // namespace oblinfer::vision::qwen3vl
