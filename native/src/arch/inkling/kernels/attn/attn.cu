// Attention core of one Inkling-2-Mini layer visit for M = 1..8 consecutive decode tokens, in ONE kernel
// (KS = 1) or TWO (OBLINFER_ATTN_KS pins an arm at every context depth — 1 the shipped cluster path,
// 2/4 the key-split flat grid; unset lets the depth gate of OBLINFER_ATTN_KS_MIN_CTX take key-split
// automatically at long context — ks_auto in attn.h;
// full layers only: a flat-grid kernel A streams per-split partials, attn_split_reduce_kernel reduces
// them with the sink and gate; see WS-T1 of plans/20261204_inkling-ludicrous3.md).
// Contract: native/KERNELS.md, area `attn`.
//
// Design
// ------
// * Work: one thread-block cluster of CS blocks per KV head (grid CS x head_count; head_count = 8 on one
//   device, or the device's KV-head slice under --kv-split; CS = 16 where the GPU can hold a
//   16-block cluster, else 8 - see attn_cluster_size). The cached keys [0, L_old) (full layer: positions
//   0..p0-1 of the linear cache; sliding layer: the 1024 ring slots with their kpos) are dealt to the CS
//   blocks in tiles, round robin, so every block gets an equal share
//   of the expensive relative-bias tail (distance < 1024). Block 0 (the "owner") also takes the call's M
//   new keys. Everything is sized from `pos` on the device, so the launch shape is fixed for a CUDA graph.
// * At short contexts the kernel is bound by dependent round trips, not bytes, so it has few of them:
//   (1) every input that does not depend on `pos` (q / rel / gate / sink rows of `proj` and their scales,
//   the owner's conv inputs and rel_proj[:, 0..7]) is fetched with cp.async into shared memory: one round
//   trip. M = 1 issues the K/V stream (first two buffers, all of a sliding layer's keys) before the PDL
//   wait, so it is in flight during proj's tail and the staged round trip is not queued behind it (K/V
//   issued after the wait but ahead of the staged inputs delays them by ~2 us; after them it costs a
//   round trip, 0.5 us per sliding visit in the decode step); M > 1 issues its first tile after the staged
//   inputs land. (2) The rel_proj column of each key is fetched together with its K/V for the distance a
//   full, in-order ring (or the linear cache) implies, and re-read only if the actual kpos disagrees.
//   (3) q / rel post-processing (scale, L2 clip, BF16, log scaling) is done once per block by a few
//   warps, branch-free, and shared through shared memory. (4) Split partials (max, sum, unnormalised o)
//   go to the workspace (L2); one cluster barrier;
//   block r then produces output dims (D/CS)r..(D/CS)r + D/CS - 1 of every row (sink logit, sigmoid gate,
//   BF16) from the CS partials. (Distributed shared memory was measured slower here: ~1 GB/s per SM on
//   this GPU.)
//   (5) Programmatic dependent launch: weights are staged before griddepcontrol.wait, and dependents are
//   released as soon as the block's first K/V loads are issued (all blocks are resident by then, so
//   the next kernel, proj_conv, only takes free SM resources and streams its weights while this kernel
//   is latency-bound, its requests queued behind ours; it still waits for this grid's completion before
//   reading our output). What the kernel right before (proj) writes, and what this kernel writes for its
//   own tokens (conv states, cache rows >= p0, workspace), is read after the wait only: cp.async /
//   coherent `asm volatile` loads with memory clobbers, which the compiler cannot hoist. `pos` (any M),
//   kpos and the cache rows below p0 (M = 1) are read before it: their writers ran two or more kernels
//   back, and those are complete once this grid runs, because it starts only after every proj block has
//   passed its own griddepcontrol.wait (gemv triggers after it), which returns once the kernel before
//   proj, and hence every earlier kernel, has completed. This holds as long as attention follows a kernel
//   that triggers only after its own wait. The wait is fenced (a loop over p.zero): ptxas sinks loads
//   below a plain one.
// * Main loop, M = 1: warp = key slice (8 warps). A half-warp owns one key; lane c of the half holds dims
//   8c..8c+7, so each K and V row (256 B) is read with 16-byte vector loads (coherent, no L1
//   allocation). Two register buffers of 2 key pairs per warp alternate (one in flight while the other
//   is consumed): 16-32 KB in flight per block, enough for DRAM bandwidth with 128 blocks. Scores are
//   reduced over the 16 lanes with xor shuffles; the bias rel . rel_proj[:, d] is reduced the same way
//   and rounded to BF16, and skipped warp-uniformly when no key of the warp is within 1024. Online
//   softmax in the log2 domain (q is pre-scaled by log2(e)/sqrt(128)), FP32 accumulators.
// * Main loop, M > 1, on tensor cores: the block loads each tile of keys once with cp.async into shared
//   memory (own region, the first tiles issued before q / rel processing). Rows r = 3 token + head
//   (8-padded). S^T = K Q^T with mma.m16n8k16 bf16 (exact bf16 q, k; fp32 sums; 1/sqrt(128) applied to the
//   sums), (16 keys, 8 rows) items dealt over the warps; mask and relative bias per element; per-item row
//   max and P = exp2(S - max) stored as fp16 hi + lo (P - hi). Then O^T += V^T P^T with mma.m16n8k16 fp16
//   (V in fp16, exact for RMS-normed values), warp w owning dims 16w..16w+15, each item rescaled to the
//   running row max in registers. The owner runs the call's own keys first as a one-m-tile tile.
//   BF16 caches: 32-key tiles, double-buffered, with kpos and the rel_proj window; V converted in place.
//   E4M3 caches: 64-key tiles, two raw E4M3 tiles in flight; K mma fragments are read straight from the
//   raw rows (4 bytes per row and k-step, widened in registers, the k order inside an mma permuted and q
//   read with the same permutation), only V is widened to fp16 (a block pass into the staging region),
//   and the next tile is issued as soon as the S items are done. Measured on the full-layer verify
//   shapes (131K keys): M = 2 227 -> 169 us, M = 4 274 -> 191 us, M = 8 319 -> 286 us (32-key tiles,
//   one in flight, K and V widened, before).
// * The owner runs the key/value short convolutions of its head (+ key clip / value RMS norm) into shared
//   memory; it is the only reader of those conv-state channels. Its global writes (conv states, new
//   cache rows) come at the end. Sliding layers, M = 1: the ring slot and kpos it overwrites hold the
//   entry at distance 1024 (invalid for this token either way; a kpos >= p0 is ignored too), so the
//   other heads may read either value. M > 1: the overwritten slots still hold keys earlier tokens of
//   the call must see: the owner writes them after the cluster barrier (its head is done reading) and
//   the last head to get there (global counter in the workspace, reset by itself) writes kpos. A head
//   takes its turn right after its barrier, on a thread without output work, so the counter's round
//   trip overlaps the output phase instead of ending the kernel (-0.5 us per call).
// * Ring semantics: a cached ring entry is used iff 0 <= kpos < p0 and p - kpos < 1024; entries at
//   kpos >= p0 (left over from rejected speculative tokens) are ignored, as if overwritten first.
//   Values of masked keys are never multiplied in, so unused cache slots may hold anything.
// * FP8 full-layer caches (template F8; sliding rings are BF16 only): E4M3 without scale. The owner rounds
//   its new keys / values to BF16 and then to E4M3 (round to nearest even, saturated to +-448) in shared
//   memory, so the call's own keys are attended with exactly the values the cache will hold, and writes the
//   E4M3 bytes at the end. M = 1 reads 8-byte vectors with the same lanes, dims and buffer depth (half the
//   bytes in flight: the M = 1 kernels already use 128 registers). M > 1: see the main loop above.
// * Capturable: no allocation, no host sync, current stream; positions come from `pos` on the device.
// * Positions are int32 on the device (row offsets 64-bit); the host caps full caches at 2^30 rows.
// Ported from engine/csrc/attn/attn.cu (kernel bodies unchanged; torch launcher -> raw pointers).
#include "kernels/attn/attn.h"

#include "kernels/common/l2.cuh"

#include "core/device.h"

#include "kernels/seal/seal.h"
#include "kernels/seal/seal_decode.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace oblinfer::kernels::attn {
namespace {

namespace sl = oblinfer::arch::inkling::kernels::seal;  // seal.h geometry + seal_rotate.cuh helpers

constexpr int HKV = 8, D = 128, DREL = 16, EXT = 1024, WIN = 1024, GQA = 3;
constexpr int OFF_GATE = 3072, OFF_REL = 6144, OFF_SINK = 6528, OFF_K = 6552, OFF_V = 7576, OFF_KDYN = 8600,
              OFF_VDYN = 8632;
constexpr int R_SLIDING = 8600, R_FULL = 8664;
constexpr int MAX_CS = 16;  // widest cluster: blocks per KV head; block r outputs dims [D/CS r, D/CS r + D/CS)
constexpr int MAXM = 8;
constexpr int U = 2;  // key pairs per warp per register buffer
constexpr int MAXWARPS = 8;
constexpr float CLIP_QK = 22.627416997969522f, CLIP_REL = 8.f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float QSCALE = 0.08838834764831845f * LOG2E;  // 1/sqrt(128) * log2(e)
constexpr float NEG_INIT = -1e30f;
constexpr float INV_SQRT5 = 1.f / 2.2360679774997896f;  // torch: x / scalar == x * (1 / float(scalar))
constexpr float INV_3 = 1.f / 3.f;
// workspace: int32 counter (kpos ordering for M > 1, zeroed once at allocation) then the split partials
// fp32 [HKV][CS * KS][3M][PSTR]: o (D) then (max, sum); sized for the widest cluster and the KS = 4
// key-split ceiling so the size is device and env independent (a KS = 1 kernel only touches the first
// CS slots of every head's span, and every KS = 4 launch reuses the same slot formula g * CS * KS + b)
constexpr size_t WS_PART = 256;
constexpr int KS_MAX = 4;  // OBLINFER_ATTN_KS ceiling (powers of two keep the slot stride aligned)
constexpr int PSTR = D + 4;
constexpr size_t ws_bytes(int M) { return WS_PART + size_t(HKV) * MAX_CS * KS_MAX * GQA * M * PSTR * 4; }

constexpr int NT = 256;  // threads per block (8 warps) for every M

// dynamic shared memory layout (floats), per M and cluster size
template <int M, bool F8, int CS>
struct Smem {
    static constexpr int ROWS = GQA * M;
    static constexpr int OD = D / CS;                    // output dims this block owns
    // staged inputs (dead once the main loop starts)
    static constexpr int Q = 0;                          // proj q rows [M][3][D]
    static constexpr int QS = Q + M * GQA * D;           // q_scale [3][D]
    static constexpr int REL = QS + GQA * D;             // proj rel [M][3][16]
    static constexpr int RS = REL + M * GQA * DREL;      // r_scale [3][16]
    static constexpr int ST = RS + GQA * DREL;           // conv state [3][2][D]
    static constexpr int X = ST + 3 * 2 * D;             // k/v projections [M][2][D]
    static constexpr int W = X + M * 2 * D;              // conv weights [2][D][4] (sliding) | [2][4][D] (full)
    static constexpr int DYN = W + 2 * D * 4;            // dynamic taps [M][2][4]
    static constexpr int NKF = DYN + M * 2 * 4;          // conv outputs [2][M][D]
    static constexpr int STAGE_END = NKF + 2 * M * D;
    // block merge, aliases the staged inputs
    static constexpr int RED_O = 0;                      // [warps][3][D]
    static constexpr int RED_ML = RED_O + MAXWARPS * GQA * D;
    static constexpr int MERGE_END = RED_ML + MAXWARPS * GQA * 2;
    static constexpr int UNION_END = STAGE_END > MERGE_END ? STAGE_END : MERGE_END;
    // M > 1: K/V tiles loaded by the whole block (own region, so the first tiles are in flight while q /
    // rel and the owner's convolutions are computed); 16-byte chunks are XOR-swizzled by key.
    // BF16 caches: double-buffered 16-bit stages [2][KT][2][D], K rows bf16, V rows converted to fp16
    // in place. E4M3 caches (full layers): two raw tiles [2][K: KT][D] + [V: KT][D] bytes (K chunks
    // swizzled; K is read straight from them), V widened to fp16 in the staging region.
    static constexpr int KT = F8 ? 64 : 32;              // keys per tile
    static constexpr int KVS = (UNION_END + 3) & ~3;     // 32 KB either way
    static constexpr int KPS = KVS + (M > 1 ? 2 * KT * 2 * D * (F8 ? 1 : 2) / 4 : 0);  // kpos (int) [2][KT]
    static constexpr int SRP = KPS + (M > 1 && !F8 ? 2 * KT : 0);      // rel_proj window [2][DREL][KT + MAXM]
    static constexpr int TILE_END = SRP + (M > 1 && !F8 ? 2 * DREL * (KT + MAXM) : 0);
    // dedicated regions
    static constexpr int GATE = (TILE_END + 3) & ~3;     // this block's output gates [ROWS][OD]
    static constexpr int SINK = GATE + ROWS * OD;        // [ROWS]
    static constexpr int NKV = (SINK + ROWS + 3) & ~3;   // new k/v bf16 [2][M][D] (as floats: M * D)
    static constexpr int RELP0 = NKV + M * D;            // rel_proj[:, 0..7] [16][8]
    static constexpr int NST = RELP0 + DREL * 8;         // advanced conv state [3][2][D]
    // M > 1 tensor-core path: query rows r = 3 token + head, padded to NRP (multiple of 8)
    static constexpr int NRP = M > 1 ? (ROWS + 7) / 8 * 8 : 0;
    static constexpr int QB = NST + 3 * 2 * D;           // q bf16 [NRP][D] (swizzled; as floats NRP D / 2)
    static constexpr int RELD = QB + NRP * D / 2;        // rel fp32 [NRP][16]
    static constexpr int PSTRIDE = KT + 8;               // fp16 per P row (80 B: conflict-free ldmatrix)
    static constexpr int PS = RELD + NRP * DREL;         // P as fp16 hi, lo [2][NRP][PSTRIDE]
    static constexpr int ITM = PS + NRP * PSTRIDE;       // per key m-tile row (max, sum) float2 [KT/16][NRP]
    static constexpr int END = ITM + 2 * (KT / 16) * NRP;
    static constexpr size_t BYTES = size_t(END) * 4;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return unsigned(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t (&r)[2]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

// D += A (16x16, row) * B (16x8, col), fp32 accumulators
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

struct Params {
    const float* proj;
    int R;
    long long cap;  // cache rows (full layers)
    int log_scaling;
    const float* q_scale;
    const float* r_scale;
    const float* rel_proj;
    const float* k_conv;
    const float* v_conv;
    float* conv_k;
    float* conv_v;
    void* k_cache;  // __nv_bfloat16, or E4M3 bytes (F8)
    void* v_cache;
    // SealKV store mirror (S3b): non-null sink/ring = write BF16 rows there too (device pointers,
    // flattened from DecodeArgs::seal at launch - the kernel cannot deref host memory).
    uint16_t *seal_sink_k, *seal_sink_v, *seal_ring_k, *seal_ring_v;
    // SealKV read arm (S3c-2): non-null k_blk = full-visit rows resolve from sink/ring/codes.
    const uint8_t *seal_k_blk, *seal_v_blk, *seal_aux;
    const float* seal_cptc;
    long long* kpos;
    const long long* pos;
    int* counter;
    float* part;
    __nv_bfloat16* out;
    int zero;  // 0 at run time, opaque to the compiler (fenced griddepcontrol.wait)
    // KV-head split: see DecodeArgs
    int head_begin, head_count, cache_heads, out_head0, out_stride;
};

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float hsum16(float x) {
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ float wsum(float x) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ void unpack8(const uint4 u, float f[8]) {
    f[0] = __uint_as_float(u.x << 16), f[1] = __uint_as_float(u.x & 0xffff0000u);
    f[2] = __uint_as_float(u.y << 16), f[3] = __uint_as_float(u.y & 0xffff0000u);
    f[4] = __uint_as_float(u.z << 16), f[5] = __uint_as_float(u.z & 0xffff0000u);
    f[6] = __uint_as_float(u.w << 16), f[7] = __uint_as_float(u.w & 0xffff0000u);
}

// E4M3 pair (low byte = lower dim) to floats, exact (cvt.f16x2.e4m3x2, then FP16 -> FP32)
__device__ __forceinline__ float2 e4m3x2_f2(uint32_t pair) {
    return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(pair), __NV_E4M3)));
}

// 8 E4M3 values (dims 8c..8c+7, byte 0 = lowest dim)
__device__ __forceinline__ void unpack8(const uint2 u, float f[8]) {
    float2 a = e4m3x2_f2(u.x & 0xffffu), b = e4m3x2_f2(u.x >> 16);
    f[0] = a.x, f[1] = a.y, f[2] = b.x, f[3] = b.y;
    a = e4m3x2_f2(u.y & 0xffffu), b = e4m3x2_f2(u.y >> 16);
    f[4] = a.x, f[5] = a.y, f[6] = b.x, f[7] = b.y;
}

// x rounded to E4M3: nearest even, saturated to +-448 (torch: x.clamp(-448, 448).to(float8_e4m3fn))
__device__ __forceinline__ float e4m3r(float x) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3), __NV_E4M3)));
}

// two floats holding E4M3 values to their bytes (a in the low byte)
__device__ __forceinline__ uint32_t pack_e4m3x2(float a, float b) {
    return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

// Loads of anything an earlier kernel writes (caches, kpos, pos) are coherent `asm volatile` with a memory
// clobber, so the compiler cannot hoist them above griddepcontrol.wait (programmatic dependent launch).
// Cached K/V rows are read once per step (the next read of a ring row is a full step, ~1.5 GB of streams,
// later): their L2 lines are filled evict-first (kernels/common/l2.cuh).
constexpr l2::Evict KV_L2 = l2::Evict::first;

__device__ __forceinline__ uint4 ld_kv(const void* ptr, std::uint64_t pol) {
    uint4 v;
    if constexpr (l2::hinted<KV_L2>)
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(ptr), "l"(pol)
                     : "memory");
    else
        asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(ptr)
                     : "memory");
    return v;
}

__device__ __forceinline__ uint2 ld_kv8(const void* ptr, std::uint64_t pol) {
    uint2 v;
    if constexpr (l2::hinted<KV_L2>)
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(ptr), "l"(pol)
                     : "memory");
    else
        asm volatile("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ long long ld_s64(const long long* ptr) {
    long long v;
    asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void cp16(float* dst, const float* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(unsigned(__cvta_generic_to_shared(dst))),
                 "l"(src)
                 : "memory");
}

__device__ __forceinline__ void cp4(float* dst, const float* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src)
                 : "memory");
}

// zero-filling variants: nothing is read when !ok (cp16z: cached K/V rows, KV_L2 lines)
__device__ __forceinline__ void cp16z(float* dst, const float* src, bool ok, std::uint64_t pol) {
    if constexpr (l2::hinted<KV_L2>)
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(
                         unsigned(__cvta_generic_to_shared(dst))),
                     "l"(src), "r"(ok ? 16 : 0), "l"(pol)
                     : "memory");
    else
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(unsigned(__cvta_generic_to_shared(dst))),
                     "l"(src), "r"(ok ? 16 : 0)
                     : "memory");
}

__device__ __forceinline__ void cp4z(float* dst, const float* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src),
                 "r"(ok ? 4 : 0)
                 : "memory");
}

__device__ __forceinline__ uint32_t pack2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// clip factor min(1, t / (sqrt(ss) + 1e-6)) without the IEEE sqrt / div slow-path branches (which
// serialise the six reductions of the q / rel prologue); differs from torch by a couple of FP32 ulp
__device__ __forceinline__ float clip_factor(float ss, float t) {
    const float norm = ss > 0.f ? ss * rsqrtf(ss) : 0.f;
    return fminf(1.f, __fdividef(t, norm + 1e-6f));
}

template <typename KV>  // 8 dims of a cache row: uint4 = BF16, uint2 = E4M3
struct Buf {
    KV k[U], v[U];
    int kp[U];    // key position, -1 = no key
    int dp[U];    // distance the rel_proj prefetch was made for
    float rp[U];  // rel_proj[c][dp] (0 if dp >= 1024)
};

// KS = 1: the shipped path — a CS-block cluster per KV head, cluster barrier, block `rank` combines the
// CS partials and writes output dims [D/CS * rank, ...). Bit-identical to the kernel before key-split.
// KS > 1 (FULL layers, CS = 8 only): kernel A of the two-kernel split (WS-T1) — launched on a FLAT grid
// (CS * KS, head_count) with no cluster attribute; blockIdx.x is the flat split index b (z = b / CS is
// implicit in the slot order, rank = b % CS is not needed: the barrier, combine and epilogue compile
// out). Keys are dealt round robin in tiles of 2 between all CS * KS blocks of the head, and each block
// writes its raw partial (o, max, sum) at flat slot g * (CS * KS) + b; attn_split_reduce_kernel reduces
// them with the sink and gate. Owner = b 0 keeps the conv-state and new-cache-row writes (full-cache
// rows p0 + m are never read by other blocks this call: they read [0, p0)).
template <int M, bool FULL, bool F8, int CS, int KS = 1>
__global__ void __launch_bounds__(MAXWARPS * 32, 2) attn_decode_kernel(const Params p) {
    static_assert(FULL || !F8, "FP8 caches are full-layer only");
    static_assert(KS == 1 || FULL, "key-split is full-layer only (sliding keeps the ring counter path)");
    static_assert(KS == 1 || CS == 8, "KS > 1 arms are instantiated for CS = 8 only");
    using CT = std::conditional_t<F8, __nv_fp8_storage_t, __nv_bfloat16>;  // cache element
    using KV = std::conditional_t<F8, uint2, uint4>;                        // 8 dims of a cache row
    constexpr int KW = 8, ROWS = GQA * M, OD = D / CS;  // KW: key-slice warps of the M = 1 path
    constexpr int CSK = CS * KS;  // split blocks per head: == CS at KS = 1 (flat index b at KS > 1)
    using L = Smem<M, F8, CS>;
    extern __shared__ __align__(16) float sm[];
    __nv_bfloat16(*s_nkv)[M][D] = reinterpret_cast<__nv_bfloat16(*)[M][D]>(sm + L::NKV);

    // blockIdx.y is this launch's KV head (g_local); g is its head in the model (proj / out indexing).
    // blockIdx.x is the cluster rank at KS = 1 and the flat split index b in [0, CS * KS) at KS > 1.
    const int g_local = blockIdx.y, g = p.head_begin + g_local, rank = blockIdx.x;
    const int CC = p.cache_heads * D;  // channels of a cache row / conv-state row on this device
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, half = lane >> 4, c = lane & 15;
    const int tok = warp / KW, kw = warp % KW;
    const bool owner = rank == 0;
    const int R = p.R;
    CT* const kc = static_cast<CT*>(p.k_cache);
    CT* const vc = static_cast<CT*>(p.v_cache);

    // ---- stage the inputs in shared memory with cp.async (one round trip, no registers held). Weights
    // first: they may be read before the previous kernel completes (programmatic dependent launch).
    for (int i = tid; i < GQA * D / 4; i += NT) cp16(sm + L::QS + 4 * i, p.q_scale + g * GQA * D + 4 * i);
    for (int i = tid; i < GQA * DREL / 4; i += NT) cp16(sm + L::RS + 4 * i, p.r_scale + g * GQA * DREL + 4 * i);
    if (owner) {
        for (int i = tid; i < 2 * D; i += NT) {  // sliding [kv][ch][4]; full [kv][lag][D]
            const int kv = i / D, q = i % D;
            const float* w = kv ? p.v_conv : p.k_conv;
            cp16(sm + L::W + 4 * i, FULL ? w + (q / (D / 4)) * CC + g_local * D + 4 * (q % (D / 4)) : w + (g_local * D + q) * 4);
        }
        for (int i = tid; i < DREL * 2; i += NT)  // rel_proj[:, 0..7]: the new keys' distances
            cp16(sm + L::RELP0 + 4 * i, p.rel_proj + (i / 2) * EXT + 4 * (i % 2));
    }
    const int p0 = int(ld_s64(p.pos));
    if (FULL && p0 + M > p.cap) return;  // out of cache capacity (uniform: no block reaches a barrier)
    const int L_old = FULL ? p0 : WIN;
    const int P = p0 + tok;
    // SealKV read arm (S3c-2): full rows resolve sink [0,kSink) | sealed [kSink, bnd) | ring [bnd, p0)
    const int seal_bnd = (FULL && p.seal_k_blk) ? sl::seal_boundary(p0) : 0;

    // ---- K/V streaming: two register buffers; the first two are issued now, K/V before the rel_proj
    // columns (whose addresses wait for `pos`). Keys go to the blocks in tiles of 2 STEP, round robin, so
    // the expensive relative-bias tail (distance < 1024) is spread over all CS * KS blocks.
    constexpr int STEP = KW * 2 * U, TILE = 2 * STEP, STRIDE = CSK * TILE;
    const int c0 = rank * TILE, old_end = L_old;
    const std::uint64_t kvpol = l2::policy<KV_L2>();
    auto load_kv = [&](Buf<KV>& b, const int base) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int j = base + (kw * U + u) * 2 + half;
            b.k[u] = b.v[u] = KV{};
            b.kp[u] = -1;
            if constexpr (!F8) {
                if (FULL && p.seal_k_blk) {  // SealKV read arm (S3c-2): region resolver. Runs for
                    // every lane (the decode's half-warp shuffles need uniform participation); a
                    // past-the-end key clamps to the last valid row and stays invalid through kp = -1.
                    const int jj = j < old_end ? j : old_end - 1;
                    const size_t off = (size_t(jj) * p.cache_heads + g_local) * D + c * 8;
                    if (jj >= seal_bnd) {  // ring: true-frame bf16 at slot (jj-kSink) mod kRing
                        const size_t roff = (size_t(sl::ring_slot(jj)) * p.cache_heads + g_local) * D + c * 8;
                        b.k[u] = ld_kv(reinterpret_cast<const uint16_t*>(p.seal_ring_k) + roff, kvpol);
                        b.v[u] = ld_kv(reinterpret_cast<const uint16_t*>(p.seal_ring_v) + roff, kvpol);
                    } else if (jj >= sl::kSink) {  // sealed: half-warp decode (lane c owns dims 8c..8c+7)
                        const int bi = sl::sealed_block(jj), t = (jj - sl::kSink) & (sl::kBlock - 1);
                        const size_t krec = (size_t(bi) * p.cache_heads + g_local) * sl::spec(4, 4).k_bytes;
                        const uint8_t *ok = p.seal_k_blk + krec, *ov = p.seal_v_blk + krec;
                        const uint8_t* rec = p.seal_aux + (size_t(bi) * p.cache_heads + g_local) * sl::kAuxBytes;
                        uint16_t kb[8], vb[8];
                        sl::seal_decode_row_halfwarp(ok + t * sl::code_bytes(4), c,
                                                     reinterpret_cast<const uint16_t*>(ok + sl::kBlock * sl::code_bytes(4))[t],
                                                     rec, 0u, p.seal_cptc, kb, half * 16u + c);
                        sl::seal_decode_row_halfwarp(ov + t * sl::code_bytes(4), c,
                                                     reinterpret_cast<const uint16_t*>(ov + sl::kBlock * sl::code_bytes(4))[t],
                                                     rec, 1u, p.seal_cptc, vb, half * 16u + c);
                        b.k[u] = make_uint4(unsigned(kb[0]) | (unsigned(kb[1]) << 16), unsigned(kb[2]) | (unsigned(kb[3]) << 16),
                                            unsigned(kb[4]) | (unsigned(kb[5]) << 16), unsigned(kb[6]) | (unsigned(kb[7]) << 16));
                        b.v[u] = make_uint4(unsigned(vb[0]) | (unsigned(vb[1]) << 16), unsigned(vb[2]) | (unsigned(vb[3]) << 16),
                                            unsigned(vb[4]) | (unsigned(vb[5]) << 16), unsigned(vb[6]) | (unsigned(vb[7]) << 16));
                    } else {  // sink: true-frame bf16 at the linear position
                        b.k[u] = ld_kv(reinterpret_cast<const uint16_t*>(p.seal_sink_k) + off, kvpol);
                        b.v[u] = ld_kv(reinterpret_cast<const uint16_t*>(p.seal_sink_v) + off, kvpol);
                    }
                    b.kp[u] = j < old_end ? jj : -1;
                } else if (j < old_end) {
                    const size_t off = (size_t(j) * p.cache_heads + g_local) * D + c * 8;
                    b.k[u] = ld_kv(kc + off, kvpol);
                    b.v[u] = ld_kv(vc + off, kvpol);
                    b.kp[u] = FULL ? j : int(ld_s64(p.kpos + j));
                }
            } else {
                if (j < old_end) {
                    const size_t off = (size_t(j) * p.cache_heads + g_local) * D + c * 8;
                    b.k[u] = ld_kv8(kc + off, kvpol);
                    b.v[u] = ld_kv8(vc + off, kvpol);
                    b.kp[u] = FULL ? j : int(ld_s64(p.kpos + j));
                }
            }
        }
    };
    auto load_rp = [&](Buf<KV>& b, const int base) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int j = base + (kw * U + u) * 2 + half;
            // distance if the ring is full and in order (exact for the linear cache)
            b.dp[u] = FULL ? P - j : tok + 1 + ((p0 - 1 - j) & (WIN - 1));
            b.rp[u] = j < old_end && b.dp[u] < EXT ? __ldg(p.rel_proj + c * EXT + b.dp[u]) : 0.f;
        }
    };
    auto load = [&](Buf<KV>& b, const int base) {
        load_kv(b, base);
        load_rp(b, base);
    };
    // ---- M > 1 key tiles: constants, layout and the cp.async issue of one tile (used by the M > 1 path)
    constexpr int KT = L::KT, NE = KT + M - 1, NRP = L::NRP, NTN = NRP / 8, KM = KT / 16;
    constexpr int PSTRIDE = L::PSTRIDE;
    __nv_bfloat16* kvs = reinterpret_cast<__nv_bfloat16*>(sm + L::KVS);
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(sm + L::QB);
    int* kps = reinterpret_cast<int*>(sm + L::KPS);
    float* srp = sm + L::SRP;
    __half* ps = reinterpret_cast<__half*>(sm + L::PS);
    const int gid = lane >> 2, t4 = lane & 3;
    // 16-bit offset of (key, k|v, 16-byte chunk) in stage st; chunks XOR-swizzled by key
    auto kv_off = [&](int st, int key, int kv, int ch) { return ((st * KT + key) * 2 + kv) * D + ((ch ^ (key & 7)) * 8); };
    // distance of key base + KT - 1 for token 0: the rel_proj window starts there
    auto dbase_of = [&](const int base) {
        return FULL ? p0 - (base + KT - 1) : 1 + ((p0 - 1 - (base + KT - 1)) & (WIN - 1));
    };
    auto issue = [&](const int st, const int base) {  // BF16 caches (the E4M3 path streams raw tiles below)
        for (int i = tid; i < KT * 2 * (D / 8); i += NT) {
            const int key = i / (2 * (D / 8)), kv = (i / (D / 8)) % 2, ch = i % (D / 8), j = base + key;
            const bool ok = j < L_old;
            cp16z(reinterpret_cast<float*>(kvs + kv_off(st, key, kv, ch)),
                  reinterpret_cast<const float*>((kv ? vc : kc) + (size_t(ok ? j : 0) * p.cache_heads + g_local) * D + ch * 8), ok,
                  kvpol);
        }
        if constexpr (!FULL) {
            for (int i = tid; i < KT; i += NT)  // low word of the int64 position
                cp4z(reinterpret_cast<float*>(kps + st * KT + i),
                     reinterpret_cast<const float*>(p.kpos + (base + i < L_old ? base + i : 0)), base + i < L_old);
        }
        const int dbase = dbase_of(base);
        if (dbase < EXT) {
            for (int i = tid; i < DREL * NE; i += NT) {
                const int c2 = i / NE, e = i % NE, d = dbase + e;
                const bool ok = d >= 0 && d < EXT;
                cp4z(srp + (st * DREL + c2) * (KT + MAXM) + e, p.rel_proj + c2 * EXT + (ok ? d : 0), ok);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // E4M3 caches, M > 1: tile t of this block (keys rank * KT + t * CS * KS * KT ..) is copied as raw
    // E4M3 rows into slot t % NRAW of the stage region: K rows with their 16-byte chunks XOR-swizzled by key (read
    // straight into mma fragments), then V rows (widened to fp16 in the staging region, which is dead once
    // q / rel and the owner's convs are done). Every call commits a group (empty past the end), so the
    // group count per tile is fixed.
    constexpr int NRAW = 2, RAWB = KT * 2 * D;  // E4M3 tiles in flight, bytes per tile
    static_assert(!F8 || M == 1 || (NRAW * RAWB <= 2 * KT * 2 * D && KT * D * 2 <= L::UNION_END * 4),
                  "E4M3 tiles and the widened V tile must fit the stage and staging regions");
    char* const raw = reinterpret_cast<char*>(sm + L::KVS);
    __half* const wv = reinterpret_cast<__half*>(sm);  // E4M3: the widened V tile [KT][D], chunks swizzled
    auto issue_raw = [&](const int t) {
        const int base = rank * KT + t * CSK * KT;
        if (base < L_old) {
            for (int i = tid; i < KT * 2 * (D / 16); i += NT) {
                const int key = i / (2 * (D / 16)), kv = (i / (D / 16)) % 2, ch = i % (D / 16), j = base + key;
                const bool ok = j < L_old;
                char* dst = raw + (t % NRAW) * RAWB + kv * KT * D + key * D + (kv ? ch : ch ^ (key & 7)) * 16;
                cp16z(reinterpret_cast<float*>(dst),
                      reinterpret_cast<const float*>((kv ? vc : kc) + (size_t(ok ? j : 0) * p.cache_heads + g_local) * D + ch * 16), ok,
                      kvpol);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // M = 1: the cached keys' K/V and kpos are issued before the wait. pos, kpos and the cache rows below
    // p0 were written two or more kernels back (see PDL above), and the staged inputs then come in one
    // round trip that is not queued behind the K/V burst (issued after the wait, ahead of the staged
    // inputs, the burst delays them by ~2 us; behind them it costs a round trip).
    Buf<KV> A, B;
    if constexpr (M == 1) {
        if (c0 < old_end) load_kv(A, c0);
        if (c0 + STEP < old_end) load_kv(B, c0 + STEP);
        if (c0 < old_end) load_rp(A, c0);
        if (c0 + STEP < old_end) load_rp(B, c0 + STEP);
    }
    // a loop ptxas cannot see through: it would sink the loads above below a plain wait
#pragma unroll 1
    for (int i = 0; i <= p.zero; ++i) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = tid; i < M * GQA * D / 4; i += NT)       // q rows of heads 3g..3g+2 are contiguous
        cp16(sm + L::Q + 4 * i, p.proj + size_t(i / (GQA * D / 4)) * R + g * GQA * D + 4 * (i % (GQA * D / 4)));
    for (int i = tid; i < M * GQA * DREL / 4; i += NT)
        cp16(sm + L::REL + 4 * i,
             p.proj + size_t(i / (GQA * DREL / 4)) * R + OFF_REL + g * GQA * DREL + 4 * (i % (GQA * DREL / 4)));
    // the epilogue's gate slice and sink rows: KS = 1 only (at KS > 1 kernel B reads them from proj)
    if constexpr (KS == 1) {
        for (int i = tid; i < ROWS * OD / 4; i += NT) {
            const int row = i / (OD / 4), part = i % (OD / 4);
            cp16(sm + L::GATE + 4 * i,
                 p.proj + size_t(row / GQA) * R + OFF_GATE + (g * GQA + row % GQA) * D + rank * OD + 4 * part);
        }
        for (int i = tid; i < ROWS; i += NT) cp4(sm + L::SINK + i, p.proj + size_t(i / GQA) * R + OFF_SINK + g * GQA + i % GQA);
    }
    if (owner) {
        for (int i = tid; i < 3 * 2 * D / 4; i += NT) {  // [j][kv][D]
            const int j = i / (2 * D / 4), kv = (i / (D / 4)) % 2, q = i % (D / 4);
            cp16(sm + L::ST + 4 * i, (kv ? p.conv_v : p.conv_k) + j * CC + g_local * D + 4 * q);
        }
        for (int i = tid; i < M * 2 * D / 4; i += NT) {  // [m][kv][D]
            const int m = i / (2 * D / 4), kv = (i / (D / 4)) % 2, q = i % (D / 4);
            cp16(sm + L::X + 4 * i, p.proj + size_t(m) * R + (kv ? OFF_V : OFF_K) + g * D + 4 * q);
        }
        if constexpr (FULL) {
            for (int i = tid; i < M * 2; i += NT)
                cp16(sm + L::DYN + 4 * i, p.proj + size_t(i / 2) * R + (i % 2 ? OFF_VDYN : OFF_KDYN) + g * 4);
        }
    }

    if constexpr (M > 1 && F8) {  // staged inputs as the oldest group, then the first NRAW tiles behind them
        asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll 1
        for (int t = 0; t < NRAW; ++t) issue_raw(t);
        asm volatile("cp.async.wait_group %0;" ::"n"(NRAW) : "memory");
        __syncthreads();
    } else {
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        if constexpr (M > 1) {
            if (rank * KT < L_old && !(p.seal_k_blk && FULL)) issue(0, rank * KT);  // in flight during
            // q / rel and the owner's work (the seal arm loads synchronously in its own loop, S3c-2)
        }
    }
    // dependents (proj_conv) may launch now: their weight stream queues behind this block's K/V requests
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    // ---- q and rel post-processing, once per block. q: one warp per row (lane = 4 dims); rel: one
    // half-warp per row. Fixed trip counts and clamped rows (no branches), so the reductions of a warp's
    // rows overlap. Results: scaled q (fp32, M = 1) or exact bf16 q (M > 1), bf16-valued rel.
    auto tau_of = [&](int t) {
        return p.log_scaling ? 1.f + 0.1f * logf(fmaxf(float(p0 + t + 1) * (1.f / 8192.f), 1.f)) : 1.f;
    };
    if constexpr (M == 1) {  // 6 items, one per warp
        if (warp < 2 * GQA) {
            const int i = warp % GQA;
            const float tau = tau_of(0);
            if (warp < GQA) {
                float4* qa = reinterpret_cast<float4*>(sm + L::Q + i * D) + lane;
                const float4 a = *qa, s = reinterpret_cast<const float4*>(sm + L::QS + i * D)[lane];
                float x[4] = {a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w};
                const float f = clip_factor(wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]), CLIP_QK);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    x[e] = bf16r(x[e] * f);
                    if (p.log_scaling) x[e] = bf16r(x[e] * tau);
                }
                *qa = make_float4(x[0] * QSCALE, x[1] * QSCALE, x[2] * QSCALE, x[3] * QSCALE);
            } else {
                float* ra = sm + L::REL + i * DREL + c;
                const float r = *ra * sm[L::RS + i * DREL + c];
                float y = bf16r(r * clip_factor(hsum16(r * r), CLIP_REL));
                if (p.log_scaling) y = bf16r(y * tau);
                __syncwarp();
                if (half == 0) *ra = y;
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < (ROWS + 7) / 8; ++k) {
            const int rq = warp + 8 * k, row = min(rq, ROWS - 1), i = row % GQA;
            const float tau = tau_of(row / GQA);
            const float4 a = reinterpret_cast<const float4*>(sm + L::Q + row * D)[lane];
            const float4 s = reinterpret_cast<const float4*>(sm + L::QS + i * D)[lane];
            float x[4] = {a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w};
            const float f = clip_factor(wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]), CLIP_QK);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                x[e] = bf16r(x[e] * f);
                if (p.log_scaling) x[e] = bf16r(x[e] * tau);
            }
            if (rq < ROWS) {  // exact bf16 q for the tensor cores (scale applied to the scores)
                __nv_bfloat16* qb = reinterpret_cast<__nv_bfloat16*>(sm + L::QB);
                reinterpret_cast<uint2*>(qb + row * D + (((lane >> 1) ^ (row & 7)) * 8) + (lane & 1) * 4)[0] =
                    make_uint2(pack2(x[0], x[1]), pack2(x[2], x[3]));
            }
        }
#pragma unroll
        for (int k = 0; k < (ROWS + 15) / 16; ++k) {
            const int rr = warp * 2 + half + 16 * k, row = min(rr, ROWS - 1), i = row % GQA;
            const float r = sm[L::REL + row * DREL + c] * sm[L::RS + i * DREL + c];
            float y = bf16r(r * clip_factor(hsum16(r * r), CLIP_REL));
            if (p.log_scaling) y = bf16r(y * tau_of(row / GQA));
            if (rr < ROWS) sm[L::RELD + row * DREL + c] = y;
        }
    }
    if constexpr (M > 1) {  // padding rows: zero q and rel
        for (int i = tid; i < (L::NRP - ROWS) * D / 2; i += NT) sm[L::QB + ROWS * D / 2 + i] = 0.f;
        for (int i = tid; i < (L::NRP - ROWS) * DREL; i += NT) sm[L::RELD + ROWS * DREL + i] = 0.f;
    }
    __syncthreads();
    float qv[GQA][8], relv[GQA];
    if constexpr (M == 1) {
#pragma unroll
        for (int i = 0; i < GQA; ++i) {
            const float4* qa = reinterpret_cast<const float4*>(sm + L::Q + (tok * GQA + i) * D + c * 8);
            const float4 a0 = qa[0], a1 = qa[1];
            qv[i][0] = a0.x, qv[i][1] = a0.y, qv[i][2] = a0.z, qv[i][3] = a0.w;
            qv[i][4] = a1.x, qv[i][5] = a1.y, qv[i][6] = a1.z, qv[i][7] = a1.w;
            relv[i] = sm[L::REL + (tok * GQA + i) * DREL + c];
        }
    }

    // ---- owner: new keys / values of this KV head
    if (owner) {
        float* nkf = sm + L::NKF;  // [2][M][D]
        for (int idx = tid; idx < 2 * D; idx += NT) {
            const int kv = idx / D, ch = idx % D;
            float e[3 + M];  // [state, x_0..x_{M-1}]
#pragma unroll
            for (int j = 0; j < 3; ++j) e[j] = sm[L::ST + (j * 2 + kv) * D + ch];
#pragma unroll
            for (int m = 0; m < M; ++m) e[3 + m] = sm[L::X + (m * 2 + kv) * D + ch];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float y;
                if constexpr (FULL) {  // dynamic conv, weights by lag (0 = current), / sqrt(9)
                    float o = 0.f;
#pragma unroll
                    for (int lag = 0; lag < 4; ++lag) {
                        const float w = __fadd_rn(sm[L::W + (kv * 4 + lag) * D + ch], sm[L::DYN + (m * 2 + kv) * 4 + lag]);
                        o = __fadd_rn(o, __fmul_rn(w, e[m + 3 - lag]));
                    }
                    y = __fmul_rn(__fadd_rn(o, e[m + 3]), INV_3);
                } else {  // static conv, conv1d order (tap 3 = current), / sqrt(5)
                    const float* w = sm + L::W + (kv * D + ch) * 4;
                    float o = __fmul_rn(w[0], e[m]);
#pragma unroll
                    for (int j = 1; j < 4; ++j) o = __fadd_rn(o, __fmul_rn(w[j], e[m + j]));
                    y = __fmul_rn(__fadd_rn(o, e[m + 3]), INV_SQRT5);
                }
                nkf[(kv * M + m) * D + ch] = bf16r(y);
            }
#pragma unroll
            for (int i = 0; i < 3; ++i) sm[L::NST + (i * 2 + kv) * D + ch] = e[M + i];
        }
        __syncthreads();
        for (int pr = warp; pr < 2 * M; pr += NT / 32) {
            const int kv = pr / M, m = pr % M;
            const float4 x = reinterpret_cast<const float4*>(nkf + pr * D)[lane];
            const float ss = wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
            const float f = kv == 0 ? clip_factor(ss, CLIP_QK) : rsqrtf(ss / float(D) + 1e-6f);
            float y[4] = {x.x * f, x.y * f, x.z * f, x.w * f};
            if constexpr (F8) {  // the values the cache will hold: BF16, then E4M3 (exact in BF16)
#pragma unroll
                for (int e = 0; e < 4; ++e) y[e] = e4m3r(bf16r(y[e]));
            }
            const uint2 v = make_uint2(pack2(y[0], y[1]), pack2(y[2], y[3]));
            reinterpret_cast<uint2*>(&s_nkv[kv][m][0])[lane] = v;
        }
        if (p.seal_sink_k) {  // SealKV store mirror (P-20261207-05 S3b, RAW-RING since S3c-1): the
                              // BF16 values from nkf (before the e4m3 round) as plain true-frame
                              // rows - sink by position, ring by slot; rotation is codec-internal.
          for (int pr = warp; pr < 2 * M; pr += NT / 32) {
            const int kv = pr / M, m = pr % M, row = p0 + m;
            uint16_t bits[4];
#pragma unroll
            for (int e = 0; e < 4; ++e)
              bits[e] = __bfloat16_as_ushort(__float2bfloat16_rn(nkf[pr * D + 4 * lane + e]));
            const bool ring_area = row >= sl::kSink;
            uint16_t* base = ring_area ? (kv ? p.seal_ring_v : p.seal_ring_k) : (kv ? p.seal_sink_v : p.seal_sink_k);
            const int slot = ring_area ? sl::ring_slot(row) : row;
            reinterpret_cast<uint2*>(base + (size_t(slot) * p.cache_heads + g_local) * D)[lane] =
                make_uint2(unsigned(bits[0]) | (unsigned(bits[1]) << 16), unsigned(bits[2]) | (unsigned(bits[3]) << 16));
          }
        }
        __syncthreads();
    }

    // ---- attention over this block's keys
    float mrun[GQA], lrun[GQA], acc[GQA][8];
#pragma unroll
    for (int i = 0; i < GQA; ++i) {
        mrun[i] = NEG_INIT, lrun[i] = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[i][e] = 0.f;
    }
    auto compute = [&](const auto& b, const bool is_new) {  // Buf<uint4> (BF16) or Buf<uint2> (E4M3)
        float s[U][GQA];
        bool valid[U], need[U];
        int dist[U];
        bool any_need = false;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int kp = b.kp[u], d = P - kp;
            // kp = -1 marks a missing key; old entries need kp < p0 (and the window on sliding layers)
            const bool ok = kp >= 0 && d >= 0 && (is_new || (kp < p0 && (FULL || d < WIN)));
            valid[u] = ok;
            need[u] = ok && d < EXT;
            dist[u] = d;
            any_need |= need[u];
            float kf[8];
            unpack8(b.k[u], kf);
#pragma unroll
            for (int i = 0; i < GQA; ++i) {
                float t = 0.f;
#pragma unroll
                for (int e = 0; e < 8; ++e) t = fmaf(qv[i][e], kf[e], t);
                s[u][i] = hsum16(t);
            }
        }
        if (__any_sync(0xffffffffu, any_need)) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                float rp = b.rp[u];
                if (need[u] && dist[u] != b.dp[u])
                    rp = is_new ? sm[L::RELP0 + c * 8 + dist[u]] : __ldg(p.rel_proj + c * EXT + dist[u]);
#pragma unroll
                for (int i = 0; i < GQA; ++i) {
                    const float bias = hsum16(relv[i] * rp);
                    if (need[u]) s[u][i] = fmaf(bf16r(bias), LOG2E, s[u][i]);  // one rounding (as M > 1)
                }
            }
        }
#pragma unroll
        for (int i = 0; i < GQA; ++i) {
            float mx = mrun[i];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (!valid[u]) s[u][i] = -INFINITY;
                mx = fmaxf(mx, s[u][i]);
            }
            const float sc = exp2f(mrun[i] - mx);
            mrun[i] = mx;
            lrun[i] *= sc;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][e] *= sc;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float vf[8];
            // a masked key's value may be anything (an unused cache slot): keep NaN/Inf out of 0 * v
            using V = std::decay_t<decltype(b.v[0])>;
            unpack8(valid[u] ? b.v[u] : V{}, vf);
#pragma unroll
            for (int i = 0; i < GQA; ++i) {
                const float pu = exp2f(s[u][i] - mrun[i]);
                lrun[i] += pu;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[i][e] = fmaf(pu, vf[e], acc[i][e]);
            }
        }
    };

    if constexpr (M == 1) {
        if (owner) {  // the call's own key first, from shared memory, while the K/V stream is in flight
            Buf<uint4> N;  // BF16 (holding E4M3 values when F8)
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int m2 = (kw * U + u) * 2 + half;
                N.k[u] = N.v[u] = make_uint4(0u, 0u, 0u, 0u);
                N.kp[u] = -1, N.dp[u] = -1, N.rp[u] = 0.f;
                if (m2 < M) {
                    N.k[u] = *reinterpret_cast<const uint4*>(&s_nkv[0][m2][c * 8]);
                    N.v[u] = *reinterpret_cast<const uint4*>(&s_nkv[1][m2][c * 8]);
                    N.kp[u] = p0 + m2;
                }
            }
            compute(N, true);
        }
        for (int base = c0; base < old_end; base += STRIDE) {
            compute(A, false);
            if (base + STRIDE < old_end) load(A, base + STRIDE);
            if (base + STEP < old_end) {
                compute(B, false);
                if (base + STRIDE + STEP < old_end) load(B, base + STRIDE + STEP);
            }
        }

        // ---- block partial: merge the two half-warps, then the 8 warps
#pragma unroll
        for (int i = 0; i < GQA; ++i) {
            const float mo = __shfl_xor_sync(0xffffffffu, mrun[i], 16);
            const float lo = __shfl_xor_sync(0xffffffffu, lrun[i], 16);
            const float mx = fmaxf(mrun[i], mo);
            const float f1 = exp2f(mrun[i] - mx), f2 = exp2f(mo - mx);
            lrun[i] = lrun[i] * f1 + lo * f2;
#pragma unroll
            for (int e = 0; e < 8; ++e)
                acc[i][e] = acc[i][e] * f1 + __shfl_xor_sync(0xffffffffu, acc[i][e], 16) * f2;
            mrun[i] = mx;
        }
        float* red_o = sm + L::RED_O;
        float* red_ml = sm + L::RED_ML;
        __syncthreads();  // the staged inputs (aliased by red_*) are consumed
        if (half == 0) {
#pragma unroll
            for (int i = 0; i < GQA; ++i) {
                float4* dst = reinterpret_cast<float4*>(red_o + (warp * GQA + i) * D + c * 8);
                dst[0] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                dst[1] = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
                if (c == 0) red_ml[(warp * GQA + i) * 2] = mrun[i], red_ml[(warp * GQA + i) * 2 + 1] = lrun[i];
            }
        }
        __syncthreads();
        // this block's partial (unnormalised o, then max and sum per row) to the workspace (L2)
        float* part = p.part + size_t(g * CSK + rank) * ROWS * PSTR;
        for (int idx = tid; idx < ROWS * (D / 4); idx += NT) {
            const int row = idx / (D / 4), d4 = idx % (D / 4);
            float mx = NEG_INIT;
#pragma unroll
            for (int k = 0; k < KW; ++k) mx = fmaxf(mx, red_ml[(k * GQA + row) * 2]);
            float l = 0.f;
            float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int k = 0; k < KW; ++k) {
                const int w = k * GQA + row;
                const float f = exp2f(red_ml[w * 2] - mx);
                l += red_ml[w * 2 + 1] * f;
                const float4 a = reinterpret_cast<const float4*>(red_o + w * D)[d4];
                o.x += a.x * f, o.y += a.y * f, o.z += a.z * f, o.w += a.w * f;
            }
            __stcg(reinterpret_cast<float4*>(part + row * PSTR) + d4, o);
            if (d4 == 0) __stcg(reinterpret_cast<float2*>(part + row * PSTR + D), make_float2(mx, l));
        }
    } else {
        // ---- M > 1 on tensor cores. Rows r = 3 token + head (NRP padded), tiles of KT keys loaded once
        // per block with cp.async (double-buffered, round robin over the cluster, with kpos and the
        // rel_proj window of the distances a full in-order ring / the linear cache implies).
        //   S^T (keys x rows) = K Q^T: mma m16n8k16 bf16 (exact bf16 q and k, fp32 sums), items (16 keys,
        //   8 rows) over the warps; mask, relative bias and the tile row max (shared memory).
        //   P = exp2(S - m) as two fp16 terms hi + lo (P - hi), so P V carries ~22 bits of P; V converted
        //   to fp16 in place (exact for these values: |v| <= sqrt(128), tiny ones lose < 3e-8).
        //   O^T (dims x rows) += V^T P^T: mma m16n8k16 fp16, warp w owns dims 16w..16w+15 of every row.
        // bf16 / e4m3 values -> fp16; anything not finite and in range (only possible in masked, unused slots) -> 0
        auto half2_of = [](float a, float b) {
            a = fabsf(a) <= 65504.f ? a : 0.f;
            b = fabsf(b) <= 65504.f ? b : 0.f;
            const __half2 h = __floats2half2_rn(a, b);
            return *reinterpret_cast<const uint32_t*>(&h);
        };
        auto to_half = [&](uint32_t w) { return half2_of(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)); };
        // V rows of stage st to fp16: each thread converts the chunks it copied (its cp.async are done)
        auto convert_v = [&](const int st) {
            for (int i = tid; i < KT * 2 * (D / 8); i += NT) {
                const int key = i / (2 * (D / 8)), kv = (i / (D / 8)) % 2, ch = i % (D / 8);
                if (kv) {
                    uint4* q = reinterpret_cast<uint4*>(kvs + kv_off(st, key, 1, ch));
                    const uint4 u = *q;
                    *q = make_uint4(to_half(u.x), to_half(u.y), to_half(u.z), to_half(u.w));
                }
            }
        };
        // 16-bit offset of 16-byte chunk ch8 of row `key` in a [rows][D] tile, chunks XOR-swizzled by key
        auto roff = [](int key, int ch8) { return key * D + ((ch8 ^ (key & 7)) * 8); };
        // F8: the V rows of raw slot `slot` to fp16 in wv (exact for E4M3 values)
        auto expand_v = [&](const int slot) {
            constexpr int NCH = KT * (D / 16) / NT;  // 16-byte E4M3 chunks per thread
            static_assert(NCH * NT == KT * (D / 16), "chunks must divide over the block");
#pragma unroll
            for (int n = 0; n < NCH; ++n) {
                const int i = tid + n * NT, key = i / (D / 16), ch = i % (D / 16);
                const uint4 r = *reinterpret_cast<const uint4*>(raw + slot * RAWB + KT * D + key * D + ch * 16);
                const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
                for (int h = 0; h < 2; ++h) {  // dims 16 ch + 8 h .. + 7
                    uint32_t o[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 f = e4m3x2_f2((w[2 * h + e / 2] >> (16 * (e % 2))) & 0xffffu);
                        o[e] = half2_of(f.x, f.y);
                    }
                    *reinterpret_cast<uint4*>(wv + roff(key, 2 * ch + h)) = make_uint4(o[0], o[1], o[2], o[3]);
                }
            }
        };

        // SealKV tile fill (S3c-2): synchronous row resolver into the swizzled bf16 stage. K rows
        // bf16, V rows widened to fp16 HERE (the chunk/thread mapping differs from cp.async, so
        // convert_v must not run on this stage); rel_proj window staged with the same rule.
        auto issue_seal = [&](const int st, const int base) {
            for (int r = warp; r < 2 * KT; r += NT / 32) {
                const int key = r % KT, kv = r / KT, j = base + key;
                uint16_t bits[4];
                if (j >= L_old) {
                    bits[0] = bits[1] = bits[2] = bits[3] = 0u;
                } else if (j >= seal_bnd) {
                    const uint2 raw = *reinterpret_cast<const uint2*>(
                        (kv ? p.seal_ring_v : p.seal_ring_k) +
                        (size_t(sl::ring_slot(j)) * p.cache_heads + g_local) * D + 4 * lane);
                    bits[0] = uint16_t(raw.x & 0xFFFFu);
                    bits[1] = uint16_t(raw.x >> 16);
                    bits[2] = uint16_t(raw.y & 0xFFFFu);
                    bits[3] = uint16_t(raw.y >> 16);
                } else if (j >= sl::kSink) {
                    const int bi = sl::sealed_block(j), t = (j - sl::kSink) & (sl::kBlock - 1);
                    const size_t krec = (size_t(bi) * p.cache_heads + g_local) * sl::spec(4, 4).k_bytes;
                    const uint8_t* ob = (kv ? p.seal_v_blk : p.seal_k_blk) + krec;
                    sl::seal_decode_row_warp(ob + t * sl::code_bytes(4), lane,
                                             reinterpret_cast<const uint16_t*>(ob + sl::kBlock * sl::code_bytes(4))[t],
                                             p.seal_aux + (size_t(bi) * p.cache_heads + g_local) * sl::kAuxBytes,
                                             unsigned(kv), p.seal_cptc, bits);
                } else {
                    const uint2 raw = *reinterpret_cast<const uint2*>(
                        (kv ? p.seal_sink_v : p.seal_sink_k) + (size_t(j) * p.cache_heads + g_local) * D + 4 * lane);
                    bits[0] = uint16_t(raw.x & 0xFFFFu);
                    bits[1] = uint16_t(raw.x >> 16);
                    bits[2] = uint16_t(raw.y & 0xFFFFu);
                    bits[3] = uint16_t(raw.y >> 16);
                }
                const unsigned hi = unsigned(bits[0]) | (unsigned(bits[1]) << 16), lo = unsigned(bits[2]) | (unsigned(bits[3]) << 16);
                if (kv == 0)
                    *reinterpret_cast<uint2*>(kvs + kv_off(st, key, 0, lane >> 1) + (lane & 1) * 4) = make_uint2(hi, lo);
                else {  // fp16 rows (exact widening of the bf16 values, as convert_v does)
                    const float f[4] = {__bfloat162float(__ushort_as_bfloat16(bits[0])), __bfloat162float(__ushort_as_bfloat16(bits[1])),
                                        __bfloat162float(__ushort_as_bfloat16(bits[2])), __bfloat162float(__ushort_as_bfloat16(bits[3]))};
                    *reinterpret_cast<uint2*>(kvs + kv_off(st, key, 1, lane >> 1) + (lane & 1) * 4) =
                        make_uint2(half2_of(f[0], f[1]), half2_of(f[2], f[3]));
                }
            }
            const int dbase = dbase_of(base);
            if (dbase < EXT) {
                for (int i = tid; i < DREL * NE; i += NT) {
                    const int c2 = i / NE, e = i % NE, d = dbase + e;
                    const bool ok = d >= 0 && d < EXT;
                    srp[(st * DREL + c2) * (KT + MAXM) + e] = ok ? __ldg(p.rel_proj + c2 * EXT + d) : 0.f;
                }
            }
        };

        // this thread's output rows n*8 + 2 t4 (+1), dims 16 warp + gid (+8): accumulators and softmax state
        // (every warp tracks the same row statistics, so no shared running max is needed)
        float oacc[NTN][4], mrow[NTN][2], lrow[NTN][2];
#pragma unroll
        for (int n = 0; n < NTN; ++n) {
#pragma unroll
            for (int v = 0; v < 4; ++v) oacc[n][v] = 0.f;
            mrow[n][0] = mrow[n][1] = NEG_INIT, lrow[n][0] = lrow[n][1] = 0.f;
        }
        float2* itm = reinterpret_cast<float2*>(sm + L::ITM);  // per (key m-tile, row): item max, item sum

        // One tile: [S items (16 keys x 8 rows) over the warps, item max, P relative to it, item sums] |
        // barrier, mid() | [P V, rescaled per item]. The caller's barrier before the next tile protects P,
        // itm and the tile. K comes from kaddr(key, chunk) (16-bit rows, ldmatrix) or, kraw, straight from a
        // raw E4M3 tile (4 bytes per row and k-step, widened in registers; the k order inside an mma is
        // permuted, and q is read with the same permutation); V from vaddr(key, chunk) (fp16 rows).
        auto consume = [&](auto kaddr, auto vaddr, auto kraw_t, const char* kraw, const int st, const int base,
                           const bool is_new, auto&& mid) {
            constexpr bool KRAW = decltype(kraw_t)::value;
            const int nk = is_new ? 1 : KM;  // key m-tiles in use (the call's own keys fit in one)
            // items (key m-tile km, 8-row tile nn): warp w takes km = w % nk and the row tiles nn = w / nk +
            // j NW / nk, loading and widening each K fragment once for all of them
            constexpr int NW = NT / 32, NPW = (NTN + NW / KM - 1) / (NW / KM);
            const int km = warp % nk, nn0 = warp / nk, nstep = NW / nk;
            float a4[NPW][4];
#pragma unroll
            for (int j = 0; j < NPW; ++j) a4[j][0] = a4[j][1] = a4[j][2] = a4[j][3] = 0.f;
            if (nn0 < NTN) {
#pragma unroll
                for (int ks = 0; ks < D / 16; ++ks) {
                    uint32_t af[4];
                    if constexpr (KRAW) {  // a0/a2: dims 4 t4 .. + 3 of key gid; a1/a3: key gid + 8
                        const int key = km * 16 + gid;
                        const char* kr = kraw + key * D + ((ks ^ (key & 7)) * 16) + 4 * t4;
                        const uint32_t u0 = *reinterpret_cast<const uint32_t*>(kr);
                        const uint32_t u1 = *reinterpret_cast<const uint32_t*>(kr + 8 * D);
                        const float2 f0 = e4m3x2_f2(u0 & 0xffffu), f1 = e4m3x2_f2(u1 & 0xffffu);
                        const float2 f2 = e4m3x2_f2(u0 >> 16), f3 = e4m3x2_f2(u1 >> 16);
                        af[0] = pack2(f0.x, f0.y), af[1] = pack2(f1.x, f1.y);
                        af[2] = pack2(f2.x, f2.y), af[3] = pack2(f3.x, f3.y);
                    } else {
                        const int q = lane >> 3, key = km * 16 + (q & 1) * 8 + (lane & 7);
                        ldsm_x4(smem_u32(kaddr(key, ks * 2 + (q >> 1))), af);
                    }
#pragma unroll
                    for (int j = 0; j < NPW; ++j) {
                        const int nn = nn0 + j * nstep;
                        if (nn < NTN) {
                            uint32_t bfr[2];
                            if constexpr (KRAW) {  // the same k permutation as af
                                const int row = nn * 8 + gid, ch = 2 * ks + (t4 >> 1);
                                const uint2 q2 =
                                    *reinterpret_cast<const uint2*>(qb + row * D + ((ch ^ (row & 7)) * 8) + (t4 & 1) * 4);
                                bfr[0] = q2.x, bfr[1] = q2.y;
                            } else {
                                const int row = nn * 8 + (lane & 7), ch = ks * 2 + ((lane >> 3) & 1);
                                ldsm_x2(smem_u32(qb + row * D + ((ch ^ (row & 7)) * 8)), bfr);
                            }
                            mma_bf16(a4[j], af, bfr);
                        }
                    }
                }
            }
#pragma unroll
            for (int jt = 0; jt < NPW; ++jt) {
                const int nn = nn0 + jt * nstep, r0 = nn * 8 + 2 * t4;
                if (nn >= NTN) break;
                const int dbase = dbase_of(base);
                const bool staged = !F8 && !is_new && dbase < EXT;  // E4M3 tiles stage no rel_proj window
                float sv[4];
#pragma unroll
                for (int v = 0; v < 4; ++v) {  // (key gid | gid + 8, row 2 t4 | 2 t4 + 1)
                    const int key = km * 16 + gid + (v >> 1) * 8, row = r0 + (v & 1), t = row / GQA, j = base + key;
                    const int kp = is_new ? (key < M ? p0 + key : -1) : (j < L_old ? (FULL ? j : kps[st * KT + key]) : -1);
                    const int d = p0 + t - kp;
                    const bool ok = row < ROWS && kp >= 0 && d >= 0 && (is_new || (kp < p0 && (FULL || d < WIN)));
                    float s = a4[jt][v] * QSCALE;
                    if (ok && d < EXT) {  // bias bf16(rel[row] . rel_proj[:, d])
                        const float* rl = sm + L::RELD + row * DREL;
                        const int e = d - dbase;
                        float b = 0.f;
                        if (is_new) {
#pragma unroll
                            for (int k = 0; k < DREL; ++k) b = fmaf(rl[k], sm[L::RELP0 + k * 8 + d], b);
                        } else if (staged && e >= 0 && e < NE) {
#pragma unroll
                            for (int k = 0; k < DREL; ++k) b = fmaf(rl[k], srp[(st * DREL + k) * (KT + MAXM) + e], b);
                        } else {  // ring wrap point / out-of-order ring / E4M3 tile: read the column
#pragma unroll
                            for (int k = 0; k < DREL; ++k) b = fmaf(rl[k], __ldg(p.rel_proj + k * EXT + d), b);
                        }
                        s = fmaf(bf16r(b), LOG2E, s);  // one rounding at every M (as M = 1)
                    }
                    sv[v] = ok ? s : -INFINITY;
                }
                float mx0 = fmaxf(sv[0], sv[2]), mx1 = fmaxf(sv[1], sv[3]);
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
                }
                mx0 = fmaxf(mx0, NEG_INIT), mx1 = fmaxf(mx1, NEG_INIT);  // fully masked item: P = 0, not NaN
                float s0 = 0.f, s1 = 0.f;
#pragma unroll
                for (int v = 0; v < 4; ++v) {  // P as fp16 hi + lo
                    const int key = km * 16 + gid + (v >> 1) * 8, row = r0 + (v & 1);
                    const float pf = exp2f(sv[v] - ((v & 1) ? mx1 : mx0));
                    const __half h = __float2half_rn(pf);
                    ps[row * PSTRIDE + key] = h;
                    ps[(NRP + row) * PSTRIDE + key] = __float2half_rn(pf - __half2float(h));
                    ((v & 1) ? s1 : s0) += pf;
                }
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
                }
                if (gid == 0) itm[km * NRP + r0] = make_float2(mx0, s0), itm[km * NRP + r0 + 1] = make_float2(mx1, s1);
            }
            __syncthreads();
            mid();
            float f[KM][NTN][2];  // per item weight exp2(item max - new max) of each of this thread's rows
#pragma unroll
            for (int n = 0; n < NTN; ++n) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = n * 8 + 2 * t4 + h;
                    float2 it[KM];
                    float mn = mrow[n][h];
#pragma unroll
                    for (int k = 0; k < KM; ++k) {
                        it[k] = k < nk ? itm[k * NRP + r] : make_float2(NEG_INIT, 0.f);
                        mn = fmaxf(mn, it[k].x);
                    }
                    const float sc = exp2f(mrow[n][h] - mn);
                    float l = lrow[n][h] * sc;
#pragma unroll
                    for (int k = 0; k < KM; ++k) {
                        f[k][n][h] = exp2f(it[k].x - mn);
                        l += it[k].y * f[k][n][h];
                    }
                    oacc[n][h] *= sc, oacc[n][h + 2] *= sc;
                    mrow[n][h] = mn, lrow[n][h] = l;
                }
            }
#pragma unroll
            for (int ks = 0; ks < KM; ++ks) {
                if (ks >= nk) break;
                uint32_t af[4];
                {
                    const int q = lane >> 3, key = ks * 16 + (q >> 1) * 8 + (lane & 7);
                    ldsm_x4_t(smem_u32(vaddr(key, warp * 2 + (q & 1))), af);
                }
#pragma unroll
                for (int n = 0; n < NTN; ++n) {
                    uint32_t bfr[2];
                    float t[4] = {0.f, 0.f, 0.f, 0.f};
                    const __half* pr = ps + (n * 8 + (lane & 7)) * PSTRIDE + ks * 16 + ((lane >> 3) & 1) * 8;
                    ldsm_x2(smem_u32(pr), bfr);
                    mma_f16(t, af, bfr);
                    ldsm_x2(smem_u32(pr + NRP * PSTRIDE), bfr);
                    mma_f16(t, af, bfr);
#pragma unroll
                    for (int v = 0; v < 4; ++v) oacc[n][v] = fmaf(f[ks][n][v & 1], t[v], oacc[n][v]);
                }
            }
        };
        auto nothing = [] {};
        using RawK = std::true_type;
        using SmemK = std::false_type;

        // the call's own keys first (stage 1 of kvs; for E4M3 caches V rows 0..15 and K rows 32..47 of wv),
        // while the first tiles are in flight
        if (owner) {
            for (int i = tid; i < 16 * 2 * (D / 8); i += NT) {
                const int key = i / (2 * (D / 8)), kv = (i / (D / 8)) % 2, ch = i % (D / 8);
                uint4 u = make_uint4(0u, 0u, 0u, 0u);
                if (key < M) u = reinterpret_cast<const uint4*>(&s_nkv[kv][key][0])[ch];
                if (kv) u = make_uint4(to_half(u.x), to_half(u.y), to_half(u.z), to_half(u.w));
                uint4* dst = F8 ? reinterpret_cast<uint4*>(wv + (kv ? 0 : 32 * D) + roff(key, ch))
                                : reinterpret_cast<uint4*>(kvs + kv_off(1, key, kv, ch));
                *dst = u;
            }
            __syncthreads();
            if constexpr (F8)
                consume([&](int key, int ch) { return reinterpret_cast<const __nv_bfloat16*>(wv + 32 * D + roff(key, ch)); },
                        [&](int key, int ch) { return wv + roff(key, ch); }, SmemK{}, nullptr, 0, 0, true, nothing);
            else
                consume([&](int key, int ch) { return kvs + kv_off(1, key, 0, ch); },
                        [&](int key, int ch) { return kvs + kv_off(1, key, 1, ch); }, SmemK{}, nullptr, 1, 0, true, nothing);
        }
        if constexpr (F8) {
            int t = 0;
            for (int base = rank * KT; base < L_old; base += CSK * KT, ++t) {
                asm volatile("cp.async.wait_group %0;" ::"n"(NRAW - 1) : "memory");  // this thread's part of tile t
                __syncthreads();  // tile t landed for everyone; the previous tile's P V is done with wv
                expand_v(t % NRAW);
                __syncthreads();
                consume([&](int key, int ch) { return kvs + kv_off(0, key, 0, ch); },  // (unused: K is raw)
                        [&](int key, int ch) { return wv + roff(key, ch); }, RawK{}, raw + (t % NRAW) * RAWB, 0, base,
                        false, [&] { issue_raw(t + NRAW); });  // after the S items, this tile's slot is free
            }
        } else {
            int st = 0;
            if (p.seal_k_blk && FULL) {  // SealKV tile loop (S3c-2): synchronous loader, no cp.async
                for (int base = rank * KT; base < L_old; base += CSK * KT, st ^= 1) {
                    __syncthreads();  // the previous iteration's P V is done with this stage
                    issue_seal(st, base);
                    __syncthreads();  // tile landed for everyone
                    consume([&](int key, int ch) { return kvs + kv_off(st, key, 0, ch); },
                            [&](int key, int ch) { return kvs + kv_off(st, key, 1, ch); }, SmemK{}, nullptr, st, base,
                            false, nothing);
                }
            } else
                for (int base = rank * KT; base < L_old; base += CSK * KT, st ^= 1) {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");  // tile `base` (the only one in flight)
                    convert_v(st);
                    __syncthreads();  // tile landed for everyone; the previous tile's P V is done
                    if (base + CSK * KT < L_old) issue(st ^ 1, base + CSK * KT);
                    consume([&](int key, int ch) { return kvs + kv_off(st, key, 0, ch); },
                            [&](int key, int ch) { return kvs + kv_off(st, key, 1, ch); }, SmemK{}, nullptr, st, base, false,
                            nothing);
                }
        }

        // this block's partial (unnormalised o, then max and sum per row) to the workspace (L2)
        float* part = p.part + size_t(g * CSK + rank) * ROWS * PSTR;
#pragma unroll
        for (int n = 0; n < NTN; ++n) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int row = n * 8 + 2 * t4 + (v & 1), dim = warp * 16 + gid + (v >> 1) * 8;
                if (row < ROWS) __stcg(part + row * PSTR + dim, oacc[n][v]);
            }
            if (warp == 0 && gid == 0) {
#pragma unroll
                for (int v = 0; v < 2; ++v) {
                    const int row = n * 8 + 2 * t4 + v;
                    if (row < ROWS) __stcg(reinterpret_cast<float2*>(part + row * PSTR + D), make_float2(mrow[n][v], lrow[n][v]));
                }
            }
        }
    }
    // KS = 1 only: the cluster barrier orders the head's partials (and the ring reads), then block rank
    // combines. At KS > 1 there is no cluster: kernel B reads the CS * KS flat slots after A's grid
    // completes (stream ordered), so the barrier, the combine and the sink/gate epilogue compile out.
    if constexpr (KS == 1) {
    // every partial of the head is written, and every block of the head is done reading the ring
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (!FULL && M > 1 && owner && tid == NT - 1) {  // kpos is read by every head: the last head writes it
        __threadfence();
        if (atomicAdd(p.counter, 1) == p.head_count - 1) {
            __threadfence();
            for (int m = 0; m < M; ++m) p.kpos[(p0 + m) & (WIN - 1)] = p0 + m;
            *p.counter = 0;
        }
    }

    // block `rank` outputs dims OD rank .. OD rank + OD - 1 of every row: item i = (row, dim) = (i / OD, i % OD)
    for (int i = tid; i < ROWS * OD; i += NT) {
        const int row = i / OD, dim = rank * OD + i % OD;
        const float* src = p.part + size_t(g * CS) * ROWS * PSTR + row * PSTR;
        float2 ml[CS];
        float o[CS];
#pragma unroll
        for (int q = 0; q < CS; ++q) {
            ml[q] = __ldcg(reinterpret_cast<const float2*>(src + q * ROWS * PSTR + D));
            o[q] = __ldcg(src + q * ROWS * PSTR + dim);
        }
        const float sink = sm[L::SINK + row] * LOG2E;
        float mx = sink;
#pragma unroll
        for (int q = 0; q < CS; ++q) mx = fmaxf(mx, ml[q].x);
        float l = exp2f(sink - mx), a = 0.f;
#pragma unroll
        for (int q = 0; q < CS; ++q) {
            const float f = exp2f(ml[q].x - mx);
            l += ml[q].y * f;
            a += o[q] * f;
        }
        const float gate = 1.f / (1.f + expf(-sm[L::GATE + i]));
        const int oh = p.out_head0 + g_local * GQA + row % GQA;
        p.out[size_t(row / GQA) * p.out_stride + size_t(oh) * D + dim] = __float2bfloat16_rn(bf16r(a / l) * gate);
    }
    }  // if constexpr (KS == 1)

    // owner: the global writes, at the end so they delay nothing (and, for M > 1 on a ring, because the
    // overwritten slots were still being read). Runs in A at KS > 1 too (b == 0): the rows it writes are
    // outside every block's read range [0, p0) this call, and B never reads the cache.
    if (owner) {
        if (!(FULL && p.seal_k_blk))  // S3c-3: with seal the linear cache is gone; the mirror wrote sink/ring
        for (int idx = tid; idx < 2 * M * 16; idx += NT) {  // new K/V rows
            const int kv = idx / (M * 16), m = (idx / 16) % M, c8 = idx % 16;
            const int row = FULL ? p0 + m : (p0 + m) & (WIN - 1);
            const uint4 u = reinterpret_cast<const uint4*>(&s_nkv[kv][m][0])[c8];
            CT* const dst = (kv ? vc : kc) + (size_t(row) * p.cache_heads + g_local) * D;
            if constexpr (F8) {  // exact: the values are E4M3 already
                float f[8];
                unpack8(u, f);
                reinterpret_cast<uint2*>(dst)[c8] = make_uint2(pack_e4m3x2(f[0], f[1]) | pack_e4m3x2(f[2], f[3]) << 16,
                                                               pack_e4m3x2(f[4], f[5]) | pack_e4m3x2(f[6], f[7]) << 16);
            } else {
                reinterpret_cast<uint4*>(dst)[c8] = u;
            }
        }
        for (int idx = tid; idx < 3 * 2 * D; idx += NT) {  // conv states of this head's channels
            const int i = idx / (2 * D), kv = (idx / D) % 2, ch = idx % D;
            (kv ? p.conv_v : p.conv_k)[i * CC + g_local * D + ch] = sm[L::NST + idx];
        }
        if (!FULL && M == 1 && g == 0 && tid == 0) p.kpos[p0 & (WIN - 1)] = p0;
    }
}

// Kernel B of the two-kernel full-attention key-split (WS-T1): merges the KSTOT = CS * KS raw partials
// written by attn_decode_kernel<M, true, F8, 8, KS> at flat slots g * KSTOT + b (b = z * CS + rank, so
// slot order equals the (z, rank) deal order), folds in the sink logit, applies the output gate, writes
// bf16 rows. This is the KS = 1 cluster epilogue generalized from CS to KSTOT <= 32 = MAX_CS * KS_MAX
// partials per (row, dim); the gate and sink rows are re-read from proj (global, L2-hot: A just staged
// proj) because B has none of A's shared memory. The merge is a flat ascending slot walk — a different
// FP32 association than the KS = 1 CS-slot combine, so KS > 1 output is safe, not bit-identical (gate:
// FP64 oracle + bounded flip distance, never bit-parity).
// PDL chain: A's early launch_dependents (after its first KV loads) releases B; B immediately issues its
// own launch_dependents (proj_conv launches and streams its wo weights during A's tail, as today), then
// a fenced griddepcontrol.wait, which returns at A's GRID completion: every partial (__stcg) and every
// proj row is then visible (A's own wait had ordered proj's completion; B writes nothing before it).
// B is head_count blocks of pure L2 reads — occupancy is irrelevant; launch_bounds(256,1) gives the
// full 256-register cap (budget: ml[KSTOT] float2 + o[KSTOT] + misc ~130).
template <int M, int KSTOT>
__global__ void __launch_bounds__(NT, 1) attn_split_reduce_kernel(const Params p) {
    static_assert(KSTOT >= 2 && KSTOT <= MAX_CS * KS_MAX, "flat partial count out of range");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    // a loop ptxas cannot see through: it would sink the loads below a plain wait
#pragma unroll 1
    for (int i = 0; i <= p.zero; ++i) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (int(ld_s64(p.pos)) + M > p.cap) return;  // A's capacity bail-out wrote no partials: write nothing
    constexpr int ROWS = GQA * M;
    const int g_local = blockIdx.x, g = p.head_begin + g_local, tid = threadIdx.x;
    for (int i = tid; i < ROWS * D; i += NT) {
        const int row = i / D, dim = i % D;
        const float* src = p.part + size_t(g * KSTOT) * ROWS * PSTR + row * PSTR;
        float2 ml[KSTOT];
        float o[KSTOT];
#pragma unroll
        for (int q = 0; q < KSTOT; ++q) {
            ml[q] = __ldcg(reinterpret_cast<const float2*>(src + q * ROWS * PSTR + D));
            o[q] = __ldcg(src + q * ROWS * PSTR + dim);
        }
        const float sink = __ldcg(p.proj + size_t(row / GQA) * p.R + OFF_SINK + g * GQA + row % GQA) * LOG2E;
        float mx = sink;
#pragma unroll
        for (int q = 0; q < KSTOT; ++q) mx = fmaxf(mx, ml[q].x);
        float l = exp2f(sink - mx), a = 0.f;
#pragma unroll
        for (int q = 0; q < KSTOT; ++q) {
            const float f = exp2f(ml[q].x - mx);
            l += ml[q].y * f;
            a += o[q] * f;
        }
        const float gate = 1.f / (1.f + expf(-__ldcg(p.proj + size_t(row / GQA) * p.R + OFF_GATE +
                                                     (g * GQA + row % GQA) * D + dim)));
        const int oh = p.out_head0 + g_local * GQA + row % GQA;
        p.out[size_t(row / GQA) * p.out_stride + size_t(oh) * D + dim] = __float2bfloat16_rn(bf16r(a / l) * gate);
    }
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("attn: ") + what);
}

using KernelFn = void (*)(Params);

struct Kernel {
    KernelFn fn;
    int M;
    size_t smem;
};

// Function attributes (dynamic shared memory, non-portable cluster) are per device, so every device that
// launches a variant gets its own entry. Two devices is the production shape; the cap only guards indexing.
constexpr int kMaxKernelDevices = 64;

template <int M, bool FULL, bool F8, int CS, int KS = 1>
const Kernel& kernel_of() {
    static std::mutex mu;
    static std::array<Kernel, kMaxKernelDevices> per_device{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxKernelDevices) {
        (void)cudaGetLastError();
        dev = 0;
    }
    std::lock_guard<std::mutex> lock(mu);
    Kernel& k = per_device[dev];
    if (k.fn == nullptr) {
        const KernelFn f = attn_decode_kernel<M, FULL, F8, CS, KS>;
        if constexpr (CS > 8) CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Smem<M, F8, CS>::BYTES)));
        k = Kernel{f, M, Smem<M, F8, CS>::BYTES};
    }
    return k;
}

template <int CS, bool FULL, bool F8, int KS>
Kernel select_m(int M) {
    switch (M) {
        case 1: return kernel_of<1, FULL, F8, CS, KS>();
        case 2: return kernel_of<2, FULL, F8, CS, KS>();
        case 3: return kernel_of<3, FULL, F8, CS, KS>();
        case 4: return kernel_of<4, FULL, F8, CS, KS>();
        case 5: return kernel_of<5, FULL, F8, CS, KS>();
        case 6: return kernel_of<6, FULL, F8, CS, KS>();
        case 7: return kernel_of<7, FULL, F8, CS, KS>();
        default: return kernel_of<8, FULL, F8, CS, KS>();
    }
}

template <bool FULL, bool F8 = false>
Kernel select(int M, int cs) {
    return cs == 8 ? select_m<8, FULL, F8, 1>(M) : select_m<MAX_CS, FULL, F8, 1>(M);
}

// kernel A, key-split arms: FULL layers, CS = 8 only (WS-T1; the KS > 1 grid is flat, no cluster)
template <bool F8>
Kernel select_ks(int M, int ks) {
    return ks == 4 ? select_m<8, true, F8, 4>(M) : select_m<8, true, F8, 2>(M);
}

// kernel B: one instantiation per (M, KSTOT = CS * KS)
template <int KSTOT>
KernelFn select_reduce_m(int M) {
    switch (M) {
        case 1: return attn_split_reduce_kernel<1, KSTOT>;
        case 2: return attn_split_reduce_kernel<2, KSTOT>;
        case 3: return attn_split_reduce_kernel<3, KSTOT>;
        case 4: return attn_split_reduce_kernel<4, KSTOT>;
        case 5: return attn_split_reduce_kernel<5, KSTOT>;
        case 6: return attn_split_reduce_kernel<6, KSTOT>;
        case 7: return attn_split_reduce_kernel<7, KSTOT>;
        default: return attn_split_reduce_kernel<8, KSTOT>;
    }
}

KernelFn select_reduce(int M, int kstot) {
    return kstot == 8 * KS_MAX ? select_reduce_m<8 * KS_MAX>(M) : select_reduce_m<8 * 2>(M);
}

// attrs[0]: cluster of cs blocks; attrs[1]: programmatic dependent launch (the kernel waits with
// griddepcontrol.wait before touching anything an earlier kernel may write; a no-op without PDL)
cudaLaunchConfig_t launch_config(const Kernel& k, int cs, int heads, cudaStream_t stream, cudaLaunchAttribute* attrs) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(cs, heads);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = k.smem;
    cfg.stream = stream;
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = cs, attrs[0].val.clusterDim.y = 1, attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    return cfg;
}

// A 16-block cluster needs the non-portable opt-in and a GPC that holds 16 blocks at once: the 5090 has
// it, the 70-SM 5070 Ti and 36-SM 5060 Ti reject such a launch with cudaErrorInvalidClusterSize. Same
// numbers either way: the CS blocks split the head's keys round robin and D / CS output dims each.
// `OBLINFER_ATTN_CS=8|16` forces a size (to exercise both paths on one device).
int probe_cluster_size() {
    if (const char* e = std::getenv("OBLINFER_ATTN_CS")) {
        const int v = std::atoi(e);
        if (v == 8 || v == MAX_CS) return v;
    }
    // probe with the largest variant (M = 8, BF16): every other M needs no more. Widest cluster the
    // kernel can run at all ...
    const KernelFn f = attn_decode_kernel<MAXM, true, false, MAX_CS>;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(MAX_CS, HKV);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = Smem<MAXM, false, MAX_CS>::BYTES;
    int n = 0;
    if (cudaFuncSetAttribute(f, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess ||
        cudaOccupancyMaxPotentialClusterSize(&n, f, &cfg) != cudaSuccess || n < MAX_CS) {
        (void)cudaGetLastError();
        return 8;
    }
    cudaLaunchAttribute attr[1];  // ... and that at least one such cluster is resident
    cudaLaunchConfig_t q = cfg;
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = MAX_CS, attr[0].val.clusterDim.y = 1, attr[0].val.clusterDim.z = 1;
    q.attrs = attr, q.numAttrs = 1;
    if (cudaOccupancyMaxActiveClusters(&n, f, &q) != cudaSuccess || n <= 0) {
        (void)cudaGetLastError();
        return 8;
    }
    return MAX_CS;
}

// The cluster size is a property of the device the launch runs on (the 5070 Ti and the 5060 Ti differ).
int attn_cluster_size() {
    static std::mutex mu;
    static std::array<int, kMaxKernelDevices> per_device{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxKernelDevices) {
        (void)cudaGetLastError();
        dev = 0;
    }
    std::lock_guard<std::mutex> lock(mu);
    int& cs = per_device[dev];
    if (cs == 0) cs = probe_cluster_size();
    return cs;
}

// OBLINFER_ATTN_KS tri-state (WS-T1 pin, carried through the Wave-3b gate): 0 = no pin, the depth gate
// below decides (unset, or a negative value — an explicit "no pin"); 1 = the shipped cluster path pinned
// at EVERY depth — the A/B control column the timed sweep protocol and the plan's fallback rows rely on,
// which with the gate live is only reachable through this pin; 2 / 4 pin the flat-grid A + reduce B arm
// on FULL layers (clamped to the device ceiling). Anything else warns once and acts as no pin — never
// silently as the KS = 1 pin.
int ks_env() {
    static const int v = [] {
        const char* e = std::getenv("OBLINFER_ATTN_KS");
        if (!e) return 0;
        char* end = nullptr;
        const long x = std::strtol(e, &end, 10);
        if (end != e && *end == '\0') {
            if (x == 1 || x == 2 || x == 4) return int(x);
            if (x < 0) return 0;
        }
        std::fprintf(stderr, "attn: OBLINFER_ATTN_KS='%s' is not 1, 2 or 4: treating it as unset "
                             "(the depth gate decides), not as the KS = 1 pin\n", e);
        return 0;
    }();
    return v;
}

// OBLINFER_ATTN_KS_MIN_CTX: the context depth at which the AUTO rule takes the key-split arm without an
// env force (Wave-3b #1, the follow-up of D-20261204-05's T1 ruling). Measured on the 70-SM pair
// (R-20261204-05 §1a): KS = 2 is +18.75% tg at 250k and -2.69% / -0.88% at 8k / 32k, so the lever may
// not be a global default — it is worth its (non-bit-identical) summation order only where the KV read
// is big enough to be bandwidth-bound. 128k sits between the two regimes; 0 turns the gate off.
std::int64_t gate_min_ctx() {
    static const std::int64_t v = [] {
        const char* e = std::getenv("OBLINFER_ATTN_KS_MIN_CTX");
        if (!e) return std::int64_t(131072);
        const long long x = std::atoll(e);
        return x < 0 ? std::int64_t(0) : std::int64_t(x);
    }();
    return v;
}

// The depth the rule was made at, for the probe line: the gate is a host-side int compare, so the log
// records the input that decided the arm, not just the arm (R-20261204-05 proved its rows by this line).
enum KsKind {
    KS_FORCED = 0,  // OBLINFER_ATTN_KS pins 1/2/4: one arm at every depth (the A-B harness; the probe
                    // line reads `forced1` for the KS = 1 control pin, `forced` for the key-split pins)
    KS_SHALLOW,     // no pin, gate armed, depth below the threshold: the shipped KS = 1 cluster path
    KS_DEEP,        // no pin, gate fired: the key-split arm, clamped to the ceiling
    KS_CAPTURED,    // no pin, gate fired but the stream is capturing: a capture bakes KS = 1
                    // (DecodeArgs::ks is how a caller asks for the other arm in its own graph)
    KS_QUIET        // pure ceiling query (ks_ceiling): fills the cache, prints no decision line
};

// Single-wave ceiling for the flat KS > 1 grid: A's blocks are independent (no cluster attribute, no
// co-residency requirement — blocks past the resident slots queue), so
// cudaOccupancyMaxActiveBlocksPerMultiprocessor(A, 256, Smem<M,F8,8>::BYTES) x SMs is the authoritative
// block budget, and CS * KS * head_count <= that budget is single-wave. Multi-wave is legal and correct
// (B waits for A's grid either way) but less bandwidth-efficient — the timed sweep prices it, so the
// AUTO choice stays under this ceiling; DecodeArgs::ks (tests) may force past it. Perf tuning and
// logging only, never a correctness gate. The KS = 1 path keeps the cluster and is untouched.
// Arm coupling: the budget is measured on the KS = 2 instantiation and applied to every KS arm, valid
// only while the arms stay register/smem identical (the ptxas gate prints KS = 2 and KS = 4 side by
// side); a divergent arm must be probed as itself, not through this one.
// B's blocks are NOT in this budget: B is head_count zero-smem blocks that PDL starts during A's tail,
// so a device exactly at CS * KS * head_count == slots runs B in the wave A is draining (the timed
// sweep pays for that, the probe does not model it).
template <int M, bool F8>
int probe_ks(int heads) {
    int dev = 0, sms = 0, per_sm = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 1;
    }
    const Kernel& k = kernel_of<M, true, F8, 8, 2>();  // registers/smem are KS-invariant arms; sets the attrs
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k.fn, NT, int(k.smem)) != cudaSuccess) {
        (void)cudaGetLastError();
        return 1;
    }
    const long long slots = (long long)per_sm * sms;
    return 8LL * KS_MAX * heads <= slots ? KS_MAX : 8LL * 2 * heads <= slots ? 2 : 1;
}

template <bool F8>
int probe_ks_m(int M, int heads) {
    switch (M) {
        case 1: return probe_ks<1, F8>(heads);
        case 2: return probe_ks<2, F8>(heads);
        case 3: return probe_ks<3, F8>(heads);
        case 4: return probe_ks<4, F8>(heads);
        case 5: return probe_ks<5, F8>(heads);
        case 6: return probe_ks<6, F8>(heads);
        case 7: return probe_ks<7, F8>(heads);
        default: return probe_ks<8, F8>(heads);
    }
}

// cached per (device, M, F8, head slice); probed once per (M, F8) at first use, one summary line per
// (device, head slice, decision) of the process — never per visit (the bench log records the operating
// point of every slice that runs, not just the first one observed: the ceiling is a function of BOTH the
// device and the head count, and a --kv-split launch sees heads = 4 where a single-device one sees 8).
// `depth` / `kind` are the depth gate's decision input, printed with the line: which arm the AUTO path
// launched the first time this profile ran, and why (R-20261204-05 identifies its rows by this line).
int ks_probe_ceil(int M, bool f8, int heads, std::int64_t depth, KsKind kind) {
    static std::mutex mu;
    static std::array<int, size_t(kMaxKernelDevices) * MAXM * 2 * HKV + HKV> tab{};
    static std::array<bool, size_t(kMaxKernelDevices) * (HKV + 1) * 5> printed{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxKernelDevices) {
        (void)cudaGetLastError();
        dev = 0;
    }
    std::lock_guard<std::mutex> lock(mu);
    auto at = [dev, heads](int m, bool fp8) -> int& {
        return tab[((size_t(dev) * MAXM + size_t(m - 1)) * 2 + (fp8 ? 1 : 0)) * HKV + size_t(heads - 1)];
    };
    // one line per (device, head slice, decision): the first visit of a profile is the shallow eager
    // warm-up, the capture of the same profile is a separate decision worth its own line
    bool& done = printed[(size_t(dev) * (HKV + 1) + size_t(heads)) * 5 + size_t(kind)];
    if (!done) {
        for (int m = 1; m <= MAXM; ++m) {
            int& fp8 = at(m, true);
            if (fp8 == 0) fp8 = probe_ks_m<true>(m, heads);
            int& f16 = at(m, false);
            if (f16 == 0) f16 = probe_ks_m<false>(m, heads);
        }
        const int env = ks_env();  // 0 = no pin: the gate decides
        // what the AUTO path asks for before the ceiling clamps it: the pinned env arm (1/2/4), the
        // gated 2, or 1 (below the threshold, or a capture that the gate must not move)
        const int want = kind == KS_FORCED ? env : kind == KS_DEEP ? 2 : 1;
        const int ceil_ks = at(M, f8);
        // a line only where the decision CHANGED an outcome: a quiet ceiling query prints nothing, and a
        // capture under a ceiling of 1 has nothing to report either — the gate had no arm to bake there,
        // so the capture ran exactly what the shallow path runs (review of 504002e). The printed slot is
        // consumed only when a line goes out: a later capture where the ceiling allows the arm still logs.
        const bool show = kind != KS_QUIET && (kind != KS_CAPTURED || ceil_ks >= 2);
        if (show) {
            done = true;
            std::fprintf(stderr, "attn: OBLINFER_ATTN_KS=%d, depth %lld gate %lld -> ks %d (ceiling %d) %s,"
                                 " single-wave ceiling>KS_eff (dev %d, heads %d, M %d, %s): fp8",
                         env, static_cast<long long>(depth), static_cast<long long>(gate_min_ctx()),
                         want < ceil_ks ? want : ceil_ks, ceil_ks,
                         kind == KS_FORCED ? (env == 1 ? "forced1" : "forced")
                                           : kind == KS_DEEP ? "deep"
                                                 : kind == KS_CAPTURED ? "captured->ks1" : "shallow",
                         dev, heads, M, f8 ? "fp8" : "bf16");
            auto eff = [want](int c) { return c < want ? c : want; };
            for (int m = 1; m <= MAXM; ++m) std::fprintf(stderr, " %d>%d", at(m, true), eff(at(m, true)));
            std::fprintf(stderr, " | bf16");
            for (int m = 1; m <= MAXM; ++m) std::fprintf(stderr, " %d>%d", at(m, false), eff(at(m, false)));
            std::fprintf(stderr, "\n");
        }
    }
    return at(M, f8);
}

// Is `stream` capturing right now? Cheap host query, no sync, no stream operation (graph-capture safe).
bool stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return st != cudaStreamCaptureStatusNone;
}

// The AUTO rule (the priority order of attn.h): 1) an OBLINFER_ATTN_KS pin (1/2/4) — one arm at every
// depth, 1 pinning the shipped path itself; 2) with no pin, the depth gate: min(2, ceiling) at/above
// OBLINFER_ATTN_KS_MIN_CTX; 3) the shipped KS = 1 cluster path.
// A capturing stream never lets the GATE decide: the arm is baked into the graph at capture and the
// positions are patched at replay, so a capture-time depth means nothing (KS_CAPTURED logs it, and only
// where the ceiling had an arm to bake). A caller that wants the key-split arm in a graph captures its
// own graph with DecodeArgs::ks.
// `stream` is the stream the launch goes to (nullptr: the host asks what the rule decides, not capturing).
int ks_rule(int M, bool f8, int heads, std::int64_t depth, cudaStream_t stream) {
    const int env = ks_env();
    if (env >= 1) {  // a pin, 1 included: min(pin, ceiling) at every depth — the gate never fires
        const int c = ks_probe_ceil(M, f8, heads, depth, KS_FORCED);
        return env < c ? env : c;
    }
    const std::int64_t gate = gate_min_ctx();
    if (gate <= 0 || depth < gate) {
        // the gate is armed and inert here: still probe, so the profile's line records the decision
        ks_probe_ceil(M, f8, heads, depth, KS_SHALLOW);
        return 1;
    }
    if (stream != nullptr && stream_capturing(stream)) {
        ks_probe_ceil(M, f8, heads, depth, KS_CAPTURED);
        return 1;
    }
    const int c = ks_probe_ceil(M, f8, heads, depth, KS_DEEP);
    return c < 2 ? c : 2;
}

// One line per (device, head slice, width) that a REPLAYED decode graph ran the key-split arm. A captured
// step holds the arm baked at capture, so the live depth-gated decision of the graph path is otherwise
// invisible in the kernel layer's own log; this is the proof the gate fired during the run. `ceiling`
// (0 = not supplied, probe this device) is the MIN single-wave ceiling over both cards — the arm the
// graph ran was clamped by that min, not by device 0 alone (review of 504002e).
void log_graph_arm(int M, bool f8, int heads, std::int64_t depth, int arm, int ceiling) {
    static std::mutex mu;
    static std::array<bool, size_t(kMaxKernelDevices) * (HKV + 1) * (MAXM + 1)> printed{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxKernelDevices) {
        (void)cudaGetLastError();
        dev = 0;
    }
    std::lock_guard<std::mutex> lock(mu);
    bool& done = printed[(size_t(dev) * (HKV + 1) + size_t(heads)) * (MAXM + 1) + size_t(M)];
    if (done) return;
    done = true;
    const int c = ceiling > 0 ? ceiling : ks_probe_ceil(M, f8, heads, depth, KS_DEEP);
    std::fprintf(stderr, "attn: depth %lld gate %lld -> ks %d (ceiling %d) graph arm (dev %d, heads %d, M %d)\n",
                 static_cast<long long>(depth), static_cast<long long>(gate_min_ctx()), arm, c, dev, heads, M);
}

}  // namespace

std::size_t workspace_bytes(int max_m) {
    require(max_m >= 1 && max_m <= MAXM, "max_m must be in 1..8");
    return ws_bytes(max_m);
}

int max_active_clusters(int M, int window) {
    require(M >= 1 && M <= MAXM, "M must be in 1..8");
    // the FP8 variants have the same launch shape, shared memory and register cap (launch bounds)
    const int cs = attn_cluster_size();
    const Kernel k = window == 0 ? select<true>(M, cs) : select<false>(M, cs);
    cudaLaunchAttribute attrs[2];
    cudaLaunchConfig_t cfg = launch_config(k, cs, HKV, nullptr, attrs);
    cfg.numAttrs = 1;  // occupancy: the cluster shape only
    int n = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, k.fn, &cfg));
    return n;
}

std::int64_t ks_min_ctx() { return gate_min_ctx(); }

bool ks_gate_live() { return gate_min_ctx() > 0 && ks_env() == 0; }

int ks_auto(int M, bool cache_fp8, int heads, std::int64_t depth, cudaStream_t stream) {
    if (M < 1 || M > MAXM || heads < 1 || heads > HKV) return 1;
    if (attn_cluster_size() != 8) return 1;  // a CS = 16 device already gets 128 blocks at M = 1
    return ks_rule(M, cache_fp8, heads, depth, stream);
}

// The device's cached single-wave ceiling for this profile, no decision line (KS_QUIET): the same
// probe ks_auto fills. Runtime prints the cross-card MIN of it with a graph arm, because the arm the
// graph baked was clamped by both cards, not by device 0 alone (review of 504002e).
int ks_ceiling(int M, bool cache_fp8, int heads) {
    if (M < 1 || M > MAXM || heads < 1 || heads > HKV) return 1;
    return ks_probe_ceil(M, cache_fp8, heads, gate_min_ctx(), KS_QUIET);
}

void ks_log_graph_arm(int M, bool cache_fp8, int heads, std::int64_t depth, int arm, int ceiling) {
    if (heads < 1 || heads > HKV) return;
    log_graph_arm(M, cache_fp8, heads, depth, arm, ceiling);
}

void attn_decode(const DecodeArgs& a, cudaStream_t stream) {
    require(a.window == 0 || a.window == WIN, "window must be 0 (full layer) or 1024 (sliding layer)");
    const bool full = a.window == 0;
    const int M = a.M;
    require(M >= 1 && M <= MAXM, "M must be in 1..8");
    const bool seal_read = full && a.seal && a.seal->k_blk;  // S3c-3: regions replace the linear cache
    require(a.proj && a.q_scale && a.r_scale && a.rel_proj && a.k_conv && a.v_conv && a.conv_k_state &&
                a.conv_v_state && (a.k_cache || seal_read) && (a.v_cache || seal_read) && a.pos && a.workspace &&
                a.out,
            "null argument");
    require(full || !a.cache_fp8, "float8_e4m3fn caches are supported on full layers (window = 0) only");
    // device positions and loop bounds are int32; 2^30 leaves headroom for the tile strides
    require(a.cache_rows >= 1 && a.cache_rows <= (int64_t(1) << 30), "caches hold 1..2^30 positions");
    if (!full) {
        require(a.cache_rows == WIN, "sliding caches must have 1024 rows");
        require(a.kpos != nullptr, "sliding layers need kpos");
    }
    require(a.workspace_size >= ws_bytes(M), "workspace too small: need workspace_bytes(M)");
    require(a.head_begin >= 0 && a.head_count >= 1 && a.head_begin + a.head_count <= HKV,
            "KV head range outside 0..8");
    require(a.ks == 0 || a.ks == 1 || a.ks == 2 || a.ks == 4, "ks must be 0 (auto), 1, 2 or 4");
    require(a.cache_heads >= a.head_count, "cache holds fewer heads than this launch runs");
    require(a.out_head0 >= 0 && a.out_head0 + a.head_count * GQA <= 24, "query head range outside 0..24");
    require(a.out_stride >= (a.out_head0 + a.head_count * GQA) * D, "out stride too small for its heads");

    Params p{};
    p.proj = a.proj;
    p.R = full ? R_FULL : R_SLIDING;
    p.cap = a.cache_rows;
    p.log_scaling = a.log_scaling;
    p.q_scale = a.q_scale;
    p.r_scale = a.r_scale;
    p.rel_proj = a.rel_proj;
    p.k_conv = a.k_conv;
    p.v_conv = a.v_conv;
    p.conv_k = a.conv_k_state;
    p.conv_v = a.conv_v_state;
    p.k_cache = a.k_cache;
    p.v_cache = a.v_cache;
    if (a.seal) {  // flattened: the kernel reads the device pointers, never the host struct
      p.seal_sink_k = static_cast<uint16_t*>(a.seal->sink_k);
      p.seal_sink_v = static_cast<uint16_t*>(a.seal->sink_v);
      p.seal_ring_k = static_cast<uint16_t*>(a.seal->ring_k);
      p.seal_ring_v = static_cast<uint16_t*>(a.seal->ring_v);
      p.seal_k_blk = a.seal->k_blk;
      p.seal_v_blk = a.seal->v_blk;
      p.seal_aux = a.seal->aux;
      p.seal_cptc = a.seal->cptc1024;
    }
    p.kpos = full ? nullptr : reinterpret_cast<long long*>(a.kpos);
    p.pos = reinterpret_cast<const long long*>(a.pos);
    p.counter = static_cast<int*>(a.workspace);
    p.part = reinterpret_cast<float*>(static_cast<char*>(a.workspace) + WS_PART);
    p.out = a.out;
    p.head_begin = a.head_begin;
    p.head_count = a.head_count;
    p.cache_heads = a.cache_heads;
    p.out_head0 = a.out_head0;
    p.out_stride = a.out_stride;
    const int cs = attn_cluster_size();
    // Key-split (WS-T1), FULL layers only. An explicit DecodeArgs::ks forces its arm on ANY cluster size:
    // the split arms are the CS = 8 instantiations launched on a cluster-free flat (8 * KS, head) grid,
    // the device's CS never enters, and the workspace holds HKV x MAX_CS x KS_MAX slot triples so the
    // widest split here (8 * 4 = 32 <= 16 * 4) reads inside it. Only the AUTO rule is a CS = 8 policy
    // (a CS = 16 device already gets 128 blocks from the shipped grid, so the gate never fires there).
    // The auto arm is ks_auto's priority order: the OBLINFER_ATTN_KS pin (1 = the KS = 1 control, 2/4 the
    // key-split arm, one arm at every depth), then the depth gate min(2, single-wave ceiling) at/above
    // OBLINFER_ATTN_KS_MIN_CTX, then KS = 1, the shipped cluster launch, untouched. A capture takes the
    // pin path, never the gate (DecodeArgs::ks is how the capturer names the arm it bakes). Sliding
    // layers never split keys.
    int ks = 1;
    if (full) {
        if (a.ks > 0) ks = a.ks;
        else if (cs == 8) ks = ks_rule(M, a.cache_fp8, a.head_count, a.depth, stream);
    }
    const Kernel k = ks > 1 ? (a.cache_fp8 ? select_ks<true>(M, ks) : select_ks<false>(M, ks))
                            : full ? (a.cache_fp8 ? select<true, true>(M, cs) : select<true>(M, cs))
                                   : select<false>(M, cs);
    cudaLaunchAttribute attrs[2];
    if (ks > 1) {
        // A on the flat (CS * KS, head_count) grid: no cluster attribute (the barrier is compiled out,
        // no dsmem); PDL so A's early trigger releases B. Then B (no smem) reduces.
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t ca{};
        ca.gridDim = dim3(8 * ks, a.head_count);
        ca.blockDim = dim3(NT);
        ca.dynamicSmemBytes = k.smem;
        ca.stream = stream;
        ca.attrs = attrs;
        ca.numAttrs = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&ca, k.fn, p));
        const KernelFn rf = select_reduce(M, 8 * ks);
        cudaLaunchConfig_t cb{};
        cb.gridDim = dim3(a.head_count);
        cb.blockDim = dim3(NT);
        cb.dynamicSmemBytes = 0;
        cb.stream = stream;
        cb.attrs = attrs;
        cb.numAttrs = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&cb, rf, p));
        return;
    }
    const cudaLaunchConfig_t cfg = launch_config(k, cs, a.head_count, stream, attrs);
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, k.fn, p));
}

}  // namespace oblinfer::kernels::attn
