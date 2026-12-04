// Wide-chunk prefill trunk step (kChunkRows = 512):
//   - Pre-staged occ-2 tensor-core GEMMs (W4A16/W4A4 on NVFP4 MLP, W8A16/W8A8 on FP8 GDN/Attn)
//   - prefill_flash_v2 (pre-dequantized f16 KV scratch + 16-tok x 1-head/warp + cp.async + ldmatrix + HMMA.F16/F32)
//   - QGate Output head split (0 qgate exchange round) + GDN OutputHead split (0 qkvz round)
//   - Half-width bf16 PCIe exchange wire (post_sum_bf16)
//   - Single-launch wide-chunk elementwise passes (no 8-row or per-token launch loops)
//   - Final-chunk lm_head evaluates ONLY row n-1 (saves 508 MB VRAM + 512x head compute)
#include "model/decoder.h"

#include "arch/qwen38/kernels/attn/rope_norm.h"
#include "arch/qwen38/kernels/batch/batch_attn.h"
#include "arch/qwen38/kernels/batch/batch_gdn.h"
#include "arch/qwen38/kernels/batch/batch_gemv.h"
#include "arch/qwen38/kernels/prefill/prefill_gemm.h"
#include "vision/qwen3vl/kernels.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace oblinfer::arch::qwen38 {

using S = Qwen38Shape;
namespace attn = kernels;

namespace {

void chk(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string("chunk: ") + what + ": " + cudaGetErrorString(status));
}

__global__ void chunk_qgate_gather_kernel(const float* __restrict__ qgate, float* __restrict__ kn,
                                          float* __restrict__ vn, int rows, int wqgate, int kq_off,
                                          int kv_dim) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * 2 * kv_dim) return;
  const int t = i / (2 * kv_dim);
  const int j = i - t * 2 * kv_dim;
  const float* src = qgate + std::size_t(t) * wqgate;
  if (j < kv_dim) kn[std::size_t(t) * kv_dim + j] = src[kq_off + j];
  else vn[std::size_t(t) * kv_dim + (j - kv_dim)] = src[kq_off + kv_dim + (j - kv_dim)];
}

void dump_layers_chunk(int layer, const float* x, int row0, int rows, int dev, int pitch = S::HIDDEN) {
  const char* pre = std::getenv("QWEN38_CHUNK_DUMP");
  if (!pre || rows <= 0) return;
  std::string nm = std::string(pre) + ".chunk";
  FILE* f = std::fopen(nm.c_str(), "ab");
  if (!f) return;
  std::vector<float> host(std::size_t(rows) * pitch);
  cudaSetDevice(dev);
  cudaDeviceSynchronize();
  cudaMemcpy(host.data(), x, sizeof(float) * host.size(), cudaMemcpyDeviceToHost);
  unsigned int l = unsigned(layer), r0 = unsigned(row0), rn = unsigned(rows), rp = unsigned(pitch);
  std::fwrite(&l, 4, 1, f);
  std::fwrite(&r0, 4, 1, f);
  std::fwrite(&rn, 4, 1, f);
  std::fwrite(&rp, 4, 1, f);
  std::fwrite(host.data(), 4, host.size(), f);
  std::fclose(f);
}

}  // namespace

// The resolved prefill GEMM mode, read once per process. Lives at namespace scope (not in the
// anonymous block) so Decoder::init can print it: a benchmark or serve log that does not name its own
// arm is how the F16-vs-FAST and split-vs-unsplit mix-ups shipped in the first place (L-20261204-07).
//   0 = FFMA (exact reference)
//   1 = F16  (occ-2 pre-staged W4A16 + W8A16, ~1.8e-4 error, 93% FP16 TC peak)
//   2 = FP4  (occ-2 W4A4 NVFP4 TC on MLP + W8A16 on FP8)
//   3 = FP8  (occ-2 W8A8 FP8 QMMA on GDN/Attn + W4A16 on MLP)
//   4 = FAST (occ-2 W4A4 NVFP4 TC on MLP + W8A8 FP8 QMMA on GDN/Attn) <- DEFAULT (D-20261204-06)
int prefill_gemm_mode() {
  static const int mode = [] {
    const char* e = std::getenv("QWEN38_CHUNK_MODE");
    if (e && std::strcmp(e, "FFMA") == 0) return 0;
    if (e && (std::strcmp(e, "F16") == 0 || std::strcmp(e, "MMA") == 0)) return 1;
    if (e && std::strcmp(e, "FP4") == 0) return 2;
    if (e && std::strcmp(e, "FP8") == 0) return 3;
    return 4;  // FAST, and anything unrecognised: the fast path is the product
  }();
  return mode;
}

const char* prefill_gemm_mode_name(int mode) {
  switch (mode) {
    case 0: return "FFMA";
    case 1: return "F16";
    case 2: return "FP4";
    case 3: return "FP8";
    default: return "FAST";
  }
}

bool Decoder::ensure_chunk_scratch(std::string* error) {
  if (chunk_[0].x) return true;
  const int CR = kChunkRows;
  constexpr int QPR = Q_PROJ_ROWS / 2;
  constexpr int KVD = S::KV_DIM / 2;
  constexpr int WQGATE = QPR + 2 * KVD;
  constexpr int QDIM_H = S::Q_DIM / 2;
  constexpr int IHALF = S::INTERMEDIATE / 2;

#define CH_AL(field, floats)                                                       \
  do {                                                                             \
    for (int d = 0; d < 2; ++d) {                                                  \
      use(d);                                                                      \
      void* p = nullptr;                                                           \
      if (cudaMalloc(&p, std::size_t(floats) * sizeof(float)) != cudaSuccess) {    \
        if (error) *error = std::string("chunk scratch alloc: ") + #field;         \
        return false;                                                              \
      }                                                                            \
      owned_.push_back({d == 0 ? dev0_ : dev1_, p});                               \
      chunk_[d].field = static_cast<float*>(p);                                    \
    }                                                                              \
  } while (0)
  CH_AL(x, std::size_t(CR) * S::HIDDEN);
  CH_AL(hshift, std::size_t(CR + 1) * S::HIDDEN);
  CH_AL(h, std::size_t(CR) * S::HIDDEN);
  CH_AL(h2, std::size_t(CR) * S::HIDDEN);
  CH_AL(y, std::size_t(CR) * S::HIDDEN);
  CH_AL(qkvz, std::size_t(CR) * gdn_wqkv());
  CH_AL(qkv2, std::size_t(CR) * gdn_conv_dim());
  CH_AL(gq, std::size_t(CR) * gdn_kdim_tot());
  CH_AL(gk, std::size_t(CR) * gdn_kdim_tot());
  CH_AL(gv, std::size_t(CR) * gdn_vdim_tot());
  CH_AL(a, std::size_t(CR) * gdn_heads());
  CH_AL(b, std::size_t(CR) * gdn_heads());
  CH_AL(beta, std::size_t(CR) * gdn_heads());
  CH_AL(g, std::size_t(CR) * gdn_heads());
  CH_AL(gout, std::size_t(CR) * gdn_vdim_tot());
  CH_AL(qgate, std::size_t(CR) * WQGATE);
  CH_AL(q, std::size_t(CR) * QDIM_H);
  CH_AL(gate, std::size_t(CR) * QDIM_H);
  CH_AL(kn, std::size_t(CR) * KVD);
  CH_AL(vn, std::size_t(CR) * KVD);
  CH_AL(attn, std::size_t(CR) * QDIM_H);
  CH_AL(gateup, std::size_t(CR) * S::INTERMEDIATE);
  CH_AL(inter, std::size_t(CR) * S::INTERMEDIATE);
  // Only row n-1 needs logits on the final chunk: [1, VOCAB/2] instead of [CR, VOCAB] (saves >500 MB/card!).
  CH_AL(logits, std::size_t(VOCAB / 2));

  for (int d = 0; d < 2; ++d) {
    use(d);
    void* p = nullptr;
    const std::size_t bytes = std::size_t(CR) * (S::HEADS / 2) * kFlashSplits *
                              sizeof(kernels::PrefillSplitState);
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
      if (error) *error = "chunk scratch alloc: flash_partial";
      return false;
    }
    owned_.push_back({d == 0 ? dev0_ : dev1_, p});
    chunk_[d].flash_partial = static_cast<kernels::PrefillSplitState*>(p);

    // Pre-stage activation scratch: covers widest K = max(HIDDEN, INTERMEDIATE/2) = 8704 as f16 (8.9 MB).
    const int max_k = std::max(S::HIDDEN, IHALF);
    void* astg = nullptr;
    if (cudaMalloc(&astg, std::size_t(CR) * max_k * 2) != cudaSuccess) {
      if (error) *error = "chunk scratch alloc: a_stage";
      return false;
    }
    owned_.push_back({d == 0 ? dev0_ : dev1_, astg});
    chunk_[d].a_stage = astg;

    void* asc = nullptr;
    if (cudaMalloc(&asc, std::size_t(CR) * (max_k / 16)) != cudaSuccess) {
      if (error) *error = "chunk scratch alloc: a_scales";
      return false;
    }
    owned_.push_back({d == 0 ? dev0_ : dev1_, asc});
    chunk_[d].a_scales = static_cast<std::uint8_t*>(asc);

    // Pre-dequantized f16 KV scratch for prefill_flash_v2 (OOM-safe: falls back cleanly to v1 MMA if tight).
    const std::size_t f16_bytes = kernels::prefill_kv_f16_bytes(max_pos_, S::KV_HEADS / 2);
    void* kf = nullptr;
    void* vf = nullptr;
    if (cudaMalloc(&kf, f16_bytes) == cudaSuccess && cudaMalloc(&vf, f16_bytes) == cudaSuccess) {
      owned_.push_back({d == 0 ? dev0_ : dev1_, kf});
      owned_.push_back({d == 0 ? dev0_ : dev1_, vf});
      chunk_[d].kv_f16[0] = kf;
      chunk_[d].kv_f16[1] = vf;
    } else {
      if (kf) cudaFree(kf);
      if (vf) cudaFree(vf);
      cudaGetLastError();
      // NOT silent any more (T-20261204-10 step 0). Without this line, growing --max-ctx quietly drops
      // prefill_flash_v2 for the v1 MMA path — measured 2.37x slower on prefill attention — and the run
      // still "works", so a deep-context pp regression reads as a successful boot. Say which path is
      // live, how big the request was, and what was actually free.
      std::size_t free_b = 0, total_b = 0;
      cudaMemGetInfo(&free_b, &total_b);
      std::fprintf(stderr,
                   "[qwen38] WARNING card %d: prefill_flash_v2 DISABLED - kv_f16 wants %zu MiB per side "
                   "at max_pos %d but only %zu MiB is free; falling back to v1 MMA (2.37x slower prefill "
                   "attention). Lower --max-ctx or see T-20261204-10 for the memory plan.\n",
                   d, f16_bytes >> 20, max_pos_, free_b >> 20);
      std::fflush(stderr);
    }
  }
#undef CH_AL
  for (int d = 0; d < 2; ++d) {
    use(d);
    void* ip = nullptr;
    void* ai = nullptr;
    if (cudaMalloc(&ip, CR * sizeof(int)) != cudaSuccess || cudaMalloc(&ai, sizeof(int)) != cudaSuccess) {
      if (error) *error = "chunk ids alloc";
      return false;
    }
    owned_.push_back({d == 0 ? dev0_ : dev1_, ip});
    owned_.push_back({d == 0 ? dev0_ : dev1_, ai});
    chunk_[d].ids = static_cast<int*>(ip);
    chunk_[d].argmax = static_cast<int*>(ai);
    void* av = nullptr;
    if (cudaMalloc(&av, sizeof(float)) != cudaSuccess) {
      if (error) *error = "chunk argmax vals alloc";
      return false;
    }
    owned_.push_back({d == 0 ? dev0_ : dev1_, av});
    chunk_[d].argmax_val = static_cast<float*>(av);
  }
  // One authoritative line naming the configuration this process actually resolved, so no benchmark or
  // serve log can be read without its arm. This is R-20261204-01 lever 9 and the cheap half of
  // L-20261204-07: the F16-vs-FAST and split-vs-unsplit mix-ups both shipped because the rows did not
  // say which configuration produced them.
  {
    const int mode = prefill_gemm_mode();
    std::size_t free_b[2] = {0, 0}, total_b[2] = {0, 0};
    for (int d = 0; d < 2; ++d) {
      use(d);
      cudaMemGetInfo(&free_b[d], &total_b[d]);
    }
    use(0);
    std::fprintf(stderr,
                 "[qwen38] config: gemm_mode=%s gdn_split=%d chunk_rows=%d max_pos=%d rounds/token=%d "
                 "attn_splits=%d/%d prefill_flash_v2=%s free=%zu/%zu MiB of %zu/%zu\n",
                 prefill_gemm_mode_name(mode), int(gdn_split_), kChunkRows, max_pos_,
                 gdn_split_ ? kRoundsPerTokenSplit : kRoundsPerToken, attn_splits_, attn_splits_deep_,
                 (chunk_[0].kv_f16[0] && chunk_[1].kv_f16[0]) ? "on" : "OFF(v1 fallback)",
                 free_b[0] >> 20, free_b[1] >> 20, total_b[0] >> 20, total_b[1] >> 20);
    std::fflush(stderr);
  }
  return true;
}

bool Decoder::step_chunk(const int* ids, int n, int pos, int* next, std::string* error, const std::int32_t* pos_t,
                         const std::int32_t* pos_h, const std::int32_t* pos_w,
                         std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices) {
  try {
    if (!ids || n < 1 || n > kChunkRows) throw std::runtime_error("step_chunk: bad arguments");
    if (pos < 0 || pos + n > max_pos_) throw std::runtime_error("step_chunk: positions leave the cache");
    if (capturing_) throw std::runtime_error("step_chunk: not while capturing");
    if ((pos_t == nullptr) != (pos_h == nullptr) || (pos_t == nullptr) != (pos_w == nullptr))
      throw std::runtime_error("step_chunk: pos_t/pos_h/pos_w must be given together");

    // Vision: sanitize the placeholder ids, arm the chunk rope with the 3-D axes, and stage the tower's
    // rows over the image embeddings right after the embedding kernel. Text runs stay untouched.
    const bool vision = pos_t != nullptr || !vision_slices.empty();
    const int* ids_in = ids;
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
      if (pos_t == nullptr) throw std::runtime_error("step_chunk: vision rows without positions");
      ensure_chunk_vision();
      safe_ids_.assign(ids, ids + n);
      for (int i = 0; i < n; ++i)
        if (safe_ids_[std::size_t(i)] < 0) safe_ids_[std::size_t(i)] = int(IMAGE_TOKEN_ID);
      ids_in = safe_ids_.data();
      chunk_slices_ = vision_slices;
      chunk_mrope_ = true;
      for (int d = 0; d < 2; ++d) {
        const cudaStream_t st = stream(d);
        ChunkActs& c = chunk_[d];
        chk(cudaMemcpyAsync(c.pos_t, pos_t, std::size_t(n) * 4, cudaMemcpyHostToDevice, st), "chunk pos_t");
        chk(cudaMemcpyAsync(c.pos_h, pos_h, std::size_t(n) * 4, cudaMemcpyHostToDevice, st), "chunk pos_h");
        chk(cudaMemcpyAsync(c.pos_w, pos_w, std::size_t(n) * 4, cudaMemcpyHostToDevice, st), "chunk pos_w");
      }
      use(0);
    }

    static const bool ctime = std::getenv("QWEN38_CHUNK_TIME") != nullptr;
    static cudaEvent_t eA, eB;
    static bool einit = false;
    struct CtAcc {
      double g[6] = {0, 0, 0, 0, 0, 0};
      long chunks = 0;
      ~CtAcc() {
        if (chunks <= 0) return;
        std::printf("[chunk-time] %ld chunks embed=%.1f qkv=%.1f attn=%.1f gdn=%.1f mlp=%.1f head=%.1f ms\n",
                    chunks, g[0], g[1], g[2], g[3], g[4], g[5]);
        std::fflush(stdout);
      }
    };
    static CtAcc ct;
    auto lap = [&](double& acc) {
      if (!ctime) return;
      if (!einit) {
        const int prev = [] { int p; cudaGetDevice(&p); return p; }();
        cudaSetDevice(dev0_);
        cudaEventCreate(&eA);
        cudaEventCreate(&eB);
        cudaEventRecord(eA, stream(0));
        cudaSetDevice(prev);
        einit = true;
      }
      cudaEventRecord(eB, stream(0));
      cudaEventSynchronize(eB);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, eA, eB);
      acc += ms;
      cudaEventRecord(eA, stream(0));
    };
    if (ctime) {
      if (!einit) {
        const int prev = [] { int p; cudaGetDevice(&p); return p; }();
        cudaSetDevice(dev0_);
        cudaEventCreate(&eA);
        cudaEventCreate(&eB);
        cudaEventRecord(eA, stream(0));
        cudaSetDevice(prev);
        einit = true;
      }
      cudaSetDevice(dev0_);
      cudaEventRecord(eA, stream(0));
      ++ct.chunks;
    }

    if (!batch_ready_ && !ensure_batch_scratch(error)) return false;
    if (!ensure_chunk_scratch(error)) return false;

    const bool gs = gdn_split_;
    const int vheads = gs ? S::LIN_VALUE_HEADS / 2 : S::LIN_VALUE_HEADS;
    const int kheads = gs ? LIN_KEY_HEADS / 2 : LIN_KEY_HEADS;
    const int kdim_tot = gs ? LIN_KEY_DIM_TOT / 2 : LIN_KEY_DIM_TOT;
    const int convd = gs ? S::LIN_CONV_DIM / 2 : S::LIN_CONV_DIM;
    const int vdim_tot = gs ? S::LIN_VALUE_DIM_TOT / 2 : S::LIN_VALUE_DIM_TOT;
    const int WQKV = gs ? (S::LIN_CONV_DIM + S::LIN_VALUE_DIM_TOT) / 2
                        : S::LIN_CONV_DIM + S::LIN_VALUE_DIM_TOT;
    constexpr int QPR = Q_PROJ_ROWS / 2;
    constexpr int KVD = S::KV_DIM / 2;
    constexpr int QH = S::HEADS / 2;
    constexpr int KVH = S::KV_HEADS / 2;
    constexpr int WQGATE = QPR + 2 * KVD;
    constexpr int IHALF = S::INTERMEDIATE / 2;

    // GEMM mode selection — resolved and documented once in prefill_gemm_mode() above, so this path and
    // the startup config line can never disagree about which arm is running. FAST is the default
    // (D-20261204-06): pp 1,535 -> 2,139 tok/s @117k and spec tg 60.57 -> 77.49. Pin QWEN38_CHUNK_MODE=F16
    // for the pre-2026-12-04 reference arm.
    const int gemm_mode = prefill_gemm_mode();
    constexpr float kFp8ActInvScale = 4.0f;  // lifts typical activations into e4m3 mid-range (max 112)
    constexpr float kFp4ActInvScale = 1.0f;  // ue4m3 block scale handles amax up to 2688 directly

    struct CgView {
      const void* w;
      const std::uint8_t* s;
      float scale;
      int rows;
      int cols;
      int begin;
      kernels::PrefillWeight type;
    };
    auto view = [](const TpMatmul& m, int d) {
      CgView c;
      c.w = m.w[d];
      c.s = m.s[d];
      c.scale = m.scale;
      c.rows = m.rows;
      c.cols = m.span_cols;
      c.begin = m.span_begin[d];
      c.type = m.nvfp4() ? kernels::PrefillWeight::Nvfp4 : kernels::PrefillWeight::Fp8;
      return c;
    };
    auto mode_for = [&](kernels::PrefillWeight wt) {
      if (gemm_mode == 0) return kernels::PrefillGemm::Ffma;
      if ((gemm_mode == 2 || gemm_mode == 4) && wt == kernels::PrefillWeight::Nvfp4)
        return kernels::PrefillGemm::Fp4Mma;
      if ((gemm_mode == 3 || gemm_mode == 4) && wt == kernels::PrefillWeight::Fp8)
        return kernels::PrefillGemm::Fp8Mma;
      return kernels::PrefillGemm::MmaF16;
    };
    // Pre-stage activation matrix [n, cols] ONCE into chunk_[d].a_stage (+ a_scales for FP4)
    auto stage_a = [&](int d, const float* x, int cols, int xs, kernels::PrefillGemm pm) {
      if (pm == kernels::PrefillGemm::Ffma) return;
      const cudaStream_t st = stream(d);
      if (pm == kernels::PrefillGemm::MmaF16) {
        chk(kernels::prefill_stage_f16(x, chunk_[d].a_stage, n, cols, xs, st), "chunk stage f16");
      } else if (pm == kernels::PrefillGemm::Fp8Mma) {
        chk(kernels::prefill_stage_fp8(x, static_cast<std::uint8_t*>(chunk_[d].a_stage), n, cols, xs,
                                       kFp8ActInvScale, st),
            "chunk stage fp8");
      } else if (pm == kernels::PrefillGemm::Fp4Mma) {
        chk(kernels::prefill_stage_fp4(x, static_cast<std::uint8_t*>(chunk_[d].a_stage), chunk_[d].a_scales, n, cols,
                                       xs, kFp4ActInvScale, st),
            "chunk stage fp4");
      }
    };
    auto cg = [&](int d, const CgView& m, const float* x, int xs, float* y, int ys, int rows, int rows_n,
                  bool staged = false) {
      kernels::PrefillGemmArgs a;
      a.w = const_cast<void*>(m.w);
      a.scales = const_cast<std::uint8_t*>(m.s);
      a.scale = m.scale;
      a.x = const_cast<float*>(x + m.begin);
      a.y = y;
      a.rows = rows;
      a.cols = m.cols;
      a.m = rows_n;
      a.x_stride = xs;
      a.y_stride = ys;
      a.type = m.type;
      a.mode = mode_for(m.type);
      if (a.mode == kernels::PrefillGemm::Fp8Mma) a.input_scale = 1.0f / kFp8ActInvScale;
      else if (a.mode == kernels::PrefillGemm::Fp4Mma) a.input_scale = 1.0f / kFp4ActInvScale;
      if (staged && a.mode != kernels::PrefillGemm::Ffma) {
        a.a_staged = chunk_[d].a_stage;
        if (a.mode == kernels::PrefillGemm::Fp4Mma) a.a_scales = chunk_[d].a_scales;
      }
      chk(kernels::prefill_gemm(a, stream(d)), "chunk gemm");
    };

    for (int d = 0; d < 2; ++d) {
      use(d);
      chk(cudaMemcpyAsync(chunk_[d].ids, ids_in, n * sizeof(int), cudaMemcpyHostToDevice, stream(d)), "chunk ids");
      chk(kernels::embedding_rows(embed_[d], chunk_[d].ids, chunk_[d].x, n, S::HIDDEN, stream(d)), "chunk embed");
    }
    chunk_inject_vision(n);  // no-op on text chunks

    const bool spans_gb = std::getenv("QWEN38_CHUNK_SPANS_GB") != nullptr;
    const bool gdn_off = std::getenv("QWEN38_CHUNK_GDN_STEPS") != nullptr;
    static const bool chunk_flash = [] {
      const char* e = std::getenv("QWEN38_CHUNK_FLASH");
      return !(e && e[0] == '0');
    }();
    static const bool flash_mma = [] {
      const char* e = std::getenv("QWEN38_CHUNK_FLASH_MMA");
      return !(e && e[0] == '0');
    }();
    static const int attn_v2 = [] {
      const char* e = std::getenv("QWEN38_ATTN_V2");
      if (!e) return 1;  // default: v2 f16-acc (2.37x over v1 MMA)
      if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return 0;
      if (std::strcmp(e, "2") == 0 || std::strcmp(e, "f32") == 0) return 2;
      return 1;
    }();
    auto sg = [&](int d, const TpMatmul& m2, const float* x, int xs, float* y, int ys, int rows, int rows_n) {
      for (int tb = 0; tb < rows_n; tb += kernels::BATCH_MAX)
        gb(d, m2, x + std::size_t(tb) * xs, xs, y + std::size_t(tb) * ys, ys, rows,
           std::min(kernels::BATCH_MAX, rows_n - tb));
    };

    int lin = 0;
    lap(ct.g[0]);
    for (int l = 0; l < S::LAYERS; ++l) {
      const TpLayer& t = layers_[l];
      const bool full = is_full_layer(l);
      for (int d = 0; d < 2; ++d) {
        use(d);
        chk(kernels::rms_norm_rows(chunk_[d].x, t.input_norm[d], chunk_[d].h, n, S::HIDDEN, EPS, stream(d)),
            "chunk norm in");
      }
      if (full) {
        const int cache = l / FULL_ATTENTION_INTERVAL;
        for (int d = 0; d < 2; ++d) {
          use(d);
          ChunkActs& c = chunk_[d];
          const CgView vq = view(t.q_proj, d);
          const CgView vk = view(t.k_proj, d);
          const CgView vv = view(t.v_proj, d);
          if (!spans_gb) {
            stage_a(d, c.h + vq.begin, vq.cols, S::HIDDEN, mode_for(vq.type));
            cg(d, vq, c.h, S::HIDDEN, c.qgate, WQGATE, QPR, n, true);
            cg(d, vk, c.h, S::HIDDEN, c.qgate + QPR, WQGATE, KVD, n, true);
            cg(d, vv, c.h, S::HIDDEN, c.qgate + QPR + KVD, WQGATE, KVD, n, true);
          } else {
            sg(d, t.q_proj, c.h, S::HIDDEN, c.qgate, WQGATE, QPR, n);
            sg(d, t.k_proj, c.h, S::HIDDEN, c.qgate + QPR, WQGATE, KVD, n);
            sg(d, t.v_proj, c.h, S::HIDDEN, c.qgate + QPR + KVD, WQGATE, KVD, n);
          }
        }
        // QGate Output head split: ZERO exchange round here!
        lap(ct.g[1]);
        for (int d = 0; d < 2; ++d) {
          use(d);
          ChunkActs& c = chunk_[d];
          const cudaStream_t st = stream(d);
          chunk_qgate_gather_kernel<<<(n * 2 * KVD + 255) / 256, 256, 0, st>>>(
              c.qgate, c.kn, c.vn, n, WQGATE, QPR, KVD);
          chk(cudaGetLastError(), "chunk gather k/v");
          chk(attn::split_q_gate_rows(c.qgate, c.q, c.gate, n, QH, HEAD_DIM, WQGATE, st), "chunk split");
          kernels::QkNormRopeRowsArgs rope;
          rope.q = c.q;
          rope.k = c.kn;
          rope.q_weight = t.q_norm[d];
          rope.k_weight = t.k_norm[d];
          rope.pos0 = pos;
          rope.n = n;
          rope.eps = EPS;
          rope.q_heads = QH;
          rope.kv_heads = KVH;
          rope.pos_t = chunk_mrope_ ? c.pos_t : nullptr;
          rope.pos_h = chunk_mrope_ ? c.pos_h : nullptr;
          rope.pos_w = chunk_mrope_ ? c.pos_w : nullptr;
          chk(kernels::qk_norm_rope_rows(rope, st), "chunk rope");
          if (chunk_flash) {
            kernels::PrefillAttnArgs fa;
            fa.q = c.q;
            fa.k_new = c.kn;
            fa.v_new = c.vn;
            fa.k_cache = acts_[d].kv_k[cache];
            fa.v_cache = acts_[d].kv_v[cache];
            fa.kv_type_k = kv_type_k_;
            fa.kv_type_v = kv_type_v_;
            fa.out = c.attn;
            fa.pos0 = pos;
            fa.n = n;
            fa.max_pos = max_pos_;
            fa.kv_heads = KVH;
            fa.kv_head_base = d * KVH;
            fa.head_begin = d * QH;
            fa.head_count = QH;
            fa.q_stride_heads = QH;
            fa.kv_stride_heads = KVH;
            fa.partial = c.flash_partial;
            const bool use_v2 = flash_mma && attn_v2 > 0 && c.kv_f16[0] && c.kv_f16[1];
            fa.impl = !flash_mma ? kernels::kAttnFfma
                    : use_v2     ? (attn_v2 == 2 ? kernels::kAttnMmaV2 : kernels::kAttnMmaV2F16)
                                 : kernels::kAttnMma;
            if (use_v2) {
              fa.k_f16 = c.kv_f16[0];
              fa.v_f16 = c.kv_f16[1];
              const int tiles = (n + kernels::PREFILL_TILE_Q_V2 - 1) / kernels::PREFILL_TILE_Q_V2;
              const int blocks = KVH * tiles;
              const int target = 2 * sm_count_;
              fa.splits = blocks >= target ? 1 : std::min(kFlashSplits, std::max(1, target / blocks));
            } else {
              const int tiles = (n + kernels::PREFILL_TILE_Q_MMA - 1) / kernels::PREFILL_TILE_Q_MMA;
              const int blocks = KVH * tiles;
              fa.splits = blocks >= sm_count_ ? 1 : std::min(kFlashSplits, std::max(1, sm_count_ / blocks));
            }
            chk(kernels::prefill_attention(fa, st), "chunk flash attention");
          } else {
            for (int tb = 0; tb < n; tb += kernels::BATCH_MAX) {
              const int rows = std::min(kernels::BATCH_MAX, n - tb);
              kernels::BatchAttnArgs ba;
              ba.q = c.q + std::size_t(tb) * QH * HEAD_DIM;
              ba.k_new = c.kn + std::size_t(tb) * KVD;
              ba.v_new = c.vn + std::size_t(tb) * KVD;
              ba.k_cache = acts_[d].kv_k[cache];
              ba.v_cache = acts_[d].kv_v[cache];
              ba.kv_type_k = kv_type_k_;
              ba.kv_type_v = kv_type_v_;
              ba.out = c.attn + std::size_t(tb) * QH * HEAD_DIM;
              ba.pos0 = pos + tb;
              ba.max_pos = max_pos_;
              ba.head_begin = d * QH;
              ba.head_count = QH;
              ba.kv_heads = KVH;
              ba.kv_head_base = d * KVH;
              ba.q_stride_heads = QH;
              ba.kv_stride_heads = KVH;
              ba.partial = batch_[d].bpartial;
              ba.n = rows;
              ba.splits = kernels::batch_verify_wants_mma(ba) ? attn_splits_deep_ : attn_splits_;
              chk(kernels::batch_attention(ba, st), "chunk attention");
            }
          }
          chk(attn::output_gate_rows(c.attn, c.gate, n, QH * HEAD_DIM, QH * HEAD_DIM, QH * HEAD_DIM, st),
              "chunk outgate");
          const CgView vo = view(t.o_proj, d);
          if (!spans_gb) {
            stage_a(d, c.attn + vo.begin, vo.cols, QH * HEAD_DIM, mode_for(vo.type));
            cg(d, vo, c.attn, QH * HEAD_DIM, c.y, S::HIDDEN, S::HIDDEN, n, true);
          } else {
            sg(d, t.o_proj, c.attn, QH * HEAD_DIM, c.y, S::HIDDEN, S::HIDDEN, n);
          }
        }
        round_chunk_pair(chunk_[0].y, chunk_[1].y, n * S::HIDDEN);
        if (std::getenv("QWEN38_CHUNK_DUMP")) dump_layers_chunk(100 + l, chunk_[0].y, pos, n, dev0_);
        lap(ct.g[2]);
      } else {
        for (int d = 0; d < 2; ++d) {
          use(d);
          ChunkActs& c = chunk_[d];
          const CgView vqkv = view(t.in_qkv, d);
          const CgView vz = view(t.in_z, d);
          if (!spans_gb) {
            stage_a(d, c.h + vqkv.begin, vqkv.cols, S::HIDDEN, mode_for(vqkv.type));
            cg(d, vqkv, c.h, S::HIDDEN, c.qkvz, WQKV, convd, n, true);
            cg(d, vz, c.h, S::HIDDEN, c.qkvz + convd, WQKV, vdim_tot, n, true);
          } else {
            sg(d, t.in_qkv, c.h, S::HIDDEN, c.qkvz, WQKV, convd, n);
            sg(d, t.in_z, c.h, S::HIDDEN, c.qkvz + convd, WQKV, vdim_tot, n);
          }
        }
        if (!gs) round_chunk_pair(chunk_[0].qkvz, chunk_[1].qkvz, n * WQKV);
        if (std::getenv("QWEN38_CHUNK_DUMP")) dump_layers_chunk(300 + l, chunk_[0].qkvz, pos, n, dev0_, WQKV);
        lap(ct.g[1]);
        for (int d = 0; d < 2; ++d) {
          use(d);
          ChunkActs& c = chunk_[d];
          const cudaStream_t st = stream(d);
          kernels::GdnAbGatesRowsArgs ab;
          ab.w_a = t.in_a[d];
          ab.w_b = t.in_b[d];
          ab.h = c.h;
          ab.dt_bias = t.dt_bias[d];
          ab.a_log = t.a_log[d];
          ab.beta = c.beta;
          ab.g = c.g;
          ab.heads = vheads;
          ab.hidden = S::HIDDEN;
          ab.rows = n;
          chk(kernels::gdn_ab_gates_rows(ab, st), "chunk ab gates");

          float* hist = acts_[d].conv_state + std::size_t(lin) * (CONV_K - 1) * convd;
          kernels::ConvStepsArgs cv;
          cv.x = c.qkvz;
          cv.x_stride = WQKV;
          cv.weight = t.conv_w[d];
          cv.history = hist;
          cv.y = c.qkv2;
          cv.conv_dim = convd;
          cv.n = n;
          cv.snaps = nullptr;
          cv.snap_end = 0;
          chk(kernels::conv_silu_steps(cv, st), "chunk conv");

          kernels::GatherQkvRowsArgs gg;
          gg.qkv = c.qkv2;
          gg.q = c.gq;
          gg.k = c.gk;
          gg.v = c.gv;
          gg.key_heads = kheads;
          gg.key_dim = LIN_KEY_DIM;
          gg.value_heads = vheads;
          gg.value_dim = LIN_VALUE_DIM;
          gg.rows = n;
          gg.qkv_stride = convd;
          gg.grouped = false;
          chk(kernels::gather_qkv_rows(gg, st), "chunk gather");

          kernels::GdnStepsArgs step;
          step.q = c.gq;
          step.k = c.gk;
          step.v = c.gv;
          step.beta = c.beta;
          step.g = c.g;
          step.state = acts_[d].gdn_state + std::size_t(lin) * vheads * LIN_KEY_DIM * LIN_VALUE_DIM;
          step.out = c.gout;
          step.v_heads = vheads;
          if (gdn_off) {
            step.snaps = nullptr;
            step.snap_end = 0;
            for (int tb = 0; tb < n; tb += kernels::BATCH_MAX) {
              step.q = c.gq + std::size_t(tb) * kdim_tot;
              step.k = c.gk + std::size_t(tb) * kdim_tot;
              step.v = c.gv + std::size_t(tb) * vdim_tot;
              step.beta = c.beta + std::size_t(tb) * vheads;
              step.g = c.g + std::size_t(tb) * vheads;
              step.out = c.gout + std::size_t(tb) * vdim_tot;
              step.n = std::min(kernels::BATCH_MAX, n - tb);
              chk(kernels::gdn_recurrent_steps(step, st), "chunk gdn steps");
            }
          } else {
            step.n = n;
            step.snaps = nullptr;
            step.snap_end = 0;
            chk(kernels::gdn_recurrent_chunk(step, st), "chunk gdn scan");
            if (std::getenv("QWEN38_CHUNK_DUMP")) dump_layers_chunk(200 + l, chunk_[0].gout, pos, n, dev0_, vdim_tot);
          }

          kernels::GatedNormRowsArgs gn;
          gn.x = c.gout;
          gn.z = c.qkvz + convd;
          gn.z_stride = WQKV;
          gn.weight = t.gdn_norm[d];
          gn.heads = vheads;
          gn.v_dim = LIN_VALUE_DIM;
          gn.rows = n;
          gn.eps = EPS;
          chk(kernels::gated_norm_rows(gn, st), "chunk gated norm");

          const CgView vout = view(t.out_proj, d);
          if (!spans_gb) {
            stage_a(d, c.gout + vout.begin, vout.cols, vdim_tot, mode_for(vout.type));
            cg(d, vout, c.gout, vdim_tot, c.y, S::HIDDEN, S::HIDDEN, n, true);
          } else {
            sg(d, t.out_proj, c.gout, vdim_tot, c.y, S::HIDDEN, S::HIDDEN, n);
          }
        }
        round_chunk_pair(chunk_[0].y, chunk_[1].y, n * S::HIDDEN);
        lap(ct.g[3]);
        ++lin;
      }

      for (int d = 0; d < 2; ++d) {
        use(d);
        ChunkActs& c = chunk_[d];
        chk(attn::axpy(c.x, c.y, 1.0f, std::size_t(n) * S::HIDDEN, stream(d)), "chunk attn residual");
        chk(kernels::rms_norm_rows(c.x, t.post_norm[d], c.h2, n, S::HIDDEN, EPS, stream(d)), "chunk post norm");
      }
      for (int d = 0; d < 2; ++d) {
        use(d);
        ChunkActs& c = chunk_[d];
        const CgView vg = view(t.gate, d);
        const CgView vu = view(t.up, d);
        if (!spans_gb) {
          // Pre-stage h2 ONCE for BOTH gate and up (17,408 total output rows share the same A!).
          stage_a(d, c.h2 + vg.begin, vg.cols, S::HIDDEN, mode_for(vg.type));
          cg(d, vg, c.h2, S::HIDDEN, c.gateup, S::INTERMEDIATE, IHALF, n, true);
          cg(d, vu, c.h2, S::HIDDEN, c.gateup + IHALF, S::INTERMEDIATE, IHALF, n, true);
        } else {
          sg(d, t.gate, c.h2, S::HIDDEN, c.gateup, S::INTERMEDIATE, IHALF, n);
          sg(d, t.up, c.h2, S::HIDDEN, c.gateup + IHALF, S::INTERMEDIATE, IHALF, n);
        }
      }
      for (int d = 0; d < 2; ++d) {
        use(d);
        ChunkActs& c = chunk_[d];
        const cudaStream_t st = stream(d);
        chk(attn::silu_mul_rows(c.inter, c.gateup, n, IHALF, S::INTERMEDIATE, d * IHALF, S::INTERMEDIATE, st),
            "chunk silu");
        const CgView vd = view(t.down, d);
        if (!spans_gb) {
          stage_a(d, c.inter + vd.begin, vd.cols, S::INTERMEDIATE, mode_for(vd.type));
          cg(d, vd, c.inter, S::INTERMEDIATE, c.y, S::HIDDEN, S::HIDDEN, n, true);
        } else {
          sg(d, t.down, c.inter, S::INTERMEDIATE, c.y, S::HIDDEN, S::HIDDEN, n);
        }
      }
      round_chunk_pair(chunk_[0].y, chunk_[1].y, n * S::HIDDEN);
      for (int d = 0; d < 2; ++d) {
        use(d);
        chk(attn::axpy(chunk_[d].x, chunk_[d].y, 1.0f, std::size_t(n) * S::HIDDEN, stream(d)), "chunk mlp residual");
      }
      if (std::getenv("QWEN38_CHUNK_DUMP")) dump_layers_chunk(l, chunk_[0].x, pos, n, dev0_);
      lap(ct.g[4]);
    }

    if (next) {
      // Only row n-1 needs final norm + lm_head + argmax!
      for (int d = 0; d < 2; ++d) {
        use(d);
        const cudaStream_t st = stream(d);
        chk(kernels::rms_norm_rows(chunk_[d].x + std::size_t(n - 1) * S::HIDDEN, final_norm_[d], chunk_[d].h, 1,
                                   S::HIDDEN, EPS, st),
            "chunk final norm");
        kernels::Nvfp4GemvBatchArgs g;
        g.w = head_.w[d];
        g.scales = head_.s[d];
        g.scale = head_.scale;
        g.x = chunk_[d].h;
        g.y = chunk_[d].logits;
        g.rows = head_.rows[d];
        g.cols = S::HIDDEN;
        g.n = 1;
        g.y_stride = head_.rows[d];
        chk(kernels::nvfp4_gemv_batch(g, st), "chunk head");
        chk(kernels::argmax_rows(chunk_[d].logits, 1, head_.rows[d], chunk_[d].argmax, chunk_[d].argmax_val, st),
            "chunk argmax");
        chk(cudaMemcpyAsync(batch_[d].next_host, chunk_[d].argmax, sizeof(int), cudaMemcpyDeviceToHost, st),
            "chunk next ids");
        chk(cudaMemcpyAsync(batch_[d].next_val_host, chunk_[d].argmax_val, sizeof(float), cudaMemcpyDeviceToHost, st),
            "chunk next vals");
      }
      chk(cudaStreamSynchronize(s0_), "chunk sync 0");
      chk(cudaSetDevice(dev1_), "chunk sync device");
      chk(cudaStreamSynchronize(s1_), "chunk sync 1");
      chk(cudaSetDevice(dev0_), "chunk restore device");
      const int win = batch_[1].next_val_host[0] > batch_[0].next_val_host[0] ? 1 : 0;
      *next = batch_[win].next_host[0] + (win ? head_.rows[0] : 0);
    }
    lap(ct.g[5]);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

void Decoder::ensure_chunk_vision() {
  // [kChunkRows] ints x3 + BF16 rows once per span; tracked in owned_, freed with the rest.
  const int CR = kChunkRows;
  for (int d = 0; d < 2; ++d) {
    if (chunk_[d].pos_t) continue;
    cudaSetDevice(d == 0 ? dev0_ : dev1_);
    void* p[4] = {nullptr, nullptr, nullptr, nullptr};
    bool ok = true;
    ok = ok && cudaMalloc(&p[0], std::size_t(CR) * 4) == cudaSuccess;
    ok = ok && cudaMalloc(&p[1], std::size_t(CR) * 4) == cudaSuccess;
    ok = ok && cudaMalloc(&p[2], std::size_t(CR) * 4) == cudaSuccess;
    ok = ok && cudaMalloc(&p[3], std::size_t(CR) * S::HIDDEN * 2) == cudaSuccess;
    if (!ok) {
      for (void* q : p)
        if (q) cudaFree(q);
      cudaSetDevice(dev0_);
      throw std::runtime_error("chunk vision scratch alloc");
    }
    for (void* q : p) owned_.push_back({d == 0 ? dev0_ : dev1_, q});
    chunk_[d].pos_t = static_cast<int*>(p[0]);
    chunk_[d].pos_h = static_cast<int*>(p[1]);
    chunk_[d].pos_w = static_cast<int*>(p[2]);
    chunk_[d].vision_rows = static_cast<__nv_bfloat16*>(p[3]);
  }
  cudaSetDevice(dev0_);
}

void Decoder::chunk_inject_vision(int n) {
  if (chunk_slices_.empty()) return;
  for (int d = 0; d < 2; ++d) {
    cudaSetDevice(d == 0 ? dev0_ : dev1_);
    const cudaStream_t st = stream(d);
    ChunkActs& c = chunk_[d];
    for (const vision::qwen3vl::VisionChunkSlice& sl : chunk_slices_) {
      if (sl.count <= 0 || sl.row_in_chunk >= n) continue;
      const int count = std::min(sl.count, n - sl.row_in_chunk);
      chk(cudaMemcpyAsync(c.vision_rows, sl.src_host, std::size_t(count) * S::HIDDEN * 2, cudaMemcpyHostToDevice,
                          st),
          "chunk vision rows in");
      vision::qwen3vl::put_vision_rows(c.vision_rows, count, S::HIDDEN,
                                       c.x + std::size_t(sl.row_in_chunk) * S::HIDDEN, st);
      chk(cudaGetLastError(), "chunk vision rows put");
    }
  }
  cudaSetDevice(dev0_);
}

}  // namespace oblinfer::arch::qwen38
