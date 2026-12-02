// Phase 5 P3b: the wide-chunk trunk step. One call ingests up to kChunkRows teacher-forced tokens
// through every layer with the weight traffic of ONE pass: dense spans run on the prefill-width tile
// GEMM (kernels/prefill, ported in P3a) instead of the per-token GEMV chain, GDN runs through the
// chunk scan (one state read/write per layer, batch_gdn.cu), and the row-wise helpers the batch
// kernels cap at 8 rows run as 8-row sub-block loops. The loops are bitwise-safe by construction:
// gates/gather/norm are per-row stateless, and conv's history pointer advances inside its kernel, so
// chaining 8-row calls equals one wide call position-for-position.
//
// Attention (the 16 full layers) keeps the 8-row sub-block loop: each block stores its cache rows
// before the next block queries them, so a chunk is causal within itself — the sibling pack's exact
// construction, until the flash port replaces it with one tiled pass.
//
// Contract: eager only; positions contiguous; `next` (optional) is the greedy continuation of the
// chunk's LAST row, computed only when requested (intermediate chunks skip the head entirely).
#include "model/decoder.h"

#include "arch/qwen38/kernels/attn/rope_norm.h"
#include "arch/qwen38/kernels/batch/batch_attn.h"
#include "arch/qwen38/kernels/batch/batch_gdn.h"
#include "arch/qwen38/kernels/batch/batch_gemv.h"
#include "arch/qwen38/kernels/prefill/prefill_gemm.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ingine::arch::qwen38 {

using S = Qwen38Shape;
namespace attn = kernels;  // the pack's attention/rope/elementwise kernel aliases (mirrors decoder.cu)

namespace {

void chk(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string("chunk: ") + what + ": " + cudaGetErrorString(status));
}

// The row-wise helpers cap at BATCH_MAX rows; wide calls loop them (rows are independent, or the
// kernel advances its own state — conv — so looping is bitwise-identical to a wide call).
void norm_rows_any(const float* x, const float* w, float* y, int n, int width, float eps,
                   cudaStream_t st) {
  for (int t = 0; t < n; t += kernels::BATCH_MAX) {
    const int rows = std::min(kernels::BATCH_MAX, n - t);
    chk(kernels::rms_norm_rows(x + std::size_t(t) * width, w, y + std::size_t(t) * width, rows, width,
                               eps, st),
        "chunk norm rows");
  }
}

// qwen38-local twin of decoder.cu's file-static gather: [rows, WQGATE] -> contiguous kn/vn blocks.
// Copy-first per the house pattern; extraction waits for a second caller.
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

}  // namespace

namespace {
void dump_layers_chunk(int layer, const float* x, int row0, int rows, int dev, int pitch = S::HIDDEN) {
  const char* pre = std::getenv("QWEN38_CHUNK_DUMP");
  if (!pre || rows <= 0) return;
  std::string nm = std::string(pre) + ".chunk";
  FILE* f = std::fopen(nm.c_str(), "ab");
  if (!f) return;
  std::vector<float> host(std::size_t(rows) * pitch);
  cudaSetDevice(dev);
  cudaDeviceSynchronize();  // streams are non-blocking: a null-stream copy would race the computes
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

bool Decoder::ensure_chunk_scratch(std::string* error) {
  if (chunk_[0].x) return true;
  const int CR = kChunkRows;
  const int WQKV = S::LIN_CONV_DIM + S::LIN_VALUE_DIM_TOT;
  const int WQGATE = Q_PROJ_ROWS + 2 * S::KV_DIM;
  // (nvcc rejects a member-pointer table over a function-local alias — plain macro walk instead.)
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
  CH_AL(qkvz, std::size_t(CR) * WQKV);
  CH_AL(qkv2, std::size_t(CR) * S::LIN_CONV_DIM);
  CH_AL(gq, std::size_t(CR) * LIN_KEY_DIM_TOT);
  CH_AL(gk, std::size_t(CR) * LIN_KEY_DIM_TOT);
  CH_AL(gv, std::size_t(CR) * S::LIN_VALUE_DIM_TOT);
  CH_AL(a, std::size_t(CR) * S::LIN_VALUE_HEADS);
  CH_AL(b, std::size_t(CR) * S::LIN_VALUE_HEADS);
  CH_AL(beta, std::size_t(CR) * S::LIN_VALUE_HEADS);
  CH_AL(g, std::size_t(CR) * S::LIN_VALUE_HEADS);
  CH_AL(gout, std::size_t(CR) * S::LIN_VALUE_DIM_TOT);
  CH_AL(qgate, std::size_t(CR) * WQGATE);
  CH_AL(q, std::size_t(CR) * S::Q_DIM);
  CH_AL(gate, std::size_t(CR) * S::Q_DIM);
  CH_AL(kn, std::size_t(CR) * S::KV_DIM);
  CH_AL(vn, std::size_t(CR) * S::KV_DIM);
  CH_AL(attn, std::size_t(CR) * S::Q_DIM);
  CH_AL(gateup, std::size_t(CR) * 2 * S::INTERMEDIATE);
  CH_AL(inter, std::size_t(CR) * S::INTERMEDIATE);
  CH_AL(logits, std::size_t(CR) * VOCAB);
  // Flash prefill-attention partials: [heads/card, CR, splits] split states (QWEN38_CHUNK_FLASH).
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
  }
#undef CH_AL
  for (int d = 0; d < 2; ++d) {
    use(d);
    void* ip = nullptr;
    void* ai = nullptr;
    if (cudaMalloc(&ip, CR * sizeof(int)) != cudaSuccess || cudaMalloc(&ai, CR * sizeof(int)) != cudaSuccess) {
      if (error) *error = "chunk ids alloc";
      return false;
    }
    owned_.push_back({d == 0 ? dev0_ : dev1_, ip});
    owned_.push_back({d == 0 ? dev0_ : dev1_, ai});
    chunk_[d].ids = static_cast<int*>(ip);
    chunk_[d].argmax = static_cast<int*>(ai);
    void* av = nullptr;
    if (cudaMalloc(&av, CR * sizeof(float)) != cudaSuccess) {
      if (error) *error = "chunk argmax vals alloc";
      return false;
    }
    owned_.push_back({d == 0 ? dev0_ : dev1_, av});
    chunk_[d].argmax_val = static_cast<float*>(av);
  }
  return true;
}

bool Decoder::step_chunk(const int* ids, int n, int pos, int* next, std::string* error) {
  try {
    if (!ids || n < 1 || n > kChunkRows) throw std::runtime_error("step_chunk: bad arguments");
    if (pos < 0 || pos + n > max_pos_) throw std::runtime_error("step_chunk: positions leave the cache");
    if (capturing_) throw std::runtime_error("step_chunk: not while capturing");
    // M4 stage timing (R-20261201-01): QWEN38_CHUNK_TIME=1 wraps the chunk groups in card-0 event
    // pairs; lap() device-syncs, so that run is timing-only (shares are the product, not rates).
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
        // Events must belong to card 0 (stream(0)'s device) or every record below fails with an
        // invalid-resource handle that surfaces at the next chk. Creation inherits the CURRENT
        // device, and the ingest path's currency depends on history length — 117k + CHUNK_TIME
        // died at chunk 2's embed while 8192 passed (2026-12-02). Prime eA too: elapsed() against
        // a never-recorded event is not a defined operation.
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
    if (getenv("QWEN38_CHUNK_MEMDIAG")) {
      for (int d = 0; d < 2; ++d) {
        use(d);
        size_t fre = 0, tot = 0;
        if (cudaMemGetInfo(&fre, &tot) == cudaSuccess)
          std::fprintf(stderr, "[chunk-mem] card%d free=%.2f MiB total=%.2f MiB\n", d, double(fre) / 1048576.0,
                       double(tot) / 1048576.0);
      }
      std::fflush(stderr);
    }
    // step_batch's contract: ensure_batch_scratch is a bare allocator — the CALLER gates it on
    // batch_ready_. Calling it unguarded per chunk leaked 614 MB per call (memdiag, 2026-11-30).
    if (!batch_ready_ && !ensure_batch_scratch(error)) return false;
    if (!ensure_chunk_scratch(error)) return false;
    // GDN head split card constants (plans/20261202_gdn-head-split.md): the GDN stage walks the
    // card block [q_h|k_h|v_h|z_h]; scratch buffers stay full-size (half-4 trims them).
    const bool gs = gdn_split_;
    const int vheads = gs ? S::LIN_VALUE_HEADS / 2 : S::LIN_VALUE_HEADS;
    const int kheads = gs ? LIN_KEY_HEADS / 2 : LIN_KEY_HEADS;
    const int kdim_tot = gs ? LIN_KEY_DIM_TOT / 2 : LIN_KEY_DIM_TOT;
    const int convd = gs ? S::LIN_CONV_DIM / 2 : S::LIN_CONV_DIM;
    const int vdim_tot = gs ? S::LIN_VALUE_DIM_TOT / 2 : S::LIN_VALUE_DIM_TOT;
    const int WQKV = gs ? (S::LIN_CONV_DIM + S::LIN_VALUE_DIM_TOT) / 2
                        : S::LIN_CONV_DIM + S::LIN_VALUE_DIM_TOT;
    const int WQGATE = Q_PROJ_ROWS + 2 * S::KV_DIM;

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
    auto cg = [&](int d, const CgView& m, const float* x, int xs, float* y, int ys, int rows, int rows_n) {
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
      // P3c step 1 -> default flipped 2026-12-02 (route B, D-20261201-02): the fp16-staged mma.sync
      // tiles are the serving default (+32% pp @117k, gates green); QWEN38_CHUNK_MODE=FFMA opts out.
      // =FP4 (route B probe) takes the native nvfp4 block-scaled tiles wherever the weight plane is
      // packed fp4 — the fp8 stages must stay MmaF16 (Fp4Mma rejects other types by contract).
      static const int gemm_mode = [] {
        const char* e = std::getenv("QWEN38_CHUNK_MODE");
        if (e && std::strcmp(e, "FFMA") == 0) return 0;
        if (e && std::strcmp(e, "FP4") == 0) return 2;
        if (e && std::strcmp(e, "FP8") == 0) return 3;  // tested: pp-flat (stages are overhead-bound),
        // tg -6.6% on the tie-choked ses window (E 2.36->2.20: e4m3-staged cache rows shift drafter
        // accept), margins BETTER (0.64/0.91). Kept opt-in; default stays fp16 staging (2d3dce3 lineage).
        return 1;
      }();
      a.mode = !gemm_mode
                 ? kernels::PrefillGemm::Ffma
                 : (gemm_mode == 2 && a.type == kernels::PrefillWeight::Nvfp4)
                       ? kernels::PrefillGemm::Fp4Mma
                       : (gemm_mode == 3 && a.type == kernels::PrefillWeight::Fp8)
                             ? kernels::PrefillGemm::Fp8Mma
                             : kernels::PrefillGemm::MmaF16;
      chk(kernels::prefill_gemm(a, stream(d)), "chunk gemm");
    };

    for (int d = 0; d < 2; ++d) {
      use(d);
      chk(cudaMemcpyAsync(chunk_[d].ids, ids, n * sizeof(int), cudaMemcpyHostToDevice, stream(d)),
          "chunk ids");
      for (int tb = 0; tb < n; tb += kernels::BATCH_MAX) {
        const int rows = std::min(kernels::BATCH_MAX, n - tb);
        chk(kernels::embedding_rows(embed_[d], chunk_[d].ids + tb, chunk_[d].x + std::size_t(tb) * S::HIDDEN,
                                    rows, S::HIDDEN, stream(d)),
            "chunk embed");
      }
    }

    const bool spans_gb = std::getenv("QWEN38_CHUNK_SPANS_GB") != nullptr;   // bisection: gemv spans
    const bool gdn_off = std::getenv("QWEN38_CHUNK_GDN_STEPS") != nullptr;   // bisection: step-form scan
    // P3c -> default flipped 2026-12-02 route B: flash + tensor-core tiles are serving default
    // (pp @117k 179 -> 335 tok/s cumulative); QWEN38_CHUNK_FLASH=0 opts out of both,
    // QWEN38_CHUNK_FLASH_MMA=0 keeps flash but not the tiles.
    static const bool chunk_flash = [] {
      const char* e = std::getenv("QWEN38_CHUNK_FLASH");
      return !(e && e[0] == '0');
    }();
    auto sg = [&](int d, const TpMatmul& m2, const float* x, int xs, float* y, int ys, int rows,
                  int rows_n) {
      // batch-path gb() call with runtime n: the exact primitive step_batch uses (8-row template walk)
      for (int tb = 0; tb < rows_n; tb += kernels::BATCH_MAX)
        gb(d, m2, x + std::size_t(tb) * xs, xs, y + std::size_t(tb) * ys, ys, rows,
           std::min(kernels::BATCH_MAX, rows_n - tb));
    };
    int lin = 0;
    lap(ct.g[0]);  // function entry -> here: embed + feed carry
    for (int l = 0; l < S::LAYERS; ++l) {
      const TpLayer& t = layers_[l];
      const bool full = is_full_layer(l);
      for (int d = 0; d < 2; ++d) {
        use(d);
        norm_rows_any(chunk_[d].x, t.input_norm[d], chunk_[d].h, n, S::HIDDEN, EPS, stream(d));
      }
      if (full) {
        for (int d = 0; d < 2; ++d) {
          use(d);
          spans_gb ? sg(d, t.q_proj, chunk_[d].h, S::HIDDEN, chunk_[d].qgate, WQGATE, Q_PROJ_ROWS, n) : cg(d, view(t.q_proj, d), chunk_[d].h, S::HIDDEN, chunk_[d].qgate, WQGATE, Q_PROJ_ROWS, n);
          spans_gb ? sg(d, t.k_proj, chunk_[d].h, S::HIDDEN, chunk_[d].qgate + Q_PROJ_ROWS, WQGATE, S::KV_DIM, n) : cg(d, view(t.k_proj, d), chunk_[d].h, S::HIDDEN, chunk_[d].qgate + Q_PROJ_ROWS, WQGATE,
             S::KV_DIM, n);
          spans_gb ? sg(d, t.v_proj, chunk_[d].h, S::HIDDEN, chunk_[d].qgate + Q_PROJ_ROWS + S::KV_DIM, WQGATE, S::KV_DIM, n) : cg(d, view(t.v_proj, d), chunk_[d].h, S::HIDDEN,
             chunk_[d].qgate + Q_PROJ_ROWS + S::KV_DIM, WQGATE, S::KV_DIM, n);
        }
        for (int d = 0; d < 2; ++d) {
          use(d);
          round(d, chunk_[d].qgate, n * WQGATE);
        }
        lap(ct.g[1]);  // full: qkv group end
        const int cache = l / FULL_ATTENTION_INTERVAL;
        for (int d = 0; d < 2; ++d) {
          use(d);
          ChunkActs& c = chunk_[d];
          const cudaStream_t st = stream(d);
          chunk_qgate_gather_kernel<<<(n * 2 * S::KV_DIM + 255) / 256, 256, 0, st>>>(
              c.qgate, c.kn, c.vn, n, WQGATE, Q_PROJ_ROWS, S::KV_DIM);
          chk(cudaGetLastError(), "chunk gather k/v");
          attn::SplitQGateArgs sp;
          sp.heads = S::HEADS;
          sp.head_dim = HEAD_DIM;
          for (int j = 0; j < n; ++j) {
            sp.qgate = c.qgate + std::size_t(j) * WQGATE;
            sp.q = c.q + std::size_t(j) * S::Q_DIM;
            sp.gate = c.gate + std::size_t(j) * S::Q_DIM;
            chk(attn::split_q_gate(sp, st), "chunk split");
          }
          kernels::QkNormRopeRowsArgs rope;
          rope.q_weight = t.q_norm[d];
          rope.k_weight = t.k_norm[d];
          rope.eps = EPS;
          for (int tb = 0; tb < n; tb += kernels::BATCH_MAX) {  // capped helper: 8-row sub-blocks
            rope.q = c.q + std::size_t(tb) * S::Q_DIM;
            rope.k = c.kn + std::size_t(tb) * S::KV_DIM;
            rope.pos0 = pos + tb;  // positions advance with the rows, so rope angles stay absolute
            rope.n = std::min(kernels::BATCH_MAX, n - tb);
            chk(kernels::qk_norm_rope_rows(rope, st), "chunk rope");
          }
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
            fa.kv_heads = 2;  // the card's cache rows hold its two KV heads, same window as ba
            fa.kv_head_base = d * 2;
            fa.head_begin = d * (S::HEADS / 2);
            fa.head_count = S::HEADS / 2;
            fa.partial = c.flash_partial;
            fa.splits = kFlashSplits;
            // L4 flip (D-20261130-01 unblocked by slice-2 structural identity, shipped as default
            // 2026-12-02 route B): tensor-core tiles per KV head — the FFMA scan costs ~200x the
            // one-pass KV bytes at depth, it is elementwise-bound. QWEN38_CHUNK_FLASH_MMA=0 opts out.
            static const bool flash_mma = [] {
              const char* e = std::getenv("QWEN38_CHUNK_FLASH_MMA");
              return !(e && e[0] == '0');
            }();
            fa.impl = flash_mma ? kernels::kAttnMma : kernels::kAttnFfma;
            chk(kernels::prefill_attention(fa, st), "chunk flash attention");
          } else {
          for (int tb = 0; tb < n; tb += kernels::BATCH_MAX) {
            const int rows = std::min(kernels::BATCH_MAX, n - tb);
            kernels::BatchAttnArgs ba;
            ba.q = c.q + std::size_t(tb) * S::Q_DIM;
            ba.k_new = c.kn + std::size_t(tb) * S::KV_DIM;
            ba.v_new = c.vn + std::size_t(tb) * S::KV_DIM;
            ba.k_cache = acts_[d].kv_k[cache];
            ba.v_cache = acts_[d].kv_v[cache];
            ba.kv_type_k = kv_type_k_;
            ba.kv_type_v = kv_type_v_;
            ba.out = c.attn + std::size_t(tb) * S::Q_DIM;
            ba.pos0 = pos + tb;
            ba.max_pos = max_pos_;
            ba.head_begin = d * (S::HEADS / 2);
            ba.head_count = S::HEADS / 2;
            ba.kv_heads = 2;
            ba.kv_head_base = d * 2;
            ba.partial = batch_[d].bpartial;
            ba.n = rows;
            ba.splits = kernels::batch_verify_wants_mma(ba) ? attn_splits_deep_ : attn_splits_;
            chk(kernels::batch_attention(ba, st), "chunk attention");
          }
          }
          attn::OutputGateArgs og;
          og.count = (S::HEADS / 2) * HEAD_DIM;
          for (int j = 0; j < n; ++j) {
            og.x = c.attn + std::size_t(j) * S::Q_DIM + std::size_t(d) * (S::HEADS / 2) * HEAD_DIM;
            og.gate = c.gate + std::size_t(j) * S::Q_DIM + std::size_t(d) * (S::HEADS / 2) * HEAD_DIM;
            chk(attn::output_gate(og, st), "chunk outgate");
          }
          spans_gb ? sg(d, t.o_proj, c.attn, S::Q_DIM, c.y, S::HIDDEN, S::HIDDEN, n) : cg(d, view(t.o_proj, d), c.attn, S::Q_DIM, c.y, S::HIDDEN, S::HIDDEN, n);
        }
        for (int d = 0; d < 2; ++d) {
          use(d);
          round(d, chunk_[d].y, n * S::HIDDEN);
        }
      if (std::getenv("QWEN38_CHUNK_DUMP")) dump_layers_chunk(100 + l, chunk_[0].y, pos, n, dev0_);
        lap(ct.g[2]);  // full: attention group end
      } else {
        for (int d = 0; d < 2; ++d) {
          use(d);
          spans_gb ? sg(d, t.in_qkv, chunk_[d].h, S::HIDDEN, chunk_[d].qkvz, WQKV, convd, n) : cg(d, view(t.in_qkv, d), chunk_[d].h, S::HIDDEN, chunk_[d].qkvz, WQKV, convd, n);
          spans_gb ? sg(d, t.in_z, chunk_[d].h, S::HIDDEN, chunk_[d].qkvz + convd, WQKV, vdim_tot, n) : cg(d, view(t.in_z, d), chunk_[d].h, S::HIDDEN, chunk_[d].qkvz + convd, WQKV,
             vdim_tot, n);
        }
        if (!gs) {  // GDN split: qkvz is card-local end to end — the round disappears (plan half-3)
          for (int d = 0; d < 2; ++d) {
            use(d);
            round(d, chunk_[d].qkvz, n * WQKV);
          }
        }
        if (std::getenv("QWEN38_CHUNK_DUMP")) dump_layers_chunk(300 + l, chunk_[0].qkvz, pos, n, dev0_, WQKV);
        lap(ct.g[1]);  // linear: qkv group end
        for (int d = 0; d < 2; ++d) {
          use(d);
          ChunkActs& c = chunk_[d];
          const cudaStream_t st = stream(d);
          for (int tb = 0; tb < n; tb += kernels::BATCH_MAX) {
            const int rows = std::min(kernels::BATCH_MAX, n - tb);
            kernels::Bf16GemvBatchArgs ga;
            ga.w = t.in_a[d];
            ga.x = c.h + std::size_t(tb) * S::HIDDEN;
            ga.y = c.a + std::size_t(tb) * vheads;
            ga.rows = vheads;
            ga.cols = S::HIDDEN;
            ga.n = rows;
            ga.x_stride = S::HIDDEN;
            ga.y_stride = vheads;
            chk(kernels::bf16_gemv_batch(ga, st), "chunk in_a");
            kernels::Bf16GemvBatchArgs gbb;
            gbb.w = t.in_b[d];
            gbb.x = c.h + std::size_t(tb) * S::HIDDEN;
            gbb.y = c.b + std::size_t(tb) * vheads;
            gbb.rows = vheads;
            gbb.cols = S::HIDDEN;
            gbb.n = rows;
            gbb.x_stride = S::HIDDEN;
            gbb.y_stride = vheads;
            chk(kernels::bf16_gemv_batch(gbb, st), "chunk in_b");
          }
          float* hist = acts_[d].conv_state + std::size_t(lin) * (CONV_K - 1) * convd;
          for (int tb = 0; tb < n; tb += kernels::BATCH_MAX) {
            const int rows = std::min(kernels::BATCH_MAX, n - tb);
            kernels::ConvStepsArgs cv;
            cv.x = c.qkvz + std::size_t(tb) * WQKV;
            cv.x_stride = WQKV;
            cv.weight = t.conv_w[d];
            cv.history = hist;
            cv.y = c.qkv2 + std::size_t(tb) * convd;
            cv.conv_dim = convd;
            cv.n = rows;
            cv.snaps = nullptr;
            cv.snap_end = 0;
            chk(kernels::conv_silu_steps(cv, st), "chunk conv");
          }
          for (int tb = 0; tb < n; tb += kernels::BATCH_MAX) {
            const int rows = std::min(kernels::BATCH_MAX, n - tb);
            kernels::GatherQkvRowsArgs gg;
            gg.qkv = c.qkv2 + std::size_t(tb) * convd;
            gg.q = c.gq + std::size_t(tb) * kdim_tot;
            gg.k = c.gk + std::size_t(tb) * kdim_tot;
            gg.v = c.gv + std::size_t(tb) * vdim_tot;
            gg.key_heads = kheads;
            gg.key_dim = LIN_KEY_DIM;
            gg.value_heads = vheads;
            gg.value_dim = LIN_VALUE_DIM;
            gg.rows = rows;
            gg.qkv_stride = convd;
            gg.grouped = false;
            chk(kernels::gather_qkv_rows(gg, st), "chunk gather");
            kernels::GdnGatesRowsArgs gt;
            gt.a = c.a + std::size_t(tb) * vheads;
            gt.b = c.b + std::size_t(tb) * vheads;
            gt.dt_bias = t.dt_bias[d];
            gt.a_log = t.a_log[d];
            gt.beta = c.beta + std::size_t(tb) * vheads;
            gt.g = c.g + std::size_t(tb) * vheads;
            gt.heads = vheads;
            gt.rows = rows;
            chk(kernels::gdn_gates_rows(gt, st), "chunk gates");
          }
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
            // bisection mode: the proven 8-row step form chained (state advances inside each call)
            step.snaps = nullptr;  // the knobs path must zero these too — uninitialized otherwise
            step.snap_end = 0;     // (caused the 1003 illegal-access in the first bisect run)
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
          for (int tb = 0; tb < n; tb += kernels::BATCH_MAX) {
            const int rows = std::min(kernels::BATCH_MAX, n - tb);
            kernels::GatedNormRowsArgs gn;
            gn.x = c.gout + std::size_t(tb) * vdim_tot;
            gn.z = c.qkvz + std::size_t(tb) * WQKV + convd;
            gn.z_stride = WQKV;
            gn.weight = t.gdn_norm[d];
            gn.heads = vheads;
            gn.v_dim = LIN_VALUE_DIM;
            gn.rows = rows;
            gn.eps = EPS;
            chk(kernels::gated_norm_rows(gn, st), "chunk gated norm");
          }
          spans_gb ? sg(d, t.out_proj, c.gout, vdim_tot, c.y, S::HIDDEN, S::HIDDEN, n) : cg(d, view(t.out_proj, d), c.gout, vdim_tot, c.y, S::HIDDEN, S::HIDDEN, n);
        }
        for (int d = 0; d < 2; ++d) {
          use(d);
          round(d, chunk_[d].y, n * S::HIDDEN);
        }
        lap(ct.g[3]);  // linear: gdn group end
        ++lin;
      }
      for (int d = 0; d < 2; ++d) {
        use(d);
        ChunkActs& c = chunk_[d];
        // one n*HIDDEN axpy == n row axpys on contiguous slabs, bitwise (M6, L6 review)
        chk(attn::axpy(c.x, c.y, 1.0f, std::size_t(n) * S::HIDDEN, stream(d)),
            "chunk attn residual");
        norm_rows_any(c.x, t.post_norm[d], c.h2, n, S::HIDDEN, EPS, stream(d));
      }
      for (int d = 0; d < 2; ++d) {
        use(d);
        // R2 output-split gate/up: local row-halves at pitch INTERMEDIATE; no gateup round.
        const int ihalf = S::INTERMEDIATE / 2;
        spans_gb ? sg(d, t.gate, chunk_[d].h2, S::HIDDEN, chunk_[d].gateup, S::INTERMEDIATE, ihalf, n) : cg(d, view(t.gate, d), chunk_[d].h2, S::HIDDEN, chunk_[d].gateup, S::INTERMEDIATE,
           ihalf, n);
        spans_gb ? sg(d, t.up, chunk_[d].h2, S::HIDDEN, chunk_[d].gateup + ihalf, S::INTERMEDIATE, ihalf, n) : cg(d, view(t.up, d), chunk_[d].h2, S::HIDDEN, chunk_[d].gateup + ihalf,
           S::INTERMEDIATE, ihalf, n);
      }
      for (int d = 0; d < 2; ++d) {
        use(d);
        ChunkActs& c = chunk_[d];
        const cudaStream_t st = stream(d);
        const int ihalf = S::INTERMEDIATE / 2;
        for (int j = 0; j < n; ++j)
          chk(attn::silu_mul(c.inter + std::size_t(j) * S::INTERMEDIATE + d * ihalf,
                             c.gateup + std::size_t(j) * S::INTERMEDIATE,
                             c.gateup + std::size_t(j) * S::INTERMEDIATE + ihalf,
                             ihalf, st),
              "chunk silu");
        spans_gb ? sg(d, t.down, c.inter, S::INTERMEDIATE, c.y, S::HIDDEN, S::HIDDEN, n) : cg(d, view(t.down, d), c.inter, S::INTERMEDIATE, c.y, S::HIDDEN, S::HIDDEN, n);
      }
      for (int d = 0; d < 2; ++d) {
        use(d);
        round(d, chunk_[d].y, n * S::HIDDEN);
      }
      for (int d = 0; d < 2; ++d) {
        use(d);
        // one n*HIDDEN axpy == n row axpys on contiguous slabs, bitwise (M6, L6 review)
        chk(attn::axpy(chunk_[d].x, chunk_[d].y, 1.0f, std::size_t(n) * S::HIDDEN, stream(d)),
            "chunk mlp residual");
      }
      if (std::getenv("QWEN38_CHUNK_DUMP")) dump_layers_chunk(l, chunk_[0].x, pos, n, dev0_);
      lap(ct.g[4]);  // mlp group end
    }

    for (int d = 0; d < 2; ++d) {
      use(d);
      norm_rows_any(chunk_[d].x, final_norm_[d], chunk_[d].h, n, S::HIDDEN, EPS, stream(d));
    }
    if (next) {
      for (int d = 0; d < 2; ++d) {
        use(d);
        const cudaStream_t st = stream(d);
        for (int tb = 0; tb < n; tb += kernels::BATCH_MAX) {
          const int rows = std::min(kernels::BATCH_MAX, n - tb);
          kernels::Nvfp4GemvBatchArgs g;
          g.w = head_.w[d];
          g.scales = head_.s[d];
          g.scale = head_.scale;
          g.x = chunk_[d].h + std::size_t(tb) * S::HIDDEN;
          g.y = chunk_[d].logits + std::size_t(tb) * head_.rows[d];
          g.rows = head_.rows[d];
          g.cols = S::HIDDEN;
          g.n = rows;
          g.y_stride = head_.rows[d];
          chk(kernels::nvfp4_gemv_batch(g, st), "chunk head");
          chk(kernels::argmax_rows(chunk_[d].logits + std::size_t(tb) * head_.rows[d], rows,
                                   head_.rows[d], chunk_[d].argmax + tb, chunk_[d].argmax_val + tb, st),
              "chunk argmax");
        }
        // Only the LAST row's continuation is the contract — copy that one entry, not the whole 64-row
        // argmax array (the pinned next_host block is sized 2 x kBatchMax ints; a wide copy overflowed
        // it — "chunk next ids: invalid argument", 2026-11-30).
        chk(cudaMemcpyAsync(batch_[d].next_host, chunk_[d].argmax + (n - 1), sizeof(int),
                            cudaMemcpyDeviceToHost, st),
            "chunk next ids");
        chk(cudaMemcpyAsync(batch_[d].next_val_host, chunk_[d].argmax_val + (n - 1), sizeof(float),
                            cudaMemcpyDeviceToHost, st),
            "chunk next vals");
      }
      chk(cudaStreamSynchronize(s0_), "chunk sync 0");
      chk(cudaSetDevice(dev1_), "chunk sync device");
      chk(cudaStreamSynchronize(s1_), "chunk sync 1");
      chk(cudaSetDevice(dev0_), "chunk restore device");
      const int win = batch_[1].next_val_host[0] > batch_[0].next_val_host[0] ? 1 : 0;
      *next = batch_[win].next_host[0] + (win ? head_.rows[0] : 0);
    }
    lap(ct.g[5]);  // head group end (was after `return true` — never recorded, L6 review 2026-12-01)
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

}  // namespace ingine::arch::qwen38
