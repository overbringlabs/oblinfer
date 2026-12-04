#include "arch/qwen38/model/mtp.h"

#include <algorithm>
#include <cstdlib>
#include <exception>

#include "arch/qwen38/kernels/batch/batch_gemv.h"
#include "arch/qwen38/kernels/attn/rope_norm.h"
#include "arch/qwen38/kernels/prefill/prefill_gemm.h"
#include "arch/qwen38/model/decoder.h"
#include "kernels/dense/dense_ops.h"
#include "vision/qwen3vl/kernels.h"
#include "vision/qwen3vl/mrope.h"

namespace oblinfer::arch::qwen38 {
namespace {

// The same alias map the step TU uses: the pack's attention/elementwise copy, the shared dense and
// quant GEMV units, and this pack's batch kernels for the chain head.
namespace attn = kernels;
namespace dense = ::oblinfer::kernels::dense;
using S = Qwen38Shape;

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

void* alloc_on(int dev, std::size_t bytes) {
  check(cudaSetDevice(dev), "drafter alloc device");
  void* p = nullptr;
  check(cudaMalloc(&p, bytes), "drafter alloc");
  return p;
}

}  // namespace

MtpDrafter::~MtpDrafter() { release(); }

void MtpDrafter::release() {
  if (!dec_) return;
  const int devs[2] = {dec_->dev0_, dec_->dev1_};
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(devs[d]), "drafter free device");
    void* ps[] = {span_[d].hrows, span_[d].logits, span_[d].ids, span_[d].vals, span_[d].kv_k,
                  span_[d].kv_v, span_[d].snap_k, span_[d].snap_v,
                  span_[d].fe, span_[d].fx, span_[d].fn, span_[d].fq};
    for (void* p : ps) {
      if (p) cudaFree(p);
    }
    span_[d] = PerSpan{};
  }
  if (fill_pos_[0] || fill_pos_[1] || fill_rows_[0] || fill_rows_[1]) {
    for (int d = 0; d < 2; ++d) {
      check(cudaSetDevice(devs[d]), "drafter free vision staging");
      if (fill_pos_[d]) cudaFree(fill_pos_[d]);
      if (fill_rows_[d]) cudaFree(fill_rows_[d]);
      fill_pos_[d] = nullptr;
      fill_rows_[d] = nullptr;
    }
  }
  if (ids_pinned_) {
    check(cudaSetDevice(devs[0]), "drafter free pinned");
    cudaFreeHost(ids_pinned_);
    cudaFreeHost(vals_pinned_);
    ids_pinned_ = nullptr;
    vals_pinned_ = nullptr;
  }
  dec_ = nullptr;
  max_pos_ = 0;
}

bool MtpDrafter::init(Decoder& dec, int max_pos, std::string* error) {
  if (!dec.arena_) {
    *error = "MtpDrafter: decoder not initialized";
    return false;
  }
  if (max_pos < 4 || max_pos > dec.max_pos_) {
    *error = "MtpDrafter: max_pos outside the decoder cache";
    return false;
  }
  dec_ = &dec;
  max_pos_ = max_pos;
  try {
    for (int d = 0; d < 2; ++d) {
      const int dev = d == 0 ? dec.dev0_ : dec.dev1_;
      PerSpan& sp = span_[d];
      sp.hrows = static_cast<float*>(alloc_on(dev, std::size_t(kChainMax) * S::HIDDEN * 4));
      sp.logits = static_cast<float*>(alloc_on(dev, std::size_t(kChainMax) * std::size_t(dec.head_.rows[d]) * 4));
      sp.ids = static_cast<int*>(alloc_on(dev, std::size_t(kChainMax) * sizeof(int)));
      sp.vals = static_cast<float*>(alloc_on(dev, std::size_t(kChainMax) * sizeof(float)));
      // The serving cache types on the drafter planes too: 258k BF16 would OOM the spec pass, and
      // the trunk never reads these rows, so its q8_0-K/q4_0-V precision is the drafter's too.
      sp.kb_bytes = attn::kv_cache_bytes(attn::KvType::Q8_0, max_pos, 2);
      sp.vb_bytes = attn::kv_cache_bytes(attn::KvType::Q4_0, max_pos, 2);
      sp.kv_k = alloc_on(dev, sp.kb_bytes);
      sp.kv_v = alloc_on(dev, sp.vb_bytes);
      check(cudaMemset(sp.kv_k, 0, sp.kb_bytes), "mtp k plane clear");
      check(cudaMemset(sp.kv_v, 0, sp.vb_bytes), "mtp v plane clear");
      // Row-window snapshot buffers: whole-plane copies doubled the 258k drafter budget (measured
      // OOM). A position row is 512 values-bytes (q8_0 K) / 256 (q4_0 V) plus 32 scale bytes.
      sp.vrow[0] = 2 * HEAD_DIM;                       // q8_0: one byte per value
      sp.vrow[1] = HEAD_DIM;                           // q4_0: half a byte
      sp.voff[0] = sp.vrow[0] * std::size_t(max_pos);  // scales follow the values array
      sp.voff[1] = sp.vrow[1] * std::size_t(max_pos);
      sp.snap_k = static_cast<unsigned char*>(alloc_on(dev, std::size_t(kChainMax) * (sp.vrow[0] + 32)));
      sp.snap_v = static_cast<unsigned char*>(alloc_on(dev, std::size_t(kChainMax) * (sp.vrow[1] + 32)));
      // P1 fill scratch: four tile-row buffers, sized by the fill width.
      sp.fe = static_cast<float*>(alloc_on(dev, std::size_t(kMtpFill) * S::HIDDEN * 4));
      sp.fx = static_cast<float*>(alloc_on(dev, std::size_t(kMtpFill) * S::HIDDEN * 4));
      sp.fn = static_cast<float*>(alloc_on(dev, std::size_t(kMtpFill) * S::HIDDEN * 4));
      sp.fq = static_cast<float*>(alloc_on(dev, std::size_t(kMtpFill) * (Q_PROJ_ROWS + 2 * S::KV_DIM) * 4));
    }
    check(cudaSetDevice(dec.dev0_), "drafter pinned device");
    check(cudaMallocHost((void**)&ids_pinned_, 2 * kChainMax * sizeof(int)), "drafter pinned ids");
    check(cudaMallocHost((void**)&vals_pinned_, 2 * kChainMax * sizeof(float)), "drafter pinned vals");
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    release();
    return false;
  }
}

// The chain driver. Six card phases between five round pairs per row, in the main step's pairing:
// each phase runs d=0 then d=1, then the round runs d=0 then d=1, so the two cards' calls of one
// logical round are consecutive (round() keys the slot on the pair index of its call sequence).
// The first draft of this function ran a whole card forward before the peer's and deadlocked the
// ring exactly as predicted: 600 s of GPU spin, timeout-KILL, no host error (2026-11-28).

void MtpDrafter::enter_card(int d, int token, const float* const* hidden0, int i) {
  Decoder& dec = *dec_;
  dec.use(d);
  Decoder::Acts& a = dec.acts_[d];
  PerSpan& sp = span_[d];
  const cudaStream_t st = dec.stream(d);
  const float* hidden_in = i == 0 ? hidden0[d] : sp.hrows + std::size_t(i - 1) * S::HIDDEN;
  // Span 0 owns the fc's embedding columns, span 1 the hidden columns — each half multiplies its
  // own pre-normed input and the round sums the pair into the residual stream, so the fc takes the
  // local half as its input base instead of the trunk matmul's span_begin offset.
  if (d == 0) {
    check(dense::embedding_row(dec.embed_[d], token, a.qkv2, S::HIDDEN, st), "mtp embed");
    check(dense::rms_norm(a.qkv2, dec.mtp_.pre_fc_embedding[d], a.h, S::HIDDEN, EPS, st), "mtp pre-norm e");
    dec.mtp_gemv(d, dec.mtp_.fc, a.h, a.x, S::HIDDEN, true);
  } else {
    check(dense::rms_norm(hidden_in, dec.mtp_.pre_fc_hidden[d], a.h2, S::HIDDEN, EPS, st), "mtp pre-norm h");
    dec.mtp_gemv(d, dec.mtp_.fc, a.h2, a.x, S::HIDDEN, true);
  }
}

void MtpDrafter::qkv_card(int d, int i) {
  Decoder& dec = *dec_;
  dec.use(d);
  Decoder::Acts& a = dec.acts_[d];
  const Decoder::TpLayer& t = dec.layers_[S::LAYERS];
  const cudaStream_t st = dec.stream(d);
  constexpr int QPR = Q_PROJ_ROWS / 2;
  constexpr int KVD = S::KV_DIM / 2;
  check(dense::rms_norm(a.x, t.input_norm[d], a.h, S::HIDDEN, EPS, st), "mtp input norm");
  dec.mtp_gemv(d, t.q_proj, a.h, a.qgate, QPR);
  dec.mtp_gemv(d, t.k_proj, a.h, a.qgate + QPR, KVD);
  dec.mtp_gemv(d, t.v_proj, a.h, a.qgate + QPR + KVD, KVD);
  (void)i;
}

void MtpDrafter::mixer_card(int d, int i, int pos) {
  Decoder& dec = *dec_;
  dec.use(d);
  Decoder::Acts& a = dec.acts_[d];
  PerSpan& sp = span_[d];
  const Decoder::TpLayer& t = dec.layers_[S::LAYERS];
  const cudaStream_t st = dec.stream(d);
  constexpr int QPR = Q_PROJ_ROWS / 2;
  constexpr int KVD = S::KV_DIM / 2;
  constexpr int QH = S::HEADS / 2;
  constexpr int KVH = S::KV_HEADS / 2;

  attn::SplitQGateArgs split;
  split.qgate = a.qgate;
  split.q = a.q;
  split.gate = a.gate;
  split.heads = QH;
  split.head_dim = HEAD_DIM;
  check(attn::split_q_gate(split, st), "mtp split q/gate");

  attn::NormRopeArgs rope;
  rope.q = a.q;
  rope.k = a.qgate + QPR;
  rope.q_weight = t.q_norm[d];
  rope.k_weight = t.k_norm[d];
  rope.pos = pos + i + rope_delta_;  // draft angle position; the cache slot stays pos + i (da.pos)
  rope.eps = EPS;
  rope.q_heads = QH;
  rope.kv_heads = KVH;
  check(attn::qk_norm_rope(rope, st), "mtp norm rope");

  attn::DecodeAttnArgs da;
  da.q = a.q;
  da.k_new = a.qgate + QPR;
  da.v_new = a.qgate + QPR + KVD;
  da.k_cache = sp.kv_k;
  da.v_cache = sp.kv_v;
  da.kv_type_k = attn::KvType::Q8_0;
  da.kv_type_v = attn::KvType::Q4_0;
  da.out = a.attn;
  da.pos = pos + i;
  da.max_pos = max_pos_;
  da.head_begin = d * QH;
  da.head_count = QH;
  da.kv_heads = KVH;
  da.kv_head_base = d * KVH;
  da.q_stride_heads = QH;
  da.kv_stride_heads = KVH;
  da.partial = nullptr;
  da.splits = 0;
  check(attn::decode_kv_store(da, st), "mtp kv store");
  da.splits = dec.splits_at(pos + i);
  da.partial = a.partial;
  check(attn::decode_split(da, da.splits, st), "mtp attn split");
  check(attn::decode_combine(da, st), "mtp attn combine");

  attn::OutputGateArgs gate;
  gate.x = a.attn;
  gate.gate = a.gate;
  gate.count = QH * HEAD_DIM;
  check(attn::output_gate(gate, st), "mtp output gate");

  dec.mtp_gemv(d, t.o_proj, a.attn, a.y, S::HIDDEN);
}

void MtpDrafter::post_card(int d, int i) {
  (void)i;
  Decoder& dec = *dec_;
  dec.use(d);
  Decoder::Acts& a = dec.acts_[d];
  const Decoder::TpLayer& t = dec.layers_[S::LAYERS];
  const cudaStream_t st = dec.stream(d);
  check(attn::axpy(a.x, a.y, 1.0f, S::HIDDEN, st), "mtp attention residual");
  check(dense::rms_norm(a.x, t.post_norm[d], a.h2, S::HIDDEN, EPS, st), "mtp post norm");
  const int ihalf = S::INTERMEDIATE / 2;  // R2: gate/up output-split, card owns its row half
  dec.mtp_gemv(d, t.gate, a.h2, a.gateup, ihalf);
  dec.mtp_gemv(d, t.up, a.h2, a.gateup + ihalf, ihalf);
}

void MtpDrafter::down_card(int d, int i) {
  (void)i;
  Decoder& dec = *dec_;
  dec.use(d);
  Decoder::Acts& a = dec.acts_[d];
  const Decoder::TpLayer& t = dec.layers_[S::LAYERS];
  const cudaStream_t st = dec.stream(d);
  const int ihalf = S::INTERMEDIATE / 2;
  check(attn::silu_mul(a.inter + d * ihalf, a.gateup, a.gateup + ihalf, ihalf, st), "mtp silu");
  dec.mtp_gemv(d, t.down, a.inter, a.y, S::HIDDEN);
}

void MtpDrafter::close_card(int d, int i) {
  Decoder& dec = *dec_;
  dec.use(d);
  Decoder::Acts& a = dec.acts_[d];
  PerSpan& sp = span_[d];
  const cudaStream_t st = dec.stream(d);
  check(attn::axpy(a.x, a.y, 1.0f, S::HIDDEN, st), "mtp mlp residual");
  // h' for this row: normed, fp32, ready for the batched head and the next row's hidden input.
  check(dense::rms_norm(a.x, dec.mtp_.norm[d], sp.hrows + std::size_t(i) * S::HIDDEN, S::HIDDEN, EPS, st),
        "mtp out norm");
}

// Row-window snapshot/restore for speculative rollback: a rejected round's chain leaves
// wrong-token rows inside every later query's causal window; rewriting them from the pre-round
// state bounds the damage to positions the next round legitimately owns. Rows: 2 heads x HEAD_DIM
// bf16 each plane.
// Row-window snapshot/restore per plane: values rows [pos, pos+n) at the plane base, their scale
// rows at voff + pos*32 — two compact D2D copies each, ~2 KB total. snap_pos binds the window to a
// round; a restore for a different round is a no-op.
bool MtpDrafter::fill_cache_batch(const int* tokens, const float* hidden, int n, int pos, std::string* error,
                                  const std::int32_t* pos_t, const std::int32_t* pos_h, const std::int32_t* pos_w,
                                  std::span<const vision::qwen3vl::VisionChunkSlice> vision_slices) {
  if (!dec_) {
    *error = "MtpDrafter: not initialised";
    return false;
  }
  if (!tokens || !hidden || n < 1 || n > kMtpFill * 64) {
    *error = "MtpDrafter: bad fill call";
    return false;
  }
  if ((pos_t == nullptr) != (pos_h == nullptr) || (pos_t == nullptr) != (pos_w == nullptr)) {
    *error = "MtpDrafter: pos_t/pos_h/pos_w must be given together";
    return false;
  }
  if (pos < 0 || pos + n > max_pos_) {
    *error = "MtpDrafter: positions outside the drafter cache";
    return false;
  }
  // With vision_slices the placeholder ids are legal: they embed as the vision token row and the caller's
  // slices then replace those rows with the tower's features (text runs never see negatives).
  for (int i = 0; i < n; ++i) {
    if (!vision_slices.empty() && tokens[i] < 0) continue;
    if (tokens[i] < 0 || tokens[i] >= VOCAB) {
      *error = "MtpDrafter: fill token outside the vocabulary";
      return false;
    }
  }
  Decoder& dec = *dec_;
  const Decoder::TpLayer& t = dec.layers_[S::LAYERS];
  constexpr int KVD = S::KV_DIM / 2;
  constexpr int KVH = S::KV_HEADS / 2;
  constexpr int WKV = 2 * KVD;
  std::vector<int> safe_ids;
  try {
    if (!vision_slices.empty() || pos_t) {
      for (int d = 0; d < 2; ++d) {
        if (!fill_pos_[d]) {
          dec.use(d);
          check(cudaMalloc(reinterpret_cast<void**>(&fill_pos_[d]), std::size_t(3) * kMtpFill * 64 * sizeof(int)),
                "mtp fill pos staging");
          check(cudaMalloc(reinterpret_cast<void**>(&fill_rows_[d]),
                           std::size_t(kMtpFill * 64) * S::HIDDEN * 2),
                "mtp fill row staging");
        }
      }
      dec.use(0);
    }
    if (pos_t) {
      // The kernel reads device arrays: stage the window's 3 axes per span once.
      const std::size_t ab = std::size_t(n) * sizeof(int);
      for (int d = 0; d < 2; ++d) {
        dec.use(d);
        const cudaStream_t st = dec.stream(d);
        check(cudaMemcpyAsync(fill_pos_[d], pos_t, ab, cudaMemcpyHostToDevice, st), "mtp fill pos t");
        check(cudaMemcpyAsync(fill_pos_[d] + kMtpFill * 64, pos_h, ab, cudaMemcpyHostToDevice, st), "mtp fill pos h");
        check(cudaMemcpyAsync(fill_pos_[d] + 2 * kMtpFill * 64, pos_w, ab, cudaMemcpyHostToDevice, st),
              "mtp fill pos w");
      }
      dec.use(0);
    }
    if (!vision_slices.empty()) {
      safe_ids.assign(tokens, tokens + n);
      for (int& v : safe_ids)
        if (v < 0) v = int(IMAGE_TOKEN_ID);
      tokens = safe_ids.data();
    }
    // Diagnostic knob: QWEN38_FILL_TILE=1 forces scalar-width tiles, isolating batched-kernel stride
    // effects from the per-row math (localization for the prefill11 plane gate).
    const char* env_tile = std::getenv("QWEN38_FILL_TILE");
    if ((n >= 32 || pos_t) && !env_tile) {
      if (!dec.ensure_chunk_scratch(error)) return false;
      const kernels::PrefillWeight wt =
          dec.mtp_fp8_ ? kernels::PrefillWeight::Fp8 : kernels::PrefillWeight::Bf16;
      for (int d = 0; d < 2; ++d) {
        dec.use(d);
        auto& c = dec.chunk_[d];
        const cudaStream_t st = dec.stream(d);
        if (d == 0) {
          check(cudaMemcpyAsync(c.ids, tokens, std::size_t(n) * sizeof(int), cudaMemcpyHostToDevice, st),
                "mtp fill wide ids");
          check(kernels::embedding_rows(dec.embed_[0], c.ids, c.h, n, S::HIDDEN, st), "mtp fill wide embed");
          // Vision windows: overwrite the placeholder embedding rows with the tower's features (the
          // slice rows are relative to this window; d == 0 owns the embedding half).
          for (const vision::qwen3vl::VisionChunkSlice& sl : vision_slices) {
            const int begin = std::max(0, sl.row_in_chunk);
            const int end = std::min(n, sl.row_in_chunk + sl.count);
            if (end <= begin) continue;
            check(cudaMemcpyAsync(fill_rows_[0], sl.src_host + std::size_t(begin - sl.row_in_chunk) * S::HIDDEN,
                                  std::size_t(end - begin) * S::HIDDEN * 2, cudaMemcpyHostToDevice, st),
                  "mtp fill vision rows");
            vision::qwen3vl::put_vision_rows(fill_rows_[0], end - begin, S::HIDDEN,
                                             c.h + std::size_t(begin) * S::HIDDEN, st);
            check(cudaGetLastError(), "mtp fill vision rows put");
          }
          check(kernels::rms_norm_rows(c.h, dec.mtp_.pre_fc_embedding[0], c.h, n, S::HIDDEN, EPS, st),
                "mtp fill wide pre-norm e");
        } else {
          check(kernels::rms_norm_rows(hidden, dec.mtp_.pre_fc_hidden[1], c.h, n, S::HIDDEN, EPS, st),
                "mtp fill wide pre-norm h");
        }
        check(kernels::prefill_stage_f16(c.h, c.a_stage, n, dec.mtp_.fc.span_cols, S::HIDDEN, st),
              "mtp fill wide stage fc");
        kernels::PrefillGemmArgs g;
        g.w = dec.mtp_.fc.w[d];
        g.scale = dec.mtp_.fc.scale;
        g.x = c.h;
        g.y = c.y;
        g.rows = S::HIDDEN;
        g.cols = dec.mtp_.fc.span_cols;
        g.m = n;
        g.x_stride = S::HIDDEN;
        g.y_stride = S::HIDDEN;
        g.type = wt;
        g.mode = kernels::PrefillGemm::MmaF16;
        g.a_staged = c.a_stage;
        check(kernels::prefill_gemm(g, st), "mtp fill wide fc");
      }
      dec.round_chunk_pair(dec.chunk_[0].y, dec.chunk_[1].y, n * S::HIDDEN);
      for (int d = 0; d < 2; ++d) {
        PerSpan& sp = span_[d];
        dec.use(d);
        auto& c = dec.chunk_[d];
        const cudaStream_t st = dec.stream(d);
        check(kernels::rms_norm_rows(c.y, t.input_norm[d], c.h2, n, S::HIDDEN, EPS, st), "mtp fill wide norm");
        const bool shared_stage =
            (t.k_proj.span_begin[d] == t.v_proj.span_begin[d] && t.k_proj.span_cols == t.v_proj.span_cols);
        if (shared_stage) {
          check(kernels::prefill_stage_f16(c.h2 + t.k_proj.span_begin[d], c.a_stage, n, t.k_proj.span_cols, S::HIDDEN,
                                           st),
                "mtp fill wide stage kv");
        }
        auto run_kv = [&](const Decoder::TpMatmul& m, float* dst, const char* what) {
          kernels::PrefillGemmArgs g;
          g.w = m.w[d];
          g.scale = m.scale;
          g.x = c.h2 + m.span_begin[d];
          g.y = dst;
          g.rows = KVD;
          g.cols = m.span_cols;
          g.m = n;
          g.x_stride = S::HIDDEN;
          g.y_stride = KVD;
          g.type = wt;
          g.mode = kernels::PrefillGemm::MmaF16;
          if (shared_stage) g.a_staged = c.a_stage;
          check(kernels::prefill_gemm(g, st), what);
        };
        run_kv(t.k_proj, c.kn, "mtp fill wide k");
        run_kv(t.v_proj, c.vn, "mtp fill wide v");
        kernels::QkNormRopeRowsArgs rp;
        rp.q = c.q;
        rp.k = c.kn;
        rp.q_weight = t.q_norm[d];
        rp.k_weight = t.k_norm[d];
        rp.pos0 = pos;
        rp.n = n;
        rp.eps = EPS;
        rp.q_heads = 0;
        rp.kv_heads = KVH;
        rp.pos_t = pos_t ? fill_pos_[d] : nullptr;
        rp.pos_h = pos_t ? fill_pos_[d] + kMtpFill * 64 : nullptr;
        rp.pos_w = pos_t ? fill_pos_[d] + 2 * kMtpFill * 64 : nullptr;
        check(kernels::qk_norm_rope_rows(rp, st), "mtp fill wide rope");
        kernels::PrefillAttnArgs fa;
        fa.q = c.q;
        fa.k_new = c.kn;
        fa.v_new = c.vn;
        fa.k_cache = sp.kv_k;
        fa.v_cache = sp.kv_v;
        fa.kv_type_k = attn::KvType::Q8_0;
        fa.kv_type_v = attn::KvType::Q4_0;
        fa.out = c.attn;
        fa.pos0 = pos;
        fa.n = n;
        fa.max_pos = max_pos_;
        fa.kv_heads = KVH;
        fa.kv_head_base = d * KVH;
        fa.head_begin = d * (S::HEADS / 2);
        fa.head_count = S::HEADS / 2;
        fa.q_stride_heads = S::HEADS / 2;
        fa.kv_stride_heads = KVH;
        check(kernels::prefill_attention_store(fa, st), "mtp fill wide store");
      }
      for (int d = 0; d < 2; ++d) {
        dec.use(d);
        check(cudaStreamSynchronize(dec.stream(d)), "mtp fill wide drain");
      }
      dec.use(0);
      return true;
    }
    int fill_tile = kMtpFill;
    if (env_tile) {
      const int v = std::atoi(env_tile);
      if (v >= 1 && v <= kMtpFill) fill_tile = v;
    }
    for (int done = 0; done < n; done += fill_tile) {
      const int tile = std::min(fill_tile, n - done);
      // fc inputs, per span: card 0 pre-norms the embedding rows, card 1 the shifted trunk residuals
      // (hidden row i = the residual at pos+done+i-1, exactly what enter_card would feed row i's hidden
      // half). Both land in the span's fe rows, so the fc call below is one shape.
      for (int d = 0; d < 2; ++d) {
        PerSpan& sp = span_[d];
        dec.use(d);
        const cudaStream_t st = dec.stream(d);
        if (d == 0) {
          for (int i = 0; i < tile; ++i)
            check(dense::embedding_row(dec.embed_[0], tokens[done + i], sp.fe + std::size_t(i) * S::HIDDEN,
                                       S::HIDDEN, st),
                  "mtp fill embed");
          check(kernels::rms_norm_rows(sp.fe, dec.mtp_.pre_fc_embedding[0], sp.fe, tile, S::HIDDEN, EPS, st),
                "mtp fill pre-norm e");
        } else {
          check(kernels::rms_norm_rows(hidden + std::size_t(done) * S::HIDDEN, dec.mtp_.pre_fc_hidden[1], sp.fe,
                                      tile, S::HIDDEN, EPS, st),
                "mtp fill pre-norm h");
        }
        // fc at tile width, the same formats mtp_gemv picks per row (fp8 planes when QWEN38_MTP_FP8=1,
        // bf16 otherwise); local inputs, so no span shift: fe rows are already the span's half.
        if (dec.mtp_fp8_) {
          kernels::Fp8GemvBatchArgs g;
          g.w = dec.mtp_.fc.w[d];
          g.scale = dec.mtp_.fc.scale;
          g.x = sp.fe;
          g.y = sp.fx;
          g.rows = S::HIDDEN;
          g.cols = dec.mtp_.fc.span_cols;
          g.n = tile;
          g.x_stride = S::HIDDEN;
          g.y_stride = S::HIDDEN;
          check(kernels::fp8_gemv_batch(g, st), "mtp fill fc fp8");
        } else {
          kernels::Bf16GemvBatchArgs g;
          g.w = reinterpret_cast<const __nv_bfloat16*>(dec.mtp_.fc.w[d]);
          g.x = sp.fe;
          g.y = sp.fx;
          g.rows = S::HIDDEN;
          g.cols = dec.mtp_.fc.span_cols;
          g.n = tile;
          g.x_stride = S::HIDDEN;
          g.y_stride = S::HIDDEN;
          check(kernels::bf16_gemv_batch(g, st), "mtp fill fc bf16");
        }
      }
      for (int d = 0; d < 2; ++d) {
        dec.use(d);
        dec.round(d, span_[d].fx, tile * S::HIDDEN);  // the fc's pair sum, same round the chain runs
      }
      // QGate Output head split: k_proj and v_proj are card-local, and fill_cache_batch ONLY stores
      // K/V into the drafter cache — q_proj, fq allreduce, and split_q_gate are all skipped!
      for (int d = 0; d < 2; ++d) {
        PerSpan& sp = span_[d];
        dec.use(d);
        Decoder::Acts& a = dec.acts_[d];
        const cudaStream_t st = dec.stream(d);
        check(kernels::rms_norm_rows(sp.fx, t.input_norm[d], sp.fn, tile, S::HIDDEN, EPS, st), "mtp fill norm");
        auto mbatch = [&](const Decoder::TpMatmul& m, float* y, int yoff, int rows) {
          const float* xr = sp.fn + m.span_begin[d];
          if (dec.mtp_fp8_) {
            kernels::Fp8GemvBatchArgs g;
            g.w = m.w[d];
            g.scale = m.scale;
            g.x = xr;
            g.y = y + yoff;
            g.rows = rows;
            g.cols = m.span_cols;
            g.n = tile;
            g.x_stride = S::HIDDEN;
            g.y_stride = WKV;
            check(kernels::fp8_gemv_batch(g, st), "mtp fill kv fp8");
          } else {
            kernels::Bf16GemvBatchArgs g;
            g.w = reinterpret_cast<const __nv_bfloat16*>(m.w[d]);
            g.x = xr;
            g.y = y + yoff;
            g.rows = rows;
            g.cols = m.span_cols;
            g.n = tile;
            g.x_stride = S::HIDDEN;
            g.y_stride = WKV;
            check(kernels::bf16_gemv_batch(g, st), "mtp fill kv bf16");
          }
        };
        // Store k rows in sp.fq[0..tile*KVD) and v rows in sp.fq[tile*KVD..2*tile*KVD) contiguous!
        mbatch(t.k_proj, sp.fq, 0, KVD);
        mbatch(t.v_proj, sp.fq, KVD, KVD);
        for (int i = 0; i < tile; ++i) {
          float* krow = sp.fq + std::size_t(i) * WKV;
          float* vrow = krow + KVD;
          attn::NormRopeArgs rp;
          rp.q = a.q;
          rp.k = krow;
          rp.q_weight = t.q_norm[d];
          rp.k_weight = t.k_norm[d];
          rp.pos = pos + done + i;
          rp.eps = EPS;
          rp.q_heads = 0;
          rp.kv_heads = KVH;
          check(attn::qk_norm_rope(rp, st), "mtp fill rope");
          attn::DecodeAttnArgs da;
          da.q = a.q;
          da.k_new = krow;
          da.v_new = vrow;
          da.k_cache = sp.kv_k;
          da.v_cache = sp.kv_v;
          da.kv_type_k = attn::KvType::Q8_0;
          da.kv_type_v = attn::KvType::Q4_0;
          da.out = a.attn;
          da.pos = pos + done + i;
          da.max_pos = max_pos_;
          da.head_begin = d * (S::HEADS / 2);
          da.head_count = S::HEADS / 2;
          da.kv_heads = KVH;
          da.kv_head_base = d * KVH;
          da.q_stride_heads = S::HEADS / 2;
          da.kv_stride_heads = KVH;
          da.partial = nullptr;
          da.splits = 0;
          check(attn::decode_kv_store(da, st), "mtp fill store");
        }
      }
    }
    for (int d = 0; d < 2; ++d) {
      dec.use(d);
      check(cudaStreamSynchronize(dec.stream(d)), "mtp fill drain");
    }
    return true;
  } catch (const std::exception& e) {
    *error = e.what();
    return false;
  }
}

void MtpDrafter::snapshot_rows(int pos, int n) {
  if (!dec_ || n < 1 || n > kChainMax) return;
  for (int d = 0; d < 2; ++d) {
    PerSpan& sp = span_[d];
    if (pos + n > max_pos_) return;
    dec_->use(d);
    const unsigned char* k = static_cast<const unsigned char*>(sp.kv_k);
    const unsigned char* v = static_cast<const unsigned char*>(sp.kv_v);
    check(cudaMemcpyAsync(sp.snap_k, k + std::size_t(pos) * sp.vrow[0], std::size_t(n) * sp.vrow[0],
                          cudaMemcpyDeviceToDevice, dec_->stream(d)), "mtp snap kv");
    check(cudaMemcpyAsync(sp.snap_k + std::size_t(n) * sp.vrow[0], k + sp.voff[0] + std::size_t(pos) * 32,
                          std::size_t(n) * 32, cudaMemcpyDeviceToDevice, dec_->stream(d)), "mtp snap ks");
    check(cudaMemcpyAsync(sp.snap_v, v + std::size_t(pos) * sp.vrow[1], std::size_t(n) * sp.vrow[1],
                          cudaMemcpyDeviceToDevice, dec_->stream(d)), "mtp snap vv");
    check(cudaMemcpyAsync(sp.snap_v + std::size_t(n) * sp.vrow[1], v + sp.voff[1] + std::size_t(pos) * 32,
                          std::size_t(n) * 32, cudaMemcpyDeviceToDevice, dec_->stream(d)), "mtp snap vs");
    sp.snap_pos = pos;
  }
  dec_->use(0);
}

void MtpDrafter::restore_rows(int pos, int n) {
  if (!dec_ || n < 1 || n > kChainMax) return;
  for (int d = 0; d < 2; ++d) {
    PerSpan& sp = span_[d];
    if (sp.snap_pos != pos || pos + n > max_pos_) continue;
    dec_->use(d);
    unsigned char* k = static_cast<unsigned char*>(sp.kv_k);
    unsigned char* v = static_cast<unsigned char*>(sp.kv_v);
    check(cudaMemcpyAsync(k + std::size_t(pos) * sp.vrow[0], sp.snap_k, std::size_t(n) * sp.vrow[0],
                          cudaMemcpyDeviceToDevice, dec_->stream(d)), "mtp rest kv");
    check(cudaMemcpyAsync(k + sp.voff[0] + std::size_t(pos) * 32, sp.snap_k + std::size_t(n) * sp.vrow[0],
                          std::size_t(n) * 32, cudaMemcpyDeviceToDevice, dec_->stream(d)), "mtp rest ks");
    check(cudaMemcpyAsync(v + std::size_t(pos) * sp.vrow[1], sp.snap_v, std::size_t(n) * sp.vrow[1],
                          cudaMemcpyDeviceToDevice, dec_->stream(d)), "mtp rest vv");
    check(cudaMemcpyAsync(v + sp.voff[1] + std::size_t(pos) * 32, sp.snap_v + std::size_t(n) * sp.vrow[1],
                          std::size_t(n) * 32, cudaMemcpyDeviceToDevice, dec_->stream(d)), "mtp rest vs");
    sp.snap_pos = -1;
  }
  dec_->use(0);
}

bool MtpDrafter::draft_chain(const int* tokens, const float* const* hidden0, int n, int pos,
                             int* out_tokens, std::string* error) {
  if (!dec_) {
    *error = "MtpDrafter: not initialised";
    return false;
  }
  if (!tokens || !hidden0 || !hidden0[0] || !hidden0[1] || !out_tokens || n < 1 || n > kChainMax) {
    *error = "MtpDrafter: bad chain call";
    return false;
  }
  if (pos < 0 || pos + n > max_pos_) {
    *error = "MtpDrafter: positions outside the drafter cache";
    return false;
  }
  for (int i = 0; i < n; ++i) {
    if (tokens[i] < 0 || tokens[i] >= VOCAB) {
      *error = "MtpDrafter: candidate token outside the vocabulary";
      return false;
    }
  }
  Decoder& dec = *dec_;
  try {
    for (int i = 0; i < n; ++i) {
      enter_card(0, tokens[i], hidden0, i);
      enter_card(1, tokens[i], hidden0, i);
      dec.use(0); dec.round(0, dec.acts_[0].x, S::HIDDEN);
      dec.use(1); dec.round(1, dec.acts_[1].x, S::HIDDEN);

      qkv_card(0, i);
      qkv_card(1, i);
      // QGate Output head split: no qgate exchange round here!
      mixer_card(0, i, pos);
      mixer_card(1, i, pos);
      dec.use(0); dec.round(0, dec.acts_[0].y, S::HIDDEN);
      dec.use(1); dec.round(1, dec.acts_[1].y, S::HIDDEN);

      post_card(0, i);
      post_card(1, i);
      // R2: gate/up are output-split now — no gateup round pair here.

      down_card(0, i);
      down_card(1, i);
      dec.use(0); dec.round(0, dec.acts_[0].y, S::HIDDEN);
      dec.use(1); dec.round(1, dec.acts_[1].y, S::HIDDEN);

      close_card(0, i);
      close_card(1, i);
    }

    // One batched head pass per span over the n h' rows, argmax with values, one readback, host
    // merge exactly like step() merges its two argmax floats.
    for (int d = 0; d < 2; ++d) {
      dec.use(d);
      PerSpan& sp = span_[d];
      const cudaStream_t st = dec.stream(d);
      attn::Nvfp4GemvBatchArgs g;
      g.w = dec.head_.w[d];
      g.scales = dec.head_.s[d];
      g.scale = dec.head_.scale;
      g.x = sp.hrows;
      g.y = sp.logits;
      g.rows = dec.head_.rows[d];
      g.cols = S::HIDDEN;
      g.n = n;
      check(attn::nvfp4_gemv_batch(g, st), "mtp head batch");
      check(attn::argmax_rows(sp.logits, n, dec.head_.rows[d], sp.ids, sp.vals, st), "mtp head argmax");
      check(cudaMemcpyAsync(ids_pinned_ + d * kChainMax, sp.ids, n * sizeof(int), cudaMemcpyDeviceToHost, st),
            "mtp ids copy");
      check(cudaMemcpyAsync(vals_pinned_ + d * kChainMax, sp.vals, n * sizeof(float), cudaMemcpyDeviceToHost,
                            st), "mtp vals copy");
    }
    dec.use(0);
    check(cudaStreamSynchronize(dec.stream(0)), "mtp sync 0");
    check(cudaSetDevice(dec.dev1_), "mtp sync device");
    check(cudaStreamSynchronize(dec.stream(1)), "mtp sync 1");
    dec.use(0);
    const int rows0 = dec.head_.rows[0];
    for (int i = 0; i < n; ++i) {
      const int win = vals_pinned_[kChainMax + i] > vals_pinned_[i] ? 1 : 0;
      out_tokens[i] = ids_pinned_[win * kChainMax + i] + (win ? rows0 : 0);
    }
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

}  // namespace oblinfer::arch::qwen38
