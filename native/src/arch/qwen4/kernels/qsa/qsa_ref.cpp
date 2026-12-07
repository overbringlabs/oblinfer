// FP64 host oracles for the QSA decode kernels (qsa.h): the same chain in double, with bf16 rounding at
// the model's stage boundaries and the same selection semantics. Independent of the kernels by
// construction - no CUDA, no shared helpers, single-threaded double arithmetic - so agreement is a
// tolerance against fp32 reduction-order noise, not a bit-match.
#include "arch/qwen4/kernels/qsa/qsa.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace oblinfer::arch::qwen4::kernels {
namespace {

// Round-to-nearest-even FP32 -> BF16 -> FP32, the model's stage rounding. Self-contained bit ops.
float round_bf16(float f) {
  uint32_t w;
  std::memcpy(&w, &f, 4);
  if ((w & 0x7fffffffu) > 0x7f800000u) return f;  // NaN: preserve
  w += 0x7fffu + ((w >> 16) & 1u);
  uint32_t hi = w & 0xffff0000u;
  float r;
  std::memcpy(&r, &hi, 4);
  return r;
}

float bf16f(__nv_bfloat16 v) { return __bfloat162float(v); }

}  // namespace

void qsa_q_norm_rope_cpu(QsaQNormRopeArgs args) {
  for (int h = 0; h < IDX_HEADS; ++h) {
    float* x = args.q + h * IDX_DIM;
    double sumsq = 0.0;
    for (int d = 0; d < IDX_DIM; ++d) sumsq += double(x[d]) * double(x[d]);
    const double inv = 1.0 / std::sqrt(sumsq / double(IDX_DIM) + double(EPS));
    for (int d = 0; d < IDX_DIM; ++d)
      x[d] = round_bf16(float(double(x[d]) * inv * (1.0 + double(bf16f(args.q_weight[d])))));
    for (int i = 0; i < IDX_ROT / 2; ++i) {
      const double angle = double(args.pos) * std::pow(double(ROPE_THETA), -2.0 * double(i) / double(IDX_ROT));
      const double c = std::cos(angle), s = std::sin(angle);
      const double x0 = double(x[i]), x1 = double(x[i + IDX_ROT / 2]);
      x[i] = round_bf16(float(x0 * c - x1 * s));
      x[i + IDX_ROT / 2] = round_bf16(float(x0 * s + x1 * c));
    }
  }
}

void qsa_score_cpu(QsaScoreArgs args) {
  const int n_complete = args.n_kv / IDX_R;
  std::vector<double> p(IDX_DIM);
  for (int b = 0; b < n_complete; ++b) {
    // Pool: the fp64 mean of the block's four raw keys, rounded to bf16.
    for (int d = 0; d < IDX_DIM; ++d) {
      double s = 0.0;
      for (int c = 0; c < IDX_R; ++c)
        s += double(bf16f(args.raw_keys[(std::size_t(IDX_R * b + c)) * IDX_DIM + d]));
      p[d] = double(round_bf16(float(s * 0.25)));
    }
    // k_layernorm -> bf16.
    double sumsq = 0.0;
    for (int d = 0; d < IDX_DIM; ++d) sumsq += p[d] * p[d];
    const double inv = 1.0 / std::sqrt(sumsq / double(IDX_DIM) + double(EPS));
    for (int d = 0; d < IDX_DIM; ++d)
      p[d] = double(round_bf16(float((p[d] * inv) * (1.0 + double(bf16f(args.k_weight[d]))))));
    // Rotary at the block's first member position -> bf16.
    const int pos_blk = b * IDX_R;
    for (int i = 0; i < IDX_ROT / 2; ++i) {
      const double angle = double(pos_blk) * std::pow(double(ROPE_THETA), -2.0 * double(i) / double(IDX_ROT));
      const double c = std::cos(angle), s = std::sin(angle);
      const double x0 = p[i], x1 = p[i + IDX_ROT / 2];
      p[i] = double(round_bf16(float(x0 * c - x1 * s)));
      p[i + IDX_ROT / 2] = double(round_bf16(float(x0 * s + x1 * c)));
    }
    // Score: per-head fp64 dot, relu per head, sum over heads, divide by sqrt(128).
    double acc = 0.0;
    for (int h = 0; h < IDX_HEADS; ++h) {
      double d = 0.0;
      for (int j = 0; j < IDX_DIM; ++j) d += p[j] * double(args.q_idx[h * IDX_DIM + j]);
      acc += d > 0.0 ? d : 0.0;
    }
    args.scores[b] = float(acc / 11.313708498984761);
  }
}

void qsa_select_cpu(QsaSelectArgs args) {
  const int n = args.n_complete;
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  // Score descending, ties by ascending block index - the rule the kernel's order key encodes.
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    if (args.scores[a] != args.scores[b]) return args.scores[a] > args.scores[b];
    return a < b;
  });
  const int width = std::min(IDX_TOPK_BLOCKS, n);
  std::vector<int> sel(order.begin(), order.begin() + width);
  std::sort(sel.begin(), sel.end());  // ascending, as the kernel writes them
  for (int j = 0; j < width; ++j) args.sel_blocks[j] = sel[j];
  *args.n_sel = width;
}

void qsa_attend_cpu(QsaAttendArgs args) {
  const int n_sel = *args.n_sel;
  const int n_tail = args.n_kv - args.tail_start;
  const int n_cells = n_sel * IDX_R + n_tail;
  std::vector<int> cells(n_cells);
  {
    int c = 0;
    for (int j = 0; j < n_sel; ++j)
      for (int r = 0; r < IDX_R; ++r) cells[c++] = args.sel_blocks[j] * IDX_R + r;
    for (int id = args.tail_start; id < args.n_kv; ++id) cells[c++] = id;
  }
  std::vector<double> scores(n_cells), p(n_cells);
  for (int h = 0; h < HEADS; ++h) {
    const int kv = h / (HEADS / KV_HEADS);
    for (int c = 0; c < n_cells; ++c) {
      const __nv_bfloat16* krow = args.k_cache + (std::size_t(cells[c]) * KV_HEADS + kv) * HEAD_DIM;
      double d = 0.0;
      for (int j = 0; j < HEAD_DIM; ++j)
        d += double(args.q[h * HEAD_DIM + j]) * double(bf16f(krow[j]));
      scores[c] = d * double(ATTN_SCALE);
    }
    double mx = scores[0];
    for (int c = 1; c < n_cells; ++c) mx = std::max(mx, scores[c]);
    double total = 0.0;
    for (int c = 0; c < n_cells; ++c) {
      p[c] = std::exp(scores[c] - mx);
      total += p[c];
    }
    for (int c = 0; c < n_cells; ++c) p[c] = double(round_bf16(float(p[c] / total)));
    for (int d = 0; d < HEAD_DIM; ++d) {
      double acc = 0.0;
      for (int c = 0; c < n_cells; ++c) {
        const __nv_bfloat16* vrow = args.v_cache + (std::size_t(cells[c]) * KV_HEADS + kv) * HEAD_DIM;
        acc += p[c] * double(bf16f(vrow[d]));
      }
      acc = double(round_bf16(float(acc)));
      const double sig = double(round_bf16(float(1.0 / (1.0 + std::exp(-double(args.gate[h * HEAD_DIM + d]))))));
      args.out[h * HEAD_DIM + d] = round_bf16(float(acc * sig));
    }
  }
}

}  // namespace oblinfer::arch::qwen4::kernels