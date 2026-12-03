// 3D MRoPE position plan shared by every Qwen3.5-family pack (qwen35moe, qwen38) and the vision tests.
//
// HF reference (verified against transformers 5.20.2 Qwen3_5Model.get_rope_index /
// Qwen3_5TextRotaryEmbedding): text tokens advance all three axes together; an image of rows x cols
// merged tokens advances the clock by max(rows, cols) once, holding pos_t fixed across the image while
// pos_h/pos_w sweep the grid. After the prompt, decode continues at kv_pos + rope_delta for the RoPE
// angle only — KV slot indices stay at kv_pos.
//
// The rotation itself is interleaved over mrope_section = [11, 11, 10] (32 pairs, ROTARY_DIM 64):
// pair d < 32 takes pos_t by default, pos_h where d % 3 == 1 (d < 33), pos_w where d % 2 == 2 and
// d < 30 — see imrope_pos, transcribed from Qwen3_5TextRotaryEmbedding.recomposition_frequencies.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace oblinfer::vision::qwen3vl {

// One image of a prompt, by position and merged tile grid (see model::PromptImage).
struct MRoPEImage {
  int pos;    // prompt position of the image's first token
  int rows;   // merged grid rows
  int cols;   // merged grid cols
};

struct MRoPEPlan {
  std::vector<std::int32_t> pos_t, pos_h, pos_w;  // length == prompt_len
  int rope_delta = 0;  // post-prompt decode: rope angle at kv_pos uses kv_pos + rope_delta
};

// Prompt images must be sorted, non-overlapping, and inside [0, prompt_len).
inline MRoPEPlan compute_mrope_positions(int prompt_len, std::span<const MRoPEImage> images) {
  MRoPEPlan p;
  p.pos_t.resize(static_cast<std::size_t>(prompt_len));
  p.pos_h.resize(static_cast<std::size_t>(prompt_len));
  p.pos_w.resize(static_cast<std::size_t>(prompt_len));
  int cur = 0;
  std::size_t img_i = 0;
  for (int i = 0; i < prompt_len;) {
    if (img_i < images.size() && i == images[img_i].pos) {
      const int rows = images[img_i].rows, cols = images[img_i].cols;
      const int n = rows * cols;
      for (int k = 0; k < n; ++k) {
        p.pos_t[static_cast<std::size_t>(i + k)] = cur;
        p.pos_h[static_cast<std::size_t>(i + k)] = cur + k / cols;
        p.pos_w[static_cast<std::size_t>(i + k)] = cur + k % cols;
      }
      cur += rows > cols ? rows : cols;
      i += n;
      ++img_i;
    } else {
      p.pos_t[static_cast<std::size_t>(i)] = cur;
      p.pos_h[static_cast<std::size_t>(i)] = cur;
      p.pos_w[static_cast<std::size_t>(i)] = cur;
      ++cur;
      ++i;
    }
  }
  p.rope_delta = cur - prompt_len;
  return p;
}

#ifdef __CUDACC__
// The axis whose position drives rotary pair d (0-based, of 32 pairs) under mrope_section [11, 11, 10].
__device__ __forceinline__ int imrope_pos(int d, int pt, int ph, int pw) {
  if (d % 3 == 1 && d < 33) return ph;
  if (d % 3 == 2 && d < 30) return pw;
  return pt;
}
#endif

// One contiguous slice of an image's encoded BF16 embedding rows landing inside a prefill chunk.
struct VisionChunkSlice {
  int row_in_chunk = 0;                 // 0-based row inside the chunk [0, n)
  int count = 0;                        // number of rows
  const __nv_bfloat16* src_host = nullptr;  // pinned host rows [count, hidden]
};

}  // namespace oblinfer::vision::qwen3vl
