// Host-side loader: GGUF file -> one device allocation of normalized planes, addressed by tensor role.
//
// Normalization (the plan's layout decision, 2026-12-02): quantized blobs from the file are split on
// the host into compute-friendly planes —
//   Q8_0   -> int8 data [rows, cols]        + f16 block scales [rows, cols/32]   (q8_gemv.h)
//   NVFP4  -> u8 nibbles [rows, cols/2]     + e4m3 scales [rows, cols/16], per-tensor f32 scale
//            (the byte order is already what kernels/quant/gemv.h expects: nibbles concatenate in
//            element order across 64-blocks, four e4m3 scales per block in sub-block order)
//   F32    -> pass-through
// `.input_scale` scalars of the repack are validated by the inventory but never loaded: the engine is
// W4A16/W8A16, activations stay fp32.
//
// The table is keyed by (Role, layer) for the decoder to consume; hoisting into hot-path arrays is
// the decoder step's job, not the loader's. Single-card: no spans, one cudaMalloc, bump sub-allocation.
#pragma once

#include "arch/lfm3/model/tensor_names.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace oblinfer::arch::lfm3 {

enum class Stored : std::uint8_t { F32, Q8, Nvfp4 };

// Contiguous same-cols plane bundle executed as ONE q8 GEMV (step 8 launch-count fusion):
//   qkv_group(l)   = attn_q | attn_k | attn_v | attn_gate  (rows 2048+512+512+16, cols 2048)
//   gateup_group(l)= ffn_gate | ffn_up                     (rows 7680+7680, cols 2048; q8 files only)
// The loader places members back-to-back and validates byte contiguity at construction.
struct Group {
  const void* data = nullptr;
  const void* scales = nullptr;
  int rows = 0;
  int cols = 0;
};

struct Entry {
  Stored stored;
  const void* data = nullptr;   // F32: float[ne]; Q8: int8[r,c]; Nvfp4: uint8[r,c/2]
  const void* scales = nullptr; // Q8: f16[r,c/32]; Nvfp4: uint8 e4m3[r,c/16]; F32: null
  float scale = 1.0f;           // Nvfp4 per-tensor scale (from "<base>.scale"); else 1
  int rows = 0;                 // ne[1] (outer); 1 for vectors
  int cols = 0;                 // ne[0] (innermost)
};

class Lfm3Weights {
 public:
  // Loads and converts; throws std::runtime_error on GGUF errors, inventory issues (via
  // check_inventory messages), shape mismatch against model_data.h constants, or OOM.
  explicit Lfm3Weights(const std::filesystem::path& gguf);
  ~Lfm3Weights();

  Lfm3Weights(const Lfm3Weights&) = delete;
  Lfm3Weights& operator=(const Lfm3Weights&) = delete;

  [[nodiscard]] const Entry& at(Role role, int layer = -1) const;  // throws when absent
  [[nodiscard]] bool has(Role role, int layer = -1) const;
  [[nodiscard]] const Group& qkv_group(int layer) const { return qkv_[layer]; }   // valid rows>0
  [[nodiscard]] const Group& gateup_group(int layer) const { return gateup_[layer]; }
  [[nodiscard]] std::size_t device_bytes() const noexcept { return bytes_; }
  [[nodiscard]] double load_ms() const noexcept { return load_ms_; }

 private:
  std::map<long, Entry> t_;  // key = role * 64 + (layer + 1)
  std::vector<Group> qkv_, gateup_;  // indexed by layer
  void* dev_ = nullptr;
  std::size_t bytes_ = 0;
  double load_ms_ = 0.0;

  static long key(Role r, int layer) { return static_cast<long>(r) * 64 + (layer + 1); }
};

} // namespace oblinfer::arch::lfm3
