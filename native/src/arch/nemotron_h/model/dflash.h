// Lightning's DFlash drafter: six block-diffusion layers over six target hidden states and a mask-token
// block, scored with the target's NVFP4 lm_head. No separate tokenizer or head weights.
#pragma once

#include "arch/nemotron_h/model/config.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include <cuda_runtime.h>

namespace oblinfer::arch::nemotron_h {

class NemotronDflash {
 public:
  NemotronDflash();
  ~NemotronDflash();
  NemotronDflash(const NemotronDflash&) = delete;
  NemotronDflash& operator=(const NemotronDflash&) = delete;

  // `dir` is the Lightning target checkpoint; `target.draft_dir` names the sibling DFlash checkpoint.
  // `ctx_cap` is the draft's context ring: positions past it wrap and stay invisible to attention.
  // Returns false and fills `error` when hidden size, vocabulary, rope or required tensors disagree.
  bool load(const std::filesystem::path& dir, const ResolvedConfig& target, int ctx_cap, std::string* error);

  // Fuses `rows` target-feature rows (one [rows, hidden] FP32 slab per tap, dflash.target_layers order) through
  // fc and hidden_norm, then injects their per-layer K/V at positions pos0 .. pos0 + rows - 1.
  void inject(const float* const taps[6], int rows, int64_t pos0, cudaStream_t stream);

  // Writes `n` greedy draft ids for the positions after `anchor` into host memory after synchronising
  // `stream`. Reads every context position injected so far.
  void draft_block(int32_t anchor, int64_t pos, int32_t* out, int n, cudaStream_t stream);

  bool has_dspark() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace oblinfer::arch::nemotron_h
