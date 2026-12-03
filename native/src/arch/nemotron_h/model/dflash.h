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
  // Returns false and fills `error` when hidden size, vocabulary, rope or required tensors disagree.
  bool load(const std::filesystem::path& dir, const ResolvedConfig& target, std::string* error);

  // `aux[0], aux[2], .. aux[10]` are the six target hidden states captured by NemotronDecoder. Writes `n`
  // greedy draft ids for the positions after `anchor` into host memory after synchronising `stream`.
  void draft_block(const void* aux[12], int32_t anchor, int64_t pos, int32_t* out, int n, cudaStream_t stream);

  bool has_dspark() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace oblinfer::arch::nemotron_h
