// Lightning's one-step MTP draft head: token embedding + last-layer hidden state, one attention block,
// one MoE block, then the trunk's lm_head. No separate tokenizer or head weights.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include <cuda_runtime.h>

namespace oblinfer::arch::nemotron_h {

class NemotronMtp {
 public:
  NemotronMtp();
  ~NemotronMtp();
  NemotronMtp(const NemotronMtp&) = delete;
  NemotronMtp& operator=(const NemotronMtp&) = delete;

  // Returns false and fills `error` when the checkpoint lacks a required MTP tensor, the trunk embedding or
  // lm_head scale, or when the shape is not Lightning. `draft` must not be called after a failed load.
  bool load(const std::filesystem::path& model_dir, std::string* error);

  // `hidden` is the trunk's final-normed row; `aux[11]` is the last layer's pre-final-norm row used by MTP.
  // Writes the greedy token to `out` after synchronising `stream`.
  void draft(const void* hidden, const void* const aux[12], int32_t token, int64_t pos, int32_t* out,
             cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace oblinfer::arch::nemotron_h
