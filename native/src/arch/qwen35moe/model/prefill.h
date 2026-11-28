// Prefill driver: a prompt ingested through the batch block instead of one token at a time.
//
// step() is the correctness path, so a prompt of P tokens costs P passes over the 2.24 GB of weights, P
// lm_head passes of 286 MB and P logits readbacks of 993 KB with an argmax each. The batch block reads the
// weights once for BATCH_MAX rows, and a prompt needs its rows ingested, not sampled: this walks the prompt
// in chunks of BATCH_MAX through Decoder::step_batch_ingest, which writes the same KV rows and the same
// recurrent state per row and runs the head only for the rows the caller names. One head over the last chunk
// is therefore what a prompt costs beyond its weight traffic.
//
// Rows are contiguous in position: ids[0] sits at `pos`, ids[n-1] at pos + n - 1.
#pragma once

#include <string>
#include <vector>

namespace ingine::arch::qwen35moe {

class Decoder;

// Ingests ids[0..n-1] at pos..pos+n-1. `logit_rows` are prompt row indices (0-based inside `ids`) whose logits
// are wanted; `logits` receives them in the order given, VOCAB floats each, and is resized for that. An empty
// `logit_rows` runs no head and reads nothing back — the last chunk of a prefill is the one that needs logits.
bool prefill(Decoder& decoder, const int* ids, int n, int pos, const std::vector<int>& logit_rows,
             std::vector<float>* logits, std::string* error);

// The common case: ingest the prompt and keep the last row's logits, which is the distribution a request
// samples its first token from.
bool prefill_last(Decoder& decoder, const int* ids, int n, int pos, std::vector<float>* logits,
                  std::string* error);

}  // namespace ingine::arch::qwen35moe
