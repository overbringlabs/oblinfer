// One-off corpus builder for the Phase 5 P2 rows: grows a real greedy id stream out of the anchor prompt
// and persists it so depth measurements (and the llama.cpp A/B at the same depth) run on identical,
// coherent context instead of fake fill. Resumable by design: the file is checkpointed every 8192 ids
// and on exit, because supra has rebooted three times today and /tmp does not survive it.
//
//   QWEN38_CORPUS_N     target length (default 131072)
//   QWEN38_CORPUS_FILE  path (default /home/tisaak/qwen38-par/ids-<N>.bin; int32 LE array)
//
// Generation is the plain greedy step loop: the stream is the model's own continuation of the MoE pack's
// anchor prompt, so it is real token text with realistic next-token entropy — exactly what the draft
// acceptance at depth should be measured against. No spec path here: the corpus must be independent of
// the mechanism under test.
#include "common/test_util.h"

#include "arch/qwen38/model/collective.h"
#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/uploader.h"
#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace ingine;
using namespace ingine::test;

namespace qwen = ingine::arch::qwen38;

namespace {

bool have_two_cards() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return false;
  for (int d = 0; d < 2; ++d) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, d) != cudaSuccess) return false;
    if (p.major != 12) return false;
  }
  return true;
}

void save(const std::string& path, const std::vector<int>& ids) {
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) {
    std::printf("FAIL corpus open %s\n", tmp.c_str());
    return;
  }
  std::fwrite(ids.data(), sizeof(int), ids.size(), f);
  std::fclose(f);
  std::rename(tmp.c_str(), path.c_str());
  std::printf("INFO corpus checkpoint: %zu ids -> %s\n", ids.size(), path.c_str());
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  if (!have_two_cards()) {
    std::printf("skip: needs two sm_120 cards\n");
    return kSkip;
  }
  int target = 131072;
  if (const char* e = std::getenv("QWEN38_CORPUS_N")) target = std::atoi(e);
  if (argc > 1) target = std::atoi(argv[1]);
  std::string path = std::getenv("QWEN38_CORPUS_FILE")
                         ? std::getenv("QWEN38_CORPUS_FILE")
                         : "/home/tisaak/qwen38-par/ids-" + std::to_string(target) + ".bin";
  const char* snapshot = std::getenv("QWEN38_SNAPSHOT");
  std::string fallback;
  if (!snapshot) {
    fallback = std::string("/DATA/llm/huggingface/hub/models--RadixArk--DaisyRose-27B-NVFP4/snapshots/"
                           "d7a485994f1cc0c756efb9f157a9842b2df703fc");
    if (std::filesystem::exists(fallback)) snapshot = fallback.c_str();
  }
  if (!snapshot) {
    std::printf("skip: set QWEN38_SNAPSHOT\n");
    return kSkip;
  }

  std::vector<int> ids;
  {  // resume: adopt an existing checkpoint if it holds the anchor prefix
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f) {
      std::fseek(f, 0, SEEK_END);
      const long bytes = std::ftell(f);
      std::rewind(f);
      ids.resize(std::size_t(bytes) / sizeof(int));
      if (ids.size() >= 8 && std::fread(ids.data(), sizeof(int), ids.size(), f) == ids.size()) {
        std::printf("INFO corpus resume: %zu ids from %s\n", ids.size(), path.c_str());
      } else {
        ids.clear();
      }
      std::fclose(f);
    }
  }
  const std::vector<int> anchor = {1879, 314, 3377, 13, 271, 71093, 3237, 198};
  if (ids.size() < anchor.size()) ids = anchor;

  qwen::TextArena arena;
  std::string error;
  if (!qwen::upload_text_model(snapshot, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }
  {
    qwen::Decoder dec;
    if (!dec.init(arena, target + 16, &error)) {
      std::printf("FAIL init: %s\n", error.c_str());
      return 1;
    }
    const std::size_t start = ids.size();
    const auto t0 = std::chrono::steady_clock::now();
    int tok = ids.back();
    for (std::size_t i = start; i < std::size_t(target); ++i) {
      int next = -1;
      if (!dec.step(tok, int(i), &next, &error)) {
        std::printf("FAIL step %zu: %s\n", i, error.c_str());
        save(path, ids);
        return 1;
      }
      ids.push_back(next);
      tok = next;
      if ((i + 1) % 8192 == 0) {
        save(path, ids);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("INFO corpus: %zu/%d ids, %.1f tok/s this run\n", ids.size(), target,
                    double(ids.size() - start) / (s > 0 ? s : 1.0));
        std::fflush(stdout);
      }
    }
    save(path, ids);
  }
  std::printf("ALL PASS\n");
  return 0;
}
