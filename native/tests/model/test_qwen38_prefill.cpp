// Phase 5 P0 gate for the qwen38 pack: chunked prompt ingestion (Decoder::prefill, model/prefill.cu)
// against the per-token step() ingest, on a real greedy stream.
//
//   - Build one coherent sequence: the MoE pack's anchor prompt, then greedy step() continuation out to
//     kN ids. Every suffix of a greedy stream is its own continuation, so the baseline answer at any
//     length L is ids[L..] from the pass that generated them.
//   - Prefill a fresh decoder with ids[0..L) for L in {512, 1003, 1024, 4096}: prefill's `next` must equal
//     ids[L], and the 16 greedy tokens from the prefill state must reproduce ids[L..L+16). 1003 is the
//     ragged tail (125 chunks of 8 + 3).
//   - Rates: per-token ingest over kN, chunked ingest at 1024 and 4096. The step_batch rounding contract
//     (fp32-equal GDN scan, not bitwise) is exactly what the id gates measure against a router-free pack:
//     any mismatch here is a defect to root-cause, not a regime to accept.
// Run through /tmp/gpu-run.sh on supra (one model per box; the lock serializes).
#include "common/test_util.h"

#include "arch/qwen38/model/collective.h"
#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/uploader.h"
#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

using namespace ingine;
using namespace ingine::test;

namespace qwen = ingine::arch::qwen38;

namespace {

constexpr int kN = 4200;   // the sequence the generation pass builds (prompt + greedy continuation)
constexpr int kCont = 16;  // continuation tokens compared per length

bool ok_all = true;

void check(bool cond, const std::string& what) {
  std::printf("%s %s\n", cond ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  ok_all = ok_all && cond;
}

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

double secs(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

}  // namespace

int main(int argc, char** argv) {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  if (!have_two_cards()) {
    std::printf("skip: needs two sm_120 cards\n");
    return kSkip;
  }
  const char* snapshot = std::getenv("QWEN38_SNAPSHOT");
  std::string fallback;
  if (argc > 1) snapshot = argv[1];
  if (!snapshot) {
    fallback = std::string("/DATA/llm/huggingface/hub/models--RadixArk--DaisyRose-27B-NVFP4/snapshots/"
                           "d7a485994f1cc0c756efb9f157a9842b2df703fc");
    if (std::filesystem::exists(fallback)) snapshot = fallback.c_str();
  }
  if (!snapshot) {
    std::printf("skip: set QWEN38_SNAPSHOT or pass the snapshot directory\n");
    return kSkip;
  }

  qwen::TextArena arena;
  std::string error;
  if (!qwen::upload_text_model(snapshot, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }

  // ---- pass 1: the per-token baseline. Teacher-forced anchor prompt, greedy from there, timed.
  std::vector<int> ids = {1879, 314, 3377, 13, 271, 71093, 3237, 198};
  const int max_pos = kN + kCont + 16;
  double token_ingest_s = 0.0;
  {
    qwen::Decoder dec;
    if (!dec.init(arena, max_pos, &error)) {
      std::printf("FAIL gen decoder init: %s\n", error.c_str());
      return 1;
    }
    int tok = ids[0];
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kN; ++i) {
      int next = -1;
      if (!dec.step(tok, i, &next, &error)) {
        std::printf("FAIL gen step %d: %s\n", i, error.c_str());
        return 1;
      }
      if (i + 1 < int(ids.size())) tok = ids[size_t(i) + 1];
      else {
        tok = next;
        ids.push_back(next);
      }
    }
    token_ingest_s = secs(t0, std::chrono::steady_clock::now());
    std::printf("INFO per-token ingest: %zu ids in %.1f s = %.1f tok/s\n", ids.size(), token_ingest_s,
                double(ids.size()) / token_ingest_s);
    std::fflush(stdout);
  }

  // ---- pass 2: chunked ingest at several lengths, continuations against the self-generated stream.
  {
    qwen::Decoder dec;
    if (!dec.init(arena, max_pos, &error)) {
      std::printf("FAIL prefill decoder init: %s\n", error.c_str());
      return 1;
    }
    for (const int L : {512, 1003, 1024, 4096}) {
      const auto t1 = std::chrono::steady_clock::now();
      int first = -1;
      if (!dec.prefill(ids.data(), L, 0, &first, &error)) {
        std::printf("FAIL prefill at %d: %s\n", L, error.c_str());
        return 1;
      }
      const double prefill_s = secs(t1, std::chrono::steady_clock::now());
      check(first == ids[size_t(L)], "prefill L=" + std::to_string(L) + " next: got " + std::to_string(first) +
                                         " want " + std::to_string(ids[size_t(L)]));
      std::printf("INFO prefill L=%d in %.2f s = %.1f tok/s (chunk 8)\n", L, prefill_s,
                  double(L) / prefill_s);
      std::fflush(stdout);

      // The continuation from the prefill state, greedy, against the stream the slow pass produced.
      int tok = first;
      int bad = -1;
      for (int j = 0; j < kCont; ++j) {
        int next = -1;
        if (!dec.step(tok, L + j, &next, &error)) {
          std::printf("FAIL cont step L=%d j=%d: %s\n", L, j, error.c_str());
          return 1;
        }
        if (tok != ids[size_t(L + j)] && bad < 0) bad = j;
        tok = next;
      }
      check(bad < 0, "prefill L=" + std::to_string(L) + " continuation ids: " +
                         (bad < 0 ? std::to_string(kCont) : ("first diverges at +" + std::to_string(bad))));
      std::fflush(stdout);
    }
  }

  std::printf(ok_all ? "ALL PASS\n" : "FAILURES\n");
  return ok_all ? 0 : 1;
}
