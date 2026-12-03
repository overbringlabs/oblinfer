// Diagnostic: step_chunk vs step_batch on identical tokens, layer by layer. Loads the model twice
// (sequentially), ingests the first QWEN38_AUDIT_N ids (default 256) of the session corpus once
// through the batch path and once through the chunk path with per-layer residual dumps enabled, then
// reports the FIRST layer and row where the chunk stream diverges from the batch stream beyond
// 1e-3 absolute, with the max delta per layer. Report-only tool: exit 0 with the table; the gate is
// what I read from it. (step_chunk's width-8 probe failed at +0 where step_batch is proven: this
// pins WHERE.)
#include "common/test_util.h"

#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/uploader.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::test;
namespace qwen = oblinfer::arch::qwen38;
using S = qwen::Qwen38Shape;

namespace {

struct Rec {
  unsigned l, r0, n;
  std::vector<float> v;
};

std::vector<Rec> read_dump(const std::string& path) {
  std::vector<Rec> out;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return out;
  while (true) {
    Rec r;
    unsigned hdr[4];
    if (std::fread(hdr, 4, 4, f) != 4) break;
    r.l = hdr[0];
    r.r0 = hdr[1];
    r.n = hdr[2];
    const unsigned pitch = hdr[3] ? hdr[3] : S::HIDDEN;
    r.v.resize(std::size_t(r.n) * pitch);
    if (std::fread(r.v.data(), 4, r.v.size(), f) != r.v.size()) break;
    if (pitch == S::HIDDEN) out.push_back(std::move(r));  // this gate compares residuals only
  }
  std::fclose(f);
  return out;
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

void ingest(qwen::TextArena& arena, const std::vector<int>& ids, int max_pos, bool chunk,
            std::string* error, int* seed_out) {
  // Empty-string env values still read as "set" via getenv()!=nullptr — use unsetenv for off.
  // QWEN38_AUDIT_CHUNK pins the chunk-pass width (default 64); the batch pass is capped at 8 anyway.
  const char* wc = std::getenv("QWEN38_AUDIT_CHUNK");
  const std::string cw = std::to_string(chunk ? (wc ? std::atoi(wc) : 64) : 8);
  setenv("QWEN38_PREFILL_CHUNK", cw.c_str(), 1);
  if (chunk) setenv("QWEN38_CHUNK_FORCE", "1", 1);
  else unsetenv("QWEN38_CHUNK_FORCE");
  qwen::Decoder dec;
  if (!dec.init(arena, max_pos, error)) return;
  int nx = -1;
  const auto t0 = std::chrono::steady_clock::now();
  if (!dec.prefill(ids.data(), int(ids.size()), 0, &nx, error)) return;
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  cudaDeviceSynchronize();
  *seed_out = nx;  // the head's verdict — the gate's actual product, never compared until now
  std::printf("INFO %s ingest: %d ids in %.2f s = %.1f tok/s (seed %d)\n", chunk ? "chunk" : "batch",
              int(ids.size()), sec, ids.size() / sec, nx);
}

}  // namespace

int main(int argc, char** argv) {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  if (!have_two_cards()) {
    std::printf("skip: needs two sm_120 cards\n");
    return kSkip;
  }
  int n_ids = 256;
  if (const char* e = std::getenv("QWEN38_AUDIT_N")) n_ids = std::atoi(e);
  if (argc > 1) n_ids = std::atoi(argv[1]);
  const char* ids_path = std::getenv("QWEN38_MTP_IDS");
  if (!ids_path) ids_path = "/home/tisaak/qwen38-par/ids-session.bin";
  std::vector<int> ids;
  {
    FILE* f = std::fopen(ids_path, "rb");
    if (!f) {
      std::printf("skip: ids file missing\n");
      return kSkip;
    }
    ids.resize(size_t(std::filesystem::file_size(ids_path)) / 4);
    if (ids.size() > size_t(n_ids)) ids.resize(size_t(n_ids));
    if (std::fread(ids.data(), 4, ids.size(), f) != ids.size()) {
      std::printf("FAIL ids read\n");
      return 1;
    }
    std::fclose(f);
  }
  const char* snapshot = std::getenv("QWEN38_SNAPSHOT");
  std::string fallback;
  if (!snapshot) {
    fallback = std::string("/DATA/llm/huggingface/hub/models--RadixArk--DaisyRose-27B-NVFP4/snapshots/"
                           "d7a485994f1cc0c756efb9f157a9842b2df703fc");
    if (std::filesystem::exists(fallback)) snapshot = fallback.c_str();
  }
  if (!snapshot) {
    std::printf("skip: no snapshot\n");
    return kSkip;
  }
  // /tmp is tmpfs on supra: gigabyte dumps there starved the compiler (2026-11-30). Disk-backed prefix.
  const char* prefix = std::getenv("QWEN38_AUDIT_PREFIX");
  if (!prefix) prefix = "/home/tisaak/qwen38-par/aud";
  std::string pdrop = std::string(prefix) + ".batch", cdrop = std::string(prefix) + ".chunk";
  std::remove(pdrop.c_str());
  std::remove(cdrop.c_str());
  const char* nodump = std::getenv("QWEN38_AUDIT_DUMP");  // =0: seed-only cell, no per-layer dumps
  if (nodump && std::strcmp(nodump, "0") == 0) unsetenv("QWEN38_CHUNK_DUMP");
  else setenv("QWEN38_CHUNK_DUMP", prefix, 1);

  qwen::TextArena arena;
  std::string error;
  if (!qwen::upload_text_model(snapshot, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }
  const int max_pos = n_ids + 64;
  int seed_batch = -1, seed_chunk = -1;
  // QWEN38_AUDIT_ONLY=chunk|batch runs a single ingest (profiling rows; comparison needs both).
  const char* only = std::getenv("QWEN38_AUDIT_ONLY");
  const bool do_batch = !only || std::strcmp(only, "chunk") != 0;
  const bool do_chunk = !only || std::strcmp(only, "batch") != 0;
  if (do_batch) ingest(arena, ids, max_pos, false, &error, &seed_batch);
  if (do_chunk) ingest(arena, ids, max_pos, true, &error, &seed_chunk);
  if (do_batch && do_chunk)
    std::printf("INFO seeds: batch=%d chunk=%d %s\n", seed_batch, seed_chunk,
                seed_batch == seed_chunk ? "MATCH" : "HEAD-DIVERGE");
  if (!error.empty()) {
    std::printf("FAIL ingest: %s\n", error.c_str());
    return 1;
  }
  auto b = read_dump(pdrop);
  auto c = read_dump(cdrop);
  std::printf("INFO records: batch=%zu chunk=%zu\n", b.size(), c.size());
  // Index EVERY record per layer: batch dumps come as many n-row records per layer (one per
  // step_batch call), chunk as wider ones. The first-cut "break on first record per layer" compared
  // rows past that record against the wrong input slice — the phantom L4 divergence (2026-11-30).
  std::vector<Rec> by_layer[S::LAYERS];
  int first_bad_layer = -1, first_bad_row = -1;
  double worst = 0.0;
  int worst_l = -1, worst_r = -1;
  double per_layer_max[128] = {0.0};
  for (Rec& r : b) if (int(r.l) < S::LAYERS) by_layer[r.l].push_back(std::move(r));
  for (const Rec& cr : c) {
    if (int(cr.l) >= S::LAYERS) continue;
    for (unsigned j = 0; j < cr.n; ++j) {
      const int gr = int(cr.r0 + j);
      for (const Rec& br : by_layer[cr.l]) {
        const int bl = gr - int(br.r0);
        if (bl < 0 || bl >= int(br.n)) continue;
        for (int d = 0; d < S::HIDDEN; ++d) {
          const double e = std::fabs(double(cr.v[size_t(j) * S::HIDDEN + d]) -
                                     double(br.v[size_t(bl) * S::HIDDEN + d]));
          per_layer_max[cr.l] = std::max(per_layer_max[cr.l], e);
          if (e > 1e-3 && first_bad_layer < 0) {
            first_bad_layer = int(cr.l);
            first_bad_row = gr;
          }
          if (e > worst) {
            worst = e;
            worst_l = int(cr.l);
            worst_r = gr;
          }
        }
        break;
      }
    }
  }
  for (int l = 0; l < S::LAYERS; ++l) {
    if (per_layer_max[l] > 0.0 && (l < 16 || per_layer_max[l] > 1e-3))
      std::printf("  L%-3d maxdelta=%.6f\n", l, per_layer_max[l]);
  }
  std::printf("VERDICT: first diverge layer=%d row=%d; worst=%.6f at L%d row%d\n", first_bad_layer,
              first_bad_row, worst, worst_l, worst_r);
  std::fflush(stdout);
  qwen::free_text_arena(&arena);
  return 0;
}
