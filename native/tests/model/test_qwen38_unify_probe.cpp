// Item 5 acceptance probe (reviews/20261201_gap-collation-adversarial-ranking.md): are the decode
// formulations one stream? M5 proved the batch GEMVs bitwise width-invariant (row0 n=8 == n=1); R4
// doubts the attention merge trees (batch_attn.cu:402-425 vs :429-471 differ between n=1 and n>1).
// Teacher-forced, three fresh decoders on the same ids, per position t (token ids[t-1] at pos t-1):
//   A: scalar step()                      — today's plain decode
//   B: step_batch(n=1)                    — the unification candidate for decode
//   C: step_batch(n=4) windows, stride 4  — the verify-width row0..3 answers
// Counting divergences A-vs-B and B-vs-C settles it: zeros on both axes mean unification is plumbing
// (plain decode can adopt the batch chain and verify rows share its bits); B-vs-C > 0 with A-vs-B == 0
// pins the attention merge tree as the one term to shape-match (n=1-mma-first per R4); A-vs-B > 0
// means the n=1 batch path is not the scalar path at all and the whole route reopens.
#include "common/test_util.h"

#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/uploader.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace oblinfer::test;

namespace {

namespace qwen = oblinfer::arch::qwen38;
using S = qwen::Qwen38Shape;

std::vector<int> load_ids(std::string* error) {
  const char* p = std::getenv("QWEN38_MTP_IDS");
  if (!p) p = "/home/tisaak/qwen38-par/ids-session.bin";
  std::vector<int> ids;
  FILE* f = std::fopen(p, "rb");
  if (!f) {
    *error = std::string("open ") + p;
    return ids;
  }
  ids.resize(size_t(std::filesystem::file_size(p)) / 4);
  const bool ok = std::fread(ids.data(), 4, ids.size(), f) == ids.size();
  std::fclose(f);
  if (!ok) *error = "read ids";
  return ids;
}

}  // namespace

int main(int argc, char** argv) {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  int n_dev = 0;
  if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
    std::printf("skip: needs two cards\n");
    return kSkip;
  }
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  if (prop.major != 12) {
    std::printf("skip: needs sm_120\n");
    return kSkip;
  }
  std::string error;
  std::vector<int> ids = load_ids(&error);
  if (!error.empty()) {
    std::printf("FAIL %s\n", error.c_str());
    return 1;
  }
  int n = 600;
  if (const char* e = std::getenv("QWEN38_UNIFY_N")) n = std::atoi(e);
  if (argc > 1) n = std::atoi(argv[1]);
  // QWEN38_UNIFY_PRE=60048: prefill that many ids first, then window over the continuation, with the
  // ring sized by QWEN38_UNIFY_MAXPOS (default 262144 = the serving grid). The shallow 608-cap regime
  // (bands 27) proved width-bitwise 0/600 but never touched the 11398-band deep regime where the
  // mid-idx35 flip lives — measured 2026-12-01.
  int pre = 0;
  if (const char* e = std::getenv("QWEN38_UNIFY_PRE")) pre = std::atoi(e);
  int max_pos = 262144;
  if (const char* e = std::getenv("QWEN38_UNIFY_MAXPOS")) max_pos = std::atoi(e);
  if (pre > 0) {
    if (pre + n + 4 > int(ids.size())) n = int(ids.size()) - pre - 4;
    if (n < 4) {
      std::printf("skip: ids file has no continuation past pre=%d (size %zu)\n", pre, ids.size());
      return kSkip;
    }
  }
  if (n + 4 > int(ids.size())) n = int(ids.size()) - 4;
  // QWEN38_UNIFY_BITS=1 adds the hidden-level compare the token-level one cannot see: rows can
  // differ ~1e-7 while every argmax agrees, until a tie flips (spec_depth idx35 class).
  const bool bits_on = std::getenv("QWEN38_UNIFY_BITS") != nullptr;
  std::vector<std::vector<float>> hB, hC;
  if (bits_on) {
    hB.assign(size_t(n + 1), std::vector<float>(size_t(S::HIDDEN)));
    hC.assign(size_t(n + 1), std::vector<float>(size_t(S::HIDDEN)));
  }

  qwen::TextArena arena;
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
  if (!qwen::upload_text_model(snapshot, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }
  std::vector<int> a(n + 1, -1), b(n + 1, -1), c(n + 1, -1);
  double ta = 0, tb = 0, tc = 0;
  const int cap = pre > 0 ? max_pos : n + 8;  // depth runs exercise the serving band grid
  auto arm_prefill = [&](qwen::Decoder& dec, const char* tag) {
    if (pre <= 0) return true;
    int seed = -1;
    std::string perr;
    if (!dec.prefill(ids.data(), pre, 0, &seed, &perr)) {
      std::printf("FAIL %s prefill: %s\n", tag, perr.c_str());
      return false;
    }
    return true;
  };
  const bool single_bits = bits_on && pre > 0;
  if (single_bits) {
    // Single-instance depth mode: ONE prefill, boundary checkpoint, then all three arms each
    // restored to the boundary. The two-instance version conflated cross-instance prefill
    // determinism with width sensitivity (measured 2026-12-01: 44/44 differ, ~5e-3 per elem at
    // position 1 — a prefill delta class, not one-forward noise).
    qwen::Decoder dec;
    if (!dec.init(arena, cap, &error)) {
      std::printf("FAIL init S: %s\n", error.c_str());
      return 1;
    }
    if (!arm_prefill(dec, "S")) return 1;
    std::string cerr2;
    if (!dec.ensure_checkpoint(&cerr2)) {
      std::printf("FAIL unify ensure_checkpoint: %s\n", cerr2.c_str());
      return 1;
    }
    dec.checkpoint_gdn();
    int scratch[8];
    {
      const auto t0 = std::chrono::steady_clock::now();
      for (int t = 1; t <= n; ++t) {
        if (!dec.step_batch(&ids[size_t(pre + t - 1)], 1, pre + t - 1, scratch, &error)) {
          std::printf("FAIL S-B step_batch(1) %d: %s\n", t, error.c_str());
          return 1;
        }
        b[size_t(t)] = scratch[0];
        cudaDeviceSynchronize();
        cudaMemcpy(hB[size_t(t)].data(), dec.batch_hidden(0), size_t(S::HIDDEN) * 4,
                   cudaMemcpyDeviceToHost);
      }
      tb = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    dec.restore_gdn();
    cudaDeviceSynchronize();
    {
      const auto t0 = std::chrono::steady_clock::now();
      for (int t = 1; t <= n; t += 4) {
        int w = std::min(4, n - t + 1);
        if (!dec.step_batch(&ids[size_t(pre + t - 1)], w, pre + t - 1, scratch, &error)) {
          std::printf("FAIL S-C verify %d: %s\n", t, error.c_str());
          return 1;
        }
        for (int i = 0; i < w; ++i) c[size_t(t + i)] = scratch[i];
        cudaDeviceSynchronize();
        for (int i = 0; i < w; ++i)
          cudaMemcpy(hC[size_t(t + i)].data(),
                     dec.batch_hidden(0) + size_t(i) * S::HIDDEN, size_t(S::HIDDEN) * 4,
                     cudaMemcpyDeviceToHost);
      }
      tc = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    dec.restore_gdn();
    cudaDeviceSynchronize();
    {
      const auto t0 = std::chrono::steady_clock::now();
      for (int t = 1; t <= n; ++t) {
        if (!dec.step(ids[size_t(pre + t - 1)], pre + t - 1, &a[size_t(t)], &error)) {
          std::printf("FAIL S-A step %d: %s\n", t, error.c_str());
          return 1;
        }
      }
      ta = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    cudaDeviceSynchronize();
  } else {
  {
    qwen::Decoder dec;
    if (!dec.init(arena, cap, &error)) {
      std::printf("FAIL init A: %s\n", error.c_str());
      return 1;
    }
    if (!arm_prefill(dec, "A")) return 1;
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 1; t <= n; ++t) {
      if (!dec.step(ids[size_t(pre + t - 1)], pre + t - 1, &a[size_t(t)], &error)) {
        std::printf("FAIL A step %d: %s\n", t, error.c_str());
        return 1;
      }
    }
    ta = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    cudaDeviceSynchronize();
  }
  {
    qwen::Decoder dec;
    if (!dec.init(arena, cap, &error)) {
      std::printf("FAIL init B: %s\n", error.c_str());
      return 1;
    }
    if (!arm_prefill(dec, "B")) return 1;
    const auto t0 = std::chrono::steady_clock::now();
    int scratch[8];
    for (int t = 1; t <= n; ++t) {
      if (!dec.step_batch(&ids[size_t(pre + t - 1)], 1, pre + t - 1, scratch, &error)) {
        std::printf("FAIL B step_batch(1) %d: %s\n", t, error.c_str());
        return 1;
      }
      b[size_t(t)] = scratch[0];
      if (bits_on) {  // trunk hidden row feeding the NEXT token: bit-compare vs the n=4 window's row
        cudaDeviceSynchronize();  // L-20261130-01: non-blocking streams escape the default-stream copy
        cudaMemcpy(hB[size_t(t)].data(), dec.batch_hidden(0), size_t(S::HIDDEN) * 4,
                   cudaMemcpyDeviceToHost);
      }
    }
    tb = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    cudaDeviceSynchronize();
  }
  {
    qwen::Decoder dec;
    if (!dec.init(arena, cap, &error)) {
      std::printf("FAIL init C: %s\n", error.c_str());
      return 1;
    }
    if (!arm_prefill(dec, "C")) return 1;
    const auto t0 = std::chrono::steady_clock::now();
    int scratch[8];
    for (int t = 1; t <= n; t += 4) {
      int w = std::min(4, n - t + 1);
      if (!dec.step_batch(&ids[size_t(pre + t - 1)], w, pre + t - 1, scratch, &error)) {
        std::printf("FAIL C verify %d: %s\n", t, error.c_str());
        return 1;
      }
      for (int i = 0; i < w; ++i) c[size_t(t + i)] = scratch[i];
      if (bits_on) {  // window row i's output hidden == the state token t+i+1 will be decoded from
        cudaDeviceSynchronize();  // L-20261130-01: drain before reading the batch scratch
        for (int i = 0; i < w; ++i)
          cudaMemcpy(hC[size_t(t + i)].data(),
                     dec.batch_hidden(0) + size_t(i) * S::HIDDEN, size_t(S::HIDDEN) * 4,
                     cudaMemcpyDeviceToHost);
      }
    }
    tc = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    cudaDeviceSynchronize();
  }
  }  // single_bits else-branch (three-instance arms)
  int dab = 0, dbc = 0;
  int shown = 0;
  for (int t = 1; t <= n; ++t) {
    if (a[size_t(t)] != b[size_t(t)]) ++dab;
    if (b[size_t(t)] != c[size_t(t)]) ++dbc;
    if ((a[size_t(t)] != b[size_t(t)] || b[size_t(t)] != c[size_t(t)]) && shown < 12) {
      ++shown;
      std::printf("DIVERGE t=%d A=%d B=%d C=%d\n", t, a[size_t(t)], b[size_t(t)], c[size_t(t)]);
    }
  }
  std::printf("INFO arms: A scalar %.1f tok/s | B batch1 %.1f tok/s | C batch4 %.1f tok/s\n", n / ta,
              n / tb, n / tc);
  if (bits_on) {
    int npos = 0, first = -1;
    size_t nel = 0;
    float worst = 0.0f;
    for (int t = 1; t <= n; ++t) {
      if (std::memcmp(hB[size_t(t)].data(), hC[size_t(t)].data(), size_t(S::HIDDEN) * 4) != 0) {
        ++npos;
        if (first < 0) first = t;
        for (int j = 0; j < S::HIDDEN; ++j) {
          const float x = hB[size_t(t)][size_t(j)], y = hC[size_t(t)][size_t(j)];
          if (x != y) ++nel;
          const float d = std::fabs(x - y);
          if (d > worst) worst = d;
        }
      }
    }
    std::printf("INFO hidden-bits B vs C: %d/%d positions differ, first=%d, %zu elems, maxabs %.3g\n",
                npos, n, first, nel, worst);
    if (npos) {  // first-position fingerprints: shift vs stale vs genuine (distinguish without rerun)
      const float* x = hB[1].data();
      const float* y = hC[1].data();
      const float* z = hB[2].data();
      std::printf("INFO fp hB1=[%.4f %.4f %.4f] hC1=[%.4f %.4f %.4f] hB2=[%.4f %.4f %.4f]\n", x[0], x[1],
                  x[2], y[0], y[1], y[2], z[0], z[1], z[2]);
    }
  }
  std::printf("INFO divergences over %d positions: A-vs-B %d, B-vs-C %d\n", n, dab, dbc);
  if (dab == 0 && dbc == 0)
    std::printf("PASS unification premise: one stream across all three formulations\n");
  else if (dab == 0)
    std::printf("NOTE only verify-width rows differ (B-vs-C %d): attention merge tree is the term\n",
                dbc);
  else
    std::printf("NOTE batch n=1 differs from scalar (A-vs-B %d): route reopens\n", dab);
  std::fflush(stdout);
  return 0;
}
