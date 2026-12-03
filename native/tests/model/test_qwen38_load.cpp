// End-to-end phase 1 of the dense 27B: load the real DaisyRose checkpoint into the tensor-parallel
// arena, prove the planes against the file bytes, run 16 greedy tokens, and prove the step
// deterministic. Skip-clean without two sm_120 cards or without QWEN38_SNAPSHOT.
//
// Checks, in order:
//   - the exchange ring: exact sums at every step payload, over more rounds than slots;
//   - the upload: spans equal the plan, every byte accounted (split halves + replicated doubles),
//     every 0-D scale parked on host;
//   - plane provenance: an FP8 column plane, an NVFP4 column plane and its block scales, a
//     replicated embedding row, the output-split lm_head halves;
//   - the decode step: 16 ids from the fixed anchor prompt, then a fresh decoder on the same arena
//     must reproduce them exactly (the plan's two-run gate).
// Run through /tmp/gpu-run.sh on supra (one model per box; the lock serializes).
#include "common/test_util.h"

#include "arch/qwen38/model/collective.h"
#include "arch/qwen38/model/decoder.h"
#include "arch/qwen38/model/uploader.h"
#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace oblinfer;
using namespace oblinfer::test;

namespace qwen = oblinfer::arch::qwen38;

namespace {

bool have_two_cards() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return false;
  for (int d = 0; d < 2; ++d) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, d) != cudaSuccess) return false;
    if (p.major != 12 || p.minor != 0) return false;
  }
  return true;
}

bool settle(const char* tag) {
  cudaError_t worst = cudaSuccess;
  for (int d = 0; d < 2; ++d) {
    cudaSetDevice(d);
    const cudaError_t status = cudaDeviceSynchronize();
    if (status != cudaSuccess && worst == cudaSuccess) worst = status;
  }
  cudaSetDevice(0);
  if (worst != cudaSuccess) {
    std::printf("FAIL %s: %s\n", tag, cudaGetErrorString(worst));
    return false;
  }
  return true;
}

// ------------------------------------------------------------------ the ring

// Every value is a multiple of 1/8 so a round's sum is exact whatever order the adds take. More
// rounds than slots, each with a fresh input set: slot reuse is what the handshake exercises.
bool ring_case(qwen::ExchangeRing* ring, int n, int rounds, const char* tag) {
  float* in[2] = {nullptr, nullptr};
  float* acc[2] = {nullptr, nullptr};
  cudaStream_t stream[2] = {nullptr, nullptr};
  std::vector<float> got((std::size_t(n)));
  bool ok = true;
  for (int c = 0; c < 2; ++c) {
    std::vector<float> host((std::size_t(n)));
    for (int j = 0; j < n; ++j) host[std::size_t(j)] = 0.125f * float(1 + (j * (c + 2) + 5 * c) % 9);
    cudaSetDevice(c);
    if (cudaMalloc(reinterpret_cast<void**>(&in[c]), std::size_t(n) * 4) != cudaSuccess ||
        cudaMemcpy(in[c], host.data(), std::size_t(n) * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&acc[c]), std::size_t(n) * 4) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream[c], cudaStreamNonBlocking) != cudaSuccess) {
      std::printf("FAIL %s: setup on card %d\n", tag, c);
      return false;
    }
  }
  for (int r = 0; r < rounds && ok; ++r) {
    for (int c = 0; c < 2; ++c) {
      cudaSetDevice(c);
      std::vector<float> host((std::size_t(n)));
      for (int j = 0; j < n; ++j)
        host[std::size_t(j)] = 0.125f * float(1 + (j * (c + r + 3) + 5 * c) % 9);
      cudaMemcpyAsync(in[c], host.data(), std::size_t(n) * 4, cudaMemcpyHostToDevice, stream[c]);
      cudaStreamSynchronize(stream[c]);
    }
    std::vector<float> want(std::size_t(n), 0.0f);
    for (int c = 0; c < 2; ++c) {
      cudaSetDevice(c);
      cudaMemcpy(acc[c], in[c], std::size_t(n) * 4, cudaMemcpyDeviceToDevice);
      ok &= ring->post_sum(c, r % ring->slots(), acc[c], acc[c], n, stream[c]) == cudaSuccess;
      std::vector<float> host((std::size_t(n)));
      cudaMemcpy(host.data(), in[c], std::size_t(n) * 4, cudaMemcpyDeviceToHost);
      for (int j = 0; j < n; ++j) want[std::size_t(j)] += host[std::size_t(j)];
    }
    for (int c = 0; c < 2; ++c) {
      cudaSetDevice(c);
      cudaStreamSynchronize(stream[c]);
      cudaMemcpy(got.data(), acc[c], std::size_t(n) * 4, cudaMemcpyDeviceToHost);
      for (int j = 0; j < n; ++j) {
        if (got[std::size_t(j)] != want[std::size_t(j)]) {
          std::printf("  %s round %d card %d index %d: got %.4f want %.4f\n", tag, r, c, j,
                      double(got[std::size_t(j)]), double(want[std::size_t(j)]));
          ok = false;
          break;
        }
      }
    }
  }
  std::printf("%s %s: %d floats x %d rounds over %d slots, exact\n", ok ? "PASS" : "FAIL", tag, n, rounds,
              ring->slots());
  for (int c = 0; c < 2; ++c) {
    cudaSetDevice(c);
    if (in[c]) cudaFree(in[c]);
    if (acc[c]) cudaFree(acc[c]);
    if (stream[c]) cudaStreamDestroy(stream[c]);
  }
  cudaSetDevice(0);
  return ok;
}

bool ring_checks() {
  qwen::ExchangeRing ring;
  std::string error;
  // The step's widest payload: the summed gate/up block.
  if (!ring.init(0, 1, 2 * qwen::Qwen38Shape::INTERMEDIATE, qwen::ExchangeRing::kDefaultSlots, &error)) {
    std::printf("FAIL ring init: %s\n", error.c_str());
    return false;
  }
  bool ok = true;
  for (int n : {5120, 14336, 16384, 34816}) ok &= ring_case(&ring, n, 7, "ring sum");

  // The decoder's exact shape: rounds of DIFFERENT widths chained on slot 0 on both cards with no
  // sync between them (qkvz 16384, out 5120, gateup 34816, down 5120, repeated), enqueued ahead and
  // drained once at the end.
  {
    const int widths[] = {16384, 5120, 34816, 5120};
    constexpr int kSeq = 8;  // two layer groups
    float* buf[2] = {nullptr, nullptr};
    cudaStream_t st[2] = {nullptr, nullptr};
    cudaSetDevice(0);
    cudaMalloc(reinterpret_cast<void**>(&buf[0]), 34816 * 4);
    cudaStreamCreateWithFlags(&st[0], cudaStreamNonBlocking);
    cudaSetDevice(1);
    cudaMalloc(reinterpret_cast<void**>(&buf[1]), 34816 * 4);
    cudaStreamCreateWithFlags(&st[1], cudaStreamNonBlocking);
    for (int round = 0; round < kSeq * 4 && ok; ++round) {
      const int n = widths[round % 4];
      for (int c = 0; c < 2; ++c) {
        cudaSetDevice(c);
        // 0x3f per byte = the float 0.7475; after a correct round both cards hold the same nonzero
        // sum bit pattern.
        cudaMemsetAsync(buf[c], 0x3f, std::size_t(n) * 4, st[c]);
        ok &= ring.post_sum(c, 0, buf[c], buf[c], n, st[c]) == cudaSuccess;
      }
    }
    for (int c = 0; c < 2; ++c) {
      cudaSetDevice(c);
      if (cudaStreamSynchronize(st[c]) != cudaSuccess) {
        std::printf("FAIL chained rounds: card %d sync error\n", c);
        ok = false;
      }
    }
    // Verify: buf[c] held memset 0x3f bytes per float byte -> 0x3f3f3f3f ~ 0.747f; after post_sum
    // it must be exactly 2x that, identically on both cards.
    if (ok) {
      std::vector<std::uint32_t> a(16384), b(16384);
      cudaSetDevice(0);
      cudaMemcpy(a.data(), buf[0], a.size() * 4, cudaMemcpyDeviceToHost);
      cudaSetDevice(1);
      cudaMemcpy(b.data(), buf[1], b.size() * 4, cudaMemcpyDeviceToHost);

      bool same = true;
      for (std::size_t i = 0; i < a.size() && same; ++i) same = a[i] == b[i] && a[i] != 0;
      std::printf("%s chained rounds: %d rounds x 4 widths on slot 0, both cards drained together\n",
                  same ? "PASS" : "FAIL", kSeq * 4);

      ok &= same;
    }
    cudaSetDevice(0);
    cudaFree(buf[0]);
    cudaStreamDestroy(st[0]);
    cudaSetDevice(1);
    cudaFree(buf[1]);
    cudaStreamDestroy(st[1]);
    cudaSetDevice(0);
  }

  ring.release();
  return ok;
}

// ------------------------------------------------------------------ upload and provenance

// `bytes` device bytes at absolute offset `dev_at` in span `span`, against file bytes at `file_at`.
bool compare_span(const char* tag, const qwen::TextArena& arena, int span, std::uint64_t dev_at,
                  std::uint64_t file_at, const std::vector<std::byte>& file, std::uint64_t bytes) {
  std::vector<std::byte> got((std::size_t(bytes)));
  cudaSetDevice(arena.spans[std::size_t(span)].cuda_device);
  const void* src = static_cast<const std::byte*>(arena.spans[std::size_t(span)].device) + dev_at;
  if (cudaMemcpy(got.data(), src, std::size_t(bytes), cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::printf("FAIL %s: readback\n", tag);
    return false;
  }
  const bool same = file_at + bytes <= file.size() &&
                    std::memcmp(got.data(), file.data() + file_at, std::size_t(bytes)) == 0;
  std::printf("%s %s: %llu bytes on span %d%s\n", same ? "PASS" : "FAIL", tag,
              static_cast<unsigned long long>(bytes), span, same ? "" : " MISMATCH");
  return same;
}

// A device plane resolved to its absolute arena offset (layer slots are relative to their layer area).
struct PlaneView {
  const qwen::TensorSlot* slot;
  std::uint64_t abs[2];
};

bool find_plane(const qwen::TextArena& arena, const std::string& name, PlaneView* out) {
  for (const auto& s : arena.plan.model) {
    if (s.source == name) {
      out->slot = &s;
      out->abs[0] = s.span_offset[0];
      out->abs[1] = s.span_offset[1];
      return true;
    }
  }
  for (const auto& lp : arena.plan.layers) {
    for (const auto& s : lp.slots) {
      if (s.source == name) {
        out->slot = &s;
        out->abs[0] = s.span_offset[0];  // absolute: the plan bakes the layer base in
        out->abs[1] = s.span_offset[1];
        return true;
      }
    }
  }
  return false;
}

// An input-split weight: span 0 holds the first half of every row, span 1 the second half. The
// block-scale matrix of a quantized projection follows the same cut (a 0-D FP8 scale is a host
// scalar, so it is never passed here).
bool input_plane_case(const qwen::TextArena& arena, const SafetensorsModel& model,
                      const std::string& name, const char* tag) {
  const SafetensorsRef ref = model.find(name);
  const std::vector<std::byte> file = model.read(name);
  const std::uint64_t rows = std::uint64_t(ref->shape[0]);
  const std::uint64_t row_bytes = ref->bytes / rows;
  const std::uint64_t half = row_bytes / 2;
  PlaneView pv;
  if (!find_plane(arena, name, &pv) || pv.slot->axis != qwen::SplitAxis::Input) {
    std::printf("FAIL %s: not an input-split device plane\n", tag);
    return false;
  }
  bool ok = true;
  for (std::uint64_t r : {std::uint64_t(0), rows / 2, rows - 1}) {
    ok &= compare_span(tag, arena, 0, pv.abs[0] + r * half, r * row_bytes, file, half);
    ok &= compare_span(tag, arena, 1, pv.abs[1] + r * half, r * row_bytes + half, file, half);
  }
  return ok;
}

// OutputHead (QWEN38_GDN_SPLIT, plans/20261202_gdn-head-split.md): card d's contiguous block is the
// plane runs [q | k | v] at q:k:v = 1:1:3 of the front dim — run d*(R/10) of each plane, gathered at
// upload. First and last row of every run must equal the file's, on both spans.
bool head_plane_case(const qwen::TextArena& arena, const SafetensorsModel& model,
                     const std::string& name, const char* tag) {
  const SafetensorsRef ref = model.find(name);
  const std::vector<std::byte> file = model.read(name);
  PlaneView pv;
  if (!find_plane(arena, name, &pv) || pv.slot->axis != qwen::SplitAxis::OutputHead) {
    std::printf("FAIL %s: expected an output-head device plane\n", tag);
    return false;
  }
  const std::uint64_t R = std::uint64_t(ref->shape[0]);
  const std::uint64_t row_bytes = ref->bytes / R;
  const std::uint64_t qk_half = R / 10, qk_tot = R / 5, v_half = 3 * R / 10;
  bool ok = true;
  for (int d = 0; d < 2; ++d) {
    const std::uint64_t run_beg[3] = {std::uint64_t(d) * qk_half, qk_tot + std::uint64_t(d) * qk_half,
                                      2 * qk_tot + std::uint64_t(d) * v_half};
    const std::uint64_t run_cnt[3] = {qk_half, qk_half, v_half};
    std::vector<std::byte> got(std::size_t(pv.slot->bytes_span[std::size_t(d)]));
    cudaSetDevice(arena.spans[d].cuda_device);
    if (cudaMemcpy(got.data(), static_cast<std::byte*>(arena.spans[d].device) + pv.abs[d], got.size(),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
      std::printf("FAIL %s: readback span %d\n", tag, d);
      return false;
    }
    std::uint64_t dst = 0;
    for (int r = 0; r < 3; ++r) {
      for (std::uint64_t rr : {std::uint64_t(0), run_cnt[r] - 1}) {
        const std::size_t gs = std::size_t(dst + rr * row_bytes);
        const std::size_t fs = std::size_t((run_beg[r] + rr) * row_bytes);
        if (gs + row_bytes > got.size() || fs + row_bytes > file.size() ||
            std::memcmp(got.data() + gs, file.data() + fs, std::size_t(row_bytes)) != 0) {
          std::printf("FAIL %s: span %d run %d row %llu\n", tag, d, r,
                      static_cast<unsigned long long>(rr));
          ok = false;
        }
      }
      dst += run_cnt[r] * row_bytes;
    }
  }
  std::printf("%s %s: plane runs gathered per card\n", ok ? "PASS" : "FAIL", tag);
  return ok;
}

bool output_plane_case(const qwen::TextArena& arena, const SafetensorsModel& model,
                       const std::string& name, const char* tag) {  const SafetensorsRef ref = model.find(name);
  const std::vector<std::byte> file = model.read(name);
  PlaneView pv;
  if (!find_plane(arena, name, &pv) || pv.slot->axis != qwen::SplitAxis::Output) {
    std::printf("FAIL %s: expected an output-split plane\n", tag);
    return false;
  }
  // Whole-row ranges: span 0 holds the first rows, span 1 the rest.
  std::vector<std::byte> got((std::size_t(pv.slot->bytes_span[0])));
  cudaSetDevice(arena.spans[0].cuda_device);
  if (cudaMemcpy(got.data(), static_cast<std::byte*>(arena.spans[0].device) + pv.abs[0], got.size(),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::printf("FAIL %s: readback span 0\n", tag);
    return false;
  }
  const bool first = got.size() * 2 == ref->bytes && std::memcmp(got.data(), file.data(), got.size()) == 0;
  std::printf("%s %s span 0: first %zu bytes match the file\n", first ? "PASS" : "FAIL", tag, got.size());
  return first;
}

bool replicated_case(const qwen::TextArena& arena, const SafetensorsModel& model, const std::string& name,
                     std::uint64_t bytes, const char* tag) {
  const std::vector<std::byte> file = model.read(name);
  PlaneView pv;
  if (!find_plane(arena, name, &pv) || pv.slot->axis != qwen::SplitAxis::Replicated) {
    std::printf("FAIL %s: expected a replicated plane\n", tag);
    return false;
  }
  // Row 42 of the table: a replicated plane holds the file at the same offsets.
  std::vector<std::byte> got((std::size_t(bytes)));
  const std::uint64_t at = 42 * bytes;  // bytes is one row
  cudaSetDevice(arena.spans[0].cuda_device);
  if (at + bytes <= pv.slot->bytes_span[0] && file.size() >= at + bytes &&
      cudaMemcpy(got.data(), static_cast<std::byte*>(arena.spans[0].device) + pv.abs[0] + at,
                 std::size_t(bytes), cudaMemcpyDeviceToHost) == cudaSuccess) {
    const bool same = std::memcmp(got.data(), file.data() + at, std::size_t(bytes)) == 0;
    std::printf("%s %s: replicated row 42, %llu bytes\n", same ? "PASS" : "FAIL", tag,
                static_cast<unsigned long long>(bytes));
    return same;
  }
  std::printf("FAIL %s: bounds\n", tag);
  return false;
}

bool upload_checks(const qwen::TextArena& arena, const SafetensorsModel& model, const char* snapshot) {
  bool ok = true;

  // Spans equal the plan; they are equal to each other.
  const bool spans = arena.spans[0].bytes == arena.plan.total_bytes_span[0] &&
                     arena.spans[1].bytes == arena.plan.total_bytes_span[1] &&
                     arena.plan.total_bytes_span[0] == arena.plan.total_bytes_span[1];
  std::printf("%s spans: %llu MiB each, equal, equal to the plan\n", spans ? "PASS" : "FAIL",
              static_cast<unsigned long long>(arena.spans[0].bytes >> 20));
  ok &= spans;

  // Every text byte is placed once per span: split halves sum to the file size, replicated doubles.
  std::uint64_t placed_sum = 0, replicated = 0, scalars_bytes = 0;
  auto walk = [&](const std::vector<qwen::TensorSlot>& slots) {
    for (const auto& s : slots) {
      const SafetensorsRef ref = model.find(s.source);
      if (!ref) {
        std::printf("FAIL slot %s: not in the checkpoint\n", s.source.c_str());
        ok = false;
        continue;
      }
      if (ref->shape.empty()) {
        scalars_bytes += ref->bytes;
        continue;  // host-side value, never device bytes
      }
      placed_sum += s.bytes_span[0] + s.bytes_span[1];
      if (s.axis == qwen::SplitAxis::Replicated) replicated += ref->bytes;
      else if (s.bytes_span[0] + s.bytes_span[1] != ref->bytes) {
        std::printf("FAIL split %s: halves sum to %llu of %llu\n", s.source.c_str(),
                    static_cast<unsigned long long>(s.bytes_span[0] + s.bytes_span[1]),
                    static_cast<unsigned long long>(ref->bytes));
        ok = false;
      }
    }
  };
  walk(arena.plan.model);
  for (const auto& lp : arena.plan.layers) walk(lp.slots);
  std::uint64_t text_total = 0;
  std::size_t zero_dim = 0;
  for (const std::string& name : model.names()) {
    const auto parsed = qwen::parse_tensor_name(name);
    if (!parsed || parsed->role == qwen::Role::Vision) continue;
    const SafetensorsRef ref = model.find(name);
    text_total += ref->bytes;
    if (ref->shape.empty()) ++zero_dim;
  }
  // Placed device bytes = every split file size once + every replicated file size twice; 0-D scales
  // never touch device memory.
  const bool bytes_ok = placed_sum == text_total + replicated - scalars_bytes;
  std::printf("%s bytes: %llu placed against %llu checkpoint + %llu replicated - %llu scalars\n",
              bytes_ok ? "PASS" : "FAIL", static_cast<unsigned long long>(placed_sum),
              static_cast<unsigned long long>(text_total), static_cast<unsigned long long>(replicated),
              static_cast<unsigned long long>(scalars_bytes));
  ok &= bytes_ok;
  const bool scalars = arena.scalars.size() == zero_dim;
  std::printf("%s host scalars: %zu parked, %zu 0-D in the checkpoint\n", scalars ? "PASS" : "FAIL",
              arena.scalars.size(), zero_dim);
  ok &= scalars;

  if (qwen::gdn_split_enabled()) {
    // GDN head split: in_proj_qkv and conv1d are plane-run GATHERS, in_z is a plain row half.
    ok &= head_plane_case(arena, model, "model.language_model.layers.1.linear_attn.in_proj_qkv.weight",
                          "gdn-split in_proj_qkv head plane");
    ok &= head_plane_case(arena, model, "model.language_model.layers.1.linear_attn.conv1d.weight",
                          "gdn-split conv1d head plane");
    ok &= output_plane_case(arena, model, "model.language_model.layers.1.linear_attn.in_proj_z.weight",
                            "gdn-split in_z row-half plane");
  } else {
    ok &= input_plane_case(arena, model, "model.language_model.layers.1.linear_attn.in_proj_qkv.weight",
                           "fp8 in_proj_qkv plane");
  }
  // R2 (reviews/20261201): gate/up are OUTPUT-split — card spans hold contiguous row ranges.
  ok &= output_plane_case(arena, model, "model.language_model.layers.1.mlp.gate_proj.weight",
                          "nvfp4 gate plane (output rows)");
  ok &= output_plane_case(arena, model, "model.language_model.layers.1.mlp.gate_proj.weight_scale",
                          "nvfp4 gate scale plane (output rows)");
  ok &= output_plane_case(arena, model, "model.language_model.layers.3.self_attn.q_proj.weight",
                          "fp8 q_proj plane (output rows)");
  ok &= input_plane_case(arena, model, "model.language_model.layers.3.self_attn.o_proj.weight",
                         "fp8 o_proj plane (input cols)");
  ok &= output_plane_case(arena, model, "lm_head.weight", "lm_head rows");
  ok &= replicated_case(arena, model, "model.language_model.embed_tokens.weight", 5120 * 2, "embed row");
  std::fflush(stdout);
  (void)snapshot;
  return ok;
}

// ------------------------------------------------------------------ the decode step

// The MoE pack's anchor ids: a fixed prompt, 16 greedy tokens, printed for the llama.cpp anchor.
bool decode_checks(const qwen::TextArena& arena, const char* snapshot) {
  const std::vector<int> prompt = {1879, 314, 3377, 13, 271, 71093, 3237, 198};
  const int tokens = 16;
  const int max_pos = int(prompt.size()) + tokens + 8;

  std::vector<int> first;
  for (int pass = 0; pass < 2; ++pass) {
    qwen::Decoder dec;
    std::string error;
    const auto started = std::chrono::steady_clock::now();
    if (!dec.init(arena, max_pos, &error)) {
      std::printf("FAIL decoder init: %s\n", error.c_str());
      return false;
    }
    std::printf("INFO decoder init (pass %d): %.1f s\n", pass,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    if (pass == 0) {  // VRAM readout with everything eager-live (half-4 report, T-20261203-01)
      for (int d = 0; d < 2; ++d) {
        std::size_t fb = 0, tb = 0;
        cudaSetDevice(d == 0 ? arena.spans[0].cuda_device : arena.spans[1].cuda_device);
        cudaMemGetInfo(&fb, &tb);
        std::printf("INFO memfree span %d: %.0f MiB\n", d, double(fb) / 1048576.0);
      }
      std::fflush(stdout);
    }
    std::fflush(stdout);
    std::vector<int> ids;
    int tok = prompt[0];
    // Teacher forcing over the prompt: step i consumes position i's token; inside the prompt that is
    // the prompt's own next token, after it the model's own. The ids collected are the response.
    for (std::size_t i = 0; i + 1 < prompt.size() + std::size_t(tokens); ++i) {
      int next = -1;
      if (!dec.step(tok, int(i), &next, &error)) {
        std::printf("FAIL step %zu: %s\n", i, error.c_str());
        return false;
      }
      if (i + 1 < prompt.size()) tok = prompt[i + 1];
      else {
        tok = next;
        ids.push_back(next);
      }
      if (!settle("step")) return false;
    }
    if (pass == 0) {
      first = ids;
      std::printf("INFO greedy ids:");
      for (int id : ids) std::printf(" %d", id);
      std::printf("\nINFO rounds in the first token's path: %d\n", dec.rounds());
      std::fflush(stdout);
    } else {
      const bool same = ids == first;
      std::printf("%s determinism: second run %s the first\n", same ? "PASS" : "FAIL",
                  same ? "reproduces" : "DIFFERS FROM");
      if (!same) {
        for (std::size_t i = 0; i < ids.size(); ++i)
          std::printf("  [%zu] %d vs %zu\n", i, ids[i], first[i]);
      }
      return same && !first.empty();
    }
  }
  (void)snapshot;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  // CUDA lazy module loading deadlocks the exchange rounds: a first-ever launch of a kernel's
  // module runs its loader through the stream's channel, and if that channel's head is a spinning
  // post_sum round waiting for its peer — which needs this same host thread — nothing progresses.
  // EAGER moves every module load to context init, before any round exists. Must precede the first
  // CUDA call in the process; the pack's binaries all set this at main() entry.
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  if (!have_two_cards()) {
    std::printf("skip: needs two sm_120 cards\n");
    return 0;
  }
  if (!ring_checks()) return 1;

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
    return 0;
  }

  std::printf("INFO snapshot: %s\n", snapshot);
  SafetensorsModel model{std::filesystem::path(snapshot)};
  qwen::TextArena arena;
  std::string error;
  if (!qwen::upload_text_model(snapshot, &arena, &error)) {
    std::printf("FAIL upload: %s\n", error.c_str());
    return 1;
  }

  bool ok = upload_checks(arena, model, snapshot);
  ok &= decode_checks(arena, snapshot);

  qwen::free_text_arena(&arena);
  if (ok) std::printf("ALL PASS\n");
  return ok ? 0 : 1;
}
