#include "arch/qwen35moe/model/uploader.h"
#include "arch/qwen35moe/model/capacity.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "arch/qwen35moe/kernels/attn/kv_bands.h"
#include "core/safetensors.h"

namespace oblinfer::arch::qwen35moe {
namespace {

// End of the numeric expert id in ".experts.<id>.", or npos for a packed name.
std::size_t expert_digits_end(const std::string& name, std::size_t* digits_begin) {
  const std::size_t at = name.find(".experts.");
  if (at == std::string::npos) return std::string::npos;
  const std::size_t begin = at + std::strlen(".experts.");
  std::size_t end = begin;
  while (end < name.size() && name[end] >= '0' && name[end] <= '9') ++end;
  if (end == begin || end >= name.size() || name[end] != '.') return std::string::npos;
  *digits_begin = begin;
  return end;
}

bool is_per_expert(const std::string& name) {
  std::size_t begin = 0;
  return expert_digits_end(name, &begin) != std::string::npos;
}

// A packed expert block holds every expert in one tensor, so it goes to span 0 whole and no split can shrink it.
bool packed_block(const ExpertBlockPlan& block) {
  return block.slots.empty() || !is_per_expert(block.slots.front().source);
}

// The dense mirror's per-layer areas are 256-byte aligned, the unit the tensor-parallel planes use.
std::uint64_t align_up(std::uint64_t value, std::uint64_t unit) { return (value + unit - 1) / unit * unit; }

// What each span must still hold when the upload ends: the decoder's workspace, plus its share of the cache. A
// split chosen only against free memory fills a span to the brim, and the decoder's first cache allocation then
// fails long after the upload looked healthy.
//
// The workspace is the decoder's scratch, state, tables and logits: 85 MiB beyond the arena on span 0 and under
// 10 MiB on span 1 when measured after init on supra, so 512 MiB covers both with room for the graph path.
constexpr std::uint64_t kWorkspaceBytes = kCapacityWorkspaceBytes;

// The request as the caller wrote it: the decoder's own env names and fallbacks, and the same position count.
CacheType capacity_request(const char* name) {
  const char* v = std::getenv(name);
  if (!v) return CacheType::Bf16;  // the decoder's fallback
  const std::string t(v);
  if (t == "q8_0") return CacheType::Q8_0;
  if (t == "q4_0") return CacheType::Q4_0;
  return CacheType::Bf16;
}

std::uint64_t capacity_max_pos() {
  const char* v = std::getenv("QWEN35MOE_MAXPOS");
  if (!v || !*v) return MAX_POS;
  const long long n = std::atoll(v);
  return n > 0 ? std::uint64_t(n) : MAX_POS;
}

std::uint64_t capacity_reserve(int device) {
  const char* both = std::getenv("QWEN35MOE_RESERVE_MIB");
  const char* one = std::getenv(device == 0 ? "QWEN35MOE_RESERVE_MIB_0" : "QWEN35MOE_RESERVE_MIB_1");
  const char* pick = one && *one ? one : both;
  if (!pick || !*pick) return 0;
  const long long mib = std::atoll(pick);
  return mib > 0 ? std::uint64_t(mib) << 20 : 0;
}


// Selects the two CUDA device indices [span 0 (primary, hosts MTP drafter), span 1 (secondary)].
// Priority: explicit arguments -> QWEN35MOE_DEVICES=a,b -> auto (pick GPU 1 first if it has >512 MiB
// more free VRAM than GPU 0, which matches turbo's desktop GPU 0 + clean GPU 1 topology).
bool resolve_device_pair(int primary, int secondary, int devs[2], std::string* error) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
    if (error) *error = "qwen35moe requires at least 2 CUDA devices (got " + std::to_string(count) + ")";
    return false;
  }
  if (primary >= 0 && secondary >= 0) {
    if (primary >= count || secondary >= count || primary == secondary) {
      if (error) *error = "invalid device pair (" + std::to_string(primary) + ", " + std::to_string(secondary) + ")";
      return false;
    }
    devs[0] = primary;
    devs[1] = secondary;
    return true;
  }
  if (const char* env = std::getenv("QWEN35MOE_DEVICES"); env && *env) {
    int a = -1, b = -1;
    if (std::sscanf(env, "%d,%d", &a, &b) == 2 && a >= 0 && b >= 0 && a < count && b < count && a != b) {
      devs[0] = a;
      devs[1] = b;
      return true;
    }
    if (error) *error = std::string("QWEN35MOE_DEVICES: expected 'a,b' distinct valid device ids, got ") + env;
    return false;
  }
  devs[0] = 0;
  devs[1] = 1;
  std::size_t free0 = 0, total0 = 0, free1 = 0, total1 = 0;
  if (cudaSetDevice(0) == cudaSuccess && cudaMemGetInfo(&free0, &total0) == cudaSuccess &&
      cudaSetDevice(1) == cudaSuccess && cudaMemGetInfo(&free1, &total1) == cudaSuccess) {
    constexpr std::size_t kDesktopDelta = 512ull << 20;
    if (free1 > free0 + kDesktopDelta) {
      devs[0] = 1;
      devs[1] = 0;
      std::fprintf(stderr,
                   "[qwen35moe] auto-selected primary GPU 1 (%zu MiB free) over GPU 0 (%zu MiB free)\n",
                   free1 >> 20, free0 >> 20);
      std::fflush(stderr);
    }
  }
  cudaSetDevice(devs[0]);
  return true;
}
// Theoretical read bandwidth of `device` in bytes/s: the driver's peak memory clock (kHz) times the bus width,
// two transfers per clock. Zero when the driver reports neither, which sends the split back to free memory.
}  // namespace

// ------------------------------------------------------------------------ tensor-parallel placement

namespace {

// One run of a column gather: the file read, the two cards' pitched copies and the sync that frees the staging
// stay under this size, so a tensor is a handful of runs.
constexpr std::uint64_t kGatherStageBytes = 8ull << 20;

// The stored tensor's row geometry for the axis its split refers to: `rows` rows of `row_bytes` in the file and
// `element_bytes` per stored element. Derived from the shape and the byte count, so a dtype never has to be
// named and the NVFP4 weights (one stored byte per two values) come out right.
struct PlaneShape {
  std::uint64_t rows = 0;
  std::uint64_t row_bytes = 0;
  std::uint64_t element_bytes = 0;
};

bool plane_shape(const SafetensorsRef& ref, const TensorSplit& split, PlaneShape* out) {
  const std::vector<std::int64_t>& shape = ref->shape;
  if (shape.empty() || split.extent == 0) return false;
  std::uint64_t numel = 1;
  for (const std::int64_t d : shape) numel *= std::uint64_t(d);
  if (numel == 0 || ref->bytes % numel != 0 || numel % split.extent != 0) return false;
  out->element_bytes = ref->bytes / numel;
  out->rows = numel / split.extent;
  out->row_bytes = out->element_bytes * split.extent;
  return out->element_bytes > 0 && out->rows > 0 && out->row_bytes > 0;
}

}  // namespace

// Both spans hold the model area, every layer's dense area and every layer's expert block; each slot is sized by
// its own split, so the two arenas come out even by construction and the plan's per-span totals are exact.
//
// A plane of whole rows (a replicated tensor, or an output split whose rows are a prefix or suffix) is one
// contiguous file range and goes through the streaming uploader with every other. A column plane is a strided
// slice of every row, so its source rows are staged through pinned memory once and each span takes its own
// columns with one pitched copy per run.
namespace {

// Placement accounting for QWEN35MOE_PLAN_ACCOUNT=1. `placed` is the sum over BOTH spans, exactly as
// `placed_bytes` is, so a Replicated tensor is charged twice against one set of file bytes. That difference —
// not any change of on-card format — is what this report separates out. Fixed-size table, no allocation on
// the upload path, no new includes.
constexpr int kAccN = 7;
constexpr int kAccReplicated = 0, kAccInput = 1, kAccOutput = 2, kAccOutputHead = 3;

struct AccountRow {
  std::uint64_t file = 0;
  std::uint64_t placed = 0;
  int tensors = 0;
  int axis[4] = {0, 0, 0, 0};
};

const char* const kAccName[kAccN] = {"routed-expert", "shared-expert", "lm_head", "embedding",
                                     "vision",        "norm",          "dense/other"};

int account_class(const std::string& n) {
  if (n.find("mlp.experts") != std::string::npos || n.find(".experts.") != std::string::npos) return 0;
  if (n.find("shared_expert") != std::string::npos) return 1;
  if (n.find("lm_head") != std::string::npos) return 2;
  if (n.find("embed_tokens") != std::string::npos) return 3;
  if (n.find("visual") != std::string::npos || n.find("vision") != std::string::npos) return 4;
  if (n.find("norm") != std::string::npos) return 5;
  return 6;
}

int account_axis(SplitAxis a) {
  switch (a) {
    case SplitAxis::Replicated: return kAccReplicated;
    case SplitAxis::Input: return kAccInput;
    case SplitAxis::Output: return kAccOutput;
    case SplitAxis::OutputHead: return kAccOutputHead;
  }
  return kAccReplicated;
}

const char* account_axis_name(int i) {
  switch (i) {
    case kAccInput: return "input";
    case kAccOutput: return "output";
    case kAccOutputHead: return "outhead";
    default: return "repl";
  }
}

}  // namespace

static bool upload_tensor_parallel(const SafetensorsModel& model, const PlacementPlan& plan, bool include_mtp,
                                   const int devs[2], TextArena* out, std::string* error,
                                   std::uint64_t vision_reserve_bytes = 0) {
  auto fail = [&](const std::string& what) {
    if (error) *error = what;
    return false;
  };
  const auto started = std::chrono::steady_clock::now();

  // Preflight the spans against free VRAM. For tp-megatron, default KV is Q8_0 (instead of BF16 which cannot
  // fit 258k on 2x16 GB), degrading cleanly to Q4_0 if a desktop GPU leaves too little headroom.
  {
    const bool meg = plan.mode == PlacementMode::TensorParallelMegatron;
    const bool explicit_kv = std::getenv("QWEN35MOE_CTK") != nullptr || std::getenv("QWEN35MOE_CT_V") != nullptr;
    CacheType fit_k = explicit_kv ? capacity_request("QWEN35MOE_CTK") : (meg ? CacheType::Q8_0 : CacheType::Bf16);
    CacheType fit_v = explicit_kv ? capacity_request("QWEN35MOE_CT_V") : (meg ? CacheType::Q8_0 : CacheType::Bf16);
    const bool even_kv =
        plan.mode == PlacementMode::LayerParallel || plan.mode == PlacementMode::TensorParallelMegatron;
    auto fits_with = [&](CacheType tk, CacheType tv, int* fail_span, std::uint64_t* need_out,
                         std::uint64_t* free_out, std::uint64_t* kv_out) -> bool {
      const std::uint64_t kv_total = capacity_kv_bytes(tk, tv, capacity_max_pos());
      const std::uint64_t kv_first = capacity_kv_bytes_on_span(kv_total, 0);
      for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(devs[d]) != cudaSuccess) return false;
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
        const std::uint64_t kv_here = even_kv ? kv_total / 2 : (d == 0 ? kv_first : kv_total - kv_first);
        // The shared vision tower lives on span 1 (the non-MTP card): price it into that span's fit.
        const std::uint64_t need = std::max<std::uint64_t>(plan.total_bytes_span[std::size_t(d)], 1) +
                                   kWorkspaceBytes + kv_here + capacity_reserve(devs[d]) +
                                   (d == 1 ? vision_reserve_bytes : 0);
        if (need > std::uint64_t(free_b)) {
          *fail_span = d;
          *need_out = need;
          *free_out = std::uint64_t(free_b);
          *kv_out = kv_here;
          return false;
        }
      }
      return true;
    };
    int fail_span = 0;
    std::uint64_t need = 0, free_b = 0, kv_here = 0;
    if (!fits_with(fit_k, fit_v, &fail_span, &need, &free_b, &kv_here)) {
      // Rung 2, matching the ladder `resolve_capacity` already runs for the expert-parallel path
      // (capacity.cpp:104): drop only the VALUE cache to a nibble. Keys carry the score and values only carry
      // the sum, so K8V4 buys the most room for the least accuracy — and it is the format the operator already
      // ruled for llama.cpp on this checkpoint. Jumping straight to K4V4 spends key precision that K8V4 does
      // not need spent, so try K8V4 first and fall through only if it still does not fit.
      if (meg && !explicit_kv && fit_k == CacheType::Q8_0 && fit_v == CacheType::Q8_0 &&
          fits_with(CacheType::Q8_0, CacheType::Q4_0, &fail_span, &need, &free_b, &kv_here)) {
        fit_v = CacheType::Q4_0;
        setenv("QWEN35MOE_CT_V", "q4_0", 1);
        std::fprintf(stderr,
                     "[qwen35moe] capacity: degraded tp-megatron V cache to q4_0 (K8V4, keys stay q8_0) to fit "
                     "desktop/tight GPU at %llu positions\n",
                     static_cast<unsigned long long>(capacity_max_pos()));
      } else if (meg && !explicit_kv && fit_k == CacheType::Q8_0 &&
          fits_with(CacheType::Q4_0, CacheType::Q4_0, &fail_span, &need, &free_b, &kv_here)) {
        fit_k = CacheType::Q4_0;
        fit_v = CacheType::Q4_0;
        setenv("QWEN35MOE_CTK", "q4_0", 1);
        setenv("QWEN35MOE_CT_V", "q4_0", 1);
        std::fprintf(stderr,
                     "[qwen35moe] capacity: degraded tp-megatron KV to q4_0 to fit desktop/tight GPU at %llu positions\n",
                     static_cast<unsigned long long>(capacity_max_pos()));
      } else {
        return fail("the tensor-parallel layout does not fit device " + std::to_string(devs[fail_span]) + ": it needs " +
                    std::to_string(need >> 20) + " MiB, the card has " + std::to_string(free_b >> 20) +
                    " MiB free (weights " + std::to_string(plan.total_bytes_span[std::size_t(fail_span)] >> 20) +
                    ", cache " + std::to_string(kv_here >> 20) + " MiB at " +
                    std::to_string(capacity_max_pos()) + " positions, workspace " +
                    std::to_string(kWorkspaceBytes >> 20) +
                    " MiB); try QWEN35MOE_CTK=q4_0 QWEN35MOE_CT_V=q4_0 or a smaller --max-ctx");
      }
    }
  }

  TextArena arena;
  arena.plan = plan;
  arena.mode = plan.mode;
  for (int d = 0; d < 2; ++d) {
    DeviceSpan span;
    span.cuda_device = devs[d];
    span.bytes = std::max<std::uint64_t>(plan.total_bytes_span[std::size_t(d)], 1);
    if (cudaSetDevice(devs[d]) != cudaSuccess) return fail("cudaSetDevice failed");
    if (cudaMalloc(&span.device, span.bytes) != cudaSuccess) {
      return fail("cudaMalloc of " + std::to_string(span.bytes >> 20) + " MiB on device " +
                  std::to_string(devs[d]) + " failed");
    }
    arena.spans.push_back(span);
  }
  std::vector<UploadRequest> requests[2];
  cudaStream_t streams[2] = {nullptr, nullptr};
  void* stage = nullptr;
  std::uint64_t stage_bytes = 0;
  std::uint64_t placed_bytes = 0;
  std::uint64_t read_bytes = 0;
  int tensors = 0;
  // Per-class placement accounting; see the note on AccountRow. Off unless asked for.
  const bool account_on = std::getenv("QWEN35MOE_PLAN_ACCOUNT") != nullptr;
  AccountRow account[kAccN];

  auto base = [&](int d) { return static_cast<std::byte*>(arena.spans[std::size_t(d)].device); };

  auto place = [&](const TensorSlot& slot, const std::string& source, const std::uint64_t dst[2]) -> bool {
    const SafetensorsRef ref = model.find(source);
    if (!ref) return fail("missing tensor: " + source);
    const TensorSplit& split = slot.split;
    for (int d = 0; d < 2; ++d) {
      arena.placed.push_back({source, d, dst[d], split.bytes[std::size_t(d)], split});
      placed_bytes += split.bytes[std::size_t(d)];
    }
    if (account_on) {
      AccountRow& row = account[account_class(source)];
      row.file += ref->bytes;
      row.placed += split.bytes[0] + split.bytes[1];
      ++row.tensors;
      ++row.axis[account_axis(split.axis)];
    }
    ++tensors;
    if (split.axis == SplitAxis::OutputHead) {
      // GDN head split (qwen35moe 16 K-heads, 32 V-heads -> Q:K:V = 1:1:2 of front dim):
      // card d gets [Q d*qk_half | K d*qk_half | V d*v_half] concatenated contiguously.
      const std::uint64_t rows = ref->shape.empty() ? 0 : std::uint64_t(ref->shape[0]);
      if (rows == 0 || rows % 8 != 0 || ref->bytes % rows != 0) {
        return fail("cannot head-split " + source + ": bad front extent");
      }
      const std::uint64_t row_bytes = ref->bytes / rows;
      const std::uint64_t qk_tot = rows / 4;
      const std::uint64_t qk_half = rows / 8;
      const std::uint64_t v_half = rows / 4;
      for (int d = 0; d < 2; ++d) {
        const std::uint64_t run_beg[3] = {std::uint64_t(d) * qk_half, qk_tot + std::uint64_t(d) * qk_half,
                                          2 * qk_tot + std::uint64_t(d) * v_half};
        const std::uint64_t run_cnt[3] = {qk_half, qk_half, v_half};
        std::uint64_t dst_off = 0;
        for (int r = 0; r < 3; ++r) {
          requests[d].push_back({ref.file, ref->offset + run_beg[r] * row_bytes, run_cnt[r] * row_bytes,
                                 base(d) + dst[d] + dst_off});
          dst_off += run_cnt[r] * row_bytes;
        }
      }
      return true;
    }
    if (split.axis != SplitAxis::Input) {
      for (int d = 0; d < 2; ++d) {
        const std::uint64_t offset =
            split.axis == SplitAxis::Replicated ? 0 : ref->bytes * split.begin[std::size_t(d)] / split.extent;
        requests[d].push_back({ref.file, ref->offset + offset, split.bytes[std::size_t(d)], base(d) + dst[d]});
      }
      return true;
    }
    PlaneShape shape;
    if (!plane_shape(ref, split, &shape)) return fail("cannot split " + source + " on its input axis");
    // Each span's plane row is its own stored column range; the halves are equal today, the sizes are not assumed.
    const std::uint64_t width[2] = {shape.element_bytes * split.count[0],
                                    shape.element_bytes * split.count[1]};
    if (stage == nullptr || stage_bytes < std::max(kGatherStageBytes, shape.row_bytes)) {
      if (stage != nullptr) cudaFreeHost(stage);
      stage_bytes = std::max(kGatherStageBytes, shape.row_bytes);
      if (cudaHostAlloc(&stage, std::size_t(stage_bytes), cudaHostAllocDefault) != cudaSuccess) {
        stage = nullptr;
        return fail("pinned gather staging of " + std::to_string(stage_bytes >> 20) + " MiB failed");
      }
      if (streams[0] == nullptr) {
        for (int d = 0; d < 2; ++d) {
          if (cudaSetDevice(devs[d]) != cudaSuccess) return fail("cudaSetDevice failed");
          if (cudaStreamCreateWithFlags(&streams[d], cudaStreamNonBlocking) != cudaSuccess) {
            return fail("gather stream creation failed");
          }
        }
      }
    }
    const std::uint64_t per_run = std::max<std::uint64_t>(1, stage_bytes / shape.row_bytes);
    for (std::uint64_t row = 0; row < shape.rows; row += per_run) {
      const std::uint64_t n = std::min(per_run, shape.rows - row);
      ref.file->read_range(ref->offset + row * shape.row_bytes, n * shape.row_bytes, stage);
      for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(devs[d]) != cudaSuccess) return fail("cudaSetDevice failed");
        const std::uint64_t first = shape.element_bytes * split.begin[std::size_t(d)];
        const cudaError_t status =
            cudaMemcpy2DAsync(base(d) + dst[d] + row * width[d], std::size_t(width[d]),
                              static_cast<const std::byte*>(stage) + first, std::size_t(shape.row_bytes),
                              std::size_t(width[d]), std::size_t(n), cudaMemcpyHostToDevice, streams[d]);
        if (status != cudaSuccess) return fail("gather copy of " + source + ": " + cudaGetErrorString(status));
      }
      for (int d = 0; d < 2; ++d) {
        if (cudaSetDevice(devs[d]) != cudaSuccess) return fail("cudaSetDevice failed");
        if (cudaStreamSynchronize(streams[d]) != cudaSuccess) return fail("gather sync failed");
      }
      read_bytes += n * shape.row_bytes;
    }
    return true;
  };

  for (const TensorSlot& slot : plan.model) {
    const std::uint64_t dst[2] = {slot.span_offset[0], slot.span_offset[1]};
    if (!place(slot, slot.source, dst)) return false;
  }
  for (const LayerPlan& lp : plan.layers) {
    if (lp.layer == LAYERS && !include_mtp) continue;
    for (const TensorSlot& slot : lp.dense) {
      const std::uint64_t dst[2] = {lp.dense_arena_offset_span[0] + slot.span_offset[0],
                                    lp.dense_arena_offset_span[1] + slot.span_offset[1]};
      if (!place(slot, slot.source, dst)) return false;
    }
    if (!lp.has_experts) continue;
    if (packed_block(lp.experts)) {
      for (const TensorSlot& slot : lp.experts.slots) {
        const std::uint64_t dst[2] = {lp.experts.arena_offset_span[0] + slot.span_offset[0],
                                      lp.experts.arena_offset_span[1] + slot.span_offset[1]};
        if (!place(slot, slot.source, dst)) return false;
      }
      continue;
    }
    for (const TensorSlot& slot : lp.experts.slots) {
      for (int e = 0; e < EXPERTS; ++e) {
        const std::uint64_t row = std::uint64_t(e);
        const std::uint64_t dst[2] = {
            lp.experts.arena_offset_span[0] + row * lp.experts.stride_span[0] + slot.span_offset[0],
            lp.experts.arena_offset_span[1] + row * lp.experts.stride_span[1] + slot.span_offset[1]};
        if (!place(slot, with_expert(slot.source, e), dst)) return false;
      }
    }
  }

  for (int d = 0; d < 2; ++d) {
    if (requests[d].empty()) continue;
    if (cudaSetDevice(devs[d]) != cudaSuccess) return fail("cudaSetDevice failed");
    DeviceUploader uploader({}, devs[d]);
    uploader.upload(requests[d], nullptr);
  }
  if (streams[0] != nullptr) {
    for (int d = 0; d < 2; ++d) {
      cudaSetDevice(devs[d]);
      cudaStreamDestroy(streams[d]);
    }
  }
  if (stage != nullptr) cudaFreeHost(stage);
  cudaSetDevice(arena.spans[0].cuda_device);

  arena.tensors = tensors;
  arena.uploaded_bytes = placed_bytes;
  arena.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  std::fprintf(stderr,
               "[qwen35moe] tensor-parallel placement (%s): %llu + %llu MiB of weights on the two cards, %d "
               "planes (%.2f GB), %.2f GB read, %.1f s\n",
              plan.mode == PlacementMode::TensorParallelMegatron ? "megatron (column+row, 80 rounds)"
              : plan.mode == PlacementMode::TensorParallelOutput ? "output axis"
              : plan.mode == PlacementMode::TensorParallelMixed  ? "input axis, experts output axis"
              : plan.mode == PlacementMode::LayerParallel        ? "layer split"
                                                                 : "input axis",
              static_cast<unsigned long long>(arena.spans[0].bytes >> 20),
              static_cast<unsigned long long>(arena.spans[1].bytes >> 20), tensors,
               double(placed_bytes) / 1e9, double(read_bytes) / 1e9, arena.seconds);
  if (account_on) {
    // `read_bytes` above is NOT the file total: it accumulates only in the SplitAxis::Input gather branch, so
    // it counts staged rows and nothing else. This table is the real file-vs-card comparison.
    std::uint64_t tf = 0, tp = 0;
    int tn = 0;
    std::fprintf(stderr,
                 "[qwen35moe] placement accounting: file = bytes in the checkpoint, placed = bytes on BOTH "
                 "cards, so a replicated tensor is charged twice against one set of file bytes\n");
    std::fprintf(stderr, "  %-14s %8s %11s %11s %7s  %s\n", "class", "tensors", "file GB", "placed GB", "ratio",
                 "axes");
    for (int c = 0; c < kAccN; ++c) {
      const AccountRow& r = account[c];
      if (r.tensors == 0) continue;
      tf += r.file;
      tp += r.placed;
      tn += r.tensors;
      char axes[96];
      int o = 0;
      for (int a = 0; a < 4 && o < int(sizeof axes) - 16; ++a) {
        if (r.axis[a] == 0) continue;
        o += std::snprintf(axes + o, sizeof(axes) - std::size_t(o), "%s%s=%d", o ? " " : "", account_axis_name(a),
                           r.axis[a]);
      }
      if (o == 0) std::snprintf(axes, sizeof axes, "-");
      std::fprintf(stderr, "  %-14s %8d %11.3f %11.3f %7.3f  %s\n", kAccName[c], r.tensors, double(r.file) / 1e9,
                   double(r.placed) / 1e9, r.file ? double(r.placed) / double(r.file) : 0.0, axes);
    }
    // Not per card: the spans are deliberately unequal now (the Megatron MTP block is span-0-only), so a
    // placed/2 figure describes neither card. The per-span MiB are on the placement line above.
    std::fprintf(stderr, "  %-14s %8d %11.3f %11.3f %7.3f  (excess over file %.3f GB; per-span MiB above)\n",
                 "TOTAL", tn, double(tf) / 1e9, double(tp) / 1e9, tf ? double(tp) / double(tf) : 0.0,
                 double(tp - tf) / 1e9);
    std::fflush(stderr);
  }
  // TODO(tp, plan step 3): the decoder must learn this layout before `tp` can serve. decoder.cu resolves a name
  // to one span and reads every matmul whole, so it needs (a) span_layout() per (name, span) from the arena's
  // `placed` table, (b) each input-split matmul launched over its own columns with the partials reduced by
  // TwoCardSum on both cards, (c) the router and the vocabulary tensors whole on both spans, which this plan
  // already leaves them, and (d) one collective per matmul call site (~290 per token). Until that lands,
  // QWEN35MOE_SPLIT_MODE defaults to `tp` on a matching pair.
  std::fflush(stderr);
  *out = std::move(arena);
  return true;
}

std::uint64_t device_bandwidth(int cuda_device) {
  int clock_khz = 0, bus_bits = 0;
  if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, cuda_device) != cudaSuccess) return 0;
  if (cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, cuda_device) != cudaSuccess) return 0;
  if (clock_khz <= 0 || bus_bits <= 0) return 0;
  return std::uint64_t(clock_khz) * 1000ull * 2ull * std::uint64_t(bus_bits) / 8ull;
}

std::string with_expert(const std::string& name, int expert) {
  std::size_t begin = 0;
  const std::size_t end = expert_digits_end(name, &begin);
  if (end == std::string::npos) return name;
  return name.substr(0, begin) + std::to_string(expert) + name.substr(end);
}

bool upload_text_model(const std::filesystem::path& snapshot_dir, bool include_mtp, int experts_on_first,
                       TextArena* out, std::string* error, int primary_device, int secondary_device,
                       std::uint64_t vision_reserve_bytes, bool drafter_wanted) {
  auto fail = [&](const std::string& what) {
    if (error) *error = what;
    return false;
  };

  std::unique_ptr<SafetensorsModel> model;
  try {
    model = std::make_unique<SafetensorsModel>(snapshot_dir);
  } catch (const std::exception& e) {
    return fail(std::string("open checkpoint: ") + e.what());
  }

  std::vector<TensorSize> sizes;
  sizes.reserve(model->size());
  for (const std::string& name : model->names()) {
    SafetensorsRef ref = model->find(name);
    if (!ref) continue;
    TensorSize size{name, ref->bytes, {}};
    size.shape.reserve(ref->shape.size());
    for (const std::int64_t d : ref->shape) size.shape.push_back(std::uint64_t(d));
    sizes.push_back(std::move(size));
  }

  // QWEN35MOE_SPLIT_MODE picks the layout: `tp` (the default, dense planes on the input axis and the routed
  // experts on the output axis), `tp-in` for every plane on the input axis, `ep` for an unequal pair or a narrow
  // link, and `tp-output` for every plane on the output axis.
  // No override means the topology decides, and on a matching pair that is tensor parallel: measured faster at
  // every depth (166.4 / 158.5 / 118.7 tok/s at 1k / 32k / 258048 against ep's 158.5 / 144.7 / 104.4).
  // The default the parser gives an empty string: the expert split, per the 2026-11-30 ruling (prefill 106.4
  // ms/block against the mixed layout's 283.2 at 251k, and the only layout that fits a 32 GB pair with a desktop
  // on one card). The tensor-parallel names stay reachable.
  // Default placement is True Megatron TP (`tp-megatron`, 80x 2048-float rounds, unified pp + tg + MTP spec).
  // Explicit QWEN35MOE_SPLIT_MODE=ep|tp|tp-in|tp-output|tp-megatron|layer overrides cleanly.
  PlacementMode mode = PlacementMode::TensorParallelMegatron;
  if (const char* text = std::getenv("QWEN35MOE_SPLIT_MODE")) {
    const std::optional<PlacementMode> parsed = parse_placement_mode(text);
    if (!parsed) {
      return fail("QWEN35MOE_SPLIT_MODE: expected ep, tp, tp-in, tp-output, tp-megatron or layer, got " +
                  std::string(text));
    }
    mode = *parsed;
  }

  int devs[2] = {0, 1};
  if (!resolve_device_pair(primary_device, secondary_device, devs, error)) return false;

  std::string plan_error;
  const auto planned = plan_placement(sizes, &plan_error, mode, include_mtp, drafter_wanted);
  if (!planned) return fail("placement: " + plan_error);
  const PlacementPlan& plan = *planned;
  if (mode != PlacementMode::ExpertParallel) {
    return upload_tensor_parallel(*model, plan, include_mtp, devs, out, error, vision_reserve_bytes);
  }

  // Model area size: the planner lays the model slots out from 0, so the area ends at the last slot's end.
  // Rounded up to the dense slot alignment, because the layer dense areas are laid out behind it and their
  // tensors are staged by 16-byte `cp.async` copies (placement.cpp, kDenseSlotAlign).
  std::uint64_t model_bytes = 0;
  for (const TensorSlot& slot : plan.model) {
    const SafetensorsRef ref = model->find(slot.source);
    if (!ref) return fail("missing tensor: " + slot.source);
    model_bytes = std::max(model_bytes, slot.offset + ref->bytes);
  }
  model_bytes = align_up(model_bytes, 16);

  constexpr int kSpans = 2;
  std::uint64_t expert_stride_sum = 0;  // bytes one expert adds to a span, every per-expert layer summed
  std::uint64_t packed_expert_bytes = 0;
  std::uint64_t dense_bytes = 0;
  for (const LayerPlan& lp : plan.layers) {
    dense_bytes += lp.dense_bytes;
    if (!lp.has_experts) continue;
    if (packed_block(lp.experts)) {
      packed_expert_bytes += lp.experts.bytes;
    } else {
      expert_stride_sum += lp.experts.stride;
    }
  }

  // The dense mirror: span 1 holds a copy of every layer's dense slots, so the chunk can give each card a range
  // of its rows (decoder.h). Off by default: measured on supra (2x 5070 Ti, K8V8, 256-row chunks, 2026-11-29) it
  // costs 6-8% of prefill, 3146 -> 2900 tok/s at 1024, 3199 -> 2934 at 4096 and 2315 -> 2175 at 16384, because
  // the chunk is expert- and recurrence-bound rather than dense-bound and each per-layer round trip is a 2 MB
  // activation on a 25 GB/s link. QWEN35MOE_DENSE_MIRROR=1 turns it on; decoder.h carries the staged profile.
  const char* mirror_env = std::getenv("QWEN35MOE_DENSE_MIRROR");
  const bool mirror = mirror_env != nullptr && std::string(mirror_env) != "0";
  std::vector<std::uint64_t> mirror_offset(plan.layers.size(), 0);
  std::uint64_t mirror_bytes = 0;    // the area, alignment included
  std::uint64_t mirror_content = 0;  // the tensors in it, which is what the upload moves
  if (mirror) {
    for (std::size_t i = 0; i < plan.layers.size(); ++i) {
      const LayerPlan& lp = plan.layers[i];
      if (lp.layer == LAYERS && !include_mtp) continue;
      if (lp.dense_bytes == 0) continue;
      mirror_offset[i] = align_up(mirror_bytes, 256);
      mirror_bytes = mirror_offset[i] + lp.dense_bytes;
      mirror_content += lp.dense_bytes;
    }
  }

  // The cache this run will ask for: one decision from the ladder, priced once and then used by both the fit
  // here and the decoder's allocation.
  struct CapacityStep {
    std::uint64_t kv_total = 0;
    CacheType k = CacheType::Bf16;
    CacheType v = CacheType::Bf16;
    std::uint64_t max_pos = 0;
  } decision_cache;
  {
    CapacityInputs ci;
    ci.weights_span[0] = model_bytes + dense_bytes;
    const std::uint64_t mirror_probe = mirror_bytes;
    ci.weights_span[1] = mirror_probe;
    for (int d = 0; d < 2; ++d) {
      std::size_t free_b = 0, total_b = 0;
      if (cudaSetDevice(devs[d]) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return fail("cannot query the free memory of device " + std::to_string(devs[d]));
      }
      ci.free_span[d] = std::uint64_t(free_b);
      ci.reserve_span[d] = capacity_reserve(devs[d]);
    }
    const CapacityDecision dec = resolve_capacity(ci, capacity_request("QWEN35MOE_CTK"),
                                                  capacity_request("QWEN35MOE_CT_V"), capacity_max_pos());
    if (!dec.fits) return fail("capacity: " + dec.note);
    if (dec.degraded) {
      std::fprintf(stderr, "[qwen35moe] capacity: %s (K=%s V=%s at %llu positions)\n", dec.note.c_str(),
                   capacity_kv_name(dec.k), capacity_kv_name(dec.v),
                   static_cast<unsigned long long>(dec.max_pos));
      // The decoder parses the same names, and it runs after this: publish the accepted formats so what was
      // priced here is what gets allocated.
      setenv("QWEN35MOE_CTK", capacity_kv_name(dec.k), 1);
      setenv("QWEN35MOE_CT_V", capacity_kv_name(dec.v), 1);
    }
    decision_cache.kv_total = capacity_kv_bytes(dec.k, dec.v, dec.max_pos);
    decision_cache.k = dec.k;
    decision_cache.v = dec.v;
    decision_cache.max_pos = dec.max_pos;
  }

  int split = experts_on_first;
  ExpertSplit decision;
  if (split < 0) {
    // The step waits for the slower card, so the split that finishes both together is proportional to their
    // read bandwidth; the free memory decides only how far the fit allows it to go.
    ExpertFit fit;
    fit.per_expert_bytes = expert_stride_sum;
    fit.packed_bytes = packed_expert_bytes;
    for (int d = 0; d < kSpans; ++d) {
      std::size_t free_b = 0, total_b = 0;
      if (cudaSetDevice(devs[d]) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return fail("cannot query the free memory of device " + std::to_string(devs[d]));
      }
      const std::uint64_t reserve = kWorkspaceBytes + capacity_kv_bytes_on_span(decision_cache.kv_total, d) +
                                    capacity_reserve(devs[d]) + (d == 1 ? vision_reserve_bytes : 0);
      const std::uint64_t weights = d == 0 ? model_bytes + dense_bytes : mirror_bytes;
      const std::uint64_t needed = weights + reserve;
      fit.room[d] = std::uint64_t(free_b) > needed ? std::uint64_t(free_b) - needed : 0;
      fit.bandwidth[d] = device_bandwidth(devs[d]);
    }
    decision = plan_expert_split(fit);
    if (!decision.fits) {
      return fail("the routed experts do not fit both cards: " + std::to_string(fit.room[0] >> 20) +
                  " MiB free for experts on device 0 and " + std::to_string(fit.room[1] >> 20) +
                  " MiB on device 1, each expert " + std::to_string(fit.per_expert_bytes >> 20) +
                  " MiB; the cache priced here is " + std::to_string(decision_cache.kv_total >> 20) +
                  " MiB at " + std::to_string(decision_cache.max_pos) +
                  " positions, so a smaller -c or -ctv q4_0 is what buys the room");
    }
    split = decision.experts_on_first;
    std::fprintf(stderr,
                 "[qwen35moe] expert split %d/%d: bandwidth %.0f/%.0f GB/s, %.0f/%.0f MiB free for experts, "
                 "bandwidth split %d, fit range %d..%d%s\n",
                 split, EXPERTS - split, double(fit.bandwidth[0]) / 1e9, double(fit.bandwidth[1]) / 1e9,
                 double(fit.room[0]) / (1u << 20), double(fit.room[1]) / (1u << 20), decision.ideal,
                 decision.fit_low, decision.fit_high,
                 decision.bandwidth_balanced ? ""
                 : decision.bandwidth_symmetric ? " (the two cards read alike, so halves)"
                                                : " (the fit holds it below the bandwidth split)");
    std::fflush(stderr);
  }
  split = std::clamp(split, 0, EXPERTS);

  // Layout per span. Span 0: model area, then every layer's dense slots, then experts [0, split).
  // Span 1: the mirrored dense areas, then experts [split, EXPERTS). A dense slot keeps its offset inside its
  // layer's area on both spans, so one slot offset addresses the tensor on either card.
  struct LayerSpan {
    std::uint64_t dense = 0;    // span 0 only
    std::uint64_t experts[2] = {0, 0};  // base of the layer's block on each span
    std::uint64_t experts_per_span[2] = {0, 0};
  };
  std::vector<LayerSpan> layout(plan.layers.size());
  std::uint64_t cursor[kSpans] = {model_bytes, mirror_bytes};
  for (std::size_t i = 0; i < plan.layers.size(); ++i) {
    const LayerPlan& lp = plan.layers[i];
    layout[i].dense = cursor[0];
    cursor[0] += lp.dense_bytes;
    if (!lp.has_experts) continue;
    // An expert block base is where a 16-byte row load lands, and the layer areas before it are sized by tensor
    // bytes, so the cursor can sit at 8 mod 16 (the MTP block's base did, and the uint4 loads faulted there).
    // Every block starts on a 256-byte boundary, as the tensor-parallel layout's plane alignment already does.
    if (packed_block(lp.experts)) {
      cursor[0] = align_up(cursor[0], 256);
      layout[i].experts[0] = cursor[0];
      layout[i].experts_per_span[0] = 1;
      cursor[0] += lp.experts.bytes;
      continue;
    }
    cursor[0] = align_up(cursor[0], 256);
    layout[i].experts[0] = cursor[0];
    layout[i].experts_per_span[0] = std::uint64_t(split);
    cursor[0] += std::uint64_t(split) * lp.experts.stride;
    cursor[1] = align_up(cursor[1], 256);
    layout[i].experts[1] = cursor[1];
    layout[i].experts_per_span[1] = std::uint64_t(EXPERTS - split);
    cursor[1] += std::uint64_t(EXPERTS - split) * lp.experts.stride;
  }

  TextArena arena;
  arena.plan = plan;
  arena.mode = plan.mode;
  arena.experts_on_first = split;
  arena.split_policy = decision;
  arena.split_policy.experts_on_first = split;
  for (int d = 0; d < kSpans; ++d) {
    DeviceSpan span;
    span.cuda_device = devs[d];
    span.bytes = std::max<std::uint64_t>(cursor[d], 1);  // both spans exist so span indices stay stable
    if (cudaSetDevice(devs[d]) != cudaSuccess) return fail("cudaSetDevice failed");
    if (cudaMalloc(&span.device, span.bytes) != cudaSuccess) {
      return fail("cudaMalloc of " + std::to_string(span.bytes >> 20) + " MiB on device " +
                  std::to_string(devs[d]) + " failed");
    }
    arena.spans.push_back(span);
  }

  // Requests per span, then one uploader per device.
  std::vector<UploadRequest> requests[kSpans];
  auto base = [&](int d) { return static_cast<std::byte*>(arena.spans[std::size_t(d)].device); };

  auto enqueue = [&](int d, const std::string& name, void* dst) -> bool {
    const SafetensorsRef ref = model->find(name);
    if (!ref) return false;
    requests[d].push_back(upload_request(ref, dst));
    arena.placed.push_back({name, d, std::uint64_t(static_cast<std::byte*>(dst) - base(d)), ref->bytes});
    return true;
  };

  for (const TensorSlot& slot : plan.model) {
    if (!enqueue(0, slot.source, base(0) + slot.offset)) return fail("missing tensor: " + slot.source);
  }
  for (std::size_t i = 0; i < plan.layers.size(); ++i) {
    const LayerPlan& lp = plan.layers[i];
    if (lp.layer == LAYERS && !include_mtp) continue;
    for (const TensorSlot& slot : lp.dense) {
      if (!enqueue(0, slot.source, base(0) + layout[i].dense + slot.offset)) {
        return fail("missing tensor: " + slot.source);
      }
      if (mirror) {
        if (!enqueue(1, slot.source, base(1) + mirror_offset[i] + slot.offset)) {
          return fail("missing tensor: " + slot.source);
        }
      }
    }
    if (!lp.has_experts) continue;
    if (packed_block(lp.experts)) {
      for (const TensorSlot& slot : lp.experts.slots) {
        if (!enqueue(0, slot.source, base(0) + layout[i].experts[0] + slot.offset)) {
          return fail("missing tensor: " + slot.source);
        }
      }
      continue;
    }
    for (const TensorSlot& slot : lp.experts.slots) {
      for (int e = 0; e < EXPERTS; ++e) {
        const int d = e < split ? 0 : 1;
        const int local = e - (d == 0 ? 0 : split);
        const std::string name = with_expert(slot.source, e);
        void* dst = base(d) + layout[i].experts[d] + std::uint64_t(local) * lp.experts.stride + slot.offset;
        if (!enqueue(d, name, dst)) return fail("missing tensor: " + name);
      }
    }
  }

  double seconds = 0;
  for (int d = 0; d < kSpans; ++d) {
    if (requests[d].empty()) continue;
    if (cudaSetDevice(devs[d]) != cudaSuccess) return fail("cudaSetDevice failed");
    DeviceUploader uploader({}, devs[d]);
    const UploadStats stats = uploader.upload(requests[d], nullptr);
    arena.tensors += int(requests[d].size());
    arena.uploaded_bytes += stats.bytes;
    seconds = std::max(seconds, stats.seconds);
  }
  arena.seconds = seconds;
  arena.dense_mirrored = mirror;
  arena.dense_mirror_bytes = mirror_content;
  if (mirror) {
    std::fprintf(stderr,
                 "[qwen35moe] ep balanced: span 1 mirrors %.0f MiB of dense weights in %.0f MiB of arena (the "
                 "chunk splits its rows across the pair)\n",
                 double(mirror_content) / (1u << 20), double(mirror_bytes) / (1u << 20));
    std::fflush(stderr);
  }
  *out = std::move(arena);
  return true;
}

void free_text_arena(TextArena* arena) {
  if (!arena) return;
  for (DeviceSpan& span : arena->spans) {
    if (!span.device) continue;
    cudaSetDevice(span.cuda_device);
    cudaFree(span.device);
    span.device = nullptr;
  }
  arena->spans.clear();
}

}  // namespace oblinfer::arch::qwen35moe
