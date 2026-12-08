// model.Model.prefill for one chunk of T tokens, wired as fast.FastDecoder.decode (block states B0, B1, B2[p],
// E[p], partial / write pairs, message mixes) with T rows instead of M:
//   embed -> per visit: [message mix] -> attention read (mix) [-> message gates] -> taps -> projections
//   (cuBLASLt over the BF16 rows, FP8 rows dequantized per visit as weights.dequant) -> attn_prep (q/rel post-
//   processing, key/value convs, cache or sliding rows) -> rel_logits -> attention (+ gate) -> wo -> attention
//   conv -> MLP read (mix) [-> gate] -> router GEMM + top-8 -> grouped experts -> combine -> MLP conv
//   -> final read (mix) -> taps -> head of the last row.
// The mixes and the embedding are ModelCore's decode kernels (per-row CTAs, any row count). Ablation of the
// attention / MLP writes happens inside the mixes that consume them, as in the decode step.
//
// Two devices: a layer whose experts live on the second device runs its grouped expert GEMMs there
// (expert_hop), a 64/64 split runs half on each (expert_split_hop), and with the KV-head split a full-attention
// visit runs one launch per device over its own KV cache shard (full_attn_split). Every value the second device
// reads is a copy of this device's, so a hop is bit-identical to the one-device path; without a second device
// nothing is copied or waited on.
#include "model/prefill.h"

#include "core/device.h"
#include "oblinfer/generator.h"
#include "kernels/dense/dense.h"
#include "kernels/prefill/prefill.h"
#include "kernels/seal/seal_kernels.h"
#include "model/model_kernels.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace oblinfer::model {
namespace pk = kernels::prefill;
namespace dense = kernels::dense;
namespace sealn = arch::inkling::kernels::seal;

namespace {

// SealKV prefill mirror + bulk pack for one chunk of one full visit (P-20261207-05 S3b-b2):
// rows go to sink/ring (plain bf16, RAW-RING), and every block complete inside the chunk is
// packed straight from the bf16 scratch (rotate_src - the ring cannot hold a 3072-row chunk and
// segment-wise ring packing leaks blocks across segment edges). ctr := blocks packed, so the
// decode step continues from here; pre-sealed blocks (end inside kDelta of the frontier) hold
// the same bytes the step would write - prefill rows are accepted, never rolled back. One
// instance per device shard (the split's second device passes its own regions and hop stream).
void seal_prefill_chunk(const void* krows, const void* vrows, int pos0, int T, int heads, void* sink_k,
                        void* sink_v, void* ring_k, void* ring_v, void* k_blk, void* v_blk, void* aux, int* ctr,
                        cudaStream_t s) {
  namespace sl = sealn;
  sl::seal_mirror_rows(s, static_cast<const uint16_t*>(krows), static_cast<const uint16_t*>(vrows), pos0, T,
                       static_cast<uint16_t*>(sink_k), static_cast<uint16_t*>(sink_v), static_cast<uint16_t*>(ring_k),
                       static_cast<uint16_t*>(ring_v), heads);
  const int b_lo = std::max((std::max(pos0, sl::kSink) - sl::kSink + sl::kBlock - 1) / sl::kBlock, 0);
  const int b_hi = std::max(b_lo, (pos0 + T - sl::kSink) / sl::kBlock);  // blocks complete in the chunk
  if (b_hi > b_lo) {
    sl::SealPackArgs pa{};
    pa.ring_k = static_cast<const uint16_t*>(krows);  // scratch as source, slot = row - pos0
    pa.ring_v = static_cast<const uint16_t*>(vrows);
    pa.k_blk = static_cast<uint8_t*>(k_blk);
    pa.v_blk = static_cast<uint8_t*>(v_blk);
    pa.aux = static_cast<uint8_t*>(aux);
    pa.heads = heads;
    pa.blk_first = b_lo;
    pa.nblk = b_hi - b_lo;
    pa.slot_base = pos0 - sl::kSink;  // the kernel's row coordinate is kSink-relative
    pa.slot_mask = std::numeric_limits<int>::max();
    pa.rotate_src = true;
    sl::seal_pack_blocks(s, pa);
  }
  const std::vector<int32_t> host_ctr(heads * 2, b_hi);
  // synchronous: the source is stack memory (an async copy could read it after return); this is
  // the chunked prefill's eager path, 64 B, and the ctr must be set before the next step graph
  CUDA_CHECK(cudaMemcpy(ctr, host_ctr.data(), host_ctr.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
}

constexpr int H = HIDDEN;

// --kv-split: the second device's 4 full-attention KV heads and the proj columns of their query/rel/gate rows
constexpr int kVkHere = KV_HEADS - KV_SPLIT_SECOND_HEADS;  // 4
constexpr int kVkThere = KV_SPLIT_SECOND_HEADS;            // 4
constexpr int kVkQ = kVkThere * 3;                         // its 12 query heads

// kv_layer_'s per-full-layer slices: q_scale (all 24 heads, absolute indexing), r_scale, rel_proj (distance
// addressed) and the static-conv rows of the shard's heads (compact)
constexpr std::size_t kVkLayerWeights = std::size_t(HEADS) * HEAD_DIM * 4 + std::size_t(HEADS) * D_REL * 4 +
                                        std::size_t(D_REL) * REL_EXTENT * 4 +
                                        2 * std::size_t(CONV_K) * kVkThere * HEAD_DIM * 4;

// The proj columns of the shard's heads: contiguous within a row, so the packet mirrors a proj row and the
// second device addresses its slices exactly as it would the whole row (Decoder::full_attn_split's list).
struct VkSlice {
  int col, len;
};
constexpr std::array<VkSlice, 8> kVkSlices = {{
    {SEG_BEGIN[SEG_Q] + kVkHere * 3 * HEAD_DIM, kVkQ * HEAD_DIM},
    {SEG_BEGIN[SEG_GATE] + kVkHere * 3 * HEAD_DIM, kVkQ * HEAD_DIM},
    {SEG_BEGIN[SEG_REL] + kVkHere * 3 * D_REL, kVkQ * D_REL},
    {SEG_BEGIN[SEG_SINK] + kVkHere * 3, kVkQ},
    {SEG_BEGIN[SEG_K] + kVkHere * HEAD_DIM, kVkThere * HEAD_DIM},
    {SEG_BEGIN[SEG_V] + kVkHere * HEAD_DIM, kVkThere * HEAD_DIM},
    {SEG_BEGIN[SEG_K_DYN] + kVkHere * CONV_K, kVkThere * CONV_K},
    {SEG_BEGIN[SEG_V_DYN] + kVkHere * CONV_K, kVkThere * CONV_K},
}};

// Makes `device` current for the scope, restoring the caller's on exit (the hop's device-1 copies and
// launches). Never used inside stream capture: prefill is eager.
struct BindDevice {
  explicit BindDevice(int device) {
    CUDA_CHECK(cudaGetDevice(&saved));
    if (saved != device) CUDA_CHECK(cudaSetDevice(device));
  }
  ~BindDevice() { (void)cudaSetDevice(saved); }
  BindDevice(const BindDevice&) = delete;
  BindDevice& operator=(const BindDevice&) = delete;

 private:
  int saved = 0;
};

// Slices of the 64/64 per-slot hop return so GPU1→host D2H overlaps host→GPU0 H2D (two x8 links).
// nsys 2026-12-03: 48×113 MB ran back-to-back, 1% overlap with GPU0 compute. Default 8; 1 = old path.
int hop_parts(int T) {
  static const int forced = [] {
    const char* e = std::getenv("OBLINFER_HOP_PARTS");
    const int v = e ? std::atoi(e) : 0;
    return v >= 1 && v <= 8 ? v : 0;
  }();
  const int n = forced ? forced : 8;
  return std::max(1, std::min(n, T));
}

// 64/64 hop return mode:
//   f16   (default): GPU1 partial-combines its shard into FP16 [T, H] (14.16 MB @3072, 10-bit mantissa; 4x less wire)
//   f32            : GPU1 partial-combines its shard into FP32 [T, H] (28.3 MB @3072; 2x less wire)
//   fp8            : GPU1 partial-combines its shard into FP8 E4M3 codes [T, H] (7.08 MB @3072) + a [T] FP32
//                    per-row amax/448 scale plane (12 kB) — half the f16 wire; lossy rung, own gate (WS-P5)
//   exact          : return per-pair BF16 rows (56.6 MB compact or 113 MB full), slot-ordered combine on GPU0
enum class HopReturn { F16, F32, FP8, Exact };
HopReturn hop_return_mode() {
  static const HopReturn mode = [] {
    if (const char* c = std::getenv("OBLINFER_HOP_COMPACT"); c && c[0] == '0') return HopReturn::Exact;
    if (const char* e = std::getenv("OBLINFER_HOP_RETURN")) {
      const std::string s(e);
      if (s == "exact" || s == "0") return HopReturn::Exact;
      if (s == "f32") return HopReturn::F32;
      if (s == "fp8") return HopReturn::FP8;
      if (s == "f16") return HopReturn::F16;
    }
    return HopReturn::F16;
  }();
  return mode;
}

// Native sm_120a FP8 E4M3 dense GEMM (wproj/wo) for prefill chunks (T >= 64, T % 16 == 0).
// Quality-gated on Inkling-2-Mini (1024-tok multi-slice PPL -1.05%, mean KL 1.86e-2, 96.7% top-1, 100% top-5).
// Default ON; set OBLINFER_PREFILL_FP8_DENSE=0 to force BF16 dequant+GEMM.
bool fp8_dense_prefill() {
  static const bool on = [] {
    const char* e = std::getenv("OBLINFER_PREFILL_FP8_DENSE");
    return !(e && e[0] == '0');
  }();
  return on;
}

// Native sm_120a NVFP4 mxf4nvf4 m16n8k64 MoE wgemm + pre-quantized 3.55x smaller xm hop (T >= 32).
// Quality-gated on Inkling-2-Mini (1024-tok multi-slice PPL -1.28%, mean KL 2.31e-2, 96.2% top-1, 100% top-5;
// combined with FP8 dense: PPL -1.01%, mean KL 3.21e-2, 96.7% top-1, 99.9% top-5, identical DSpark acceptance).
// Default ON; set OBLINFER_PREFILL_NVFP4_MOE=0 to force BF16 dequant+MMA.
bool nvfp4_moe_prefill() {
  static const bool on = [] {
    const char* e = std::getenv("OBLINFER_PREFILL_NVFP4_MOE");
    return !(e && e[0] == '0');
  }();
  return on;
}

bool hop_compact() {
  static const bool off = [] {
    const char* e = std::getenv("OBLINFER_HOP_COMPACT");
    return e && e[0] == '0';
  }();
  return !off;
}

const float* f32p(const Tensor& t) { return static_cast<const float*>(t.data); }
const __nv_bfloat16* bf16p(const Tensor& t) { return static_cast<const __nv_bfloat16*>(t.data); }
const __nv_bfloat16* bf16p(const void* p) { return static_cast<const __nv_bfloat16*>(p); }

// fast.Buffers.blocks
std::vector<const float*> blocks_of(int l, int p, const float* B0, const float* B1, float* const* B2, float* const* E) {
  if (l < 1) return {};
  if (l < 7) return {B0};
  if (l < 13) return {B0, B1};
  if (l < 19) return {B0, B1, B2[l < LOOP_END ? p : 2]};
  return {B0, B1, B2[2], E[2]};
}

}  // namespace

Prefiller::Prefiller(const Weights& w, const Ablation& abl, int max_chunk, cudaStream_t stream,
                     const DeviceContext* second, bool kv_split, const LoopCdOptions& loopcd)
    : w_(w), abl_(abl), loopcd_(loopcd), max_chunk_(max_chunk), stream_(stream), gemm_(std::make_unique<pk::Gemm>()),
      second_(second), kv_split_(kv_split) {
  if (loopcd_.active() && loopcd_.mode == LoopCdMode::Logits) {
    ref_logits_ = DeviceBuffer(std::size_t(UNPADDED_VOCAB) * sizeof(float));
    loopcd_ans_flag_ = DeviceBuffer(sizeof(std::int32_t));
    loopcd_ans_flag_.fill(1);
  }
  if (max_chunk < 1) throw std::invalid_argument("Prefiller: max_chunk must be positive");
  if (kv_split_ && second_ == nullptr)
    throw std::invalid_argument("Prefiller: the KV-head split needs the second device");
  // A layer's experts that are not all here make its visit hop: a whole layer there (split 0) runs its grouped
  // GEMMs there, a 64/64 split runs half on each device. Either way the grouped GEMMs address their tensors'
  // rows by the local expert id.
  bool remote = false, shard = false;
  for (const Layer& l : w.layers) {
    remote = remote || l.experts.split == 0;
    shard = shard || (l.experts.split != EXPERTS && l.experts.split != 0);
  }
  if ((remote || shard) && second_ == nullptr)
    throw std::invalid_argument("Prefiller: a layer's experts are on the second device, which is not open");
  int nfull = 0;
  for (const Layer& l : w.layers) nfull += l.full ? 1 : 0;
  const int L = WINDOW + max_chunk;
  kpos_rows_ = (L + pk::kAttnKeyTile - 1) / pk::kAttnKeyTile * pk::kAttnKeyTile;
  if (kpos_rows_ / pk::kAttnKeyTile > pk::kAttnMaxTiles)
    throw std::invalid_argument("Prefiller: max_chunk above " +
                                std::to_string(pk::kAttnMaxTiles * pk::kAttnKeyTile - WINDOW));
  const std::size_t C = std::size_t(max_chunk);
  auto alloc = [&](std::size_t bytes) {
    storage_.emplace_back(bytes);
    return storage_.back().p;
  };
  auto f32 = [&](std::size_t n) { return static_cast<float*>(alloc(n * 4)); };
  auto bf16 = [&](std::size_t n) { return static_cast<__nv_bfloat16*>(alloc(n * 2)); };
  auto i32 = [&](std::size_t n) { return static_cast<int*>(alloc(n * 4)); };
  B0_ = f32(C * H), B1_ = f32(C * H);
  for (int p = 0; p < PASSES; ++p) B2_[p] = f32(C * H), E_[p] = f32(C * H);
  hid_ = f32(C * H), part_ = f32(C * H), y_ = f32(C * H), y2_ = f32(C * H);
  xin_ = bf16(3 * C * H), xm_ = bf16(C * H), xf_ = bf16(C * H);
  mixf_ = f32(3 * C * H), msgs_ = f32(4 * C * H), mixm_ = f32(C * H);
  proj_ = bf16(C * PROJ_ROWS_FULL);
  q_ = bf16(C * HEADS * HEAD_DIM), rel16_ = bf16(C * HEADS * D_REL), rel_ = bf16(C * HEADS * REL_EXTENT);
  krows_ = bf16(std::size_t(kpos_rows_) * KV_DIM), vrows_ = bf16(std::size_t(kpos_rows_) * KV_DIM);
  kpos_ = i32(kpos_rows_);
  bounds_ = static_cast<int4*>(alloc(std::size_t(kpos_rows_ / pk::kAttnKeyTile) * sizeof(int4)));
  attn_out_ = bf16(C * HEADS * HEAD_DIM), wo_out_ = bf16(C * H);
  g16_ = bf16(C * GATE_RANK);
  // message-gate scratch lives in buffers dead while the gates run: gin_ in rel_ (written by rel_logits after
  // the attention-side gates, dead before the MLP-side gate), fpre_/gpre_ in down_ (written by the experts after
  // both gates)
  static_assert(3 * 2 * HIDDEN * 2 <= HEADS * REL_EXTENT * 2 && 2 * HIDDEN * 4 <= TOP_K * HIDDEN * 2);
  router_logits_ = f32(C * EXPERTS), wts_ = f32(C * TOP_K);
  idx_ = i32(C * TOP_K);
  counts_ = i32(EXPERTS), tiles_n_ = i32(1), pair_token_ = i32(C * TOP_K), pair_dst_ = i32(C * TOP_K);
  tiles_capacity_ = pk::moe_tiles_capacity(max_chunk);
  tiles_ = static_cast<int4*>(alloc(std::size_t(tiles_capacity_) * sizeof(int4)));
  act_ = bf16(C * TOP_K * INTER), down_ = bf16(C * TOP_K * H), moe_sum_ = bf16(C * H);
  gin_ = rel_;
  fpre_ = reinterpret_cast<float*>(down_), gpre_ = fpre_ + C * H;
  const bool alloc_fp4 = nvfp4_moe_prefill();
  xm_fp4_c_ = alloc_fp4 ? static_cast<std::uint8_t*>(alloc(C * (H / 2))) : nullptr;
  xm_fp4_s_ = alloc_fp4 ? static_cast<std::uint8_t*>(alloc(C * (H / 16))) : nullptr;
  act_fp4_c_ = alloc_fp4 ? static_cast<std::uint8_t*>(alloc(C * TOP_K * (INTER / 2))) : nullptr;
  act_fp4_s_ = alloc_fp4 ? static_cast<std::uint8_t*>(alloc(C * TOP_K * (INTER / 16))) : nullptr;
  wscratch_ = w.dense_fp8 ? bf16(std::max(std::size_t(PROJ_ROWS_FULL) * H, std::size_t(H) * HEADS * HEAD_DIM)) : nullptr;
  xq_scale_ = w.dense_fp8 ? f32(3 * C) : nullptr;
  ids_ = static_cast<std::int64_t*>(alloc(C * 8));
  for (auto& b : storage_) b.fill(0);

  if (second_ == nullptr) return;
  hop_stream_ = second_->stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&hop_copy_stream_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&hop_ready_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&hop_work_ready_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&hop_count_, cudaEventDisableTiming));  // device 0: the owned count
  for (cudaEvent_t& e : hop_xm_part_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  if (remote || shard) {
    hop_x_ = MappedHostBuffer(C * H * 2);
    hop_sum_ = MappedHostBuffer(C * H * 4);
    hop_work_ = MappedHostBuffer(8 + std::size_t(tiles_capacity_) * sizeof(int4) + 4 * C * TOP_K * 4);
    const BindDevice bind(second_->device);
    CUDA_CHECK(cudaEventCreateWithFlags(&hop_x_done_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&hop_back_, cudaEventDisableTiming));
    for (cudaEvent_t& e : hop_part_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    hop_hi_.device = second_->device;
    hop_hi_.buffers.emplace_back(C * H * 2);                                    // 0: xm (or xm_fp4 codes + scales)
    hop_hi_.buffers.emplace_back(8);                                            // 1: [tiles_n, owned_n]
    hop_hi_.buffers.emplace_back(std::size_t(tiles_capacity_) * sizeof(int4));  // 2: tiles
    hop_hi_.buffers.emplace_back(C * TOP_K * 4);                                // 3: pair_token
    hop_hi_.buffers.emplace_back(C * TOP_K * 4);                                // 4: pair_dst
    hop_hi_.buffers.emplace_back(C * TOP_K * 4);                                // 5: wts
    hop_hi_.buffers.emplace_back(C * TOP_K * INTER * 2);                        // 6: act
    hop_hi_.buffers.emplace_back(C * TOP_K * H * 2);                            // 7: per-slot rows
    hop_hi_.buffers.emplace_back(C * H * 4);                                    // 8: combined / partial sum rows
    hop_hi_.buffers.emplace_back(C * TOP_K * 4);                                // 9: idx (for shard combine)
    if (alloc_fp4) {
      hop_hi_.buffers.emplace_back(C * TOP_K * (INTER / 2));                    // 10: act1_fp4 codes
      hop_hi_.buffers.emplace_back(C * TOP_K * (INTER / 16));                   // 11: act1_fp4 scales
    }
  }
  if (shard) {  // a 64/64 split merges shard rows or partial sums on device 0
    hop_rows_ = MappedHostBuffer(C * TOP_K * H * 2);
    hop_rows0_ = DeviceBuffer(C * TOP_K * H * 2);
    owned_n_ = DeviceBuffer(sizeof(int));
  }
  if (kv_split_) {
    const std::size_t CC = std::size_t(kVkThere) * HEAD_DIM;
    std::size_t in_bytes = 2 * std::size_t(CONV_K - 1) * CC * 4;
    for (const VkSlice& s : kVkSlices) in_bytes += C * std::size_t(s.len) * 2;
    kv_in_ = MappedHostBuffer(in_bytes);
    kv_out_ = MappedHostBuffer(C * kVkQ * HEAD_DIM * 2 + 2 * std::size_t(CONV_K - 1) * CC * 4);
    CUDA_CHECK(cudaEventCreateWithFlags(&kv_ready_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&kv_consumed_, cudaEventDisableTiming));
    {
      const BindDevice bind(second_->device);
      CUDA_CHECK(cudaEventCreateWithFlags(&kv_loaded_, cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&kv_back_, cudaEventDisableTiming));
      // full width by absolute head (q, rel, rel_logits, out): only the shard's heads are written, so the
      // kernels index them exactly as on this device
      kv_hi_.device = second_->device;
      kv_hi_.buffers.emplace_back(C * PROJ_ROWS_FULL * 2);      // proj rows (the shard's columns)
      kv_hi_.buffers.emplace_back(C * HEADS * HEAD_DIM * 2);    // q
      kv_hi_.buffers.emplace_back(C * HEADS * D_REL * 2);        // rel
      kv_hi_.buffers.emplace_back(C * HEADS * REL_EXTENT * 2);   // rel_logits
      kv_hi_.buffers.emplace_back(C * HEADS * HEAD_DIM * 2);    // attention out
      kv_hi_.buffers.emplace_back(2 * std::size_t(CONV_K - 1) * CC * 4);  // conv state of the shard's heads
      kv_hi_.buffers.emplace_back(std::size_t(nfull) * kVkLayerWeights);  // per-layer slices
    }
    layer_weights_second();
  }
}

Prefiller::~Prefiller() {
  if (second_ == nullptr) return;
  {
    const BindDevice bind(second_->device);  // the second device's events and storage
    if (hop_x_done_) (void)cudaEventDestroy(hop_x_done_);
    if (hop_back_) (void)cudaEventDestroy(hop_back_);
    for (cudaEvent_t& e : hop_part_)
      if (e) (void)cudaEventDestroy(e);
    if (kv_loaded_) (void)cudaEventDestroy(kv_loaded_);
    if (kv_back_) (void)cudaEventDestroy(kv_back_);
    hop_hi_.release();
    kv_hi_.release();
  }
  if (hop_copy_stream_) (void)cudaStreamDestroy(hop_copy_stream_);
  if (hop_ready_) (void)cudaEventDestroy(hop_ready_);
  if (hop_work_ready_) (void)cudaEventDestroy(hop_work_ready_);
  if (hop_count_) (void)cudaEventDestroy(hop_count_);
  for (cudaEvent_t& e : hop_xm_part_)
    if (e) (void)cudaEventDestroy(e);
  if (kv_ready_) (void)cudaEventDestroy(kv_ready_);
  if (kv_consumed_) (void)cudaEventDestroy(kv_consumed_);
}

void Prefiller::layer_weights_second() {
  // The split's per-layer slices are immutable, so they cross the bus once at construction (synchronously:
  // this is not a token's path).
  const int here = kVkHere;
  std::vector<float> host;
  auto append = [&](const float* src, std::size_t floats) {
    const std::size_t at = host.size();
    host.resize(at + floats);
    CUDA_CHECK(cudaMemcpy(host.data() + at, src, floats * 4, cudaMemcpyDeviceToHost));
  };
  auto append_rows = [&](const float* src, int rows, int width, int pitch) {
    for (int r = 0; r < rows; ++r) append(src + std::size_t(r) * pitch, std::size_t(width));
  };
  for (const Layer& l : w_.layers) {
    if (!l.full) continue;
    append(f32p(l.q_scale), std::size_t(HEADS) * HEAD_DIM);
    append(f32p(l.r_scale), std::size_t(HEADS) * D_REL);
    append(f32p(l.rel_proj), std::size_t(D_REL) * REL_EXTENT);
    append_rows(f32p(l.k_static) + here * HEAD_DIM, CONV_K, kVkThere * HEAD_DIM, KV_DIM);
    append_rows(f32p(l.v_static) + here * HEAD_DIM, CONV_K, kVkThere * HEAD_DIM, KV_DIM);
  }
  {
    const BindDevice bind(second_->device);
    CUDA_CHECK(cudaMemcpy(kv_hi_.buffers[6].p, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
  }
  const std::size_t qb = std::size_t(HEADS) * HEAD_DIM * 4, rb = std::size_t(HEADS) * D_REL * 4,
                    pb = std::size_t(D_REL) * REL_EXTENT * 4, kb = std::size_t(CONV_K) * kVkThere * HEAD_DIM * 4;
  int o = 0;
  for (const Layer& l : w_.layers) {
    if (!l.full) continue;
    char* base = static_cast<char*>(kv_hi_.buffers[6].p) + std::size_t(o++) * kVkLayerWeights;
    kv_layer_[l.idx].q_scale = reinterpret_cast<const float*>(base);
    kv_layer_[l.idx].r_scale = reinterpret_cast<const float*>(base + qb);
    kv_layer_[l.idx].rel_proj = reinterpret_cast<const float*>(base + qb + rb);
    kv_layer_[l.idx].k_w = reinterpret_cast<const float*>(base + qb + rb + pb);
    kv_layer_[l.idx].v_w = reinterpret_cast<const float*>(base + qb + rb + pb + kb);
  }
}

std::size_t Prefiller::device_bytes() const {
  std::size_t n = 0;
  for (const auto& b : storage_) n += b.bytes;
  return n;
}

const float* const* Prefiller::block_table(const std::vector<const float*>& blocks) {
  auto it = tables_.find(blocks);
  if (it == tables_.end()) {
    DeviceBuffer b(std::max<std::size_t>(blocks.size(), 1) * sizeof(void*));
    if (!blocks.empty()) b.copy_from_host(blocks.data(), blocks.size() * sizeof(void*));
    it = tables_.emplace(blocks, std::move(b)).first;
  }
  return static_cast<const float* const*>(it->second.p);
}

void Prefiller::run(State& st, const std::int32_t* tokens, int T, int pos0, float* logits, Tensor* taps,
                    std::span<const EmbedRows> rows, bool loopcd_in_answer) {
  if (T < 1 || T > max_chunk_) throw std::invalid_argument("Prefiller::run: T outside 1..max_chunk");
  if ((st.kv_heads_hi != 0) != kv_split_)
    throw std::logic_error("Prefiller::run: the state's KV-head split does not match this Prefiller's");
  if (pos0 < 0 || pos0 + T > st.max_ctx)
    throw std::invalid_argument("context " + std::to_string(pos0 + T) + " exceeds max_ctx " +
                                std::to_string(st.max_ctx));
  const Weights& w = w_;
  const cudaStream_t s = stream_;
  const std::size_t slab = std::size_t(T) * H;  // one [T, H] slab of a [G, T, H] buffer
  const float* attn_dirs = f32p(abl_.attn_dirs);
  const float* attn_w = f32p(abl_.attn_w);
  const float* mlp_dirs = f32p(abl_.mlp_dirs);
  const float* mlp_w = f32p(abl_.mlp_w);
  __nv_bfloat16* tap_out = taps ? static_cast<__nv_bfloat16*>(taps->data) : nullptr;

  auto mix = [&](const std::vector<const float*>& blocks, const float* base, const float* write, const float* abl_r,
                 const float* abl_w, float* partial_out, const float* queries, int Q, const float* norm_w,
                 __nv_bfloat16* out_bf16, float* out_f32) {
    dense::MixParams p;
    p.blocks = blocks.empty() ? nullptr : block_table(blocks);
    p.nblocks = int(blocks.size());
    p.base = base;
    p.write = write;
    p.abl_r = write ? abl_r : nullptr;
    p.abl_d = write && abl_.detect ? abl_r + std::size_t(NUM_VISITS) * H : nullptr;  // the detector of the same visit
    p.abl_w = write ? abl_w : nullptr;
    p.partial_out = partial_out;
    p.queries = queries;
    p.Q = Q;
    p.norm_w = norm_w;
    p.out_bf16 = out_bf16;
    p.out_f32 = out_f32;
    p.M = T;
    dense::mix(p, false, s);
  };
  // B rows of a Dense matrix as BF16: the matrix itself, or its FP8 rows dequantized (weights.dequant)
  auto bf16_rows = [&](const Dense& d) -> const __nv_bfloat16* {
    if (!d.fp8()) return bf16p(d.w);
    dense::dequant_rows(d.w.data, f32p(d.scale), d.rows(), d.cols(), wscratch_, s);
    return wscratch_;
  };
  // message_gate for G gates: h_g, msg_g fp32 [T, H] -> out bf16 [G, T, H] = bf16(rms_norm(gated) * norm_w[g])
  auto gates = [&](const pk::GateRows& rows_, int G, const Tensor& down, const Tensor& forget16, const Tensor& gain16,
                   const float* norm_w, __nv_bfloat16* out) {
    pk::gate_inputs(rows_, G, T, gin_, s);
    for (int g = 0; g < G; ++g) {
      const __nv_bfloat16* gd = bf16p(down) + std::size_t(g) * GATE_RANK * 2 * H;
      gemm_->run(gin_ + std::size_t(g) * T * 2 * H, 2 * H, gd, 2 * H, g16_, GATE_RANK, false, T, GATE_RANK, 2 * H, s);
      pk::gate_apply_fused(rows_.h[g], rows_.msg[g], g16_, bf16p(forget16) + std::size_t(g) * H * GATE_RANK,
                           bf16p(gain16) + std::size_t(g) * H * GATE_RANK, norm_w + std::size_t(g) * H, T,
                           out + std::size_t(g) * slab, s);
    }
  };

  pk::widen_ids(tokens, T, ids_, IMAGE_PLACEHOLDER_ID, s);
  dense::embed(ids_, T, bf16p(w.embed), f32p(w.embed_norm), B0_, false, s);
  // image tokens: the vision tower's rows take the place of the placeholder's embedding (model.forward's
  // masked_scatter into the normed embeddings); every later read of the embedding block sees them
  for (const EmbedRows& r : rows) {
    if (r.row < 0 || r.count < 0 || r.row + r.count > T) throw std::invalid_argument("Prefiller::run: embedding rows outside the chunk");
    pk::put_rows(r.src, r.count, B0_ + std::size_t(r.row) * H, s);
  }
  int prev_v = -1;
  int tap = 0;

  for (int v = 0; v < NUM_VISITS; ++v) {
    const int l = VISITS[v].layer, p = VISITS[v].pass;
    const Layer& layer = w.layers[l];
    const bool msgs = is_loop_layer(l) && p > 0;
    const bool boundary = l % BLOCK == 0;
    const std::vector<const float*> blocks = blocks_of(l, p, B0_, B1_, B2_, E_);

    // ---- hidden entering this visit (the previous MLP write applied), stored where it is a block
    float* hid;
    const float* base;
    const float* write;
    if (v == 0) {
      hid = B0_, base = B0_, write = nullptr;
    } else if (l == LOOP_START && p > 0) {
      hid = B1_, base = B1_, write = nullptr;
    } else {
      hid = l == 6 ? B1_ : l == 12 ? B2_[p] : l == 18 ? E_[2] : hid_;
      base = part_, write = y2_;
    }
    const int pv = prev_v >= 0 ? prev_v : 0;
    const float* r_prev = mlp_dirs + std::size_t(pv) * H;
    const float* w_prev = mlp_w + 4 * std::size_t(pv);
    if (msgs) {
      const int i = l - LOOP_START;
      const float* src_base = i == 0 ? part_ : E_[p - 1];
      const float* src_write = i == 0 ? y2_ : nullptr;
      mix({B2_[p - 1]}, src_base, src_write, r_prev, w_prev, i == 0 ? E_[p - 1] : nullptr,
          f32p(w.message_queries) + std::size_t(i) * 4 * H, 4, nullptr, nullptr, msgs_);
      if (i == 0) write = nullptr;
    }
    // ---- LoopCD-Hidden: extrapolate B2[2] and E[2] away from reference pass before entering coda (layer 18)
    if (l == LOOP_END && loopcd_.active() && loopcd_.mode == LoopCdMode::Hidden) {
      const int ref_p = loopcd_.reference_pass - 1;
      loopcd_guide_hidden(B2_[2], B2_[ref_p], E_[2], E_[ref_p], base, write, abl_.active ? r_prev : nullptr,
                          abl_.active && abl_.detect ? r_prev + std::size_t(NUM_VISITS) * H : nullptr,
                          abl_.active ? w_prev : nullptr, loopcd_.omega, T, s);
      base = E_[2];
      write = nullptr;
    }
    // ---- attention read(s)
    const float* queries = layer.attn_query.data ? f32p(layer.attn_query) : nullptr;
    const int nq = layer.attn_query.data ? layer.attn_query.ne[1] : 1;
    float* partial_out = hid != base ? hid : nullptr;
    if (msgs) {
      mix(blocks, base, write, r_prev, w_prev, partial_out, queries, nq, nullptr, nullptr, mixf_);
      pk::GateRows rows_;
      for (int g = 0; g < 3; ++g) rows_.h[g] = mixf_ + (layer.full ? g : 0) * slab, rows_.msg[g] = msgs_ + g * slab;
      gates(rows_, 3, layer.qkv_gate_down, layer.qkv_gate_forget16, layer.qkv_gate_gain16, f32p(layer.attn_norm3),
            xin_);
    } else {
      mix(blocks, base, write, r_prev, w_prev, partial_out, l > 0 ? queries : nullptr, l > 0 ? nq : 1,
          f32p(layer.attn_norm_mix), xin_, nullptr);
    }
    if (tap < 3 && v == TAP_VISITS[tap]) {
      if (tap_out) pk::store_tap(hid, T, tap_out + std::size_t(tap) * H, std::int64_t(NUM_TAPS) * H, s);
      ++tap;
    }

    // ---- projections (fast.proj_layout): one GEMM for a single input, else per input segment
    const int R = proj_rows(layer.full);
    const bool single = !layer.full && !msgs;
    const bool use_fp8 = fp8_dense_prefill() && layer.wproj.fp8() && T >= 64 && (T % 16 == 0);
    if (use_fp8) {
      auto* xq = reinterpret_cast<std::uint8_t*>(wscratch_);
      const auto* wq = static_cast<const std::uint8_t*>(layer.wproj.w.data);
      const float* ws = f32p(layer.wproj.scale);
      if (single) {
        pk::quant_fp8_rows(xin_, T, H, xq, xq_scale_, s);
        gemm_->run_fp8(xq, H, wq, H, proj_, R, T, R, H, s);
        pk::scale_bf16_rows_cols(proj_, R, xq_scale_, ws, T, R, s);
      } else {
        pk::quant_fp8_rows(xin_, 3 * T, H, xq, xq_scale_, s);
        struct Part {
          int begin, end, input;
        };
        const Part parts[] = {{SEG_BEGIN[SEG_Q], SEG_BEGIN[SEG_K], 0},
                              {SEG_BEGIN[SEG_K], SEG_BEGIN[SEG_V], 1},
                              {SEG_BEGIN[SEG_V], SEG_BEGIN[SEG_K_DYN], 2},
                              {SEG_BEGIN[SEG_K_DYN], SEG_BEGIN[SEG_V_DYN], 1},
                              {SEG_BEGIN[SEG_V_DYN], SEG_BEGIN[NUM_SEGS], 2}};
        for (const Part& part : parts) {
          if (part.begin >= R) break;
          const int n = part.end - part.begin;
          gemm_->run_fp8(xq + std::size_t(part.input) * slab, H, wq + std::size_t(part.begin) * H, H,
                         proj_ + part.begin, R, T, n, H, s);
          pk::scale_bf16_rows_cols(proj_ + part.begin, R, xq_scale_ + std::size_t(part.input) * T, ws + part.begin, T,
                                   n, s);
        }
      }
    } else {
      const __nv_bfloat16* wp = bf16_rows(layer.wproj);
      if (single) {
        gemm_->run(xin_, H, wp, H, proj_, R, false, T, R, H, s);
      } else {
        struct Part {
          int begin, end, input;
        };
        const Part parts[] = {{SEG_BEGIN[SEG_Q], SEG_BEGIN[SEG_K], 0},
                              {SEG_BEGIN[SEG_K], SEG_BEGIN[SEG_V], 1},
                              {SEG_BEGIN[SEG_V], SEG_BEGIN[SEG_K_DYN], 2},
                              {SEG_BEGIN[SEG_K_DYN], SEG_BEGIN[SEG_V_DYN], 1},
                              {SEG_BEGIN[SEG_V_DYN], SEG_BEGIN[NUM_SEGS], 2}};
        for (const Part& part : parts) {
          if (part.begin >= R) break;
          gemm_->run(xin_ + std::size_t(part.input) * slab, H, wp + std::size_t(part.begin) * H, H, proj_ + part.begin,
                     R, false, T, part.end - part.begin, H, s);
        }
      }
    }

    // ---- attention
    pk::AttnPrepParams ap;
    ap.proj = proj_, ap.ld = R, ap.T = T, ap.pos0 = pos0, ap.full = layer.full;
    ap.q_scale = f32p(layer.q_scale), ap.r_scale = f32p(layer.r_scale);
    ap.k_w = f32p(layer.full ? layer.k_static : layer.k_conv);
    ap.v_w = f32p(layer.full ? layer.v_static : layer.v_conv);
    ap.conv_k = st.conv_k_at(v), ap.conv_v = st.conv_v_at(v);
    ap.q = q_, ap.rel = rel16_;
    // the KV-head split caches the last KV_SPLIT_SECOND_HEADS of the 8 heads on the second device: a full visit then writes and
    // attends this device's [0, kv_heads); the sliding rings and the one-device layout keep all 8 here
    const int kv = layer.full ? st.kv_heads : KV_HEADS;
    ap.head_count = kv, ap.cache_heads = kv;
    pk::AttnParams at;
    at.q = q_, at.T = T, at.pos0 = pos0, at.rel = rel_, at.proj = proj_, at.ld = R, at.out = attn_out_;
    at.head_count = kv, at.cache_heads = kv;
    if (layer.full) {
      const int fi = FULL_INDEX[v];
      const bool seal_read = st.kv_seal_b != 0;  // S3c-3: the linear cache is gone; rows resolve
      const std::size_t es = st.kv_fp8 ? 1 : 2, off = std::size_t(pos0) * kv * HEAD_DIM * es;
      void* kc = seal_read ? nullptr : st.k_full_at(fi).data;
      void* vc = seal_read ? nullptr : st.v_full_at(fi).data;
      if (!seal_read) {
        ap.k_out = static_cast<char*>(kc) + off, ap.v_out = static_cast<char*>(vc) + off;
      }
      ap.out_fp8 = st.kv_fp8 && !seal_read;
      at.k = kc, at.v = vc, at.kv_fp8 = st.kv_fp8 && !seal_read, at.kpos = nullptr, at.bounds = nullptr,
      at.L = pos0 + T;
      at.window = 0;
      if (seal_read) {
        if (!seal_cptc_) seal_cptc_ = sealn::cptc1024_dev();  // device 0's table (lazy, stable)
        at.seal_sink_k = st.seal_sink_k_at(fi), at.seal_sink_v = st.seal_sink_v_at(fi);
        at.seal_ring_k = st.seal_ring_k_at(fi), at.seal_ring_v = st.seal_ring_v_at(fi);
        at.seal_k_blk = static_cast<const uint8_t*>(st.seal_k_at(fi));
        at.seal_v_blk = static_cast<const uint8_t*>(st.seal_v_at(fi));
        at.seal_aux = static_cast<const uint8_t*>(st.seal_aux_at(fi));
        at.seal_cptc = seal_cptc_;
      }
      if (st.kv_heads_hi != 0) {
        full_attn_split(st, layer, ap, at, T, pos0, v, s);
      } else {
        const bool seal_on = st.kv_seal_b != 0;  // single device: mirror + pack this chunk (S3b-b2)
        if (seal_on) {
          ap.k_bf16 = krows_;
          ap.v_bf16 = vrows_;
        }
        pk::attn_prep(ap, s);
        if (seal_on)
          seal_prefill_chunk(krows_, vrows_, pos0, T, kv, st.seal_sink_k_at(fi), st.seal_sink_v_at(fi),
                             st.seal_ring_k_at(fi), st.seal_ring_v_at(fi), st.seal_k_at(fi), st.seal_v_at(fi),
                             st.seal_aux_at(fi), st.seal_ctr_at(fi), s);
        pk::conv_state_update(st.conv_k_at(v), proj_ + SEG_BEGIN[SEG_K], R, T, KV_DIM, s);
        pk::conv_state_update(st.conv_v_at(v), proj_ + SEG_BEGIN[SEG_V], R, T, KV_DIM, s);
        pk::rel_logits(rel16_, f32p(layer.rel_proj), T, rel_, s);
        pk::attention(at, s);
      }
    } else {
      const int ri = RING_INDEX[v];
      auto* k_ring = static_cast<__nv_bfloat16*>(st.k_ring_at(ri).data);
      auto* v_ring = static_cast<__nv_bfloat16*>(st.v_ring_at(ri).data);
      std::int64_t* ring_pos = st.ring_pos_at(ri);
      // keys = cat(ring, chunk) as model.prefill reads them, before the ring takes the chunk's last rows
      pk::ring_gather(k_ring, v_ring, ring_pos, pos0, T, krows_, vrows_, kpos_, kpos_rows_, s);
      ap.k_out = krows_ + std::size_t(WINDOW) * KV_DIM, ap.v_out = vrows_ + std::size_t(WINDOW) * KV_DIM;
      ap.out_fp8 = false;
      pk::attn_prep(ap, s);
      pk::ring_update(krows_, vrows_, pos0, T, k_ring, v_ring, ring_pos, s);
      pk::key_tile_bounds(kpos_, WINDOW + T, bounds_, s);
      at.k = krows_, at.v = vrows_, at.kv_fp8 = false, at.kpos = kpos_, at.bounds = bounds_, at.L = WINDOW + T;
      at.window = WINDOW;
      pk::conv_state_update(st.conv_k_at(v), proj_ + SEG_BEGIN[SEG_K], R, T, KV_DIM, s);
      pk::conv_state_update(st.conv_v_at(v), proj_ + SEG_BEGIN[SEG_V], R, T, KV_DIM, s);
      pk::rel_logits(rel16_, f32p(layer.rel_proj), T, rel_, s);
      pk::attention(at, s);
    }

    // ---- output projection + post-attention conv
    if (fp8_dense_prefill() && layer.wo.fp8() && T >= 64 && (T % 16 == 0)) {
      auto* xq = reinterpret_cast<std::uint8_t*>(wscratch_);
      pk::quant_fp8_rows(attn_out_, T, HEADS * HEAD_DIM, xq, xq_scale_, s);
      gemm_->run_fp8(xq, HEADS * HEAD_DIM, layer.wo.w.data, HEADS * HEAD_DIM, wo_out_, H, T, H, HEADS * HEAD_DIM, s);
      pk::scale_bf16_rows_cols(wo_out_, H, xq_scale_, f32p(layer.wo.scale), T, H, s);
    } else {
      const __nv_bfloat16* wo = bf16_rows(layer.wo);
      gemm_->run(attn_out_, HEADS * HEAD_DIM, wo, HEADS * HEAD_DIM, wo_out_, H, false, T, H, HEADS * HEAD_DIM, s);
    }
    pk::static_conv(wo_out_, H, T, H, f32p(layer.attn_conv), st.conv_attn_at(v), y_, s);
    pk::conv_state_update(st.conv_attn_at(v), wo_out_, H, T, H, s);

    // ---- MLP read: this visit's attention write, ablated, on top of hid (or a fresh block)
    std::vector<const float*> mlp_blocks = blocks;
    if (boundary) mlp_blocks.push_back(hid);
    const float* mbase = boundary ? nullptr : hid;
    if (msgs) {
      mix(mlp_blocks, mbase, y_, attn_dirs + std::size_t(v) * H, attn_w + 4 * std::size_t(v), part_, f32p(layer.mlp_query), 1, nullptr,
          nullptr, mixm_);
      pk::GateRows rows_;
      rows_.h[0] = mixm_, rows_.msg[0] = msgs_ + 3 * slab;
      gates(rows_, 1, layer.mlp1_gate_down, layer.mlp1_gate_forget16, layer.mlp1_gate_gain16, f32p(layer.mlp_norm1),
            xm_);
    } else {
      mix(mlp_blocks, mbase, y_, attn_dirs + std::size_t(v) * H, attn_w + 4 * std::size_t(v), part_, f32p(layer.mlp_query), 1,
          f32p(layer.mlp_norm1), xm_, nullptr);
    }

    // ---- routed experts (model._moe_grouped) + post-MLP conv
    const Experts& ex = layer.experts;
    const bool shard = ex.split != 0 && ex.split != EXPERTS;
    const bool use_fp4 = nvfp4_moe_prefill() && ex.fmt == ExpertFormat::NVFP4 && T >= 32;
    if (use_fp4) {
      pk::moe_quant_nvfp4(xm_, T, H, {xm_fp4_c_, xm_fp4_s_}, s);
    }
    if (shard) {
      // xm_ (or 3.55x smaller xm_fp4!) is ready now: stream GPU0->host->GPU1 while router + topk + route run.
      CUDA_CHECK(cudaEventRecord(hop_ready_, s));
      CUDA_CHECK(cudaStreamWaitEvent(hop_copy_stream_, hop_ready_, 0));
      CUDA_CHECK(cudaStreamWaitEvent(hop_copy_stream_, hop_x_done_, 0));
      auto* xm_host = static_cast<char*>(hop_x_.data());
      if (use_fp4) {
        const std::size_t cb = std::size_t(T) * (H / 2), sb = std::size_t(T) * (H / 16);
        CUDA_CHECK(cudaMemcpyAsync(xm_host, xm_fp4_c_, cb, cudaMemcpyDeviceToHost, hop_copy_stream_));
        CUDA_CHECK(cudaMemcpyAsync(xm_host + cb, xm_fp4_s_, sb, cudaMemcpyDeviceToHost, hop_copy_stream_));
        CUDA_CHECK(cudaEventRecord(hop_xm_part_[0], hop_copy_stream_));
        const BindDevice bind(second_->device);
        auto* x1 = static_cast<char*>(hop_hi_.buffers[0].p);
        CUDA_CHECK(cudaStreamWaitEvent(hop_stream_, hop_xm_part_[0], 0));
        CUDA_CHECK(cudaMemcpyAsync(x1, xm_host, cb + sb, cudaMemcpyHostToDevice, hop_stream_));
        CUDA_CHECK(cudaEventRecord(hop_x_done_, hop_stream_));
      } else {
        const int xparts = std::min(kXmParts, T);
        const std::size_t rowb = std::size_t(H) * 2;
        auto* xm_src = reinterpret_cast<const char*>(xm_);
        for (int q = 0; q < xparts; ++q) {
          const int r0 = (T * q) / xparts, rn = (T * (q + 1)) / xparts - r0;
          CUDA_CHECK(cudaMemcpyAsync(xm_host + std::size_t(r0) * rowb, xm_src + std::size_t(r0) * rowb,
                                     std::size_t(rn) * rowb, cudaMemcpyDeviceToHost, hop_copy_stream_));
          CUDA_CHECK(cudaEventRecord(hop_xm_part_[q], hop_copy_stream_));
        }
        {
          const BindDevice bind(second_->device);
          auto* x1 = static_cast<char*>(hop_hi_.buffers[0].p);
          for (int q = 0; q < xparts; ++q) {
            const int r0 = (T * q) / xparts, rn = (T * (q + 1)) / xparts - r0;
            CUDA_CHECK(cudaStreamWaitEvent(hop_stream_, hop_xm_part_[q], 0));
            CUDA_CHECK(cudaMemcpyAsync(x1 + std::size_t(r0) * rowb, xm_host + std::size_t(r0) * rowb,
                                       std::size_t(rn) * rowb, cudaMemcpyHostToDevice, hop_stream_));
          }
          CUDA_CHECK(cudaEventRecord(hop_x_done_, hop_stream_));
        }
      }
    }
    gemm_->run(xm_, H, bf16p(layer.router_bf16), H, router_logits_, EXPERTS, true, T, EXPERTS, H, s);
    CUDA_CHECK(cudaMemsetAsync(counts_, 0, EXPERTS * sizeof(int), s));
    pk::moe_topk(router_logits_, f32p(layer.router_bias), T, idx_, wts_, counts_, s);
    const pk::MoeWork work{counts_, tiles_n_, tiles_, pair_token_, pair_dst_,
                           shard ? static_cast<int*>(owned_n_.p) : nullptr};
    pk::moe_route(idx_, T, work, shard ? ex.split : 0, s);
    if (ex.split == 0) {
      expert_hop(ex, T, s);
    } else if (shard) {
      expert_split_hop(ex, T, s);
    } else {
      const pk::MoeExperts me{ex.fmt == ExpertFormat::NVFP4 ? 0 : 1, 0, EXPERTS, ex.w13.data, ex.w13_scale.data,
                              f32p(ex.w13_factor), ex.w2.data, ex.w2_scale.data, f32p(ex.w2_factor)};
      if (use_fp4) {
        const pk::Nvfp4Act xm_fp4{xm_fp4_c_, xm_fp4_s_}, act_fp4{act_fp4_c_, act_fp4_s_};
        pk::moe_gate_up(me, xm_, T, work, act_, s, &xm_fp4);
        pk::moe_quant_nvfp4(act_, T * TOP_K, INTER, act_fp4, s);
        pk::moe_down(me, act_, T, work, down_, s, -1, &act_fp4);
      } else {
        pk::moe_gate_up(me, xm_, T, work, act_, s);
        pk::moe_down(me, act_, T, work, down_, s);
      }
      pk::moe_combine(down_, wts_, T, moe_sum_, s);
    }
    pk::static_conv(moe_sum_, H, T, H, f32p(layer.mlp_conv), st.conv_mlp_at(v), y2_, s);
    pk::conv_state_update(st.conv_mlp_at(v), moe_sum_, H, T, H, s);
    prev_v = v;
  }

  // ---- final read, taps, head of the last row
  mix({B0_, B1_, B2_[2], E_[2]}, part_, y2_, mlp_dirs + std::size_t(prev_v) * H, mlp_w + 4 * std::size_t(prev_v), nullptr,
      f32p(w.final_query), 1, f32p(w.final_norm), xf_, nullptr);
  if (tap_out)
    CUDA_CHECK(cudaMemcpy2DAsync(tap_out + std::size_t(NUM_TAPS - 1) * H, std::size_t(NUM_TAPS) * H * 2, xf_,
                                 std::size_t(H) * 2, std::size_t(H) * 2, T, cudaMemcpyDeviceToDevice, s));
  pk::head_logits(xf_ + std::size_t(T - 1) * H, w.unembed.w.data, f32p(w.unembed.scale), UNPADDED_VOCAB, logits, s);

  // ---- LoopCD-Logits: run reference coda (layers 18..23) into st.ref_* and contrast last-row logits
  if (loopcd_.active() && loopcd_.mode == LoopCdMode::Logits) {
    const int ref_p = loopcd_.reference_pass - 1;
    const std::vector<const float*> ref_blocks_18 = {B0_, B1_, B2_[ref_p]};
    const std::vector<const float*> ref_blocks_rest = {B0_, B1_, B2_[ref_p], E_[ref_p]};
    for (int c = 0; c < NUM_CODA_VISITS; ++c) {
      const int l = LOOP_END + c;
      const int orig_v = (NUM_VISITS - NUM_CODA_VISITS) + c;  // 42..47
      const Layer& layer = w.layers[l];
      const bool boundary = l % BLOCK == 0;
      const std::vector<const float*>& blocks = c == 0 ? ref_blocks_18 : ref_blocks_rest;
      float* hid = c == 0 ? E_[ref_p] : hid_;
      const float* base = c == 0 ? E_[ref_p] : part_;
      const float* write = c == 0 ? nullptr : y2_;
      const int pv = orig_v - 1;
      const float* r_prev = mlp_dirs + std::size_t(pv) * H;
      const float* w_prev = mlp_w + 4 * std::size_t(pv);
      const float* queries = layer.attn_query.data ? f32p(layer.attn_query) : nullptr;
      const int nq = layer.attn_query.data ? layer.attn_query.ne[1] : 1;
      mix(blocks, base, write, r_prev, w_prev, hid != base ? hid : nullptr, queries, nq, f32p(layer.attn_norm_mix),
          xin_, nullptr);
      const int R = proj_rows(layer.full);
      const bool single = !layer.full;
      const bool use_fp8 = fp8_dense_prefill() && layer.wproj.fp8() && T >= 64 && (T % 16 == 0);
      if (use_fp8) {
        auto* xq = reinterpret_cast<std::uint8_t*>(wscratch_);
        const auto* wq = static_cast<const std::uint8_t*>(layer.wproj.w.data);
        const float* ws = f32p(layer.wproj.scale);
        if (single) {
          pk::quant_fp8_rows(xin_, T, H, xq, xq_scale_, s);
          gemm_->run_fp8(xq, H, wq, H, proj_, R, T, R, H, s);
          pk::scale_bf16_rows_cols(proj_, R, xq_scale_, ws, T, R, s);
        } else {
          pk::quant_fp8_rows(xin_, 3 * T, H, xq, xq_scale_, s);
          struct Part { int begin, end, input; };
          const Part parts[] = {{SEG_BEGIN[SEG_Q], SEG_BEGIN[SEG_K], 0}, {SEG_BEGIN[SEG_K], SEG_BEGIN[SEG_V], 1},
                                {SEG_BEGIN[SEG_V], SEG_BEGIN[SEG_K_DYN], 2},
                                {SEG_BEGIN[SEG_K_DYN], SEG_BEGIN[SEG_V_DYN], 1},
                                {SEG_BEGIN[SEG_V_DYN], SEG_BEGIN[NUM_SEGS], 2}};
          for (const Part& part : parts) {
            if (part.begin >= R) break;
            const int n = part.end - part.begin;
            gemm_->run_fp8(xq + std::size_t(part.input) * slab, H, wq + std::size_t(part.begin) * H, H,
                           proj_ + part.begin, R, T, n, H, s);
            pk::scale_bf16_rows_cols(proj_ + part.begin, R, xq_scale_ + std::size_t(part.input) * T, ws + part.begin, T,
                                     n, s);
          }
        }
      } else {
        const __nv_bfloat16* wp = bf16_rows(layer.wproj);
        if (single) {
          gemm_->run(xin_, H, wp, H, proj_, R, false, T, R, H, s);
        } else {
          struct Part { int begin, end, input; };
          const Part parts[] = {{SEG_BEGIN[SEG_Q], SEG_BEGIN[SEG_K], 0}, {SEG_BEGIN[SEG_K], SEG_BEGIN[SEG_V], 1},
                                {SEG_BEGIN[SEG_V], SEG_BEGIN[SEG_K_DYN], 2},
                                {SEG_BEGIN[SEG_K_DYN], SEG_BEGIN[SEG_V_DYN], 1},
                                {SEG_BEGIN[SEG_V_DYN], SEG_BEGIN[NUM_SEGS], 2}};
          for (const Part& part : parts) {
            if (part.begin >= R) break;
            gemm_->run(xin_ + std::size_t(part.input) * slab, H, wp + std::size_t(part.begin) * H, H,
                       proj_ + part.begin, R, false, T, part.end - part.begin, H, s);
          }
        }
      }
      pk::AttnPrepParams ap;
      ap.proj = proj_, ap.ld = R, ap.T = T, ap.pos0 = pos0, ap.full = layer.full;
      ap.q_scale = f32p(layer.q_scale), ap.r_scale = f32p(layer.r_scale);
      ap.k_w = f32p(layer.full ? layer.k_static : layer.k_conv);
      ap.v_w = f32p(layer.full ? layer.v_static : layer.v_conv);
      ap.conv_k = st.ref_conv_k_at(c), ap.conv_v = st.ref_conv_v_at(c);
      ap.q = q_, ap.rel = rel16_;
      const int kv = layer.full ? st.kv_heads : KV_HEADS;
      ap.head_count = kv, ap.cache_heads = kv;
      pk::AttnParams at;
      at.q = q_, at.T = T, at.pos0 = pos0, at.rel = rel_, at.proj = proj_, at.ld = R, at.out = attn_out_;
      at.head_count = kv, at.cache_heads = kv;
      if (layer.full) {
        const std::size_t es = st.kv_fp8 ? 1 : 2, off = std::size_t(pos0) * kv * HEAD_DIM * es;
        void *kc = st.ref_k_full.data, *vc = st.ref_v_full.data;
        ap.k_out = static_cast<char*>(kc) + off, ap.v_out = static_cast<char*>(vc) + off, ap.out_fp8 = st.kv_fp8;
        at.k = kc, at.v = vc, at.kv_fp8 = st.kv_fp8, at.kpos = nullptr, at.bounds = nullptr, at.L = pos0 + T;
        at.window = 0;
        if (st.kv_heads_hi != 0) {
          full_attn_split(st, layer, ap, at, T, pos0, c, s, /*ref_coda=*/true);
        } else {
          pk::attn_prep(ap, s);
          pk::conv_state_update(st.ref_conv_k_at(c), proj_ + SEG_BEGIN[SEG_K], R, T, KV_DIM, s);
          pk::conv_state_update(st.ref_conv_v_at(c), proj_ + SEG_BEGIN[SEG_V], R, T, KV_DIM, s);
          pk::rel_logits(rel16_, f32p(layer.rel_proj), T, rel_, s);
          pk::attention(at, s);
        }
      } else {
        auto* k_ring = static_cast<__nv_bfloat16*>(st.ref_k_ring_at(c).data);
        auto* v_ring = static_cast<__nv_bfloat16*>(st.ref_v_ring_at(c).data);
        std::int64_t* ring_pos = st.ref_ring_pos_at(c);
        pk::ring_gather(k_ring, v_ring, ring_pos, pos0, T, krows_, vrows_, kpos_, kpos_rows_, s);
        ap.k_out = krows_ + std::size_t(WINDOW) * KV_DIM, ap.v_out = vrows_ + std::size_t(WINDOW) * KV_DIM;
        ap.out_fp8 = false;
        pk::attn_prep(ap, s);
        pk::ring_update(krows_, vrows_, pos0, T, k_ring, v_ring, ring_pos, s);
        pk::key_tile_bounds(kpos_, WINDOW + T, bounds_, s);
        at.k = krows_, at.v = vrows_, at.kv_fp8 = false, at.kpos = kpos_, at.bounds = bounds_, at.L = WINDOW + T;
        at.window = WINDOW;
        pk::conv_state_update(st.ref_conv_k_at(c), proj_ + SEG_BEGIN[SEG_K], R, T, KV_DIM, s);
        pk::conv_state_update(st.ref_conv_v_at(c), proj_ + SEG_BEGIN[SEG_V], R, T, KV_DIM, s);
        pk::rel_logits(rel16_, f32p(layer.rel_proj), T, rel_, s);
        pk::attention(at, s);
      }
      if (fp8_dense_prefill() && layer.wo.fp8() && T >= 64 && (T % 16 == 0)) {
        auto* xq = reinterpret_cast<std::uint8_t*>(wscratch_);
        pk::quant_fp8_rows(attn_out_, T, HEADS * HEAD_DIM, xq, xq_scale_, s);
        gemm_->run_fp8(xq, HEADS * HEAD_DIM, layer.wo.w.data, HEADS * HEAD_DIM, wo_out_, H, T, H, HEADS * HEAD_DIM, s);
        pk::scale_bf16_rows_cols(wo_out_, H, xq_scale_, f32p(layer.wo.scale), T, H, s);
      } else {
        const __nv_bfloat16* wo = bf16_rows(layer.wo);
        gemm_->run(attn_out_, HEADS * HEAD_DIM, wo, HEADS * HEAD_DIM, wo_out_, H, false, T, H, HEADS * HEAD_DIM, s);
      }
      pk::static_conv(wo_out_, H, T, H, f32p(layer.attn_conv), st.ref_conv_attn_at(c), y_, s);
      pk::conv_state_update(st.ref_conv_attn_at(c), wo_out_, H, T, H, s);
      mix(ref_blocks_rest, boundary ? nullptr : hid, y_, attn_dirs + std::size_t(orig_v) * H,
          attn_w + 4 * std::size_t(orig_v), part_, f32p(layer.mlp_query), 1, f32p(layer.mlp_norm1), xm_, nullptr);
      const Experts& ex = layer.experts;
      const bool shard = ex.split != 0 && ex.split != EXPERTS;
      const bool use_fp4 = nvfp4_moe_prefill() && ex.fmt == ExpertFormat::NVFP4 && T >= 32;
      if (use_fp4) pk::moe_quant_nvfp4(xm_, T, H, {xm_fp4_c_, xm_fp4_s_}, s);
      if (shard) {
        CUDA_CHECK(cudaEventRecord(hop_ready_, s));
        CUDA_CHECK(cudaStreamWaitEvent(hop_copy_stream_, hop_ready_, 0));
        CUDA_CHECK(cudaStreamWaitEvent(hop_copy_stream_, hop_x_done_, 0));
        auto* xm_host = static_cast<char*>(hop_x_.data());
        if (use_fp4) {
          const std::size_t cb = std::size_t(T) * (H / 2), sb = std::size_t(T) * (H / 16);
          CUDA_CHECK(cudaMemcpyAsync(xm_host, xm_fp4_c_, cb, cudaMemcpyDeviceToHost, hop_copy_stream_));
          CUDA_CHECK(cudaMemcpyAsync(xm_host + cb, xm_fp4_s_, sb, cudaMemcpyDeviceToHost, hop_copy_stream_));
          CUDA_CHECK(cudaEventRecord(hop_xm_part_[0], hop_copy_stream_));
          const BindDevice bind(second_->device);
          auto* x1 = static_cast<char*>(hop_hi_.buffers[0].p);
          CUDA_CHECK(cudaStreamWaitEvent(hop_stream_, hop_xm_part_[0], 0));
          CUDA_CHECK(cudaMemcpyAsync(x1, xm_host, cb + sb, cudaMemcpyHostToDevice, hop_stream_));
          CUDA_CHECK(cudaEventRecord(hop_x_done_, hop_stream_));
        } else {
          const int xparts = std::min(kXmParts, T);
          const std::size_t rowb = std::size_t(H) * 2;
          auto* xm_src = reinterpret_cast<const char*>(xm_);
          for (int q = 0; q < xparts; ++q) {
            const int r0 = (T * q) / xparts, rn = (T * (q + 1)) / xparts - r0;
            CUDA_CHECK(cudaMemcpyAsync(xm_host + std::size_t(r0) * rowb, xm_src + std::size_t(r0) * rowb,
                                       std::size_t(rn) * rowb, cudaMemcpyDeviceToHost, hop_copy_stream_));
            CUDA_CHECK(cudaEventRecord(hop_xm_part_[q], hop_copy_stream_));
          }
          {
            const BindDevice bind(second_->device);
            auto* x1 = static_cast<char*>(hop_hi_.buffers[0].p);
            for (int q = 0; q < xparts; ++q) {
              const int r0 = (T * q) / xparts, rn = (T * (q + 1)) / xparts - r0;
              CUDA_CHECK(cudaStreamWaitEvent(hop_stream_, hop_xm_part_[q], 0));
              CUDA_CHECK(cudaMemcpyAsync(x1 + std::size_t(r0) * rowb, xm_host + std::size_t(r0) * rowb,
                                         std::size_t(rn) * rowb, cudaMemcpyHostToDevice, hop_stream_));
            }
            CUDA_CHECK(cudaEventRecord(hop_x_done_, hop_stream_));
          }
        }
      }
      gemm_->run(xm_, H, bf16p(layer.router_bf16), H, router_logits_, EXPERTS, true, T, EXPERTS, H, s);
      CUDA_CHECK(cudaMemsetAsync(counts_, 0, EXPERTS * sizeof(int), s));
      pk::moe_topk(router_logits_, f32p(layer.router_bias), T, idx_, wts_, counts_, s);
      const pk::MoeWork work{counts_, tiles_n_, tiles_, pair_token_, pair_dst_,
                             shard ? static_cast<int*>(owned_n_.p) : nullptr};
      pk::moe_route(idx_, T, work, shard ? ex.split : 0, s);
      if (ex.split == 0) expert_hop(ex, T, s);
      else if (shard) expert_split_hop(ex, T, s);
      else {
        const pk::MoeExperts me{ex.fmt == ExpertFormat::NVFP4 ? 0 : 1, 0, EXPERTS, ex.w13.data, ex.w13_scale.data,
                                f32p(ex.w13_factor), ex.w2.data, ex.w2_scale.data, f32p(ex.w2_factor)};
        if (use_fp4) {
          const pk::Nvfp4Act xm_fp4{xm_fp4_c_, xm_fp4_s_}, act_fp4{act_fp4_c_, act_fp4_s_};
          pk::moe_gate_up(me, xm_, T, work, act_, s, &xm_fp4);
          pk::moe_quant_nvfp4(act_, T * TOP_K, INTER, act_fp4, s);
          pk::moe_down(me, act_, T, work, down_, s, -1, &act_fp4);
        } else {
          pk::moe_gate_up(me, xm_, T, work, act_, s);
          pk::moe_down(me, act_, T, work, down_, s);
        }
        pk::moe_combine(down_, wts_, T, moe_sum_, s);
      }
      pk::static_conv(moe_sum_, H, T, H, f32p(layer.mlp_conv), st.ref_conv_mlp_at(c), y2_, s);
      pk::conv_state_update(st.ref_conv_mlp_at(c), moe_sum_, H, T, H, s);
    }
    mix(ref_blocks_rest, part_, y2_, mlp_dirs + std::size_t(NUM_VISITS - 1) * H,
        mlp_w + 4 * std::size_t(NUM_VISITS - 1), nullptr, f32p(w.final_query), 1, f32p(w.final_norm), xf_, nullptr);
    pk::head_logits(xf_ + std::size_t(T - 1) * H, w.unembed.w.data, f32p(w.unembed.scale), UNPADDED_VOCAB,
                    static_cast<float*>(ref_logits_.p), s);
    const std::int32_t ans = loopcd_in_answer ? 1 : 0;
    CUDA_CHECK(cudaMemcpyAsync(loopcd_ans_flag_.p, &ans, sizeof(ans), cudaMemcpyHostToDevice, s));
    loopcd_guide_logits(logits, static_cast<const float*>(ref_logits_.p), 1, UNPADDED_VOCAB, loopcd_.omega,
                        loopcd_.omega_max, loopcd_.adaptive, loopcd_.plausibility, loopcd_.answer_only,
                        static_cast<const std::int32_t*>(loopcd_ans_flag_.p), s);
  }
  CUDA_CHECK(cudaGetLastError());
  st.length = pos0 + T;
}

void Prefiller::expert_hop(const Experts& ex, int T, cudaStream_t stream) {
  // EP (plans/20261124_ingine-vs-maya-ds.md §4.2): the layer's experts are on the second device and no peer
  // access is enabled, so the visit's expert work crosses over pinned host staging. This device's router
  // output — the tile list and the expert-sorted pair lists — and xm go over; the second device runs the
  // grouped gate/up and down GEMMs and the slot-ordered combine, and one bf16 [T, H] block of combined rows
  // comes back for the post-MLP conv here. Every value it touches is a copy of a GPU-0 value and the combine
  // still sums the slots in order, so the result is bit-identical to the one-device path.
  if (second_ == nullptr) throw std::logic_error("expert_hop: this Prefiller has no second device");
  const std::size_t xb = std::size_t(T) * H * 2, pb = std::size_t(T) * TOP_K * 4;
  const std::size_t tb = std::size_t(tiles_capacity_) * sizeof(int4);
  char* work = static_cast<char*>(hop_work_.data());
  char* pair_token = work + 4 + tb;
  char* pair_dst = pair_token + pb;
  char* wts = pair_dst + pb;
  CUDA_CHECK(cudaMemcpyAsync(hop_x_.data(), xm_, xb, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(work, tiles_n_, 4, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(work + 4, tiles_, tb, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(pair_token, pair_token_, pb, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(pair_dst, pair_dst_, pb, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(wts, wts_, pb, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaEventRecord(hop_ready_, stream));
  {
    const BindDevice bind(second_->device);
    __nv_bfloat16* x1 = static_cast<__nv_bfloat16*>(hop_hi_.buffers[0].p);
    int* tiles_n1 = static_cast<int*>(hop_hi_.buffers[1].p);
    int4* tiles1 = static_cast<int4*>(hop_hi_.buffers[2].p);
    int* pair_token1 = static_cast<int*>(hop_hi_.buffers[3].p);
    int* pair_dst1 = static_cast<int*>(hop_hi_.buffers[4].p);
    float* wts1 = static_cast<float*>(hop_hi_.buffers[5].p);
    __nv_bfloat16* act1 = static_cast<__nv_bfloat16*>(hop_hi_.buffers[6].p);
    __nv_bfloat16* rows1 = static_cast<__nv_bfloat16*>(hop_hi_.buffers[7].p);
    __nv_bfloat16* sum1 = static_cast<__nv_bfloat16*>(hop_hi_.buffers[8].p);
    CUDA_CHECK(cudaStreamWaitEvent(hop_stream_, hop_ready_, 0));
    CUDA_CHECK(cudaMemcpyAsync(x1, hop_x_.data(), xb, cudaMemcpyHostToDevice, hop_stream_));
    CUDA_CHECK(cudaMemcpyAsync(tiles_n1, work, 4, cudaMemcpyHostToDevice, hop_stream_));
    CUDA_CHECK(cudaMemcpyAsync(tiles1, work + 4, tb, cudaMemcpyHostToDevice, hop_stream_));
    CUDA_CHECK(cudaMemcpyAsync(pair_token1, pair_token, pb, cudaMemcpyHostToDevice, hop_stream_));
    CUDA_CHECK(cudaMemcpyAsync(pair_dst1, pair_dst, pb, cudaMemcpyHostToDevice, hop_stream_));
    CUDA_CHECK(cudaMemcpyAsync(wts1, wts, pb, cudaMemcpyHostToDevice, hop_stream_));
    const pk::MoeWork work1{nullptr, tiles_n1, tiles1, pair_token1, pair_dst1};
    const pk::MoeExperts me1{ex.fmt == ExpertFormat::NVFP4 ? 0 : 1, 0, EXPERTS, ex.w13_hi.data,
                             ex.w13_scale_hi.data, f32p(ex.w13_factor), ex.w2_hi.data, ex.w2_scale_hi.data,
                             f32p(ex.w2_factor)};
    pk::moe_gate_up(me1, x1, T, work1, act1, hop_stream_);
    pk::moe_down(me1, act1, T, work1, rows1, hop_stream_);
    pk::moe_combine(rows1, wts1, T, sum1, hop_stream_);
    CUDA_CHECK(cudaMemcpyAsync(hop_sum_.data(), sum1, xb, cudaMemcpyDeviceToHost, hop_stream_));
    CUDA_CHECK(cudaEventRecord(hop_back_, hop_stream_));
  }
  CUDA_CHECK(cudaStreamWaitEvent(stream, hop_back_, 0));
  CUDA_CHECK(cudaMemcpyAsync(moe_sum_, hop_sum_.data(), xb, cudaMemcpyHostToDevice, stream));
}

void Prefiller::expert_split_hop(const Experts& ex, int T, cudaStream_t stream) {
  // 64/64 (ExpertResidency split 64): experts [0, split) run here and [split, 128) on the second device.
  // xm_ is already streaming on hop_copy_stream_ -> hop_stream_ (started before router+topk+route).
  // Work lists copy on hop_copy_stream_ so GPU0 launches wgemm immediately without any copy stall.
  // Return path (OBLINFER_HOP_RETURN):
  //   f16 (default): GPU1 partial-combines its owned slots into FP16 [T, H] (14 MB @3072, 4x smaller than pairs),
  //                  GPU0 partial-combines its own into FP32 [T, H] while GPU1 copies back, then sums -> BF16.
  //   f32          : same with FP32 [T, H] (28 MB).
  //   fp8          : same with FP8 E4M3 codes [T, H] + per-row scale [T] f32 (7 MB + 12 kB): plane layout is
  //                  codes at the buffer base, scales at max_chunk * H (fits every return plane unchanged).
  //   exact        : returns per-pair BF16 rows (compact or full) and runs ordered slot combine on GPU0.
  if (second_ == nullptr) throw std::logic_error("expert_split_hop: this Prefiller has no second device");
  const int split = ex.split, there = EXPERTS - split;
  const int fmt = ex.fmt == ExpertFormat::NVFP4 ? 0 : 1;
  const std::size_t pb = std::size_t(T) * TOP_K * 4;
  const std::size_t tb = std::size_t(tiles_capacity_) * sizeof(int4);
  const int parts = hop_parts(T);
  const HopReturn ret = hop_return_mode();
  const bool use_fp4 = nvfp4_moe_prefill() && ex.fmt == ExpertFormat::NVFP4 && T >= 32;

  char* work = static_cast<char*>(hop_work_.data());
  char* pair_token = work + 8 + tb;
  char* pair_dst = pair_token + pb;
  char* wts = pair_dst + pb;
  char* idx_h = wts + pb;

  CUDA_CHECK(cudaEventRecord(hop_ready_, stream));
  CUDA_CHECK(cudaStreamWaitEvent(hop_copy_stream_, hop_ready_, 0));
  CUDA_CHECK(cudaMemcpyAsync(work, tiles_n_, 4, cudaMemcpyDeviceToHost, hop_copy_stream_));
  CUDA_CHECK(cudaMemcpyAsync(work + 4, owned_n_.p, 4, cudaMemcpyDeviceToHost, hop_copy_stream_));
  CUDA_CHECK(cudaMemcpyAsync(work + 8, tiles_, tb, cudaMemcpyDeviceToHost, hop_copy_stream_));
  CUDA_CHECK(cudaMemcpyAsync(pair_token, pair_token_, pb, cudaMemcpyDeviceToHost, hop_copy_stream_));
  CUDA_CHECK(cudaMemcpyAsync(pair_dst, pair_dst_, pb, cudaMemcpyDeviceToHost, hop_copy_stream_));
  if (ret != HopReturn::Exact) {
    CUDA_CHECK(cudaMemcpyAsync(wts, wts_, pb, cudaMemcpyDeviceToHost, hop_copy_stream_));
    CUDA_CHECK(cudaMemcpyAsync(idx_h, idx_, pb, cudaMemcpyDeviceToHost, hop_copy_stream_));
  }
  CUDA_CHECK(cudaEventRecord(hop_work_ready_, hop_copy_stream_));

  if (ret != HopReturn::Exact) {
    const bool f16 = ret == HopReturn::F16, fp8 = ret == HopReturn::FP8;
    const std::size_t rowb = std::size_t(H) * (fp8 ? 1 : f16 ? 2 : 4);
    // FP8 scale plane: fixed offset inside the C*H*4 return buffers (codes [0, C*H), scales [C*H, C*H + C*4))
    const std::size_t sc_off = std::size_t(max_chunk_) * H;
    {
      const BindDevice bind(second_->device);
      __nv_bfloat16* x1 = static_cast<__nv_bfloat16*>(hop_hi_.buffers[0].p);
      int* tiles_n1 = static_cast<int*>(hop_hi_.buffers[1].p);
      int* owned_n1 = tiles_n1 + 1;
      int4* tiles1 = static_cast<int4*>(hop_hi_.buffers[2].p);
      int* pair_token1 = static_cast<int*>(hop_hi_.buffers[3].p);
      int* pair_dst1 = static_cast<int*>(hop_hi_.buffers[4].p);
      float* wts1 = static_cast<float*>(hop_hi_.buffers[5].p);
      __nv_bfloat16* act1 = static_cast<__nv_bfloat16*>(hop_hi_.buffers[6].p);
      __nv_bfloat16* rows1 = static_cast<__nv_bfloat16*>(hop_hi_.buffers[7].p);
      void* sum1 = hop_hi_.buffers[8].p;
      int* idx1 = static_cast<int*>(hop_hi_.buffers[9].p);
      CUDA_CHECK(cudaStreamWaitEvent(hop_stream_, hop_work_ready_, 0));
      CUDA_CHECK(cudaMemcpyAsync(tiles_n1, work, 8, cudaMemcpyHostToDevice, hop_stream_));
      CUDA_CHECK(cudaMemcpyAsync(tiles1, work + 8, tb, cudaMemcpyHostToDevice, hop_stream_));
      CUDA_CHECK(cudaMemcpyAsync(pair_token1, pair_token, pb, cudaMemcpyHostToDevice, hop_stream_));
      CUDA_CHECK(cudaMemcpyAsync(pair_dst1, pair_dst, pb, cudaMemcpyHostToDevice, hop_stream_));
      CUDA_CHECK(cudaMemcpyAsync(wts1, wts, pb, cudaMemcpyHostToDevice, hop_stream_));
      CUDA_CHECK(cudaMemcpyAsync(idx1, idx_h, pb, cudaMemcpyHostToDevice, hop_stream_));
      const pk::MoeWork work1{nullptr, tiles_n1, tiles1, pair_token1, pair_dst1};
      const pk::MoeExperts me1{fmt, split, there, ex.w13_hi.data, ex.w13_scale_hi.data, f32p(ex.w13_factor_hi),
                               ex.w2_hi.data, ex.w2_scale_hi.data, f32p(ex.w2_factor_hi)};
      if (use_fp4) {
        auto* x1b = static_cast<std::uint8_t*>(hop_hi_.buffers[0].p);
        const pk::Nvfp4Act x1_fp4{x1b, x1b + std::size_t(T) * (H / 2)};
        const pk::Nvfp4Act a1_fp4{static_cast<std::uint8_t*>(hop_hi_.buffers[10].p),
                                  static_cast<std::uint8_t*>(hop_hi_.buffers[11].p)};
        pk::moe_gate_up(me1, x1, T, work1, act1, hop_stream_, &x1_fp4);
        pk::moe_quant_nvfp4(act1, T * TOP_K, INTER, a1_fp4, hop_stream_, owned_n1, /*take_hi=*/true);
        pk::moe_down(me1, act1, T, work1, rows1, hop_stream_, -1, &a1_fp4);
      } else {
        pk::moe_gate_up(me1, x1, T, work1, act1, hop_stream_);
        pk::moe_down(me1, act1, T, work1, rows1, hop_stream_);
      }
      if (fp8) {
        pk::moe_combine_shard_fp8(rows1, wts1, idx1, T, split, EXPERTS, static_cast<uint8_t*>(sum1),
                                  reinterpret_cast<float*>(static_cast<char*>(sum1) + sc_off), hop_stream_);
      } else if (f16) {
        pk::moe_combine_shard_f16(rows1, wts1, idx1, T, split, EXPERTS, static_cast<__half*>(sum1), hop_stream_);
      } else {
        pk::moe_combine_shard_f32(rows1, wts1, idx1, T, split, EXPERTS, static_cast<float*>(sum1), hop_stream_);
      }
      auto* sum1b = static_cast<char*>(sum1);
      auto* hostb = static_cast<char*>(hop_sum_.data());
      for (int p = 0; p < parts; ++p) {
        const int r0 = (T * p) / parts, rn = (T * (p + 1)) / parts - r0;
        if (rn == 0) continue;
        CUDA_CHECK(cudaMemcpyAsync(hostb + std::size_t(r0) * rowb, sum1b + std::size_t(r0) * rowb,
                                   std::size_t(rn) * rowb, cudaMemcpyDeviceToHost, hop_stream_));
        if (fp8)  // the row-scale slice travels right behind it in the plane (same event covers both)
          CUDA_CHECK(cudaMemcpyAsync(hostb + sc_off + std::size_t(r0) * 4, sum1b + sc_off + std::size_t(r0) * 4,
                                     std::size_t(rn) * 4, cudaMemcpyDeviceToHost, hop_stream_));
        CUDA_CHECK(cudaEventRecord(hop_part_[p], hop_stream_));
      }
    }
    float* sum0 = static_cast<float*>(hop_rows0_.p);
    char* sum1_dst = static_cast<char*>(hop_rows0_.p) + std::size_t(max_chunk_) * H * 4;
    {
      const pk::MoeExperts me0{fmt, 0, split, ex.w13.data, ex.w13_scale.data, f32p(ex.w13_factor),
                               ex.w2.data, ex.w2_scale.data, f32p(ex.w2_factor)};
      const pk::MoeWork work0{counts_, tiles_n_, tiles_, pair_token_, pair_dst_};
      if (use_fp4) {
        const pk::Nvfp4Act x0_fp4{xm_fp4_c_, xm_fp4_s_}, a0_fp4{act_fp4_c_, act_fp4_s_};
        pk::moe_gate_up(me0, xm_, T, work0, act_, stream, &x0_fp4);
        pk::moe_quant_nvfp4(act_, T * TOP_K, INTER, a0_fp4, stream, static_cast<const int*>(owned_n_.p),
                            /*take_hi=*/false);
        pk::moe_down(me0, act_, T, work0, down_, stream, -1, &a0_fp4);
      } else {
        pk::moe_gate_up(me0, xm_, T, work0, act_, stream);
        pk::moe_down(me0, act_, T, work0, down_, stream);
      }
      pk::moe_combine_shard_f32(down_, wts_, idx_, T, 0, split, sum0, stream);
    }
    auto* hostb = static_cast<char*>(hop_sum_.data());
    for (int p = 0; p < parts; ++p) {
      const int r0 = (T * p) / parts, rn = (T * (p + 1)) / parts - r0;
      if (rn == 0) continue;
      CUDA_CHECK(cudaStreamWaitEvent(hop_copy_stream_, hop_part_[p], 0));
      CUDA_CHECK(cudaMemcpyAsync(sum1_dst + std::size_t(r0) * rowb, hostb + std::size_t(r0) * rowb,
                                 std::size_t(rn) * rowb, cudaMemcpyHostToDevice, hop_copy_stream_));
      if (fp8)
        CUDA_CHECK(cudaMemcpyAsync(sum1_dst + sc_off + std::size_t(r0) * 4, hostb + sc_off + std::size_t(r0) * 4,
                                   std::size_t(rn) * 4, cudaMemcpyHostToDevice, hop_copy_stream_));
    }
    CUDA_CHECK(cudaEventRecord(hop_work_ready_, hop_copy_stream_));
    CUDA_CHECK(cudaStreamWaitEvent(stream, hop_work_ready_, 0));
    if (fp8) {
      pk::moe_combine_add_fp8(sum0, reinterpret_cast<const uint8_t*>(sum1_dst),
                              reinterpret_cast<const float*>(sum1_dst + sc_off), T, moe_sum_, stream);
    } else if (f16) {
      pk::moe_combine_add_f16(sum0, reinterpret_cast<const __half*>(sum1_dst), T, moe_sum_, stream);
    } else {
      pk::moe_combine_add_f32(sum0, reinterpret_cast<const float*>(sum1_dst), T, moe_sum_, stream);
    }
    return;
  }

  // Exact slot-ordered path (OBLINFER_HOP_RETURN=exact or OBLINFER_HOP_COMPACT=0)
  const bool compact = hop_compact();
  int rank_base = -1;
  if (compact) {
    CUDA_CHECK(cudaMemcpyAsync(&owned_n_host_, owned_n_.p, sizeof(int), cudaMemcpyDeviceToHost, hop_copy_stream_));
    CUDA_CHECK(cudaEventRecord(hop_count_, hop_copy_stream_));
    CUDA_CHECK(cudaEventSynchronize(hop_count_));
    rank_base = owned_n_host_;
    if (rank_base < 0 || rank_base > T * TOP_K) throw std::logic_error("expert_split_hop: bad owned count");
  }
  const int pairs = T * TOP_K - (compact ? rank_base : 0);
  const std::size_t rowb = H * 2;
  {
    const BindDevice bind(second_->device);
    __nv_bfloat16* x1 = static_cast<__nv_bfloat16*>(hop_hi_.buffers[0].p);
    int* tiles_n1 = static_cast<int*>(hop_hi_.buffers[1].p);
    int4* tiles1 = static_cast<int4*>(hop_hi_.buffers[2].p);
    int* pair_token1 = static_cast<int*>(hop_hi_.buffers[3].p);
    int* pair_dst1 = static_cast<int*>(hop_hi_.buffers[4].p);
    __nv_bfloat16* act1 = static_cast<__nv_bfloat16*>(hop_hi_.buffers[6].p);
    __nv_bfloat16* rows1 = static_cast<__nv_bfloat16*>(hop_hi_.buffers[7].p);
    CUDA_CHECK(cudaStreamWaitEvent(hop_stream_, hop_work_ready_, 0));
    CUDA_CHECK(cudaMemcpyAsync(tiles_n1, work, 8, cudaMemcpyHostToDevice, hop_stream_));
    CUDA_CHECK(cudaMemcpyAsync(tiles1, work + 8, tb, cudaMemcpyHostToDevice, hop_stream_));
    CUDA_CHECK(cudaMemcpyAsync(pair_token1, pair_token, pb, cudaMemcpyHostToDevice, hop_stream_));
    CUDA_CHECK(cudaMemcpyAsync(pair_dst1, pair_dst, pb, cudaMemcpyHostToDevice, hop_stream_));
    const pk::MoeWork work1{nullptr, tiles_n1, tiles1, pair_token1, pair_dst1};
    const pk::MoeExperts me1{fmt, split, there, ex.w13_hi.data, ex.w13_scale_hi.data, f32p(ex.w13_factor_hi),
                             ex.w2_hi.data, ex.w2_scale_hi.data, f32p(ex.w2_factor_hi)};
    pk::moe_gate_up(me1, x1, T, work1, act1, hop_stream_);
    pk::moe_down(me1, act1, T, work1, rows1, hop_stream_, rank_base);
    auto* rows1b = reinterpret_cast<char*>(rows1);
    auto* hostb = static_cast<char*>(hop_rows_.data());
    for (int p = 0; p < parts; ++p) {
      const int q0 = (pairs * p) / parts, n = (pairs * (p + 1)) / parts - q0;
      if (n == 0) continue;
      CUDA_CHECK(cudaMemcpyAsync(hostb + std::size_t(q0) * rowb, rows1b + std::size_t(q0) * rowb, n * rowb,
                                 cudaMemcpyDeviceToHost, hop_stream_));
      CUDA_CHECK(cudaEventRecord(hop_part_[p], hop_stream_));
    }
  }
  {
    const pk::MoeExperts me0{fmt, 0, split, ex.w13.data, ex.w13_scale.data, f32p(ex.w13_factor),
                             ex.w2.data, ex.w2_scale.data, f32p(ex.w2_factor)};
    const pk::MoeWork work0{counts_, tiles_n_, tiles_, pair_token_, pair_dst_};
    pk::moe_gate_up(me0, xm_, T, work0, act_, stream);
    pk::moe_down(me0, act_, T, work0, down_, stream);
  }
  {
    auto* hostb = static_cast<char*>(hop_rows_.data());
    auto* dst = static_cast<char*>(hop_rows0_.p);
    for (int p = 0; p < parts; ++p) {
      const int q0 = (pairs * p) / parts, n = (pairs * (p + 1)) / parts - q0;
      if (n == 0) continue;
      CUDA_CHECK(cudaStreamWaitEvent(stream, hop_part_[p], 0));
      CUDA_CHECK(cudaMemcpyAsync(dst + std::size_t(q0) * rowb, hostb + std::size_t(q0) * rowb, n * rowb,
                                 cudaMemcpyHostToDevice, stream));
    }
  }
  if (compact) {
    pk::moe_rows_scatter(down_, static_cast<const __nv_bfloat16*>(hop_rows0_.p), pair_dst_, T, rank_base, stream);
  } else {
    pk::moe_rows_merge(down_, static_cast<const __nv_bfloat16*>(hop_rows0_.p), idx_, T, split, stream);
  }
  pk::moe_combine(down_, wts_, T, moe_sum_, stream);
}

void Prefiller::full_attn_split(State& st, const Layer& layer, pk::AttnPrepParams& ap, pk::AttnParams& at, int T,
                                int pos0, int v, cudaStream_t stream, bool ref_coda) {
  // One full-attention visit over both devices (Decoder::full_attn_split's protocol): this device runs KV
  // heads [0, here) against its cache shard, the second device [here, 8) against its own, each launch the
  // unchanged kernel — per KV head it owns Q/K/V completely, so merging is the disjoint query-head output
  // rows. The shard's proj columns (mirrored into a full-width row, as the decode step stages them), its conv
  // state and the layer's scale/static slices go over; its 9 query-head rows and its conv state come back,
  // the state into this device's rows [here * 128, ...) of the full-width conv state, where the decode step
  // keeps it too.
  if (second_ == nullptr || !kv_split_) throw std::logic_error("full_attn_split: no KV-head split");
  const int here = st.kv_heads, there = st.kv_heads_hi;
  const std::size_t CC = std::size_t(there) * HEAD_DIM;  // channels of the shard's cache / conv rows
  const int q0 = here * 3;                                // its first query head
  const int R = PROJ_ROWS_FULL;
  const int fi = ref_coda ? 0 : FULL_INDEX[v];
  float* ck_state = ref_coda ? st.ref_conv_k_at(v) : st.conv_k_at(v);
  float* cv_state = ref_coda ? st.ref_conv_v_at(v) : st.conv_v_at(v);
  void* k_hi_base = ref_coda
                        ? st.ref_k_full_hi.data
                        : (st.kv_seal_b ? nullptr : st.k_full_hi_at(fi).data);  // seal: the shard resolves
  void* v_hi_base = ref_coda ? st.ref_v_full_hi.data : (st.kv_seal_b ? nullptr : st.v_full_hi_at(fi).data);
  const std::size_t es = st.kv_fp8 ? 1 : 2;
  char* in = static_cast<char*>(kv_in_.data());
  char* back = static_cast<char*>(kv_out_.data());
  std::array<std::size_t, kVkSlices.size()> offs{};
  std::size_t slice_bytes = 0;
  for (std::size_t i = 0; i < kVkSlices.size(); ++i) {
    offs[i] = slice_bytes;
    slice_bytes += std::size_t(T) * std::size_t(kVkSlices[i].len) * 2;
  }
  float* conv_host = reinterpret_cast<float*>(in + slice_bytes);
  const std::size_t out_bytes = std::size_t(T) * std::size_t(kVkQ) * HEAD_DIM * 2;
  float* conv_back = reinterpret_cast<float*>(back + out_bytes);

  // this device's slices and the shard's conv state (cols here * 128.. of the full-width rows) into the
  // packet, once the second device is done with the previous one
  CUDA_CHECK(cudaStreamWaitEvent(stream, kv_loaded_, 0));
  for (std::size_t i = 0; i < kVkSlices.size(); ++i)
    CUDA_CHECK(cudaMemcpy2DAsync(in + offs[i], std::size_t(kVkSlices[i].len) * 2, proj_ + kVkSlices[i].col,
                                 std::size_t(R) * 2, std::size_t(kVkSlices[i].len) * 2, T, cudaMemcpyDeviceToHost,
                                 stream));
  CUDA_CHECK(cudaMemcpy2DAsync(conv_host, CC * 4, ck_state + here * HEAD_DIM, std::size_t(KV_DIM) * 4,
                               CC * 4, CONV_K - 1, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpy2DAsync(conv_host + std::size_t(CONV_K - 1) * CC, CC * 4,
                               cv_state + here * HEAD_DIM, std::size_t(KV_DIM) * 4, CC * 4, CONV_K - 1,
                               cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaEventRecord(kv_ready_, stream));

  {
    const BindDevice bind(second_->device);
    char* proj1 = static_cast<char*>(kv_hi_.buffers[0].p);
    __nv_bfloat16* q1 = static_cast<__nv_bfloat16*>(kv_hi_.buffers[1].p);
    __nv_bfloat16* rel16_1 = static_cast<__nv_bfloat16*>(kv_hi_.buffers[2].p);
    __nv_bfloat16* rel_1 = static_cast<__nv_bfloat16*>(kv_hi_.buffers[3].p);
    __nv_bfloat16* out1 = static_cast<__nv_bfloat16*>(kv_hi_.buffers[4].p);
    float* conv1 = static_cast<float*>(kv_hi_.buffers[5].p);
    CUDA_CHECK(cudaStreamWaitEvent(hop_stream_, kv_ready_, 0));
    for (std::size_t i = 0; i < kVkSlices.size(); ++i)
      CUDA_CHECK(cudaMemcpy2DAsync(proj1 + std::size_t(kVkSlices[i].col) * 2, std::size_t(R) * 2, in + offs[i],
                                   std::size_t(kVkSlices[i].len) * 2, std::size_t(kVkSlices[i].len) * 2, T,
                                   cudaMemcpyHostToDevice, hop_stream_));
    CUDA_CHECK(cudaMemcpyAsync(conv1, conv_host, 2 * std::size_t(CONV_K - 1) * CC * 4, cudaMemcpyHostToDevice,
                               hop_stream_));
    CUDA_CHECK(cudaEventRecord(kv_loaded_, hop_stream_));

    const KvLayer& wl = kv_layer_[layer.idx];
    const bool seal_here = st.kv_seal_b != 0 && !ref_coda;  // S3c-3: shard rows resolve too
    const std::size_t koff = std::size_t(pos0) * CC * es;
    void* kc1 = seal_here ? nullptr : static_cast<char*>(k_hi_base) + koff;
    void* vc1 = seal_here ? nullptr : static_cast<char*>(v_hi_base) + koff;
    pk::AttnPrepParams a1 = ap;
    a1.proj = reinterpret_cast<const __nv_bfloat16*>(proj1), a1.ld = R;
    a1.q_scale = wl.q_scale, a1.r_scale = wl.r_scale;
    a1.k_w = wl.k_w, a1.v_w = wl.v_w;
    a1.conv_k = conv1, a1.conv_v = conv1 + std::size_t(CONV_K - 1) * CC;
    a1.q = q1, a1.rel = rel16_1;
    a1.k_out = kc1, a1.v_out = vc1;
    a1.head_begin = here, a1.head_count = there, a1.cache_heads = there;
    const bool seal_on = st.kv_seal_b != 0 && !ref_coda;  // the coda keeps the linear cache
    uint16_t* kscr1 = nullptr;
    if (seal_on) {  // bf16 scratch for the shard's mirror + pack, lazily on the second device
      if (kv_hi_.buffers.size() < 8)
        kv_hi_.buffers.emplace_back(2 * std::size_t(kpos_rows_) * std::size_t(there) * HEAD_DIM * 2);
      kscr1 = static_cast<uint16_t*>(kv_hi_.buffers[7].p);
      a1.k_bf16 = kscr1;
      a1.v_bf16 = kscr1 + std::size_t(kpos_rows_) * there * HEAD_DIM;
    }
    pk::attn_prep(a1, hop_stream_);
    if (seal_on)
      seal_prefill_chunk(kscr1, a1.v_bf16, pos0, T, there, st.seal_sink_k_hi_at(fi), st.seal_sink_v_hi_at(fi),
                         st.seal_ring_k_hi_at(fi), st.seal_ring_v_hi_at(fi), st.seal_k_hi_at(fi),
                         st.seal_v_hi_at(fi), st.seal_aux_hi_at(fi), st.seal_ctr_hi_at(fi), hop_stream_);
    pk::rel_logits(rel16_1, wl.rel_proj, T, rel_1, hop_stream_, q0, kVkQ);

    pk::AttnParams b1 = at;
    b1.q = q1, b1.rel = rel_1, b1.proj = a1.proj, b1.ld = R, b1.out = out1;
    b1.k = k_hi_base, b1.v = v_hi_base;
    b1.head_begin = here, b1.head_count = there, b1.cache_heads = there;
    if (seal_on) {  // S3c-3: the shard resolves from its own regions (device 1's table pointer)
      if (!seal_cptc_hi_) seal_cptc_hi_ = sealn::cptc1024_dev();  // bound here (per-device symbol)
      b1.kv_fp8 = false;
      b1.seal_sink_k = st.seal_sink_k_hi_at(fi), b1.seal_sink_v = st.seal_sink_v_hi_at(fi);
      b1.seal_ring_k = st.seal_ring_k_hi_at(fi), b1.seal_ring_v = st.seal_ring_v_hi_at(fi);
      b1.seal_k_blk = static_cast<const uint8_t*>(st.seal_k_hi_at(fi));
      b1.seal_v_blk = static_cast<const uint8_t*>(st.seal_v_hi_at(fi));
      b1.seal_aux = static_cast<const uint8_t*>(st.seal_aux_hi_at(fi));
      b1.seal_cptc = seal_cptc_hi_;
    }
    pk::attention(b1, hop_stream_);
    pk::conv_state_update(conv1, a1.proj + SEG_BEGIN[SEG_K] + here * HEAD_DIM, R, T, int(CC), hop_stream_);
    pk::conv_state_update(conv1 + std::size_t(CONV_K - 1) * CC, a1.proj + SEG_BEGIN[SEG_V] + here * HEAD_DIM, R, T,
                          int(CC), hop_stream_);

    // back: the shard's query-head rows and its conv state, once this device read the previous ones
    CUDA_CHECK(cudaStreamWaitEvent(hop_stream_, kv_consumed_, 0));
    CUDA_CHECK(cudaMemcpy2DAsync(back, std::size_t(kVkQ) * HEAD_DIM * 2, out1 + std::size_t(q0) * HEAD_DIM,
                                 std::size_t(HEADS) * HEAD_DIM * 2, std::size_t(kVkQ) * HEAD_DIM * 2, T,
                                 cudaMemcpyDeviceToHost, hop_stream_));
    CUDA_CHECK(cudaMemcpyAsync(conv_back, conv1, 2 * std::size_t(CONV_K - 1) * CC * 4, cudaMemcpyDeviceToHost,
                               hop_stream_));
    CUDA_CHECK(cudaEventRecord(kv_back_, hop_stream_));
  }

  // this device's heads run while the second device's do
  const bool seal_here = st.kv_seal_b != 0 && !ref_coda;
  if (seal_here) {
    ap.k_bf16 = krows_;
    ap.v_bf16 = vrows_;
  }
  pk::attn_prep(ap, stream);
  if (seal_here)
    seal_prefill_chunk(krows_, vrows_, pos0, T, here, st.seal_sink_k_at(fi), st.seal_sink_v_at(fi),
                       st.seal_ring_k_at(fi), st.seal_ring_v_at(fi), st.seal_k_at(fi), st.seal_v_at(fi),
                       st.seal_aux_at(fi), st.seal_ctr_at(fi), stream);
  pk::conv_state_update(ck_state, proj_ + SEG_BEGIN[SEG_K], R, T, here * HEAD_DIM, stream);
  pk::conv_state_update(cv_state, proj_ + SEG_BEGIN[SEG_V], R, T, here * HEAD_DIM, stream);
  pk::rel_logits(rel16_, f32p(layer.rel_proj), T, rel_, stream, 0, here * 3);
  pk::attention(at, stream);
  CUDA_CHECK(cudaStreamWaitEvent(stream, kv_back_, 0));
  CUDA_CHECK(cudaMemcpy2DAsync(attn_out_ + std::size_t(q0) * HEAD_DIM, std::size_t(HEADS) * HEAD_DIM * 2, back,
                               std::size_t(kVkQ) * HEAD_DIM * 2, std::size_t(kVkQ) * HEAD_DIM * 2, T,
                               cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpy2DAsync(ck_state + here * HEAD_DIM, std::size_t(KV_DIM) * 4, conv_back, CC * 4, CC * 4,
                               CONV_K - 1, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpy2DAsync(cv_state + here * HEAD_DIM, std::size_t(KV_DIM) * 4,
                               conv_back + std::size_t(CONV_K - 1) * CC, CC * 4, CC * 4, CONV_K - 1,
                               cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaEventRecord(kv_consumed_, stream));
}

}  // namespace oblinfer::model
