// model.State and fast.Buffers allocation.
#include "model/runtime.h"

#include "core/device.h"

#include "kernels/seal/seal.h"

#include <stdexcept>

namespace oblinfer::model {
namespace {

// Allocate and fill on the current device. DeviceBuffer::fill settles the legacy stream the memset
// runs on (core/arena.cu) so consumers on non-blocking streams never race the fill - on both devices
// (make_state binds device 1 for the _hi block, honouring L-20261201-01).
Tensor zeros(std::vector<DeviceBuffer>& storage, DType dt, std::initializer_list<std::int32_t> shape,
             int byte_value = 0) {
  std::size_t n = 1;
  for (std::int32_t d : shape) n *= std::size_t(d);
  storage.emplace_back(n * dtype_size(dt));
  storage.back().fill(byte_value);
  return rm(storage.back().p, dt, shape);
}

}  // namespace

Tensor State::k_ring_at(int ring) const {
  return rm(ptr<char>(k_ring) + std::size_t(ring) * WINDOW * KV_DIM * 2, DType::BF16, {WINDOW, KV_HEADS, HEAD_DIM});
}
Tensor State::v_ring_at(int ring) const {
  return rm(ptr<char>(v_ring) + std::size_t(ring) * WINDOW * KV_DIM * 2, DType::BF16, {WINDOW, KV_HEADS, HEAD_DIM});
}
std::int64_t* State::ring_pos_at(int ring) const { return ptr<std::int64_t>(ring_pos) + std::size_t(ring) * WINDOW; }
Tensor State::k_full_at(int full) const {
  const std::size_t es = kv_fp8 ? 1 : 2;
  return rm(ptr<char>(k_full) + std::size_t(full) * max_ctx * kv_heads * HEAD_DIM * es, k_full.dtype,
            {max_ctx, kv_heads, HEAD_DIM});
}
Tensor State::v_full_at(int full) const {
  const std::size_t es = kv_fp8 ? 1 : 2;
  return rm(ptr<char>(v_full) + std::size_t(full) * max_ctx * kv_heads * HEAD_DIM * es, v_full.dtype,
            {max_ctx, kv_heads, HEAD_DIM});
}
Tensor State::k_full_hi_at(int full) const {
  const std::size_t es = kv_fp8 ? 1 : 2;
  return rm(ptr<char>(k_full_hi) + std::size_t(full) * max_ctx * kv_heads_hi * HEAD_DIM * es, k_full_hi.dtype,
            {max_ctx, kv_heads_hi, HEAD_DIM});
}
Tensor State::v_full_hi_at(int full) const {
  const std::size_t es = kv_fp8 ? 1 : 2;
  return rm(ptr<char>(v_full_hi) + std::size_t(full) * max_ctx * kv_heads_hi * HEAD_DIM * es, v_full_hi.dtype,
            {max_ctx, kv_heads_hi, HEAD_DIM});
}
Tensor State::ref_k_ring_at(int r) const {
  return rm(ptr<char>(ref_k_ring) + std::size_t(r) * WINDOW * KV_DIM * 2, DType::BF16, {WINDOW, KV_HEADS, HEAD_DIM});
}
Tensor State::ref_v_ring_at(int r) const {
  return rm(ptr<char>(ref_v_ring) + std::size_t(r) * WINDOW * KV_DIM * 2, DType::BF16, {WINDOW, KV_HEADS, HEAD_DIM});
}
std::int64_t* State::ref_ring_pos_at(int r) const {
  return ptr<std::int64_t>(ref_ring_pos) + std::size_t(r) * WINDOW;
}

State make_state(int max_ctx, bool kv_fp8, const DeviceContext* second, int heads_second, bool loopcd_logits,
                 int kv_seal_b) {
  // the attention kernel keeps positions in int32 and caps full caches at 2^30 rows
  if (max_ctx < 1 || max_ctx > (1 << 30)) throw std::invalid_argument("max_ctx must be in 1..2^30");
  if (heads_second < 0 || heads_second >= KV_HEADS) throw std::invalid_argument("heads_second must be in 0..7");
  if (heads_second > 0 && second == nullptr) throw std::invalid_argument("the second KV shard needs the second device");
  namespace sl = arch::inkling::kernels::seal;
  if (kv_seal_b != 0) {
    if (kv_seal_b != 2 && kv_seal_b != 3 && kv_seal_b != 4)
      throw std::invalid_argument("kv_seal_b must be 0, 2, 3 or 4");
    if (max_ctx < sl::kSink + sl::kTail)
      throw std::invalid_argument("kv_seal_b needs max_ctx >= kSink + kTail = 384");
  }
  State st;
  st.max_ctx = max_ctx;
  st.kv_fp8 = kv_fp8;
  st.kv_heads = KV_HEADS - heads_second;
  st.kv_heads_hi = heads_second;
  st.has_ref_coda = loopcd_logits;
  const DType full = kv_fp8 ? DType::FP8_E4M3FN : DType::BF16;
  st.k_ring = zeros(st.storage, DType::BF16, {NUM_SLIDING_VISITS, WINDOW, KV_HEADS, HEAD_DIM});
  st.v_ring = zeros(st.storage, DType::BF16, {NUM_SLIDING_VISITS, WINDOW, KV_HEADS, HEAD_DIM});
  st.ring_pos = zeros(st.storage, DType::I64, {NUM_SLIDING_VISITS, WINDOW}, 0xff);  // -1 sentinel
  if (kv_seal_b == 0) {
    st.k_full = zeros(st.storage, full, {NUM_FULL_VISITS, max_ctx, st.kv_heads, HEAD_DIM});
    st.v_full = zeros(st.storage, full, {NUM_FULL_VISITS, max_ctx, st.kv_heads, HEAD_DIM});
  }
  if (kv_seal_b != 0) {
    // SealKV regions (P-20261207-05 S3a/S3c-3): these REPLACE the linear k_full/v_full (unallocated
    // with the flag - the capacity win). true-frame sink [0,kSink) + true-frame ring + sealed
    // blocks (rotation is codec-internal, RAW-RING ruling). [block][head] major, Spec strides
    // (seal.h). The LoopCD-Logits coda keeps its linear cache.
    const sl::Spec sp = sl::spec(kv_seal_b, kv_seal_b);
    st.kv_seal_b = kv_seal_b;
    st.seal_nblk = (max_ctx - sl::kSink) / sl::kBlock;
    st.seal_kbytes = int(sp.k_bytes);
    st.seal_vbytes = int(sp.v_bytes);
    st.seal_auxbytes = sl::kAuxBytes;
    st.seal_sink_rows = sl::kSink;
    st.seal_ring_rows = sl::kRing;
    st.seal_sink_k = zeros(st.storage, DType::BF16, {NUM_FULL_VISITS, sl::kSink, st.kv_heads, HEAD_DIM});
    st.seal_sink_v = zeros(st.storage, DType::BF16, {NUM_FULL_VISITS, sl::kSink, st.kv_heads, HEAD_DIM});
    st.seal_ring_k = zeros(st.storage, DType::BF16, {NUM_FULL_VISITS, sl::kRing, st.kv_heads, HEAD_DIM});
    st.seal_ring_v = zeros(st.storage, DType::BF16, {NUM_FULL_VISITS, sl::kRing, st.kv_heads, HEAD_DIM});
    st.seal_k = zeros(st.storage, DType::U8, {NUM_FULL_VISITS, st.seal_nblk, st.kv_heads, st.seal_kbytes});
    st.seal_v = zeros(st.storage, DType::U8, {NUM_FULL_VISITS, st.seal_nblk, st.kv_heads, st.seal_vbytes});
    st.seal_aux = zeros(st.storage, DType::U8, {NUM_FULL_VISITS, st.seal_nblk, st.kv_heads, sl::kAuxBytes});
    st.seal_ctr = zeros(st.storage, DType::I32, {NUM_FULL_VISITS, st.kv_heads, 2});
  }
  st.conv_k = zeros(st.storage, DType::FP32, {NUM_VISITS, CONV_K - 1, KV_DIM});
  st.conv_v = zeros(st.storage, DType::FP32, {NUM_VISITS, CONV_K - 1, KV_DIM});
  st.conv_attn = zeros(st.storage, DType::FP32, {NUM_VISITS, CONV_K - 1, HIDDEN});
  st.conv_mlp = zeros(st.storage, DType::FP32, {NUM_VISITS, CONV_K - 1, HIDDEN});
  if (loopcd_logits) {
    st.ref_k_ring = zeros(st.storage, DType::BF16, {NUM_CODA_SLIDING, WINDOW, KV_HEADS, HEAD_DIM});
    st.ref_v_ring = zeros(st.storage, DType::BF16, {NUM_CODA_SLIDING, WINDOW, KV_HEADS, HEAD_DIM});
    st.ref_ring_pos = zeros(st.storage, DType::I64, {NUM_CODA_SLIDING, WINDOW}, 0xff);  // -1 sentinel
    st.ref_k_full = zeros(st.storage, full, {NUM_CODA_FULL, max_ctx, st.kv_heads, HEAD_DIM});
    st.ref_v_full = zeros(st.storage, full, {NUM_CODA_FULL, max_ctx, st.kv_heads, HEAD_DIM});
    st.ref_conv_k = zeros(st.storage, DType::FP32, {NUM_CODA_VISITS, CONV_K - 1, KV_DIM});
    st.ref_conv_v = zeros(st.storage, DType::FP32, {NUM_CODA_VISITS, CONV_K - 1, KV_DIM});
    st.ref_conv_attn = zeros(st.storage, DType::FP32, {NUM_CODA_VISITS, CONV_K - 1, HIDDEN});
    st.ref_conv_mlp = zeros(st.storage, DType::FP32, {NUM_CODA_VISITS, CONV_K - 1, HIDDEN});
  }
  if (heads_second > 0) {
    int saved = 0;
    CUDA_CHECK(cudaGetDevice(&saved));
    try {
      second->bind_to_current_thread();
    } catch (...) {
      (void)cudaSetDevice(saved);
      throw;
    }
    st.storage_hi.device = second->device;
    if (kv_seal_b == 0) {
      st.k_full_hi = zeros(st.storage_hi.buffers, full, {NUM_FULL_VISITS, max_ctx, heads_second, HEAD_DIM});
      st.v_full_hi = zeros(st.storage_hi.buffers, full, {NUM_FULL_VISITS, max_ctx, heads_second, HEAD_DIM});
    }
    if (kv_seal_b != 0) {  // the shard mirrors the seal layout with heads_second heads
      st.seal_sink_k_hi = zeros(st.storage_hi.buffers, DType::BF16, {NUM_FULL_VISITS, sl::kSink, heads_second, HEAD_DIM});
      st.seal_sink_v_hi = zeros(st.storage_hi.buffers, DType::BF16, {NUM_FULL_VISITS, sl::kSink, heads_second, HEAD_DIM});
      st.seal_ring_k_hi = zeros(st.storage_hi.buffers, DType::BF16, {NUM_FULL_VISITS, sl::kRing, heads_second, HEAD_DIM});
      st.seal_ring_v_hi = zeros(st.storage_hi.buffers, DType::BF16, {NUM_FULL_VISITS, sl::kRing, heads_second, HEAD_DIM});
      st.seal_k_hi = zeros(st.storage_hi.buffers, DType::U8, {NUM_FULL_VISITS, st.seal_nblk, heads_second, st.seal_kbytes});
      st.seal_v_hi = zeros(st.storage_hi.buffers, DType::U8, {NUM_FULL_VISITS, st.seal_nblk, heads_second, st.seal_vbytes});
      st.seal_aux_hi = zeros(st.storage_hi.buffers, DType::U8, {NUM_FULL_VISITS, st.seal_nblk, heads_second, sl::kAuxBytes});
      st.seal_ctr_hi = zeros(st.storage_hi.buffers, DType::I32, {NUM_FULL_VISITS, heads_second, 2});
      // seal_ctr_hi reset: the second device's stream (S3d wires it into the reset path with
      // park/restore); zeros() already fills it at allocation.
    }
    if (loopcd_logits) {
      st.ref_k_full_hi = zeros(st.storage_hi.buffers, full, {NUM_CODA_FULL, max_ctx, heads_second, HEAD_DIM});
      st.ref_v_full_hi = zeros(st.storage_hi.buffers, full, {NUM_CODA_FULL, max_ctx, heads_second, HEAD_DIM});
    }
    CUDA_CHECK(cudaSetDevice(saved));
  }
  st.length = 0;
  return st;
}

void reset_state(State& st, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(st.ring_pos.data, 0xff, st.ring_pos.bytes(), stream));
  if (st.kv_seal_b != 0)  // sealed bytes stay (positions gate reads); counters restart with the request
    CUDA_CHECK(cudaMemsetAsync(st.seal_ctr.data, 0, st.seal_ctr.bytes(), stream));
  for (Tensor* t : {&st.conv_k, &st.conv_v, &st.conv_attn, &st.conv_mlp})
    CUDA_CHECK(cudaMemsetAsync(t->data, 0, t->bytes(), stream));
  if (st.has_ref_coda) {
    CUDA_CHECK(cudaMemsetAsync(st.ref_ring_pos.data, 0xff, st.ref_ring_pos.bytes(), stream));
    for (Tensor* t : {&st.ref_conv_k, &st.ref_conv_v, &st.ref_conv_attn, &st.ref_conv_mlp})
      CUDA_CHECK(cudaMemsetAsync(t->data, 0, t->bytes(), stream));
  }
  st.length = 0;
}

Buffers make_buffers(int m, bool loopcd_logits) {
  if (m < 1 || m > 8) throw std::invalid_argument("call width must be in 1..8");
  Buffers b;
  b.m = m;
  auto& s = b.storage;
  const int H = HIDDEN;
  b.token = zeros(s, DType::I64, {m});
  b.B0 = zeros(s, DType::FP32, {m, H});
  b.B1 = zeros(s, DType::FP32, {m, H});
  for (int p = 0; p < PASSES; ++p) {
    b.B2[p] = zeros(s, DType::FP32, {m, H});
    b.E[p] = zeros(s, DType::FP32, {m, H});
  }
  b.hid = zeros(s, DType::FP32, {m, H});
  b.part = zeros(s, DType::FP32, {m, H});
  b.y = zeros(s, DType::FP32, {m, H});
  b.y2 = zeros(s, DType::FP32, {m, H});
  b.xin = zeros(s, DType::BF16, {3, m, H});
  b.mixf = zeros(s, DType::FP32, {3, m, H});
  b.msgs = zeros(s, DType::FP32, {4, m, H});
  b.xm = zeros(s, DType::BF16, {1, m, H});
  b.mixm = zeros(s, DType::FP32, {1, m, H});
  b.proj_sliding = zeros(s, DType::FP32, {m, PROJ_ROWS_SLIDING});
  b.proj_full = zeros(s, DType::FP32, {m, PROJ_ROWS_FULL});
  b.attn_out = zeros(s, DType::BF16, {m, HEADS * HEAD_DIM});
  b.idx = zeros(s, DType::I32, {m, TOP_K});
  b.wts = zeros(s, DType::FP32, {m, TOP_K});
  b.act = zeros(s, DType::BF16, {m, TOP_K, INTER});
  b.xf = zeros(s, DType::BF16, {1, m, H});
  b.logits = zeros(s, DType::FP32, {m, UNPADDED_VOCAB});
  if (loopcd_logits) b.ref_logits = zeros(s, DType::FP32, {m, UNPADDED_VOCAB});
  b.taps = zeros(s, DType::BF16, {m, NUM_TAPS, H});
  b.hist_attn = zeros(s, DType::FP32, {NUM_VISITS, m, H});
  b.hist_mlp = zeros(s, DType::FP32, {NUM_VISITS, m, H});
  b.hist_k = zeros(s, DType::FP32, {NUM_VISITS, m, KV_DIM});
  b.hist_v = zeros(s, DType::FP32, {NUM_VISITS, m, KV_DIM});
  return b;
}

std::vector<const float*> Buffers::blocks(int l, int p) const {
  auto f = [](const Tensor& t) { return static_cast<const float*>(t.data); };
  if (l < 1) return {};
  if (l < 7) return {f(B0)};
  if (l < 13) return {f(B0), f(B1)};
  if (l < 19) return {f(B0), f(B1), f(B2[l < LOOP_END ? p : 2])};
  return {f(B0), f(B1), f(B2[2]), f(E[2])};
}

}  // namespace oblinfer::model
