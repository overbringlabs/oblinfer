// Model runtime: weights + ablation + state + decoder, decode graphs per call width (engine.Engine._capture),
// state snapshots and speculative rollback (engine.Engine._snapshot/_restore/_rollback), pipelined width-1
// steps and the switch graphs of device-selected verify widths.
#include "model/runtime.h"

#include "core/device.h"

#include "kernels/seal/seal_kernels.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace oblinfer::model {
namespace {

constexpr int kMaxWidth = 8;
constexpr std::array<int, 3> kVerifyWidths = {2, 4, 8};

DeviceBuffer device_copy(const Tensor& t, cudaStream_t stream) {
  DeviceBuffer b(t.bytes());
  CUDA_CHECK(cudaMemcpyAsync(b.p, t.data, t.bytes(), cudaMemcpyDeviceToDevice, stream));
  return b;
}

// Carves consecutive 256-byte aligned pieces out of one allocation.
struct Carve {
  char* p;
  template <class T>
  T* take(std::size_t count) {
    T* r = reinterpret_cast<T*>(p);
    p += (count * sizeof(T) + 255) / 256 * 256;
    return r;
  }
};
constexpr std::size_t carved(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

constexpr std::size_t kUndoBytes = carved(std::size_t(NUM_VISITS) * CONV_ROW_FLOATS * 4) +
                                   2 * carved(std::size_t(NUM_SLIDING_VISITS) * KV_DIM * 2) +
                                   carved(std::size_t(NUM_SLIDING_VISITS) * 8);
constexpr std::size_t kBackupBytes = 2 * carved(std::size_t(NUM_VISITS) * 3 * KV_DIM * 4) +
                                     2 * carved(std::size_t(NUM_VISITS) * 3 * HIDDEN * 4) +
                                     2 * carved(std::size_t(NUM_SLIDING_VISITS) * kMaxWidth * KV_DIM * 2) +
                                     carved(std::size_t(NUM_SLIDING_VISITS) * kMaxWidth * 8);

}  // namespace

GraphExec::~GraphExec() {
  if (exec_) cudaGraphExecDestroy(exec_);
}

GraphExec& GraphExec::operator=(GraphExec&& o) noexcept {
  if (this != &o) {
    if (exec_) cudaGraphExecDestroy(exec_);
    exec_ = o.exec_;
    o.exec_ = nullptr;
  }
  return *this;
}

void GraphExec::launch(cudaStream_t stream) const {
  if (!exec_) throw std::logic_error("GraphExec::launch: empty graph");
  CUDA_CHECK(cudaGraphLaunch(exec_, stream));
}

Runtime::Runtime(const RuntimeOptions& options) : options_(options) {
  if (options.max_ctx < 16) throw std::invalid_argument("max_ctx must be at least 16");
  open_second_device();
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  weights_ = load_weights(options.model_dir, options.dense_fp8, stream_, second_device_.get(),
                          options.expert_residency);
  ablation_ = load_ablation(options.ablation);
  init();
}

Runtime::Runtime(const RuntimeOptions& options, Weights weights, Ablation ablation)
    : options_(options), weights_(std::move(weights)), ablation_(std::move(ablation)) {
  if (options.max_ctx < 16) throw std::invalid_argument("max_ctx must be at least 16");
  open_second_device();
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  init();
}

void Runtime::open_second_device() {
  if (options_.device >= 0) CUDA_CHECK(cudaSetDevice(options_.device));
  if (options_.second_gpu < 0) return;
  CUDA_CHECK(cudaGetDevice(&device_));
  if (options_.second_gpu == device_) {
    throw std::invalid_argument("second_gpu must differ from the device the runtime runs on");
  }
  try {
    second_device_ = std::make_unique<DeviceContext>(options_.second_gpu);
  } catch (const std::runtime_error& e) {
    cudaSetDevice(device_);  // the context bound its device before throwing
    throw std::runtime_error("second GPU " + std::to_string(options_.second_gpu) + ": " + e.what());
  }
  CUDA_CHECK(cudaSetDevice(device_));  // a DeviceContext binds its own device; the runtime stays on ours
}

void Runtime::init() {
  const RuntimeOptions& options = options_;
  // Expert parallelism: a layer whose experts are not all on this device is decoded across both (a whole
  // layer there: Decoder::expert_hop; a 64/64 split: Decoder::expert_split_hop) — one hop per visit, no peer
  // access, per-slot BF16 rows summed here. The hop is captured as a graph on the second device and the step
  // graph holds it as a child node, so a step is one launch on both devices (see Decoder::Capture for why
  // two graphs and an event pair cannot order it). A step whose capture fails runs eagerly instead.
  ep_ = false;
  for (const Layer& l : weights_.layers) ep_ = ep_ || l.experts.split != EXPERTS;
  if (ep_ && second_device_ == nullptr) {
    throw std::invalid_argument("expert residency: an expert shard needs the second device (options.second_gpu)");
  }
  if (options.kv_split) {
    // The split caches are written by both the chunked Prefiller and the decode step's split visit; a split
    // visit crosses devices through pinned host staging, so it needs the expert-parallel step (the second
    // device's half is a child graph of that step).
    if (second_device_ == nullptr)
      throw std::invalid_argument("kv split: needs a second device (options.second_gpu)");
    if (!ep_)
      throw std::invalid_argument("kv split: needs expert layers on the second device (options.expert_residency); "
                                  "a split visit hops, which the captured decode step cannot");
    bool all_remote = true;
    for (const Layer& l : weights_.layers) all_remote = all_remote && l.experts.split == 0;
    if (all_remote)
      throw std::invalid_argument("kv split: every expert layer on the second device leaves no room for 3/8 of the "
                                  "full-attention KV there; move some layers back (--remote-layers 0-19)");
  }
  const LoopCdOptions& lc = options.loopcd;
  const bool lc_logits = lc.active() && lc.mode == LoopCdMode::Logits;
  if (lc.active()) {
    if (lc.reference_pass < 1 || lc.reference_pass >= PASSES)
      throw std::invalid_argument("loopcd: reference_pass must be in 1.." + std::to_string(PASSES - 1));
    if (lc.omega < 0.f || lc.omega_max < 0.f) throw std::invalid_argument("loopcd: omega must be >= 0");
    if (lc.plausibility < 0.f || lc.plausibility >= 1.f)
      throw std::invalid_argument("loopcd: plausibility must be in [0, 1)");
    if (lc_logits && options.spec)
      throw std::invalid_argument("loopcd logits/recommended is not compatible with --spec (use --loopcd hidden with --spec, or omit --spec)");
  }
  state_ = make_state(options.max_ctx, options.kv_fp8, options.kv_split ? second_device_.get() : nullptr,
                      options.kv_split ? KV_SPLIT_SECOND_HEADS : 0, lc_logits, options.kv_seal_b);
  if (options.kv_seal_b != 0) {  // the CPTC codebook into constant memory (idempotent; per-device)
    arch::inkling::kernels::seal::upload_codebook(stream_);
    if (second_device_) {  // constant memory is per-device: the split's shard card needs it too
      int cur = 0;
      CUDA_CHECK(cudaGetDevice(&cur));
      second_device_->bind_to_current_thread();
      arch::inkling::kernels::seal::upload_codebook(second_device_->stream);
      CUDA_CHECK(cudaSetDevice(cur));
    }
  }
  loopcd_answer_ = DeviceBuffer(sizeof(std::int32_t));
  loopcd_answer_.fill(0);
  decoder_ = std::make_unique<Decoder>(weights_, ablation_, state_, true, second_device_.get(), lc,
                                       static_cast<std::int32_t*>(loopcd_answer_.p));
  pos_ = DeviceBuffer(sizeof(std::int64_t));
  pos_.fill(0);
  token_ = DeviceBuffer(kMaxWidth * sizeof(std::int64_t));
  token_.fill(0);
  CUDA_CHECK(cudaStreamCreateWithFlags(&capture_stream_, cudaStreamNonBlocking));
  for (cudaEvent_t& e : chain_done_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  chain_host_ = MappedHostBuffer(2 * sizeof(std::int32_t));
  for (int i = 0; i < 2; ++i) {
    undo_storage_[i] = DeviceBuffer(kUndoBytes);
    Carve c{static_cast<char*>(undo_storage_[i].p)};
    undo_[i].conv = c.take<float>(std::size_t(NUM_VISITS) * CONV_ROW_FLOATS);
    undo_[i].k = c.take<__nv_bfloat16>(std::size_t(NUM_SLIDING_VISITS) * KV_DIM);
    undo_[i].v = c.take<__nv_bfloat16>(std::size_t(NUM_SLIDING_VISITS) * KV_DIM);
    undo_[i].pos = c.take<std::int64_t>(NUM_SLIDING_VISITS);
  }

  buffers_.emplace(1, make_buffers(1, lc_logits));
  history_[1] = false;
  if (options.spec) {
    for (int w : kVerifyWidths) {
      buffers_.emplace(w, make_buffers(w, lc_logits));
      history_[w] = true;
      verify_widths_.push_back(w);
    }
    backup_storage_ = DeviceBuffer(kBackupBytes);
    Carve c{static_cast<char*>(backup_storage_.p)};
    for (int i = 0; i < 4; ++i) backup_.conv[i] = c.take<float>(std::size_t(NUM_VISITS) * 3 * CONV_COLS[i]);
    backup_.k = c.take<__nv_bfloat16>(std::size_t(NUM_SLIDING_VISITS) * kMaxWidth * KV_DIM);
    backup_.v = c.take<__nv_bfloat16>(std::size_t(NUM_SLIDING_VISITS) * kMaxWidth * KV_DIM);
    backup_.pos = c.take<std::int64_t>(std::size_t(NUM_SLIDING_VISITS) * kMaxWidth);
  }
  // every width reads its tokens from the shared buffer (set_inputs, chain_advance and the verify selector
  // write one place)
  for (auto& [m, b] : buffers_) b.token = rm(token_.p, DType::I64, {m});
  // A step that spans two devices is one captured graph too (the hop is a child graph node). A two-device
  // capture that cannot be built leaves that width on the eager step; one device has no fallback and throws.
  //
  // Key-split arms (the depth gate, kernels::attn): the arm is baked into a captured step and the
  // positions are patched at replay, so the gate cannot decide at capture time. When it is live (no
  // OBLINFER_ATTN_KS pin — a pin of 1/2/4 runs its arm at every depth), this profile can reach the
  // threshold, and the cross-card ceiling allows the arm for a width, a SECOND graph is captured per
  // width with that arm and run_step picks between them on the host depth (R-20261204-05 §1a: KS = 2 is
  // +18.75% tg at 250k, -2.69% at 8k).
  const bool gated = kernels::attn::ks_gate_live() &&
                     std::int64_t(options_.max_ctx) >= kernels::attn::ks_min_ctx() &&
                     state_.kv_seal_b == 0;  // S3c: the key-split arms are not seal-aware; seal pins KS = 1
  for (const auto& [m, history] : history_) {
    try {
      capture(m, history, 0);
    } catch (const std::exception& e) {
      if (!ep_) throw;  // one device has no eager fallback for a missing graph
      std::fprintf(stderr, "oblinfer: width %d: decode capture failed (%s): stepping eagerly\n", m, e.what());
      graphs_[m][0] = nullptr;
      continue;  // no shipped graph: the eager step already carries the live gate
    }
    int ceil_ks = 0;
    const int ks = gated ? deep_ks(m, &ceil_ks) : 0;
    if (ks <= 1) continue;  // the ceiling clamps the arm away at this width (a 36-SM pair: every M >= 2)
    try {
      capture(m, history, ks);
      deep_ks_[m] = ks;
      deep_ceil_[m] = ceil_ks;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "oblinfer: width %d: key-split capture failed (%s): the depth gate stays off there\n",
                   m, e.what());
      graphs_[m][1] = nullptr;
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// The key-split arm a long-context step graph would bake for width m, or 1 when the gate has nothing to
// offer there: ks_auto at the deepest this profile runs, over both devices' KV-head slices (a mixed pair's
// second card can be a different model, and the split gives each card its own head count). `ceiling`,
// when given, receives the MIN single-wave ceiling over the cards — the value the arm was clamped by;
// the graph-arm log line prints that, not device 0's alone (review of 504002e).
int Runtime::deep_ks(int m, int* ceiling) const {
  const bool f8 = state_.kv_fp8;
  const std::int64_t deep = std::int64_t(options_.max_ctx);
  int ks = kernels::attn::ks_auto(m, f8, state_.kv_heads, deep);
  int ceil = kernels::attn::ks_ceiling(m, f8, state_.kv_heads);
  if (ks > 1 && state_.kv_heads_hi > 0 && second_device_) {
    second_device_->bind_to_current_thread();
    ks = std::min(ks, kernels::attn::ks_auto(m, f8, state_.kv_heads_hi, deep));
    ceil = std::min(ceil, kernels::attn::ks_ceiling(m, f8, state_.kv_heads_hi));
    CUDA_CHECK(cudaSetDevice(device_));  // the ceiling is a per-device query; ask it on each card
  }
  if (ceiling) *ceiling = ceil;
  return ks;
}

int Runtime::graph_arm(int m) const {
  if (depth_ < kernels::attn::ks_min_ctx()) return 0;
  auto it = graphs_.find(m);
  return it != graphs_.end() && it->second[1] != nullptr ? 1 : 0;
}

int Runtime::graph_ks(int m, int arm) const {
  auto d = deep_ks_.find(m);
  return arm ? (d == deep_ks_.end() ? 0 : d->second) : 1;
}

bool Runtime::deep_switch() const {
  for (int m : verify_widths_)
    if (deep_ks_.count(m)) return true;
  return false;
}

Runtime::~Runtime() {
  if (stream_) cudaStreamSynchronize(stream_);
  for (auto& [m, exec] : graphs_)
    for (cudaGraphExec_t g : exec)
      if (g) cudaGraphExecDestroy(g);
  graphs_.clear();
  decoder_.reset();
  for (cudaEvent_t e : chain_done_)
    if (e) cudaEventDestroy(e);
  if (capture_stream_) cudaStreamDestroy(capture_stream_);
  if (stream_) cudaStreamDestroy(stream_);
  if (second_device_) {
    second_device_->bind_to_current_thread();
    (void)cudaDeviceSynchronize();  // the device-1 expert shards are quiet before their storage is freed
    weights_.storage_hi.release();
    second_device_.reset();  // destroys its streams on its own device
    cudaSetDevice(device_);  // the member frees after this body are ours
  }
}

bool Runtime::has_width(int m) const { return buffers_.count(m) != 0; }

std::span<const int> Runtime::verify_widths() const { return verify_widths_; }

Buffers& Runtime::buffers(int m) {
  auto it = buffers_.find(m);
  if (it == buffers_.end()) throw std::invalid_argument("no decode buffers for width " + std::to_string(m));
  return it->second;
}

StatePtrs Runtime::state_ptrs() const {
  StatePtrs p;
  p.conv[0] = ptr<float>(state_.conv_k);
  p.conv[1] = ptr<float>(state_.conv_v);
  p.conv[2] = ptr<float>(state_.conv_attn);
  p.conv[3] = ptr<float>(state_.conv_mlp);
  p.k_ring = ptr<__nv_bfloat16>(state_.k_ring);
  p.v_ring = ptr<__nv_bfloat16>(state_.v_ring);
  p.ring_pos = ptr<std::int64_t>(state_.ring_pos);
  return p;
}

void Runtime::capture(int m, bool history, int ks) {
  // warm up so the pointer tables and kernel attributes are set outside capture; the scratch writes to the
  // conv states and ring positions are undone afterwards (the cache rows it wrote are never valid)
  const Snapshot saved = snapshot();
  bool pending = true;  // the warm-up and capture wrote the state: undo it, also when capture throws
  struct RestoreOnThrow {
    Runtime& rt;
    const Snapshot& snap;
    bool& pending;
    ~RestoreOnThrow() {
      if (pending) rt.restore(snap);
    }
  } undo{*this, saved, pending};
  Buffers& b = buffers(m);
  // the depth the step is captured for: the deep arm names the deepest this profile runs (its launches
  // force the arm, the value only documents the decision), the shipped one the current host depth
  const std::int64_t depth = ks > 1 ? std::int64_t(options_.max_ctx) : depth_;
  for (int i = 0; i < 2; ++i) decoder_->decode(b, pos(), history, stream_, Decoder::Capture::kNone, depth, ks);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  if (ep_) {
    // The second device's half of every split visit, one graph per visit on that device: captured with the
    // device bound outside the capture (the decoder does that) and with no event inside it, because the
    // step graph's child node edges are the hop's fork and join. This pass runs the step here as well; its
    // writes are part of the state the warm-up already invalidated. The expert hop children are
    // arm-independent (no attention in them) and are recaptured identically here; the KV-head split
    // children hold this arm's attn launches, so they are kept per arm (Decoder::kv_key).
    decoder_->decode(b, pos(), history, stream_, Decoder::Capture::kHopChildren, depth, ks);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
  }
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
  try {
    if (ks <= 1) {
      // Where the graph-capture caveat bites: the stream is capturing, so the depth gate must not decide
      // this step's arm (a capture-time depth means nothing; the positions are patched at replay). Ask the
      // rule at the deepest depth this profile serves to get that on the record — the answer is KS = 1
      // (`captured->ks1` in the probe log), and the arm this graph would have wanted lives in the arm-1
      // graph captured next (Runtime::capture(m, history, deep_ks(m))).
      (void)kernels::attn::ks_auto(m, state_.kv_fp8, state_.kv_heads, std::int64_t(options_.max_ctx), stream_);
    }
    decoder_->decode(b, pos(), history, stream_, ep_ ? Decoder::Capture::kStep : Decoder::Capture::kNone,
                     depth, ks);
  } catch (...) {
    cudaStreamEndCapture(stream_, &graph);
    if (graph) cudaGraphDestroy(graph);
    throw;
  }
  CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
  cudaGraphExec_t exec = nullptr;
  const cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
  cudaGraphDestroy(graph);
  CUDA_CHECK(err);
  CUDA_CHECK(cudaGraphUpload(exec, stream_));
  graphs_[m][ks > 1 ? 1 : 0] = exec;
  pending = false;
  restore(saved);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Runtime::set_inputs(std::span<const std::int32_t> tokens, int position) {
  const int m = int(tokens.size());
  buffers(m);  // the width must exist
  // the host's depth counter: rows the full-attention caches hold once this call's rows land. The only
  // reader is the key-split gate, a perf threshold — never a correctness one (see depth()).
  depth_ = std::int64_t(position) + m;
  set_step_inputs(tokens.data(), m, position, this->tokens(), pos(), stream_);
}

const float* Runtime::run_step(int m) {
  // the arm the depth gate asks for at this depth, when this width has one (capture): a replayed graph
  // cannot re-decide, so the choice lives here, on a host int compare (no device read, no sync)
  const int arm = graph_arm(m);
  auto it = graphs_.find(m);
  const cudaGraphExec_t exec = it == graphs_.end() ? nullptr : it->second[arm];
  if (!exec) {
    // a two-device step whose capture failed steps eagerly (init kept no graph for it); without a second
    // device a missing width is an error as before
    if (!ep_) throw std::invalid_argument("no decode graph for width " + std::to_string(m));
    return run_step_eager(m);
  }
  if (arm) {
    auto ce = deep_ceil_.find(m);
    kernels::attn::ks_log_graph_arm(m, state_.kv_fp8, state_.kv_heads, depth_, graph_ks(m, 1),
                                    ce == deep_ceil_.end() ? 0 : ce->second);
  }
  CUDA_CHECK(cudaGraphLaunch(exec, stream_));
  return static_cast<const float*>(buffers(m).logits.data);
}

const float* Runtime::run_step_eager(int m) {
  Buffers& b = buffers(m);
  // the eager step asks the kernel layer per launch, so the depth gate is live on this path by itself
  decoder_->decode(b, pos(), history_.at(m), stream_, Decoder::Capture::kNone, depth_, 0);
  return static_cast<const float*>(b.logits.data);
}

const float* Runtime::decode_logits(std::int32_t token, int position) {
  const std::int32_t t[1] = {token};
  set_inputs(t, position);
  return run_step(1);
}

void Runtime::chain_advance(const std::int32_t* sampled, int position) {
  // the width-1 step at `position` is the next one replayed: its depth is position + 1 rows
  depth_ = std::int64_t(position) + 1;
  const int k = position & 1;
  model::chain_advance(sampled, tokens(), pos(), position, static_cast<std::int32_t*>(chain_host_.device_ptr()) + k,
                       state_ptrs(), undo_[k], stream_);
  CUDA_CHECK(cudaEventRecord(chain_done_[k], stream_));
}

std::int32_t Runtime::chain_token(int position) {
  const int k = position & 1;
  CUDA_CHECK(cudaEventSynchronize(chain_done_[k]));
  return static_cast<const volatile std::int32_t*>(chain_host_.data())[k];
}

void Runtime::chain_undo(int position) { model::chain_undo(state_ptrs(), undo_[position & 1], position, stream_); }
void Runtime::set_loopcd_answer(bool in_answer) {
  const std::int32_t v = in_answer ? 1 : 0;
  CUDA_CHECK(cudaMemcpyAsync(loopcd_answer_.p, &v, sizeof(v), cudaMemcpyHostToDevice, stream_));
}

Runtime::Snapshot Runtime::snapshot() {
  Snapshot s;
  for (const Tensor* t : {&state_.ring_pos, &state_.conv_k, &state_.conv_v, &state_.conv_attn, &state_.conv_mlp})
    s.tensors.push_back(device_copy(*t, stream_));
  if (state_.has_ref_coda) {
    for (const Tensor* t :
         {&state_.ref_ring_pos, &state_.ref_conv_k, &state_.ref_conv_v, &state_.ref_conv_attn, &state_.ref_conv_mlp})
      s.tensors.push_back(device_copy(*t, stream_));
  }
  return s;
}

void Runtime::restore(const Snapshot& snap) {
  const Tensor* ts[5] = {&state_.ring_pos, &state_.conv_k, &state_.conv_v, &state_.conv_attn, &state_.conv_mlp};
  for (int i = 0; i < 5; ++i)
    CUDA_CHECK(cudaMemcpyAsync(ts[i]->data, snap.tensors[i].p, ts[i]->bytes(), cudaMemcpyDeviceToDevice, stream_));
  if (state_.has_ref_coda) {
    const Tensor* rts[5] = {&state_.ref_ring_pos, &state_.ref_conv_k, &state_.ref_conv_v, &state_.ref_conv_attn,
                            &state_.ref_conv_mlp};
    for (int i = 0; i < 5; ++i)
      CUDA_CHECK(
          cudaMemcpyAsync(rts[i]->data, snap.tensors[5 + i].p, rts[i]->bytes(), cudaMemcpyDeviceToDevice, stream_));
  }
}
namespace {
// the state tensors a prompt checkpoint holds, in checkpoint order
std::array<const Tensor*, 7> checkpoint_tensors(const State& st) {
  return {&st.k_ring, &st.v_ring, &st.ring_pos, &st.conv_k, &st.conv_v, &st.conv_attn, &st.conv_mlp};
}
// SealKV (S3d): a checkpoint also carries the true-frame regions + counters, both devices. The
// sealed blocks need nothing: a block sealed at frontier P has rows ending <= P - kDelta (never
// rewritten by a prefill from P), and blocks at or above sealed_blocks_at(P) are read from the
// ring by the boundary formula - stale bytes there are ignored until they are re-packed.
std::vector<const Tensor*> seal_checkpoint_tensors(const State& st) {
  if (st.kv_seal_b == 0) return {};
  std::vector<const Tensor*> t = {&st.seal_sink_k, &st.seal_sink_v, &st.seal_ring_k, &st.seal_ring_v, &st.seal_ctr};
  // the shard's regions only when there IS a shard: a default Tensor is not empty (numel 1,
  // bytes 2, data null) - listing it unconditionally would stage from nullptr with no second device
  if (st.kv_heads_hi != 0)
    for (const Tensor* h : {&st.seal_sink_k_hi, &st.seal_sink_v_hi, &st.seal_ring_k_hi, &st.seal_ring_v_hi,
                            &st.seal_ctr_hi})
      t.push_back(h);
  return t;
}
}  // namespace

std::size_t Runtime::checkpoint_bytes() const {
  std::size_t n = 0;
  for (const Tensor* t : checkpoint_tensors(state_)) n += carved(t->bytes());
  for (const Tensor* t : seal_checkpoint_tensors(state_)) n += carved(t->bytes());
  return n;
}

void Runtime::save_checkpoint(void* dst) {
  char* p = static_cast<char*>(dst);
  for (const Tensor* t : checkpoint_tensors(state_)) {
    CUDA_CHECK(cudaMemcpyAsync(p, t->data, t->bytes(), cudaMemcpyDefault, stream_));
    p += carved(t->bytes());
  }
  const auto seal = seal_checkpoint_tensors(state_);
  for (std::size_t i = 0; i < seal.size(); ++i) {
    const Tensor* t = seal[i];
    const std::size_t bytes = t->bytes();
    if (i < 5) {  // device 0
      if (bytes) CUDA_CHECK(cudaMemcpyAsync(p, t->data, bytes, cudaMemcpyDeviceToDevice, stream_));
      p += carved(bytes);
      continue;
    }
    if (!full_rows_host_.data()) full_rows_host_ = MappedHostBuffer(4u << 20);
    char* chunk = static_cast<char*>(full_rows_host_.data());
    second_device_->bind_to_current_thread();
    CUDA_CHECK(cudaStreamSynchronize(second_device_->stream));
    for (std::size_t o = 0; o < bytes; o += full_rows_host_.size()) {
      const std::size_t c = std::min(full_rows_host_.size(), bytes - o);
      CUDA_CHECK(cudaMemcpy(chunk, static_cast<char*>(t->data) + o, c, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaSetDevice(device_));
      CUDA_CHECK(cudaMemcpy(p + o, chunk, c, cudaMemcpyHostToDevice));
      second_device_->bind_to_current_thread();
    }
    CUDA_CHECK(cudaSetDevice(device_));
    p += carved(bytes);
  }
}

void Runtime::restore_checkpoint(const void* src) {
  const char* p = static_cast<const char*>(src);
  for (const Tensor* t : checkpoint_tensors(state_)) {
    CUDA_CHECK(cudaMemcpyAsync(t->data, p, t->bytes(), cudaMemcpyDefault, stream_));
    p += carved(t->bytes());
  }
  const auto seal = seal_checkpoint_tensors(state_);
  for (std::size_t i = 0; i < seal.size(); ++i) {
    const Tensor* t = seal[i];
    const std::size_t bytes = t->bytes();
    if (i < 5) {
      if (bytes) CUDA_CHECK(cudaMemcpyAsync(t->data, p, bytes, cudaMemcpyDeviceToDevice, stream_));
      p += carved(bytes);
      continue;
    }
    p += carved(bytes);
    if (!bytes) continue;
    const char* s = p - carved(bytes);
    if (!full_rows_host_.data()) full_rows_host_ = MappedHostBuffer(4u << 20);
    char* chunk = static_cast<char*>(full_rows_host_.data());
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (std::size_t o = 0; o < bytes; o += full_rows_host_.size()) {
      const std::size_t c = std::min(full_rows_host_.size(), bytes - o);
      CUDA_CHECK(cudaMemcpy(chunk, s + o, c, cudaMemcpyDefault));  // parked rows live on device 0
      second_device_->bind_to_current_thread();
      CUDA_CHECK(cudaMemcpy(static_cast<char*>(t->data) + o, chunk, c, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaSetDevice(device_));
    }
  }
}

std::size_t Runtime::full_rows_bytes(int n) const {
  if (n < 0 || n > options_.max_ctx)
    throw std::invalid_argument("full_rows_bytes: n = " + std::to_string(n) + " outside [0, max_ctx = " +
                                std::to_string(options_.max_ctx) + "]");
  if (state_.kv_seal_b != 0) {  // SealKV (S3d): sink + ring (full, position-gated) + sealed prefix
    namespace sl = arch::inkling::kernels::seal;
    const int nb = sl::sealed_blocks_at(n);
    // per-block-plane bytes: seal_k.bytes()/nblk ALREADY spans the visits - do not re-multiply
    const std::size_t blk = std::size_t(nb) * (std::size_t(state_.seal_k.bytes()) / std::size_t(state_.seal_nblk) +
                                               std::size_t(state_.seal_v.bytes()) / std::size_t(state_.seal_nblk) +
                                               std::size_t(state_.seal_aux.bytes()) / std::size_t(state_.seal_nblk));
    const std::size_t blk_hi =
        state_.kv_heads_hi
            ? std::size_t(nb) * (std::size_t(state_.seal_k_hi.bytes()) / std::size_t(state_.seal_nblk) +
                                 std::size_t(state_.seal_v_hi.bytes()) / std::size_t(state_.seal_nblk) +
                                 std::size_t(state_.seal_aux_hi.bytes()) / std::size_t(state_.seal_nblk))
            : 0;
    return std::size_t(state_.seal_sink_k.bytes()) + state_.seal_sink_v.bytes() + state_.seal_ring_k.bytes() +
           state_.seal_ring_v.bytes() + blk + state_.seal_sink_k_hi.bytes() + state_.seal_sink_v_hi.bytes() +
           state_.seal_ring_k_hi.bytes() + state_.seal_ring_v_hi.bytes() + blk_hi;
  }
  const std::size_t row = (state_.k_full.bytes() + state_.k_full_hi.bytes()) / NUM_FULL_VISITS /
                          std::size_t(options_.max_ctx);
  return 2 * std::size_t(NUM_FULL_VISITS) * row * std::size_t(n);
}

// one 2D copy per visit and cache: n positions, pitch max_ctx positions in the cache, packed in the parked
// copy (k visits, then v visits, every head in head order: this device's heads first, then the second
// device's shard)
void Runtime::save_full_rows(void* dst, int n) {
  if (state_.kv_seal_b != 0) {  // SealKV park (S3d): [sink k|v][ring k|v][blk k|v|aux][hi same order]
    namespace sl = arch::inkling::kernels::seal;
    if (n == 0) return;
    const int nb = sl::sealed_blocks_at(n);
    char* p = static_cast<char*>(dst);
    auto cont = [&](const Tensor& t) {
      if (t.bytes()) CUDA_CHECK(cudaMemcpyAsync(p, t.data, t.bytes(), cudaMemcpyDeviceToDevice, stream_));
      p += t.bytes();
    };
    cont(state_.seal_sink_k);
    cont(state_.seal_sink_v);
    cont(state_.seal_ring_k);
    cont(state_.seal_ring_v);
    auto blocks = [&](const Tensor& t, std::size_t vstride, std::size_t w) {
      for (int f = 0; f < NUM_FULL_VISITS; ++f) {
        CUDA_CHECK(cudaMemcpyAsync(p, static_cast<char*>(t.data) + std::size_t(f) * vstride, w,
                                   cudaMemcpyDeviceToDevice, stream_));
        p += w;
      }
    };
    blocks(state_.seal_k, state_.seal_visit(), std::size_t(nb) * state_.kv_heads * state_.seal_kbytes);
    blocks(state_.seal_v, state_.seal_visit(), std::size_t(nb) * state_.kv_heads * state_.seal_vbytes);
    blocks(state_.seal_aux, state_.seal_aux_visit(), std::size_t(nb) * state_.kv_heads * state_.seal_auxbytes);
    if (state_.kv_heads_hi == 0) return;
    // the shard: staged through pinned host memory (no peer access), chunked (L-20261203-02 discipline)
    if (!full_rows_host_.data()) full_rows_host_ = MappedHostBuffer(4u << 20);
    char* chunk = static_cast<char*>(full_rows_host_.data());
    const std::size_t cap = full_rows_host_.size();
    second_device_->bind_to_current_thread();
    CUDA_CHECK(cudaStreamSynchronize(second_device_->stream));
    auto stage = [&](const Tensor& t, std::size_t vstride, std::size_t w) {
      for (int f = 0; f < NUM_FULL_VISITS; ++f) {
        const char* src = static_cast<const char*>(t.data) + std::size_t(f) * vstride;
        for (std::size_t o = 0; o < w; o += cap) {
          const std::size_t c = std::min(cap, w - o);
          CUDA_CHECK(cudaMemcpy(chunk, src + o, c, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaSetDevice(device_));
          CUDA_CHECK(cudaMemcpy(p + o, chunk, c, cudaMemcpyHostToDevice));
          second_device_->bind_to_current_thread();
        }
        p += w;
      }
    };
    stage(state_.seal_sink_k_hi, state_.seal_sink_k_hi.bytes() / NUM_FULL_VISITS,
          state_.seal_sink_k_hi.bytes() / NUM_FULL_VISITS);
    stage(state_.seal_sink_v_hi, state_.seal_sink_v_hi.bytes() / NUM_FULL_VISITS,
          state_.seal_sink_v_hi.bytes() / NUM_FULL_VISITS);
    stage(state_.seal_ring_k_hi, state_.seal_ring_k_hi.bytes() / NUM_FULL_VISITS,
          state_.seal_ring_k_hi.bytes() / NUM_FULL_VISITS);
    stage(state_.seal_ring_v_hi, state_.seal_ring_v_hi.bytes() / NUM_FULL_VISITS,
          state_.seal_ring_v_hi.bytes() / NUM_FULL_VISITS);
    stage(state_.seal_k_hi, state_.seal_visit_hi(), std::size_t(nb) * state_.kv_heads_hi * state_.seal_kbytes);
    stage(state_.seal_v_hi, state_.seal_visit_hi(), std::size_t(nb) * state_.kv_heads_hi * state_.seal_vbytes);
    stage(state_.seal_aux_hi, state_.seal_aux_visit_hi(),
          std::size_t(nb) * state_.kv_heads_hi * state_.seal_auxbytes);
    CUDA_CHECK(cudaSetDevice(device_));
    return;
  }
  const std::size_t bytes = full_rows_bytes(n) / 2, width = bytes / NUM_FULL_VISITS;
  if (n == 0) return;
  const std::size_t row_all = width / std::size_t(n);
  const std::size_t row_here = state_.k_full.bytes() / NUM_FULL_VISITS / std::size_t(options_.max_ctx);
  char* p = static_cast<char*>(dst);
  for (int t = 0; t < 2; ++t) {
    const Tensor& cache = t ? state_.v_full : state_.k_full;
    for (int f = 0; f < NUM_FULL_VISITS; ++f) {
      const char* src = static_cast<const char*>(cache.data) + std::size_t(f) * options_.max_ctx * row_here;
      char* d = p + std::size_t(t) * bytes + std::size_t(f) * width;
      CUDA_CHECK(cudaMemcpy2DAsync(d, row_all, src, row_here, row_here, n, cudaMemcpyDefault, stream_));
    }
  }
  if (state_.kv_heads_hi == 0) return;
  // The second device's rows: no peer access, so they are staged through pinned host memory. A checkpoint is
  // not on a token's path, so the host synchronisation this costs is fine.
  const std::size_t row_hi = state_.k_full_hi.bytes() / NUM_FULL_VISITS / std::size_t(options_.max_ctx);
  if (!full_rows_host_.data()) full_rows_host_ = MappedHostBuffer(4u << 20);
  const std::size_t per_chunk = std::max<std::size_t>(1, full_rows_host_.size() / row_hi);
  second_device_->bind_to_current_thread();
  CUDA_CHECK(cudaStreamSynchronize(second_device_->stream));
  char* chunk = static_cast<char*>(full_rows_host_.data());
  for (int t = 0; t < 2; ++t) {
    const Tensor& cache = t ? state_.v_full_hi : state_.k_full_hi;
    for (int f = 0; f < NUM_FULL_VISITS; ++f) {
      const char* src = static_cast<const char*>(cache.data) + std::size_t(f) * options_.max_ctx * row_hi;
      char* d = p + std::size_t(t) * bytes + std::size_t(f) * width + row_here;
      for (int r = 0; r < n; r += int(per_chunk)) {
        const int nr = std::min<int>(n - r, int(per_chunk));
        CUDA_CHECK(cudaMemcpy(chunk, src + std::size_t(r) * row_hi, std::size_t(nr) * row_hi,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(device_));
        CUDA_CHECK(cudaMemcpy2D(d + std::size_t(r) * row_all, row_all, chunk, row_hi, row_hi, nr,
                                cudaMemcpyDefault));
        second_device_->bind_to_current_thread();
      }
    }
  }
  CUDA_CHECK(cudaSetDevice(device_));
}

void Runtime::restore_full_rows(const void* src, int n) {
  if (state_.kv_seal_b != 0) {  // SealKV restore (S3d): the inverse of the park layout, then ctr := nb
    namespace sl = arch::inkling::kernels::seal;
    if (n == 0) return;
    const int nb = sl::sealed_blocks_at(n);
    const char* p = static_cast<const char*>(src);
    auto cont = [&](const Tensor& t) {
      if (t.bytes()) CUDA_CHECK(cudaMemcpyAsync(t.data, p, t.bytes(), cudaMemcpyDeviceToDevice, stream_));
      p += t.bytes();
    };
    cont(state_.seal_sink_k);
    cont(state_.seal_sink_v);
    cont(state_.seal_ring_k);
    cont(state_.seal_ring_v);
    auto blocks = [&](const Tensor& t, std::size_t vstride, std::size_t w) {
      for (int f = 0; f < NUM_FULL_VISITS; ++f) {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(t.data) + std::size_t(f) * vstride, p, w,
                                   cudaMemcpyDeviceToDevice, stream_));
        p += w;
      }
    };
    blocks(state_.seal_k, state_.seal_visit(), std::size_t(nb) * state_.kv_heads * state_.seal_kbytes);
    blocks(state_.seal_v, state_.seal_visit(), std::size_t(nb) * state_.kv_heads * state_.seal_vbytes);
    blocks(state_.seal_aux, state_.seal_aux_visit(), std::size_t(nb) * state_.kv_heads * state_.seal_auxbytes);
    if (state_.kv_heads_hi != 0) {
      if (!full_rows_host_.data()) full_rows_host_ = MappedHostBuffer(4u << 20);
      char* chunk = static_cast<char*>(full_rows_host_.data());
      const std::size_t cap = full_rows_host_.size();
      CUDA_CHECK(cudaStreamSynchronize(stream_));  // the parked rows may still be in flight
      auto stage = [&](const Tensor& t, std::size_t vstride, std::size_t w) {
        for (int f = 0; f < NUM_FULL_VISITS; ++f) {
          char* dst = static_cast<char*>(t.data) + std::size_t(f) * vstride;
          for (std::size_t o = 0; o < w; o += cap) {
            const std::size_t c = std::min(cap, w - o);
            CUDA_CHECK(cudaMemcpy2D(chunk, cap, p + o, cap, c, 1, cudaMemcpyDefault));
            second_device_->bind_to_current_thread();
            CUDA_CHECK(cudaMemcpy(dst + o, chunk, c, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaSetDevice(device_));
          }
          p += w;
        }
      };
      const auto hi_plane = [&](const Tensor& t) { return t.bytes() / NUM_FULL_VISITS; };
      stage(state_.seal_sink_k_hi, hi_plane(state_.seal_sink_k_hi), hi_plane(state_.seal_sink_k_hi));
      stage(state_.seal_sink_v_hi, hi_plane(state_.seal_sink_v_hi), hi_plane(state_.seal_sink_v_hi));
      stage(state_.seal_ring_k_hi, hi_plane(state_.seal_ring_k_hi), hi_plane(state_.seal_ring_k_hi));
      stage(state_.seal_ring_v_hi, hi_plane(state_.seal_ring_v_hi), hi_plane(state_.seal_ring_v_hi));
      stage(state_.seal_k_hi, state_.seal_visit_hi(), std::size_t(nb) * state_.kv_heads_hi * state_.seal_kbytes);
      stage(state_.seal_v_hi, state_.seal_visit_hi(), std::size_t(nb) * state_.kv_heads_hi * state_.seal_vbytes);
      stage(state_.seal_aux_hi, state_.seal_aux_visit_hi(),
            std::size_t(nb) * state_.kv_heads_hi * state_.seal_auxbytes);
    }
    // ctr := sealed_blocks_at(n): the sync copies below drain the restore stream, so the counters
    // land after the bytes they count (park/restore is host-paced, never on a token's path)
    const std::vector<int32_t> ctr(state_.kv_heads * 2, nb);
    CUDA_CHECK(cudaMemcpy(state_.seal_ctr.data, ctr.data(), ctr.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (state_.kv_heads_hi != 0) {
      const std::vector<int32_t> ctr_hi(state_.kv_heads_hi * 2, nb);
      second_device_->bind_to_current_thread();
      CUDA_CHECK(cudaMemcpy(state_.seal_ctr_hi.data, ctr_hi.data(), ctr_hi.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaSetDevice(device_));
    }
    return;
  }
  const std::size_t bytes = full_rows_bytes(n) / 2, width = bytes / NUM_FULL_VISITS;
  if (n == 0) return;
  const std::size_t row_all = width / std::size_t(n);
  const std::size_t row_here = state_.k_full.bytes() / NUM_FULL_VISITS / std::size_t(options_.max_ctx);
  const char* p = static_cast<const char*>(src);
  for (int t = 0; t < 2; ++t) {
    Tensor& cache = t ? state_.v_full : state_.k_full;
    for (int f = 0; f < NUM_FULL_VISITS; ++f) {
      char* d = static_cast<char*>(cache.data) + std::size_t(f) * options_.max_ctx * row_here;
      const char* s = p + std::size_t(t) * bytes + std::size_t(f) * width;
      CUDA_CHECK(cudaMemcpy2DAsync(d, row_here, s, row_all, row_here, n, cudaMemcpyDefault, stream_));
    }
  }
  if (state_.kv_heads_hi == 0) return;
  const std::size_t row_hi = state_.k_full_hi.bytes() / NUM_FULL_VISITS / std::size_t(options_.max_ctx);
  if (!full_rows_host_.data()) full_rows_host_ = MappedHostBuffer(4u << 20);
  const std::size_t per_chunk = std::max<std::size_t>(1, full_rows_host_.size() / row_hi);
  char* chunk = static_cast<char*>(full_rows_host_.data());
  CUDA_CHECK(cudaStreamSynchronize(stream_));  // the parked rows may still be in flight on this stream
  for (int t = 0; t < 2; ++t) {
    const Tensor& cache = t ? state_.v_full_hi : state_.k_full_hi;
    for (int f = 0; f < NUM_FULL_VISITS; ++f) {
      char* d = static_cast<char*>(cache.data) + std::size_t(f) * options_.max_ctx * row_hi;
      const char* s = p + std::size_t(t) * bytes + std::size_t(f) * width + row_here;
      for (int r = 0; r < n; r += int(per_chunk)) {
        const int nr = std::min<int>(n - r, int(per_chunk));
        CUDA_CHECK(cudaMemcpy2D(chunk, row_hi, s + std::size_t(r) * row_all, row_all, row_hi, nr,
                                cudaMemcpyDefault));
        second_device_->bind_to_current_thread();
        CUDA_CHECK(cudaMemcpy(d + std::size_t(r) * row_hi, chunk, std::size_t(nr) * row_hi,
                              cudaMemcpyDefault));
        CUDA_CHECK(cudaSetDevice(device_));
      }
    }
  }
}

void Runtime::save_verify(int P, int m) {
  if (verify_widths_.empty()) throw std::logic_error("save_verify needs the speculative widths (options.spec)");
  verify_save(state_ptrs(), backup_, nullptr, P, m, stream_);
}

void Runtime::rollback(int P, int commit, int m) {
  if (commit == m) return;
  if (commit < 1 || commit > m) throw std::invalid_argument("rollback: commit out of range");
  const Buffers& b = buffers(m);
  const float* hist[4] = {ptr<float>(b.hist_k), ptr<float>(b.hist_v), ptr<float>(b.hist_attn), ptr<float>(b.hist_mlp)};
  verify_rollback(state_ptrs(), backup_, hist, nullptr, P, nullptr, commit, m, stream_);
}

void Runtime::record_step(int m, cudaStream_t stream, int arm) {
  auto it = graphs_.find(m);
  if (it == graphs_.end() || !it->second[0])
    throw std::invalid_argument("record_step: no decode graph for width " + std::to_string(m));
  // arm 1 records the key-split step (the arm captured for this width, if any): a switch graph bakes the
  // arm of every branch, so SpecLoop captures one switch graph per arm and launches by depth
  const int ks = arm ? graph_ks(m, 1) : 0;
  decoder_->decode(buffers(m), pos(), history_.at(m), stream, Decoder::Capture::kNone,
                   ks > 1 ? std::int64_t(options_.max_ctx) : depth_, ks);
}

void Runtime::record_save_verify(int m, cudaStream_t stream) {
  if (verify_widths_.empty()) throw std::logic_error("record_save_verify needs the speculative widths (options.spec)");
  verify_save(state_ptrs(), backup_, pos(), 0, m, stream);
}

void Runtime::record_rollback(int m, const std::int32_t* accepted, cudaStream_t stream) {
  if (!history_.count(m) || !history_.at(m)) throw std::invalid_argument("record_rollback: width without history");
  const Buffers& b = buffers(m);
  const float* hist[4] = {ptr<float>(b.hist_k), ptr<float>(b.hist_v), ptr<float>(b.hist_attn), ptr<float>(b.hist_mlp)};
  verify_rollback(state_ptrs(), backup_, hist, pos(), 0, accepted, 0, m, stream);
}

GraphExec Runtime::capture_switch(const std::function<void(cudaStream_t, cudaGraphConditionalHandle)>& head,
                                  const std::function<void(cudaStream_t, int)>& branch) {
  if (verify_widths_.empty()) throw std::logic_error("capture_switch needs the speculative widths (options.spec)");
  const cudaStream_t s = capture_stream_;
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaGraphCreate(&graph, 0));
  struct Owned {
    cudaGraph_t g;
    ~Owned() { cudaGraphDestroy(g); }
  } owned{graph};
  // run `body` captured into `g` (an exception ends the capture first)
  auto captured = [&](cudaGraph_t g, const std::function<void()>& body) {
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(s, g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    try {
      body();
    } catch (...) {
      cudaGraph_t out = nullptr;
      cudaStreamEndCapture(s, &out);
      throw;
    }
    cudaGraph_t out = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(s, &out));
  };

  cudaGraphConditionalHandle handle;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, graph, 0, 0));
  cudaGraph_t* bodies = nullptr;
  captured(graph, [&] {
    head(s, handle);
    cudaStreamCaptureStatus status;
    cudaGraph_t g = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    std::size_t n = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(s, &status, nullptr, &g, &deps, &edges, &n));
    cudaGraphNodeParams p{};
    p.type = cudaGraphNodeTypeConditional;
    p.conditional.handle = handle;
    p.conditional.type = cudaGraphCondTypeSwitch;
    p.conditional.size = unsigned(verify_widths_.size());
    cudaGraphNode_t node = nullptr;
    CUDA_CHECK(cudaGraphAddNode(&node, g, deps, edges, n, &p));
    bodies = p.conditional.phGraph_out;
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(s, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
  });
  for (std::size_t i = 0; i < verify_widths_.size(); ++i)
    captured(bodies[i], [&] { branch(s, verify_widths_[i]); });

  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  GraphExec result(exec);
  CUDA_CHECK(cudaGraphUpload(exec, stream_));
  return result;
}

}  // namespace oblinfer::model
