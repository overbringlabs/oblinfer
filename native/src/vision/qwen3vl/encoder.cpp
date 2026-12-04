// The shared Qwen3.5 vision tower: weight loading (safetensors, 333 BF16 tensors) and the encode
// pipeline (see encoder.h and kernels.h for the verified mathematical contracts).
#include "vision/qwen3vl/encoder.h"

#include "core/device.h"
#include "core/safetensors.h"
#include "vision/qwen3vl/gemm.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace oblinfer::vision::qwen3vl {

namespace {

namespace vk = qwen3vl;

constexpr int H = vk::HIDDEN;

int round_up(int v, int to) { return (v + to - 1) / to * to; }

// Binds `device` for the lifetime of the object, restoring the previous one. Every cudaMalloc /
// cudaFree, handle creation and kernel launch of the tower runs strictly inside one of these.
class BindDevice {
 public:
  explicit BindDevice(int device) {
    CUDA_CHECK(cudaGetDevice(&saved_));
    if (device >= 0 && device != saved_) CUDA_CHECK(cudaSetDevice(device));
  }
  ~BindDevice() {
    int now = 0;
    if (cudaGetDevice(&now) == cudaSuccess && now != saved_) cudaSetDevice(saved_);
  }
  BindDevice(const BindDevice&) = delete;
  BindDevice& operator=(const BindDevice&) = delete;

 private:
  int saved_ = 0;
};

// Loads tensors of the checkpoint into device memory owned by `storage`: matrices as the BF16 they
// are stored in, straight from the file; vectors widened to FP32 on the host (exact).
// In host mode (kHostRam residency) the same tensors are written into one pinned block instead:
// pass 1 (kCount) walks the identical list and only sums the sizes, pass 2 (kHost) fills the block.
// No device memory is touched at all — the boot must not fragment the pool the decode graphs need.
class Loader {
 public:
  enum class Mode { kDevice, kCount, kHost };

  Loader(const SafetensorsModel& m, std::vector<DeviceBuffer>& storage, std::size_t& bytes,
         Mode mode = Mode::kDevice, std::byte* host_base = nullptr)
      : m_(m), storage_(storage), bytes_(bytes), mode_(mode), host_base_(host_base) {}

  void* alloc(std::size_t bytes) {
    if (mode_ == Mode::kDevice) {
      storage_.emplace_back(bytes);
      bytes_ += bytes;
      return storage_.back().p;
    }
    void* p = mode_ == Mode::kHost ? host_base_ + cursor_ : nullptr;
    cursor_ += (bytes + 255) / 256 * 256;  // 256: what cudaMalloc guarantees, kept for the arena copy
    if (mode_ != Mode::kDevice) bytes_ = cursor_;
    return p;
  }

  std::vector<float> host(const std::string& name, std::int64_t numel) const {
    const SafetensorsRef ref = m_.at(name);
    if (ref->dtype != "BF16" || ref->numel() != numel) {
      throw std::runtime_error("qwen3vl weights: " + name + " is not BF16 with " + std::to_string(numel) +
                               " values");
    }
    const std::vector<std::byte> raw = m_.read(name);
    std::vector<float> out(static_cast<std::size_t>(numel));
    for (std::size_t i = 0; i < out.size(); ++i) {
      std::uint16_t b;
      std::memcpy(&b, raw.data() + 2 * i, 2);
      const std::uint32_t w = std::uint32_t(b) << 16;
      std::memcpy(&out[i], &w, 4);
    }
    return out;
  }

  const float* upload(const std::vector<float>& values) {
    void* d = alloc(values.size() * 4);
    if (mode_ == Mode::kCount) return nullptr;
    if (mode_ == Mode::kHost) {
      std::memcpy(d, values.data(), values.size() * 4);  // widened FP32 straight into the pinned block
      return static_cast<const float*>(d);
    }
    CUDA_CHECK(cudaMemcpy(d, values.data(), values.size() * 4, cudaMemcpyHostToDevice));
    return static_cast<const float*>(d);
  }

  const float* f32(const std::string& name, std::int64_t numel) { return upload(host(name, numel)); }

  // Queues the BF16 matrix `name` ([rows, cols]) for upload to dst.
  void queue(const std::string& name, std::int64_t rows, std::int64_t cols, void* dst) {
    const SafetensorsRef ref = m_.at(name);
    if (ref->dtype != "BF16" || ref->shape != std::vector<std::int64_t>{rows, cols}) {
      throw std::runtime_error("qwen3vl weights: " + name + " is not BF16 [" + std::to_string(rows) + ", " +
                               std::to_string(cols) + "]");
    }
    place(ref, dst);
  }

  // Same, accepting any rank whose product is rows * cols (the Conv3d kernel [1152, 3, 2, 16, 16]).
  void queue_flat(const std::string& name, std::int64_t rows, std::int64_t cols, void* dst) {
    const SafetensorsRef ref = m_.at(name);
    std::int64_t numel = 1;
    for (std::int64_t d : ref->shape) numel *= d;
    if (ref->dtype != "BF16" || numel != rows * cols) {
      throw std::runtime_error("qwen3vl weights: " + name + " is not BF16 with " + std::to_string(rows) + " x " +
                               std::to_string(cols) + " values");
    }
    place(ref, dst);
  }

  const __nv_bfloat16* matrix(const std::string& name, std::int64_t rows, std::int64_t cols) {
    void* d = alloc(std::size_t(rows) * cols * 2);
    queue(name, rows, cols, d);
    return static_cast<const __nv_bfloat16*>(d);
  }

  void flush(cudaStream_t stream) {
    if (mode_ == Mode::kDevice) {
      DeviceUploader uploader(UploadOptions{std::size_t(16) << 20, 4, 4});
      uploader.upload(pending_, stream);
    }
    pending_.clear();
  }

 private:
  // Routes one BF16 tensor: device -> queued upload, host -> memcpy into the block, count -> nothing.
  void place(const SafetensorsRef& ref, void* dst) {
    if (mode_ == Mode::kCount) return;
    if (mode_ == Mode::kHost) {
      const std::vector<std::byte> raw = m_.read(ref->name);
      std::memcpy(dst, raw.data(), raw.size());
      return;
    }
    pending_.push_back(upload_request(ref, dst));
  }

  const SafetensorsModel& m_;
  std::vector<DeviceBuffer>& storage_;
  std::size_t& bytes_;
  Mode mode_;
  std::byte* host_base_ = nullptr;
  std::size_t cursor_ = 0;
  std::vector<UploadRequest> pending_;
};

}  // namespace

namespace {

// The single walk of the tower's tensor list; the Loader's sink decides where the bytes go (device
// buffers, a pinned host block, or nothing at all in the sizing pass). out_hidden is read in every
// mode; the count pass's table is discarded.
void fill_vision_weights(const SafetensorsModel& m, Loader& ld, Qwen3VlVisionWeights& w) {
  w.out_hidden = int(m.at("model.visual.merger.linear_fc2.weight")->shape[0]);
  w.patch_w = nullptr;  // loaded below via queue_flat (rank-5 tensor)
  {
    void* d = ld.alloc(std::size_t(HIDDEN) * PATCH_DIM * 2);
    ld.queue_flat("model.visual.patch_embed.proj.weight", HIDDEN, PATCH_DIM, d);
    w.patch_w = static_cast<const __nv_bfloat16*>(d);
  }
  w.patch_b = ld.f32("model.visual.patch_embed.proj.bias", HIDDEN);
  w.pos = ld.matrix("model.visual.pos_embed.weight", POS_GRID * POS_GRID, HIDDEN);
  for (int i = 0; i < LAYERS; ++i) {
    const std::string p = "model.visual.blocks." + std::to_string(i) + ".";
    Qwen3VlVisionLayer& l = w.layers[std::size_t(i)];
    l.ln1_w = ld.f32(p + "norm1.weight", HIDDEN), l.ln1_b = ld.f32(p + "norm1.bias", HIDDEN);
    l.ln2_w = ld.f32(p + "norm2.weight", HIDDEN), l.ln2_b = ld.f32(p + "norm2.bias", HIDDEN);
    l.wqkv = ld.matrix(p + "attn.qkv.weight", 3 * HIDDEN, HIDDEN);
    l.bqkv = ld.f32(p + "attn.qkv.bias", 3 * HIDDEN);
    l.wo = ld.matrix(p + "attn.proj.weight", HIDDEN, HIDDEN);
    l.bo = ld.f32(p + "attn.proj.bias", HIDDEN);
    l.fc1 = ld.matrix(p + "mlp.linear_fc1.weight", MLP_DIM, HIDDEN);
    l.bfc1 = ld.f32(p + "mlp.linear_fc1.bias", MLP_DIM);
    l.fc2 = ld.matrix(p + "mlp.linear_fc2.weight", HIDDEN, MLP_DIM);
    l.bfc2 = ld.f32(p + "mlp.linear_fc2.bias", HIDDEN);
  }
  w.mnorm_w = ld.f32("model.visual.merger.norm.weight", HIDDEN);
  w.mnorm_b = ld.f32("model.visual.merger.norm.bias", HIDDEN);
  w.mfc1 = ld.matrix("model.visual.merger.linear_fc1.weight", MERGED, MERGED);
  w.bmfc1 = ld.f32("model.visual.merger.linear_fc1.bias", MERGED);
  w.mfc2 = ld.matrix("model.visual.merger.linear_fc2.weight", w.out_hidden, MERGED);
  w.bmfc2 = ld.f32("model.visual.merger.linear_fc2.bias", w.out_hidden);
  // inv_freq[j] = 10000^(-2j/36) in FP32, exactly as Qwen3_5VisionRotaryEmbedding computes it
  // (spatial_dim = HEAD_DIM / 2 = 36, arange(0, 36, 2)).
  std::vector<float> inv_freq(ROPE_FREQS);
  for (int i = 0; i < ROPE_FREQS; ++i) {
    inv_freq[std::size_t(i)] = 1.0f / std::pow(10000.0f, float(2 * i) / float(2 * ROPE_FREQS));
  }
  w.inv_freq = ld.upload(inv_freq);
}

}  // namespace


Qwen3VlVisionWeights load_vision_weights(const std::filesystem::path& model_dir, cudaStream_t stream, int device) {
  BindDevice bind(device);
  const SafetensorsModel m(model_dir);
  if (!m.contains("model.visual.patch_embed.proj.weight")) {
    throw std::runtime_error("the checkpoint in " + model_dir.string() + " has no Qwen3.5 vision tower "
                             "(model.visual.patch_embed.proj.weight)");
  }
  Qwen3VlVisionWeights w;
  Loader ld(m, w.storage, w.bytes);
  fill_vision_weights(m, ld, w);
  ld.flush(stream);
  return w;
}

namespace {

// kHostRam load: pass 1 sizes the packed block, pass 2 writes every tensor straight into pinned host
// memory. No CUDA allocation happens at boot — the temporary device load the packing alternative
// needed left holes the dual-card CUDA-graph pool could not allocate around (measured on supra: the
// first request then died in graph instantiation with "out of memory" at 2.2 GiB free).
Qwen3VlVisionWeights load_vision_weights_host(const std::filesystem::path& model_dir, void** block,
                                              std::size_t* bytes) {
  const SafetensorsModel m(model_dir);
  if (!m.contains("model.visual.patch_embed.proj.weight")) {
    throw std::runtime_error("the checkpoint in " + model_dir.string() + " has no Qwen3.5 vision tower "
                             "(model.visual.patch_embed.proj.weight)");
  }
  {
    Qwen3VlVisionWeights probe;
    std::size_t ignored = 0;
    Loader ld(m, probe.storage, ignored, Loader::Mode::kCount);
    fill_vision_weights(m, ld, probe);
    *bytes = ignored;
  }
  // NOT pinned: cudaHostAlloc — default AND write-combined — makes the driver reserve device memory
  // for the mapping on EVERY visible GPU (measured on supra: an 852 MiB block cost 146 MiB on card 0
  // and 178 MiB on card 1 — exactly what tipped the 262k/Q8_0 profile out of graph-capture
  // headroom). A plain malloc block costs the cards nothing; the per-request H2D upload reads it
  // pageable (~90-140 ms for 852 MiB instead of ~40 ms), which the arena borrow amortizes against a
  // request that already pays the tower.
  if (posix_memalign(block, 64, *bytes) != 0) {
    *block = nullptr;
    CUDA_CHECK(cudaErrorMemoryAllocation);  // throws with the usual site string
  }
  std::memset(*block, 0, 1);  // touch it so the pages are committed now, not mid-upload
  Qwen3VlVisionWeights w;
  Loader ld(m, w.storage, w.bytes, Loader::Mode::kHost, static_cast<std::byte*>(*block));
  fill_vision_weights(m, ld, w);
  return w;
}

}  // namespace

namespace {

struct Layout {
  int N, S, Sp, Np, Qc;
  std::size_t pixels, patches, h, xb, big32, big16, attn, y, scores, probs, total;
};

Layout layout(int height, int width, int out_hidden, std::size_t score_bytes) {
  Layout L{};
  const int rows = height / vk::TILE, cols = width / vk::TILE;  // exact multiples by contract
  L.N = rows * cols;
  L.S = 4 * L.N;
  L.Sp = round_up(L.S, 64);
  L.Np = Encoder::padded_tokens(L.N);
  // queries per attention GEMM: each holds Sp scores (FP32) and Sp probabilities (BF16)
  L.Qc = int(std::clamp<std::size_t>(score_bytes / (std::size_t(L.Sp) * 6) / 64 * 64, 64, std::size_t(L.Sp)));
  std::size_t at = 0;
  auto take = [&](std::size_t bytes) {
    const std::size_t off = at;
    at += (bytes + 255) / 256 * 256;
    return off;
  };
  const std::size_t Sp = std::size_t(L.Sp);
  L.pixels = take(std::size_t(height) * width * 3);
  L.patches = take(Sp * vk::PATCH_DIM * 2);        // bf16 patch rows [Sp, 1536]
  L.h = take(Sp * H * 4);                          // residual stream f32 [Sp, 1152]
  L.xb = take(Sp * H * 2);                         // LayerNorm output bf16 [Sp, 1152]
  L.big32 = take(Sp * vk::MLP_DIM * 4);            // f32: qkv [Sp, 3456], MLP hidden [Sp, 4304], merger [Np, 4608]
  L.big16 = take(Sp * vk::MLP_DIM * 2);            // bf16: q|k|vt [3 * Sp * 1152], GELU [Sp, 4304], merger rows
  L.attn = take(Sp * H * 2);                       // attention output bf16 [Sp, 1152]
  L.y = take(std::max(Sp * H, std::size_t(L.Np) * std::size_t(out_hidden)) * 4);  // projection outputs f32
  L.scores = take(std::size_t(L.Qc) * Sp * 4);
  L.probs = take(std::size_t(L.Qc) * Sp * 2);
  L.total = at;
  return L;
}

}  // namespace

Encoder::Encoder(const std::filesystem::path& model_dir, int device, cudaStream_t stream, Residency residency)
    : stream_(stream), residency_(residency) {
  if (device < 0) {
    CUDA_CHECK(cudaGetDevice(&device_));
  } else {
    device_ = device;
  }
  BindDevice bind(device_);
  if (!stream_) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    owns_stream_ = true;
  }
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  score_bytes_ = std::clamp<std::size_t>(free_b / 6, std::size_t(32) << 20, std::size_t(256) << 20);
  gemm_ = std::make_unique<Bf16Gemm>();  // the cuBLASLt handle belongs to device_
  if (residency_ == Residency::kDeviceVram) {
    weights_ = load_vision_weights(model_dir, stream_, device_);
    return;
  }
  // kHostRam: the tensors are written straight into one pinned block (256-aligned packing). Boot
  // touches no device memory at all — see load_vision_weights_host for why that matters.
  weights_ = load_vision_weights_host(model_dir, &host_base_, &host_bytes_);
}

void Encoder::walk_weights(Qwen3VlVisionWeights& w, const std::function<void(void*&)>& visit) {
  auto field = [&](auto* pp) {
    void* slot = const_cast<void*>(static_cast<const void*>(*pp));
    visit(slot);
    *pp = static_cast<std::remove_pointer_t<decltype(pp)>>(slot);
  };
  field(&w.patch_w);
  field(&w.patch_b);
  field(&w.pos);
  for (auto& l : w.layers) {
    field(&l.ln1_w);
    field(&l.ln1_b);
    field(&l.ln2_w);
    field(&l.ln2_b);
    field(&l.wqkv);
    field(&l.bqkv);
    field(&l.wo);
    field(&l.bo);
    field(&l.fc1);
    field(&l.bfc1);
    field(&l.fc2);
    field(&l.bfc2);
  }
  field(&w.mnorm_w);
  field(&w.mnorm_b);
  field(&w.mfc1);
  field(&w.bmfc1);
  field(&w.mfc2);
  field(&w.bmfc2);
  field(&w.inv_freq);
}

void Encoder::ensure_arena() {
  if (residency_ != Residency::kHostRam || arena_ != nullptr) return;
  BindDevice bind(device_);
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  // Re-price the score chunking for the borrowed window: the arena itself takes host_bytes_ of this
  // card's slack, so score_bytes_ is a share of what remains AFTER the arena, capped at 96 MiB —
  // a 2916-token image's workspace (739 MiB at the old 256 MiB cap) did not fit beside the arena
  // on the 262k/Q8_0 profile (measured: cudaMalloc 739 MiB failed on device 1).
  score_bytes_ = std::clamp<std::size_t>((free_b > host_bytes_ ? (free_b - host_bytes_) / 6 : 0),
                                         std::size_t(32) << 20, std::size_t(96) << 20);
  // The arena comes from a dedicated stream-ordered pool, never from the legacy cudaMalloc VA space:
  // a ~0.9 GB malloc/free cycle before the first decode poisons the range the CUDA-graph pool later
  // reserves, and graph instantiation then fails "out of memory" with gigabytes free (measured on
  // supra). A pool owns its own segments; releasing the arena returns physical memory (threshold 0)
  // without punching holes next to the graph pool's reservations.
  if (pool_ == nullptr) {
    cudaMemPoolProps props{};
    props.allocType = cudaMemAllocationTypePinned;
    props.handleTypes = cudaMemHandleTypeNone;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = device_;
    CUDA_CHECK(cudaMemPoolCreate(&pool_, &props));
    std::uint64_t zero = 0;  // hand physical memory back on every release
    CUDA_CHECK(cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &zero));
  }
  CUDA_CHECK(cudaMallocAsync(&arena_, host_bytes_, pool_, stream_));
  CUDA_CHECK(cudaMemcpyAsync(arena_, host_base_, host_bytes_, cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));  // the table below is read by kernels on this stream
  const std::ptrdiff_t delta = static_cast<std::byte*>(arena_) - static_cast<std::byte*>(host_base_);
  walk_weights(weights_, [&](void*& p) { if (p) p = static_cast<std::byte*>(p) + delta; });
}

void Encoder::release_arena() {
  if (arena_ == nullptr) return;
  BindDevice bind(device_);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  const std::ptrdiff_t delta = static_cast<std::byte*>(host_base_) - static_cast<std::byte*>(arena_);
  walk_weights(weights_, [&](void*& p) { if (p) p = static_cast<std::byte*>(p) + delta; });
  CUDA_CHECK(cudaFreeAsync(arena_, stream_));
  // The free must be COMPLETE before the caller prefills and the decode graphs capture: the pool
  // returns the physical memory only once the stream passes the free, and a capture that runs while
  // ~0.9 GB is still leased starves it (measured on supra: the first vision request died in graph
  // instantiation exactly because of this).
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  CUDA_CHECK(cudaMemPoolTrimTo(pool_, 0));
  arena_ = nullptr;  // the table points at pinned host again; encode() re-borrows
}

Encoder::~Encoder() {
  BindDevice bind(device_);
  if (stream_ && owns_stream_) cudaStreamSynchronize(stream_);
  gemm_.reset();
  release_arena();
  if (pool_) cudaMemPoolDestroy(pool_);
  weights_.storage.clear();  // DeviceBuffer::~DeviceBuffer frees on the bound device
  if (host_base_) free(host_base_);  // posix_memalign block (see load_vision_weights_host)
  if (pinned_) cudaFreeHost(pinned_);
  if (owns_stream_ && stream_) cudaStreamDestroy(stream_);
}

std::size_t Encoder::workspace_bytes(int height, int width) const {
  return layout(height, width, weights_.out_hidden, score_bytes_).total;
}

DeviceBuffer Encoder::encode(const std::uint8_t* rgb, int height, int width) {
  if (!rgb || height < vk::TILE || width < vk::TILE) throw std::invalid_argument("qwen3vl Encoder::encode: empty image");
  if (height % vk::TILE || width % vk::TILE) {
    throw std::invalid_argument("qwen3vl Encoder::encode: image sides must be exact multiples of 32");
  }
  BindDevice bind(device_);
  ensure_arena();  // kHostRam: borrow the weights block for this encode (released by the generator)
  const int rows = height / vk::TILE, cols = width / vk::TILE;
  const Layout L = layout(height, width, weights_.out_hidden, score_bytes_);
  const int Sp = L.Sp;
  const cudaStream_t s = stream_;
  const Qwen3VlVisionWeights& w = weights_;

  DeviceBuffer out(std::size_t(L.Np) * std::size_t(w.out_hidden) * 2);
  DeviceBuffer work(L.total);
  auto at = [&](std::size_t off) { return static_cast<std::byte*>(work.p) + off; };
  auto* pixels = reinterpret_cast<std::uint8_t*>(at(L.pixels));
  auto* patches = reinterpret_cast<__nv_bfloat16*>(at(L.patches));
  auto* h = reinterpret_cast<float*>(at(L.h));
  auto* xb = reinterpret_cast<__nv_bfloat16*>(at(L.xb));
  auto* big32 = reinterpret_cast<float*>(at(L.big32));
  auto* big16 = reinterpret_cast<__nv_bfloat16*>(at(L.big16));
  auto* attn = reinterpret_cast<__nv_bfloat16*>(at(L.attn));
  auto* y = reinterpret_cast<float*>(at(L.y));
  auto* scores = reinterpret_cast<float*>(at(L.scores));
  auto* probs = reinterpret_cast<__nv_bfloat16*>(at(L.probs));

  // patches -> Conv3d (raw [1152, 3, 2, 16, 16] GEMM over the duplicated-frame rows) + bias -> + pos_embed
  CUDA_CHECK(cudaMemcpyAsync(pixels, rgb, std::size_t(height) * width * 3, cudaMemcpyHostToDevice, s));
  vk::patchify(pixels, height, width, rows, cols, patches, Sp, s);
  gemm_->run(patches, vk::PATCH_DIM, w.patch_w, vk::PATCH_DIM, y, H, true, Sp, H, vk::PATCH_DIM, s);
  vk::add_bias(y, w.patch_b, Sp, H, s);  // y = conv output with bias = the reference patch_embed
  if (observer) {                        // the observer copies from another (default) stream: publish
    CUDA_CHECK(cudaStreamSynchronize(s));  // this stage's writes first
    observer(-1, y, L.S);                // stage -1: f32 [Sp, 1152] after patch_embed
  }
  vk::embed_assemble(y, w.pos, rows, cols, h, Sp, s);  // h = patch_embed + align_corners pos_embed

  __nv_bfloat16* q = big16;                                          // [16, Sp, 72]
  __nv_bfloat16* k = q + std::size_t(HEADS) * Sp * HEAD_DIM;         // [16, Sp, 72]
  __nv_bfloat16* vt = k + std::size_t(HEADS) * Sp * HEAD_DIM;        // [16, 72, Sp]
  const float scale = 1.0f / std::sqrt(float(HEAD_DIM));
  for (int i = 0; i < LAYERS; ++i) {
    const Qwen3VlVisionLayer& l = w.layers[std::size_t(i)];
    // h += out_proj(attention(ln1(h)))  — no layer scale
    vk::layernorm(h, l.ln1_w, l.ln1_b, Sp, xb, false, s);
    gemm_->run(xb, H, l.wqkv, H, big32, 3 * H, true, Sp, 3 * H, H, s);
    vk::qkv_post(big32, l.bqkv, w.inv_freq, rows, cols, Sp, q, k, vt, s);
    for (int head = 0; head < HEADS; ++head) {
      const __nv_bfloat16* qh = q + std::size_t(head) * Sp * HEAD_DIM;
      const __nv_bfloat16* kh = k + std::size_t(head) * Sp * HEAD_DIM;
      const __nv_bfloat16* vth = vt + std::size_t(head) * HEAD_DIM * Sp;
      for (int q0 = 0; q0 < Sp; q0 += L.Qc) {
        const int Q = std::min(L.Qc, Sp - q0);
        gemm_->run(qh + std::size_t(q0) * HEAD_DIM, HEAD_DIM, kh, HEAD_DIM, scores, Sp, true, Q, Sp, HEAD_DIM, s);
        vk::softmax_rows(scores, Q, Sp, L.S, scale, probs, s);
        gemm_->run(probs, Sp, vth, Sp, attn + std::size_t(q0) * H + head * HEAD_DIM, H, false, Q, HEAD_DIM, Sp, s);
      }
    }
    gemm_->run(attn, H, l.wo, H, y, H, true, Sp, H, H, s);
    vk::bias_residual(y, l.bo, Sp, H, h, s);
    // h += fc2(gelu_tanh(fc1(ln2(h))))
    vk::layernorm(h, l.ln2_w, l.ln2_b, Sp, xb, false, s);
    gemm_->run(xb, H, l.fc1, H, big32, vk::MLP_DIM, true, Sp, vk::MLP_DIM, H, s);
    vk::bias_act(big32, l.bfc1, Sp, vk::MLP_DIM, ActKind::GeluTanh, big16, s);
    gemm_->run(big16, vk::MLP_DIM, l.fc2, vk::MLP_DIM, y, H, true, Sp, H, vk::MLP_DIM, s);
    vk::bias_residual(y, l.bfc2, Sp, H, h, s);
    if (observer) {
      CUDA_CHECK(cudaStreamSynchronize(s));
      observer(i, h, L.S);
    }
  }

  // merger: LayerNorm(1152) on every patch row FIRST, then 2x2 concat -> fc1 -> exact GELU -> fc2 -> bias
  vk::merger_pre(h, w.mnorm_w, w.mnorm_b, L.N, L.Np, big16, s);
  gemm_->run(big16, vk::MERGED, w.mfc1, vk::MERGED, big32, vk::MERGED, true, L.Np, vk::MERGED, vk::MERGED, s);
  vk::bias_act(big32, w.bmfc1, L.Np, vk::MERGED, ActKind::GeluErf, big16, s);
  gemm_->run(big16, vk::MERGED, w.mfc2, vk::MERGED, y, w.out_hidden, true, L.Np, w.out_hidden, vk::MERGED, s);
  vk::bias_act(y, w.bmfc2, L.Np, w.out_hidden, ActKind::None, static_cast<__nv_bfloat16*>(out.p), s);
  CUDA_CHECK(cudaStreamSynchronize(s));  // the workspace is released on return
  return out;
}

const __nv_bfloat16* Encoder::encode_to_pinned(const std::uint8_t* rgb, int height, int width, int* rows) {
  DeviceBuffer src = encode(rgb, height, width);
  BindDevice bind(device_);
  const int n = (height / vk::TILE) * (width / vk::TILE);
  const std::size_t bytes = std::size_t(n) * std::size_t(weights_.out_hidden) * 2;
  if (bytes > pinned_bytes_) {
    if (pinned_) cudaFreeHost(pinned_);
    CUDA_CHECK(cudaMallocHost(&pinned_, bytes));
    pinned_bytes_ = bytes;
  }
  CUDA_CHECK(cudaMemcpyAsync(pinned_, src.p, bytes, cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));  // the buffer is reused by the next image
  *rows = n;
  return static_cast<const __nv_bfloat16*>(pinned_);
}

}  // namespace oblinfer::vision::qwen3vl
