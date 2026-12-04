#include "model/vision.h"

#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/vision/vision.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace oblinfer::model {

namespace {

namespace vk = kernels::vision;

constexpr int H = vk::HIDDEN;

int round_up(int v, int to) { return (v + to - 1) / to * to; }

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
      throw std::runtime_error("vision weights: " + name + " is not BF16 with " + std::to_string(numel) + " values");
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
      throw std::runtime_error("vision weights: " + name + " is not BF16 [" + std::to_string(rows) + ", " +
                               std::to_string(cols) + "]");
    }
    if (mode_ == Mode::kCount) return;
    if (mode_ == Mode::kHost) {
      const std::vector<std::byte> raw = m_.read(name);
      std::memcpy(dst, raw.data(), raw.size());
      return;
    }
    pending_.push_back(upload_request(ref, dst));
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

// Makes `device` current for the scope (the tower may live on the second GPU while the caller runs on the
// first). cudaMalloc/cudaFree and every launch obey the current device, so the whole encode path is wrapped.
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

}  // namespace

namespace {

// The single walk of the tower's tensor list; the Loader's sink decides where the bytes go (device
// buffers, a pinned host block, or nothing at all in the sizing pass).
void fill_vision_weights(const SafetensorsModel& m, Loader& ld, VisionWeights& w) {
  const std::string emb = "model.visual.backbone.embeddings.";
  w.patch_w = ld.matrix(emb + "patch_embedding.weight", H, vk::PATCH_DIM);
  w.pos = ld.f32(emb + "position_embedding", std::int64_t(vk::POS_GRID) * vk::POS_GRID * H);
  std::vector<float> cls = ld.host(emb + "class_embedding", H);
  const std::vector<float> cls_pos = ld.host(emb + "cls_position_embedding", H);
  for (int c = 0; c < H; ++c) cls[std::size_t(c)] += cls_pos[std::size_t(c)];
  w.cls = ld.upload(cls);
  w.ln_pre_w = ld.f32("model.visual.backbone.ln_pre.weight", H);
  w.ln_pre_b = ld.f32("model.visual.backbone.ln_pre.bias", H);
  for (int i = 0; i < VISION_LAYERS; ++i) {
    const std::string p = "model.visual.backbone.layers." + std::to_string(i) + ".";
    VisionLayer& l = w.layers[std::size_t(i)];
    l.ln1_w = ld.f32(p + "ln_1.weight", H), l.ln1_b = ld.f32(p + "ln_1.bias", H);
    l.ln2_w = ld.f32(p + "ln_2.weight", H), l.ln2_b = ld.f32(p + "ln_2.bias", H);
    l.ls1 = ld.f32(p + "ls_1.gamma", H), l.ls2 = ld.f32(p + "ls_2.gamma", H);
    // q, k and v stacked: one projection of 3072 outputs
    auto* wqkv = static_cast<__nv_bfloat16*>(ld.alloc(std::size_t(3) * H * H * 2));
    std::vector<float> bqkv;
    int part = 0;
    for (const char* name : {"q_proj", "k_proj", "v_proj"}) {
      ld.queue(p + "self_attn." + name + ".weight", H, H, wqkv ? wqkv + std::size_t(part++) * H * H : nullptr);
      const std::vector<float> b = ld.host(p + "self_attn." + name + ".bias", H);
      bqkv.insert(bqkv.end(), b.begin(), b.end());
    }
    l.wqkv = wqkv;
    l.bqkv = ld.upload(bqkv);
    l.wo = ld.matrix(p + "self_attn.out_proj.weight", H, H);
    l.bo = ld.f32(p + "self_attn.out_proj.bias", H);
    l.fc = ld.matrix(p + "mlp.c_fc.weight", vk::MLP_DIM, H);
    l.bfc = ld.f32(p + "mlp.c_fc.bias", vk::MLP_DIM);
    l.proj = ld.matrix(p + "mlp.c_proj.weight", H, vk::MLP_DIM);
    l.bproj = ld.f32(p + "mlp.c_proj.bias", H);
  }
  w.proj_in = ld.matrix("model.visual.proj_in.weight", vk::MERGED, vk::MERGED);
  w.proj_out = ld.matrix("model.visual.proj_out.weight", VISION_OUT, vk::MERGED);
  std::vector<float> inv_freq(vk::ROPE_FREQS);  // 1 / 10000^(2i / 32), in FP32 as the reference computes it
  for (int i = 0; i < vk::ROPE_FREQS; ++i) {
    inv_freq[std::size_t(i)] = 1.0f / std::pow(10000.0f, float(2 * i) / float(2 * vk::ROPE_FREQS));
  }
  w.inv_freq = ld.upload(inv_freq);
}

}  // namespace

VisionWeights load_vision_weights(const std::filesystem::path& model_dir, cudaStream_t stream, int device) {
  const BindDevice bind(device);
  const SafetensorsModel m(model_dir);
  if (!m.contains("model.visual.proj_out.weight")) {
    throw std::runtime_error("the checkpoint in " + model_dir.string() + " has no vision tower (model.visual.*)");
  }
  VisionWeights w;
  Loader ld(m, w.storage, w.bytes);
  fill_vision_weights(m, ld, w);
  ld.flush(stream);
  return w;
}

namespace {

// kHostRam load: pass 1 sizes the packed block, pass 2 writes every tensor straight into pinned host
// memory. No CUDA allocation happens at boot — the temporary device load the packing alternative
// needed left holes the dual-card CUDA-graph pool could not allocate around (measured on supra with
// the Qwen tower: the first request died in graph instantiation at 2.2 GiB "free").
VisionWeights load_vision_weights_host(const std::filesystem::path& model_dir, void** block, std::size_t* bytes) {
  const SafetensorsModel m(model_dir);
  if (!m.contains("model.visual.proj_out.weight")) {
    throw std::runtime_error("the checkpoint in " + model_dir.string() + " has no vision tower (model.visual.*)");
  }
  {
    VisionWeights probe;
    std::size_t ignored = 0;
    Loader ld(m, probe.storage, ignored, Loader::Mode::kCount);
    fill_vision_weights(m, ld, probe);
    *bytes = ignored;
  }
  // NOT pinned (same finding, same reason, see the shared qwen3vl library): cudaHostAlloc makes the
  // driver reserve device memory for the mapping on every visible GPU; a plain block costs nothing.
  if (posix_memalign(block, 64, *bytes) != 0) {
    *block = nullptr;
    CUDA_CHECK(cudaErrorMemoryAllocation);
  }
  std::memset(*block, 0, 1);
  VisionWeights w;
  Loader ld(m, w.storage, w.bytes, Loader::Mode::kHost, static_cast<std::byte*>(*block));
  fill_vision_weights(m, ld, w);
  return w;
}

}  // namespace

VisionEncoder::VisionEncoder(const std::filesystem::path& model_dir, cudaStream_t stream, int device,
                             TowerResidency residency)
    : stream_(stream), residency_(residency) {
  if (device < 0) {
    CUDA_CHECK(cudaGetDevice(&device_));
  } else {
    device_ = device;
  }
  const BindDevice bind(device_);
  if (!stream_) {  // self-contained tower: its own non-blocking stream on its own device
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    owns_stream_ = true;
  }
  // Score chunking sized to what the tower's card can spare beside the resident weights (the primary card
  // runs the whole language model; the second one holds experts/KV shards only).
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  score_bytes_ = std::clamp<std::size_t>(free_b / 6, std::size_t(32) << 20, std::size_t(256) << 20);
  gemm_ = std::make_unique<kernels::prefill::Gemm>();  // the cuBLASLt handle belongs to device_
  if (residency_ == TowerResidency::kDeviceVram) {
    weights_ = load_vision_weights(model_dir, stream_, device_);
    return;
  }
  // kHostRam: the tensors are written straight into one pinned block (256-aligned packing). Boot
  // touches no device memory at all — see load_vision_weights_host for why that matters.
  weights_ = load_vision_weights_host(model_dir, &host_base_, &host_bytes_);
}

void VisionEncoder::walk_weights(VisionWeights& w, const std::function<void(void*&)>& visit) {
  auto field = [&](auto* pp) {
    void* slot = const_cast<void*>(static_cast<const void*>(*pp));
    visit(slot);
    *pp = static_cast<std::remove_pointer_t<decltype(pp)>>(slot);
  };
  field(&w.patch_w);
  field(&w.pos);
  field(&w.cls);
  field(&w.ln_pre_w);
  field(&w.ln_pre_b);
  for (auto& l : w.layers) {
    field(&l.ln1_w);
    field(&l.ln1_b);
    field(&l.ln2_w);
    field(&l.ln2_b);
    field(&l.ls1);
    field(&l.ls2);
    field(&l.wqkv);
    field(&l.bqkv);
    field(&l.wo);
    field(&l.bo);
    field(&l.fc);
    field(&l.bfc);
    field(&l.proj);
    field(&l.bproj);
  }
  field(&w.proj_in);
  field(&w.proj_out);
  field(&w.inv_freq);
}

void VisionEncoder::ensure_arena() {
  if (residency_ != TowerResidency::kHostRam || arena_ != nullptr) return;
  const BindDevice bind(device_);
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  // Re-price the score chunking for the borrowed window: what the arena and the per-image workspace
  // can use is the free VRAM at request time, not the free VRAM seen at boot.
  score_bytes_ = std::clamp<std::size_t>(free_b / 6, std::size_t(32) << 20, std::size_t(256) << 20);
  // The arena comes from a dedicated stream-ordered pool, never from the legacy cudaMalloc VA space:
  // a ~0.9 GB malloc/free cycle before the first decode poisons the range the CUDA-graph pool later
  // reserves, and graph instantiation then fails "out of memory" with gigabytes free (measured on
  // supra with the Qwen tower). A pool owns its own segments; releasing the arena returns physical
  // memory (threshold 0) without punching holes next to the graph pool's reservations.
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

void VisionEncoder::release_arena() {
  if (arena_ == nullptr) return;
  const BindDevice bind(device_);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  const std::ptrdiff_t delta = static_cast<std::byte*>(host_base_) - static_cast<std::byte*>(arena_);
  walk_weights(weights_, [&](void*& p) { if (p) p = static_cast<std::byte*>(p) + delta; });
  CUDA_CHECK(cudaFreeAsync(arena_, stream_));
  // The free must be COMPLETE before the caller prefills and the decode graphs capture: the pool
  // returns the physical memory only once the stream passes the free, and a capture that runs while
  // ~0.9 GB is still leased starves it (measured on supra with the Qwen tower).
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  CUDA_CHECK(cudaMemPoolTrimTo(pool_, 0));
  arena_ = nullptr;  // the table points at pinned host again; encode() re-borrows
}

VisionEncoder::~VisionEncoder() {
  const BindDevice bind(device_);
  if (stream_ && owns_stream_) CUDA_CHECK(cudaStreamSynchronize(stream_));
  gemm_.reset();
  release_arena();
  if (pool_) cudaMemPoolDestroy(pool_);
  weights_.storage.clear();  // cudaFree with the owning device current
  if (host_base_) free(host_base_);  // posix_memalign block (see load_vision_weights_host)
  if (stream_ && owns_stream_) cudaStreamDestroy(stream_);
  if (bounce_) cudaFreeHost(bounce_);
}

namespace {

struct Layout {
  int N, S, Sp, Np, Qc;
  std::size_t pixels, h, xb, big32, big16, attn, y, scores, probs, total;
};

Layout layout(int height, int width, std::size_t score_bytes) {
  Layout L{};
  const int rows = (height + vk::TILE - 1) / vk::TILE, cols = (width + vk::TILE - 1) / vk::TILE;
  L.N = rows * cols;
  L.S = 4 * L.N + 1;
  L.Sp = round_up(L.S, 64);
  L.Np = VisionEncoder::padded_tokens(L.N);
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
  L.h = take(Sp * H * 4);                 // residual stream f32 [Sp, 1024]
  L.xb = take(Sp * H * 2);                // LayerNorm output bf16 [Sp, 1024]
  L.big32 = take(Sp * vk::MLP_DIM * 4);   // f32 [Sp, 4096]: fused q|k|v, MLP hidden, merger hidden
  L.big16 = take(Sp * vk::MLP_DIM * 2);   // bf16 [Sp, 4096]: patches, q/k/vt, GELU outputs, merger rows
  L.attn = take(Sp * H * 2);              // attention output bf16 [Sp, 1024]
  L.y = take(Sp * H * 4);                 // projection outputs f32 [Sp, 1024]
  L.scores = take(std::size_t(L.Qc) * Sp * 4);
  L.probs = take(std::size_t(L.Qc) * Sp * 2);
  L.total = at;
  return L;
}

}  // namespace

std::size_t VisionEncoder::workspace_bytes(int height, int width) const {
  return layout(height, width, score_bytes_).total;
}

DeviceBuffer VisionEncoder::encode(const std::uint8_t* rgb, int height, int width) {
  if (!rgb || height < 1 || width < 1) throw std::invalid_argument("VisionEncoder::encode: empty image");
  const BindDevice bind(device_);  // every DeviceBuffer below allocates on the tower's device
  ensure_arena();                  // kHostRam: borrow the weights block for this encode
  const int rows = (height + vk::TILE - 1) / vk::TILE, cols = (width + vk::TILE - 1) / vk::TILE;
  const Layout L = layout(height, width, score_bytes_);
  const int Sp = L.Sp;
  const cudaStream_t s = stream_;
  const VisionWeights& w = weights_;

  DeviceBuffer out(std::size_t(L.Np) * VISION_OUT * 2);
  DeviceBuffer work(L.total);
  auto at = [&](std::size_t off) { return static_cast<std::byte*>(work.p) + off; };
  auto* pixels = reinterpret_cast<std::uint8_t*>(at(L.pixels));
  auto* h = reinterpret_cast<float*>(at(L.h));
  auto* xb = reinterpret_cast<__nv_bfloat16*>(at(L.xb));
  auto* big32 = reinterpret_cast<float*>(at(L.big32));
  auto* big16 = reinterpret_cast<__nv_bfloat16*>(at(L.big16));
  auto* attn = reinterpret_cast<__nv_bfloat16*>(at(L.attn));
  auto* y = reinterpret_cast<float*>(at(L.y));
  auto* scores = reinterpret_cast<float*>(at(L.scores));
  auto* probs = reinterpret_cast<__nv_bfloat16*>(at(L.probs));

  // patches -> patch embedding + position embeddings, class token in front, ln_pre
  CUDA_CHECK(cudaMemcpyAsync(pixels, rgb, std::size_t(height) * width * 3, cudaMemcpyHostToDevice, s));
  vk::patchify(pixels, height, width, rows, cols, big16, Sp, s);
  gemm_->run(big16, vk::PATCH_DIM, w.patch_w, vk::PATCH_DIM, y, H, true, Sp, H, vk::PATCH_DIM, s);
  vk::embed_assemble(y, w.pos, w.cls, rows, cols, h, Sp, s);
  if (observer) observer(-1, h, L.S);
  vk::layernorm(h, w.ln_pre_w, w.ln_pre_b, Sp, h, true, s);

  __nv_bfloat16* q = big16;                                         // [16, Sp, 64]
  __nv_bfloat16* k = q + std::size_t(vk::HEADS) * Sp * vk::HEAD_DIM;  // [16, Sp, 64]
  __nv_bfloat16* vt = k + std::size_t(vk::HEADS) * Sp * vk::HEAD_DIM; // [16, 64, Sp]
  const float scale = 1.0f / std::sqrt(float(vk::HEAD_DIM));
  for (int i = 0; i < VISION_LAYERS; ++i) {
    const VisionLayer& l = w.layers[std::size_t(i)];
    // h += ls1 * out_proj(attention(ln1(h)))
    vk::layernorm(h, l.ln1_w, l.ln1_b, Sp, xb, false, s);
    gemm_->run(xb, H, l.wqkv, H, big32, 3 * H, true, Sp, 3 * H, H, s);
    vk::qkv_post(big32, l.bqkv, w.inv_freq, rows, cols, Sp, q, k, vt, s);
    for (int head = 0; head < vk::HEADS; ++head) {
      const __nv_bfloat16* qh = q + std::size_t(head) * Sp * vk::HEAD_DIM;
      const __nv_bfloat16* kh = k + std::size_t(head) * Sp * vk::HEAD_DIM;
      const __nv_bfloat16* vth = vt + std::size_t(head) * vk::HEAD_DIM * Sp;
      for (int q0 = 0; q0 < Sp; q0 += L.Qc) {
        const int Q = std::min(L.Qc, Sp - q0);
        gemm_->run(qh + std::size_t(q0) * vk::HEAD_DIM, vk::HEAD_DIM, kh, vk::HEAD_DIM, scores, Sp, true, Q, Sp,
                  vk::HEAD_DIM, s);
        vk::softmax_rows(scores, Q, Sp, L.S, scale, probs, s);
        gemm_->run(probs, Sp, vth, Sp, attn + std::size_t(q0) * H + head * vk::HEAD_DIM, H, false, Q, vk::HEAD_DIM, Sp,
                  s);
      }
    }
    gemm_->run(attn, H, l.wo, H, y, H, true, Sp, H, H, s);
    vk::bias_scale_residual(y, l.bo, l.ls1, Sp, h, s);
    // h += ls2 * c_proj(gelu(c_fc(ln2(h))))
    vk::layernorm(h, l.ln2_w, l.ln2_b, Sp, xb, false, s);
    gemm_->run(xb, H, l.fc, H, big32, vk::MLP_DIM, true, Sp, vk::MLP_DIM, H, s);
    vk::bias_act(big32, l.bfc, Sp, vk::MLP_DIM, true, big16, s);
    gemm_->run(big16, vk::MLP_DIM, l.proj, vk::MLP_DIM, y, H, true, Sp, H, vk::MLP_DIM, s);
    vk::bias_scale_residual(y, l.bproj, l.ls2, Sp, h, s);
    if (observer) observer(i, h, L.S);
  }

  // merger: a tile's four patch states side by side -> proj_in -> GELU -> proj_out
  vk::merge_rows(h, L.N, L.Np, big16, s);
  gemm_->run(big16, vk::MERGED, w.proj_in, vk::MERGED, big32, vk::MERGED, true, L.Np, vk::MERGED, vk::MERGED, s);
  vk::bias_act(big32, nullptr, L.Np, vk::MERGED, true, big16, s);
  gemm_->run(big16, vk::MERGED, w.proj_out, vk::MERGED, out.p, VISION_OUT, false, L.Np, VISION_OUT, vk::MERGED, s);
  CUDA_CHECK(cudaStreamSynchronize(s));  // the workspace is released on return
  return out;
}

DeviceBuffer VisionEncoder::encode_to_device(const std::uint8_t* rgb, int height, int width, int dst_device,
                                             cudaStream_t dst_stream) {
  DeviceBuffer src = encode(rgb, height, width);  // returns synchronized on device_
  if (dst_device < 0 || dst_device == device_) return src;
  // No P2P between the pair: bounce the (small) rows through pinned host memory.
  const std::size_t bytes = src.bytes;
  if (bytes > bounce_bytes_) {
    if (bounce_) cudaFreeHost(bounce_);
    CUDA_CHECK(cudaMallocHost(&bounce_, bytes));
    bounce_bytes_ = bytes;
  }
  {
    const BindDevice bind(device_);
    CUDA_CHECK(cudaMemcpyAsync(bounce_, src.p, bytes, cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    src = DeviceBuffer();  // free the tower-side copy with its device current
  }
  const BindDevice bind(dst_device);
  DeviceBuffer dst(bytes);
  CUDA_CHECK(cudaMemcpyAsync(dst.p, bounce_, bytes, cudaMemcpyHostToDevice, dst_stream));
  CUDA_CHECK(cudaStreamSynchronize(dst_stream));  // so bounce_ is reusable for the next image
  return dst;
}

}  // namespace oblinfer::model
