// The shared Qwen3.5 vision tower: weight loading (safetensors, 333 BF16 tensors) and the encode
// pipeline (see encoder.h and kernels.h for the verified mathematical contracts).
#include "vision/qwen3vl/encoder.h"

#include "core/device.h"
#include "core/safetensors.h"
#include "vision/qwen3vl/gemm.h"

#include <algorithm>
#include <cmath>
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
class Loader {
 public:
  Loader(const SafetensorsModel& m, std::vector<DeviceBuffer>& storage, std::size_t& bytes)
      : m_(m), storage_(storage), bytes_(bytes) {}

  void* alloc(std::size_t bytes) {
    storage_.emplace_back(bytes);
    bytes_ += bytes;
    return storage_.back().p;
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
    pending_.push_back(upload_request(ref, dst));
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
    pending_.push_back(upload_request(ref, dst));
  }

  const __nv_bfloat16* matrix(const std::string& name, std::int64_t rows, std::int64_t cols) {
    void* d = alloc(std::size_t(rows) * cols * 2);
    queue(name, rows, cols, d);
    return static_cast<const __nv_bfloat16*>(d);
  }

  void flush(cudaStream_t stream) {
    DeviceUploader uploader(UploadOptions{std::size_t(16) << 20, 4, 4});
    uploader.upload(pending_, stream);
    pending_.clear();
  }

 private:
  const SafetensorsModel& m_;
  std::vector<DeviceBuffer>& storage_;
  std::size_t& bytes_;
  std::vector<UploadRequest> pending_;
};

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
  w.out_hidden = int(m.at("model.visual.merger.linear_fc2.weight")->shape[0]);
  w.patch_w = nullptr;  // queued below via queue_flat (rank-5 tensor)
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
  ld.flush(stream);
  return w;
}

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

Encoder::Encoder(const std::filesystem::path& model_dir, int device, cudaStream_t stream) : stream_(stream) {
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
  weights_ = load_vision_weights(model_dir, stream_, device_);
}

Encoder::~Encoder() {
  BindDevice bind(device_);
  if (stream_ && owns_stream_) cudaStreamSynchronize(stream_);
  gemm_.reset();
  weights_.storage.clear();  // DeviceBuffer::~DeviceBuffer frees on the bound device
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
