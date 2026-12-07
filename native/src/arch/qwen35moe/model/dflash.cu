#include "arch/qwen35moe/model/dflash.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "arch/qwen35moe/kernels/dflash/dflash_ops.h"
#include "core/safetensors.h"
#include "kernels/quant/gemv.h"

namespace oblinfer::arch::qwen35moe {
namespace {

namespace dfl = oblinfer::arch::qwen35moe::kernels;
namespace quant = oblinfer::kernels::quant;

// The checkpoint's 69 tensors, as its own safetensors header lists them (rev 942d20fe, model.safetensors,
// 7320-byte header): one FC fusion, `hidden_norm`, six dense layers, one final norm.
struct Entry {
  std::string name;
  std::vector<std::int64_t> shape;
};

std::vector<Entry> inventory(const DFlashShape& s) {
  std::vector<Entry> out;
  out.push_back({"fc.weight", {s.hidden, s.tap_cols()}});
  out.push_back({"hidden_norm.weight", {s.hidden}});
  for (int l = 0; l < s.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    out.push_back({p + "input_layernorm.weight", {s.hidden}});
    out.push_back({p + "mlp.down_proj.weight", {s.hidden, s.intermediate}});
    out.push_back({p + "mlp.gate_proj.weight", {s.intermediate, s.hidden}});
    out.push_back({p + "mlp.up_proj.weight", {s.intermediate, s.hidden}});
    out.push_back({p + "post_attention_layernorm.weight", {s.hidden}});
    out.push_back({p + "self_attn.k_norm.weight", {s.head_dim}});
    out.push_back({p + "self_attn.k_proj.weight", {s.kv_dim(), s.hidden}});
    out.push_back({p + "self_attn.o_proj.weight", {s.hidden, s.q_dim()}});
    out.push_back({p + "self_attn.q_norm.weight", {s.head_dim}});
    out.push_back({p + "self_attn.q_proj.weight", {s.q_dim(), s.hidden}});
    out.push_back({p + "self_attn.v_proj.weight", {s.kv_dim(), s.hidden}});
  }
  out.push_back({"norm.weight", {s.hidden}});
  return out;
}

// The norms in the order load_norms() uploads them: the two outside the stack, then four per layer.
struct NormEntry {
  std::string name;
  int count;
};

std::vector<NormEntry> norm_inventory(const DFlashShape& s) {
  std::vector<NormEntry> out{{"hidden_norm.weight", s.hidden}, {"norm.weight", s.hidden}};
  for (int l = 0; l < s.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    out.push_back({p + "input_layernorm.weight", s.hidden});
    out.push_back({p + "post_attention_layernorm.weight", s.hidden});
    out.push_back({p + "self_attn.q_norm.weight", s.head_dim});
    out.push_back({p + "self_attn.k_norm.weight", s.head_dim});
  }
  return out;
}

// Every tensor starts on a 256-byte boundary, so the vector loads of the kernels are safe for any of them.
constexpr std::uint64_t kAlign = 256;
constexpr std::uint64_t align_up(std::uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

void check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

void* alloc(std::size_t bytes) {
  void* p = nullptr;
  check(cudaMalloc(&p, bytes), "cudaMalloc");
  return p;
}

std::uint64_t tensor_bytes(const std::vector<std::int64_t>& shape) {
  std::uint64_t n = 2;  // BF16
  for (std::int64_t d : shape) n *= static_cast<std::uint64_t>(d);
  return n;
}

std::string shape_text(const std::vector<std::int64_t>& shape) {
  std::string out;
  for (std::int64_t d : shape) out += (out.empty() ? "" : ",") + std::to_string(d);
  return out;
}

// Three 64-byte windows per tensor (the whole tensor when it is smaller), read back from the upload and compared
// with the file. A wrong block, a short upload or a truncated read shows up here before a forward can.
bool sample_check(const SafetensorsModel& model, const void* base, const std::vector<DFlashTensor>& tensors,
                  std::string* error) {
  std::byte file_bytes[64];
  std::byte device_bytes[64];
  for (const DFlashTensor& t : tensors) {
    const SafetensorsRef ref = model.find(t.name);
    if (!ref) {
      *error = "missing tensor: " + t.name;
      return false;
    }
    const std::uint64_t count = std::min<std::uint64_t>(t.bytes, 64);
    const std::uint64_t offsets[3] = {0, (t.bytes / 2) & ~std::uint64_t(63),
                                      (t.bytes - count) & ~std::uint64_t(63)};
    for (std::uint64_t at : offsets) {
      std::memset(file_bytes, 0, sizeof file_bytes);
      std::memset(device_bytes, 0, sizeof device_bytes);
      ref.file->read_range(ref->offset + at, count, file_bytes);
      check(cudaMemcpy(device_bytes, static_cast<const std::byte*>(base) + t.offset + at, count,
                       cudaMemcpyDeviceToHost),
            "sample readback");
      if (std::memcmp(file_bytes, device_bytes, count) != 0) {
        *error = t.name + ": the " + std::to_string(count) + " bytes at " + std::to_string(at) +
                 " differ from the file after upload";
        return false;
      }
    }
  }
  return true;
}

}  // namespace

DFlashDrafter::DFlashDrafter() = default;

DFlashDrafter::~DFlashDrafter() { release(); }

void DFlashDrafter::release() {
  if (device_ >= 0) cudaSetDevice(device_);
  if (stream_) cudaStreamDestroy(stream_);
  stream_ = nullptr;
  for (cudaEvent_t e : timing_events_) cudaEventDestroy(e);
  timing_events_.clear();
  timing_on_ = false;
  timing_ = DFlashTiming{};
  for (float* p : norm_storage_) cudaFree(p);
  norm_storage_.clear();
  if (weights_) cudaFree(weights_);
  weights_ = nullptr;
  float** const floats[] = {&taps_f_, &ctx_,   &k_ctx_,    &v_ctx_, &h_,           &xn_, &q_,
                            &k_b_,    &v_b_,   &attn_,     &y_,     &g_,           &u_,  &out_hidden_,
                            &logits_};
  for (float** p : floats) {
    if (*p) cudaFree(*p);
    *p = nullptr;
  }
  for (int** p : {&block_ids_, &block_tokens_}) {
    if (*p) cudaFree(*p);
    *p = nullptr;
  }
  if (k_cache_) cudaFree(k_cache_);
  k_cache_ = nullptr;
  if (v_cache_) cudaFree(v_cache_);
  v_cache_ = nullptr;
  layers_.clear();
  tensors_.clear();
  fc_ = nullptr;
  hidden_norm_ = nullptr;
  final_norm_ = nullptr;
  weight_bytes_ = 0;
  scratch_bytes_ = 0;
  max_pos_ = 0;
  device_ = -1;
}

std::uint64_t DFlashDrafter::weights_bytes(const DFlashShape& shape) {
  std::uint64_t offset = 0;
  for (const Entry& e : inventory(shape)) offset = align_up(offset + tensor_bytes(e.shape));
  return offset;
}

std::uint64_t DFlashDrafter::cache_bytes(const DFlashShape& shape, int max_pos) {
  if (max_pos <= 0) return 0;
  const int sliding = shape.cache_rows(max_pos);
  return 2ull * std::uint64_t(shape.kv_dim()) * 2 *
         (std::uint64_t(sliding) * std::uint64_t(shape.layers - 1) + std::uint64_t(max_pos));
}

std::uint64_t DFlashDrafter::scratch_bytes(const DFlashShape& shape) {
  const std::uint64_t block = std::uint64_t(shape.block);
  const std::uint64_t ctx = std::uint64_t(shape.block + 1);
  const std::uint64_t floats = ctx * std::uint64_t(shape.tap_cols())      // taps_f_
                               + ctx * std::uint64_t(shape.hidden)        // ctx_
                               + 2 * ctx * std::uint64_t(shape.kv_dim())  // k_ctx_, v_ctx_
                               + block * std::uint64_t(shape.hidden) * 3  // h_, xn_, y_
                               + block * std::uint64_t(shape.q_dim()) * 2  // q_, attn_
                               + block * std::uint64_t(shape.kv_dim()) * 2  // k_b_, v_b_
                               + block * std::uint64_t(shape.intermediate) * 2  // g_, u_
                               + block * std::uint64_t(shape.hidden)            // out_hidden_
                               + block * std::uint64_t(shape.vocab);            // logits_
  return floats * sizeof(float) + 2 * block * sizeof(int);
}

bool DFlashDrafter::load(const std::filesystem::path& snapshot_dir, std::string* error) {
  SafetensorsModel model(snapshot_dir);
  std::vector<Entry> entries = inventory(shape_);
  std::vector<SafetensorsRef> refs;
  std::uint64_t offset = 0;
  for (const Entry& e : entries) {
    const SafetensorsRef ref = model.find(e.name);
    if (!ref) {
      *error = "missing tensor: " + e.name;
      return false;
    }
    if (ref->dtype != "BF16") {
      *error = e.name + " is " + ref->dtype + ", the DFlash drafter is BF16";
      return false;
    }
    if (ref->shape != e.shape) {
      *error = e.name + " has shape [" + shape_text(ref->shape) + "], expected [" + shape_text(e.shape) + "]";
      return false;
    }
    tensors_.push_back(DFlashTensor{e.name, ref->shape, ref->bytes, offset});
    refs.push_back(ref);
    offset = align_up(offset + ref->bytes);
  }

  weight_bytes_ = offset;
  weights_ = alloc(weight_bytes_);
  DeviceUploader uploader({}, device_);
  std::vector<UploadRequest> requests;
  requests.reserve(refs.size());
  for (std::size_t i = 0; i < refs.size(); ++i) {
    requests.push_back(upload_request(refs[i], static_cast<std::byte*>(weights_) + tensors_[i].offset));
  }
  uploader.upload(requests, stream_);
  check(cudaStreamSynchronize(stream_), "weight upload");
  if (!sample_check(model, weights_, tensors_, error)) return false;

  auto at = [&](const std::string& name) -> const __nv_bfloat16* {
    for (const DFlashTensor& t : tensors_) {
      if (t.name == name) return reinterpret_cast<const __nv_bfloat16*>(static_cast<const std::byte*>(weights_) +
                                                                        t.offset);
    }
    throw std::runtime_error("unresolved tensor: " + name);
  };
  fc_ = at("fc.weight");
  for (int l = 0; l < shape_.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    Layer& layer = layers_[std::size_t(l)];
    layer.q_proj = at(p + "self_attn.q_proj.weight");
    layer.k_proj = at(p + "self_attn.k_proj.weight");
    layer.v_proj = at(p + "self_attn.v_proj.weight");
    layer.o_proj = at(p + "self_attn.o_proj.weight");
    layer.gate = at(p + "mlp.gate_proj.weight");
    layer.up = at(p + "mlp.up_proj.weight");
    layer.down = at(p + "mlp.down_proj.weight");
  }
  return true;
}

bool DFlashDrafter::load_norms(const std::filesystem::path& snapshot_dir, std::string* error) {
  SafetensorsModel model(snapshot_dir);
  const std::vector<NormEntry> entries = norm_inventory(shape_);
  std::vector<float*> storage;
  for (const NormEntry& e : entries) {
    const std::vector<std::byte> bytes = model.read(e.name);
    if (bytes.size() != std::size_t(e.count) * 2) {
      *error = "unexpected size for " + e.name;
      for (float* p : storage) cudaFree(p);
      return false;
    }
    std::vector<__nv_bfloat16> bf(std::size_t(e.count));
    std::memcpy(bf.data(), bytes.data(), bytes.size());
    std::vector<float> host(std::size_t(e.count));
    // Qwen3RMSNorm multiplies by the stored weight, so the stored value is used as it is. The published
    // checkpoint has 1.0 in every one of the 26 norm tensors, an identity gain under this convention.
    for (int i = 0; i < e.count; ++i) host[std::size_t(i)] = __bfloat162float(bf[std::size_t(i)]);
    float* device = static_cast<float*>(alloc(host.size() * sizeof(float)));
    storage.push_back(device);
    check(cudaMemcpyAsync(device, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream_),
          "norm upload");
  }
  check(cudaStreamSynchronize(stream_), "norm upload");
  norm_storage_ = storage;
  hidden_norm_ = norm_storage_[0];
  final_norm_ = norm_storage_[1];
  for (int l = 0; l < shape_.layers; ++l) {
    Layer& layer = layers_[std::size_t(l)];
    layer.input_norm = norm_storage_[std::size_t(2 + 4 * l)];
    layer.post_norm = norm_storage_[std::size_t(3 + 4 * l)];
    layer.q_norm = norm_storage_[std::size_t(4 + 4 * l)];
    layer.k_norm = norm_storage_[std::size_t(5 + 4 * l)];
  }
  return true;
}

bool DFlashDrafter::verify_samples(const std::filesystem::path& snapshot_dir, std::string* error) const {
  if (!weights_) {
    *error = "not initialised";
    return false;
  }
  try {
    SafetensorsModel model(snapshot_dir);
    return sample_check(model, weights_, tensors_, error);
  } catch (const std::exception& e) {
    *error = e.what();
    return false;
  }
}

bool DFlashDrafter::allocate(int max_pos, std::string* error) {
  max_pos_ = max_pos;
  const int sliding_rows = shape_.cache_rows(max_pos);

  const std::uint64_t row_bytes = std::uint64_t(shape_.kv_dim()) * sizeof(__nv_bfloat16);
  std::uint64_t cache_bytes = 0;
  for (int l = 0; l < shape_.layers; ++l) {
    const int rows = shape_.is_full_layer(l) ? max_pos : sliding_rows;
    layers_[std::size_t(l)].cache_rows = rows;
    layers_[std::size_t(l)].window = shape_.is_full_layer(l) ? 0 : shape_.window;
    cache_bytes += std::uint64_t(rows) * row_bytes;
  }
  if (cache_bytes == 0) {
    *error = "cache capacity invalid";
    return false;
  }
  k_cache_ = alloc(cache_bytes);
  v_cache_ = alloc(cache_bytes);
  check(cudaMemsetAsync(k_cache_, 0, cache_bytes, stream_), "cache zero");
  check(cudaMemsetAsync(v_cache_, 0, cache_bytes, stream_), "cache zero");
  std::uint64_t at = 0;
  for (int l = 0; l < shape_.layers; ++l) {
    Layer& layer = layers_[std::size_t(l)];
    const std::uint64_t bytes = std::uint64_t(layer.cache_rows) * row_bytes;
    layer.k_cache = static_cast<std::byte*>(k_cache_) + at;
    layer.v_cache = static_cast<std::byte*>(v_cache_) + at;
    at += bytes;
  }

  ctx_cap_ = shape_.block + 1;
  auto take = [&](float** out, std::uint64_t count) {
    *out = static_cast<float*>(alloc(count * sizeof(float)));
    scratch_bytes_ += count * sizeof(float);
  };
  take(&taps_f_, std::uint64_t(ctx_cap_) * shape_.tap_cols());
  take(&ctx_, std::uint64_t(ctx_cap_) * shape_.hidden);
  take(&k_ctx_, std::uint64_t(ctx_cap_) * shape_.kv_dim());
  take(&v_ctx_, std::uint64_t(ctx_cap_) * shape_.kv_dim());
  take(&h_, std::uint64_t(shape_.block) * shape_.hidden);
  take(&xn_, std::uint64_t(shape_.block) * shape_.hidden);
  take(&q_, std::uint64_t(shape_.block) * shape_.q_dim());
  take(&k_b_, std::uint64_t(shape_.block) * shape_.kv_dim());
  take(&v_b_, std::uint64_t(shape_.block) * shape_.kv_dim());
  take(&attn_, std::uint64_t(shape_.block) * shape_.q_dim());
  take(&y_, std::uint64_t(shape_.block) * shape_.hidden);
  take(&g_, std::uint64_t(shape_.block) * shape_.intermediate);
  take(&u_, std::uint64_t(shape_.block) * shape_.intermediate);
  take(&out_hidden_, std::uint64_t(shape_.block) * shape_.hidden);
  take(&logits_, std::uint64_t(shape_.block) * shape_.vocab);
  block_ids_ = static_cast<int*>(alloc(std::size_t(shape_.block) * sizeof(int)));
  block_tokens_ = static_cast<int*>(alloc(std::size_t(shape_.block) * sizeof(int)));
  scratch_bytes_ += 2 * std::size_t(shape_.block) * sizeof(int);
  return true;
}

bool DFlashDrafter::init(const std::filesystem::path& snapshot_dir, const DFlashTrunkHead& trunk,
                         const DFlashShape& shape, int max_pos, int cuda_device, std::string* error) {
  if (weights_ || stream_) {
    *error = "already initialised";
    return false;
  }
  if (!trunk.embed_tokens || !trunk.head_w || !trunk.head_scales) {
    *error = "the trunk's embedding table and lm_head are required";
    return false;
  }
  if (trunk.head_fp8) {
    *error = "the DFlash drafter reads the lm_head through the NVFP4 kernels; the FP8 head form is unsupported";
    return false;
  }
  if (max_pos <= 0) {
    *error = "max_pos must be positive";
    return false;
  }
  if (shape.hidden <= 0 || shape.layers <= 0 || shape.heads <= 0 || shape.kv_heads <= 0 ||
      shape.heads % shape.kv_heads != 0 || shape.head_dim <= 0 || shape.head_dim > dfl::kDFlashMaxHeadDim ||
      (shape.head_dim % 2) != 0 || shape.intermediate <= 0 || shape.taps <= 0 || shape.block <= 0 ||
      shape.block > dfl::kDFlashMaxBlock || shape.window <= 0 || shape.vocab <= 0) {
    *error = "shape invalid";
    return false;
  }
  if (max_pos < shape.block) {
    *error = "max_pos must hold at least one block";
    return false;
  }
  shape_ = shape;
  device_ = cuda_device;
  try {
    check(cudaSetDevice(device_), "set device");
    check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream");
    // The layer vector sizes the cache bookkeeping, so it exists before the load fills it.
    layers_.assign(std::size_t(shape_.layers), Layer{});
    if (!load(snapshot_dir, error)) {
      release();
      return false;
    }
    if (!load_norms(snapshot_dir, error)) {
      release();
      return false;
    }
    if (!allocate(max_pos, error)) {
      release();
      return false;
    }
    embed_tokens_ = trunk.embed_tokens;
    head_w_ = trunk.head_w;
    head_scales_ = trunk.head_scales;
    head_scale_ = trunk.head_scale;
    check(cudaStreamSynchronize(stream_), "init");
    return true;
  } catch (const std::exception& e) {
    *error = e.what();
    release();
    return false;
  }
}

std::uint64_t DFlashDrafter::cache_bytes() const {
  // Both sides of every layer, BF16: kv_dim values of two bytes, K and V.
  std::uint64_t bytes = 0;
  for (const Layer& layer : layers_) bytes += 2 * std::uint64_t(layer.cache_rows) * shape_.kv_dim() * 2;
  return bytes;
}

void DFlashDrafter::fuse_context(const __nv_bfloat16* taps, int ctx_rows) {
  const cudaStream_t s = stream_;
  const int tap_cols = shape_.tap_cols();
  check(dfl::bf16_rows_to_f32(taps, taps_f_, ctx_rows * tap_cols, s), "taps to f32");
  check(dfl::gemv_bf16_rows(fc_, taps_f_, ctx_, shape_.hidden, tap_cols, ctx_rows, s), "fc");
  check(dfl::dflash_rms_norm_rows(ctx_, hidden_norm_, ctx_, ctx_rows, shape_.hidden, EPS, s), "hidden norm");
}

bool DFlashDrafter::draft(const __nv_bfloat16* taps, int ctx_rows, int pos, const int* block_tokens,
                          int block_len, int* out_tokens, std::string* error) {
  if (!weights_ || !stream_) {
    *error = "not initialised";
    return false;
  }
  if (!taps && ctx_rows > 0) {
    *error = "target hidden taps are required for a non-empty context";
    return false;
  }
  if (!block_tokens || !out_tokens) {
    *error = "block tokens and token output are required";
    return false;
  }
  if (ctx_rows < 0 || ctx_rows > ctx_cap_) {
    *error = "context rows " + std::to_string(ctx_rows) + " outside [0, " + std::to_string(ctx_cap_) + "]";
    return false;
  }
  if (block_len < 1 || block_len > shape_.block) {
    *error = "block length " + std::to_string(block_len) + " outside [1, " + std::to_string(shape_.block) + "]";
    return false;
  }
  if (pos < 0 || std::int64_t(pos) + ctx_rows + block_len > max_pos_) {
    *error = "positions " + std::to_string(pos) + ".." +
             std::to_string(pos + ctx_rows + block_len - 1) + " outside [0, " + std::to_string(max_pos_) + ")";
    return false;
  }
  for (int i = 0; i < block_len; ++i) {
    if (block_tokens[i] < 0 || block_tokens[i] >= shape_.vocab) {
      *error = "token " + std::to_string(block_tokens[i]) + " at block index " + std::to_string(i) +
               " outside the vocabulary";
      return false;
    }
  }

  const cudaStream_t s = stream_;
  const int block_start = pos + ctx_rows;
  const int hidden = shape_.hidden;
  const int q_dim = shape_.q_dim();
  const int kv_dim = shape_.kv_dim();
  const int head_dim = shape_.head_dim;
  const int intermediate = shape_.intermediate;
  try {
    check(cudaSetDevice(device_), "set device");
    // One mark per phase boundary: 0 start, 1 after the embedding, 2 after the context fusion, then for each
    // layer one after its attention half and one after its MLP half, and the last after the head.
    const int marks = 4 + 2 * shape_.layers;
    auto mark = [&](int index) {
      if (timing_on_) check(cudaEventRecord(timing_events_[std::size_t(index)], s), "timing mark");
    };
    if (timing_on_ && timing_events_.empty()) {
      timing_events_.resize(std::size_t(marks));
      for (cudaEvent_t& e : timing_events_) check(cudaEventCreate(&e), "timing event");
      timing_.layer_attn_ms.assign(std::size_t(shape_.layers), 0.0);
    }
    mark(0);
    check(cudaMemcpyAsync(block_tokens_, block_tokens, std::size_t(block_len) * sizeof(int),
                          cudaMemcpyHostToDevice, s),
          "block token upload");
    check(dfl::dflash_embedding_rows(embed_tokens_, block_tokens_, h_, block_len, hidden, s), "embedding");
    mark(1);

    if (ctx_rows > 0) fuse_context(taps, ctx_rows);
    mark(2);

    for (int l = 0; l < shape_.layers; ++l) {
      Layer& layer = layers_[std::size_t(l)];
      if (ctx_rows > 0) {
        check(dfl::gemv_bf16_rows(layer.k_proj, ctx_, k_ctx_, kv_dim, hidden, ctx_rows, s), "k_proj ctx");
        check(dfl::gemv_bf16_rows(layer.v_proj, ctx_, v_ctx_, kv_dim, hidden, ctx_rows, s), "v_proj ctx");

        dfl::QkNormRopeRowsArgs ctx_rope;
        ctx_rope.x = k_ctx_;
        ctx_rope.weight = layer.k_norm;
        ctx_rope.rows = ctx_rows;
        ctx_rope.heads = shape_.kv_heads;
        ctx_rope.head_dim = head_dim;
        ctx_rope.pos = pos;
        ctx_rope.theta = kDFlashRopeTheta;
        ctx_rope.eps = EPS;
        check(dfl::dflash_qk_norm_rope_rows(ctx_rope, s), "k_norm rope ctx");
        dfl::DFlashKvStoreArgs store;
        store.k_cache = layer.k_cache;
        store.v_cache = layer.v_cache;
        store.k = k_ctx_;
        store.v = v_ctx_;
        store.rows = ctx_rows;
        store.width = kv_dim;
        store.pos = pos;
        store.cache_rows = layer.cache_rows;
        check(dfl::dflash_kv_store_rows(store, s), "kv store");
      }

      check(dfl::dflash_rms_norm_rows(h_, layer.input_norm, xn_, block_len, hidden, EPS, s), "input norm");
      check(dfl::gemv_bf16_rows(layer.q_proj, xn_, q_, q_dim, hidden, block_len, s), "q_proj");
      check(dfl::gemv_bf16_rows(layer.k_proj, xn_, k_b_, kv_dim, hidden, block_len, s), "k_proj block");
      check(dfl::gemv_bf16_rows(layer.v_proj, xn_, v_b_, kv_dim, hidden, block_len, s), "v_proj block");
      dfl::QkNormRopeRowsArgs q_rope;
      q_rope.x = q_;
      q_rope.weight = layer.q_norm;
      q_rope.rows = block_len;
      q_rope.heads = shape_.heads;
      q_rope.head_dim = head_dim;
      q_rope.pos = block_start;
      q_rope.theta = kDFlashRopeTheta;
      q_rope.eps = EPS;
      check(dfl::dflash_qk_norm_rope_rows(q_rope, s), "q_norm rope");
      dfl::QkNormRopeRowsArgs k_rope = q_rope;
      k_rope.x = k_b_;
      k_rope.weight = layer.k_norm;
      k_rope.heads = shape_.kv_heads;
      check(dfl::dflash_qk_norm_rope_rows(k_rope, s), "k_norm rope block");

      // Every context row still in the layer's cache is a key. A sliding layer's cache is a ring of
      // min(window, max_pos) rows, so the rows it has overwritten are outside the window by construction and the
      // mask below never asks for them.
      const int ctx_keys = std::min(block_start, layer.cache_rows);
      dfl::DFlashAttnArgs attn;
      attn.q = q_;
      attn.k_block = k_b_;
      attn.v_block = v_b_;
      attn.k_cache = layer.k_cache;
      attn.v_cache = layer.v_cache;
      attn.out = attn_;
      attn.block = block_len;
      attn.heads = shape_.heads;
      attn.kv_heads = shape_.kv_heads;
      attn.head_dim = head_dim;
      attn.ctx_rows = ctx_keys;
      attn.block_start = block_start;
      attn.cache_rows = layer.cache_rows;
      attn.window = layer.window;
      check(dfl::dflash_block_attention(attn, s), "block attention");

      check(dfl::gemv_bf16_rows(layer.o_proj, attn_, y_, hidden, q_dim, block_len, s), "o_proj");
      check(dfl::add_in_place(h_, y_, block_len * hidden, s), "attention residual");
      mark(3 + 2 * l);
      check(dfl::dflash_rms_norm_rows(h_, layer.post_norm, xn_, block_len, hidden, EPS, s), "post attention norm");
      check(dfl::gemv_bf16_rows(layer.gate, xn_, g_, intermediate, hidden, block_len, s), "gate");
      check(dfl::gemv_bf16_rows(layer.up, xn_, u_, intermediate, hidden, block_len, s), "up");
      check(dfl::silu_mul(g_, u_, block_len * intermediate, s), "silu");
      check(dfl::gemv_bf16_rows(layer.down, g_, y_, hidden, intermediate, block_len, s), "down");
      check(dfl::add_in_place(h_, y_, block_len * hidden, s), "mlp residual");
      mark(4 + 2 * l);
    }

    check(dfl::dflash_rms_norm_rows(h_, final_norm_, out_hidden_, block_len, hidden, EPS, s), "final norm");

    // The trunk's NVFP4 head, one 286 MB pass per block row. On the real weights at 1k that is 4.7 ms of a
    // 10.9 ms eight-row block (43%) and 9.4 ms of a 17.6 ms sixteen-row block (53%); one batched n = 8 pass
    // over the same weights is 1.37 ms, so this loop is the block's first cost to remove at short depth. At
    // 262144 it is 2.8% of the block, where the full-attention layer's 149 ms dominates.
    for (int r = 0; r < block_len; ++r) {
      quant::Nvfp4GemvArgs head;
      head.w = head_w_;
      head.scales = head_scales_;
      head.scale = head_scale_;
      head.x = out_hidden_ + std::size_t(r) * hidden;
      head.y = logits_ + std::size_t(r) * shape_.vocab;
      head.rows = shape_.vocab;
      head.cols = hidden;
      check(quant::nvfp4_gemv(head, s), "lm_head");
    }
    check(dfl::dflash_argmax_rows(logits_, block_len, shape_.vocab, block_ids_, s), "argmax");
    check(cudaMemcpyAsync(out_tokens, block_ids_, std::size_t(block_len) * sizeof(int), cudaMemcpyDeviceToHost, s),
          "token readback");
    mark(3 + 2 * shape_.layers);
    check(cudaStreamSynchronize(s), "draft");
    if (timing_on_) {
      auto ms = [&](int from, int to) {
        float v = 0.0f;
        check(cudaEventElapsedTime(&v, timing_events_[std::size_t(from)], timing_events_[std::size_t(to)]),
              "timing elapsed");
        return double(v);
      };
      timing_.embed_ms = ms(0, 1);
      timing_.fc_ms = ms(1, 2);
      timing_.mlp_ms = 0.0;
      for (int l = 0; l < shape_.layers; ++l) {
        const int from = l == 0 ? 2 : 4 + 2 * (l - 1);
        timing_.layer_attn_ms[std::size_t(l)] = ms(from, 3 + 2 * l);
        timing_.mlp_ms += ms(3 + 2 * l, 4 + 2 * l);
      }
      timing_.head_ms = ms(2 + 2 * shape_.layers, 3 + 2 * shape_.layers);
      timing_.total_ms = ms(0, 3 + 2 * shape_.layers);
    }
    return true;
  } catch (const std::exception& e) {
    *error = e.what();
    return false;
  }
}

}  // namespace oblinfer::arch::qwen35moe
