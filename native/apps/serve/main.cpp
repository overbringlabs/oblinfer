// oblinfer: the OpenAI-compatible chat completions server (flags and defaults of `python -m oblinfer.server`).
#include "engine/fake_generator.h"
#include "engine/log.h"
#include "image/image.h"
#include "oblinfer/generator.h"
#include "serve/chat_server.h"
#include "serve/cli.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

namespace {

int g_stop_pipe[2] = {-1, -1};

void handle_signal(int) {
  const char c = 's';
  (void)!::write(g_stop_pipe[1], &c, 1);
}

// tokenizer_config.json "model_max_length" (the Python server's fallback context limit), else 1 << 20.
int tokenizer_max_length(const std::filesystem::path& model_dir) {
  std::ifstream in(model_dir / "tokenizer_config.json");
  if (!in) return 1 << 20;
  try {
    const auto cfg = nlohmann::json::parse(in);
    if (auto it = cfg.find("model_max_length"); it != cfg.end() && it->is_number()) {
      return int(std::min<double>(it->get<double>(), 2147483647.0));
    }
  } catch (const nlohmann::json::exception&) {
  }
  return 1 << 20;
}

// Sampling of requests that omit temperature / top_p / top_k: generation_config.json's values where present,
// else oblinfer's defaults (temperature 1, no top-p, no top-k).
oblinfer::model::Sampling generation_defaults(const std::filesystem::path& model_dir) {
  oblinfer::model::Sampling s;
  std::ifstream in(model_dir / "generation_config.json");
  if (!in) return s;
  try {
    const auto cfg = nlohmann::json::parse(in);
    if (auto it = cfg.find("temperature"); it != cfg.end() && it->is_number()) s.temperature = it->get<float>();
    if (auto it = cfg.find("top_p"); it != cfg.end() && it->is_number()) s.top_p = it->get<float>();
    if (auto it = cfg.find("top_k"); it != cfg.end() && it->is_number_integer()) s.top_k = std::max(0, it->get<int>());
  } catch (const nlohmann::json::exception&) {
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir, host = "127.0.0.1", ablation, backend = "fast", model_id, log_level = "INFO";
  int port = 8003, max_ctx = 65536, max_queue = 4, max_model_len = 0, park_mb = -1, prefill_chunk = 3072;
  int device = 0, second_gpu = -1;
  int expert_split = 0;
  bool remote_experts = false, kv_split = false;
  std::string remote_layers;
  bool engine = false, fake = false, dense_fp8 = false, kv_fp8 = false, spec = false, no_vision = false;
  bool vision_vram = false;
  int kv_seal_b = 0;  // SealKV payload bits/value (4 = seal4); 0 = the linear cache
  int image_max_tokens = 4096, max_images = 16, max_image_tokens = 32768;
  double spec_threshold = 0.8, fake_delay = 0.02;
  std::string loopcd_mode = "off";
  double loopcd_omega = 0.5, loopcd_plausibility = 0.0;
  int loopcd_ref_pass = 1;
  // sampling defaults; negative: from generation_config.json
  double temperature = -1, top_p = -1;
  int top_k = -1;

  oblinfer::serve::ArgParser ap("oblinfer", "OpenAI-compatible chat completions server for oblinfer.");
  ap.option("--model-dir", "", "checkpoint dir (tokenizer + chat template)", &model_dir, {}, true);
  ap.option("--host", "", "", &host);
  ap.option("--port", "", "", &port);
  ap.flag("--engine", "serve the model with oblinfer", &engine);
  ap.flag("--fake", "serve canned outputs (FakeGenerator)", &fake);
  ap.exclusive({"--engine", "--fake"}, true);
  ap.option("--ablation", "", "ablation file (safetensors) applied at every visit", &ablation);
  ap.option("--max-ctx", "", "positions held by the full-attention caches", &max_ctx);
  ap.option("--prefill-chunk", "", "tokens per prefill chunk", &prefill_chunk);
  ap.option("--device", "", "primary CUDA device id (default 0; on x8+x4 pairs prefer the card in the clean x8 slot)", &device);
  ap.option("--second-gpu", "",
            "second CUDA device the runtime opens for expert weights; decode stays on the first one; "
            "default: one device", &second_gpu);
  ap.flag("--remote-experts",
          "experts of every layer load on --second-gpu; decode and the chunked prefill hop them",
          &remote_experts);
  ap.option("--remote-layers", "LO-HI",
            "layers LO..HI (inclusive) keep their experts on --second-gpu, e.g. 0-19", &remote_layers);
  ap.option("--expert-split", "",
            "split every layer's experts: [0, N) on primary and [N, 128) on --second-gpu (1..127, e.g. 64 on equal cards, 72-80 on asymmetric PCIe/VRAM)",
            &expert_split);
  ap.flag("--kv-split",
          "4 of the 8 full-attention KV heads live on --second-gpu (needs --second-gpu and --remote-layers or "
          "--expert-split)",
          &kv_split);
  ap.option("--backend", "{fast}", "decode step implementation", &backend, {"fast"});
  ap.flag("--dense-fp8", "FP8 E4M3 dense projections and head (row scales)", &dense_fp8);
  ap.flag("--spec", "DSpark speculative decoding (mtp.safetensors drafter)", &spec);
  ap.flag("--kv-fp8", "FP8 E4M3 full-attention KV caches (half the memory; needed for 262144 positions on 32 GB)",
          &kv_fp8);
  ap.option("--kv-seal", "",
            "SealKV: CPTC trellis-coded full-attention KV at this payload bits/value (4 = seal4: sink + ring + "
            "sealed blocks replace the linear cache, ~1.8x fewer KV bytes; 0 = off). Decode reads resolve the "
            "three regions; the key-split arm is not seal-aware (KS = 1 pinned).",
            &kv_seal_b);
  ap.option("--spec-threshold", "", "verify the leading drafts whose draft probability exceeds this (0 = always all 7)",
            &spec_threshold);
  ap.option("--loopcd", "{off,hidden,logits,recommended}",
            "LoopCD contrastive decoding across loop passes (recommended = logits+adaptive+answer_only, matching caveling-2-mini)",
            &loopcd_mode, {"off", "hidden", "logits", "recommended"});
  ap.option("--loopcd-omega", "", "LoopCD guidance strength (omega / omega_max, default 0.5)", &loopcd_omega);
  ap.option("--loopcd-ref-pass", "", "LoopCD 1-based reference loop pass (1 or 2, default 1)", &loopcd_ref_pass);
  ap.option("--loopcd-plausibility", "", "LoopCD-Logits plausibility cutoff in (0, 1) (0 = off)", &loopcd_plausibility);
  ap.option("--park-mb", "",
            "device memory (MiB) for conversations displaced by another one, released when memory runs short",
            &park_mb);
  ap.flag("--no-vision", "text only: do not load the vision tower and reject requests with images", &no_vision);
  ap.flag("--vision-vram",
          "keep the vision tower resident in VRAM (faster per image, permanent capacity cost); default: pinned "
          "host RAM, uploaded per vision request",
          &vision_vram);
  ap.option("--image-max-tokens", "",
            "tokens of one image (one per 40x40 pixels); a larger image is reduced to fit (at most 10609)",
            &image_max_tokens);
  ap.option("--max-images", "", "images accepted in one request", &max_images);
  ap.option("--max-image-tokens", "", "image tokens accepted in one request", &max_image_tokens);
  ap.option("--fake-delay", "", "seconds per fake token", &fake_delay);
  ap.option("--model-id", "", "model name reported by the API (default: generator.model_id)", &model_id);
  ap.option("--max-queue", "", "requests allowed to wait behind the running one", &max_queue);
  ap.option("--max-model-len", "",
            "context limit (default: generator.max_model_len or tokenizer model_max_length)", &max_model_len);
  ap.option("--log-level", "", "", &log_level);
  ap.option("--temperature", "", "temperature of requests that omit it (default: generation_config.json, else 1)",
            &temperature);
  ap.option("--top-p", "", "top_p of requests that omit it (default: generation_config.json, else 1)", &top_p);
  ap.option("--top-k", "", "top_k of requests that omit it, 0 = off (default: generation_config.json, else 0)",
            &top_k);
  ap.parse(argc, argv);
  // Per-model ceilings come from Generator::image_spec() once the generator exists; this is the
  // architecture-independent bound (Qwen3.5/3.8 allow 16384 tokens, Inkling 10609).
  constexpr int kImageTokensCeiling = 16384;
  if (image_max_tokens < 1 || image_max_tokens > kImageTokensCeiling || max_images < 0 || max_image_tokens < 0) {
    std::cerr << "oblinfer: error: --image-max-tokens must be in [1, " << kImageTokensCeiling
              << "] and --max-images, --max-image-tokens at least 0\n";
    return 2;
  }
  if (temperature > 2 || top_p == 0 || top_p > 1) {
    std::cerr << "oblinfer: error: --temperature must be in [0, 2] and --top-p in (0, 1]\n";
    return 2;
  }
  if (second_gpu < -1) {
    std::cerr << "oblinfer: error: --second-gpu takes a CUDA device id (default -1: one device)\n";
    return 2;
  }
  if (remote_experts && (second_gpu < 0 || !engine)) {
    std::cerr << "oblinfer: error: --remote-experts needs --engine and --second-gpu (the device its experts "
                 "load on)\n";
    return 2;
  }
  if (remote_experts && !remote_layers.empty()) {
    std::cerr << "oblinfer: error: --remote-experts and --remote-layers are exclusive\n";
    return 2;
  }
  int remote_lo = -1, remote_hi = -1;
  if (!remote_layers.empty()) {
    if (!oblinfer::serve::parse_layer_range(remote_layers, oblinfer::model::EXPERT_RESIDENCY_LAYERS, &remote_lo,
                                          &remote_hi)) {
      std::cerr << "oblinfer: error: --remote-layers takes LO-HI inside 0-"
                << oblinfer::model::EXPERT_RESIDENCY_LAYERS - 1 << ", e.g. 0-19\n";
      return 2;
    }
    if (second_gpu < 0) {
      std::cerr << "oblinfer: error: --remote-layers needs --second-gpu\n";
      return 2;
    }
  }
  if (kv_split && second_gpu < 0) {
    std::cerr << "oblinfer: error: --kv-split needs --second-gpu (the device the 4 remote KV heads run on)\n";
    return 2;
  }
  if (expert_split < 0 || expert_split >= oblinfer::model::LAYER_EXPERTS) {
    std::cerr << "oblinfer: error: --expert-split must be in 1.." << (oblinfer::model::LAYER_EXPERTS - 1)
              << " (or 0/omitted)\n";
    return 2;
  }
  if (expert_split && (second_gpu < 0 || !engine)) {
    std::cerr << "oblinfer: error: --expert-split needs --engine and --second-gpu (the device the second "
                 "half loads and runs on)\n";
    return 2;
  }
  if (expert_split && (remote_experts || !remote_layers.empty())) {
    std::cerr << "oblinfer: error: --expert-split and --remote-experts/--remote-layers are exclusive (the "
                 "latter move whole layers)\n";
    return 2;
  }
  if (kv_split && remote_experts) {
    std::cerr << "oblinfer: error: --kv-split with --remote-experts leaves no room for the KV shard; use "
                 "--remote-layers 0-19 or --expert-split\n";
    return 2;
  }
  if (kv_split && remote_layers.empty() && expert_split == 0) {
    std::cerr << "oblinfer: error: --kv-split needs --remote-layers or --expert-split (an expert placement "
                 "that leaves room for the KV shard)\n";
    return 2;
  }
  if (second_gpu >= 0 && !engine) {
    std::cerr << "oblinfer: error: --second-gpu needs --engine\n";
    return 2;
  }

  auto& log = oblinfer::engine::server_log();
  if (!oblinfer::engine::set_log_level(log_level)) {
    std::cerr << "oblinfer: error: unknown level: '" << log_level << "'\n";
    return 2;
  }
  std::signal(SIGPIPE, SIG_IGN);

  try {
    const oblinfer::text::ChatFormat fmt = oblinfer::text::ChatFormat::load(model_dir);
    std::unique_ptr<oblinfer::model::Generator> generator;
    if (fake) {
      generator = std::make_unique<oblinfer::engine::FakeGenerator>(
          fmt.tokenizer(), "Inkling-2-Mini-fake", tokenizer_max_length(model_dir), oblinfer::engine::FakeGenerator::Responder{},
          fake_delay);
    } else {
#ifdef OBLINFER_WITH_MODEL
      oblinfer::model::RuntimeOptions options;
      options.model_dir = model_dir;
      options.ablation = ablation;
      options.max_ctx = max_ctx;
      options.prefill_chunk = prefill_chunk;
      options.dense_fp8 = dense_fp8;
      options.kv_fp8 = kv_fp8;
      options.kv_seal_b = kv_seal_b;
      options.spec = spec;
      options.spec_threshold = float(spec_threshold);
      options.park_mb = park_mb;
      options.vision = !no_vision;
      options.vision_vram = vision_vram;
      options.device = device;
      options.second_gpu = second_gpu;
      if (remote_experts) options.expert_residency.split.fill(0);
      for (int l = remote_lo; l >= 0 && l <= remote_hi; ++l) options.expert_residency.split[l] = 0;
      if (expert_split) options.expert_residency.split.fill(std::int16_t(expert_split));
      options.kv_split = kv_split;
      if (loopcd_mode == "recommended") {
        options.loopcd = oblinfer::model::LoopCdOptions::recommended();
        options.loopcd.omega = float(loopcd_omega);
        options.loopcd.omega_max = float(loopcd_omega);
        options.loopcd.reference_pass = loopcd_ref_pass;
        options.loopcd.plausibility = float(loopcd_plausibility);
      } else if (loopcd_mode == "hidden" || loopcd_mode == "logits") {
        options.loopcd.mode = loopcd_mode == "hidden" ? oblinfer::model::LoopCdMode::Hidden : oblinfer::model::LoopCdMode::Logits;
        options.loopcd.omega = float(loopcd_omega);
        options.loopcd.omega_max = float(loopcd_omega);
        options.loopcd.reference_pass = loopcd_ref_pass;
        options.loopcd.plausibility = float(loopcd_plausibility);
      }
      generator = oblinfer::model::make_generator(options);
      if (image_max_tokens > generator->image_spec().max_tokens_cap) {
        std::cerr << "oblinfer: error: this model takes at most " << generator->image_spec().max_tokens_cap
                  << " tokens per image (--image-max-tokens " << image_max_tokens << ")\n";
        return 1;
      }
#else
      log.critical("--engine: this oblinfer was built without oblinfer_model (src/model)");
      return 1;
#endif
    }

    oblinfer::serve::ServerOptions server_options;
    server_options.max_queue = max_queue;
    server_options.max_model_len = max_model_len;
    server_options.model_id = model_id;
    server_options.sampling = generation_defaults(model_dir);
    if (temperature >= 0) server_options.sampling.temperature = float(temperature);
    if (top_p >= 0) server_options.sampling.top_p = float(top_p);
    if (top_k >= 0) server_options.sampling.top_k = top_k;
    server_options.images.enabled = !no_vision;
    server_options.images.limits.max_tokens = image_max_tokens;
    server_options.images.max_images = max_images;
    server_options.images.max_total_tokens = max_image_tokens;
    log.info("default sampling: temperature {} top_p {} top_k {}", server_options.sampling.temperature,
             server_options.sampling.top_p, server_options.sampling.top_k);
    oblinfer::serve::ChatServer server(*generator, fmt, server_options);
    if (!server.bind(host, port)) {
      log.critical("cannot bind {}:{}", host, port);
      return 1;
    }

    if (::pipe(g_stop_pipe) != 0) throw std::runtime_error("pipe() failed");
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    log.info("image input: {}", !no_vision && generator->supports_images()
                                    ? fmt::format("on (at most {} tokens per image, {} images and {} image tokens per request)",
                                                  image_max_tokens, max_images, max_image_tokens)
                                    : std::string("off"));
    log.info("serving {} on http://{}:{}/v1", server.model_id(), host, server.port());
    bool listened = true;
    std::thread listener([&] {
      listened = server.listen();
      handle_signal(0);  // the accept loop ended on its own: wake the main thread
    });
    char c;
    while (::read(g_stop_pipe[0], &c, 1) < 0 && errno == EINTR) {
    }
    server.stop();
    listener.join();
    if (!listened) {
      log.critical("listen failed on {}:{}", host, server.port());
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    log.critical("{}", e.what());
    return 1;
  }
}
