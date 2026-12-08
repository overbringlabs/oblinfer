// oblinfer-bench: end-to-end speed, prefill tokens/s and decode tokens/s for one request (port of
// engine/bench/bench_e2e.py; same flags, lines and JSON).
//
//     oblinfer-bench --tokens 512 --dense-fp8
//     oblinfer-bench --spec --forced agentic.jsonl   (teacher-forced replay, see forced.h)
//     oblinfer-bench --spec --forced agentic.jsonl --forced-free 1 --temperature 1   (free generation from each
//         item's prompt for len(output) tokens at the temperature: sampled A/B, where forced acceptance by
//         equality under-counts)
#include "forced.h"
#include "oblinfer/generator.h"
#include "serve/cli.h"
#include "text/chat.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

const std::vector<std::pair<std::string, std::string>> kPrompts = {
    {"chat", "Explain how a hash map handles collisions, with a short Python example."},
    {"code", "Write a Python module implementing an LRU cache with O(1) get/put, type hints and unit tests."},
};

// Python repr(float).
std::string py_float(double v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
  char buf[64];
  auto [end, ec] = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::scientific);
  std::string s(buf, end);  // [-]d[.ddd]e[+-]XX, shortest round-trip digits
  std::string sign;
  if (s[0] == '-') {
    sign = "-";
    s.erase(0, 1);
  }
  const size_t e = s.find('e');
  const int exp = std::stoi(s.substr(e + 1));
  std::string digits = s.substr(0, e);
  digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  if (exp < -4 || exp >= 16) {
    std::string mant = digits.substr(0, 1);
    if (digits.size() > 1) mant += "." + digits.substr(1);
    char ebuf[16];
    std::snprintf(ebuf, sizeof ebuf, "e%c%02d", exp < 0 ? '-' : '+', std::abs(exp));
    return sign + mant + ebuf;
  }
  std::string out;
  if (exp < 0) {
    out = "0." + std::string(size_t(-exp - 1), '0') + digits;
  } else if (size_t(exp) + 1 >= digits.size()) {
    out = digits + std::string(size_t(exp) + 1 - digits.size(), '0') + ".0";
  } else {
    out = digits.substr(0, size_t(exp) + 1) + "." + digits.substr(size_t(exp) + 1);
  }
  return sign + out;
}

// Python repr(str) of (possibly partial) UTF-8 text; invalid bytes decode to U+FFFD as in tokenizer.decode.
std::string py_repr(const std::string& text) {
  std::vector<int32_t> cps;
  const auto* p = reinterpret_cast<const utf8proc_uint8_t*>(text.data());
  utf8proc_ssize_t left = utf8proc_ssize_t(text.size());
  while (left > 0) {
    utf8proc_int32_t cp;
    utf8proc_ssize_t n = utf8proc_iterate(p, left, &cp);
    if (n <= 0) {
      cp = 0xFFFD;
      n = 1;
    }
    cps.push_back(cp);
    p += n;
    left -= n;
  }
  const bool has_single = std::find(cps.begin(), cps.end(), '\'') != cps.end();
  const bool has_double = std::find(cps.begin(), cps.end(), '"') != cps.end();
  const char quote = has_single && !has_double ? '"' : '\'';
  std::string out(1, quote);
  for (int32_t cp : cps) {
    if (cp == quote || cp == '\\') {
      out += '\\';
      out += char(cp);
    } else if (cp == '\n') {
      out += "\\n";
    } else if (cp == '\r') {
      out += "\\r";
    } else if (cp == '\t') {
      out += "\\t";
    } else {
      const utf8proc_category_t cat = utf8proc_category(cp);
      const bool printable =
          cp == ' ' || !(cat == UTF8PROC_CATEGORY_CC || cat == UTF8PROC_CATEGORY_CF || cat == UTF8PROC_CATEGORY_CS ||
                         cat == UTF8PROC_CATEGORY_CO || cat == UTF8PROC_CATEGORY_CN || cat == UTF8PROC_CATEGORY_ZL ||
                         cat == UTF8PROC_CATEGORY_ZP || cat == UTF8PROC_CATEGORY_ZS);
      if (printable) {
        utf8proc_uint8_t enc[4];
        const utf8proc_ssize_t n = utf8proc_encode_char(cp, enc);
        out.append(reinterpret_cast<const char*>(enc), size_t(n));
      } else {
        char buf[16];
        if (cp < 0x100) std::snprintf(buf, sizeof buf, "\\x%02x", cp);
        else if (cp < 0x10000) std::snprintf(buf, sizeof buf, "\\u%04x", cp);
        else std::snprintf(buf, sizeof buf, "\\U%08x", cp);
        out += buf;
      }
    }
  }
  out += quote;
  return out;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

std::string default_model_dir() {
  if (const char* env = std::getenv("OBLINFER_MODEL_DIR")) return env;
  return std::string(OBLINFER_REPO_DIR) + "/models/Inkling-2-Mini";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = default_model_dir(), backend = "fast", ablation, effort = "low", forced, forced_trace, long_file;
  int max_ctx = 32768, tokens = 512, runs = 3, long_prompt = 0, forced_items = 0, forced_skip = 0, forced_free = -1;
  int device = 0, second_gpu = -1;
  int expert_split = 0;
  bool remote_experts = false, kv_split = false;
  std::string remote_layers;
  bool dense_fp8 = false, kv_fp8 = false, spec = false;
  int kv_seal_b = 0;  // SealKV payload bits/value (4 = seal4); 0 = the linear cache
  double spec_threshold = 0.8, temperature = 0.0;
  std::string loopcd_mode = "off";
  double loopcd_omega = 0.5, loopcd_plausibility = 0.0;
  int loopcd_ref_pass = 1;
  oblinfer::serve::ArgParser ap("oblinfer-bench",
                              "End-to-end oblinfer speed: prefill tokens/s and greedy decode tokens/s for one request.");
  ap.option("--model-dir", "", "", &model_dir);
  ap.option("--backend", "{fast}", "", &backend, {"fast"});
  ap.option("--ablation", "", "", &ablation);
  ap.option("--max-ctx", "", "", &max_ctx);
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
  ap.option("--tokens", "", "", &tokens);
  ap.option("--runs", "", "", &runs);
  ap.option("--effort", "", "", &effort);
  ap.flag("--dense-fp8", "", &dense_fp8);
  ap.flag("--kv-fp8", "FP8 full-attention KV caches", &kv_fp8);
  ap.option("--kv-seal", "", "SealKV payload bits/value for the full-attention caches (4 = seal4; 0 = off)",
            &kv_seal_b);
  ap.flag("--spec", "DSpark speculative decoding", &spec);
  ap.option("--spec-threshold", "", "verify the leading drafts whose draft probability exceeds this (0 = always all 7)",
            &spec_threshold);
  ap.option("--loopcd", "{off,hidden,logits,recommended}",
            "LoopCD contrastive decoding across loop passes (recommended = logits+adaptive+answer_only, matching caveling-2-mini)",
            &loopcd_mode, {"off", "hidden", "logits", "recommended"});
  ap.option("--loopcd-omega", "", "LoopCD guidance strength (omega / omega_max, default 0.5)", &loopcd_omega);
  ap.option("--loopcd-ref-pass", "", "LoopCD 1-based reference loop pass (1 or 2, default 1)", &loopcd_ref_pass);
  ap.option("--loopcd-plausibility", "", "LoopCD-Logits plausibility cutoff in (0, 1) (0 = off)", &loopcd_plausibility);
  ap.option("--temperature", "", "", &temperature);
  ap.option("--long-prompt", "",
            "fill a synthetic prompt of N tokens, then time --tokens of greedy decode at that depth (skips chat/code)",
            &long_prompt);
  ap.option("--long-file", "", "with --long-prompt: take the prompt ids from encoding this TEXT file instead of repeating the bench source", &long_file);
  ap.option("--forced", "", "teacher-forced replay of the outputs in FILE (JSON lines {name, prompt, output})",
            &forced);
  ap.option("--forced-items", "", "replay at most N items of --forced", &forced_items);
  ap.option("--forced-skip", "", "skip the first N items of --forced", &forced_skip);
  ap.option("--forced-trace", "", "append every replayed item and round to FILE (JSON lines)", &forced_trace);
  ap.option("--forced-free", "", "with --forced: sample freely from each item's prompt with this seed (no replay)", &forced_free);
  ap.parse(argc, argv);
  if (second_gpu < -1) {
    std::fprintf(stderr, "oblinfer-bench: error: --second-gpu takes a CUDA device id (default -1: one device)\n");
    return 2;
  }
  if (remote_experts && second_gpu < 0) {
    std::fprintf(stderr, "oblinfer-bench: error: --remote-experts needs --second-gpu (the device its experts load on)\n");
    return 2;
  }
  if (remote_experts && !remote_layers.empty()) {
    std::fprintf(stderr, "oblinfer-bench: error: --remote-experts and --remote-layers are exclusive\n");
    return 2;
  }
  int remote_lo = -1, remote_hi = -1;
  if (!remote_layers.empty()) {
    if (!oblinfer::serve::parse_layer_range(remote_layers, oblinfer::model::EXPERT_RESIDENCY_LAYERS, &remote_lo, &remote_hi)) {
      std::fprintf(stderr, "oblinfer-bench: error: --remote-layers takes LO-HI inside 0-%d, e.g. 0-19\n",
                   oblinfer::model::EXPERT_RESIDENCY_LAYERS - 1);
      return 2;
    }
    if (second_gpu < 0) {
      std::fprintf(stderr, "oblinfer-bench: error: --remote-layers needs --second-gpu\n");
      return 2;
    }
  }
  if (kv_split && second_gpu < 0) {
    std::fprintf(stderr, "oblinfer-bench: error: --kv-split needs --second-gpu (the device the 3 heads run on)\n");
    return 2;
  }
  if (expert_split < 0 || expert_split >= oblinfer::model::LAYER_EXPERTS) {
    std::fprintf(stderr, "oblinfer-bench: error: --expert-split must be in 1..%d (or 0/omitted)\n",
                 oblinfer::model::LAYER_EXPERTS - 1);
    return 2;
  }
  if (expert_split && second_gpu < 0) {
    std::fprintf(stderr, "oblinfer-bench: error: --expert-split needs --second-gpu (the device the second half "
                         "loads and runs on)\n");
    return 2;
  }
  if (expert_split && (remote_experts || !remote_layers.empty())) {
    std::fprintf(stderr, "oblinfer-bench: error: --expert-split and --remote-experts/--remote-layers are exclusive "
                         "(the latter move whole layers)\n");
    return 2;
  }
  if (kv_split && remote_experts) {
    std::fprintf(stderr, "oblinfer-bench: error: --kv-split with --remote-experts leaves no room for the KV shard; "
                         "use --remote-layers 0-19 or --expert-split\n");
    return 2;
  }
  if (kv_split && remote_layers.empty() && expert_split == 0) {
    std::fprintf(stderr, "oblinfer-bench: error: --kv-split needs --remote-layers or --expert-split (an expert "
                         "placement that leaves room for the KV shard)\n");
    return 2;
  }

  try {
    using Clock = std::chrono::steady_clock;
    if (cudaSetDevice(device) != cudaSuccess) throw std::runtime_error("failed to select --device " + std::to_string(device));
    cudaFree(nullptr);  // create the context before measuring the model's memory
    size_t free0 = 0, total = 0;
    cudaMemGetInfo(&free0, &total);
    const auto t0 = Clock::now();
    oblinfer::model::RuntimeOptions options;
    options.model_dir = model_dir;
    options.ablation = ablation;
    options.max_ctx = max_ctx;
    options.dense_fp8 = dense_fp8;
    options.kv_fp8 = kv_fp8;
    options.kv_seal_b = kv_seal_b;
    options.spec = spec;
    options.spec_threshold = float(spec_threshold);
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
    auto gen = oblinfer::model::make_generator(options);
    const double load_s = std::chrono::duration<double>(Clock::now() - t0).count();
    size_t free1 = 0;
    cudaMemGetInfo(&free1, &total);
    std::printf("load+capture %.1fs, GPU %.2f GB\n", load_s, double(free0 > free1 ? free0 - free1 : 0) / 1e9);
    std::fflush(stdout);
    if (!forced.empty()) {
      std::printf("%s\n", oblinfer::bench::run_forced(*gen, forced, temperature, forced_skip, forced_items, forced_trace, forced_free).c_str());
      return 0;
    }

    const auto fmt = oblinfer::text::ChatFormat::load(model_dir);
    const auto& tok = fmt.tokenizer();
    const std::vector<int32_t> stop = {*tok.token_id("<|content_model_end_sampling|>")};

    std::string json = "{";
    for (const auto& [name, prompt] : kPrompts) {
      if (long_prompt) break;
      oblinfer::text::ChatOptions chat;
      chat.reasoning_effort = effort;
      const nlohmann::ordered_json messages = nlohmann::ordered_json::array({{{"role", "user"}, {"content", prompt}}});
      const std::vector<int32_t> ids = fmt.render(messages, nlohmann::ordered_json(), chat).ids;
      std::vector<double> rates;
      oblinfer::model::GenerateStats st;
      for (int r = 0; r < runs; ++r) {
        std::vector<int32_t> out;
        oblinfer::model::Sampling sampling;
        sampling.temperature = float(temperature);
        sampling.seed = uint64_t(r);
        // every run stops at the end-of-turn token: tokens after it are not what a request generates (and
        // speculative decoding accepts few drafts there, which made later runs look slow)
        st = gen->generate(ids, tokens, sampling, std::span<const int32_t>(stop),
                           [&](std::span<const int32_t> t) {
                             out.insert(out.end(), t.begin(), t.end());
                             return true;
                           });
        rates.push_back((st.generated_tokens - 1) / st.decode_seconds);
        if (r == 0) {
          out.resize(std::min<size_t>(out.size(), 120));
          std::printf("--- %s: %s\n", name.c_str(), py_repr(tok.decode_lossy(out)).c_str());
          std::fflush(stdout);
        }
      }
      const double med = median(rates);
      std::string runs_json, runs_text;
      for (double x : rates) {
        runs_json += (runs_json.empty() ? "" : ", ") + py_float(x);
        char buf[64];
        std::snprintf(buf, sizeof buf, "%s%.1f", runs_text.empty() ? "" : ", ", x);
        runs_text += buf;
      }
      const std::string spec_json =
          spec ? "{\"rounds\": " + std::to_string(st.spec_rounds) + ", \"drafted\": " +
                     std::to_string(st.spec_drafted) + ", \"accepted\": " + std::to_string(st.spec_accepted) + "}"
               : "{}";
      if (json.size() > 1) json += ", ";
      json += "\"" + name + "\": {\"decode_tok_s\": " + py_float(med) + ", \"runs\": [" + runs_json +
              "], \"spec\": " + spec_json + "}";
      std::string spec_text;
      if (spec && st.spec_rounds) {
        char buf[96];
        std::snprintf(buf, sizeof buf, ", %.2f tokens/verify (last run)",
                      double(st.spec_accepted + st.spec_rounds) / st.spec_rounds);
        spec_text = buf;
      }
      std::printf("%s: decode %.1f tok/s (runs %s)%s\n", name.c_str(), med, runs_text.c_str(), spec_text.c_str());
      std::fflush(stdout);
    }
    if (long_prompt) {
      std::vector<int32_t> once;
      if (!long_file.empty()) {
        // --long-file: same-corpus rows vs external baselines (the bar harness calibrates identical
        // text through its own tokenizer; here the engine's). The encoded count IS the prompt when
        // the file is shorter than --long-prompt: cross-tokenizer counts land within ~0.2%, and the
        // exact-match row beats a padded approximation.
        std::ifstream fin(long_file, std::ios::binary);
        std::stringstream fs;
        fs << fin.rdbuf();
        once = tok.encode(fs.str(), /*special=*/true);
        if (once.empty()) {
          std::fprintf(stderr, "oblinfer-bench: --long-file %s encodes nothing\n", long_file.c_str());
          return 2;
        }
        if (int(once.size()) < long_prompt) {
          std::fprintf(stderr, "oblinfer-bench: note: --long-file gives %zu ids (asked %d); using the file\n",
                       once.size(), long_prompt);
          long_prompt = int(once.size());  // effective N = the file; no padding repeats
        }
      } else {
        std::ifstream in(__FILE__, std::ios::binary);
        std::stringstream source;
        source << in.rdbuf();
        once = tok.encode(source.str(), /*special=*/true);
        if (once.empty()) once.assign(256, 1);  // __FILE__ is missing when the binary is copied to another host
      }
      std::vector<int32_t> ids;
      while (int(ids.size()) < long_prompt) ids.insert(ids.end(), once.begin(), once.end());
      ids.resize(size_t(long_prompt));
      if (long_prompt + tokens > max_ctx) {
        std::fprintf(stderr, "oblinfer-bench: error: --long-prompt %d + --tokens %d exceeds --max-ctx %d\n",
                     long_prompt, tokens, max_ctx);
        return 2;
      }
      oblinfer::model::Sampling greedy;
      greedy.temperature = 0.0f;
      std::vector<int32_t> gen_ids;  // OBLINFER_BENCH_IDS=1: the greedy ids, for an exact A/B of a kernel change
      const oblinfer::model::GenerateStats st =
          gen->generate(ids, tokens, greedy, {}, [&](std::span<const int32_t> t) {
            gen_ids.insert(gen_ids.end(), t.begin(), t.end());
            return true;
          });
      const double prefill_s = double(ids.size()) / st.prefill_seconds;
      const double decode_s =
          st.decode_seconds > 0 && st.generated_tokens > 1 ? (st.generated_tokens - 1) / st.decode_seconds : 0;
      json += "\"depth\": {\"prompt\": " + std::to_string(ids.size()) + ", \"prefill_tok_s\": " + py_float(prefill_s) +
              ", \"generated\": " + std::to_string(st.generated_tokens) + ", \"decode_tok_s\": " + py_float(decode_s);
      if (spec) {
        json += ", \"spec\": {\"rounds\": " + std::to_string(st.spec_rounds) +
                ", \"accepted\": " + std::to_string(st.spec_accepted) + "}";
      }
      json += "}";
      std::printf("prefill %zu tokens: %.0f tok/s\n", ids.size(), prefill_s);
      std::printf("decode at %zu: %.1f tok/s (%d generated", ids.size(), decode_s, st.generated_tokens);
      if (spec && st.spec_rounds) {
        std::printf(", %.2f tokens/verify", double(st.spec_accepted + st.spec_rounds) / st.spec_rounds);
      }
      std::printf(")\n");
      if (std::getenv("OBLINFER_BENCH_IDS")) {
        std::printf("ids:");
        for (int32_t id : gen_ids) std::printf(" %d", id);
        std::printf("\n");
      }
      if (const char* pp = std::getenv("OBLINFER_BENCH_PROMPT_IDS")) {  // one int32 per token, little-endian
        if (std::FILE* f = std::fopen(pp, "wb")) {
          std::fwrite(ids.data(), sizeof(std::int32_t), ids.size(), f);
          std::fclose(f);
        }
      }
      std::fflush(stdout);
    }
    std::printf("%s}\n", json.c_str());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "oblinfer-bench: %s\n", e.what());
    return 1;
  }
}
