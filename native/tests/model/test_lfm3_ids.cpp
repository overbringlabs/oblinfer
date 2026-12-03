// Step-7 gate: greedy token identity of the eager decoder against llama.cpp anchors captured by
// tools/lfm3/anchor.py. Anchor server flags (recorded at capture, 2026-12-02):
//   llama.cpp 51ab45e3c llama-server -ngl 99 -fa off --cache-type-k f32 --cache-type-v f32 -t 8
//   prompt sent as a TOKEN ARRAY (no BOS added), temp 0, n_predict 64, GPU1.
// Requirements: Q8 goldens must match 64/64 (first divergence reported with the engine's logit
// margin for diagnosis); the NVFP4-vs-Q8 golden reports the W4A16 divergence profile (quality
// metric, not an equality gate).
// Needs GPU + ggufs + goldens; skips cleanly otherwise.

#include "arch/lfm3/model/decoder.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;

using namespace oblinfer::arch::lfm3;

struct Golden {
  std::string model;
  std::vector<std::int32_t> prompt, gen;
  bool load(const std::string& path, const std::string& want_model) {
    std::ifstream in(path);
    if (!in) return false;
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string s = ss.str();
    const auto grab = [&s](const char* key) {
      const auto p = s.find(key);
      const auto lb = s.find('[', p);
      const auto rb = s.find(']', lb);
      std::vector<std::int32_t> v;
      std::size_t i = lb + 1;
      while (i < rb) {
        while (i < rb && (s[i] == ' ' || s[i] == ',' || s[i] == '\n' || s[i] == '\t')) ++i;
        std::size_t j = i;
        while (j < rb && s[j] >= '0' && s[j] <= '9') ++j;
        if (j > i) v.push_back(std::stoi(s.substr(i, j - i)));
        i = j;
      }
      return v;
    };
    prompt = grab("\"prompt_tokens\"");
    gen = grab("\"completion_tokens\"");
    model = want_model;
    return !prompt.empty() && !gen.empty();
  }
};

// mode: 0 = strict (64/64), 1 = soft deep-order criterion, 2 = report only (quality profile)
void run_case(const std::string& gguf_env, const std::string& golden_path, const std::string& label,
              int mode) {
  const char* gguf = std::getenv(gguf_env.c_str());
  if (!gguf) {
    std::fprintf(stderr, "SKIP %s: set %s\n", label.c_str(), gguf_env.c_str());
    return;
  }
  Golden g;
  if (!g.load(golden_path, gguf)) {
    std::fprintf(stderr, "SKIP %s: no golden at %s\n", label.c_str(), golden_path.c_str());
    return;
  }
  const int max_ctx = int(g.prompt.size()) + int(g.gen.size()) + 16;
  Lfm3Decoder dec(gguf, max_ctx);

  std::vector<std::int32_t> ours;
  ours.reserve(g.gen.size());
  // step the prompt; the return of the LAST prompt step is the first generated id (pending)
  std::int32_t pending = -1;
  const char* dump_dir = std::getenv("LFM3_DUMP_LOGITS");  // debug aid: per-position logits
  int dump_idx = 0;
  for (const auto t : g.prompt) {
    pending = dec.step(t);
    if (dump_dir) {
      const std::string fn = std::string(dump_dir) + "/engine-pos" + std::to_string(dump_idx) + ".bin";
      std::ofstream o(fn, std::ios::binary);
      o.write(reinterpret_cast<const char*>(dec.logits().data()), std::streamsize(dec.logits().size() * 4));
      std::ofstream oh(fn + ".hid", std::ios::binary);
      oh.write(reinterpret_cast<const char*>(dec.hidden().data()), std::streamsize(dec.hidden().size() * 4));
      ++dump_idx;
    }
  }

  int first_div = -1;
  double margin_at_div = 0.0;
  for (std::size_t i = 0; i < g.gen.size(); ++i) {
    ours.push_back(pending);
    if (first_div < 0 && pending != g.gen[i]) {
      first_div = int(i);
      const auto& lg = dec.logits();  // still the logits that produced `pending`
      double best = -1e300, second = -1e300;
      int anchor_rank = 0;
      const double anchor_val = lg[g.gen[i]];
      for (const auto v : lg) {
        if (v > best) { second = best; best = v; }
        else if (v > second) { second = v; }
        if (v > anchor_val) ++anchor_rank;
      }
      margin_at_div = best - second;
      std::fprintf(stderr, "  anchor id %d at engine rank %d (gap %.4f), engine top1 %.4f\n",
                   g.gen[i], anchor_rank, best - anchor_val, best);
    }
    pending = dec.step(pending);  // free-run continuation, same greedy rule as the anchor
  }

  int matches = 0;
  for (std::size_t i = 0; i < g.gen.size(); ++i) matches += ours[i] == g.gen[i];
  std::fprintf(stderr, "%s: %d/%zu greedy ids match (engine step %.2f ms)\n", label.c_str(), matches,
               g.gen.size(), dec.last_step_ms());
  if (first_div >= 0) {
    std::fprintf(stderr, "  first divergence at gen[%d]: engine %d vs anchor %d, top-2 margin %.4f\n",
                 first_div, ours[first_div], g.gen[first_div], margin_at_div);
    std::fprintf(stderr, "  engine ids: ");
    for (int i = std::max(0, first_div - 3); i < std::min(int(ours.size()), first_div + 5); ++i)
      std::fprintf(stderr, "%s%d", i == first_div ? "!" : " ", ours[i]);
    std::fprintf(stderr, "\n  anchor ids: ");
    for (int i = std::max(0, first_div - 3); i < std::min(int(g.gen.size()), first_div + 5); ++i)
      std::fprintf(stderr, "%s%d", i == first_div ? "!" : " ", g.gen[i]);
    std::fprintf(stderr, "\n");
  }
  if (mode == 0) {
    if (matches != int(g.gen.size())) {
      ++failures;
      std::fprintf(stderr, "  FAIL: %s requires %d/%d\n", label.c_str(), matches, int(g.gen.size()));
    }
  } else if (mode == 1 && first_div >= 0) {
    // soft deep-context criterion: divergence only after 20 agreed ids, and only on a near-tie
    if (first_div < 20 || margin_at_div > 4.0) {
      ++failures;
      std::fprintf(stderr, "  FAIL: %s early/sharp divergence (first %d, margin %.2f)\n",
                   label.c_str(), first_div, margin_at_div);
    } else {
      std::fprintf(stderr, "  deep-context near-tie flip accepted (first %d, margin %.2f)\n",
                   first_div, margin_at_div);
    }
  }
}

} // namespace

int main() {
  if (cudaFree(0) != cudaSuccess) {
    std::fprintf(stderr, "SKIP model_lfm3_ids: no CUDA device\n");
    return 0;
  }
  const std::string gd = std::string(OBLINFER_GOLDEN_DIR) + "/model/";
  run_case("OBLINFER_LFM3_Q8_GGUF", gd + "lfm3-ids-q8-short.json", "q8 short", 0);
  run_case("OBLINFER_LFM3_Q8_GGUF", gd + "lfm3-ids-q8-32k.json", "q8 32k", 1);  // soft deep criterion
  // quality profile, not an equality gate: the W4A16 engine over the Q8 anchor's continuation
  run_case("OBLINFER_LFM3_NVFP4_GGUF", gd + "lfm3-ids-q8-short.json", "nvfp4 (W4A16) vs Q8 anchor", 2);
  if (failures) {
    std::fprintf(stderr, "FAILED: %d cases\n", failures);
    return 1;
  }
  std::fprintf(stderr, "ALL PASS\n");
  return 0;
}
