// Image input through the qwen38 generator (DaisyRose / Qwen3.6-27B): shared Qwen3.5 tower (out_hidden
// 5120), MRoPE chunk prefill, scalar rope_delta through graphed decode and the MTP spec loop, prefix reuse
// around images, multi-chunk images. Needs QWEN38_SNAPSHOT and two sm_120 cards with room (~22.5 GB).

#include "common/test_util.h"
#include "oblinfer/generator.h"
#include "serve/openai.h"
#include "text/chat.h"

#include <httplib.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace oblinfer::model;
using Json = nlohmann::ordered_json;
namespace fs = std::filesystem;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
  failures += !ok;
}

std::string data_uri(const std::string& fixture) {
  const fs::path path = fs::path(OBLINFER_GOLDEN_DIR) / "vision" / "fixtures" / fixture;
  std::ifstream in(path, std::ios::binary);
  const std::string bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  return "data:image/png;base64," + httplib::detail::base64_encode(bytes);
}

Json image(const std::string& fixture) { return {{"type", "image_url"}, {"image_url", {{"url", data_uri(fixture)}}}}; }
Json text(const std::string& t) { return {{"type", "text"}, {"text", t}}; }
Json user(Json content) { return {{"role", "user"}, {"content", std::move(content)}}; }

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return s;
}

struct Out {
  std::vector<std::int32_t> tokens;
  std::string text;  // lower case for matching
  std::string raw;   // exactly what the model produced (for the follow-up turn's assistant content)
  GenerateStats stats;
  oblinfer::serve::ChatRequest request;
};

struct Session {
  const oblinfer::text::ChatFormat& fmt;
  Generator& gen;
  int max_ctx;

  Out run(Json messages, int max_new = 32) const {
    Out o;
    Json body;
    body["messages"] = messages;
    body["enable_thinking"] = false;
    body["temperature"] = 0;
    body["max_tokens"] = max_new;
    // Mirror ChatServer: the request parser needs this generator's ImageSpec (248056, tile 32).
    oblinfer::serve::ImageOptions images;
    images.spec = gen.image_spec();
    o.request = oblinfer::serve::parse_request(body, fmt, max_ctx, Sampling{}, images);
    Sampling greedy;
    greedy.temperature = 0.f;
    o.stats = gen.generate(Prompt{o.request.prompt_ids, o.request.images}, o.request.max_new_tokens, greedy,
                           fmt.stop_ids(), [&](std::span<const std::int32_t> t) {
                             o.tokens.insert(o.tokens.end(), t.begin(), t.end());
                             return true;
                           });
    o.raw = fmt.tokenizer().decode(o.tokens);
    o.text = lower(o.raw);
    return o;
  }
};

bool has(const Out& o, const char* word) { return o.text.find(word) != std::string::npos; }

std::string shown(const Out& o) {
  std::string s = o.text.substr(0, 120);
  std::replace(s.begin(), s.end(), '\n', ' ');
  return "\"" + s + "\"";
}

const char* kColour = "What colour is this image? Answer with one word.";

void exercise(const oblinfer::text::ChatFormat& fmt, const fs::path& dir, bool spec) {
  RuntimeOptions opt;
  opt.model_dir = dir;
  opt.max_ctx = 65536;  // fits the 2x16 GB pair with the tower resident
  opt.spec = spec;
  opt.vision = true;
  auto gen = make_generator(opt);
  expect(gen->supports_images(), (spec ? "[spec] " : "[plain] ") + std::string("the generator takes images"));
  const ImageSpec is = gen->image_spec();
  expect(is.placeholder_token_id == 248056 && is.tile_size == 32 && is.max_tokens_cap == 16384 &&
             is.min_pixels == 65536 && is.max_pixels == 16777216 &&
             is.resize_mode == ImageResizeMode::Qwen3SmartBicubic,
         (spec ? "[spec] " : "[plain] ") + std::string("image spec: 248056, tile 32, HF pixel bounds"));
  const Session s{fmt, *gen, opt.max_ctx};
  const std::string tag = spec ? "[spec] " : "[plain] ";

  const Out a = s.run(Json::array({user(Json::array({image("solid_red_40x40.png"), text(kColour)}))}));
  expect(has(a, "red"), tag + "a red image is red: " + shown(a));
  expect(a.stats.reuse == Reuse::None && a.stats.images_encoded == 1 && a.stats.image_tokens == 64,
         tag + "first request: one image of 64 smart-resized tokens encoded");

  const Out b = s.run(Json::array({user(Json::array({image("solid_blue_40x40.png"), text(kColour)}))}));
  expect(has(b, "blue"), tag + "blue at the same place is blue: " + shown(b));

  const char* kBoth = "Name the colour of the first image, then the colour of the second. Two words.";
  const Out c = s.run(Json::array({user(Json::array({image("solid_red_40x40.png"), image("solid_blue_40x40.png"),
                                                     text(kBoth)}))}),
                      16);
  expect(has(c, "red") && has(c, "blue") && c.text.find("red") < c.text.find("blue"),
         tag + "red then blue in order: " + shown(c));

  const Out ocr = s.run(Json::array({user(Json::array({image("text_inkling42_320x80.png"),
                                                       text("What is written in this image? Reply with the text only.")}))}),
                        24);
  expect(has(ocr, "inkling") && has(ocr, "42"), tag + "reads rendered text: " + shown(ocr));

  // This pack's reuse contract: a turn that emitted its stop token invalidates the live state (committed
  // verify rows run ahead of the emitted stream), so the follow-up continues an INTERRUPTED turn: cut the
  // red reply at its first word (no stop emitted), then extend with the assistant prefix + new question.
  // The reused prefix ends at the interruption, the image sits inside it, and must not be re-encoded.
  const Json red_turn = Json::array({user(Json::array({image("solid_red_40x40.png"), text(kColour)}))});
  const Out cut = s.run(red_turn, 1);
  // This template renders the think scaffold for EVERY assistant turn (preserve_thinking is undefined),
  // so the live stream (prompt + scaffold + reply) continues exactly where the reply ended: the
  // follow-up's assistant content is the plain reply and the ids re-tokenize identically - the image
  // sits inside the reused prefix and must not be encoded again.
  const Json follow = Json::array({red_turn[0],
                                   {{"role", "assistant"}, {"content", cut.raw}},
                                   {{"role", "user"}, {"content", "Is the answer one word? Yes or no."}}});
  const Out f = s.run(follow, 8);
  expect(f.stats.images_encoded == 0 && f.stats.reused_tokens >= int(cut.request.prompt_ids.size()),
         tag + "a mid-turn follow-up does not re-encode (" + std::to_string(f.stats.reused_tokens) + " reused)");

  // a 2916-token image spans several 512-row chunks
  const Out big = s.run(Json::array({user(Json::array({image("big_1720x1720.png"),
                                                       text("Describe its colours in one short sentence.")}))}),
                        24);
  expect(big.stats.image_tokens == 2916 && big.stats.images_encoded == 1 && !big.tokens.empty(),
         tag + "a 2916-token image spans chunks and answers");

  bool rejected = false;
  try {
    std::vector<std::int32_t> ids = a.request.prompt_ids;
    gen->generate(Prompt{ids, {}}, 4, Sampling{}, {}, [](std::span<const std::int32_t>) { return true; });
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, tag + "image token ids without their images are rejected");
}

}  // namespace

int main() {
  if (oblinfer::test::skip_without_gpu()) return oblinfer::test::kSkip;
  const char* snapshot = std::getenv("QWEN38_SNAPSHOT");
  if (!snapshot) {
    std::printf("skip: set QWEN38_SNAPSHOT to the snapshot directory\n");
    return oblinfer::test::kSkip;
  }
  const fs::path dir = snapshot;
  if (!fs::exists(dir / "chat_template.jinja") && !fs::exists(dir / "tokenizer_config.json")) {
    std::printf("skip: no checkpoint at %s\n", dir.c_str());
    return oblinfer::test::kSkip;
  }
  std::size_t free0 = 0, total = 0, free1 = 0;
  OBLINFER_TEST_CUDA(cudaSetDevice(0));
  OBLINFER_TEST_CUDA(cudaMemGetInfo(&free0, &total));
  cudaSetDevice(1);
  cudaMemGetInfo(&free1, &total);
  cudaSetDevice(0);
  if (free0 < (std::size_t(13) << 30) || free1 < (std::size_t(11) << 30)) {
    std::printf("skip: %zu / %zu MiB free on the two cards (a server is holding them)\n", free0 >> 20, free1 >> 20);
    return oblinfer::test::kSkip;
  }
  const oblinfer::text::ChatFormat fmt = oblinfer::text::ChatFormat::load(dir);
  exercise(fmt, dir, /*spec=*/true);
  exercise(fmt, dir, /*spec=*/false);
  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
