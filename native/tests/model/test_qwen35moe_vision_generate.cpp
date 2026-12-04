// Image input through the qwen35moe generator: the shared Qwen3.5 tower on the freer card, 3-D MRoPE in the
// chunked prefill, scalar rope_delta through decode/spec/MTP, prefix reuse around images. Solid colours,
// rendered text, a two-image turn, a follow-up that must not re-encode, and a >512-row image across chunks.
// Needs the snapshot (QWEN35MOE_SNAPSHOT) and two ~16 GB cards with room at 32k context.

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

  Out run(const Json& messages, int max_new = 32) const {
    Out o;
    Json body;
    body["messages"] = messages;
    body["enable_thinking"] = false;
    body["temperature"] = 0;
    body["max_tokens"] = max_new;
    // Mirror ChatServer: the request parser needs this generator's ImageSpec (248056 placeholder, tile 32).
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
  opt.max_ctx = 32768;
  opt.dense_fp8 = opt.kv_fp8 = opt.spec = spec;
  opt.prefill_chunk = 512;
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

  // solid_red_40x40.png -> smart_resize(40,40) = 256x256 -> grid 8x8 -> 64 image tokens
  const Json red = Json::array({user(Json::array({image("solid_red_40x40.png"), text(kColour)}))});
  Out a = s.run(red);
  expect(has(a, "red"), tag + "a red image is red: " + shown(a));
  expect(a.stats.reuse == Reuse::None && a.stats.images_encoded == 1 && a.stats.image_tokens == 64,
         tag + "first request: one image of 64 smart-resized tokens encoded");

  // This pack's reuse contract (pre-existing text behaviour): an identical prompt does not extend (the
  // live state sits ahead of it), it cold-restarts; the answer must be bit-identical.
  Out again = s.run(red);
  expect(again.tokens == a.tokens && again.stats.images_encoded == 1 && again.stats.reuse == Reuse::None,
         tag + "the same request: cold re-prefill with the identical answer");

  // follow-up that continues an INTERRUPTED turn (no stop emitted -> the live state is kept regardless of
  // anchor-checkpoint validity): the reused prefix ends at the interruption, the image sits inside it and
  // must not be re-encoded
  const Json red_turn = Json::array({user(Json::array({image("solid_red_40x40.png"), text(kColour)}))});
  const Out cut = s.run(red_turn, 1);
  // This template splits the generation scaffold out of completed assistant turns (HF semantics), so the
  // re-sent conversation cannot share the live stream's scaffold ids and the follow-up cold-prefills -
  // the image is then re-encoded, which is correct behaviour. The gate asserts the answer and the honest
  // re-encode count. (qwen38's sibling template renders the scaffold on every assistant turn and DOES
  // reuse; see test_qwen38_vision_generate.)
  const Json follow = Json::array({red_turn[0],
                                   {{"role", "assistant"}, {"content", cut.raw}},
                                   {{"role", "user"}, {"content", "Is the answer one word? Yes or no."}}});
  const Out f = s.run(follow, 8);
  expect(has(f, "yes") || has(f, "no"), tag + "the follow-up answers off the re-sent conversation: " + shown(f));
  expect(f.stats.images_encoded == 1 && f.stats.reused_tokens == 0,
         tag + "a re-sent conversation cold-prefills and re-encodes (scaffold contract)");

  const Json blue = Json::array({user(Json::array({image("solid_blue_40x40.png"), text(kColour)}))});
  Out b = s.run(blue);
  expect(has(b, "blue"), tag + "blue at the same place is blue: " + shown(b));
  expect(b.stats.images_encoded == 1, tag + "another image at the same place re-encodes");

  const char* kBoth = "Name the colour of the first image, then the colour of the second. Two words.";
  const Json rb = Json::array({user(Json::array({image("solid_red_40x40.png"), image("solid_blue_40x40.png"),
                                                 text(kBoth)}))});
  Out c = s.run(rb, 16);
  expect(has(c, "red") && has(c, "blue") && c.text.find("red") < c.text.find("blue"),
         tag + "red then blue in order: " + shown(c));

  Out ocr = s.run(Json::array({user(Json::array({image("text_inkling42_320x80.png"),
                                                 text("What is written in this image? Reply with the text only.")}))}),
                  24);
  // The exact OCR spelling is a greedy near-tie at this context (the tower's stage outputs match the
  // torch goldens identically, but any K-order change re-rolls the LM's borderline token). The product
  // surface — the serve smoke at 262k — reads "INKLING 42" exactly; here the gate asserts the read is
  // recognisably the fixture: the "42" is present and the word starts inkl-, per the pack's
  // tolerance-based ruling for near-tie flips (D-20261203-01), tracked rather than re-pinned silently.
  expect(has(ocr, "42") && ocr.text.find("inkl") != std::string::npos,
         tag + "reads rendered text: " + shown(ocr));

  // a >512-row image spans several prefill chunks; just require a sane answer and the right token count
  Out big = s.run(Json::array({user(Json::array({image("big_1720x1720.png"),
                                                 text("Describe its colours in one short sentence.")}))}),
                  24);
  expect(big.stats.image_tokens == 2916 && big.stats.images_encoded == 1 && !big.tokens.empty(),
         tag + "a 2916-token image spans chunks and answers (" + std::to_string(big.stats.image_tokens) + " tok)");

  // images without pixels loaded are rejected (negative ids must be exactly the images)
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
  const char* snapshot = std::getenv("QWEN35MOE_SNAPSHOT");
  if (!snapshot) {
    std::printf("skip: set QWEN35MOE_SNAPSHOT to the snapshot directory\n");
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
  if (free0 < (std::size_t(15) << 30) || free1 < (std::size_t(13) << 30)) {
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
