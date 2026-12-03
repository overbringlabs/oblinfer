// Nemotron-H tokenizer: the o200k-style split without contractions and with single-digit pieces. Needs
// NEMOTRON_H_SNAPSHOT points at the Lightning snapshot; skips otherwise.
#include "text/chat.h"
#include "text/tokenizer.h"
#include "text_test.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

using namespace oblinfer::text;
using oblinfer::text::test::Checker;

namespace {

struct Case {
  const char* text;
  std::vector<int32_t> ids;
};

}  // namespace

int main() {
  const char* dir = std::getenv("NEMOTRON_H_SNAPSHOT");
  if (dir == nullptr || !std::filesystem::exists(std::filesystem::path(dir) / "tokenizer.json")) {
    std::printf("skip: NEMOTRON_H_SNAPSHOT has no tokenizer.json\n");
    return oblinfer::text::test::kSkip;
  }
  std::optional<Tokenizer> tok;
  try {
    tok = Tokenizer::load(dir);
  } catch (const std::exception& e) {
    std::printf("FAIL load: %s\n", e.what());
    return 1;
  }

  // Goldens from tokenizers 0.23.3 encode(text, add_special_tokens=False) on the published tokenizer.json.
  const std::vector<Case> cases = {
      {"The quick brown fox jumps over the lazy dog.",
       {1784, 7586, 22980, 94137, 72993, 2136, 1278, 42757, 10575, 1046}},
      {"It's 2026 and we're testing 1,234,567 tokens!",
       {2757, 1681, 1032, 1050, 1048, 1050, 1054, 1321, 1729, 6185, 10418, 1032, 1049,
        1044, 1050, 1051, 1052, 1044, 1053, 1054, 1055, 34421, 1033}},
      {"def f(x):\n    return x + 1\n", {3149, 1284, 4790, 3640, 1293, 1850, 2460, 1867, 1032, 1049, 1010}},
      {"日本語のテスト 12345", {10008, 15199, 2439, 7282, 13854, 1032, 1049, 1050, 1051, 1052, 1053}},
      {"a  b\tc\n\nd", {1097, 1032, 1289, 6622, 1267, 1100}},
      {"don't can't won't", {21797, 2405, 1710, 2405, 4552, 2405}},
  };
  Checker c;
  for (const Case& e : cases) {
    const auto ids = tok->encode(e.text, false);
    c.expect(ids == e.ids, std::string("encode ") + test::show(e.text) + " got " + std::to_string(ids.size()) + " ids");
  }

  try {
    const ChatFormat fmt = ChatFormat::load(dir);
    const auto stop = tok->token_id("<|im_end|>");
    const auto stops = fmt.stop_ids();
    c.expect(stop.has_value(), "tokenizer has <|im_end|>");
    c.expect(stop && std::find(stops.begin(), stops.end(), *stop) != stops.end(), "stop ids include <|im_end|>");
    auto generated = tok->encode("Hello", false);
    if (stop) generated.push_back(*stop);
    const Completion done = fmt.parse(generated);
    c.expect(done.content == "Hello", "plain completion content got '" + done.content + "'");
    c.expect(done.finish_reason == "stop", "plain completion finish reason");
  } catch (const std::exception& e) {
    c.expect(false, std::string("chat load: ") + e.what());
  }
  return c.finish("text_nemotron_tokenizer");
}
