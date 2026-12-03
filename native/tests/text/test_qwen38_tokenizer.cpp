// Qwen3.8 (Qwen3 tokenizer, cl100k-lineage split + NFC normalizer): goldens from tokenizers 0.23.3
// encode(text, add_special_tokens=False) on the published DaisyRose tokenizer.json. Needs
// QWEN38_TOKENIZER_JSON pointing at the file (or QWEN38_SNAPSHOT); skips otherwise.
#include "text/tokenizer.h"
#include "text_test.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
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

std::string read_all(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
}  // namespace

int main() {
  std::filesystem::path file;
  if (const char* j = std::getenv("QWEN38_TOKENIZER_JSON")) file = j;
  else if (const char* d = std::getenv("QWEN38_SNAPSHOT")) file = std::filesystem::path(d) / "tokenizer.json";
  if (file.empty() || !std::filesystem::exists(file)) {
    std::printf("skip: QWEN38_TOKENIZER_JSON/QWEN38_SNAPSHOT missing\n");
    return oblinfer::text::test::kSkip;
  }
  const Tokenizer tok = Tokenizer::from_json(read_all(file));

  // Goldens: tokenizers 0.23.3, add_special_tokens=False, DaisyRose-27B-NVFP4 tokenizer.json.
  const std::vector<Case> cases = {
      {"I don't like 3.14 — café ÅΩ ½\nNewline\t tab 1234567890",
       {40, 1459, 914, 1040, 220, 18, 13, 16, 19, 1892, 50203, 76533, 169189, 220, 25229, 198, 3446, 1021, 197, 5474, 220, 16, 17, 18, 19, 20, 21, 22, 23, 24, 15}},
      {"HelloWorld FooBAR aB12 camelCase X9y",
       {9419, 9833, 32320, 31970, 264, 33, 16, 17, 47502, 4068, 1543, 24, 88}},
      {"func main() { fmt.Println(\"x\"); } // note\n",
       {2739, 1822, 363, 313, 8611, 12063, 437, 87, 4876, 333, 434, 5020, 198}},
      {"écombining vs é precomposed",
       {933, 21200, 5562, 5972, 3825, 829, 89538}},
      {"rock'n'roll 'start end' a''b",
       {19896, 42336, 6, 1065, 359, 2388, 809, 6, 264, 4456, 65}},
      {"  double  spaces\t\there   ",
       {220, 1923, 220, 12258, 197, 197, 6527, 262}},
      {"Привет \U00004f60\U0000597dمرحبا",
       {51844, 26125, 7921, 220, 109266, 148739, 28850, 150027}},
      {"a  b \n c\U0000000d\nd",
       {64, 220, 292, 695, 272, 317, 67}},
      {"version 1.2.3-build.45",
       {4225, 220, 16, 13, 17, 13, 18, 31086, 13, 19, 20}},
      {"emoji \U0001f600 test \U0001d518 math",
       {36280, 87209, 1228, 78449, 242, 246, 6673}},
      {"Name the capital of France in one word.",
       {657, 279, 6511, 314, 9338, 303, 799, 3299, 13}},
      {"The capital of France is Paris. Its country is France.",
       {760, 6511, 314, 9338, 369, 11751, 13, 11116, 3046, 369, 9338, 13}},
      {"And its country, one word.",
       {2939, 1141, 3046, 11, 799, 3299, 13}},
      {"Name an Italian city famous for its leaning tower, one word.",
       {657, 449, 14382, 3177, 10919, 364, 1141, 46736, 20618, 11, 799, 3299, 13}},
      {"semi;colon:colon comma, mix??? !!!...",
       {83608, 26, 74197, 25, 74197, 30644, 11, 6311, 31921, 31780, 1076}},
  };
  Checker c;
  for (const Case& e : cases) {
    const auto ids = tok.encode(e.text, false);
    bool eq = ids.size() == e.ids.size();
    for (std::size_t i = 0; eq && i < e.ids.size(); ++i) {
      if (ids[i] != e.ids[i]) {
        eq = false;
        std::printf("  first diff at %zu: got %d want %d in %s\n", i, ids[i], e.ids[i], test::show(e.text).c_str());
      }
    }
    c.expect(eq, std::string("encode ") + test::show(e.text) + " (" + std::to_string(ids.size()) + " vs " +
                              std::to_string(e.ids.size()) + " ids)");
  }
  return c.finish("text_qwen38_tokenizer");
}
