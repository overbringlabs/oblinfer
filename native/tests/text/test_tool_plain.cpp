// Plain-mode (Qwen-family) tool calls: a checkpoint whose tokenizer carries `<tool_call>` /
// `</tool_call>` but no Inkling response grammar must parse the Qwen body
// `<tool_call>{"name":…,"arguments":{…}}</tool_call>` into the same OpenAI deltas as Inkling's
// `<|content_invoke_tool_json|>`. The model directory is synthetic (Inkling's tokenizer plus the two
// added tokens and a plain template), so the test runs without a Qwen checkpoint.
#include "text/chat.h"
#include "text_test.h"

#include <filesystem>
#include <fstream>

using namespace oblinfer::text;
using Json = nlohmann::ordered_json;

namespace {

constexpr int kOpen = 200100, kClose = 200101;

// A model dir whose tokenizer is Inkling's minus its message grammar, plus `<tool_call>` / `</tool_call>`
// and `<|im_end|>`; the template has no Inkling grammar either, so ChatFormat::load selects plain mode.
std::filesystem::path plain_model_dir() {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "oblinfer-plain-tool-test";
  std::filesystem::create_directories(dir);
  const std::filesystem::path src = test::model_dir();
  Json tok = Json::parse(std::ifstream(src / "tokenizer.json", std::ios::binary));
  const std::vector<std::string> drop = {"<|message_model|>", "<|message_user|>", "<|message_system|>",
                                         "<|message_tool|>",  "<|content_text|>",   "<|content_thinking|>",
                                         "<|content_image|>", "<|content_xml|>",    "<|content_tool_error|>",
                                         "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>",
                                         "<|content_model_end_sampling|>", "<|end_message|>"};
  Json filtered = Json::array();
  for (const Json& t : tok.at("added_tokens")) {
    const std::string c = t.at("content").get<std::string>();
    if (std::find(drop.begin(), drop.end(), c) == drop.end()) filtered.push_back(t);
  }
  tok["added_tokens"] = std::move(filtered);
  struct Added { int id; const char* content; };
  for (const Added a : {Added{kOpen, "<tool_call>"}, Added{kClose, "</tool_call>"}, Added{200102, "<|im_end|>"}}) {
    tok["added_tokens"].push_back({{"id", a.id},
                                   {"content", a.content},
                                   {"single_word", false},
                                   {"lstrip", false},
                                   {"rstrip", false},
                                   {"normalized", false},
                                   {"special", true}});
  }
  std::ofstream(dir / "tokenizer.json", std::ios::binary) << tok.dump();
  std::ofstream(dir / "chat_template.jinja", std::ios::binary)
      << "{%- for m in messages -%}{{ m.role }}: {{ m.content }}{%- endfor -%}";
  return dir;
}

std::string decode(const ChatFormat& fmt, const std::vector<Delta>& ds) {
  std::string text;
  for (const Delta& d : ds) text += d.content + d.reasoning_content;
  return text;
}

}  // namespace

int main() {
  const std::filesystem::path src = test::model_dir();
  if (src.empty()) return test::kSkip;
  const std::filesystem::path dir = plain_model_dir();
  const ChatFormat fmt = ChatFormat::load(dir);
  test::Checker c;

  // plain mode is selected (no Inkling message grammar) and the tool tags are known
  c.expect(fmt.no_thinking_prefill().empty(), "plain mode has no Inkling prefill");
  const std::vector<int32_t> open = fmt.tokenizer().encode("<tool_call>", true);
  const std::vector<int32_t> close = fmt.tokenizer().encode("</tool_call>", true);
  c.expect(open.size() == 1 && open[0] == kOpen, "tool_call open is one added token");
  c.expect(close.size() == 1 && close[0] == kClose, "tool_call close is one added token");

  const std::vector<int32_t> im_end = fmt.tokenizer().encode("<|im_end|>", true);
  const auto run = [&](const std::string& body, std::vector<Delta>& out) {
    std::vector<int32_t> ids = fmt.tokenizer().encode(body, true);
    ids.insert(ids.end(), im_end.begin(), im_end.end());
    StreamParser p = fmt.parser({}, {}, [] { return "call_x"; });
    for (const int32_t t : ids) {
      const std::vector<Delta> ds = p.feed(t);
      out.insert(out.end(), ds.begin(), ds.end());
    }
    const std::vector<Delta> fin = p.finish();
    out.insert(out.end(), fin.begin(), fin.end());
    return p.result();
  };

  // the canonical Qwen body, with text before and after it
  {
    std::vector<Delta> ds;
    const Completion r = run("before <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}} "
                             "</tool_call> after",
                             ds);
    c.expect(r.tool_calls.size() == 1, "one tool call parsed");
    if (r.tool_calls.size() == 1) {
      c.expect(r.tool_calls[0].name == "get_weather", "name from the body");
      c.expect(r.tool_calls[0].arguments == "{\"city\":\"Paris\"}", "arguments from the body");
      c.expect(r.tool_calls[0].id == "call_x", "id from the factory");
    }
    c.expect(r.finish_reason == "tool_calls", "finish_reason tool_calls");
    c.expect(decode(fmt, ds) == "before  after", "text around the call streams as content");
  }

  // two calls in one turn, each with its own index
  {
    std::vector<Delta> ds;
    const Completion r = run("<tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call>"
                             "<tool_call>{\"name\":\"b\",\"arguments\":{\"q\":1}}</tool_call>",
                             ds);
    c.expect(r.tool_calls.size() == 2, "two tool calls parsed");
    if (r.tool_calls.size() == 2) {
      c.expect(r.tool_calls[0].name == "a" && r.tool_calls[0].arguments == "{}", "first call");
      c.expect(r.tool_calls[1].name == "b" && r.tool_calls[1].arguments == "{\"q\":1}", "second call");
    }
  }

  // the XML body (the Qwen templates whose tool_call_format defaults to "xml"): one parameter per
  // argument, the value the text between the tags, surrounding text kept as content
  const std::string close_param = "</" + std::string("parameter>");
  const std::string close_fn = "</" + std::string("function>");
  {
    std::vector<Delta> ds;
    const std::string body = "before <tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n" +
                             close_param + "\n" + close_fn + "\n</tool_call> after";
    const Completion r = run(body, ds);
    c.expect(r.tool_calls.size() == 1 && r.tool_calls[0].name == "get_weather", "XML name");
    c.expect(r.tool_calls.size() == 1 && r.tool_calls[0].arguments == "{\"city\":\"Paris\"}", "XML arguments");
    c.expect(r.finish_reason == "tool_calls", "XML finish_reason");
    c.expect(decode(fmt, ds) == "before  after", "XML surrounding text");
  }

  // two XML parameters, and a value spanning lines
  {
    std::vector<Delta> ds;
    const std::string body = "<tool_call><function=f><parameter=a>1" + close_param + "<parameter=b>two\nlines" +
                             close_param + close_fn + "</tool_call>";
    const Completion r = run(body, ds);
    c.expect(r.tool_calls.size() == 1 && r.tool_calls[0].arguments == "{\"a\":\"1\",\"b\":\"two\\nlines\"}",
             "XML two parameters");
  }

  // a noncanonical body (the prefix does not match, so nothing has streamed) with a non-object
  // `arguments` is dropped rather than shipped
  {
    std::vector<Delta> ds;
    const Completion r = run("<tool_call>{\"arguments\":[1,2],\"name\":\"f\"}</tool_call>", ds);
    c.expect(r.tool_calls.empty() && r.finish_reason == "stop", "non-object arguments dropped");
  }

  // a body that is not a JSON object is dropped, not shipped as arguments
  {
    std::vector<Delta> ds;
    const Completion r = run("<tool_call>{\"name\": broken</tool_call>", ds);
    c.expect(r.tool_calls.empty() && r.finish_reason == "stop", "non-JSON body dropped");
  }

  // no tool tags at all: ordinary text, unchanged plain behaviour
  {
    std::vector<Delta> ds;
    const Completion r = run("just text", ds);
    c.expect(r.tool_calls.empty() && r.content == "just text" && r.finish_reason == "stop", "plain text");
  }

  std::filesystem::remove_all(dir);
  return c.finish("text_tool_plain");
}