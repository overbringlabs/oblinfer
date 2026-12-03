// End-to-end: run the pack's inventory checker over the REAL LFM3 GGUFs on this box through the
// core reader. Needs the files (OBLINFER_LFM3_Q8_GGUF / OBLINFER_LFM3_NVFP4_GGUF, both present on
// turbo at /home/tisaak/models since 2026-11-29/30); skips cleanly without them.

#include "core/gguf.h"
#include "arch/lfm3/model/tensor_names.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                                   \
        }                                                                                 \
    } while (0)

using namespace oblinfer;

void check_file(const char* env, const char* label, std::size_t expect_tensors) {
    const char* path = std::getenv(env);
    if (!path) {
        std::fprintf(stderr, "SKIP %s: set %s\n", label, env);
        return;
    }
    GgufFile f(path);
    CHECK(f.tensors().size() == expect_tensors);

    std::vector<arch::lfm3::RawTensor> raw;
    raw.reserve(f.tensors().size());
    for (const auto& t : f.tensors()) {
        arch::lfm3::RawTensor r;
        r.name = t.name;
        r.ggml_type = static_cast<std::uint32_t>(t.type);
        r.rank = static_cast<int>(t.shape.size());
        for (std::size_t d = 0; d < t.shape.size() && d < 4; ++d) r.ne[d] = t.shape[d];
        raw.push_back(r);
    }
    const auto issues = arch::lfm3::check_inventory(raw);
    for (const auto& i : issues) std::fprintf(stderr, "  %s: %s\n", label, i.what.c_str());
    CHECK(issues.empty());
    std::fprintf(stderr, "%s: inventory clean (%zu tensors)\n", label, raw.size());
}

} // namespace

int main() {
    check_file("OBLINFER_LFM3_Q8_GGUF", "lfm3-q8", 287);
    check_file("OBLINFER_LFM3_NVFP4_GGUF", "lfm3-nvfp4", 431);
    if (failures) {
        std::fprintf(stderr, "FAILED: %d checks\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ALL PASS\n");
    return 0;
}
