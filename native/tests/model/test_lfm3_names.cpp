// Host tests for the lfm3 GGUF name grammar and inventory checker: classify round-trips over every
// grammar shape, and check_inventory accepts a synthetic complete file (both quant regimes) and
// rejects the broken variants the loader must never see.

#include "arch/lfm3/model/tensor_names.h"
#include "arch/lfm3/model/model_data.h"

#include <cstdio>
#include <deque>
#include <span>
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

using namespace oblinfer::arch::lfm3;

RawTensor make(std::string name, std::uint32_t type, std::initializer_list<std::int64_t> ne) {
    RawTensor t;
    t.name = std::move(name);
    t.ggml_type = type;
    int i = 0;
    for (auto d : ne) t.ne[i++] = d;
    t.rank = i;
    return t;
}

// Names live in a deque: element addresses are stable across push_back, so every RawTensor view
// stays valid for the Builder's lifetime. Builders are held in locals, never temporaries.
struct Builder {
    std::deque<std::string> names;
    std::vector<RawTensor> out;

    void add(std::string name, std::uint32_t type, std::initializer_list<std::int64_t> ne) {
        names.push_back(std::move(name));
        RawTensor t;
        t.name = names.back();
        t.ggml_type = type;
        int i = 0;
        for (auto d : ne) t.ne[i++] = d;
        t.rank = i;
        out.push_back(t);
    }

    std::span<const RawTensor> view() const { return out; }
};

// A whole valid file: Q8 everywhere, or FFN-nvfp4 (with scale triples) when nvfp4_ffn.
Builder full_file(bool nvfp4_ffn) {
    Builder b;
    b.add("token_embd.weight", GGML_Q8_0, {HIDDEN, VOCAB});
    b.add("output_norm.weight", GGML_F32, {HIDDEN});
    b.add("rope_freqs.weight", GGML_F32, {HEAD_DIM / 2});
    for (int l = 0; l < LAYERS; ++l) {
        const auto p = "blk." + std::to_string(l) + ".";
        b.add(p + "attn_norm.weight", GGML_F32, {HIDDEN});
        b.add(p + "ffn_norm.weight", GGML_F32, {HIDDEN});
        b.add(p + "post_attention_norm.weight", GGML_F32, {HIDDEN});
        b.add(p + "post_ffw_norm.weight", GGML_F32, {HIDDEN});
        if (is_conv_layer(l)) {
            b.add(p + "shortconv.conv.weight", GGML_F32, {CONVK, HIDDEN});
            b.add(p + "shortconv.in_proj.weight", GGML_Q8_0, {HIDDEN, CONV_INNER});
            b.add(p + "shortconv.out_proj.weight", GGML_Q8_0, {HIDDEN, HIDDEN});
        } else {
            b.add(p + "attn_q.weight", GGML_Q8_0, {HIDDEN, HEADS * HEAD_DIM});
            b.add(p + "attn_k.weight", GGML_Q8_0, {HIDDEN, KV_HEADS * HEAD_DIM});
            b.add(p + "attn_v.weight", GGML_Q8_0, {HIDDEN, KV_HEADS * HEAD_DIM});
            b.add(p + "attn_output.weight", GGML_Q8_0, {HIDDEN, HIDDEN});
            b.add(p + "attn_gate.weight", GGML_Q8_0, {HIDDEN, GATE_HEADS});
            b.add(p + "attn_q_norm.weight", GGML_F32, {HEAD_DIM});
            b.add(p + "attn_k_norm.weight", GGML_F32, {HEAD_DIM});
        }
        for (const char* proj : {"ffn_gate", "ffn_up", "ffn_down"}) {
            const std::string w = p + proj + ".weight";
            // File truth (innermost first): gate/up ne = {HIDDEN, FFN}, down ne = {FFN, HIDDEN}.
            const bool down = std::string(proj) == "ffn_down";
            if (nvfp4_ffn) {
                b.add(w, GGML_NVFP4, down ? std::initializer_list<std::int64_t>{FFN, HIDDEN}
                                          : std::initializer_list<std::int64_t>{HIDDEN, FFN});
                b.add(p + std::string(proj) + ".scale", GGML_F32, {1});
                b.add(p + std::string(proj) + ".input_scale", GGML_F32, {1});
            } else {
                b.add(w, GGML_Q8_0, down ? std::initializer_list<std::int64_t>{FFN, HIDDEN}
                                         : std::initializer_list<std::int64_t>{HIDDEN, FFN});
            }
        }
    }
    return b;
}

void test_classify() {
    CHECK(classify("token_embd.weight")->role == Role::TokEmb);
    CHECK(classify("output_norm.weight")->role == Role::OutNorm);
    CHECK(classify("rope_freqs.weight")->role == Role::RopeFreqs);
    CHECK(classify("blk.3.shortconv.conv.weight")->layer == 3);
    CHECK(classify("blk.23.attn_output.weight")->role == Role::AttnO);
    CHECK(classify("blk.0.ffn_up.scale")->role == Role::Scale);
    CHECK(classify("blk.0.ffn_down.input_scale")->role == Role::InputScale);
    CHECK(classify("blk.24.attn_q.weight") == std::nullopt);   // out of range
    CHECK(classify("blk.-1.attn_q.weight") == std::nullopt);   // not numeric
    CHECK(classify("blk.1.attn_x.weight") == std::nullopt);    // unknown rest
    CHECK(classify("blocks.1.attn_q.weight") == std::nullopt); // wrong prefix
    CHECK(classify("output.weight") == std::nullopt);          // tied model: must not exist
}

void test_inventory_ok() {
    Builder q8 = full_file(false);
    for (const auto& i : check_inventory(q8.view())) std::fprintf(stderr, "  q8: %s\n", i.what.c_str());
    CHECK(check_inventory(q8.view()).empty());
    Builder fp4 = full_file(true);
    for (const auto& i : check_inventory(fp4.view())) std::fprintf(stderr, "  fp4: %s\n", i.what.c_str());
    CHECK(check_inventory(fp4.view()).empty());
}

void test_inventory_rejects() {
    {  // missing ffn role
        Builder b = full_file(false);
        b.out.pop_back();  // last name is blk.23.ffn_down.weight
        b.names.pop_back();
        CHECK(!check_inventory(b.view()).empty());
    }
    {  // attention tensors on a conv layer
        Builder b = full_file(false);
        b.add("blk.0.attn_q.weight", GGML_Q8_0, {HIDDEN, HEADS * HEAD_DIM});
        CHECK(!check_inventory(b.view()).empty());
    }
    {  // nvfp4 ffn weight without its scale triple
        Builder b;
        b.add("token_embd.weight", GGML_Q8_0, {HIDDEN, VOCAB});
        b.add("output_norm.weight", GGML_F32, {HIDDEN});
        b.add("rope_freqs.weight", GGML_F32, {HEAD_DIM / 2});
        for (int l = 0; l < LAYERS; ++l) {
            const auto p = "blk." + std::to_string(l) + ".";
            b.add(p + "attn_norm.weight", GGML_F32, {HIDDEN});
            b.add(p + "ffn_norm.weight", GGML_F32, {HIDDEN});
            b.add(p + "post_attention_norm.weight", GGML_F32, {HIDDEN});
            b.add(p + "post_ffw_norm.weight", GGML_F32, {HIDDEN});
            if (is_conv_layer(l)) {
                b.add(p + "shortconv.conv.weight", GGML_F32, {CONVK, HIDDEN});
                b.add(p + "shortconv.in_proj.weight", GGML_Q8_0, {HIDDEN, CONV_INNER});
                b.add(p + "shortconv.out_proj.weight", GGML_Q8_0, {HIDDEN, HIDDEN});
            } else {
                b.add(p + "attn_q.weight", GGML_Q8_0, {HIDDEN, HEADS * HEAD_DIM});
                b.add(p + "attn_k.weight", GGML_Q8_0, {HIDDEN, KV_HEADS * HEAD_DIM});
                b.add(p + "attn_v.weight", GGML_Q8_0, {HIDDEN, KV_HEADS * HEAD_DIM});
                b.add(p + "attn_output.weight", GGML_Q8_0, {HIDDEN, HIDDEN});
                b.add(p + "attn_gate.weight", GGML_Q8_0, {HIDDEN, GATE_HEADS});
                b.add(p + "attn_q_norm.weight", GGML_F32, {HEAD_DIM});
                b.add(p + "attn_k_norm.weight", GGML_F32, {HEAD_DIM});
            }
            b.add(p + "ffn_gate.weight", GGML_NVFP4, {HIDDEN, FFN});  // no scale triples
            b.add(p + "ffn_up.weight", GGML_Q8_0, {HIDDEN, FFN});
            b.add(p + "ffn_down.weight", GGML_Q8_0, {FFN, HIDDEN});
        }
        CHECK(!check_inventory(b.view()).empty());
    }
    {  // wrong shape for a role
        Builder b = full_file(false);
        b.add("blk.4.attn_gate.weight", GGML_Q8_0, {HIDDEN, HEADS * HEAD_DIM});  // gate is per-head
        CHECK(!check_inventory(b.view()).empty());
    }
    {  // duplicate name
        Builder b = full_file(false);
        b.add("token_embd.weight", GGML_Q8_0, {HIDDEN, VOCAB});
        CHECK(!check_inventory(b.view()).empty());
    }
}

} // namespace

int main() {
    test_classify();
    test_inventory_ok();
    test_inventory_rejects();
    if (failures) {
        std::fprintf(stderr, "FAILED: %d checks\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ALL PASS\n");
    return 0;
}
