// GGUF reader: header parsing, metadata kinds, tensor table, alignment, reads, error rejection.
// Optional real-file cross-check: OBLINFER_LFM3_Q8_GGUF / OBLINFER_LFM3_NVFP4_GGUF. CPU only.

#include "core/gguf.h"
#include "core/fixture.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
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

bool throws(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception&) { return true; }
    return false;
}

using oblinfer::GgmlType;
using oblinfer::GgufFile;
using oblinfer::GgufValue;
using oblinfer::GgufValueType;
using oblinfer::test::TempDir;

// ---- writer ----

void put_u32(std::vector<std::uint8_t>& b, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void put_u64(std::vector<std::uint8_t>& b, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void put_str(std::vector<std::uint8_t>& b, std::string_view s) {
    put_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
void put_kv(std::vector<std::uint8_t>& b, std::string_view key, GgufValueType type,
            const std::vector<std::uint8_t>& payload) {
    put_str(b, key);
    put_u32(b, static_cast<std::uint32_t>(type));
    b.insert(b.end(), payload.begin(), payload.end());
}

std::vector<std::uint8_t> v_u32(std::uint32_t v) { std::vector<std::uint8_t> b; put_u32(b, v); return b; }
std::vector<std::uint8_t> v_str(std::string_view s) { std::vector<std::uint8_t> b; put_str(b, s); return b; }

std::vector<std::uint8_t> v_i32_array(std::initializer_list<std::int32_t> vs) {
    std::vector<std::uint8_t> b;
    put_u32(b, static_cast<std::uint32_t>(GgufValueType::I32));
    put_u64(b, vs.size());
    for (const auto v : vs) put_u32(b, static_cast<std::uint32_t>(v));
    return b;
}

std::vector<std::uint8_t> v_str_array(std::initializer_list<std::string_view> vs) {
    std::vector<std::uint8_t> b;
    put_u32(b, static_cast<std::uint32_t>(GgufValueType::STRING));
    put_u64(b, vs.size());
    for (const auto v : vs) put_str(b, v);
    return b;
}

struct SynthTensor {
    std::string name;
    std::vector<std::int64_t> shape; // innermost first
    GgmlType type;
    std::vector<std::uint8_t> data;
};

std::uint64_t tensor_bytes(const SynthTensor& t) {
    std::int64_t numel = 1;
    for (const auto d : t.shape) numel *= d;
    return static_cast<std::uint64_t>(numel) / oblinfer::ggml_blck_size(t.type) * oblinfer::ggml_type_size(t.type);
}

void write_file(const std::filesystem::path& p, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    CHECK(static_cast<bool>(out));
}

std::vector<std::uint8_t> pattern(std::size_t n, std::uint8_t seed) {
    std::vector<std::uint8_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<std::uint8_t>((i * 31 + seed * 7 + 11) & 0xff);
    return v;
}

// The synthetic model file: all scalar KV kinds, string + int arrays, nested array,
// five tensors spanning the supported table, alignment 64.
struct SynthSpec {
    std::uint32_t version = 3;
    std::uint64_t alignment = 64;
    bool with_alignment_key = true;
    bool bad_magic = false;
    bool bool_out_of_range = false;
};

std::vector<std::uint8_t> build(const SynthSpec& spec) {
    std::vector<SynthTensor> tensors = {
        {"t_f32", {4, 3}, GgmlType::F32, pattern(48, 1)},
        {"t_bf16", {8, 2}, GgmlType::BF16, pattern(32, 2)},
        {"t_i32", {5, 1, 1, 1}, GgmlType::I32, pattern(20, 3)},
        {"t_q8", {64, 2}, GgmlType::Q8_0, pattern(136, 4)},   // 4 blocks * 34
        {"t_nv", {128, 1}, GgmlType::NVFP4, pattern(72, 5)},  // 2 blocks * 36
    };

    std::vector<std::uint8_t> b;
    put_u32(b, spec.bad_magic ? 0x46554748u : 0x46554747u);
    put_u32(b, spec.version);
    put_u64(b, tensors.size());

    // Nested array value: ARRAY of ARRAY of F32 -> [[1.0, 2.0], [3.0]]
    std::vector<std::uint8_t> nested;
    auto f32 = [](float f) { std::vector<std::uint8_t> o(4); std::memcpy(o.data(), &f, 4); return o; };
    std::vector<std::uint8_t> inner1;
    put_u32(inner1, static_cast<std::uint32_t>(GgufValueType::F32));
    put_u64(inner1, 2);
    auto a = f32(1.0f), c = f32(2.0f);
    inner1.insert(inner1.end(), a.begin(), a.end());
    inner1.insert(inner1.end(), c.begin(), c.end());
    std::vector<std::uint8_t> inner2;
    put_u32(inner2, static_cast<std::uint32_t>(GgufValueType::F32));
    put_u64(inner2, 1);
    auto d = f32(3.0f);
    inner2.insert(inner2.end(), d.begin(), d.end());
    put_u32(nested, static_cast<std::uint32_t>(GgufValueType::ARRAY));
    put_u64(nested, 2);
    nested.insert(nested.end(), inner1.begin(), inner1.end());
    nested.insert(nested.end(), inner2.begin(), inner2.end());

    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> kvs;
    if (spec.with_alignment_key) kvs.push_back({"general.alignment", v_u32(static_cast<std::uint32_t>(spec.alignment))});
    kvs.push_back({"general.architecture", v_str("lfm3")});
    kvs.push_back({"k_u32", v_u32(4000000000u)});
    {
        std::vector<std::uint8_t> p(4);
        const std::int32_t v = -7;
        std::memcpy(p.data(), &v, 4);
        kvs.push_back({"k_i32", p});
    }
    {
        std::vector<std::uint8_t> p(4);
        const float v = 2.5f;
        std::memcpy(p.data(), &v, 4);
        kvs.push_back({"k_f32", p});
    }
    kvs.push_back({"k_bool", {spec.bool_out_of_range ? std::uint8_t{2} : std::uint8_t{1}}});
    kvs.push_back({"k_u8", {200}});
    kvs.push_back({"k_i8", {std::uint8_t(0xff)}}); // -1
    {
        std::vector<std::uint8_t> p{1, 2};
        kvs.push_back({"k_u16", p});
    }
    {
        std::vector<std::uint8_t> p{0xfe, 0xff};
        kvs.push_back({"k_i16", p}); // -2
    }
    kvs.push_back({"k_u64", [](std::uint64_t v) { std::vector<std::uint8_t> b; put_u64(b, v); return b; }(18446744073709551615ull)});
    kvs.push_back({"k_i64", [](std::int64_t v) { std::vector<std::uint8_t> b; put_u64(b, static_cast<std::uint64_t>(v)); return b; }(-5)});
    {
        std::vector<std::uint8_t> p(8);
        const double v = 1.25;
        std::memcpy(p.data(), &v, 8);
        kvs.push_back({"k_f64", p});
    }
    kvs.push_back({"k_arr_int", v_i32_array({10, -20, 30})});
    kvs.push_back({"k_arr_str", v_str_array({"a", "bc"})});
    kvs.push_back({"k_nested", nested});

    put_u64(b, kvs.size());
    for (const auto& [key, payload] : kvs) {
        put_str(b, key);
        // Kind was fixed per entry above; re-emit it here via the payload builders' contract:
        // find the kind from the name table.
        static const std::map<std::string, GgufValueType> kinds = {
            {"general.alignment", GgufValueType::U32}, {"general.architecture", GgufValueType::STRING},
            {"k_u32", GgufValueType::U32}, {"k_i32", GgufValueType::I32}, {"k_f32", GgufValueType::F32},
            {"k_bool", GgufValueType::BOOL}, {"k_u8", GgufValueType::U8}, {"k_i8", GgufValueType::I8},
            {"k_u16", GgufValueType::U16}, {"k_i16", GgufValueType::I16}, {"k_u64", GgufValueType::U64},
            {"k_i64", GgufValueType::I64}, {"k_f64", GgufValueType::F64}, {"k_arr_int", GgufValueType::ARRAY},
            {"k_arr_str", GgufValueType::ARRAY}, {"k_nested", GgufValueType::ARRAY},
        };
        put_u32(b, static_cast<std::uint32_t>(kinds.at(key)));
        b.insert(b.end(), payload.begin(), payload.end());
    }

    std::uint64_t off = 0;
    for (const auto& t : tensors) {
        put_str(b, t.name);
        put_u32(b, static_cast<std::uint32_t>(t.shape.size()));
        for (const auto d : t.shape) put_u64(b, static_cast<std::uint64_t>(d));
        put_u32(b, static_cast<std::uint32_t>(t.type));
        put_u64(b, off);
        off += tensor_bytes(t);
    }

    while (b.size() % spec.alignment != 0) b.push_back(0);
    for (const auto& t : tensors) b.insert(b.end(), t.data.begin(), t.data.end());
    return b;
}

void test_synthetic() {
    TempDir tmp;
    const auto path = tmp.path / "model.gguf";
    write_file(path, build(SynthSpec{}));

    GgufFile f(path);
    CHECK(f.version() == 3);
    CHECK(f.tensors().size() == 5);
    CHECK(f.metadata().size() == 16);

    // metadata
    CHECK(*f.meta_string("general.architecture") == "lfm3");
    CHECK(f.meta_int("general.alignment") == 64);
    CHECK(f.meta_int("k_u32") == 4000000000ll);
    CHECK(f.meta_int("k_i32") == -7);
    CHECK(f.meta("k_f32")->as_double() == 2.5);
    CHECK(f.meta("k_bool")->as_bool() == true);
    CHECK(f.meta_int("k_u8") == 200);
    CHECK(f.meta_int("k_i8") == -1);
    CHECK(f.meta_int("k_u16") == 513);
    CHECK(f.meta_int("k_i16") == -2);
    CHECK(f.meta_int("k_i64") == -5);
    CHECK(f.meta("k_f64")->as_double() == 1.25);
    const auto ints = f.meta_int_array("k_arr_int");
    CHECK(ints.size() == 3 && ints[0] == 10 && ints[1] == -20 && ints[2] == 30);
    const auto strs = f.meta_string_array("k_arr_str");
    CHECK(strs.size() == 2 && strs[1] == "bc");
    if (const auto* nest = f.meta("k_nested"); nest && nest->array()) {
        CHECK(nest->array()->size() == 2);
        if (const auto* sub = (*nest->array())[0].array(); sub && sub->size() == 2) {
            CHECK((*sub)[1].as_double() == 2.0);
        } else {
            CHECK(false);
        }
    } else {
        CHECK(false);
    }
    CHECK(f.meta("missing") == nullptr);
    CHECK(throws([&] { static_cast<void>(f.meta_int("missing")); }));

    // tensor table + byte math
    if (const auto* t = f.find("t_f32")) {
        CHECK(t->bytes == 48 && t->shape.size() == 2 && t->shape[0] == 4 && t->numel() == 12);
        CHECK(t->offset == 0);
        std::vector<std::uint8_t> buf(48);
        f.read(*t, buf.data());
        CHECK(buf == pattern(48, 1));
    } else { CHECK(false); }
    if (const auto* t = f.find("t_q8")) {
        CHECK(t->bytes == 136); // 128 elements / 32 * 34
        std::vector<std::uint8_t> buf(136);
        f.read(*t, buf.data());
        CHECK(buf == pattern(136, 4));
    } else { CHECK(false); }
    if (const auto* t = f.find("t_nv")) {
        CHECK(t->bytes == 72); // 128 / 64 * 36
        CHECK(t->type == GgmlType::NVFP4);
        std::vector<std::uint8_t> buf(72);
        f.read(*t, buf.data());
        CHECK(buf == pattern(72, 5));
        CHECK(t->offset == 48 + 32 + 20 + 136 && t->offset + t->bytes == 308); // last tensor ends at blob end
    } else { CHECK(false); }
    CHECK(f.find("t_missing") == nullptr);
    CHECK(f.file_offset(f.tensors().front()) == f.data_start());

    // ---- rejection paths ----
    auto expect_reject = [&](const SynthSpec& s, const char* name) {
        const auto p = tmp.path / name;
        write_file(p, build(s));
        CHECK(throws([&] { GgufFile g(p); }));
    };
    SynthSpec magic; magic.bad_magic = true;
    expect_reject(magic, "magic.gguf");
    SynthSpec bbool; bbool.bool_out_of_range = true;
    expect_reject(bbool, "bool.gguf");
    SynthSpec v4; v4.version = 4;
    expect_reject(v4, "v4.gguf");

    // truncated file mid-tensor-table
    {
        auto bytes = build(SynthSpec{});
        bytes.resize(bytes.size() / 2);
        const auto p = tmp.path / "trunc.gguf";
        write_file(p, bytes);
        CHECK(throws([&] { GgufFile g(p); }));
    }
    // tensor claiming to end past EOF: rewrite header offsets is fiddly; truncate data instead
    {
        auto bytes = build(SynthSpec{});
        bytes.resize(bytes.size() - 10); // chop tail data, header intact
        const auto p = tmp.path / "shortdata.gguf";
        write_file(p, bytes);
        CHECK(throws([&] { GgufFile g(p); }));
    }
}

void test_alignment_default() {
    TempDir tmp;
    SynthSpec s;
    s.with_alignment_key = false;
    s.alignment = 64; // built with 64 padding, reader must assume 32 -> data_start at a 32-aligned
                      // offset <= 64-aligned one; file still parses, but a strict reader that assumes
                      // 32 would mis-find data. Here we only assert parse + data_start % 32 == 0.
    const auto p = tmp.path / "noalign.gguf";
    write_file(p, build(s));
    GgufFile f(p);
    CHECK(f.data_start() % 32 == 0);
    if (const auto* t = f.find("t_f32")) {
        std::vector<std::uint8_t> buf(48);
        f.read(*t, buf.data());
        // With data actually padded at 64 but read assuming 32, t_f32 bytes may still match because
        // t_f32 is the first tensor and 64-aligned is also 32-aligned.
        CHECK(buf == pattern(48, 1));
    } else { CHECK(false); }
}

// Ground-truth anchors from llama.cpp 51ab45e3c reading the same files (2026-12-02): exact tensor
// counts, metadata count, and named tensors' types/shapes. A wire-enum regression fails HERE even
// when the self-consistent synthetic fixture passes (it caught STRING=4 vs 8 the day this landed).
void test_real_q8() {
    const char* path = std::getenv("OBLINFER_LFM3_Q8_GGUF");
    if (!path) {
        std::fprintf(stderr, "SKIP lfm3-q8: set OBLINFER_LFM3_Q8_GGUF\n");
        return;
    }
    GgufFile f(path);
    CHECK(f.version() == 3);
    CHECK(f.tensors().size() == 287);
    CHECK(f.metadata().size() == 45);
    CHECK(*f.meta_string("general.architecture") == "lfm3");
    CHECK(f.meta_int("lfm3.block_count") == 24);
    CHECK(f.meta_int("lfm3.attention.sliding_window") == 256);
    if (const auto* pat = f.meta("lfm3.attention.sliding_window_pattern"); pat && pat->array()) {
        CHECK(pat->array()->size() == 24);
        CHECK((*pat->array())[4].as_bool() == true);
        CHECK((*pat->array())[0].as_bool() == false);
    } else { CHECK(false); }
    std::size_t n_q8 = 0, n_f32 = 0;
    for (const auto& t : f.tensors()) {
        if (t.type == GgmlType::Q8_0) ++n_q8;
        if (t.type == GgmlType::F32) ++n_f32;
    }
    CHECK(n_q8 == 154 && n_f32 == 133);
    if (const auto* t = f.find("token_embd.weight")) {
        CHECK(t->type == GgmlType::Q8_0);
        CHECK(t->shape.size() == 2 && t->shape[0] == 2048 && t->shape[1] == 128000);
        CHECK(t->bytes == 128000ull * 2048 / 32 * 34);
    } else { CHECK(false); }
    if (const auto* t = f.find("rope_freqs.weight")) {
        CHECK(t->type == GgmlType::F32 && t->bytes == 64 * 4);
    } else { CHECK(false); }
    std::uint64_t sum = 0;
    for (const auto& t : f.tensors()) sum += t.bytes;
    CHECK(sum >> 20 == 1752);
    std::fprintf(stderr, "lfm3-q8: 287 tensors, %llu MiB data OK\n", static_cast<unsigned long long>(sum >> 20));
}

void test_real_nvfp4() {
    const char* path = std::getenv("OBLINFER_LFM3_NVFP4_GGUF");
    if (!path) {
        std::fprintf(stderr, "SKIP lfm3-nvfp4: set OBLINFER_LFM3_NVFP4_GGUF\n");
        return;
    }
    GgufFile f(path);
    CHECK(f.tensors().size() == 431);
    std::size_t n_nvfp4 = 0, n_q8 = 0, n_f32 = 0;
    for (const auto& t : f.tensors()) {
        if (t.type == GgmlType::NVFP4) ++n_nvfp4;
        if (t.type == GgmlType::Q8_0) ++n_q8;
        if (t.type == GgmlType::F32) ++n_f32;
    }
    CHECK(n_nvfp4 == 72); // mixed repack: ffn linears fp4, embeddings/norms stay q8_0/f32
    CHECK(n_q8 == 82 && n_f32 == 277);
    if (const auto* t = f.find("blk.1.ffn_down.weight")) {
        CHECK(t->type == GgmlType::NVFP4);
        CHECK(t->bytes == static_cast<std::uint64_t>(t->numel()) / 64 * 36);
    } else { CHECK(false); }
    std::fprintf(stderr, "lfm3-nvfp4: 431 tensors, %zu nvfp4 OK\n", n_nvfp4);
}

} // namespace

int main() {
    test_synthetic();
    test_alignment_default();
    test_real_q8();
    test_real_nvfp4();
    if (failures) {
        std::fprintf(stderr, "FAILED: %d checks\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ALL PASS\n");
    return 0;
}
