#pragma once

// GGUF checkpoints (llama.cpp v2/v3): header parsing, KV metadata, tensor lookup, host reads (pread).
//
// File format: magic "GGUF", u32 version, u64 n_tensors, u64 n_kv, then n_kv records
//   {string key, u32 gguf_type, value}, then n_tensors records
//   {string name, u32 n_dims, u64 dims[n_dims], u32 ggml_type, u64 offset}, where dims are
//   innermost-first (ne[0] is the row/contiguous dimension) and offsets are relative to the data
//   section, which starts at align_up(header_end, general.alignment (default 32)).
// Quantized tensor size: nelements/blck_size * type_size (blck_size divides ne[0] in valid files).

#include "core/tensor.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace oblinfer {

// GGUF wire type ids for metadata values (gguf spec, stable; verified against real files 2026-12-02
// — a self-consistent fixture will NOT catch an error here, only real files do).
enum class GgufValueType : std::uint32_t {
    U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, BOOL = 7,
    STRING = 8, ARRAY = 9, U64 = 10, I64 = 11, F64 = 12,
};

// ggml element type ids as stored per tensor (ggml.h; appending keeps old files readable).
enum class GgmlType : std::uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21,
    IQ2_S = 22, IQ4_XS = 23, I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29,
    BF16 = 30, MXFP4 = 39, NVFP4 = 40, F8_E4M3 = 43,
};

std::string_view ggml_type_name(GgmlType type);
// Bytes per quant block / per element for scalar types, and elements per block (1 for scalars).
// Throws for ids with no reader support here (removed or exotic types).
std::size_t ggml_type_size(GgmlType type);
std::size_t ggml_blck_size(GgmlType type);

// One metadata value. Arrays are nested vectors; scalars keep their wire width.
struct GgufValue {
    std::variant<std::uint8_t, std::int8_t, std::uint16_t, std::int16_t,
                 std::uint32_t, std::int32_t, float, bool, std::string,
                 std::vector<GgufValue>, std::uint64_t, std::int64_t, double>
        v;

    // Maps the variant alternative to its wire kind (U64/I64/F64 distinguishable from the type id).
    [[nodiscard]] GgufValueType kind() const noexcept;
    [[nodiscard]] const std::vector<GgufValue>* array() const noexcept;
    // Narrowing accessors for the integer widths; throw std::bad_variant_access on mismatch.
    [[nodiscard]] std::int64_t as_int() const;   // any integer kind
    [[nodiscard]] double as_double() const;      // F32/F64
    [[nodiscard]] const std::string& as_string() const;
    [[nodiscard]] bool as_bool() const;
};

struct GgufTensor {
    std::string name;
    std::vector<std::int64_t> shape; // innermost dimension first (ggml ne order)
    GgmlType type;
    std::uint64_t offset = 0;        // relative to the data section
    std::uint64_t bytes = 0;

    [[nodiscard]] std::int64_t numel() const noexcept;
};

class GgufFile {
public:
    // Opens the file and parses header + metadata + tensor table. Throws std::runtime_error on
    // I/O or format errors, and std::out_of_range-free lookup (find() returns nullptr).
    explicit GgufFile(const std::filesystem::path& path);
    ~GgufFile();

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    [[nodiscard]] std::uint32_t version() const noexcept { return version_; }
    [[nodiscard]] const std::map<std::string, GgufValue>& metadata() const noexcept { return metadata_; }
    [[nodiscard]] const std::vector<GgufTensor>& tensors() const noexcept { return tensors_; }
    [[nodiscard]] const GgufTensor* find(std::string_view name) const;

    [[nodiscard]] const GgufValue* meta(std::string_view key) const noexcept;
    // Typed conveniences over meta(); the array forms return nullptr unless every element matches.
    [[nodiscard]] const std::string* meta_string(std::string_view key) const;
    [[nodiscard]] std::int64_t meta_int(std::string_view key) const;      // throws if absent/not integer
    [[nodiscard]] std::vector<std::string> meta_string_array(std::string_view key) const;
    [[nodiscard]] std::vector<std::int64_t> meta_int_array(std::string_view key) const;

    // Byte offset where tensor data begins (aligned end of the header).
    [[nodiscard]] std::uint64_t data_start() const noexcept { return data_start_; }
    // Absolute file offset of a tensor's first byte.
    [[nodiscard]] std::uint64_t file_offset(const GgufTensor& t) const noexcept { return data_start_ + t.offset; }

    // Reads the whole tensor into dst (dst must hold t.bytes). Throws on short reads.
    void read(const GgufTensor& t, void* dst) const;

private:
    int fd_ = -1;
    std::uint32_t version_ = 0;
    std::uint64_t data_start_ = 0;
    std::map<std::string, GgufValue> metadata_;
    std::vector<GgufTensor> tensors_;
};

} // namespace oblinfer
