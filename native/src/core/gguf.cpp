// GGUF container reader. All integers little-endian on the wire. See gguf.h for the format summary.

#include "core/gguf.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace oblinfer {
namespace {

constexpr std::uint64_t kAlignDefault = 32;

std::size_t align_up(std::size_t v, std::uint64_t a) {
    return (v + a - 1) / a * a;
}

// Sequential little-endian reader over an open file. Reads exactly the bytes it asks for.
class Cursor {
public:
    Cursor(int fd, std::uint64_t size) : fd_(fd), size_(size) {}

    std::uint8_t u8() { return pod<std::uint8_t>(); }
    std::int8_t i8() { return pod<std::int8_t>(); }
    std::uint16_t u16() { return pod<std::uint16_t>(); }
    std::int16_t i16() { return pod<std::int16_t>(); }
    std::uint32_t u32() { return pod<std::uint32_t>(); }
    std::int32_t i32() { return pod<std::int32_t>(); }
    std::uint64_t u64() { return pod<std::uint64_t>(); }
    std::int64_t i64() { return pod<std::int64_t>(); }
    float f32() { return pod<float>(); }
    double f64() { return pod<double>(); }

    bool boolean() {
        const auto b = u8();
        if (b > 1) throw std::runtime_error("gguf: bool value out of range");
        return b != 0;
    }

    std::string string() {
        const auto len = u64();
        if (len > size_ - pos_) throw std::runtime_error("gguf: string extends past EOF");
        std::string s(static_cast<std::size_t>(len), '\0');
        if (len) read(s.data(), static_cast<std::size_t>(len));
        return s;
    }

    std::uint64_t pos() const noexcept { return pos_; }

private:
    template <typename T>
    T pod() {
        static_assert(std::is_trivially_copyable_v<T>);
        T v;
        read(&v, sizeof(v));
        return v;
    }

    void read(void* dst, std::size_t n) {
        if (pos_ + n > size_) throw std::runtime_error("gguf: read past EOF");
        auto* p = static_cast<std::uint8_t*>(dst);
        std::size_t got = 0;
        while (got < n) {
            const auto r = ::pread(fd_, p + got, n - got, static_cast<off_t>(pos_ + got));
            if (r <= 0) throw std::runtime_error(std::string("gguf: pread failed: ") + std::strerror(errno));
            got += static_cast<std::size_t>(r);
        }
        pos_ += n;
    }

    int fd_;
    std::uint64_t size_;
    std::uint64_t pos_ = 0;
};

GgufValue parse_value(Cursor& c, GgufValueType type, int depth);

GgufValue parse_array(Cursor& c, int depth) {
    if (depth > 8) throw std::runtime_error("gguf: array nesting too deep");
    const auto elem_type = static_cast<GgufValueType>(c.u32());
    const auto n = c.u64();
    // Sanity bound before allocating: every element costs at least 1 byte on the wire.
    std::vector<GgufValue> out;
    out.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(n, 4'000'000)));
    for (std::uint64_t i = 0; i < n; ++i) out.push_back(parse_value(c, elem_type, depth + 1));
    if (out.size() != n) throw std::runtime_error("gguf: array truncated");
    return GgufValue{std::move(out)};
}

GgufValue parse_value(Cursor& c, GgufValueType type, int depth) {
    switch (type) {
        case GgufValueType::U32: return GgufValue{c.u32()};
        case GgufValueType::I32: return GgufValue{c.i32()};
        case GgufValueType::F32: return GgufValue{c.f32()};
        case GgufValueType::BOOL: return GgufValue{c.boolean()};
        case GgufValueType::STRING: return GgufValue{c.string()};
        case GgufValueType::ARRAY: return parse_array(c, depth);
        case GgufValueType::U8: return GgufValue{c.u8()};
        case GgufValueType::I8: return GgufValue{c.i8()};
        case GgufValueType::U16: return GgufValue{c.u16()};
        case GgufValueType::I16: return GgufValue{c.i16()};
        case GgufValueType::U64: return GgufValue{c.u64()};
        case GgufValueType::I64: return GgufValue{c.i64()};
        case GgufValueType::F64: return GgufValue{c.f64()};
    }
    throw std::runtime_error("gguf: unknown metadata type");
}

} // namespace

std::string_view ggml_type_name(GgmlType type) {
    switch (type) {
        case GgmlType::F32: return "f32";
        case GgmlType::F16: return "f16";
        case GgmlType::BF16: return "bf16";
        case GgmlType::F64: return "f64";
        case GgmlType::I8: return "i8";
        case GgmlType::I16: return "i16";
        case GgmlType::I32: return "i32";
        case GgmlType::Q4_0: return "q4_0";
        case GgmlType::Q4_1: return "q4_1";
        case GgmlType::Q5_0: return "q5_0";
        case GgmlType::Q5_1: return "q5_1";
        case GgmlType::Q8_0: return "q8_0";
        case GgmlType::Q8_1: return "q8_1";
        case GgmlType::MXFP4: return "mxfp4";
        case GgmlType::NVFP4: return "nvfp4";
        case GgmlType::F8_E4M3: return "f8_e4m3";
    }
    return "unknown";
}

std::size_t ggml_type_size(GgmlType type) {
    // Bytes per block, from ggml-common.h block structs (incl. tail padding to alignof).
    switch (type) {
        case GgmlType::F32: case GgmlType::I32: return 4;
        case GgmlType::F16: case GgmlType::BF16: case GgmlType::I16: return 2;
        case GgmlType::F64: return 8;
        case GgmlType::I8: return 1;
        case GgmlType::Q4_0: return 18;   // 2 + 16
        case GgmlType::Q4_1: return 20;   // 4 + 16
        case GgmlType::Q5_0: return 22;   // 2 + 4 + 16
        case GgmlType::Q5_1: return 24;   // 4 + 4 + 16
        case GgmlType::Q8_0: return 34;   // 2 + 32
        case GgmlType::Q8_1: return 36;   // 4 + 32
        case GgmlType::MXFP4: return 17;  // 1 + 16, block 32
        case GgmlType::NVFP4: return 36;  // 4 + 32, block 64
        case GgmlType::F8_E4M3: return 1;
    }
    throw std::runtime_error(std::string("gguf: tensor type not supported by this reader: ") +
                             std::to_string(static_cast<std::uint32_t>(type)));
}

std::size_t ggml_blck_size(GgmlType type) {
    switch (type) {
        case GgmlType::F32: case GgmlType::F16: case GgmlType::BF16: case GgmlType::F64:
        case GgmlType::I8: case GgmlType::I16: case GgmlType::I32: case GgmlType::F8_E4M3:
            return 1;
        case GgmlType::Q4_0: case GgmlType::Q4_1: case GgmlType::Q5_0: case GgmlType::Q5_1:
        case GgmlType::Q8_0: case GgmlType::Q8_1: case GgmlType::MXFP4:
            return 32;
        case GgmlType::NVFP4:
            return 64;
    }
    throw std::runtime_error("gguf: unknown block size");
}

std::int64_t GgufTensor::numel() const noexcept {
    std::int64_t n = 1;
    for (const auto d : shape) n *= d;
    return n;
}

GgufValueType GgufValue::kind() const noexcept {
    return static_cast<GgufValueType>(v.index());
}

const std::vector<GgufValue>* GgufValue::array() const noexcept {
    return std::get_if<std::vector<GgufValue>>(&v);
}

std::int64_t GgufValue::as_int() const {
    if (const auto* p = std::get_if<std::uint8_t>(&v)) return *p;
    if (const auto* p = std::get_if<std::int8_t>(&v)) return *p;
    if (const auto* p = std::get_if<std::uint16_t>(&v)) return *p;
    if (const auto* p = std::get_if<std::int16_t>(&v)) return *p;
    if (const auto* p = std::get_if<std::uint32_t>(&v)) return *p;
    if (const auto* p = std::get_if<std::int32_t>(&v)) return *p;
    if (const auto* p = std::get_if<std::uint64_t>(&v)) return static_cast<std::int64_t>(*p);
    if (const auto* p = std::get_if<std::int64_t>(&v)) return *p;
    throw std::bad_variant_access();
}

double GgufValue::as_double() const {
    if (const auto* p = std::get_if<float>(&v)) return *p;
    if (const auto* p = std::get_if<double>(&v)) return *p;
    throw std::bad_variant_access();
}

const std::string& GgufValue::as_string() const { return std::get<std::string>(v); }
bool GgufValue::as_bool() const { return std::get<bool>(v); }

GgufFile::GgufFile(const std::filesystem::path& path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error("gguf: cannot open " + path.string());

    struct stat st {};
    if (::fstat(fd_, &st) != 0) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("gguf: fstat failed");
    }
    const std::uint64_t size = static_cast<std::uint64_t>(st.st_size);

    try {
        Cursor c(fd_, size);
        if (c.u32() != 0x46554747u /* "GGUF" */) throw std::runtime_error("gguf: bad magic");
        version_ = c.u32();
        if (version_ < 2 || version_ > 3) throw std::runtime_error("gguf: unsupported version");
        const auto n_tensors = c.u64();
        const auto n_kv = c.u64();

        for (std::uint64_t i = 0; i < n_kv; ++i) {
            auto key = c.string();
            const auto type = static_cast<GgufValueType>(c.u32());
            metadata_.emplace(std::move(key), parse_value(c, type, 0));
        }

        std::uint64_t type_max = 0;
        tensors_.reserve(static_cast<std::size_t>(n_tensors));
        for (std::uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensor t;
            t.name = c.string();
            const auto n_dims = c.u32();
            if (n_dims == 0 || n_dims > 4) throw std::runtime_error("gguf: tensor rank " + t.name + " not in 1..4");
            t.shape.reserve(n_dims);
            for (std::uint32_t d = 0; d < n_dims; ++d) t.shape.push_back(static_cast<std::int64_t>(c.u64()));
            const auto raw_type = c.u32();
            type_max = std::max(type_max, static_cast<std::uint64_t>(raw_type));
            t.type = static_cast<GgmlType>(raw_type);
            t.offset = c.u64();
            tensors_.push_back(std::move(t));
        }

        auto alignment = kAlignDefault;
        if (const auto* a = meta("general.alignment")) alignment = static_cast<std::uint64_t>(a->as_int());

        data_start_ = align_up(static_cast<std::size_t>(c.pos()), alignment);

        // Tensor byte sizes + bounds; also catches a type the table above rejects (type_max check).
        for (auto& t : tensors_) {
            const auto numel = static_cast<std::uint64_t>(t.numel());
            const auto bs = ggml_blck_size(t.type);
            if (numel % bs != 0) throw std::runtime_error("gguf: shape of " + t.name + " not a multiple of block size");
            t.bytes = numel / bs * ggml_type_size(t.type);
            if (t.offset + t.bytes > SIZE_MAX - data_start_) throw std::runtime_error("gguf: overflow");
        }
        // The last tensor must end within the file (sorted files: offsets monotonically increase).
        for (const auto& t : tensors_) {
            if (file_offset(t) + t.bytes > size) {
                throw std::runtime_error("gguf: tensor " + t.name + " extends past EOF");
            }
        }
        (void)type_max;
    } catch (...) {
        ::close(fd_);
        fd_ = -1;
        throw;
    }
}

GgufFile::~GgufFile() {
    if (fd_ >= 0) ::close(fd_);
}

const GgufTensor* GgufFile::find(std::string_view name) const {
    for (const auto& t : tensors_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

const GgufValue* GgufFile::meta(std::string_view key) const noexcept {
    const auto it = metadata_.find(std::string(key));
    return it == metadata_.end() ? nullptr : &it->second;
}

const std::string* GgufFile::meta_string(std::string_view key) const {
    if (const auto* v = meta(key)) {
        if (const auto* s = std::get_if<std::string>(&v->v)) return s;
    }
    return nullptr;
}

std::int64_t GgufFile::meta_int(std::string_view key) const {
    const auto* v = meta(key);
    if (!v) throw std::runtime_error("gguf: missing metadata key " + std::string(key));
    return v->as_int();
}

std::vector<std::string> GgufFile::meta_string_array(std::string_view key) const {
    const auto* v = meta(key);
    const auto* a = v ? v->array() : nullptr;
    if (!a) throw std::runtime_error("gguf: metadata key is not an array: " + std::string(key));
    std::vector<std::string> out;
    out.reserve(a->size());
    for (const auto& e : *a) out.push_back(e.as_string());
    return out;
}

std::vector<std::int64_t> GgufFile::meta_int_array(std::string_view key) const {
    const auto* v = meta(key);
    const auto* a = v ? v->array() : nullptr;
    if (!a) throw std::runtime_error("gguf: metadata key is not an array: " + std::string(key));
    std::vector<std::int64_t> out;
    out.reserve(a->size());
    for (const auto& e : *a) out.push_back(e.as_int());
    return out;
}

void GgufFile::read(const GgufTensor& t, void* dst) const {
    auto* p = static_cast<std::uint8_t*>(dst);
    std::uint64_t off = file_offset(t);
    std::size_t left = static_cast<std::size_t>(t.bytes);
    while (left) {
        const auto r = ::pread(fd_, p, left, static_cast<off_t>(off));
        if (r <= 0) throw std::runtime_error("gguf: read failed for tensor " + t.name);
        p += r;
        off += static_cast<std::uint64_t>(r);
        left -= static_cast<std::size_t>(r);
    }
}

} // namespace oblinfer
