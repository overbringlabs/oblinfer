// DeviceArena / DeviceBuffer / PinnedHostBuffer basics and Tensor views (a few MiB of GPU memory).

#include "common/test_util.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <new>
#include <numeric>
#include <vector>

namespace {

using oblinfer::DeviceArena;
using oblinfer::DeviceBuffer;
using oblinfer::DType;
using oblinfer::Tensor;

bool throws(const std::function<void()>& fn) {
    try {
        fn();
    } catch (...) { return true; }
    return false;
}

std::uintptr_t addr(const void* p) { return reinterpret_cast<std::uintptr_t>(p); }

void test_tensor() {
    int dummy = 0;
    Tensor t(&dummy, DType::BF16, {8, 4, 2});
    OBLINFER_CHECK(t.numel() == 64 && t.bytes() == 128);
    OBLINFER_CHECK(t.nb[0] == 2 && t.nb[1] == 16 && t.nb[2] == 64 && t.nb[3] == 128);
    OBLINFER_CHECK(t.is_contiguous());
    const Tensor r = t.reshape({32, 2});
    OBLINFER_CHECK(r.ne[0] == 32 && r.ne[1] == 2 && r.ne[2] == 1);
    const Tensor s = t.slice(1, 1, 2);
    OBLINFER_CHECK(addr(s.data) == addr(&dummy) + 16 && s.ne[1] == 2 && !s.is_contiguous());
    OBLINFER_CHECK(throws([&] { (void)t.reshape({7}); }));
    OBLINFER_CHECK(oblinfer::dtype_size(DType::FP8_E4M3FN) == 1);
    OBLINFER_CHECK(std::strcmp(oblinfer::dtype_name(DType::FP8_E4M3FN), "fp8_e4m3fn") == 0);
}

void test_arena() {
    DeviceArena arena(std::size_t(1) << 20);
    OBLINFER_CHECK(arena.capacity() == (std::size_t(1) << 20));
    OBLINFER_CHECK(arena.used() == 0);

    const oblinfer::DeviceSpan a = arena.alloc_bytes(100);
    OBLINFER_CHECK(a.data == arena.base() && a.bytes == 100);
    const oblinfer::DeviceSpan b = arena.alloc_bytes(10, 512);
    OBLINFER_CHECK(addr(b.data) % 512 == 0 && addr(b.data) >= addr(a.data) + 100);
    OBLINFER_CHECK(throws([&] { (void)arena.alloc_bytes(8, 3); }));
    OBLINFER_CHECK(throws([&] { (void)arena.alloc_bytes(0); }));

    const std::size_t before_scope = arena.used();
    {
        auto scope        = arena.scope();
        const Tensor x    = arena.alloc(DType::FP32, {256, 4});
        OBLINFER_CHECK(x.bytes() == 4096 && addr(x.data) % 256 == 0);
        OBLINFER_CHECK(arena.used() > before_scope);
    }
    OBLINFER_CHECK(arena.used() == before_scope);
    OBLINFER_CHECK(arena.peak_used() >= before_scope + 4096);

    bool bad_alloc = false;
    try {
        (void)arena.alloc_bytes(std::size_t(2) << 20);
    } catch (const std::bad_alloc&) { bad_alloc = true; }
    OBLINFER_CHECK(bad_alloc);
    OBLINFER_CHECK(arena.used() == before_scope);

    // Data written through arena allocations round-trips.
    const Tensor y = arena.alloc(DType::I32, {1000});
    std::vector<std::int32_t> host(1000);
    std::iota(host.begin(), host.end(), -500);
    OBLINFER_TEST_CUDA(cudaMemcpy(y.data, host.data(), y.bytes(), cudaMemcpyHostToDevice));
    std::vector<std::int32_t> back(1000);
    OBLINFER_TEST_CUDA(cudaMemcpy(back.data(), y.data, y.bytes(), cudaMemcpyDeviceToHost));
    OBLINFER_CHECK(back == host);

    arena.reset();
    OBLINFER_CHECK(arena.used() == 0);
    arena.reset_peak();
    OBLINFER_CHECK(arena.peak_used() == 0);

    // Moves transfer ownership.
    DeviceArena moved(std::move(arena));
    OBLINFER_CHECK(moved.capacity() == (std::size_t(1) << 20));
    OBLINFER_CHECK(arena.base() == nullptr);
    OBLINFER_CHECK(throws([&] { (void)arena.alloc_bytes(16); }));
}

void test_buffers() {
    DeviceBuffer buf(4096);
    buf.fill(0x5a);
    std::vector<std::uint8_t> host(4096);
    buf.copy_to_host(host.data(), host.size());
    for (std::uint8_t v : host) { OBLINFER_CHECK(v == 0x5a); }
    std::vector<std::uint8_t> src(100);
    std::iota(src.begin(), src.end(), std::uint8_t(1));
    buf.copy_from_host(src.data(), src.size(), 1000);
    buf.copy_to_host(host.data(), host.size());
    OBLINFER_CHECK(std::memcmp(host.data() + 1000, src.data(), src.size()) == 0);
    OBLINFER_CHECK(host[999] == 0x5a && host[1100] == 0x5a);
    OBLINFER_CHECK(throws([&] { buf.copy_from_host(src.data(), src.size(), 4000); }));

    // A borrowed arena over the buffer does not free it.
    {
        DeviceArena borrowed(oblinfer::DeviceSpan{buf.p, buf.bytes});
        OBLINFER_CHECK(borrowed.alloc_bytes(64).data == buf.p);
    }
    buf.fill(0);

    oblinfer::PinnedHostBuffer pinned(1 << 16);
    OBLINFER_CHECK(pinned.data() != nullptr && pinned.size() == (1u << 16));
    cudaPointerAttributes attrs{};
    OBLINFER_TEST_CUDA(cudaPointerGetAttributes(&attrs, pinned.data()));
    OBLINFER_CHECK(attrs.type == cudaMemoryTypeHost);
}

} // namespace

int main() {
    test_tensor();
    if (oblinfer::test::skip_without_gpu()) { return oblinfer::test::kSkip; }
    oblinfer::DeviceContext ctx(0);
    test_arena();
    test_buffers();
    std::printf("PASS core_arena\n");
    return 0;
}
