// Step-4 gate for the lfm3 decode kernels:
//  a) synthetic: q8_gemv device vs q8_gemv_cpu vs an independent fp64 walk over the same planes;
//  b) real files (env): Lfm3Weights loads the whole gguf, and for sampled tensors the fp64 oracle
//     reads the RAW block bytes from disk (independent of the loader's split) and must match the
//     GPU result within a bounded residual; c) the NVFP4 file's ffn planes run the shared
//     nvfp4_gemv kernel vs its CPU reference.

#include "arch/lfm3/kernels/quant/q8_gemv.h"
#include "arch/lfm3/model/weights.h"
#include "core/gguf.h"
#include "kernels/quant/gemv.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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
using namespace oblinfer::arch::lfm3;

// independent format decoders (from the format specs, not the kernel code)
float f16f(std::uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exp = (h >> 10) & 0x1F;
    const int mant = h & 0x3FF;
    float v;
    if (exp == 0) v = std::ldexp(float(mant), -24);
    else if (exp == 0x1F) v = mant ? std::nanf("") : (sign ? -1e30f : 1e30f);
    else v = std::ldexp(1.0f + mant / 1024.0f, exp - 15);
    return sign ? -v : v;
}
double e4m3(std::uint8_t c) {
    const int s = (c >> 7) & 1, e = (c >> 3) & 0xF, m = c & 7;
    double v = e == 0 ? std::ldexp(double(m), -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return s ? -v : v;
}
double e2m1(std::uint8_t c) {
    static const double mag[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    double v = mag[c & 7];
    return (c & 8) ? -v : v;
}

double rel_err(double a, double b) { return std::abs(b) < 1.0 ? std::abs(a - b) : std::abs(a - b) / std::abs(b); }

void test_q8_synthetic() {
    std::mt19937 rng(20261202);
    std::uniform_int_distribution<int> qi(-127, 127);
    std::uniform_real_distribution<float> xf(-1.f, 1.f);

    for (const auto rc : std::vector<std::pair<int, int>>{{16, 2048}, {2048, 512}, {7680, 2048}, {13, 32}}) {
        const int rows = rc.first, cols = rc.second;
        std::vector<std::int8_t> w(std::size_t(rows) * cols);
        for (auto& v : w) v = std::int8_t(qi(rng));
        std::vector<std::uint16_t> sc(std::size_t(rows) * cols / 32);
        for (auto& v : sc) { __half h = __float2half(xf(rng) * 0.02f); std::memcpy(&v, &h, 2); }
        std::vector<float> x(cols), y_gpu(rows, -1.f), y_cpu(rows, 0.f), y_ora(rows, 0.f);
        for (auto& v : x) v = xf(rng);

        // fp64 oracle in llama's q8_1-activation convention (quantizer + f16-returned d, see
        // q8_gemv.h): int dot is exact, per-block product accumulated in double.
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int b = 0; b < cols / 32; ++b) {
                float amax = 0.f;
                for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(x[b * 32 + j]));
                const float d32 = amax / 127.0f;
                long sumi = 0;  // int64 to stay exact beyond int32 margin (same values)
                for (int j = 0; j < 32; ++j) {
                    const int q = amax == 0.f ? 0 : (int)roundf(x[b * 32 + j] / d32);
                    sumi += (long)w[std::size_t(r) * cols + b * 32 + j] * q;
                }
                float dh; __half hi = __float2half_rn(d32); dh = __half2float(hi);
                acc += double(double(f16f(sc[std::size_t(r) * cols / 32 + b])) * double(dh)) * double(sumi);
            }
            y_ora[r] = float(acc);
        }

        Q8GemvArgs a;
        a.rows = rows; a.cols = cols;
        std::int8_t* dw; std::uint16_t* dsc; float *dx, *dy;
        cudaMalloc(&dw, w.size()); cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&dsc, sc.size() * 2); cudaMemcpy(dsc, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dx, cols * 4); cudaMemcpy(dx, x.data(), cols * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&dy, rows * 4);
        a.w = dw; a.sc = dsc; a.x = dx; a.y = dy;
        CHECK(q8_gemv(a, 0) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        cudaMemcpy(y_gpu.data(), dy, rows * 4, cudaMemcpyDeviceToHost);
        Q8GemvArgs ac;  // host pointers: same planes, cpu side
        ac.w = w.data(); ac.sc = sc.data(); ac.x = x.data(); ac.y = y_cpu.data();
        ac.rows = rows; ac.cols = cols;
        q8_gemv_cpu(ac);

        double worst_k = 0, worst_c = 0;
        for (int r = 0; r < rows; ++r) {
            worst_k = std::max(worst_k, rel_err(y_gpu[r], y_ora[r]));
            worst_c = std::max(worst_c, rel_err(y_cpu[r], y_ora[r]));
        }
        CHECK(worst_k < 2e-5);
        CHECK(worst_c < 2e-5);
        std::fprintf(stderr, "q8 synthetic %dx%d: kernel max rel %.2e, cpu-ref %.2e\n", rows, cols, worst_k, worst_c);
        cudaFree(dw); cudaFree(dsc); cudaFree(dx); cudaFree(dy);
    }
}

// fp64 oracle directly over the raw ggml block bytes of one tensor
std::vector<float> oracle_from_blocks(GgufFile& f, const GgufTensor& gt, const std::vector<float>& x, int nrows) {
    std::vector<std::uint8_t> blob(std::size_t(gt.bytes));
    f.read(gt, blob.data());
    const int cols = int(gt.shape[0]);
    std::vector<float> y(nrows, 0.f);
    for (int r = 0; r < nrows; ++r) {
        double acc = 0.0;
        if (gt.type == GgmlType::Q8_0) {
            // llama q8_1-activation convention over RAW blocks (see q8_gemv.h header)
            const auto* rb = blob.data() + std::size_t(r) * (cols / 32) * 34;
            for (int b = 0; b < cols / 32; ++b) {
                __half h; std::memcpy(&h, rb + b * 34, 2);
                float amax = 0.f;
                for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(x[b * 32 + j]));
                const float d32 = amax / 127.0f;
                long sumi = 0;
                for (int j = 0; j < 32; ++j) {
                    const int q = amax == 0.f ? 0 : (int)roundf(x[b * 32 + j] / d32);
                    sumi += (long)std::int8_t(rb[b * 34 + 2 + j]) * q;
                }
                const float dh = __half2float(__float2half_rn(d32));
                acc += double(double(f16f(*reinterpret_cast<std::uint16_t*>(&h))) * double(dh)) * double(sumi);
            }
        } else {  // NVFP4
            const auto* rb = blob.data() + std::size_t(r) * (cols / 64) * 36;
            for (int b = 0; b < cols / 64; ++b) {
                for (int k = 0; k < 4; ++k) {
                    const double s = e4m3(rb[b * 36 + k]);
                    for (int j = 0; j < 16; ++j) {
                        const std::uint8_t byte = rb[b * 36 + 4 + k * 8 + j / 2];
                        const std::uint8_t code = (j & 1) ? (byte >> 4) : (byte & 0xF);
                        acc += s * e2m1(code) * double(x[b * 64 + k * 16 + j]);
                    }
                }
            }
        }
        y[r] = float(acc);
    }
    return y;
}

void test_real(const char* env, bool ffn_is_nvfp4) {
    const char* path = std::getenv(env);
    if (!path) {
        std::fprintf(stderr, "SKIP %s\n", env);
        return;
    }
    GgufFile f(path);  // kept open for raw-block oracle reads
    Lfm3Weights W(path);
    std::fprintf(stderr, "%s: loaded %.1f MB device planes in %.0f ms\n", env, double(W.device_bytes()) / 1e6,
                 W.load_ms());

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> xf(-1.f, 1.f);

    struct Case { Role role; int layer; };
    // FfnDown is NVFP4 in the repack file — the q8 case list only runs it where it is q8.
    std::vector<Case> q8_cases = {{Role::AttnQ, 2}, {Role::ConvIn, 0}, {Role::TokEmb, -1}};
    if (!ffn_is_nvfp4) q8_cases.insert(q8_cases.begin(), {Role::FfnDown, 0});
    const int probe_rows = 37;  // odd, off every kRowsPerBlock boundary

    for (const auto& c : q8_cases) {
        const Entry& e = W.at(c.role, c.layer);
        CHECK(e.stored == Stored::Q8);
        std::vector<float> x(std::size_t(e.cols)), y_e2e(std::size_t(e.rows), 0.f);
        for (auto& v : x) v = xf(rng);
        Q8GemvArgs a;
        a.w = static_cast<const std::int8_t*>(e.data);
        a.sc = static_cast<const std::uint16_t*>(e.scales);
        float *dx, *dy;
        cudaMalloc(&dx, x.size() * 4); cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&dy, probe_rows * 4);
        a.x = dx; a.y = dy; a.rows = probe_rows; a.cols = e.cols;
        CHECK(q8_gemv(a, 0) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<float> y_gpu(probe_rows);
        cudaMemcpy(y_gpu.data(), dy, probe_rows * 4, cudaMemcpyDeviceToHost);
        cudaFree(dx); cudaFree(dy);
        // oracle: same x, raw blocks (TokEmb: rows are vocab rows, still contiguous blocks)
        const auto* gt = f.find(name_of(c.role, c.layer));
        CHECK(gt != nullptr);
        auto y_ora = oracle_from_blocks(f, *gt, x, probe_rows);
        double worst = 0;
        for (int r = 0; r < probe_rows; ++r) worst = std::max(worst, rel_err(y_gpu[r], y_ora[r]));
        CHECK(worst < 2e-5);
        std::fprintf(stderr, "  q8 %s: max rel %.2e\n", std::string(name_of(c.role, c.layer)).c_str(), worst);
    }

    if (ffn_is_nvfp4) {
        const Entry& e = W.at(Role::FfnGate, 0);
        CHECK(e.stored == Stored::Nvfp4);
        CHECK(e.scale != 1.0f);
        std::vector<float> x(std::size_t(e.cols)), y_ora;
        for (auto& v : x) v = xf(rng);
        const auto* gt = f.find(name_of(Role::FfnGate, 0));
        y_ora = oracle_from_blocks(f, *gt, x, probe_rows);
        // the shared kernel's final y *= args.scale (per-tensor f32 from ".scale"); fold it into the oracle
        for (auto& v : y_ora) v *= e.scale;
        kernels::quant::Nvfp4GemvArgs a;
        a.w = static_cast<const std::uint8_t*>(e.data);
        a.scales = static_cast<const std::uint8_t*>(e.scales);
        a.scale = e.scale;
        a.rows = probe_rows; a.cols = e.cols;
        float *dx, *dy;
        cudaMalloc(&dx, x.size() * 4); cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&dy, probe_rows * 4);
        a.x = dx; a.y = dy;
        CHECK(kernels::quant::nvfp4_gemv(a, 0) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<float> y_gpu(probe_rows);
        cudaMemcpy(y_gpu.data(), dy, probe_rows * 4, cudaMemcpyDeviceToHost);
        std::vector<float> y_cpu(probe_rows);
        kernels::quant::Nvfp4GemvArgs ac = a;  // host planes are the same split arrays; only x/y host-side
        std::vector<float> xc = x;
        ac.x = xc.data();
        ac.y = y_cpu.data();
        // w/scales are device pointers; the CPU reference needs host copies of the planes
        std::vector<std::uint8_t> hw(std::size_t(e.cols) / 2 * probe_rows), hs(std::size_t(e.cols) / 16 * probe_rows);
        cudaMemcpy(hw.data(), a.w, hw.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(hs.data(), a.scales, hs.size(), cudaMemcpyDeviceToHost);
        ac.w = hw.data();
        ac.scales = hs.data();
        kernels::quant::nvfp4_gemv_cpu(ac);
        cudaFree(dx); cudaFree(dy);
        double worst_o = 0, worst_c = 0;
        for (int r = 0; r < probe_rows; ++r) {
            worst_o = std::max(worst_o, rel_err(y_gpu[r], y_ora[r]));
            worst_c = std::max(worst_c, rel_err(y_cpu[r], y_ora[r]));
        }
        CHECK(worst_o < 2e-5);
        CHECK(worst_c < 2e-5);
        std::fprintf(stderr, "  nvfp4 ffn_gate blk0: kernel-oracle %.2e, cpu-oracle %.2e\n", worst_o, worst_c);
    }
}

} // namespace

int main() {
    if (cudaFree(0) != cudaSuccess) {
        std::fprintf(stderr, "SKIP model_lfm3_gemv: no CUDA device\n");
        return 0;
    }
    test_q8_synthetic();
    test_real("OBLINFER_LFM3_Q8_GGUF", false);
    test_real("OBLINFER_LFM3_NVFP4_GGUF", true);
    if (failures) {
        std::fprintf(stderr, "FAILED: %d checks\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ALL PASS\n");
    return 0;
}
