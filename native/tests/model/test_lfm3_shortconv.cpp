// Step-5 gate for the fused shortconv:
//  a) synthetic: 12 decode steps vs an fp64 oracle that consumes z, w AND state each step;
//  b) synthetic: the T=12 chunk kernel from a fresh state must equal the 12-step decode chain
//     BITWISE (identical float op order in both kernels — any divergence is a real bug);
//  c) real files: blk.0 composed chain in_proj GEMV -> shortconv -> out_proj GEMV on GPU vs the
//     host q8_gemv_cpu planes + fp64 conv.

#include "arch/lfm3/kernels/quant/q8_gemv.h"
#include "arch/lfm3/kernels/shortconv.h"
#include "arch/lfm3/model/model_data.h"
#include "arch/lfm3/model/weights.h"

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

using namespace oblinfer::arch::lfm3;

std::vector<float> conv_step_fp64(const std::vector<float>& z, const std::vector<float>& w,
                                  std::vector<double>& st, std::vector<float>& y_out) {
    y_out.assign(HIDDEN, 0.f);
    for (int e = 0; e < HIDDEN; ++e) {
        const double v = double(z[e]) * double(z[2 * HIDDEN + e]);
        double sum = w[std::size_t(e) * 7 + 6] * v;
        for (int j = 0; j < 6; ++j) sum += w[std::size_t(e) * 7 + j] * st[std::size_t(e) * 6 + j];
        y_out[e] = float(double(z[HIDDEN + e]) * sum);
        for (int j = 0; j < 5; ++j) st[std::size_t(e) * 6 + j] = st[std::size_t(e) * 6 + j + 1];
        st[std::size_t(e) * 6 + 5] = v;
    }
    return y_out;
}

void test_synthetic() {
    std::mt19937 rng(555);
    std::uniform_real_distribution<float> uf(-1.5f, 1.5f);
    std::vector<float> z(3 * HIDDEN), w(HIDDEN * 7);
    std::vector<float> st0(HIDDEN * 6);
    for (auto& v : z) v = uf(rng);
    for (auto& v : w) v = uf(rng) * 0.3f;
    for (auto& v : st0) v = uf(rng);

    std::vector<double> st_oracle(st0.begin(), st0.end());
    std::vector<float> zsteps[12];
    for (auto& s : zsteps) { s.assign(3 * HIDDEN, 0.f); for (auto& v : s) v = uf(rng); }

    float *dz, *dw, *dst, *dy;
    cudaMalloc(&dw, w.size() * 4); cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dst, st0.size() * 4); cudaMemcpy(dst, st0.data(), st0.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dz, 3 * HIDDEN * 4);
    cudaMalloc(&dy, 12 * HIDDEN * 4);

    std::vector<float> y_dec(12 * HIDDEN);
    double worst = 0.0;
    std::vector<float> y_one;
    for (int t = 0; t < 12; ++t) {
        cudaMemcpy(dz, zsteps[t].data(), 3 * HIDDEN * 4, cudaMemcpyHostToDevice);
        CHECK(shortconv_decode(dz, dw, dst, dy + t * HIDDEN, 0) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        conv_step_fp64(zsteps[t], w, st_oracle, y_one);  // y_one := fp64 oracle for this step
        std::vector<float> gpu(HIDDEN);
        cudaMemcpy(gpu.data(), dy + std::size_t(t) * HIDDEN, HIDDEN * 4, cudaMemcpyDeviceToHost);
        for (int e = 0; e < HIDDEN; ++e) {
            const double a = gpu[e], b = y_one[e];
            worst = std::max(worst, std::abs(b) < 1.0 ? std::abs(a - b) : std::abs(a - b) / std::abs(b));
        }
    }
    CHECK(worst < 2e-5);
    std::fprintf(stderr, "shortconv decode-vs-fp64: max rel %.2e\n", worst);

    // state after the 12 decode steps must match the oracle chain's state
    std::vector<float> st_gpu(HIDDEN * 6);
    cudaMemcpy(st_gpu.data(), dst, st_gpu.size() * 4, cudaMemcpyDeviceToHost);
    double sworst = 0;
    for (std::size_t k = 0; k < st_gpu.size(); ++k) {
        const double a = st_gpu[k], b = st_oracle[k];
        sworst = std::max(sworst, std::abs(b) < 1.0 ? std::abs(a - b) : std::abs(a - b) / std::abs(b));
    }
    CHECK(sworst < 2e-5);

    // chunk kernel from fresh state == decode chain bitwise (same op order)
    cudaMemcpy(dst, st0.data(), st0.size() * 4, cudaMemcpyHostToDevice);
    std::vector<float> zcat(12 * 3 * HIDDEN);
    for (int t = 0; t < 12; ++t) std::memcpy(&zcat[std::size_t(t) * 3 * HIDDEN], zsteps[t].data(), 3 * HIDDEN * 4);
    float* dz2;  // chunk input needs all 12 rows: the single-token dz is too small
    cudaMalloc(&dz2, zcat.size() * 4);
    cudaMemcpy(dz2, zcat.data(), zcat.size() * 4, cudaMemcpyHostToDevice);
    float* dy2;
    cudaMalloc(&dy2, 12 * HIDDEN * 4);
    CHECK(shortconv_chunk(dz2, dw, dst, dy2, 12, 0) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> y_chunk(12 * HIDDEN), y_decode(12 * HIDDEN);
    cudaMemcpy(y_chunk.data(), dy2, y_chunk.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(y_decode.data(), dy, y_decode.size() * 4, cudaMemcpyDeviceToHost);
    CHECK(y_chunk == y_decode);  // bitwise (identical op order)
    std::vector<float> st_chunk(HIDDEN * 6);
    cudaMemcpy(st_chunk.data(), dst, st_chunk.size() * 4, cudaMemcpyDeviceToHost);
    CHECK(st_chunk == st_gpu);   // and so is the final state
    std::fprintf(stderr, "shortconv chunk-vs-decode bitwise: %s\n",
                 (y_chunk == y_decode && st_chunk == st_gpu) ? "OK" : "DIFF");

    cudaFree(dz); cudaFree(dz2); cudaFree(dw); cudaFree(dst); cudaFree(dy); cudaFree(dy2);
}

void test_real_chain() {
    const char* path = std::getenv("OBLINFER_LFM3_Q8_GGUF");
    if (!path) {
        std::fprintf(stderr, "SKIP shortconv real chain: set OBLINFER_LFM3_Q8_GGUF\n");
        return;
    }
    Lfm3Weights W(path);
    const Entry& in = W.at(Role::ConvIn, 0);
    const Entry& kern = W.at(Role::ConvKernel, 0);
    const Entry& out = W.at(Role::ConvOut, 0);
    CHECK(in.stored == Stored::Q8 && out.stored == Stored::Q8 && kern.stored == Stored::F32);
    CHECK(in.cols == HIDDEN && in.rows == 3 * HIDDEN);
    CHECK(kern.rows == HIDDEN && kern.cols == 7);
    CHECK(out.cols == HIDDEN && out.rows == HIDDEN);

    std::mt19937 rng(9);
    std::uniform_real_distribution<float> uf(-1.f, 1.f);
    std::vector<float> cur(HIDDEN), st0(HIDDEN * 6, 0.f);
    for (auto& v : cur) v = uf(rng);

    // GPU chain
    float *dcur, *dz, *dst, *dy1, *dy2;
    cudaMalloc(&dcur, HIDDEN * 4); cudaMemcpy(dcur, cur.data(), HIDDEN * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dz, 3 * HIDDEN * 4);
    cudaMalloc(&dst, st0.size() * 4); cudaMemcpy(dst, st0.data(), st0.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dy1, 3 * HIDDEN * 4); cudaMalloc(&dy2, HIDDEN * 4);
    Q8GemvArgs a;
    a.w = static_cast<const std::int8_t*>(in.data); a.sc = static_cast<const std::uint16_t*>(in.scales);
    a.x = dcur; a.y = dz; a.rows = in.rows; a.cols = in.cols;
    CHECK(q8_gemv(a, 0) == cudaSuccess);
    CHECK(shortconv_decode(dz, static_cast<const float*>(kern.data), dst, dy1, 0) == cudaSuccess);
    a.w = static_cast<const std::int8_t*>(out.data); a.sc = static_cast<const std::uint16_t*>(out.scales);
    a.x = dy1; a.y = dy2; a.rows = out.rows; a.cols = out.cols;
    CHECK(q8_gemv(a, 0) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> gpu_out(HIDDEN);
    cudaMemcpy(gpu_out.data(), dy2, HIDDEN * 4, cudaMemcpyDeviceToHost);

    // host chain: cpu gemv on host-copied planes + fp64 conv
    std::vector<std::int8_t> win(std::size_t(in.rows) * in.cols);
    std::vector<std::uint16_t> wsc(std::size_t(in.rows) * in.cols / 32);
    std::vector<std::int8_t> won(std::size_t(out.rows) * out.cols);
    std::vector<std::uint16_t> wos(std::size_t(out.rows) * out.cols / 32);
    std::vector<float> wkern(HIDDEN * 7);
    cudaMemcpy(win.data(), in.data, win.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(wsc.data(), in.scales, wsc.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(won.data(), out.data, won.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(wos.data(), out.scales, wos.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(wkern.data(), kern.data, wkern.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<float> z_h(3 * HIDDEN), y_h(HIDDEN), y_fin(HIDDEN);
    Q8GemvArgs h;
    h.w = win.data(); h.sc = wsc.data(); h.x = cur.data(); h.y = z_h.data(); h.rows = in.rows; h.cols = in.cols;
    q8_gemv_cpu(h);
    std::vector<double> st_oracle(st0.begin(), st0.end());
    conv_step_fp64(z_h, wkern, st_oracle, y_h);
    h.w = won.data(); h.sc = wos.data(); h.x = y_h.data(); h.y = y_fin.data(); h.rows = out.rows; h.cols = out.cols;
    q8_gemv_cpu(h);

    double worst = 0;
    for (int e = 0; e < HIDDEN; ++e) {
        const double a = gpu_out[e], b = y_fin[e];
        worst = std::max(worst, std::abs(b) < 1.0 ? std::abs(a - b) : std::abs(a - b) / std::abs(b));
    }
    CHECK(worst < 5e-5);
    std::fprintf(stderr, "shortconv real blk.0 chain vs host: max rel %.2e\n", worst);
    cudaFree(dcur); cudaFree(dz); cudaFree(dst); cudaFree(dy1); cudaFree(dy2);
}

} // namespace

int main() {
    if (cudaFree(0) != cudaSuccess) {
        std::fprintf(stderr, "SKIP model_lfm3_shortconv: no CUDA device\n");
        return 0;
    }
    test_synthetic();
    test_real_chain();
    if (failures) {
        std::fprintf(stderr, "FAILED: %d checks\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ALL PASS\n");
    return 0;
}
