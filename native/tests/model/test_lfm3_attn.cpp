// Step-6 gate for the attention kernels:
//  a) norm_rope_store vs fp64 oracle, both freqs modes: a RANDOM loaded tensor (a kernel that
//     wrongly computes from theta fails here) and runtime-theta (swa);
//  b) attn_decode vs naive fp64 softmax: n=1, n=512 full rows, and the swa ring mid-wrap (pos=300,
//     n_valid=256, slots crossing the 256 boundary);
//  c) real weights: blk.2 (full) and blk.4 (swa) two-token GPU chain (q8_gemv -> norm_rope_store ->
//     attn_decode -> q8_gemv wo) vs the host chain (q8_gemv_cpu + fp64 attention) on loaded planes.

#include "arch/lfm3/kernels/attn/attn.h"
#include "arch/lfm3/kernels/quant/q8_gemv.h"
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

constexpr float EPS = 1e-5f;

template <class T>
std::vector<T> fetch_as(const void* p, std::size_t elems) {
    std::vector<T> o(elems);
    cudaMemcpy(o.data(), p, elems * sizeof(T), cudaMemcpyDeviceToHost);
    return o;
}

// device int cell for the graphable pos argument
int* dcell(int v) {
    int* d = nullptr;
    cudaMalloc(&d, sizeof(int));
    cudaMemcpy(d, &v, sizeof(int), cudaMemcpyHostToDevice);
    return d;
}

double rms_norm_ref(const float* x, const float* w, int d, double* out) {  // returns ms
    double ss = 0;
    for (int i = 0; i < HEAD_DIM; ++i) ss += double(x[i]) * x[i];
    const double ms = ss / HEAD_DIM;
    const double r = 1.0 / std::sqrt(ms + double(EPS));
    for (int i = 0; i < HEAD_DIM; ++i) out[i] = double(x[i]) * r * double(w[i]);
    (void)d;
    return ms;
}

// fp64 oracle: per-head norm + llama-exact rope (angle = pos * ts^i / factor[i]) into dst
void norm_rope_oracle(const float* src, const float* w, double ts, const double* fac, int pos, float* dst) {
    double xn[HEAD_DIM];
    rms_norm_ref(src, w, 0, xn);
    for (int i = 0; i < HEAD_DIM / 2; ++i) {
        double ang = double(pos) * std::pow(ts, double(i));
        if (fac) ang /= fac[i];
        const double c = std::cos(ang), s = std::sin(ang);
        const double a = xn[i], b = xn[i + HEAD_DIM / 2];
        dst[i] = float(a * c - b * s);
        dst[i + HEAD_DIM / 2] = float(b * c + a * s);
    }
}

double worst_rel(const std::vector<float>& a, const std::vector<float>& b) {
    double w = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        w = std::max(w, std::abs(y) < 1.0 ? std::abs(x - y) : std::abs(x - y) / std::abs(y));
    }
    return w;
}

void test_norm_rope() {
    std::mt19937 rng(606);
    std::uniform_real_distribution<float> uf(-2.f, 2.f);
    std::vector<float> q(HEADS * HEAD_DIM), k(KV_HEADS * HEAD_DIM), qn(HEAD_DIM), kn(HEAD_DIM);
    std::vector<float> fr(HEAD_DIM / 2);
    for (auto& v : q) v = uf(rng);
    for (auto& v : k) v = uf(rng) * 0.5f;
    for (auto& v : qn) v = 0.5f + uf(rng) * 0.5f;
    for (auto& v : kn) v = 0.5f + uf(rng) * 0.5f;
    std::uniform_real_distribution<float> ufr(0.001f, 1.f);
    for (auto& x : fr) x = ufr(rng);  // random VALUES pin the tensor path: computing from theta instead fails

    const int pos = 137;
    const double ts_full = std::pow(1e6f, -2.0f / HEAD_DIM);  // llama host math (float base)
    const double ts_swa = std::pow(1e4f, -2.0f / HEAD_DIM);
    // the tensor holds FACTORS (divided into the angle), not frequencies:
    std::vector<double> fr64(fr.begin(), fr.end());
    std::vector<float> q_ref(HEADS * HEAD_DIM), k_ref(KV_HEADS * HEAD_DIM);
    for (int h = 0; h < HEADS; ++h) norm_rope_oracle(&q[h * HEAD_DIM], qn.data(), ts_full, fr64.data(), pos, &q_ref[h * HEAD_DIM]);
    for (int h = 0; h < KV_HEADS; ++h) norm_rope_oracle(&k[h * HEAD_DIM], kn.data(), ts_full, fr64.data(), pos, &k_ref[h * HEAD_DIM]);

    float *dq, *dk, *dqn, *dkn, *dfr, *dqo, *dkc;
    cudaMalloc(&dq, q.size() * 4); cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dk, k.size() * 4); cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dqn, qn.size() * 4); cudaMemcpy(dqn, qn.data(), qn.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dkn, kn.size() * 4); cudaMemcpy(dkn, kn.data(), kn.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dfr, fr.size() * 4); cudaMemcpy(dfr, fr.data(), fr.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dqo, q.size() * 4);
    cudaMalloc(&dkc, (std::size_t(pos) + 1) * KV_HEADS * HEAD_DIM * 4);
    int* dpos = dcell(pos);
    CHECK(norm_rope_store(dq, dk, nullptr, dqn, dkn, dfr, float(ts_full), EPS, dpos, 0, dqo, dkc,
                          nullptr, 0) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> q_gpu(q.size()), k_gpu(k.size());
    cudaMemcpy(q_gpu.data(), dqo, q.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(k_gpu.data(), dkc + std::size_t(pos) * KV_HEADS * HEAD_DIM, k.size() * 4, cudaMemcpyDeviceToHost);
    const double wq = worst_rel(q_gpu, q_ref), wk = worst_rel(k_gpu, k_ref);
    CHECK(wq < 2e-4 && wk < 2e-4);
    std::fprintf(stderr, "norm_rope full(freqs tensor): q %.2e k %.2e\n", wq, wk);

    // swa path: no factor tensor, theta_scale of 1e4
    for (int h = 0; h < HEADS; ++h) norm_rope_oracle(&q[h * HEAD_DIM], qn.data(), ts_swa, nullptr, pos, &q_ref[h * HEAD_DIM]);
    CHECK(norm_rope_store(dq, dk, nullptr, dqn, dkn, nullptr, float(ts_swa), EPS, dpos, 0, dqo, dkc,
                          nullptr, 0) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    cudaMemcpy(q_gpu.data(), dqo, q.size() * 4, cudaMemcpyDeviceToHost);
    const double ws = worst_rel(q_gpu, q_ref);
    CHECK(ws < 2e-4);
    std::fprintf(stderr, "norm_rope swa(runtime theta): q %.2e\n", ws);

    cudaFree(dpos);
    cudaFree(dq); cudaFree(dk); cudaFree(dqn); cudaFree(dkn); cudaFree(dfr); cudaFree(dqo); cudaFree(dkc);
}

void softmax_oracle(const std::vector<double>& q, const std::vector<double>& kc,
                    const std::vector<double>& vc, const std::vector<double>& gate, int n_valid, int pos,
                    std::vector<double>& y) {
    y.assign(HEADS * HEAD_DIM, 0.0);
    for (int h = 0; h < HEADS; ++h) {
        const int kvb = h / (HEADS / KV_HEADS);
        std::vector<double> scores(n_valid);
        double mx = -INFINITY;
        for (int t = 0; t < n_valid; ++t) {
            double s = 0;
            for (int d = 0; d < HEAD_DIM; ++d) s += q[h * HEAD_DIM + d] * kc[std::size_t(t) * KV_HEADS * HEAD_DIM + kvb * HEAD_DIM + d];
            scores[t] = s / std::sqrt(double(HEAD_DIM));
            mx = std::max(mx, scores[t]);
        }
        double z = 0;
        for (auto& s : scores) { s = std::exp(s - mx); z += s; }
        for (int t = 0; t < n_valid; ++t) {
            const double w = scores[t] / z;
            for (int d = 0; d < HEAD_DIM; ++d)
                y[h * HEAD_DIM + d] += w * vc[std::size_t(t) * KV_HEADS * HEAD_DIM + kvb * HEAD_DIM + d];
        }
        const double g = 1.0 / (1.0 + std::exp(-gate[h]));
        for (int d = 0; d < HEAD_DIM; ++d) y[h * HEAD_DIM + d] *= g;
    }
    (void)pos;
}

void test_decode(int n_valid, int pos, bool ring) {
    std::mt19937 rng(707 + n_valid);
    std::uniform_real_distribution<float> uf(-1.f, 1.f);
    std::vector<float> q(HEADS * HEAD_DIM), kc(std::size_t(n_valid) * KV_HEADS * HEAD_DIM),
        vc(kc.size()), gate(HEADS);
    for (auto* p : {&q, &kc, &vc, &gate}) for (auto& v : *p) v = uf(rng) * (p == &gate ? 3.f : 1.f);

    // device cache geometry: full = rows [0..n_valid); ring = slots t%256 for t in (pos-n_valid..pos]
    const int cap = ring ? SWA_WINDOW : n_valid;
    std::vector<float> kcache(std::size_t(cap) * KV_HEADS * HEAD_DIM, 0.f), vcache(kcache.size());
    for (int t = 0; t < n_valid; ++t) {
        const int slot = ring ? ((pos - n_valid + 1 + t) % SWA_WINDOW) : t;
        std::memcpy(&kcache[std::size_t(slot) * KV_HEADS * HEAD_DIM], &kc[std::size_t(t) * KV_HEADS * HEAD_DIM],
                    KV_HEADS * HEAD_DIM * 4);
        std::memcpy(&vcache[std::size_t(slot) * KV_HEADS * HEAD_DIM], &vc[std::size_t(t) * KV_HEADS * HEAD_DIM],
                    KV_HEADS * HEAD_DIM * 4);
    }

    std::vector<double> q64(q.begin(), q.end()), g64(gate.begin(), gate.end()), kc64(kc.begin(), kc.end()),
                        vc64(vc.begin(), vc.end());
    std::vector<double> y_ref;
    softmax_oracle(q64, kc64, vc64, g64, n_valid, pos, y_ref);

    float *dq, *dk, *dv, *dg, *dy;
    cudaMalloc(&dq, q.size() * 4); cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dk, kcache.size() * 4); cudaMemcpy(dk, kcache.data(), kcache.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dv, vcache.size() * 4); cudaMemcpy(dv, vcache.data(), vcache.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dg, gate.size() * 4); cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dy, q.size() * 4);
    int* dpos = dcell(pos);
    const int maxch = (std::max(pos + 1, n_valid) + ATTN_CHUNK - 1) / ATTN_CHUNK + 1;
    float *sm, *sl, *so;
    cudaMalloc(&sm, HEADS * maxch * 4); cudaMalloc(&sl, HEADS * maxch * 4);
    cudaMalloc(&so, std::size_t(HEADS) * maxch * HEAD_DIM * 4);
    CHECK(attn_decode(dq, dk, dv, dg, dpos, ring ? SWA_WINDOW : 0, sm, sl, so, maxch, dy, 0) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> y_gpu(q.size());
    cudaMemcpy(y_gpu.data(), dy, q.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<float> y_f(y_ref.begin(), y_ref.end());
    const double w = worst_rel(y_gpu, y_f);
    CHECK(w < 5e-5);
    std::fprintf(stderr, "attn_decode n=%d pos=%d ring=%d: %.2e\n", n_valid, pos, int(ring), w);
    cudaFree(sm); cudaFree(sl); cudaFree(so);
    cudaFree(dpos);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(dy);
}

// ---- real weights two-token chain (blk.2 full, blk.4 swa) ----
void real_chain(Lfm3Weights& W, int il, bool swa) {
    const Entry& wq = W.at(Role::AttnQ, il);
    const Entry& wk = W.at(Role::AttnK, il);
    const Entry& wv = W.at(Role::AttnV, il);
    const Entry& wg = W.at(Role::AttnGate, il);
    const Entry& wo = W.at(Role::AttnO, il);
    const Entry& qn = W.at(Role::QNorm, il);
    const Entry& kn = W.at(Role::KNorm, il);
    std::vector<float> fr;
    if (!swa) {  // freqs plane f32[64]
        const Entry& e = W.at(Role::RopeFreqs, -1);
        fr.resize(HEAD_DIM / 2);
        cudaMemcpy(fr.data(), e.data, fr.size() * 4, cudaMemcpyDeviceToHost);
    }

    std::mt19937 rng(808 + il);
    std::uniform_real_distribution<float> uf(-1.f, 1.f);
    float* sm2 = nullptr;
    float* sl2 = nullptr;
    float* so2 = nullptr;
    int mc2 = 0;

    // host plane copies for the cpu chain
    auto q8 = [&](const Entry& e) {
        const std::size_t n = std::size_t(e.rows) * e.cols;
        return std::make_pair(fetch_as<std::int8_t>(e.data, n), fetch_as<std::uint16_t>(e.scales, n / 32));
    };
    const auto [q8w, q8s] = q8(wq);
    const auto [k8w, k8s] = q8(wk);
    const auto [v8w, v8s] = q8(wv);
    const auto [g8w, g8s] = q8(wg);
    const auto [o8w, o8s] = q8(wo);
    std::vector<float> qnw(HEAD_DIM), knw(HEAD_DIM);
    cudaMemcpy(qnw.data(), qn.data, HEAD_DIM * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(knw.data(), kn.data, HEAD_DIM * 4, cudaMemcpyDeviceToHost);

    // GPU scratch
    const int cap = swa ? SWA_WINDOW : 4;
    float *dq, *dk, *dv, *dgate, *dqn, *dkn, *dfr, *dqc, *dvc, *dy, *dwo;
    cudaMalloc(&dq, HEADS * HEAD_DIM * 4); cudaMalloc(&dk, KV_HEADS * HEAD_DIM * 4);
    cudaMalloc(&dv, KV_HEADS * HEAD_DIM * 4); cudaMalloc(&dgate, HEADS * 4);
    cudaMalloc(&dqn, HEAD_DIM * 4); cudaMemcpy(dqn, qn.data, HEAD_DIM * 4, cudaMemcpyDeviceToDevice);
    cudaMalloc(&dkn, HEAD_DIM * 4); cudaMemcpy(dkn, kn.data, HEAD_DIM * 4, cudaMemcpyDeviceToDevice);
    cudaMalloc(&dfr, swa ? 0 : HEAD_DIM / 2 * 4);
    if (!swa) cudaMemcpy(dfr, fr.data(), HEAD_DIM / 2 * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dqc, std::size_t(cap) * KV_HEADS * HEAD_DIM * 4); cudaMemset(dqc, 0, std::size_t(cap) * KV_HEADS * HEAD_DIM * 4);
    cudaMalloc(&dvc, std::size_t(cap) * KV_HEADS * HEAD_DIM * 4); cudaMemset(dvc, 0, std::size_t(cap) * KV_HEADS * HEAD_DIM * 4);
    cudaMalloc(&dy, HEADS * HEAD_DIM * 4); cudaMalloc(&dwo, HIDDEN * 4);

    float *dx, *dzq, *dzk, *dzv, *dzc;
    cudaMalloc(&dx, HIDDEN * 4);
    cudaMalloc(&dzq, HEADS * HEAD_DIM * 4); cudaMalloc(&dzk, KV_HEADS * HEAD_DIM * 4);
    cudaMalloc(&dzv, KV_HEADS * HEAD_DIM * 4); cudaMalloc(&dzc, HEADS * 4);
    int* dpos_dev = dcell(0);

    // host accumulators for the oracle chain
    std::vector<std::vector<float>> hq(2), hk(2), hv(2), hg(2), hout(2);

    for (int t = 0; t < 2; ++t) {
        std::vector<float> cur(HIDDEN);
        for (auto& x : cur) x = uf(rng);
        cudaMemcpy(dx, cur.data(), HIDDEN * 4, cudaMemcpyHostToDevice);

        Q8GemvArgs a;
        a.rows = wq.rows; a.cols = wq.cols; a.x = dx; a.y = dzq;
        a.w = static_cast<const std::int8_t*>(wq.data); a.sc = static_cast<const std::uint16_t*>(wq.scales);
        CHECK(q8_gemv(a, 0) == cudaSuccess);
        a.rows = wk.rows; a.cols = wk.cols; a.w = static_cast<const std::int8_t*>(wk.data); a.sc = static_cast<const std::uint16_t*>(wk.scales); a.y = dzk;
        CHECK(q8_gemv(a, 0) == cudaSuccess);
        a.rows = wv.rows; a.cols = wv.cols; a.w = static_cast<const std::int8_t*>(wv.data); a.sc = static_cast<const std::uint16_t*>(wv.scales); a.y = dzv;
        CHECK(q8_gemv(a, 0) == cudaSuccess);
        a.rows = wg.rows; a.cols = wg.cols; a.w = static_cast<const std::int8_t*>(wg.data); a.sc = static_cast<const std::uint16_t*>(wg.scales); a.y = dzc;
        CHECK(q8_gemv(a, 0) == cudaSuccess);
        const float ts = swa ? powf(ROPE_THETA_SWA, -2.0f / HEAD_DIM) : powf(ROPE_THETA_FULL, -2.0f / HEAD_DIM);
        const int tv = t;
        cudaMemcpy(dpos_dev, &tv, sizeof(int), cudaMemcpyHostToDevice);  // row from the cell (ring math in-kernel)
        CHECK(norm_rope_store(dzq, dzk, dzv, dqn, dkn, swa ? nullptr : dfr, ts, EPS, dpos_dev,
                              swa ? SWA_WINDOW : 0, dq, dqc, dvc, 0) == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);

        // host mirror of this step
        hq[t].assign(HEADS * HEAD_DIM, 0.f); hk[t].assign(KV_HEADS * HEAD_DIM, 0.f);
        hv[t].assign(KV_HEADS * HEAD_DIM, 0.f); hg[t].assign(HEADS, 0.f);
        Q8GemvArgs h;
        h.x = cur.data();
        h.rows = wq.rows; h.cols = wq.cols; h.w = q8w.data(); h.sc = q8s.data(); h.y = hq[t].data(); q8_gemv_cpu(h);
        h.rows = wk.rows; h.w = k8w.data(); h.sc = k8s.data(); h.y = hk[t].data(); q8_gemv_cpu(h);
        h.rows = wv.rows; h.w = v8w.data(); h.sc = v8s.data(); h.y = hv[t].data(); q8_gemv_cpu(h);
        h.rows = wg.rows; h.w = g8w.data(); h.sc = g8s.data(); h.y = hg[t].data(); q8_gemv_cpu(h);

        // GPU second token needs attention over the accumulated cache (dpos_dev already holds 1)
        if (t == 1) {
            if (!sm2) {  // split-K scratch, one pair per decoder is fine in this serial test
              const int maxch2 = (SWA_WINDOW + ATTN_CHUNK - 1) / ATTN_CHUNK + 1;
              cudaMalloc(&sm2, HEADS * maxch2 * 4); cudaMalloc(&sl2, HEADS * maxch2 * 4);
              cudaMalloc(&so2, std::size_t(HEADS) * maxch2 * HEAD_DIM * 4);
              mc2 = maxch2;
            }
            CHECK(attn_decode(dq, dqc, dvc, dzc, dpos_dev, swa ? SWA_WINDOW : 0, sm2, sl2, so2, mc2,
                              dy, 0) == cudaSuccess);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> y_gpu(HEADS * HEAD_DIM);
            cudaMemcpy(y_gpu.data(), dy, y_gpu.size() * 4, cudaMemcpyDeviceToHost);

            // oracle: norm+rope the host q/k (both tokens), cache them, naive softmax, gate, wo host gemv
            const double ts = swa ? std::pow(double(ROPE_THETA_SWA), -2.0 / HEAD_DIM)
                                  : std::pow(double(ROPE_THETA_FULL), -2.0 / HEAD_DIM);
            std::vector<double> fac64;
            if (!swa) fac64.assign(fr.begin(), fr.end());  // FACTORS from the loaded tensor
            const double* fac = swa ? nullptr : fac64.data();
            std::vector<float> q1(HEADS * HEAD_DIM), k1(KV_HEADS * HEAD_DIM), q2 = q1, k2 = k1;
            for (int hh = 0; hh < HEADS; ++hh) norm_rope_oracle(hq[0].data() + hh * HEAD_DIM, qnw.data(), ts, fac, 0, q1.data() + hh * HEAD_DIM);
            for (int hh = 0; hh < KV_HEADS; ++hh) norm_rope_oracle(hk[0].data() + hh * HEAD_DIM, knw.data(), ts, fac, 0, k1.data() + hh * HEAD_DIM);
            for (int hh = 0; hh < HEADS; ++hh) norm_rope_oracle(hq[1].data() + hh * HEAD_DIM, qnw.data(), ts, fac, 1, q2.data() + hh * HEAD_DIM);
            for (int hh = 0; hh < KV_HEADS; ++hh) norm_rope_oracle(hk[1].data() + hh * HEAD_DIM, knw.data(), ts, fac, 1, k2.data() + hh * HEAD_DIM);
            std::vector<double> q64(q2.begin(), q2.end()), kc64, vc64, g64(hg[1].begin(), hg[1].end());
            // interleaved [t][kvh][d]
            for (int tt = 0; tt < 2; ++tt) {
                const float* kp = tt == 0 ? k1.data() : k2.data();
                const float* vp = hv[tt].data();
                for (std::size_t i = 0; i < std::size_t(KV_HEADS) * HEAD_DIM; ++i) { kc64.push_back(kp[i]); vc64.push_back(vp[i]); }
            }
            std::vector<double> y_ref;
            softmax_oracle(q64, kc64, vc64, g64, 2, 1, y_ref);
            // wo host gemv on the oracle y (fp32 planes same values)
            std::vector<float> y_f(y_ref.begin(), y_ref.end()), out_ref(HIDDEN);
            Q8GemvArgs ho;
            ho.rows = wo.rows; ho.cols = wo.cols; ho.w = o8w.data(); ho.sc = o8s.data(); ho.x = y_f.data(); ho.y = out_ref.data();
            q8_gemv_cpu(ho);
            // GPU wo
            a.rows = wo.rows; a.cols = wo.cols; a.x = dy; a.y = dwo;
            a.w = static_cast<const std::int8_t*>(wo.data); a.sc = static_cast<const std::uint16_t*>(wo.scales);
            CHECK(q8_gemv(a, 0) == cudaSuccess);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> out_gpu(HIDDEN);
            cudaMemcpy(out_gpu.data(), dwo, HIDDEN * 4, cudaMemcpyDeviceToHost);
            // compare GPU y vs oracle y BEFORE wo (wo amplifies; two checks localize bugs)
            const double wy = worst_rel(y_gpu, y_f);
            const double wo_err = worst_rel(out_gpu, out_ref);
            CHECK(wy < 5e-5);
            CHECK(wo_err < 1e-4);
            std::fprintf(stderr, "real blk.%d (%s): attn %.2e, wo %.2e\n", il, swa ? "swa" : "full", wy, wo_err);
        }
    }

    cudaFree(dpos_dev);
    cudaFree(sm2); cudaFree(sl2); cudaFree(so2);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dgate); cudaFree(dqn); cudaFree(dkn);
    if (!swa) cudaFree(dfr);
    cudaFree(dqc); cudaFree(dvc); cudaFree(dy); cudaFree(dwo);
    cudaFree(dx); cudaFree(dzq); cudaFree(dzk); cudaFree(dzv); cudaFree(dzc);
}

void test_real() {
    const char* path = std::getenv("OBLINFER_LFM3_Q8_GGUF");
    if (!path) {
        std::fprintf(stderr, "SKIP real attn: set OBLINFER_LFM3_Q8_GGUF\n");
        return;
    }
    Lfm3Weights W(path);
    real_chain(W, 2, false);   // full
    real_chain(W, 4, true);    // swa
}

} // namespace

int main() {
    if (cudaFree(0) != cudaSuccess) {
        std::fprintf(stderr, "SKIP model_lfm3_attn: no CUDA device\n");
        return 0;
    }
    test_norm_rope();
    test_decode(1, 0, false);
    test_decode(512, 511, false);
    test_decode(SWA_WINDOW, 300, true);
    test_real();
    if (failures) {
        std::fprintf(stderr, "FAILED: %d checks\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ALL PASS\n");
    return 0;
}
