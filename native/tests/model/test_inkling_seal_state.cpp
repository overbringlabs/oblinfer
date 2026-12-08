// S3a gate (P-20261207-05): make_state sizes the SealKV regions exactly per the Spec in seal.h,
// the flag-off layout is untouched, the per-visit views index [visit][block][head] with the
// contract strides, and invalid seal configurations are rejected at construction. GPU memory only
// (cudaMalloc); no model files, no kernels launched, < 3 GB at the largest case.
#include "common/test_util.h"

#include "core/device.h"
#include "kernels/seal/seal.h"
#include "model/runtime.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>

using namespace oblinfer;
namespace model = oblinfer::model;
namespace sl = oblinfer::arch::inkling::kernels::seal;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) ++fails;
}

template <typename F>
void rejects(F&& f, const char* what) {
  bool threw = false;
  try {
    f();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, what);
}

std::size_t visit = 0;  // NUM_FULL_VISITS, read off the flag-off state below

}  // namespace

int main() {
  if (cudaSetDevice(0) != cudaSuccess || cudaFree(0) != cudaSuccess) {
    std::printf("INFO no CUDA device: gate skipped\n");
    return 77;
  }

  // 1) flag off: no seal regions, linear caches exactly as shipped
  std::size_t visit = 0;
  std::size_t off_kfull = 0;
  {
    model::State off = model::make_state(1024, true);
    visit = model::NUM_FULL_VISITS;
    off_kfull = std::size_t(off.k_full.bytes());
    check(off.seal_k.data == nullptr && off.seal_aux.data == nullptr && off.kv_seal_b == 0,
          "flag off: no seal tensors");
    check(off.seal_visit() == 0, "flag off: zero seal strides");
  }

  // 2) seal4 at 1024 tokens: every region matches the Spec arithmetic
  const int ctx = 1024;
  model::State st = model::make_state(ctx, true, nullptr, 0, false, 4);
  const sl::Spec sp = sl::spec(4, 4);
  const int nblk = (ctx - sl::kSink) / sl::kBlock;  // 56
  check(st.seal_nblk == nblk && st.seal_kbytes == int(sp.k_bytes) && st.seal_vbytes == int(sp.v_bytes) &&
            st.seal_auxbytes == sl::kAuxBytes,
        "seal4: nblk and record sizes == Spec");
  check(std::size_t(st.seal_k.bytes()) == visit * nblk * 8 * sp.k_bytes, "seal_k bytes");
  check(std::size_t(st.seal_v.bytes()) == visit * nblk * 8 * sp.v_bytes, "seal_v bytes");
  check(std::size_t(st.seal_aux.bytes()) == visit * nblk * 8 * std::size_t(sl::kAuxBytes), "seal_aux bytes");
  check(std::size_t(st.seal_sink_k.bytes()) == visit * sl::kSink * 8 * sl::kHeadDim * 2, "seal_sink_k bytes");
  check(std::size_t(st.seal_ring_k.bytes()) == visit * sl::kRing * 8 * sl::kHeadDim * 2, "seal_ring_k bytes");
  check(std::size_t(st.seal_ctr.bytes()) == visit * 8 * 2 * 4, "seal_ctr bytes");
  check(st.k_full.data == nullptr && st.k_full_hi.data == nullptr,
        "linear full cache replaced (S3c-3: unallocated with the flag)");

  // 3) views: per-visit strides are the contract the pack/read arms index by
  const auto* k0 = static_cast<char*>(st.seal_k_at(0));
  check(static_cast<char*>(st.seal_k_at(3)) - k0 == std::ptrdiff_t(3 * st.seal_visit()), "seal_k_at stride");
  check(static_cast<char*>(st.seal_v_at(5)) - static_cast<char*>(st.seal_v_at(0)) ==
            std::ptrdiff_t(5 * st.seal_visit()),
        "seal_v_at stride == seal_k_at stride (b_k == b_v here)");
  check(static_cast<char*>(st.seal_aux_at(5)) - static_cast<char*>(st.seal_aux_at(0)) ==
            std::ptrdiff_t(5 * st.seal_aux_visit()),
        "seal_aux_at stride");
  check(static_cast<char*>(st.seal_sink_k_at(2)) - static_cast<char*>(st.seal_sink_k_at(0)) ==
            std::ptrdiff_t(2 * sl::kSink * 8 * sl::kHeadDim * 2),
        "seal_sink_k_at stride");
  check(static_cast<char*>(st.seal_ring_k_at(2)) - static_cast<char*>(st.seal_ring_k_at(0)) ==
            std::ptrdiff_t(2 * sl::kRing * 8 * sl::kHeadDim * 2),
        "seal_ring_k_at stride");
  check(st.seal_ctr_at(3) - st.seal_ctr_at(0) == 3 * 8 * 2, "seal_ctr_at stride");

  // 4) invalid configurations are rejected loudly
  rejects([&] { model::make_state(256, true, nullptr, 0, false, 4); }, "max_ctx < kSink + kTail rejected");
  rejects([&] { model::make_state(1024, true, nullptr, 0, false, 5); }, "b = 5 rejected");
  rejects([&] { model::make_state(1024, true, nullptr, 0, false, 1); }, "b = 1 rejected");

  // 5) reset_state must not touch the seal data bytes (contents are position-gated like k_full)
  //    but must zero the seal_step counters (a new request re-seals from block 0)
  char probe = 0;
  CUDA_CHECK(cudaMemcpy(&probe, st.seal_k.data, 1, cudaMemcpyDeviceToHost));
  int32_t dirty = 7;
  CUDA_CHECK(cudaMemcpy(st.seal_ctr.data, &dirty, 4, cudaMemcpyHostToDevice));
  model::reset_state(st, 0);
  char after = 0;
  CUDA_CHECK(cudaMemcpy(&after, st.seal_k.data, 1, cudaMemcpyDeviceToHost));
  int32_t ctr_after = -1;
  CUDA_CHECK(cudaMemcpy(&ctr_after, st.seal_ctr.data, 4, cudaMemcpyDeviceToHost));
  check(probe == after, "reset_state leaves seal bytes");
  check(ctr_after == 0, "reset_state zeroes seal_ctr");
  st = model::State{};  // free before the capacity case (shared cards; keep the peak small)

  // 6) capacity arithmetic for the S5 rows (8192 allocated; the 262144 figure is derived, not
  //    allocated - the sizes are linear in nblk, and the derived check below pins the ratio)
  model::State mid = model::make_state(8192, true, nullptr, 0, false, 4);
  model::State fp8mid = model::make_state(8192, true);  // flag-off baseline for the ratio (S3c-3: the
  // seal state no longer allocates k_full/v_full at all - that is the capacity win)
  const sl::Spec sp44 = sp;
  const std::size_t seal_here = std::size_t(mid.seal_k.bytes()) + mid.seal_v.bytes() + mid.seal_aux.bytes() +
                                mid.seal_sink_k.bytes() + mid.seal_sink_v.bytes() + mid.seal_ring_k.bytes() +
                                mid.seal_ring_v.bytes();
  const std::size_t fp8_here = std::size_t(fp8mid.k_full.bytes()) + fp8mid.v_full.bytes();
  const int nblk8 = (8192 - sl::kSink) / sl::kBlock;
  check(std::size_t(mid.seal_k.bytes()) == visit * nblk8 * 8 * std::size_t(mid.seal_kbytes),
        "seal_k scales with nblk");
  mid = model::State{};
  const std::size_t nblk262 = (262144 - sl::kSink) / sl::kBlock;
  const std::size_t seal_262 = visit * nblk262 * 8 * (sp44.k_bytes + sp44.v_bytes + std::size_t(sl::kAuxBytes)) +
                               visit * (sl::kSink + sl::kRing) * 2 * 2 * 8 * sl::kHeadDim * 2;
  const std::size_t fp8_262 = 2 * visit * std::size_t(262144) * 8 * sl::kHeadDim;
  std::printf("INFO seal4/65536 %.0f MiB vs fp8 %.0f MiB (%.2fx)\n", double(seal_here) / 1048576,
              double(fp8_here) / 1048576, double(fp8_here) / double(seal_here));
  std::printf("INFO seal4/262144 %.2f GiB vs fp8 %.2f GiB (%.2fx)\n", double(seal_262) / 1073741824,
              double(fp8_262) / 1073741824, double(fp8_262) / double(seal_262));
  check(seal_262 * 3 < fp8_262 * 2, "seal4 <= 2/3 of fp8 bytes at 262144");  // 1.5x+ cut, headline claim

  std::printf(fails ? "kernels_seal_state FAIL\n" : "kernels_seal_state PASS\n");
  return fails ? 1 : 0;
}
