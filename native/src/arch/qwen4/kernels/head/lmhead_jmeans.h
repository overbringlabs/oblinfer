#pragma once
// Forwarding header: the jmeans-MXFP6 exact-argmax lm_head moved to its shared home
// kernels/lmhead/ when Isaak funded the cross-pack head port (D-20261208-03, P-20261208-02
// step 1). The using-directive keeps every qwen4 call site - decoder.h/.cu's
// `kernels::LmheadMxfp6`, `kernels::lmhead_exact_argmax`, ... and test_qwen4_lmhead.cpp -
// compiling unchanged. The scheme, the exactness contract, and the HIDDEN=2048 layout note
// live in kernels/lmhead/lmhead_jmeans.h.
#include "kernels/lmhead/lmhead_jmeans.h"

namespace oblinfer::arch::qwen4::kernels {
using namespace oblinfer::kernels::lmhead;
}  // namespace oblinfer::arch::qwen4::kernels
