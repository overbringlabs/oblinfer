#pragma once
// qwen4 alias for the shared PDL helper (kernels/common/pdl.cuh, moved here by D-20261208-03 /
// P-20261208-02 step 1). The alias is REQUIRED: inside namespace oblinfer::arch::qwen4::kernels
// the unqualified name `kernels` means the pack's own namespace, so call sites cannot reach
// oblinfer::kernels::pdl without it. The filename differs from the shared header (.h vs .cuh)
// deliberately: with both named pdl.cuh the pack include root (-I arch/qwen4) resolved the
// quoted include back onto this forwarding file itself.
#include "kernels/common/pdl.cuh"

namespace oblinfer::arch::qwen4::kernels {
namespace pdl = oblinfer::kernels::pdl;
}  // namespace oblinfer::arch::qwen4::kernels
