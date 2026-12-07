# L-20261207-01: a kernel contract may not inherit a converter's fold the target export does not have

Context: qwen4 pack, GR (hyper-connection) decode kernels (slice 3, 8b8bbf7) vs the RadixArk
Qwen4-35B-A3B-NVFP4 checkpoint, 2026-12-07.

What happened: the slice-3 GR kernel took `hc_norm` as "gamma stored as (1 + w) by the converter,
used as stored" — a convention inherited from basalt's qwen4exp converter (gr.hpp). The slice-3 test
passed because its fixture generated the SAME folded bf16 values the oracle consumed: kernel, oracle
and fixture were self-consistent around a premise the actual target export does not satisfy.

Evidence: sampling the real checkpoint (turbo, `/tmp/q4norms.py`) shows every gamma stored as the
RAW delta w (hc_norm ~±0.04, q_norm ~±0.05, ple norms ~±0.02, pre_fc_norm ~±0.04), and the
reference applies (1 + w) in fp32 (modeling_qwen4_exp.py:1333: "We initialize with 0s to be 1
centered as the RMSNorm here does (1 + weight)"). Feeding bf16(1+w) would quantize w to 0.78% steps
near 1.0 — ~11% relative error on the delta — and the loader cannot fold it losslessly either.

Fix: the kernel and the FP64 oracle apply `1.0 + bf16(w)` in fp32 internally (gr.cu gr_norm_kernel,
gr_ref.cpp both readings); the test fixture now generates raw w; the isolation case stores w=0 and
still lands xn = rmsnorm exactly. kernels_qwen4_gr green on sm_120 after the change (0.83 s).

Rule: when porting a kernel from a reference engine that reads a CONVERTED checkpoint, re-derive
every pre-folded weight convention against the TARGET export's stored values — sample them, do not
trust the doc — and pin the finding in the fixture. A self-consistent kernel/oracle/fixture triangle
proves arithmetic, not provenance.

Same fix applied to the slice-2 indexer kernels the same day (qsa_q_norm_rope q_layernorm, qsa_score
k_layernorm: kernel + oracle now apply 1+w in fp32; fixture stores raw w). One downstream gate
number moved: the full-scale q_idx norm+rope fp32-vs-FP64 tolerance 1e-2 -> 2e-2 — the gamma change
shifted the bf16 rounding boundaries the flip noise lands on; the structural gates (selection
self-consistency, attend equivalence) are unchanged and green (7/7 on sm_120).
