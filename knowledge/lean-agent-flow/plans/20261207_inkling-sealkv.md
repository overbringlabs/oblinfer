---
id: P-20261207-05
date: 2026-12-07
status: active
areas: [inkling, serving, gpu, capacity, quality]
source: D-20261207-09 (Isaak funds the seal wave, seal4 first, inkling first) on R-20261207-04.
---

# Inkling SealKV (seal4-first) — implementation plan

Design truth: arXiv 2612.02036 (CC-BY) + this repo's verified notes in
`reviews/20261207_seppia-basinkv-port-study.md` §3/§5/§5.5. seppia (`~/github/seppia`) is a
read-only design map (BUSL-1.1): constants from the paper, code from scratch, no transcription.

Frame (D-20261207-09): ship `seal4` (K4V4) behind a flag, codec built b-parameterized
(b_K,b_V ∈ {2,3,4}) so seal2/3/42 are later instantiations. fp8 default untouched; the default
flip is a separate ruling after the battery.

## Steps

| # | step | write-set | deps | status |
|---|---|---|---|---|
| S1 | seal area: format header (constants, region geometry, boundary math host+device, block record layout, `Spec` byte calc), codebook (fp16 patterns + values from the paper's construction, independently derived and property-verified), FP32/FP64 host reference codec (rotate, pairwise-tree mean, INT4 record, tail-biting Viterbi via padded forward-window DP to a proven fixed point), tests host half | `native/src/arch/inkling/kernels/seal/{seal.h,seal_kernels.h,seal_kernels.cu,seal_ref.h,CMakeLists.txt}`, `native/CMakeLists.txt` (+seal area), `native/tests/kernels/test_seal.cpp` + CMake | — | **DONE** — `kernels_seal` PASS via ctest (this host); eff-bits 3.72/2.70/1.82 (paper 3.79/–/–), block rel-rms 4.7%, codebook 127-distinct/std 2.000764/±6.75 all asserted |
| S2 | device codec kernels: `seal_pack_block` (16-token block -> codes+scales+aux from ring rows), `seal_step` (one position per step, batched over visits x sides x heads, device-pos, graph-clean), `seal_lut_fill`, fwht128 device helpers — same tests' CUDA halves green | same as S1 | S1 | pending |
| S3 | attn integration: State allocation (blocks/aux/sink/ring beside k_full; heads-split 4+4 unchanged), prefill pack path (write ring BF16-rotated + pack completed blocks), `attn.cu` seal decode arm (LutMode 1 for M<=2 = 64 KiB packed-pair, mode 0 fallback; sink/ring BF16 direct; nb_seal_far rel-skip; one online softmax; M=1..8) | `native/src/arch/inkling/model/{state.cpp,runtime.cpp,runtime.h,decoder.cpp,prefill.cpp,model_data.h,generator.cpp}`, `native/src/arch/inkling/kernels/attn/{attn.cu,attn.h}` | S2 | pending |
| S4 | gates battery: codec self-consistency + MSE-vs-FP64 (eff-bits >= 3.7 Gaussian @b=4) + idempotence; model: PPL/KL envelope vs fp8 reference (bar: seal4 <= today's next-tier-prefill gate class, |dPPL| <= 1.5%, meanKL <= 3.2e-2, top1 >= 96.5%), ids anchors re-baselined (tolerance regime, first-divergence recorded), spec-violation count vs BF16 (bar 0 at m<=8), EP 4+4 bit-identical vs single-card, graph replay with growing pos, park/restore byte-exact | `native/tests/model/test_inkling_seal_quality.cpp` (+ CMake), gate scripts in supra/turbo `/tmp/…` (tree files only) | S3 + GPU window | pending |
| S5 | capacity rows + docs: 262k/512k/1M boot+tg/pp rows both hosts vs fp8, `--kv seal4` in README env table + runtime-manifest note, PROGRESS | `README.md`, `native/src/arch/inkling/README.md`, ledgers | S4 | pending |

GPU windows: per-run flock (`/tmp/supra-gpu.lock` / `/tmp/turbo-gpu.lock`), never held across
turns; llama-swap seats outrank; qwen4-mtp is WAITING on turbo's seat — S2/S4 supra first.

Reroute rule: an attn.cu/state.cpp write claimed by another agent -> take S1/S2 (new-area files
only) steps further; circle back.

## Status notes

- 2026-12-07: plan opened, S1 started (this session).
- 2026-12-07 S1 CLOSED on both ISAs: kernels_seal PASS locally (host halves) AND on supra
  (sm_120a, device halves executed: codebook constant read-back == host, geometry mirror ==
  header). Mirror lives at supra `~/work/ob-seal/native` (rsync'd trees, CUDA 13.3, reconfigure
  needs `CMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc` in non-login shells).
- 2026-12-07 S1 verified: kernels_seal PASS - fixed point reached b=4 24/24, b=3 24/24, b=2 23/24
  (oscillation filed T-20261207-13, does not affect seal4); eff-bits 3.72/2.70/1.82; block rel-rms
  4.7%. encode_row returns a NEGATIVE cost to signal non-convergence - the device-vs-reference
  diff (S2) reads it. A latent self-assignment UB in the test's ratio math died in the same pass.
- 2026-12-07 S2 design pass (first skeleton attempt reverted - it was placeholder CUDA and got
  deleted before it could reach the tree; the findings it forced are what matters):
  * A BIT-level DP (state = last L-1 bits, 1024 states) is WRONG for a warp: the owner-lane mapping
    degenerates (32 destinations onto 2 lanes) and parent/traceback needs ~66 KB of smem per row.
  * The paper's Eq. (13) gives the right shape: window w_d is a function of THREE consecutive
    symbols -> a SYMBOL-step BACKWARD DP with state = the next L-b bits: 64 states (b=4), 16
    branches, search history 128x64x6bit = ~6 KB shared per row - warp-friendly, matches the
    paper's "codebook in registers, search history in shared memory" statement.
  * Determinism contract: host DP costs are DOUBLE today; the device will do fp32 costs. S2 must
    either pack the reference costs as fp32 (seal_ref, ORACLE flags) or gate bit-identity per
    boundary-tie tolerance. Decide during the first supra compile-run, do not guess.
  * Dev loop: no sm_120 here (workstation is sm_89, cubin won't run) - S2 iterate happens on supra
    via the ob-seal mirror tree, per-run flock /tmp/supra-gpu.lock; measured: the lock CAN be held
    23+ min by other agents' windows (one queue timeout at -w 1400), so gate runs go in the lock
    as a single short `-c` command with a long `-w`, never poll.
