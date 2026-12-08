---
id: T-20261208-02
date: 2026-12-08
status: in-progress
areas: [qwen35moe, inkling, qwen4, nemotron_h, serving, gpu]
question: Port the two proven-in-tree levers the per-pack maps never unionized - PDL chaining (inkling ->
  qwen35moe/qwen38/qwen4/nemotron_h) and the jmeans-MXFP6 exact-argmax head (qwen4 -> qwen35moe, inkling)?
---

# Cross-pack PDL + jmeans head (R-20261208-01 §2)

**Update 2026-12-08: half A funded** (D-20261208-02, plan `plans/20261208_pdl-port.md`).
**Half B funded too** (D-20261208-03, plan `plans/20261208_jmeans-head-port.md`): shared home
`kernels/lmhead/` extracted (step 1 landed), qwen35moe wiring queued behind the decoder.cu release.

## A. PDL chain — the highest-confidence gap

- Proof it works here: inkling's `common/pdl.cuh` + `dense/cluster.cuh` (gemv measures 13.7->11.8 us from
  pre-wait weight loads) and lfm3 `q8_gemv.cu`. The two-GPU explore called PDL the #1 structural win vs
  Maya. qwen35moe, qwen38, qwen4, nemotron_h have ZERO griddepcontrol usage (grep-verified 2026-12-08).
- Why it matters on OUR topology: the qwen4 graph result proved decode is dependency-serialized small-kernel
  chains, not launch-bound; PDL is the only lever that overlaps a chain's weight fetches ACROSS the serial
  edges (the graph removed 0.85 ms/token of CPU launch; PDL attacks the GPU-execution serialization itself).
- Shape: `core/pdl.cuh` already exports launch helpers; port = per-pack kernel-wrapper adoption + the rule
  (weights before wait, activations after, ptxas-fenced). First candidate: the qwen4/GDN step (qwen4-mtp
  owns decoder.cu; coordinate) then qwen35moe's 10.5k-line decoder.
- Gate: existing per-pack determinism gates must stay bit-identical (PDL reorders waits, never values).

## B. jmeans-MXFP6 exact-argmax head

- Proof: PR-5f landed it for qwen4 (6bc9b38, serving canary flag-OFF==ON both hosts). Kernels are
  architecture-agnostic: `arch/qwen4/kernels/head/` depends only on HIDDEN=2048 (plan a shared home if a
  second pack adopts; heads differ in VOCAB only - a runtime arg already).
- Prime next target: **qwen35moe** (V=151,936, bf16/fp8 head, memory-bound decode at 262k — the same wall,
  ~0.62 GB/token BF16). Second: **inkling** (V=201,024, FP8 head default — jmeans gives EXACT at ~equal
  bytes; strengthens the tightest ids anchor in the repo). qwen38/nemotron heads are already `nvfp4_gemv`:
  only port there if a pinned anchor ever flips (they passed their quality gates approximate).

## Recommendation

Fund B-qwen35moe with the qwen35moe LUDICROUS wave (it already lists head levers in its map) and
A-per-pack as each pack's next decode slice touches its step loop (qwen4 first — smallest step surface,
all infra fresh). Both are porting known-good in-tree code: no research risk, gate = determinism holds.
