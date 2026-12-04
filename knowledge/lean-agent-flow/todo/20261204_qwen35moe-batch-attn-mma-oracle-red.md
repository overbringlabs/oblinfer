---
id: T-20261204-08
date: 2026-12-04
status: open
trigger: Found while gating the qwen35moe decode-fusion wave. Blocks any honest "qwen35moe gates green" claim. Not caused by the fusion — reproduces on pristine HEAD.
areas: [qwen35moe, gates, numerics, spec-decode]
question: kernels_qwen35moe_batch has been red at HEAD since the tensor-core batch verify landed — bound it to the MMA path's real error, or fix the kernel.
---

# `kernels_qwen35moe_batch` is red at HEAD: the batch-verify MMA path exceeds its FFMA-era FP64 bound

## Evidence

Clean build from `git archive HEAD` (`aecc7a3`), no local changes, `supra:/home/tisaak/work/ob-base`:

| configuration | result |
|---|---|
| default | `rc=1`, **211 FAIL** / 793 PASS of 1003 checks |
| `QWEN35MOE_BATCH_ATTN_FFMA=1` | `rc=0`, **0 FAIL**, `ALL PASS (1003 checks)` |

All 211 failures are `batch_attention n=2..8 … vs FP64`, exactly 30 per width. `n=1` passes at
`ratio=0.000000`. Representative rows:

```
FAIL batch_attention n=2 depth=1  kv=q8_0 vs FP64: ratio=0.001091 rms=0.612889
FAIL batch_attention n=4 depth=9  kv=q8_0 vs FP64: ratio=0.012839 rms=15.322971
FAIL batch_attention n=4 depth=64 kv=q8_0 vs FP64: ratio=0.010509 rms=15.165114
```

Range ~1.1e-3 to ~1.3e-2, growing with `n`.

## Mechanism

`kernels/batch/batch_attn.cu:961`:
```cpp
const bool use_mma = args.n >= 2 && (args.head_begin % kMmaHeads == 0) && (args.head_count % kMmaHeads == 0) && …
```
The tensor-core `batch_verify_mma_kernel` is the **default for exactly the widths that fail**, and the FP64
oracle bound in `test_qwen35moe_batch.cpp` was written for the FFMA path. Turning MMA off turns the whole
test green, which isolates it completely.

This is the asymmetry `kernels/attn/attn_mma.cuh:10-13` already documents for the *decode* attention path —
*"the mma path is gated against the FP64 oracle at a bound that reflects the f16 operands (see the tests),
while the FFMA paths keep their 1e-5 gate"* — never applied to the batch/verify oracle. f16 staging of the
KV adds ~2.4e-4 relative per element, which accumulates through the softmax across `n` rows; 1e-3..1.3e-2 is
the right order for that, so the numbers are consistent with the known mechanism rather than pointing at a
new defect.

## When it landed

`reviews/20261201_qwen35moe-lever-exec-gates.md:26` records, on 2026-12-02:

> | G1 `kernels_qwen35moe_batch` | PASS | **1003 checks, 0 FAIL** |

Same check count, so the test's shape did not change — 211 checks that passed then fail now. The regression
therefore landed with `43583af` (*"Megatron TP graphed verify + tensor-core batch_verify_mma"*, 2026-12-03)
and has been red for a day. Nothing caught it because the wave reported `model_qwen35moe_step_batch`
(ids-based, ALL PASS, worst rel 5.6e-4) rather than this kernel-level oracle — the failure mode in
`lessons_learned/20261129_rc0-is-not-a-pass-the-tests-skip-green.md`, inverted: a gate that is red and
simply is not run.

## Options

1. **Split the oracle bound by impl**, the way `attn_mma.cuh` says the decode path does: an MMA bound derived
   from the measured f16-staging error and the `n`-dependence, and the existing 1e-5 bound for FFMA. The bound
   must be *derived*, not chosen to make the current numbers pass — otherwise this becomes
   `lessons_learned/20261126_self-consistent-oracles.md`.
2. **Treat it as a real accuracy defect** if 1.3e-2 at n=4/depth=9 is larger than the f16-staging explanation
   allows. Check by comparing the MMA arm against the FFMA arm directly (not against FP64) at the same shapes:
   if MMA-vs-FFMA is the same order as MMA-vs-FP64, the error is the staging; if it is much larger, the kernel
   is doing something wrong at width.
3. Whichever is chosen, **the practical impact looks bounded** — `model_qwen35moe_step_batch` keeps ids
   identical n=1..8 — but that is an ids gate on short runs and this is the *shipped* spec-decode path at
   every width ≥2, so it should not stay red.

## Repro

```
ssh supra.local 'cd /home/tisaak/work/ob-base/native        # clean git-archive HEAD tree
  ./build/tests/kernels/kernels_qwen35moe_batch                       # 211 FAIL
  QWEN35MOE_BATCH_ATTN_FFMA=1 ./build/tests/kernels/kernels_qwen35moe_batch   # ALL PASS'
```
Logs: `supra:/tmp/base-batch.log`, `/tmp/base-batch-ffma.log`.

## Not in scope here

Found by, but independent of, the decode-fusion wave (R-20261204-02 §0c lever 1). That wave's own gates
(`kernels_qwen35moe_gemv_group` 140 checks, `kernels_qwen35moe_rope_gated` 101, `kernels_qwen35moe_rope_norm`)
are green, and `kernels_qwen35moe_batch` returns the identical 211/793 split with and without the fusion.
