---
id: D-20261204-06
date: 2026-12-04
status: standing
supersedes: D-20261130-01
areas: [qwen38, serving, gpu, perf, gates]
question: Does QWEN38_CHUNK_MODE default to FAST (NVFP4 TC on the MLP + FP8 QMMA on GDN/Attn) instead of F16?
decision: Yes — FAST is the default, `QWEN38_CHUNK_MODE=F16` opts out. Isaak ruled "close the 13% pp
  gap" on 2026-12-04; FAST is the only lever that closes it, and it measured faster on prefill AND on
  spec tg at depth while being the more self-consistent arm. Supersedes D-20261130-01, whose two
  premises (Ffma is the default; the ids-exact spec contract outranks pp) were both already false.
---

# qwen38 prefill GEMM mode defaults to FAST

`model/chunk.cu`: the `gemm_mode` fallback goes from `return 1` (F16) to `return 4` (FAST), and
`F16` / `MMA` become explicit opt-out spellings alongside the existing `FFMA` / `FP4` / `FP8`. An
unrecognised value now also lands on FAST — the fast path is the product, matching how
`QWEN38_GDN_SPLIT`, `QWEN38_GDN_WY` and `QWEN38_BATCH_GRAPH` treat their opt-outs.

## Evidence (supra, head, real corpora, GDN split on, `model_qwen38_spec_depth`)

| window | metric | F16 (old default) | FAST (new default) | Δ |
|---|---|---|---|---|
| 2k | pp | 1.1 s → 1,862 tok/s | 0.7 s → **2,926** | **1.57×** |
| 60k | pp | 35.7 s → 1,682 | 24.7 s → **2,431** | **1.44×** |
| 117k | pp | 76.2 s → 1,535 | 54.7 s → **2,139** | **1.39×** |
| 117k | spec tg | 60.57 (E=2.20) | **77.49** (E=2.75) | **+27.9%** |
| 2k | spec tg | 130.86 (E=3.67) | **136.62** (E=3.88) | +4.4% |
| 60k | spec tg | 89.83 (E=2.87) | 86.37 (E=2.71) | −3.9% |
| all | greedy tg | 75.15 / 61.28 / 51.67 | 75.13 / 61.28 / 51.66 | unchanged (prefill-only flag) |
| 2k gen=512 | spec vs own greedy | **FAIL, diverge@209** | **PASS** | FAST is self-consistent |

Against the llama.cpp bar at 117k (pp 1,760 / tg 49.90 spec-on): pp **2,139 = +21.5%**, spec tg
**77.49 = +55.3%**. The 13% pp deficit is not closed, it is reversed.

Two details that matter more than the averages:

- **F16 starves the third draft position at depth.** Its 117k accept tally is `a1=22/30 a2=14/30
  a3=0/29` — the third drafted token is *never* accepted. FAST reads `a1=18/24 a2=15/23 a3=9/23`.
  The drafter's planes are filled by the same prefill GEMMs, so the F16 prefill was producing a cache
  the BF16 drafter could not predict past two tokens. That is why spec tg gains 27.9% from a
  prefill-only change.
- **Greedy decode is untouched** (75.15/75.13, 61.28/61.28, 51.67/51.66), which is the expected
  result for a prefill-path flag and a useful sanity check that nothing else moved.

## The cost, stated plainly

Greedy ids are **bitwise-identical between the modes at 2k** (`e91d700c090ad803` both) and
**differ at ≥60k** (mid `bfc61d62dfe3f38c` → `d8353bf9b4341940`; ses `1b950e93a46cbbf2` →
`4504c839c6d008c2`). Both modes are internally spec-consistent at every window. FAST's minimum
top1−top2 margin at 117k is **0.1038 @L+33** (F16's is 0.3917 @L+5) — inside the tie class
D-20261203-02 documented (0.003 / 0.037 / 0.12 / 0.23) and permitted by D-20261203-01's tolerance
gate. So this is a re-baseline, not a regression — but it *is* a change to the bytes the product
emits at depth, and every banked anchor moves (re-anchored in
`plans/20261203_qwen38-architecture-handover.md` §5).

## What is still outstanding — recorded as a condition, not hidden

1. **No real-model PPL/KL gate exists for this pack.** `native/tests/prefill/test_prefill_quality.cpp`
   is inkling-header-coupled (`model/prefill.h`, `model/runtime.h`) and cannot be pointed at qwen38;
   every qwen38 gate is bitwise/ids or host-side codec error. T-20261204-04 remains open, re-scoped
   to *porting that harness* and running it against the new default. D-20261204-05 (inkling) declined
   flips where the quality instrument could not resolve the difference; this flip differs in that
   every measured axis improves and the only cost is a re-baseline, but the missing instrument is the
   same gap and it should be closed.
2. **The static activation scales are unverified.** `chunk.cu` uses `kFp8ActInvScale = 4.0f` and
   `kFp4ActInvScale = 1.0f` — fixed constants, not per-tensor amax. The healthy margins (0.10-0.39,
   not 1e-3) and the bitwise-identical 2k stream argue against clipping, but the first thing the
   ported quality gate must do is dump per-layer activation amax on a real prompt and compare against
   those assumptions.
3. **Two gates were not re-run under FAST-as-default** because the owner's `ingine-serve` held both
   cards: `model_qwen38_load` (the 16-token b-load ids anchor) and `model_qwen38_chunk_audit`. Both
   are mode-dependent in principle. The 2k bitwise identity makes a change unlikely, but they are
   queued, not skipped, and this decision should not be treated as fully gated until they land.
   `model_qwen38_placement` and the `kernels_*` units are mode-independent and already green.

## Gate status — updated after the follow-up runs

The two gates that were outstanding when this ruling was written have now run under
FAST-as-default, and both are green:

- `model_qwen38_load`: **rc=0, 23 PASS / 0 FAIL**, and the b-load greedy ids anchor is **exact**
  (`2739 1822 363 313 198 262 737 307 514 198 262 8611 53029 2031 77 8`).
- `model_qwen38_chunk_audit`: **rc=0**, `seeds batch=70243 chunk=70243 MATCH`.
- `text_qwen38_tokenizer`: 15 checks / 0 failures (needs `QWEN38_SNAPSHOT`, else it silently skips).
- tail window under FAST: `greedy=6c444531fbeee6ad spec=6c444531fbeee6ad`, spec == greedy. The F16-era
  `eec29f86c214d266` is therefore superseded; handover §5 carries both.

Still outstanding, and unchanged: no real-model PPL/KL instrument for this pack (T-20261204-04), and
the static activation scales remain unverified against real per-layer amax. Separately, serving
qwen38 at all currently 500s unless the client sends `temperature: 0` — T-20261204-09, unrelated to
this flip but it blocks the end-to-end confirmation of it.

## Rollback

`QWEN38_CHUNK_MODE=F16`. One env var, no rebuild, and it is the arm all pre-2026-12-04 parity rows
were measured against.
