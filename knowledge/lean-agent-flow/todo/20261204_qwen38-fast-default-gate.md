---
id: T-20261204-01
date: 2026-12-04
status: parked
trigger: Isaak's call on the FAST default flip, or anyone about to quote a qwen38 pp number. The
  quality gate below is the only thing missing; the two arms are already measured.
areas: [qwen38, serving, gpu, perf, gates]
question: Should QWEN38_CHUNK_MODE default to FAST (mode 4) instead of F16 (mode 1), on what quality bar?
---

# qwen38 prefill GEMM mode: the shipped default is the slow arm

Source: `reviews/20261204_qwen38-pp-tg-headroom.md` Finding 1.

`model/chunk.cu:259-267` falls back to `gemm_mode = 1` (`MmaF16`, W4A16 + W8A16) when
`QWEN38_CHUNK_MODE` is unset, and `mode_for()` (`:290-296`) then picks `MmaF16` for every weight
type — so `Fp4Mma` (NVFP4 tensor core) and `Fp8Mma` (FP8 QMMA) are unreachable in the product.
Repo-wide, the only occurrences of `QWEN38_CHUNK_MODE` are that `getenv` and ledger prose;
`runtime-manifest.json` has no qwen38 entry at all, so nothing pins it either.

| arm | 8k pp | 117k pp |
|---|---|---|
| F16 = shipped default | ~1,950 tok/s (derived) | 1,270 tok/s (measured) |
| FAST = env-pinned | 2,814 tok/s (measured) | 1,657 tok/s (measured) |

Every pp headline in `PROGRESS.md` is the FAST arm. The product is the F16 arm. This is the
`lessons_learned/20261202_pinned-env-hides-shipped-default.md` class, which already shipped one
broken path (`w-ses4` diverge@5) before `3293a42`.

## Why it is still off — and why that reason is stale

`decisions/20261130_mma-experimental-verify-bitwise-prereq.md` (D-20261130-01, *standing*) rules MMA
experimental because "the identity contract (spec == plain, ids-exact) outranks the pp gain", and
says "Ffma ships as the default chunk engine". Both legs have drifted; see the annotation appended to
that body on 2026-12-04:

1. the default is already `MmaF16`, not `Ffma` — it moved with no superseding decision;
2. D-20261203-01 retired the ids-exact spec contract in favour of a tolerance gate (flip-distance
   and flip-rate tracked; only margin breaks FAIL), citing vLLM/SGLang/TensorRT-LLM/llama.cpp.

Superseding D-20261130-01 properly is a new ruling, not an annotation. That ruling is what this row
is waiting on.

## The gate that is actually missing

Not a bitwise argument — a quality argument. The inkling precedent is
`decisions/20261204_next-tier-prefill-default-on.md`: flip to default ON only after a real-model
multi-slice gate (`prefill_quality`, 1,024 post-prefill teacher-forced tokens across ≥2 slices of a
real corpus + direct prefill checkpoints), reporting PPL delta, mean KL, top-1/top-5, and spec
acceptance unchanged. Inkling passed at PPL −1.01%, KL 3.21e-2, 96.7% top-1.

**Measure the static activation scales first.** `chunk.cu:270-271` uses fixed constants, not
per-tensor amax:

```cpp
constexpr float kFp8ActInvScale = 4.0f;  // lifts typical activations into e4m3 mid-range (max 112)
constexpr float kFp4ActInvScale = 1.0f;  // ue4m3 block scale handles amax up to 2688 directly
```

That is the most likely failure mode of a FAST gate and the cheapest thing to instrument: dump
per-layer activation amax on a real prompt and compare against the assumed ranges. If any layer's
amax exceeds the e4m3 mid-range assumption, a static scale is the defect, and the fix (per-tensor
amax) belongs in the same change as the flip.

## Sequencing constraint

`QWEN38_GDN_SPLIT` (D-20261203-02) changes the placement. If that flip is also taken, gate FAST **at
the split setting that will ship**, not at today's default — otherwise the quality rows describe a
configuration nobody runs.

## Do not

- Do not flip on the strength of the existing streamhash rows alone. `bc1d3fb33de2282b` (129 tokens)
  and `ac24b41eacc5a6b3` (65 tokens) are parity evidence at one short window; the inkling bar was
  1,024 tokens across two slices of a 117k real session for a reason.
- Do not treat this as a kernel task. Both arms exist and are measured; the work is a gate plus one
  default, plus the launcher audit (L-20261202 rule 3) confirming what the serving surface sets.
