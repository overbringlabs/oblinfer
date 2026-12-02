---
id: L-20261202-01
date: 2026-12-02
status: standing
areas: [process, gguf, testing]
rule: A wire-format parser must be gated against real files the same day it is written; a synthetic fixture built from the same assumed spec proves nothing about the spec.
---

# Self-consistent fixtures hide wire-format errors

Built the GGUF reader for `arch/lfm3` ingestion. The synthetic test (file written + read by the
same enum assumptions) passed clean; the real LFM3 Q8_0 file failed immediately with
"gguf: string extends past EOF". Root cause: the GGUF metadata type ids were written from memory
(`STRING=4`); the actual spec is `U8=0, I8=1, U16=2, I16=3, U32=4, I32=5, F32=6, BOOL=7, STRING=8,
ARRAY=9, U64=10, I64=11, F64=12`. Any string-typed KV desyncs the cursor at the very first record,
so garbage lengths followed. A fixture generated from the wrong table is perfectly consistent with
the wrong table — it cannot falsify it.

Consequence for the house pattern: when adding any container/parser (GGUF now, other formats later),
the test set ships with BOTH (a) a synthetic round-trip and (b) at least one real production file
with counts/types pinned from an independent tool (`gguf-py`, `struct`, the vendor reader). Rows
asserted in (b) must be inspected, not inferred — the same trap nearly recurred in the assertions
themselves ("143 nvfp4 tensors" guessed; truth 72, caught by `Counter` dump before it shipped).

Evidence: fix in `native/src/core/gguf.{h,cpp}` first commit; `core_gguf` ALL PASS both real files;
287/431 tensors + type histograms pinned (`native/tests/core/test_gguf.cpp`).

Same-day repeat in the oracle direction (step 4): the q8 GEMV device kernel was correct, but BOTH
the pack's `q8_gemv_cpu` reference and the test's fp64 oracle omitted the activation multiply
(`sum(w)` instead of `sum(w*x)`) — agreeing perfectly (0.00e+00) while disagreeing with the kernel
by 3-70x. Two references written from the same mental model are one reference. Guard added: a GEMV
test needs at least one input-varying anchor (oracle must consume x; a constant-x degenerate case
would not have caught this). Rule stands broadened: fixtures AND references are claims — pin at
least one against an artifact that cannot share the assumption (real file, independent decoder,
or a value whose shape forces the missing factor to show).
