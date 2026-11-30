---
id: L-20261130-01
date: 2026-11-30
status: standing
areas: [qwen38, gpu, testing, instrumentation]
rule: A debug dumper must observe without perturbing AND must know the buffer's real row pitch. Two defects — a null-stream copy racing non-blocking compute streams, and a fixed-HIDDEN read of WQKV/6144-pitch buffers — made step_chunk look state-broken for hours; the trunk was bitwise all along.
---

# The chunk-audit "boundary catastrophe" was the instrument, twice

## Symptom

`model_qwen38_chunk_audit` (128 ids, chunk-64) reported residuals fine for rows 0-7
and 16-31, mildly off for 8-15 and 32-63, catastrophically off (delta 42-209) from row
64 — read as "step_chunk loses GDN/conv state across calls". Every bisection cell looked
red, and the old SPANSGB red cell "confirmed" it despite the engine being identical.

## Actual causes (both in the dumper, neither in the engine)

1. **Row pitch.** `dump_layers*` read `rows x HIDDEN` floats from every buffer. The stage
   records ride `qkvz` (pitch WQKV = 16384) and `gout` (pitch 6144): the "rows" were
   aliasing mid-row floats. The stage table's numbers were meaningless; the first eight
   "exact matches" were an alignment accident of offset 0.
2. **Stream race.** Both dumpers did a synchronous cudaMemcpy on the NULL stream while the
   computes ran on `cudaStreamNonBlocking` streams — no implicit sync exists for
   non-blocking streams, so dumps captured partially finished buffers. The alternating
   bitwise-clean / 0.3-drift row blocks (a pattern no recurrence can produce: drift does
   not un-accumulate for 16 rows) were the tell.
3. Bonus stale evidence: the pre-fix bisection cells' "got" ids (21979, -343976224) came
   from the head-copy overflow era — a failed memcpy left the out-param uninitialized and
   the test printed it as a measured id.

## Fix (commit 5236f42)

Header `[l, r0, n, pitch]`; real pitch at every call site; `cudaDeviceSynchronize()` before
the copy; dumps default to disk (supra `/tmp` is 7.7 GB tmpfs — the 2x914 MB dumps filled
it and broke the compiler with ENOSPC mid-build); C++ reader consumes-pitch-then-filters.
Result: `QWEN38_CHUNK_SPANS_GB=1` is **bitwise** vs the step_batch chain at width 8 AND 64.

## Transfer rules

- A dumper is new code: gate the dumper (offset-0 sanity, known-equal arms) before
  believing anything it says about WHERE divergence starts.
- Print or encode the row pitch; never assume the dump function's default width.
- Non-blocking streams make null-stream observation racy: device-sync in debug hooks.
- An "uninitialized out-param printed as a measurement" looks exactly like a wrong value:
  on a failed copy the gate must print failure, not garbage. Treat implausible ids
  (negatives, 32766) as instrumentation bugs first.
