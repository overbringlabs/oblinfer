---
id: L-20261203-02
date: 2026-12-03
status: standing
areas: [qwen35moe, gpu, multi-gpu, streams, init]
rule: A synchronous cudaMemcpy/cudaMemset rides the legacy stream, and the legacy stream orders nothing against a non-blocking stream. Every buffer filled that way and later read by a private stream needs an explicit handoff — copy on the consuming stream and wait, or one device sync before that stream is ever used — otherwise the first reader sees the fresh allocation (usually zeros) and only on the first pass a process makes.
---

# The lazy weight view landed after the step read it

## Symptom

`model_qwen35moe_bench`, `SPLIT_MODE=layer`: the requested-rows gate compares `step(prompt[0], 0)` from the
per-token loop with the same call inside the driver, and reports `row 0 0.0e+00` — bit-identical, as it must
be — except in ~2% of processes, where it is 1.1e-01 / 1.6e-02 / 5.2e-03. Never in a later ingest of the same
process: ~400 repeats of the identical prompt in one process were byte-identical. `compute-sanitizer` found
nothing, and the streams were idle at step entry and around `restore_gdn`.

## Cause

`Decoder::f32()` / `f32_on()` convert a BF16 tensor to an FP32 view on first use and cache it. The fill is

```cpp
float* device = alloc(count * 4);                       // fresh cudaMalloc
cudaMemcpy(device, fp32.data(), count * 4, HostToDevice); // legacy stream
```

while the step's kernels run on the layer split's private **non-blocking** streams (`streams_[d]`, created
because of L-20261201-02). A synchronous copy is ordered against the legacy stream and the *blocking* streams
only. So the kernel that consumes the view — the very next launch, on `streams_[owner]` — can run before the
copy lands and reads the fresh allocation: zeros. `post_attention_layernorm.weight` as zero is the `(1 + w)`
convention as identity, so the residual is wrong from that layer on and the greedy argmax moves.

Two things made it look like a state race rather than an ordering hole: it only bites the **first** ingest (the
view is cached after that), and the buffers init fills the same way — `alloc_span_acts`' zeroing of the GDN and
conv state, the fused and batch expert tables — are all written on the legacy stream before any private stream
exists or after.

## Fix

Same file, three places (`native/src/arch/qwen35moe/model/decoder.cu`):

- `stream_write()` — enqueue the copy on the stream that will read the buffer, then wait for it. Used by
  `f32()`, `f32_on()` and `ensure_batch()`'s expert table, so the pageable host staging buffer also stays
  alive until the DMA is done (a second latent bug the plain async form would have had). Inside a capture the
  wait is skipped: the copy becomes a node and the graph carries the order.
- `ensure_layer_roles()` syncs each physical card once, after creating the private streams.
- the end of `Decoder::init()` syncs each card once, covering the allocations and memsets that predate them.

No numerics change: the same bytes, ordered. `model_qwen35moe_step_batch` still reports 2.179e-06 (ep) and
3.128e-07 (layer) worst relative logit difference — to the digit what the pre-fix build measured.

## Gate

`QWEN35MOE_F32PROOF=1` samples each lazy view with a copy enqueued on the consuming stream: **221 views
checked, 8 RACE before the fix** (layers 3, 5, 20, 23, 25, 32, 34 and the final norm — all `seen 0`),
**0 after**. Behaviour: the fast repro (`SPLIT_MODE=layer PREFILL=batch DEPTHS=64 MAXPOS=258064`) ran
**0 hits in 110 processes** against a 3/147 (~2%) baseline, and a **12-run `DEPTHS=258048`** soak came back
clean. Decoder ep
and layer both `ALL PASS` with ids `1879 314 3377 13 271 71093 3237 198`, chunk parity 4096/16384 identical,
`model_qwen35moe_mtp_accept` spec `ALL PASS`.

## Lesson, generalized

- Migrating a mode to private non-blocking streams is not complete until every *other* producer of the data
  that mode reads is migrated too — including the lazy one-time paths, which no steady-state test ever hits.
- "Only the first run in a process is wrong" is a signature of uninitialised-or-unlanded memory, not of a
  state leak. Chase it with a witness copy on the consuming stream, which costs one run and names the buffer.
- A flake that any perturbation hides (drain, skip-stage, extra readback) is a window, not a wrong value.
  Measure the window before reading more code.
