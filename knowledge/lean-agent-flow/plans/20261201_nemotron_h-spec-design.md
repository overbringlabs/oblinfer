# Nemotron-H spec-first design

Written 2026-12-01 after the operator chose **spec-first** from three lanes. This is a design for approval, not an
implementation plan. No product code or GPU work is authorized by this document.

## Intent

Make Nemotron-H speculative decoding a real, measured path before optimizing prefill/decode throughput. Task 14
showed ingine at `0/30` accepted draft tokens where llama.cpp DFlash reached `18/36 = 0.50` on the same 1k smoke
shape. The wider goal remains full superiority over llama.cpp at every measured depth, including spec, but a spec
path with zero acceptance cannot be tuned or trusted.

Problem statement: ingine's DFlash drafter does not see the target history the way llama.cpp's DFlash drafter
does. Fix that seam first, then add the minimum counters needed to prove acceptance without a misleading prompt
comparison.

## Evidence already in hand

- Task 14 row `tools/nemotron_h/reports/ingine-light-1024-spec1.json`: prefill `57.61` tok/s, TTFT `17217.88` ms,
  decode `26.46` tok/s, acceptance `0/30`.
- Task 14 row `tools/nemotron_h/reports/llama-light-1024-spec1.json`: prefill `1048.91` tok/s, TTFT `945.75` ms,
  decode `110.57` tok/s, acceptance `18/36 = 0.50`.
- These rows used different prompts (llama raw token ids, ingine rendered Jinja chat prompt), so only acceptance
  is diagnostic here. No parity claim is made from them.

Root-cause work completed before this design:

1. The suspected aux-tap mis-map is **not** the defect. llama.cpp's converter writes `target_layers =
   target_layer_ids + 1` = `{2,6,20,30,42,52}` (`conversion/qwen.py:943-946`) and reads each layer's **input**
   (`common/speculative.cpp:1117-1120`, `1255-1264`). That is the output of `{1,5,19,29,41,51}`. ingine's decoder
   captures after residual at those layers (`native/src/arch/nemotron_h/model/decoder.cu:377-384`) into slots
   `0,2,4,6,8,10` (`decoder.cu:214-218`), and `dflash.cu:54,389-394` taps those slots. Mapping matches.
2. The confirmed structural difference is context. llama.cpp injects target features for every prompt token into
   the draft KV cache (`common/speculative.cpp:1232-1279`). ingine allocates one KV row per draft layer
   (`native/src/arch/nemotron_h/model/dflash.cu:326-327`), stores one context row at `pos-1`
   (`dflash.cu:423-432`), and sets `ctx_rows = 1`, `cache_rows = 1` (`dflash.cu:455-457`). The block attention then
   sees one context token plus the noise block. The model was trained/served with history.
3. Rope and position math were checked against `ggml-cuda/rope.cu:15-41,110-122`: YaRN factor 128, orig ctx 8192,
   theta 10000, beta_fast 32, beta_slow 1, ext factor 1, low/high pair ramp. No off-by-one found in the current
   `pos-1` context / `pos+row` block layout. This remains a secondary hypothesis if injection alone does not move
   acceptance.

**Status:** hypothesis, not confirmed. Confirmation requires a GPU run after Isaak's greenlight.

## Goals

- Make ingine DFlash consume target features over a real context window, not one row.
- Keep greedy verification semantics aligned with llama.cpp: first draft compared against target logits already
  computed for the anchor; each accepted token stepped at its own absolute position before the next draw.
- Add spec-only evidence fields to the harness so acceptance is interpretable: prompt token count on each side,
  rounds, accepted/rejected, first divergence position, and per-device VRAM attribution.
- Stay inside `native/src/arch/nemotron_h/**`, `tools/nemotron_h/**`, tests owned by this pack, and owned ledgers.
- Scope DFlash only. MTP is fenced out: its existing path and counters stay as-is, and no "spec fixed" claim covers
  MTP. If DFlash cannot load, plain-decode fallback remains the honest state.

## Non-goals

- No pp/tg kernel optimization in this design. Those lanes come after acceptance is real.
- No EP, KV-head split, tensor split, or change to shared `RuntimeOptions` residency fields. Isaak has not given
  the go.
- No qwen35moe/qwen38 edits, no staging of their uncommitted files, no deletion of their claim blocks.
- No claim of llama.cpp superiority, parity, or speedup without printed numbers, exact commands, and report paths.
- No GPU work, benchmarking, profiling, or driver-visible load until explicit greenlight.

Anti-goal: a "fixed" spec path that accepts drafts by loosening verification or comparing against draft logits.
Acceptance must come from target greedy logits or it is not acceptance.

## Constraints

- Lightning only for this design; Bolt has no local weights and no DFlash path.
- Two 16 GB cards, no P2P assumption. Draft weights load on device 0 before the trunk pool, as today.
- Lightning context ceiling 1,048,576. Full-context draft KV at that depth is not assumed feasible; the design
  must state a bounded window and label any long-depth row as windowed, not full-context parity.
- `--dense-fp8` and `--kv-fp8` stay off for Nemotron-H; both fault with `layer norm: an illegal memory access`.
- Existing plain-text chat/parser mode stays. Do not reintroduce Inkling special-token grammar for Lightning.
- Focused gates only: pack build, DFlash/config tests, tokenizer test, harness syntax, report validation.

## Approaches considered

1. **Spec-first (chosen).** Rework the DFlash target-feature path and verification, add minimal spec counters, then
   measure after greenlight. Directly attacks the only metric that is unambiguously broken (`0/30`). Smallest
   write set, no qwen paths, no hardware until approved.
2. **Harness-first.** Make prompts token-identical and VRAM per-GPU first. Valuable, but it leaves the engine at
   zero acceptance and delays the correctness fix. Rejected as the first lane; its acceptance fields are folded
   into approach 1 as verification only.
3. **Throughput-first.** Port qwen35moe fused MoE / batch-prefill patterns into Nemotron-H for pp/tg. Larger diff,
   no acceptance signal, and tuning a path that emits no useful drafts would waste the scarce GPU window.
   Deferred.

My calls: use a bounded deterministic context window `W`, not an unbounded cache; expose `W` in the report; keep
the harness prompt mismatch visible rather than pretending token parity; keep verification greedy because the
Task 14 requests are greedy.

## Design

### 1. Target-feature capture

`NemotronDecoder` gains a **rolling** feature history for the DFlash tap layers, shaped `[W, 6, hidden]` in FP32 on
device 0. It spans the whole request, not one prefill chunk: chunked prefill appends rows in token order; each
decode step appends one row and drops the oldest when `pos > W`. Capture points are the same after-residual points
already used by `capture_aux`; the single-row `aux_[12]` contract stays for step-time callers. At `W=4096` the
feature history is about 253 MB before draft KV, so `W` is a real serving tradeoff, not a free constant.

The tap order remains `target_layer_ids + 1` inputs, read as outputs of `{1,5,19,29,41,51}` into slots
`0,2,4,6,8,10`. No new aux-layer table is introduced.

### 2. Draft context injection

`NemotronDflash` replaces one-row KV with a bounded ring of `W` rows per draft layer. `W` is chosen at load from
the smaller of a fixed cap (first candidate: 4096, matching the sibling DFlash implementation's sliding window)
and the configured `max_pos`. The checkpoint declares `use_swa: false`; a bounded window here is an engineering
memory cap, not a claim of model semantics. Reports must name `W`.

Before drafting at position `pos`, inject `R = min(pos, W)` context rows from the rolling history: for each row,
concatenate the six tap features into the existing NVFP4 `fc` input, normalize, run draft q/k/v + YaRN rope at
that row's absolute position, and store K/V into the ring. Reuse the existing `fc`, `q/k/v` projections and
`dflash_kv_store_rows`; add batching over rows only where the current kernels already accept `n > 1`. When
`pos > W`, context is the last `W` rows; this is a bounded approximation and must be reported as such.

Draft block layout stays `[anchor, mask ...]` at positions `pos .. pos+n`, with context occupying
`[pos-R, pos-1]`. `cache_rows = W`, `ctx_rows = R`, `block_start = pos`. All positions remain 64-bit at the caller
and are range-checked before narrowing to the draft kernel's `int` position.

### 3. Verification

Keep the Task 14 greedy loop shape but make the position contract explicit:

- `logits` after stepping the anchor at position `p` predicts the first draft token at `p+1`.
- Compare draft `d[0]` to that target sample. On mismatch, emit the target sample and let the next outer iteration
  step it at `p+1`.
- On accept `i`, emit `d[i]`, step it at `p+1+i`, set `logits` from that step, and only then draw the next target
  sample for `d[i+1]`.
- Count one round per draft call; count acceptance only on target-logit equality. Never advance `pos` twice for
  one token.

Add an internal invariant check in debug/tests: `accepted <= rounds * width` and `generated_tokens` equals the
number of emitted tokens.

### 4. Harness evidence, not full prompt parity

Extend `tools/nemotron_h/measure.py` / `parity.sh` output with spec-only fields: `draft_window_rows`,
`context_rows_injected`, `spec_rounds`, `spec_accepted`, `spec_rejected`, `first_divergence_index`, and
`peak_vram_bytes_by_device` where CUDA exposes it. Keep existing fields unchanged. Prompt text stays as-is; the
report keeps a `prompt_comparable: false` marker for mixed-engine rows. No new benchmark matrix until greenlight.

### 5. Tests and focused gates (no GPU)

- Config/shape test: DFlash config still yields target ids `{1,5,...}` and aux ids `{2,6,...}`; tap slots remain
  `0,2,4,6,8,10`.
- Host-side index test: decoder aux slot list equals `aux_layer_ids - 1` for every slot, so the tap contract can't
  drift silently.
- Verification unit test with stub logits: accept-all, reject-first, reject-middle, and forced-token cases assert
  emitted tokens and position sequence; no CUDA required.
- Build gate: `cmake --build native/build-nh --target <nemotron_h tests>` and the focused `ctest -R` set.
- Non-GPU harness gates: `bash -n tools/nemotron_h/parity.sh`, `python3 -m py_compile tools/nemotron_h/measure.py`,
  report JSON validation, `git diff --check`.

GPU acceptance row after greenlight: same 1k smoke shape, print both engine reports, compare acceptance before
touching pp/tg. Do not publish a broader matrix until the 1k acceptance moves.

## Risks

- One context row may not be the only cause. If injection does not move acceptance, next hypothesis is draft
  embedding normalization / feature ordering, then rope ramp, then target-logit timing. Stop and re-open root
  cause rather than stacking fixes.
- Full context at 1M is memory-infeasible on 16 GB cards. A bounded window can improve acceptance while still
  lagging llama at long depth. Report it honestly.
- More context rows cost draft prefill time. Acceptance must gain more than the injection cost, or spec will be
  slower despite being correct.
- Harness prompts remain different. This design does not fix that; no cross-engine pp/tg claim is implied.

## Left to the builder

- Exact buffer layout, kernel batching choices, and C++ API names.
- Choice of initial `W` within the stated cap; record it in the report.
- Whether injection happens per prefill chunk or once per draft call; preserve absolute positions either way.
- Implementation plan and task order are a later step, after this doc is approved.

## Resolved decisions

- **Acceptance gate:** reproducible nonzero acceptance with no invariant failures ends the spec-first lane. It does
  not claim llama.cpp parity; pp/tg work may then start, while deeper acceptance work stays queued.
- **VRAM budget:** spec must fit alongside the resident trunk on the current 2x16 GB setup. No CPU offload, no
  reduced `max_ctx`, no drafter load/unload choreography. Shrink `W` if the fixed feature history cannot fit.
- Builder-check calls folded in: rolling `W` history across prefill and decode; MTP fenced out.

## Approval requested

Approve this design so I can write the implementation plan. GPU work stays blocked until a separate greenlight.
