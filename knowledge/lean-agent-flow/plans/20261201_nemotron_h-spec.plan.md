# Nemotron-H DFlash alignment-first implementation plan

**Goal:** Fix the draft/verify position misalignment that makes every draft miss, prove it on one 1k row, and only
then spend the approved context-window work if acceptance is still short of llama.cpp.

**Spec:** `knowledge/lean-agent-flow/plans/20261201_nemotron_h-spec-design.md` (approved as `5678dae`).
**Deviation from spec:** the design's root cause ("one context row") is incomplete. The primary defect is an
anchor/verify offset in `generator.cpp`. Evidence below. The rolling-context work moves to Task 3 and becomes
conditional on Task 2's measurement.

## Evidence for the reorder

llama.cpp's DFlash layout (`common/speculative.cpp:1302-1313`, `1332-1355`):

- Block tokens are `[id_last @ pos0, mask @ pos0+1 .. pos0+n_draft]`, where `id_last` is the last *sampled* token
  and `pos0` is its position (`tools/server/server-context.cpp:3877-3878`, `pos0 = prompt.tokens.pos_next()`).
- It samples draft rows `1..n_draft`, so `result[i]` is the token at `pos0+1+i`.
- The verifier builds `[id_last @ pos0, d0 @ pos0+1, ...]` (`spec_i_batch.size() == n_draft + 1`) and compares
  `d0` with the target's sample at `pos0`, which predicts `pos0+1`. So **the draft row at position q predicts the
  token at position q**, and `id_last` is a free bonus token.
- Measured llama acceptance on the same 1k smoke shape is `18/36 = 0.50`, so this convention is the working one.

ingine today (`native/src/arch/nemotron_h/model/generator.cpp:199-224`): `token` (the token at `pos-1`, already
stepped) is passed as the anchor with `block_start = pos`, and `drafts[0]` is compared against `next` (the token at
`pos`). The drafter samples rows `1..n` at positions `pos+1..pos+n` (`dflash.cu:498-520`), so `drafts[0]` is the
token at `pos+1` compared against the token at `pos`. That is a one-position offset and explains `0/30` on its own.

The single context row at `pos-1` (`dflash.cu:418-432`) is position-correct once the anchor is the unstepped token:
under llama's layout the context ends at `pos0-1 = pos-1`, which is exactly the last stepped token's features.

## Global constraints

- DFlash only. MTP branch untouched; no "spec fixed" claim covers MTP.
- No GPU execution, benchmark, or profiling until the operator greenlights. Compiling and host tests are allowed.
- No qwen35moe/qwen38 edits; never stage their files or rewrite their `IN_FLIGHT.md` blocks.
- No EP, KV-head split, tensor split, CPU offload, reduced `max_ctx`, or drafter load/unload.
- Acceptance gate: reproducible nonzero acceptance with no invariant failures. That ends this lane; it is not a
  llama.cpp parity claim.
- No parity or superiority claim without printed numbers, exact commands, and report paths.

## Review focus

- **Bonus token is emitted once:** `next` is emitted by the spec round and must not be emitted again by the outer
  loop; the outer loop must still step it exactly once on the next iteration.
- **Rejected draft is not stepped:** on mismatch the target sample becomes `next` and the next outer iteration
  steps it at `pos`.
- **Room accounting:** one slot goes to the bonus, so the draft width is `min(7, room - 1)`.
- **Stop token:** emitted, never stepped; the round ends with `next` = the stop token.
- **Context position:** the row the drafter injects is the last stepped token's features at `pos-1`; the block
  starts at `pos`. No other position is valid.

---

### Task 1: Host-testable draft round with the llama layout

**Files:**
- Create: `native/src/arch/nemotron_h/model/spec_round.h`
- Create: `native/tests/model/test_nemotron_h_spec_round.cpp`
- Modify: `native/tests/model/CMakeLists.txt`
- Modify: `native/src/arch/nemotron_h/model/generator.cpp`

**Interfaces:**
- Produces: `struct DraftRound { std::vector<int32_t> emitted; std::vector<int64_t> stepped; int32_t next; int accepted; int rejected_at; };`
- Produces: `using SpecStepAndSample = std::function<int32_t(int32_t token, int64_t pos, int output_index)>;`
- Produces: `DraftRound verify_draft_round(std::span<const int32_t> drafts, int32_t bonus, int64_t bonus_pos, int max_emit, const SpecStepAndSample& step_and_sample, const std::function<bool(int32_t)>& is_stop, const std::function<bool(int32_t)>& emit);`

`step_and_sample(token, pos, output_index)` steps `token` at `pos` on the trunk and returns the greedy sample from
the resulting logits. `output_index` is the caller's output position of that sample (`forced()` index), which the
round computes as the number of tokens emitted so far. `emit(token)` delivers a token to the client and returns
false to stop; the round never emits outside this callback.

- [ ] **Step 1: Write the failing host test**

`test_nemotron_h_spec_round.cpp`, bonus `7`, `bonus_pos = 10`, emit appends and returns true:

- accept-all: drafts `{8,9,10}`, steps return `8,9,10,11`; expect emitted `{7,8,9,10}`, stepped `{10,11,12,13}`,
  sample indices `{1,2,3,4}`, `next = 11`, `accepted = 3`, `rejected_at = -1`.
- reject-first: drafts `{8}`, step returns `99`; expect emitted `{7}`, stepped `{10}`, `next = 99`,
  `accepted = 0`, `rejected_at = 0`.
- stop-bonus: `is_stop(7)`; expect emitted `{7}`, stepped empty, `next = 7`, `accepted = 0`, step never called.
- stop-draft: drafts `{9}`, step returns `9`, `is_stop(9)`; expect emitted `{7,9}`, stepped `{10}`,
  `next = 9`, `accepted = 1`.
- room-limited: drafts `{8,9}`, `max_emit = 2`, step returns `8`; expect emitted `{7,8}`, stepped `{10}`,
  `next = 8`, `accepted = 1`.
- emit-stop: emit returns false on the first draft; expect emitted `{7,8}`, stepped `{10}`, `next = 8`,
  `accepted = 1`.

- [ ] **Step 2: Add the target and run it to failure**

Append to `native/tests/model/CMakeLists.txt`:
`ingine_add_test(NAME model_nemotron_h_spec_round SOURCES test_nemotron_h_spec_round.cpp LIBS ingine_core TIMEOUT 60)`

Run:
`cmake -S native -B native/build-nh -DINGINE_ARCH_PACK=nemotron_h -DINGINE_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release && cmake --build native/build-nh -j$(nproc) --target model_nemotron_h_spec_round`

Expected: compile failure on the missing header.

- [ ] **Step 3: Implement the round**

`spec_round.h`, header-only. Emit `bonus`; if `emit` returns false, or `is_stop(bonus)`, or `max_emit` is reached,
return with `next = bonus`. Otherwise `want = step_and_sample(bonus, bonus_pos, emitted.size())`. For `i` in
`[0, drafts.size())`: mismatch → `next = want`, `rejected_at = i`, return; match → `emit(drafts[i])`,
`accepted++`; if `emit` returned false, or `is_stop(drafts[i])`, or `max_emit` is reached, return with
`next = drafts[i]` without stepping; else `want = step_and_sample(drafts[i], bonus_pos + 1 + i, emitted.size())`.
After the loop `next = want`.

- [ ] **Step 4: Wire the generator**

In `generator.cpp`, replace the DFlash drafts loop with:

```
const int room = max_new_tokens - produced;
if (options_.spec && dflash_ && room > 1) {
  const int width = std::min(7, room - 1);
  std::vector<int32_t> drafts(static_cast<std::size_t>(width));
  std::array<void*, 12> raw{};
  std::array<const void*, 12> aux{};
  decoder_->capture_aux(&raw);
  for (int i = 0; i < 12; ++i) aux[static_cast<std::size_t>(i)] = raw[static_cast<std::size_t>(i)];
  dflash_->draft_block(aux.data(), next, pos, drafts.data(), width, nullptr);
  ++stats.spec_rounds;
  auto round = verify_draft_round(
      drafts, next, pos, room,
      [&](int32_t tok, int64_t at, int output_index) {
        std::vector<float> verified;
        decoder_->step(tok, at, &verified);
        return forced(sampling, output_index, sampler.draw(verified));
      },
      [&](int32_t tok) { return stopped(tok, stop_ids); },
      [&](int32_t tok) { return emit({tok}); });
  stats.spec_accepted += round.accepted;
  next = round.next;
  pos += static_cast<std::int64_t>(round.stepped.size());
}
```

The anchor is `next` (the token at `pos`, not yet stepped), the block starts at `pos`, and the context row is the
last stepped token's features at `pos-1` — all matching llama's layout. If the round's `emit` returned false, break
out of the outer loop after the round instead of continuing (one local flag); otherwise the outer loop would emit
`next` again. Leave the MTP branch exactly as it is, and keep `capture_aux` only for the DFlash path above and for
MTP.

- [ ] **Step 5: Build and run the host test**

`cmake --build native/build-nh -j$(nproc) --target model_nemotron_h_spec_round nemotron_h_model`
`ctest --test-dir native/build-nh -R '^model_nemotron_h_spec_round$' --output-on-failure`

Expected: PASS and the pack compiles. No GPU execution.

- [ ] **Step 6: Commit**

```bash
git add native/src/arch/nemotron_h/model/spec_round.h native/src/arch/nemotron_h/model/generator.cpp \
        native/tests/model/test_nemotron_h_spec_round.cpp native/tests/model/CMakeLists.txt
git commit -m "nemotron_h: align DFlash anchor and verification positions"
```

### Task 1b: Acceptance counters and one-run trace

**Files:**
- Modify: `native/include/ingine/generator.h`, `native/src/arch/nemotron_h/model/generator.cpp`
- Modify: `native/src/serve/chat_server.cpp`, `native/apps/bench/main.cpp`
- Modify: `tools/nemotron_h/measure.py`, `tools/nemotron_h/parity.sh`
- Modify: `native/src/arch/nemotron_h/model/spec_round.h`, `native/tests/model/test_nemotron_h_spec_round.cpp`

- [ ] **Step 1: Count drafted tokens**

`GenerateStats::spec_drafted`, incremented by the draft width per DFlash round (one per MTP round).
`chat_server.cpp` reports `draft_n = spec_drafted`; the old `accepted + rounds` denominator understated drafts by
the block width, so every prior ingine acceptance ratio is inflated and must not be compared with new rows.

- [ ] **Step 2: One JSONL line per round**

`NEMOTRON_H_SPEC_TRACE=<path>` makes the generator append
`{"pos","width","bonus","drafts","targets","accepted","rejected_at","stepped","next"}` per round, flushed. `DraftRound`
carries the target samples in `samples`. `parity.sh` writes it next to the report
(`<report>.spec-trace.jsonl`) and `measure.py` records `spec_trace: {path, rounds}`.

- [ ] **Step 3: Mark prompt provenance**

`measure.py` rows carry `prompt_source` (`token_ids` for llama, `chat_text` for ingine) and
`prompt_comparable` (true only for token-id rows), so a mixed-engine comparison cannot silently pass.

- [ ] **Step 4: Read the trace without another GPU run**

`tools/nemotron_h/spec_trace.py <trace>` prints acceptance plus the offset test: how often `drafts[i]` equals
`targets[i]`, `targets[i+1]`, `targets[i-1]`. Same-index hits mean the drafter is aligned; one-ahead-only hits mean
the rows are still one position late; no hit at any offset points at the checkpoint or the feature path instead.
`--selftest` pins the three verdicts on synthetic traces. `parity.sh` runs it after an ingine spec row.

- [ ] **Step 5: Gates and commit**

`cmake --build native/build-nh --target model_nemotron_h_spec_round nemotron_h_model ingine-serve`,
`ctest -R '^model_nemotron_h_spec_round$'`, `bash -n tools/nemotron_h/parity.sh`,
`python3 -m py_compile tools/nemotron_h/measure.py`, `git diff --check`. Commit.

### Task 2: One GPU acceptance row (blocked until operator greenlight)

**Files:**
- Report: `tools/nemotron_h/reports/ingine-light-1024-spec1.json`
- Log: `/tmp/opencode/nh-spec/logs/ingine-light-1024-spec1.log`

- [ ] **Step 1: Confirm greenlight.** Do not run until Isaak explicitly greenlights GPU use.

- [ ] **Step 2: Run the smoke row**

```bash
LOAD_TIMEOUT=900 LOG_DIR=/tmp/opencode/nh-spec/logs bash tools/nemotron_h/parity.sh ingine light 1024 1
```

- [ ] **Step 3: Record the evidence**

Print the JSON row. Record command, report path, `draft_n`, `draft_n_accepted`, `acceptance`, `decode_tok_s`, peak
VRAM, and the spec trace path in `PROGRESS.md`.

- [ ] **Step 4: Decide the next step**

- Acceptance nonzero and in the range of llama's `18/36`: stop this lane and report; no context work needed.
- Acceptance nonzero but well below llama: continue to Task 3.
- Acceptance still zero: stop, do not stack fixes; reopen root cause with the draft ids and target samples printed
  for one round.

### Task 3: Rolling context window (conditional on Task 2 Step 4)

Only if Task 2 shows acceptance short of llama's. Design reference:
`20261201_nemotron_h-spec-design.md` §1-2, with these corrections:

- Context rows for a draft at `pos` are the target features at `[max(0, pos - W), pos - 1]`; the anchor token at
  `pos` is unstepped and contributes no feature row.
- Injection is incremental: the drafter keeps its KV ring across rounds and appends only rows it has not injected
  (`[max(injected_through, pos - W), pos - 1]`). Re-injecting `W` rows per round costs ~60 ms of draft time and is
  not acceptable.
- Reset the injected-through mark and the feature ring at request start.
- The feature ring is `[W, 6, hidden]` FP32 on device 0 (253 MB at `W=4096`), filled at the existing six tap layers
  in both `step` and `prefill_chunk`.
- Default `W=4096`, `NEMOTRON_H_DFLASH_WINDOW` override, clamp `[1, max_pos]`. Shrink `W` if the resident budget
  does not fit; never offload.
- Draft KV becomes a `W`-row BF16 ring per layer; `cache_rows = W`, `ctx_rows = min(pos, W)`, `block_start = pos`,
  `window = 0`.

Tasks: host test for the ring index contract (`slot`, `rows`, `start`), decoder ring capture, drafter multi-row
injection and KV ring, harness `draft_window_rows` + per-device VRAM, then one GPU row per `W` value after
greenlight. Do not write any of this before Task 2's result.

## Execution handoff

Task 1 is GPU-free and can start on approval. Task 2 and Task 3 stay blocked until the operator greenlights GPU use,
and Task 3 stays blocked until Task 2's acceptance is known.
