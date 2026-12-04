---
id: T-20261204-05
date: 2026-12-04
status: parked
trigger: No IN_FLIGHT block names native/src/arch/{inkling,qwen35moe,qwen38,nemotron_h}/model/generator.cpp
  and all four are clean in `git status` — check at the start of any logging or serving session. The owner
  already ruled the seam in (2026-12-04, option A); the trigger alone starts the work.
areas: [logging, serving]
question: Should Generator::generate gain a prefill-progress callback so the engine can print llama.cpp's live "prompt processing" line?
---

# Live prompt-progress line: the seam llama.cpp has and we do not

Source: `plans/20261204_llama-style-logging.md` (P-20261204-02), step 2b; owner ruling 2026-12-04
("A — do it as a TODO item, with a trigger"). The end-of-request timings block and the `n_gen` live line
shipped 2026-12-04 (`f263881`; prompt-count fix `2ee3bc4`); the prefill half is this item.

llama.cpp prints, while a prompt is being processed (`~/build/llama.cpp/tools/server/server-context.cpp:755-768`,
`print_timings_pp`):

```
prompt processing, n_tokens = %6d, progress = %.2f, t = %.2f s / %.2f tokens per second
```

once the prompt has taken >= 3000 ms, once per batch iteration. We cannot print it today: the prompt
runs opaquely inside `Generator::generate()` → `prefill()`; the scheduler only sees `prefill_seconds`
after the call returns. The only observation seam is a callback from the prefill chunk loop.

## The surface

| file | change |
|---|---|
| `native/include/oblinfer/generator.h` | `generate(...)` takes a prefill-progress callback (e.g. `std::function<void(int processed, int total)>`), defaulted empty |
| `native/src/engine/fake_generator.h` | implement the new parameter (no-op) |
| `native/src/arch/inkling/model/generator.cpp` | call it once per chunk in `prefill()` (loop at ~:317); `processed` excludes the reused prefix |
| `native/src/arch/qwen35moe/model/generator.cpp` | same, in its own chunk loop |
| `native/src/arch/qwen38/model/generator.cpp` | same, in its own chunk loop |
| `native/src/arch/nemotron_h/model/generator.cpp` | same, in its own chunk loop |
| `native/tests/serve/test_scheduler.cpp` | `RoundGenerator` takes the parameter |
| `native/src/engine/scheduler.cpp` | throttled printer, reusing the `print_tg` pattern; prints `n_tokens`, `progress`, `t`, rate |

## The trigger

No live claim names any of the four `model/generator.cpp` files, and all four are clean:

```bash
grep -n "model/generator.cpp" knowledge/lean-agent-flow/IN_FLIGHT.md   # no pack generator in a live block
git status --porcelain native/src/arch/*/model/generator.cpp           # empty
```

At filing time `vision-impl`, `qwen35moe-headroom-docs` and the qwen38/qwen35moe perf work hold those
trees — hence the park. No further owner ruling is needed: the seam is ruled in, and the review below
says the runtime cost is nil.

## Cost

One callback per prefilled chunk (default `prefill_chunk = 3072` tokens ≈ 1 s of GPU work), a
`steady_clock::now()` (~20-40 ns) and a compare; a log line only when >= 3 s have passed since the
last one. Over a 256k prompt (~85 chunks) that is microseconds against ~80 s. No CUDA sync, no event,
no allocation. The cost is the contract: 8 files, a few lines each.

## Parity details

- llama.cpp gates on total prompt time >= 3 s, then prints per batch; we keep the plan's <= 1 print per 3 s.
- Count the tokens actually prefilled (`stats.n_prompt_processed` in llama.cpp): exclude `reused_tokens`,
  matching the fixed `prompt eval time` line. `progress` = prefilled / prompt length; 1.0 at the last chunk.
- `n_tokens` / `progress` / `t` / rate only; no per-token line, no progress bar.

## Verify

1. Build green (`cmake --build native/build`).
2. `serve_scheduler` in a scratch configure with `-DOBLINFER_BUILD_TESTS=ON` (the checked-in `build-tests`
   is stale: pre-rebrand `INGINE_BUILD_TESTS`, tests off).
3. One smoke on real weights: a prompt that takes >= 3 s (>= 8k tokens) prints a `prompt processing` line
   every ~3 s; a short prompt prints none; the end-of-request block is unchanged.

## Do not

- Do not measure progress with `cudaStreamSynchronize`/`cudaEventSynchronize` — that serializes the
  prefill pipeline, and it is the one thing that would cost real performance.
- Do not format or log per chunk unconditionally.
- Do not touch the end-of-request block or the custom per-job lines.
