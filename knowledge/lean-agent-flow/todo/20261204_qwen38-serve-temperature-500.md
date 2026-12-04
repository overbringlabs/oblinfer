---
id: T-20261204-12
date: 2026-12-04
status: open
trigger: Any qwen38 serving run. This 500s every request that omits `temperature`, so it blocks the
  pack's default serving path outright.
areas: [qwen38, serving, correctness]
question: qwen38 serving returns HTTP 500 for any request that omits `temperature`, because the checkpoint's generation_config.json says 1.0 and the generator is greedy-only. Where should the fix live?
---

# qwen38 serving 500s unless the client sends `temperature: 0`

Reproduced 2026-12-04 on supra against a live server at `--max-ctx 262144`
(`/home/tisaak/qwen38-par/ctx-max/`):

```
POST /v1/chat/completions  {"messages":[{"role":"user","content":"..."}],"max_tokens":400}

{"error":{"message":"generation failed: std::invalid_argument: qwen38 generator v1 is
 greedy-only (set temperature=0)","type":"server_error","code":500}}
```

## Chain

1. `native/apps/serve/main.cpp:49-53` — `generation_defaults(model_dir)` seeds the sampling defaults
   from the checkpoint's `generation_config.json`, "else oblinfer's defaults (temperature 1, no
   top-p, no top-k)".
2. `DaisyRose-27B-NVFP4/generation_config.json` says `"temperature": 1.0, "top_k": 20,
   "top_p": 0.95, "do_sample": true`.
3. `native/src/serve/openai.cpp:255-256` — a request that omits `temperature` falls back to
   `defaults.temperature`, i.e. **1.0**.
4. `native/src/arch/qwen38/model/generator.cpp:~85` — `if (sampling.temperature > 0.0f) throw
   std::invalid_argument("qwen38 generator v1 is greedy-only (set temperature=0)")`.
5. `chat_server` surfaces the throw as a **500 `server_error`**, not a 400.

So the checkpoint's own published sampling config is exactly what the engine refuses. Every
ids-exact row this pack ever shipped was measured greedy, so the guard is correct — the wiring
around it is not.

Note this also means the Wave-2 "4-turn `ingine-serve` smoke 4/4 PASS" must have sent
`temperature: 0` explicitly; a stock OpenAI client would have failed.

## Two defects, not one

- **Default is wrong.** A client omitting `temperature` gets a 500 instead of a greedy completion.
- **Error class is wrong.** A client explicitly asking for `temperature: 0.7` gets a 500
  `server_error`. That is a client error and should be a 400 with an actionable message.

## Options

1. **Zero-code workaround, available now:** serve with `--temperature 0` (`main.cpp:143`). Worth
   putting in `runtime-manifest.json` / the qwen38 launch line regardless of which fix lands, because
   the manifest currently has no qwen38 entry at all (R-20261204-01 F1).
2. **Capability flag (recommended).** Add `virtual bool greedy_only() const { return false; }` to
   `Generator` beside the existing `supports_images()` / `image_spec()`, override it `true` in
   `qwen38/model/generator.cpp`, and have `main.cpp` force `temperature = 0` in the defaults when the
   generator reports it — so omitted-temperature requests work. Then convert the generator's throw
   into a `BadRequest` at the serve boundary for requests that *explicitly* ask for sampling, giving
   a 400 that names the limitation.
3. **Pack-specific default.** Have the qwen38 generator ignore a non-zero temperature and log once.
   Rejected: it silently discards a client's explicit request, which is worse than an error.

Option 2 touches `native/include/oblinfer/generator.h` and `native/src/serve/**`, which other packs
share — it needs a claim and a build of every pack, not a drive-by edit. That is why it is filed
rather than done.

## Not yet verified because of this

The end-to-end reasoning check (reasoning_content present at default effort, `clamp_effort`
behaviour for `high`/`none`/`0.5`, `enable_thinking: false`, and multi-turn reasoning preservation)
could not be run to completion: the first attempt hit this 500, the retry hit a shell-quoting fault
in the test harness and then a peer holding 12.3 GB on both cards. The reasoning path is verified
from source and the real `chat_template.jinja` only — see D-20261204-06 and the PROGRESS entry.
The harness is staged at `/home/tisaak/qwen38-par/reasoning-test.sh` and needs a GPU window plus
`temperature: 0` in its request bodies (it already sends it).
