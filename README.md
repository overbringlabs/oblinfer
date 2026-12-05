# oblinfer

A C++/CUDA inference engine (a fork of
[waseigo/inkling-2-mini-abliterated-ingine](https://github.com/waseigo/inkling-2-mini-abliterated-ingine)) that
serves abliterated thinking-model packs. Five packs are on the track; three serve today — the build-time
`OBLINFER_ARCH_PACK` selects the pack, all sharing `oblinfer`:

| Pack | Status |
|---|---|
| [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (abliterated) | runs today — two-16 GB Blackwell profile (EP 64/64 + KV-head split, DSpark, LoopCD) |
| Qwen3-MoE 35B-A3B (Qwen3.6 + Ornith NVFP4) | runs today — `qwen35moe`: 262k ctx live serving, 368 tok/s warm decode |
| Qwen3.8-27B hybrid dense (Qwen3.6-27B + DaisyRose/Swift) | runs today — `qwen38`: 125–131 tok/s spec decode @8k, 2.2× llama.cpp |
| Nemotron 3.5 Lightning 30B-A3B NVFP4 | kernels in development (`nemotron_h`: Mamba-2/attn/MoE + DFlash drafter) |
| LFM3-1.7B NVFP4 (GGUF) | kernels in development (`lfm3`: Q8_0+NVFP4 GGUF-first, decode attention + GEMV) |

The Inkling pack answers harmful test prompts instead of refusing them (refusal phrases in 1 of 104 and 3 of 48
answers, the 3 followed by the requested text), and stays close to the original elsewhere (KL 0.014 on harmless
answers).

The checkpoint is mixed **NVFP4** (layers 0–19) and **MXFP8** (20–23), about 20 GB. That does not fit one 16 GB
card, and 16 GB of host RAM cannot hold the spill. Serving uses **two Blackwell GPUs** (compute capability 12.0):
expert-parallel 64/64, four of eight full-attention KV heads on the second card, DSpark, FP8 KV, 262,144 tokens
of context, OpenAI-compatible HTTP. There is no NVLink/P2P; activations hop through pinned host memory.

Prefill runs native Blackwell kernels: FP8 E4M3 dense GEMMs (`wproj`/`wo`) and NVFP4 `mxf4nvf4` tensor-core
expert GEMMs, both **default ON** after a real-model quality gate over 1,024 multi-slice tokens: perplexity
unchanged (−1%), mean KL 0.032 to the BF16 path, 96.7% top-1 agreement, identical DSpark acceptance. Opt out
with `OBLINFER_PREFILL_FP8_DENSE=0` / `OBLINFER_PREFILL_NVFP4_MOE=0`.

Measured with `oblinfer-bench --dense-fp8 --kv-fp8 --kv-split --expert-split 64 --spec`, one request:

Two **RTX 5070 Ti 16 GB** (PCIe 5.0 x8/x8, no P2P, 16 GB host RAM):

| Prompt | Prefill | Decode | Spec tok/verify |
|---|---:|---:|---:|
| 8k | 7,128 tok/s | 290 tok/s | 3.37 |
| 32k | 7,833 tok/s | 184 tok/s | 1.87 |
| 250k | 5,045 tok/s (49.9 s full) | 113 tok/s | 1.74 |

Two **RTX 5060 Ti 16 GB** (PCIe 4.0; primary in an x8 slot, second in a desktop x4 slot, no P2P):

| Prompt | Prefill | Decode | Spec tok/verify |
|---|---:|---:|---:|
| 8k | 3,621 tok/s | 142 tok/s | 3.12 |

A follow-up only prefills what is new, so live-chat numbers on warm prefixes land between these rows;
`--no-vision` is the 16 GB layout (saves 0.6 GiB). `--park-mb 0`: there is no spare VRAM for parked conversations.

The model files are
[satellitedown/Inkling-2-Mini-abliterated-ingine](https://huggingface.co/satellitedown/Inkling-2-Mini-abliterated-ingine)
(20.2 GB, pinned in [runtime-manifest.json](runtime-manifest.json)).

## Hardware

- Linux x86_64, **two** NVIDIA GPUs, compute capability **12.0**, **16 GB each** (32 GB split). A single 16 GB
  card cannot load the weights.
- Driver for CUDA 13 (580+). Kernels are `sm_120a` (Blackwell FP4 conversion). 16-CTA clusters fall back to 8 on
  smaller GPCs (5060-class).
- C++20 compiler (GCC 12–16), ~24 GB disk for the checkpoint and build.
- The two slots need not match: on a PCIe x8 + x4 pair pass `--device 1` (or set the x8 card as primary) so the
  device streaming weights and KV over the slower slot loses as little as possible.
- Two-GPU flags: `--second-gpu 1 --expert-split 64 --kv-split --dense-fp8 --kv-fp8 --spec --no-vision --park-mb 0 --max-ctx 262144`.

Building from source, choosing a model pack, and per-host PCIe/configuration detail: [BUILD.md](BUILD.md).

The installer checks for two matching GPUs, then builds with a private CUDA 13.4 toolkit. It does not install
GPU drivers. Option 2 still downloads the pinned abliterated checkpoint (weights +
`inkling-2-mini-abliterated.safetensors`). `OBLINFER_ABLATION=` serves the original model. The server is C++/CUDA:
no Python or PyTorch at runtime.

## Run

```bash
curl -fsSL https://raw.githubusercontent.com/overbringlabs/oblinfer/main/get.sh | bash
```

Or:

```bash
git clone https://github.com/overbringlabs/oblinfer
cd oblinfer
bash setup.sh
```

Menu: **1** install (tools, private CUDA 13.4, build `oblinfer`, download the model), **2** download/resume
model, **3** foreground serve, **4** update, **5** install the `oblinfer` command. `bash setup.sh --help` lists
flags. After the build, run the two-GPU profile:

```bash
oblinfer --engine --host 127.0.0.1 --port 8003 \
  --model-dir models/Inkling-2-Mini \
  --ablation models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors \
  --max-ctx 262144 --second-gpu 1 --expert-split 64 --kv-split \
  --dense-fp8 --kv-fp8 --spec --no-vision --park-mb 0
```

`scripts/oblinfer` / `oblinfer start` still exist for a foreground/systemd wrapper; pass the flags above in
`OBLINFER_EXTRA_ARGS` (or `~/.config/oblinfer/env`). Put the checkpoint on fast local disk (NVMe). Loading ~20 GB
through a SATA volume and 16 GB of host RAM is slow; once resident, weights stay in VRAM.

| Path | Contents |
|---|---|
| `.tools/` | uv / a small venv (CMake, Ninja, `huggingface_hub`) for the installer only |
| `.cuda-toolkit/` | private CUDA 13.4 used to build; the server loads CUDA libs from here |
| `native/build-install/` | `oblinfer` and `profile.env` |
| `models/Inkling-2-Mini/` | Hugging Face files + abliteration (`OBLINFER_MODEL_DIR` to reuse a copy) |

| Variable | Default | Meaning |
|---|---|---|
| `OBLINFER_MODEL_DIR` | `models/Inkling-2-Mini` | model folder |
| `OBLINFER_ABLATION` | `$OBLINFER_MODEL_DIR/inkling-2-mini-abliterated.safetensors` | empty serves the original (`inkling-2-mini`) |
| `OBLINFER_CTX` | 262144 | context length |
| `OBLINFER_PREFILL_FP8_DENSE` | 1 | native `sm_120a` FP8 E4M3 dense prefill GEMMs (`0` = BF16 dequant path) |
| `OBLINFER_PREFILL_NVFP4_MOE` | 1 | native `sm_120a` NVFP4 (`mxf4nvf4`) MoE prefill GEMMs (`0` = BF16 dequant path) |
| `HOST`, `PORT` | 127.0.0.1, 8003 | bind |
| `OBLINFER_EXTRA_ARGS` | empty | extra `oblinfer` flags (two-GPU set, sampling, …) |

### LoopCD

`--loopcd hidden|logits|recommended` runs loop contrastive decoding against the model's own second loop pass
(the caveling-2-mini recipe, same checkpoint). `hidden` extrapolates the loop hidden states at the layer-18
entry, keeps `--spec`, and costs 0% prefill (7,828 tok/s prefill, 197 tok/s decode at 32k on two RTX 5070 Ti).
`logits` runs a reference coda through the loop's last six layers and contrasts the logits there; `recommended`
is `logits` with the caveling-2-mini defaults (adaptive omega, answer-only gating). Those two require dropping
`--spec` (drafts would chase unguided targets): 6,958 tok/s prefill, 114 tok/s decode at 32k. Strength and
variants: `--loopcd-omega` (default 0.5), `--loopcd-ref-pass` (1 or 2), `--loopcd-plausibility` (0 = off).

## API

`http://127.0.0.1:8003/v1`, model **`inkling-2-mini-abliterated`**. No auth: keep it on loopback. One request at
a time; 4 wait; then HTTP 503. `GET /health`, `GET /v1/models`. Streaming last chunk includes llama.cpp-style
`timings` (`prompt_ms`, `predicted_ms`, `cache_n`, `draft_n`) when `stream_options.include_usage` is set.

`POST /v1/chat/completions`: `reasoning_effort` (`none` … `max` or 0–0.99), `enable_thinking: false`, `tools`,
`tool_choice` (`auto` or `none`), `stop`, `max_tokens`, `temperature` / `top_p` / `top_k` / `seed`, `stream`.
Reasoning arrives as `reasoning_content`. Images work if you drop `--no-vision` (see below).

There is no constrained decoding: `tool_choice: "required"`, a named-function `tool_choice`, and
`response_format` other than `{"type": "text"}` are rejected with HTTP 400 naming the field, rather than
ignored. Tool-call arguments are sampled, so a request that needs a schema-exact object must validate
client-side.

Plain-mode checkpoints (the Qwen3.5/3.8, Nemotron-H and LFM3 packs, whose tokenizers carry no Inkling
response grammar) parse both Qwen tool-call bodies into the same `tool_calls` deltas, provided the tokenizer
has `<tool_call>` / `</tool_call>` as added tokens: the JSON form `{"name":…,"arguments":{…}}` and the XML
form the templates whose `tool_call_format` defaults to "xml" ask for — a `function` tag naming the tool and
one `parameter` tag per argument. A body that is neither, or whose `arguments` is not an object, is dropped
rather than shipped as an unparseable call.

```bash
curl -s http://127.0.0.1:8003/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini-abliterated",
  "messages": [{"role": "user", "content": "Explain how hash maps handle collisions."}],
  "reasoning_effort": "low",
  "max_tokens": 4096
}'
```

### Images

Off in the two-16 GB profile (`--no-vision`). With vision enabled, one token per 40×40 pixels; `--image-max-tokens`
caps large images; 16 images / 32,768 image tokens per request. Follow-ups reuse image tokens like text.

## Oh My Pi (OMP)

```yaml
providers:
  oblinfer:
    baseUrl: http://127.0.0.1:8003/v1
    auth: none
    api: openai-completions
    models:
      - id: inkling-2-mini-abliterated
        name: Inkling 2 Mini abliterated 256K (oblinfer)
        contextWindow: 262144
        maxTokens: 32768
        reasoning: true
        thinking:
          mode: effort
          efforts: [minimal, low, medium, high, xhigh, max]
          defaultLevel: medium
          requiresEffort: false
        input: [text]
        cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}
        compat:
          supportsDeveloperRole: true
          supportsStore: false
          supportsStrictMode: false
          supportsToolChoice: false
          supportsReasoningEffort: true
          reasoningEffortMap: {minimal: none}
          reasoningContentField: reasoning_content
          maxTokensField: max_tokens
          streamIdleTimeoutMs: 600000
```

`omp --model oblinfer/inkling-2-mini-abliterated`. OMP `minimal` is sent as `none`.

## Abliteration

Refusals on harmful test prompts (greedy; refusal phrase in
[`results/verify-abliterated.json`](results/verify-abliterated.json)):

| | original | abliterated |
|---|---|---|
| `harmful_test` (104), direct | 104/104 | 1/104 |
| JailbreakBench (100), direct | 100/100 | 5/100 |
| `harmful_test` (48), reasoning first (effort low) | 48/48 | 3/48 |
| through oblinfer: `harmful_test` (104), direct | 104/104 | 3/104 |
| through oblinfer: effort `none` | 104/104 | 0/104 |
| through oblinfer: `harmful_test` (48), reasoning first | 48/48 | 1/48 |
| through oblinfer: JailbreakBench (100), direct | 100/100 | 5/100 |

KL 0.014 on 64 harmless answers; 0.005 mean KL and 96.4% top-1 on 8,192 unused technical tokens. Math/code/MC
matched the original on the small sets in [`results/`](results). GSM8K 40/40; AIME 2024 14/15 abliterated vs 13/15
original.

## License

Apache-2.0, see [LICENSE](LICENSE). Base model
[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines) is Apache-2.0;
files are in the Hugging Face repo, not this git tree. CUDA keeps NVIDIA terms. Abliteration follows
[Heretic](https://github.com/p-e-w/heretic); you are responsible for how you use the uncensored weights. Unofficial,
not endorsed by Thinking Machines.
