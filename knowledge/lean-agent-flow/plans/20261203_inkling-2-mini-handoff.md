# Inkling-2-Mini handoff — 2026-12-03

Owner goal: this model becomes Isaak's agentic-coding workhorse. Single stream, 262k context,
2×16 GB on supra (equal 5070 Ti, PCIe 5.0 x8/x8, no P2P, 16 GB host RAM). No single-GPU load and no
host-RAM expert offload — the 17.9 GB weight set does not fit one card, so both cards are always used.
Nothing here is generic; other packs (qwen38, qwen35moe, lfm3) have their own handoffs.

## 1. The model

| | |
|---|---|
| Dense hidden `H` | 2304 |
| Layers / visits | 24 layers, **48 visits** (layers 0–5 once, 6–17 three times = loop passes, 18–23 once) |
| Full-attention visits | 8 (layers 5, 11, 17, 23), `KV_HEADS=8`, `HEAD_DIM=128`, FP8 cache |
| Sliding visits | 40, `WINDOW=1024`, BF16 ring |
| Experts | 128 per layer, `TOP_K=8`, dense-rank `GATE_RANK=64`, `INTER=1152` |
| Quant | NVFP4 experts (layers 0–19) + MXFP8 experts (20–23); dense/attn FP8 optional (`--dense-fp8`) |
| Vocab | 201024 (`UNPADDED_VOCAB=200058`) |
| Drafter | DSpark `mtp.safetensors`, 3 bidirectional layers, 7 drafts/round, global ring `DRAFT_CTX=65536` (E4M3) |
| Constants | `native/src/arch/inkling/model/model_data.h:26-65` (visit plan at `:67`) |

Load-only facts: weights 19.526 GB on disk + 0.59 GB drafter; at 262k the KV is 4.0 GB (FP8, 8 full
visits × 250k+). Do not requantize to Q4_K — NVFP4 is the shipped numerics (D-20261124-01).

## 2. Where the code is

| Path | Role |
|---|---|
| `model/model_data.h` | constants, `VISITS`, `State`/`Experts`/`Experts` residency, taps |
| `model/weights.cpp` | checkpoint loader, per-layer weight views, FP8 dequant views |
| `model/runtime.{h,cpp}` | `DeviceContext`s, `State` alloc, decoded step graphs (`capture`), `record_step`, switch capture |
| `model/decoder.cpp` | one decode step: mix → attn → proj → MoE (`expert_hop`, `expert_split_hop`, eager 64/64) → conv |
| `model/prefill.{h,cpp}` | chunked prefill (`Prefiller::run`), the same visits over T rows, hops, `full_attn_split` |
| `model/spec.{h,cpp}` | DSpark loop: draft → verify (width 2/4/8) → accept → commit/advance |
| `model/drafter.{h,cpp}` | DSpark drafter, shortlist head, accept scratch, checkpoints for prefix reuse |
| `model/generator.cpp` | request path: prefill chunks, prefix checkpoints/parking, greedy/plain/spec decode |
| `kernels/{dense,moe,attn,prefill,draft,head}/` | GEMMs (`wgemm` grouped NVFP4/MXFP8), attention, draft blocks, head |
| `apps/bench/main.cpp`, `apps/serve/main.cpp` | bench (depth rows, ids dumps) and OpenAI server |
| `tests/prefill/`, `tests/model/test_ep_spec.cpp`, `tests/kernels/test_bitlock.cpp` | gates |

Serving profile lives in `runtime-manifest.json:78-93`: `max_ctx 262144`, `dense_fp8`, `kv_fp8`,
`spec`, `spec_threshold 0.8`, `second_gpu 1`, `expert_split 64`, `kv_split true`, port 8003.

## 3. Measured performance (supra, 2026-12-02/03, real code text)

Profile: EP 64/64 (half the experts each) + KV-head split 4/8 + compact hop return + FP8.

| Row | Value |
|---|---:|
| pp 8.2k / 16k / 32k / 250k | 4201 / 4241 / 4390 / **3306 tok/s** |
| tg 8k, spec / plain | **251.1 / 141.8 tok/s** (3.00 tokens/verify) |
| tg 250k, spec / plain | **93.7 / 93.7 tok/s** (1.41 tokens/verify) |
| GPU0 residency @250k | 15.16 GB (4/8 KV split; 3/8 was 15.70) |
| llama.cpp IQ4_XS, same pair | pp 2354 @3072; 1038 @250k same-text → engine **1.6× / 3.2×** |
| Banked 316 tok/s @250k | **invalid** — repeat-fill corpus artifact |

The old "acceptance degrades with context" is false: same-suffix probes give 1.45–3.0 tokens/verify
from 8k to 250k, non-monotone, text-dependent.

## 4. Laws this pack has already paid for

1. **Spec is not bitwise-plain.** Greedy spec ids differ from plain decode: 250k flips at token 17,
   8k at 47. Never use spec ids as the correctness reference (L-20261203-04).
2. **EP `capture_switch` is forbidden.** Splitting the two-device step graph into a
   `cudaGraphCondTypeSwitch` body instantiates with SIGSEGV on CUDA 13.3. EP verifies with a host
   width read-back and replays `graphs_[m]` (L-20261202-03).
3. **`--expert-split` is 64-or-omit.** Whole-layer remote experts (`split=0`) are −39% on equal
   cards; `--remote-experts` is retired.
4. **`--kv-split` is a fit prerequisite** at 262k (EP64 without it OOMs); heads are 4/4, not 3/5.
5. **Any KV split re-rolls ulps** vs one-device after ~16 tokens. Not introduced by 4/8; no-split
   diverges from both splits.
6. **Hop bytes matter only as bytes.** 64/64 returns per-slot rows; the compact path sends only the
   second shard's owned tail (expert-sorted, `rank_base`). The 3.93 ms/D2H at 29 GB/s is the link wall.
7. **CS=16 clusters are invalid** on this pair (`cudaErrorInvalidClusterSize`); attention grid is
   CS=8 × heads.
8. **`kernels_bitlock` has a pre-existing red** on `attn sliding` (reproduces with today's changes
   stashed). Do not attribute it to new work.

## 5. Knobs (all env, no config file)

`INGINE_HOP_PARTS` (1..8, default 8 = 64/64 return slices), `INGINE_HOP_COMPACT=0` (disable owned-tail),
`INGINE_LOOKUP=1` (context n-gram drafter; +21% @250k, −20% @8k, default off), `INGINE_SPEC_TRACE=1`
(one line/round), `INGINE_BENCH_IDS=1` (print greedy ids), `INGINE_BENCH_PROMPT_IDS=FILE` (dump encoded
prompt ids), `INGINE_ATTN_CS` (16 is invalid), `INGINE_MOE_TILE_ROWS` (32/128), `INGINE_MODEL_DIR`
(tests), `INGINE_RESIDENCY_TEST` (model tests).

## 6. How to reproduce

Bench binary on supra: `/home/tisaak/work/ob-ink-ep/native/build-ep/apps/bench/ingine-bench`
(isolated tree; model at `/DATA/llm/ingine/Inkling-2-Mini`, ablation file
`inkling-2-mini-abliterated.safetensors`). Every run takes `/tmp/gpu-run.sh` (per-run flock;
`C-20261128-02`), never around a loop.

```bash
# 250k cold prefill + decode, shipped profile
/tmp/gpu-run.sh env INGINE_HOP_COMPACT=1 $B --model-dir $M --ablation $A \
  --second-gpu 1 --expert-split 64 --kv-split --dense-fp8 --kv-fp8 --spec \
  --max-ctx 262144 --long-prompt 250000 --tokens 32 --runs 1
# depth rows from an exact text file (same corpus as the llama bar)
... --max-ctx 262144 --long-file /home/tisaak/inkling-bar/ctx250k_same.txt \
    --long-prompt 300000 --tokens 64 --runs 1
```

Tests: `prefill_moe` (compact scatter == merge, bitwise), `prefill_model_kvfp8` (needs
`INGINE_MODEL_DIR`), `model_ep_spec` (whole-layer branch is currently 1/16 vs plain — known red),
`kernels_bitlock` (known red, see §4.8). Zero-build gates: spec on/off id strings via
`INGINE_BENCH_IDS`.

## 7. Open decisions and next levers (ranked)

1. **Serve plain decode above ~128k** (owner decision pending). At 250k spec buys 0% and changes
   ids; at 8k it buys +77%. Plain is the reproducible path for deep sessions.
2. **Prefill toward the kernel-bound ceiling** — 3306 vs zero-idle ~4.7k (+40%). The work is
   occupancy/MMA in the 48-visit chain and the grouped expert GEMMs, not more wire work (hop
   exposure is ~8% after compaction).
3. **TTFT / prefix reuse** — a cold 250k fill is 76 s. Prefix checkpoints and conversation parking
   (`generator.cpp`, `Drafter::save_checkpoint`) are the agentic lever; measure turn-2 TTFT on a
   real editing loop before more prefill micro-work.
4. **Decode micro** — 93.7 vs ~9.4 ms/token memory floor (~106 tok/s). KV stream + expert stream
   are both at the wall; only kernel efficiency is left (≤12%).
5. **Lookup drafter** — needs a hybrid policy (use it only when the suffix match is long) before it
   can default on.

## 8. Ledger pointers

- `reviews/20261203_inkling-perf-scouts.md` — prefill/decode lever map, hop nsys, shipped numbers.
- `reviews/20261203_inkling-pp-strikes-adversarial.md` — the three pp strikes, verdicts, execution.
- `reviews/20261203_inkling-decode-acceptance.md` — acceptance curve, spec-vs-plain, memory floor.
- `lessons_learned/20261202_ep-verify-switch-instantiate.md`, `20261203_spec-not-bitwise-plain.md`.
- `decisions/20261124_dspark-and-nvfp4.md`, `20261124_ep-spec-eager.md`.
- `plans/20261124_ingine-vs-maya-ds.md` — why EP + KV split, byte budget, cards.
