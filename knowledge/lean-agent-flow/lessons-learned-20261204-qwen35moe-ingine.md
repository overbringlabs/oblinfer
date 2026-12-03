# Lessons Learned: Qwen3.5-MOE Inference on Supra/Turbo (2026-12-04)

## Tensor-Core & SM-Aware Optimizations
- **SM count disparity critical**: RTX 5070 Ti = 70 SMs, RTX 5060 Ti = 36 SMs. MTP/KV split counts must be SM-scaled (e.g., 36 vs 70) to avoid OOM and underutilization. Verified via `chunk_kv_f16_` allocation with 64 MiB headroom for 262k ctx + MTP drafter on 2×16 GB.
- **`post_sum_add_rmsnorm` fusion** eliminates ~80 kernel launches/round, saving ~0.35 ms/token. Essential for decode throughput across all depths.

## Serving Defaults & Zero-Flag Flip
- **Flipping to True Megatron TP** (`tp-megatron`), Q8_0 trunk KV with automatic Q4_0 degradation on tight/desktop GPUs, `kPrefillChunk=512`, `PREFILL_FP8MMA=1`, `ATTN_V2=1`, `PREFILL_FP4=1` verified PASS across 32k/258k/32768/4096 depths on both supra and turbo.
- **Zero-flag defaults preferred**; env overrides kept as escape hatches (`QWEN35MOE_MTP_ATTN_FFMA`, `QWEN35MOE_TP_BF16_WIRE`, etc.).
- All four levers committed on `main` (`c6518df`, `fabd258`, `d168dcd`); `PROGRESS.md` and `IN_FLIGHT.md` ledger updated; `AGENTS.md` section `qwen35moe-serve-cutover` cleared.

## MTP Drafter & Spec Decode
- **`kAttnMma` on Q4_0/Q8_0** drops drafter forward from 1.14 ms → 0.607 ms at 258k tokens.
- **Tensor-core MTP drafter attn optimization target**: ~0.35 ms/draft → 275–290 tok/s.
- **Bitwise-identical decode** (128/128 id-for-id PASS) across all depths (32k, 258k, 32768, 4096). Verified on `model_qwen35moe_decoder` and `model_qwen35moe_bench`.
- Live spec decode timings:
  - `@4096` 252.7 tok/s greedy / 255.8 tok/s sampled (temp=0.7/top_p=0.95/top_k=20)
  - `@32768` 238.2 tok/s greedy
  - `@258k` decode 140.53 tok/s (7.12 ms/token)
  - `@32k` decode 192.14 tok/s (5.20 ms/token)

## Chat Template & Reasoning Separation
- **Bug**: Plain/non-Inkling checkpoints (Qwen3.5/3.6/3.8) had `enable_thinking` never passed to Jinja context, and `iii`/`</thinking>` tokens not mapped to `Kind::Thinking`/`Kind::Text` in `StreamParser`. Result: reasoning merged into `content`, stop-on-token-1 failures.
- **Fix in `native/src/text/chat.cpp`** (commit `888bb7b`):
  1. Register `iii` → `Kind::Thinking` and `</thinking>` → `Kind::Text` in `data->content_kind` when present in `tokenizer.json`.
  2. Pass `enable_thinking` into the Jinja context in plain mode.
  3. Seed `prompt.prefill_ids` with `iii` when the rendered prompt ends inside an open `iii` block so `StreamParser` starts in `Kind::Thinking` and flips to `Kind::Text` on `</thinking>`.
- **Verified live on supra via `llama-swap` (`:8935`, `Qwen3.6-35B-A3B-ingine`)**:
  - `reasoning_content` holds full thinking trace, `content` holds final answer, `finish_reason: "stop"`.
  - 398.4 tok/s greedy (`draft_n=187, draft_n_accepted=170`, 90.9% MTP accept).

## Topology & Device Auto-Selection
- **Turbo auto-device**: `QWEN35MOE_DEVICES` / `--device`/`--second-gpu`; clean GPU 1 (x8) primary over desktop GPU 0 (x4) when >512 MiB free VRAM delta. SM-scales verify/MTP splits to 36.
- **Supra**: dual-card PCIe 5.0 x8/x8, no P2P, 16 GB host RAM. True Megatron TP unified pp + tg; 80x 2048 ring.

## Configuration & Watch-Config
- **`llama-swap --watch-config`** enables live config reload without service restart. Model entries under `models:` auto-swap when `groups:` absent.
- **Backup configs before editing** (`config.yaml.bak-*`). Verify model listed in `:8935/v1/models` after change.

## Verification & Bitwise Correctness
- **Zero-flag model verification**: `model_qwen35moe_decoder` ALL PASS (248.5 tok/s, exact ids).
- **`model_qwen35moe_bench`** @4096 (7,369 pp / 252.7 tg) & @32768 (7,087 pp / 238.2 tg) PASS identical 64/64.
- **Cross-turn KV/GDN prefix reuse** verified identical across turns.
- All benchmarks run with `--spec` adaptive MTP spec (temp=0) + top-k/top-p/temperature sampling (temp>0).

## Future Opportunities
- Tensor-core MTP drafter attn at 258k (~0.35 ms/draft → 275–290 tok/s).
- Serving defaults as runtime env knobs rather than compile-time flips.
- Cross-device event node pairing in graph launches for improved overlap.
- Embedding cache pre-warm for hot-prompts.
