# llama.cpp real baseline on a 262k agentic session

Measured 2026-11-29. This replaces the quoted third-party numbers (`6,288 pp`, `293 tg`) that never had a depth axis.
Everything below is one model, one prompt family, measured at depth with llama.cpp's own `timings` block.

## 1. Method

* Driver `/tmp/agentic_ctx_bench.py` (transient): seeds the conversation with
  `~/elixir_llm_benchmarking_reqs.md` (the Elixir KV-store-with-TTL ticket), then loops.
* Each turn appends the model's last reply plus a **synthetic tool result**: four real `.ex` files (~6k tokens,
  drawn from `~/github/ecto_sql/lib` and `~/git/Changelogrex/lib`), then a new task. Thinking is off
  (`chat_template_kwargs.enable_thinking=false`).
* `cache_prompt=true` for the turn, so `pp` is the *incremental* prefill of the new tokens. Every 6 turns a
  **full re-prefill** runs with `cache_prompt=false` and `max_tokens=1`; that is the clean depth curve.
* `tg` is `timings.predicted_per_second`, i.e. speculative decode included. `draft acc` is
  `draft_n_accepted / draft_n`.
* Seats: `supra/Qwen3.6-35B-A3B-Q8mix-vision` (2× RTX 5070 Ti, PCIe 5.0 x8/x8, q8_0 K/V, `-sm tensor`, MTP n=2)
  and `turbo/Qwen3.6-35B-A3B-vision` (2× RTX 5060 Ti, PCIe 4.0 x16 + x4, K8V4, `-ts 0.50,0.50`, MTP n=2).
  Both are the same LibertAIDAI Q8mix GGUF + external MTP drafter, 262,144 ctx.

## 2. Supra — partial, host left the network at 197,706 tokens

Run finished turn 18, then `192.168.88.14` stopped answering ARP (gateway and internet fine). Numbers are from
that run; the transcript file was lost with the retry, the records below are the ones printed.

| depth (tok) | tg tok/s | draft acc |
|---:|---:|---:|
| 5,636 | 268.6 | 0.82 |
| 10,655 | 276.2 | 0.90 |
| 63,794 | 247.6 | 0.98 |
| 118,827 | 207.3 | 0.98 |
| 127,698 | 203.4 | 0.99 |
| 139,625 | 197.4 | 0.99 |
| 153,641 | 187.9 | 0.97 |
| 169,117 | 180.6 | 0.99 |
| 184,523 | 176.2 | 0.99 |
| 197,706 | 171.4 | 0.99 |

Full re-prefill (cache off): **5,237 tok/s at 50,067** (9.6 s), **4,238 tok/s at 118,826** (28.0 s).

## 3. Turbo — complete to 253,309 tokens

| depth (tok) | tg tok/s | incremental pp | draft acc |
|---:|---:|---:|---:|
| 4,966 | 135.2 | 1,648 | 0.80 |
| 9,832 | 127.8 | 3,226 | 0.94 |
| 16,902 | 136.1 | 3,674 | 0.90 |
| 29,662 | 127.3 | 3,733 | 0.95 |
| 35,268 | 124.1 | 2,922 | 0.97 |
| 48,734 | 113.7 | 2,976 | 0.96 |
| 62,361 | 106.7 | 2,628 | 0.99 |
| 70,719 | 102.1 | 2,277 | 0.99 |
| 84,982 | 94.2 | 2,189 | 0.97 |
| 96,452 | 90.5 | 2,007 | 0.98 |
| 103,868 | 85.1 | 1,784 | 0.99 |
| 114,625 | 82.1 | 1,690 | 0.96 |
| 122,713 | 81.0 | 1,578 | 0.99 |
| 134,184 | 76.0 | 1,542 | 0.96 |
| 145,863 | 73.6 | 1,463 | 0.98 |
| 158,562 | 70.7 | 1,394 | 0.99 |
| 171,302 | 67.3 | 1,315 | 0.99 |
| 181,753 | 64.2 | 1,186 | 0.99 |
| 195,443 | 62.5 | 1,183 | 0.99 |
| 211,590 | 59.5 | 1,126 | 0.99 |
| 224,790 | 57.3 | 1,049 | 1.00 |
| 242,345 | 54.5 | 1,016 | 0.99 |
| 253,309 | 52.2 | 916 | 1.00 |

Full re-prefill (cache off):

| depth | pp tok/s | wall s |
|---:|---:|---:|
| 48,733 | 3,768 | 13.0 |
| 114,624 | 2,677 | 42.9 |
| 181,752 | 2,050 | 88.8 |
| 253,308 | 1,642 | 154.5 |

## 4. Reading the two curves

* **Bandwidth, not topology, explains the gap.** 5070 Ti 896 GB/s vs 5060 Ti 448 GB/s = 2.0×; the measured
  decode ratio is 2.2× at 50k and 2.5× at 115k, so the x4 slot costs a further 10–25% at depth.
* **Prefill falls ~3.2× from 50k to 253k** on turbo (3,768 → 1,642); supra falls 5,237 → 4,238 between 50k and
  119k (−19%). Attention cost at depth, not the matmuls.
* **Draft acceptance is inflated by the session shape.** Late turns re-emit a near-identical file, so α → 0.99.
  Early, varied turns sit at 0.80–0.90. Any tg comparison against our engine's 0.85–0.88 must account for this:
  at n=2 and α=0.99 the decoder nearly doubles its tokens per step, at α=0.85 it gains ~40%.

## 5. Against our engine's committed numbers

| axis | ours | llama.cpp | note |
|---|---|---|---|
| prefill 4k (ep) | 4,849 | — | their nearest full-prefill point is 5,237 at 50k |
| prefill 16k | 4,589 | 4,238 at 119k | their curve decays slower per depth |
| decode 32k, MTP loop | 233.3 | ~260 (interp.) | α 0.88 vs ~0.95 |
| decode 197k | — | 171.4 | we have no loop number at depth |
| TTFT 258k | 111 s | ~72 s (extrapolated) | deep prefill is our widest gap |

The old `0.77 / 0.69 / 0.80` ratios in `20261129_plan-to-beat-llamacpp.md` came from a different seat (NVFP4-Fast)
and had no depth axis. These do.

## 6. Caveats

* Supra is incomplete (197k) and its host is off the network; the 200k–262k band must be re-run when it returns.
* Tool results are synthetic (real files, generated shell/test output). Token counts and depth are exact; content
  realism is approximate.
* Turbo's seat was booting from a config whose GGUF path existed only on supra; the 25.4 GB Q8mix +
  drafter + mmproj were copied to `/mnt/nvme/llm/huggingface/hub/models--LibertAIDAI--…/snapshots/5d65e041…`
  before the run. `turbo/Qwen3.6-35B-A3B-vision` now boots.

Raw records: `20261129_llamacpp-turbo-turns.jsonl` (23 turns + 4 probes, this directory). Supra's run file
was overwritten by the retry; its surviving records are the table in section 2. Driver: `/tmp/agentic_ctx_bench.py`.
