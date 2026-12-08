# The eight depth bars — 258048, both hosts

Plan task T0a/T0b of P-20261207-04 §2. One row per engine × spec × host at 258048 context.
**Status: PARTIAL.** The two llama rows exist on supra; both oblinfer rows are missing, and turbo has
no rows yet. Nothing in the plan's §2 table may be quoted as measured until the row exists here.

## Measured (supra)

Driver: `bash tools/nemotron_h/parity.sh <engine> light 258048 <0|1>` on supra, one row at a time,
with `curl -s http://localhost:8935/unload` and a total-VRAM-below-2.5 GB wait before each row.
Reports: `tools/nemotron_h/reports/llama-light-258048-spec{0,1}.json` (on the supra tree).

| host | engine | spec | prefill tok/s | TTFT s | decode tok/s | acceptance | peak VRAM |
|---|---|---|---|---|---|---|---|
| supra | llama.cpp | 0 | 6138.58 | 42.03 | **146.92** | — | 21.46 GB |
| supra | llama.cpp | 1 | 5040.37 | 51.19 | **212.50** | 0.9583 (23/24) | 25.99 GB |
| supra | oblinfer | 0 | — | — | — | — | — |
| supra | oblinfer | 1 | — | — | — | — | — |
| turbo | llama.cpp | 0 | — | — | — | — | — |
| turbo | llama.cpp | 1 | — | — | — | — | — |
| turbo | oblinfer | 0 | — | — | — | — | — |
| turbo | oblinfer | 1 | — | — | — | — | — |

Both llama rows: `prompt_tokens` 258016, `prompt_comparable: true`, 32 predicted tokens.

## What the two rows already change

1. **The plan's "llama is 48 tok/s at depth" is the 524288 row, not 258048.** At 258048 llama holds
   146.9 spec0 / 212.5 spec1. A "2x llama" bar at this depth is **>= 294 tok/s spec0** and
   **>= 425 tok/s spec1**, not 96. Our split-K decode measured 67.6 tok/s at 32768 (B1), so the gap
   is ~2x at spec0 and it is not closed by kernel polish: it needs B3 (MMA attention) and B7 (EP).
2. **Spec is a large win for llama at depth** (146.9 -> 212.5, +45 %, acceptance 0.958) while our own
   spec measured **-12 %** at shallow depth. Any spec verdict we carry from the shallow rows does not
   transfer: llama's draft is accepted 23 times out of 24 here, and depth is where speculation pays
   (its verify pass is amortised over the KV read).
3. **Peak VRAM is the constraint that decides the serving profile**: 21.5 GB spec0 / 26.0 GB spec1 on
   a 32 GB pair. Spec1 at depth costs 4.5 GB of extra KV/draft residency, which is exactly the margin
   the pair does not have with our own FP8/NVFP4 layout.

## Why the oblinfer rows are missing (this is the finding)

T0a's driver was killed at its 90 min ceiling while the **oblinfer spec0 row was still in prefill**,
with no report file written. The process had been up 85+ min with both cards resident (10.9 + 14.2 GB).
Mechanism, measured at shallow depth: `oblinfer` prefill at 1024 tokens reads **162.4 tok/s**
(TTFT 6.1 s, `reports/oblinfer-light-1024-spec0.json`) against llama's 6139 — a ~38x gap at the
smallest prompt — and `prefill_attn` is the naive per-(row, head) barrier loop, so its cost is
quadratic in context on top of that. A linear 258048 prefill would already be ~27 min at 162 tok/s.

Consequence for ordering, not for the numbers: **B2/B3 (tiled, then MMA attention) are prerequisites
for the oblinfer depth bars, not follow-ups to them.** A depth row can be produced with a smaller
prompt to unblock decode-only evidence, but it must be labelled, and it does not satisfy the bar.

## Turbo state (T0b), incomplete

- Tree: `/home/tisaak/work/ob-nh` on turbo, `build-nh` configured
  (`OBLINFER_ARCH_PACK=nemotron_h`, `CMAKE_CUDA_ARCHITECTURES=120a`, tests ON); `oblinfer` and
  `oblinfer-bench` built 100 % on 2026-12-08. nvcc is `/usr/local/cuda/bin/nvcc` (not on PATH;
  CUDA 13.5 vs supra's 13.3).
- Data: HF snapshot tree copied to `/TANK/nh-data/hf` (22.76 GB).
- **Two gaps before a turbo row can run:** (a) the GGUF entries under `/TANK/nh-data/gguf` are
  **broken symlinks** — `rsync -a` does not follow the `snapshots/main/*.gguf` links, so re-copy with
  `-L` (~19.7 GB); (b) turbo's llama-server copy needs **`libnccl.so.2`**
  (`/lib/x86_64-linux-gnu/libnccl.so.2 -> libnccl.so.2.32.3`, 344 MB on supra) or a llama.cpp build
  without NCCL — turbo has none installed.
- Turbo inventory to record with the rows: `nvidia-smi --query-gpu=name,pcie.link.gen.max,
  pcie.link.width.max` plus the trained `pcie.link.gen.current` **under load** (idle reads Gen1 x4).

## Reproduce

```
# supra, one row at a time, cards free first
curl -s http://localhost:8935/unload
bash tools/nemotron_h/parity.sh llama light 258048 0
bash tools/nemotron_h/parity.sh llama light 258048 1
bash tools/nemotron_h/parity.sh oblinfer light 258048 0   # blocked on B2/B3, see above
```

Fabric for the same two hosts: `tools/nemotron_h/reports/20261207_fabric_probe.md`.
