# arch/qwen4 — Qwen4-35B-A3B (RadixArk NVFP4)

First target: `RadixArk/Qwen4-35B-A3B-NVFP4` (D-20261205-01), 124,267 tensors / 46.86 GB. A qwen35moe
derivative for the 2×16 GB pair: same text trunk shape (hidden 2048, 40 layers, 16Q/2KV×256, GDN
16×128/32×128, 256 experts top-8 + 512 shared, vocab 248320), plus four things qwen35moe does not have:

- **QSA**: block-sparse attention on the full-attention layers (indexer 4×128 Q / 1 KV, compress 4,
  budget 2048, 512-row selection blocks).
- **GR (hyper-connections)**: 4 gated residual streams, lowrank 256, around every attention and MoE
  sublayer. Replaces the per-layer input/post_attention norms — the checkpoint carries neither, and no
  final text norm either.
- **PLE**: a 10M-base hashed n-gram table (ngram 3, 128 shards) in FP8 under `layers.1`, feeding layer 2
  (`ple_layer_ids: [2]`). Host-resident on turbo / NVMe-mmap on supra, never VRAM (D-20261205-01).
- **Output gate**: `output_gate_type: sigmoid`; no standalone tensor, so the gate rides q_proj's second
  Q_DIM half (derived — confirm against the checkpoint rows at load).

## Implemented

- `model/model_data.h` — constants + layer tables (30 linear / 10 full, `l % 4 == 3`), compiled on every
  build via `qwen4_data_check`. Verified against the live checkpoint config on turbo 2026-12-07.
- `model/tensor_names.{h,cpp}` — the classifier for the published export: trunk, GR (three mixers), QSA
  indexer, PLE (shard-indexed), MTP (packed experts, no artifact suffix), vision catch-all. Names the
  checkpoint does not publish (per-layer norms, final norm, dense MLP) are rejected, not guessed. One
  exporter, so no dialect detection (unlike qwen35moe). `test_qwen4_names` checks the synthetic set and,
  given a real name file, classifies every line — that is how this scaffold was verified against the
  live index (0 of 124,267 names unknown).
- `kernels/qsa/`, `kernels/gr/` — QSA decode (indexer, block scores, radix selection, sparse gated
  attend) and GR (build_hc_mix/combine) with FP64 oracles; `kernels_qwen4_{qsa,gr}` green on sm_120.
- `kernels/ple/` + `model/ple_store.{h,cpp}` — the PLE host path: FP8 dequant, fused device hash+gather,
  gated value / dilated conv mixer, conv-state fold, and the mmap row store; `kernels_qwen4_ple` +
  `model_qwen4_ple_store` green.
- `model/placement.{h,cpp}` — the arena planner (dense slots, expert blocks, EP/TP/LP modes, bandwidth
  expert split) with the PLE table validated as a host block; `model_qwen4_placement` green.
- `model/{capacity,collective,uploader}.{h,cpp,cu}` — the loading layer, ported from qwen35moe: the
  cache ladder, the zero-copy two-card exchange ring, and the streaming uploader that fills the arenas
  and opens the host PleStore (the arena keeps the SafetensorsModel alive for the store's mmaps).
  `model_qwen4_upload` green on turbo against the real checkpoint: 123,802 placed tensors, 25.49 GB to
  the arenas, 20.48 GB host PLE, byte-comparisons dense + NVFP4 + packed MTP, gather == read_shard.
  The fit clamp binds on turbo's equal cards (71/185 experts, span 0 holds the dense areas) — PR-5e
  tunes the profile toward the bandwidth halves.

## Not yet

The decoder step wiring (GR/QSA/PLE injection per layer), MTP, and the serving gates
(`model_qwen4_{load,spec_depth}` on the generator, PPL/KL). See
`todo/20261205_qwen4-pack.md` (T-20261205-01) and `plans/20261207_qwen4-slice5-engine.md`.