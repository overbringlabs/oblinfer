---
id: H-20261203-01
date: 2026-12-03
status: active
areas: [qwen38, serving, gpu]
question: What must a cold agent know to own the qwen38 architecture line?
---

# qwen38 architecture handover

Read this + IN_FLIGHT.md + PROGRESS.md head + plans/20261203_beat-llamacpp_lever-portfolio.md and the
line is yours. Living status lives in the ledgers, never in this doc's dates. Repo: the checkout these
ledgers sit in (an "Ingine"-named alias was removed mid-session 2026-12-03 — prefer relative paths).

## 1. What qwen38 is

The pack for the **Qwen3.8-27B / Qwen3.6-27B dense-hybrid class** (native/src/arch/qwen38/).
model_data.h:136 states it outright: **`Shape27` IS both — `// Qwen3.8-27B = Qwen3.6-27B`** — same
architecture, so the answer to "does this support Qwen3.6-27B" is YES *by construction* for the
ARCHITECTURE; the practical condition is a checkpoint in the engine's consumption format (NVFP4/MXFP8
**safetensors** — the engine does not read GGUF; the Qwen3.6-27B artifacts currently on supra are
llama.cpp GGUFs, so serving 3.6-27B here needs its HF export, or just use the identical 3.8 checkpoints).
Shape registry: Shape27 default; Shape9 = Qwen3.5-9B; Shape4 = Qwen3.5-4B (tied embeddings); select via
CMake `INGINE_QWEN38_SHAPE` / `QWEN38_SHAPE` env. **Qwen3.6-35B-A3B is a DIFFERENT pack** (qwen35moe,
arch Qwen3_5MoeForConditionalGeneration) — never cross them. Exact dims: read model_data.h, not this doc.

Model shape facts that leak everywhere if you don't know them: 64 layers = 48 GDN linear-attention
(48 value / 16 key heads, head_dim 128, group 3) + 16 full-attention (GQA), 3:1 interleaved
(`layer % 4 != 3` == linear); dense MLP; the MTP block is the drafter and has NO GDN tensors
(attention+MLP only — verified; the old plan's contrary note was corrected mid-implementation);
vocab 248320 SPLIT across cards (per-half argmax + two-host-float merge); ctx: 131072 verified fits
(11251+11251 MiB arenas), **262144 OOMs** — the KV math differs from inkling, do not copy its manifest.

Hardware: supra 2x RTX 5070 Ti 16 GB, PCIe x8/x8, NO P2P — every cross-card sum is GPU->host->host->GPU
(the whole architecture's sync design follows from this). Host RAM 16 GB (C-20261128-01). NEVER
single-GPU (weights exceed one card).

## 2. Boot + source map (file:role)

`upload_text_model(snapshot, &arena, &err)` -> `Decoder::init(arena, max_pos, &err)` ->
`MtpDrafter::init(dec, max_pos, &err)` (spec). Tests/bench do exactly this.

| file | role |
|---|---|
| model/placement.{h,cpp} | split-axis algebra: axis_of() -> Input (column/row-split, round-summed), Output (row half), **OutputHead** (plane-run head-block gather — GDN split), Replicated; plan_placement + derived_tensor_sizes; `gdn_split_enabled()` is THE shared flag read (uploader + decoder agree via it) |
| model/uploader.cpp | arena plan execution; OutputHead = 3 row-runs (q:k:v = 1:1:3 of the front dim) gathered contiguous per card; BF16->FP32 small-tensor conversion (f32_on) |
| model/decoder.{h,cu} | step() eager, step_batch() verify rows (1..8), prefill()/step_chunk() ingest, round()/collective exchange, GDN card math (gdn_qkv_card/gdn_body_card), checkpoint/restore (gdn + row-snap rings), batch scratch, gdn_* size helpers (half-4) |
| model/chunk.cu | wide-chunk prefill: tile GEMM stages (Ffma/MmaF16 classes), chunk GDN scan, flash attention stage |
| model/mtp.{h,cu} | DSpark drafter: draft_chain, snapshot_rows/restore_rows, fill_cache_batch — attention-only |
| model/decode_graph.{h,cu} | per-card CUDA-graph step capture (QWEN38_GRAPH), pair-ordered rounds baked |
| kernels/batch/ | batch_gemv (bitwise-equal to scalar per its gate), batch_gdn (staged scan — WITHIN-fp32-rounding to single-row, NOT bitwise; house contract), batch_attn (n=1 slice bit-equal to n>1 — the unification premise) |
| kernels/gdn/ | shared single-row GDN kernels (<24,8> card instantiations included); CPU oracles guarded for v_heads==24 |
| model/collective.{h,cu} + test_kernels_collective | the exchange ring: slot pairing, post_sum protocol |

## 3. Invariants (break these and everything drifts)

1. **Pair-ordered rounds** (lesson L-20261128-02): both cards' consecutive calls per logical round,
   device 0 first; exchange slots key on the pair index (decoder.cu ~:494). ANY new round obeys it.
2. **GDN card layout** under QWEN38_GDN_SPLIT=1: planes are [q_h 1024 | k_h 1024 | v_h 3072 | z 3072];
   card d owns value heads [24d,24d+24), key heads [8d,8d+8) — group 3 preserved; out_proj keeps its
   Input column split (column half == the card's v-head block) with **span_begin zeroed at BUILD time**.
3. **GdnNorm weight is [128] shared by all heads** — REPLICATED; a split of it was a real bug (fixed
   2d05eab; lesson L-20261202-04). Placement asserts every flag-path axis — keep that test green.
4. **Batch kernels are bitwise where proven, and NOT bitwise between scan families**: scalar==batch gemv;
   staged scan == single-row scan only within fp32 rounding (test_qwen38_batch_gdn header). The spec==plain
   ids gate is therefore luck-bounded at near-ties (defectclose's lesson; the 0.003/0.037 razor slots).
5. **Buffer sizes vs strides**: half-3 kept buffers full-size and walked them card-strided; half-4 shrank
   the buffers via the gdn_* helpers (decoder.h) — any NEW allocation in a GDN class must use those.
6. Graphs capture per-card step sequences; a capture refused degrades to eager permanently — both cards
   must produce identical round sequences (the flag respects this: rounds drop symmetrically).

## 4. Flag table (env; all default-off unless noted)

QWEN38_SNAPSHOT (model dir; built-in fallback path in tests) · QWEN38_SHAPE · QWEN38_GDN_SPLIT (the
ship-bar = D-20261203-02, opt-in) · QWEN38_GRAPH · QWEN38_MMA_OFF · QWEN38_CHUNK_MODE/TIME/FORCE/FLASH/
FLASH_MMA · QWEN38_PREFILL_CHUNK · QWEN38_MTP_* (GEN/CHAIN/IDS/SAMEPASS/NORESTORE/FP8) · QWEN38_SPEC_MARGINS ·
QWEN38_CHUNK_DUMP · QWEN38_STEP_TRACE · QWEN38_NOCOLL (debug fault-isolation, WRONG math) · QWEN38_CTK/CTV ·
QWEN38_SPLITS · QWEN38_VERIFY_SHAPES · QWEN38_UNIFY_DUMP · QWEN38_CORPUS_FILE/TURNS · QWEN38_FAKE_DEPTH ·
INGINE_* (shared: HOP_* for inkling, not here).

## 5. Gates (the wave discipline; order fixed)

1. `model_qwen38_placement` (2 s, no GPU — every wave, lesson L-20261202-04)
2. `kernels_qwen38_gdn_split` parity (44 bitwise checks) + gdn siblings
3. b-load: ids `2739 1822 363 313 198 262 737 307 514 198 262 8611 53029 2031 77 8`, determinism, plane
   provenance (flag-aware head_plane_case); prints `memfree` per span now
4. spec_depth pair vs banked streamhash anchors — **re-anchored twice on 2026-12-04**, first for the
   `QWEN38_GDN_SPLIT` default flip (D-20261204-03) and then for the `QWEN38_CHUNK_MODE=FAST` default
   flip (D-20261204-06). Current anchors at **shipped defaults** (split ON, FAST):
   k2 `e91d700c090ad803` (unchanged — F16 and FAST are bitwise-identical at 2k),
   mid greedy `d8353bf9b4341940` (F16 arm: `bfc61d62dfe3f38c`; the pre-2026-12-04 `af5b3b64f791e945`
   was already stale), ses-117k greedy `4504c839c6d008c2` (F16 arm: `1b950e93a46cbbf2`).
   **tail (`ids-tail56.bin`) has not been re-run under FAST** — its banked `eec29f86c214d266` is the
   F16/split-on value and needs one run before it can be trusted as a FAST anchor.
   At gen=64 all four windows give spec == greedy, `first diverge: -1`, ALL PASS in both modes. At
   **gen=512** the F16 arm FAILS (spec diverges from its own greedy at index 209) while FAST passes —
   so long-generation rows must state their gen length, and `QWEN38_CHUNK_MODE` must be stated too.
   Greedy ids are bitwise-identical across GDN-split configs at every window; the split-OFF *spec* arm
   at ses diverges (`5101adfe7ff3259`, `first diverge: 5`), which is the failure the split flip
   removed. Margins via `QWEN38_SPEC_MARGINS` (FAST @117k min 0.1038, F16 min 0.3917 — both inside
   the D-20261203-01 tie envelope).
5. bench tg @117k + rounds/token (**352 default-off / 256 split-on**, i.e. `kRoundsPerToken` /
   `kRoundsPerTokenSplit`; the "384 / 288" in older rows predates the Wave-1 QGate head split)
Supra mechanics: /tmp/gpu-run.sh per-run lock, timeout-wrapped, artifacts to DISK (supra /tmp is tmpfs —
C-20261203-01), kill only own pids, NEVER pkill/pgrep -f patterns that self-match the ssh session.

## 6. Serving port: DONE except one bug

`model/generator.cpp` implements ingine::model::Generator (greedy v1 ONLY — temp/top_k/top_p else
invalid_argument; the sampler is an open ticket). make_generator gated on INGINE_ARCH_PACK=qwen38.
Boots, renders (text layer now speaks Qwen3 BPE: cl100k splitter + NFC, goldens 15/15 — ec64ef8),
131k window, 200-OK replies. **OPEN BUG**: every turn ends `generated=1 finish=stop`, content empty.
Suspects (ordered): (a) generation_config.json-injected defaults (temp 1/top_p .95/top_k 20) vs
explicit-body interplay + `eos_tok_id=248044` mismatch vs the 248046-family im_end (check
generation_config.json content, text/chat.cpp plain stop set (:348-354) vs qwen38 ids, and serve's
finish=stop decision path); (b) template rendering mismatch (ChatFormat::load has plain-mode branch —
verify rendered ids against a reference render BEFORE blaming the model); (c) only then engine-side.
The raw-ids harness lines (b-load/spec) remain valid — this is serving glue, not engine math.

## 7. Measurement anchors (honest, current)

llama.cpp bar (measured, inkling-style methodology): qwen38 tg @117k real session **49.90**; engine
**55.61 default / 61.40 GDN-split (+11.4% / +23%)**. pp @117k bar **1760** (physics: needs 63.1
TF/s/card = best tile with ZERO overhead — NOT lever-reachable; current 398 default, stage profile
located the headroom: mlp+attn ~80% of budget at ~20% of tile rate; A-resident tile rewrite = funded
project, ceiling ~700-900). Rounds/token 384 -> 288 under the split; exchange round cost flat ~22 us
=> round COUNT is the currency (qgate split next same-class lever). Artifacts: /home/tisaak/qwen38-par
(default+flagged logs), /home/tisaak/inkling-bar (bar harness). Trees: ob-38 = qwen38 home;
**build-q38srv** = the PACK=qwen38 serving configure (pin `-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`
in non-login shells); ob-38's default `build/` is inkling-provenanced — check CMAKE_HOME_DIRECTORY
before trusting ANY tree's binaries (L-20261203-03).

## 8. Next queue (owned by the ledgers, listed for orientation)

serving-stop bug (Section 6) -> sampler ticket (temp>0, vocab-split aware) -> GEMV n=1 geometry probe
(+8-14% tg) -> qgate round split (next same-class lever) -> A-resident tile bench experiment (funded
pp project) -> flip decision revisit only per D-20261203-02's reopen triggers.
