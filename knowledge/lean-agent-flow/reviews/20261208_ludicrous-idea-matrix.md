---
id: R-20261208-02
date: 2026-12-08
status: standing
areas: [serving, gpu, qwen4, qwen35moe, qwen38, inkling, nemotron_h, lfm3, process]
source: Isaak 2026-12-08 — "study the engines under ~/github (llama.cpp, qengine, qwengine, qwen4_fast,
  ingine, mini) and online basalt and strata, inventory ideas for LUDICROUS speed, then a matrix of
  ideas x implemented/degree/applicable/investigated per architecture." Read-only: no code, no builds,
  no GPU. Per-pack statuses are grep-verified on the live tree (2026-12-08, HEAD 8c9caa7 + parked
  working-tree dirt) or cited to the review that measured them.
question: For each oblinfer architecture, which speed ideas exist, which are landed and to what degree,
  which are applicable but unbuilt, and which have never even been looked at?
---

# LUDICROUS idea x architecture matrix

Companion to **R-20261208-01** (repo coverage, 16 levers x 6 packs) and the five per-engine reviews.
That matrix answered "do we have the repos"; this one answers "per architecture, what is the state of
each idea, including the ones nobody has looked at". Nothing here is a new measurement.

## 0. How to read a cell

| code | meaning |
|---|---|
| **✅** | landed, default-on, gated (ids anchor + determinism or quality battery) |
| **🟩** | landed but flag-gated, profile-selected, or off by default |
| **🟨** | partial: some layers/kernels/arms, or one of two required modes |
| **🟦** | designed and folded into a plan/PR row; not built |
| **🟥** | measured and rejected (reason in the notes column) |
| **⬜** | open, applicable, not built |
| **➖** | not applicable to this architecture's shape (reason in notes) |
| suffix **i** | an in-tree analysis or measurement exists for this lever on this pack |
| suffix **·** | never investigated — the blind spots |

A cell is deliberately one glyph: the degree is what matters, the evidence is in the notes column and in
the cited review. `⬜i` = analysed, fundable queue. `⬜·` = nobody has even priced it.

## 1. Where each pack stands today (context for the matrix)

| pack | shape | measured now | bar (llama.cpp, same host) | the one sentence |
|---|---|---|---|---|
| **inkling** | 3B-ish active MoE, DSpark drafter, EP+kv-split shipped | 3305.9 pp / 117.4 tg @251,578 real corpus; 53% of pair bandwidth peak | 1038 pp / 17.75 tg @41k | the mature pack; decode is at 53% of its own physics ceiling, prefill is the open tail |
| **qwen35moe** | Qwen3.6-35B-A3B, MTP drafter | 4146 pp / 157.7 tg plain, 214.5 spec @258k (supra) | 4645 pp / 207 tg (inflated) @258k | beats llama at depth on both metrics; TP profile on supra, turbo profile still contested (EP vs layer mode) |
| **qwen38** | dense 27B-class, MTP, TP | ~51.7 tg greedy @117k (GDN split on), 262k OOM by ~229 MiB | 779 pp bar; Phase-5 prefill parity open | decode levers are landed; prefill parity and the 262k fit are the open items |
| **qwen4** | 35B-A3B NVFP4 + QSA/GR/PLE, EP hop | 59.5 → 64.8 tg (MXFP6), jmeans head 1.94x exact B=1; **no prefill path** | 131-206 tg on supra WITH SpecLoop | decode-only engine today: every pp claim is blocked on a prefill that does not exist |
| **nemotron_h** | hybrid Mamba + MoE, MTP/DFlash | 93.2/82.5/56.0/38.9 tg at 256/1k/4k/8k → ~2 tok/s extrapolated at 258k | 48 tg @258k | one structural defect (naive attention) owns both walls; 850 launches/token owns the shallow one |
| **lfm3** | 1.7B dense GGUF | 92/80 tg, 9226-9538 pp | 155/224 tg, ~52 TF/s | speed thesis failed at this size class; kept as GGUF-consumer groundwork, serve parked |

## 2. The matrix

Groups A-I. Sources: `q4f` = chenwainuo/qwen4_fast, `qe` = QEngine + qwengine, `sep` = seppia,
`bk` = basinkv, `maya` = Project Maya, `ik` = inkling (in-tree prior art), `ll` = llama.cpp,
`bs` = basalt, `st` = strata (online, §4). Per-arch cells as in §0.

### A. Decode execution structure

| # | idea | src | buys | inkling | qwen35moe | qwen38 | qwen4 | nemotron | lfm3 | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | **PDL chain** (weights fetched before the dependency wait; `griddepcontrol`) | qe/ik/q4f | tg: attacks the serial small-kernel chain the graph cannot | ✅ | 🟦 | 🟦 | 🟩 | 🟦 | ✅ | inkling `common/pdl.cuh` 28 uses, gemv 13.7→11.8 us; qwen4 steps 1+3 LANDED (`0a4d913`, `QWEN4_PDL`, bit-exact); qwen35moe/qwen38/nemotron = plan step 6/7/8, zero hits today (P-20261208-01) |
| A2 | **Full-step CUDA graph + position patching** | q4f/qe | removes CPU launch cost only | ✅ | 🟩 | 🟩 | 🟩 | ⬜i | ⬜i | qwen4 measured **~5% only** (eager 17.37 → replay 16.52 ms/tok): GPU-execution-bound, so the graph is kept as regression machinery, not the lever; nemotron at 850 launches/token is the pack a graph would help most and has none (0 hits) |
| A3 | **Device-side argmax / GPU sampling** (no host scan of the logits) | qe | tg: kills a D2H + host loop per token | ✅ | ✅ | ✅ | ✅ | ⬜i | ⬜i | nemotron does a 993 KB logits D2H + full sync per token (`plans/20261207_nemotron_h-ludicrous-b-c.md` §1) — the cheapest single win in that pack; qwen4's device argmax was +5.0 tok/s (51.0→56.0) |
| A4 | **Event-driven cross-card hop** (async memcpy ordered by per-slot events, no host stall) | ik | tg on every EP/span pack | ✅ | ✅ | ✅ | ✅ | 🟨 | ➖ | qwen4 +3.5 tok/s (56.0→59.5), race-free 10x150 steps; qwen35moe's PR-2' closed NO-OP (wire already bf16-vector, the wait is imbalance); lfm3 fits one card |
| A5 | **Hop return sub-batching / compact return** | ik | pp on the hop pack | ✅ | ⬜· | ⬜· | ⬜· | ⬜· | ➖ | inkling: default 8, +5.8% pp @250k (2572→2722→3336 with KV 4/8); never tried on the other hop packs |
| A6 | **PDL pre-wait weight prefetch across the hop** | q4f | tg: hides PCIe behind compute | 🟨 | ⬜· | ⬜· | 🟩 | ⬜· | ➖ | folded into A1 for qwen4; no pack has measured a hop-overlapped prefetch schedule |

### B. Per-token weight bytes

| # | idea | src | buys | inkling | qwen35moe | qwen38 | qwen4 | nemotron | lfm3 | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 | **Per-plane precision tiers** (FP8 dense / MXFP6 GDN+QSA / MXFP8 shared / NVFP4 MoE) | q4f C1 | tg: the 61.7%-of-GPU-time gemv wall | ✅ | ✅ | 🟩 | 🟩 | 🟨 | 🟩 | qwen4 MXFP6 59.6→64.8 with top-1 96.9%; MXFP8 shared = quality-safe but **tg-neutral** (latency-bound plane) → do not quantize small always-on planes; qwen38 EMBED_FP8 FAILED quality (PPL +3.66%) and stays opt-in |
| B2 | **6-bit packing of the MXFP6 codes** (2x → 2.67x vs BF16) | q4f | tg on the block that already won 9% | ⬜· | ⬜· | ⬜· | ⬜i | ⬜· | ⬜· | qwen4-mtp names it "biggest remaining win I own"; nobody else has priced a 6-bit weight layout |
| B3 | **jmeans exact-argmax head** (Cauchy-Schwarz prune, ~22 exact survivors) | q4f C2 | tg at B=1: a 0.6-1.0 GB/token read becomes exact at ~0.4x bytes | 🟦 | 🟦 | ➖i | ✅ | ➖i | ➖ | qwen4 LANDED: 1.94x B=1 (628 vs 1219 us), 3.0x B=8, head now in shared `kernels/lmhead/`; qwen35moe (V=151,936 bf16 = 0.62 GB/token) wiring waits on its decoder release; inkling V=201,024 needs the 2304 hidden layout + an exact-order ruling; qwen38/nemotron heads are already `nvfp4_gemv` |
| B4 | **Vocab-split head / head split across cards** | in-tree | capacity + tg | 🟦 | 🟨 | ➖ | ➖ | ➖ | ➖ | inkling PR-6 on owner HOLD (~1.5-2% against a rebased round); qwen35moe's head is replicated per card |
| B5 | **Quantized / de-replicated embedding** | in-tree | capacity: frees ~0.5-0.6 GiB/card | ✅ | ✅ | 🟩 | ✅ | ⬜· | ➖ | qwen35moe vocab-split embed −485 MiB/card verified at 262k; qwen38 vocab-parallel embed landed (step 1 of the 262k fit) |
| B6 | **MoE decode layout** (order-key deterministic top-8, unique-expert dedup, interleaved w13, L2 no-alloc, fused expert GEMVs) | qe | tg: 1.08 ms/token class on qwen35moe | ✅ | ✅ | ➖ | ✅ | 🟨 | ➖ | qwen4 links qwen35moe's fused experts as-is; nemotron still runs per-expert `gate/down` kernels and a host-loop prefill |
| B7 | **FP16-TC MoE dequant+mma instead of BF16 accumulate** | q4f C1 | accuracy **and** −297 us MoE (their 5090) | ⬜i | 🟨 | ➖ | 🟦 | ⬜· | ➖ | qwen35moe prefill tile already has mma-f16; inkling `moe.cu` is bf16 mma; never priced on either of our cards |
| B8 | **Shared-expert: keep it wide, it is latency-bound** (negative result) | q4f C1 | capacity 126 MB, **0 tg** | ➖ | ➖ | ➖ | ✅i | ➖ | ➖ | measured on qwen4: MXFP8 shared_expert halved bytes, tg 64.6 vs 64.8 → banked as a do-not-repeat |

### C. Attention

| # | idea | src | buys | inkling | qwen35moe | qwen38 | qwen4 | nemotron | lfm3 | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 | **Flash decoding: position splits + LSE combine (split-KV)** | ll/qe | tg at depth: the only way to spend both cards' bandwidth | ✅ | ✅ | ✅ | ⬜i | ✅ | 🟨 | nemotron B1 landed: 14.0 → 67.6 tok/s @32768; qwen38 found `splits=70` slower at every depth (the 1.47x was an n=4 verify number) — do not re-tune splits without re-measuring; qwen4 has **zero** split-K (C4 plans 64-split FlashDecoding) |
| C2 | **Tensor-core (MMA) attention for decode/verify** | ll/qe | tg+pp: 4x the FLOPs per byte moved | ✅ | ✅ | ✅ | ⬜i | ⬜i | 🟥i | qwen35moe/qwen38 `attn_mma.cuh`, verify MMA default ON; nemotron B3 is the depth prerequisite and has 0 `mma.sync`; lfm3's fp16 TC flash attention (attn 7.8 → ~2 ms) is **blocked on an ids-gate ruling**, not on engineering |
| C3 | **Tiled prefill attention** (K/V staging, GQA sharing, query tiling) | ll | pp: prefill attention is quadratic in the naive form | ✅ | ✅ | ✅ | ⬜i | ⬜i | 🟨 | nemotron prefill attention = 20.0 ms/layer at n=1000 against a 4.6 ms traffic floor, needs 2000x less traffic when tiled (B2); qwen4 has no prefill attention at all |
| C4 | **KV banding by bandwidth** (disjoint position ranges per card, straddle column mirrored) | in-tree | tg at 256k: both cards stream their own cache | ✅ | ✅ | 🟦 | 🟦 | 🟨 | ➖ | qwen35moe `kv_bands.h`: 2.72 GB q8_0 read per token at 262k would otherwise serialize on card 0 while card 1 idles; the mirror of the straddle column is the invention worth copying to qwen4/qwen38 |
| C5 | **KV codec** (trellis SealKV / FP8 / q8_0; scalar 4-bit forbidden) | sep/bk | capacity + depth slope | 🟨 | ✅ | ✅ | ⬜i | ✅ | ➖ | inkling seal4 in progress (S3a-S3b landed, flag-gated, raw-ring ruling); qwen35moe/qwen38 main KV stay q8_0 (D-20261207-06/-10); qwen4 bands planned (q8_0/q4_0) |
| C6 | **Sparse / retrieval attention** (QSA indexer, top-512 cells, select early-out) | q4f C4 | tg at depth for QSA layers | 🟨 | ➖ | ➖ | ✅ | ➖ | ➖ | qwen4 QSA chain landed; TC scorer + head-major KV + early-out are the planned increments; inkling's DSpark/KS is the analogous depth lever |
| C7 | **Head-major KV layout** (`[2][pos][dim]`) | q4f C4 | 1.54-1.6x on split-KV kernels (their measure) | ⬜· | ⬜· | ⬜· | 🟦 | ⬜· | ⬜· | must land before the qwen4 cache manager hardens (PR-5c-ii) — a layout change, not a kernel |

### D. Prefill

| # | idea | src | buys | inkling | qwen35moe | qwen38 | qwen4 | nemotron | lfm3 | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | **Batched prefill GEMM with MMA tiles (grouped QMMA)** | ll/qe | pp: this is the whole pp bar | ✅ | ✅ | ✅ | ⬜i | 🟨 | 🟨 | qwen35moe pp @105k 5,717 / @258k 4,146; lfm3 reached GEMM parity (~50 TF/s) with `kPrefillM=512`; qwen4 has **no prefill GEMM** — pp is currently one token at a time |
| D2 | **Chunked prefill + double-buffered pipeline (CP=2)** | ll/maya | pp: overlap compute and the next chunk's loads | ✅ | 🟨 | 🟨 | ⬜i | 🟨 | ✅ | qwen35moe P5a traps on 4-byte-aligned e4m3 (`cp_async8` needs 8) — a parked dirty handback that still kills chunked prefill; nemotron's chunked==step gate fixed (G0) but no pipeline |
| D3 | **FP8 / NVFP4 MMA in prefill** | qe/ik | pp + accuracy at equal bytes | ✅ | ✅ | 🟨 | ✅ | ⬜· | 🟨 | inkling FP8 dense + NVFP4 MoE default ON (KL 0.032); qwen35moe FP8MMA+FP4 default ON (D-20261204-02, awaiting its written tolerance); lfm3 int8 `q8_gemm_mma` |
| D4 | **Long-prompt span overlap across cards** | in-tree | pp at depth on the hop | ✅ | 🟨 | ⬜i | ⬜· | 🟦 | ➖ | nemotron B6 is the clean statement (overlap the spans, no per-layer round); qwen35moe measured the wire wait as imbalance, not bytes |
| D5 | **Prefill KV store: mirror + bulk pack** | ik | pp: removes a per-row scatter | 🟨 | ⬜· | ⬜· | ⬜· | ⬜· | ⬜· | inkling S3b-b2 landed a mirror store + scratch-source bulk pack; nothing equivalent elsewhere |

### E. Speculation

| # | idea | src | buys | inkling | qwen35moe | qwen38 | qwen4 | nemotron | lfm3 | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | **MTP block drafter + verify** | qe/in-tree | tg at agentic text: 1.4x class | ✅ | ✅ | ✅ | 🟥i | 🟨 | ➖ | qwen4's drafter FAILS its own gate (10/16, floor 12) — verify is blocked on fixing the drafter, not on batching; nemotron spec is −12% until verify is batched |
| E2 | **Batched target verify** (amortize the weight scan over N tokens) | q4f C7 | tg: the only lever that beats the B=1 byte read | ✅ | ✅ | ✅ | 🟩 | 🟨 | ➖ | qwen4 `step_batch` landed + gate green (ids bit-for-bit n=1..8) but increment 2 (batching the per-layer GEMVs = the 61.7% wall) is unbuilt → the measured win so far is ~0 |
| E3 | **n-gram / 4-gram lookup + adaptive width + conf-driven width promotion** | q4f/ik | tg on prose: drafting with no model at all | ✅ | ⬜· | ⬜· | ⬜i | ⬜· | ➖ | only inkling has it (`shortlist.h`, `markov.cu`, `OBLINFER_LOOKUP`); qwen4's wide-verify hybrid is post-PR-5d |
| E4 | **DFlash2 drafter** | q4f | tg on edit/JSON text (avg_accept 3.2-7.2) | ➖ | 🟥 | ⬜· | 🟦 | 🟨 | ➖ | qwen35moe RETIRED (no Qwen3.6 DFlash2 checkpoint exists, and MTP won every past trial); qwen4 needs `RadixArk/...-Dflash2` on both hosts |
| E5 | **Draft-vocab trim** (`df_vocab` 32768) | q4f C6 | draft cost 336 us class | ➖ | ⬜· | ⬜· | 🟦 | 🟨 | ➖ | can only move acceptance, never output — gate on end-to-end tok/s |
| E6 | **TC split-KV draft-context attention** | q4f C6 | long-ctx spec: 2.2 → 0.365 ms @2k (their measure) | ✅ | 🟨 | ⬜· | 🟦 | 🟨 | ➖ | **correction to R-20261208-01**: inkling ships it (`kernels/draft/attention.cu:95` partial + `:285` combine, `mma.m16n8k16`, chunked softmax) — that matrix's "OPEN" cell was wrong; our `dflash_attn` walks context rows per query, so this is where long-context spec dies on qwen35moe/nemotron, and qwen4 has it planned |
| E7 | **Depth-degrading acceptance is the real drafter risk** | in-tree | correctness of the claim, not speed | 🟨i | 🟨i | ⬜· | ⬜· | ⬜· | ➖ | inkling's banked 316 tg was a repeat-fill artifact; real acceptance 1.6 tok/verify @250k; prose@258k spec off (D-20261203-04) — every pack's spec claim must be same-text at depth |

### F. Multi-GPU / topology

| # | idea | src | buys | inkling | qwen35moe | qwen38 | qwen4 | nemotron | lfm3 | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | **EP expert residency** (only activations cross the wire) | ik | capacity + tg on the no-P2P pair | ✅ | 🟥i | ➖ | ✅ | 🟦 | ➖ | inkling's shipped turbo profile is EP + kv-split + spec; qwen35moe measured EP @2k: 98.5 tg / 3252 pp vs TP 159 / 3840 → **shallow favours TP, depth decides** (live argument, see §6); nemotron B0 priced a 32 KB round at 10.9 us supra / 20.7 us turbo |
| F2 | **TP allreduce done properly** (word-tagged collectives, hugepage/NUMA exchange, start-up comm calibration) | qe | pp on the bifurcated class only | ➖ | ✅ | ✅ | 🟦 | 🟦 | ➖ | qwen38 round 22.3→22.9 us **flat in payload** → latency-bound, so a wider dtype buys nothing (measured); forbidden on turbo class (D-20261208-01) |
| F3 | **Topology-class placement profiles** (one binary, profile per box) | in-tree | product: two first-class hosts | ✅ | 🟨 | 🟨 | 🟨 | 🟨 | ➖ | inkling shipped it; qwen35moe's layer-mode profile has 3 open gaps (fp8 experts, 238 MiB fit at 262k, spec); the rest are hardcoded per-tree |
| F4 | **Span / layer split (PP)** | ll | capacity first, pp second | ✅ | ✅ | ✅ | ✅ | 🟨 | ➖ | llama's `-sm layer` is the baseline we must beat on the same axis |
| F5 | **Topology-signature graph guard** (refuse a captured graph on a changed topology) | qe | correctness of A2 | ➖ | 🟨 | 🟨 | 🟦 | ➖ | ➖ | qwen35moe refuses graphs on layer mode until the role snapshot is capture-safe — same class of guard |
| F6 | **Wire payload reduction** (bf16 exchange, compact return, deferred consume) | qe/ik | pp when the wire is bytes-bound | ✅ | ✅i | 🟥i | 🟨 | 🟨 | ➖ | measured twice: qwen35moe PR-2' NO-OP (already bf16-vector), qwen38 re-priced flat in payload → **the wire is latency-bound on this pair, not bandwidth-bound**; compact return still paid on inkling (+17.4% pp) because it cut the round count |
| F7 | **BAR1 / dmabuf P2P via a custom driver** | nvdriver | would delete the hop tax entirely | ⬜i | ⬜i | ⬜i | ⬜i | ⬜i | ⬜i | untriaged; the GeForce driver refuses stock P2P; low probability, highest impact (R-20261208-01 §4) |

### G. Capacity / memory

| # | idea | src | buys | inkling | qwen35moe | qwen38 | qwen4 | nemotron | lfm3 | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| G1 | **Elastic VMM KV growth** (boot small, grow in slabs inside captured graphs) | sep | capacity: the fit ladder without halving | ⬜i | ⬜i | ⬜i | ⬜i | ⬜i | ➖ | 200-400 LOC, no numerics, answers "TP has no KV ladder"; X1 build-ready, unfunded |
| G2 | **Prefix / conversation park-restore** (OKVP1/OKVS1) | bk | TTFT 4-24x on repeat prefixes; park 1.23 GiB | ⬜i | ⬜i | ⬜i | ⬜i | ⬜i | ⬜i | restore 1-2 s vs 49.9 s re-prefill; no pack has a prompt cache today |
| G3 | **Host-resident big tables** (PLE, embed, vision tower) + UVA reads inside the graph | q4f C8 | capacity: keeps VRAM for weights | ✅ | ⬜· | ✅ | ✅ | ⬜· | ➖ | qwen4 PLE 20.48 GB host/NVMe-mmap, measured-free warm; `cudaHostRegister` on the shards would pull the gather into the graph (unbuilt) |
| G4 | **Placement de-dup / arena sharing** | in-tree | capacity: 1.31 GiB/card class | 🟨 | 🟨 | 🟨 | 🟨 | ⬜· | ➖ | qwen35moe Fix1/2/4 landed (−485 MiB), Fix3 pending; qwen4 fit clamp 71/185 needs the profile table (C5) |
| G5 | **Wave-fit grids + zero-spill audit** (`__launch_bounds__`, STACK:0 via cuobjdump) | q4f C3 | free tg on every hot kernel | 🟨 | 🟨 | 🟨 | 🟨 | ⬜· | ⬜· | all four big packs size some grid from the SM count but none quantizes to whole waves or gates on spills; **the SM count itself is wrong in the docs — see §7** |
| G6 | **Dedicated arena/mempool for borrowed weights** (vision tower) | in-tree | correctness: graph pool fragmentation | ✅ | ➖ | ✅ | ➖ | ➖ | ➖ | measured: instantiation OOMs at 2.2 GiB free after malloc/free cycles |

### H. Machinery that makes speed safe to ship

| # | idea | src | buys | inkling | qwen35moe | qwen38 | qwen4 | nemotron | lfm3 | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | **ids anchor + streamhash + 3-pass determinism** per pack | in-tree | correctness of every lever above | ✅ | ✅ | ✅ | 🟨 | ✅ | ✅ | qwen4 still carries the sticky `gr_read` invalid-argument after a second decode-init |
| H2 | **Quality battery per quantization change** (PPL/KL/top1/top5), not per slice | q4f §3 | catches the class the ids anchor cannot see | ✅ | 🟦 | ✅ | ✅ | 🟨 | 🟨 | their Gate A passed a silent OOB that both arms shared; qwen35moe's multi-slice gate is still unwritten (TODO 🔴) |
| H3 | **Tolerance-based spec gate** (near-tie flips tracked, no bitwise demand) | in-tree | keeps spec shippable | ✅ | ✅ | ✅ | 🟨 | ✅ | ➖ | D-20261203-04 |
| H4 | **PDL-under-graph-capture is determinism-cleared** (programmatic edges falsified as the mechanism) | in-tree | unblocks A1 on every pack | ✅i | 🟦 | 🟦 | 🟩 | 🟦 | ✅ | det2-P3: the divergence survived every PDL edge removed — the graph-capture objection to PDL is dead |
| H5 | **Error-bound discipline for exact heads** (NVFP4 bounds too loose, MXFP6 fits) | q4f C10 | prevents a dead end | ➖ | 🟨 | ➖ | ✅i | ➖ | ➖ | NVFP4 pruning overflows survivors 7-32%; banks the experiment for the qwen35moe/inkling head port |

### I. Serving (out of the single-stream tok/s bar, listed so it is not silently lost)

| # | idea | src | buys | all packs |
|---|---|---|---|---|
| I1 | **Chunked-prefill progress stream** (TTFT seam) | in-tree | UX: no opaque 85-minute wait | ⬜i everywhere — inkling's seam is parked behind a `Generator` prefill callback (5 implementors, 8 files) |
| I2 | **Structured output bitmask, spec-compatible** | sep | product gap | ⬜i; XGrammar + seppia's think-aware bitmask design (Apache/port) |
| I3 | **Multi-request batching / concurrency** | bs | throughput, not our bar | ➖ by scope: basalt runs 64 concurrent requests; our bar is one stream |
| I4 | **Paged global KV pool + device page table** (256-position pages, the table threaded into the attention kernel signature; `--parallel N` slots share one pool; prefix reuse computed in pages; sliding-window layers pass `nullptr`) | maya | capacity + concurrency: `--parallel > 1` without N× KV | ⬜· on every pack — `grep page_table native/src` is 0; the only paging idea we hold is the qwen4 band plan, which is a *2-card* split, not a pool |

### J. Prefill structure, determinism and expert plumbing (llama.cpp / Maya / qwengine — found in this pass)

These are the levers the older reviews never named. All are pp or capacity except J7 (tg).

| # | idea | src | buys | inkling | qwen35moe | qwen38 | qwen4 | nemotron | lfm3 | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| J1 | **Seam-crossing grouped-MoE tile list** — one flat tile list over the concatenated expert-sorted column index; a tile carries `{expert, col_low, col_high}` and may span the seam into the next expert, so total tiles = `ceil(tokens*topk/J) + experts` instead of `Σ_e ceil(rows_e/J)` | ll `mmid.cu:74-76`, `:223-236` | pp: removes partial-tile padding, worst at short chunks | 🟨 | 🟨 | ➖ | ➖ | 🟨 | ➖ | our tile record already carries a per-tile row count (`prefill/moe.cu:66-85`), so this is the *construction*, not the consumer — zero new numerics; biggest on turbo, whose pp loses below ~45k |
| J2 | **Per-expert parallel ids compaction** (one CTA per expert for the sort/compaction) | ll `mmid.cu:87` vs our `prefill/moe.cu:141` single-CTA route kernel | pp, small and free | 🟨 | 🟨 | ➖ | ➖ | 🟨 | ➖ | our single CTA does the whole `T*kTopK` sort + offsets + `atomicAdd` cursor; it scales as `T*kTopK/1024` rounds and turbo's smaller cards feel it more |
| J3 | **Whole-tile (`nsm=1`) determinism lock on the grouped-expert reduce** — force `gridDim = ntiles` so every expert's rows get the same bits in any launch (Maya pays 2-5% prompt speed for it) | maya `ggml_cuda_host.cu:106-138` | correctness: prefill bits independent of expert residency | 🟨 | 🟨 | 🟨 | ➖ | 🟨 | 🟨 | we lock the **cuBLASLt algo** (`prefill/gemm.cpp:28-37`) but not the grouped-MoE reduce → today two identical prompts can prefill to different bits depending on what is resident |
| J4 | **Power-of-two size-classed prefill scratch, bump-allocated from the borrowed pool's tail** (128 KB floor; 32 exact-size buffers = 31.5 MB measured, same at 16k) | maya `ggml_cuda_host.cu:150-260` | capacity: prefill scratch costs the card zero bytes | 🟨 | 🟨 | 🟨 | ➖ | 🟨 | 🟨 | the MMQ fixup asks `nsm*J*I` floats with J chosen per launch (8..128), so an exact-size cache costs one buffer per J — the size-classing is the trick, plus an invalidation rule when the slab moves |
| J5 | **In-chunk expert prestaging ring** (160 slots, chunks ≥1024 tokens, only experts predicted to take ≥4 rows; ring shrinks to what the pool can lend, floor 16) | maya `glm_prefill.cu:142-146`, `:1339-1439` | pp: hides the expert staging hop behind compute | 🟨 | 🟨 | ➖ | 🟨 | ➖ | ➖ | distinct from qwen4_fast C5's *residency* profile — this is a per-chunk prefetch ring; needs a routing prior, which the packs can log |
| J6 | **dp4a NVFP4 / Q8 expert GEMV with GGUF-nibble limb order** (two signed-byte limbs per activation, one FP32 scale per 16 values, so each four-weight lookup feeds two dp4a accumulators without reshuffling) | maya `ik2_kernels.cu:2585-2600` | tg: the expert byte read at B=1 | ⬜i | ⬜i | ➖ | ⬜i | ⬜i | ➖ | our reviews held integer-dot as an *idea only* (R-20261201-01 L11b); Maya ships it, which is the worked reference and the exactness argument; needs the fp64-oracle gate at 1e-5 |
| J7 | **Tile-major INT8-TC repack of GGUF quants at load** (16x32 tiles so one lane's tile read is a single `LDG.E.128`; 873 GB/s on a B=8 Q6_K head, 1.7-4.7x on B=8 dense; 0-diff parity across T=1..64) | q4f `kernels_iq_w4.cuh:18-40`, `:104-177` | pp+tg for any GGUF-quant pack | ➖ | ➖ | ➖ | ➖ | ➖ | ⬜i | the lfm3 "KILL mmq" verdict was about *calling llama.cpp's kernels*, not about repacking weights into a tile-major INT8-TC layout — that was never evaluated |
| J8 | **Per-shape FP8 MMA schedule table** (template schedule packs: 64-row default, a **small-token 16x32 tile with four resident CTAs/SM each holding a 256-wide K tile in flight**, PingPong fragment pipeline, grouped raster) | qe `fp8_a8_schedule.cuh:10-32` | pp at short chunks (exactly turbo's loss regime) | 🟨 | 🟨 | 🟨 | ⬜i | ⬜· | ➖ | our FP8 dense goes through cuBLASLt, which cannot express a 16-row tile with 4 resident CTAs; qwen35moe/qwen38/inkling have hand-written FP8 tiles (one schedule each) |
| J9 | **One-launch dual-matrix (gate+up) and 4-way split-K for small-N/huge-K tail shapes** | q4f `kernels_iq_w4.cuh:2126-2129`, `:2033-2036` | pp on the tail matmuls | 🟨 | 🟨 | 🟨 | ➖ | 🟨 | ➖ | grid fill on a 4-8 CTA shape is the whole win |
| J10 | **Verify-window bit-exactness as a named rule** (every multi-row kernel is the single-row kernel with a batch axis added, same op order, so a window reproduces plain decode bit for bit) | maya `verify_kernels.cu:1-5` | correctness: spec acceptance without drift | ✅ | ✅ | ✅ | ✅ | 🟨 | ➖ | we already assert this (`gemv_bf16_batch` == N single gemvs, qwen4 `step_batch` ids bit-for-bit); nemotron's spec is −12% until its verify is batched, which is where the rule has not been applied |
| J11 | **Device-built EP combine table** (the route's per-GPU share and the combine's `(row, weight)` table built on the device off a barrier flag; Maya measured a 34% host fallback when it was not) | maya `SURGERY_ROUTE_DONE.md:10-15`, `ik2_kernels.cu:6539-6578` | tg: hop latency | 🟨 | 🟨 | ➖ | 🟨 | ➖ | ➖ | inkling returns only GPU1-owned slots already (R-20261203-02 strike 2); the *table built on device* piece is not in our records |
| J12 | **`resident_plan` behind a device spin-flag** (the residency planner runs on the device when the producing stream bumps a counter, so the planning round-trip leaves the host loop) | maya `verify_kernels.cu:425-506` | tg: host-gap | ⬜· | ⬜· | ➖ | ⬜· | ⬜· | ➖ | needs a counter the packs do not currently publish |

**Banked negatives from this pass.** `ks-4src` is an older oblinfer snapshot with no unique
kernels (`diff -rq` differs only in AGENTS.md/BUILD.md/docs/native/apps/serve/main.cpp) — nothing to mine.
The ancestor `inkling-2-mini-abliterated-ingine` **dropped nothing**: all 35 of its `__global__` kernels
exist in `arch/inkling` plus 5 more, and every shared file grew. And **native Blackwell FP4 MMA is not a
lever to fund**: `mma.cuh:1276-1300` `kind::mxf4nvf4…m16n8k64` is already used by
`inkling/kernels/prefill/wgemm.cu:294-370` and `qwen35moe/kernels/prefill/prefill_tile.cuh:409-423`.

## 3. The per-architecture read (what the matrix says)

**inkling** — the only pack with the full stack (PDL, EP, kv-split, seal KV, DSpark, prefill GEMM,
compact return). Remaining: the exact head (B3, 🟦 — 2304 layout + an exact-order ruling), PR-6 vocab
split on hold, seal4 completion, and the depth tail. It is at 53% of its own bandwidth ceiling: the
remaining gap is attention occupancy (T1 in R-20261204-03), not bytes.

**qwen35moe** — the most complete non-inkling pack. Real gaps: PDL (A1, plan step 6), jmeans head
(B3, 0.62 GB/token, funded-pending), chunked prefill (D2 blocked by one alignment bug), the layer-mode
trilogy (F3), and FP16-TC MoE (B7). Everything else is landed and measured.

**qwen38** — decode is done (GDN split, MMA verify, flash decoding, graph, TP collectives). Two open
items dominate: prefill parity (D1/D3, Phase 5) and 262k fit (G4, 229 MiB). PDL is free upside (A1).
The `splits=70` refutation and the flat wire re-price are both cases where a measured lever turned out to
be already-saturated — do not re-tune either without a new measurement.

**qwen4** — the pack with the largest *structural* gap and the best recent wins. Wins: jmeans head
(landed, exact), PDL steps 1+3, MXFP6, device argmax, event hop, step_batch. Gaps: **no prefill at all**
(D1/D2/C3), no split-K decode (C1), QSA still scalar-fp32 (C2/C6), 6-bit packing (B2), drafter broken
(E1). Any qwen4 pp claim is fiction until a prefill path exists; the honest decode ceiling on turbo is
~65-75 tok/s (qwen4-mtp's arithmetic), and that is what the levers above are worth.

**nemotron_h** — one defect owns both walls: naive attention (C1/C2/C3 all `⬜i`, B1 landed as the
split-K exception). Second defect: 850 launches + a 993 KB D2H per token (A2/A3 `⬜i`) — the cheapest
wins in the repo and nobody has taken them. Everything else (B6 MoE, D1 prefill MoE, G1) is behind
those two.

**lfm3** — the thesis (beat llama at 1.7B) failed and the pack is deliberately parked. Two honest
notes: its fp16 TC attention (C2) is blocked on a *ruling*, not on work, and its GGUF-consumer path is
the only place a quant stack like basalt/strata's transfers.

## 4. New quarry: basalt and strata

`bs` = github.com/jesdga95/basalt (Blackwell sm_120 engine, Qwen4-35B-A3B + Qwen3.8-Flash-Next,
peer expert tier, 64 concurrent requests, NVIDIA's NVFP4 checkpoints). `st` = github.com/Niko1221/Strata
(C++20/CUDA MoE engine, one checkpoint across VRAM / host RAM / read-only NVMe at its declared
precision; Maya grew out of it).

basalt is already our **correctness anchor** for qwen4 (`.basalt` packs, `convert.py --checkpoint`,
`tools/qwen4/anchor_basalt.sh`) — we have been using it as a reference output without mining it as an
engine. That is the same blind spot the Maya forward-mine has.

basalt is a **fork of Strata** (`basalt/README.md:110` "Code: Strata, the project Basalt forks"), so the
two are one lineage with two divergences, not two independent samples — treat them as one design space.
They are also the closest neighbours this project has: Blackwell sm_120, 16 GB cards, a second card used
as an expert tier **without P2P** (peer access attempted, refused pair falls back to page-locked host
memory: `src/core/card_link.cpp:10-36`), NVFP4 checkpoints, Qwen4/Qwen3.8 shapes.

### 4.1 What basalt/Strata have that we do not — and three things they confirm

Verdict first: **the two structural ideas we would want most, we already ship.** Basalt/Strata's
cross-card contract (each card owns a disjoint expert set for the same tokens; only activations and rows
cross; weights never do) is inkling's `expert_split_hop` and qwen4's `collective.h` `post_gather`; and
their second-best trick, reducing on the remote card so only one hidden vector per token comes back
(`engine/src/core/remote_expert_opt.cu:26-32`), is inkling's `moe_down_partial` (weighted FP32 partial
per token, legacy per-slot merge kept behind `OBLINFER_DEC_HOP_EXACT=1`) and qwen4's `post_sum` halves.
Their published +63% mixed / +132% code from the peer-side reduce is therefore a *magnitude prior for a
lever we already have*, not a new lever.

| # | idea | src | buys | inkling | qwen35moe | qwen38 | qwen4 | nemotron | lfm3 | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 | **Placement weight = min(bandwidth share, link share), from a measured link probe** (basalt `stage_tuner.cpp:49-70`, probe = 4x256 MiB bursts, **fastest wins** because a disturbance only ever slows a copy; Strata's `STRATA_SPLIT_LINK_MIN` put 24 layers on a x2 card until told otherwise) | bs/st | pp+tg on exactly turbo's x8/x4 asymmetry | ⬜· | ⬜i | ⬜i | ⬜i | 🟦 | ➖ | we have no bandwidth/link probe anywhere (grep: 0) and place by **bytes** (qwen4 fit clamp 71/185); turbo is the box this exists for |
| S2 | **Idle card takes a share of a one-chunk prompt's experts** (`STRATA_PREFILL_HELP=1`; 2x3090 no-P2P: 1.1k 496→723, 2k 878→1128, 3k 1260→1440 tok/s, flat ≥4k) | st | pp when the prompt is one chunk | ⬜i | ⬜i | ⬜i | ⬜i | 🟦 | ➖ | inkling's shipped EP profile prefills *one token per step* — this is the exact defect S2 fixes; crossover must be measured per host |
| S3 | **Distinct-expert-growth cost model** `T(n) = dense(n) + experts(n) + sync + draft`, with `U(n)/U(1)` = 1.0, 1.70, 2.31 … 5.2 for n=1..9 and 0.25 read per extra use of an already-touched expert | bs | tg: decides k *before* building it | ⬜· | ⬜· | ⬜· | ⬜· | ⬜· | ➖ | the honest counter to "spec decode always wins" on a bandwidth-bound MoE; measuring it is one router histogram per window width |
| S4 | **Persistent doorbell-driven peer kernel** (one resident kernel per card, grid barrier, only block 0 touches host memory, last block raises `done`, bounded spin with an abort word) | bs/st | tg: removes per-window launch + sync from the hop | ⬜· | ⬜· | ➖ | ⬜· | ⬜· | ➖ | we use `cudaStreamWaitEvent` per round, which works; the doorbell form is what makes a *hop* cost microseconds instead of a launch |
| S5 | **Static PDL order checker** (`tools/check_pdl_order.py` + allow-list: every path must hit `pdl_wait` before reading an earlier kernel's writes) | bs | correctness guard for A1 | ⬜· | ⬜· | ⬜· | ⬜· | ⬜· | ⬜· | our PDL discipline is per-kernel comments and tests; a checker is the cheap way to keep it true at step 6-8 of the port |
| S6 | **NVFP4 "planes" layout** (codes `[rows][K/2]`, UE4M3 scales in 512-byte tiles of 128 rows, total bytes **identical to ggml's NVFP4 blocks**, TMA tiles in prefill and 16-byte loads in decode) | bs | pp+tg | 🟨 | ⬜· | ➖ | 🟨 | ⬜· | ➖ | ours are per-pack layouts; a ggml-compatible one converts in place through a copy (their `from_q8`/`from_f8` also requantise the *drafter and MTP head* to NVFP4 planes because every draft is verified exactly) |
| S7 | **Grouped-entry activation staging in shared memory** (EXPDEC: `apply` re-reads each entry's q8_1 block as 9 scattered 4-byte loads, ~60% of an expert's cost; stage the group in smem, R rows/lane) | st | tg on the MoE stage | 🟨 | ⬜i | ➖ | ⬜i | ⬜· | ➖ | bitwise identical to their default path (same summation tree); qwen4 links qwen35moe's fused experts, so one fix covers two packs |
| S8 | **Asymmetric KV: 8-bit keys / 5-bit values on Hadamard-rotated channels** (`kv_k8v5.cuh`) | bs | capacity: KV below fp8 without scalar-4-bit | 🟨 | 🟦 | ➖ | ⬜i | 🟨 | ➖ | the rotation is what makes 5-bit V defensible, and inkling's seal codec already rotates (`seal_rotate.cuh`) — S8 is an instantiation, not a new mechanism |
| S9 | **Prefill chunk count as a swept tunable** (basalt `--prefill-pipe R`; 8K +16%, 12K +8%, 16K +5%, flat 32K) | st | pp for a one-hour sweep | ⬜i | 🟨 | 🟨 | ⬜i | 🟨 | ✅ | every pack hardcodes its chunk/pipe constants; nobody has swept them |
| S10 | **Graph discipline** (per-step values must be *data in a device buffer*, never kernel arguments; host waits poll an event, never spin on memory — a bare spin can deadlock because the driver batches submission; `cudaGraphUpload` explicit; graph cache keyed by composition, LRU-capped) | bs | correctness of A2 | ✅ | 🟨 | 🟨 | 🟨 | ⬜i | ⬜i | qwen4 already patches positions as data; the composition-keyed cache and the explicit upload are the two we lack; the deadlock note is worth filing against any future device-side spin |
| S11 | **Spec controller maximising `E[committed]/T(step)` over {none, suffix-lookup, MTP}, with a 5% min-gain gate and K_MAX=8** | bs | tg | 🟨 | ⬜· | ⬜· | ⬜i | ⬜· | ➖ | inkling has the width policy and the keep-ratio rule only (`2*acc >= m-1`, widths {2,4,8}); no pack compares sources by measured rate or refuses k=0 without a min gain |
| S12 | **Suffix-lookup drafter** (two open-addressing tables, trigram + 8-gram, extend backwards to 32, take the longest, min match 3; no weights, no GPU) | bs | tg on quote-style text, zero VRAM | ✅ | ⬜· | ⬜· | ⬜· | ⬜· | ➖ | inkling's is a 3-gram suffix matcher (`spec.cpp:31`, min span 4, widths {2,4,8}, `OBLINFER_LOOKUP=2`); basalt adds the 8-gram table + backward extension, which is what wins on long quoted spans. The other five packs have **no** weight-free drafter at all |
| S13 | **Determinism priced as a switch** (must pin: every non-local expert computed on-card, no CPU experts in prefill, **spec window sizes from a fixed cost table** — any two of three still diverged; cost ~3% decode) | st | makes H1 a budget, not a binary | ✅ | ✅ | ✅ | 🟨 | ✅ | ✅ | every pack gates determinism; none of them *prices* it, so a "make it deterministic" request has no stated cost |
| S14 | **Predictor contract: a predictor may only reorder work, never change what is computed** (ro99/strata policy; no sub-4-bit weights/caches/KV/drafts; declared router/top-k never changed silently) | st | keeps prefetch/drafting honest | ✅ | ✅ | ✅ | 🟨 | ✅ | ✅ | already our de-facto rule (det2, ids anchors); worth stating once so a future prefetcher cannot erode it |

Measured negatives to bank with the rest (`reviews/20261207_qwen4fast-copy-map.md` §C10):
**batched DMA** (`cudaMemcpyBatchAsync`: submission −83%, total transfer −1.3%, no speed gain —
`docs/BATCHED_DMA.md`); **overlapped hand-off by ready flag** (NVIDIA +2.1%/−0.3%, i.e. noise, helped
AMD only); **cross-card window speculation** (incompatible with the peer-expert topology it would ride
on). The last two independently corroborate our own F6 finding: **the wire is latency-bound, not
byte-bound**.

## 5. What to fund next, ranked

Ordered by (expected tok/s or pp) / (work + risk), in-tree levers first:

1. **nemotron_h device argmax + one graph** (A3, A2) — the cheapest win in the repo: 850 launches and a
   993 KB D2H per token in a pack sitting at ~2 tok/s extrapolated at depth. No new kernels, no numerics.
2. **qwen4 increment 2: batch the per-layer GEMVs** (E2) — 61.7% of qwen4's GPU time is a memory-bound
   B=1 GEMV scan; the batched primitive exists and is bit-exact. The one lever that beats the byte wall.
3. **qwen35moe jmeans head** (B3) — port of landed, gated, exact code; 0.62 GB/token becomes ~0.25.
4. **PDL to qwen35moe + nemotron** (A1, plan steps 6-7), with basalt's **static order checker** (S5) —
   proven in-tree twice, and the checker is what keeps the discipline true at scale.
5. **Turbo link-weighted placement** (S1) — a 4-burst probe and a `min(bw share, link share)` weight. It
   is the missing input to the qwen35moe turbo-profile argument (§6.3) and to every pitch decision on
   the x8/x4 box. Cheap, and it turns a contested ruling into arithmetic.
6. **qwen4 prefill: chunked GEMM + tiled attention** (D1/D2/C3) — not a speed lever, a missing limb;
   without it qwen4 cannot answer a prompt.
7. **Distinct-expert-growth cost model** (S3) — log-only, and it decides every future spec-k question
   on a bandwidth-bound MoE with a number instead of a slogan.
8. **Grouped-entry activation staging** (S7) — bitwise, one fix covers qwen35moe and qwen4 (shared fused
   experts), and it attacks the same MoE stage B7 does.
9. **Seam-crossing MoE tile list** (J1) — pp on every MoE pack, construction-only (our tiles already
   carry a per-tile row count), and turbo's shallow-chunk regime is exactly where padding hurts.
10. **Elastic KV VMM** (G1) — 200-400 LOC, no numerics, every pack; the only capacity lever that neither
   halves a cache nor touches quality. **Paged global KV + device page table** (I4) is the bigger version
   of the same answer if `--parallel > 1` ever becomes a product requirement.
11. **dp4a NVFP4/Q8 expert GEMV** (J6) — the tg lever we kept as an idea; Maya's `pack_limbs` is the
   worked reference, and the exactness gate is already our house standard.
12. **Idle-card prefill help** (S2) — the exact defect in inkling's "prefill one token per step under EP";
   requires a per-host crossover measurement before it is believed.
13. **Prefill chunk-count sweep** (S9) — one hour per pack, +16% at 8K in their numbers.

Rejected-that-look-alive (do not re-open without a new measurement): wire dtype widening (F6, flat in
payload), `QWEN38_SPLITS=70` (C1, slower at every depth), MXFP8 shared-expert (B8, tg-neutral),
qwen35moe DFlash2 (E4, no checkpoint + MTP won), NVFP4 bounds for an exact head (H5, survivor overflow),
batched DMA submission (S-negatives), cross-card window speculation (incompatible with the peer tier).

## 6. Defects and conflicts found in the tree while verifying (not fixed here)

1. **qwen4 has no prefill path** and the slice plan lists chunked prefill under PR-5c-ii; every qwen4
   depth/pp number quoted anywhere is therefore a *decode-only* number. Worth one ledger line so no
   future session reads "qwen4 64.8 tok/s" as a serving claim.
2. **The turbo SM count is three different numbers in the tree**: 45 (R-20261207-05 §0, R-20261208-01
   wave-fit note), 60 (R-20261207-03 §Host scope), 36 (lessons-learned-20261204-qwen35moe-ingine).
   Any wave-fit grid tuned to the wrong one is wrong by 25-66%. Settle it with one attribute query
   before anyone acts on C3.
3. **The qwen35moe turbo profile ruling is in flux**: `DECISIONS.md` (mtime 02:53) now reads "turbo
   profile = LAYER MODE … the inkling-EP amendment was measured and REJECTED for qwen35moe tonight
   (EP 98.5 tg / 3252 pp vs TP 159 / 3840)", while `PROGRESS.md` (mtime 03:57) still says "turbo ships
   EP expert-residency" and the live claim is running EP-vs-TP depth rows. Both cannot be the shipping
   story; F1 for qwen35moe stays 🟥i until the depth rows land.
4. **R-20261208-01 §1 marks PDL "LANDED" for lfm3 and "OPEN (0 hits)" for qwen4** — both are now stale:
   qwen4 PDL steps 1+3 landed (`0a4d913`), and the matrix's own note that "core/pdl.cuh already exists"
   is wrong (the helper is per-pack: `arch/inkling/kernels/common/pdl.cuh`,
   `arch/qwen4/kernels/common/pdl.cuh`).
5. **The jmeans head is no longer qwen4-local** — it lives in shared `kernels/lmhead/` (D-20261208-03 /
   P-20261208-02), so the "port it to qwen35moe" row is a *wiring* job, not a port.
6. **R-20261208-01 has a wrong cell**: inkling's "TC split-KV drafter context-attention" is marked
   OPEN but ships (`arch/inkling/kernels/draft/attention.cu:95` partial + `:285` combine, `mma.m16n8k16`
   over key chunks). The same matrix's note that `core/pdl.cuh` "already exports the helper" is also
   wrong (§6.4).
7. **R-20261202-01's mmq row is built on a tree that predates native FP4 MMQ**: since that review,
   `mmq.cu` gained `GGML_TYPE_NVFP4`/`MXFP4` cases and two FP4 SMEM layouts, and `mma.cuh` gained
   `mxf4nvf4.m16n8k64` — which we already use. The row's *verdict* ("mmq at T=1 is mmvq") still holds;
   its evidence base does not. Do not re-quote the row as if it settled FP4 GEMM.
8. **A stale Maya number that will be quoted at us**: Maya's own `SURGERY_MMA.md` records "Q8 dense
   tg 89→67"; its `SURGERY_GAP_MEASURED.md:143-156` retracts it (measured without the tile path) and
   re-measures **+6.8…+11.4%** with it. If anyone cites the −25%, it is the pre-`q8_tile` number.

## 7. What I could not verify

- **basalt and strata internals** (§4.1): every Strata/basalt figure is the project's own published
  measurement on other hardware (4090/5090/A6000, Q4, often with a helper expert cache), not reproduced
  here — direction, not magnitude. Two files I wanted were deleted by a mid-session force-push
  (`kernels/cuda/detail/backend_regfed_nvfp4.inc.cuh`, `vendor/marlin/*`), so the Marlin/regfed-int4
  path is uncited; and for basalt I did not read `src/prefill/mmq/*`, `src/core/expert_tier.cpp` or
  `src/kernels/cuda/nvfp4_grouped_mma.cuh`, so nothing here claims their MMA tiling or how much of the
  decode chain PDL actually covers.
- **The local-engine pass (§2.J)**: llama.cpp's seam-tile waste figure is arithmetic from our own
  `moe_tile_rows`/topk constants, not a profile; qwengine/QEngine/qwen4_fast were swept (a handful of
  files opened of ~74), and Maya's GLM-5 and spec-dev docs were read as section headers only. Line
  numbers in the older reviews refer to a different llama.cpp commit than `51ab45e3c`, so a "stale"
  verdict here means *the cited lines moved*, not that the conclusion was re-tested.
- **The turbo SM count** (§6.2) — not settled on hardware this pass; no GPU was touched.
- **`qwen38` 262k fit**: status is from TODO (OOM by ~229 MiB) and decode_graph commits, not a re-measure.
- **llama.cpp's current HEAD levers** (e.g. its own MTP/DFlash paths): the local clone is a snapshot and
  was used as the baseline bar, not re-read line by line in this pass.
- Cell degrees marked ✅ come from the pack's own gate record in PROGRESS/TODO/plans; I did not re-run a
  single test. This document is a status map, not a verification.
