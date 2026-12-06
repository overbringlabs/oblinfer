---
id: R-20261206-01
date: 2026-12-06
status: standing
areas: [qwen4, serving, gpu]
source: Isaak 2026-12-06 — resume the crashed qwen4_moe session; "copy qwengine's optimizations into
  the qwen4exp architecture"; mid-task add: investigate bpx03/QEngine (multi-GPU). Full reads of both
  clones (qwengine /tmp/qwengine, Apache-2.0; QEngine /tmp/qengine, MIT) plus live turbo sm_120 gate
  re-runs. Every identifier below was grep-verified against the clones on 2026-12-06.
question: What to copy from qwengine (single RTX 5090) and QEngine (TP2/D3, ±P2P) into the qwen4 pack
  (T-20261205-01), what does not transfer to 2×16 GB dual-Blackwell without P2P, and why.
---

# External engine map for the qwen4 pack: qwengine + QEngine

Method: both repos cloned and read in full (kernels, io, serve, docs). Verdicts per subsystem:
**COPY** (port the design/code), **COPY-ADAPT** (same idea, re-shape for our placement),
**REFERENCE** (numbers/context only, nothing to port), **NO-TRANSFER** (assumptions we violate).
File:line citations are from the clones as of today.

## 0. Where each engine stands

| | qwengine (satellitedown) | QEngine (bpx03) |
|---|---|---|
| License | Apache-2.0 (NOTICE: derived from fngine / ingine / Cinference ← NInfer, all Apache-2.0) | MIT (Krzysztof Jagus) |
| Shape | **One** RTX 5090, sm_120a. No multi-GPU at all | 1×24 GB or 2 cards, ±P2P; TP2 decode + D3 prefill; runs Qwen4-35B-A3B **and** Qwen3.8-Flash-Next on one engine |
| Quant stack | NVFP4 experts (E2M1×2), FP8-row dense, FP8-E4M3 PLE — **same stack as our first target** | INT4/NF4-GPTQ "kf" grid, W4A16/W8A16, INT8/FP8 variants — different stack, quality data still applies |
| What it is to the pack | kernel-level goldmine for QSA/GR/MoE/sampling/graph | multi-GPU + quality + spec goldmine; placement lessons, not kernels |

Lineage note: qwengine's `moe_decode.cu:2` is "Adapted from **ingine**:native/src/kernels/moe/moe.cu
(Apache-2.0)" — a sibling project, not oblinfer (oblinfer's tree has no `native/src/kernels/moe/`).
oblinfer is Apache-2.0 like both sources → **code is portable with attribution headers** (keep the
`Adapted from …` lines; QEngine's MIT code keeps its copyright notice).

## 1. Hardware reality (2026-12-06) and gate re-verification

| host | cards | state | role |
|---|---|---|---|
| lancer (local) | 1× 4070 SUPER (sm_89) | swarm-resident | **no GPU gates possible here** |
| supra | 2× 5070 Ti 16 GB | llama-swap seated (14.6/16.3 GB per card) | outranks us; NVMe-mmap PLE target |
| turbo | 2× 5060 Ti 16 GB (sm_120) | **idle**, headless, CUDA 13.5, 64 GiB RAM | gate host: `/home/tisaak/work/ob-q4` |

Record correction: the 12-05 "18/18 PASS on device" claim — the later lancer re-run was
**host-oracle only** (guard skip, `/tmp/gr-verify.log:18`). Today's turbo re-run
(`/tmp/q4-ctest-turbo.log`) re-verifies on device: `kernels_qwen4_qsa` ALL PASS (10.99 s, through the
full 65,536-block / 262,144-cell radix case) and `kernels_qwen4_gr` ALL PASS (1.03 s, 18/18 + oracle
switches), 2/2 on sm_120. The landed slices stand.

Bandwidth note for §3.8: oblinfer's PCIe 5.0 x8/x8 gives each card the **same link bandwidth as a
3090's PCIe 4.0 x16** — QEngine's no-P2P measurements below are a direct bandwidth-class match for
our target, not a distant extrapolation.

## 2. Architecture cross-check (independent confirmation)

Both engines and the pack ledger agree on the shape — nothing here contradicts D-20261205-01:

- 40 layers: 30 Gated DeltaNet + 10 sparse-attention (QSA every 4 layers); hidden 2048
  (qwengine NOTICE; QEngine `docs/models/qwen4-35b-a3b.md:4`).
- 256 routed experts, top-8; GR = 4 streams, lowrank 256 (NOTICE; D-20261205-01).
- PLE = layer-2 hashed n-gram table, FP8, 20.48 GB → host/NVMe, never VRAM (D-20261205-01;
  qwengine `ple_store.cpp` mmaps `ngram_embedding.shard_0..127`, `MADV_RANDOM`, :118-150).
- MTP head (2 drafts) + vision tower; trained to 1,048,576 positions (QEngine :111).
- Naming: Isaak rules "qwen4_moe" **is** the qwen4exp family — QEngine literally runs Qwen4-35B-A3B
  and Qwen3.8-Flash-Next on one engine (Flash-Next = 48 layers / 512 experts top-10 / hidden 2560:
  same family, different dimensions). The pack stays `arch/qwen4`, model_type `qwen4_moe`.

## 3. Subsystem map

### 3.1 PLE host path — slice 4 (the next slice; this is its design input)

| source | what it does |
|---|---|
| qwengine | `io/ple_store.cpp`: 128 safetensors shards mmapped `MADV_RANDOM` (:118-150); background page-cache prewarm thread **gated on `/proc/meminfo` MemAvailable**, skipped with a log line when RAM is tight, `QWENGINE_PLE_PREWARM=1` forces (:204-216); worker pool (:255-298); row gather with `kPrefetchAhead=8` + `__builtin_prefetch` (:303-320); FP8 rows dequantized host-side |
| QEngine | PLE k/v shipped INT8 in checkpoints A/B; per-head gather; vision precedent: 0.93 GB pinned host RAM, moved to card only while an image encodes (`qwen4-35b-a3b.md:147-148`) |
| ledger | D-20261205-01: host-resident on turbo (64 GiB), NVMe-mmap on supra (16 GiB); vision-tower host-RAM precedent (D-20261204-04); expert offload stays rejected (W-20261124-02) |

**Verdict: COPY-ADAPT — qwengine's `ple_store` is essentially the ledger's design, already built.**
Take: shard layout + `MADV_RANDOM`, the MemAvailable-gated prewarm (exactly supra's problem: 20.48 GB
table > 16 GiB RAM → NVMe fault-in + opportunistic page cache; turbo's 64 GiB → host arena + full
prewarm), the worker-pool gather + prefetch ring, host-side FP8 dequant. QEngine's INT8 table variant
is a fallback only if FP8 stops fitting — it fits. **Action for slice 4:** port `ple_store.cpp`
structure (Apache-2.0 attribution), wire the gather into the layer-2 gated projection + dilated conv
fold; gate = `kernels_qwen4_ple` (host oracle) + a load-gate row-count check.

### 3.2 QSA — slice 2 landed; align, don't rebuild

Pack kernels (b081566) already implement the settled design (indexer 4×128 Q / 1 KV, compress 4,
budget 2048, radix top-512 with tie→smaller block id) and pass through the full 262,144-cell case.
qwengine's additions worth stealing as **follow-ups, not blockers**:

- **PDL chain** (`kernels/common/pdl.cuh`): every decode/verify kernel triggers early so the next
  becomes resident while the predecessor still runs; weights load before `pdl_wait()`, activations
  after (`pdl_coherent`). This is a whole-chain pattern (gdn conv/gating/recurrent, gr, sampling,
  embed all use it) — bigger win than any single kernel tweak.
- Early-exit when the selected block count is already ≤ the budget (skip the sort/select work).
- Double-buffered `cp.async` score tiles (their score kernel: 64-block tiles, bf16 MMA m16n8k16).

**Verdict: kernels aligned; adopt the PDL chain pattern pack-wide when the decode graph lands.**

### 3.3 GR — slice 3 landed; take the pre-fold convention

qwengine `gr/gr.cu`: `gr_norm_down_kernel<Inject, Chunk, FuseRows, Exact>` launched as
`dim3(kClusters * 4)` (:605) — the 4-streams × clusters fusion, PDL-ordered weight loads
(:215-235). Its host-side **pre-folded weight convention** (norm/gamma/kappa terms folded at load
time into single effective matrices) keeps the decode kernel simple: one GEMV-shaped pass, no
per-element epilogue math. QEngine ships `hc_layer` at 9 MB/layer **INT8**.

**Verdict: COPY-ADAPT** — pre-fold the GR weights in the pack's uploader (simpler + faster decode
kernel, and the FP64 oracles stay valid because folding is exact host-side arithmetic). INT8
`hc_layer`: **REFERENCE only** — quality gate first; D-20261205-01 keeps FP8/NVFP4.

### 3.4 MoE decode — the richest single file to port

qwengine `kernels/moe/moe_decode.cu` (← ingine, Apache-2.0), all grep-verified:

| technique | where | why it matters to us |
|---|---|---|
| interleaved w13 layout: row 2i = gate i, row 2i+1 = up i (E2M1×2) | `moe.h:14` | one load stream serves both halves; NVFP4-native |
| `ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32` | `moe_decode.cu:44,48` | streaming expert reads without polluting L1/L2 |
| top-8 **order key** (`score_id_order_key`, ties→smaller id, exact decode back out) | :238-254 | deterministic routing = graph-safe + anchor-comparable |
| unique-expert dedup via `slot_mask` on the down pass | :190,302,411 | no redundant expert work when top-8 collides |
| `DOWN_PAR=4` double-buffered down (16 warps / 512 threads) | :34-35,464-474 | latency hiding on the down GEMV |
| fused `y_shared + inj + GR` write; `ybuf` stride 18 | (as read) | one pass instead of three; bank-conflict-free |

**Verdict: COPY-ADAPT when the pack's MoE decode lands (post-slice-5).** Same NVFP4 stack as our
first target → the techniques map 1:1 onto per-card EP shards. Keep the ingine attribution line.
QEngine's MoE is a different quant stack (INT4/NF4-GPTQ): **REFERENCE** for quality data only.

### 3.5 Speculation / DFlash2 — the biggest user-visible lever

- **DFlash2** (QEngine): `RadixArk/Qwen4-35B-A3B-Dflash2`, **0.23 GB per card**, drafts up to 7
  tokens vs the MTP head's 2. Measured 2×3090: code 474.7 → **607.7 tok/s (+28 %)**, narrative flat
  (403.6 → 405.3). Per-conversation auto-switch on measured acceptance (prose stays on MTP; several
  conversations decoding together use MTP; non-English mostly stays on MTP). Verification unchanged
  → **speed only, output distribution untouched**. Drafter needs no collectives except a top-16
  gather of the sharded draft head (`dflash.cpp:2`), W4/W16 GEMVs.
- qwengine's cost-model controller (value = E[committed]/sec, `L(T)=D(1+γT)+cκT`, EMA α=0.2,
  learned γ, probes ≥32 apart, ≤0.4 % overhead) + MTP per-position acceptance weighting +
  tie→smaller-T/MTP-priority: **REFERENCE** — an upgrade path once the pack has acceptance counters;
  the ids anchor gate stays ground truth.
- QEngine's `FLASH_MTP_CONF`: confidence-scaled draft count (3..5) for single-stream decode.
  **COPY** as a cheap default-behavior upgrade.
- Stream priorities during prefill (`FLASH_CP_PRIO`/`FLASH_CP_SMRES`): decode gap 23-30 ms vs 76 ms;
  16 SMs reserved → gap ~16 ms, prefill +13 %. **COPY** when the pack serves concurrent conversations.

**Verdict: COPY** — DFlash2 drafter + per-conversation switching is the first post-slice item; the
RadixArk file drops straight into the pack's spec machinery (which already has MTP + DSpark).

### 3.6 Sampling — graph safety for free

qwengine `kernels/head/sampling_device.cuh`: warp-bitonic top-20 (no CUB); **order key exact for
finite logits including numeric-zero ties** (:5); **pure-function RNG** `sampling_splitmix64(seed,
position, purpose, sub)` (:92-107) — no mutable state, so sampling is CUDA-graph-capturable; spec
verify columns get a penalty overlay; residual pick `max(0, p−q)` renormalized for speculative
acceptance.

**Verdict: COPY** — the graph-safe RNG + order-key exactness + spec-verify overlay semantics are
correctness prerequisites for the pack's decode graph and spec gates alike.

### 3.7 Decode graph, host memory, arena

- qwengine `core/decode_graph.cpp:63` **`topology_signature()`** → `pair<size_t, uint64_t>`: node
  count + order-sensitive hash of the executable, so a profile switch with different shapes (Ms4 vs
  Ms8 templates) is caught instead of silently reusing a stale graph. **COPY** — cheap guard for the
  pack's graph (qwen38 already has `decode_graph.cu` to extend).
- qwengine `core/host_memory.cpp`: 2 MiB hugepage anon mmap + `cudaHostRegister` Portable with
  fallback, UVA device pointers for host-resident tiers and device-mapped exchange buffers.
  **COPY-ADAPT** for the PLE staging buffers and the collective exchange buffers (hugepage + per-GPU
  NUMA pinning).
- QEngine `QE_DECODE_COMM=auto`: times real decode steps on both comm paths at start-up, caches the
  verdict, keeps P2P or host path per mode (`advanced.md:520`). **COPY** — a start-up calibration
  line costs nothing and tells us which path the collective ring should take on this topology.
- QEngine `FLASH_XLL`: sequence number inside each 16-byte data word → receiver reads data with no
  separate flag round; bit-identical (`advanced.md:151`). **COPY-ADAPT** into the collective ring
  (fewer flag rounds per exchange).

### 3.8 Parallel / comm — QEngine's home turf, and our exact regime

oblinfer's target (2× 5070 Ti, PCIe 5.0 x8/x8, **no P2P**) is QEngine's documented no-P2P regime
(GeForce has no P2P on stock drivers; `hardware.md:96-115`). Measured 3×3090 (PCIe 4.0 x16 = our
per-link bandwidth class), host-staged collectives since 1.3.4:

| measured (s, lower better) | no P2P | P2P | 1.3.3 no P2P |
|---|---:|---:|---:|
| Flash-Next prefill 10K / 32K / 90K | 1.83 / 6.06 / 17.03 | 1.35 / 4.54 / 13.06 | 3.75 / 12.55 / 34.95 |
| decode step, one conversation | 9.9 ms | 9.5 ms | 12.7 ms |

**Decode barely cares (~4 %); long prefill pays ~30 %** — and the old host-staged path was 2.7×
worse, so the fix is copy-engine DMA staging, not P2P. D3 (two-card prefill, ≥6,144 uncached
tokens): 10K 0.641→0.513 s, 90K 5.94→4.63 s, 40K-while-busy 6.29→2.29 s, 91K-busy 10.10→5.42 s;
costs ~5.3 GB/card of prefill workers and shrinks the KV pool 1.63M→900K tokens/card.
**D3 is NO-TRANSFER for us twice over**: it needs P2P-class headroom QEngine itself says 16 GB cards
don't have ("D3 does not fit next to TP2 on 16 GB cards", `qwen4-35b-a3b.md:143`), and the pack is
EP+KV-split, not TP. **Verdict: REFERENCE** for D3/TP2; **COPY** the host-staged collective +
start-up calibration + word-tagged exchanges (§3.7) into the pack's collective ring.

Capacity datum for our 2×16 GB target (same card class as oblinfer's): QEngine fits all experts on
card → 696,320 tokens of KV at defaults, 802,816 with one conversation
(`qwen4-35b-a3b.md:126-136`); the host-expert opt-in (`FLASH_CTX_FIT=0`, ~5.6 GB/card of expert
groups to RAM) is how they reach 1M — **a trade W-20261124-02 already rejects for us** (our experts
fit; host RAM is for PLE only). Our 262,144 profile sits far below the fit ceiling → comfortable KV
headroom on the capacity ladder.

### 3.9 Quant stack + quality gates

QEngine's four-checkpoint quality table (next-token KL vs BF16 / top-1 agreement;
`qwen4-35b-a3b.md:22-45`):

| checkpoint | experts | KL / top-1 | note |
|---|---|---|---|
| A-KF | 4-bit non-uniform ("kf"), fp16 scale/128 | 0.072 / 90.0 % | ~20 % lower error than INT4, same bytes |
| A-INT6 | INT6 | 0.041 / 92 % | half of A's error; no D3 on 24 GB |
| A | INT4 GPTQ g128 + dense INT8 | 0.088 / 88.9 % | reference |
| B | INT4 experts + dense INT4 | 0.131 / 85.4 % | fastest |

And the sensitivity datum: "this model is sensitive to small changes (they flip which experts run),
so even with BF16 experts and the rest in INT8/FP8 the top-1 agreement with BF16 stays about 92 %"
(:44-45). KV is FP8 for all of them — aligned with our kv-fp8 profile.

**Verdict: keep NVFP4 (D-20261205-01 stands); COPY the top-1-agreement metric into the pack's
`prefill_quality` gate** (PPL/KL already ported from qwen38), with ~88-92 % vs BF16 as the sanity
band. The kf grid is a fallback if NVFP4 quality disappoints — same bytes, better error.

### 3.10 KV / long context

FP8 KV everywhere (both engines) = our profile. QEngine: 6.4 GB/card of FP8 KV per 1M-token
conversation on 2 cards; above 262,144 the RoPE angles go double-precision (`FLASH_ROPE_ACC`);
needle-in-haystack 2×3090: 512K → 308 tok/s, 1M → 236 tok/s (123 s prompt). **Verdict: aligned;
double-precision RoPE only if the pack ever goes >262K (a reopen trigger, not now).**

## 4. Expectation band for oblinfer (what "good" looks like)

QEngine's numbers on weaker hardware (2×3090 24 GB, INT4 experts, TP2): single-stream decode without
drafts **246 tok/s**; with DFlash2, code **608** / narrative **405**; 4 conversations 861-918; the
2×5080 16 GB report: 168 tok/s at 1M context *with* host-expert tax (`qwen4-35b-a3b.md:141-142`).
Our 5070 Ti (≈5080 class) keeps experts fully in VRAM (no host-expert tax) and runs EP, not TP2
(less exchange, more compute per card — a different trade, so these are a **sanity band, not a
target**):

- floor: user-visible ≥100-120 tok/s @250k (the inkling bar) — QEngine clears 246 on weaker cards
  without drafting, so this is conservative;
- no-draft single-stream decode should land **above 246 tok/s**;
- with a DFlash2-class drafter: 400+ on code-like text is the demonstrated ceiling.

## 5. Action list (mapped to T-20261205-01)

**Slice 4 (PLE host path)** — port qwengine `ple_store` structure (§3.1): shards + `MADV_RANDOM`,
MemAvailable-gated prewarm, worker-pool gather + prefetch, host-side FP8 dequant. Attribution kept.

**Slice 5 (gates)** — add top-1 agreement to `prefill_quality` (§3.9); band 88-92 % vs BF16.

**Post-slice backlog, in rough priority order:**

1. DFlash2 drafter + per-conversation auto-switching (§3.5) — biggest user-visible lever (+28 % code).
2. MoE decode techniques from qwengine `moe_decode.cu` (§3.4) — order-key top-8, slot_mask dedup,
   DOWN_PAR double-buffer, fused y+GR write, interleaved w13, L2 no-allocate policy.
3. PDL chain pack-wide (§3.2) + GR weight pre-fold in the uploader (§3.3).
4. Graph-safe sampler RNG + order-key exactness + spec-verify overlay (§3.6).
5. `topology_signature` graph guard (§3.7).
6. Hugepage/NUMA-pinned exchange buffers + start-up comm calibration + word-tagged collectives (§3.7).
7. Confidence-scaled MTP draft count (§3.5); stream priorities for concurrent serving (§3.5).
8. Cost-model spec controller (§3.5) — later; ids anchor gate remains ground truth.

**License rule for every port:** qwengine code keeps its Apache-2.0 + `Adapted from ingine/cinference`
headers; QEngine-derived ideas from MIT code keep the copyright notice. Neither license forbids
porting; both require attribution.

## 6. What neither engine can teach the pack

- **EP split (64/64), vocab-parallel embed, 4+4 KV-head split** — oblinfer's placement is not TP2;
  QEngine's link-probe/auto-mode machinery informs the collective, not the placement.
- **LoopCD-Hidden extrapolation** — the pack already has it (qwengine's `loop_ops` Open-Channel v4
  HCCWorkspace/HCGrassMixer is the same idea, independently converged).
- **262k serving profile** with q8_0/q4_0 KV bands, ids anchor gate, multi-slice quality gates and
  spec receipts — their "quality" is a KL/top-1 number; ours is a gate stack.
- qwengine's `tools/` (ablate_qwen4.py, bake_nvfp4_abliteration.py) is worth a look when the pack's
  quality gate needs expert-sensitivity ablations.