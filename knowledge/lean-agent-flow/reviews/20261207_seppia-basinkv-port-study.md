---
id: R-20261207-04
date: 2026-12-07
status: standing
areas: [inkling, qwen35moe, qwen38, qwen4, nemotron_h, lfm3, serving, gpu, capacity, license]
source: Isaak 2026-12-07 (research session) — seppia (sfumato-ai) shipped SealKV; zellige-ai shipped
  BasinKV/OasisKV; explore both clones + oblinfer with a MiniCPM5-15B-A2.5B subagent (lancer
  llama-swap, 1 concurrent) and report what is portable to this engine, for every pack we support
  or plan to support, under the dual-Blackwell 16 GB constraint (supra 2x5070 Ti Gen5 x8/x8;
  turbo 2x5060 Ti Gen4 x8+x4, no P2P, 16 GB host RAM on supra).
question: What should we port from seppia and BasinKV, where does it land per pack, and what does
  it buy us in context, tok/s, and capacity on 2x16 GB?
---

# Seppia (SealKV) + BasinKV (OasisKV) port study

Method: clones live at `~/github/seppia` and `~/github/basinkv`; exploration by MiniCPM5 subagent
missions (M1 seppia-SealKV, M2 seppia-other — iter-capped, parent-completed from its trace, M3
basinkv, M4 oblinfer-map) + parent verification against code. SealKV algorithm ground truth is the
**paper** (arXiv 2612.02036, CC BY 4.0, Princeton + Amazon ALI, 2026-12-01), not the BUSL code —
see §2. Every file:line below was read, not quoted from a README.

## 0. Headline verdict

| Port | What it buys on 2x16 GB | Mode | Priority |
|---|---|---|---|
| **SealKV (from paper)** | 3.3–13x KV bytes cut at equal-or-better quality than today's fp8/q8 -> inkling 262k->1M fits; qwen38 ~262k -> ~512-768k (KV + the O(ctx) kv_f16 mirror); qwen4 span-0 fit clamp (5.9 GiB cache) -> ~1.4 GiB; nemotron_h depth slope 1.7->0.6 us/pos | clean-room reimpl, `seal2`/`seal42` first on inkling | P0 |
| **Seppia kernel design** (3-region decode kernel, packed-pair LUT, rollback ring) | makes seal FAST at B=1 on consumer sm_120 (vLLM/H100 kernel is batch-1 0.68x — the consumer design is the contribution) | design reference (BUSL: reimplement, no vendoring) | P0 with port |
| **BasinKV park/prefix tier** (Apache-2.0) | conversation park + restore at sealed sizes fits 2-3 conversations in 16 GB host RAM; OKVP1/OKVS1 NVMe prefix cache = TTFT 4-24x on repeat prefixes | code port (host-side parts), kernels stay ours | P1 |
| **BasinKV per-step sparse decode** (resident W + PCIe fetch) | none on our hosts — x4-slot 6 GB/s makes per-layer block fetch a net loss at B=1; it wins on 80 GB servers because weights spill | study-only; revisit at B>1 | NO |
| **seppia MoE per-expert GPU LRU** | changes the fit clamp arithmetic for qwen4/qwen35moe on 16 GB cards (241/256 experts resident at 16 GiB on a 4090) | design reference; needs host-RAM + slot-bandwidth precheck (§6.2) | P1 probe |
| **seppia elastic VMM KV growth** | boot at 16k-token physical KV, grow 8k-slab inside captured graphs, hand freed VRAM to experts — same problem class as qwen4's fit clamp and qwen35moe's ladder-halves | design reference (VMM is CUDA API; reimpl small) | P1 |
| **seppia DFlash2 / structured outputs / host embed** | already tracked (DFlash2 is in R-20261206-01 backlog); XGrammar json_schema + GPU bitmask is a product feature we lack; --embed-host for the 1.2 GiB/card embed | §6 | P2 |

## 1. What the two projects are (verified from code, not marketing)

**Seppia** (`sfumato-ai/seppia`, commit 5ff8570 2026-12-07): bare-metal C++20/CUDA engine for
**Qwen4-35B-A3B and Inkling-2-Mini** — the same two checkpoints our `qwen4` and `inkling` packs
serve — 1M native context on one 24 GiB card, `sm_86/89/120a` targets. SealKV is its KV format
(`seal4/seal42/seal3/seal2` + TurboQuant `tq4/tq3` + `k8v4`), measured on Inkling at
`seal2 = 4.81 KiB/token` all-heads vs `k8v4 = 12.1 KiB` vs our shipped fp8 = 16 KiB. Its Inkling
decode kernel (`src/kernels/attn/decode_seal.cuh`, 544 ln) is structurally the same kernel as our
`arch/inkling/kernels/attn/attn.cu` — one block-cluster per KV head, owner block runs the key/value
short convs, rel-bias `fix_score`, PDL staging, device-side `pos`, `tree_mask/pos_delta` for the
spec tree — with the sealed middle decoded through an on-chip LUT into mma fragments. That is the
single strongest port signal in this study: the seal design was fitted to *this* kernel shape on
*this* model, on consumer silicon.

**BasinKV** (`zellige-ai/basinkv`, commit f5262a7 2026-12-06): Apache-2.0 implementation of
**OasisKV** (arXiv 2608.08097) sparse-KV offload — fixed GPU working set per full-attention head
(W=2048 tokens: sink + retrieved blocks + local ring), full KV in pinned host RAM/NVMe, on-GPU
block scoring (Quest with partial-RoPE alpha, or `SphereIndex`), PCIe prefetch under earlier
layers' compute; integrations for llama.cpp (C++17/CUDA core `oasiskv_ggml_cuda.cu` ~20k ln),
SGLang, vLLM. Inkling-2-Mini is live-verified in their llama.cpp integration (+7-8% tg @64-128K,
35K passkey PASS — the modest gain is *because* 16 GB of llama KV already fits; the mechanism pays
on L4-class cards and multi-user pools).

## 2. Licensing — this decides port mechanics, not legality trivia

| Source | License | Consequence |
|---|---|---|
| oblinfer | Apache-2.0 | destination |
| seppia | **BUSL-1.1** (ScrapeGraphAI); derivative works carry BUSL; Change Date for the studied version **2030-12-07 -> Apache-2.0**; Additional Use Grant covers production by entities < USD 1M total finances, but forbids *relicensing* the derivative | **do not vendor code** into the Apache-2.0 tree. Reimplement SealKV from the CC-BY 4.0 paper + seppia's docs as a design map. The paper's constants (`a0=0x39C0`, `a1=0x4E00`, L=10, sigma_C=2, seed-0 balanced sign vector, INT4 mean records) are published — reproducing them is independent creation, and a from-paper kernel is ours. |
| basinkv | Apache-2.0 | code MAY be ported directly with attribution + NOTICE rows; its llama.cpp CUDA core is the reference implementation of the pool/selector semantics |
| SealKV paper | CC-BY 4.0 | algorithm + tables quotable with citation |
| OasisKV paper | arXiv | method reference |

Action regardless of direction: add the two projects to `NOTICE` only if bytes move. Keep this
file:line map of BUSL sources so a future maintainer never copy-pastes blind.

## 3. SealKV — what it is, exactly (paper + code, deduplicated)

Per KV head, the cache is three disjoint regions (seppia constants = paper's served frame, plus a
wider tail for spec rollback):

```
[0, 128)            BF16 sink  (prefix; error-amplifying positions — 16 tokens = 1.5% of cache but 38% of output error)
[128, M)            sealed interior, 16-token blocks, codes never rewritten
[M, N)              BF16 recent ring; seppia: 256 physical slots, logical W_eff = 240, seal distance
                    Delta = 208 -> the block being sealed ends >= 193 tokens behind the frontier,
                    so an m=8 speculative rollback (rewrite <= 8) can never reach a sealed block.
```

Per 16-token block (head_dim d, h = d/128): `k = 4d + 32h` B (seal2: b_K=2 payload + 16-bit BF16
per-token scale), `v = 4d + 32h`, `aux = 144h` (INT4 offset-binary mean record: 64 B K-idx + 64 B
V-idx + 2 B K-scale + 2 B V-scale + 12 B pad, shared by the block). Bytes/token/head:

| Format | b_K/b_V | D=128 | D=256 | quality (paper, Qwen3-8B 6-task mean vs BF16) |
|---|---|---:|---:|---|
| seal4 (K4V4) | 4/4 | 141 B | 282 B | +0.09 / -0.60 / +0.68 pts (4B/8B/14B) — effectively lossless |
| seal42 (K4V2) | 4/2 | 109 B | 218 B | -0.02 pts at 8B; KL 4.6e-3 (K4V2 beats K3V3's 5.0e-3) |
| seal3 (K3V3) | 3/3 | 109 B | 218 B | +0.24/-0.41/... — near-lossless |
| seal2 (K2V2) | 2/2 | 77 B | 154 B | -2.35 pts (8B); 4.35-6.44x smaller than BF16 whole-cache >=4K; beats KIVI-2 by 8 pts |
| today: ours fp8 (inkling, no scale) | 8/8 | 256 B | 512+sc | shipped bar: ids anchors + KL gates already sized to it |

Codec (all calibration-free, all online): rotate rows by `R = H_D diag(s)` (seed-0 balanced signs;
one ±1 tensor-core product, applied to q too so scores are unchanged; output un-rotated once);
per block compute the FP32 pairwise-tree channel mean and store the INT4 record; residual
`e = x' - mu_hat`; `rho = max(std(e), 1e-12)`; code `2e/rho` with **CPTC L=10 tail-biting trellis**
(one warp per 128-value row, 1,024-entry codebook = 64-entry E2M5 table + `h = ((0x39C0 w mod 2^16)>>10) + ((0x4E00 w mod 2^16)>>10)`);
store codes + BF16 scale. Mean-record idempotence (bitwise recompute is legal) keeps prefill/extend/
decode rewrites safe. At read time the block mean costs one `q . mu_hat` per block (key) and one
rank-1 update (value) — no per-token instruction.

Kernel (this is the seppia-specific part the paper does not give for consumer GPUs): the H100
design replicates the 2 KiB codebook to 128 KiB smem — over the 99 KiB consumer cap. Seppia packs
**adjacent codebook pairs into 4-byte bank words = 64 KiB for M<=2** (zero bank conflicts), falls
back to the plain 2 KiB LUT for M>2/prefill; K and V half-blocks stream separately to avoid spills
(`STACK:0 LOCAL:0` on sm_86/89); the 10-bit windows cross words/lanes, neighbors arrive by
shuffle; lookups are 3 instructions (shift, mask, LDS) and each BF16 result is *directly* an mma
operand — no dequantized value ever touches smem/HBM. Sink+ring blocks bypass staging and feed
BF16 into the same fragments; one online softmax spans all three regions. `seal_step` runs once per
decode step from device `pos`, fixed-shape launches, CUDA-graph clean; batched variant seals one
position per step against its block (paper's equivalent per-position schedule, Delta=226; seppia
Delta=208 + W_eff=240 under m=8).

## 4. Serving arithmetic on 2x16 GB (bytes verified from code, split geometry included)

Cache bytes per position (all heads, both cards together; per-card where the split puts it):
inkling 4+4 KV-head split, qwen38 2+2 head split, qwen35moe position bands, qwen4 **all on span 0**
(`qwen4/model/decoder.cu:254-259` — single-arena `alloc_at`).

| Pack | today | B/pos now | seal2 | @262k today | @262k seal2 | what it unlocks |
|---|---|---:|---:|---:|---:|---|
| inkling | fp8 e4m3 scaleless, 8 visits x 8 x 128 | 16,384 (8,192/card) | 4,928 (2,464/card) | 2.0 GiB/card | 0.61 GiB/card | **1M context fits**: 1M seal2 = 2.35 GiB/card vs impossible 8 GiB fp8. seppia proves 1M on ONE 24 GiB card; the pair halves it. |
| qwen35moe | K8V8 q8_0 (32-val blocks), 10 layers x 2 x 256 | 11,520 (measured 1,426 MB/card) | 3,080 | 2.9 GiB | 0.77 GiB | 3.74x; the fit ladder stops halving context (5%-overshoot costs 50% today); ~1M-class. **D-20261207 "never 4-bit" addresses SCALAR quantizers — §8 asks the re-ruling.** |
| qwen38 (Shape27) | K8V4 = 13,312 B/pos/**card**, 16 full layers, 2+2 split | 26,624 | 9,856 (4,928/card) | KV fits; the 262k OOM is `b.gsnaps` 288 MiB + `kv_f16` 512 MiB scratch (T-20261204-10; step-1 embed split already lands 408 MiB spare) | 1.23 GiB/card | ~2.1 GiB/card returned -> **~512-768k servable**, and the O(ctx) `kv_f16` pre-dequant mirror disappears (seal decodes in-kernel) |
| qwen4 | bf16 K/V + bf16 indexer raw keys, span 0 | 23,040 | 3,080 + 2,560 idx | 5.9 GiB on the binding card — **the** fit clamp (experts fit 71/185 turbo, 70/186 supra, not the bandwidth halves) | 1.4 GiB | ~4.5 GiB freed on span 0 -> expert split stops being capacity-clamped; QSA x seal compose (indexer reads raw keys, attention reads sealed blocks — seppia ships exactly this pair) |
| nemotron_h | fp8, 6 layers x 2 x 128 (Shape30) | 3,072 | 924 | 0.77 GiB | 0.23 GiB | depth slope: measured **1.91 us/pos == 3,072 B / 1.79 TB/s** — decode at depth IS this stream; seal2 -> ~0.57 us/pos, 258k attention 0.49 -> 0.15 ms/token. Multiplies with B1 (split-K fixes latency, seal fixes bytes) |
| lfm3 | **fp32** caches (decoder.cu:145-148), 6 full layers x 4 x 128 | ~24,576 | 1,848 | — | — | 13.3x — the largest per-pack ratio here; 1M ctx byte-trivial; low priority only because the model is small |

Sink+ring fixed cost is noise (inkling: 6.3 MiB/card). LoopCD ref caches double the full caches and
seal identically. Decode-rate consequence on inkling: at 250k today the fp8 cache stream is
2.05 GiB/card/token (~2.3 ms of the 8.85 ms served step); **at 1M with seal2 the same stream is
2.45 GiB/card — 1M context decodes at ~today's 250k rate** (~110 tok/s served, spec included).
Seppia's rows corroborate the direction on one card: seal2@802K = 108.5 tok/s vs k8v4@802K = 87.7.

Quality envelope (paper, Qwen3 family, calibration-free): K4V4 within +/-0.7 pts of BF16 six-task
mean at 4B/8B/14B; K4V2 -0.02..-0.19; K2V2 -0.37..-3.81 pts at 2.41 bits/value. And the comparison
that matters for our rulings: **seal beats FP8 itself** — GPT-OSS-20B AIME 90.8 (seal 4.52 b) vs
85.0 (FP8), KL 0.047 vs 0.068; at matched bits keys want more precision than values (K4V2 KL 4.6e-3
< K3V3 5.0e-3). "4-bit on K is unsafe" is a scalar-quantizer result; the trellis + BMS + sink frame
invalidates its premise. Seppia's own Inkling numbers (their table, 4090): seal4 4K-mean-KL 1.06e-3,
100% top-1, zero spec violations — better than their k8v4 bar we currently ship against.

## 5. SealKV on inkling — the integration map

Oblinfer already has every prerequisite; this is a merge, not a rewrite. Verified anchors:

| Concern | oblinfer today | seal port |
|---|---|---|
| alloc | `model/state.cpp:make_state` `k_full/v_full [8, max_ctx, heads, 128]` fp8 (+`_hi` twin on card 2) | per-visit block arrays `[nb, heads, k_blk] [nb, heads, v_blk] [nb, heads, 144]` + rotated-BF16 sink(128)/ring(256), head-split unchanged |
| decode kernel | `kernels/attn/attn.cu`: CS block-cluster per KV head, owner conv, rel-bias `fix_score`, raw E4M3 rows as mma K-fragments, PDL, device `pos` — structurally the SAME kernel seppia's `decode_seal.cuh` extends | add `B_K/B_V/LutMode` template axis next to `F8`; 64 KiB packed-pair LUT (sm_120 shares the 99 KiB consumer cap seppia designed for); far blocks skip rel-bias (their `nb_seal_far` trick, ours via `near`) |
| prefill writes | `model/prefill.cpp:566-570/791-794` fp8 rows at pos0 | chunk0 -> sink/ring BF16, completed blocks -> one batched `pack_seal` pass; pairwise-tree idempotence makes extend-rewrite safe |
| spec rollback | widths {2,4/8}, rows >= p0 overwritten on reject | Delta=208 ring => rewrites reach ring only; sealed interior immutable; m<=8 assumption identical |
| graphs | full-step captured, `pos_dev`-sized shapes | `seal_step` per step, fixed-shape, batched across visits (seppia commit #45 = same optimization for 16 layers) |
| park | `runtime.cpp:478` pitched 2D D2H; `--park-mb 0` ("no spare VRAM") | block/aux/ring spans; 1M park = 1.23 GiB -> parking becomes real on 16 GB host RAM |
| drafter cache | `model/drafter.cpp GLOBAL_SLOT_BYTES` fp8 | leave for wave 2 (sibling of the sanctioned NVFP4-drafter-cache ruling) |

LOC wave-1 (inkling): codec ~1.3-1.5k CUDA (fwht, mean-record, warp Viterbi b=2/3/4, LUT modes),
kernel ~0.8-1.2k (template extensions), pack ~400, plumbing ~500, gates ~600 host — ~4 k lines,
3-4 plan steps. Gates: ids anchors re-baselined under the tolerance regime (D-20261203-01),
`test_prefill_quality` envelope, new `kernels_inkling_seal` unit (bitwise self-consistency +
MSE-vs-FP64 + selection-style noise-immune checks per L-20261129-04); shape reference:
seppia `tests/l0/kernels_attn_seal.cpp` (921 ln) + `scripts/quality_gate.py` (970 ln).

Dual-GPU note (the constraint Isaak set): the codec and kernel are **per-KV-head** — the 4+4 split
needs no cross-card state. For position bands (qwen35moe, and any future asymmetric plan) the band
cut must land on a 16-token block boundary — `kv_band_cut` already rounds to `KV_BLOCK`, and the
mirror `overlap` must be whole blocks; bit-exactness of banded decode survives unchanged. Sealing
changes bytes, not topology: nothing in the port touches the x4/x8 asymmetry or the hop path.

### 5.5 seppia internals map (M1 + M5, file:line — the design reference for the waves)

- **Encode (per step, batched):** `seal_pack.cu:307-332` `run_seal_step` batches the 8 full visits in
  one launch pair (K then V); kernel `:168-218` maps warp -> `(m, visit, head)`, seals exactly ONE
  position per step: `t = p0 - Delta + k`, `bi = t>>4`, `slot = t&15`, ring read via
  `rbase = (bi*16 - 128) & 255`, then `pairwise_mean_16 -> quantize_bms_mean -> seal_viterbi_warp<B>`,
  writes aux once per block (`bi*k_hkv+g`) and the BF16 scale at `blk + B*256`. Guard:
  `p0 - Delta + m - 1 < sink -> return` — fixed shape, graph-clean, device-pos only. Qwen4 path
  `gqa_decode.cu:1681-1722` does the same over 16-layer batches with `k_gqa_halves` splitting a
  256-dim row into two 128-dim Viterbi warps.
- **Prefill seal:** `prefill_seal.cu` — chunk 0 runs BF16-FA; sealing fires for blocks in
  `[max(sink, pos0-Delta)/16, ...]` via `pack_seal_blocks` (`seal_pack.cu:271-289`) +
  `pack_seal_tail` for sink/ring; continuation chunks attend the sealed middle by **decode-to-fragment
  once, then FA on the fragments**: `DecSealBlk{k_frag[8][32], v_frag[8][32], ak, av, muk, muv}`
  staged 4 blocks per warp-pair (`k_pf_stage=4`), smem static_assert `<= 49152` (`prefill_seal.cu:14-39`).
- **Decode kernel:** `decode_seal.cuh` (verified §5): cluster-per-head, `nb_sink=min(8, nb)`,
  `m_cut = seal_boundary_dev(p0)`, `nb_seal_far` skips rel-bias beyond distance 1024 (our `near`
  already does this), one `SealSoft` across sink (BF16 direct) + sealed (LUT) + ring (BF16), owner
  conv writes ring rows ROTATED (`rotate_seal` at `:189-196`), then cluster reduce vs split partials.
- **LUT modes:** `seal_lut_bytes<L>` (`seal_codec.cuh:89-92`): mode 1 = 64 KiB packed-pair (512x32
  u16-pairs), mode 0 = 2 KiB plain. Inkling decode: `k_lut_mode = M<=2 ? 1 : 0`, block smem cap
  101,376 B. **Qwen4/GQA split & dense TC smem variants run LutMode 0 inside a 49,152 B cap**
  (`gqa_decode.cu:168-198`) — i.e. the D=256 arm trades LUT size for 2-blocks-per-SM occupancy; our
  qwen4 wave should copy that choice, not the inkling one.
- **Rollback (spec tree):** `TreePack` (`common.cuh:224-257`) — `tree_mask[i]`:8-bit ancestor bitmap,
  `pos_delta[i]`:8-bit position delta per row (default chain `0xFF7F3F1F0F070301`); `fix_score`
  derives distance `d = p0 + delta[t] - (kbase+key)` and invalidates non-ancestors; owner conv taps
  follow `mask_bits`. Our spec.cpp linear widths {2,4,8} map to the default chain; the tree form is
  ready if DFlash2-style trees ever land.
- **Checkpoint/park:** `models/inkling2/state.cpp:45` `checkpoint_parts` returns 11 parts incl.
  sink+win buffers (`:265-288` copy loops); `build_park_spans` (`:72`) is exactly the span-list our
  `runtime.cpp:478` pitched copies should become post-seal.
- **AUX record correction (settles M5's open item):** per `kv.h:65-83`, `aux_block_bytes = 144*h`
  where `h = head_dim/128` — 144 B/record at D=128, 288 B at D=256 (two 144 B sub-records), matching
  `write_bms_aux`'s `kv*144 + lane*8` addressing at `lane<16`.

## 6. Seppia beyond SealKV — ranked port candidates (M2 trace + parent reads)

### 6.1 Elastic CUDA-VMM KV growth (`--kv-grow`) — cheap, no numerics, every pack
`core/cuda/heap.cpp` (driver-API `cuMemAddressReserve/cuMemCreate/cuMemMap`), `qwen4_internal.h:47-48`
(boot 16,384 tokens mapped, grow in 8,192-token slabs, 256 MiB headroom), `qwen4.cpp:702-792`
(grow/deficit loop trims the MoE expert cache to fund KV, regrows on reset). VA never moves, so
captured graphs replay. **Oblinfer fit:** our `make_state` preallocates the whole `max_ctx`;
qwen35moe's TP path "has NO context ladder at all, degrades KV then hard-fails" and
`kCapacityWorkspaceBytes` wastes 512 MiB/card (both findings from qwen35moe-ctx-fit's post-mortem).
VMM slabs turn every boot into "start small, grow as conversations deepen" — the same VRAM that a
262k reservation idles becomes expert/drafter residency. ~200-400 LOC per pack state + one heap
abstraction; no kernel changes; revertible per pack. **P1.**

### 6.2 Per-expert GPU LRU MoE cache (Qwen4 at 12-16 GiB) — a fit alternative to sealing
`kernels/moe/cache.{h,cu}` (532+69 ln): device `Table` (expert_slot/slot_expert/stamp/job/ctl words)
— `split_tiles` sorts routed work into VRAM-slot hits vs host-plane misses, `stage_batch` +
`fill` copy misses SM-capped, `resize` shrinks the live slot pool, all device-side inside the
captured graph with zero syncs (`active()` says when remapping is even in play);
`models/qwen4/moe_host.cpp` `offload_target()` picks host-resident experts; planes = pinned
2 MiB-hugepage arrays. README numbers: 95-99.9% hit at 16 GiB budget, bit-exact logits, 281 tok/s
DFlash2 at simulated 12 GiB. **Oblinfer fit:** attacks the same clamp seal attacks, from the weight
side — qwen4's 71/185 (turbo) / 70/186 (supra) expert split is capacity-forced; LRU slots could
trade ~3 GiB/card for KV. **Gate before any code:** host RAM (supra's 16 GB cannot hold a 20 GB
expert set) and x8/x4 miss bandwidth (~3 MB/expert NVFP4; 2 misses/token ≈ 0.5-0.9 ms at 13/6 GB/s
→ a tg tax at depth). Run the B0-style fabric probe first; this is a *pricing exercise*, not a
port. **P1 probe / P2 build.**

### 6.3 PLE host streaming — we already have the store; steal the schedule
Oblinfer's `qwen4/model/ple_store` (slice 4) = mmap shards + MemAvailable-gated prewarm + threaded
gather — the same architecture seppia ships (`ple.cpp:300+` `SEPPIA_PLE_PREFAULT` override +
`os::AsyncPrefaulter` with MADV_WILLNEED/PrefetchVirtualMemory and resident-page telemetry;
`ple.h` `PleHostTable::gather_rows_raw`). Their deltas worth copying: streaming the H2D **behind
layer-0 compute** inside the graph (their 0.005 ms GPU cost / 97.1% cold-throughput claim), and
`--embed-host` (embed table in pinned host RAM — our `embed_tokens` is exactly the replication
qwen35moe-ctx-fit flagged: 1.017 GB on turbo, 508 MiB/card; supra's 16 GB host is the constraint,
turbo's is not — price it like 6.2). **P2.**

### 6.4 Speculative stack — convergent, but read theirs before finalizing ours
Their inkling path is DSpark (`models/inkling2/kernels/draft/`) + `--drafter hybrid` routing
DSpark/MTP/suffix by confidence; qwen4 native MTP with **adaptive tau=0.65 / max steps 6**
(`mtp.cpp:52-69` `resolve_mtp_tau/steps`, default flipped today in commit 1681fa6) and
**lossless sparse rejection sampling inside the graph at T>0** (spec_helpers + qwen4_spec: the
Leviathan/Chen trick, 510-906 tok/s sampled with spec still on). Oblinfer is greedy-only today
(equality acceptance); Pr3HopFp8 is rebuilding the adaptive-lookup axis now — cross-read their
hybrid selection before that gate closes, and treat "spec survives T>0" as the design target for
any sampling roadmap item. **P2 (product decision).**

### 6.5 Structured outputs — real product gap, cleanly portable
`src/text/grammar.cpp` (~200 ln over vendored XGrammar): `response_format json_schema` compiled to
device bitmasks, zero-spill mask kernel applied in the sample step, grammar activation gated to
after `</think>` (their template behavior matches our `preserve_thinking` finding), spec verification
stays active (2% throughput cost). **XGrammar itself is Apache-2.0 (mlc-ai)** — vendor the library
directly; only their wrapper must be reimplemented. **P1 if agent-serving matters; else P2.**

### 6.6 Quant paths & tooling
`q8_ready`/`prefill_act` BF16->Q8 activation flow (their dense int8), `exl3_moe.cu` (EXL3-style
mixed kernel), `up_120a/down_120a` (sm_120a specializations — we own that ground already),
`nvfp4_reorder.cpp` (TC-layout reorder at load; relevant to T-20261204-06 prefill-quant honesty).
Immediate cheap wins for our bench process: `tools/vram_balloon.cu` (100 ln — mallocs until exactly
`--leave-mib` N MiB stay free and holds until signalled: a deterministic free-VRAM budget for
fit-ladder boundaries, and a 12 GiB-class card emulator for capacity tests, which de-races our
gate queue against foreign seats), `scripts/perf_lint.py`, `docs/ceilings.md` methodology (per-SM
roofline doc), `benchmark/bench.py` + `metrics.json` discipline. **P0 (tools), P2 (quant).**

## 7. BasinKV — what the mechanism is, and what our topology should take

Verified from `src/oasiskv/config.py` + `pool.py` (M3a/M3b missions add the file:line map):

- **Static-shape residency.** Per (layer, head): GPU pool of `resident_blocks` (W=2048 tok default =
  128 blocks x 16), partitioned sink(4 blk) + retrieved + local ring(8 blk); full KV lives in pinned
  host RAM (optionally NVMe `OKVS1/OKVP1`); GPU-resident page tables (`gpu_to_cpu/cpu_to_gpu`,
  all device-side) make the gather **zero-sync** and graph-safe. Index per block: Quest k_min/k_max
  box (`index_quant`: none 4D B / int8 2D+8 / **SphereIndex** D/2+8 = 136 B/blk @D=256 — INT4
  WHT centroid + FP32 scale + r_rope/r_nope FP16 radii).
- **Selection quality knobs that are real findings, not config:** `quest_alpha=0.25` (shrunk box:
  Top-8 recall 29.9% -> 95.5% on partial-RoPE D=256 models; their alpha auto-rules 0.25 at D>=256),
  `successor_cofetch` (score propagates 1 ULP to b+1 before top-k so boundary-straddling cues fetch
  both halves; 0/30 live failures), GQA `max` reduce, `sphere_beta=0.10`.
- **Host codec:** `pcie_quant int8` (per-token scale, conservative-rounding index int8 keeps the box
  an upper bound) or `wht_int4` (per-vector WHT + symmetric INT4, `D/2+4` B, 1.97x smaller than int8
  at <0.5% decode cost). Recurrent states (GDN/Mamba2, conv) snapshot losslessly at exact token
  boundaries (`MambaSpec`) — same need our inkling/nemotron/qwen4 park paths have.
- **Prefix cache:** content-addressed SHA-256 block-chained snapshots (`OKVP1/OKQ1/OKQ2`) in
  RAM/NVMe/mixed, dedup across requests; llama.cpp side: 16K-prompt restart 24.5x (RAM) / 4-4.9x
  (NVMe) wall TTFT; vLLM mode-1 on unmodified 0.34.0 with SupportsHMA.
- **Measured decode wins** are on *capacity-starved* boxes (L4 24 GB: OOM->67 tok/s; A100: 1.49x
  because the 80 GB pool fills at B=16) and on **multi-user** serving (SGLang B=12x128K: 1.48x).
  Inkling on A100 llama.cpp: only **1.07-1.08x** — with the whole cache on-card and B=1, sparse
  residency buys bytes the kernel did not need.

**Position for oblinfer (decisive):** our binding constraint at 262k-1M is *VRAM*, and one
conversation owns the box. SealKV shrinks the cache in-place with zero fetch risk and keeps
attention exact for **every** token — for B=1 on 13/6 GB/s PCIe links (supra/turbo) it strictly
dominates per-step sparse decode: OasisKV-style fetch at W-residency would move ~MBs/token across
the slowest link we have while introducing recall failures the ids gate cannot tolerate. Therefore:

1. **Port the tier as PARK, not as paging.** With seal2, a parked 1M conversation = ~1.23 GiB
   (inkling) — the 16 GB host finally holds multiple. BasinKV's `ssd_tier.py`/`prefix_cache.py`
   formats (Apache-2.0) + their WHT-INT4 codec are directly liftable for: block-chained NVMe
   conversation store, cross-conversation prefix dedup, restore without re-prefill (our 250k
   re-prefill is 49.9 s; a 1.2 GiB sealed restore is ~1-2 s).
2. **Take the schedule ideas, not the kernels:** `streaming_prefill` (O(1)-VRAM tile prefill —
   caps peak VRAM for very long prompts), `successor_cofetch` + alpha findings if we ever revisit
   sparse decode (B>1 roadmap), and the `draft_ring` pattern (spec tokens never trigger a fetch).
3. **NOT now:** per-step Quest/Sphere residency on this engine (WONTDO with reopen triggers:
   multi-request serving lands, or contexts >~4M where even seal2 overflows, or a host with
   >=25 GB/s per card free).

Seal x tier compose cleanly: sealed blocks are exactly block-addressed, so BasinKV's block-chain
format stores OUR seal records verbatim — one codec serves VRAM residency, park, and NVMe.

### 7.5 M3b addendum — the portable core, verified file:line map

Sizes (verified): Python core `src/oasiskv/` ~17.4k ln (`pool.py` 976, `sphere_index_cuda.py` 2834,
`uva_gather.py` 6100 CUDA-ext wrapper, `ssd_tier.py` 1717, `prefix_cache.py` 1607,
`sparse_prefill.py` 906, `wht_int4_kv.py` 1019); llama.cpp core **`oasiskv_ggml_cuda.cu` 18,800 ln
+ `oasiskv_ggml.h` 1713** — a *zero-dependency* C++17/CUDA pool whose only engine coupling is the
ggml tensor-layout contract (`OASIS_LAYOUT_GGML_HND/NHD`, static `W*B` pages, `B=16`) — genuinely
engine-agnostic, ROCm-HIP-ready, and it already carries an **Inkling-2 rel-bias hook**
(`ggml_flash_attn_ext_add_indexed_bias`, oasiskv_ggml.h:38). If we ever page, we port this core and
keep our own attention kernels.

Key mechanics worth citing:
- **NVMe tier** (`ssd_tier.py:42-52,245-264`): `OKV1` header, sector-aligned (4096 B, O_DIRECT probed,
  libc pread64/pwrite64 threaded pool); pack modes padded / compact_int7 / split_scales; 16x256
  K+V block = 12,288 B padded / 8,192 B compact — same order as our seal records (16 tok x 2 sides).
- **Prefix cache** (`prefix_cache.py:142-166`): SHA-256 **block-chained** keys seeded by
  `sha256("OKVP1-NS:<config-namespace>:<B>")` — content identity over token ids; `put_prefix`
  indexes all intermediate hashes (cross-conversation dedup), `put_exact` terminal-only; recurrent
  snapshots never sliced (exact boundary rule — matches our GDN/conv checkpoint needs); CRC32-verified,
  LRU with ram->nvme spill, atomic `os.replace` commits, session-claim protocol for restore
  (`begin/commit_session_restore`, :1530).
- **Draft ring** (`oasiskv_draft_ring.py:127-131,239-275`): per-row static ring
  `slot = blk<s ? blk : s + (blk-s) mod (w + guard)` in a prebuilt int32 table — the *drafter* keeps
  sink+window only, O(R·W_draft) instead of O(R·max_ctx), zero custom kernels; verify drafts live in
  scratch and never touch pages/host/index (`prepare_verify` + `stash_draft_kv`).
- **Coordinator** (`oasiskv_coordinator.py:1548-1766`): lookahead = after layer L's attention, score
  layer L+1's candidates on a bg_stream (fused `quest_score_indexed` or sphere scorer;
  `delta_select_and_evict_device` capped by `transfer_cap_c`; fused gather variants gated by
  s_cnt<=2048) — the scheduling *idea* (predict-ahead-of-consumer, cap transfers, side stream) is
  what a future oblinfer park-restore prefetch should copy.
- **Sparse prefill** (`sparse_prefill.py:64-110`): dense-first-2-layers + sink 64 + local 8192 +
  union top-k (causal-union picks frozen by earlier query blocks) over SphereIndex scores, Triton
  masked FA; telemetry distinguishes PCIe- vs FLOP-reduction — our equivalent for inkling would
  need rel-bias in the sparse path; parked as an idea, not a port.

Uncovered by the capped tail (deliberately not re-run): paper §roofline transfer model — our own
topology analysis (R §7) already prices it more honestly for x4/x8 slots than their H100 model.

## 8. What this asks of the owner (decisions, not research)

1. **Re-ruling D-20261207 (qwen35moe "main KV never 4-bit") — or scope it to scalar.** The ruling
   and W-20261204-01 ("no NVFP4 on attention/GDN planes") were made against *scalar* 4-bit
   quantizers. The published trellis result: K4V4 (4.41 b) is within noise of BF16 across three
   Qwen3 sizes and **beats FP8** (8 b) on GPT-OSS KL + retrieval; K4V2 (3.41 b) ≈ FP8-class quality
   at 2.4x less memory. The options: (a) keep the ruling, seal only other packs (qwen35moe stays
   K8V4 ladder, inkling/qwen38/qwen4/lfm3 go seal) — zero risk, leaves the qwen35moe depth-VRAM
   win on the table; (b) carve an exception for trellis-coded KV with our own quality gate as the
   arbiter (the gate decides, not the paper). Recommendation: **(b)** — the gate machinery already
   exists, and the inkling fp8 scaleless cache we ship is the same quality *class* the paper beats
   at 2.4x fewer bits. Reversible: it is a format flag per pack.
2. **Fund the inkling seal wave** (~4 k LOC, 3-4 steps, one agent; quality gate + ids re-baseline
   included). It is the flagship pack, seppia proves the exact model/kernel shape, and 1M context
   on the 16 GB pair + parking + tg-at-depth all ride one mechanism. Reversible (flag-gated format).
3. **nemotron_h depth plan ordering:** seal2 is the only lever that touches its *measured* 1.91
   us/pos wall (bytes); B1/B2/B3 attack latency/instruction efficiency. They multiply; the wave-0
   bar measurement should add a seal arm so the funding call sees the combined curve. No new
   ruling needed — an amendment to P-20261207-04's plan table.

## 9. Execution waves (proposed plan spine — becomes plans/2026xxxx on funding)

| # | Step | Write-set (orthogonal) | Gate |
|---|---|---|---|
| W0 | tools lift: vram_balloon + quality-gate port shape; paper-constants spec note | `tools/`, `knowledge/.../cookbooks/` | compiles; doc |
| W1 | seal codec standalone (fwht128/256, mean-record, warp Viterbi b=2/3/4, LUT modes) + FP64/host oracles | new `kernels/seal/` (pack-neutral) | bitwise idempotence (prefill==extend==decode recompute), MSE-vs-FP64 eff-bits check (b=4 -> ~3.79 eff-bits on Gaussian fixture) |
| W2 | inkling integration: state alloc (blocks+aux+sink+ring), prefill pack, `seal_step` (batched, device-pos, graph), attn.cu template arm | `arch/inkling/{model,kernels/attn}` | ids anchors re-baselined (tolerance regime), `test_prefill_quality` envelope vs fp8, spec-violation counter (seppia bar: 0), graph capture proof, EP head-split A/B (4+4 bit-exact vs single-card) |
| W3 | park/restore on sealed bytes (+ optional BasinKV OKVP1-style NVMe chain, Apache port) | `runtime.cpp`, generator park paths | 1M boot on supra pair; park/restore round-trip byte-exact; TTFT rows on both hosts |
| W4 | qwen4 seal (gqa D=256 arm, composes with QSA) | `arch/qwen4` | determinism gate battery + basalt anchor stays valid |
| W5 | qwen38 / qwen35moe (after ruling 8.1) / nemotron_h arm | per-pack | each pack's existing gate battery |
| X1 | VMM `--kv-grow` port (independent of seal; also pays without it) | `core/`, per-pack state | boot/grow/deficit tests on turbo (the x4-slot box benefits most) |
| X2 | MoE-LRU pricing probe (host RAM + slot bandwidth on both rigs) — decision gate for any build | `tools/` only | B0-style measured table, no engine code |

W0-W2 is one chunk with a verification pass; X1/X2 are fully orthogonal to it (different files, no
shared contracts — criteria 1-5 pass against W1/W2 today).

## 10. Subagent mission log (MiniCPM5-15B-A2.5B, lancer llama-swap, serial)

M1 (SealKV inventory): 32 iters, 443 s, file map + on-disk layout + encode path in report; sections
4+ truncated — parent completed decode/rollback/state from direct reads (`decode_seal.cuh:59-293`,
`seal_pack.cu:168-218/271-303`, `state.cpp:45/72`, session.cpp, model_config.h:134-158). M2
(seppia-other): iter-capped, no report; full trace (PLE, os-layer, moe cache, kv-grow, spec stack,
dflash2, qcache, registry) -> §6 by parent + targeted reads (`cache.{h,cu}`, `ple.h`, `heap.cpp`,
`qwen4.cpp`, `grammar.cpp`). M3 (basinkv core): iter-capped but covered every core file; §7 written
by parent from `config.py`/`pool.py`/`oasiskv_ggml.h` first reads. **M3b** (tiers/draft-ring/core):
11.3k-char report, folded as §7.5. **M5** (seal prefill/step/gqa/tree): 10.9k-char report, folded as
§5.5. M4 (oblinfer KV map): iter-capped; the trace confirms §5's anchors (read the same files);
parent inventory stands. Harness lessons (native tool_calls required, forced no-tools report end,
~5 questions/mission): L-20261207-05; harness + transcripts kept at `/tmp/sealkv-study/` (ephemeral).
