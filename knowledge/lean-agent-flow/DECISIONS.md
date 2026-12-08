# DECISIONS — generated index of rulings with reasons

Built from the front-matter of each body in `decisions/`, beside this index. Do not hand-edit a
row: amend the body and regenerate.

One line per ruling. Keep it under ~160 characters: date, status, title, areas,
the ruling in one sentence, path. Cross-cutting rulings get a row here;
feature-local ruling logs stay in their plan. Never delete a superseded entry —
its status says `superseded-by:D-…` and points at the replacement.

Budget check: the whole index is read at cold start, so ~500 chars per row is
the ceiling for a hundred rulings.

## Row shape

```
| **Title** (YYYY-MM-DD, standing) | areas | The ruling, one sentence. | `decisions/YYYYMMDD_slug.md` |
```

## Body front-matter

```yaml
---
id: D-YYYYMMDD-NN
date: YYYY-MM-DD
status: standing        # or superseded-by:D-YYYYMMDD-NN
areas: [money, offers]
question: What this ruling decides
---
```

## Standing

| **Explore first, then split** (2026-11-24, standing) | serving, process | No engine code until the two-GPU explore is in-tree and a split is approved. | `decisions/20261124_explore-first-two-gpu.md` |
| **Adopt lean-agent-flow** (2026-11-24, standing) | process | Ledgers live under `knowledge/lean-agent-flow/`; AGENTS.md is the kernel only. | `decisions/20261124_lean-agent-flow-adopted.md` |
| **Try EP and PP** (2026-11-24, standing) | serving, gpu | Both topologies live. Rank by 256k tok/s; 100 beats Maya ~60 at depth. | `decisions/20261124_try-ep-and-pp.md` |
| **DSpark on, keep NVFP4** (2026-11-24, standing) | serving | 100 tok/s is with DSpark. Do not requantize to Q4_K. | `decisions/20261124_dspark-and-nvfp4.md` |
| **Go EP steps 1–2** (2026-11-24, standing) | serving, gpu | Isaak A: second device + residency table. Flag off = today's behaviour. | `decisions/20261124_go-ep-step1-2.md` |
| **DSpark on the eager step** (2026-11-24, standing) | serving, gpu | Isaak A: spec verifies eagerly across the two devices; dual graphs later. Prefill one token per step under EP. | `decisions/20261124_ep-spec-eager.md` |
| **PCIe EP, not PP** (2026-11-24, superseded by D-20261124-04) | serving, gpu | Same-day: PP is back on the table. | `decisions/20261124_pcie-ep-not-pp.md` |
| **Target checkpoint set** (2026-11-25, standing) | scope, serving | These specific NVFP4 checkpoints define support per pack; Qwen3.5-9B/4B stay shapes only. | `decisions/20261125_target-checkpoints.md` |
| **Speed rulings delegated** (2026-11-29, standing) | qwen38, process | Owner delegated the remaining speed-vs-parity calls; gates stay exact; wire parked behind MMA, counters via differential A/B. | `decisions/20261129_speed-rulings-delegated.md` |
| **LFM3 eval GO, pack still gated** (2026-12-02, superseded-by:D-20261202-02) | lfm3, scope, gpu | Bench llama.cpp on the RTX 5060 Ti pair now; `arch/lfm3` build stays deferred to D-20261125-01 until the gap verdict. | `decisions/20261202_lfm3-eval-go.md` |
| **LFM3 pack GO, multi-quant** (2026-12-02, standing) | lfm3, scope, serving, gpu | Isaak A: build arch/lfm3 on the 2× RTX 5060 Ti pair; GGUF-first Q8_0+NVFP4 (no HF path); serving quant Q8_0 unless W4A16 ppl gate clears. | `decisions/20261202_lfm3-pack-go.md` |
| **Vision tower: host RAM by default, KV never degrades for it** (2026-12-04, standing) | vision, serving, gpu, capacity | Isaak: "NEVER K4V4" — tower weights live in pinned host RAM; a vision request borrows a device arena from a dedicated mempool and releases it; the ladder prices no reserve, 262k keeps Q8_0. `--vision-vram` opts into residency. Boot must not touch device VRAM for the tower: legacy malloc/free cycles fragment the CUDA-graph pool's VA (measured: instantiation OOMs at 2.2 GiB free). | `decisions/20261204_vision-tower-host-ram.md` |
| **GDN split ships as the default** (2026-12-04, standing) | qwen38, serving, gpu, spec | Isaak: `QWEN38_GDN_SPLIT` defaults ON, `=0` opts out. Measured +4.9% greedy tg @117k (49.3→51.7), +6.9% @8k, rounds/token 352→256. The gate battery then showed the flip also **fixes** a spec-vs-greedy divergence at 117k that the unsplit default carries (`first diverge: 5`), so the ties this was traded against did not exist. Supersedes D-20261203-02. | `decisions/20261204_gdn-split-default-on.md` |
| **GDN split stays opt-in** (2026-12-03, superseded by D-20261204-03) | qwen38, gpu, spec | Isaak A after the C battery: deep-window spec flips are re-rolls of the existing tie class (flag 0.003/0.12 vs default's own 0.037/0.23 at the same slots); +7.6-10.4% tg does not buy an ids-exact break. Superseded on the owner's flip ruling, and its premise measured backwards on head — the divergence is on the unsplit side. | `decisions/20261203_gdn-split-stays-opt-in.md` |
| **Spec gate tolerance-based** (2026-12-03, standing) | qwen35moe, gates, spec | Isaak Option 1: spec-arm ids may flip only at near-ties (flip-distance + rate become tracked metrics; margin breaks still FAIL); k=3 content-aware, prose@258k off. Bitwise-parity rejected — no engine ships it, and it taxes verify forever. | `decisions/20261203_spec-gate-tolerance-based.md` |
| **Next-tier prefill default ON** (2026-12-04, standing) | inkling, gpu, serving | Native sm_120a FP8 E4M3 dense + NVFP4 mxf4nvf4 MoE prefill ship default ON after the multi-slice real-model gate (KL 0.032, PPL unchanged, identical acceptance); BF16 paths stay behind env opt-out. | `decisions/20261204_next-tier-prefill-default-on.md` |
| **KS default-at-depth** (2026-12-04, standing; supersedes D-20261204-05 §4) | inkling, gpu, serving | Auto KS=2 at depth ≥128k (+18.7% served @250k; short depth bit-identical by construction, identical round/accept counts proven), KS=1 below, KS=4 dead; env tri-state 1=pin. | `decisions/20261204_ks-default-at-depth.md` |
| **Wave-3 levers stay opt-in** (2026-12-04, standing) | inkling, gpu, serving, spec | KS=1, BR=128, hop=f16 stay default: T1 clears its +5% plain bar (+13.34% @250k, 70-SM) but regresses served 8k/32k on the ids-class term; P1 fails the ptxas spill gate; P5 misses top-1 96.7% on both rigs (95.9% remote). Depth-gated KS is the follow-up. | `decisions/20261204_wave3-levers-stay-opt-in.md` |
| **Qwen4 NVFP4 first target; PLE host/NVMe** (2026-12-05, standing) | scope, serving, gpu, checkpoints | Isaak: `RadixArk/Qwen4-35B-A3B-NVFP4` (rev `7d83fac`) is a first target for a new `arch/qwen4` pack (qwen35moe derivative + QSA/GR/PLE); the 20.48 GB FP8 PLE table is host-resident on turbo and NVMe-mmap on supra, never VRAM; expert offload stays rejected (W-20261124-02). | `decisions/20261205_qwen4-nvfp4-first-target.md` |
| **Decode verdict re-ruled from T1** (2026-12-05, standing) | inkling, serving, spec, gpu | DSpark stays on at every depth — no ctx>128k plain switch; the depth gate picks the KS arm only. The ~106 tok/s "memory wall" counted M=8 verify expert bytes; plain M=1 is 1.84 GB/card-pair → 178 tok/s ceiling, measured 53% of peak. Supersedes R-20261203-03 §Physics. | `decisions/20261205_decode-verdict-re-rule.md` |
| **qwen35moe prefill quant default ON** (2026-12-04, standing) | qwen35moe, gates, numerics, serving | Isaak record-and-tolerance: FP8MMA + FP4 stay default ON (code already shipped them ON with no ruling on record); the chunk-vs-token contract becomes a stated tolerance like FP4's, backed by one multi-slice quality gate. Re-banking the ids anchors is rejected as a self-consistent oracle. Supersedes P5a's "ship default-OFF"; closes todo/20261202 item 3's ruling half. | `decisions/20261204_qwen35moe-prefill-quant-default-on.md` |
| **qwen35moe KV 4-bit boundary** (2026-12-07, standing; re-scoped by D-20261207-10: scalar formats only — trellis-coded KV is a distinct class admitted to proposal per pack, quality gate arbitrates) | qwen35moe, serving, quality | Isaak: main KV NEVER goes to 4 bits for this model — the sanctioned 4-bit surface is the MTP DRAFTER cache only (NVFP4 drafter KV; draft-side loss is absorbed by verify, ids-safe by construction). DFlash2 for qwen35moe retired: no Qwen3.6 DFlash2 checkpoint exists on either host (RadixArk's is Qwen4-only) and every past MTP-vs-Dflash trial on this model + agentic coding favored MTP. | `reviews/20261207_qwen35moe-ludicrous-lever-map.md` §4/§5/§5' |
| **Both topologies first-class; llama rows on both** (2026-12-07, standing) | serving, hardware, scope | Isaak: the X570 class (CPU-direct + chipset x4 — mainstream consumer, turbo) and the X870E class (Gen5 x8/x8, supra) are BOTH required targets; identical cards per box, swapping is moot. Wire-asymmetry hiding is a product feature (PR-2b re-motivated); every speed claim carries llama.cpp rows from both hosts with the topology named. | `decisions/20261207_both-topologies-first-class.md` |
| **No TP on non-bifurcated topologies** (2026-12-08, standing after the EP experiment) | serving, hardware, scope | Isaak, three times: turbo-class (chipset x4) must NEVER run allreduce TP — the x4 wire tax is permanent (TP-turbo loses pp to llama layer-split below ~45k). Turbo profile = LAYER MODE, primary pinned GPU1=x16 (headless box, auto rule a no-op). The inkling-EP amendment was measured and REJECTED for qwen35moe tonight (EP pp 2377 / tg 98.5 vs TP 3126 / 159 — full dense on the primary per token; inkling's small dense doesn't transfer). The unsloth export now RUNS layer/ep (guard was an engine gap, fixed + bitwise-gated); the open turbo work is the 238 MiB fit at 262k and spec-on-layer (Phase 4 step 5). 2b-4 deferred-consume demoted (~1% on the only TP-allowed class). | `decisions/20261208_no-tp-on-non-bifurcated-topologies.md` |
| **Distribution, not max-abs** (2026-12-07, standing) | nemotron_h, testing, gates | Whole-model contract tests gate on output-distribution relrms plus argmax/top-k; max-abs on a 131k vocab is a diagnostic. | `decisions/20261207_distribution-not-max-abs.md` |
| **SealKV wave funded — inkling, seal4 first** (2026-12-07, standing) | inkling, serving, capacity, scope | Isaak: fund the port; inkling arch first; ship seal4 (K4V4, b-parameterized codec so seal2/3/42 are instantiations) flag-gated until the quality battery is green — fp8 default stays. | `decisions/20261207_seal-wave-funded.md` |
| **4-bit KV boundary re-scoped to scalar** (2026-12-07, standing; narrows the 2026-12-07 qwen35moe boundary + W-20261204-01 class) | qwen35moe, serving, quality, gates | Scalar 4-bit KV stays forbidden for main caches; trellis-coded (CPTC/SealKV) is a distinct class admitted to proposal per pack — the standing PPL/KL+ids+spec-violation battery arbitrates, published Qwen3 evidence does not. | `decisions/20261207_kv-4bit-scalar-scope.md` |
| **qwen4_fast copyables: C2 funded as PR-5f** (2026-12-07, standing) | qwen4, gpu, serving | Isaak funds the jmeans-MXFP6 exact-argmax lm_head (Cauchy-Schwarz pruned scan + ~22 exact BF16 survivors, Apache-2.0 port from chenwainuo/qwen4_fast) as qwen4 PR-5f; C1/C3/C4/C5/C6 fold into PR-5c-ii/5d/5e. Fork note: a later offline-dense-fp8 checkpoint supersedes PR-5f for serving (it deletes the BF16 head table survivors need). | `decisions/20261207_qwen4fast-funded.md` |
| **Cross-pack PDL port funded — qwen4 first** (2026-12-08, standing) | qwen4, qwen35moe, qwen38, nemotron_h, gpu, serving | Isaak funds R-20261208-01 §2A: PDL chains land per pack, qwen4 gr+qsa first (pack-local wrappers, zero collision with live claims), then shared gemv variants behind qwen4-mtp's release; default OFF behind QWEN4_PDL; det2-P3 already cleared the graph-capture determinism objection. | `decisions/20261208_pdl-port-funded.md` |
| **jmeans head port funded — qwen35moe first, inkling second** (2026-12-08, standing) | qwen35moe, inkling, qwen4, serving, gpu | Isaak funds T-20261208-02 half B (P-20261208-02): shared home kernels/lmhead/ (extraction landed), qwen35moe byte-portable at 2048 behind QWEN35MOE_LM_JMEANS once decoder.cu releases; inkling needs the 2304 layout + its own exact-order ruling; qwen38/nemotron conditional on an anchor flip. | `decisions/20261208_jmeans-head-port-funded.md` |
