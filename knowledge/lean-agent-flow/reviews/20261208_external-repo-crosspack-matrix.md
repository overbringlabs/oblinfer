---
id: R-20261208-01
date: 2026-12-08
status: standing
areas: [serving, gpu, process, qwen4, qwen35moe, qwen38, inkling, nemotron_h, lfm3]
source: Isaak 2026-12-08 — "do we have everything applicable from the reference repos in ~/github for
  LUDICROUS pp+tg on supra AND turbo, across all packs — qwen4, qwen35moe, qwen38, inkling, nemotron,
  lfm3?" Full `~/github` inventory (remotes + tree reads) + per-pack grep of native/src/arch/**. Every
  status below is grep-verified against the live tree this session, not inherited from the source reviews.
question: Which external-engine levers are landed / folded-but-unbuilt / un-folded, PER PACK — and where
  are the coverage gaps for the LUDICROUS push on the 2x16 GB topologies.
---

# External-repo coverage x pack matrix (LUDICROUS pp/tg audit)

## 0. Inventory: what `~/github` actually contains (relevance triage)

| repo | remote | what it is | pp/tg quarry? | mined? |
|---|---|---|---|---|
| qwen4_fast | chenwainuo | Qwen4-35B NVFP4+DFlash2 engine, sm_120a/86/89 | YES | **R-20261207-05** ✓ |
| qwengine | satellitedown | Qwen4-35B NVFP4 engine, 5090 | YES | **R-20261206-01** ✓ |
| QEngine | bpx03 | Qwen4 + Flash-Next, TP2/D3, no-P2P | YES | **R-20261206-01** ✓ |
| seppia | sfumato-ai | multi-model engine (XGrammar, kv-grow, MoE-LRU) | YES | **R-20261207-04** ✓ |
| basinkv | zellige-ai | trellis/SealKV + OKVP park tiers | YES | **R-20261207-04** ✓ |
| maya-inkling-mini | waseigo | multi-model Strata EP engine (GLM/DS/Qwen/Hy4/ik2) | YES | **PARTIAL** — only the 2026-11-24 two-GPU explore, no lever map |
| inkling-2-mini-abliterated-ingine | waseigo | oblinfer's ancestor fork | self | n/a (this tree) |
| ks-4src | (no remote) | README self-titles "oblinfer", fork of ingine | **self** — it is us | n/a |
| llama.cpp | (~/git, not ~/github) | the absolute basement bar | baseline, not quarry | rows in every gate (D-20261207-03) |
| nvdriver | QuixiAI | Rust reimpl of the NVIDIA UVM/driver (BAR1, dmabuf_p2p, GSP) | INDIRECT | NOT mined — see §4 |
| whisper.cpp | ggml-org | ASR on ggml | marginal (quant kernels only) | no |
| ARTEX | BaaRai | Next.js/Go pentest proxy UI ("openai-compatible" is a client) | NO | — |
| Longshot | MagicBeanDev | Rust/Vulkan Zelda renderer | NO | — |
| rea | morluto | Rust Mach-O/binary evidence CLI | NO | — |
| moon_scan(1) | leandros-i4g | Elixir/Phoenix + three.js AR geo | NO | — |
| VibeVoice / Zelda-OOT-Port / plover / nanorc / yggdrasil-go / llama-swap / Elixir libs (ecto*, ex_aws, prawn_ex, swoosh, websockex, slidex) | — | TTS, game, steno, editor configs, mesh net, serving router, web/PDF/email | NO | — |

**Repo-coverage verdict:** the six real inference engines are all mined into reviews. Two gaps: **Maya
has no dedicated lever map** (only the reverse-engineering "why ingine beats Maya" plan — the forward
direction, "what Maya does that would help the OTHER packs", was never extracted), and **nvdriver is
untriaged** (not an inference engine, but its BAR1-resize + dmabuf-P2P work is the driver substrate our
no-P2P hop routes around — see §4). Everything else in ~/github is correctly out of scope for pp/tg.

## 1. Cross-pack lever matrix — the real answer

Statuses are grep-verified on the live tree today: **LANDED** (in use), **FOLDED** (written into a plan's
PR rows but not built), **OPEN** (valuable for that pack, not yet folded anywhere), **N/A** (shape/mode
makes it moot).

| lever (source) | inkling | qwen35moe | qwen38 | qwen4 | nemotron_h | lfm3 |
|---|---|---|---|---|---|---|
| **PDL chain** (qwengine/Maya; ingine-invented) | LANDED (`common/pdl.cuh`, gemv/mix/router/moe/draft/attn) | **OPEN** (0 hits) | **OPEN** (0 hits) | **OPEN** (0 hits) | **OPEN** (0 hits) | LANDED (`q8_gemv.cu`) |
| **jmeans-MXFP6 exact-argmax head** (qwen4_fast) | OPEN* (V=201024 bf16/FP8 unembed) | OPEN (V=151936, bf16/fp8 head, mem-bound) | N/A-ish (head is `nvfp4_gemv`, already sub-BW; exact variant only if anchor flips) | LANDED (6bc9b38) | N/A-ish (head `nvfp4_gemv`) | N/A (1.7B head, not the wall) |
| **wave-fit grid (SM multiples) + STACK:0 audit** (qwen4_fast C3) | FOLDED-ish? not gated | **OPEN** (no build-gate) | **OPEN** | FOLDED (PR-5c-ii rows) | OPEN | OPEN |
| **TC split-KV drafter context-attention** (qwen4_fast C6 / QEngine DFlash) | OPEN (DSpark draft attn at depth) | OPEN (MTP attn) | OPEN (MTP attn) | FOLDED (PR-5d) | OPEN (DFlash attn) | N/A (no drafter) |
| **wide verify T=8..128 + batched target fwd** (qwen4_fast C7) | LANDED (spec M paths) | LANDED (`batch_attn`/`batch_gdn`) | LANDED (`step_batch`/batch) | FOLDED (PR-5d step_batch) | LANDED (`m[2..8]` fwd) | N/A |
| **FP16-TC MoE > BF16-accumulate** (qwen4_fast C1, quality+speed) | OPEN (moe.cu is bf16 mma) | OPEN (moe bf16/fp16 mma; prefill tile has mma-f16 already) | OPEN | FOLDED (PR-5e prior) | OPEN | N/A (Q8/NVFP4 gemv) |
| **df_vocab draft-vocab trim** (qwen4_fast C6) | OPEN | OPEN | OPEN | FOLDED (PR-5d) | OPEN | N/A |
| **hybrid 4-gram+drafter, AIMD width** (qwen4_fast iq) | LANDED (DSpark/lookup/markov) | partial (MTP) | partial (MTP) | OPEN (post-5d) | OPEN (post-DFlash) | N/A |
| **order-key top-8 / slot_mask dedup / interleaved w13 / L2 no-alloc** (qwengine) | LANDED (moe.cu) | LANDED | n/a (dense) | FOLDED (R-20261206 §3.4) | n/a (mamba+routing) | n/a |
| **graph-safe splitmix RNG + order-key sampling** (qwengine) | (head::sample exists) | OPEN | OPEN | OPEN | OPEN | OPEN |
| **topology_signature graph guard** (qwengine) | n/a | n/a | (decode_graph.cu exists) | FOLDED (R §3.7) | n/a | n/a |
| **hugepage/NUMA exchange + word-tagged collectives + start-up comm calib** (QEngine/qwengine) | (collective exists) | OPEN | OPEN | FOLDED (R §3.7) | OPEN | n/a |
| **SealKV 4-bit KV / kv-grow / XGrammar** (basinkv/seppia) | LANDED-wave (funded) | OPEN | OPEN | OPEN | OPEN | OPEN |
| **double-PLE / LoopCD** | LANDED | LANDED | LANDED | LANDED (folded) | n/a | n/a |

`*` inkling keeps FP8 head by default (the "FP8 dense" serving profile); jmeans would REPLACE it with a
strictly-exact head at ~equal cost — worth a look because inkling's ids anchor is the tightest in the repo.

## 2. The headline finding

The per-pack LUDICROUS lever maps (R-20261201-02, R-20261204-02/03, R-20261207-02/03) each independently
re-derived PDL, batched-verify, head-quant, and KV-bandwidth for their OWN pack, but nothing ever built
the **union**: which single landed-in-one-pack lever is unbuilt-in-another. The matrix above is that union.
Two levers stand out as pure upside because they are ALREADY PROVEN IN-TREE and just need porting, not
research:

1. **PDL is landed in inkling + lfm3 only.** inkling's own two-GPU exploration called PDL the #1 structural
   win ("kernel N+1 fetches weights while N computes"). qwen35moe, qwen38, nemotron_h have ZERO
   griddepcontrol usage. `core/pdl.cuh` already exports the helper. This is decode-launch-latency on the
   dependency-serialized 40-layer step — the exact thing that made qwen4's graph ~5% and left it
   GPU-bound. Porting inkling's PDL discipline to the other packs is a known-good, cross-cutting tg lever.
   **Highest-confidence gap.** Safety note (verified, not assumed): det2's P3 probe (build-p3, PDL off +
   KS=2 flat-grid) **falsified** programmatic edges as a nondeterminism mechanism — det2's own verdict
   "the programmatic-edge class is NOT the mechanism", the divergence survived every PDL edge being
   removed (`plans/20261204_det2-probe-plan.md` §P3, :295/:653). So PDL-under-graph-capture is cleared for
   the determinism contract that gates these ports; what det2 actually chased was elsewhere (host/device
   object reuse). (Agent 4043137's audit relayed P3 as "graph-edge semantics ARE the mechanism" — inverted
   against the plan; corrected here rather than inherited.)

2. **The big-Vocab head wall is solved for qwen4 only.** qwen35moe (V=151,936 bf16 head) and inkling
   (V=201,024) still read ~0.8–1.0 GB/token at B=1 decode — the same wall PR-5f just deleted on qwen4
   (1.94x B=1, exact). qwen38/nemotron already use `nvfp4_gemv` for the head (bandwidth already cut), so
   for them jmeans only matters if a pinned anchor flips. **qwen35moe is the prime next target.**

## 3. What genuinely has no more external quarry

For the levers above, the external engines have given everything they have — the remaining work is
in-tree porting (PDL from inkling) and the per-pack build of already-folded PR rows (qwen4 PR-5c-ii/d/e).
New external repos would not add levers the six mined engines don't already cover, EXCEPT the two gaps
in §4.

## 4. The two coverage gaps to close

- **Maya forward-mine (§0):** we mined "why ingine beats Maya" but never "what Maya's Strata multi-model
  engine does for pp that our packs don't" — Maya reaches ~3000 pp tok/s claims on weaker cards. One
  read-only pass over `maya-inkling-mini/src/` for prefill-batching and KV-residency ideas, mapped to the
  non-inkling packs. Trigger: next pp deficit on any pack.
- **nvdriver triage (§0):** not an inference engine, but a from-scratch Rust NVIDIA driver with
  `dmabuf_p2p.c`, BAR1-resize services, and UVM work. Our whole no-P2P hop problem (pinned bounce, the
  resize-bar1 unit) is a symptom of what this driver layer implements. A cheap read could tell us whether
  BAR1/dmabuf P2P is achievable on our GeForce pair (the drivers refuse stock P2P) — that is a POTENTIALLY
  LUDICROUS lever (kills the hop tax entirely) if the hardware path exists. **Low probability, high
  impact; triage before writing it off.**

## 5. Actions

1. **TODO T-20261208-02** (filed): cross-pack PDL port + jmeans-head port to qwen35moe/inkling — the two
   proven-in-tree, unbuilt-elsewhere levers. Per-pack PR rows to be added to each pack's plan on pickup.
2. **Maya + nvdriver** get one-line TODO rows (§4) — triage, not build.
3. No new repo clones needed for pp/tg coverage; the six engines + Maya + baseline cover the space.

This is the honest "do we have everything": **repos, yes (modulo Maya/nvdriver triage); application, not
yet** — the union of levers had never been computed per-pack until this matrix.
