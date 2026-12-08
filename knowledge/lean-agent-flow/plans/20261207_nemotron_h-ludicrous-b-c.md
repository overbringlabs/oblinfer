---
id: P-20261207-04
date: 2026-12-07
status: open — awaiting the operator's funding call and the two open questions in §7; amended
  2026-12-07 with both hosts (supra x8/x8, turbo x4+x8) and the topology ruling
areas: [nemotron_h, serving, gpu, attention, moe, spec, hardware]
question: How do we get pp AND tg at 258048 past llama.cpp on BOTH hosts instead of behind it,
  given that the depth wall is attention, the shallow wall is launch overhead, and the two boxes
  have different fabrics and therefore different affordable topologies?
---

# Ludicrous at depth: B and C

## 0. What this implements

The two scopes named on 2026-12-07, "B" and "C" of the depth conversation, ordered by the ranking in
**R-20261207-03 §7**. A (the tiled attention) is not separable from B in practice — it is B1-B3 here —
so this plan also carries it.

**Scope note (amended 2026-12-07):** the bar is *both hosts*. supra is 2x 5070 Ti on PCIe 5.0 x8/x8;
turbo is 2x 5060 Ti on Gen4 **x4 + x8**, so the two boxes have different floors and a different
affordable topology (§1b/§1c). Everything is measured per host, and the topology ruling (B0) is what
makes the EP arm legitimate on one and forbidden on the other.

Ground: **R-20261207-03** (`reviews/20261207_nemotron_h-depth-anatomy.md`). Every number below that
is marked [M] is measured there; [D] is derived and the derivation is shown. This plan supersedes the
ordering in P-20261204-02 §4, not its contents.

## 1. The two walls, in one paragraph each

**Depth (pp and tg both).** The prefill and decode attention kernels are the same naive structure:
one block, one query, the KV loop serial with a `__syncthreads()` per position, no K/V staging, no
query tiling, no split-K. Decode grows at a measured **1.89 us per context position**, which puts
258048 at **~2 tok/s** against llama.cpp's **48** [M/D]. Prefill attention at n=1000 costs 20.0 ms a
layer against a 4.6 ms traffic floor [M] and needs 2000x less traffic if tiled [D]. Nothing else in
the model depends on context, so this is the entire depth problem.

**Shallow context.** A decode token is **~850 kernel launches**, 23 host `cudaStreamSynchronize`
calls in `moe_step` to read routed ids, and one 993 KB logits D2H plus a full sync in `step()` [M].
At 1024 ctx that is ~5 ms of a 12.1 ms token with only ~7 ms of kernel time, against a weight floor
of 0.59 ms [M/D]. It is a launch-latency problem, not a bandwidth problem.

## 1b. Two hosts, two different machines [M]

Every bar in this plan is **per host**, because the hosts are not the same class of box:

| | **supra** (`192.168.88.14`) | **turbo** (`turbo.local`) |
|---|---|---|
| GPUs | 2x RTX 5070 Ti, 70 SM, 16 GB, 896 GB/s each | 2x RTX 5060 Ti, 60 SM, 16 GB, 448 GB/s each |
| pair aggregate | **1.79 TB/s** | **0.90 TB/s** |
| link | PCIe 5.0 **x8 + x8**, ~32 GB/s each direction, no P2P | Gen4 **x4** (GPU0, behind the X570 chipset) + Gen4 **x8** (GPU1), ~8 / 16 GB/s, no P2P (C-20261207-01) |
| host RAM | 16 GB | 62 GB |

Depth floors from the same arithmetic (weights 1.05 GB + fp8 KV 396 MB at 258048):

| host | weights | KV | floor | ceiling |
|---|---|---|---|---|
| supra | 0.59 ms | 0.22 ms | **0.81 ms** | ~1230 tok/s |
| turbo | 1.17 ms | 0.44 ms | **1.61 ms** | ~620 tok/s |

So "far surpass llama.cpp" is a ratio measured on the same host, and the absolute number behind
that ratio is 2x lower on turbo. A supra row never stands in for a turbo row.

## 1c. What llama.cpp cannot do, and what the x4 slot forbids [M/D]

llama.cpp has exactly one multi-GPU mode for this: `-sm layer`, a contiguous two-span cut. That is
what we do today (`placement.cpp`: one `cut`, hidden row hops once per token). It means **one card
computes at a time** and each token pays the full 1.05 GB weight stream at *one* card's bandwidth.
No tensor split (needs a per-layer all-reduce), no expert split (needs device-side dispatch), no
chunk pipelining across cards. That is the structure behind its 48 tok/s at depth.

Our edge, if a round can be afforded:
- **EP (23 MoE layers) or TP (all 52)**: both cards stream weights in the same wall-clock interval,
  so the depth decode floor halves (supra 1.17 -> 0.81 ms including KV).
- **Chunk pipelining (prefill)**: span A runs chunk `k` while span B runs `k-1`, so both cards'
  tensor cores are busy on one long prompt. Without it a 258048 prefill uses one card per layer,
  i.e. 50% of the pair, which is a hard ceiling on pp no kernel tuning can pass.

The price is a round per layer **on the critical path**, with no batch to hide it at decode. Measured
in-tree round costs, which the topology ruling must use instead of intuition:

| case | cost |
|---|---|
| supra, serialized host-staged hop (inkling, no P2P) | **27.1 us** per hop |
| supra, pipelined rounds at depth (qwen35moe: 0.36-0.43 ms wire per token over ~160 rounds) | **~2.5 us** each |
| turbo, pack on the x4 side vs x8 | **2.1x slower** (0.70 vs 0.33 ms per 4 MB) |
| turbo, consequence at depth (qwen35moe one-sided wait) | **~50 ms/block** |
| **B0 measured, supra staged 32 KB round (idle / busy neighbour)** | **10.9 / 9.8 us** p50 (p99 14.0 / 15.9) |
| **B0 measured, turbo staged 32 KB round (idle / busy neighbour)** | **20.7 / 20.3 us** p50 (p99 33.2 / 33.7) |
| B0 measured, round cost vs payload | 6.9/6.4/10.9/12.6 us at 4/16/32/64 KB (supra); flat against a busy neighbour |

Budget check against the two floors:

| design | rounds/token | supra cost | turbo cost |
|---|---|---|---|
| span split (today, llama's only mode) | 1 | 0.03 ms | 0.03 ms |
| EP on the 23 MoE layers | 23 | 0.06-0.19 ms | 0.12-0.38 ms |
| TP=2 on all 52 layers | 104 | 0.26-0.86 ms | 0.52-1.7 ms |
| floor to beat | — | 0.81 ms | 1.61 ms |

Ruling (B0 has now measured it, `tools/nemotron_h/reports/20261207_fabric_probe.md`):

1. **The baseline is the shipping span split, not the idealized floor.** B0's first draft compared
   EP+rounds against the 0.81 ms round-free floor and read the round as a regression; the design it
   has to beat is span at **1.17 ms** (supra) and **2.78 ms** (turbo: 2.34 weight + 0.44 KV, one card
   streaming). Against that baseline:
   - supra: EP = 0.81 + 23 x 10.9 us = **1.06 ms** (943 tok/s) vs span 1.17 ms (854) -> **EP +10 %**.
   - turbo: EP = 1.61 + 23 x 20.7 us = **2.09 ms** (478) vs span 2.78 ms (360) -> **EP +26 %**.
2. **The round only has to clear its own threshold**, which is (span - EP floor) / 23: **15.6 us** on
   supra and **50 us** on turbo. Measured staged rounds are 10.9 / 20.7 us, i.e. 30 % / 59 % of the
   threshold. What would flip it is the in-tree serialized hop (27.1 us), which is why B7 must use the
   ring, not the staged arm: a zero-copy ring round priced 5.4 us at 8 KB on lancer and has not been
   run on these two hosts - that is B7's first step.
3. **EP is the depth lever on both hosts; TP stays prefill-only** (104 rounds x 10.9 us = 1.13 ms on
   supra is over the whole 0.81 ms floor, and 2.15 ms on turbo).
4. **Both cards are 16 GB, so span split is mandatory either way** - EP is a placement over the same
   split, not a replacement for it.
3. Topology is chosen by a probe of the actual link (`pcie.link.width` + a staged 32 KB round), never
   by hostname, and every arm is a **placement flag over one kernel set** (C2), never a second copy
   of the kernels.
5. No design may put more than ~24 serialized rounds on the decode critical path.

## 2. Bars

Measured by T0a/T0b before anything is built; until then these are derived and must not be claimed.
Both hosts run the same ratio targets, and each row is compared to llama.cpp **on that host**.

| row | supra target | turbo target | what must be true | ceiling check |
|---|---|---|---|---|
| tg spec0 @258048 | >= 2.0x llama-supra (**146.9 measured by T0a**, not the assumed 48) | >= 2.0x llama-turbo (T0b) | split-K decode (B1) + EP or grouped GEMV (C2/B7) | supra 1230, turbo 620 tok/s |
| tg spec1 @258048 | >= 2.0x llama-supra, and >= 1.3x our spec0 | same, vs turbo | batched verify (C4), which needs C2 | as above |
| pp @258048 | >= 1.5x llama-supra (~1900) | >= 1.5x llama-turbo (T0b) | MMA attention (B3) + batched projections (C1/C2) + both cards busy (B6 or B7-TP) | 3-8k tok/s [D] |
| no regression | 1024 pp and tg both up | same | C3 + B4 | — |
| host parity | either host's default topology must not be slower than span split **on that host** | — | B7 ruling | — |


Gates that must stay green at every task, without exception: `kernels_nemotron_h_{attn,moe,mamba}`,
`model_nemotron_h_spec_round`, `model_nemotron_h_prefill` (chunked == step logits), the fp32
per-layer reference (`tools/nemotron_h/ref_layer.py`) at l=1/5/12/19/26, and `parity.sh` rows
byte-comparable ids at 1024.

## 3. Order, and why

    T0a/T0b (bars on supra and turbo) + B0 (fabric probe -> topology ruling) .... B0 LANDED
     |-- G0 chunked==step gate .................................... CLOSED 2026-12-07 (d5f14fa)
     |-- B1 split-K decode ........................ LANDED 2026-12-07 (a9455ff)
     |-- B2 tiled prefill (FFMA) -> B3 (MMA) ...... depth pp on one card's math
     |-- B6 chunk pipelining ...................... depth pp on both cards (no TP)
     |-- C1 batched mamba/MoE projections -> C2 grouped expert GEMM (EP-aware layout)
     |                                        \\-> C4 batched verify (N8)
     |                                        \\-> B7 EP arm (supra only, by B0)
     \\-- C3 device dispatch -> B4 CUDA graphs
                              \\-> B5 device argmax (independent, do it opportunistically)

Dependencies that are real, and are the reason this is not five parallel lanes:
- **B7 needs B0 + C2.** EP is a placement flag over the grouped kernels, gated on a measured round
  cost, and it is the only route to the supra depth-decode floor (both cards streaming at once).
- **B6 needs B2.** Pipelining a bad kernel just runs two bad kernels concurrently; B2/B3 first, then
  overlap the spans.
- **C4 needs C2.** Batched verify needs a chunked forward that emits per-row logits, which is C2's
  grouped MoE plus a per-row head. `spec_round.h` is serial *by contract* (early rejection), so no
  amount of host cleverness replaces it.
- **B4 needs C3.** A CUDA graph cannot capture `moe_step`'s host sync. Capturing per-layer segments
  around it was considered and rejected: 23 graphs per token with 23 syncs between them is what we
  already have.
- **B3 needs B2.** Same tiling, different inner loop; B2 is the numerics anchor that lets B3 be
  judged on tolerance instead of on a rewrite.

## 3b. What each host ends up with

| | supra (x8/x8) | turbo (x4 + x8) |
|---|---|---|
| decode topology | EP on the 23 MoE layers (B7) if B0 allows; else span split | **span split**, 1 hop/token |
| prefill topology | chunk pipelining (B6), TP=2 arm under B7 | chunk pipelining, no TP |
| KV | fp8, 3 attention layers per span | same |
| expected tg @258048 | 100-300 tok/s vs llama 48 | T0b ratio, likely lower absolute |
| expected pp @258048 | both cards busy: 3-8k tok/s | same, ~2x lower |

## 4. Files

| file | responsibility |
|---|---|
| `kernels/attn/decode_split.cu/.h` (new) | split-K decode: `SplitState` partials + combine; reuses `kv_fp8.cuh` |
| `kernels/attn/decode_attn.cu` (modify) | keep the single-pass kernel as the `splits == 1` path and the oracle |
| `kernels/attn/prefill_flash.cu/.h` (new) | query-tiled causal prefill; FFMA and BF16-MMA inner loops |
| `kernels/attn/prefill_attn.cu` (modify) | keep the naive kernel, used below a row threshold and as the test oracle |
| `kernels/moe/experts.cu/.h` (modify) | grouped path: one launch per layer per chunk, per-token batched GEMV for decode |
| `kernels/moe/grouped.cu/.h` (new) | NVFP4 grouped expert GEMM over `[rows, expert-sorted]` and its decode sibling |
| `kernels/mamba/mamba.cu` (modify) | batched projections for a chunk; the scan stays serial |
| `kernels/quant/gemv.cu/.h` (modify) | `nvfp4_gemv_argmax` gets a per-row-logits sibling for C4 |
| `model/decoder.cu/.h` (modify) | device ids (C3), graph capture (B4), argmax-only step (B5), per-layer EP partial return (B7) |
| `model/placement.cpp` (modify) | the `cut` becomes a topology: span cut only, or EP expert ranges for the 23 MoE layers + a span cut for mamba/attention |
| `kernels/moe/grouped.cu/.h` | `expert_begin/expert_end` per span, so EP is a flag over one kernel set |
| `tools/nemotron_h/fabric_probe.cu/.sh` (new) | staged-round latency and bytes per host at 4/16/32/64 KB, both directions, plus `pcie.link.*` under load; prints the topology ruling B0 consumes |
| `model/prefill.cu` (modify) | emit per-row logits when asked (C4) |
| `model/spec_round.h` (modify) | batched verify entry point beside the serial one |
| `tests/kernels/test_nemotron_h_attn.cpp` (modify) | split-K and tiled-prefill oracles |
| `tests/kernels/test_nemotron_h_moe.cpp` (modify) | grouped-path oracle at E=128/304/496 |
| `tests/model/test_nemotron_h_prefill.cpp` (modify) | chunk == step under every new path |
| `tests/model/test_nemotron_h_spec_round.cpp` (modify) | batched verify equals the serial contract |

## 5. Global constraints (from AGENTS.md and the checkpoint record)

- Two GPUs, no P2P, 16 GB each. No single-GPU load, no CPU expert offload, no P2P assumption.
- **Hosts differ and the plan is per host:** supra 2x 5070 Ti (70 SM, 896 GB/s) PCIe **5.0 x8/x8**,
  16 GB host RAM; turbo 2x 5060 Ti (60 SM, 448 GB/s) PCIe **4.0 x4 (GPU0) + x8 (GPU1)**, 62 GB host
  RAM, GPU0 behind the X570 chipset (C-20261207-01). A row measured on one host is not a bar on the
  other.
- **No TP/EP on turbo** without a B0 measurement of the 32 KB round; the x4 side is 2:1 asymmetric
  and qwen35moe's one-sided wait there measured ~50 ms/block.
- One kernel set, topology as a placement flag. A second copy of the GEMMs for EP is out of scope.
- Keep native NVFP4 experts and MXFP8/FP8 dense weights. No re-quantisation of the checkpoint.
- `sm_120a` only. Position arithmetic is `int64_t` end to end.
- Never stage foreign paths. `git add` by explicit path only.
- Do not port qwen38's A-resident tile residency or inkling's hop-byte compaction.
- llama-swap outranks every run; the only sanctioned unload is `curl -s http://localhost:8935/unload`.
- One GPU window per run, `flock /tmp/supra-gpu.lock`, free-VRAM wait before each.

## 6. Review focus

The failure modes this work is most likely to produce, most likely first. Each gets a test in the
task that owns the code.

1. **A cache row is read under a different scale than it was written with.** fp8 KV has one scale per
   tensor, and the split-K partials are combined after scaling; a split that scales twice is silently
   ~1% wrong.
2. **Causal boundary drift.** The naive kernel stops at `prior + row + 1`; a tile must mask the
   in-chunk positions above the diagonal and nothing else. Off-by-one here costs a single token of
   context and no test would notice unless the oracle is exact.
3. **Log-sum-exp merge with a partial that saw no positions**, or with `m` at `-1e30`, producing a
   NaN that only appears at split boundaries that are not multiples of the tile.
4. **An expert's grouped slot running out of order**, so a token's routed contribution is applied with
   another expert's weight. The existing kernel test catches this at E=128/304/496 and must keep
   catching it in the grouped path.
5. **The graph capture swallowing a host-side buffer that changes per token**, giving a replay that
   reads the previous token's ids. `model_nemotron_h_prefill` and the ids anchor are the guard.
6. **A topology arm engaging on the wrong host**, or a pipeline where chunk `k+1`'s KV write races
   chunk `k`'s read. Both are silent: the first is a 2:1 asymmetric link making a symmetric design
   slow, the second is a one-token difference at a chunk boundary. The probe guard (B7 Step 3) and
   the pipelined ids anchor (B6 Step 1) are the tests, and they must exist before either flag is on.
7. **A per-layer round quietly becoming the default** because it won 5% on one host at one depth.
   Round cost is a measured constant; the ruling in §1c is the record, and §10 forbids the default.

## 7. Two open questions (block the tasks named, nothing else)

**Q1 — the qwen38 collision.** `qwen38/kernels/prefill/prefill_gemm.cu` already contains a native
Blackwell NVFP4 tensor-core prefill GEMM (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`)
whose block-scale layout is *exactly* the one our experts carry, plus an FP8 QMMA sibling for the
mamba projections. The standing constraint says "do not port qwen38's A-resident tile rewrite". Read
strictly, that forbids reusing this file too. Two readings:

- **Q1a (recommended):** the ban is on the A-resident *dense* residency scheme
  (`prefill_tile.cuh` and the GEMM that consumes it); this is a separate prefill kernel file and
  retargeting it is in the spirit of "retarget a measured kernel, do not invent one".
- **Q1b:** the ban is on the pack, in which case C1/C2 build from `inkling/kernels/prefill/wgemm.cu`
  + `moe.cu` instead (also native `mxf4nvf4`, other geometry, ~20% more retuning).

Both are ~equal work; Q1a is cheaper by the tuning already done on our exact block-scale layout.
**Nothing in C1/C2 starts until this is answered.**

**Q2 — is the flag-day acceptable for `moe_step`?** C3 removes the host id read, which changes
`moe_step`'s signature (no `cudaStreamSynchronize`, ids no longer read back). The kernel test calls it
today with host-visible ids. Options: keep both entry points (a device path beside the host path,
2x the maintenance for one release), or one entry point and rewrite the test's oracle to read ids
from device memory. **Recommended: one entry point**, because a second path is how the grouped GEMM
ends up gated on the wrong one.

## 8. Tasks

Status table — rewrite the row when a task's state changes; the body below carries the detail.

| task | state | evidence |
|---|---|---|
| T0a/T0b | open | no 258048 row on either host yet |
| B0 | **LANDED** 2026-12-07 | 32 KB round 10.9 us supra / 20.7 turbo; EP = +10 % on supra (1.06 vs 1.17 ms) but NOT enabled; span split stays until B7's ring round is measured (`reports/20261207_fabric_probe.md`) |
| G0 | **CLOSED** `d5f14fa` | not a defect: kernel seed 1.6e-6, x10/attention-layer amplification; gate is now relrms+top-8+argmax |
| B1 | **LANDED** `a9455ff` | 1024 82.2->96.3, 8192 39.2->88.0, 32768 14.0->67.6 tok/s; split==fused <= 3.6e-7 |
| B2, B3, B6 | open | G0 closed, so B3 may use the chunked==step gate |
| B7 | **OPEN, re-priced by B0** | EP = 1.06 ms vs span 1.17 ms on supra (+10 %), not enabled; first step is a ring round measurement, not the staged arm |
| C1, C2, C3, B4, B5, C4 | open | — |

Each task ends in a commit with its gate output in the message. Times are agent-hours on supra with
the checkout already synced; they exclude waiting for a GPU window.

---

### T0 — Measure the bars on both hosts

**Files:** `tools/nemotron_h/parity.sh` (no change expected), `tools/nemotron_h/reports/*.json`,
`knowledge/lean-agent-flow/plans/20261207_nemotron_h-depth-bars.md` (new, the eight rows), plus a
nemotron build tree on turbo (`/home/tisaak/work/ob-nh`, synced from this checkout).

- [ ] **T0a (supra)** — run the four rows with `tools/nemotron_h/parity.sh`: `llama light 258048 0`,
      `llama light 258048 1`, `oblinfer light 258048 0`, `oblinfer light 258048 1`. Expect the
      oblinfer spec0 decode row near 2 tok/s; above 10 invalidates R-20261207-03 §1 and must be
      investigated before any task starts.
- [ ] **T0b (turbo)** — stand up the same tree there (`cmake -DOBLINFER_ARCH_PACK=nemotron_h`, the
      same targets), then the same four rows. Record turbo's `nvidia-smi --query-gpu=name,pcie.link.gen.max,pcie.link.width.max`
      and the trained `pcie.link.gen.current` **under load** (idle reports Gen1 x4 today). If the
      engine cannot load the checkpoint on 2x16 GB there, record the exact failure — that is a
      finding for this plan, not a reason to skip the host.
- [ ] Record the eight rows plus peak VRAM per host in `plans/20261207_nemotron_h-depth-bars.md`;
      link it from P-20261207-04 §2 and from `PROGRESS.md`.
- [ ] Commit.

**Gate:** eight printed rows, per host, `prompt_comparable: false` noted for the oblinfer rows.

---

### B0 — Fabric probe and the topology ruling

**Files:** create `tools/nemotron_h/fabric_probe.cu/.sh`; modify nothing else; fill the §1c table.

**Why:** §1c's ruling (EP on supra, span split on turbo) is derived from three in-tree numbers, not
measured on these two boxes for this model. One afternoon of measurement decides it, and it is the
input to B6/B7. Zero model code changes.

- [ ] **Step 1:** probe a staged round `A -> pinned host -> B` at 4/16/32/64 KB, 1000 iterations,
      reporting p50/p99 latency and GB/s per direction, on **both** hosts, idle and under a concurrent
      weight-stream load (the load is what the real step has).
- [ ] **Step 2:** read `pcie.link.gen.current` / `width.current` under load; record them beside the
      numbers (turbo's idle reading is Gen1 and is not the trained state).
- [ ] **Step 3:** write the measured table into §1c and decide: supra EP on/off; turbo EP only if the
      32 KB round is `<= 10 us`; TP only for prefill on supra.
- [ ] **Step 4:** commit the probe tool and the table.

**Gate:** both hosts print numbers; no topology claim without them.

---

### G0 — CLOSED: the chunked == step gate was red and pre-existing

**Files:** `tests/model/test_nemotron_h_prefill.cpp` (tolerance or decomposition),
`model/prefill.cu` / `kernels/*` only if the cause is a defect.

**State: CLOSED 2026-12-07 (`d5f14fa`).** With `NEMOTRON_H_SNAPSHOT` set,
`model_nemotron_h_prefill` failed `prefill/step logits` at n=512/1003/1024 with max abs
0.1797 / 0.1041 / 0.1246 against a 5e-2 bar, and reproduced at `NEMOTRON_H_ATTN_SPLITS=1` - the test
had never run because it skips without the env var (L-20261207-04).

Evidence:

- **Kernel seed.** New `prefill_matches_decode` in `kernels_nemotron_h_attn`: same cache, same q,
  `prefill_attn` vs `decode_attn` at the real 32-head / 2-KV-head geometry gives rel 0 / 7.9e-8 /
  4.8e-7 / 1.6e-6 / 4.8e-6 at n = 1/2/8/128/1024 (bar 1e-5). Pure fp32 reassociation at the source.
- **Amplification.** Branch taps (`NEMOTRON_H_DUMP_LAYERS`, mirrored into `prefill_chunk`) plus the
  aux taps: layers 0-11 bit-identical, first drift at l=12 (second attention layer), hidden relrms
  2.2e-4 at l=19, 1.1e-3 at l=29, 1.6e-3 at l=41, 2.3e-3 at l=51 - smooth, ~x10 per attention layer,
  no O(1) jumps at MoE layers. Chaotic residual amplification of a 1e-6 seed, not a routing flip or
  a lost KV band.
- **Gate redesigned** (D-20261207-08): `prefill==decode` kernel rel <= 1e-5 (strict), logits
  relrms <= 5e-2 (measured 1.9e-3..1.9e-2), top-8 set overlap >= 6/8 (measured 7/8, 8/8), next-token
  argmax equal. Max-abs stays printed as a diagnostic: it is a max over 131072 entries and reads
  0.18 while the bulk is 2e-3.

All five nemotron gates GREEN in one supra window: `kernels_nemotron_h_{attn,moe,mamba}` PASS,
`model_nemotron_h_spec_round` ok, `model_nemotron_h_prefill` PASS.

- [x] **Step 1:** bound the two sides against per-subsystem oracles: attention already has one
      (kernel test), so add the same for the chunked MoE/mamba path (or reuse the kernel tests) and
      see whether the 0.10-0.18 is 52 layers of fp32 reassociation or one subsystem diverging.
- [x] **Step 2:** decompose the tolerance: per-layer logit drift x sqrt(52) is the noise budget; a
      routing flip or a KV tail is a defect, not noise. Assert the ids anchor too (top-1 equality is
      the user-visible contract; logits are the diagnostic).
- [x] **Step 3:** fix the defect, or replace the guessed `5e-2` with the derived bar and note why.
- [x] **Step 4:** commit (`d5f14fa`); B2/B3 may use the gate.

**Ruling:** the bar moved only after the seed and its amplification were measured (D-20261207-08), and
the strict detector lives at the kernel level (`prefill_matches_decode`), not in this test.

---

### B1 — Split-K decode attention
**Files:** create `kernels/attn/decode_split.cu/.h`; modify `kernels/attn/decode_attn.cu`,
`kernels/attn/decode_attn.h`, `model/decoder.cu`, `CMakeLists.txt`,
`tests/kernels/test_nemotron_h_attn.cpp`.

**Interfaces:**
- Consumes: `AttnArgs` as it stands (`decode_attn.h`), `detail::decode_fp8`, `encode_fp8`.
- Produces:
  ```cpp
  struct DecodeSplitState { float m, l; float acc[NH_HEAD_DIM]; };  // one per (head, split)
  bool decode_attn_split(const AttnArgs& args, DecodeSplitState* partial, int splits, cudaStream_t stream);
  bool decode_attn_combine(const AttnArgs& args, const DecodeSplitState* partial, int splits, cudaStream_t stream);
  ```
  `decode_attn()` keeps its signature and internally routes to 1 split when `args.pos_count` is below
  the threshold the bench picks, so callers do not change in this task.

- [ ] **Step 1:** extend `test_nemotron_h_attn.cpp` with `split_matches_single`: build a cache of
      `rows = 1, 2, 63, 64, 65, 127, 1000, 4096` positions, `heads=32, kv_heads=2, head_dim=128`,
      fp8 and fp32 arms; run `decode_attn` and `decode_attn_split` + `decode_attn_combine` with
      `splits = 1, 3, 7, 16`; assert max abs difference `< 2e-3 * max|out|` for fp8 and `< 1e-5`
      for fp32, and that `splits` values that do not divide `count` also pass.
- [ ] **Step 2:** run it. Expect FAIL: `decode_attn_split` undefined.
- [ ] **Step 3:** implement. One block per `(head, split)` over `ceil(count/splits)` positions with
      the warp-striped body `aa0c1a3` already uses, writing the online-softmax triple; combine is one
      block per head merging `splits` states by max-shifted sum. Keep `split_begin/split_end` clamped
      so an empty split writes `m = -1e30, l = 0` and the combine's `exp(m - top)` sends it to zero.
- [ ] **Step 4:** run Step 1. Expect PASS.
- [ ] **Step 5:** pick the threshold and split count by bench: at `--long-prompt 8192/32768` and
      `--tokens 24`, sweep `splits in {1, 4, 8, 16}` and set `splits = min(16, pos_count / 4096)`
      clamped to `>= 1`. Record the four rows in the commit message.
- [ ] **Step 6:** verify no regression at depth and at 1024: bench 1024 (must stay `>= 82 tok/s`) and
      32768 (expect `>= 3x` the pre-task row).
- [ ] **Step 7:** gate: `kernels_nemotron_h_attn` PASS, `model_nemotron_h_prefill` PASS, ref_layer
      l=5 unchanged. Commit.

**Expected:** 258048 decode from ~2 to 150-300 tok/s [D: KV read 396 MB + weights 1.05 GB = 0.81 ms
floor]. **Risk:** the combine kernel is a second launch per layer, adding 6 launches/token — measured
before/after, not assumed.

**Result (2026-12-07, `a9455ff`) — LANDED.** `decode_split.cu` + `DecodeSplitState` partials +
combine; `decode_attn()` routes on `args.splits`, the fused kernel stays the `splits == 1` path, and
the decoder's per-token scratch carries `[heads, 16]` states so the step still never allocates.

| prompt | splits=1 | best | auto rule |
|---|---|---|---|
| 256 | 93.2 | 97.3 (16) | 2 |
| 1024 | 82.2 | 96.3 (16) | 8 |
| 8192 | 39.2 | 88.0 (16) | 16 |
| 32768 | 14.0 | **67.6 (16)** | 16 |

32 and 64 splits add nothing (96.1 / 95.6 at 1k), so the ceiling is 16 and the rule is one split per
128 positions (`decode_attn_auto_splits`). Prefill and the cache store are untouched.
`split_matches_single` proves split == fused to <= 3.6e-7 relative over rows 1..8193 x splits
1/3/7/16 plus the 32-head/2-KV geometry, and both match the FP64 oracle including empty splits;
`kernels_nemotron_h_{moe,mamba}` PASS and `model_nemotron_h_spec_round` ok.

What is *not* yet the plan's number: 32768 reads 67.6, not the 150-300 the floor allows, so the
remaining depth slope is the per-position FMA cost (6 layers x 32 heads x 128 dims per token), not
the split scheduling. Two named follow-ups, both cheaper than they look: read each KV row once per
*kv head* instead of once per query head (GQA x16), and run the score/value product on tensor cores
(the prefill MMA of B3 applies unchanged). Neither is in B1.

`model_nemotron_h_prefill` was RED at this commit and pre-existing — closed by **G0** (`d5f14fa`): amplification, not a defect.

---

### B2 — Query-tiled prefill attention (FFMA)

**Files:** create `kernels/attn/prefill_flash.cu/.h`; modify `kernels/attn/prefill_attn.cu` (route
below threshold), `model/decoder.cu`, `CMakeLists.txt`, `tests/kernels/test_nemotron_h_attn.cpp`.

**Interfaces:**
- Consumes: `AttnPrefillArgs` (`prefill_attn.h`), `kv_fp8.cuh`.
- Produces: `bool prefill_attn_flash(const AttnPrefillArgs& args, int tile_rows, cudaStream_t stream);`
  `prefill_attn()` keeps its signature and picks `flash` when `n >= 64`.

- [ ] **Step 1:** add `flash_matches_naive` to the attention test: `n in {1, 7, 8, 63, 64, 65, 256,
      1000}`, `prior in {0, 1, 999, 4096}`, fp8 and fp32, causal staircase, compare
      `prefill_attn_flash` against `prefill_attn` elementwise with the same tolerance as B1.
- [ ] **Step 2:** run; expect FAIL.
- [ ] **Step 3:** implement: one block per `(query head, query tile)`; the tile's rows share one
      4-warp group; K/V rows staged to shared in tiles of 64 covering `[0, prior + tile_last + 1)`,
      masked to the diagonal; online-softmax per row in registers. 128-dim lane mapping
      (`NH_HEAD_DIM / 32 = 4` dims per lane, all 4 lanes-worth in one float4).
- [ ] **Step 4:** run Step 1; expect PASS.
- [ ] **Step 5:** bench `n = 512, 1024` at `--long-prompt 1000/4096`; expect the attention stage from
      `NEMOTRON_H_CHUNK_TIME=1` to drop from 277 ms to `<= 20 ms` per 1000-row chunk.
- [ ] **Step 6:** gate as T0's list. Commit with the stage-timer before/after.

**Expected:** 20.0 -> ~0.5 ms per layer at n=1000 [D]. **Risk:** register pressure at tile_rows 128
with 4 dims/lane; drop to tile 64 if occupancy collapses (the qwen packs measured exactly this).

---

### B3 — Tensor-core prefill attention

**Files:** `kernels/attn/prefill_flash.cu` (second inner loop), `CMakeLists.txt`,
`tests/kernels/test_nemotron_h_attn.cpp`.

- [ ] **Step 1:** add `flash_mma_matches_flash`: same grid as B2's test, FP32 output compared to the
      FFMA arm with `rel <= 2e-3` (BF16 MMA on fp8-dequantised K, fp32 accumulate).
- [ ] **Step 2:** run; expect FAIL.
- [ ] **Step 3:** implement `m16n8k16` BF16 MMA for `S = Q K^T` and `O += P V`, K dequantised
      fp8->bf16 once per staged tile (the scale is per tensor, so it folds into the tile load), Q
      re-laid into A fragments once per query tile. Follow `inkling/kernels/prefill/attention.cu`'s
      double-buffered staging, minus its relative-position bias.
- [ ] **Step 4:** run Step 1; expect PASS.
- [ ] **Step 5:** bench n=1024 and n=8192 in a 258048 window; expect the attention stage `>= 4x`
      better than B2's.
- [ ] **Step 6:** gate: `model_nemotron_h_prefill` chunked == step (logits within the pre-existing
      tolerance), ids anchor at 1024 unchanged, ref_layer l=5 unchanged. Commit.

**Expected:** FFMA 3.9 TFMA/s -> MMA ~50 TFLOP/s effective, so the 1.5 PFLOP of 258048 attention
goes 192 s -> ~15-30 s [D]. This is the task that makes pp "far surpass". **But B3 only fixes half
of the prefill ceiling:** with a span cut, one card computes a layer while the other idles, so a
single 258048 prompt runs at 50% of the pair no matter how good the kernel is. B6 is the other half.

---

### B6 — Chunk pipelining across the two spans (prefill)

**Files:** modify `model/prefill.cu`, `model/decoder.cu/.h`, `tests/model/test_nemotron_h_prefill.cpp`.

**Why:** llama.cpp cannot overlap its two spans; we can, because the chunk boundary is a hidden row
and the KV writes of chunk `k+1` are at positions that chunk `k` does not touch. This is the only way
pp uses both cards on one long prompt, and unlike TP it needs no per-layer round (one hop per chunk
instead of one per layer).

- [ ] **Step 1:** assert equivalence first: with `NEMOTRON_H_PIPE=1` a 4096-id prefill must produce
      **the same ids and the same logits** as the serial chunked path today, on the real checkpoint
      (`test_nemotron_h_prefill`, 3 seeds).
- [ ] **Step 2:** implement: span A starts chunk `k+1` as soon as span B has consumed the hidden row
      of chunk `k`; double-buffer the row, disjoint KV slot ranges by construction, mamba state stays
      on the span that owns the layer.
- [ ] **Step 3:** bench 8192 and 258048 on supra and on turbo; report pp and the stage timer. Expect
      up to ~2x the single-span rate on supra, and a smaller gain on turbo where the x4 side caps the
      slower span (that ratio is the measurement, not a target).
- [ ] **Step 4:** gate as §2. Commit.

**Risk:** a pipeline bug shows up as a token differing at a chunk boundary and nowhere else; the ids
anchor in Step 1 is the guard, so it must pass before the schedule changes.

---

### B7 — EP on the 23 MoE layers (supra arm; turbo refuses)

**Files:** modify `model/placement.cpp`, `kernels/moe/grouped.cu/.h` (from C2), `model/decoder.cu`,
`tests/kernels/test_nemotron_h_moe.cpp`, `tests/model/test_nemotron_h_prefill.cpp`.

**Why:** a span cut streams the weights of one span at a time: the depth decode floor is 1.17 ms +
KV on supra. Splitting the experts 64/64 and returning one partial sum per MoE layer lets **both**
cards stream at once, which is 0.81 ms. It is the only structural advantage over llama.cpp at depth,
and it is exactly what B0's round measurement prices.

- [ ] **Step 1:** kernel oracle: expert ranges 0-63 / 64-127 over the grouped path, same output as the
      unsplit grouped kernel to `rel <= 1e-5` (partial-sum order changes, so not bitwise).
- [ ] **Step 2:** implement `OBLINFER_NH_TOPO=ep`: experts partitioned, mamba/attention keep the span
      cut, one partial-sum round per MoE layer issued **before** the shared-expert GEMM so the peer's
      pack overlaps our compute.
- [ ] **Step 3:** probe guard: on a host whose probe reports a x4 link, the flag must refuse to engage
      and log the reason (`topology: ep refused, x4 link`). No silent fallback.
- [ ] **Step 4:** bench supra 1024 and 258048: accept only if `>= 1.2x` span split at 258048 **and**
      no loss at 1024; otherwise record the negative result and leave span split as the default.
- [ ] **Step 5:** gate: `kernels_nemotron_h_{moe,attn,mamba}`, `model_nemotron_h_{spec_round,prefill}`
      under both topology flags. Commit.

**Expected:** supra depth decode 0.81 ms floor -> 100-300 tok/s (vs 48 llama) if B1 landed; the EP
gain on top of B1 is the 1.17 -> 0.81 ms term. **Turbo:** not attempted; the C-20261207-01 asymmetry
plus qwen35moe's ~50 ms/block wait make the model's optimism unjustified until B0 says otherwise.

---

### C1 — Batched projections in prefill (mamba + MoE up/down + q/k/v)

**Files:** modify `kernels/mamba/mamba.cu` (+`.h`), `kernels/moe/experts.cu`, `model/decoder.cu`,
`CMakeLists.txt`, `tests/kernels/test_nemotron_h_mamba.cpp`.

**Interfaces:**
- Consumes: the GEMM chosen by Q1 (`qwen38::kernels::prefill::fast_fp8_qmma_kernel` shape or
  inkling's `Gemm::run_fp8`).
- Produces: `mamba_prefill_batched(args, rows, stream)`, which projects all `rows` tokens in one call
  and then runs the existing serial scan over the result. Signature mirrors `mamba_prefill`.

- [ ] **Step 1:** add `mamba_prefill_batched_matches_serial`: rows 1/8/64/256/1024, compare outputs
      to `mamba_prefill`, `rel <= 1e-4`.
- [ ] **Step 2:** run; expect FAIL.
- [ ] **Step 3:** implement: the four projections become one GEMM each over `rows`; `conv_kernel` and
      `scan_kernel` stay per row for now (they are 5% of the stage, R-20261207-03 §3).
- [ ] **Step 4:** run Step 1; expect PASS.
- [ ] **Step 5:** same for the MoE's non-expert weights (the shared expert) and the attention q/k/v,
      which are `gemv_bf16` per row today (18 launches/token, 6 layers).
- [ ] **Step 6:** gate: `kernels_nemotron_h_mamba`, `model_nemotron_h_prefill` PASS. Commit.

**Expected:** the mamba stage 1893 ms -> 400-700 ms per 1000 tokens [D: 2 fp8 GEMVs per row per layer
re-read 16.8 MB of weights per row; batching amortises the weight read over `rows`].

---

### C2 — Grouped expert GEMM (the N2 kernel)

**Files:** create `kernels/moe/grouped.cu/.h`; modify `kernels/moe/experts.cu`, `model/decoder.cu`,
`model/uploader.cpp` (expert-major permutation at load), `CMakeLists.txt`,
`tests/kernels/test_nemotron_h_moe.cpp`.

**Interfaces:**
- Consumes: `PackedWeights`, `MoeBlockConfig`, `route_moe`'s device `ids`/`weights`.
- Produces:
  ```cpp
  // Prefill: one launch for all rows' experts. `slot_offsets[e]` is the row range expert e owns,
  // produced on device by the router. Weights are expert-major (uploader permutation), and
  // `expert_begin/expert_end` bound the range this span owns so EP (B7) is a placement flag, not a
  // second kernel. `partial_out` receives the span's contribution when the range is not the full set.
  bool moe_grouped_prefill(const MoeGroupedArgs& args, cudaStream_t stream);
  // Decode: one launch for a token's top_k experts plus the shared expert.
  bool moe_grouped_step(const MoeStepArgs& args, cudaStream_t stream);
  ```

- [ ] **Step 1:** extend the MoE test with `grouped_matches_step`: E in {128, 304, 496}, top_k 6,
      tokens 1/8/64/256, random routing including duplicate experts across tokens; assert the grouped
      output equals today's per-token loop to `rel <= 1e-5`.
- [ ] **Step 2:** run; expect FAIL.
- [ ] **Step 3:** implement the prefill kernel over the `[rows, intermediate]` tile with the NVFP4
      block-scale MMA (per Q1), reading `slot_offsets` from device memory.
- [ ] **Step 4:** run Step 1; expect PASS.
- [ ] **Step 5:** implement `moe_grouped_step` as a single launch that fetches the `top_k` ids on
      device and runs the six expert GEMVs in one grid.
- [ ] **Step 6:** bench: MoE stage per 1000 tokens must fall from 3809 ms to `<= 800 ms`; decode
      launches per token must fall by ~276.
- [ ] **Step 7:** gate the full list in §2. Commit.

**Expected:** MoE is 62% of prefill and ~46% of decode kernel time [M]. **This is the largest single
task in the plan.**

---

### C3 — Device-side MoE dispatch (no host id read)

**Files:** modify `kernels/moe/experts.cu/.h`, `model/decoder.cu`, `tests/kernels/test_nemotron_h_moe.cpp`.

- [ ] **Step 1:** per Q2, write the oracle change first: the test reads `ids`/`weights` through
      `cudaMemcpy` after the step and compares against its FP64 reference.
- [ ] **Step 2:** delete the `cudaMemcpyAsync` + `cudaStreamSynchronize` pair from `moe_step` and the
      host loop that consumes it (C2 replaced that loop).
- [ ] **Step 3:** run `kernels_nemotron_h_moe`, `model_nemotron_h_spec_round`, `model_nemotron_h_prefill`.
- [ ] **Step 4:** bench 1024 decode; assert the 23 syncs are gone by counting
      `cudaStreamSynchronize` calls under `NEMOTRON_H_TRACE_SYNC=1` (add the counter in this task).
- [ ] **Step 5:** commit.

**Expected:** removes the last host dependency in the token step, which is B4's precondition.

---

### B4 — CUDA graphs for the token step

**Files:** create `model/decode_graph.cu/.h`; modify `model/decoder.cu/.h`, `model/generator.cpp`,
`CMakeLists.txt`.

- [ ] **Step 1:** assert capture is exact: with `NEMOTRON_H_GRAPH=1`, a 32-token greedy run must
      produce ids identical to `NEMOTRON_H_GRAPH=0` (add to `test_nemotron_h_decode.cpp` against the
      snapshot, and to `parity.sh` as an ids comparison).
- [ ] **Step 2:** capture the whole `step()` per position modulo the KV cache slot; two graphs if the
      cache pointer is fixed per request (it is) and one if not. Replay, compare, remeasure.
- [ ] **Step 3:** bench 1024/4096; expect the ~5 ms launch gap [M] to fall to `< 1 ms`.
- [ ] **Step 4:** commit with the ids-identical evidence.

**Risk:** the logits D2H in `step()` must move out of the graph (B5) or the capture is invalid.

---

### B5 — Argmax on device

**Files:** modify `model/decoder.cu`, `kernels/quant/gemv.cu` (reuse `nvfp4_gemv_argmax`).

- [ ] **Step 1:** add a `step_greedy(token, pos) -> int32_t` that runs the head through
      `nvfp4_gemv_argmax` and returns the argmax, with no VOCAB-sized copy and no host sync.
- [ ] **Step 2:** assert equality with the existing `step()` argmax over 64 tokens on the real
      checkpoint (this is the ids anchor).
- [ ] **Step 3:** bench; delete the 993 KB D2H + sync from the greedy path.
- [ ] **Step 4:** commit.

**Note:** C4 needs per-row logits, not argmax, so this is not a substitute for it.

---

### C4 — Batched speculative verify (N8)

**Files:** modify `model/spec_round.h`, `model/prefill.cu`, `model/decoder.cu`, `model/generator.cpp`,
`kernels/quant/gemv.cu`, `tests/model/test_nemotron_h_spec_round.cpp`.

**Interfaces:**
- Consumes: C2's grouped forward, `prefill_chunk`'s chunked path.
- Produces:
  ```cpp
  // Steps the whole draft block at once and returns one sampled token per row; acceptance is then a
  // host-side prefix match, which is what makes it a win (llama.cpp's layout).
  struct VerifyBatch { std::vector<int32_t> samples; };
  void verify_draft_batch(std::span<const int32_t> block, int64_t pos0, VerifyBatch* out);
  ```

- [ ] **Step 1:** `batched_verify_equals_serial`: for 200 random draft blocks with random first
      rejection points, assert `verify_draft_batch` produces the same `emitted`, `accepted`,
      `rejected_at` and `next` as `verify_draft_round`.
- [ ] **Step 2:** run; expect FAIL.
- [ ] **Step 3:** implement: one `prefill_chunk` over the block with `emit_rows_logits = true`, then
      greedy-argmax each row on device, then the same prefix-match loop on host.
- [ ] **Step 4:** run Step 1; expect PASS.
- [ ] **Step 5:** bench `parity.sh oblinfer light 1024 1` and at 258048; expect spec tg above the
      spec0 row (`>= 1.3x`), i.e. the sign of the spec multiplier flips.
- [ ] **Step 6:** commit.

**Expected:** llama's 1.53x at 1024 is the reference; ours is 0.88x today [M].

---

## 9. Sequence and what lands when

| wave | tasks | lands | unblocks |
|---|---|---|---|
| 0 | T0a, T0b, B0 (**landed**) | eight bars + the topology ruling (EP = +10 % on supra but NOT enabled; span split until B7's ring round) | every claim, both hosts |
| 1 | B1 (**landed** `a9455ff`), G0 (**closed** `d5f14fa`) | depth tg 32k 14.0 -> 67.6 tok/s; chunked gate now distribution-based | the decode bar and B2/B3's gate |
| 2 | B2, B3, B6 | depth pp on two cards -> far past | the pp bar |
| 3 | C1, C2, C3 | shallow pp/tg, MoE 62% -> digestible | C4, B4, B7 |
| 4 | B4, B5, C4 | launch gap gone, spec flips positive | the spec bar |
| 5 | B7 | EP = +10 % (supra) / +26 % (turbo) over the span split once the ring round is measured; NOT enabled; ring first | the supra-only edge over llama, kept alive by B0 |

Waves 0-2 are the answer to "far surpass llama at depth", on both hosts. Waves 3-4 stop the shallow
regression and flip spec positive. Wave 5 is the only item that beats llama's topology rather than
its kernel quality, and it is supra-only by measurement. If only one wave is funded, fund 0-2.

## 10. Anti-goals

- Do not chase the 1024-context number first. It is the least load-bearing row in the table.
- Do not write a GEMM. Two native NVFP4 tensor-core prefill GEMMs already exist in-tree (§Q1).
- Do not add a second `moe_step` entry point to avoid rewriting one test oracle.
- Do not port the A-resident residency scheme or hop-byte compaction.
- Do not claim a bar before T0a/T0b print it, and never carry a supra row onto turbo.
- Do not pick a topology by taste: B0's measured round cost decides, and an unmeasured TP/EP arm is
  not allowed to become the default.
- Do not put a serialized round per layer on the decode path when a span cut exists; at 27 us a hop
  that is 1.4 ms/token before any compute.
- Do not tensor-split on turbo. The x4 side is 2:1 asymmetric and `qwen35moe` already measured what
  it costs.
