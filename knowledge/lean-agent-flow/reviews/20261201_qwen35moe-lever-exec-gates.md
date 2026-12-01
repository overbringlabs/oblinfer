---
id: R-20261201-03
date: 2026-12-01
status: standing
areas: [qwen35moe, gpu, serving]
source: verification panel + settle runs on supra (agent qwen35moe-leverexec), 2026-12-01
question: Do the four working-tree changes for R-20261201-02 (T6, T1a, P5a, the batch_chain link fix) pass G1-G6, and what do the M1-M5 settle runs say?
---

# qwen35moe lever execution: gate panel + settle numbers

Box: supra.local, `/home/tisaak/work/ob-lay/native`, every GPU run through `/tmp/gpu-run.sh`
(one `flock` per invocation). Env: `QWEN35MOE_CTK=q8_0 QWEN35MOE_CT_V=q8_0`,
snapshot `1355db6a`. Logs: `/tmp/levers/` (supra and the local /tmp).

**Panel verdict.** T6 ships (real, large, bitwise-neutral). T1a ships (small, consistent,
bitwise-neutral). P5a does not ship: it traps on the first launch. The cmake link fix ships
(it also had to be applied a second time, to `kernels_qwen35moe_prefill_gemm`). The
step_batch cost-loop fix ships and it changes the reading of lever #5: batch-at-n=1 is a
**loss**, not +10-13%.

## Gates

| gate | result | evidence (one line) |
|---|---|---|
| G1 `kernels_qwen35moe_batch` | PASS | 1003 checks, 0 FAIL; 93 of them `n=3` (`fp8/nvfp4/bf16_gemv_batch n=3 vs FP64`, `batch_moe n=3 pattern=0/1`, all ratio ≤1e-6) |
| G2 `kernels_qwen35moe_batch_chain` | PASS | 5 checks, 0 FAIL, after the `qwen35moe_capacity` link fix (it would not link before) |
| G3a `kernels_qwen35moe_prefill_attn` | PASS | ALL PASS, 0 FAIL (head-split q8_0 rows inside tol) |
| G3b `kernels_qwen35moe_prefill_gemm` | **FAIL (P5a)** | 1 PASS then `test_qwen35moe_prefill_gemm.cpp:748: bk::prefill_gemm(...): misaligned address`; HEAD control = 119 checks ALL PASS |
| G4 `model_qwen35moe_step_batch` (DEPTHS=256 ITERS=2 SKIP_TIMING=1) | PASS both modes | ep: log **byte-identical to the HEAD-kernel control** (diff empty), n=1 id 6511 byte-identical; layer: ALL PASS, n=1 byte-identical, worst rel 3.128e-07 |
| G5 `model_qwen35moe_decoder` | PASS both modes | layer ids exactly `1879 314 3377 13 271 71093 3237 198`; ep ids identical; determinism PASS |
| G6 `model_qwen35moe_mtp_accept` (spec) | **FAIL, pre-existing** | `FAIL depth 1024: anchor save state: invalid argument` (`decoder.cu:2646`); the same binary with the three batch kernels at HEAD fails identically → not T6/T1a/P5a |

G4 note: the ep run's worst relative logit difference is 2.179e-06 (n=5), above the ~5e-7 in the
brief. That number is **pre-existing at this DEPTHS**: the HEAD control reproduces it to the digit
(`G4_step_batch_ep.log` and `G4_head_control_ep.log` diff clean). The 3.1e-07 in the handoff is the
layer-mode figure, which this run still shows.

## P5a — why it traps

```
Invalid __global__ read of size 8 bytes
  cp_async8(void*, void const*)  prefill_tile.cuh:207
  tile_gemm<0, 32, 1, DenseRows, 64, 0, 0, 64, 0, 0, 2>  prefill_tile.cuh:846 (cp_issue)
  dense_kernel<0, 32, 1, 64, 0, 2>                        prefill_gemm.cu:52
  Access to 0x7f164ab2b08c is misaligned   (thread (96,0,0), block (0,0,0))
```

`cp.async.ca.shared.global [dst],[src],8` requires an **8-byte-aligned global source**
(`prefill_tile.cuh:201-204` says as much: the ring is 8-byte, not 16-byte, because the
*expert* stride is 8-aligned). The dense e4m3 tensors are worse than that: they are only
**4-byte aligned**. The chain harness already prints it (`test_qwen35moe_batch_chain.cpp:1082`):

```
ALIGN attn o_proj  weight @0x7fbb13f93824 align=4
ALIGN lm_head      weight @0x7fba96000004 align=4
```

so `base + gr*wrow_bytes + off` (all multiples of 8) inherits the 4 from the tensor pointer. The
synchronous path survives because `raw_decode16_f16` reads the FP8 row as `uint32_t` words
(`prefill_tile.cuh:337-343`) — 4-byte loads. Fault address ≡ 4 (mod 8), exactly the tensor's
alignment. Two cures, both small, neither tried here (out of scope for a gating pass):

1. a `cp_async4` (`cp.async ...,4`) used when `WT == kTypeFp8`, chunking `kTileWB/4` per row; or
2. raise the arena's **per-tensor** alignment to 16 bytes in `placement.cpp` (planes are already
   `kPlaneAlign`; the tensors inside them are not), which also lets the synchronous FP8 decode
   use LDG.128. Option 2 fixes the class, option 1 fixes the lever.

Until then `dense_kernel<..., CP=2>` cannot run on this checkpoint, so the CP=2 instantiation is
the whole failure: no FP64 window check was reached (1 PASS vs 119 at HEAD), i.e. the "CP=2 must
stay bitwise" question is still open, not answered.

**Blast radius, measured with a genuinely CP=2 build** (every target force-rebuilt: `rsync -a`
preserves mtimes, so an un-touched rebuild silently keeps the old objects — that bit me once here):

| surface | CP=2 | CP=0 |
|---|---|---|
| `kernels_qwen35moe_prefill_gemm` (G3b) | traps at the first dense FP8 mma launch | 119 checks PASS |
| `model_qwen35moe_bench` chunked prefill | traps: `FAIL requested rows: bf16 read: misaligned address`, then `FAIL chunked prefill/decode at 4096: restore gdn: misaligned address` (`P5aON_4096.log`) | all M5 rows below |
| `model_qwen35moe_step_batch` DEPTHS=256 (G4) | ALL PASS (never calls `prefill_gemm`) | ALL PASS |
| `model_qwen35moe_decoder` ep (G5) | ALL PASS | ALL PASS |

So P5a does not touch decode/verify — it is fatal to **every chunked prefill**, which is the whole pp
path (`decoder.cu:3952` is the only `prefill_gemm` caller, and `chunk_mma_` is on by default at
`decoder.cu:3684`). An alignment guard on the launch (`if ((uintptr_t)w & 7) CP = 0`) is the minimum
shippable form; the placement fix is the real one.

## G6 — the instrument is broken at HEAD

The spec harness dies in the GDN anchor save before any verify row prints, **with the tree at
HEAD**, so today's mtp_accept cannot produce the fixed-k verify table that M1/M3 were supposed to
read. First CUDA call to report: `decoder.cu:2646 cudaMemcpyAsync(gdn_anchor_[d], from_state,
state, DeviceToDevice, st)` → `invalid argument`; `[dtor] sticky: invalid argument`
(`decoder.cu:1244`) is the same last-error seen again at teardown, not a separate fault. Needs its
own triage (candidates at that line: `acts_[0].gdn_state` not yet allocated at depth-1024 anchor
time, or `spans` disagreement between `ensure_gdn_checkpoint` (`decoder.cu:2580`) and
`save_anchor_gdn` (`:2639`)). M1/M3 were measured with two instruments that do work: the
`batch_chain` RATE table (kernel-level, real before/after A/B) and the `step_batch` cost loop
(end-to-end verify step at 258048).

## Measured (2026-12-01)

### M1 — T6, the width-3 row (A/B, not absolute)

A true before/after was available: the three batch kernels were uncommitted, so the HEAD variants
were rebuilt on supra and the same harness re-run (`M3_chain_head_control.log` vs `G2_chain.log`).
At HEAD the n=3 row of every batched GEMV costs **exactly its own n=8 figure** — the fall-through
is visible in the numbers:

| kernel (batch_chain RATE) | n=2 | n=3 HEAD | n=3 NEW | n=4 | n=8 HEAD | Δ n=3 |
|---|---:|---:|---:|---:|---:|---:|
| `nvfp4_gemv_batch lm_head` | 0.373 | **1.364** | 0.526 | 0.692 | 1.364 | **-61.4%** |
| `fp8_gemv_batch attn q_proj` | 0.019 | 0.053 | 0.024 | 0.030 | 0.053 | -54.7% |
| `fp8_gemv_batch gdn in_proj_qkv` | 0.019 | 0.053 | 0.024 | 0.030 | 0.053 | -54.7% |
| `fp8_gemv_batch gdn in_proj_z` | 0.011 | 0.031 | 0.014 | 0.017 | 0.031 | -54.8% |
| `fp8_gemv_batch attn o_proj` | 0.011 | 0.030 | 0.015 | 0.017 | 0.030 | -50.0% |

End-to-end the whole 3-row verify step at depth 258048 goes **25.593 → 21.340 ms (-16.6%)**, and the
inversion against n=4 (25.593 > 22.492 before) is gone. Against the recorded plan table (251,658:
rows=3 26.8 ms vs rows=4 23.2 ms) this is the same anomaly, now removed.
**Verdict vs the claim:** the "-39% round" figure is real in kind and bigger than claimed at the
kernel (-50..-61%) and smaller at the round (-16.6%). Lever #1 CONFIRMED.

### M2 — lever #5 pricing (T2, batch kernels at n=1), after the cost-loop fix

`test_qwen35moe_step_batch.cpp` no longer unsets `QWEN35MOE_BATCH_AT_ONE` before the timing section
(the unset made `step_batch(1)` fall back to `step()` at `decoder.cu:5341`, so the old n=1 row could
only ever read ~1.0). With the var set, depth 258048, iters 8:

| build | batch ms/tok n=1 | single ms/tok | speedup |
|---|---:|---:|---:|
| HEAD kernels | 11.039 | 8.813 | **0.80** |
| changed (T6+T1a) | 11.124 | 8.796 | 0.79 |

**Verdict:** the claim "+10-13% raw" is **not supported** by the shipped batch kernels at n=1: the
batch pass costs **+26% time** (-21% throughput) per token at 258048. Lever #5 needs the re-rating
it described (dense+head 520→773 GB/s over the 1.56 GB), not a 4-line port. Keep the loop fix —
it is what makes the row honest.

### M3 — T1a, verify-attention pair grid (A/B)

Attention only (`batch_attention` RATE rows), HEAD `blockIdx.z` pairs vs changed innermost-x pairs,
one run each, ms:

| depth | n=2 | n=4 | n=6 | n=8 |
|---|---:|---:|---:|---:|
| 32768 | 0.192→0.189 (-1.6%) | 0.338→0.332 (-1.8%) | 0.498→0.487 (-2.2%) | 0.663→0.648 (-2.3%) |
| 131072 | 0.667→0.653 (-2.1%) | 1.210→1.166 (-3.6%) | 1.757→1.684 (-4.2%) | 2.365→2.252 (-4.8%) |
| 262144 | 1.274→1.249 (-2.0%) | 2.335→2.247 (-3.8%) | 3.397→3.250 (-4.3%) | 4.581→4.362 (-4.8%) |

n=1 is flat (0.743→0.747 at 262144) as it must be — pairs=1 there, identical grid. The gain grows
with depth and with pair count, which is the L2/co-scheduling story the lever predicted.
End-to-end at 258048 the verify step moves 31.931→31.697 ms at 6 rows (-0.7%) and 40.532→39.916 ms
at 8 rows (-1.5%); the plan's recorded rows were 32.5 ms @ k=5 and 41.3 ms @ n=8, so the absolute
figures land ~2-3% under the recorded baseline, with single-run noise ±1%.
**Verdict:** real but small end-to-end (-1..-2%); it is a cheap, bitwise-neutral win and it
re-prices lever #6 (the MMA port) downward, exactly as the lever map's "do first" column wanted.
Ids: unchanged everywhere (G4/G5).

### M4 — T3a, drafter head read shape (settles the disagreement)

`model_qwen35moe_mtp` (the binary takes no flags; `--quick` is inert) prints the drafter per-draft
breakdown at `test_qwen35moe_mtp.cpp:962-977`, lm_head = 286.1 MB:

```
depth 1023:  0.654 ms/draft = dense 0.120 + attn 0.060 + routed 0.072 + shared 0.023 + head 0.380 | 416 MB, 636 GB/s
depth 32767: 0.725 ... head 0.380 ... 598 GB/s
depth 262143: 1.513 ... head 0.388 ... 374 GB/s
```

**Verdict:** the head is at **0.38 ms**, i.e. the vectorized side (T5 was right, `decoder.cu:5838`
shipped); T3's 0.608 ms 4-byte figure describes code that is no longer on the serving path. 286.1 MB
/ 0.380 ms = 753 GB/s, so the head is at ~60% of a ~1.25 TB/s card, and lever #4 needs no work —
kill it. Chain rows agree: `head ms/draft` 0.18-0.22 for k>=2 at both depths.

### M5 — P2: ep vs layer-serial chunked prefill (settles the 4737-vs-3170 row)

`model_qwen35moe_bench`, K8V8, `QWEN35MOE_PREFILL=both`, `QWEN35MOE_PREFILL_FP4=0`, 3 repeats each,
one `flock` per run. Context = the harness default `depth + gen + 8` (max_pos 32808 and 131112), i.e.
the 32768 rows did run under a `-c 32768`-equivalent cap. **All M5 rows were taken with P5a reverted
to HEAD (`CP=0`) on supra**, because the CP=2 build cannot prefill at all (table above).
Chunked prefill tok/s:

| depth | ep | layer-serial | layer/ep | bands | spread |
|---:|---:|---:|---:|---|---|
| 32768 | 3483.0 (3479.3-3485.9) | 6559.8 (6558.2-6561.0) | **1.88x** | 1 (idle: capacity below the 98304 break-even) | 0.19% / 0.04% |
| 131072 | 2786.4 (2784.4-2790.0) | 4312.4 (4311.9-4313.3) | **1.55x** | ep 2, layer 1 | 0.20% / 0.03% |

Per-block: 91.94 ms (ep) vs 59.35 ms (layer) at 131072; 73.44 vs 39.02 at 32768. Decode follows the
same direction (125.7 → 133.0 at 131072, 141.6 → 170.9 at 32768).

**The recorded row reproduces — the brief's FP4=0 is what moved it.** Two extra runs at 131072 with
`QWEN35MOE_PREFILL_FP4=1` (`M5b_*_131072_fp4on.log`): ep **3173.0** vs layer **4743.8**, against the
recorded 3170 / 4737 (`PROGRESS.md:50`) — within 0.1-0.14%. So the ungated row was taken with the
shipped FP4 experts; lossless (FP4=0) costs ep -12% and layer -9%, and the layer/ep ratio goes
*up* (1.49 → 1.55), and higher still at 32768 (1.88x, against the claimed 1.16-1.61x).
**Verdict on #9's measurement half: CONFIRMED and stronger than priced.** Two caveats before anyone
writes a pipeline: (a) at 131072 the two layouts are not band-symmetric (ep 2 bands, layer 1), so
part of the 1.55x is band policy, not the split; (b) the bench's own placement line reads
`tp-output` in layer mode (`test_qwen35moe_bench.cpp:656`) — `expert split 0/256` is the real marker.

**Layer-mode flake found on the way (1 of 3 runs, 32768 only):**
`M5_layer_32768_r2.log` → `driver requested rows ... row 0 2.0e-01 row 8 7.1e-03 row 63 4.9e-02 FAIL`
against `0.0e+00 / 5.3e-04 / 4.7e-02 PASS` in r1 and r3, while the chunked KV window hash
(`22a59c725a160e29`) and the ids stay identical across all three. Row 0 is bitwise in the passing
runs, so a run-to-run difference in the *chunked* first row is a real determinism gap in the
step-4 `chunk_trunk` path (same family as L-20261201-03), not a tolerance question. Six ep runs showed
no such flake. Gate this before the pipeline work, not after.

## What is committed and what is not

Per the brief the commit is gated on G1-G6. G3b and G6 are red, so **only this note is committed**.
Left uncommitted in the working tree, in this checkout, for the author to decide on:

- `prefill_gemm.cu` (P5a): keep uncommitted until the alignment is fixed (cure 1 or 2 above), then
  re-run `kernels_qwen35moe_prefill_gemm` — the FP64 windows have never seen the CP=2 build.
- `batch_gemv.cu`, `batch_moe.cu`, `batch_attn.cu` (T6, T1a): green on G1/G2/G4/G5 with a byte-identical
  G4 control; ready to ship on their own, without P5a.
- `native/tests/kernels/CMakeLists.txt`: two capacity link additions (`batch_chain`, `prefill_gemm`);
  the second was not in the brief but `kernels_qwen35moe_prefill_gemm` does not link without it, so
  G3b could not have been run at all as written.
- `native/tests/model/test_qwen35moe_step_batch.cpp`: the M2 cost-loop fix (the `unsetenv` at :481 is
  gone). Correctness sections untouched; it only changes what the n=1 cost row measures.
- supra's `/home/tisaak/work/ob-lay` tree now mirrors this checkout byte-for-byte (all six files, md5
  checked) and every target was force-rebuilt from it, so **the bench and `kernels_qwen35moe_prefill_gemm`
  on that box currently trap until P5a is fixed or reverted**. Both variants are parked there:
  `/tmp/levers/prefill_gemm_CP2.cu` and `/tmp/levers/prefill_gemm_HEAD.cu` (plus `batch_*.cu` = HEAD and
  `new_batch_*.cu` = changed), so an A/B is one `cp` + `touch` + `cmake --build` away.

## Next actions this panel hands back

1. P5a: add the alignment guard or fix the per-tensor alignment, then re-run G3b for the FP64 windows.
   Nothing measured here supports a pp gain from it; the model path could not be timed at all.
2. G6: triage `decoder.cu:2646` (`anchor save state`) at HEAD — the spec harness is the only instrument
   for the fixed-k verify table, and lever #7 depends on it.
3. Lever #5: re-price or park. The batch kernels at n=1 lose 26% at 258048 (M2).
4. Layer mode: gate the row-0 flake (M5) before any pipeline work on the L-20261201-03 invariant.

