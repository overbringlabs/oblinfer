---
id: R-20261207-01
date: 2026-12-07
status: standing
areas: [qwen35moe, serving, gpu]
source: P-20261207-02 PR-0 (Isaak "go"). nsys 26.5.2 on turbo (`/tmp/q35nsys.nsys-rep`, bench
  DEPTHS=105472 PREFILL=batch GEN=8, unsloth checkpoint, megatron TP, K8V8, 206 chunk blocks);
  [tp-chunk] stage marks (same binary, /tmp/mm-anat.log); startup config line (both hosts' logs).
  Supra's anatomy row queued behind an owner llama-swap seat at record time — the stage structure
  is host-independent, the shares are turbo's.
question: Where does the chunked prefill actually spend its time on the unsloth arm, and which
  levers does that kill or fund?
---

# qwen35moe pp-at-depth anatomy (PR-0)

## 0. Startup config line (the arm question, answered)

`[qwen35moe] prefill config: chunk=512 rows/card=256 dense=fp8-QMMA experts=nvfp4 attn=flash
+mma-v2(kv-f16 scratch 51 MiB/side) gdn=WY`

No silent fallback: the v2 flash arm with f16 KV scratch IS allocated at max_pos 105k (51 MiB/side —
sized to max_pos, so at 262144 it would need ~134 MiB/side and may fall; the line now says so loudly
when it does — the ladder's `enough` gate is the one open arm question at full ctx).

## 1. Per-card per-block ms (206 blocks, turbo 2x5060 Ti; wall 273 ms/block)

| share | ms/block | kernel | what it is |
|---|---:|---|---|
| **40%** | **104** | `split_gate_up_rows_kernel` + `split_down_rows_kernel` (211k launches) | the FP8 experts (layers 32-39) in the SIMT verify-width form, 8-row sub-blocks |
| **20%** | **52** | `exchange_sum_bf16_kernel` (33k, avg 652 us) | the chunk's 4 ring rounds/layer — spin-waiting the peer, no staged path |
| 17% | 46 | `prefill_flash_v2_kernel` | full-attention mixer (10 layers), tensor-core v2 |
| 9% | 24 | `expert_kernel<16,...>` x3 | the NVFP4 grouped tiles (32 layers) |
| 8% | 20 | `dense_kernel<0/1,64,...>` | dense FP8 QMMA GEMMs |
| **1.8%** | **4.6** | `gdn_wy_kernel` | the GDN chunked WY solve |
| 5% | ~12 | router/conv/silu/row-scale/axpy/dequant | glue |

## 2. Verdicts — settled by the clean A/B (2026-12-07)

The kernel table above is a true cost statement for the SIMT arm — and the first "equal wall" A/B
(274.14 against 274.37) was worthless for a different reason: the bench binary in that run had never
been relinked with the tile arm, so BOTH columns silently ran SIMT. The clean pair, one binary,
default against the pin:

| arm | @105k ms/block | pp @105k | pp @32k | pp @258k | rows gate @4096 (bound 3e-1) | parity gate |
|---|---:|---:|---:|---:|---|---|
| SIMT sub-blocks (pre-PR default) | 274.4 | 1,871 | 2,133 | 1,489 | row 63 = 4.7e-01 **FAIL** | RC=1 |
| grouped QMMA tile (PR-1') | 176.8 | **2,897** | **3,545** | **2,082** | row 63 = 7.9e-02 **PASS** | **RC=0** |

+55% pp @105k, +66% @32k, +40% @258k on turbo's cards, and the first time the unsloth arm passes the
strict chunk-vs-token parity gate. The `[tp-chunk]` moe interval confirms the mechanism honestly:
**170 ms SIMT -> 27 ms tile** (SKIP_MOE floor 1.5), and the tile's byte rate lands where the nvfp4
grouped tile's does (fp8 layers carry 2x the bytes of nvfp4's, 8 layers against 32 — 27 ms is the
same GB/s class). The nsys kernel totals were right; the stale-binary A/B was the only lie. Two
lessons banked (L-20261204-06 rule 6): relink EVERY artifact in a gate, and the SIMT fallback written
during the compatibility work was never gated at the strict bound it now fails.

Corrected lever list:

- **PR-1' LANDED — the grouped QMMA tile is the default** (`QWEN35MOE_CHUNK_FP8SIMT=1` pins the old
  arm). Serve coherent (391) at 262144 with spec. The nvidia export never enters this branch
  (`experts_fp8 == false`).
- **supra projection:** the earlier 3,431 pp @105k was the SIMT arm; the tile should land ~4,400-5,000
  against llama's 4,645. The supra anatomy row (ssh-supra-15) will measure it when the owner seat
  drains — it runs the pre-PR binary; a re-run on the tile binary is the follow-up row.
- **KILLED (stands): GDN occupancy slicing** — 1.8% of the block.
- **PR-2' (staged bf16 exchange) re-evaluated:** with the tile default the moe interval shrinks toward
  the nvfp4 tile's ~72 ms; the exchange spin's share of what remains is a balance question, not a
  wire question. Measure on the supra row before funding.

## 3. What the gap actually is — CLOSED at every depth (supra measured, 2026-12-07)

Supra's tile rows (bench DEPTHS, GEN=256, RC=0 both; serve --spec row; logs `~/keep/q35-depth-unsloth/`):

| depth | engine pp | engine tg plain | engine tg spec | llama pp @~same | llama tg |
|---|---:|---:|---:|---:|---:|
| 105k | 5,716.7 (89.56 ms/block) | 200.5 | **214.45** (acc 117/166) | 4,645 (spec-loaded) | 207.3 spec-on, acceptance-inflated; ~90-110 prose |
| 258k | 4,146.4 (123.48 ms/block) | 157.7 | (serve row above covers 105k) | 3,131 spec-loaded / 4,039 plain | 89.9 prose spec / 41.0 plain-ish |

- **pp at depth: engine 1.23x llama @105k, 1.03-1.30x @258k.** The verdict that stood since the
  2026-12-03 truth table (-27% vs their plain) is REVERSED by PR-1'. The whole deficit was the SIMT
  sub-block fallback the compatibility work had left in the chunk path.
- **tg at depth: 214.5 spec-on @105k beats even their acceptance-inflated 207.3; plain 157.7 @258k
  is 1.75x their honest prose.** The engine now wins both metrics on both columns.
- Stage profile under the tile (supra @105k): mixer 73 ms / moe 37.6 / glue 0.5. PR-2' (staged bf16)
  remains the only open lever and its bar is now 89.56 ms/block, not a deficit.

The kernel table in §1 is retired as a cost statement: it measured the SIMT arm on a stale bench
binary (L-20261204-06 rule 6). The wall rows above are the truth.

## 4. Ids discipline under the tile default (recorded, not re-banked)

Three numbers, three metrics — kept apart deliberately:

- **rows gate @4096 (requested-row logits vs bound 3e-1):** tile 7.9e-02 PASS, SIMT 4.7e-01 FAIL.
  The tile is the first fp8-expert chunk arm to pass this at all.
- **chunk-vs-token last-prompt-row delta:** 4.7e-01 @4096 / 9.0e-02 @16384 — and the 4096 figure is
  unchanged from the SIMT arm (4.4e-01 pre-PR): it is dominated by the NVFP4 layers' e2m1 activation
  arm (P5a recorded 3.8e-01 at 4096 as the ruled default class, D-20261204-02). The tile adds no new
  class of error at 4096.
- **depth ids anchor @16384:** flips at generated token 5 with a per-token margin of 1.56e-02 — a
  true near-tie by D-20261203-01 (flip only where the model is undecided), flip-distance and rate
  tracked, NOT re-banked (T-20261204-06's rejection of FP8MMA-produced references stands).

Serve rows remain coherent end to end (391 at 262144 with spec, haiku, essay). QWEN35MOE_CHUNK_FP8SIMT=1
is the A/B column; its fp32 activations are "lossless" per matmul but it fails the rows gate at the
same bound — the bound governs the shipped arm class, and the tile is the shipped arm.
